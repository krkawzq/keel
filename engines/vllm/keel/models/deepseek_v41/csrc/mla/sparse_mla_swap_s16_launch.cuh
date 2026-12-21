#pragma once

#include <algorithm>

#include "sparse_mla_instances.h"
#include "sparse_mla_swap_s16.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

inline constexpr int kSwapS16Stages = 2;

template <class K>
cudaError_t prepare_swap_s16_kernel(const LaunchSpec& spec) {
    constexpr bool kWaits = K::kReduce == SparseMlaReduce::chain || K::kReduce == SparseMlaReduce::fan_in;
    auto& launch = *spec.prepared;
    launch.grid = dim3(spec.cap, spec.splits, K::kHeadGroups);
    launch.block = dim3(K::kThreads);
    launch.dynamic_smem = K::kSharedBytes;
    auto kernel = sparse_mla_kernel<K>;
    auto status = prepare_kernel(kernel, K::kCluster ? spec.splits : 0, launch);
    if (status != cudaSuccess) return status;

    if constexpr (K::kResident == 1 || kWaits) {
        int device, sms, per_sm;
        status = cudaGetDevice(&device);
        if (status != cudaSuccess) return status;
        status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (status != cudaSuccess) return status;
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, K::kThreads, K::kSharedBytes);
        if (status != cudaSuccess) return status;
        if (per_sm == 0) return cudaErrorNotSupported;
        if constexpr (K::kResident == 1) {
            // The resident reduction uses one CTA per SM and a whole number of rows.
            const auto slots = std::min(spec.cap, static_cast<std::uint32_t>(sms) / spec.splits);
            if (slots == 0) return cudaErrorNotSupported;
            launch.grid = dim3(slots * spec.splits);
        } else {
            if (spec.cap * spec.splits * K::kHeadGroups > static_cast<std::uint32_t>(sms * per_sm))
                return cudaErrorNotSupported;
        }
    }
    if constexpr (K::kCluster) {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim.x = 1;
        attribute.val.clusterDim.y = spec.splits;
        attribute.val.clusterDim.z = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = launch.grid;
        config.blockDim = launch.block;
        config.dynamicSmemBytes = launch.dynamic_smem;
        config.stream = nullptr;
        config.attrs = &attribute;
        config.numAttrs = 1;
        int clusters = 0;
        status = cudaOccupancyMaxActiveClusters(&clusters, kernel, &config);
        if (status != cudaSuccess) return status;
        if (clusters == 0) return cudaErrorNotSupported;
        if constexpr (K::kResident == 2) {
            launch.grid.x = std::min(spec.cap, static_cast<std::uint32_t>(clusters));
        }
    }
    return cudaSuccess;
}

// The kernel type is a template parameter so standalone callers can supply their own.
template <class K>
cudaError_t launch_swap_s16_kernel(LaunchSpec spec) {
    if (spec.in->row_count == 0) return cudaSuccess;
    PreparedLaunch launch;
    spec.cap = spec.in->row_count;
    spec.prepared = &launch;
    const auto status = prepare_swap_s16_kernel<K>(spec);
    if (status != cudaSuccess) return status;
    KernelArguments params{*spec.in, *spec.out, spec.workspace, spec.splits, spec.debug_logits, spec.cap};
    return enqueue_prepared(launch, spec.stream, spec.pdl, params);
}

template <int Heads, bool F16, int Decoders, bool Debug, bool CpAsync, int Codec, bool Cluster>
cudaError_t prepare_swap_s16(const LaunchSpec& spec) {
    using K = SwapS16<Heads, F16 ? mma::Type::f16 : mma::Type::bf16, Decoders, kSwapS16Stages,
                      CpAsync ? Load::cp_async : Load::bulk, static_cast<LongCodec>(Codec), Debug,
                      Cluster ? SparseMlaReduce::cluster : SparseMlaReduce::last_cta>;
    return prepare_swap_s16_kernel<K>(spec);
}

template <int Heads, bool F16, int Decoders, bool CpAsync, int Codec, SparseMlaReduce Reduce, bool SwaLast,
          int HeadGroups, bool FusedTail, int Resident>
cudaError_t prepare_swap_s16_split(const LaunchSpec& spec) {
    using K = SwapS16<Heads, F16 ? mma::Type::f16 : mma::Type::bf16, Decoders, kSwapS16Stages,
                      CpAsync ? Load::cp_async : Load::bulk, static_cast<LongCodec>(Codec), false, Reduce,
                      SplitConfig{SwaLast, HeadGroups, FusedTail, Resident}>;
    return prepare_swap_s16_kernel<K>(spec);
}


#define DEEPSEEK_V41_SWAP_S16_CODEC(H, F16, C)                                                          \
    template cudaError_t prepare_swap_s16<H, F16, 1, false, false, C, false>(const LaunchSpec&);  \
    template cudaError_t prepare_swap_s16<H, F16, 2, false, false, C, false>(const LaunchSpec&);  \
    template cudaError_t prepare_swap_s16<H, F16, 1, false, true, C, false>(const LaunchSpec&);   \
    template cudaError_t prepare_swap_s16<H, F16, 2, false, true, C, false>(const LaunchSpec&);   \
    template cudaError_t prepare_swap_s16<H, F16, 2, false, false, C, true>(const LaunchSpec&);   \
    template cudaError_t prepare_swap_s16<H, F16, 2, false, true, C, true>(const LaunchSpec&);    \
    template cudaError_t prepare_swap_s16<H, F16, 2, true, false, C, false>(const LaunchSpec&);

#define DEEPSEEK_V41_SWAP_S16_DOMAIN(H, F16, C0, C1) \
    DEEPSEEK_V41_SWAP_S16_CODEC(H, F16, C0)          \
    DEEPSEEK_V41_SWAP_S16_CODEC(H, F16, C1)

#define DEEPSEEK_V41_SWAP_S16_SPLIT_REDUCE(H, F16, C, R, HG)                                                          \
    template cudaError_t prepare_swap_s16_split<H, F16, 2, false, C, SparseMlaReduce::R, false, HG, true>(        \
        const LaunchSpec&);                                                                                    \
    template cudaError_t prepare_swap_s16_split<H, F16, 2, false, C, SparseMlaReduce::R, true, HG, true>(         \
        const LaunchSpec&);

#define DEEPSEEK_V41_SWAP_S16_RESIDENT(H, F16, C)                                                                    \
    template cudaError_t prepare_swap_s16_split<H, F16, 2, false, C, SparseMlaReduce::last_cta, true, 1, true, 1>( \
        const LaunchSpec&);                                                                                    \
    template cudaError_t prepare_swap_s16_split<H, F16, 2, false, C, SparseMlaReduce::cluster, true, 1, true, 2>(  \
        const LaunchSpec&);

// The kinds the dispatch table uses, with the cp.async gather.
#define DEEPSEEK_V41_SWAP_S16_SPLIT_CA_REDUCE(H, F16, C, R, HG)                                                     \
    template cudaError_t prepare_swap_s16_split<H, F16, 2, true, C, SparseMlaReduce::R, false, HG, true>(     \
        const LaunchSpec&);                                                                                \
    template cudaError_t prepare_swap_s16_split<H, F16, 2, true, C, SparseMlaReduce::R, true, HG, true>(      \
        const LaunchSpec&);
#define DEEPSEEK_V41_SWAP_S16_SPLIT_CA(H, F16, C, HG)                   \
    DEEPSEEK_V41_SWAP_S16_SPLIT_CA_REDUCE(H, F16, C, last_cta, HG)      \
    DEEPSEEK_V41_SWAP_S16_SPLIT_CA_REDUCE(H, F16, C, cluster, HG)       \
    DEEPSEEK_V41_SWAP_S16_SPLIT_CA_REDUCE(H, F16, C, cluster_push, HG)

// Every reduction kind, SWA-last or even, for one (heads, domain codec, head groups).
#define DEEPSEEK_V41_SWAP_S16_SPLIT(H, F16, C, HG)                \
    DEEPSEEK_V41_SWAP_S16_SPLIT_REDUCE(H, F16, C, last_cta, HG)     \
    DEEPSEEK_V41_SWAP_S16_SPLIT_REDUCE(H, F16, C, cluster, HG)      \
    DEEPSEEK_V41_SWAP_S16_SPLIT_REDUCE(H, F16, C, cluster_push, HG) \
    DEEPSEEK_V41_SWAP_S16_SPLIT_REDUCE(H, F16, C, chain, HG)        \
    DEEPSEEK_V41_SWAP_S16_SPLIT_REDUCE(H, F16, C, fan_in, HG)       \
    DEEPSEEK_V41_SWAP_S16_SPLIT_REDUCE(H, F16, C, deferred, HG)

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
