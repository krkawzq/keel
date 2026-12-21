#pragma once

#include "sparse_mla_instances.h"
#include "sparse_mla_swap_rd.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

#ifdef DEEPSEEK_V41_SPARSE_MLA_RD_STAGES
inline constexpr int kSwapRdStages = DEEPSEEK_V41_SPARSE_MLA_RD_STAGES;
#else
inline constexpr int kSwapRdStages = 4;
#endif

template <int Heads, bool F16, int Wd, int Wk, bool Debug, bool CpAsync, int Codec>
using SwapRdInstance = SwapRd<Heads, F16 ? mma::Type::f16 : mma::Type::bf16, Wd, Wk, kSwapRdStages,
                              CpAsync ? Load::cp_async : Load::bulk, static_cast<LongCodec>(Codec), Debug>;

template <int Heads, bool F16, int Wd, int Wk, bool Debug, bool CpAsync, int Codec>
cudaError_t prepare_swap_rd(const LaunchSpec& spec) {
    using K = SwapRdInstance<Heads, F16, Wd, Wk, Debug, CpAsync, Codec>;
    auto& launch = *spec.prepared;
    launch.grid = dim3(spec.cap, spec.splits);
    launch.block = dim3(K::kThreads);
    launch.dynamic_smem = K::kSharedBytes;
    return prepare_kernel(sparse_mla_kernel<K>, 0, launch);
}

template <int Heads, int Wd>
std::size_t swap_rd_workspace(std::uint32_t rows, std::uint32_t splits) {
    return SwapRdInstance<Heads, true, Wd, 1, false, false, 0>::workspace_bytes(rows, splits);
}

// One translation unit per (heads, domain): codecs of the domain, both
// gathers, Wd x Wk in {1, 2}^2, and the debug instance.
#define DEEPSEEK_V41_SWAP_RD_SHAPES(H, F16, C, CA)                                              \
    template cudaError_t prepare_swap_rd<H, F16, 1, 1, false, CA, C>(const LaunchSpec&);  \
    template cudaError_t prepare_swap_rd<H, F16, 2, 1, false, CA, C>(const LaunchSpec&);  \
    template cudaError_t prepare_swap_rd<H, F16, 1, 2, false, CA, C>(const LaunchSpec&);  \
    template cudaError_t prepare_swap_rd<H, F16, 2, 2, false, CA, C>(const LaunchSpec&);

#define DEEPSEEK_V41_SWAP_RD_INSTANCES(H, F16, C0, C1)                                         \
    DEEPSEEK_V41_SWAP_RD_SHAPES(H, F16, C0, false)                                             \
    DEEPSEEK_V41_SWAP_RD_SHAPES(H, F16, C0, true)                                              \
    DEEPSEEK_V41_SWAP_RD_SHAPES(H, F16, C1, false)                                             \
    DEEPSEEK_V41_SWAP_RD_SHAPES(H, F16, C1, true)                                              \
    template cudaError_t prepare_swap_rd<H, F16, 1, 1, true, false, C0>(const LaunchSpec&); \
    template cudaError_t prepare_swap_rd<H, F16, 1, 1, true, false, C1>(const LaunchSpec&);

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
