#pragma once

// Compiled sparse MLA instances. Each family's translation units define
// launchers for their template points; sparse_mla.cu dispatches plans to them.

#include "sparse_mla.h"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

struct KernelArguments {
    SparseMlaInputs in;
    SparseMlaOutputs out;
    std::uint8_t* workspace;
    std::uint32_t splits;
    float* debug_logits;
    std::uint32_t cap;
    std::uint32_t row_base = 0;
};

namespace rows {
struct Arguments {
    SparseMlaInputs in;
    SparseMlaOutputs out;
    float* debug_logits;
    std::uint32_t* unions;
};
}  // namespace rows

struct PreparedLaunch {
    const void* kernel = nullptr;
    dim3 grid;
    dim3 block;
    std::size_t dynamic_smem = 0;
    std::uint32_t cluster = 0;
};

struct LaunchSpec {
    const SparseMlaInputs* in;
    const SparseMlaOutputs* out;
    std::uint8_t* workspace;
    std::size_t workspace_bytes;
    std::uint32_t splits;
    float* debug_logits;
    bool pdl;
    cudaStream_t stream;
    std::uint32_t cap = 0;
    PreparedLaunch* prepared = nullptr;
};

template <class Kernel>
cudaError_t prepare_kernel(Kernel kernel, std::uint32_t cluster, PreparedLaunch& launch) {
    auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, launch.dynamic_smem);
    if (status != cudaSuccess) return status;
    if (cluster > 8) {
        status = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (status != cudaSuccess) return status;
    }
    launch.cluster = cluster;
    launch.kernel = reinterpret_cast<const void*>(kernel);
    return cudaSuccess;
}

template <class... Params>
cudaError_t enqueue_prepared(const PreparedLaunch& launch, cudaStream_t stream, bool pdl, Params&... params) {
    cudaLaunchAttribute attributes[2]{};
    unsigned count = 0;
    if (launch.cluster != 0) {
        auto& attribute = attributes[count++];
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {1, launch.cluster, 1};
    }
    if (pdl) {
        auto& attribute = attributes[count++];
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = launch.grid;
    config.blockDim = launch.block;
    config.dynamicSmemBytes = launch.dynamic_smem;
    config.stream = stream;
    config.attrs = attributes;
    config.numAttrs = count;
    void* params_array[] = {&params...};
    return cudaLaunchKernelExC(&config, launch.kernel, params_array);
}

// Swap-AB register-direct (C1-RD), split merge E3. Codec 0..3 = b1..b4.
template <int Heads, bool F16, int Wd, int Wk, bool Debug, bool CpAsync, int Codec>
cudaError_t prepare_swap_rd(const LaunchSpec& spec);
template <int Heads, int Wd>
std::size_t swap_rd_workspace(std::uint32_t rows, std::uint32_t splits);

// Swap-AB with a decoded 16-bit tile (C1-S16), split merge E3.
template <int Heads, bool F16, int Decoders, bool Debug, bool CpAsync, int Codec, bool Cluster>
cudaError_t prepare_swap_s16(const LaunchSpec& spec);

// Warp-level mma.sync (C2), cp.async gather; Codec 0 (B1, FP16) or 3 (B4, BF16).
template <int Heads, bool F16, int Wk, bool Debug, int Codec, bool Cluster>
cudaError_t prepare_warp_mma(const LaunchSpec& spec);

// Rows family (rows_s16): rows x heads as M. Codec 0..3 = b1..b4; the ctx
// form follows the bound outputs (FP8, BF16 or both).
bool rows_supported(int heads, int rows_per_cta);
std::size_t rows_workspace_bytes(int heads, int rows_per_cta);
cudaError_t prepare_rows_plan(int heads, int rows_per_cta, int codec, const LaunchSpec& spec, bool debug);

// Prefill BM=64 family (prefill_bm64): pre-pass ascending union + physical-slot
// resolution followed by zero-indirection BM=64 WGMMA main kernel (bf16_raw/fp8_blk128).
bool prefill_bm64_supported(int heads, int rows_per_cta);
std::size_t prefill_bm64_workspace_bytes(std::uint32_t max_rows);
cudaError_t prepare_prefill_bm64_plan(int heads, int rows_per_cta, const LaunchSpec& spec);
cudaError_t launch_prefill_bm64(
    const PreparedLaunch& launch, int rows_per_cta, const SparseMlaInputs& in,
    const SparseMlaOutputs& out, void* workspace, std::uint32_t cap,
    cudaStream_t stream, bool pdl);

// fmla family: the FlashMLA phase1 prefill main loop with R x H = 64 rows as
// M (B1, FP16 domain); the workspace holds the top-k unions of every group.
bool fmla_supported(int heads, int rows_per_cta);
std::size_t fmla_workspace_bytes(std::uint32_t max_rows);
cudaError_t launch_fmla_plan(int heads, const LaunchSpec& spec);

// Swap-AB s16 with the split-KV options of sparse_mla_reduce.cuh: any
// reduction kind, SWA-last placement, head groups (E0), fused tail.
// Returns cudaErrorNotSupported when the grid cannot be resident at once and
// the reduction waits on other CTAs (chain, fan_in), or when no cluster of
// the requested size can be scheduled (cluster kinds).
template <int Heads, bool F16, int Decoders, bool CpAsync, int Codec, SparseMlaReduce Reduce, bool SwaLast,
          int HeadGroups, bool FusedTail, int Resident = 0>
cudaError_t prepare_swap_s16_split(const LaunchSpec& spec);

// Resident grids (SplitConfig::resident): 1 = E3 over a slot ring of at most
// `slots` CTAs, 2 = clusters taking rows from a queue (two words).
template <int Heads>
std::size_t swap_s16_resident_workspace(std::uint32_t slots, std::uint32_t splits) {
    return ((slots / splits + slots) * 4 + 255) / 256 * 256 +
           static_cast<std::size_t>(slots) * (static_cast<std::size_t>(Heads) * (kSparseMlaHeadDim + 2) * 4);
}
// Flags (uint32 per row, head group and split, 256-byte aligned), then one
// Partial<Heads> (O [Heads][512], m [Heads], l [Heads], FP32) per row, head
// group and split; sparse_mla_reduce.cuh SplitTail.
template <int Heads, int HeadGroups>
std::size_t swap_s16_split_workspace(std::uint32_t rows, std::uint32_t splits) {
    const std::size_t slots = static_cast<std::size_t>(rows) * HeadGroups * splits;
    return (slots * 4 + 255) / 256 * 256 + slots * (static_cast<std::size_t>(Heads) * (kSparseMlaHeadDim + 2) * 4);
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
