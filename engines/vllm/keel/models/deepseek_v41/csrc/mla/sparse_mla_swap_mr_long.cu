#include "sparse_mla_swap_mr_launch.cuh"

#include "sparse_mla_swap_mr_long.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

template <class Kernel>
__global__ void __launch_bounds__(Kernel::kThreads, 1)
swap_mr_long_kernel(const __grid_constant__ KernelArguments args) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u) {
        wait_prerequisite_grid();
        const std::uint32_t valid_rows = live_rows(args.in, args.cap);
        zero_fp8_blk128_tail_scales<Kernel::kCtxHeads>(args.out, valid_rows, threadIdx.x, Kernel::kThreads);
    }
    Kernel::run(args);
}

template <int Rows, int HeadGroups, SparseMlaReduce Reduce, int MathGroups = 1>
static cudaError_t prepare_long(const LaunchSpec& spec) {
    using K = SwapMrLong<Rows, HeadGroups, Reduce, MathGroups>;
    const auto& in = *spec.in;
    if (spec.prepared == nullptr || spec.cap == 0 || in.request_count == 0 ||
        in.query_spans == nullptr || spec.debug_logits != nullptr ||
        spec.cap > static_cast<std::size_t>(in.request_count) * static_cast<std::size_t>(Rows)) {
        return cudaErrorInvalidValue;
    }
    auto& prepared = *spec.prepared;
    prepared.grid = dim3(in.request_count, spec.splits, HeadGroups / MathGroups);
    prepared.block = dim3(K::kThreads);
    prepared.dynamic_smem = K::kSharedBytes;
    return prepare_kernel(swap_mr_long_kernel<K>, Reduce == SparseMlaReduce::cluster ? spec.splits : 0, prepared);
}

std::size_t swap_mr_long_workspace(const SparseMlaPlan& plan) {
    if (plan.tp == 4 && plan.head_groups == 1 && plan.reduce == SparseMlaReduce::none) {
        if (plan.rows_per_cta == 3) return SwapMrLong<3, 2, SparseMlaReduce::none, 2>::workspace_bytes();
        if (plan.rows_per_cta == 4) return SwapMrLong<4, 2, SparseMlaReduce::none, 2>::workspace_bytes();
        return SwapMrLong<5, 2, SparseMlaReduce::none, 2>::workspace_bytes();
    }
    return 0u;
}

template <int Rows>
static cudaError_t dispatch_long(const SparseMlaPlan& plan, const LaunchSpec& spec) {
    if (plan.reduce == SparseMlaReduce::cluster) {
        if (plan.tp == 8) return prepare_long<Rows, 1, SparseMlaReduce::cluster, 1>(spec);
        return prepare_long<Rows, 2, SparseMlaReduce::cluster, 1>(spec);
    }
    if (plan.tp == 8) return prepare_long<Rows, 1, SparseMlaReduce::none, 1>(spec);
    if (plan.head_groups == 2) return prepare_long<Rows, 2, SparseMlaReduce::none, 1>(spec);
    return prepare_long<Rows, 2, SparseMlaReduce::none, 2>(spec);
}

cudaError_t prepare_swap_mr_long(const SparseMlaPlan& plan, const LaunchSpec& spec) {
    if (plan.rows_per_cta == 3) return dispatch_long<3>(plan, spec);
    if (plan.rows_per_cta == 4) return dispatch_long<4>(plan, spec);
    return dispatch_long<5>(plan, spec);
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
