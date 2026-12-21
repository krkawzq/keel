#include "sparse_mla_swap_mr_launch.cuh"

#include "sparse_mla_swap_mr.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

bool swap_mr_supported(const SparseMlaPlan& plan, SparseMlaMode mode, SparseMlaLongKv long_kv) {
    const bool single = plan.splits == 1 && plan.reduce == SparseMlaReduce::none;
    const bool valid_rows = plan.rows_per_cta >= 3 && plan.rows_per_cta <= 5;
    if (plan.stages == 2) {
        const bool cluster = plan.splits >= 2 && plan.splits <= 10 && plan.reduce == SparseMlaReduce::cluster;
        const bool valid_heads = (plan.tp == 8 && plan.head_groups == 1) ||
                                 (plan.tp == 4 && (plan.head_groups == 2 || (single && plan.head_groups == 1)));
        return mode == SparseMlaMode::verify && long_kv != SparseMlaLongKv::none && valid_heads &&
               plan.domain == SparseMlaDomain::fp16 && plan.codec == SparseMlaCodec::b1 &&
               plan.gather == SparseMlaGather::cp_async && plan.decoders == 2 && valid_rows &&
               plan.tile_groups == 1 && plan.dim_split == 1 && !plan.persistent && !plan.swa_last &&
               !plan.fused_tail && !plan.debug && (single || cluster);
    }
    const bool direct = plan.stages == 0 && single &&
                        (mode == SparseMlaMode::mtp || mode == SparseMlaMode::verify) && valid_rows;
    const bool valid_heads = (plan.tp == 8 && plan.head_groups == 1) ||
                             (plan.tp == 4 && (plan.head_groups == 2 || (direct && plan.head_groups == 1)));
    return (mode == SparseMlaMode::verify || mode == SparseMlaMode::mtp) &&
           long_kv == SparseMlaLongKv::none && valid_heads &&
           plan.domain == SparseMlaDomain::fp16 && plan.codec == SparseMlaCodec::b1 &&
           plan.gather == SparseMlaGather::cp_async && (plan.stages == 1 || direct) && plan.decoders == 2 &&
           valid_rows && plan.tile_groups == 1 &&
           plan.dim_split == 1 && !plan.persistent && !plan.swa_last && !plan.fused_tail && !plan.debug &&
           (single || (plan.splits >= 2 && plan.splits <= 3 &&
             (plan.reduce == SparseMlaReduce::last_cta || plan.reduce == SparseMlaReduce::cluster)));
}

template <int Rows, int HeadGroups>
using MrKernel = SwapMr<Rows, HeadGroups, SparseMlaReduce::last_cta>;

template <int HeadGroups>
static std::size_t workspace_bytes(const SparseMlaPlan& plan, std::uint32_t max_rows) {
    if (plan.splits <= 1 || plan.reduce == SparseMlaReduce::cluster) return 0;
    using K3 = MrKernel<3, HeadGroups>;
    using K4 = MrKernel<4, HeadGroups>;
    using K5 = MrKernel<5, HeadGroups>;
    if (plan.rows_per_cta == 3) return K3::Tail::workspace_bytes(max_rows, plan.splits);
    if (plan.rows_per_cta == 4) return K4::Tail::workspace_bytes(max_rows, plan.splits);
    return K5::Tail::workspace_bytes(max_rows, plan.splits);
}

std::size_t swap_mr_workspace(const SparseMlaPlan& plan, std::uint32_t max_rows) {
    if (plan.stages == 2) return swap_mr_long_workspace(plan);
    return plan.head_groups == 2 ? workspace_bytes<2>(plan, max_rows) : workspace_bytes<1>(plan, max_rows);
}

template <class Kernel>
__global__ void __launch_bounds__(Kernel::kThreads, 1) swap_mr_kernel(const __grid_constant__ KernelArguments args) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u) {
        wait_prerequisite_grid();
        const std::uint32_t valid_rows = live_rows(args.in, args.cap);
        zero_fp8_blk128_tail_scales<Kernel::kCtxHeads>(args.out, valid_rows, threadIdx.x, Kernel::kThreads);
    }
    Kernel::run(args);
}

template <int Rows, int HeadGroups, SparseMlaReduce Reduce, bool DirectMtp = false, int MathGroups = 1>
static cudaError_t prepare(const LaunchSpec& spec) {
    using K = SwapMr<Rows, HeadGroups, Reduce, DirectMtp, MathGroups>;
    const auto& in = *spec.in;
    if (spec.prepared == nullptr || spec.cap == 0 || in.request_count == 0 ||
        in.query_spans == nullptr || spec.debug_logits != nullptr ||
        spec.cap > static_cast<std::size_t>(in.request_count) * Rows)
        return cudaErrorInvalidValue;
    auto& prepared = *spec.prepared;
    prepared.grid = dim3(in.request_count, spec.splits, HeadGroups / MathGroups);
    prepared.block = dim3(K::kThreads);
    prepared.dynamic_smem = K::kSharedBytes;
    return prepare_kernel(swap_mr_kernel<K>, Reduce == SparseMlaReduce::cluster ? spec.splits : 0, prepared);
}

template <SparseMlaReduce Reduce>
static cudaError_t dispatch(const SparseMlaPlan& plan, const LaunchSpec& spec) {
    if (plan.head_groups == 2) {
        if (plan.rows_per_cta == 3) return prepare<3, 2, Reduce>(spec);
        if (plan.rows_per_cta == 4) return prepare<4, 2, Reduce>(spec);
        return prepare<5, 2, Reduce>(spec);
    }
    if (plan.rows_per_cta == 3) return prepare<3, 1, Reduce>(spec);
    if (plan.rows_per_cta == 4) return prepare<4, 1, Reduce>(spec);
    return prepare<5, 1, Reduce>(spec);
}

template <int Rows>
static cudaError_t dispatch_direct(const SparseMlaPlan& plan, const LaunchSpec& spec) {
    if (plan.tp == 8) return prepare<Rows, 1, SparseMlaReduce::last_cta, true>(spec);
    if (plan.head_groups == 2) return prepare<Rows, 2, SparseMlaReduce::last_cta, true>(spec);
    return prepare<Rows, 2, SparseMlaReduce::last_cta, true, 2>(spec);
}

cudaError_t prepare_swap_mr(const SparseMlaPlan& plan, const LaunchSpec& spec) {
    if (plan.stages == 2) return prepare_swap_mr_long(plan, spec);
    if (plan.stages == 0) {
        if (plan.rows_per_cta == 3) return dispatch_direct<3>(plan, spec);
        if (plan.rows_per_cta == 4) return dispatch_direct<4>(plan, spec);
        return dispatch_direct<5>(plan, spec);
    }
    return plan.reduce == SparseMlaReduce::cluster ? dispatch<SparseMlaReduce::cluster>(plan, spec)
                                                    : dispatch<SparseMlaReduce::last_cta>(plan, spec);
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
