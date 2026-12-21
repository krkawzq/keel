#include "sparse_mla_instances.h"
#include "sparse_mla_prefill.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

namespace {

template <int R>
cudaError_t prepare_prepass_attr() {
    constexpr std::size_t kBytes = sizeof(prefill::PrepassSmem<R>);
    if constexpr (kBytes > 48u * 1024u) {
        return cudaFuncSetAttribute(
            prefill::build_unions_prepass_kernel<R>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kBytes));
    }
    return cudaSuccess;
}

template <int Heads, int R>
cudaError_t prepare_prefill_bm64_inst(const LaunchSpec& spec) {
    using K = prefill::PrefillWgmmaBm64<Heads, R, rows::CtxForm::bf16_raw>;
    const auto st_pre = prepare_prepass_attr<R>();
    if (st_pre != cudaSuccess) return st_pre;
    auto& launch = *spec.prepared;
    launch.grid = dim3((spec.cap + static_cast<std::uint32_t>(R) - 1u) / static_cast<std::uint32_t>(R) +
                       spec.in->request_count);
    launch.block = dim3(K::kThreads);
    launch.dynamic_smem = K::kSharedBytes;
    return prepare_kernel(prefill::prefill_mla_kernel<K>, 0, launch);
}

template <int R>
cudaError_t launch_prepass_inst(
    dim3 grid,
    const SparseMlaInputs& in,
    std::uint32_t cap,
    std::uint64_t* out_unions,
    std::uint32_t* out_counts,
    cudaStream_t stream,
    bool pdl) {
    PreparedLaunch pre_launch{};
    pre_launch.kernel = reinterpret_cast<const void*>(prefill::build_unions_prepass_kernel<R>);
    pre_launch.grid = grid;
    pre_launch.block = dim3(256);
    pre_launch.dynamic_smem = sizeof(prefill::PrepassSmem<R>);
    pre_launch.cluster = 0;
    auto in_arg = in;
    auto cap_arg = cap;
    auto u_arg = out_unions;
    auto c_arg = out_counts;
    return enqueue_prepared(pre_launch, stream, pdl, in_arg, cap_arg, u_arg, c_arg);
}

}  // namespace

bool prefill_bm64_supported(int heads, int rows_per_cta) {
    if (heads == 16) return rows_per_cta == 1 || rows_per_cta == 2 || rows_per_cta == 4;
    if (heads == 8) return rows_per_cta == 1 || rows_per_cta == 2 || rows_per_cta == 4 || rows_per_cta == 8;
    return false;
}

std::size_t prefill_bm64_workspace_bytes(std::uint32_t max_rows) {
    return prefill::prefill_total_workspace_bytes(max_rows);
}

cudaError_t prepare_prefill_bm64_plan(int heads, int rows_per_cta, const LaunchSpec& spec) {
    if (heads == 16) {
        if (rows_per_cta == 1) return prepare_prefill_bm64_inst<16, 1>(spec);
        if (rows_per_cta == 2) return prepare_prefill_bm64_inst<16, 2>(spec);
        if (rows_per_cta == 4) return prepare_prefill_bm64_inst<16, 4>(spec);
    } else if (heads == 8) {
        if (rows_per_cta == 1) return prepare_prefill_bm64_inst<8, 1>(spec);
        if (rows_per_cta == 2) return prepare_prefill_bm64_inst<8, 2>(spec);
        if (rows_per_cta == 4) return prepare_prefill_bm64_inst<8, 4>(spec);
        if (rows_per_cta == 8) return prepare_prefill_bm64_inst<8, 8>(spec);
    }
    return cudaErrorNotSupported;
}

cudaError_t launch_prefill_bm64(
    const PreparedLaunch& launch,
    int rows_per_cta,
    const SparseMlaInputs& in,
    const SparseMlaOutputs& out,
    void* workspace,
    std::uint32_t cap,
    cudaStream_t stream,
    bool pdl) {
    std::uint64_t* all_unions = nullptr;
    std::uint32_t* all_counts = nullptr;
    if (in.long_kv != SparseMlaLongKv::none) {
        const std::uint32_t ratio = (in.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
        if (!valid_sparse_mla_page_params(in.pages.tokens_per_page, ratio)) {
            return cudaErrorInvalidValue;
        }
        if (workspace == nullptr) return cudaErrorInvalidValue;
        auto* ws_bytes = static_cast<std::uint8_t*>(workspace);
        all_unions = reinterpret_cast<std::uint64_t*>(ws_bytes);
        all_counts = reinterpret_cast<std::uint32_t*>(ws_bytes + prefill::prefill_unions_region_bytes(cap));
        cudaError_t st = cudaErrorNotSupported;
        switch (rows_per_cta) {
            case 1: st = launch_prepass_inst<1>(launch.grid, in, cap, all_unions, all_counts, stream, pdl); break;
            case 2: st = launch_prepass_inst<2>(launch.grid, in, cap, all_unions, all_counts, stream, pdl); break;
            case 4: st = launch_prepass_inst<4>(launch.grid, in, cap, all_unions, all_counts, stream, pdl); break;
            case 8: st = launch_prepass_inst<8>(launch.grid, in, cap, all_unions, all_counts, stream, pdl); break;
            default: return cudaErrorNotSupported;
        }
        if (st != cudaSuccess) return st;
    }

    rows::Arguments params{in, out, nullptr, nullptr};
    auto cap_arg = cap;
    const std::uint64_t* u_arg = all_unions;
    const std::uint32_t* c_arg = all_counts;
    return enqueue_prepared(launch, stream, pdl, params, cap_arg, u_arg, c_arg);
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
