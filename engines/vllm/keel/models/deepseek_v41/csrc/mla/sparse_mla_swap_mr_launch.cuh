#pragma once

#include "sparse_mla_instances.h"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

bool swap_mr_supported(const SparseMlaPlan& plan, SparseMlaMode mode, SparseMlaLongKv long_kv);
std::size_t swap_mr_workspace(const SparseMlaPlan& plan, std::uint32_t max_rows);
cudaError_t prepare_swap_mr(const SparseMlaPlan& plan, const LaunchSpec& spec);
std::size_t swap_mr_long_workspace(const SparseMlaPlan& plan);
cudaError_t prepare_swap_mr_long(const SparseMlaPlan& plan, const LaunchSpec& spec);

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
