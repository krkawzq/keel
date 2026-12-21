#include "sparse_mla_swap_rd_launch.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {
template cudaError_t prepare_swap_rd<16, true, 1, 1, false, true, 0>(const LaunchSpec&);
template cudaError_t prepare_swap_rd<16, true, 1, 2, false, true, 0>(const LaunchSpec&);
template std::size_t swap_rd_workspace<8, 1>(std::uint32_t, std::uint32_t);
template std::size_t swap_rd_workspace<16, 1>(std::uint32_t, std::uint32_t);
}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
