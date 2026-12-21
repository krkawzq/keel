#include "sparse_mla_swap_rd_launch.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {
template cudaError_t prepare_swap_rd<8, true, 1, 1, false, true, 0>(const LaunchSpec&);
template cudaError_t prepare_swap_rd<8, true, 1, 2, false, true, 0>(const LaunchSpec&);
}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
