#include "sparse_mla_swap_s16_launch.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {
DEEPSEEK_V41_SWAP_S16_SPLIT_CA_REDUCE(8, true, 0, last_cta, 1)
DEEPSEEK_V41_SWAP_S16_SPLIT_CA_REDUCE(8, true, 0, cluster, 1)
DEEPSEEK_V41_SWAP_S16_SPLIT_CA_REDUCE(8, true, 0, last_cta, 2)
DEEPSEEK_V41_SWAP_S16_SPLIT_CA_REDUCE(8, true, 0, cluster, 2)
}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
