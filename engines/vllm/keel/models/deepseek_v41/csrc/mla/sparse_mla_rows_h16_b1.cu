#include "sparse_mla_rows_launch.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {
DEEPSEEK_V41_ROWS_R(16, 1, 0)
DEEPSEEK_V41_ROWS_R(16, 2, 0)
DEEPSEEK_V41_ROWS_R(16, 4, 0)
}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
