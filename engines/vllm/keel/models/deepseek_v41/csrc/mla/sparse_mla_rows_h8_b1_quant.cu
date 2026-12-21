#include "sparse_mla_rows_launch.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {
DEEPSEEK_V41_ROWS_R_QUANT(8, 1, 0)
DEEPSEEK_V41_ROWS_R_QUANT(8, 2, 0)
DEEPSEEK_V41_ROWS_R_QUANT(8, 4, 0)
DEEPSEEK_V41_ROWS_R_QUANT(8, 8, 0)
}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
