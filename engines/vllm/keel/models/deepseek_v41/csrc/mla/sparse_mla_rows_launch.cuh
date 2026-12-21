#pragma once

#include "sparse_mla_rows.cuh"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

// Codec 0..3 = b1..b4 (b1/b2 FP16 domain, b3/b4 BF16); ctx 0 FP8, 1 BF16, 2 both.
template <int Heads, int R, int Codec, int Ctx, bool Debug>
cudaError_t prepare_rows(const LaunchSpec& spec) {
    constexpr auto type = Codec < 2 ? mma::Type::f16 : mma::Type::bf16;
    using K = rows::RowsS16<Heads, R, type, static_cast<rows::LongCodecId>(Codec), static_cast<rows::CtxForm>(Ctx), Debug>;
    auto& launch = *spec.prepared;
    launch.grid = dim3((spec.cap + R - 1) / R + spec.in->request_count);
    launch.block = dim3(K::kThreads);
    launch.dynamic_smem = K::kSharedBytes;
    return prepare_kernel(rows::rows_kernel<K>, 0, launch);
}

// Codec 0 = b1 (FP16 domain); ctx 0 FP8, 1 BF16-grid, 2 both, 3 BF16-raw.
#define DEEPSEEK_V41_ROWS_R_QUANT(H, R, C)                                              \
    template cudaError_t prepare_rows<H, R, C, 0, false>(const LaunchSpec&);     \
    template cudaError_t prepare_rows<H, R, C, 1, false>(const LaunchSpec&);     \
    template cudaError_t prepare_rows<H, R, C, 2, false>(const LaunchSpec&);
#define DEEPSEEK_V41_ROWS_R_RAW(H, R, C)                                                \
    template cudaError_t prepare_rows<H, R, C, 3, false>(const LaunchSpec&);
#define DEEPSEEK_V41_ROWS_R(H, R, C)                                                    \
    DEEPSEEK_V41_ROWS_R_QUANT(H, R, C)                                                  \
    DEEPSEEK_V41_ROWS_R_RAW(H, R, C)

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
