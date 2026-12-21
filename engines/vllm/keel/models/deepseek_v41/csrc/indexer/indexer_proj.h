#pragma once

// SM90a native small-T Indexer & Compressor projection kernels (zero cuBLAS split-K overhead):
// 1. `launch_indexer_bf16_linear_small_t`: BF16 GEMV/multi-row GEMM for weights_proj & compressor.
// 2. `launch_indexer_wk_norm_rope_mxfp4_store`: Fused wk [128, 512] BF16 + RMSNorm + RoPE + MXFP4 K store.
// 3. `launch_indexer_wq_b_rope_mxfp4_quant`: Fused wq_b [4096, 1280] (BF16 or FP8) + RoPE + MXFP4 Q quant + weights scale.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace keel_deepseek_v41::indexer {

struct IndexerBf16LinearParams {
    const __nv_bfloat16* x;        // [T, K] BF16 contiguous
    const __nv_bfloat16* weight;   // [N, K] BF16 contiguous
    void* out;                     // [T, N] BF16 or FP32 contiguous
    bool out_fp32 = false;
    std::int32_t T;
    std::int32_t N;
    std::int32_t K;
};

struct IndexerFusedWkStoreParams {
    const __nv_bfloat16* latent;        // [T, 512] BF16
    std::int64_t latent_row_stride;
    const __nv_bfloat16* wk_weight;     // [128, 512] BF16 contiguous
    const std::int64_t* positions_i64;
    const std::int32_t* positions_i32;
    bool pos_is_i64;
    const float* cos_sin_cache;         // [max_pos, 64] FP32
    std::int64_t cos_sin_row_stride;
    std::int64_t cos_sin_rows = 0;
    const __nv_bfloat16* rms_weight_bf16;
    const float* rms_weight_f32;
    bool weight_is_bf16;
    float rms_norm_eps;
    std::uint8_t* k_cache;              // [num_pages, tokens_per_page, 68] uint8
    std::int64_t k_page_stride_bytes;
    std::int64_t num_pages;
    std::int32_t tokens_per_page;
    const std::int64_t* slot_mapping_i64;
    const std::int32_t* slot_mapping_i32;
    bool slot_is_i64;
    std::int32_t compress_ratio;
    std::int32_t num_tokens;
    std::uint8_t* env_valid = nullptr;
};

struct IndexerFusedWqbQuantParams {
    const __nv_bfloat16* qr;            // [T, 1280] BF16
    std::int64_t qr_row_stride;
    const void* weight;                 // [4096, 1280] BF16 or FP8 E4M3 contiguous
    const void* weight_scale;           // nullptr for BF16; uint8/e8m0 or fp32 for FP8
    bool weight_is_fp8;
    bool scale_is_e8m0;
    std::int32_t scale_bn_shift;        // 0 (row-wise), 5 (block32), 7 (block128)
    std::int32_t scale_bk_shift;        // 5 (block32) or 7 (block128)
    std::int32_t scale_stride;          // elements per scale row
    const std::int64_t* positions_i64;
    const std::int32_t* positions_i32;
    bool pos_is_i64;
    const float* cos_sin_cache;         // [max_pos, 64] FP32
    std::int64_t cos_sin_row_stride;
    std::int64_t cos_sin_rows = 0;
    const __nv_bfloat16* weights_in_bf16;
    const float* weights_in_f32;
    bool weights_is_bf16;
    std::int64_t weights_in_row_stride;
    float softmax_scale;
    float head_scale;
    std::uint8_t* q_packed;             // [T, 32, 64] uint8
    std::int64_t q_packed_row_stride;
    std::uint32_t* q_scales;            // [T, 32] uint32
    std::int64_t q_scales_row_stride;
    float* weights_out;                 // [T, 32] float32
    std::int64_t weights_out_row_stride;
    std::int32_t num_tokens;
};

struct IndexerBf16DualLinearParams {
    const __nv_bfloat16* x;        // [T, K] BF16 contiguous
    const __nv_bfloat16* weight0;  // [N0, K] BF16 contiguous (e.g. weights_proj [32, 5120])
    const __nv_bfloat16* weight1;  // [N1, K] BF16 contiguous (e.g. compressor [512/1024, 5120])
    void* out0;                    // [T, N0] BF16 or FP32 contiguous
    void* out1;                    // [T, N1] BF16 or FP32 contiguous
    bool out0_fp32 = false;
    bool out1_fp32 = true;
    std::int32_t T;
    std::int32_t N0;
    std::int32_t N1;
    std::int32_t K;
};

struct IndexerFp8PrequantLinearParams {
    const std::uint8_t* x_fp8;       // [T, K] E4M3 contiguous
    const std::uint32_t* x_scale;    // [K / 128, T_aligned] float32-bits transposed
    const std::uint8_t* weight_fp8;  // [N, K] E4M3 contiguous
    const float* weight_scale;       // [N / bn, K / 128] float32 contiguous
    void* out;                       // [T, N] FP32 or BF16 contiguous
    bool out_fp32 = true;
    std::int32_t T;
    std::int32_t T_aligned;
    std::int32_t N;
    std::int32_t K;
    std::int32_t weight_bn_shift;    // 0 (per-row), 5 (block-32), 7 (block-128)
    std::int32_t weight_scale_stride;
};

cudaError_t prepare_indexer_proj_smem_attrs(cudaStream_t stream);

cudaError_t launch_indexer_bf16_linear_small_t(const IndexerBf16LinearParams& params,
                                               cudaStream_t stream);

cudaError_t launch_indexer_bf16_linear_dual_small_t(const IndexerBf16DualLinearParams& params,
                                                    cudaStream_t stream);

cudaError_t launch_indexer_wk_norm_rope_mxfp4_store(const IndexerFusedWkStoreParams& params,
                                                    cudaStream_t stream);

cudaError_t launch_indexer_wq_b_rope_mxfp4_quant(const IndexerFusedWqbQuantParams& params,
                                                 cudaStream_t stream);

cudaError_t launch_indexer_fp8_linear_from_prequant(const IndexerFp8PrequantLinearParams& params,
                                                    cudaStream_t stream);

cudaError_t launch_indexer_quant_bf16_weight_fp8_k128(
    const __nv_bfloat16* weight_bf16,
    std::uint8_t* weight_fp8,
    float* weight_scale,
    std::int32_t N,
    std::int32_t K,
    std::int32_t block_n,
    cudaStream_t stream);

}  // namespace keel_deepseek_v41::indexer
