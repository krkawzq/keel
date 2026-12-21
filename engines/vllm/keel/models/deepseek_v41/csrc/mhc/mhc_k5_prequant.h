#pragma once

#include <torch/types.h>

#include <tuple>

namespace keel_deepseek_v41::mhc {

// K5 (wq_a + wkv_a) + PDL dual RMSNorm consuming pre-quantized 1x128 FP8 E4M3
// activations + transposed [K/128, T_aligned] FP32 scales emitted directly by
// the mHC post_pre_norm epilogue.
std::tuple<at::Tensor, at::Tensor> mhc_attn_k5_from_fp8_op(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps);

}  // namespace keel_deepseek_v41::mhc
