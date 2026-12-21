#pragma once

#include <cuda_runtime.h>
#include <torch/types.h>

#include <cstdint>
#include <tuple>

namespace keel_deepseek_v41 {

// SM90a Hopper TMA + QGMMA.E4M3 fused attention projection operators reading standard
// row-major FP8 E4M3 weights directly across wide T (T = 1..16384+, CUDA Graph safe).

// Fused wq_a + wkv_a projection with in-kernel dual RMSNorm (q_norm and kv_norm).
std::tuple<at::Tensor, at::Tensor> attn_k5_small_t_op(
    const at::Tensor& hidden_states,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps,
    bool act_blk128 = false);

// wq_b projection producing [T, H_local, head_dim] BF16 without 64-head padding.
at::Tensor attn_wqb_small_t_op(
    const at::Tensor& qr,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    int64_t head_dim,
    bool act_blk128 = false);

// wq_b projection with fused GPT-J interleaved Q-RoPE on [nope_dim, head_dim).
at::Tensor attn_wqb_rope_op(
    const at::Tensor& qr,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    int64_t head_dim,
    int64_t nope_dim,
    bool act_blk128 = false);

// Chained grouped wo_a -> FP8 L2 handoff -> wo_b projection producing [T, hidden_size] BF16 or FP32.
at::Tensor attn_wo_ab_small_t_op(
    const at::Tensor& attn_out,
    const at::Tensor& wo_a_weight,
    const at::Tensor& wo_a_scale,
    const at::Tensor& wo_b_weight,
    const at::Tensor& wo_b_scale,
    bool out_fp32,
    bool act_blk128 = false);

// Chained grouped wo_a -> wo_b consuming pre-quantized 1x128 FP8 [T, G*4096] + [G*32, T_aligned] FP32 scales.
at::Tensor attn_wo_ab_from_fp8_op(
    const at::Tensor& attn_fp8,
    const at::Tensor& attn_scales,
    const at::Tensor& wo_a_weight,
    const at::Tensor& wo_a_scale,
    const at::Tensor& wo_b_weight,
    const at::Tensor& wo_b_scale,
    bool out_fp32 = false);

// wq_b + RoPE consuming pre-quantized 1x128 FP8 [T, 1280] + [10, T_aligned] FP32 scales.
at::Tensor attn_wqb_rope_from_fp8_op(
    const at::Tensor& qr_fp8,
    const at::Tensor& qr_scales,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    int64_t head_dim,
    int64_t nope_dim);

// Standalone SM90a PDL dual RMSNorm splitting contiguous [T, q_dim + kv_dim] BF16 into (qr, kv).
std::tuple<at::Tensor, at::Tensor> attn_dual_rmsnorm_split_op(
    const at::Tensor& qr_kv,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps);

// Fused block-scaled FP8 quantization of post-inverse-RoPE [T, G, D] BF16 for DeepGEMM wo_a.
std::tuple<at::Tensor, at::Tensor> quantize_grouped_bf16_to_fp8_op(
    const at::Tensor& grouped_x,
    int64_t block_k,
    bool tma_aligned_scales);

// Load-time static e8m0_blk32 -> K=128 aligned FP8 + transposed [ceil(K/128), N/32] FP32 scales.
// Eliminates per-step runtime weight alignment across K5, WQB, WO_AB, Draft, and SharedMLP.
std::tuple<at::Tensor, at::Tensor> attn_prealign_e8m0_k128_op(
    const at::Tensor& weight,
    const at::Tensor& weight_scale);

namespace attn_proj {
// Shared deterministic Stream-K scratch buffers (per-device static symbols defined in attn_proj_k5.cu).
inline constexpr int kMaxStreamKCtas = 160;
void get_attn_proj_sk_scratch(
    cudaStream_t stream,
    float** partials_out,
    std::uint32_t** ready_out,
    at::Tensor& partials_owner,
    at::Tensor& ready_owner);

// Static L2-hot K128 FP8 handoff buffers and single-use weak-ref handoff slots:
// - K5 DualRMSNorm epilogue -> WQB (qr [T, 1280])
// - SparseMLA epilogue -> WO_A (attn_out [T, G*4096])
void prepare_qr_fp8_buffers(
    int device,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    const at::TensorOptions& opts,
    std::uint8_t*& fp8_out,
    std::uint32_t*& scales_out,
    at::Tensor& fp8_owner_out,
    at::Tensor& scales_owner_out);

void publish_qr_fp8_handoff(
    int device,
    const at::Tensor& qr_bf16,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    std::uint8_t* fp8_ptr,
    std::uint32_t* scales_ptr,
    at::Tensor fp8_owner,
    at::Tensor scales_owner);

bool consume_qr_fp8_handoff(
    int device,
    const at::Tensor& qr_bf16,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    std::uint8_t*& fp8_out,
    std::uint32_t*& scales_out,
    at::Tensor& fp8_owner_out,
    at::Tensor& scales_owner_out);

void invalidate_qr_fp8_handoff(int device);

void prepare_wo_a_fp8_buffers(
    int device,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    const at::TensorOptions& opts,
    std::uint8_t*& fp8_out,
    std::uint32_t*& scales_out,
    at::Tensor& fp8_owner_out,
    at::Tensor& scales_owner_out);

void publish_wo_a_fp8_handoff(
    int device,
    const at::Tensor& attn_bf16,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    std::uint8_t* fp8_ptr,
    std::uint32_t* scales_ptr,
    at::Tensor fp8_owner,
    at::Tensor scales_owner,
    bool bf16_written = true);

bool consume_wo_a_fp8_handoff(
    int device,
    const at::Tensor& attn_bf16,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    std::uint8_t*& fp8_out,
    std::uint32_t*& scales_out,
    at::Tensor& fp8_owner_out,
    at::Tensor& scales_owner_out);

bool has_unwritten_bf16_wo_a_handoff(int device, const at::Tensor& attn_bf16, cudaStream_t stream);

void mark_wo_a_bf16_written(int device, const at::Tensor& attn_bf16, cudaStream_t stream);

void invalidate_wo_a_fp8_handoff(int device, cudaStream_t stream);

// Fused K5 DualRMSNorm + optional K128 FP8 qr epilogue launcher (reusable by mhc_k5_prequant).
void launch_k5_dual_rmsnorm_quant_qr(
    const at::Tensor& qr_out,
    std::uint16_t* qr_ptr,
    std::uint16_t* kv_ptr,
    const std::uint16_t* q_norm_w,
    const std::uint16_t* kv_norm_w,
    int T,
    int q_dim,
    int kv_dim,
    float rms_eps,
    bool quant_qr_blk128,
    cudaStream_t stream);
}  // namespace attn_proj

}  // namespace keel_deepseek_v41
