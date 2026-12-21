// Operator registrations for Keel DeepSeek V4.1 SM90a fused attention projections.

#include "attn_proj/attn_proj_ops.h"
#include "common/keel_deepseek_v41_contract.h"

#include <torch/library.h>

namespace keel_deepseek_v41 {

void register_attn_proj_ops(torch::Library& m) {
    m.def(
        "attn_k5_small_t("
        "Tensor hidden_states, Tensor weight, Tensor weight_scale, "
        "Tensor q_norm_weight, Tensor kv_norm_weight, float rms_eps=1e-20, bool act_blk128=False) "
        "-> (Tensor, Tensor)");
    m.impl("attn_k5_small_t", torch::kCUDA, &attn_k5_small_t_op);

    m.def(
        "attn_wqb_small_t("
        "Tensor qr, Tensor weight, Tensor weight_scale, int head_dim=512, bool act_blk128=False) -> Tensor");
    m.impl("attn_wqb_small_t", torch::kCUDA, &attn_wqb_small_t_op);

    m.def(
        "attn_wqb_rope("
        "Tensor qr, Tensor weight, Tensor weight_scale, "
        "Tensor positions, Tensor cos_sin_cache, "
        "int head_dim=512, int nope_dim=448, bool act_blk128=False) -> Tensor");
    m.impl("attn_wqb_rope", torch::kCUDA, &attn_wqb_rope_op);

    m.def(
        "attn_wqb_rope_from_fp8("
        "Tensor qr_fp8, Tensor qr_scales, Tensor weight, Tensor weight_scale, "
        "Tensor positions, Tensor cos_sin_cache, "
        "int head_dim=512, int nope_dim=448) -> Tensor");
    m.impl("attn_wqb_rope_from_fp8", torch::kCUDA, &attn_wqb_rope_from_fp8_op);

    m.def(
        "attn_wo_ab_small_t("
        "Tensor attn_out, Tensor wo_a_weight, Tensor wo_a_scale, "
        "Tensor wo_b_weight, Tensor wo_b_scale, bool out_fp32=False, bool act_blk128=False) -> Tensor");
    m.impl("attn_wo_ab_small_t", torch::kCUDA, &attn_wo_ab_small_t_op);

    m.def(
        "attn_wo_ab_from_fp8("
        "Tensor attn_fp8, Tensor attn_scales, Tensor wo_a_weight, Tensor wo_a_scale, "
        "Tensor wo_b_weight, Tensor wo_b_scale, bool out_fp32=False) -> Tensor");
    m.impl("attn_wo_ab_from_fp8", torch::kCUDA, &attn_wo_ab_from_fp8_op);

    m.def(
        "attn_dual_rmsnorm_split("
        "Tensor qr_kv, Tensor q_norm_weight, Tensor kv_norm_weight, float rms_eps=1e-20) "
        "-> (Tensor, Tensor)");
    m.impl("attn_dual_rmsnorm_split", torch::kCUDA, &attn_dual_rmsnorm_split_op);

    m.def(
        "quantize_grouped_bf16_to_fp8("
        "Tensor grouped_x, int block_k=128, bool tma_aligned_scales=False) "
        "-> (Tensor, Tensor)");
    m.impl("quantize_grouped_bf16_to_fp8", torch::kCUDA, &quantize_grouped_bf16_to_fp8_op);

    m.def(
        "attn_prealign_e8m0_k128("
        "Tensor weight, Tensor weight_scale) -> (Tensor, Tensor)");
    m.impl("attn_prealign_e8m0_k128", torch::kCUDA, &attn_prealign_e8m0_k128_op);
}

}  // namespace keel_deepseek_v41
