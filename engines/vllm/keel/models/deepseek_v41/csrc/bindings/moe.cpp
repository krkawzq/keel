// Operator registrations for Keel DeepSeek V4.1 SM90a MoE router, combine,
// shared expert, and native FP4 B1 routed expert kernels.

#include "common/keel_deepseek_v41_contract.h"
#include "moe/moe_ops.h"

#include <torch/library.h>
#include <torch/types.h>

namespace keel_deepseek_v41 {

void register_moe_ops(torch::Library& m) {
    m.def(
        "moe_router_topk("
        "Tensor hidden_states, "
        "Tensor gate_weight, "
        "Tensor? e_score_correction_bias=None, "
        "int top_k=6, "
        "bool renormalize=True, "
        "float routed_scaling_factor=1.5, "
        "str scoring_func=\"sqrtsoftplus\", "
        "Tensor? bias_vl=None, "
        "Tensor? image_mask=None) -> (Tensor, Tensor)");
    m.impl("moe_router_topk", torch::kCUDA, &moe_router_topk);

    m.def(
        "moe_router_topk_fp8("
        "Tensor x_fp8, "
        "Tensor x_scale, "
        "Tensor gate_weight, "
        "Tensor? e_score_correction_bias=None, "
        "int top_k=6, "
        "bool renormalize=True, "
        "float routed_scaling_factor=1.5, "
        "str scoring_func=\"sqrtsoftplus\") -> (Tensor, Tensor)");
    m.impl("moe_router_topk_fp8", torch::kCUDA, &moe_router_topk_fp8);

    m.def(
        "moe_combine_add("
        "Tensor routed_out, "
        "Tensor? shared_out=None, "
        "Tensor? out=None, "
        "float routed_scale=1.0, "
        "float shared_scale=1.0, "
        "bool out_fp32=False) -> Tensor");
    m.impl("moe_combine_add", torch::kCUDA, &moe_combine_add);

    m.def(
        "moe_combine_slots("
        "Tensor slots_fp32, "
        "Tensor topk_ids, "
        "Tensor? shared_out=None, "
        "Tensor? out=None, "
        "bool out_fp32=False) -> Tensor");
    m.impl("moe_combine_slots", torch::kCUDA, &moe_combine_slots);

    m.def(
        "moe_shared_mlp_small_t("
        "Tensor x, "
        "Tensor gate_up_weight, "
        "Tensor gate_up_scale, "
        "Tensor down_weight, "
        "Tensor down_scale, "
        "float swiglu_limit=10.0, "
        "Tensor? out=None, "
        "bool out_fp32=False) -> Tensor");
    m.impl("moe_shared_mlp_small_t", torch::kCUDA, &moe_shared_mlp_small_t);

    m.def(
        "moe_shared_mlp_prequant_k128("
        "Tensor x_fp8, "
        "Tensor x_scale, "
        "Tensor gate_up_weight, "
        "Tensor gate_up_scale, "
        "Tensor down_weight, "
        "Tensor down_scale, "
        "float swiglu_limit=10.0, "
        "Tensor? out=None, "
        "bool out_fp32=False) -> Tensor");
    m.impl("moe_shared_mlp_prequant_k128", torch::kCUDA, &moe_shared_mlp_prequant_k128);

    m.def(
        "moe_shared_mlp_gate_up("
        "Tensor x, "
        "Tensor gate_up_weight, "
        "Tensor gate_up_scale, "
        "float swiglu_limit=10.0) -> Tensor");
    m.impl("moe_shared_mlp_gate_up", torch::kCUDA, &moe_shared_mlp_gate_up);

    m.def(
        "moe_shared_mlp_down_combine_slots("
        "Tensor h_bf16, "
        "Tensor down_weight, "
        "Tensor down_scale, "
        "Tensor slots_fp32, "
        "Tensor topk_ids, "
        "Tensor? out=None, "
        "bool out_fp32=False, "
        "bool h_ready_prewait=True) -> Tensor");
    m.impl("moe_shared_mlp_down_combine_slots", torch::kCUDA, &moe_shared_mlp_down_combine_slots);

    // ------------------------------------------------------------------------
    // Canonical Native FP4 B1 MoE Operators
    // ------------------------------------------------------------------------
    m.def(
        "moe_fp4_pack_weights("
        "Tensor w13_weight, "
        "Tensor w13_weight_scale, "
        "Tensor w2_weight, "
        "Tensor w2_weight_scale, "
        "int tp_size) -> (Tensor, Tensor)");
    m.impl("moe_fp4_pack_weights", torch::kCUDA, &moe_fp4_pack_weights);

    m.def("moe_fp4_scratch_bytes(int max_rows) -> int");
    m.impl("moe_fp4_scratch_bytes", &moe_fp4_scratch_bytes);

    m.def("moe_fp4_prepare(int tp_size, int max_rows=512, bool alloc_scratch=True) -> ()");
    m.impl("moe_fp4_prepare", &moe_fp4_prepare);

    m.def(
        "moe_fp4_routed("
        "Tensor hidden_states, "
        "Tensor topk_weights, "
        "Tensor topk_ids, "
        "Tensor b1_w13, "
        "Tensor b1_w2, "
        "int tp_size, "
        "int num_experts, "
        "Tensor? scratch=None, "
        "int reserve_sms=0, "
        "Tensor? prequant_x_fp8=None, "
        "Tensor? prequant_x_scale=None, "
        "bool bf16_slots=False) -> Tensor");
    m.impl("moe_fp4_routed", torch::kCUDA, &moe_fp4_routed);

    m.def(
        "moe_fp4_router_prep("
        "Tensor hidden_states, "
        "Tensor gate_weight, "
        "Tensor? e_score_correction_bias=None, "
        "int top_k=6, "
        "bool renormalize=True, "
        "float routed_scaling_factor=1.5, "
        "str scoring_func=\"sqrtsoftplus\", "
        "Tensor? scratch=None, "
        "Tensor? bias_vl=None, "
        "Tensor? image_mask=None, "
        "Tensor? prequant_x_fp8=None, "
        "Tensor? prequant_x_scale=None) -> (Tensor, Tensor)");
    m.impl("moe_fp4_router_prep", torch::kCUDA, &moe_fp4_router_prep);

    m.def(
        "moe_fp4_routed_prepped("
        "Tensor hidden_states, "
        "Tensor topk_weights, "
        "Tensor topk_ids, "
        "Tensor b1_w13, "
        "Tensor b1_w2, "
        "int tp_size, "
        "int num_experts, "
        "Tensor? scratch=None, "
        "Tensor? shared_out=None, "
        "Tensor? out=None, "
        "bool fused_combine=True, "
        "bool out_fp32=False, "
        "int reserve_sms=0, "
        "Tensor? prequant_x_fp8=None, "
        "Tensor? prequant_x_scale=None, "
        "bool bf16_slots=False) -> Tensor");
    m.impl("moe_fp4_routed_prepped", torch::kCUDA, &moe_fp4_routed_prepped);

    // ------------------------------------------------------------------------
    // Compatibility aliases for older call sites
    // ------------------------------------------------------------------------
    m.def(
        "moe_pack_b1_weights("
        "Tensor w13_weight, Tensor w13_weight_scale, Tensor w2_weight, Tensor w2_weight_scale, int tp_size) -> (Tensor, Tensor)");
    m.impl("moe_pack_b1_weights", torch::kCUDA, &moe_fp4_pack_weights);

    m.def("moe_decode3_b1_scratch_bytes(int max_rows) -> int");
    m.impl("moe_decode3_b1_scratch_bytes", &moe_fp4_scratch_bytes);

    m.def("moe_decode3_b1_prepare(int tp_size, int max_rows=512, bool alloc_scratch=True) -> ()");
    m.impl("moe_decode3_b1_prepare", &moe_fp4_prepare);

    m.def(
        "moe_decode3_b1_routed("
        "Tensor hidden_states, Tensor topk_weights, Tensor topk_ids, Tensor b1_w13, Tensor b1_w2, "
        "int tp_size, int num_experts, Tensor? scratch=None, int reserve_sms=0, "
        "Tensor? prequant_x_fp8=None, Tensor? prequant_x_scale=None, bool bf16_slots=False) -> Tensor");
    m.impl("moe_decode3_b1_routed", torch::kCUDA, &moe_fp4_routed);

    m.def(
        "moe_decode3_b1_router_prep("
        "Tensor hidden_states, Tensor gate_weight, Tensor? e_score_correction_bias=None, "
        "int top_k=6, bool renormalize=True, float routed_scaling_factor=1.5, "
        "str scoring_func=\"sqrtsoftplus\", Tensor? scratch=None, "
        "Tensor? bias_vl=None, Tensor? image_mask=None, "
        "Tensor? prequant_x_fp8=None, Tensor? prequant_x_scale=None) -> (Tensor, Tensor)");
    m.impl("moe_decode3_b1_router_prep", torch::kCUDA, &moe_fp4_router_prep);

    m.def(
        "moe_decode3_b1_routed_prepped("
        "Tensor hidden_states, Tensor topk_weights, Tensor topk_ids, Tensor b1_w13, Tensor b1_w2, "
        "int tp_size, int num_experts, Tensor? scratch=None, Tensor? shared_out=None, "
        "Tensor? out=None, bool fused_combine=True, bool out_fp32=False, int reserve_sms=0, "
        "Tensor? prequant_x_fp8=None, Tensor? prequant_x_scale=None, bool bf16_slots=False) -> Tensor");
    m.impl("moe_decode3_b1_routed_prepped", torch::kCUDA, &moe_fp4_routed_prepped);
}

}  // namespace keel_deepseek_v41
