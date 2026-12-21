#pragma once

// Internal C++ entrypoints for Keel DeepSeek V4.1 SM90a MoE custom operators.

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

#include <cstdint>
#include <string>
#include <tuple>

namespace keel_deepseek_v41 {

std::tuple<at::Tensor, at::Tensor> moe_router_topk(
    const at::Tensor& hidden_states,
    const at::Tensor& gate_weight,
    const c10::optional<at::Tensor>& e_score_correction_bias,
    int64_t top_k,
    bool renormalize,
    double routed_scaling_factor,
    const std::string& scoring_func,
    const c10::optional<at::Tensor>& bias_vl = c10::nullopt,
    const c10::optional<at::Tensor>& image_mask = c10::nullopt);

std::tuple<at::Tensor, at::Tensor> moe_router_topk_fp8(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& gate_weight,
    const c10::optional<at::Tensor>& e_score_correction_bias,
    int64_t top_k,
    bool renormalize,
    double routed_scaling_factor,
    const std::string& scoring_func);

at::Tensor moe_combine_add(
    const at::Tensor& routed_out,
    const c10::optional<at::Tensor>& shared_out,
    const c10::optional<at::Tensor>& out,
    double routed_scale,
    double shared_scale,
    bool out_fp32);

at::Tensor moe_shared_mlp_small_t(
    const at::Tensor& x,
    const at::Tensor& gate_up_weight,
    const at::Tensor& gate_up_scale,
    const at::Tensor& down_weight,
    const at::Tensor& down_scale,
    double swiglu_limit,
    const c10::optional<at::Tensor>& out,
    bool out_fp32);

at::Tensor moe_shared_mlp_prequant_k128(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& gate_up_weight,
    const at::Tensor& gate_up_scale,
    const at::Tensor& down_weight,
    const at::Tensor& down_scale,
    double swiglu_limit,
    const c10::optional<at::Tensor>& out,
    bool out_fp32);

at::Tensor moe_shared_mlp_gate_up(
    const at::Tensor& x,
    const at::Tensor& gate_up_weight,
    const at::Tensor& gate_up_scale,
    double swiglu_limit);

at::Tensor moe_shared_mlp_down_combine_slots(
    const at::Tensor& h_bf16,
    const at::Tensor& down_weight,
    const at::Tensor& down_scale,
    const at::Tensor& slots_fp32,
    const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& out,
    bool out_fp32,
    bool h_ready_prewait);

std::tuple<at::Tensor, at::Tensor> moe_fp4_pack_weights(
    const at::Tensor& w13_weight,
    const at::Tensor& w13_weight_scale,
    const at::Tensor& w2_weight,
    const at::Tensor& w2_weight_scale,
    int64_t tp_size);

int64_t moe_fp4_scratch_bytes(int64_t max_rows);

void moe_fp4_prepare(int64_t tp_size, int64_t max_rows, bool alloc_scratch = true);

at::Tensor moe_fp4_routed(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    const at::Tensor& b1_w13,
    const at::Tensor& b1_w2,
    int64_t tp_size,
    int64_t num_experts,
    const c10::optional<at::Tensor>& scratch = c10::nullopt,
    int64_t reserve_sms = 0,
    const c10::optional<at::Tensor>& prequant_x_fp8 = c10::nullopt,
    const c10::optional<at::Tensor>& prequant_x_scale = c10::nullopt,
    bool bf16_slots = false);

at::Tensor moe_combine_slots(
    const at::Tensor& slots_fp32,
    const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& shared_out,
    const c10::optional<at::Tensor>& out,
    bool out_fp32);

std::tuple<at::Tensor, at::Tensor> moe_fp4_router_prep(
    const at::Tensor& hidden_states,
    const at::Tensor& gate_weight,
    const c10::optional<at::Tensor>& e_score_correction_bias,
    int64_t top_k,
    bool renormalize,
    double routed_scaling_factor,
    const std::string& scoring_func,
    const c10::optional<at::Tensor>& scratch = c10::nullopt,
    const c10::optional<at::Tensor>& bias_vl = c10::nullopt,
    const c10::optional<at::Tensor>& image_mask = c10::nullopt,
    const c10::optional<at::Tensor>& prequant_x_fp8 = c10::nullopt,
    const c10::optional<at::Tensor>& prequant_x_scale = c10::nullopt);

at::Tensor moe_fp4_routed_prepped(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    const at::Tensor& b1_w13,
    const at::Tensor& b1_w2,
    int64_t tp_size,
    int64_t num_experts,
    const c10::optional<at::Tensor>& scratch = c10::nullopt,
    const c10::optional<at::Tensor>& shared_out = c10::nullopt,
    const c10::optional<at::Tensor>& out = c10::nullopt,
    bool fused_combine = true,
    bool out_fp32 = false,
    int64_t reserve_sms = 0,
    const c10::optional<at::Tensor>& prequant_x_fp8 = c10::nullopt,
    const c10::optional<at::Tensor>& prequant_x_scale = c10::nullopt,
    bool bf16_slots = false);

}  // namespace keel_deepseek_v41
