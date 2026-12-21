// Operator registrations for Keel DeepSeek V4.1 SM90a LM Head & Edge kernel family.

#include "common/keel_deepseek_v41_contract.h"
#include "lm_head/lm_head_ops.h"

#include <torch/library.h>
#include <torch/types.h>

namespace keel_deepseek_v41 {

void register_lm_head_ops(torch::Library& m) {
    m.def("lm_head_prepare() -> ()");
    m.impl("lm_head_prepare", &lm_head_prepare);

    m.def("lm_head_lookup_row_max_ord(Tensor logits) -> Tensor");
    m.impl("lm_head_lookup_row_max_ord", torch::kCUDA, &lm_head_lookup_row_max_ord);

    m.def("lm_head_small_t(Tensor x_norm, Tensor w_head, Tensor? out=None) -> Tensor");
    m.impl("lm_head_small_t", torch::kCUDA, &lm_head_small_t);

    m.def(
        "lm_head_forward(Tensor x_norm, Tensor w_head, Tensor? out=None, "
        "int block_size=0, int active_steps=0, "
        "Tensor? forced_tokens=None, Tensor? any_unforced_row_dev=None, "
        "Tensor? grammar_active=None, Tensor? dynamic_banned_tokens=None, "
        "Tensor? row_requests=None, bool bitmask_per_row=True, int total_vocab=0, "
        "Tensor? banned_bitmask=None, int vocab_begin=0) -> Tensor");
    m.impl("lm_head_forward", torch::kCUDA, &lm_head_forward);

    m.def(
        "lm_head_local_argmax(Tensor x_norm, Tensor w_head, int vocab_begin=0, "
        "Tensor? out_vals=None, Tensor? out_ids=None, Tensor? banned_bitmask=None, "
        "Tensor? grammar_bitmask=None, bool bitmask_is_sharded=True, bool bitmask_per_row=True, "
        "Tensor? grammar_active=None, Tensor? dynamic_banned_tokens=None, Tensor? row_requests=None, "
        "Tensor? forced_tokens=None, Tensor? any_unforced_row_dev=None, int total_vocab=0) -> (Tensor, Tensor)");
    m.impl("lm_head_local_argmax", torch::kCUDA, &lm_head_local_argmax);

    m.def(
        "rmsnorm_lm_head(Tensor x, Tensor norm_weight, float eps, Tensor w_head, "
        "Tensor? out=None, int block_size=0, int active_steps=0, "
        "Tensor? forced_tokens=None, Tensor? any_unforced_row_dev=None, "
        "Tensor? grammar_active=None, Tensor? dynamic_banned_tokens=None, "
        "Tensor? row_requests=None, bool bitmask_per_row=True, int total_vocab=0, "
        "Tensor? banned_bitmask=None, int vocab_begin=0) -> Tensor");
    m.impl("rmsnorm_lm_head", torch::kCUDA, &rmsnorm_lm_head);

    m.def(
        "rmsnorm_quant_fp8(Tensor x, Tensor norm_weight, float eps, "
        "int block_size=0, int active_steps=0, "
        "Tensor? out_fp8=None, Tensor? out_scales=None) -> (Tensor, Tensor)");
    m.impl("rmsnorm_quant_fp8", torch::kCUDA, &rmsnorm_quant_fp8);

    m.def(
        "rmsnorm_lm_head_local_argmax(Tensor x, Tensor norm_weight, float eps, Tensor w_head, "
        "int vocab_begin=0, Tensor? out_vals=None, Tensor? out_ids=None, "
        "int block_size=0, int active_steps=0, Tensor? banned_bitmask=None, "
        "Tensor? grammar_bitmask=None, bool bitmask_is_sharded=True, bool bitmask_per_row=True, "
        "Tensor? grammar_active=None, Tensor? dynamic_banned_tokens=None, Tensor? row_requests=None, "
        "Tensor? forced_tokens=None, Tensor? any_unforced_row_dev=None, int total_vocab=0) -> (Tensor, Tensor)");
    m.impl("rmsnorm_lm_head_local_argmax", torch::kCUDA, &rmsnorm_lm_head_local_argmax);

    m.def(
        "lm_head_sparse_vocab(Tensor x_norm, Tensor w_head, Tensor allowed_local_ids, "
        "Tensor? allowed_count_dev=None, Tensor? out=None, "
        "int block_size=0, int active_steps=0) -> Tensor");
    m.impl("lm_head_sparse_vocab", torch::kCUDA, &lm_head_sparse_vocab);

    m.def(
        "rmsnorm_lm_head_sparse_vocab(Tensor x, Tensor norm_weight, float eps, Tensor w_head, "
        "Tensor allowed_local_ids, Tensor? allowed_count_dev=None, Tensor? out=None, "
        "int block_size=0, int active_steps=0) -> Tensor");
    m.impl("rmsnorm_lm_head_sparse_vocab", torch::kCUDA, &rmsnorm_lm_head_sparse_vocab);

    m.def(
        "lm_head_local_topk_lse(Tensor x_norm, Tensor w_head, int top_k=64, int vocab_begin=0, "
        "Tensor? out_vals=None, Tensor? out_ids=None, Tensor? out_lse_max=None, Tensor? out_lse_sum=None, "
        "Tensor? banned_bitmask=None, Tensor? grammar_bitmask=None, "
        "bool bitmask_is_sharded=True, bool bitmask_per_row=True, "
        "Tensor? grammar_active=None, Tensor? dynamic_banned_tokens=None, Tensor? row_requests=None, "
        "Tensor? forced_tokens=None, Tensor? any_unforced_row_dev=None, int total_vocab=0) -> (Tensor, Tensor, Tensor, Tensor)");
    m.impl("lm_head_local_topk_lse", torch::kCUDA, &lm_head_local_topk_lse);

    m.def(
        "rmsnorm_lm_head_local_topk_lse(Tensor x, Tensor norm_weight, float eps, Tensor w_head, "
        "int top_k=64, int vocab_begin=0, "
        "Tensor? out_vals=None, Tensor? out_ids=None, Tensor? out_lse_max=None, Tensor? out_lse_sum=None, "
        "int block_size=0, int active_steps=0, "
        "Tensor? banned_bitmask=None, Tensor? grammar_bitmask=None, "
        "bool bitmask_is_sharded=True, bool bitmask_per_row=True, "
        "Tensor? grammar_active=None, Tensor? dynamic_banned_tokens=None, Tensor? row_requests=None, "
        "Tensor? forced_tokens=None, Tensor? any_unforced_row_dev=None, int total_vocab=0) -> (Tensor, Tensor, Tensor, Tensor)");
    m.impl("rmsnorm_lm_head_local_topk_lse", torch::kCUDA, &rmsnorm_lm_head_local_topk_lse);

    m.def(
        "engram_dequant_fp8_e8m0_to_bf16(Tensor packed, int head_dim, "
        "Tensor? row_indices=None, Tensor? out=None, int pad_rows=0, int layer_idx=-1) -> Tensor");
    m.impl("engram_dequant_fp8_e8m0_to_bf16", torch::kCUDA, &engram_dequant_fp8_e8m0_to_bf16);

    m.def(
        "draft_seed_norm_rope_quant_insert("
        "Tensor all_kv, Tensor norm_w0, Tensor norm_w1, Tensor norm_w2, float rms_eps, "
        "Tensor positions, Tensor cos_sin_cache, "
        "Tensor swa_ring0, Tensor swa_ring1, Tensor swa_ring2, "
        "Tensor req_slot_ids, Tensor? row_requests=None, Tensor? req_min_write_pos=None, "
        "int ring_cap=256, int ring_stride_bytes=135168) -> ()");
    m.impl("draft_seed_norm_rope_quant_insert", torch::kCUDA, &draft_seed_norm_rope_quant_insert);

    m.def(
        "dspark_rmsnorm_bf16(Tensor x, Tensor norm_weight, float eps=1e-20, "
        "Tensor? out=None) -> Tensor");
    m.impl("dspark_rmsnorm_bf16", torch::kCUDA, &dspark_rmsnorm_bf16);

    m.def(
        "dspark_fp8_linear(Tensor x, Tensor weight, Tensor weight_scale, "
        "Tensor? norm_weight=None, float rms_eps=1e-20) -> Tensor");
    m.impl("dspark_fp8_linear", torch::kCUDA, &dspark_fp8_linear);
}

}  // namespace keel_deepseek_v41
