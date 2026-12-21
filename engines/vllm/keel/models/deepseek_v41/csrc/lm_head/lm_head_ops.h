#pragma once

// Internal C++ entrypoints for Keel DeepSeek V4.1 SM90a LM Head & Edge kernel family:
// - Wide-T (T = 1..1280+) TMA + SS-WGMMA persistent + small-T streaming FP32 LM Head
// - Fused LM Head + Local Greedy Argmax (skips [T, W] FP32 logit writeback)
// - PDL-pipelined Final RMSNorm + LM Head (full logits & fused local greedy argmax)
// - Strided (block_size, active_steps) zero-copy trim_lm row selection
// - Fused Engram FP8+E8M0 -> BF16 dequantization with optional GPU gather & zero-padding
// - Fused 3-layer DSpark DraftSeed (RMSNorm + RoPE + MXFP8 quant + planar SWA ring insert)
// - SM90a DSpark RMSNorm and small-T FP8 linear projection kernels

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <tuple>

namespace keel_deepseek_v41 {

void lm_head_prepare();

// Side-channel lookup / invalidation for per-row finite max ordered keys produced
// by full-logits lm_head_forward / rmsnorm_lm_head / lm_head_small_t.
const std::uint32_t* lookup_lm_head_row_max_ord(
    int device,
    cudaStream_t stream,
    const at::Tensor& logits);

void invalidate_lm_head_row_max_ord(
    int device,
    cudaStream_t stream,
    const void* logits_ptr,
    std::size_t byte_len = 0);

// Invalidates overlapping cached row-max entries for `logits` and registers its
// storage as capture-written when invoked during CUDA Graph capture.
void invalidate_lm_head_row_max_ord_for_tensor(
    int device,
    cudaStream_t stream,
    const at::Tensor& logits);

// Inspection helper returning a cloned [T] int32 tensor of ordered_score keys on cache hit,
// or an empty int32 tensor on cache miss.
at::Tensor lm_head_lookup_row_max_ord(const at::Tensor& logits);

at::Tensor lm_head_small_t(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    const c10::optional<at::Tensor>& out);

at::Tensor lm_head_forward(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    const c10::optional<at::Tensor>& out,
    std::int64_t block_size = 0,
    std::int64_t active_steps = 0,
    const c10::optional<at::Tensor>& forced_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& any_unforced_row_dev = c10::nullopt,
    const c10::optional<at::Tensor>& grammar_active = c10::nullopt,
    const c10::optional<at::Tensor>& dynamic_banned_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& row_requests = c10::nullopt,
    bool bitmask_per_row = true,
    std::int64_t total_vocab = 0,
    const c10::optional<at::Tensor>& banned_bitmask = c10::nullopt,
    std::int64_t vocab_begin = 0);

std::tuple<at::Tensor, at::Tensor> lm_head_local_argmax(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    std::int64_t vocab_begin,
    const c10::optional<at::Tensor>& out_vals,
    const c10::optional<at::Tensor>& out_ids,
    const c10::optional<at::Tensor>& banned_bitmask = c10::nullopt,
    const c10::optional<at::Tensor>& grammar_bitmask = c10::nullopt,
    bool bitmask_is_sharded = true,
    bool bitmask_per_row = true,
    const c10::optional<at::Tensor>& grammar_active = c10::nullopt,
    const c10::optional<at::Tensor>& dynamic_banned_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& row_requests = c10::nullopt,
    const c10::optional<at::Tensor>& forced_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& any_unforced_row_dev = c10::nullopt,
    std::int64_t total_vocab = 0);

at::Tensor rmsnorm_lm_head(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const at::Tensor& w_head,
    const c10::optional<at::Tensor>& out,
    std::int64_t block_size = 0,
    std::int64_t active_steps = 0,
    const c10::optional<at::Tensor>& forced_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& any_unforced_row_dev = c10::nullopt,
    const c10::optional<at::Tensor>& grammar_active = c10::nullopt,
    const c10::optional<at::Tensor>& dynamic_banned_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& row_requests = c10::nullopt,
    bool bitmask_per_row = true,
    std::int64_t total_vocab = 0,
    const c10::optional<at::Tensor>& banned_bitmask = c10::nullopt,
    std::int64_t vocab_begin = 0);

std::tuple<at::Tensor, at::Tensor> rmsnorm_quant_fp8(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    std::int64_t block_size = 0,
    std::int64_t active_steps = 0,
    const c10::optional<at::Tensor>& out_fp8 = c10::nullopt,
    const c10::optional<at::Tensor>& out_scales = c10::nullopt);

std::tuple<at::Tensor, at::Tensor> rmsnorm_lm_head_local_argmax(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const at::Tensor& w_head,
    std::int64_t vocab_begin,
    const c10::optional<at::Tensor>& out_vals,
    const c10::optional<at::Tensor>& out_ids,
    std::int64_t block_size = 0,
    std::int64_t active_steps = 0,
    const c10::optional<at::Tensor>& banned_bitmask = c10::nullopt,
    const c10::optional<at::Tensor>& grammar_bitmask = c10::nullopt,
    bool bitmask_is_sharded = true,
    bool bitmask_per_row = true,
    const c10::optional<at::Tensor>& grammar_active = c10::nullopt,
    const c10::optional<at::Tensor>& dynamic_banned_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& row_requests = c10::nullopt,
    const c10::optional<at::Tensor>& forced_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& any_unforced_row_dev = c10::nullopt,
    std::int64_t total_vocab = 0);

at::Tensor lm_head_sparse_vocab(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    const at::Tensor& allowed_local_ids,
    const c10::optional<at::Tensor>& allowed_count_dev = c10::nullopt,
    const c10::optional<at::Tensor>& out = c10::nullopt,
    std::int64_t block_size = 0,
    std::int64_t active_steps = 0);

at::Tensor rmsnorm_lm_head_sparse_vocab(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const at::Tensor& w_head,
    const at::Tensor& allowed_local_ids,
    const c10::optional<at::Tensor>& allowed_count_dev = c10::nullopt,
    const c10::optional<at::Tensor>& out = c10::nullopt,
    std::int64_t block_size = 0,
    std::int64_t active_steps = 0);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> lm_head_local_topk_lse(
    const at::Tensor& x_norm,
    const at::Tensor& w_head,
    std::int64_t top_k,
    std::int64_t vocab_begin = 0,
    const c10::optional<at::Tensor>& out_vals = c10::nullopt,
    const c10::optional<at::Tensor>& out_ids = c10::nullopt,
    const c10::optional<at::Tensor>& out_lse_max = c10::nullopt,
    const c10::optional<at::Tensor>& out_lse_sum = c10::nullopt,
    const c10::optional<at::Tensor>& banned_bitmask = c10::nullopt,
    const c10::optional<at::Tensor>& grammar_bitmask = c10::nullopt,
    bool bitmask_is_sharded = true,
    bool bitmask_per_row = true,
    const c10::optional<at::Tensor>& grammar_active = c10::nullopt,
    const c10::optional<at::Tensor>& dynamic_banned_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& row_requests = c10::nullopt,
    const c10::optional<at::Tensor>& forced_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& any_unforced_row_dev = c10::nullopt,
    std::int64_t total_vocab = 0);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> rmsnorm_lm_head_local_topk_lse(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const at::Tensor& w_head,
    std::int64_t top_k,
    std::int64_t vocab_begin = 0,
    const c10::optional<at::Tensor>& out_vals = c10::nullopt,
    const c10::optional<at::Tensor>& out_ids = c10::nullopt,
    const c10::optional<at::Tensor>& out_lse_max = c10::nullopt,
    const c10::optional<at::Tensor>& out_lse_sum = c10::nullopt,
    std::int64_t block_size = 0,
    std::int64_t active_steps = 0,
    const c10::optional<at::Tensor>& banned_bitmask = c10::nullopt,
    const c10::optional<at::Tensor>& grammar_bitmask = c10::nullopt,
    bool bitmask_is_sharded = true,
    bool bitmask_per_row = true,
    const c10::optional<at::Tensor>& grammar_active = c10::nullopt,
    const c10::optional<at::Tensor>& dynamic_banned_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& row_requests = c10::nullopt,
    const c10::optional<at::Tensor>& forced_tokens = c10::nullopt,
    const c10::optional<at::Tensor>& any_unforced_row_dev = c10::nullopt,
    std::int64_t total_vocab = 0);

at::Tensor engram_dequant_fp8_e8m0_to_bf16(
    const at::Tensor& packed,
    std::int64_t head_dim,
    const c10::optional<at::Tensor>& row_indices,
    const c10::optional<at::Tensor>& out,
    std::int64_t pad_rows,
    std::int64_t layer_idx = -1);

void draft_seed_norm_rope_quant_insert(
    const at::Tensor& all_kv,
    const at::Tensor& norm_w0,
    const at::Tensor& norm_w1,
    const at::Tensor& norm_w2,
    double rms_eps,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& swa_ring0,
    const at::Tensor& swa_ring1,
    const at::Tensor& swa_ring2,
    const at::Tensor& req_slot_ids,
    const c10::optional<at::Tensor>& row_requests,
    const c10::optional<at::Tensor>& req_min_write_pos,
    std::int64_t ring_cap,
    std::int64_t ring_stride_bytes);

at::Tensor dspark_rmsnorm_bf16(
    const at::Tensor& x,
    const at::Tensor& norm_weight,
    double eps,
    const c10::optional<at::Tensor>& out);

at::Tensor dspark_fp8_linear(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& norm_weight,
    double rms_eps);

}  // namespace keel_deepseek_v41
