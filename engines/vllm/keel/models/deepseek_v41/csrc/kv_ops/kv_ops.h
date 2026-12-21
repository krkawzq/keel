#pragma once

#include <cstdint>
#include <optional>
#include <torch/types.h>

namespace keel_deepseek_v41 {

// Apply RoPE to kv (and optionally in-place to q), quantize kv to MXFP8
// (32-dim groups, UE8M0 scales), and insert into planar SWA rings.
// When `req_min_write_pos` is provided (`[B]` int32), rows with
// `pos < req_min_write_pos[req]` skip the ring store so arbitrary-length
// tail-only DraftSeed passes never alias on `pos % ring_cap`.
void swa_rope_quant_insert(
    const torch::Tensor& kv,
    const std::optional<torch::Tensor>& q,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    torch::Tensor swa_rings,
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& row_requests,
    int64_t ring_cap,
    int64_t ring_stride_bytes,
    const std::optional<torch::Tensor>& req_min_write_pos = std::nullopt);

// Commit the last min(row_count, 128) planar SWA rows per request from
// prefill staging rings into persistent per-slot SWA rings.
void swa_prefill_commit(
    const torch::Tensor& staging_rings,
    torch::Tensor dst_rings,
    const torch::Tensor& dst_slot_ids,
    const torch::Tensor& query_spans,
    int64_t staging_cap,
    int64_t staging_stride_bytes,
    int64_t dst_cap,
    int64_t dst_stride_bytes);

// C1/C2 compression, RMSNorm, unrotated BF16 latent emission, RoPE, and
// B1-packed planar NVFP4 long-range KV cache insertion.
// When `req_cached_tokens` is provided (`[B]` int32), rows with
// `pos < req_cached_tokens[req]` skip the physical page store (`kSkipPrefixWrite`)
// to protect sealed prefix-cache pages.
void compress_norm_b1_insert(
    int64_t compress_ratio,
    const torch::Tensor& kv_score,
    const torch::Tensor& norm_weight,
    double rms_eps,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& query_spans,
    const torch::Tensor& row_requests,
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& page_table,
    int64_t tokens_per_page,
    torch::Tensor latent_cache,
    int64_t latent_page_stride_bytes,
    const std::optional<torch::Tensor>& c2_pending_in_latent,
    const std::optional<torch::Tensor>& c2_pending_in_gate,
    const std::optional<torch::Tensor>& c2_pending_in_pos,
    const std::optional<torch::Tensor>& c2_pending_out_latent,
    const std::optional<torch::Tensor>& c2_pending_out_gate,
    const std::optional<torch::Tensor>& c2_pending_out_pos,
    const std::optional<torch::Tensor>& c2_ckpt_latent,
    const std::optional<torch::Tensor>& c2_ckpt_gate,
    const std::optional<torch::Tensor>& c2_ckpt_pos,
    torch::Tensor latent_out_bf16,
    const std::optional<torch::Tensor>& req_cached_tokens = std::nullopt,
    bool page_table_indexed_by_slot = false);

// Pack one slot's active planar SWA rings across all layers into a compact
// `compact_cap`-row-per-layer snapshot region (indexed by `pos % compact_cap`)
// in a single kernel launch, decoupled from `ring_cap`.
void swa_snapshot_pack(
    const torch::Tensor& ring_ptrs_u64,
    const torch::Tensor& layer_valid_begin,
    const torch::Tensor& layer_valid_end,
    int64_t slot,
    int64_t ring_cap,
    int64_t ring_stride_bytes,
    torch::Tensor snapshot_swa_region,
    int64_t compact_cap,
    int64_t compact_layer_stride_bytes);

// Unpack a compact `compact_cap`-row-per-layer snapshot region back into one
// slot's planar SWA rings across all layers in a single kernel launch.
void swa_snapshot_unpack(
    const torch::Tensor& snapshot_swa_region,
    int64_t compact_cap,
    int64_t compact_layer_stride_bytes,
    const torch::Tensor& ring_ptrs_u64,
    const torch::Tensor& layer_valid_begin,
    const torch::Tensor& layer_valid_end,
    int64_t slot,
    int64_t ring_cap,
    int64_t ring_stride_bytes);

// Commit non-aliasing C2 pending scratch slots into authoritative pending state.
void commit_c2_pending(
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& src_latent,
    const torch::Tensor& src_gate,
    const torch::Tensor& src_pos,
    torch::Tensor dst_latent,
    torch::Tensor dst_gate,
    torch::Tensor dst_pos);

// Commit per-request C2 pending state from Verify row checkpoints at
// query_spans[b, 0] + accepted_counts[b] into authoritative pending state.
void commit_verify_c2_pending(
    const torch::Tensor& accepted_counts,
    const torch::Tensor& query_spans,
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& c2_ckpt_latent,
    const torch::Tensor& c2_ckpt_gate,
    const torch::Tensor& c2_ckpt_pos,
    torch::Tensor c2_dst_latent,
    torch::Tensor c2_dst_gate,
    torch::Tensor c2_dst_pos,
    const std::optional<torch::Tensor>& next_tokens = std::nullopt);

// Advance per-slot SWA valid ranges [valid_begin, valid_end) directly on GPU
// for up to 3 layer groups (early, late, draft) in one kernel launch, optionally
// computing new_end = first_pos + 1 + accepted_counts[b] and scattering per-slot
// rng_counter / last_sampled_tokens without host syncs.
void advance_swa_ranges_batch(
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& first_positions,
    const torch::Tensor& new_ends,
    torch::Tensor valid_begin,
    torch::Tensor valid_end,
    int64_t sliding_window,
    const std::optional<torch::Tensor>& device_req_count = std::nullopt,
    const std::optional<torch::Tensor>& valid_begin_2 = std::nullopt,
    const std::optional<torch::Tensor>& valid_end_2 = std::nullopt,
    const std::optional<torch::Tensor>& valid_begin_3 = std::nullopt,
    const std::optional<torch::Tensor>& valid_end_3 = std::nullopt,
    const std::optional<torch::Tensor>& accepted_counts = std::nullopt,
    const std::optional<torch::Tensor>& rng_counter_src = std::nullopt,
    const std::optional<torch::Tensor>& rng_counter_dst = std::nullopt,
    const std::optional<torch::Tensor>& last_tokens_src = std::nullopt,
    const std::optional<torch::Tensor>& last_tokens_dst = std::nullopt,
    const std::optional<torch::Tensor>& verify_base = std::nullopt);

}  // namespace keel_deepseek_v41
