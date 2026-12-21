#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <torch/types.h>

namespace keel_deepseek_v41 {

// Bitmask flags stored in `gather_flags[0]` for `gather_step_workspace_state`.
constexpr int32_t kGatherFlagPageTable = 1 << 0;
constexpr int32_t kGatherFlagReadonlyKv = 1 << 1;
constexpr int32_t kGatherFlagZeroCopyIdxPt = 1 << 2;
constexpr int32_t kGatherFlagZeroCopyMlaPt = 1 << 3;
constexpr int32_t kGatherFlagDependentPos = 1 << 4;
constexpr int32_t kGatherFlagAdaptiveVerify = 1 << 5;
constexpr int32_t kGatherFlagComputeConfMass = 1 << 6;

// Per-request input source codes stored in `input_source_flags[b]`.
constexpr int32_t kInputSourceTokens = 0;
constexpr int32_t kInputSourceLastSampled = 1;
constexpr int32_t kInputSourceDraftBuffer = 2;

// Fused graph-capturable step-state gather kernel.
// Replaces serial `torch.index_select` calls and derives int64 positions,
// safe_slot_idx, persistent GPU page_table rows, compressed idx_slot_mapping,
// and GPU-resident USE_LAST_SAMPLED / USE_DRAFT_BUFFER input tokens in one launch.
void gather_step_workspace_state(
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& positions_i32,
    const torch::Tensor& row_requests,
    const torch::Tensor& query_spans,
    const torch::Tensor& device_rows,
    const torch::Tensor& device_requests,
    const torch::Tensor& gather_flags,
    const std::optional<torch::Tensor>& input_source_flags,
    const std::optional<torch::Tensor>& ws_early_vb,
    const std::optional<torch::Tensor>& ws_early_ve,
    const std::optional<torch::Tensor>& ws_late_vb,
    const std::optional<torch::Tensor>& ws_late_ve,
    const std::optional<torch::Tensor>& ws_draft_vb,
    const std::optional<torch::Tensor>& ws_draft_ve,
    const std::optional<torch::Tensor>& ws_rng_seed,
    const std::optional<torch::Tensor>& ws_rng_counter,
    const std::optional<torch::Tensor>& ws_draft_q_stats,
    const std::optional<torch::Tensor>& ws_last_sampled,
    const std::optional<torch::Tensor>& ws_draft_tokens,
    const std::optional<torch::Tensor>& ws_pt_mla,
    const std::optional<torch::Tensor>& ws_pt_idx,
    const std::optional<torch::Tensor>& ws_pt_counts_mla,
    const std::optional<torch::Tensor>& ws_pt_counts_idx,
    torch::Tensor out_safe_slot_idx,
    torch::Tensor out_positions_i64,
    torch::Tensor out_input_ids,
    const std::optional<torch::Tensor>& out_anchors,
    const std::optional<torch::Tensor>& out_draft_mat,
    const std::optional<torch::Tensor>& out_early_vb,
    const std::optional<torch::Tensor>& out_early_ve,
    const std::optional<torch::Tensor>& out_late_vb,
    const std::optional<torch::Tensor>& out_late_ve,
    const std::optional<torch::Tensor>& out_draft_vb,
    const std::optional<torch::Tensor>& out_draft_ve,
    const std::optional<torch::Tensor>& out_rng_seed,
    const std::optional<torch::Tensor>& out_rng_counter,
    const std::optional<torch::Tensor>& out_q_stats,
    const std::optional<torch::Tensor>& out_page_table,
    const std::optional<torch::Tensor>& out_page_counts,
    const std::optional<torch::Tensor>& out_idx_map_1,
    int64_t cr1,
    const std::optional<torch::Tensor>& out_idx_map_2,
    int64_t cr2,
    int64_t page_tokens,
    const std::optional<torch::Tensor>& out_page_table_idx = std::nullopt,
    const std::optional<torch::Tensor>& out_page_counts_idx = std::nullopt,
    const std::optional<torch::Tensor>& out_causal_lim_1 = std::nullopt,
    const std::optional<torch::Tensor>& out_causal_lim_2 = std::nullopt,
    int64_t sentinel_req = -1,
    const std::optional<torch::Tensor>& out_committed_tokens = std::nullopt,
    const std::optional<torch::Tensor>& out_seq_lens = std::nullopt,
    const std::optional<torch::Tensor>& out_anchor_positions = std::nullopt,
    int64_t vocab_size = 0,
    const std::optional<torch::Tensor>& out_new_ends = std::nullopt,
    const std::optional<torch::Tensor>& out_comp_seq_lens_c1 = std::nullopt,
    const std::optional<torch::Tensor>& out_comp_seq_lens_c2 = std::nullopt);

// Single-launch batched reset for N workspace slots (SWA valid ranges, lookback,
// spec buffers, RNG, C2 pending + scratch state, and optional persistent page tables).
void reset_slots_batch(
    const torch::Tensor& slot_ids,
    int64_t valid_start,
    torch::Tensor swa_early_vb,
    torch::Tensor swa_early_ve,
    torch::Tensor swa_late_vb,
    torch::Tensor swa_late_ve,
    torch::Tensor swa_draft_vb,
    torch::Tensor swa_draft_ve,
    torch::Tensor engram_lookback,
    torch::Tensor last_sampled_tokens,
    torch::Tensor draft_tokens,
    torch::Tensor draft_q_stats,
    torch::Tensor rng_seed,
    torch::Tensor rng_counter,
    const std::optional<torch::Tensor>& init_rng_seeds,
    const std::optional<torch::Tensor>& c2_lat_ptrs_u64,
    const std::optional<torch::Tensor>& c2_gate_ptrs_u64,
    const std::optional<torch::Tensor>& c2_pos_ptrs_u64,
    const std::optional<torch::Tensor>& c2_slat_ptrs_u64,
    const std::optional<torch::Tensor>& c2_sgate_ptrs_u64,
    const std::optional<torch::Tensor>& c2_spos_ptrs_u64,
    int64_t c2_head_dim,
    const std::optional<torch::Tensor>& slot_pt_mla,
    const std::optional<torch::Tensor>& slot_pt_idx,
    const std::optional<torch::Tensor>& slot_pt_counts_mla,
    const std::optional<torch::Tensor>& slot_pt_counts_idx,
    bool reset_page_tables,
    const std::optional<torch::Tensor>& ws_confidence_probs = std::nullopt);

// Fused GPU handoff save for header + per-layer valid bounds + C2 pending + lookback.
void handoff_save_meta_c2(
    int64_t slot,
    int64_t position,
    int64_t num_swa_layers,
    int64_t early_cut_layer,
    int64_t num_hidden_layers,
    int64_t header_offset,
    int64_t c2_offset,
    int64_t c2_layer_bytes,
    int64_t c2_head_dim,
    int64_t lookback_offset,
    const torch::Tensor& swa_early_vb,
    const torch::Tensor& swa_early_ve,
    const torch::Tensor& swa_late_vb,
    const torch::Tensor& swa_late_ve,
    const torch::Tensor& swa_draft_vb,
    const torch::Tensor& swa_draft_ve,
    const torch::Tensor& rng_counter,
    const torch::Tensor& engram_lookback,
    const std::optional<torch::Tensor>& c2_lat_ptrs_u64,
    const std::optional<torch::Tensor>& c2_gate_ptrs_u64,
    const std::optional<torch::Tensor>& c2_pos_ptrs_u64,
    torch::Tensor dst_snapshot,
    torch::Tensor out_layer_beg,
    torch::Tensor out_layer_end);

// Fused GPU handoff load for header + per-layer valid bounds + C2 pending + lookback.
void handoff_load_meta_c2(
    int64_t slot,
    int64_t position,
    int64_t num_swa_layers,
    int64_t early_cut_layer,
    int64_t num_hidden_layers,
    int64_t header_offset,
    int64_t c2_offset,
    int64_t c2_layer_bytes,
    int64_t c2_head_dim,
    int64_t lookback_offset,
    int64_t prev_count,
    int64_t prev0,
    int64_t prev1,
    int64_t prev2,
    const torch::Tensor& src_snapshot,
    torch::Tensor swa_early_vb,
    torch::Tensor swa_early_ve,
    torch::Tensor swa_late_vb,
    torch::Tensor swa_late_ve,
    torch::Tensor swa_draft_vb,
    torch::Tensor swa_draft_ve,
    torch::Tensor rng_counter,
    torch::Tensor engram_lookback,
    const std::optional<torch::Tensor>& c2_lat_ptrs_u64,
    const std::optional<torch::Tensor>& c2_gate_ptrs_u64,
    const std::optional<torch::Tensor>& c2_pos_ptrs_u64,
    const std::optional<torch::Tensor>& c2_spos_ptrs_u64,
    torch::Tensor out_layer_beg,
    torch::Tensor out_layer_end);

// Fused 1-block cross-request frontier restore for per-group clipped SWA bounds,
// verified C2 pending state (or atomic clear), new-request Engram lookback, and
// 43-layer valid bounds for immediate chaining into swa_snapshot_unpack.
// Never mutates rng_counter or src_snapshot.
void frontier_load_meta_c2(
    int64_t slot,
    int64_t early_beg,
    int64_t early_end,
    int64_t late_beg,
    int64_t late_end,
    int64_t draft_beg,
    int64_t draft_end,
    int64_t num_swa_layers,
    int64_t early_cut_layer,
    int64_t num_hidden_layers,
    int64_t header_offset,
    int64_t c2_offset,
    int64_t c2_layer_bytes,
    int64_t c2_head_dim,
    bool copy_c2_pending,
    int64_t expected_c2_pos,
    int64_t prev_count,
    int64_t prev0,
    int64_t prev1,
    int64_t prev2,
    const torch::Tensor& src_snapshot,
    torch::Tensor swa_early_vb,
    torch::Tensor swa_early_ve,
    torch::Tensor swa_late_vb,
    torch::Tensor swa_late_ve,
    torch::Tensor swa_draft_vb,
    torch::Tensor swa_draft_ve,
    torch::Tensor engram_lookback,
    const std::optional<torch::Tensor>& c2_lat_ptrs_u64,
    const std::optional<torch::Tensor>& c2_gate_ptrs_u64,
    const std::optional<torch::Tensor>& c2_pos_ptrs_u64,
    const std::optional<torch::Tensor>& c2_spos_ptrs_u64,
    torch::Tensor out_layer_beg,
    torch::Tensor out_layer_end);

// Compute per-position DSpark draft acceptance probabilities
// p_{b,j} = sigmoid(dot(head_hidden[b, j], w_h) + dot(markov_w1[prev_tok], w_m) + bias)
// directly into workspace slot storage with deterministic cross-TP reduction order.
void compute_draft_confidence(
    const torch::Tensor& head_hidden,
    const torch::Tensor& markov_w1,
    const torch::Tensor& conf_weight,
    const std::optional<torch::Tensor>& conf_bias,
    const torch::Tensor& anchors,
    const torch::Tensor& draft_tokens,
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& device_req_count,
    torch::Tensor ws_confidence_probs,
    int64_t head_stride,
    int64_t active_steps,
    bool with_markov = true);

// Single-CTA GPU-side survival-mass prefix-closed budget allocator for ragged SpecVerify.
// No-op when (gather_flags[0] & kGatherFlagAdaptiveVerify) == 0.
void compute_adaptive_verify_plan(
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& device_requests,
    const torch::Tensor& gather_flags,
    const torch::Tensor& ws_confidence_probs,
    const torch::Tensor& committed_tokens,
    const torch::Tensor& row_budget_dev,
    const torch::Tensor& min_survival_dev,
    torch::Tensor query_spans,
    torch::Tensor row_requests,
    torch::Tensor positions_i32,
    torch::Tensor device_rows,
    torch::Tensor seq_lens,
    torch::Tensor new_ends,
    torch::Tensor query_start_loc,
    const std::optional<torch::Tensor>& comp_seq_lens_c1,
    const std::optional<torch::Tensor>& comp_seq_lens_c2,
    const std::optional<torch::Tensor>& engram_src_row_map,
    const std::optional<torch::Tensor>& out_selected_k,
    int64_t sentinel_req,
    const std::optional<torch::Tensor>& input_source_flags = std::nullopt,
    const std::optional<torch::Tensor>& out_conf_mass = std::nullopt,
    const std::optional<torch::Tensor>& ws_draft_ve = std::nullopt);

// Lightweight GPU Verify Commit helper that shifts the newly committed `1 + accepted_counts[b]`
// tokens (`input_ids[row0 .. row0 + a]`, i.e., `[anchor, draft_0, ..., draft_{a-1}]`) directly
// into `engram_lookback[slot, 0..depth-1]` in canonical right-aligned chronological order.
// Keeps device-side `engram_lookback` bit-exact across consecutive Depth-2 FusedSpec steps
// without waiting for Host D2H.
void commit_verify_engram_lookback(
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& query_spans,
    const torch::Tensor& input_ids,
    const torch::Tensor& accepted_counts,
    torch::Tensor engram_lookback,
    const std::optional<torch::Tensor>& device_req_count = std::nullopt,
    const std::optional<torch::Tensor>& ready_flags_pin = std::nullopt,
    const std::optional<torch::Tensor>& target_seq_dev = std::nullopt);

// ---------------------------------------------------------------------------
// CPU pinned host packers (registered on torch::kCPU)

void write_slot_pages_pinned(
    torch::Tensor pin_row,
    int64_t first_page,
    torch::IntArrayRef pages);

void pack_decode_pinned(
    torch::Tensor pin_i32,
    const std::optional<torch::Tensor>& pin_f32,
    torch::IntArrayRef member_slots,
    torch::IntArrayRef member_positions,
    torch::IntArrayRef flat_tokens,
    torch::ArrayRef<double> temperatures,
    torch::IntArrayRef input_source_flags,
    torch::IntArrayRef unique_crs,
    int64_t req_cap,
    int64_t row_cap,
    int64_t sentinel_req,
    int64_t gather_flags,
    torch::IntArrayRef page_counts);

void pack_verify_pinned(
    torch::Tensor pin_i32,
    const std::optional<torch::Tensor>& pin_f32,
    torch::IntArrayRef member_slots,
    torch::IntArrayRef member_positions,
    torch::IntArrayRef flat_tokens,
    torch::IntArrayRef member_qlens,
    torch::ArrayRef<double> temperatures,
    torch::ArrayRef<double> draft_temperatures,
    torch::IntArrayRef input_source_flags,
    torch::IntArrayRef unique_crs,
    int64_t block_size,
    int64_t req_cap,
    int64_t row_cap,
    int64_t sentinel_req,
    int64_t gather_flags,
    torch::IntArrayRef page_counts,
    bool pack_f32);

void pack_mtp_pinned(
    torch::Tensor pin_i32,
    const std::optional<torch::Tensor>& pin_f32,
    torch::IntArrayRef member_slots,
    torch::IntArrayRef member_positions,
    torch::IntArrayRef anchor_tokens,
    torch::IntArrayRef flat_ids,
    torch::ArrayRef<double> temperatures,
    torch::ArrayRef<double> draft_temperatures,
    torch::IntArrayRef input_source_flags,
    int64_t noise_token_id,
    int64_t block_size,
    int64_t req_cap,
    int64_t row_cap,
    int64_t sentinel_req,
    bool pack_f32,
    int64_t gather_flags = 0);

std::vector<int64_t> pack_prefill_pinned(
    torch::Tensor pin_i32,
    torch::Tensor pin_i64,
    torch::IntArrayRef member_slots,
    torch::IntArrayRef member_positions,
    torch::IntArrayRef member_qlens,
    torch::IntArrayRef flat_tokens,
    torch::IntArrayRef cached_tokens,
    torch::IntArrayRef unique_crs,
    int64_t page_tokens,
    int64_t tile_rows,
    int64_t num_decodes,
    bool is_mixed,
    bool include_input_ids,
    const std::optional<torch::Tensor>& pin_slot_pt_idx,
    torch::IntArrayRef slot_pt_idx_lens);

// Single-CTA fused pre-graph reset for grammar verify/active scalar and row buffers.
void reset_grammar_verify_state(
    const std::optional<torch::Tensor>& grammar_active,
    const std::optional<torch::Tensor>& forced_tokens,
    const std::optional<torch::Tensor>& any_unforced_row,
    int64_t any_unforced_val,
    const std::optional<torch::Tensor>& any_grammar_active,
    int64_t active_val,
    const std::optional<torch::Tensor>& stage_active,
    const std::optional<torch::Tensor>& stage_count,
    bool clear_stage_count,
    const std::optional<torch::Tensor>& expected_seq,
    int64_t seq_val,
    bool write_seq);

void cuda_copy_and_record(
    torch::Tensor dst,
    torch::Tensor src,
    int64_t event_ptr = 0);

// Fused single-request Verify pinned metadata pack + async H2D copy + event record.
void pack_verify_b1_and_copy(
    torch::Tensor dst_meta,
    torch::Tensor src_meta_pin,
    torch::Tensor pin_i32,
    const std::optional<torch::Tensor>& pin_f32,
    int64_t h2d_event_ptr,
    int64_t slot,
    int64_t pos0,
    int64_t qlen,
    double temperature,
    double draft_temperature,
    int64_t input_source_flag,
    torch::IntArrayRef flat_tokens,
    torch::IntArrayRef unique_crs,
    int64_t block_size,
    int64_t req_cap,
    int64_t row_cap,
    int64_t sentinel_req,
    int64_t gather_flags,
    int64_t page_count,
    bool pack_f32,
    int64_t row_budget,
    double min_survival);

}  // namespace keel_deepseek_v41
