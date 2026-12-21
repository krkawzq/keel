// Operator registrations for Keel DeepSeek V4.1 KV write and commit kernels.

#include "common/keel_deepseek_v41_contract.h"
#include "kv_ops/kv_ops.h"
#include "kv_ops/step_state_ops.h"

#include <torch/library.h>

#include <optional>
#include <tuple>

namespace keel_deepseek_v41 {

void pack_verify_sampling_controls_pinned(
    const std::optional<torch::Tensor>& pin_top_k,
    const std::optional<torch::Tensor>& pin_f32,
    const std::optional<torch::Tensor>& pin_controls_i32,
    torch::IntArrayRef top_k,
    torch::ArrayRef<double> top_p,
    torch::ArrayRef<double> min_p,
    torch::IntArrayRef dynamic_banned_flat,
    torch::IntArrayRef dynamic_banned_counts,
    torch::IntArrayRef trigger_guard,
    int64_t num_reqs,
    int64_t req_cap);

#if defined(KEEL_DEEPSEEK_V41_ENABLE_MHC) && defined(KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ)
namespace mhc {
std::tuple<at::Tensor, at::Tensor> mhc_attn_k5_from_fp8_swa_op(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    at::Tensor swa_rings,
    const at::Tensor& req_slot_ids,
    const at::Tensor& row_requests,
    int64_t ring_cap,
    int64_t ring_stride_bytes,
    const std::optional<at::Tensor>& req_min_write_pos,
    const std::optional<at::Tensor>& req_ring_byte_offsets,
    const std::optional<at::Tensor>& req_ring_caps);
std::tuple<at::Tensor, at::Tensor> mhc_attn_k5_small_t_swa_op(
    const at::Tensor& hidden_states,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps,
    bool act_blk128,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    at::Tensor swa_rings,
    const at::Tensor& req_slot_ids,
    const at::Tensor& row_requests,
    int64_t ring_cap,
    int64_t ring_stride_bytes,
    const std::optional<at::Tensor>& req_min_write_pos,
    const std::optional<at::Tensor>& req_ring_byte_offsets,
    const std::optional<at::Tensor>& req_ring_caps);
}  // namespace mhc
#endif

void register_kv_ops(torch::Library& m) {
#if defined(KEEL_DEEPSEEK_V41_ENABLE_MHC) && defined(KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ)
    m.def(
        "mhc_attn_k5_from_fp8_swa("
        "Tensor x_fp8, Tensor x_scale, Tensor weight, Tensor weight_scale, "
        "Tensor q_norm_weight, Tensor kv_norm_weight, float rms_eps, "
        "Tensor positions, Tensor cos_sin_cache, Tensor(a!) swa_rings, "
        "Tensor req_slot_ids, Tensor row_requests, "
        "int ring_cap, int ring_stride_bytes, Tensor? req_min_write_pos=None, "
        "Tensor? req_ring_byte_offsets=None, Tensor? req_ring_caps=None) -> (Tensor, Tensor)");
    m.impl("mhc_attn_k5_from_fp8_swa", torch::kCUDA, &mhc::mhc_attn_k5_from_fp8_swa_op);
    m.def(
        "mhc_attn_k5_small_t_swa("
        "Tensor hidden_states, Tensor weight, Tensor weight_scale, "
        "Tensor q_norm_weight, Tensor kv_norm_weight, float rms_eps, bool act_blk128, "
        "Tensor positions, Tensor cos_sin_cache, Tensor(a!) swa_rings, "
        "Tensor req_slot_ids, Tensor row_requests, "
        "int ring_cap, int ring_stride_bytes, Tensor? req_min_write_pos=None, "
        "Tensor? req_ring_byte_offsets=None, Tensor? req_ring_caps=None) -> (Tensor, Tensor)");
    m.impl("mhc_attn_k5_small_t_swa", torch::kCUDA, &mhc::mhc_attn_k5_small_t_swa_op);
#endif
    m.def(
        "swa_rope_quant_insert("
        "Tensor kv, Tensor? q, Tensor positions, Tensor cos_sin_cache, "
        "Tensor swa_rings, Tensor req_slot_ids, Tensor row_requests, "
        "int ring_cap, int ring_stride_bytes, Tensor? req_min_write_pos=None) -> ()");
    m.impl("swa_rope_quant_insert", torch::kCUDA, &swa_rope_quant_insert);

    m.def(
        "swa_prefill_commit("
        "Tensor staging_rings, Tensor dst_rings, Tensor dst_slot_ids, "
        "Tensor query_spans, int staging_cap, int staging_stride_bytes, "
        "int dst_cap, int dst_stride_bytes) -> ()");
    m.impl("swa_prefill_commit", torch::kCUDA, &swa_prefill_commit);

    m.def(
        "compress_norm_b1_insert("
        "int compress_ratio, Tensor kv_score, Tensor norm_weight, float rms_eps, "
        "Tensor positions, Tensor cos_sin_cache, Tensor query_spans, "
        "Tensor row_requests, Tensor req_slot_ids, Tensor page_table, "
        "int tokens_per_page, Tensor latent_cache, int latent_page_stride_bytes, "
        "Tensor? c2_pending_in_latent, Tensor? c2_pending_in_gate, Tensor? c2_pending_in_pos, "
        "Tensor? c2_pending_out_latent, Tensor? c2_pending_out_gate, Tensor? c2_pending_out_pos, "
        "Tensor? c2_ckpt_latent, Tensor? c2_ckpt_gate, Tensor? c2_ckpt_pos, "
        "Tensor latent_out_bf16, Tensor? req_cached_tokens=None, "
        "bool page_table_indexed_by_slot=False) -> ()");
    m.impl("compress_norm_b1_insert", torch::kCUDA, &compress_norm_b1_insert);

    m.def(
        "commit_c2_pending("
        "Tensor req_slot_ids, Tensor src_latent, Tensor src_gate, Tensor src_pos, "
        "Tensor dst_latent, Tensor dst_gate, Tensor dst_pos) -> ()");
    m.impl("commit_c2_pending", torch::kCUDA, &commit_c2_pending);

    m.def(
        "commit_verify_c2_pending("
        "Tensor accepted_counts, Tensor query_spans, Tensor req_slot_ids, "
        "Tensor c2_ckpt_latent, Tensor c2_ckpt_gate, Tensor c2_ckpt_pos, "
        "Tensor(a!) c2_dst_latent, Tensor(b!) c2_dst_gate, Tensor(c!) c2_dst_pos, "
        "Tensor? next_tokens=None) -> ()");
    m.impl("commit_verify_c2_pending", torch::kCUDA, &commit_verify_c2_pending);

    m.def(
        "swa_snapshot_pack("
        "Tensor ring_ptrs_u64, Tensor layer_valid_begin, Tensor layer_valid_end, "
        "int slot, int ring_cap, int ring_stride_bytes, "
        "Tensor snapshot_swa_region, int compact_cap, int compact_layer_stride_bytes) -> ()");
    m.impl("swa_snapshot_pack", torch::kCUDA, &swa_snapshot_pack);

    m.def(
        "swa_snapshot_unpack("
        "Tensor snapshot_swa_region, int compact_cap, int compact_layer_stride_bytes, "
        "Tensor ring_ptrs_u64, Tensor layer_valid_begin, Tensor layer_valid_end, "
        "int slot, int ring_cap, int ring_stride_bytes) -> ()");
    m.impl("swa_snapshot_unpack", torch::kCUDA, &swa_snapshot_unpack);

    m.def(
        "advance_swa_ranges_batch("
        "Tensor req_slot_ids, Tensor first_positions, Tensor new_ends, "
        "Tensor(a!) valid_begin, Tensor(b!) valid_end, int sliding_window, "
        "Tensor? device_req_count=None, "
        "Tensor(c!)? valid_begin_2=None, Tensor(d!)? valid_end_2=None, "
        "Tensor(e!)? valid_begin_3=None, Tensor(f!)? valid_end_3=None, "
        "Tensor? accepted_counts=None, "
        "Tensor? rng_counter_src=None, Tensor(g!)? rng_counter_dst=None, "
        "Tensor? last_tokens_src=None, Tensor(h!)? last_tokens_dst=None, "
        "Tensor(i!)? verify_base=None) -> ()");
    m.impl("advance_swa_ranges_batch", torch::kCUDA, &advance_swa_ranges_batch);

    m.def(
        "gather_step_workspace_state("
        "Tensor req_slot_ids, Tensor(ac!) positions_i32, Tensor row_requests, Tensor(ad!) query_spans, "
        "Tensor device_rows, Tensor device_requests, Tensor gather_flags, "
        "Tensor? input_source_flags, "
        "Tensor? ws_early_vb, Tensor? ws_early_ve, Tensor? ws_late_vb, Tensor? ws_late_ve, "
        "Tensor? ws_draft_vb, Tensor? ws_draft_ve, Tensor? ws_rng_seed, Tensor? ws_rng_counter, "
        "Tensor? ws_draft_q_stats, Tensor? ws_last_sampled, Tensor? ws_draft_tokens, "
        "Tensor? ws_pt_mla, Tensor? ws_pt_idx, Tensor? ws_pt_counts_mla, Tensor? ws_pt_counts_idx, "
        "Tensor(a!) out_safe_slot_idx, Tensor(b!) out_positions_i64, Tensor(c!) out_input_ids, "
        "Tensor(d!)? out_anchors, Tensor(e!)? out_draft_mat, "
        "Tensor(f!)? out_early_vb, Tensor(g!)? out_early_ve, "
        "Tensor(h!)? out_late_vb, Tensor(i!)? out_late_ve, "
        "Tensor(j!)? out_draft_vb, Tensor(k!)? out_draft_ve, "
        "Tensor(l!)? out_rng_seed, Tensor(m!)? out_rng_counter, "
        "Tensor(n!)? out_q_stats, Tensor(o!)? out_page_table, Tensor(p!)? out_page_counts, "
        "Tensor(q!)? out_idx_map_1, int cr1, Tensor(r!)? out_idx_map_2, int cr2, "
        "int page_tokens, "
        "Tensor(s!)? out_page_table_idx=None, Tensor(t!)? out_page_counts_idx=None, "
        "Tensor(u!)? out_causal_lim_1=None, Tensor(v!)? out_causal_lim_2=None, "
        "int sentinel_req=-1, "
        "Tensor(w!)? out_committed_tokens=None, Tensor(x!)? out_seq_lens=None, "
        "Tensor(y!)? out_anchor_positions=None, int vocab_size=0, "
        "Tensor(z!)? out_new_ends=None, Tensor(aa!)? out_comp_seq_lens_c1=None, "
        "Tensor(ab!)? out_comp_seq_lens_c2=None) -> ()");
    m.impl("gather_step_workspace_state", torch::kCUDA, &gather_step_workspace_state);

    m.def(
        "reset_slots_batch("
        "Tensor slot_ids, int valid_start, "
        "Tensor(a!) swa_early_vb, Tensor(b!) swa_early_ve, "
        "Tensor(c!) swa_late_vb, Tensor(d!) swa_late_ve, "
        "Tensor(e!) swa_draft_vb, Tensor(f!) swa_draft_ve, "
        "Tensor(g!) engram_lookback, Tensor(h!) last_sampled_tokens, "
        "Tensor(i!) draft_tokens, Tensor(j!) draft_q_stats, "
        "Tensor(k!) rng_seed, Tensor(l!) rng_counter, "
        "Tensor? init_rng_seeds, "
        "Tensor? c2_lat_ptrs_u64, Tensor? c2_gate_ptrs_u64, Tensor? c2_pos_ptrs_u64, "
        "Tensor? c2_slat_ptrs_u64, Tensor? c2_sgate_ptrs_u64, Tensor? c2_spos_ptrs_u64, "
        "int c2_head_dim, "
        "Tensor(m!)? slot_pt_mla, Tensor(n!)? slot_pt_idx, "
        "Tensor(o!)? slot_pt_counts_mla, Tensor(p!)? slot_pt_counts_idx, "
        "bool reset_page_tables, Tensor(q!)? ws_confidence_probs=None) -> ()");
    m.impl("reset_slots_batch", torch::kCUDA, &reset_slots_batch);

    m.def(
        "handoff_save_meta_c2("
        "int slot, int position, int num_swa_layers, int early_cut_layer, int num_hidden_layers, "
        "int header_offset, int c2_offset, int c2_layer_bytes, int c2_head_dim, int lookback_offset, "
        "Tensor swa_early_vb, Tensor swa_early_ve, Tensor swa_late_vb, Tensor swa_late_ve, "
        "Tensor swa_draft_vb, Tensor swa_draft_ve, Tensor rng_counter, Tensor engram_lookback, "
        "Tensor? c2_lat_ptrs_u64, Tensor? c2_gate_ptrs_u64, Tensor? c2_pos_ptrs_u64, "
        "Tensor(a!) dst_snapshot, Tensor(b!) out_layer_beg, Tensor(c!) out_layer_end) -> ()");
    m.impl("handoff_save_meta_c2", torch::kCUDA, &handoff_save_meta_c2);

    m.def(
        "handoff_load_meta_c2("
        "int slot, int position, int num_swa_layers, int early_cut_layer, int num_hidden_layers, "
        "int header_offset, int c2_offset, int c2_layer_bytes, int c2_head_dim, int lookback_offset, "
        "int prev_count, int prev0, int prev1, int prev2, "
        "Tensor src_snapshot, "
        "Tensor(a!) swa_early_vb, Tensor(b!) swa_early_ve, "
        "Tensor(c!) swa_late_vb, Tensor(d!) swa_late_ve, "
        "Tensor(e!) swa_draft_vb, Tensor(f!) swa_draft_ve, "
        "Tensor(g!) rng_counter, Tensor(h!) engram_lookback, "
        "Tensor? c2_lat_ptrs_u64, Tensor? c2_gate_ptrs_u64, Tensor? c2_pos_ptrs_u64, "
        "Tensor? c2_spos_ptrs_u64, "
        "Tensor(i!) out_layer_beg, Tensor(j!) out_layer_end) -> ()");
    m.impl("handoff_load_meta_c2", torch::kCUDA, &handoff_load_meta_c2);

    m.def(
        "frontier_load_meta_c2("
        "int slot, int early_beg, int early_end, int late_beg, int late_end, "
        "int draft_beg, int draft_end, "
        "int num_swa_layers, int early_cut_layer, int num_hidden_layers, "
        "int header_offset, int c2_offset, int c2_layer_bytes, int c2_head_dim, "
        "bool copy_c2_pending, int expected_c2_pos, "
        "int prev_count, int prev0, int prev1, int prev2, "
        "Tensor src_snapshot, "
        "Tensor(a!) swa_early_vb, Tensor(b!) swa_early_ve, "
        "Tensor(c!) swa_late_vb, Tensor(d!) swa_late_ve, "
        "Tensor(e!) swa_draft_vb, Tensor(f!) swa_draft_ve, "
        "Tensor(g!) engram_lookback, "
        "Tensor? c2_lat_ptrs_u64, Tensor? c2_gate_ptrs_u64, Tensor? c2_pos_ptrs_u64, "
        "Tensor? c2_spos_ptrs_u64, "
        "Tensor(h!) out_layer_beg, Tensor(i!) out_layer_end) -> ()");
    m.impl("frontier_load_meta_c2", torch::kCUDA, &frontier_load_meta_c2);

    m.def(
        "compute_draft_confidence("
        "Tensor head_hidden, Tensor markov_w1, Tensor conf_weight, Tensor? conf_bias, "
        "Tensor anchors, Tensor draft_tokens, Tensor req_slot_ids, Tensor device_req_count, "
        "Tensor(a!) ws_confidence_probs, int head_stride, int active_steps, "
        "bool with_markov=True) -> ()");
    m.impl("compute_draft_confidence", torch::kCUDA, &compute_draft_confidence);

    m.def(
        "compute_adaptive_verify_plan("
        "Tensor req_slot_ids, Tensor device_requests, Tensor gather_flags, "
        "Tensor ws_confidence_probs, Tensor committed_tokens, "
        "Tensor row_budget_dev, Tensor min_survival_dev, "
        "Tensor(a!) query_spans, Tensor(b!) row_requests, Tensor(c!) positions_i32, "
        "Tensor(d!) device_rows, Tensor(e!) seq_lens, Tensor(f!) new_ends, "
        "Tensor(g!) query_start_loc, "
        "Tensor(h!)? comp_seq_lens_c1=None, Tensor(i!)? comp_seq_lens_c2=None, "
        "Tensor(j!)? engram_src_row_map=None, Tensor(k!)? out_selected_k=None, "
        "int sentinel_req=-1, "
        "Tensor? input_source_flags=None, Tensor(l!)? out_conf_mass=None, "
        "Tensor? ws_draft_ve=None) -> ()");
    m.impl("compute_adaptive_verify_plan", torch::kCUDA, &compute_adaptive_verify_plan);

    m.def(
        "commit_verify_engram_lookback("
        "Tensor req_slot_ids, Tensor query_spans, Tensor input_ids, "
        "Tensor accepted_counts, Tensor(a!) engram_lookback, "
        "Tensor? device_req_count=None, "
        "Tensor? ready_flags_pin=None, "
        "Tensor? target_seq_dev=None) -> ()");
    m.impl("commit_verify_engram_lookback", &commit_verify_engram_lookback);

    m.def("write_slot_pages_pinned(Tensor(a!) pin_row, int first_page, int[] pages) -> ()");
    m.impl("write_slot_pages_pinned", torch::kCPU, &write_slot_pages_pinned);

    m.def(
        "pack_decode_pinned("
        "Tensor(a!) pin_i32, Tensor(b!)? pin_f32, "
        "int[] member_slots, int[] member_positions, int[] flat_tokens, float[] temperatures, "
        "int[] input_source_flags, int[] unique_crs, "
        "int req_cap, int row_cap, int sentinel_req, int gather_flags, int[] page_counts) -> ()");
    m.impl("pack_decode_pinned", torch::kCPU, &pack_decode_pinned);

    m.def(
        "pack_verify_pinned("
        "Tensor(a!) pin_i32, Tensor(b!)? pin_f32, "
        "int[] member_slots, int[] member_positions, int[] flat_tokens, int[] member_qlens, "
        "float[] temperatures, float[] draft_temperatures, "
        "int[] input_source_flags, int[] unique_crs, "
        "int block_size, int req_cap, int row_cap, int sentinel_req, int gather_flags, "
        "int[] page_counts, bool pack_f32) -> ()");
    m.impl("pack_verify_pinned", torch::kCPU, &pack_verify_pinned);

    m.def(
        "pack_mtp_pinned("
        "Tensor(a!) pin_i32, Tensor(b!)? pin_f32, "
        "int[] member_slots, int[] member_positions, int[] anchor_tokens, int[] flat_ids, "
        "float[] temperatures, float[] draft_temperatures, "
        "int[] input_source_flags, int noise_token_id, int block_size, "
        "int req_cap, int row_cap, int sentinel_req, bool pack_f32, "
        "int gather_flags=0) -> ()");
    m.impl("pack_mtp_pinned", torch::kCPU, &pack_mtp_pinned);

    m.def(
        "pack_prefill_pinned("
        "Tensor(a!) pin_i32, Tensor(b!) pin_i64, "
        "int[] member_slots, int[] member_positions, int[] member_qlens, "
        "int[] flat_tokens, int[] cached_tokens, int[] unique_crs, "
        "int page_tokens, int tile_rows, int num_decodes, bool is_mixed, "
        "bool include_input_ids, Tensor? pin_slot_pt_idx, int[] slot_pt_idx_lens) -> int[]");
    m.impl("pack_prefill_pinned", torch::kCPU, &pack_prefill_pinned);

    m.def(
        "pack_verify_sampling_controls_pinned("
        "Tensor(a!)? pin_top_k, Tensor(b!)? pin_f32, Tensor(c!)? pin_controls_i32, "
        "int[] top_k, float[] top_p, float[] min_p, "
        "int[] dynamic_banned_flat, int[] dynamic_banned_counts, int[] trigger_guard, "
        "int num_reqs, int req_cap) -> ()");
    m.impl("pack_verify_sampling_controls_pinned", &pack_verify_sampling_controls_pinned);

    m.def(
        "reset_grammar_verify_state("
        "Tensor(a!)? grammar_active, Tensor(b!)? forced_tokens, "
        "Tensor(c!)? any_unforced_row, int any_unforced_val, "
        "Tensor(d!)? any_grammar_active, int active_val, "
        "Tensor(e!)? stage_active, Tensor(f!)? stage_count, bool clear_stage_count, "
        "Tensor(g!)? expected_seq, int seq_val, bool write_seq) -> ()");
    m.impl("reset_grammar_verify_state", &reset_grammar_verify_state);

    m.def("cuda_copy_and_record(Tensor(a!) dst, Tensor src, int event_ptr=0) -> ()");
    m.impl("cuda_copy_and_record", &cuda_copy_and_record);

    m.def(
        "pack_verify_b1_and_copy("
        "Tensor(a!) dst_meta, Tensor(b!) src_meta_pin, "
        "Tensor(c!) pin_i32, Tensor(d!)? pin_f32, int h2d_event_ptr, "
        "int slot, int pos0, int qlen, float temperature, float draft_temperature, "
        "int input_source_flag, int[] flat_tokens, int[] unique_crs, "
        "int block_size, int req_cap, int row_cap, int sentinel_req, "
        "int gather_flags, int page_count, bool pack_f32, "
        "int row_budget, float min_survival) -> ()");
    m.impl("pack_verify_b1_and_copy", &pack_verify_b1_and_copy);
}

}  // namespace keel_deepseek_v41
