// Operator registrations for Zero-Bubble Engram subsystem.
// Uses TORCH_LIBRARY_FRAGMENT so bindings/module.cpp and common/keel_deepseek_v41_contract.h
// remain untouched for strict disjoint file ownership.

#include "engram/engram_ops.h"

#include <torch/library.h>
#include <torch/types.h>

namespace keel_deepseek_v41 {

TORCH_LIBRARY_FRAGMENT(keel_deepseek_v41, m) {
    m.def(
        "engram_record272_create("
        "Tensor layer_ids, Tensor num_embeddings, int max_ngram_size, int n_heads, "
        "int head_dim, int pad_compressed_id, Tensor source_lut, Tensor dead_tokens_oob, "
        "Tensor multipliers, Tensor primes, Tensor offsets, Tensor table_ptrs, "
        "Tensor table_byte_lens, int num_threads=0) -> int");
    m.impl("engram_record272_create", &engram_record272_create);

    m.def("engram_record272_close(int handle) -> ()");
    m.impl("engram_record272_close", &engram_record272_close);

    m.def(
        "engram_record272_gather_into_pinned("
        "int handle, Tensor query_starts, Tensor positions, Tensor lookback_tokens, "
        "Tensor tokens, Tensor out_rows, Tensor? out_mask=None, int layer_idx=-1) -> int");
    m.impl("engram_record272_gather_into_pinned", &engram_record272_gather_into_pinned);

    m.def(
        "engram_record272_submit_async("
        "int handle, Tensor query_starts, Tensor positions, Tensor lookback_tokens, "
        "Tensor tokens, Tensor out_rows, Tensor? out_mask, Tensor ready_flags, "
        "int target_seq, int cuda_d2h_event_ptr=0) -> int");
    m.impl("engram_record272_submit_async", &engram_record272_submit_async);

    m.def(
        "engram_record272_submit_b1_async("
        "int handle, int pos0, int width, int n_active, int anchor_token, "
        "int[] lookback_tokens, Tensor? draft_tokens_ws, int draft_slot, "
        "int[] host_tokens, Tensor(a!) tokens_d2h_pin, int lane, "
        "int d2h_event_ptr, int reads_done_event_ptr, "
        "Tensor(b!) out_rows, Tensor(c!)? out_mask, Tensor(d!) ready_flags, "
        "Tensor(e!) target_seq_pin, Tensor(f!) num_active_pin, "
        "int target_seq, int prev_job_id=0) -> int");
    m.impl("engram_record272_submit_b1_async", &engram_record272_submit_b1_async);

    m.def("engram_record272_wait_async(int handle, int job_id=0) -> ()");
    m.impl("engram_record272_wait_async", &engram_record272_wait_async);

    m.def(
        "engram_record272_submit_fused_handoff("
        "int handle, Tensor handoff_slab_pin, Tensor(a!) out_rows, Tensor(b!)? out_mask, "
        "Tensor(c!) ready_flags, int target_seq, int num_slots=2, "
        "Tensor? abort_flag=None, int timeout_ms=30000) -> int");
    m.impl("engram_record272_submit_fused_handoff", &engram_record272_submit_fused_handoff);

    m.def("engram_record272_abort_fused(int handle) -> int");
    m.impl("engram_record272_abort_fused", &engram_record272_abort_fused);

    m.def(
        "engram_publish_fused_handoff("
        "Tensor req_slot_ids, Tensor device_req_count, Tensor anchors, Tensor draft_tokens, "
        "Tensor ws_engram_lookback, Tensor resolved_pos, Tensor target_seq_dev, "
        "Tensor(a!) handoff_slab_pin, int verify_width, int num_slots=2, int vocab_size=0, "
        "bool anchors_by_slot=False, bool drafts_by_slot=False, "
        "Tensor? gather_flags=None, Tensor? ws_draft_ve=None, "
        "Tensor(b!)? out_num_active_dev=None) -> ()");
    m.impl("engram_publish_fused_handoff", &engram_publish_fused_handoff);

    m.def(
        "engram_gather_rec272_tokens_to_pinned("
        "Tensor first_tokens_pin, Tensor draft_tokens_ws, Tensor req_slot_ids, "
        "Tensor(a!) out_tokens_pin, Tensor(b!)? ready_seq_pin=None, "
        "int seq=0, int num_reqs=-1, int spec_width=-1, int record_event_ptr=0) -> ()");
    m.impl("engram_gather_rec272_tokens_to_pinned", &engram_gather_rec272_tokens_to_pinned);

    m.def(
        "engram_gather_rec272_tokens_mixed_to_pinned("
        "Tensor draft_tokens_ws, Tensor req_slot_ids, Tensor row_is_draft_pin, "
        "Tensor? qstarts_pin, Tensor(a!) out_tokens_pin, Tensor(b!)? ready_seq_pin=None, "
        "int seq=0, int num_reqs=-1, int max_qlen=-1, int max_draft_cols=-1) -> ()");
    m.impl("engram_gather_rec272_tokens_mixed_to_pinned", &engram_gather_rec272_tokens_mixed_to_pinned);

    m.def(
        "engram_stage_record272_pinned_into_static("
        "Tensor rows_pin, Tensor? mask_pin, Tensor(a!) static_rows, "
        "Tensor(b!)? static_mask, int n_rows, int head_dim) -> ()");
    m.impl("engram_stage_record272_pinned_into_static", &engram_stage_record272_pinned_into_static);

    m.def(
        "engram_dequant_fp8_e8m0_to_bf16_fast("
        "Tensor packed, int head_dim, Tensor? row_indices=None, Tensor? out=None, "
        "int pad_rows=0, int layer_idx=-1) -> Tensor");
    m.impl("engram_dequant_fp8_e8m0_to_bf16_fast", &engram_dequant_fp8_e8m0_to_bf16_fast);

    m.def(
        "engram_wait_and_dequant_pinned("
        "Tensor packed_pin, Tensor? mask_pin, Tensor ready_flags_pin, "
        "Tensor target_seq_dev, Tensor num_active_dev, Tensor out_rows, "
        "Tensor? out_mask, int head_dim, int layer_idx, "
        "Tensor? row_map=None, Tensor? gather_flags=None) -> ()");
    m.impl("engram_wait_and_dequant_pinned", &engram_wait_and_dequant_pinned);

    m.def(
        "engram_stage_static_from_host("
        "Tensor staging_u8, int rows_offset, int mask_offset, int num_layers_src, "
        "int num_tokens_src, int n_cols, int head_dim, int s0, int n_rows, "
        "Tensor static_rows, Tensor? static_mask, Tensor pin_rows_scratch, "
        "Tensor pin_mask_scratch, Tensor dev_packed_scratch, "
        "int single_layer_idx=-1, bool staging_is_pinned=False, "
        "int h2d_stream_ptr=0, int main_stream_ptr=0, int reuse_ev_ptr=0, "
        "int done_ev_ptr=0, int slot_ev_ptr=0, bool slot_used=False) -> ()");
    m.impl("engram_stage_static_from_host", &engram_stage_static_from_host);

    m.def(
        "engram_wkv_fp8_gemv("
        "Tensor x, Tensor weight, Tensor weight_scale, "
        "Tensor? out=None, int max_ctas=0) -> Tensor");
    m.impl("engram_wkv_fp8_gemv", torch::kCUDA, &engram_wkv_fp8_gemv);

    m.def("engram_wkv_prepare() -> ()");
    m.impl("engram_wkv_prepare", &engram_wkv_prepare);

    m.def(
        "engram_wkv_fp8_linear("
        "Tensor x, Tensor weight, Tensor weight_scale, "
        "Tensor? out=None, int max_ctas=0) -> Tensor");
    m.impl("engram_wkv_fp8_linear", torch::kCUDA, &engram_wkv_fp8_linear);

    m.def(
        "engram_packed_to_fp8_k128("
        "Tensor packed, int head_dim, Tensor? row_indices=None, int layer_idx=0) "
        "-> (Tensor, Tensor)");
    m.impl("engram_packed_to_fp8_k128", &engram_packed_to_fp8_k128);

    m.def(
        "engram_wkv_fp8_linear_prequant("
        "Tensor x_fp8, Tensor x_scales, Tensor weight, Tensor weight_scale, "
        "Tensor? out=None, int max_ctas=0) -> Tensor");
    m.impl("engram_wkv_fp8_linear_prequant", torch::kCUDA, &engram_wkv_fp8_linear_prequant);
}

}  // namespace keel_deepseek_v41
