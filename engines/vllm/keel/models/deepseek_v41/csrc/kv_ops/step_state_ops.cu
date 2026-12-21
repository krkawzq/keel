#include "engram/engram_ops.h"
#include "kv_ops/step_state_ops.h"

#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace keel_deepseek_v41 {
namespace {

constexpr int kGatherThreads = 256;
constexpr int kResetThreads = 256;
constexpr int kHandoffThreads = 256;

// Matches Python `_STATE_HEADER_FMT = "<QIIIIIIqII"` in workspace.py (48 bytes).
struct alignas(8) SnapshotHeader {
    uint64_t position;
    uint32_t early_beg;
    uint32_t early_end;
    uint32_t late_beg;
    uint32_t late_end;
    uint32_t draft_beg;
    uint32_t draft_end;
    int64_t rng_counter;
    uint32_t lookback_len;
    uint32_t reserved;
};
static_assert(sizeof(SnapshotHeader) == 48, "SnapshotHeader size mismatch");
static_assert(offsetof(SnapshotHeader, rng_counter) == 32, "SnapshotHeader rng_counter offset mismatch");
static_assert(offsetof(SnapshotHeader, lookback_len) == 40, "SnapshotHeader lookback_len offset mismatch");

__device__ __forceinline__ int64_t compute_idx_slot(
    int32_t pos,
    int32_t cr,
    int32_t rpp,
    int32_t rpp_shift,
    const int32_t* pt_row,
    int32_t pt_cnt,
    int32_t pt_cols) {
    int32_t comp_pos;
    if (cr == 1) {
        comp_pos = pos;
    } else if (cr == 2) {
        if ((pos & 1) == 0) return -1;
        comp_pos = pos >> 1;
    } else {
        if (((pos + 1) % cr) != 0) return -1;
        comp_pos = pos / cr;
    }
    const int32_t p_idx = (rpp_shift >= 0) ? (comp_pos >> rpp_shift) : (comp_pos / rpp);
    const int32_t in_page = (rpp_shift >= 0) ? (comp_pos & (rpp - 1)) : (comp_pos - p_idx * rpp);
    if (p_idx >= 0 && p_idx < pt_cnt && p_idx < pt_cols) {
        const int32_t phys = pt_row[p_idx];
        if (phys >= 0) {
            return static_cast<int64_t>(phys) * static_cast<int64_t>(rpp) + static_cast<int64_t>(in_page);
        }
    }
    return -1;
}

__device__ __forceinline__ void gather_pt_row_and_clear_tail(
    const int32_t* __restrict__ ws_pt,
    int64_t ws_pt_stride,
    int32_t ws_pt_cols,
    const int32_t* __restrict__ ws_pt_counts,
    int32_t* __restrict__ out_pt,
    int64_t out_pt_stride,
    int32_t out_pt_cols,
    int32_t b,
    int32_t slot,
    bool active_req,
    int tid) {
    int32_t* dst_row = out_pt + static_cast<int64_t>(b) * out_pt_stride;
    int32_t cnt = 0;
    if (active_req) {
        cnt = ws_pt_counts[slot];
        if (cnt < 0) cnt = 0;
        if (cnt > out_pt_cols) cnt = out_pt_cols;
        if (cnt > ws_pt_cols) cnt = ws_pt_cols;
    }
    const bool dst_aligned16 = ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);
    if (cnt > 0) {
        const int32_t* src_row = ws_pt + static_cast<int64_t>(slot) * ws_pt_stride;
        const bool aligned16 = dst_aligned16 && ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u);
        if (aligned16) {
            const int32_t vec_cnt = cnt >> 2;
            const int4* src_v = reinterpret_cast<const int4*>(src_row);
            int4* dst_v = reinterpret_cast<int4*>(dst_row);
            for (int32_t vi = tid; vi < vec_cnt; vi += kGatherThreads) {
                dst_v[vi] = src_v[vi];
            }
            const int32_t tail_start = vec_cnt << 2;
            for (int32_t j = tail_start + tid; j < cnt; j += kGatherThreads) {
                dst_row[j] = src_row[j];
            }
        } else {
            for (int32_t j = tid; j < cnt; j += kGatherThreads) {
                dst_row[j] = src_row[j];
            }
        }
    }
    if (cnt < out_pt_cols) {
        if (dst_aligned16) {
            const int32_t aligned_start = (cnt + 3) & ~3;
            for (int32_t j = cnt + tid; j < aligned_start && j < out_pt_cols; j += kGatherThreads) {
                dst_row[j] = -1;
            }
            const int32_t vec_start = aligned_start >> 2;
            const int32_t vec_end = out_pt_cols >> 2;
            const int4 neg1 = make_int4(-1, -1, -1, -1);
            int4* dst_v = reinterpret_cast<int4*>(dst_row);
            for (int32_t vi = vec_start + tid; vi < vec_end; vi += kGatherThreads) {
                dst_v[vi] = neg1;
            }
            const int32_t rem_start = (vec_end > vec_start) ? (vec_end << 2) : aligned_start;
            for (int32_t j = rem_start + tid; j < out_pt_cols; j += kGatherThreads) {
                dst_row[j] = -1;
            }
        } else {
            for (int32_t j = cnt + tid; j < out_pt_cols; j += kGatherThreads) {
                dst_row[j] = -1;
            }
        }
    }
}

__global__ void gather_step_workspace_state_kernel(
    // Inputs
    const int32_t* __restrict__ req_slot_ids,
    int32_t* __restrict__ positions_i32,
    const int32_t* __restrict__ row_requests,
    int32_t* __restrict__ query_spans,
    const int32_t* __restrict__ device_rows_ptr,
    const int32_t* __restrict__ device_reqs_ptr,
    const int32_t* __restrict__ gather_flags_ptr,
    const int32_t* __restrict__ input_source_flags,
    // Workspace sources
    const int32_t* __restrict__ ws_early_vb,
    const int32_t* __restrict__ ws_early_ve,
    const int32_t* __restrict__ ws_late_vb,
    const int32_t* __restrict__ ws_late_ve,
    const int32_t* __restrict__ ws_draft_vb,
    const int32_t* __restrict__ ws_draft_ve,
    const int64_t* __restrict__ ws_rng_seed,
    const int64_t* __restrict__ ws_rng_counter,
    const float* __restrict__ ws_draft_q_stats,
    const int32_t* __restrict__ ws_last_sampled,
    const int32_t* __restrict__ ws_draft_tokens,
    int64_t ws_draft_stride,
    const int32_t* __restrict__ ws_pt_mla,
    int64_t ws_pt_mla_stride,
    int32_t ws_pt_mla_cols,
    const int32_t* __restrict__ ws_pt_idx,
    int64_t ws_pt_idx_stride,
    int32_t ws_pt_idx_cols,
    const int32_t* __restrict__ ws_pt_counts_mla,
    const int32_t* __restrict__ ws_pt_counts_idx,
    // Outputs
    int64_t* __restrict__ out_safe_slot_idx,
    int64_t* __restrict__ out_positions_i64,
    int32_t* __restrict__ out_input_ids,
    int32_t* __restrict__ out_anchors,
    int32_t* __restrict__ out_draft_mat,
    int64_t out_draft_mat_stride,
    int32_t* __restrict__ out_early_vb,
    int32_t* __restrict__ out_early_ve,
    int32_t* __restrict__ out_late_vb,
    int32_t* __restrict__ out_late_ve,
    int32_t* __restrict__ out_draft_vb,
    int32_t* __restrict__ out_draft_ve,
    int64_t* __restrict__ out_rng_seed,
    int64_t* __restrict__ out_rng_counter,
    float* __restrict__ out_q_stats,
    int32_t* __restrict__ out_page_table,
    int64_t out_pt_stride,
    int32_t out_pt_cols,
    int32_t* __restrict__ out_page_counts,
    int32_t* __restrict__ out_page_table_idx,
    int64_t out_pt_idx_stride,
    int32_t out_pt_idx_cols,
    int32_t* __restrict__ out_page_counts_idx,
    int64_t* __restrict__ out_idx_map_1,
    int32_t cr1,
    int32_t rpp1,
    int32_t rpp1_shift,
    int64_t* __restrict__ out_idx_map_2,
    int32_t cr2,
    int32_t rpp2,
    int32_t rpp2_shift,
    int32_t* __restrict__ out_causal_lim_1,
    int32_t* __restrict__ out_causal_lim_2,
    int32_t* __restrict__ out_committed_tokens,
    int32_t* __restrict__ out_seq_lens,
    int32_t* __restrict__ out_new_ends,
    int32_t* __restrict__ out_comp_seq_lens_c1,
    int32_t* __restrict__ out_comp_seq_lens_c2,
    int32_t* __restrict__ out_anchor_positions,
    int32_t sentinel_req,
    int32_t vocab_size,
    int32_t req_cap,
    int32_t row_cap,
    int32_t max_seqs) {
    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    const int32_t active_rows = *device_rows_ptr;
    const int32_t active_reqs = *device_reqs_ptr;
    const int32_t gflags = *gather_flags_ptr;
    const bool use_ws_pt = (gflags & kGatherFlagPageTable) != 0;
    const bool readonly_kv = (gflags & kGatherFlagReadonlyKv) != 0;
    const bool copy_mla_pt = use_ws_pt && ((gflags & kGatherFlagZeroCopyMlaPt) == 0);
    const bool copy_idx_pt = use_ws_pt && ((gflags & kGatherFlagZeroCopyIdxPt) == 0);
    const bool dependent_pos = ((gflags & kGatherFlagDependentPos) != 0) && (ws_draft_ve != nullptr);
    const bool adaptive_verify = (gflags & kGatherFlagAdaptiveVerify) != 0;

    // 1. Per-request gathers (one CTA per request b in [0, req_cap)).
    if (b < req_cap) {
        const int32_t slot = req_slot_ids[b];
        const bool valid_slot = (slot >= 0 && slot < max_seqs);
        const bool active_req = (b < active_reqs) && valid_slot;
        const int32_t safe_slot = active_req ? slot : 0;

        if (tid == 0) {
            out_safe_slot_idx[b] = static_cast<int64_t>(safe_slot);
            if (ws_early_vb && out_early_vb) out_early_vb[b] = active_req ? ws_early_vb[slot] : 0;
            if (ws_early_ve && out_early_ve) out_early_ve[b] = active_req ? ws_early_ve[slot] : 0;
            if (ws_late_vb && out_late_vb) out_late_vb[b] = active_req ? ws_late_vb[slot] : 0;
            if (ws_late_ve && out_late_ve) out_late_ve[b] = active_req ? ws_late_ve[slot] : 0;
            if (ws_draft_vb && out_draft_vb) out_draft_vb[b] = active_req ? ws_draft_vb[slot] : 0;
            if (ws_draft_ve && out_draft_ve) out_draft_ve[b] = active_req ? ws_draft_ve[slot] : 0;
            if (ws_rng_seed && out_rng_seed) out_rng_seed[b] = active_req ? ws_rng_seed[slot] : 0;
            if (ws_rng_counter && out_rng_counter) out_rng_counter[b] = active_req ? ws_rng_counter[slot] : 0;

            if (use_ws_pt && out_page_counts && ws_pt_counts_mla) {
                int32_t cnt = active_req ? ws_pt_counts_mla[slot] : 0;
                if (cnt < 0) cnt = 0;
                if (cnt > out_pt_cols) cnt = out_pt_cols;
                if (cnt > ws_pt_mla_cols) cnt = ws_pt_mla_cols;
                out_page_counts[b] = cnt;
            }
            if (use_ws_pt && out_page_counts_idx && ws_pt_counts_idx) {
                int32_t cnt_idx = active_req ? ws_pt_counts_idx[slot] : 0;
                if (cnt_idx < 0) cnt_idx = 0;
                if (cnt_idx > out_pt_idx_cols) cnt_idx = out_pt_idx_cols;
                if (cnt_idx > ws_pt_idx_cols) cnt_idx = ws_pt_idx_cols;
                out_page_counts_idx[b] = cnt_idx;
            }

            if (dependent_pos && b < active_reqs && valid_slot) {
                const int32_t dep_pos = ws_draft_ve[slot];
                const int32_t block_size = query_spans[b * 3 + 1];
                const int32_t slen = dep_pos + block_size;
                if (out_committed_tokens) out_committed_tokens[b] = dep_pos;
                if (out_seq_lens) out_seq_lens[b] = slen;
                if (out_new_ends) out_new_ends[b] = slen;
                if (out_comp_seq_lens_c1) out_comp_seq_lens_c1[b] = slen;
                if (out_comp_seq_lens_c2) out_comp_seq_lens_c2[b] = slen >> 1;
                query_spans[b * 3 + 2] = dep_pos;
                if (out_anchor_positions) out_anchor_positions[b] = dep_pos;
            }

            // GPU-resident USE_LAST_SAMPLED / USE_DRAFT_BUFFER input token fills.
            if (input_source_flags && b < active_reqs && valid_slot) {
                const int32_t src_flag = input_source_flags[b];
                if (src_flag == kInputSourceLastSampled && ws_last_sampled) {
                    int32_t tok0 = ws_last_sampled[slot];
                    if (tok0 < 0) tok0 = 0;
                    if (vocab_size > 0 && tok0 >= vocab_size) tok0 = vocab_size - 1;
                    const int32_t row0 = query_spans[b * 3 + 0];
                    if (row0 >= 0 && row0 < row_cap) {
                        out_input_ids[row0] = tok0;
                    }
                    if (out_anchors) {
                        out_anchors[b] = tok0;
                    }
                } else if (src_flag == kInputSourceDraftBuffer && ws_last_sampled && ws_draft_tokens) {
                    int32_t tok0 = ws_last_sampled[slot];
                    if (tok0 < 0) tok0 = 0;
                    if (vocab_size > 0 && tok0 >= vocab_size) tok0 = vocab_size - 1;
                    const int32_t row0 = query_spans[b * 3 + 0];
                    const int32_t rcount = query_spans[b * 3 + 1];
                    if (row0 >= 0 && row0 < row_cap) {
                        out_input_ids[row0] = tok0;
                    }
                    const int32_t* slot_drafts = ws_draft_tokens + static_cast<int64_t>(slot) * ws_draft_stride;
                    const int32_t max_k = rcount - 1;
                    for (int32_t k = 0; k < max_k; ++k) {
                        int32_t dtok = (k < ws_draft_stride) ? slot_drafts[k] : 0;
                        if (dtok < 0) dtok = 0;
                        if (vocab_size > 0 && dtok >= vocab_size) dtok = vocab_size - 1;
                        if (row0 + 1 + k < row_cap) {
                            out_input_ids[row0 + 1 + k] = dtok;
                        }
                        if (out_draft_mat && k < out_draft_mat_stride) {
                            out_draft_mat[static_cast<int64_t>(b) * out_draft_mat_stride + k] = dtok;
                        }
                    }
                } else if (adaptive_verify && src_flag == kInputSourceTokens && out_anchors && out_draft_mat) {
                    int32_t tok0 = out_anchors[b];
                    if (tok0 < 0) tok0 = 0;
                    if (vocab_size > 0 && tok0 >= vocab_size) tok0 = vocab_size - 1;
                    const int32_t row0 = query_spans[b * 3 + 0];
                    const int32_t rcount = query_spans[b * 3 + 1];
                    if (row0 >= 0 && row0 < row_cap) {
                        out_input_ids[row0] = tok0;
                    }
                    const int32_t max_k = rcount - 1;
                    for (int32_t k = 0; k < max_k; ++k) {
                        int32_t dtok = (k < out_draft_mat_stride)
                            ? out_draft_mat[static_cast<int64_t>(b) * out_draft_mat_stride + k]
                            : 0;
                        if (dtok < 0) dtok = 0;
                        if (vocab_size > 0 && dtok >= vocab_size) dtok = vocab_size - 1;
                        if (row0 + 1 + k < row_cap) {
                            out_input_ids[row0 + 1 + k] = dtok;
                        }
                    }
                }
            }
        }

        // Gather draft_q_stats [5, 3] = 15 floats per request; emit 0.0f for inactive/invalid slots.
        if (ws_draft_q_stats && out_q_stats && tid < 15) {
            out_q_stats[b * 15 + tid] =
                active_req ? ws_draft_q_stats[static_cast<int64_t>(slot) * 15 + tid] : 0.0f;
        }

        // Vectorized page-table row gather from persistent workspace slot_page_table_mla,
        // clearing all tail/inactive columns to -1.
        if (copy_mla_pt && ws_pt_mla && out_page_table && ws_pt_counts_mla && out_pt_cols > 0) {
            gather_pt_row_and_clear_tail(
                ws_pt_mla,
                ws_pt_mla_stride,
                ws_pt_mla_cols,
                ws_pt_counts_mla,
                out_page_table,
                out_pt_stride,
                out_pt_cols,
                b,
                slot,
                active_req,
                tid);
        }

        // Vectorized Indexer page-table row gather from persistent workspace slot_page_table_idx,
        // clearing all tail/inactive columns to -1.
        if (copy_idx_pt && ws_pt_idx && out_page_table_idx && ws_pt_counts_idx && out_pt_idx_cols > 0) {
            gather_pt_row_and_clear_tail(
                ws_pt_idx,
                ws_pt_idx_stride,
                ws_pt_idx_cols,
                ws_pt_counts_idx,
                out_page_table_idx,
                out_pt_idx_stride,
                out_pt_idx_cols,
                b,
                slot,
                active_req,
                tid);
        }
    }

    // 2. Per-row derivations (positions_i64 + verify causal limits + compressed idx_slot_mapping_by_cr).
    const int total_threads = static_cast<int>(gridDim.x) * kGatherThreads;
    for (int r = b * kGatherThreads + tid; r < row_cap; r += total_threads) {
        int32_t pos = positions_i32[r];
        if (dependent_pos && r < active_rows) {
            const int32_t req_r = row_requests[r];
            // In MTP mode req_cap == bucket_reqs and sentinel_req == bucket_reqs - 1,
            // so a full bucket's last active request has req_r == sentinel_req.
            // Checking r < active_rows && req_r < active_reqs already excludes padded rows.
            if (req_r >= 0 && req_r < active_reqs && req_r < req_cap) {
                const int32_t slot_r = req_slot_ids[req_r];
                if (slot_r >= 0 && slot_r < max_seqs) {
                    const int32_t row0 = query_spans[req_r * 3 + 0];
                    pos = ws_draft_ve[slot_r] + (r - row0);
                    positions_i32[r] = pos;
                }
            }
        }
        out_positions_i64[r] = static_cast<int64_t>(pos);

        if (out_causal_lim_1 || out_causal_lim_2) {
            const int32_t req_r = row_requests[r];
            const bool active = r < active_rows && req_r >= 0 && req_r < active_reqs &&
                                req_r < req_cap && req_r != sentinel_req;
            const int32_t lim1_v = (active && pos >= 0 && pos < INT32_MAX) ? pos + 1 : 0;
            if (out_causal_lim_1) out_causal_lim_1[r] = lim1_v;
            if (out_causal_lim_2) out_causal_lim_2[r] = lim1_v >> 1;
        }

        if (out_idx_map_1 || out_idx_map_2) {
            int64_t slot_val_1 = -1;
            int64_t slot_val_2 = -1;
            if (!readonly_kv && r < active_rows && pos >= 0) {
                const int32_t req = row_requests[r];
                if (req >= 0 && req < req_cap && req < active_reqs && req != sentinel_req) {
                    const int32_t slot = req_slot_ids[req];
                    if (slot >= 0 && slot < max_seqs) {
                        const int32_t* pt_row = nullptr;
                        int32_t pt_cnt = 0;
                        int32_t pt_cols = 0;
                        if (use_ws_pt && ws_pt_idx && ws_pt_counts_idx) {
                            pt_row = ws_pt_idx + static_cast<int64_t>(slot) * ws_pt_idx_stride;
                            pt_cnt = ws_pt_counts_idx[slot];
                            pt_cols = ws_pt_idx_cols;
                        } else if (use_ws_pt && ws_pt_mla && ws_pt_counts_mla) {
                            pt_row = ws_pt_mla + static_cast<int64_t>(slot) * ws_pt_mla_stride;
                            pt_cnt = ws_pt_counts_mla[slot];
                            pt_cols = ws_pt_mla_cols;
                        } else if (!use_ws_pt && out_page_table_idx && out_page_counts_idx) {
                            pt_row = out_page_table_idx + static_cast<int64_t>(req) * out_pt_idx_stride;
                            pt_cnt = out_page_counts_idx[req];
                            pt_cols = out_pt_idx_cols;
                        } else if (!use_ws_pt && out_page_table && out_page_counts) {
                            pt_row = out_page_table + static_cast<int64_t>(req) * out_pt_stride;
                            pt_cnt = out_page_counts[req];
                            pt_cols = out_pt_cols;
                        }
                        if (pt_row != nullptr) {
                            if (out_idx_map_1 && cr1 > 0) {
                                slot_val_1 = compute_idx_slot(pos, cr1, rpp1, rpp1_shift, pt_row, pt_cnt, pt_cols);
                            }
                            if (out_idx_map_2 && cr2 > 0) {
                                slot_val_2 = compute_idx_slot(pos, cr2, rpp2, rpp2_shift, pt_row, pt_cnt, pt_cols);
                            }
                        }
                    }
                }
            }
            if (out_idx_map_1) out_idx_map_1[r] = slot_val_1;
            if (out_idx_map_2) out_idx_map_2[r] = slot_val_2;
        }
    }
}

__global__ void reset_slots_batch_kernel(
    const int32_t* __restrict__ slot_ids,
    int32_t num_slots,
    int32_t valid_start,
    int32_t max_seqs,
    int32_t* __restrict__ swa_early_vb,
    int32_t* __restrict__ swa_early_ve,
    int32_t* __restrict__ swa_late_vb,
    int32_t* __restrict__ swa_late_ve,
    int32_t* __restrict__ swa_draft_vb,
    int32_t* __restrict__ swa_draft_ve,
    int32_t* __restrict__ engram_lookback,
    int32_t lookback_depth,
    int32_t* __restrict__ last_sampled_tokens,
    int32_t* __restrict__ draft_tokens,
    int32_t draft_width,
    float* __restrict__ draft_q_stats,
    int32_t q_stats_elems,
    int64_t* __restrict__ rng_seed,
    int64_t* __restrict__ rng_counter,
    const int64_t* __restrict__ init_rng_seeds,
    const uint64_t* __restrict__ c2_lat_ptrs,
    const uint64_t* __restrict__ c2_gate_ptrs,
    const uint64_t* __restrict__ c2_pos_ptrs,
    const uint64_t* __restrict__ c2_slat_ptrs,
    const uint64_t* __restrict__ c2_sgate_ptrs,
    const uint64_t* __restrict__ c2_spos_ptrs,
    int32_t num_c2,
    int32_t c2_head_dim,
    int32_t* __restrict__ slot_pt_mla,
    int64_t pt_mla_stride,
    int32_t* __restrict__ slot_pt_idx,
    int64_t pt_idx_stride,
    int32_t* __restrict__ slot_pt_counts_mla,
    int32_t* __restrict__ slot_pt_counts_idx,
    int32_t pt_mla_cols,
    int32_t pt_idx_cols,
    bool reset_page_tables,
    float* __restrict__ ws_confidence_probs,
    int64_t conf_probs_stride,
    int32_t conf_probs_cols) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= num_slots) return;
    const int32_t slot = slot_ids[idx];
    if (slot < 0 || slot >= max_seqs) return;
    const int tid = static_cast<int>(threadIdx.x);

    if (tid == 0) {
        swa_early_vb[slot] = valid_start;
        swa_early_ve[slot] = valid_start;
        swa_late_vb[slot] = valid_start;
        swa_late_ve[slot] = valid_start;
        swa_draft_vb[slot] = valid_start;
        swa_draft_ve[slot] = valid_start;
        last_sampled_tokens[slot] = 0;
        rng_seed[slot] = init_rng_seeds ? init_rng_seeds[idx] : 0;
        rng_counter[slot] = 0;
        for (int i = 0; i < lookback_depth; ++i) {
            engram_lookback[static_cast<int64_t>(slot) * lookback_depth + i] = -1;
        }
        for (int i = 0; i < draft_width; ++i) {
            draft_tokens[static_cast<int64_t>(slot) * draft_width + i] = 0;
        }
        if (reset_page_tables) {
            if (slot_pt_counts_mla) slot_pt_counts_mla[slot] = 0;
            if (slot_pt_counts_idx) slot_pt_counts_idx[slot] = 0;
        }
    }

    if (tid < q_stats_elems) {
        draft_q_stats[static_cast<int64_t>(slot) * q_stats_elems + tid] = 0.0f;
    }

    if (ws_confidence_probs && conf_probs_cols > 0) {
        float* conf_row = ws_confidence_probs + static_cast<int64_t>(slot) * conf_probs_stride;
        for (int32_t j = tid; j < conf_probs_cols; j += kResetThreads) {
            conf_row[j] = 1.0f;
        }
    }

    for (int l = 0; l < num_c2; ++l) {
        if (tid == 0) {
            reinterpret_cast<int32_t*>(c2_pos_ptrs[l])[slot] = -1;
            reinterpret_cast<int32_t*>(c2_spos_ptrs[l])[slot] = -1;
        }
        float* lat = reinterpret_cast<float*>(c2_lat_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
        float* gate = reinterpret_cast<float*>(c2_gate_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
        float* slat = reinterpret_cast<float*>(c2_slat_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
        float* sgate = reinterpret_cast<float*>(c2_sgate_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
        if ((c2_head_dim & 3) == 0 &&
            ((reinterpret_cast<uintptr_t>(lat) | reinterpret_cast<uintptr_t>(gate) |
              reinterpret_cast<uintptr_t>(slat) | reinterpret_cast<uintptr_t>(sgate)) & 15u) == 0u) {
            const int vec_d = c2_head_dim >> 2;
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4* lat4 = reinterpret_cast<float4*>(lat);
            float4* gate4 = reinterpret_cast<float4*>(gate);
            float4* slat4 = reinterpret_cast<float4*>(slat);
            float4* sgate4 = reinterpret_cast<float4*>(sgate);
            for (int d = tid; d < vec_d; d += kResetThreads) {
                lat4[d] = z4;
                gate4[d] = z4;
                slat4[d] = z4;
                sgate4[d] = z4;
            }
        } else {
            for (int d = tid; d < c2_head_dim; d += kResetThreads) {
                lat[d] = 0.0f;
                gate[d] = 0.0f;
                slat[d] = 0.0f;
                sgate[d] = 0.0f;
            }
        }
    }

    if (reset_page_tables) {
        if (slot_pt_mla && pt_mla_cols > 0) {
            int32_t* row = slot_pt_mla + static_cast<int64_t>(slot) * pt_mla_stride;
            if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
                const int32_t vec_cnt = pt_mla_cols >> 2;
                int4* rv = reinterpret_cast<int4*>(row);
                const int4 neg1 = make_int4(-1, -1, -1, -1);
                for (int32_t vi = tid; vi < vec_cnt; vi += kResetThreads) rv[vi] = neg1;
                for (int32_t j = (vec_cnt << 2) + tid; j < pt_mla_cols; j += kResetThreads) row[j] = -1;
            } else {
                for (int32_t j = tid; j < pt_mla_cols; j += kResetThreads) row[j] = -1;
            }
        }
        if (slot_pt_idx && pt_idx_cols > 0) {
            int32_t* row = slot_pt_idx + static_cast<int64_t>(slot) * pt_idx_stride;
            if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
                const int32_t vec_cnt = pt_idx_cols >> 2;
                int4* rv = reinterpret_cast<int4*>(row);
                const int4 neg1 = make_int4(-1, -1, -1, -1);
                for (int32_t vi = tid; vi < vec_cnt; vi += kResetThreads) rv[vi] = neg1;
                for (int32_t j = (vec_cnt << 2) + tid; j < pt_idx_cols; j += kResetThreads) row[j] = -1;
            } else {
                for (int32_t j = tid; j < pt_idx_cols; j += kResetThreads) row[j] = -1;
            }
        }
    }
}

__global__ void handoff_save_meta_c2_kernel(
    int32_t slot,
    uint64_t position,
    int32_t num_swa_layers,
    int32_t early_cut_layer,
    int32_t num_hidden_layers,
    int64_t header_offset,
    int64_t c2_offset,
    int64_t c2_layer_bytes,
    int32_t c2_head_dim,
    int64_t lookback_offset,
    int32_t lookback_depth,
    const int32_t* __restrict__ swa_early_vb,
    const int32_t* __restrict__ swa_early_ve,
    const int32_t* __restrict__ swa_late_vb,
    const int32_t* __restrict__ swa_late_ve,
    const int32_t* __restrict__ swa_draft_vb,
    const int32_t* __restrict__ swa_draft_ve,
    const int64_t* __restrict__ rng_counter,
    const int32_t* __restrict__ engram_lookback,
    const uint64_t* __restrict__ c2_lat_ptrs,
    const uint64_t* __restrict__ c2_gate_ptrs,
    const uint64_t* __restrict__ c2_pos_ptrs,
    int32_t num_c2,
    uint8_t* __restrict__ dst_snapshot,
    int32_t* __restrict__ out_layer_beg,
    int32_t* __restrict__ out_layer_end) {
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t eb = swa_early_vb[slot];
    const int32_t ee = swa_early_ve[slot];
    const int32_t lb = swa_late_vb[slot];
    const int32_t le = swa_late_ve[slot];
    const int32_t db = swa_draft_vb[slot];
    const int32_t de = swa_draft_ve[slot];

    if (tid == 0) {
        SnapshotHeader hdr;
        hdr.position = position;
        hdr.early_beg = static_cast<uint32_t>(eb);
        hdr.early_end = static_cast<uint32_t>(ee);
        hdr.late_beg = static_cast<uint32_t>(lb);
        hdr.late_end = static_cast<uint32_t>(le);
        hdr.draft_beg = static_cast<uint32_t>(db);
        hdr.draft_end = static_cast<uint32_t>(de);
        hdr.rng_counter = rng_counter[slot];
        hdr.lookback_len = static_cast<uint32_t>(lookback_depth);
        hdr.reserved = 0u;
        const uint8_t* hbytes = reinterpret_cast<const uint8_t*>(&hdr);
        uint8_t* dst_hdr = dst_snapshot + header_offset;
        for (int i = 0; i < static_cast<int>(sizeof(SnapshotHeader)); ++i) {
            dst_hdr[i] = hbytes[i];
        }
        int32_t* dst_lb = reinterpret_cast<int32_t*>(dst_snapshot + lookback_offset);
        const int32_t* src_lb = engram_lookback + static_cast<int64_t>(slot) * lookback_depth;
        for (int i = 0; i < lookback_depth; ++i) {
            dst_lb[i] = src_lb[i];
        }
    }

    for (int lid = tid; lid < num_swa_layers; lid += kHandoffThreads) {
        if (lid >= num_hidden_layers) {
            out_layer_beg[lid] = db;
            out_layer_end[lid] = de;
        } else if (lid >= early_cut_layer) {
            out_layer_beg[lid] = lb;
            out_layer_end[lid] = le;
        } else {
            out_layer_beg[lid] = eb;
            out_layer_end[lid] = ee;
        }
    }

    const int64_t lat_bytes = static_cast<int64_t>(c2_head_dim) * 4;
    for (int l = 0; l < num_c2; ++l) {
        uint8_t* base = dst_snapshot + c2_offset + static_cast<int64_t>(l) * c2_layer_bytes;
        float* dst_lat = reinterpret_cast<float*>(base);
        float* dst_gate = reinterpret_cast<float*>(base + lat_bytes);
        const int32_t pos_val = reinterpret_cast<const int32_t*>(c2_pos_ptrs[l])[slot];
        if (pos_val >= 0) {
            const float* src_lat = reinterpret_cast<const float*>(c2_lat_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
            const float* src_gate = reinterpret_cast<const float*>(c2_gate_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
            for (int d = tid; d < c2_head_dim; d += kHandoffThreads) {
                dst_lat[d] = src_lat[d];
                dst_gate[d] = src_gate[d];
            }
        } else {
            for (int d = tid; d < c2_head_dim; d += kHandoffThreads) {
                dst_lat[d] = 0.0f;
                dst_gate[d] = 0.0f;
            }
        }
        if (tid == 0) {
            int32_t* dst_pos = reinterpret_cast<int32_t*>(base + 2 * lat_bytes);
            *dst_pos = pos_val;
        }
    }
}

// Rebuild an Engram lookback row in canonical right-aligned chronological order
// with -1 in unused leading slots. When authoritative `prev_tokens` are supplied
// (`prev_count > 0`), the full row is rebuilt without retaining snapshot tail tokens
// and without deduplicating adjacent equal tokens.
__device__ __forceinline__ void restore_engram_lookback_row(
    int32_t* dst_lb,
    const int32_t* src_lb,
    bool use_snapshot,
    int32_t lookback_depth,
    int32_t prev_count,
    int32_t prev0,
    int32_t prev1,
    int32_t prev2) {
    if (lookback_depth <= 0) return;

    if (prev_count > 0) {
        const int32_t prev_vals[3] = {prev0, prev1, prev2};
        const int32_t n_in = (prev_count < 3) ? prev_count : 3;
        int32_t valid[3];
        int32_t vcnt = 0;
        for (int32_t i = 0; i < n_in; ++i) {
            if (prev_vals[i] >= 0) {
                valid[vcnt++] = prev_vals[i];
            }
        }
        const int32_t keep = (vcnt < lookback_depth) ? vcnt : lookback_depth;
        const int32_t src_start = vcnt - keep;
        const int32_t pad = lookback_depth - keep;
        for (int32_t i = 0; i < lookback_depth; ++i) {
            dst_lb[i] = (i < pad) ? -1 : valid[src_start + (i - pad)];
        }
        return;
    }

    if (use_snapshot && src_lb != nullptr) {
        constexpr int32_t kMaxNormDepth = 8;
        if (lookback_depth <= kMaxNormDepth) {
            int32_t valid[kMaxNormDepth];
            int32_t vcnt = 0;
            for (int32_t i = 0; i < lookback_depth; ++i) {
                const int32_t tok = src_lb[i];
                if (tok >= 0) {
                    valid[vcnt++] = tok;
                }
            }
            const int32_t pad = lookback_depth - vcnt;
            for (int32_t i = 0; i < lookback_depth; ++i) {
                dst_lb[i] = (i < pad) ? -1 : valid[i - pad];
            }
        } else {
            for (int32_t i = 0; i < lookback_depth; ++i) {
                dst_lb[i] = src_lb[i];
            }
        }
        return;
    }

    for (int32_t i = 0; i < lookback_depth; ++i) {
        dst_lb[i] = -1;
    }
}

__global__ void handoff_load_meta_c2_kernel(
    int32_t slot,
    uint64_t position,
    int32_t num_swa_layers,
    int32_t early_cut_layer,
    int32_t num_hidden_layers,
    int64_t header_offset,
    int64_t c2_offset,
    int64_t c2_layer_bytes,
    int32_t c2_head_dim,
    int64_t lookback_offset,
    int32_t lookback_depth,
    int32_t prev_count,
    int32_t prev0,
    int32_t prev1,
    int32_t prev2,
    const uint8_t* __restrict__ src_snapshot,
    int32_t* __restrict__ swa_early_vb,
    int32_t* __restrict__ swa_early_ve,
    int32_t* __restrict__ swa_late_vb,
    int32_t* __restrict__ swa_late_ve,
    int32_t* __restrict__ swa_draft_vb,
    int32_t* __restrict__ swa_draft_ve,
    int64_t* __restrict__ rng_counter,
    int32_t* __restrict__ engram_lookback,
    const uint64_t* __restrict__ c2_lat_ptrs,
    const uint64_t* __restrict__ c2_gate_ptrs,
    const uint64_t* __restrict__ c2_pos_ptrs,
    const uint64_t* __restrict__ c2_spos_ptrs,
    int32_t num_c2,
    int32_t* __restrict__ out_layer_beg,
    int32_t* __restrict__ out_layer_end) {
    const int tid = static_cast<int>(threadIdx.x);

    SnapshotHeader hdr;
    const uint8_t* src_hdr = src_snapshot + header_offset;
    uint8_t* hbytes = reinterpret_cast<uint8_t*>(&hdr);
    for (int i = 0; i < static_cast<int>(sizeof(SnapshotHeader)); ++i) {
        hbytes[i] = src_hdr[i];
    }

    const bool matched = (hdr.position == position);
    const int32_t pos_i32 = static_cast<int32_t>(position);
    int32_t eb = pos_i32, ee = pos_i32;
    int32_t lb = pos_i32, le = pos_i32;
    int32_t db = pos_i32, de = pos_i32;
    if (matched) {
        if (static_cast<int32_t>(hdr.early_end) > static_cast<int32_t>(hdr.early_beg)) {
            eb = static_cast<int32_t>(hdr.early_beg);
            ee = static_cast<int32_t>(hdr.early_end);
        }
        if (static_cast<int32_t>(hdr.late_end) > static_cast<int32_t>(hdr.late_beg)) {
            lb = static_cast<int32_t>(hdr.late_beg);
            le = static_cast<int32_t>(hdr.late_end);
        }
        if (static_cast<int32_t>(hdr.draft_end) > static_cast<int32_t>(hdr.draft_beg)) {
            db = static_cast<int32_t>(hdr.draft_beg);
            de = static_cast<int32_t>(hdr.draft_end);
        }
    }

    if (tid == 0) {
        rng_counter[slot] = matched ? hdr.rng_counter : 0;
        swa_early_vb[slot] = eb;
        swa_early_ve[slot] = ee;
        swa_late_vb[slot] = lb;
        swa_late_ve[slot] = le;
        swa_draft_vb[slot] = db;
        swa_draft_ve[slot] = de;

        const int32_t* src_lb = reinterpret_cast<const int32_t*>(src_snapshot + lookback_offset);
        int32_t* dst_lb = engram_lookback + static_cast<int64_t>(slot) * lookback_depth;
        restore_engram_lookback_row(
            dst_lb, src_lb, matched, lookback_depth, prev_count, prev0, prev1, prev2);
    }

    for (int lid = tid; lid < num_swa_layers; lid += kHandoffThreads) {
        if (!matched) {
            out_layer_beg[lid] = pos_i32;
            out_layer_end[lid] = pos_i32;
        } else if (lid >= num_hidden_layers) {
            out_layer_beg[lid] = db;
            out_layer_end[lid] = de;
        } else if (lid >= early_cut_layer) {
            out_layer_beg[lid] = lb;
            out_layer_end[lid] = le;
        } else {
            out_layer_beg[lid] = eb;
            out_layer_end[lid] = ee;
        }
    }

    const int64_t lat_bytes = static_cast<int64_t>(c2_head_dim) * 4;
    for (int l = 0; l < num_c2; ++l) {
        if (matched) {
            const uint8_t* base = src_snapshot + c2_offset + static_cast<int64_t>(l) * c2_layer_bytes;
            const float* src_lat = reinterpret_cast<const float*>(base);
            const float* src_gate = reinterpret_cast<const float*>(base + lat_bytes);
            float* dst_lat = reinterpret_cast<float*>(c2_lat_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
            float* dst_gate = reinterpret_cast<float*>(c2_gate_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
            for (int d = tid; d < c2_head_dim; d += kHandoffThreads) {
                dst_lat[d] = src_lat[d];
                dst_gate[d] = src_gate[d];
            }
            if (tid == 0) {
                const int32_t* src_pos = reinterpret_cast<const int32_t*>(base + 2 * lat_bytes);
                reinterpret_cast<int32_t*>(c2_pos_ptrs[l])[slot] = *src_pos;
            }
        } else if (tid == 0) {
            reinterpret_cast<int32_t*>(c2_pos_ptrs[l])[slot] = -1;
        }
        if (tid == 0) {
            reinterpret_cast<int32_t*>(c2_spos_ptrs[l])[slot] = -1;
        }
    }
}

// A cut may follow a truncated restore. Only contiguous rows ending at
// the requested cut can be used, even when the directory offers a full window.
__device__ __forceinline__ int32_t frontier_begin(
    int32_t lo, int32_t hi, uint32_t saved_lo, uint32_t saved_hi,
    uint64_t position, bool valid_header) {
    if (!valid_header || saved_hi != position || saved_lo >= static_cast<uint32_t>(hi) ||
        static_cast<uint32_t>(hi) > saved_hi || saved_hi - saved_lo > 128u) {
        return hi;
    }
    return max(lo, static_cast<int32_t>(saved_lo));
}

__global__ void __launch_bounds__(kHandoffThreads) frontier_load_meta_c2_kernel(
    int32_t slot,
    int32_t early_beg,
    int32_t early_end,
    int32_t late_beg,
    int32_t late_end,
    int32_t draft_beg,
    int32_t draft_end,
    int32_t num_swa_layers,
    int32_t early_cut_layer,
    int32_t num_hidden_layers,
    int64_t header_offset,
    int64_t c2_offset,
    int64_t c2_layer_bytes,
    int32_t c2_head_dim,
    int32_t lookback_depth,
    bool copy_c2_pending,
    int32_t expected_c2_pos,
    int32_t prev_count,
    int32_t prev0,
    int32_t prev1,
    int32_t prev2,
    const uint8_t* __restrict__ src_snapshot,
    int32_t* __restrict__ swa_early_vb,
    int32_t* __restrict__ swa_early_ve,
    int32_t* __restrict__ swa_late_vb,
    int32_t* __restrict__ swa_late_ve,
    int32_t* __restrict__ swa_draft_vb,
    int32_t* __restrict__ swa_draft_ve,
    int32_t* __restrict__ engram_lookback,
    const uint64_t* __restrict__ c2_lat_ptrs,
    const uint64_t* __restrict__ c2_gate_ptrs,
    const uint64_t* __restrict__ c2_pos_ptrs,
    const uint64_t* __restrict__ c2_spos_ptrs,
    int32_t num_c2,
    int32_t* __restrict__ out_layer_beg,
    int32_t* __restrict__ out_layer_end) {
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t lat_bytes = static_cast<int64_t>(c2_head_dim) * 4;

    SnapshotHeader hdr;
    uint8_t* bytes = reinterpret_cast<uint8_t*>(&hdr);
    #pragma unroll
    for (int i = 0; i < static_cast<int>(sizeof(hdr)); ++i) {
        bytes[i] = src_snapshot[header_offset + i];
    }
    const bool valid_header = hdr.reserved == 0 && hdr.lookback_len == static_cast<uint32_t>(lookback_depth);
    early_beg = frontier_begin(early_beg, early_end, hdr.early_beg, hdr.early_end, hdr.position, valid_header);
    late_beg = frontier_begin(late_beg, late_end, hdr.late_beg, hdr.late_end, hdr.position, valid_header);
    draft_beg = frontier_begin(draft_beg, draft_end, hdr.draft_beg, hdr.draft_end, hdr.position, valid_header);

    __shared__ int s_do_copy_c2;

    if (tid == 0) {
        swa_early_vb[slot] = early_beg;
        swa_early_ve[slot] = early_end;
        swa_late_vb[slot] = late_beg;
        swa_late_ve[slot] = late_end;
        swa_draft_vb[slot] = draft_beg;
        swa_draft_ve[slot] = draft_end;

        int32_t* dst_lb = engram_lookback + static_cast<int64_t>(slot) * lookback_depth;
        restore_engram_lookback_row(
            dst_lb, nullptr, false, lookback_depth, prev_count, prev0, prev1, prev2);

        int ok = (copy_c2_pending && expected_c2_pos >= 0 && ((expected_c2_pos & 1) == 0) && num_c2 > 0) ? 1 : 0;
        if (ok) {
            if (!valid_header || hdr.position != static_cast<uint64_t>(expected_c2_pos) + 1) {
                ok = 0;
            } else {
                for (int l = 0; l < num_c2; ++l) {
                    const uint8_t* base = src_snapshot + c2_offset + static_cast<int64_t>(l) * c2_layer_bytes;
                    int32_t sp = -1;
                    const uint8_t* sp_bytes = base + 2 * lat_bytes;
                    uint8_t* dst_sp = reinterpret_cast<uint8_t*>(&sp);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst_sp[i] = sp_bytes[i];
                    }
                    if (sp != expected_c2_pos) {
                        ok = 0;
                        break;
                    }
                }
            }
        }
        s_do_copy_c2 = ok;
    }

    for (int lid = tid; lid < num_swa_layers; lid += kHandoffThreads) {
        if (lid >= num_hidden_layers) {
            out_layer_beg[lid] = draft_beg;
            out_layer_end[lid] = draft_end;
        } else if (lid >= early_cut_layer) {
            out_layer_beg[lid] = late_beg;
            out_layer_end[lid] = late_end;
        } else {
            out_layer_beg[lid] = early_beg;
            out_layer_end[lid] = early_end;
        }
    }

    __syncthreads();
    const bool do_copy_c2 = (s_do_copy_c2 != 0);

    for (int l = 0; l < num_c2; ++l) {
        float* dst_lat = reinterpret_cast<float*>(c2_lat_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
        float* dst_gate = reinterpret_cast<float*>(c2_gate_ptrs[l]) + static_cast<int64_t>(slot) * c2_head_dim;
        if (do_copy_c2) {
            const uint8_t* base = src_snapshot + c2_offset + static_cast<int64_t>(l) * c2_layer_bytes;
            const float* src_lat = reinterpret_cast<const float*>(base);
            const float* src_gate = reinterpret_cast<const float*>(base + lat_bytes);
            if ((c2_head_dim & 3) == 0 &&
                ((reinterpret_cast<uintptr_t>(src_lat) | reinterpret_cast<uintptr_t>(src_gate) |
                  reinterpret_cast<uintptr_t>(dst_lat) | reinterpret_cast<uintptr_t>(dst_gate)) & 15u) == 0u) {
                const int vec_d = c2_head_dim >> 2;
                const float4* sl4 = reinterpret_cast<const float4*>(src_lat);
                const float4* sg4 = reinterpret_cast<const float4*>(src_gate);
                float4* dl4 = reinterpret_cast<float4*>(dst_lat);
                float4* dg4 = reinterpret_cast<float4*>(dst_gate);
                for (int d = tid; d < vec_d; d += kHandoffThreads) {
                    dl4[d] = sl4[d];
                    dg4[d] = sg4[d];
                }
            } else {
                for (int d = tid; d < c2_head_dim; d += kHandoffThreads) {
                    dst_lat[d] = src_lat[d];
                    dst_gate[d] = src_gate[d];
                }
            }
            if (tid == 0) {
                reinterpret_cast<int32_t*>(c2_pos_ptrs[l])[slot] = expected_c2_pos;
            }
        } else {
            if ((c2_head_dim & 3) == 0 &&
                ((reinterpret_cast<uintptr_t>(dst_lat) | reinterpret_cast<uintptr_t>(dst_gate)) & 15u) == 0u) {
                const int vec_d = c2_head_dim >> 2;
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4* dl4 = reinterpret_cast<float4*>(dst_lat);
                float4* dg4 = reinterpret_cast<float4*>(dst_gate);
                for (int d = tid; d < vec_d; d += kHandoffThreads) {
                    dl4[d] = z4;
                    dg4[d] = z4;
                }
            } else {
                for (int d = tid; d < c2_head_dim; d += kHandoffThreads) {
                    dst_lat[d] = 0.0f;
                    dst_gate[d] = 0.0f;
                }
            }
            if (tid == 0) {
                reinterpret_cast<int32_t*>(c2_pos_ptrs[l])[slot] = -1;
            }
        }
        if (tid == 0) {
            reinterpret_cast<int32_t*>(c2_spos_ptrs[l])[slot] = -1;
        }
    }
}

template <typename T>
const T* opt_const_ptr(const std::optional<torch::Tensor>& t) {
    if (t.has_value() && t->defined() && t->numel() > 0) {
        return t->data_ptr<T>();
    }
    return nullptr;
}

template <typename T>
T* opt_mut_ptr(const std::optional<torch::Tensor>& t) {
    if (t.has_value() && t->defined() && t->numel() > 0) {
        return t->data_ptr<T>();
    }
    return nullptr;
}

}  // namespace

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
    const std::optional<torch::Tensor>& out_page_table_idx,
    const std::optional<torch::Tensor>& out_page_counts_idx,
    const std::optional<torch::Tensor>& out_causal_lim_1,
    const std::optional<torch::Tensor>& out_causal_lim_2,
    int64_t sentinel_req,
    const std::optional<torch::Tensor>& out_committed_tokens,
    const std::optional<torch::Tensor>& out_seq_lens,
    const std::optional<torch::Tensor>& out_anchor_positions,
    int64_t vocab_size,
    const std::optional<torch::Tensor>& out_new_ends,
    const std::optional<torch::Tensor>& out_comp_seq_lens_c1,
    const std::optional<torch::Tensor>& out_comp_seq_lens_c2) {
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.scalar_type() == torch::kInt32 &&
                    req_slot_ids.is_contiguous(),
                "req_slot_ids must be contiguous int32 CUDA tensor");
    TORCH_CHECK(positions_i32.is_cuda() && positions_i32.scalar_type() == torch::kInt32 &&
                    positions_i32.is_contiguous(),
                "positions_i32 must be contiguous int32 CUDA tensor");
    TORCH_CHECK(row_requests.is_cuda() && row_requests.scalar_type() == torch::kInt32 &&
                    row_requests.is_contiguous(),
                "row_requests must be contiguous int32 CUDA tensor");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.scalar_type() == torch::kInt32 &&
                    query_spans.is_contiguous(),
                "query_spans must be contiguous int32 CUDA tensor");

    const int32_t req_cap = static_cast<int32_t>(req_slot_ids.numel());
    const int32_t row_cap = static_cast<int32_t>(positions_i32.numel());
    if (req_cap == 0 && row_cap == 0) return;
    const auto device = req_slot_ids.device();
    TORCH_CHECK(positions_i32.device() == device && row_requests.device() == device &&
                    row_requests.numel() >= row_cap,
                "positions and row_requests must cover all rows on the slot device");
    TORCH_CHECK(query_spans.device() == device &&
                    query_spans.numel() >= static_cast<int64_t>(req_cap) * 3,
                "query_spans must be contiguous int32 CUDA tensor with >= 3*req_cap elements on the slot device");
    TORCH_CHECK(sentinel_req >= -1 && sentinel_req <= INT32_MAX, "invalid sentinel_req");
    TORCH_CHECK(vocab_size >= 0 && vocab_size <= INT32_MAX, "invalid vocab_size");
    if (out_committed_tokens.has_value() && out_committed_tokens->defined() && out_committed_tokens->numel() > 0) {
        TORCH_CHECK(out_committed_tokens->device() == device && out_committed_tokens->scalar_type() == torch::kInt32 &&
                        out_committed_tokens->is_contiguous() && out_committed_tokens->numel() >= req_cap,
                    "out_committed_tokens must be contiguous int32 CUDA tensor with >= req_cap elements");
    }
    if (out_seq_lens.has_value() && out_seq_lens->defined() && out_seq_lens->numel() > 0) {
        TORCH_CHECK(out_seq_lens->device() == device && out_seq_lens->scalar_type() == torch::kInt32 &&
                        out_seq_lens->is_contiguous() && out_seq_lens->numel() >= req_cap,
                    "out_seq_lens must be contiguous int32 CUDA tensor with >= req_cap elements");
    }
    if (out_anchor_positions.has_value() && out_anchor_positions->defined() && out_anchor_positions->numel() > 0) {
        TORCH_CHECK(out_anchor_positions->device() == device && out_anchor_positions->scalar_type() == torch::kInt32 &&
                        out_anchor_positions->is_contiguous() && out_anchor_positions->numel() >= req_cap,
                    "out_anchor_positions must be contiguous int32 CUDA tensor with >= req_cap elements");
    }
    if (out_new_ends.has_value() && out_new_ends->defined() && out_new_ends->numel() > 0) {
        TORCH_CHECK(out_new_ends->device() == device && out_new_ends->scalar_type() == torch::kInt32 &&
                        out_new_ends->is_contiguous() && out_new_ends->numel() >= req_cap,
                    "out_new_ends must be contiguous int32 CUDA tensor with >= req_cap elements");
    }
    if (out_comp_seq_lens_c1.has_value() && out_comp_seq_lens_c1->defined() && out_comp_seq_lens_c1->numel() > 0) {
        TORCH_CHECK(out_comp_seq_lens_c1->device() == device &&
                        out_comp_seq_lens_c1->scalar_type() == torch::kInt32 &&
                        out_comp_seq_lens_c1->is_contiguous() && out_comp_seq_lens_c1->numel() >= req_cap,
                    "out_comp_seq_lens_c1 must be contiguous int32 CUDA tensor with >= req_cap elements");
    }
    if (out_comp_seq_lens_c2.has_value() && out_comp_seq_lens_c2->defined() && out_comp_seq_lens_c2->numel() > 0) {
        TORCH_CHECK(out_comp_seq_lens_c2->device() == device &&
                        out_comp_seq_lens_c2->scalar_type() == torch::kInt32 &&
                        out_comp_seq_lens_c2->is_contiguous() && out_comp_seq_lens_c2->numel() >= req_cap,
                    "out_comp_seq_lens_c2 must be contiguous int32 CUDA tensor with >= req_cap elements");
    }
    if (out_causal_lim_1.has_value() && out_causal_lim_1->defined() && out_causal_lim_1->numel() > 0) {
        TORCH_CHECK(out_causal_lim_1->device() == device && out_causal_lim_1->scalar_type() == torch::kInt32 &&
                        out_causal_lim_1->is_contiguous() && out_causal_lim_1->numel() >= row_cap,
                    "out_causal_lim_1 must be contiguous int32 CUDA tensor with >= row_cap elements");
    }
    if (out_causal_lim_2.has_value() && out_causal_lim_2->defined() && out_causal_lim_2->numel() > 0) {
        TORCH_CHECK(out_causal_lim_2->device() == device && out_causal_lim_2->scalar_type() == torch::kInt32 &&
                        out_causal_lim_2->is_contiguous() && out_causal_lim_2->numel() >= row_cap,
                    "out_causal_lim_2 must be contiguous int32 CUDA tensor with >= row_cap elements");
    }

    int32_t max_seqs = 0;
    if (ws_draft_vb.has_value() && ws_draft_vb->defined()) {
        max_seqs = static_cast<int32_t>(ws_draft_vb->size(0));
    } else if (ws_early_vb.has_value() && ws_early_vb->defined()) {
        max_seqs = static_cast<int32_t>(ws_early_vb->size(0));
    } else if (ws_pt_mla.has_value() && ws_pt_mla->defined()) {
        max_seqs = static_cast<int32_t>(ws_pt_mla->size(0));
    } else if (ws_pt_idx.has_value() && ws_pt_idx->defined()) {
        max_seqs = static_cast<int32_t>(ws_pt_idx->size(0));
    } else if (ws_rng_seed.has_value() && ws_rng_seed->defined()) {
        max_seqs = static_cast<int32_t>(ws_rng_seed->size(0));
    }

    auto check_pt_2d = [&](const std::optional<torch::Tensor>& t, int32_t min_rows, const char* name) {
        if (t.has_value() && t->defined()) {
            const auto& table = *t;
            TORCH_CHECK(table.is_cuda() && table.device() == device &&
                            table.scalar_type() == torch::kInt32 && table.dim() == 2 &&
                            table.size(0) >= min_rows && table.stride(1) == 1 &&
                            table.stride(0) >= table.size(1),
                        name, " must be 2D int32 CUDA tensor with dense non-overlapping rows on the slot device");
        }
    };
    auto check_pt_counts = [&](const std::optional<torch::Tensor>& t, int32_t min_elems, const char* name) {
        if (t.has_value() && t->defined()) {
            const auto& counts = *t;
            TORCH_CHECK(counts.is_cuda() && counts.device() == device &&
                            counts.scalar_type() == torch::kInt32 && counts.is_contiguous() &&
                            counts.numel() >= min_elems,
                        name, " must be contiguous int32 CUDA tensor covering all rows on the slot device");
        }
    };
    check_pt_2d(out_page_table, req_cap, "out_page_table");
    check_pt_2d(out_page_table_idx, req_cap, "out_page_table_idx");
    check_pt_2d(ws_pt_mla, max_seqs, "ws_pt_mla");
    check_pt_2d(ws_pt_idx, max_seqs, "ws_pt_idx");
    check_pt_counts(out_page_counts, req_cap, "out_page_counts");
    check_pt_counts(out_page_counts_idx, req_cap, "out_page_counts_idx");
    check_pt_counts(ws_pt_counts_mla, max_seqs, "ws_pt_counts_mla");
    check_pt_counts(ws_pt_counts_idx, max_seqs, "ws_pt_counts_idx");

    const int64_t ws_draft_stride =
        (ws_draft_tokens.has_value() && ws_draft_tokens->defined() && ws_draft_tokens->dim() == 2)
            ? ws_draft_tokens->stride(0)
            : 0;
    const int64_t out_draft_mat_stride =
        (out_draft_mat.has_value() && out_draft_mat->defined() && out_draft_mat->dim() == 2)
            ? out_draft_mat->stride(0)
            : 0;
    const int64_t ws_pt_mla_stride =
        (ws_pt_mla.has_value() && ws_pt_mla->defined() && ws_pt_mla->dim() == 2)
            ? ws_pt_mla->stride(0)
            : 0;
    const int32_t ws_pt_mla_cols =
        (ws_pt_mla.has_value() && ws_pt_mla->defined() && ws_pt_mla->dim() == 2)
            ? static_cast<int32_t>(ws_pt_mla->size(1))
            : 0;
    const int64_t ws_pt_idx_stride =
        (ws_pt_idx.has_value() && ws_pt_idx->defined() && ws_pt_idx->dim() == 2)
            ? ws_pt_idx->stride(0)
            : 0;
    const int32_t ws_pt_idx_cols =
        (ws_pt_idx.has_value() && ws_pt_idx->defined() && ws_pt_idx->dim() == 2)
            ? static_cast<int32_t>(ws_pt_idx->size(1))
            : 0;
    const int64_t out_pt_stride =
        (out_page_table.has_value() && out_page_table->defined() && out_page_table->dim() == 2)
            ? out_page_table->stride(0)
            : 0;
    const int32_t out_pt_cols =
        (out_page_table.has_value() && out_page_table->defined() && out_page_table->dim() == 2)
            ? static_cast<int32_t>(out_page_table->size(1))
            : 0;
    const int64_t out_pt_idx_stride =
        (out_page_table_idx.has_value() && out_page_table_idx->defined() && out_page_table_idx->dim() == 2)
            ? out_page_table_idx->stride(0)
            : 0;
    const int32_t out_pt_idx_cols =
        (out_page_table_idx.has_value() && out_page_table_idx->defined() && out_page_table_idx->dim() == 2)
            ? static_cast<int32_t>(out_page_table_idx->size(1))
            : 0;

    const int32_t cr1_i = static_cast<int32_t>(cr1);
    const int32_t cr2_i = static_cast<int32_t>(cr2);
    const int32_t rpp1_i = (cr1_i > 0) ? static_cast<int32_t>(page_tokens / cr1_i) : 0;
    const int32_t rpp2_i = (cr2_i > 0) ? static_cast<int32_t>(page_tokens / cr2_i) : 0;
    TORCH_CHECK(!opt_mut_ptr<int64_t>(out_idx_map_1) || rpp1_i > 0, "invalid page_tokens or cr1");
    TORCH_CHECK(!opt_mut_ptr<int64_t>(out_idx_map_2) || rpp2_i > 0, "invalid page_tokens or cr2");
    const int32_t rpp1_shift = (rpp1_i > 0 && (rpp1_i & (rpp1_i - 1)) == 0) ? __builtin_ctz(static_cast<unsigned>(rpp1_i)) : -1;
    const int32_t rpp2_shift = (rpp2_i > 0 && (rpp2_i & (rpp2_i - 1)) == 0) ? __builtin_ctz(static_cast<unsigned>(rpp2_i)) : -1;

    const c10::cuda::CUDAGuard device_guard(req_slot_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int32_t row_blocks = (row_cap + kGatherThreads - 1) / kGatherThreads;
    const unsigned grid_x = static_cast<unsigned>(req_cap > row_blocks ? req_cap : (row_blocks > 0 ? row_blocks : 1));

    gather_step_workspace_state_kernel<<<grid_x, kGatherThreads, 0, stream>>>(
        req_slot_ids.data_ptr<int32_t>(),
        positions_i32.data_ptr<int32_t>(),
        row_requests.data_ptr<int32_t>(),
        query_spans.data_ptr<int32_t>(),
        device_rows.data_ptr<int32_t>(),
        device_requests.data_ptr<int32_t>(),
        gather_flags.data_ptr<int32_t>(),
        opt_const_ptr<int32_t>(input_source_flags),
        opt_const_ptr<int32_t>(ws_early_vb),
        opt_const_ptr<int32_t>(ws_early_ve),
        opt_const_ptr<int32_t>(ws_late_vb),
        opt_const_ptr<int32_t>(ws_late_ve),
        opt_const_ptr<int32_t>(ws_draft_vb),
        opt_const_ptr<int32_t>(ws_draft_ve),
        opt_const_ptr<int64_t>(ws_rng_seed),
        opt_const_ptr<int64_t>(ws_rng_counter),
        opt_const_ptr<float>(ws_draft_q_stats),
        opt_const_ptr<int32_t>(ws_last_sampled),
        opt_const_ptr<int32_t>(ws_draft_tokens),
        ws_draft_stride,
        opt_const_ptr<int32_t>(ws_pt_mla),
        ws_pt_mla_stride,
        ws_pt_mla_cols,
        opt_const_ptr<int32_t>(ws_pt_idx),
        ws_pt_idx_stride,
        ws_pt_idx_cols,
        opt_const_ptr<int32_t>(ws_pt_counts_mla),
        opt_const_ptr<int32_t>(ws_pt_counts_idx),
        out_safe_slot_idx.data_ptr<int64_t>(),
        out_positions_i64.data_ptr<int64_t>(),
        out_input_ids.data_ptr<int32_t>(),
        opt_mut_ptr<int32_t>(out_anchors),
        opt_mut_ptr<int32_t>(out_draft_mat),
        out_draft_mat_stride,
        opt_mut_ptr<int32_t>(out_early_vb),
        opt_mut_ptr<int32_t>(out_early_ve),
        opt_mut_ptr<int32_t>(out_late_vb),
        opt_mut_ptr<int32_t>(out_late_ve),
        opt_mut_ptr<int32_t>(out_draft_vb),
        opt_mut_ptr<int32_t>(out_draft_ve),
        opt_mut_ptr<int64_t>(out_rng_seed),
        opt_mut_ptr<int64_t>(out_rng_counter),
        opt_mut_ptr<float>(out_q_stats),
        opt_mut_ptr<int32_t>(out_page_table),
        out_pt_stride,
        out_pt_cols,
        opt_mut_ptr<int32_t>(out_page_counts),
        opt_mut_ptr<int32_t>(out_page_table_idx),
        out_pt_idx_stride,
        out_pt_idx_cols,
        opt_mut_ptr<int32_t>(out_page_counts_idx),
        opt_mut_ptr<int64_t>(out_idx_map_1),
        cr1_i,
        rpp1_i,
        rpp1_shift,
        opt_mut_ptr<int64_t>(out_idx_map_2),
        cr2_i,
        rpp2_i,
        rpp2_shift,
        opt_mut_ptr<int32_t>(out_causal_lim_1),
        opt_mut_ptr<int32_t>(out_causal_lim_2),
        opt_mut_ptr<int32_t>(out_committed_tokens),
        opt_mut_ptr<int32_t>(out_seq_lens),
        opt_mut_ptr<int32_t>(out_new_ends),
        opt_mut_ptr<int32_t>(out_comp_seq_lens_c1),
        opt_mut_ptr<int32_t>(out_comp_seq_lens_c2),
        opt_mut_ptr<int32_t>(out_anchor_positions),
        static_cast<int32_t>(sentinel_req),
        static_cast<int32_t>(vocab_size),
        req_cap,
        row_cap,
        max_seqs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    const std::optional<torch::Tensor>& ws_confidence_probs) {
    TORCH_CHECK(slot_ids.is_cuda() && slot_ids.scalar_type() == torch::kInt32 &&
                    slot_ids.is_contiguous(),
                "slot_ids must be contiguous int32 CUDA tensor");
    const int32_t num_slots = static_cast<int32_t>(slot_ids.numel());
    if (num_slots == 0) return;

    const int32_t max_seqs = static_cast<int32_t>(swa_early_vb.size(0));
    const int32_t lookback_depth =
        (engram_lookback.dim() == 2) ? static_cast<int32_t>(engram_lookback.size(1)) : 0;
    const int32_t draft_width =
        (draft_tokens.dim() == 2) ? static_cast<int32_t>(draft_tokens.size(1)) : 0;
    const int32_t q_stats_elems =
        (draft_q_stats.dim() >= 2) ? static_cast<int32_t>(draft_q_stats.numel() / max_seqs) : 0;
    const int32_t num_c2 =
        (c2_lat_ptrs_u64.has_value() && c2_lat_ptrs_u64->defined())
            ? static_cast<int32_t>(c2_lat_ptrs_u64->numel())
            : 0;
    const int64_t pt_mla_stride =
        (slot_pt_mla.has_value() && slot_pt_mla->defined() && slot_pt_mla->dim() == 2)
            ? slot_pt_mla->stride(0)
            : 0;
    const int64_t pt_idx_stride =
        (slot_pt_idx.has_value() && slot_pt_idx->defined() && slot_pt_idx->dim() == 2)
            ? slot_pt_idx->stride(0)
            : 0;
    const int32_t pt_mla_cols =
        (slot_pt_mla.has_value() && slot_pt_mla->defined() && slot_pt_mla->dim() == 2)
            ? static_cast<int32_t>(slot_pt_mla->size(1))
            : 0;
    const int32_t pt_idx_cols =
        (slot_pt_idx.has_value() && slot_pt_idx->defined() && slot_pt_idx->dim() == 2)
            ? static_cast<int32_t>(slot_pt_idx->size(1))
            : 0;
    int64_t conf_probs_stride = 0;
    int32_t conf_probs_cols = 0;
    const auto ws_device = swa_early_vb.device();
    TORCH_CHECK(slot_ids.device() == ws_device, "slot_ids must be on the workspace device");
    if (ws_confidence_probs.has_value() && ws_confidence_probs->defined()) {
        TORCH_CHECK(ws_confidence_probs->is_cuda() &&
                        ws_confidence_probs->device() == ws_device &&
                        ws_confidence_probs->scalar_type() == torch::kFloat32 &&
                        ws_confidence_probs->dim() == 2 &&
                        ws_confidence_probs->size(0) >= max_seqs &&
                        ws_confidence_probs->stride(1) == 1 &&
                        ws_confidence_probs->stride(0) >= ws_confidence_probs->size(1),
                    "ws_confidence_probs must be 2D CUDA float32 [>= max_seqs, K] on workspace device with non-overlapping contiguous rows");
        conf_probs_stride = ws_confidence_probs->stride(0);
        conf_probs_cols = static_cast<int32_t>(ws_confidence_probs->size(1));
    }

    const c10::cuda::CUDAGuard device_guard(ws_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    reset_slots_batch_kernel<<<static_cast<unsigned>(num_slots), kResetThreads, 0, stream>>>(
        slot_ids.data_ptr<int32_t>(),
        num_slots,
        static_cast<int32_t>(valid_start),
        max_seqs,
        swa_early_vb.data_ptr<int32_t>(),
        swa_early_ve.data_ptr<int32_t>(),
        swa_late_vb.data_ptr<int32_t>(),
        swa_late_ve.data_ptr<int32_t>(),
        swa_draft_vb.data_ptr<int32_t>(),
        swa_draft_ve.data_ptr<int32_t>(),
        engram_lookback.data_ptr<int32_t>(),
        lookback_depth,
        last_sampled_tokens.data_ptr<int32_t>(),
        draft_tokens.data_ptr<int32_t>(),
        draft_width,
        draft_q_stats.data_ptr<float>(),
        q_stats_elems,
        rng_seed.data_ptr<int64_t>(),
        rng_counter.data_ptr<int64_t>(),
        opt_const_ptr<int64_t>(init_rng_seeds),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_lat_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_gate_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_pos_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_slat_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_sgate_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_spos_ptrs_u64)),
        num_c2,
        static_cast<int32_t>(c2_head_dim),
        opt_mut_ptr<int32_t>(slot_pt_mla),
        pt_mla_stride,
        opt_mut_ptr<int32_t>(slot_pt_idx),
        pt_idx_stride,
        opt_mut_ptr<int32_t>(slot_pt_counts_mla),
        opt_mut_ptr<int32_t>(slot_pt_counts_idx),
        pt_mla_cols,
        pt_idx_cols,
        reset_page_tables,
        opt_mut_ptr<float>(ws_confidence_probs),
        conf_probs_stride,
        conf_probs_cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    torch::Tensor out_layer_end) {
    TORCH_CHECK(dst_snapshot.is_cuda() && dst_snapshot.scalar_type() == torch::kUInt8 &&
                    dst_snapshot.is_contiguous(),
                "dst_snapshot must be contiguous uint8 CUDA tensor");
    const int32_t lookback_depth =
        (engram_lookback.dim() == 2) ? static_cast<int32_t>(engram_lookback.size(1)) : 0;
    const int32_t num_c2 =
        (c2_lat_ptrs_u64.has_value() && c2_lat_ptrs_u64->defined())
            ? static_cast<int32_t>(c2_lat_ptrs_u64->numel())
            : 0;

    const c10::cuda::CUDAGuard device_guard(dst_snapshot.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    handoff_save_meta_c2_kernel<<<1, kHandoffThreads, 0, stream>>>(
        static_cast<int32_t>(slot),
        static_cast<uint64_t>(position),
        static_cast<int32_t>(num_swa_layers),
        static_cast<int32_t>(early_cut_layer),
        static_cast<int32_t>(num_hidden_layers),
        header_offset,
        c2_offset,
        c2_layer_bytes,
        static_cast<int32_t>(c2_head_dim),
        lookback_offset,
        lookback_depth,
        swa_early_vb.data_ptr<int32_t>(),
        swa_early_ve.data_ptr<int32_t>(),
        swa_late_vb.data_ptr<int32_t>(),
        swa_late_ve.data_ptr<int32_t>(),
        swa_draft_vb.data_ptr<int32_t>(),
        swa_draft_ve.data_ptr<int32_t>(),
        rng_counter.data_ptr<int64_t>(),
        engram_lookback.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_lat_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_gate_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_pos_ptrs_u64)),
        num_c2,
        dst_snapshot.data_ptr<uint8_t>(),
        out_layer_beg.data_ptr<int32_t>(),
        out_layer_end.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    torch::Tensor out_layer_end) {
    TORCH_CHECK(src_snapshot.is_cuda() && src_snapshot.scalar_type() == torch::kUInt8 &&
                    src_snapshot.is_contiguous(),
                "src_snapshot must be contiguous uint8 CUDA tensor");
    const int32_t lookback_depth =
        (engram_lookback.dim() == 2) ? static_cast<int32_t>(engram_lookback.size(1)) : 0;
    const int32_t num_c2 =
        (c2_lat_ptrs_u64.has_value() && c2_lat_ptrs_u64->defined())
            ? static_cast<int32_t>(c2_lat_ptrs_u64->numel())
            : 0;

    const c10::cuda::CUDAGuard device_guard(src_snapshot.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    handoff_load_meta_c2_kernel<<<1, kHandoffThreads, 0, stream>>>(
        static_cast<int32_t>(slot),
        static_cast<uint64_t>(position),
        static_cast<int32_t>(num_swa_layers),
        static_cast<int32_t>(early_cut_layer),
        static_cast<int32_t>(num_hidden_layers),
        header_offset,
        c2_offset,
        c2_layer_bytes,
        static_cast<int32_t>(c2_head_dim),
        lookback_offset,
        lookback_depth,
        static_cast<int32_t>(prev_count),
        static_cast<int32_t>(prev0),
        static_cast<int32_t>(prev1),
        static_cast<int32_t>(prev2),
        src_snapshot.data_ptr<uint8_t>(),
        swa_early_vb.data_ptr<int32_t>(),
        swa_early_ve.data_ptr<int32_t>(),
        swa_late_vb.data_ptr<int32_t>(),
        swa_late_ve.data_ptr<int32_t>(),
        swa_draft_vb.data_ptr<int32_t>(),
        swa_draft_ve.data_ptr<int32_t>(),
        rng_counter.data_ptr<int64_t>(),
        engram_lookback.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_lat_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_gate_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_pos_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_spos_ptrs_u64)),
        num_c2,
        out_layer_beg.data_ptr<int32_t>(),
        out_layer_end.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    torch::Tensor out_layer_end) {
    TORCH_CHECK(src_snapshot.is_cuda() && src_snapshot.scalar_type() == torch::kUInt8 &&
                    src_snapshot.is_contiguous(),
                "src_snapshot must be contiguous uint8 CUDA tensor");
    TORCH_CHECK(swa_early_vb.is_cuda() && swa_early_vb.scalar_type() == torch::kInt32 &&
                    swa_early_vb.is_contiguous(),
                "swa_early_vb must be contiguous int32 CUDA tensor");
    TORCH_CHECK(header_offset >= 0 &&
                    header_offset <= src_snapshot.numel() - static_cast<int64_t>(sizeof(SnapshotHeader)),
                "incomplete frontier header");
    TORCH_CHECK(slot >= 0 && slot < swa_early_vb.size(0), "slot out of range");
    TORCH_CHECK(early_beg >= 0 && early_beg <= early_end, "invalid early bounds");
    TORCH_CHECK(late_beg >= 0 && late_beg <= late_end, "invalid late bounds");
    TORCH_CHECK(draft_beg >= 0 && draft_beg <= draft_end, "invalid draft bounds");
    TORCH_CHECK(num_swa_layers >= 0 && out_layer_beg.numel() >= num_swa_layers &&
                    out_layer_end.numel() >= num_swa_layers,
                "out_layer_beg/out_layer_end too small");
    const int32_t lookback_depth =
        (engram_lookback.dim() == 2) ? static_cast<int32_t>(engram_lookback.size(1)) : 0;
    const int32_t num_c2 =
        (c2_lat_ptrs_u64.has_value() && c2_lat_ptrs_u64->defined())
            ? static_cast<int32_t>(c2_lat_ptrs_u64->numel())
            : 0;
    if (num_c2 > 0) {
        TORCH_CHECK(c2_gate_ptrs_u64.has_value() && c2_gate_ptrs_u64->defined() &&
                        c2_gate_ptrs_u64->numel() == num_c2 &&
                        c2_pos_ptrs_u64.has_value() && c2_pos_ptrs_u64->defined() &&
                        c2_pos_ptrs_u64->numel() == num_c2 &&
                        c2_spos_ptrs_u64.has_value() && c2_spos_ptrs_u64->defined() &&
                        c2_spos_ptrs_u64->numel() == num_c2,
                    "C2 pointer tables must all be provided with matching length");
    }

    const c10::cuda::CUDAGuard device_guard(src_snapshot.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    frontier_load_meta_c2_kernel<<<1, kHandoffThreads, 0, stream>>>(
        static_cast<int32_t>(slot),
        static_cast<int32_t>(early_beg),
        static_cast<int32_t>(early_end),
        static_cast<int32_t>(late_beg),
        static_cast<int32_t>(late_end),
        static_cast<int32_t>(draft_beg),
        static_cast<int32_t>(draft_end),
        static_cast<int32_t>(num_swa_layers),
        static_cast<int32_t>(early_cut_layer),
        static_cast<int32_t>(num_hidden_layers),
        header_offset,
        c2_offset,
        c2_layer_bytes,
        static_cast<int32_t>(c2_head_dim),
        lookback_depth,
        copy_c2_pending,
        static_cast<int32_t>(expected_c2_pos),
        static_cast<int32_t>(prev_count),
        static_cast<int32_t>(prev0),
        static_cast<int32_t>(prev1),
        static_cast<int32_t>(prev2),
        src_snapshot.data_ptr<uint8_t>(),
        swa_early_vb.data_ptr<int32_t>(),
        swa_early_ve.data_ptr<int32_t>(),
        swa_late_vb.data_ptr<int32_t>(),
        swa_late_ve.data_ptr<int32_t>(),
        swa_draft_vb.data_ptr<int32_t>(),
        swa_draft_ve.data_ptr<int32_t>(),
        engram_lookback.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_lat_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_gate_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_pos_ptrs_u64)),
        reinterpret_cast<const uint64_t*>(opt_const_ptr<int64_t>(c2_spos_ptrs_u64)),
        num_c2,
        out_layer_beg.data_ptr<int32_t>(),
        out_layer_end.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

constexpr int kConfidenceThreads = 256;
constexpr int kAdaptivePlanThreads = 256;
constexpr int kMaxAdaptiveReqs = 512;
constexpr int kMaxAdaptiveSteps = 5;

__device__ __forceinline__ float load_elem_f32(const void* ptr, int64_t idx, bool is_bf16) {
    if (is_bf16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
}

__global__ void __launch_bounds__(kConfidenceThreads) compute_draft_confidence_kernel(
    const void* __restrict__ head_hidden,
    bool head_is_bf16,
    int64_t head_total_rows,
    int64_t hidden_size,
    int64_t head_stride,
    const void* __restrict__ markov_w1,
    bool w1_is_bf16,
    int64_t vocab_size,
    int64_t markov_rank,
    const void* __restrict__ conf_weight,
    bool weight_is_bf16,
    const void* __restrict__ conf_bias,
    bool bias_is_bf16,
    const int32_t* __restrict__ anchors,
    const int32_t* __restrict__ draft_tokens,
    int64_t draft_stride,
    const int32_t* __restrict__ req_slot_ids,
    const int32_t* __restrict__ device_req_count,
    float* __restrict__ ws_confidence_probs,
    int64_t max_seqs,
    int64_t ws_conf_stride,
    int32_t active_steps,
    bool with_markov) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t j = static_cast<int32_t>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int32_t active_reqs = *device_req_count;
    if (b >= active_reqs || j >= active_steps) return;
    const int32_t slot = req_slot_ids[b];
    if (slot < 0 || slot >= max_seqs) return;

    const int64_t h_row_idx = static_cast<int64_t>(b) * head_stride + static_cast<int64_t>(j);
    if (h_row_idx < 0 || h_row_idx >= head_total_rows) return;

    float partial = 0.0f;
    const int64_t h_base = h_row_idx * hidden_size;
    if (head_is_bf16 && !weight_is_bf16 && ((hidden_size & 1) == 0)) {
        const __nv_bfloat162* h2 =
            reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(head_hidden) + h_base);
        const float2* w2 = reinterpret_cast<const float2*>(conf_weight);
        const int64_t pairs = hidden_size >> 1;
        for (int64_t i = tid; i < pairs; i += kConfidenceThreads) {
            const float2 hv = __bfloat1622float2(h2[i]);
            const float2 wv = w2[i];
            partial = fmaf(hv.x, wv.x, partial);
            partial = fmaf(hv.y, wv.y, partial);
        }
    } else {
        for (int64_t i = tid; i < hidden_size; i += kConfidenceThreads) {
            partial = fmaf(load_elem_f32(head_hidden, h_base + i, head_is_bf16),
                           load_elem_f32(conf_weight, i, weight_is_bf16),
                           partial);
        }
    }

    if (with_markov && markov_rank > 0 && vocab_size > 0 && markov_w1 != nullptr) {
        int32_t prev_tok =
            (j == 0) ? anchors[b] : draft_tokens[static_cast<int64_t>(b) * draft_stride + (j - 1)];
        if (prev_tok < 0) prev_tok = 0;
        if (prev_tok >= vocab_size) prev_tok = static_cast<int32_t>(vocab_size - 1);
        const int64_t m_base = static_cast<int64_t>(prev_tok) * markov_rank;
        if (w1_is_bf16 && !weight_is_bf16 && ((markov_rank & 1) == 0) && ((hidden_size & 1) == 0)) {
            const __nv_bfloat162* m2 =
                reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(markov_w1) + m_base);
            const float2* w2 = reinterpret_cast<const float2*>(
                reinterpret_cast<const float*>(conf_weight) + hidden_size);
            const int64_t pairs = markov_rank >> 1;
            for (int64_t i = tid; i < pairs; i += kConfidenceThreads) {
                const float2 mv = __bfloat1622float2(m2[i]);
                const float2 wv = w2[i];
                partial = fmaf(mv.x, wv.x, partial);
                partial = fmaf(mv.y, wv.y, partial);
            }
        } else {
            for (int64_t i = tid; i < markov_rank; i += kConfidenceThreads) {
                partial = fmaf(load_elem_f32(markov_w1, m_base + i, w1_is_bf16),
                               load_elem_f32(conf_weight, hidden_size + i, weight_is_bf16),
                               partial);
            }
        }
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xffffffffu, partial, offset);
    }
    __shared__ float s_warp[kConfidenceThreads / 32];
    if (lane == 0) {
        s_warp[warp] = partial;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < kConfidenceThreads / 32; ++w) {
            total += s_warp[w];
        }
        if (conf_bias != nullptr) {
            total += load_elem_f32(conf_bias, 0, bias_is_bf16);
        }
        float prob = 0.0f;
        if (isfinite(total)) {
            prob = 1.0f / (1.0f + expf(-total));
            if (!(prob >= 0.0f)) prob = 0.0f;
            if (prob > 1.0f) prob = 1.0f;
        }
        float* slot_row = ws_confidence_probs + static_cast<int64_t>(slot) * ws_conf_stride;
        slot_row[j] = prob;
        if (j == active_steps - 1) {
            for (int32_t t = active_steps; t < static_cast<int32_t>(ws_conf_stride); ++t) {
                slot_row[t] = 0.0f;
            }
        }
    }
}

__device__ __forceinline__ int32_t block_reduce_sum_i32(int32_t val, int32_t* s_warp) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    int32_t total = 0;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int w = 0; w < kAdaptivePlanThreads / 32; ++w) {
            total += s_warp[w];
        }
        s_warp[0] = total;
    }
    __syncthreads();
    const int32_t result = s_warp[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_reduce_sum_f32(float val, float* s_warp_f) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) s_warp_f[warp] = val;
    __syncthreads();
    float total = 0.0f;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int w = 0; w < kAdaptivePlanThreads / 32; ++w) {
            total += s_warp_f[w];
        }
        s_warp_f[0] = total;
    }
    __syncthreads();
    const float result = s_warp_f[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float compute_top_d_survival_sum(
    const int32_t* s_surv,
    int32_t num_slots,
    int32_t total_valid,
    float total_sum,
    int32_t target_d,
    int32_t* s_warp_i,
    float* s_warp_f) {
    if (target_d <= 0 || total_valid <= 0) return 0.0f;
    if (target_d >= total_valid) return total_sum;
    const int tid = static_cast<int>(threadIdx.x);
    int32_t lo = 0;
    int32_t hi = 0x3F800000;
    while (lo < hi) {
        const int32_t mid = lo + ((hi - lo + 1) >> 1);
        int32_t local_cnt = 0;
        for (int32_t idx = tid; idx < num_slots; idx += kAdaptivePlanThreads) {
            if (s_surv[idx] >= mid) ++local_cnt;
        }
        const int32_t cnt = block_reduce_sum_i32(local_cnt, s_warp_i);
        if (cnt >= target_d) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    int32_t local_above = 0;
    float local_sum = 0.0f;
    for (int32_t idx = tid; idx < num_slots; idx += kAdaptivePlanThreads) {
        const int32_t bits = s_surv[idx];
        if (bits > lo) {
            ++local_above;
            local_sum += __int_as_float(bits);
        }
    }
    const int32_t cnt_above = block_reduce_sum_i32(local_above, s_warp_i);
    const float sum_above = block_reduce_sum_f32(local_sum, s_warp_f);
    const int32_t rem = (target_d > cnt_above) ? (target_d - cnt_above) : 0;
    return sum_above + static_cast<float>(rem) * __int_as_float(lo);
}

__device__ __forceinline__ uint32_t quantize_ten_thousandths(float val, uint32_t max_q) {
    if (!(val > 0.0f)) return 0u;
    const float scaled = val * 10000.0f;
    if (scaled >= static_cast<float>(max_q)) return max_q;
    return static_cast<uint32_t>(__float2int_rn(scaled));
}

__global__ void __launch_bounds__(kAdaptivePlanThreads) compute_adaptive_verify_plan_kernel(
    const int32_t* __restrict__ req_slot_ids,
    const int32_t* __restrict__ device_reqs_ptr,
    const int32_t* __restrict__ gather_flags_ptr,
    const int32_t* __restrict__ input_source_flags,
    const float* __restrict__ ws_confidence_probs,
    int64_t max_seqs,
    int32_t ws_conf_stride,
    const int32_t* __restrict__ committed_tokens,
    const int32_t* __restrict__ ws_draft_ve,
    const int32_t* __restrict__ row_budget_ptr,
    const float* __restrict__ min_survival_ptr,
    int32_t* __restrict__ query_spans,
    int32_t* __restrict__ row_requests,
    int32_t* __restrict__ positions_i32,
    int32_t* __restrict__ device_rows_ptr,
    int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ new_ends,
    int32_t* __restrict__ query_start_loc,
    int32_t* __restrict__ comp_seq_lens_c1,
    int32_t* __restrict__ comp_seq_lens_c2,
    int32_t* __restrict__ engram_src_row_map,
    int32_t* __restrict__ out_selected_k,
    int32_t* __restrict__ out_conf_mass,
    int32_t sentinel_req,
    int32_t req_cap,
    int32_t row_cap) {
    const int32_t gflags = *gather_flags_ptr;
    const bool do_adaptive = (gflags & kGatherFlagAdaptiveVerify) != 0;
    const bool do_mass = ((gflags & kGatherFlagComputeConfMass) != 0) && (out_conf_mass != nullptr);
    if (!do_adaptive && !do_mass) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    int32_t B = *device_reqs_ptr;
    if (B < 0) B = 0;
    if (B > req_cap) B = req_cap;
    if (B > kMaxAdaptiveReqs) B = kMaxAdaptiveReqs;
    const int32_t K_max = (ws_conf_stride < kMaxAdaptiveSteps) ? ws_conf_stride : kMaxAdaptiveSteps;

    __shared__ int32_t s_surv[kMaxAdaptiveReqs * kMaxAdaptiveSteps];
    __shared__ int32_t s_orig_rb[kMaxAdaptiveReqs];
    __shared__ int32_t s_pos0[kMaxAdaptiveReqs];
    __shared__ int32_t s_kb[kMaxAdaptiveReqs];
    __shared__ int32_t s_row_begin[kMaxAdaptiveReqs];
    __shared__ int32_t s_above[kMaxAdaptiveReqs];
    __shared__ int32_t s_tied[kMaxAdaptiveReqs];
    __shared__ int32_t s_warp[kAdaptivePlanThreads / 32];
    __shared__ float s_warp_f[kAdaptivePlanThreads / 32];
    __shared__ int32_t s_total_rows;

    float min_surv = (min_survival_ptr != nullptr) ? *min_survival_ptr : 0.0f;
    if (!(min_surv >= 0.0f)) min_surv = 0.0f;
    if (min_surv > 1.0f) min_surv = 1.0f;

    const bool dependent_pos = ((gflags & kGatherFlagDependentPos) != 0) && (ws_draft_ve != nullptr);
    int32_t local_raw_slots = 0;
    float local_raw_sum = 0.0f;
    float local_s5_sum = 0.0f;
    for (int32_t b = tid; b < B; b += kAdaptivePlanThreads) {
        const int32_t orig_rb = query_spans[b * 3 + 0];
        const int32_t sched_qlen = query_spans[b * 3 + 1];
        const int32_t slot = req_slot_ids[b];
        const bool valid_slot = (slot >= 0 && slot < max_seqs);
        const int32_t pos0 = (dependent_pos && valid_slot) ? ws_draft_ve[slot] : committed_tokens[b];
        s_orig_rb[b] = orig_rb;
        s_pos0[b] = pos0;

        int32_t cap_k = sched_qlen - 1;
        if (cap_k < 0) cap_k = 0;
        if (cap_k > K_max) cap_k = K_max;
        s_kb[b] = cap_k;

        const bool is_host_override =
            (input_source_flags != nullptr) && (input_source_flags[b] != kInputSourceDraftBuffer);
        const float* conf_row =
            (!is_host_override && valid_slot)
                ? (ws_confidence_probs + static_cast<int64_t>(slot) * ws_conf_stride)
                : nullptr;

        float surv = 1.0f;
        float last_p = 0.0f;
        float s4 = 0.0f;
        float s5 = 0.0f;
        for (int32_t j = 0; j < K_max; ++j) {
            int32_t bits = -1;
            if (j < cap_k) {
                float p = (conf_row != nullptr) ? conf_row[j] : 1.0f;
                if (!(p >= 0.0f)) p = 0.0f;
                if (p > 1.0f) p = 1.0f;
                surv *= p;
                last_p = p;
                if (j == 3) s4 = surv;
                if (j == 4) s5 = surv;
                bits = __float_as_int(surv);
                ++local_raw_slots;
                local_raw_sum += surv;
            }
            s_surv[b * K_max + j] = bits;
        }
        if (cap_k >= 5) {
            local_s5_sum += s5;
        } else if (cap_k == 4) {
            float est5 = s4 * last_p;
            if (est5 > 1.0f) est5 = 1.0f;
            if (est5 > 0.0f) local_s5_sum += est5;
        }
        s_above[b] = cap_k;
        s_tied[b] = 0;
    }
    __syncthreads();

    if (do_mass) {
        const int32_t total_raw_slots = block_reduce_sum_i32(local_raw_slots, s_warp);
        const float total_raw_sum = block_reduce_sum_f32(local_raw_sum, s_warp_f);
        const float total_s5_sum = block_reduce_sum_f32(local_s5_sum, s_warp_f);
        const int32_t num_slots = B * K_max;
        const float m3 = compute_top_d_survival_sum(
            s_surv, num_slots, total_raw_slots, total_raw_sum, 2 * B, s_warp, s_warp_f);
        const float m4 = compute_top_d_survival_sum(
            s_surv, num_slots, total_raw_slots, total_raw_sum, 3 * B, s_warp, s_warp_f);
        const float m5 = compute_top_d_survival_sum(
            s_surv, num_slots, total_raw_slots, total_raw_sum, 4 * B, s_warp, s_warp_f);
        if (tid == 0) {
            const float inv_b = (B > 0) ? (1.0f / static_cast<float>(B)) : 0.0f;
            const uint32_t m3_q = quantize_ten_thousandths(m3 * inv_b, 65535u);
            const uint32_t m4_q = quantize_ten_thousandths(m4 * inv_b, 65535u);
            const uint32_t m5_q = quantize_ten_thousandths(m5 * inv_b, 65535u);
            const uint32_t s5_q = quantize_ten_thousandths(total_s5_sum * inv_b, 10000u);
            out_conf_mass[0] = static_cast<int32_t>(m3_q | (m4_q << 16));
            out_conf_mass[1] = static_cast<int32_t>(m5_q | (s5_q << 16));
        }
    }

    if (!do_adaptive) {
        if (out_selected_k != nullptr) {
            for (int32_t b = tid; b < req_cap; b += kAdaptivePlanThreads) {
                out_selected_k[b] = (b < B) ? s_kb[b] : 0;
            }
        }
        return;
    }

    int32_t local_eligible = local_raw_slots;
    if (min_surv > 0.0f) {
        const int32_t min_bits = __float_as_int(min_surv);
        local_eligible = 0;
        for (int32_t b = tid; b < B; b += kAdaptivePlanThreads) {
            int32_t elig_b = 0;
            const int32_t base = b * K_max;
            for (int32_t j = 0; j < K_max; ++j) {
                const int32_t bits = s_surv[base + j];
                if (bits >= min_bits) {
                    ++elig_b;
                } else {
                    s_surv[base + j] = -1;
                }
            }
            s_above[b] = elig_b;
            local_eligible += elig_b;
        }
        __syncthreads();
    }

    const int32_t total_eligible = block_reduce_sum_i32(local_eligible, s_warp);

    int32_t eff_budget = (row_budget_ptr != nullptr) ? *row_budget_ptr : row_cap;
    if (eff_budget > row_cap) eff_budget = row_cap;
    if (eff_budget < B) eff_budget = B;
    const int32_t draft_budget = eff_budget - B;

    if (B == 0) {
        if (tid == 0) s_total_rows = 0;
        __syncthreads();
    } else if (draft_budget <= 0) {
        if (tid == 0) {
            for (int32_t b = 0; b < B; ++b) {
                s_kb[b] = 0;
                s_row_begin[b] = b;
            }
            s_total_rows = B;
        }
        __syncthreads();
    } else if (draft_budget >= total_eligible) {
        if (tid == 0) {
            int32_t cursor = 0;
            for (int32_t b = 0; b < B; ++b) {
                const int32_t kb = s_above[b];
                s_kb[b] = kb;
                s_row_begin[b] = cursor;
                cursor += 1 + kb;
            }
            s_total_rows = cursor;
        }
        __syncthreads();
    } else {
        // Exact binary search on IEEE-754 non-negative float bits (0x00000000..0x3F800000).
        const int32_t num_slots = B * K_max;
        int32_t lo = 0;
        int32_t hi = 0x3F800000;
        while (lo < hi) {
            const int32_t mid = lo + ((hi - lo + 1) >> 1);
            int32_t local_cnt = 0;
            for (int32_t idx = tid; idx < num_slots; idx += kAdaptivePlanThreads) {
                if (s_surv[idx] >= mid) ++local_cnt;
            }
            const int32_t cnt = block_reduce_sum_i32(local_cnt, s_warp);
            if (cnt >= draft_budget) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }

        // Count strictly-above and tied slots per request (prefix-closed since S_{b,j} is non-increasing).
        for (int32_t b = tid; b < B; b += kAdaptivePlanThreads) {
            int32_t above = 0;
            int32_t tied = 0;
            const int32_t base = b * K_max;
            for (int32_t j = 0; j < K_max; ++j) {
                const int32_t bits = s_surv[base + j];
                if (bits > lo) {
                    ++above;
                } else if (bits == lo) {
                    ++tied;
                }
            }
            s_above[b] = above;
            s_tied[b] = tied;
        }
        __syncthreads();

        // Deterministic tie-breaking in (request, step) order + exact compacted row offsets.
        if (tid == 0) {
            int32_t total_above = 0;
            for (int32_t b = 0; b < B; ++b) {
                total_above += s_above[b];
            }
            int32_t ties_rem = draft_budget - total_above;
            if (ties_rem < 0) ties_rem = 0;
            int32_t cursor = 0;
            for (int32_t b = 0; b < B; ++b) {
                const int32_t take = (s_tied[b] < ties_rem) ? s_tied[b] : ties_rem;
                ties_rem -= take;
                const int32_t kb = s_above[b] + take;
                s_kb[b] = kb;
                s_row_begin[b] = cursor;
                cursor += 1 + kb;
            }
            s_total_rows = cursor;
        }
        __syncthreads();
    }

    const int32_t total_rows = s_total_rows;

    // 1. Update per-request metadata.
    for (int32_t b = tid; b < req_cap; b += kAdaptivePlanThreads) {
        if (b < B) {
            const int32_t rb = s_row_begin[b];
            const int32_t kb = s_kb[b];
            const int32_t rc = 1 + kb;
            const int32_t p0 = s_pos0[b];
            const int32_t slen = p0 + rc;
            query_spans[b * 3 + 0] = rb;
            query_spans[b * 3 + 1] = rc;
            query_spans[b * 3 + 2] = p0;
            query_start_loc[b] = rb;
            seq_lens[b] = slen;
            new_ends[b] = slen;
            if (comp_seq_lens_c1 != nullptr) comp_seq_lens_c1[b] = slen;
            if (comp_seq_lens_c2 != nullptr) comp_seq_lens_c2[b] = slen >> 1;
            if (out_selected_k != nullptr) out_selected_k[b] = kb;
        } else {
            query_spans[b * 3 + 0] = 0;
            query_spans[b * 3 + 1] = 0;
            query_spans[b * 3 + 2] = 0;
            query_start_loc[b] = total_rows;
            seq_lens[b] = 0;
            new_ends[b] = 0;
            if (comp_seq_lens_c1 != nullptr) comp_seq_lens_c1[b] = 0;
            if (comp_seq_lens_c2 != nullptr) comp_seq_lens_c2[b] = 0;
            if (out_selected_k != nullptr) out_selected_k[b] = 0;
        }
    }
    if (tid == 0) {
        query_start_loc[req_cap] = total_rows;
        *device_rows_ptr = total_rows;
    }

    // 2. Populate compacted per-row metadata for active requests.
    for (int32_t b = tid; b < B; b += kAdaptivePlanThreads) {
        const int32_t rb = s_row_begin[b];
        const int32_t rc = 1 + s_kb[b];
        const int32_t p0 = s_pos0[b];
        const int32_t orig_rb = s_orig_rb[b];
        for (int32_t j = 0; j < rc; ++j) {
            const int32_t r = rb + j;
            if (r < row_cap) {
                row_requests[r] = b;
                positions_i32[r] = p0 + j;
                if (engram_src_row_map != nullptr) {
                    engram_src_row_map[r] = orig_rb + j;
                }
            }
        }
    }

    // 3. Mask out trailing padded rows cleanly.
    for (int32_t r = total_rows + tid; r < row_cap; r += kAdaptivePlanThreads) {
        row_requests[r] = sentinel_req;
        positions_i32[r] = 0;
        if (engram_src_row_map != nullptr) {
            engram_src_row_map[r] = -1;
        }
    }
}

}  // namespace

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
    bool with_markov) {
    TORCH_CHECK(head_hidden.is_cuda() && head_hidden.is_contiguous() && head_hidden.dim() == 2 &&
                    (head_hidden.scalar_type() == torch::kBFloat16 ||
                     head_hidden.scalar_type() == torch::kFloat32),
                "head_hidden must be contiguous 2D CUDA bf16/fp32 tensor");
    TORCH_CHECK(conf_weight.is_cuda() && conf_weight.is_contiguous() &&
                    (conf_weight.scalar_type() == torch::kFloat32 ||
                     conf_weight.scalar_type() == torch::kBFloat16),
                "conf_weight must be contiguous CUDA fp32/bf16 tensor");
    TORCH_CHECK(anchors.is_cuda() && anchors.is_contiguous() && anchors.scalar_type() == torch::kInt32,
                "anchors must be contiguous CUDA int32 tensor");
    TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.is_contiguous() &&
                    draft_tokens.scalar_type() == torch::kInt32 && draft_tokens.dim() == 2,
                "draft_tokens must be contiguous 2D CUDA int32 tensor");
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.is_contiguous() &&
                    req_slot_ids.scalar_type() == torch::kInt32,
                "req_slot_ids must be contiguous CUDA int32 tensor");
    TORCH_CHECK(device_req_count.is_cuda() && device_req_count.is_contiguous() &&
                    device_req_count.scalar_type() == torch::kInt32 && device_req_count.numel() >= 1,
                "device_req_count must be contiguous CUDA int32 tensor");
    TORCH_CHECK(ws_confidence_probs.is_cuda() && ws_confidence_probs.is_contiguous() &&
                    ws_confidence_probs.scalar_type() == torch::kFloat32 &&
                    ws_confidence_probs.dim() == 2,
                "ws_confidence_probs must be contiguous 2D CUDA float32 tensor");

    const int64_t bucket_reqs = anchors.numel();
    const int64_t hidden_size = head_hidden.size(1);
    const int64_t ws_conf_stride = ws_confidence_probs.size(1);
    const int64_t max_seqs = ws_confidence_probs.size(0);
    if (bucket_reqs <= 0 || active_steps <= 0 || ws_conf_stride <= 0) return;

    TORCH_CHECK(active_steps <= ws_conf_stride,
                "active_steps exceeds ws_confidence_probs stride");
    TORCH_CHECK(head_stride >= active_steps, "head_stride must be >= active_steps");
    TORCH_CHECK(draft_tokens.size(0) >= bucket_reqs && req_slot_ids.numel() >= bucket_reqs,
                "draft_tokens/req_slot_ids smaller than bucket_reqs");

    int64_t vocab_size = 0;
    int64_t markov_rank = 0;
    bool w1_is_bf16 = false;
    const void* w1_ptr = nullptr;
    if (with_markov) {
        TORCH_CHECK(markov_w1.is_cuda() && markov_w1.is_contiguous() && markov_w1.dim() == 2 &&
                        (markov_w1.scalar_type() == torch::kBFloat16 ||
                         markov_w1.scalar_type() == torch::kFloat32),
                    "markov_w1 must be contiguous 2D CUDA bf16/fp32 tensor");
        vocab_size = markov_w1.size(0);
        markov_rank = markov_w1.size(1);
        w1_is_bf16 = (markov_w1.scalar_type() == torch::kBFloat16);
        w1_ptr = markov_w1.data_ptr();
    }
    const int64_t expected_w_elems = hidden_size + (with_markov ? markov_rank : 0);
    TORCH_CHECK(conf_weight.numel() >= expected_w_elems,
                "conf_weight numel (", conf_weight.numel(), ") < expected (", expected_w_elems, ")");

    const void* bias_ptr = nullptr;
    bool bias_is_bf16 = false;
    if (conf_bias.has_value() && conf_bias->defined() && conf_bias->numel() > 0) {
        TORCH_CHECK(conf_bias->is_cuda() && conf_bias->is_contiguous() &&
                        (conf_bias->scalar_type() == torch::kFloat32 ||
                         conf_bias->scalar_type() == torch::kBFloat16),
                    "conf_bias must be contiguous CUDA fp32/bf16 tensor");
        bias_ptr = conf_bias->data_ptr();
        bias_is_bf16 = (conf_bias->scalar_type() == torch::kBFloat16);
    }

    const c10::cuda::CUDAGuard device_guard(head_hidden.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const dim3 grid(static_cast<unsigned>(bucket_reqs), static_cast<unsigned>(active_steps));
    compute_draft_confidence_kernel<<<grid, kConfidenceThreads, 0, stream>>>(
        head_hidden.data_ptr(),
        head_hidden.scalar_type() == torch::kBFloat16,
        head_hidden.size(0),
        hidden_size,
        head_stride,
        w1_ptr,
        w1_is_bf16,
        vocab_size,
        markov_rank,
        conf_weight.data_ptr(),
        conf_weight.scalar_type() == torch::kBFloat16,
        bias_ptr,
        bias_is_bf16,
        anchors.data_ptr<int32_t>(),
        draft_tokens.data_ptr<int32_t>(),
        draft_tokens.stride(0),
        req_slot_ids.data_ptr<int32_t>(),
        device_req_count.data_ptr<int32_t>(),
        ws_confidence_probs.data_ptr<float>(),
        max_seqs,
        ws_conf_stride,
        static_cast<int32_t>(active_steps),
        with_markov);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    const std::optional<torch::Tensor>& input_source_flags,
    const std::optional<torch::Tensor>& out_conf_mass,
    const std::optional<torch::Tensor>& ws_draft_ve) {
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.is_contiguous() &&
                    req_slot_ids.scalar_type() == torch::kInt32,
                "req_slot_ids must be contiguous CUDA int32 tensor");
    const auto device = req_slot_ids.device();
    TORCH_CHECK(device_requests.is_cuda() && device_requests.device() == device &&
                    device_requests.is_contiguous() &&
                    device_requests.scalar_type() == torch::kInt32 && device_requests.numel() >= 1,
                "device_requests must be contiguous CUDA int32 tensor on slot device");
    TORCH_CHECK(gather_flags.is_cuda() && gather_flags.device() == device &&
                    gather_flags.is_contiguous() &&
                    gather_flags.scalar_type() == torch::kInt32 && gather_flags.numel() >= 1,
                "gather_flags must be contiguous CUDA int32 tensor on slot device");
    TORCH_CHECK(ws_confidence_probs.is_cuda() && ws_confidence_probs.device() == device &&
                    ws_confidence_probs.is_contiguous() &&
                    ws_confidence_probs.scalar_type() == torch::kFloat32 &&
                    ws_confidence_probs.dim() == 2,
                "ws_confidence_probs must be contiguous 2D CUDA float32 tensor on slot device");
    TORCH_CHECK(committed_tokens.is_cuda() && committed_tokens.device() == device &&
                    committed_tokens.is_contiguous() &&
                    committed_tokens.scalar_type() == torch::kInt32,
                "committed_tokens must be contiguous CUDA int32 tensor on slot device");
    TORCH_CHECK(row_budget_dev.is_cuda() && row_budget_dev.device() == device &&
                    row_budget_dev.is_contiguous() &&
                    row_budget_dev.scalar_type() == torch::kInt32 && row_budget_dev.numel() >= 1,
                "row_budget_dev must be contiguous CUDA int32 tensor on slot device");
    TORCH_CHECK(min_survival_dev.is_cuda() && min_survival_dev.device() == device &&
                    min_survival_dev.is_contiguous() &&
                    min_survival_dev.scalar_type() == torch::kFloat32 && min_survival_dev.numel() >= 1,
                "min_survival_dev must be contiguous CUDA float32 tensor on slot device");
    TORCH_CHECK(query_spans.is_cuda() && query_spans.device() == device &&
                    query_spans.is_contiguous() &&
                    query_spans.scalar_type() == torch::kInt32 && query_spans.dim() == 2 &&
                    query_spans.size(1) == 3,
                "query_spans must be contiguous 2D [req_cap, 3] CUDA int32 tensor on slot device");
    TORCH_CHECK(row_requests.is_cuda() && row_requests.device() == device &&
                    row_requests.is_contiguous() &&
                    row_requests.scalar_type() == torch::kInt32,
                "row_requests must be contiguous CUDA int32 tensor on slot device");
    TORCH_CHECK(positions_i32.is_cuda() && positions_i32.device() == device &&
                    positions_i32.is_contiguous() &&
                    positions_i32.scalar_type() == torch::kInt32,
                "positions_i32 must be contiguous CUDA int32 tensor on slot device");
    TORCH_CHECK(device_rows.is_cuda() && device_rows.device() == device &&
                    device_rows.is_contiguous() &&
                    device_rows.scalar_type() == torch::kInt32 && device_rows.numel() >= 1,
                "device_rows must be contiguous CUDA int32 tensor on slot device");
    TORCH_CHECK(seq_lens.is_cuda() && seq_lens.device() == device &&
                    seq_lens.is_contiguous() &&
                    seq_lens.scalar_type() == torch::kInt32,
                "seq_lens must be contiguous CUDA int32 tensor on slot device");
    TORCH_CHECK(new_ends.is_cuda() && new_ends.device() == device &&
                    new_ends.is_contiguous() &&
                    new_ends.scalar_type() == torch::kInt32,
                "new_ends must be contiguous CUDA int32 tensor on slot device");
    TORCH_CHECK(query_start_loc.is_cuda() && query_start_loc.device() == device &&
                    query_start_loc.is_contiguous() &&
                    query_start_loc.scalar_type() == torch::kInt32,
                "query_start_loc must be contiguous CUDA int32 tensor on slot device");

    const int32_t req_cap = static_cast<int32_t>(req_slot_ids.numel());
    const int32_t row_cap = static_cast<int32_t>(row_requests.numel());
    TORCH_CHECK(req_cap > 0 && req_cap <= kMaxAdaptiveReqs + 1,
                "req_cap out of supported range for adaptive verify plan");
    TORCH_CHECK(query_spans.size(0) >= req_cap && committed_tokens.numel() >= req_cap &&
                    seq_lens.numel() >= req_cap && new_ends.numel() >= req_cap &&
                    query_start_loc.numel() >= req_cap + 1,
                "per-request tensors smaller than req_cap");
    TORCH_CHECK(positions_i32.numel() >= row_cap, "positions_i32 smaller than row_cap");
    if (comp_seq_lens_c1.has_value() && comp_seq_lens_c1->defined()) {
        TORCH_CHECK(comp_seq_lens_c1->is_cuda() && comp_seq_lens_c1->device() == device &&
                        comp_seq_lens_c1->is_contiguous() &&
                        comp_seq_lens_c1->scalar_type() == torch::kInt32 &&
                        comp_seq_lens_c1->numel() >= req_cap,
                    "comp_seq_lens_c1 must be contiguous CUDA int32 [>= req_cap] on slot device");
    }
    if (comp_seq_lens_c2.has_value() && comp_seq_lens_c2->defined()) {
        TORCH_CHECK(comp_seq_lens_c2->is_cuda() && comp_seq_lens_c2->device() == device &&
                        comp_seq_lens_c2->is_contiguous() &&
                        comp_seq_lens_c2->scalar_type() == torch::kInt32 &&
                        comp_seq_lens_c2->numel() >= req_cap,
                    "comp_seq_lens_c2 must be contiguous CUDA int32 [>= req_cap] on slot device");
    }
    if (engram_src_row_map.has_value() && engram_src_row_map->defined()) {
        TORCH_CHECK(engram_src_row_map->is_cuda() && engram_src_row_map->device() == device &&
                        engram_src_row_map->is_contiguous() &&
                        engram_src_row_map->scalar_type() == torch::kInt32 &&
                        engram_src_row_map->numel() >= row_cap,
                    "engram_src_row_map must be contiguous CUDA int32 [>= row_cap] on slot device");
    }
    if (out_selected_k.has_value() && out_selected_k->defined()) {
        TORCH_CHECK(out_selected_k->is_cuda() && out_selected_k->device() == device &&
                        out_selected_k->is_contiguous() &&
                        out_selected_k->scalar_type() == torch::kInt32 &&
                        out_selected_k->numel() >= req_cap,
                    "out_selected_k must be contiguous CUDA int32 [>= req_cap] on slot device");
    }
    if (input_source_flags.has_value() && input_source_flags->defined()) {
        TORCH_CHECK(input_source_flags->is_cuda() && input_source_flags->device() == device &&
                        input_source_flags->is_contiguous() &&
                        input_source_flags->scalar_type() == torch::kInt32 &&
                        input_source_flags->numel() >= req_cap,
                    "input_source_flags must be contiguous CUDA int32 [>= req_cap] on slot device");
    }
    if (out_conf_mass.has_value() && out_conf_mass->defined()) {
        TORCH_CHECK(out_conf_mass->is_cuda() && out_conf_mass->device() == device &&
                        out_conf_mass->is_contiguous() &&
                        out_conf_mass->scalar_type() == torch::kInt32 &&
                        out_conf_mass->numel() >= 2,
                    "out_conf_mass must be contiguous CUDA int32 [>= 2] on slot device");
    }
    if (ws_draft_ve.has_value() && ws_draft_ve->defined()) {
        TORCH_CHECK(ws_draft_ve->is_cuda() && ws_draft_ve->device() == device &&
                        ws_draft_ve->is_contiguous() &&
                        ws_draft_ve->scalar_type() == torch::kInt32 &&
                        ws_draft_ve->numel() >= ws_confidence_probs.size(0),
                    "ws_draft_ve must be contiguous CUDA int32 [>= max_seqs] on slot device");
    }

    const c10::cuda::CUDAGuard device_guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    compute_adaptive_verify_plan_kernel<<<1, kAdaptivePlanThreads, 0, stream>>>(
        req_slot_ids.data_ptr<int32_t>(),
        device_requests.data_ptr<int32_t>(),
        gather_flags.data_ptr<int32_t>(),
        opt_const_ptr<int32_t>(input_source_flags),
        ws_confidence_probs.data_ptr<float>(),
        ws_confidence_probs.size(0),
        static_cast<int32_t>(ws_confidence_probs.size(1)),
        committed_tokens.data_ptr<int32_t>(),
        opt_const_ptr<int32_t>(ws_draft_ve),
        row_budget_dev.data_ptr<int32_t>(),
        min_survival_dev.data_ptr<float>(),
        query_spans.data_ptr<int32_t>(),
        row_requests.data_ptr<int32_t>(),
        positions_i32.data_ptr<int32_t>(),
        device_rows.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        new_ends.data_ptr<int32_t>(),
        query_start_loc.data_ptr<int32_t>(),
        opt_mut_ptr<int32_t>(comp_seq_lens_c1),
        opt_mut_ptr<int32_t>(comp_seq_lens_c2),
        opt_mut_ptr<int32_t>(engram_src_row_map),
        opt_mut_ptr<int32_t>(out_selected_k),
        opt_mut_ptr<int32_t>(out_conf_mass),
        static_cast<int32_t>(sentinel_req),
        req_cap,
        row_cap);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

constexpr int32_t kMaxEngramLookbackDepth = 8;

static const void* resolve_dev_accessible_u32_ptr(
    const torch::Tensor& t,
    const torch::Device& device,
    const char* name) {
    TORCH_CHECK(t.is_contiguous() &&
                    (t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kUInt32) &&
                    t.numel() >= 1,
                "commit_verify_engram_lookback: ", name, " must be contiguous int32/uint32 [>=1]");
    if (t.is_cuda()) {
        TORCH_CHECK(t.device() == device,
                    "commit_verify_engram_lookback: ", name, " CUDA device mismatch");
        return t.data_ptr();
    }
    TORCH_CHECK(t.device().is_cpu(),
                "commit_verify_engram_lookback: ", name, " must be CUDA or pinned CPU");
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, t.data_ptr(), 0);
    TORCH_CHECK(err == cudaSuccess && dev_ptr != nullptr,
                "commit_verify_engram_lookback: ", name, " must be CUDA pinned/mapped memory (",
                cudaGetErrorString(err), ")");
    return dev_ptr;
}

__global__ void commit_verify_engram_lookback_kernel(
    const int32_t* __restrict__ req_slot_ids,
    const int32_t* __restrict__ query_spans,
    const int32_t* __restrict__ input_ids,
    const int32_t* __restrict__ accepted_counts,
    const int32_t* __restrict__ device_req_count,
    const uint32_t* __restrict__ ready_flags_ptr,
    int32_t ready_flags_len,
    const uint32_t* __restrict__ target_seq_ptr,
    int32_t* __restrict__ engram_lookback,
    int32_t req_cap,
    int32_t row_cap,
    int32_t max_seqs,
    int32_t lookback_depth) {
    const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= req_cap) return;

    const int32_t active_reqs =
        (device_req_count != nullptr) ? *device_req_count : req_cap;
    if (b >= active_reqs) return;

    // Skip lookback mutation when the Engram lookup for this step failed, aborted, or timed out.
    if (ready_flags_ptr != nullptr && ready_flags_len > 0 && target_seq_ptr != nullptr) {
        uint32_t target = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(target)
                     : "l"(target_seq_ptr)
                     : "memory");
        target &= kEngramReadyFlagSeqMask;
        if (target != 0u) {
            for (int32_t l = 0; l < ready_flags_len; ++l) {
                uint32_t raw_flag = 0u;
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                             : "=r"(raw_flag)
                             : "l"(ready_flags_ptr + l)
                             : "memory");
                if ((raw_flag & kEngramReadyFlagErrorBit) != 0u ||
                    (raw_flag & kEngramReadyFlagSeqMask) != target) {
                    return;
                }
            }
        }
    }

    const int32_t slot = req_slot_ids[b];
    if (slot < 0 || slot >= max_seqs) return;

    const int32_t row0 = query_spans[b * 3 + 0];
    const int32_t rcount = query_spans[b * 3 + 1];
    if (rcount <= 0 || row0 < 0 || row0 >= row_cap) return;

    int32_t a = accepted_counts[b];
    if (a < 0) a = 0;
    if (a >= rcount) a = rcount - 1;
    int32_t n_new = 1 + a;
    if (row0 + n_new > row_cap) {
        n_new = row_cap - row0;
    }
    if (n_new <= 0) return;

    int32_t* dst = engram_lookback + static_cast<int64_t>(slot) * lookback_depth;

    if (n_new >= lookback_depth) {
        const int32_t start = n_new - lookback_depth;
        for (int32_t i = 0; i < lookback_depth; ++i) {
            dst[i] = input_ids[row0 + start + i];
        }
        return;
    }

    // Normalize existing entries (handles both canonical right-aligned and any
    // left-aligned restore entries) before shifting in `n_new` committed tokens.
    int32_t valid[kMaxEngramLookbackDepth];
    int32_t vcnt = 0;
    for (int32_t i = 0; i < lookback_depth; ++i) {
        const int32_t tok = dst[i];
        if (tok >= 0) {
            valid[vcnt++] = tok;
        }
    }
    int32_t cur[kMaxEngramLookbackDepth];
    const int32_t pad = lookback_depth - vcnt;
    for (int32_t i = 0; i < lookback_depth; ++i) {
        cur[i] = (i < pad) ? -1 : valid[i - pad];
    }

    const int32_t shift = lookback_depth - n_new;
    for (int32_t i = 0; i < shift; ++i) {
        dst[i] = cur[i + n_new];
    }
    for (int32_t i = 0; i < n_new; ++i) {
        dst[shift + i] = input_ids[row0 + i];
    }
}

}  // namespace

void commit_verify_engram_lookback(
    const torch::Tensor& req_slot_ids,
    const torch::Tensor& query_spans,
    const torch::Tensor& input_ids,
    const torch::Tensor& accepted_counts,
    torch::Tensor engram_lookback,
    const std::optional<torch::Tensor>& device_req_count,
    const std::optional<torch::Tensor>& ready_flags_pin,
    const std::optional<torch::Tensor>& target_seq_dev) {
    TORCH_CHECK(req_slot_ids.is_cuda() && req_slot_ids.is_contiguous() &&
                    req_slot_ids.scalar_type() == torch::kInt32 && req_slot_ids.dim() == 1,
                "commit_verify_engram_lookback: req_slot_ids must be 1D CUDA int32");
    const auto device = req_slot_ids.device();
    TORCH_CHECK(query_spans.is_cuda() && query_spans.device() == device &&
                    query_spans.is_contiguous() && query_spans.scalar_type() == torch::kInt32 &&
                    query_spans.dim() == 2 && query_spans.size(1) == 3,
                "commit_verify_engram_lookback: query_spans must be [req_cap, 3] CUDA int32");
    TORCH_CHECK(input_ids.is_cuda() && input_ids.device() == device &&
                    input_ids.is_contiguous() && input_ids.scalar_type() == torch::kInt32 &&
                    input_ids.dim() == 1,
                "commit_verify_engram_lookback: input_ids must be 1D CUDA int32");
    TORCH_CHECK(accepted_counts.is_cuda() && accepted_counts.device() == device &&
                    accepted_counts.is_contiguous() &&
                    accepted_counts.scalar_type() == torch::kInt32 && accepted_counts.dim() == 1,
                "commit_verify_engram_lookback: accepted_counts must be 1D CUDA int32");
    TORCH_CHECK(engram_lookback.is_cuda() && engram_lookback.device() == device &&
                    engram_lookback.is_contiguous() &&
                    engram_lookback.scalar_type() == torch::kInt32 && engram_lookback.dim() == 2,
                "commit_verify_engram_lookback: engram_lookback must be 2D CUDA int32");

    const int32_t req_cap = static_cast<int32_t>(req_slot_ids.size(0));
    const int32_t row_cap = static_cast<int32_t>(input_ids.size(0));
    const int32_t max_seqs = static_cast<int32_t>(engram_lookback.size(0));
    const int32_t lookback_depth = static_cast<int32_t>(engram_lookback.size(1));
    TORCH_CHECK(query_spans.size(0) >= req_cap,
                "commit_verify_engram_lookback: query_spans rows < req_cap");
    TORCH_CHECK(accepted_counts.size(0) >= req_cap,
                "commit_verify_engram_lookback: accepted_counts len < req_cap");
    TORCH_CHECK(lookback_depth >= 0 && lookback_depth <= kMaxEngramLookbackDepth,
                "commit_verify_engram_lookback: lookback_depth must be in [0, ",
                kMaxEngramLookbackDepth, "], got ", lookback_depth);
    if (req_cap <= 0 || lookback_depth <= 0) return;

    const int32_t* dev_req_ptr = nullptr;
    if (device_req_count.has_value() && device_req_count->defined()) {
        TORCH_CHECK(device_req_count->is_cuda() && device_req_count->device() == device &&
                        device_req_count->is_contiguous() &&
                        device_req_count->scalar_type() == torch::kInt32 &&
                        device_req_count->numel() >= 1,
                    "commit_verify_engram_lookback: device_req_count must be CUDA int32 [>=1]");
        dev_req_ptr = device_req_count->data_ptr<int32_t>();
    }

    const bool has_flags = ready_flags_pin.has_value() && ready_flags_pin->defined();
    const bool has_target = target_seq_dev.has_value() && target_seq_dev->defined();
    TORCH_CHECK(has_flags == has_target,
                "commit_verify_engram_lookback: ready_flags_pin and target_seq_dev must both be provided or both be None");

    const c10::cuda::CUDAGuard device_guard(device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const uint32_t* ready_flags_ptr = nullptr;
    int32_t ready_flags_len = 0;
    const uint32_t* target_seq_ptr = nullptr;
    if (has_flags) {
        TORCH_CHECK(ready_flags_pin->numel() <= INT32_MAX,
                    "commit_verify_engram_lookback: ready_flags_pin exceeds INT32_MAX");
        ready_flags_ptr = static_cast<const uint32_t*>(
            resolve_dev_accessible_u32_ptr(*ready_flags_pin, device, "ready_flags_pin"));
        ready_flags_len = static_cast<int32_t>(ready_flags_pin->numel());
        target_seq_ptr = static_cast<const uint32_t*>(
            resolve_dev_accessible_u32_ptr(*target_seq_dev, device, "target_seq_dev"));
    }

    const int threads = (req_cap <= 32) ? 32 : 256;
    const int blocks = (req_cap + threads - 1) / threads;
    commit_verify_engram_lookback_kernel<<<blocks, threads, 0, stream>>>(
        req_slot_ids.data_ptr<int32_t>(),
        query_spans.data_ptr<int32_t>(),
        input_ids.data_ptr<int32_t>(),
        accepted_counts.data_ptr<int32_t>(),
        dev_req_ptr,
        ready_flags_ptr,
        ready_flags_len,
        target_seq_ptr,
        engram_lookback.data_ptr<int32_t>(),
        req_cap,
        row_cap,
        max_seqs,
        lookback_depth);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void __launch_bounds__(256) reset_grammar_verify_state_kernel(
    uint8_t* __restrict__ grammar_active,
    int64_t active_n,
    int32_t* __restrict__ forced_tokens,
    int64_t forced_n,
    int32_t* __restrict__ any_unforced_row,
    int32_t any_unforced_val,
    int32_t* __restrict__ any_grammar_active,
    int32_t active_val,
    int32_t* __restrict__ stage_active,
    int32_t* __restrict__ stage_count,
    bool clear_stage_count,
    int64_t* __restrict__ expected_seq,
    int64_t seq_val,
    bool write_seq) {
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    if (grammar_active != nullptr) {
        for (int64_t i = tid; i < active_n; i += 256) {
            grammar_active[i] = 0u;
        }
    }
    if (forced_tokens != nullptr) {
        for (int64_t i = tid; i < forced_n; i += 256) {
            forced_tokens[i] = -1;
        }
    }
    if (tid == 0) {
        if (any_unforced_row != nullptr) {
            *any_unforced_row = any_unforced_val;
        }
        if (any_grammar_active != nullptr) {
            *any_grammar_active = active_val;
        }
        if (stage_active != nullptr) {
            *stage_active = active_val;
        }
        if (clear_stage_count && stage_count != nullptr) {
            *stage_count = 0;
        }
        if (write_seq && expected_seq != nullptr) {
            *expected_seq = seq_val;
        }
    }
}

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
    bool write_seq) {
    std::optional<torch::Device> dev;
    auto bind_dev = [&](const torch::Tensor& t, const char* name) {
        TORCH_CHECK(t.is_cuda() && t.is_contiguous(),
                    "reset_grammar_verify_state: ", name, " must be contiguous CUDA tensor");
        if (!dev.has_value()) {
            dev = t.device();
        } else {
            TORCH_CHECK(t.device() == *dev,
                        "reset_grammar_verify_state: ", name, " device mismatch");
        }
    };
    auto check_align = [&](const void* ptr, std::size_t align, const char* name) {
        TORCH_CHECK(
            (reinterpret_cast<std::uintptr_t>(ptr) & (align - 1u)) == 0u,
            "reset_grammar_verify_state: ", name, " pointer must be ", align, "-byte aligned");
    };
    struct WriteRange {
        const void* ptr;
        std::size_t bytes;
        const char* name;
    };
    WriteRange ranges[7];
    int n_ranges = 0;
    auto add_write_range = [&](const void* ptr, std::size_t bytes, const char* name) {
        if (ptr != nullptr && bytes > 0u) {
            ranges[n_ranges++] = WriteRange{ptr, bytes, name};
        }
    };

    uint8_t* active_ptr = nullptr;
    int64_t active_n = 0;
    if (grammar_active.has_value() && grammar_active->defined()) {
        bind_dev(*grammar_active, "grammar_active");
        TORCH_CHECK(grammar_active->scalar_type() == torch::kUInt8 ||
                        grammar_active->scalar_type() == torch::kBool,
                    "reset_grammar_verify_state: grammar_active must be uint8/bool");
        active_ptr = static_cast<uint8_t*>(grammar_active->data_ptr());
        active_n = grammar_active->numel();
        add_write_range(active_ptr, static_cast<std::size_t>(active_n), "grammar_active");
    }

    int32_t* forced_ptr = nullptr;
    int64_t forced_n = 0;
    if (forced_tokens.has_value() && forced_tokens->defined()) {
        bind_dev(*forced_tokens, "forced_tokens");
        TORCH_CHECK(forced_tokens->scalar_type() == torch::kInt32,
                    "reset_grammar_verify_state: forced_tokens must be int32");
        forced_ptr = forced_tokens->data_ptr<int32_t>();
        forced_n = forced_tokens->numel();
        if (forced_n > 0) {
            check_align(forced_ptr, 4u, "forced_tokens");
            add_write_range(forced_ptr, static_cast<std::size_t>(forced_n) * sizeof(int32_t), "forced_tokens");
        }
    }

    int32_t* unforced_ptr = nullptr;
    if (any_unforced_row.has_value() && any_unforced_row->defined()) {
        bind_dev(*any_unforced_row, "any_unforced_row");
        TORCH_CHECK(any_unforced_row->scalar_type() == torch::kInt32 && any_unforced_row->numel() >= 1,
                    "reset_grammar_verify_state: any_unforced_row must be int32[>=1]");
        unforced_ptr = any_unforced_row->data_ptr<int32_t>();
        check_align(unforced_ptr, 4u, "any_unforced_row");
        add_write_range(unforced_ptr, sizeof(int32_t), "any_unforced_row");
    }

    int32_t* any_act_ptr = nullptr;
    if (any_grammar_active.has_value() && any_grammar_active->defined()) {
        bind_dev(*any_grammar_active, "any_grammar_active");
        TORCH_CHECK(any_grammar_active->scalar_type() == torch::kInt32 && any_grammar_active->numel() >= 1,
                    "reset_grammar_verify_state: any_grammar_active must be int32[>=1]");
        any_act_ptr = any_grammar_active->data_ptr<int32_t>();
        check_align(any_act_ptr, 4u, "any_grammar_active");
        add_write_range(any_act_ptr, sizeof(int32_t), "any_grammar_active");
    }

    int32_t* stg_act_ptr = nullptr;
    if (stage_active.has_value() && stage_active->defined()) {
        bind_dev(*stage_active, "stage_active");
        TORCH_CHECK(stage_active->scalar_type() == torch::kInt32 && stage_active->numel() >= 1,
                    "reset_grammar_verify_state: stage_active must be int32[>=1]");
        stg_act_ptr = stage_active->data_ptr<int32_t>();
        check_align(stg_act_ptr, 4u, "stage_active");
        add_write_range(stg_act_ptr, sizeof(int32_t), "stage_active");
    }

    int32_t* stg_cnt_ptr = nullptr;
    if (stage_count.has_value() && stage_count->defined()) {
        bind_dev(*stage_count, "stage_count");
        TORCH_CHECK(stage_count->scalar_type() == torch::kInt32 && stage_count->numel() >= 1,
                    "reset_grammar_verify_state: stage_count must be int32[>=1]");
        stg_cnt_ptr = stage_count->data_ptr<int32_t>();
        if (clear_stage_count) {
            check_align(stg_cnt_ptr, 4u, "stage_count");
            add_write_range(stg_cnt_ptr, sizeof(int32_t), "stage_count");
        }
    }

    int64_t* seq_ptr = nullptr;
    if (expected_seq.has_value() && expected_seq->defined()) {
        bind_dev(*expected_seq, "expected_seq");
        TORCH_CHECK(expected_seq->scalar_type() == torch::kInt64 && expected_seq->numel() >= 1,
                    "reset_grammar_verify_state: expected_seq must be int64[>=1]");
        seq_ptr = expected_seq->data_ptr<int64_t>();
        if (write_seq) {
            check_align(seq_ptr, 8u, "expected_seq");
            add_write_range(seq_ptr, sizeof(int64_t), "expected_seq");
        }
    }

    for (int i = 0; i < n_ranges; ++i) {
        for (int j = i + 1; j < n_ranges; ++j) {
            const auto a0 = reinterpret_cast<std::uintptr_t>(ranges[i].ptr);
            const auto b0 = reinterpret_cast<std::uintptr_t>(ranges[j].ptr);
            const bool ov = (a0 < b0 + ranges[j].bytes) && (b0 < a0 + ranges[i].bytes);
            TORCH_CHECK(
                !ov,
                "reset_grammar_verify_state: ", ranges[i].name, " overlaps ", ranges[j].name);
        }
    }

    if (!dev.has_value()) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(*dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    reset_grammar_verify_state_kernel<<<1, 256, 0, stream>>>(
        active_ptr,
        active_n,
        forced_ptr,
        forced_n,
        unforced_ptr,
        static_cast<int32_t>(any_unforced_val),
        any_act_ptr,
        static_cast<int32_t>(active_val),
        stg_act_ptr,
        stg_cnt_ptr,
        clear_stage_count,
        seq_ptr,
        seq_val,
        write_seq);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cuda_copy_and_record(
    torch::Tensor dst,
    torch::Tensor src,
    int64_t event_ptr) {
    TORCH_CHECK(dst.defined() && src.defined(), "cuda_copy_and_record: undefined tensor");
    TORCH_CHECK(dst.is_contiguous() && src.is_contiguous(),
                "cuda_copy_and_record: dst and src must be contiguous");
    TORCH_CHECK(dst.scalar_type() == src.scalar_type() && dst.numel() == src.numel(),
                "cuda_copy_and_record: dst and src must have matching dtype and numel");

    const bool dst_cuda = dst.is_cuda();
    const bool src_cuda = src.is_cuda();
    TORCH_CHECK(dst_cuda || src_cuda, "cuda_copy_and_record: at least one tensor must be on CUDA");
    if (dst_cuda && src_cuda) {
        TORCH_CHECK(dst.get_device() == src.get_device(),
                    "cuda_copy_and_record: CUDA dst and src must be on the same device");
    } else if (dst_cuda) {
        TORCH_CHECK(src.device().is_cpu() && (src.numel() == 0 || src.is_pinned()),
                    "cuda_copy_and_record: non-CUDA src must be pinned CPU memory");
    } else {
        TORCH_CHECK(dst.device().is_cpu() && (dst.numel() == 0 || dst.is_pinned()),
                    "cuda_copy_and_record: non-CUDA dst must be pinned CPU memory");
    }

    const int dev = dst_cuda ? dst.get_device() : src.get_device();
    const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(dev));
    const at::cuda::CUDAStream cuda_stream =
        at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev));
    cudaStream_t stream = cuda_stream.stream();

    if (event_ptr != 0) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
        TORCH_CHECK(cap_err == cudaSuccess,
                    "cuda_copy_and_record: cudaStreamIsCapturing failed: ",
                    cudaGetErrorString(cap_err));
        TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                    "cuda_copy_and_record: non-zero event_ptr is not supported during CUDA graph capture");
    }

    const std::size_t nbytes = static_cast<std::size_t>(dst.numel()) * dst.element_size();
    if (nbytes > 0u) {
        const cudaMemcpyKind kind =
            (dst_cuda && src_cuda)
                ? cudaMemcpyDeviceToDevice
                : (dst_cuda ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost);
        const cudaError_t err = cudaMemcpyAsync(dst.data_ptr(), src.data_ptr(), nbytes, kind, stream);
        TORCH_CHECK(err == cudaSuccess,
                    "cuda_copy_and_record: cudaMemcpyAsync failed: ", cudaGetErrorString(err));
        if (dst_cuda != src_cuda) {
            const torch::Tensor& cpu_t = dst_cuda ? src : dst;
            if (auto* host_alloc = at::getHostAllocator(at::kCUDA)) {
                host_alloc->record_event(
                    cpu_t.storage().data_ptr().get(),
                    cpu_t.storage().data_ptr().get_context(),
                    cuda_stream.unwrap());
            }
        }
    }
    if (event_ptr != 0) {
        const cudaError_t ev_err = cudaEventRecord(
            reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(event_ptr)), stream);
        if (ev_err != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaGetLastError();
            TORCH_CHECK(false,
                        "cuda_copy_and_record: cudaEventRecord failed: ",
                        cudaGetErrorString(ev_err));
        }
    }
}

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
    double min_survival) {
    TORCH_CHECK(dst_meta.defined() && src_meta_pin.defined() && pin_i32.defined(),
                "pack_verify_b1_and_copy: undefined tensor");
    TORCH_CHECK(dst_meta.is_cuda() && dst_meta.is_contiguous() &&
                    dst_meta.scalar_type() == torch::kInt32,
                "pack_verify_b1_and_copy: dst_meta must be contiguous CUDA int32");
    TORCH_CHECK(src_meta_pin.device().is_cpu() && src_meta_pin.is_contiguous() &&
                    src_meta_pin.scalar_type() == torch::kInt32 &&
                    src_meta_pin.numel() == dst_meta.numel() &&
                    src_meta_pin.numel() >= 2 && src_meta_pin.is_pinned(),
                "pack_verify_b1_and_copy: src_meta_pin must be matching pinned CPU int32");
    TORCH_CHECK(pin_i32.device().is_cpu() && pin_i32.is_contiguous() &&
                    pin_i32.scalar_type() == torch::kInt32,
                "pack_verify_b1_and_copy: pin_i32 must be contiguous CPU int32");
    TORCH_CHECK(req_cap >= 1 && row_cap >= 1 && block_size >= 0 && qlen >= 1 && qlen <= row_cap,
                "pack_verify_b1_and_copy: invalid geometry");
    TORCH_CHECK((gather_flags & kGatherFlagAdaptiveVerify) == 0,
                "pack_verify_b1_and_copy: adaptive verify is not supported on B=1 fast path");

    const int64_t n_crs = static_cast<int64_t>(unique_crs.size());
    int64_t mode_extra = 0, row_part = 0, req_mul = 0, req_part = 0, t1 = 0, t2 = 0;
    int64_t base_i32 = 0, exact_i32 = 0, f32_words = 0, t3 = 0, exact_meta = 0;
    TORCH_CHECK(!__builtin_mul_overflow(req_cap, block_size, &mode_extra) &&
                    !__builtin_mul_overflow(row_cap, static_cast<int64_t>(3), &row_part) &&
                    !__builtin_add_overflow(static_cast<int64_t>(10), n_crs, &req_mul) &&
                    !__builtin_mul_overflow(req_cap, req_mul, &req_part) &&
                    !__builtin_add_overflow(row_part, req_part, &t1) &&
                    !__builtin_add_overflow(t1, mode_extra, &t2) &&
                    !__builtin_add_overflow(t2, static_cast<int64_t>(4), &base_i32) &&
                    !__builtin_add_overflow(base_i32, req_cap, &exact_i32) &&
                    !__builtin_mul_overflow(req_cap, static_cast<int64_t>(2), &f32_words) &&
                    !__builtin_add_overflow(exact_i32, f32_words, &t3) &&
                    !__builtin_add_overflow(t3, static_cast<int64_t>(2), &exact_meta),
                "pack_verify_b1_and_copy: capacity overflow");
    for (int64_t c = 0; c < n_crs; ++c) {
        TORCH_CHECK(unique_crs[c] > 0 && unique_crs[c] <= INT32_MAX,
                    "pack_verify_b1_and_copy: unique_crs out of range");
    }

    // Verify exact contiguous slab layout matching StaticGraphStepBuffers:
    // [int32 metadata + anchors (exact_i32), temperatures + draft_temperatures (2 * req_cap),
    //  adaptive_row_budget (1), adaptive_min_survival (1)].
    TORCH_CHECK(src_meta_pin.numel() == exact_meta,
                "pack_verify_b1_and_copy: src_meta_pin length mismatch");
    const auto* meta_base_ptr = src_meta_pin.data_ptr<int32_t>();
    TORCH_CHECK(pin_i32.numel() == exact_i32 && pin_i32.data_ptr<int32_t>() == meta_base_ptr,
                "pack_verify_b1_and_copy: pin_i32 must alias src_meta_pin[:exact_i32]");

    float* fdst = nullptr;
    if (pack_f32) {
        TORCH_CHECK(pin_f32.has_value() && pin_f32->defined(),
                    "pack_verify_b1_and_copy: pin_f32 is required when pack_f32 is true");
        TORCH_CHECK(pin_f32->device().is_cpu() && pin_f32->is_contiguous() &&
                        pin_f32->scalar_type() == torch::kFloat32 &&
                        pin_f32->numel() == f32_words,
                    "pack_verify_b1_and_copy: invalid pin_f32");
        const auto expected_f32_addr =
            reinterpret_cast<std::uintptr_t>(meta_base_ptr + exact_i32);
        const auto f32_begin = reinterpret_cast<std::uintptr_t>(pin_f32->data_ptr<float>());
        TORCH_CHECK(f32_begin == expected_f32_addr,
                    "pack_verify_b1_and_copy: pin_f32 must alias src_meta_pin[exact_i32:-2]");
        fdst = pin_f32->data_ptr<float>();
    }

    const int dev = dst_meta.get_device();
    const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(dev));
    const at::cuda::CUDAStream cuda_stream =
        at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev));
    cudaStream_t stream = cuda_stream.stream();

    cudaEvent_t h2d_ev = nullptr;
    if (h2d_event_ptr != 0) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
        TORCH_CHECK(cap_err == cudaSuccess,
                    "pack_verify_b1_and_copy: cudaStreamIsCapturing failed: ",
                    cudaGetErrorString(cap_err));
        TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                    "pack_verify_b1_and_copy: non-zero h2d_event_ptr unsupported during capture");
        h2d_ev = reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(h2d_event_ptr));
        cudaError_t qerr = cudaEventQuery(h2d_ev);
        if (qerr == cudaErrorNotReady) {
            qerr = cudaEventSynchronize(h2d_ev);
        }
        TORCH_CHECK(qerr == cudaSuccess,
                    "pack_verify_b1_and_copy: h2d event error: ",
                    cudaGetErrorString(qerr));
    }

    // Pack B=1 metadata into pinned staging (bit-exact with pack_verify_pinned).
    int32_t* dst = pin_i32.data_ptr<int32_t>();
    int32_t* ids_out = dst;
    int32_t* pos_out = ids_out + row_cap;
    int32_t* row_reqs_out = pos_out + row_cap;
    int32_t* req_slots_out = row_reqs_out + row_cap;
    int32_t* committed_out = req_slots_out + req_cap;
    int32_t* seq_lens_out = committed_out + req_cap;
    int32_t* new_ends_out = seq_lens_out + req_cap;
    int32_t* page_cnt_out = new_ends_out + req_cap;
    int32_t* spans_out = page_cnt_out + req_cap;
    int32_t* qsl_out = spans_out + req_cap * 3;
    int32_t* dev_rows_out = qsl_out + (req_cap + 1);
    int32_t* dev_reqs_out = dev_rows_out + 1;
    int32_t* gflags_out = dev_reqs_out + 1;
    int32_t* src_flags_out = gflags_out + 1;
    int32_t* draft_mat_out = src_flags_out + req_cap;
    int32_t* comp_seq_base = draft_mat_out + mode_extra;
    int32_t* anchors_out = comp_seq_base + n_crs * req_cap;

    const int32_t sflag = static_cast<int32_t>(input_source_flag);
    const int64_t toks_n = static_cast<int64_t>(flat_tokens.size());
    const int64_t* toks_p = flat_tokens.data();
    const bool has_host_toks = (sflag != kInputSourceDraftBuffer) && (qlen <= toks_n);

    for (int64_t k = 0; k < qlen; ++k) {
        ids_out[k] = has_host_toks ? static_cast<int32_t>(toks_p[k]) : 0;
        pos_out[k] = static_cast<int32_t>(pos0 + k);
        row_reqs_out[k] = 0;
    }
    for (int64_t r = qlen; r < row_cap; ++r) {
        ids_out[r] = 0;
        pos_out[r] = 0;
        row_reqs_out[r] = static_cast<int32_t>(sentinel_req);
    }

    if (anchors_out != nullptr) {
        anchors_out[0] = has_host_toks ? static_cast<int32_t>(toks_p[0]) : 0;
    }
    const int64_t copy_drafts = std::min<int64_t>(std::max<int64_t>(0, qlen - 1), block_size);
    for (int64_t k = 0; k < copy_drafts; ++k) {
        draft_mat_out[k] = has_host_toks ? static_cast<int32_t>(toks_p[1 + k]) : 0;
    }
    for (int64_t k = copy_drafts; k < block_size; ++k) {
        draft_mat_out[k] = 0;
    }

    spans_out[0] = 0;
    spans_out[1] = static_cast<int32_t>(qlen);
    spans_out[2] = static_cast<int32_t>(pos0);

    qsl_out[0] = 0;
    const int32_t qlen_i32 = static_cast<int32_t>(qlen);
    qsl_out[1] = qlen_i32;

    req_slots_out[0] = static_cast<int32_t>(slot);
    committed_out[0] = static_cast<int32_t>(pos0);
    const int32_t slen = static_cast<int32_t>(pos0 + qlen);
    seq_lens_out[0] = slen;
    new_ends_out[0] = slen;
    page_cnt_out[0] = static_cast<int32_t>(page_count);
    src_flags_out[0] = sflag;

    for (int64_t b = 1; b < req_cap; ++b) {
        req_slots_out[b] = -1;
        committed_out[b] = 0;
        seq_lens_out[b] = 0;
        new_ends_out[b] = 0;
        page_cnt_out[b] = 0;
        spans_out[b * 3 + 0] = 0;
        spans_out[b * 3 + 1] = 0;
        spans_out[b * 3 + 2] = 0;
        qsl_out[b + 1] = qlen_i32;
        src_flags_out[b] = 0;
        int32_t* drow = draft_mat_out + b * block_size;
        for (int64_t k = 0; k < block_size; ++k) drow[k] = 0;
        if (anchors_out != nullptr) anchors_out[b] = 0;
    }

    *dev_rows_out = qlen_i32;
    *dev_reqs_out = 1;
    *gflags_out = static_cast<int32_t>(gather_flags);

    for (int64_t c = 0; c < n_crs; ++c) {
        const int32_t cr = static_cast<int32_t>(unique_crs[c]);
        int32_t* out_c = comp_seq_base + c * req_cap;
        out_c[0] = (cr == 1) ? slen : ((cr == 2) ? (slen >> 1) : (slen / cr));
        for (int64_t b = 1; b < req_cap; ++b) out_c[b] = 0;
    }

    if (fdst != nullptr) {
        auto pack_temp = [](double v) -> float {
            return (v > 0.0) ? std::max<float>(static_cast<float>(v), 1e-5f)
                             : static_cast<float>(v);
        };
        fdst[0] = pack_temp(temperature);
        fdst[req_cap] = draft_temperature < 0.0 ? -1.0f : pack_temp(draft_temperature);
        for (int64_t b = 1; b < req_cap; ++b) {
            fdst[b] = 0.0f;
            fdst[req_cap + b] = 0.0f;
        }
    }

    int32_t* meta_ptr = src_meta_pin.data_ptr<int32_t>();
    const int64_t meta_n = src_meta_pin.numel();
    meta_ptr[meta_n - 2] = static_cast<int32_t>(row_budget);
    const float surv_f32 = static_cast<float>(min_survival);
    std::memcpy(meta_ptr + (meta_n - 1), &surv_f32, sizeof(float));

    struct H2DCleanupGuard {
        cudaStream_t stream = nullptr;
        bool active = false;
        ~H2DCleanupGuard() noexcept {
            if (active) {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
            }
        }
    } h2d_guard{stream, false};

    const std::size_t nbytes = static_cast<std::size_t>(meta_n) * sizeof(int32_t);
    const cudaError_t cerr = cudaMemcpyAsync(
        dst_meta.data_ptr(), meta_ptr, nbytes, cudaMemcpyHostToDevice, stream);
    TORCH_CHECK(cerr == cudaSuccess,
                "pack_verify_b1_and_copy: cudaMemcpyAsync failed: ", cudaGetErrorString(cerr));
    h2d_guard.active = true;
    if (auto* host_alloc = at::getHostAllocator(at::kCUDA)) {
        host_alloc->record_event(
            src_meta_pin.storage().data_ptr().get(),
            src_meta_pin.storage().data_ptr().get_context(),
            cuda_stream.unwrap());
    }
    if (h2d_ev != nullptr) {
        const cudaError_t ev_err = cudaEventRecord(h2d_ev, stream);
        TORCH_CHECK(ev_err == cudaSuccess,
                    "pack_verify_b1_and_copy: cudaEventRecord failed: ",
                    cudaGetErrorString(ev_err));
    }
    h2d_guard.active = false;
}

}  // namespace keel_deepseek_v41
