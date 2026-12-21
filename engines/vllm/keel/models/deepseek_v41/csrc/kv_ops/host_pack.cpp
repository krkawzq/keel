#include "kv_ops/step_state_ops.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>

namespace keel_deepseek_v41 {
namespace {

inline int64_t checked_add_i64(int64_t a, int64_t b, const char* msg) {
    int64_t out = 0;
    TORCH_CHECK(!__builtin_add_overflow(a, b, &out), msg);
    return out;
}

inline int64_t checked_mul_i64(int64_t a, int64_t b, const char* msg) {
    int64_t out = 0;
    TORCH_CHECK(!__builtin_mul_overflow(a, b, &out), msg);
    return out;
}

}  // namespace

void write_slot_pages_pinned(
    torch::Tensor pin_row,
    int64_t first_page,
    torch::IntArrayRef pages) {
    TORCH_CHECK(pin_row.device().is_cpu() && pin_row.scalar_type() == torch::kInt32 &&
                    pin_row.is_contiguous(),
                "pin_row must be contiguous CPU int32 tensor");
    const int64_t n = static_cast<int64_t>(pages.size());
    const int64_t end_page = checked_add_i64(first_page, n, "write_slot_pages_pinned: index overflow");
    TORCH_CHECK(first_page >= 0 && end_page <= pin_row.numel(),
                "write_slot_pages_pinned out of bounds");
    int32_t* dst = pin_row.data_ptr<int32_t>() + first_page;
    const int64_t* src = pages.data();
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = static_cast<int32_t>(src[i]);
    }
}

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
    torch::IntArrayRef page_counts) {
    TORCH_CHECK(pin_i32.device().is_cpu() && pin_i32.scalar_type() == torch::kInt32 &&
                    pin_i32.is_contiguous(),
                "pin_i32 must be contiguous CPU int32 tensor");
    const int64_t num_reqs = static_cast<int64_t>(member_slots.size());
    const int64_t n_crs = static_cast<int64_t>(unique_crs.size());
    TORCH_CHECK(req_cap >= 0 && row_cap >= 0, "pack_decode_pinned: negative capacity");
    const int64_t row_part = checked_mul_i64(row_cap, 3, "pack_decode_pinned: row_cap overflow");
    const int64_t req_mul = checked_add_i64(10, n_crs, "pack_decode_pinned: n_crs overflow");
    const int64_t req_part = checked_mul_i64(req_cap, req_mul, "pack_decode_pinned: req_cap overflow");
    const int64_t expected_i32 = checked_add_i64(
        checked_add_i64(row_part, req_part, "pack_decode_pinned: capacity overflow"),
        4,
        "pack_decode_pinned: capacity overflow");
    TORCH_CHECK(pin_i32.numel() >= expected_i32, "pin_i32 buffer too small");
    TORCH_CHECK(num_reqs <= row_cap && num_reqs <= req_cap, "num_reqs exceeds bucket capacity");
    TORCH_CHECK(static_cast<int64_t>(member_positions.size()) >= num_reqs,
                "pack_decode_pinned: member_positions shorter than member_slots");
    for (int64_t c = 0; c < n_crs; ++c) {
        TORCH_CHECK(unique_crs[c] > 0 && unique_crs[c] <= INT32_MAX,
                    "pack_decode_pinned: unique_crs entries must be in [1, INT32_MAX]");
    }

    int32_t* dst = pin_i32.data_ptr<int32_t>();
    const int64_t* slots_p = member_slots.data();
    const int64_t* pos_p = member_positions.data();
    const int64_t* toks_p = flat_tokens.data();
    const int64_t toks_n = static_cast<int64_t>(flat_tokens.size());
    const int64_t* src_flags_p = input_source_flags.data();
    const int64_t src_flags_n = static_cast<int64_t>(input_source_flags.size());
    const int64_t* pc_p = page_counts.data();
    const int64_t pc_n = static_cast<int64_t>(page_counts.size());

    int64_t o = 0;
    // 0. input_ids [row_cap]
    for (int64_t b = 0; b < num_reqs; ++b) {
        dst[o + b] = (b < toks_n) ? static_cast<int32_t>(toks_p[b]) : 0;
    }
    for (int64_t b = num_reqs; b < row_cap; ++b) dst[o + b] = 0;
    o += row_cap;

    // 1. positions_i32 [row_cap]
    for (int64_t b = 0; b < num_reqs; ++b) dst[o + b] = static_cast<int32_t>(pos_p[b]);
    for (int64_t b = num_reqs; b < row_cap; ++b) dst[o + b] = 0;
    o += row_cap;

    // 2. row_requests [row_cap]
    for (int64_t b = 0; b < num_reqs; ++b) dst[o + b] = static_cast<int32_t>(b);
    for (int64_t b = num_reqs; b < row_cap; ++b) dst[o + b] = static_cast<int32_t>(sentinel_req);
    o += row_cap;

    // 3. req_slot_ids [req_cap]
    for (int64_t b = 0; b < num_reqs; ++b) dst[o + b] = static_cast<int32_t>(slots_p[b]);
    for (int64_t b = num_reqs; b < req_cap; ++b) dst[o + b] = -1;
    o += req_cap;

    // 4. committed_tokens [req_cap]
    for (int64_t b = 0; b < num_reqs; ++b) dst[o + b] = static_cast<int32_t>(pos_p[b]);
    for (int64_t b = num_reqs; b < req_cap; ++b) dst[o + b] = 0;
    o += req_cap;

    // 5. seq_lens [req_cap]
    for (int64_t b = 0; b < num_reqs; ++b) dst[o + b] = static_cast<int32_t>(pos_p[b] + 1);
    for (int64_t b = num_reqs; b < req_cap; ++b) dst[o + b] = 0;
    o += req_cap;

    // 6. new_ends [req_cap]
    for (int64_t b = 0; b < num_reqs; ++b) dst[o + b] = static_cast<int32_t>(pos_p[b] + 1);
    for (int64_t b = num_reqs; b < req_cap; ++b) dst[o + b] = 0;
    o += req_cap;

    // 7. page_counts [req_cap]
    for (int64_t b = 0; b < num_reqs; ++b) {
        dst[o + b] = (b < pc_n) ? static_cast<int32_t>(pc_p[b]) : 0;
    }
    for (int64_t b = num_reqs; b < req_cap; ++b) dst[o + b] = 0;
    o += req_cap;

    // 8. query_spans [req_cap * 3]
    for (int64_t b = 0; b < num_reqs; ++b) {
        dst[o + b * 3 + 0] = static_cast<int32_t>(b);
        dst[o + b * 3 + 1] = 1;
        dst[o + b * 3 + 2] = static_cast<int32_t>(pos_p[b]);
    }
    for (int64_t b = num_reqs; b < req_cap; ++b) {
        dst[o + b * 3 + 0] = 0;
        dst[o + b * 3 + 1] = 0;
        dst[o + b * 3 + 2] = 0;
    }
    o += req_cap * 3;

    // 9. query_start_loc [req_cap + 1]
    for (int64_t b = 0; b <= num_reqs; ++b) dst[o + b] = static_cast<int32_t>(b);
    for (int64_t b = num_reqs + 1; b <= req_cap; ++b) dst[o + b] = static_cast<int32_t>(num_reqs);
    o += req_cap + 1;

    // 10-12. device_rows, device_requests, gather_flags
    dst[o++] = static_cast<int32_t>(num_reqs);
    dst[o++] = static_cast<int32_t>(num_reqs);
    dst[o++] = static_cast<int32_t>(gather_flags);

    // 13. input_source_flags [req_cap]
    for (int64_t b = 0; b < num_reqs; ++b) {
        dst[o + b] = (b < src_flags_n) ? static_cast<int32_t>(src_flags_p[b]) : 0;
    }
    for (int64_t b = num_reqs; b < req_cap; ++b) dst[o + b] = 0;
    o += req_cap;

    // 15. comp_seq_lens_by_cr [n_crs * req_cap]
    for (int64_t c = 0; c < n_crs; ++c) {
        const int64_t cr = unique_crs[c];
        if (cr == 1) {
            for (int64_t b = 0; b < num_reqs; ++b) {
                dst[o + b] = static_cast<int32_t>(pos_p[b] + 1);
            }
        } else if (cr == 2) {
            for (int64_t b = 0; b < num_reqs; ++b) {
                dst[o + b] = static_cast<int32_t>((pos_p[b] + 1) >> 1);
            }
        } else {
            for (int64_t b = 0; b < num_reqs; ++b) {
                dst[o + b] = static_cast<int32_t>((pos_p[b] + 1) / cr);
            }
        }
        if (num_reqs < req_cap) {
            std::memset(dst + o + num_reqs, 0, static_cast<size_t>(req_cap - num_reqs) * sizeof(int32_t));
        }
        o += req_cap;
    }

    if (pin_f32.has_value() && pin_f32->defined()) {
        TORCH_CHECK(pin_f32->device().is_cpu() && pin_f32->scalar_type() == torch::kFloat32 &&
                        pin_f32->is_contiguous() && pin_f32->numel() >= req_cap,
                    "pin_f32 must be contiguous CPU float32 tensor [>= req_cap]");
        float* fdst = pin_f32->data_ptr<float>();
        const double* tp = temperatures.data();
        const int64_t tn = static_cast<int64_t>(temperatures.size());
        for (int64_t b = 0; b < num_reqs; ++b) {
            const double tv = (b < tn) ? tp[b] : 0.0;
            fdst[b] = (tv > 0.0) ? std::max<float>(static_cast<float>(tv), 1e-5f) : static_cast<float>(tv);
        }
        for (int64_t b = num_reqs; b < req_cap; ++b) fdst[b] = 0.0f;
    }
}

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
    bool pack_f32) {
    TORCH_CHECK(pin_i32.device().is_cpu() && pin_i32.scalar_type() == torch::kInt32 &&
                    pin_i32.is_contiguous(),
                "pin_i32 must be contiguous CPU int32 tensor");
    const int64_t num_reqs = static_cast<int64_t>(member_slots.size());
    const int64_t n_crs = static_cast<int64_t>(unique_crs.size());
    TORCH_CHECK(req_cap >= 0 && row_cap >= 0 && block_size >= 0,
                "pack_verify_pinned: negative capacity or block_size");
    const int64_t mode_extra = checked_mul_i64(req_cap, block_size, "pack_verify_pinned: mode_extra overflow");
    const int64_t row_part = checked_mul_i64(row_cap, 3, "pack_verify_pinned: row_cap overflow");
    const int64_t req_mul = checked_add_i64(10, n_crs, "pack_verify_pinned: n_crs overflow");
    const int64_t req_part = checked_mul_i64(req_cap, req_mul, "pack_verify_pinned: req_cap overflow");
    const int64_t expected_i32 = checked_add_i64(
        checked_add_i64(
            checked_add_i64(row_part, req_part, "pack_verify_pinned: capacity overflow"),
            mode_extra,
            "pack_verify_pinned: capacity overflow"),
        4,
        "pack_verify_pinned: capacity overflow");
    TORCH_CHECK(pin_i32.numel() >= expected_i32, "pin_i32 buffer too small for verify");
    TORCH_CHECK(num_reqs <= req_cap, "pack_verify_pinned: num_reqs exceeds req_cap");
    TORCH_CHECK(static_cast<int64_t>(member_positions.size()) >= num_reqs,
                "pack_verify_pinned: member_positions shorter than member_slots");
    TORCH_CHECK(static_cast<int64_t>(member_qlens.size()) >= num_reqs,
                "pack_verify_pinned: member_qlens shorter than member_slots");
    for (int64_t c = 0; c < n_crs; ++c) {
        TORCH_CHECK(unique_crs[c] > 0 && unique_crs[c] <= INT32_MAX,
                    "pack_verify_pinned: unique_crs entries must be in [1, INT32_MAX]");
    }
    const bool is_adaptive = (gather_flags & kGatherFlagAdaptiveVerify) != 0;
    {
        int64_t total_qrows = 0;
        for (int64_t b = 0; b < num_reqs; ++b) {
            const int64_t qlen = member_qlens[b];
            TORCH_CHECK(qlen >= 0, "pack_verify_pinned: negative qlen");
            total_qrows = checked_add_i64(total_qrows, qlen, "pack_verify_pinned: total rows overflow");
        }
        if (!is_adaptive) {
            TORCH_CHECK(total_qrows <= row_cap, "pack_verify_pinned: total rows exceed row_cap");
        }
    }

    int32_t* dst = pin_i32.data_ptr<int32_t>();
    const int64_t* slots_p = member_slots.data();
    const int64_t* pos_p = member_positions.data();
    const int64_t* qlens_p = member_qlens.data();
    const int64_t* toks_p = flat_tokens.data();
    const int64_t toks_n = static_cast<int64_t>(flat_tokens.size());
    const int64_t* src_flags_p = input_source_flags.data();
    const int64_t src_flags_n = static_cast<int64_t>(input_source_flags.size());
    const int64_t* pc_p = page_counts.data();
    const int64_t pc_n = static_cast<int64_t>(page_counts.size());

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
    int64_t anchors_end = 0;
    const bool has_anchors_slice =
        !__builtin_add_overflow(expected_i32, req_cap, &anchors_end) && pin_i32.numel() >= anchors_end;
    int32_t* anchors_out = has_anchors_slice ? (comp_seq_base + n_crs * req_cap) : nullptr;

    int64_t row_cursor = 0;
    qsl_out[0] = 0;
    for (int64_t b = 0; b < num_reqs; ++b) {
        const int64_t pos0 = pos_p[b];
        const int64_t qlen = qlens_p[b];
        const int32_t sflag = (b < src_flags_n) ? static_cast<int32_t>(src_flags_p[b]) : 0;
        const bool has_host_toks_any = (sflag != kInputSourceDraftBuffer) && (row_cursor + qlen <= toks_n);
        const bool has_host_toks = (!is_adaptive) && has_host_toks_any;

        if (!is_adaptive) {
            for (int64_t k = 0; k < qlen; ++k) {
                ids_out[row_cursor + k] = has_host_toks ? static_cast<int32_t>(toks_p[row_cursor + k]) : 0;
                pos_out[row_cursor + k] = static_cast<int32_t>(pos0 + k);
                row_reqs_out[row_cursor + k] = static_cast<int32_t>(b);
            }
        }

        if (anchors_out != nullptr) {
            anchors_out[b] = (has_host_toks_any && qlen > 0) ? static_cast<int32_t>(toks_p[row_cursor]) : 0;
        }
        int32_t* drow = draft_mat_out + b * block_size;
        const int64_t copy_drafts = std::min<int64_t>(std::max<int64_t>(0, qlen - 1), block_size);
        for (int64_t k = 0; k < copy_drafts; ++k) {
            drow[k] = has_host_toks_any ? static_cast<int32_t>(toks_p[row_cursor + 1 + k]) : 0;
        }
        for (int64_t k = copy_drafts; k < block_size; ++k) {
            drow[k] = 0;
        }

        spans_out[b * 3 + 0] = static_cast<int32_t>(row_cursor);
        spans_out[b * 3 + 1] = static_cast<int32_t>(qlen);
        spans_out[b * 3 + 2] = static_cast<int32_t>(pos0);

        row_cursor += qlen;
        qsl_out[b + 1] = static_cast<int32_t>(std::min(row_cursor, row_cap));

        req_slots_out[b] = static_cast<int32_t>(slots_p[b]);
        committed_out[b] = static_cast<int32_t>(pos0);
        const int32_t slen = static_cast<int32_t>(pos0 + qlen);
        seq_lens_out[b] = slen;
        new_ends_out[b] = slen;
        page_cnt_out[b] = (b < pc_n) ? static_cast<int32_t>(pc_p[b]) : 0;
        src_flags_out[b] = sflag;
    }

    // Pad remaining rows and requests (or zero all row buffers when adaptive plan will compact on GPU).
    const int64_t pad_row_begin = is_adaptive ? 0 : row_cursor;
    for (int64_t r = pad_row_begin; r < row_cap; ++r) {
        ids_out[r] = 0;
        pos_out[r] = 0;
        row_reqs_out[r] = static_cast<int32_t>(sentinel_req);
    }
    const int32_t clamped_rows = static_cast<int32_t>(std::min(row_cursor, row_cap));
    for (int64_t b = num_reqs; b < req_cap; ++b) {
        req_slots_out[b] = -1;
        committed_out[b] = 0;
        seq_lens_out[b] = 0;
        new_ends_out[b] = 0;
        page_cnt_out[b] = 0;
        spans_out[b * 3 + 0] = 0;
        spans_out[b * 3 + 1] = 0;
        spans_out[b * 3 + 2] = 0;
        qsl_out[b + 1] = clamped_rows;
        src_flags_out[b] = 0;
        int32_t* drow = draft_mat_out + b * block_size;
        for (int64_t k = 0; k < block_size; ++k) drow[k] = 0;
        if (anchors_out != nullptr) anchors_out[b] = 0;
    }

    *dev_rows_out = clamped_rows;
    *dev_reqs_out = static_cast<int32_t>(num_reqs);
    *gflags_out = static_cast<int32_t>(gather_flags);

    for (int64_t c = 0; c < n_crs; ++c) {
        const int32_t cr = static_cast<int32_t>(unique_crs[c]);
        int32_t* out_c = comp_seq_base + c * req_cap;
        if (cr == 1) {
            std::memcpy(out_c, seq_lens_out, static_cast<size_t>(num_reqs) * sizeof(int32_t));
        } else if (cr == 2) {
            for (int64_t b = 0; b < num_reqs; ++b) out_c[b] = seq_lens_out[b] >> 1;
        } else {
            for (int64_t b = 0; b < num_reqs; ++b) out_c[b] = seq_lens_out[b] / cr;
        }
        if (num_reqs < req_cap) {
            std::memset(out_c + num_reqs, 0, static_cast<size_t>(req_cap - num_reqs) * sizeof(int32_t));
        }
    }

    if (pack_f32 && pin_f32.has_value() && pin_f32->defined()) {
        const int64_t need_f32 = checked_mul_i64(req_cap, 2, "pin_f32 capacity overflow");
        TORCH_CHECK(pin_f32->device().is_cpu() && pin_f32->scalar_type() == torch::kFloat32 &&
                        pin_f32->is_contiguous() && pin_f32->numel() >= need_f32,
                    "pin_f32 must be contiguous CPU float32 tensor [>= 2*req_cap]");
        TORCH_CHECK(static_cast<int64_t>(temperatures.size()) >= num_reqs,
                    "temperatures shorter than member_slots");
        TORCH_CHECK(static_cast<int64_t>(draft_temperatures.size()) >= num_reqs,
                    "draft_temperatures shorter than member_slots");
        float* fdst = pin_f32->data_ptr<float>();
        const double* tp = temperatures.data();
        const double* dtp = draft_temperatures.data();
        auto pack_temp = [](double v) -> float {
            if (v > 0.0) {
                return std::max<float>(static_cast<float>(v), 1e-5f);
            }
            return static_cast<float>(v);
        };
        for (int64_t b = 0; b < num_reqs; ++b) {
            fdst[b] = pack_temp(tp[b]);
            fdst[req_cap + b] = dtp[b] < 0.0 ? -1.0f : pack_temp(dtp[b]);
        }
        for (int64_t b = num_reqs; b < req_cap; ++b) {
            fdst[b] = 0.0f;
            fdst[req_cap + b] = 0.0f;
        }
    }
}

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
    int64_t gather_flags) {
    TORCH_CHECK(pin_i32.device().is_cpu() && pin_i32.scalar_type() == torch::kInt32 &&
                    pin_i32.is_contiguous(),
                "pin_i32 must be contiguous CPU int32 tensor");
    const int64_t num_reqs = static_cast<int64_t>(member_slots.size());
    TORCH_CHECK(req_cap >= 0 && row_cap >= 0 && block_size > 0,
                "pack_mtp_pinned: invalid capacity or block_size");
    const int64_t num_rows = checked_mul_i64(num_reqs, block_size, "pack_mtp_pinned: num_rows overflow");
    const int64_t row_part = checked_mul_i64(row_cap, 3, "pack_mtp_pinned: row_cap overflow");
    const int64_t req_part = checked_mul_i64(req_cap, 12, "pack_mtp_pinned: req_cap overflow");
    const int64_t expected_i32 = checked_add_i64(
        checked_add_i64(row_part, req_part, "pack_mtp_pinned: capacity overflow"),
        4,
        "pack_mtp_pinned: capacity overflow");
    TORCH_CHECK(pin_i32.numel() >= expected_i32, "pin_i32 buffer too small for mtp");
    TORCH_CHECK(num_reqs <= req_cap && num_rows <= row_cap,
                "pack_mtp_pinned: num_reqs or num_rows exceeds bucket capacity");
    TORCH_CHECK(static_cast<int64_t>(member_positions.size()) >= num_reqs,
                "pack_mtp_pinned: member_positions shorter than member_slots");

    int32_t* dst = pin_i32.data_ptr<int32_t>();
    const int64_t* slots_p = member_slots.data();
    const int64_t* pos_p = member_positions.data();
    const int64_t* anc_p = anchor_tokens.data();
    const int64_t anc_n = static_cast<int64_t>(anchor_tokens.size());
    const int64_t* fids_p = flat_ids.data();
    const int64_t fids_n = static_cast<int64_t>(flat_ids.size());
    const int64_t* src_flags_p = input_source_flags.data();
    const int64_t src_flags_n = static_cast<int64_t>(input_source_flags.size());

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
    int32_t* anchors_out = src_flags_out + req_cap;
    int32_t* anchor_pos_out = anchors_out + req_cap;

    const int32_t pad_req = static_cast<int32_t>(num_reqs < req_cap ? num_reqs : sentinel_req);
    const int32_t noise_i32 = static_cast<int32_t>(noise_token_id);

    for (int64_t b = 0; b < num_reqs; ++b) {
        const int64_t base = b * block_size;
        const int32_t pos0 = static_cast<int32_t>(pos_p[b]);
        const int32_t anc = (b < anc_n) ? static_cast<int32_t>(anc_p[b]) : 0;
        if (fids_n >= num_rows) {
            for (int64_t k = 0; k < block_size; ++k) {
                ids_out[base + k] = static_cast<int32_t>(fids_p[base + k]);
            }
        } else {
            ids_out[base] = anc;
            for (int64_t k = 1; k < block_size; ++k) {
                ids_out[base + k] = noise_i32;
            }
        }
        for (int64_t k = 0; k < block_size; ++k) {
            pos_out[base + k] = pos0 + static_cast<int32_t>(k);
            row_reqs_out[base + k] = static_cast<int32_t>(b);
        }
        req_slots_out[b] = static_cast<int32_t>(slots_p[b]);
        committed_out[b] = pos0;
        seq_lens_out[b] = pos0 + static_cast<int32_t>(block_size);
        new_ends_out[b] = 0;
        page_cnt_out[b] = 0;
        spans_out[b * 3 + 0] = static_cast<int32_t>(base);
        spans_out[b * 3 + 1] = static_cast<int32_t>(block_size);
        spans_out[b * 3 + 2] = pos0;
        qsl_out[b] = static_cast<int32_t>(base);
        src_flags_out[b] = (b < src_flags_n) ? static_cast<int32_t>(src_flags_p[b]) : 0;
        anchors_out[b] = anc;
        anchor_pos_out[b] = pos0;
    }
    qsl_out[num_reqs] = static_cast<int32_t>(num_rows);

    for (int64_t r = num_rows; r < row_cap; ++r) {
        ids_out[r] = 0;
        pos_out[r] = 0;
        row_reqs_out[r] = pad_req;
    }
    for (int64_t b = num_reqs; b < req_cap; ++b) {
        req_slots_out[b] = -1;
        committed_out[b] = 0;
        seq_lens_out[b] = 0;
        new_ends_out[b] = 0;
        page_cnt_out[b] = 0;
        spans_out[b * 3 + 0] = 0;
        spans_out[b * 3 + 1] = 0;
        spans_out[b * 3 + 2] = 0;
        qsl_out[b + 1] = static_cast<int32_t>(num_rows);
        src_flags_out[b] = 0;
        anchors_out[b] = 0;
        anchor_pos_out[b] = 0;
    }

    *dev_rows_out = static_cast<int32_t>(num_rows);
    *dev_reqs_out = static_cast<int32_t>(num_reqs);
    *gflags_out = static_cast<int32_t>(gather_flags);

    if (pack_f32 && pin_f32.has_value() && pin_f32->defined()) {
        const int64_t need_f32 = checked_mul_i64(req_cap, 2, "pin_f32 capacity overflow");
        TORCH_CHECK(pin_f32->device().is_cpu() && pin_f32->scalar_type() == torch::kFloat32 &&
                        pin_f32->is_contiguous() && pin_f32->numel() >= need_f32,
                    "pin_f32 must be contiguous CPU float32 tensor [>= 2*req_cap]");
        TORCH_CHECK(static_cast<int64_t>(temperatures.size()) >= num_reqs,
                    "temperatures shorter than member_slots");
        TORCH_CHECK(static_cast<int64_t>(draft_temperatures.size()) >= num_reqs,
                    "draft_temperatures shorter than member_slots");
        float* fdst = pin_f32->data_ptr<float>();
        const double* tp = temperatures.data();
        const double* dtp = draft_temperatures.data();
        auto pack_temp = [](double v) -> float {
            if (v > 0.0) {
                return std::max<float>(static_cast<float>(v), 1e-5f);
            }
            return static_cast<float>(v);
        };
        for (int64_t b = 0; b < num_reqs; ++b) {
            fdst[b] = pack_temp(tp[b]);
            fdst[req_cap + b] = dtp[b] < 0.0 ? -1.0f : pack_temp(dtp[b]);
        }
        for (int64_t b = num_reqs; b < req_cap; ++b) {
            fdst[b] = 0.0f;
            fdst[req_cap + b] = 0.0f;
        }
    }
}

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
    torch::IntArrayRef slot_pt_idx_lens) {
    TORCH_CHECK(pin_i32.device().is_cpu() && pin_i32.scalar_type() == torch::kInt32 &&
                    pin_i32.is_contiguous(),
                "pin_i32 must be contiguous CPU int32 tensor");
    TORCH_CHECK(pin_i64.device().is_cpu() && pin_i64.scalar_type() == torch::kInt64 &&
                    pin_i64.is_contiguous(),
                "pin_i64 must be contiguous CPU int64 tensor");

    const int64_t num_reqs = static_cast<int64_t>(member_slots.size());
    const int64_t n_crs = static_cast<int64_t>(unique_crs.size());
    TORCH_CHECK(num_decodes >= 0 && num_decodes <= num_reqs,
                "pack_prefill_pinned: num_decodes out of range");
    const int64_t num_prefills = num_reqs - num_decodes;
    const bool has_cached = !cached_tokens.empty();
    TORCH_CHECK(static_cast<int64_t>(member_positions.size()) >= num_reqs,
                "pack_prefill_pinned: member_positions shorter than member_slots");
    TORCH_CHECK(static_cast<int64_t>(member_qlens.size()) >= num_reqs,
                "pack_prefill_pinned: member_qlens shorter than member_slots");
    if (has_cached) {
        TORCH_CHECK(static_cast<int64_t>(cached_tokens.size()) >= num_reqs,
                    "pack_prefill_pinned: cached_tokens shorter than member_slots");
    }
    if (num_prefills > 0) {
        TORCH_CHECK(tile_rows > 0, "pack_prefill_pinned: tile_rows must be positive");
    }
    for (int64_t c = 0; c < n_crs; ++c) {
        TORCH_CHECK(unique_crs[c] > 0 && unique_crs[c] <= INT32_MAX,
                    "pack_prefill_pinned: unique_crs entries must be in [1, INT32_MAX]");
    }

    int64_t num_tokens = 0;
    int64_t num_decode_tokens = 0;
    int64_t max_seq = 0;
    int64_t num_tiles = 0;
    for (int64_t r = 0; r < num_reqs; ++r) {
        const int64_t qlen = member_qlens[r];
        TORCH_CHECK(qlen >= 0, "pack_prefill_pinned: negative qlen");
        const int64_t end_pos = checked_add_i64(member_positions[r], qlen, "pack_prefill_pinned: end_pos overflow");
        if (end_pos > max_seq) max_seq = end_pos;
        if (r < num_decodes) {
            num_decode_tokens = checked_add_i64(num_decode_tokens, qlen, "pack_prefill_pinned: decode tokens overflow");
        }
        if (num_prefills > 0 && (!is_mixed || r >= num_decodes)) {
            const int64_t tiles_r =
                (qlen == 0) ? 0 : (checked_add_i64(qlen - 1, tile_rows, "pack_prefill_pinned: tile count overflow") / tile_rows);
            num_tiles = checked_add_i64(num_tiles, tiles_r, "pack_prefill_pinned: num_tiles overflow");
        }
        num_tokens = checked_add_i64(num_tokens, qlen, "pack_prefill_pinned: num_tokens overflow");
    }

    const int64_t req_mul_pf = checked_add_i64(
        checked_add_i64(7, has_cached ? 1 : 0, "pack_prefill_pinned: req multiplier overflow"),
        n_crs,
        "pack_prefill_pinned: req multiplier overflow");
    const int64_t req_part_pf = checked_mul_i64(num_reqs, req_mul_pf, "pack_prefill_pinned: req layout overflow");
    const int64_t tok_mul_pf = include_input_ids ? 3 : 2;
    const int64_t tok_part_pf = checked_mul_i64(num_tokens, tok_mul_pf, "pack_prefill_pinned: token layout overflow");
    const int64_t tile_part_pf = checked_mul_i64(num_tiles, 3, "pack_prefill_pinned: tile layout overflow");
    const int64_t base_i32_len = checked_add_i64(
        checked_add_i64(
            checked_add_i64(req_part_pf, tok_part_pf, "pack_prefill_pinned: pin_i32 layout overflow"),
            tile_part_pf,
            "pack_prefill_pinned: pin_i32 layout overflow"),
        3,
        "pack_prefill_pinned: pin_i32 layout overflow");

    const bool pack_idx_slots =
        pin_slot_pt_idx.has_value() && pin_slot_pt_idx->defined() && n_crs > 0;
    const int64_t base_i64_len = checked_add_i64(
        num_tokens,
        pack_idx_slots ? checked_mul_i64(n_crs, num_tokens, "pack_prefill_pinned: pin_i64 layout overflow") : 0,
        "pack_prefill_pinned: pin_i64 layout overflow");

    TORCH_CHECK(pin_i32.numel() >= base_i32_len, "pack_prefill_pinned: pin_i32 too small");
    TORCH_CHECK(pin_i64.numel() >= base_i64_len, "pack_prefill_pinned: pin_i64 too small");

    int32_t* p32 = pin_i32.data_ptr<int32_t>();
    int64_t* p64 = pin_i64.data_ptr<int64_t>();

    int32_t* spans_out = p32;
    int32_t* row_reqs_out = spans_out + num_reqs * 3;
    int32_t* req_slots_out = row_reqs_out + num_tokens;
    int32_t* committed_out = req_slots_out + num_reqs;
    int32_t* dev_rows_out = committed_out + num_reqs;
    int32_t* dev_reqs_out = dev_rows_out + 1;
    int32_t* qsl_out = dev_reqs_out + 1;
    int32_t* seq_lens_out = qsl_out + (num_reqs + 1);
    int32_t* pos32_out = seq_lens_out + num_reqs;
    int32_t* tiles_out = pos32_out + num_tokens;
    int32_t* cached_out = tiles_out + num_tiles * 3;
    int32_t* comp_seq_out = cached_out + (has_cached ? num_reqs : 0);
    int32_t* input_ids_out = comp_seq_out + n_crs * num_reqs;

    int64_t* pos64_out = p64;

    int64_t row_cursor = 0;
    int64_t tile_cursor = 0;
    qsl_out[0] = 0;
    for (int64_t r = 0; r < num_reqs; ++r) {
        const int64_t slot = member_slots[r];
        const int64_t pos0 = member_positions[r];
        const int64_t qlen = member_qlens[r];
        spans_out[r * 3 + 0] = static_cast<int32_t>(row_cursor);
        spans_out[r * 3 + 1] = static_cast<int32_t>(qlen);
        spans_out[r * 3 + 2] = static_cast<int32_t>(pos0);
        req_slots_out[r] = static_cast<int32_t>(slot);
        committed_out[r] = static_cast<int32_t>(pos0);
        seq_lens_out[r] = static_cast<int32_t>(pos0 + qlen);
        if (has_cached) {
            const int64_t c = cached_tokens[r];
            cached_out[r] = static_cast<int32_t>(c > 0 ? c : 0);
        }

        // Split into contiguous single-stream fills so GCC auto-vectorizes writes into pinned RAM.
        const int32_t r_i32 = static_cast<int32_t>(r);
        std::fill_n(row_reqs_out + row_cursor, qlen, r_i32);
        int32_t* __restrict__ p32_dst = pos32_out + row_cursor;
        const int32_t pos0_i32 = static_cast<int32_t>(pos0);
        for (int64_t k = 0; k < qlen; ++k) {
            p32_dst[k] = pos0_i32 + static_cast<int32_t>(k);
        }
        int64_t* __restrict__ p64_dst = pos64_out + row_cursor;
        for (int64_t k = 0; k < qlen; ++k) {
            p64_dst[k] = pos0 + k;
        }

        if (num_prefills > 0 && (!is_mixed || r >= num_decodes)) {
            const int64_t pf_req_idx = is_mixed ? (r - num_decodes) : r;
            const int64_t pf_row_begin = is_mixed ? (row_cursor - num_decode_tokens) : row_cursor;
            for (int64_t off = 0; off < qlen; off += tile_rows) {
                const int64_t cnt = std::min<int64_t>(tile_rows, qlen - off);
                tiles_out[tile_cursor * 3 + 0] = static_cast<int32_t>(pf_req_idx);
                tiles_out[tile_cursor * 3 + 1] = static_cast<int32_t>(pf_row_begin + off);
                tiles_out[tile_cursor * 3 + 2] = static_cast<int32_t>(cnt);
                ++tile_cursor;
            }
        }

        row_cursor += qlen;
        qsl_out[r + 1] = static_cast<int32_t>(row_cursor);
    }

    *dev_rows_out = static_cast<int32_t>(num_tokens);
    *dev_reqs_out = static_cast<int32_t>(num_reqs);

    for (int64_t c = 0; c < n_crs; ++c) {
        const int32_t cr = static_cast<int32_t>(unique_crs[c]);
        int32_t* dst_c = comp_seq_out + c * num_reqs;
        if (cr == 1) {
            std::memcpy(dst_c, seq_lens_out, static_cast<size_t>(num_reqs) * sizeof(int32_t));
        } else if (cr == 2) {
            for (int64_t r = 0; r < num_reqs; ++r) dst_c[r] = seq_lens_out[r] >> 1;
        } else {
            for (int64_t r = 0; r < num_reqs; ++r) dst_c[r] = seq_lens_out[r] / cr;
        }
    }

    if (include_input_ids) {
        const int64_t* ft = flat_tokens.data();
        const int64_t ftn = static_cast<int64_t>(flat_tokens.size());
        const int64_t n = std::min<int64_t>(num_tokens, ftn);
        int32_t* __restrict__ id_dst = input_ids_out;
        for (int64_t i = 0; i < n; ++i) id_dst[i] = static_cast<int32_t>(ft[i]);
        if (n < num_tokens) {
            std::memset(id_dst + n, 0, static_cast<size_t>(num_tokens - n) * sizeof(int32_t));
        }
    }

    if (pack_idx_slots) {
        const auto& pt_t = *pin_slot_pt_idx;
        TORCH_CHECK(pt_t.device().is_cpu() && pt_t.scalar_type() == torch::kInt32 &&
                        pt_t.dim() == 2 && pt_t.stride(1) == 1,
                    "pin_slot_pt_idx must be 2D CPU int32 tensor with contiguous rows");
        TORCH_CHECK(page_tokens > 0, "pack_prefill_pinned: page_tokens must be positive");
        const int32_t* pt_base = pt_t.data_ptr<int32_t>();
        const int64_t pt_stride = pt_t.stride(0);
        const int64_t pt_cols = pt_t.size(1);
        const int64_t max_seqs = pt_t.size(0);
        const int64_t* pt_lens = slot_pt_idx_lens.data();
        const int64_t pt_lens_n = static_cast<int64_t>(slot_pt_idx_lens.size());

        for (int64_t c = 0; c < n_crs; ++c) {
            const int64_t cr = unique_crs[c];
            const int64_t rpp = page_tokens / cr;
            TORCH_CHECK(rpp > 0, "pack_prefill_pinned: page_tokens / cr must be positive");
            int64_t* out_idx = pos64_out + num_tokens + c * num_tokens;
            int64_t cursor = 0;
            for (int64_t r = 0; r < num_reqs; ++r) {
                const int64_t slot = member_slots[r];
                const int64_t pos0 = member_positions[r];
                const int64_t qlen = member_qlens[r];
                const int64_t req_cached = has_cached ? std::max<int64_t>(0, cached_tokens[r]) : 0;
                const bool valid_slot = (slot >= 0 && slot < max_seqs && slot < pt_lens_n);
                const int32_t* pages = valid_slot ? (pt_base + slot * pt_stride) : nullptr;
                const int64_t n_pages = valid_slot ? std::min<int64_t>(pt_lens[slot], pt_cols) : 0;

                int64_t* dst = out_idx + cursor;
                cursor += qlen;

                const int64_t skip = (req_cached > pos0) ? std::min<int64_t>(qlen, req_cached - pos0) : 0;
                if (skip > 0) {
                    std::fill_n(dst, skip, int64_t(-1));
                    dst += skip;
                }
                int64_t rem = qlen - skip;
                if (rem <= 0) continue;
                if (pages == nullptr || n_pages <= 0) {
                    std::fill_n(dst, rem, int64_t(-1));
                    continue;
                }

                int64_t p_cur = pos0 + skip;
                if (cr == 1) {
                    // Page-run loop: 1 division per request, zero divisions & zero page lookups per token!
                    int64_t p_idx = p_cur / rpp;
                    int64_t in_page = p_cur - p_idx * rpp;
                    while (rem > 0) {
                        const int64_t take = std::min<int64_t>(rem, rpp - in_page);
                        if (p_idx < n_pages && pages[p_idx] >= 0) {
                            const int64_t base_val = static_cast<int64_t>(pages[p_idx]) * rpp + in_page;
                            for (int64_t i = 0; i < take; ++i) {
                                dst[i] = base_val + i;
                            }
                        } else {
                            std::fill_n(dst, take, int64_t(-1));
                        }
                        dst += take;
                        rem -= take;
                        in_page = 0;
                        ++p_idx;
                    }
                } else if (cr == 2) {
                    // C2: even positions -> -1, odd positions -> pages[p_idx] * rpp + in_page.
                    if ((p_cur & 1LL) == 0) {
                        *dst++ = -1;
                        ++p_cur;
                        --rem;
                    }
                    if (rem > 0) {
                        const int64_t comp0 = p_cur >> 1;
                        int64_t p_idx = comp0 / rpp;
                        int64_t in_page = comp0 - p_idx * rpp;
                        while (rem >= 2) {
                            const int64_t take_pairs = std::min<int64_t>(rem >> 1, rpp - in_page);
                            if (p_idx < n_pages && pages[p_idx] >= 0) {
                                const int64_t base_val = static_cast<int64_t>(pages[p_idx]) * rpp + in_page;
                                for (int64_t i = 0; i < take_pairs; ++i) {
                                    dst[2 * i + 0] = base_val + i;
                                    dst[2 * i + 1] = -1;
                                }
                            } else {
                                std::fill_n(dst, take_pairs * 2, int64_t(-1));
                            }
                            dst += take_pairs * 2;
                            rem -= take_pairs * 2;
                            in_page += take_pairs;
                            if (in_page == rpp) {
                                in_page = 0;
                                ++p_idx;
                            }
                        }
                        if (rem == 1) {
                            if (p_idx < n_pages && pages[p_idx] >= 0) {
                                *dst = static_cast<int64_t>(pages[p_idx]) * rpp + in_page;
                            } else {
                                *dst = -1;
                            }
                        }
                    }
                } else {
                    // General cr > 2: incremental mod/page counter with zero inner divisions.
                    int64_t mod_rem = (p_cur + 1) % cr;
                    int64_t comp_pos = p_cur / cr;
                    int64_t p_idx = comp_pos / rpp;
                    int64_t in_page = comp_pos - p_idx * rpp;
                    for (int64_t k = 0; k < rem; ++k) {
                        if (mod_rem != 0) {
                            dst[k] = -1;
                        } else {
                            if (p_idx < n_pages && pages[p_idx] >= 0) {
                                dst[k] = static_cast<int64_t>(pages[p_idx]) * rpp + in_page;
                            } else {
                                dst[k] = -1;
                            }
                            if (++in_page == rpp) {
                                in_page = 0;
                                ++p_idx;
                            }
                        }
                        if (++mod_rem == cr) mod_rem = 0;
                    }
                }
            }
        }
    }

    return {base_i32_len, base_i64_len, num_tiles, max_seq, num_tokens, num_decode_tokens};
}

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
    int64_t req_cap) {
    TORCH_CHECK(req_cap >= 0 && num_reqs >= 0 && num_reqs <= req_cap,
                "pack_verify_sampling_controls_pinned: require 0 <= num_reqs <= req_cap");
    auto as_i32 = [](int64_t value) {
        TORCH_CHECK(value >= INT32_MIN && value <= INT32_MAX,
                    "pack_verify_sampling_controls_pinned: control exceeds int32");
        return static_cast<int32_t>(value);
    };

    if (pin_top_k.has_value() && pin_top_k->defined()) {
        const auto& tk_buf = *pin_top_k;
        TORCH_CHECK(tk_buf.device().is_cpu() && tk_buf.scalar_type() == torch::kInt32 &&
                        tk_buf.is_contiguous() && tk_buf.numel() >= req_cap,
                    "pack_verify_sampling_controls_pinned: pin_top_k must be contiguous CPU int32 [>= req_cap]");
        int32_t* dst = tk_buf.data_ptr<int32_t>();
        const int64_t n = static_cast<int64_t>(top_k.size());
        if (n == 0) {
            if (req_cap > 0) {
                std::memset(dst, 0, static_cast<size_t>(req_cap) * sizeof(int32_t));
            }
        } else {
            TORCH_CHECK(n >= num_reqs,
                        "pack_verify_sampling_controls_pinned: top_k shorter than num_reqs");
            const int64_t* src = top_k.data();
            for (int64_t b = 0; b < num_reqs; ++b) {
                dst[b] = as_i32(src[b]);
            }
            if (num_reqs < req_cap) {
                std::memset(dst + num_reqs, 0, static_cast<size_t>(req_cap - num_reqs) * sizeof(int32_t));
            }
        }
    }

    if (pin_f32.has_value() && pin_f32->defined()) {
        const auto& f32_buf = *pin_f32;
        const int64_t expected_f32 =
            checked_mul_i64(req_cap, 2, "pack_verify_sampling_controls_pinned: f32 capacity overflow");
        TORCH_CHECK(f32_buf.device().is_cpu() && f32_buf.scalar_type() == torch::kFloat32 &&
                        f32_buf.is_contiguous() && f32_buf.numel() >= expected_f32,
                    "pack_verify_sampling_controls_pinned: pin_f32 must be contiguous CPU float32 [>= 2 * req_cap]");
        float* tp_dst = f32_buf.data_ptr<float>();
        float* mp_dst = req_cap ? tp_dst + req_cap : tp_dst;

        const int64_t tp_n = static_cast<int64_t>(top_p.size());
        if (tp_n == 0) {
            for (int64_t b = 0; b < req_cap; ++b) tp_dst[b] = 1.0f;
        } else {
            TORCH_CHECK(tp_n >= num_reqs,
                        "pack_verify_sampling_controls_pinned: top_p shorter than num_reqs");
            const double* tp_src = top_p.data();
            for (int64_t b = 0; b < num_reqs; ++b) tp_dst[b] = static_cast<float>(tp_src[b]);
            for (int64_t b = num_reqs; b < req_cap; ++b) tp_dst[b] = 1.0f;
        }

        const int64_t mp_n = static_cast<int64_t>(min_p.size());
        if (mp_n == 0) {
            if (req_cap > 0) {
                std::memset(mp_dst, 0, static_cast<size_t>(req_cap) * sizeof(float));
            }
        } else {
            TORCH_CHECK(mp_n >= num_reqs,
                        "pack_verify_sampling_controls_pinned: min_p shorter than num_reqs");
            const double* mp_src = min_p.data();
            for (int64_t b = 0; b < num_reqs; ++b) {
                const double mv = mp_src[b];
                // Flush subnormal sentinels to 0.0f so float32 comparisons treat them as disabled.
                mp_dst[b] = (mv > 0.0 && mv < 1e-38) ? 0.0f : static_cast<float>(mv);
            }
            if (num_reqs < req_cap) {
                std::memset(mp_dst + num_reqs, 0, static_cast<size_t>(req_cap - num_reqs) * sizeof(float));
            }
        }
    }

    if (pin_controls_i32.has_value() && pin_controls_i32->defined()) {
        const auto& ctrl_buf = *pin_controls_i32;
        const int64_t dyn_cap =
            checked_mul_i64(req_cap, 4, "pack_verify_sampling_controls_pinned: controls capacity overflow");
        const int64_t expected_ctrl =
            checked_add_i64(dyn_cap, req_cap, "pack_verify_sampling_controls_pinned: controls capacity overflow");
        TORCH_CHECK(ctrl_buf.device().is_cpu() && ctrl_buf.scalar_type() == torch::kInt32 &&
                        ctrl_buf.is_contiguous() && ctrl_buf.numel() >= expected_ctrl,
                    "pack_verify_sampling_controls_pinned: pin_controls_i32 must be contiguous CPU int32 [>= 5 * req_cap]");
        int32_t* dyn_dst = ctrl_buf.data_ptr<int32_t>();
        int32_t* guard_dst = dyn_cap ? dyn_dst + dyn_cap : dyn_dst;

        const int64_t flat_n = static_cast<int64_t>(dynamic_banned_flat.size());
        const int64_t cnt_n = static_cast<int64_t>(dynamic_banned_counts.size());
        const int64_t* flat_src = dynamic_banned_flat.data();
        if (cnt_n == 0) {
            if (flat_n == 0) {
                for (int64_t i = 0; i < dyn_cap; ++i) dyn_dst[i] = -1;
            } else {
                const int64_t active_dyn = num_reqs * 4;
                TORCH_CHECK(flat_n == active_dyn,
                            "pack_verify_sampling_controls_pinned: stride-4 dynamic_banned_flat must have length 4 * num_reqs");
                for (int64_t i = 0; i < active_dyn; ++i) dyn_dst[i] = as_i32(flat_src[i]);
                for (int64_t i = active_dyn; i < dyn_cap; ++i) dyn_dst[i] = -1;
            }
        } else {
            TORCH_CHECK(cnt_n == num_reqs,
                        "pack_verify_sampling_controls_pinned: dynamic_banned_counts must have length num_reqs");
            const int64_t* cnt_src = dynamic_banned_counts.data();
            int64_t cursor = 0;
            for (int64_t b = 0; b < num_reqs; ++b) {
                const int64_t c = cnt_src[b];
                TORCH_CHECK(c >= 0 && c <= 4,
                            "pack_verify_sampling_controls_pinned: dynamic_banned count must be in [0, 4]");
                TORCH_CHECK(cursor + c <= flat_n,
                            "pack_verify_sampling_controls_pinned: dynamic_banned_flat shorter than sum(counts)");
                int32_t* row = dyn_dst + b * 4;
                for (int64_t j = 0; j < c; ++j) row[j] = as_i32(flat_src[cursor + j]);
                for (int64_t j = c; j < 4; ++j) row[j] = -1;
                cursor += c;
            }
            TORCH_CHECK(cursor == flat_n,
                        "pack_verify_sampling_controls_pinned: unused dynamic bans");
            for (int64_t i = num_reqs * 4; i < dyn_cap; ++i) dyn_dst[i] = -1;
        }

        const int64_t g_n = static_cast<int64_t>(trigger_guard.size());
        if (g_n == 0) {
            for (int64_t b = 0; b < req_cap; ++b) guard_dst[b] = -1;
        } else {
            TORCH_CHECK(g_n >= num_reqs,
                        "pack_verify_sampling_controls_pinned: trigger_guard shorter than num_reqs");
            const int64_t* g_src = trigger_guard.data();
            for (int64_t b = 0; b < num_reqs; ++b) guard_dst[b] = as_i32(g_src[b]);
            for (int64_t b = num_reqs; b < req_cap; ++b) guard_dst[b] = -1;
        }
    }
}

}  // namespace keel_deepseek_v41
