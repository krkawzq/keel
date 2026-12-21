#pragma once

// Which keys a query row sees. The reference and every kernel share these
// rules, so the canonical key order (SWA by ascending position, then the
// top-k list) is defined once.

#include "sparse_mla.h"
#include "common/macros.h"

namespace deepseek_v41::kernels::sm90a::sparse_mla {

struct RowBinding {
    std::uint32_t request;
    std::uint32_t position;
    context::QuerySpan span;

    HOST_DEVICE constexpr bool valid() const { return request != 0xffffffffu && span.row_count > 0u; }
};

HOST_DEVICE inline RowBinding bind_row(const SparseMlaInputs& in, std::uint32_t row, std::uint32_t req_limit) {
    const std::uint32_t request = in.row_requests != nullptr ? in.row_requests[row] : row;
    if (request >= req_limit) return {0xffffffffu, 0u, {0u, 0u, 0u}};
    const auto span = in.query_spans[request];
    if (span.row_count == 0u || row < span.row_begin || row - span.row_begin >= span.row_count) {
        return {0xffffffffu, 0u, {0u, 0u, 0u}};
    }
    return {request, span.first_position + (row - span.row_begin), span};
}

HOST_DEVICE inline RowBinding bind_row(const SparseMlaInputs& in, std::uint32_t row) {
    return bind_row(in, row, in.request_count);
}

// SWA keys of a row: history positions [history_begin, history_end) read
// from the history ring, then this step's positions [current_begin,
// current_end) read from the current ring. Both ranges are ascending and the
// first ends before the second begins.
struct SwaKeys {
    std::uint32_t history_begin;
    std::uint32_t history_end;
    std::uint32_t current_begin;
    std::uint32_t current_end;

    HOST_DEVICE constexpr std::uint32_t history_count() const { return history_end - history_begin; }
    HOST_DEVICE constexpr std::uint32_t current_count() const { return current_end - current_begin; }
    HOST_DEVICE constexpr std::uint32_t count() const { return history_count() + current_count(); }
};

HOST_DEVICE constexpr std::uint32_t clamp_sub(std::uint32_t a, std::uint32_t b) { return a > b ? a - b : 0u; }
HOST_DEVICE constexpr std::uint32_t max_u32(std::uint32_t a, std::uint32_t b) { return a > b ? a : b; }
HOST_DEVICE constexpr std::uint32_t min_u32(std::uint32_t a, std::uint32_t b) { return a < b ? a : b; }

// history is the request's valid range at step entry. Positions at or past
// first_position are this step's and never come from history.
HOST_DEVICE constexpr SwaKeys swa_keys(SparseMlaMode mode, std::uint32_t position, context::QuerySpan span,
                                       state::SwaHistoryRange history) {
    if (span.row_count == 0u) return {0u, 0u, 0u, 0u};
    constexpr std::uint32_t window = kSparseMlaWindow;
    const std::uint32_t first = span.first_position;
    std::uint32_t lo;
    std::uint32_t current_end;
    if (mode == SparseMlaMode::mtp) {
        lo = clamp_sub(first, window);
        current_end = first + span.row_count;
    } else {
        lo = clamp_sub(position + 1, window);
        current_end = position + 1;
    }
    std::uint32_t h_begin = max_u32(lo, history.valid_begin);
    std::uint32_t h_end = min_u32(history.valid_end, first);
    if (h_end < h_begin) h_end = h_begin;
    const std::uint32_t c_begin = max_u32(lo, first);
    return {h_begin, h_end, c_begin, current_end > c_begin ? current_end : c_begin};
}

HOST_DEVICE inline SwaKeys safe_swa_keys(const SparseMlaInputs& in, SparseMlaMode mode, std::uint32_t position,
                                         context::QuerySpan span, std::uint32_t request) {
    if (span.row_count == 0u) return {0u, 0u, 0u, 0u};
    const auto& hist_view = in.swa_history[request];
    auto keys = swa_keys(mode, position, span, hist_view.history);
    if (hist_view.ring.block.data == nullptr) keys.history_begin = keys.history_end = 0u;
    if (in.swa_current[request].ring.block.data == nullptr) keys.current_begin = keys.current_end = 0u;
    return keys;
}

HOST_DEVICE inline bool request_has_long_kv(const SparseMlaInputs& in, std::uint32_t request) {
    if (in.long_kv == SparseMlaLongKv::none || in.pages.requests == nullptr) return false;
    if (in.latent.base == nullptr || in.latent.num_pages == 0u) return false;
    const auto& pref = in.pages.requests[request];
    return pref.page_count > 0u && pref.page_ids != nullptr;
}

HOST_DEVICE inline std::uint32_t topk_count(const SparseMlaInputs& in, std::uint32_t row) {
    if (in.long_kv == SparseMlaLongKv::none) return 0;
    const std::int32_t raw = static_cast<std::int32_t>(in.topk_counts[row]);
    if (raw <= 0) return 0u;
    const std::uint32_t count = static_cast<std::uint32_t>(raw);
    return count < static_cast<std::uint32_t>(kSparseMlaTopK) ? count : static_cast<std::uint32_t>(kSparseMlaTopK);
}

// Physical record of a long-range key.
HOST_DEVICE inline state::cache::CacheRowView long_record(const SparseMlaInputs& in, std::uint32_t request,
                                                          std::uint32_t compressed_position) {
    const auto slot = in.long_kv == SparseMlaLongKv::c1
        ? in.pages.row_slot<model::Compression::c1>(request, compressed_position)
        : in.pages.row_slot<model::Compression::c2>(request, compressed_position);
    return in.latent.row(slot);
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
