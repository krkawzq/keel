#pragma once

// Device bridge helpers for Keel DeepSeek V4.1 Sparse MLA:
// - pack_indexer_topk: filter -1 padding and sort ascending in shared memory
// - build_mla_views: CUDA Graph-safe device builder for SWA and prefix views

#include "common/batch_context.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace keel_deepseek_v41 {

struct MlaViewHeaderLayout {
    std::size_t swa_read_offset = 0;
    std::size_t swa_write_offset = 0;
    std::size_t prefix_offset = 0;
    std::size_t total_bytes = 0;
};

constexpr std::size_t align_up_256(std::size_t n) {
    return (n + 255u) & ~std::size_t{255u};
}

constexpr MlaViewHeaderLayout mla_view_header_layout(std::uint32_t max_requests) {
    const std::size_t n = max_requests > 0 ? static_cast<std::size_t>(max_requests) : 1u;
    const std::size_t swa_read_off = 0;
    const std::size_t swa_write_off = align_up_256(n * sizeof(deepseek_v41::context::SwaReadView));
    const std::size_t prefix_off = align_up_256(swa_write_off + n * sizeof(deepseek_v41::context::SwaWriteView));
    const std::size_t total = align_up_256(prefix_off + n * sizeof(deepseek_v41::context::RequestPrefixView));
    return {swa_read_off, swa_write_off, prefix_off, total};
}

struct MlaViewBuildParams {
    std::uint32_t num_requests = 0;

    const std::uint8_t* swa_hist_rings = nullptr;
    const std::int32_t* swa_hist_slot_ids = nullptr;
    const std::int32_t* swa_hist_valid_begin = nullptr;
    const std::int32_t* swa_hist_valid_end = nullptr;
    std::uint32_t swa_hist_cap = 0;
    std::size_t swa_hist_stride_bytes = 0;

    std::uint8_t* swa_curr_rings = nullptr;
    const std::int32_t* swa_curr_slot_ids = nullptr;
    std::uint32_t swa_curr_cap = 0;
    std::size_t swa_curr_stride_bytes = 0;

    const std::uint32_t* page_table = nullptr;
    std::size_t page_table_stride_elems = 0;
    std::uint32_t page_table_num_rows = 0;
    const std::int32_t* page_table_slot_ids = nullptr;
    const std::uint32_t* page_counts = nullptr;
    const std::uint32_t* committed_tokens = nullptr;

    deepseek_v41::context::SwaReadView* swa_read_out = nullptr;
    deepseek_v41::context::SwaWriteView* swa_write_out = nullptr;
    deepseek_v41::context::RequestPrefixView* prefix_out = nullptr;
};

struct MlaBatchViewLayout {
    std::size_t swa_read_offset = 0;
    std::size_t swa_read_layer_stride = 0;
    std::size_t swa_write_offset = 0;
    std::size_t swa_write_layer_stride = 0;
    std::size_t prefix_offset = 0;
    std::size_t total_bytes = 0;
};

constexpr MlaBatchViewLayout mla_batch_view_layout(std::uint32_t max_requests, std::uint32_t num_layers,
                                                   bool shared_curr) {
    const std::size_t n = max_requests > 0 ? static_cast<std::size_t>(max_requests) : 1u;
    const std::size_t nl = num_layers > 0 ? static_cast<std::size_t>(num_layers) : 1u;
    const std::size_t nwl = shared_curr ? 1u : nl;
    const std::size_t read_stride = align_up_256(n * sizeof(deepseek_v41::context::SwaReadView));
    const std::size_t write_stride = align_up_256(n * sizeof(deepseek_v41::context::SwaWriteView));
    const std::size_t swa_read_off = 0;
    const std::size_t swa_write_off = nl * read_stride;
    const std::size_t prefix_off = swa_write_off + nwl * write_stride;
    const std::size_t total = align_up_256(prefix_off + n * sizeof(deepseek_v41::context::RequestPrefixView));
    return {swa_read_off, read_stride, swa_write_off, write_stride, prefix_off, total};
}

struct MlaBatchViewBuildParams {
    std::uint32_t num_requests = 0;
    std::uint32_t num_layers = 0;
    std::uint32_t cut_layer = 0;
    bool shared_curr = false;

    const std::uint64_t* layer_ring_ptrs = nullptr;
    const std::int32_t* swa_hist_slot_ids = nullptr;
    const std::int32_t* swa_early_valid_begin = nullptr;
    const std::int32_t* swa_early_valid_end = nullptr;
    const std::int32_t* swa_late_valid_begin = nullptr;
    const std::int32_t* swa_late_valid_end = nullptr;
    std::uint32_t swa_hist_cap = 0;
    std::size_t swa_hist_stride_bytes = 0;

    std::uint8_t* swa_shared_curr_rings = nullptr;
    const std::int32_t* swa_curr_slot_ids = nullptr;
    std::uint32_t swa_curr_cap = 0;
    std::size_t swa_curr_stride_bytes = 0;

    const std::uint32_t* page_table = nullptr;
    std::size_t page_table_stride_elems = 0;
    std::uint32_t page_table_num_rows = 0;
    const std::int32_t* page_table_slot_ids = nullptr;
    const std::uint32_t* page_counts = nullptr;
    const std::uint32_t* committed_tokens = nullptr;

    std::uint8_t* out_base = nullptr;
    MlaBatchViewLayout layout{};
};

cudaError_t launch_pack_indexer_topk(
    const std::int32_t* topk_indices, std::size_t in_row_stride,
    std::int32_t* topk_positions_out, std::size_t out_row_stride,
    std::int32_t* topk_counts_out,
    std::uint32_t num_rows, std::uint32_t in_cols, std::uint32_t out_cols,
    cudaStream_t stream);

cudaError_t launch_build_mla_views(const MlaViewBuildParams& params, cudaStream_t stream);

cudaError_t launch_build_mla_views_batch(const MlaBatchViewBuildParams& params, cudaStream_t stream);

}  // namespace keel_deepseek_v41
