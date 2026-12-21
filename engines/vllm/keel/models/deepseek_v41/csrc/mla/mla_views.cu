#include "mla_views.h"

#include "common/batch_context.h"

#include <algorithm>

namespace keel_deepseek_v41 {
namespace {

__global__ void build_mla_views_kernel(MlaViewBuildParams p) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr std::size_t kSwaDataBytes = deepseek_v41::state::cache::Mxfp8Row512::kDataBytes;

    if (idx < p.num_requests) {
        const std::int32_t hist_slot = p.swa_hist_slot_ids[idx];
        const std::uint8_t* hist_base =
            (hist_slot >= 0 && p.swa_hist_rings != nullptr)
                ? (p.swa_hist_rings + static_cast<std::size_t>(hist_slot) * p.swa_hist_stride_bytes)
                : nullptr;
        const std::uint8_t* hist_scales =
            hist_base != nullptr ? (hist_base + static_cast<std::size_t>(p.swa_hist_cap) * kSwaDataBytes) : nullptr;
        const std::int32_t vb_raw = p.swa_hist_valid_begin[idx];
        const std::int32_t ve_raw = p.swa_hist_valid_end[idx];
        const std::uint32_t vb_u = (hist_base != nullptr && vb_raw > 0) ? static_cast<std::uint32_t>(vb_raw) : 0u;
        const std::uint32_t ve_u =
            (hist_base != nullptr && ve_raw > 0 && static_cast<std::uint32_t>(ve_raw) > vb_u)
                ? static_cast<std::uint32_t>(ve_raw)
                : vb_u;
        p.swa_read_out[idx] = deepseek_v41::context::SwaReadView{
            {{hist_base, hist_scales}, {p.swa_hist_cap}},
            {vb_u, ve_u}};

        const std::int32_t curr_slot = p.swa_curr_slot_ids[idx];
        std::uint8_t* curr_base =
            (curr_slot >= 0 && p.swa_curr_rings != nullptr)
                ? (p.swa_curr_rings + static_cast<std::size_t>(curr_slot) * p.swa_curr_stride_bytes)
                : nullptr;
        std::uint8_t* curr_scales =
            curr_base != nullptr ? (curr_base + static_cast<std::size_t>(p.swa_curr_cap) * kSwaDataBytes) : nullptr;
        p.swa_write_out[idx] = deepseek_v41::context::SwaWriteView{{{curr_base, curr_scales}, {p.swa_curr_cap}}};

        if (p.page_table != nullptr) {
            const std::int32_t pt_row =
                (p.page_table_slot_ids != nullptr) ? p.page_table_slot_ids[idx] : static_cast<std::int32_t>(idx);
            const bool valid_row =
                (pt_row >= 0) &&
                (p.page_table_num_rows == 0u || static_cast<std::uint32_t>(pt_row) < p.page_table_num_rows);
            const std::uint32_t pc = (valid_row && p.page_counts != nullptr) ? p.page_counts[idx] : 0u;
            const std::uint32_t ct = (pc > 0u && p.committed_tokens != nullptr) ? p.committed_tokens[idx] : 0u;
            p.prefix_out[idx] = deepseek_v41::context::RequestPrefixView{
                valid_row ? (p.page_table + static_cast<std::size_t>(pt_row) * p.page_table_stride_elems) : nullptr,
                pc, ct};
        }
    }
}

__global__ void build_mla_views_batch_kernel(MlaBatchViewBuildParams p) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t lid = blockIdx.y;
    constexpr std::size_t kSwaDataBytes = deepseek_v41::state::cache::Mxfp8Row512::kDataBytes;

    if (idx >= p.num_requests || lid >= p.num_layers) return;

    const std::uint8_t* layer_rings = reinterpret_cast<const std::uint8_t*>(p.layer_ring_ptrs[lid]);
    const std::int32_t hist_slot = p.swa_hist_slot_ids[idx];
    const std::uint8_t* hist_base =
        (hist_slot >= 0 && layer_rings != nullptr)
            ? (layer_rings + static_cast<std::size_t>(hist_slot) * p.swa_hist_stride_bytes)
            : nullptr;
    const std::uint8_t* hist_scales =
        hist_base != nullptr ? (hist_base + static_cast<std::size_t>(p.swa_hist_cap) * kSwaDataBytes) : nullptr;

    const bool use_late = (lid >= p.cut_layer) && (p.swa_late_valid_begin != nullptr);
    const std::int32_t vb = use_late ? p.swa_late_valid_begin[idx] : p.swa_early_valid_begin[idx];
    const std::int32_t ve = use_late ? p.swa_late_valid_end[idx] : p.swa_early_valid_end[idx];
    const std::uint32_t vb_u = (hist_base != nullptr && vb > 0) ? static_cast<std::uint32_t>(vb) : 0u;
    const std::uint32_t ve_u =
        (hist_base != nullptr && ve > 0 && static_cast<std::uint32_t>(ve) > vb_u)
            ? static_cast<std::uint32_t>(ve)
            : vb_u;

    auto* read_out = reinterpret_cast<deepseek_v41::context::SwaReadView*>(
        p.out_base + p.layout.swa_read_offset + static_cast<std::size_t>(lid) * p.layout.swa_read_layer_stride);
    read_out[idx] = deepseek_v41::context::SwaReadView{
        {{hist_base, hist_scales}, {p.swa_hist_cap}},
        {vb_u, ve_u}};

    if (!p.shared_curr) {
        const std::int32_t curr_slot = p.swa_curr_slot_ids[idx];
        std::uint8_t* curr_base =
            (curr_slot >= 0 && layer_rings != nullptr)
                ? (const_cast<std::uint8_t*>(layer_rings) + static_cast<std::size_t>(curr_slot) * p.swa_curr_stride_bytes)
                : nullptr;
        std::uint8_t* curr_scales =
            curr_base != nullptr ? (curr_base + static_cast<std::size_t>(p.swa_curr_cap) * kSwaDataBytes) : nullptr;
        auto* write_out = reinterpret_cast<deepseek_v41::context::SwaWriteView*>(
            p.out_base + p.layout.swa_write_offset + static_cast<std::size_t>(lid) * p.layout.swa_write_layer_stride);
        write_out[idx] = deepseek_v41::context::SwaWriteView{{{curr_base, curr_scales}, {p.swa_curr_cap}}};
    } else if (lid == 0u) {
        const std::int32_t curr_slot = p.swa_curr_slot_ids[idx];
        std::uint8_t* curr_base =
            (curr_slot >= 0 && p.swa_shared_curr_rings != nullptr)
                ? (p.swa_shared_curr_rings + static_cast<std::size_t>(curr_slot) * p.swa_curr_stride_bytes)
                : nullptr;
        std::uint8_t* curr_scales =
            curr_base != nullptr ? (curr_base + static_cast<std::size_t>(p.swa_curr_cap) * kSwaDataBytes) : nullptr;
        auto* write_out = reinterpret_cast<deepseek_v41::context::SwaWriteView*>(p.out_base + p.layout.swa_write_offset);
        write_out[idx] = deepseek_v41::context::SwaWriteView{{{curr_base, curr_scales}, {p.swa_curr_cap}}};
    }

    if (lid == 0u && p.page_table != nullptr) {
        auto* prefix_out = reinterpret_cast<deepseek_v41::context::RequestPrefixView*>(p.out_base + p.layout.prefix_offset);
        const std::int32_t pt_row =
            (p.page_table_slot_ids != nullptr) ? p.page_table_slot_ids[idx] : static_cast<std::int32_t>(idx);
        const bool valid_row =
            (pt_row >= 0) &&
            (p.page_table_num_rows == 0u || static_cast<std::uint32_t>(pt_row) < p.page_table_num_rows);
        const std::uint32_t pc = (valid_row && p.page_counts != nullptr) ? p.page_counts[idx] : 0u;
        const std::uint32_t ct = (pc > 0u && p.committed_tokens != nullptr) ? p.committed_tokens[idx] : 0u;
        prefix_out[idx] = deepseek_v41::context::RequestPrefixView{
            valid_row ? (p.page_table + static_cast<std::size_t>(pt_row) * p.page_table_stride_elems) : nullptr,
            pc, ct};
    }
}

}  // namespace

cudaError_t launch_build_mla_views(const MlaViewBuildParams& params, cudaStream_t stream) {
    const std::uint32_t total = params.num_requests;
    if (total == 0) return cudaSuccess;
    constexpr std::uint32_t kThreads = 256u;
    const std::uint32_t blocks = (total + kThreads - 1u) / kThreads;
    build_mla_views_kernel<<<dim3(blocks), dim3(kThreads), 0, stream>>>(params);
    return cudaGetLastError();
}

cudaError_t launch_build_mla_views_batch(const MlaBatchViewBuildParams& params, cudaStream_t stream) {
    if (params.num_requests == 0 || params.num_layers == 0) return cudaSuccess;
    constexpr std::uint32_t kThreads = 256u;
    const std::uint32_t blocks_x = (params.num_requests + kThreads - 1u) / kThreads;
    build_mla_views_batch_kernel<<<dim3(blocks_x, params.num_layers), dim3(kThreads), 0, stream>>>(params);
    return cudaGetLastError();
}

}  // namespace keel_deepseek_v41
