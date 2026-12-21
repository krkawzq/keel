// PyTorch operator bindings for SM90a Lightning Indexer C1 rescore (`torch.ops.keel_deepseek_v41.*`).

#include "common/keel_deepseek_v41_contract.h"
#include "indexer/indexer_c1_rescore.h"
#include "indexer/indexer_full_scan.h"
#include "indexer/indexer_page_envelope.h"
#include "indexer/indexer_proj.h"
#include "indexer/indexer_tp_exchange.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace keel_deepseek_v41 {
namespace {

std::int64_t indexer_c1_rescore_workspace_bytes_op(std::int64_t max_rows,
                                                   std::int64_t max_cand_blocks) {
    TORCH_CHECK(max_rows >= 0, "max_rows must be non-negative, got ", max_rows);
    TORCH_CHECK(max_cand_blocks >= 0, "max_cand_blocks must be non-negative, got ", max_cand_blocks);
    if (at::cuda::is_available()) {
        int dev = -1;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0) {
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream();
            indexer::prepare_4wg_rescore_smem_attrs(stream);
        }
    }
    return static_cast<std::int64_t>(indexer::indexer_c1_rescore_workspace_bytes(
        static_cast<std::int32_t>(max_rows),
        static_cast<std::int32_t>(max_cand_blocks)));
}

void indexer_c1_rescore_impl(
    const torch::Tensor& q_quant,
    const torch::Tensor& q_scale,
    const torch::Tensor& weights,
    const torch::Tensor& index_k_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& row_requests,
    const torch::Tensor& row_causal_limits,
    const torch::Tensor& candidate_blocks,
    torch::Tensor topk_indices_out,
    std::int64_t tokens_per_page,
    std::int64_t candidate_block_size,
    const std::optional<torch::Tensor>& workspace,
    const std::optional<torch::Tensor>& topk_positions_out,
    const std::optional<torch::Tensor>& topk_counts_out,
    std::int64_t tp_handle,
    std::int64_t shard_rank,
    std::int64_t shard_count,
    const std::optional<torch::Tensor>& local_pos_entries_out,
    const std::optional<torch::Tensor>& local_pos_counts_out,
    const std::optional<torch::Tensor>& req_slot_ids = std::nullopt) {
    TORCH_CHECK(q_quant.is_cuda(), "q_quant must be a CUDA tensor");
    TORCH_CHECK(q_scale.is_cuda(), "q_scale must be a CUDA tensor");
    TORCH_CHECK(weights.is_cuda(), "weights must be a CUDA tensor");
    TORCH_CHECK(index_k_cache.is_cuda(), "index_k_cache must be a CUDA tensor");
    TORCH_CHECK(page_table.is_cuda(), "page_table must be a CUDA tensor");
    TORCH_CHECK(row_requests.is_cuda(), "row_requests must be a CUDA tensor");
    TORCH_CHECK(row_causal_limits.is_cuda(), "row_causal_limits must be a CUDA tensor");
    TORCH_CHECK(candidate_blocks.is_cuda(), "candidate_blocks must be a CUDA tensor");
    TORCH_CHECK(topk_indices_out.is_cuda(), "topk_indices_out must be a CUDA tensor");

    const auto dev = q_quant.device();
    TORCH_CHECK(q_scale.device() == dev && weights.device() == dev && index_k_cache.device() == dev &&
                    page_table.device() == dev && row_requests.device() == dev &&
                    row_causal_limits.device() == dev && candidate_blocks.device() == dev &&
                    topk_indices_out.device() == dev,
                "All tensors must reside on the same CUDA device");

    TORCH_CHECK(candidate_block_size == kCandidateBlockSize,
                "candidate_block_size must be ", kCandidateBlockSize, ", got ", candidate_block_size);
    TORCH_CHECK(tokens_per_page > 0, "tokens_per_page must be positive, got ", tokens_per_page);

    // q_quant: [T, 32, 64] uint8 (packed MXFP4 E2M1 nibbles).
    TORCH_CHECK(q_quant.scalar_type() == torch::kUInt8 || q_quant.scalar_type() == torch::kInt8,
                "q_quant must be uint8 or int8");
    TORCH_CHECK(q_quant.dim() == 3 && q_quant.size(1) == kIndexHeads && q_quant.size(2) == kIndexHeadDim / 2,
                "q_quant must have shape [T, 32, 64], got ", q_quant.sizes());
    TORCH_CHECK(q_quant.stride(2) == 1 && q_quant.stride(1) == kIndexHeadDim / 2,
                "q_quant must be contiguous in (head, packed_dim)");
    TORCH_CHECK(q_quant.stride(0) % 16 == 0, "q_quant row stride must be 16-byte aligned");

    const std::int64_t num_rows = q_quant.size(0);
    if (num_rows == 0) {
        return;
    }

    // q_scale: [T, 32] int32 (from fused_indexer_q_rope_quant) OR [T, 32, 4] uint8.
    std::int64_t q_scales_row_stride = 0;
    if (q_scale.dim() == 2) {
        TORCH_CHECK(q_scale.scalar_type() == torch::kInt32 || q_scale.scalar_type() == torch::kUInt32,
                    "2D q_scale must be int32/uint32");
        TORCH_CHECK(q_scale.size(0) >= num_rows && q_scale.size(1) == kIndexHeads,
                    "2D q_scale must have shape [>=T, 32], got ", q_scale.sizes());
        TORCH_CHECK(q_scale.stride(1) == 1, "2D q_scale must be contiguous along heads");
        q_scales_row_stride = q_scale.stride(0);
    } else if (q_scale.dim() == 3) {
        TORCH_CHECK(q_scale.scalar_type() == torch::kUInt8, "3D q_scale must be uint8");
        TORCH_CHECK(q_scale.size(0) >= num_rows && q_scale.size(1) == kIndexHeads && q_scale.size(2) == 4,
                    "3D q_scale must have shape [>=T, 32, 4], got ", q_scale.sizes());
        TORCH_CHECK(q_scale.stride(2) == 1 && q_scale.stride(1) == 4 && q_scale.stride(0) % 4 == 0,
                    "3D q_scale must be contiguous in (head, group) with 4-byte aligned row stride");
        q_scales_row_stride = q_scale.stride(0) / 4;
    } else {
        TORCH_CHECK(false, "q_scale must have shape [T, 32] (int32) or [T, 32, 4] (uint8)");
    }

    // weights: [T, 32] float32.
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32, "weights must be float32");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) >= num_rows && weights.size(1) == kIndexHeads,
                "weights must have shape [>=T, 32], got ", weights.sizes());
    TORCH_CHECK(weights.stride(1) == 1, "weights must be contiguous along heads");

    // index_k_cache: [num_pages, tokens_per_page, 68] uint8 or [num_pages, >= tokens_per_page * 68] uint8.
    constexpr std::int64_t kIndexKRowBytes = kIndexHeadDim / 2 + kIndexHeadDim / 32;  // 68
    TORCH_CHECK(index_k_cache.scalar_type() == torch::kUInt8, "index_k_cache must be uint8");
    std::int64_t num_pages = 0;
    std::int64_t k_page_stride_bytes = 0;
    if (index_k_cache.dim() == 3) {
        TORCH_CHECK(index_k_cache.size(1) == tokens_per_page && index_k_cache.size(2) == kIndexKRowBytes,
                    "3D index_k_cache must have shape [num_pages, tokens_per_page, 68], got ",
                    index_k_cache.sizes());
        TORCH_CHECK(index_k_cache.stride(2) == 1 && index_k_cache.stride(1) == kIndexKRowBytes,
                    "3D index_k_cache must be contiguous within each page");
        num_pages = index_k_cache.size(0);
        k_page_stride_bytes = index_k_cache.stride(0);
    } else if (index_k_cache.dim() == 2) {
        TORCH_CHECK(index_k_cache.size(1) >= tokens_per_page * kIndexKRowBytes,
                    "2D index_k_cache width too small for tokens_per_page * 68");
        TORCH_CHECK(index_k_cache.stride(1) == 1, "2D index_k_cache must be contiguous within each page");
        num_pages = index_k_cache.size(0);
        k_page_stride_bytes = index_k_cache.stride(0);
    } else {
        TORCH_CHECK(false, "index_k_cache must be 2D or 3D uint8 tensor");
    }
    TORCH_CHECK(k_page_stride_bytes % 16 == 0,
                "index_k_cache page stride must be 16-byte aligned, got ", k_page_stride_bytes);

    // page_table: [num_reqs, max_pages] int32.
    TORCH_CHECK(page_table.scalar_type() == torch::kInt32 && page_table.dim() == 2,
                "page_table must be 2D int32 tensor");
    TORCH_CHECK(page_table.stride(1) == 1, "page_table must be contiguous along pages");

    // row_requests & row_causal_limits: [>=T] int32 contiguous.
    TORCH_CHECK(row_requests.scalar_type() == torch::kInt32 && row_requests.dim() == 1 &&
                    row_requests.is_contiguous() && row_requests.size(0) >= num_rows,
                "row_requests must be contiguous 1D int32 with length >= T");
    TORCH_CHECK(row_causal_limits.scalar_type() == torch::kInt32 && row_causal_limits.dim() == 1 &&
                    row_causal_limits.is_contiguous() && row_causal_limits.size(0) >= num_rows,
                "row_causal_limits must be contiguous 1D int32 with length >= T");

    // candidate_blocks: [>=T, max_cand_blocks] int32.
    TORCH_CHECK(candidate_blocks.scalar_type() == torch::kInt32 && candidate_blocks.dim() == 2 &&
                    candidate_blocks.size(0) >= num_rows && candidate_blocks.stride(1) == 1,
                "candidate_blocks must be 2D int32 [>=T, max_cand_blocks] contiguous along dim 1");

    // topk_indices_out: [>=T, 512] int32.
    TORCH_CHECK(topk_indices_out.scalar_type() == torch::kInt32 && topk_indices_out.dim() == 2 &&
                    topk_indices_out.size(0) >= num_rows && topk_indices_out.size(1) >= kTopK &&
                    topk_indices_out.stride(1) == 1,
                "topk_indices_out must be 2D int32 [>=T, >=512] contiguous along dim 1");

    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    indexer::IndexerC1RescoreParams params{};
    params.q_packed = reinterpret_cast<const std::uint8_t*>(q_quant.data_ptr());
    params.q_scales = reinterpret_cast<const std::uint32_t*>(q_scale.data_ptr());
    params.weights = weights.data_ptr<float>();
    params.q_packed_row_stride = q_quant.stride(0);
    params.q_scales_row_stride = q_scales_row_stride;
    params.weights_row_stride = weights.stride(0);

    params.k_cache = index_k_cache.data_ptr<std::uint8_t>();
    params.k_page_stride_bytes = k_page_stride_bytes;
    params.num_pages = static_cast<std::int32_t>(num_pages);
    params.tokens_per_page = static_cast<std::int32_t>(tokens_per_page);

    params.page_table = page_table.data_ptr<std::int32_t>();
    params.num_reqs = static_cast<std::int32_t>(page_table.size(0));
    params.max_pages = static_cast<std::int32_t>(page_table.size(1));
    params.page_table_row_stride = page_table.stride(0);
    params.page_table_num_rows = static_cast<std::int32_t>(page_table.size(0));
    if (req_slot_ids.has_value() && req_slot_ids->numel() > 0) {
        const auto& rs = *req_slot_ids;
        TORCH_CHECK(rs.is_cuda() && rs.device() == dev && rs.scalar_type() == torch::kInt32 &&
                        rs.dim() == 1 && rs.is_contiguous(),
                    "req_slot_ids must be contiguous 1D CUDA int32 tensor");
        params.req_slot_ids = rs.data_ptr<std::int32_t>();
        params.num_reqs = static_cast<std::int32_t>(rs.size(0));
    }

    params.row_requests = row_requests.data_ptr<std::int32_t>();
    params.row_causal_limits = row_causal_limits.data_ptr<std::int32_t>();

    params.candidate_blocks = candidate_blocks.data_ptr<std::int32_t>();
    params.cand_row_stride = candidate_blocks.stride(0);
    params.max_cand_blocks = static_cast<std::int32_t>(candidate_blocks.size(1));

    params.topk_indices_out = topk_indices_out.data_ptr<std::int32_t>();
    params.topk_row_stride = topk_indices_out.stride(0);
    if (topk_positions_out.has_value() && topk_positions_out->numel() > 0) {
        const auto& tp = *topk_positions_out;
        TORCH_CHECK(tp.is_cuda() && tp.device() == dev && tp.scalar_type() == torch::kInt32 &&
                        tp.dim() == 2 && tp.size(0) >= num_rows && tp.size(1) >= kTopK &&
                        tp.stride(1) == 1,
                    "topk_positions_out must be 2D int32 [>=T, >=512] contiguous along dim 1");
        params.topk_positions_out = tp.data_ptr<std::int32_t>();
        params.topk_pos_row_stride = tp.stride(0);
    }
    if (topk_counts_out.has_value() && topk_counts_out->numel() > 0) {
        const auto& tc = *topk_counts_out;
        TORCH_CHECK(tc.is_cuda() && tc.device() == dev && tc.scalar_type() == torch::kInt32 &&
                        tc.dim() == 1 && tc.is_contiguous() && tc.size(0) >= num_rows,
                    "topk_counts_out must be contiguous 1D int32 [>=T]");
        params.topk_counts_out = tc.data_ptr<std::int32_t>();
    }
    params.num_rows = static_cast<std::int32_t>(num_rows);

    indexer::IndexerTpArenaPointers tp_ptrs{};
    const bool use_tp_exchange = (tp_handle > 0);
    if (use_tp_exchange) {
        TORCH_CHECK(indexer::indexer_tp_get_local_ptrs(tp_handle, tp_ptrs),
                    "Invalid or unready indexer_tp handle: ", tp_handle);
        TORCH_CHECK(tp_ptrs.row_capacity > 0, "Invalid indexer_tp row_capacity: ", tp_ptrs.row_capacity);
        params.tp_handle = tp_handle;
        params.shard_rank = tp_ptrs.rank;
        params.shard_count = tp_ptrs.tp_size;
        params.local_pos_entries_out = tp_ptrs.local_pos_entries;
        params.local_pos_counts_out = tp_ptrs.local_pos_counts;
    } else if (shard_count > 1) {
        TORCH_CHECK(shard_rank >= 0 && shard_rank < shard_count, "Invalid shard_rank/shard_count");
        TORCH_CHECK(local_pos_entries_out.has_value() && local_pos_counts_out.has_value(),
                    "local_pos_entries_out and local_pos_counts_out required when shard_count > 1");
        TORCH_CHECK(local_pos_entries_out->is_cuda() && local_pos_entries_out->device() == dev &&
                        local_pos_entries_out->is_contiguous(),
                    "local_pos_entries_out must be contiguous CUDA tensor");
        TORCH_CHECK(local_pos_counts_out->is_cuda() && local_pos_counts_out->device() == dev &&
                        local_pos_counts_out->is_contiguous(),
                    "local_pos_counts_out must be contiguous CUDA tensor");
        params.shard_rank = static_cast<std::int32_t>(shard_rank);
        params.shard_count = static_cast<std::int32_t>(shard_count);
        params.local_pos_entries_out = local_pos_entries_out->data_ptr();
        params.local_pos_counts_out = reinterpret_cast<std::uint32_t*>(local_pos_counts_out->data_ptr());
    }

    // Align large multi-chunk TP calls (T > row_cap, e.g. Prefill P8192/P16384) to the largest
    // 2048-row full-SM-wave multiple fitting in row_cap (8192 for TP4 -> 2 chunks instead of 8!).
    const std::int64_t raw_cap =
        use_tp_exchange ? static_cast<std::int64_t>(tp_ptrs.row_capacity) : num_rows;
    const std::int64_t chunk_cap =
        (use_tp_exchange && num_rows > raw_cap && raw_cap >= 2048)
            ? ((raw_cap / 2048) * 2048)
            : raw_cap;
    const std::int32_t max_chunk_rows = static_cast<std::int32_t>(std::min<std::int64_t>(num_rows, chunk_cap));
    const std::size_t needed_ws =
        indexer::indexer_c1_rescore_workspace_bytes(max_chunk_rows, params.max_cand_blocks);

    void* ws_ptr = nullptr;
    std::size_t ws_bytes = 0;
    torch::Tensor temp_ws;
    if (workspace.has_value() && workspace->numel() > 0) {
        TORCH_CHECK(workspace->is_cuda() && workspace->device() == dev && workspace->is_contiguous(),
                    "workspace must be a contiguous CUDA tensor on the same device");
        TORCH_CHECK((reinterpret_cast<std::uintptr_t>(workspace->data_ptr()) & 15u) == 0u,
                    "workspace data_ptr must be 16-byte aligned");
        const std::size_t avail = static_cast<std::size_t>(workspace->numel()) *
                                  static_cast<std::size_t>(workspace->element_size());
        TORCH_CHECK(avail >= needed_ws,
                    "workspace too small: need ", needed_ws, " bytes, got ", avail);
        ws_ptr = workspace->data_ptr();
        ws_bytes = avail;
    } else {
        std::size_t alloc_ws = needed_ws;
        if (max_chunk_rows >= 512) {
            const char* g_env = std::getenv("KEEL_DEEPSEEK_V41_C1_RESCORE_G");
            const bool want_gwide =
                g_env != nullptr && (std::strcmp(g_env, "16") == 0 || std::strcmp(g_env, "32") == 0);
            if (want_gwide) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                    cap_st == cudaStreamCaptureStatusNone) {
                    alloc_ws = std::max<std::size_t>(alloc_ws, 44ull * 1024ull * 1024ull);
                }
            }
        }
        if (alloc_ws > 0) {
            temp_ws = at::empty({static_cast<std::int64_t>(alloc_ws)},
                                q_quant.options().dtype(torch::kUInt8));
            ws_ptr = temp_ws.data_ptr();
            ws_bytes = alloc_ws;
        }
    }

    for (std::int64_t row_off = 0; row_off < num_rows; row_off += chunk_cap) {
        indexer::IndexerC1RescoreParams cp = params;
        const std::int64_t cur_rows = std::min<std::int64_t>(chunk_cap, num_rows - row_off);
        cp.num_rows = static_cast<std::int32_t>(cur_rows);
        if (row_off > 0) {
            cp.q_packed = params.q_packed + row_off * params.q_packed_row_stride;
            cp.q_scales = params.q_scales + row_off * params.q_scales_row_stride;
            cp.weights = params.weights + row_off * params.weights_row_stride;
            cp.row_requests = params.row_requests + row_off;
            cp.row_causal_limits = params.row_causal_limits + row_off;
            cp.candidate_blocks = params.candidate_blocks + row_off * params.cand_row_stride;
            cp.topk_indices_out = params.topk_indices_out + row_off * params.topk_row_stride;
            if (params.topk_positions_out != nullptr) {
                cp.topk_positions_out = params.topk_positions_out + row_off * params.topk_pos_row_stride;
            }
            if (params.topk_counts_out != nullptr) {
                cp.topk_counts_out = params.topk_counts_out + row_off;
            }
        }
        const cudaError_t status = indexer::launch_indexer_c1_rescore(cp, ws_ptr, ws_bytes, stream);
        TORCH_CHECK(status == cudaSuccess,
                    "indexer_c1_rescore kernel launch failed: ", cudaGetErrorString(status));
    }
}

void indexer_c1_rescore_op(
    const torch::Tensor& q_quant,
    const torch::Tensor& q_scale,
    const torch::Tensor& weights,
    const torch::Tensor& index_k_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& row_requests,
    const torch::Tensor& row_causal_limits,
    const torch::Tensor& candidate_blocks,
    torch::Tensor topk_indices_out,
    std::int64_t tokens_per_page,
    std::int64_t candidate_block_size,
    const std::optional<torch::Tensor>& workspace,
    const std::optional<torch::Tensor>& topk_positions_out,
    const std::optional<torch::Tensor>& topk_counts_out,
    const std::optional<torch::Tensor>& req_slot_ids) {
    indexer_c1_rescore_impl(
        q_quant, q_scale, weights, index_k_cache, page_table, row_requests, row_causal_limits,
        candidate_blocks, topk_indices_out, tokens_per_page, candidate_block_size,
        workspace, topk_positions_out, topk_counts_out, 0, 0, 1, std::nullopt, std::nullopt,
        req_slot_ids);
}

void indexer_c1_rescore_tp_sharded_op(
    std::int64_t tp_handle,
    const torch::Tensor& q_quant,
    const torch::Tensor& q_scale,
    const torch::Tensor& weights,
    const torch::Tensor& index_k_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& row_requests,
    const torch::Tensor& row_causal_limits,
    const torch::Tensor& candidate_blocks,
    torch::Tensor topk_indices_out,
    std::int64_t tokens_per_page,
    std::int64_t candidate_block_size,
    const std::optional<torch::Tensor>& workspace,
    const std::optional<torch::Tensor>& topk_positions_out,
    const std::optional<torch::Tensor>& topk_counts_out,
    const std::optional<torch::Tensor>& req_slot_ids) {
    indexer_c1_rescore_impl(
        q_quant, q_scale, weights, index_k_cache, page_table, row_requests, row_causal_limits,
        candidate_blocks, topk_indices_out, tokens_per_page, candidate_block_size,
        workspace, topk_positions_out, topk_counts_out, tp_handle, 0, 1, std::nullopt, std::nullopt,
        req_slot_ids);
}

void indexer_c1_rescore_local_shard_op(
    std::int64_t shard_rank,
    std::int64_t shard_count,
    const torch::Tensor& q_quant,
    const torch::Tensor& q_scale,
    const torch::Tensor& weights,
    const torch::Tensor& index_k_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& row_requests,
    const torch::Tensor& row_causal_limits,
    const torch::Tensor& candidate_blocks,
    torch::Tensor local_pos_entries_out,
    torch::Tensor local_pos_counts_out,
    std::int64_t tokens_per_page,
    std::int64_t candidate_block_size,
    const std::optional<torch::Tensor>& workspace) {
    auto dummy_out = at::empty({q_quant.size(0), kTopK}, q_quant.options().dtype(torch::kInt32));
    indexer_c1_rescore_impl(
        q_quant, q_scale, weights, index_k_cache, page_table, row_requests, row_causal_limits,
        candidate_blocks, dummy_out, tokens_per_page, candidate_block_size,
        workspace, std::nullopt, std::nullopt, 0, shard_rank, shard_count,
        local_pos_entries_out, local_pos_counts_out);
}

std::int64_t indexer_full_scan_workspace_bytes_op(std::int64_t max_rows,
                                                  std::int64_t max_visible_hint,
                                                  std::int64_t max_cand_blocks) {
    TORCH_CHECK(max_rows >= 0, "max_rows must be non-negative, got ", max_rows);
    TORCH_CHECK(max_cand_blocks >= 0 && max_cand_blocks <= indexer::kMaxCandidateBlocks,
                "max_cand_blocks out of range: ", max_cand_blocks);
    // Warm dynamic SMEM attributes on the actual current CUDA stream when not capturing
    // (purely skips during CUDA Graph capture or if no CUDA device is active).
    if (at::cuda::is_available()) {
        int dev = -1;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0) {
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream();
            indexer::prepare_indexer_full_scan_smem_attrs(stream);
            (void)indexer::prepare_indexer_proj_smem_attrs(stream);
        }
    }
    return static_cast<std::int64_t>(indexer::indexer_full_scan_workspace_bytes(
        static_cast<std::int32_t>(max_rows),
        static_cast<std::int32_t>(max_visible_hint),
        static_cast<std::int32_t>(max_cand_blocks)));
}

void indexer_full_scan_impl(
    const torch::Tensor& q_quant,
    const torch::Tensor& q_scale,
    const torch::Tensor& weights,
    const torch::Tensor& index_k_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& row_requests,
    const torch::Tensor& row_causal_limits,
    torch::Tensor topk_indices_out,
    const std::optional<torch::Tensor>& candidate_blocks_out,
    std::int64_t rows_per_page,
    std::int64_t candidate_block_size,
    std::int64_t max_visible_hint,
    const std::optional<torch::Tensor>& workspace,
    const std::optional<torch::Tensor>& topk_positions_out,
    const std::optional<torch::Tensor>& topk_counts_out,
    std::int64_t tp_handle,
    std::int64_t shard_rank,
    std::int64_t shard_count,
    const std::optional<torch::Tensor>& local_pos_entries_out,
    const std::optional<torch::Tensor>& local_pos_counts_out,
    const std::optional<torch::Tensor>& local_blk_entries_out,
    const std::optional<torch::Tensor>& local_blk_counts_out,
    bool allow_prefill_g32 = true,
    std::int64_t max_rows_per_req = 0,
    const std::optional<torch::Tensor>& req_slot_ids = std::nullopt,
    const std::optional<torch::Tensor>& env_data = std::nullopt,
    const std::optional<torch::Tensor>& env_scales = std::nullopt,
    const std::optional<torch::Tensor>& env_valid = std::nullopt,
    std::int64_t env_mode = 0,
    std::int64_t env_min_visible = 131072,
    double env_keep_ratio = 0.2,
    double env_alpha = 0.25,
    std::int64_t env_min_keep_pages = 256,
    std::int64_t env_local_keep_pages = 8) {
    TORCH_CHECK(q_quant.is_cuda() && q_scale.is_cuda() && weights.is_cuda() &&
                    index_k_cache.is_cuda() && page_table.is_cuda() && row_requests.is_cuda() &&
                    row_causal_limits.is_cuda() && topk_indices_out.is_cuda(),
                "All required tensors must be CUDA tensors");

    const auto dev = q_quant.device();
    TORCH_CHECK(q_scale.device() == dev && weights.device() == dev && index_k_cache.device() == dev &&
                    page_table.device() == dev && row_requests.device() == dev &&
                    row_causal_limits.device() == dev && topk_indices_out.device() == dev,
                "All tensors must reside on the same CUDA device");

    TORCH_CHECK(rows_per_page > 0, "rows_per_page must be positive, got ", rows_per_page);
    TORCH_CHECK(candidate_block_size == kCandidateBlockSize,
                "candidate_block_size must be ", kCandidateBlockSize, ", got ", candidate_block_size);

    TORCH_CHECK(q_quant.scalar_type() == torch::kUInt8 || q_quant.scalar_type() == torch::kInt8,
                "q_quant must be uint8 or int8");
    TORCH_CHECK(q_quant.dim() == 3 && q_quant.size(1) == kIndexHeads && q_quant.size(2) == kIndexHeadDim / 2,
                "q_quant must have shape [T, 32, 64], got ", q_quant.sizes());
    TORCH_CHECK(q_quant.stride(2) == 1 && q_quant.stride(1) == kIndexHeadDim / 2,
                "q_quant must be contiguous in (head, packed_dim)");
    TORCH_CHECK(q_quant.stride(0) % 16 == 0, "q_quant row stride must be 16-byte aligned");

    const std::int64_t num_rows = q_quant.size(0);
    if (num_rows == 0) {
        return;
    }

    std::int64_t q_scales_row_stride = 0;
    if (q_scale.dim() == 2) {
        TORCH_CHECK(q_scale.scalar_type() == torch::kInt32 || q_scale.scalar_type() == torch::kUInt32,
                    "2D q_scale must be int32/uint32");
        TORCH_CHECK(q_scale.size(0) >= num_rows && q_scale.size(1) == kIndexHeads,
                    "2D q_scale must have shape [>=T, 32], got ", q_scale.sizes());
        TORCH_CHECK(q_scale.stride(1) == 1, "2D q_scale must be contiguous along heads");
        q_scales_row_stride = q_scale.stride(0);
    } else if (q_scale.dim() == 3) {
        TORCH_CHECK(q_scale.scalar_type() == torch::kUInt8, "3D q_scale must be uint8");
        TORCH_CHECK(q_scale.size(0) >= num_rows && q_scale.size(1) == kIndexHeads && q_scale.size(2) == 4,
                    "3D q_scale must have shape [>=T, 32, 4], got ", q_scale.sizes());
        TORCH_CHECK(q_scale.stride(2) == 1 && q_scale.stride(1) == 4 && q_scale.stride(0) % 4 == 0,
                    "3D q_scale must be contiguous in (head, group) with 4-byte aligned row stride");
        q_scales_row_stride = q_scale.stride(0) / 4;
    } else {
        TORCH_CHECK(false, "q_scale must have shape [T, 32] (int32) or [T, 32, 4] (uint8)");
    }

    TORCH_CHECK(weights.scalar_type() == torch::kFloat32, "weights must be float32");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) >= num_rows && weights.size(1) == kIndexHeads,
                "weights must have shape [>=T, 32], got ", weights.sizes());
    TORCH_CHECK(weights.stride(1) == 1, "weights must be contiguous along heads");

    constexpr std::int64_t kIndexKRowBytes = kIndexHeadDim / 2 + kIndexHeadDim / 32;  // 68
    TORCH_CHECK(index_k_cache.scalar_type() == torch::kUInt8, "index_k_cache must be uint8");
    std::int64_t num_pages = 0;
    std::int64_t k_page_stride_bytes = 0;
    if (index_k_cache.dim() == 3) {
        TORCH_CHECK(index_k_cache.size(1) == rows_per_page && index_k_cache.size(2) == kIndexKRowBytes,
                    "3D index_k_cache must have shape [num_pages, rows_per_page, 68], got ",
                    index_k_cache.sizes());
        TORCH_CHECK(index_k_cache.stride(2) == 1 && index_k_cache.stride(1) == kIndexKRowBytes,
                    "3D index_k_cache must be contiguous within each page");
        num_pages = index_k_cache.size(0);
        k_page_stride_bytes = index_k_cache.stride(0);
    } else if (index_k_cache.dim() == 2) {
        TORCH_CHECK(index_k_cache.size(1) >= rows_per_page * kIndexKRowBytes,
                    "2D index_k_cache width too small for rows_per_page * 68");
        TORCH_CHECK(index_k_cache.stride(1) == 1, "2D index_k_cache must be contiguous within each page");
        num_pages = index_k_cache.size(0);
        k_page_stride_bytes = index_k_cache.stride(0);
    } else {
        TORCH_CHECK(false, "index_k_cache must be 2D or 3D uint8 tensor");
    }
    TORCH_CHECK(k_page_stride_bytes % 16 == 0,
                "index_k_cache page stride must be 16-byte aligned, got ", k_page_stride_bytes);

    TORCH_CHECK(page_table.scalar_type() == torch::kInt32 && page_table.dim() == 2,
                "page_table must be 2D int32 tensor");
    TORCH_CHECK(page_table.stride(1) == 1, "page_table must be contiguous along pages");

    TORCH_CHECK(row_requests.scalar_type() == torch::kInt32 && row_requests.dim() == 1 &&
                    row_requests.is_contiguous() && row_requests.size(0) >= num_rows,
                "row_requests must be contiguous 1D int32 with length >= T");
    TORCH_CHECK(row_causal_limits.scalar_type() == torch::kInt32 && row_causal_limits.dim() == 1 &&
                    row_causal_limits.is_contiguous() && row_causal_limits.size(0) >= num_rows,
                "row_causal_limits must be contiguous 1D int32 with length >= T");

    TORCH_CHECK(topk_indices_out.scalar_type() == torch::kInt32 && topk_indices_out.dim() == 2 &&
                    topk_indices_out.size(0) >= num_rows && topk_indices_out.size(1) >= kTopK &&
                    topk_indices_out.stride(1) == 1,
                "topk_indices_out must be 2D int32 [>=T, >=512] contiguous along dim 1");

    std::int32_t* cand_ptr = nullptr;
    std::int64_t cand_row_stride = 0;
    std::int32_t max_cand_blocks = 0;
    if (candidate_blocks_out.has_value() && candidate_blocks_out->numel() > 0) {
        const auto& cb = *candidate_blocks_out;
        TORCH_CHECK(cb.is_cuda() && cb.device() == dev, "candidate_blocks_out must be on the same CUDA device");
        TORCH_CHECK(cb.scalar_type() == torch::kInt32 && cb.dim() == 2 &&
                        cb.size(0) >= num_rows && cb.size(1) > 0 && cb.size(1) <= indexer::kMaxCandidateBlocks &&
                        cb.stride(1) == 1,
                    "candidate_blocks_out must be 2D int32 [>=T, 1..2048] contiguous along dim 1");
        cand_ptr = cb.data_ptr<std::int32_t>();
        cand_row_stride = cb.stride(0);
        max_cand_blocks = static_cast<std::int32_t>(cb.size(1));
    }

    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const std::int64_t eff_hint =
        (max_visible_hint > 0) ? max_visible_hint : (page_table.size(1) * rows_per_page);

    indexer::IndexerFullScanParams params{};
    params.q_packed = reinterpret_cast<const std::uint8_t*>(q_quant.data_ptr());
    params.q_scales = reinterpret_cast<const std::uint32_t*>(q_scale.data_ptr());
    params.weights = weights.data_ptr<float>();
    params.q_packed_row_stride = q_quant.stride(0);
    params.q_scales_row_stride = q_scales_row_stride;
    params.weights_row_stride = weights.stride(0);

    params.k_cache = index_k_cache.data_ptr<std::uint8_t>();
    params.k_page_stride_bytes = k_page_stride_bytes;
    params.num_pages = static_cast<std::int32_t>(num_pages);
    params.rows_per_page = static_cast<std::int32_t>(rows_per_page);

    params.page_table = page_table.data_ptr<std::int32_t>();
    params.num_reqs = static_cast<std::int32_t>(page_table.size(0));
    params.max_pages = static_cast<std::int32_t>(page_table.size(1));
    params.page_table_row_stride = page_table.stride(0);
    params.page_table_num_rows = static_cast<std::int32_t>(page_table.size(0));
    if (req_slot_ids.has_value() && req_slot_ids->numel() > 0) {
        const auto& rs = *req_slot_ids;
        TORCH_CHECK(rs.is_cuda() && rs.device() == dev && rs.scalar_type() == torch::kInt32 &&
                        rs.dim() == 1 && rs.is_contiguous(),
                    "req_slot_ids must be contiguous 1D CUDA int32 tensor");
        params.req_slot_ids = rs.data_ptr<std::int32_t>();
        params.num_reqs = static_cast<std::int32_t>(rs.size(0));
    }
    if (env_mode != 0 && env_data.has_value() && env_scales.has_value() && env_valid.has_value() &&
        env_valid->numel() > 0) {
        const auto& ed = *env_data;
        const auto& es = *env_scales;
        const auto& ev = *env_valid;
        TORCH_CHECK(ed.is_cuda() && es.is_cuda() && ev.is_cuda() &&
                        ed.device() == dev && es.device() == dev && ev.device() == dev,
                    "Page envelope tensors must reside on the same CUDA device");
        TORCH_CHECK(ed.scalar_type() == torch::kUInt8 && ed.dim() == 2 && ed.size(1) == 256 && ed.is_contiguous(),
                    "env_data must be contiguous [num_pages, 256] uint8");
        TORCH_CHECK(es.scalar_type() == torch::kFloat32 && es.dim() == 2 && es.size(1) == 2 && es.is_contiguous(),
                    "env_scales must be contiguous [num_pages, 2] float32");
        TORCH_CHECK(ev.scalar_type() == torch::kUInt8 && ev.dim() == 1 && ev.is_contiguous(),
                    "env_valid must be contiguous [num_pages] uint8");
        const std::int64_t env_pages = std::min({ed.size(0), es.size(0), ev.size(0)});
        params.envelope.env_data = ed.data_ptr<std::uint8_t>();
        params.envelope.env_scales = es.data_ptr<float>();
        params.envelope.env_valid = ev.data_ptr<std::uint8_t>();
        params.envelope.env_num_pages = static_cast<std::int32_t>(env_pages);
        params.envelope.mode = static_cast<std::int32_t>(env_mode);
        params.envelope.min_visible = static_cast<std::int32_t>(std::max<std::int64_t>(1, env_min_visible));
        params.envelope.keep_ratio = static_cast<float>(std::clamp(env_keep_ratio, 0.01, 1.0));
        params.envelope.alpha = static_cast<float>(std::max(0.0, env_alpha));
        params.envelope.min_keep_pages = static_cast<std::int32_t>(std::max<std::int64_t>(1, env_min_keep_pages));
        params.envelope.local_keep_pages = static_cast<std::int32_t>(std::max<std::int64_t>(1, env_local_keep_pages));
    }

    params.row_requests = row_requests.data_ptr<std::int32_t>();
    params.row_causal_limits = row_causal_limits.data_ptr<std::int32_t>();

    params.topk_indices_out = topk_indices_out.data_ptr<std::int32_t>();
    params.topk_row_stride = topk_indices_out.stride(0);
    if (topk_positions_out.has_value() && topk_positions_out->numel() > 0) {
        const auto& tp = *topk_positions_out;
        TORCH_CHECK(tp.is_cuda() && tp.device() == dev && tp.scalar_type() == torch::kInt32 &&
                        tp.dim() == 2 && tp.size(0) >= num_rows && tp.size(1) >= kTopK &&
                        tp.stride(1) == 1,
                    "topk_positions_out must be 2D int32 [>=T, >=512] contiguous along dim 1");
        params.topk_positions_out = tp.data_ptr<std::int32_t>();
        params.topk_pos_row_stride = tp.stride(0);
    }
    if (topk_counts_out.has_value() && topk_counts_out->numel() > 0) {
        const auto& tc = *topk_counts_out;
        TORCH_CHECK(tc.is_cuda() && tc.device() == dev && tc.scalar_type() == torch::kInt32 &&
                        tc.dim() == 1 && tc.is_contiguous() && tc.size(0) >= num_rows,
                    "topk_counts_out must be contiguous 1D int32 [>=T]");
        params.topk_counts_out = tc.data_ptr<std::int32_t>();
    }

    params.candidate_blocks_out = cand_ptr;
    params.cand_row_stride = cand_row_stride;
    params.max_cand_blocks = max_cand_blocks;

    params.num_rows = static_cast<std::int32_t>(num_rows);
    params.max_visible_hint = static_cast<std::int32_t>(
        std::min<std::int64_t>(eff_hint, static_cast<std::int64_t>(INT32_MAX)));
    params.allow_prefill_g32 = allow_prefill_g32;
    TORCH_CHECK(max_rows_per_req >= 0 && max_rows_per_req <= INT32_MAX,
                "max_rows_per_req must fit a nonnegative int32");
    params.max_rows_per_req = static_cast<std::int32_t>(max_rows_per_req);

    indexer::IndexerTpArenaPointers tp_ptrs{};
    const bool use_tp_exchange = (tp_handle > 0);
    if (use_tp_exchange) {
        TORCH_CHECK(indexer::indexer_tp_get_local_ptrs(tp_handle, tp_ptrs),
                    "Invalid or unready indexer_tp handle: ", tp_handle);
        TORCH_CHECK(tp_ptrs.row_capacity > 0, "Invalid indexer_tp row_capacity: ", tp_ptrs.row_capacity);
        params.tp_handle = tp_handle;
        params.shard_rank = tp_ptrs.rank;
        params.shard_count = tp_ptrs.tp_size;
        params.local_pos_entries_out = tp_ptrs.local_pos_entries;
        params.local_pos_counts_out = tp_ptrs.local_pos_counts;
        if (max_cand_blocks > 0) {
            params.local_blk_entries_out = tp_ptrs.local_blk_entries;
            params.local_blk_counts_out = tp_ptrs.local_blk_counts;
        }
    } else if (shard_count > 1) {
        TORCH_CHECK(shard_rank >= 0 && shard_rank < shard_count, "Invalid shard_rank/shard_count");
        TORCH_CHECK(local_pos_entries_out.has_value() && local_pos_counts_out.has_value(),
                    "local_pos_entries_out and local_pos_counts_out required when shard_count > 1");
        params.shard_rank = static_cast<std::int32_t>(shard_rank);
        params.shard_count = static_cast<std::int32_t>(shard_count);
        params.local_pos_entries_out = local_pos_entries_out->data_ptr();
        params.local_pos_counts_out = reinterpret_cast<std::uint32_t*>(local_pos_counts_out->data_ptr());
        if (max_cand_blocks > 0) {
            TORCH_CHECK(local_blk_entries_out.has_value() && local_blk_counts_out.has_value(),
                        "local_blk_entries_out and local_blk_counts_out required for source shard");
            params.local_blk_entries_out = local_blk_entries_out->data_ptr();
            params.local_blk_counts_out = reinterpret_cast<std::uint32_t*>(local_blk_counts_out->data_ptr());
        }
    }

    // Align large multi-chunk calls (Prefill P4096/P8192/P16384) to the largest 2048-row
    // full-SM-wave multiple fitting in row_cap (e.g. 8192 -> 2 chunks for T=16384 instead of 8!):
    // - TP sharded: (raw_cap / 2048) * 2048 keeps every chunk a clean multiple of 2048 while
    //   eliminating 4x TP merge barriers & tail waves when row_cap >= 8192.
    // - Unsharded (shard_count == 1, num_rows > 8192): keeps workspace <= 8192-row envelope.
    const std::int64_t raw_cap =
        use_tp_exchange ? static_cast<std::int64_t>(tp_ptrs.row_capacity) : num_rows;
    std::int64_t chunk_cap =
        (use_tp_exchange && num_rows > raw_cap && raw_cap >= 2048)
            ? ((raw_cap / 2048) * 2048)
            : ((!use_tp_exchange && shard_count == 1 && num_rows > 16384) ? 16384 : raw_cap);
    std::int32_t max_chunk_rows = static_cast<std::int32_t>(std::min<std::int64_t>(num_rows, chunk_cap));
    std::size_t needed_ws = indexer::indexer_full_scan_workspace_bytes(
        max_chunk_rows, params.max_visible_hint, max_cand_blocks);

    void* ws_ptr = nullptr;
    std::size_t ws_bytes = 0;
    torch::Tensor temp_ws;
    if (needed_ws > 0) {
        if (workspace.has_value() && workspace->numel() > 0) {
            TORCH_CHECK(workspace->is_cuda() && workspace->device() == dev && workspace->is_contiguous(),
                        "workspace must be a contiguous CUDA tensor on the same device");
            TORCH_CHECK((reinterpret_cast<std::uintptr_t>(workspace->data_ptr()) & 15u) == 0u,
                        "workspace data_ptr must be 16-byte aligned");
            const std::size_t avail = static_cast<std::size_t>(workspace->numel()) *
                                      static_cast<std::size_t>(workspace->element_size());
            // Only shrink chunk_cap for single-GPU unsharded calls: TP exchange must keep identical
            // chunk counts across ranks (preventing barrier divergence), and local_shard outputs are
            // unchunked single-call buffers.
            if (!use_tp_exchange && shard_count == 1) {
                while (avail < needed_ws && chunk_cap > 2048) {
                    chunk_cap = std::max<std::int64_t>(2048, chunk_cap / 2);
                    max_chunk_rows = static_cast<std::int32_t>(std::min<std::int64_t>(num_rows, chunk_cap));
                    needed_ws = indexer::indexer_full_scan_workspace_bytes(
                        max_chunk_rows, params.max_visible_hint, max_cand_blocks);
                }
            }
            TORCH_CHECK(avail >= needed_ws,
                        "workspace too small: need ", needed_ws, " bytes, got ", avail);
            ws_ptr = workspace->data_ptr();
            ws_bytes = avail;
        } else {
            std::size_t alloc_ws = needed_ws;
            if (params.envelope.mode != indexer::kEnvelopeModeOff) {
                alloc_ws = std::max<std::size_t>(alloc_ws, 44ull * 1024ull * 1024ull);
            }
            temp_ws = at::empty({static_cast<std::int64_t>(alloc_ws)},
                                q_quant.options().dtype(torch::kUInt8));
            ws_ptr = temp_ws.data_ptr();
            ws_bytes = alloc_ws;
        }
    } else if (params.envelope.mode != indexer::kEnvelopeModeOff) {
        if (workspace.has_value() && workspace->numel() > 0) {
            ws_ptr = workspace->data_ptr();
            ws_bytes = static_cast<std::size_t>(workspace->numel()) *
                       static_cast<std::size_t>(workspace->element_size());
        } else {
            const std::size_t alloc_ws = 44ull * 1024ull * 1024ull;
            temp_ws = at::empty({static_cast<std::int64_t>(alloc_ws)},
                                q_quant.options().dtype(torch::kUInt8));
            ws_ptr = temp_ws.data_ptr();
            ws_bytes = alloc_ws;
        }
    }

    for (std::int64_t row_off = 0; row_off < num_rows; ) {
        indexer::IndexerFullScanParams cp = params;
        const std::int64_t remaining = num_rows - row_off;
        std::int64_t cur_rows = std::min<std::int64_t>(chunk_cap, remaining);
        // In multi-chunk calls, balance the final two chunks when the tail would fall into
        // [1..32] so every chunk stays in the >= 33 bulk/MR5 path (never mixing bulk grid_gen
        // and per-row R1 pos_gen on TP arena slots, and keeping TP4 bit-exact with TP1).
        if (chunk_cap >= 66 && remaining > chunk_cap && remaining < chunk_cap + 33) {
            cur_rows = remaining / 2;
        }
        cp.num_rows = static_cast<std::int32_t>(cur_rows);
        if (row_off > 0) {
            cp.q_packed = params.q_packed + row_off * params.q_packed_row_stride;
            cp.q_scales = params.q_scales + row_off * params.q_scales_row_stride;
            cp.weights = params.weights + row_off * params.weights_row_stride;
            cp.row_requests = params.row_requests + row_off;
            cp.row_causal_limits = params.row_causal_limits + row_off;
            cp.topk_indices_out = params.topk_indices_out + row_off * params.topk_row_stride;
            if (params.candidate_blocks_out != nullptr) {
                cp.candidate_blocks_out = params.candidate_blocks_out + row_off * params.cand_row_stride;
            }
            if (params.topk_positions_out != nullptr) {
                cp.topk_positions_out = params.topk_positions_out + row_off * params.topk_pos_row_stride;
            }
            if (params.topk_counts_out != nullptr) {
                cp.topk_counts_out = params.topk_counts_out + row_off;
            }
        }
        const cudaError_t status = indexer::launch_indexer_full_scan(cp, ws_ptr, ws_bytes, stream);
        TORCH_CHECK(status == cudaSuccess,
                    "indexer_full_scan kernel launch failed: ", cudaGetErrorString(status));
        row_off += cur_rows;
    }
}

void indexer_full_scan_op(
    const torch::Tensor& q_quant,
    const torch::Tensor& q_scale,
    const torch::Tensor& weights,
    const torch::Tensor& index_k_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& row_requests,
    const torch::Tensor& row_causal_limits,
    torch::Tensor topk_indices_out,
    const std::optional<torch::Tensor>& candidate_blocks_out,
    std::int64_t rows_per_page,
    std::int64_t candidate_block_size,
    std::int64_t max_visible_hint,
    const std::optional<torch::Tensor>& workspace,
    const std::optional<torch::Tensor>& topk_positions_out,
    const std::optional<torch::Tensor>& topk_counts_out,
    bool allow_prefill_g32,
    std::int64_t max_rows_per_req,
    const std::optional<torch::Tensor>& req_slot_ids,
    const std::optional<torch::Tensor>& env_data,
    const std::optional<torch::Tensor>& env_scales,
    const std::optional<torch::Tensor>& env_valid,
    std::int64_t env_mode,
    std::int64_t env_min_visible,
    double env_keep_ratio,
    double env_alpha,
    std::int64_t env_min_keep_pages,
    std::int64_t env_local_keep_pages) {
    indexer_full_scan_impl(
        q_quant, q_scale, weights, index_k_cache, page_table, row_requests, row_causal_limits,
        topk_indices_out, candidate_blocks_out, rows_per_page, candidate_block_size, max_visible_hint,
        workspace, topk_positions_out, topk_counts_out, 0, 0, 1,
        std::nullopt, std::nullopt, std::nullopt, std::nullopt, allow_prefill_g32, max_rows_per_req,
        req_slot_ids, env_data, env_scales, env_valid, env_mode, env_min_visible, env_keep_ratio,
        env_alpha, env_min_keep_pages, env_local_keep_pages);
}

void indexer_full_scan_tp_sharded_op(
    std::int64_t tp_handle,
    const torch::Tensor& q_quant,
    const torch::Tensor& q_scale,
    const torch::Tensor& weights,
    const torch::Tensor& index_k_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& row_requests,
    const torch::Tensor& row_causal_limits,
    torch::Tensor topk_indices_out,
    const std::optional<torch::Tensor>& candidate_blocks_out,
    std::int64_t rows_per_page,
    std::int64_t candidate_block_size,
    std::int64_t max_visible_hint,
    const std::optional<torch::Tensor>& workspace,
    const std::optional<torch::Tensor>& topk_positions_out,
    const std::optional<torch::Tensor>& topk_counts_out,
    bool allow_prefill_g32,
    std::int64_t max_rows_per_req,
    const std::optional<torch::Tensor>& req_slot_ids,
    const std::optional<torch::Tensor>& env_data,
    const std::optional<torch::Tensor>& env_scales,
    const std::optional<torch::Tensor>& env_valid,
    std::int64_t env_mode,
    std::int64_t env_min_visible,
    double env_keep_ratio,
    double env_alpha,
    std::int64_t env_min_keep_pages,
    std::int64_t env_local_keep_pages) {
    indexer_full_scan_impl(
        q_quant, q_scale, weights, index_k_cache, page_table, row_requests, row_causal_limits,
        topk_indices_out, candidate_blocks_out, rows_per_page, candidate_block_size, max_visible_hint,
        workspace, topk_positions_out, topk_counts_out, tp_handle, 0, 1,
        std::nullopt, std::nullopt, std::nullopt, std::nullopt, allow_prefill_g32, max_rows_per_req,
        req_slot_ids, env_data, env_scales, env_valid, env_mode, env_min_visible, env_keep_ratio,
        env_alpha, env_min_keep_pages, env_local_keep_pages);
}

void indexer_full_scan_local_shard_op(
    std::int64_t shard_rank,
    std::int64_t shard_count,
    const torch::Tensor& q_quant,
    const torch::Tensor& q_scale,
    const torch::Tensor& weights,
    const torch::Tensor& index_k_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& row_requests,
    const torch::Tensor& row_causal_limits,
    torch::Tensor local_pos_entries_out,
    torch::Tensor local_pos_counts_out,
    const std::optional<torch::Tensor>& local_blk_entries_out,
    const std::optional<torch::Tensor>& local_blk_counts_out,
    std::int64_t max_cand_blocks,
    std::int64_t rows_per_page,
    std::int64_t candidate_block_size,
    std::int64_t max_visible_hint,
    const std::optional<torch::Tensor>& workspace) {
    auto dummy_out = at::empty({q_quant.size(0), kTopK}, q_quant.options().dtype(torch::kInt32));
    std::optional<torch::Tensor> dummy_cand = std::nullopt;
    if (max_cand_blocks > 0) {
        dummy_cand = at::empty({q_quant.size(0), max_cand_blocks}, q_quant.options().dtype(torch::kInt32));
    }
    indexer_full_scan_impl(
        q_quant, q_scale, weights, index_k_cache, page_table, row_requests, row_causal_limits,
        dummy_out, dummy_cand, rows_per_page, candidate_block_size, max_visible_hint,
        workspace, std::nullopt, std::nullopt, 0, shard_rank, shard_count,
        local_pos_entries_out, local_pos_counts_out, local_blk_entries_out, local_blk_counts_out);
}

std::int64_t indexer_tp_create_op(std::int64_t rank, std::int64_t tp_size, std::int64_t row_capacity) {
    std::string err;
    const std::int64_t h = indexer::indexer_tp_create(
        static_cast<int>(rank), static_cast<int>(tp_size), static_cast<int>(row_capacity), err);
    TORCH_CHECK(h > 0, "indexer_tp_create failed: ", err);
    return h;
}

torch::Tensor indexer_tp_export_blob_op(std::int64_t handle) {
    const std::size_t n = indexer::indexer_tp_blob_bytes();
    auto blob = at::empty({static_cast<std::int64_t>(n)}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    std::string err;
    const bool ok = indexer::indexer_tp_export_blob(handle, blob.data_ptr<std::uint8_t>(), err);
    TORCH_CHECK(ok, "indexer_tp_export_blob failed: ", err);
    return blob;
}

void indexer_tp_import_blobs_op(std::int64_t handle, const torch::Tensor& all_blobs) {
    TORCH_CHECK(all_blobs.device().is_cpu() && all_blobs.scalar_type() == torch::kUInt8 && all_blobs.is_contiguous(),
                "all_blobs must be contiguous CPU uint8 tensor");
    std::string err;
    const bool ok = indexer::indexer_tp_import_blobs(
        handle, all_blobs.data_ptr<std::uint8_t>(), static_cast<std::size_t>(all_blobs.numel()), err);
    TORCH_CHECK(ok, "indexer_tp_import_blobs failed: ", err);
}

void indexer_tp_close_op(std::int64_t handle) {
    indexer::indexer_tp_close(handle);
}

void indexer_merge_gathered_entries_op(
    const torch::Tensor& gathered_pos_entries,
    const torch::Tensor& gathered_pos_counts,
    const std::optional<torch::Tensor>& gathered_blk_entries,
    const std::optional<torch::Tensor>& gathered_blk_counts,
    torch::Tensor topk_indices_out,
    const std::optional<torch::Tensor>& candidate_blocks_out,
    const std::optional<torch::Tensor>& topk_positions_out,
    const std::optional<torch::Tensor>& topk_counts_out) {
    TORCH_CHECK(gathered_pos_entries.is_cuda() && gathered_pos_counts.is_cuda() && topk_indices_out.is_cuda(),
                "All tensors must be CUDA");
    TORCH_CHECK(gathered_pos_entries.dim() == 3 && gathered_pos_entries.is_contiguous() &&
                    gathered_pos_entries.scalar_type() == torch::kInt64,
                "gathered_pos_entries must be contiguous [tp, T, stride] int64 (packed Entry)");
    TORCH_CHECK(gathered_pos_counts.dim() == 2 && gathered_pos_counts.is_contiguous() &&
                    gathered_pos_counts.scalar_type() == torch::kInt32,
                "gathered_pos_counts must be contiguous [tp, T] int32");
    const std::int32_t tp_size = static_cast<std::int32_t>(gathered_pos_entries.size(0));
    const std::int32_t num_rows = static_cast<std::int32_t>(gathered_pos_entries.size(1));
    const std::int32_t pos_stride = static_cast<std::int32_t>(gathered_pos_entries.size(2));
    if (num_rows == 0) return;

    const auto dev = gathered_pos_entries.device();
    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const void* blk_e = nullptr;
    const std::uint32_t* blk_c = nullptr;
    std::int32_t blk_stride = 0;
    std::int32_t max_cand = 0;
    std::int32_t* cand_out = nullptr;
    std::int64_t cand_stride = 0;
    if (candidate_blocks_out.has_value() && candidate_blocks_out->numel() > 0) {
        TORCH_CHECK(gathered_blk_entries.has_value() && gathered_blk_counts.has_value(),
                    "gathered_blk_entries/counts required when candidate_blocks_out is provided");
        blk_e = gathered_blk_entries->data_ptr();
        blk_c = reinterpret_cast<const std::uint32_t*>(gathered_blk_counts->data_ptr());
        blk_stride = static_cast<std::int32_t>(gathered_blk_entries->size(2));
        max_cand = static_cast<std::int32_t>(candidate_blocks_out->size(1));
        cand_out = candidate_blocks_out->data_ptr<std::int32_t>();
        cand_stride = candidate_blocks_out->stride(0);
    }

    std::int32_t* packed_pos =
        (topk_positions_out.has_value() && topk_positions_out->numel() > 0)
            ? topk_positions_out->data_ptr<std::int32_t>()
            : nullptr;
    std::int64_t packed_pos_stride =
        (topk_positions_out.has_value() && topk_positions_out->numel() > 0) ? topk_positions_out->stride(0) : 0;
    std::int32_t* packed_cnt =
        (topk_counts_out.has_value() && topk_counts_out->numel() > 0) ? topk_counts_out->data_ptr<std::int32_t>()
                                                                      : nullptr;

    const cudaError_t status = indexer::launch_indexer_merge_gathered_entries(
        gathered_pos_entries.data_ptr(),
        reinterpret_cast<const std::uint32_t*>(gathered_pos_counts.data_ptr()),
        pos_stride,
        blk_e, blk_c, blk_stride,
        tp_size, num_rows, max_cand,
        topk_indices_out.data_ptr<std::int32_t>(), topk_indices_out.stride(0),
        cand_out, cand_stride,
        packed_pos, packed_pos_stride, packed_cnt,
        stream);
    TORCH_CHECK(status == cudaSuccess,
                "indexer_merge_gathered_entries failed: ", cudaGetErrorString(status));
}

void indexer_k_norm_rope_mxfp4_store_op(
    const torch::Tensor& k_pre,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& rms_norm_weight,
    double rms_norm_eps,
    torch::Tensor k_cache,
    const torch::Tensor& kv_slot_mapping,
    std::int64_t compress_ratio,
    const std::optional<torch::Tensor>& env_valid) {
    TORCH_CHECK(k_pre.is_cuda() && positions.is_cuda() && cos_sin_cache.is_cuda() &&
                    rms_norm_weight.is_cuda() && k_cache.is_cuda() && kv_slot_mapping.is_cuda(),
                "All tensors must be CUDA tensors");
    TORCH_CHECK(k_pre.scalar_type() == torch::kBFloat16 && k_pre.dim() == 2 &&
                    k_pre.size(1) == kIndexHeadDim && k_pre.stride(1) == 1,
                "k_pre must be [T, 128] bfloat16 contiguous along dim 1");
    TORCH_CHECK(positions.dim() == 1 && positions.is_contiguous() &&
                    (positions.scalar_type() == torch::kInt64 || positions.scalar_type() == torch::kInt32),
                "positions must be contiguous 1D int64 or int32");
    TORCH_CHECK(cos_sin_cache.scalar_type() == torch::kFloat32 && cos_sin_cache.dim() == 2 &&
                    cos_sin_cache.size(0) > 0 && cos_sin_cache.size(1) == kRopeDim &&
                    cos_sin_cache.stride(1) == 1,
                "cos_sin_cache must be [max_pos, 64] float32 contiguous along dim 1");
    TORCH_CHECK(rms_norm_weight.dim() == 1 && rms_norm_weight.size(0) == kIndexHeadDim &&
                    rms_norm_weight.is_contiguous() &&
                    (rms_norm_weight.scalar_type() == torch::kBFloat16 ||
                     rms_norm_weight.scalar_type() == torch::kFloat32),
                "rms_norm_weight must be contiguous [128] bf16 or fp32");
    TORCH_CHECK(k_cache.scalar_type() == torch::kUInt8 && k_cache.dim() == 3 && k_cache.size(2) == 68 &&
                    k_cache.stride(2) == 1 && k_cache.stride(1) == 68,
                "k_cache must be [num_pages, tokens_per_page, 68] uint8");
    TORCH_CHECK(kv_slot_mapping.dim() == 1 && kv_slot_mapping.is_contiguous() &&
                    (kv_slot_mapping.scalar_type() == torch::kInt64 ||
                     kv_slot_mapping.scalar_type() == torch::kInt32),
                "kv_slot_mapping must be contiguous 1D int64 or int32");
    TORCH_CHECK(compress_ratio == 1 || compress_ratio == 2,
                "compress_ratio must be 1 or 2, got ", compress_ratio);

    const std::int64_t num_tokens = kv_slot_mapping.size(0);
    if (num_tokens == 0) return;
    TORCH_CHECK(k_pre.size(0) >= num_tokens && positions.size(0) >= num_tokens,
                "k_pre and positions must have at least num_tokens rows");

    c10::cuda::CUDAGuard device_guard(k_pre.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    indexer::IndexerKStoreParams p{};
    p.k_pre = reinterpret_cast<const __nv_bfloat16*>(k_pre.data_ptr());
    p.k_pre_row_stride = k_pre.stride(0);
    p.pos_is_i64 = positions.scalar_type() == torch::kInt64;
    p.positions_i64 = p.pos_is_i64 ? positions.data_ptr<std::int64_t>() : nullptr;
    p.positions_i32 = p.pos_is_i64 ? nullptr : positions.data_ptr<std::int32_t>();
    p.cos_sin_cache = cos_sin_cache.data_ptr<float>();
    p.cos_sin_row_stride = cos_sin_cache.stride(0);
    p.cos_sin_rows = cos_sin_cache.size(0);
    p.weight_is_bf16 = rms_norm_weight.scalar_type() == torch::kBFloat16;
    p.rms_weight_bf16 = p.weight_is_bf16
                            ? reinterpret_cast<const __nv_bfloat16*>(rms_norm_weight.data_ptr())
                            : nullptr;
    p.rms_weight_f32 = p.weight_is_bf16 ? nullptr : rms_norm_weight.data_ptr<float>();
    p.rms_norm_eps = static_cast<float>(rms_norm_eps);
    p.k_cache = k_cache.data_ptr<std::uint8_t>();
    p.k_page_stride_bytes = k_cache.stride(0);
    p.num_pages = k_cache.size(0);
    p.tokens_per_page = static_cast<std::int32_t>(k_cache.size(1));
    p.slot_is_i64 = kv_slot_mapping.scalar_type() == torch::kInt64;
    p.slot_mapping_i64 = p.slot_is_i64 ? kv_slot_mapping.data_ptr<std::int64_t>() : nullptr;
    p.slot_mapping_i32 = p.slot_is_i64 ? nullptr : kv_slot_mapping.data_ptr<std::int32_t>();
    p.compress_ratio = static_cast<std::int32_t>(compress_ratio);
    p.num_tokens = static_cast<std::int32_t>(num_tokens);
    if (env_valid.has_value() && env_valid->defined() && env_valid->numel() > 0) {
        TORCH_CHECK(env_valid->is_cuda() && env_valid->scalar_type() == torch::kUInt8 &&
                        env_valid->is_contiguous() && env_valid->numel() >= k_cache.size(0),
                    "env_valid must be contiguous CUDA uint8 [>=num_pages]");
        p.env_valid = env_valid->data_ptr<std::uint8_t>();
    }

    const cudaError_t status = indexer::launch_indexer_k_norm_rope_mxfp4_store(p, stream);
    TORCH_CHECK(status == cudaSuccess,
                "indexer_k_norm_rope_mxfp4_store failed: ", cudaGetErrorString(status));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> indexer_q_rope_mxfp4_quant_op(
    const torch::Tensor& positions,
    const torch::Tensor& q,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& weights,
    double softmax_scale,
    double head_scale) {
    TORCH_CHECK(positions.is_cuda() && q.is_cuda() && cos_sin_cache.is_cuda() && weights.is_cuda(),
                "All tensors must be CUDA tensors");
    TORCH_CHECK(positions.dim() == 1 && positions.is_contiguous() &&
                    (positions.scalar_type() == torch::kInt64 || positions.scalar_type() == torch::kInt32),
                "positions must be contiguous 1D int64 or int32");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.dim() == 3 &&
                    q.size(1) == kIndexHeads && q.size(2) == kIndexHeadDim && q.stride(2) == 1,
                "q must be [T, 32, 128] bfloat16 contiguous along head_dim");
    TORCH_CHECK(cos_sin_cache.scalar_type() == torch::kFloat32 && cos_sin_cache.dim() == 2 &&
                    cos_sin_cache.size(0) > 0 && cos_sin_cache.size(1) == kRopeDim &&
                    cos_sin_cache.stride(1) == 1,
                "cos_sin_cache must be [max_pos, 64] float32 contiguous along dim 1");
    TORCH_CHECK(weights.dim() == 2 && weights.size(1) == kIndexHeads && weights.stride(1) == 1 &&
                    (weights.scalar_type() == torch::kBFloat16 || weights.scalar_type() == torch::kFloat32),
                "weights must be [T, 32] bf16 or fp32 contiguous along heads");

    const std::int64_t num_tokens = positions.size(0);
    TORCH_CHECK(q.size(0) >= num_tokens && weights.size(0) >= num_tokens,
                "q and weights must have at least num_tokens rows");

    c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto q_packed = at::empty({num_tokens, kIndexHeads, kIndexHeadDim / 2},
                              q.options().dtype(torch::kUInt8));
    auto q_scale = at::empty({num_tokens, kIndexHeads}, q.options().dtype(torch::kInt32));
    auto weights_out = at::empty({num_tokens, kIndexHeads}, q.options().dtype(torch::kFloat32));

    if (num_tokens > 0) {
        indexer::IndexerQQuantParams p{};
        p.pos_is_i64 = positions.scalar_type() == torch::kInt64;
        p.positions_i64 = p.pos_is_i64 ? positions.data_ptr<std::int64_t>() : nullptr;
        p.positions_i32 = p.pos_is_i64 ? nullptr : positions.data_ptr<std::int32_t>();
        p.q_in = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
        p.q_in_row_stride = q.stride(0);
        p.q_in_head_stride = q.stride(1);
        p.cos_sin_cache = cos_sin_cache.data_ptr<float>();
        p.cos_sin_row_stride = cos_sin_cache.stride(0);
        p.cos_sin_rows = cos_sin_cache.size(0);
        p.weights_is_bf16 = weights.scalar_type() == torch::kBFloat16;
        p.weights_in_bf16 = p.weights_is_bf16
                                ? reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr())
                                : nullptr;
        p.weights_in_f32 = p.weights_is_bf16 ? nullptr : weights.data_ptr<float>();
        p.weights_in_row_stride = weights.stride(0);
        p.softmax_scale = static_cast<float>(softmax_scale);
        p.head_scale = static_cast<float>(head_scale);
        p.q_packed = q_packed.data_ptr<std::uint8_t>();
        p.q_packed_row_stride = q_packed.stride(0);
        p.q_scales = reinterpret_cast<std::uint32_t*>(q_scale.data_ptr());
        p.q_scales_row_stride = q_scale.stride(0);
        p.weights_out = weights_out.data_ptr<float>();
        p.weights_out_row_stride = weights_out.stride(0);
        p.num_tokens = static_cast<std::int32_t>(num_tokens);

        const cudaError_t status = indexer::launch_indexer_q_rope_mxfp4_quant(p, stream);
        TORCH_CHECK(status == cudaSuccess,
                    "indexer_q_rope_mxfp4_quant failed: ", cudaGetErrorString(status));
    }

    return std::make_tuple(q_packed, q_scale, weights_out);
}

void fill_short_context_packed_topk_op(
    const torch::Tensor& positions,
    const std::optional<torch::Tensor>& topk_indices_out,
    const std::optional<torch::Tensor>& topk_positions_out,
    const std::optional<torch::Tensor>& topk_counts_out,
    std::int64_t compress_ratio,
    std::int64_t top_k) {
    TORCH_CHECK(positions.is_cuda(), "positions must be a CUDA tensor");
    TORCH_CHECK(positions.dim() == 1 && positions.is_contiguous(),
                "positions must be contiguous 1D tensor");
    TORCH_CHECK(positions.scalar_type() == torch::kInt32 || positions.scalar_type() == torch::kInt64,
                "positions must be int32 or int64");
    TORCH_CHECK(compress_ratio > 0, "compress_ratio must be positive, got ", compress_ratio);
    TORCH_CHECK(top_k > 0, "top_k must be positive, got ", top_k);

    const std::int64_t num_rows = positions.size(0);
    if (num_rows == 0) return;

    const auto dev = positions.device();
    indexer::FillShortCtxPackedTopkParams p{};
    p.pos_is_i64 = (positions.scalar_type() == torch::kInt64);
    p.positions_i64 = p.pos_is_i64 ? positions.data_ptr<std::int64_t>() : nullptr;
    p.positions_i32 = p.pos_is_i64 ? nullptr : positions.data_ptr<std::int32_t>();
    p.num_rows = static_cast<std::int32_t>(num_rows);
    p.top_k = static_cast<std::int32_t>(top_k);
    p.compress_ratio = static_cast<std::int32_t>(compress_ratio);

    if (topk_indices_out.has_value() && topk_indices_out->numel() > 0) {
        const auto& ti = *topk_indices_out;
        TORCH_CHECK(ti.is_cuda() && ti.device() == dev && ti.scalar_type() == torch::kInt32 &&
                        ti.dim() == 2 && ti.size(0) >= num_rows && ti.size(1) >= top_k &&
                        ti.stride(1) == 1,
                    "topk_indices_out must be 2D int32 [>=T, >=top_k] contiguous along dim 1");
        p.topk_indices_out = ti.data_ptr<std::int32_t>();
        p.topk_indices_row_stride = ti.stride(0);
    }
    if (topk_positions_out.has_value() && topk_positions_out->numel() > 0) {
        const auto& tp = *topk_positions_out;
        TORCH_CHECK(tp.is_cuda() && tp.device() == dev && tp.scalar_type() == torch::kInt32 &&
                        tp.dim() == 2 && tp.size(0) >= num_rows && tp.size(1) >= top_k &&
                        tp.stride(1) == 1,
                    "topk_positions_out must be 2D int32 [>=T, >=top_k] contiguous along dim 1");
        p.topk_positions_out = tp.data_ptr<std::int32_t>();
        p.topk_positions_row_stride = tp.stride(0);
    }
    if (topk_counts_out.has_value() && topk_counts_out->numel() > 0) {
        const auto& tc = *topk_counts_out;
        TORCH_CHECK(tc.is_cuda() && tc.device() == dev && tc.scalar_type() == torch::kInt32 &&
                        tc.dim() == 1 && tc.is_contiguous() && tc.size(0) >= num_rows,
                    "topk_counts_out must be contiguous 1D int32 [>=T]");
        p.topk_counts_out = tc.data_ptr<std::int32_t>();
    }

    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const cudaError_t status = indexer::launch_fill_short_context_packed_topk(p, stream);
    TORCH_CHECK(status == cudaSuccess,
                "fill_short_context_packed_topk failed: ", cudaGetErrorString(status));
}

// A contiguous view can start inside a vector. The projection kernels address
// rows in 16-byte units, including the strided QR view from the fused projection.
torch::Tensor aligned_projection_rows(const torch::Tensor& t) {
    if ((reinterpret_cast<std::uintptr_t>(t.data_ptr()) & 15u) != 0 ||
        (t.stride(0) * t.element_size()) % 16 != 0) {
        return t.clone(at::MemoryFormat::Contiguous);
    }
    return t;
}

torch::Tensor indexer_bf16_linear_small_t_op(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    bool out_fp32) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "x and weight must be CUDA tensors");
    TORCH_CHECK(x.device() == weight.device(), "x and weight must be on the same device");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && weight.scalar_type() == torch::kBFloat16,
                "x and weight must be bfloat16");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "x and weight must be 2D");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "x and weight must be contiguous");
    const std::int64_t T = x.size(0);
    const std::int64_t K = x.size(1);
    const std::int64_t N = weight.size(0);
    TORCH_CHECK(weight.size(1) == K && (K % 32) == 0,
                "K mismatch or K not divisible by 32: x=", x.sizes(), " weight=", weight.sizes());

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out = at::empty({T, N}, out_fp32 ? x.options().dtype(torch::kFloat32) : x.options());
    if (T > 0 && N > 0) {
        indexer::IndexerBf16LinearParams p{};
        const auto aligned_x = aligned_projection_rows(x);
        const auto aligned_weight = aligned_projection_rows(weight);
        p.x = reinterpret_cast<const __nv_bfloat16*>(aligned_x.data_ptr());
        p.weight = reinterpret_cast<const __nv_bfloat16*>(aligned_weight.data_ptr());
        p.out = out.data_ptr();
        p.out_fp32 = out_fp32;
        p.T = static_cast<std::int32_t>(T);
        p.N = static_cast<std::int32_t>(N);
        p.K = static_cast<std::int32_t>(K);
        const cudaError_t st = indexer::launch_indexer_bf16_linear_small_t(p, stream);
        TORCH_CHECK(st == cudaSuccess,
                    "indexer_bf16_linear_small_t failed: ", cudaGetErrorString(st));
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> indexer_bf16_linear_dual_small_t_op(
    const torch::Tensor& x,
    const torch::Tensor& weight0,
    const torch::Tensor& weight1,
    bool out0_fp32,
    bool out1_fp32) {
    TORCH_CHECK(x.is_cuda() && weight0.is_cuda() && weight1.is_cuda(),
                "x, weight0, weight1 must be CUDA tensors");
    TORCH_CHECK(x.device() == weight0.device() && x.device() == weight1.device(),
                "x, weight0, weight1 must be on the same device");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
                    weight0.scalar_type() == torch::kBFloat16 &&
                    weight1.scalar_type() == torch::kBFloat16,
                "x, weight0, weight1 must be bfloat16");
    TORCH_CHECK(x.dim() == 2 && weight0.dim() == 2 && weight1.dim() == 2,
                "x, weight0, weight1 must be 2D");
    TORCH_CHECK(x.is_contiguous() && weight0.is_contiguous() && weight1.is_contiguous(),
                "x, weight0, weight1 must be contiguous");
    const std::int64_t T = x.size(0);
    const std::int64_t K = x.size(1);
    const std::int64_t N0 = weight0.size(0);
    const std::int64_t N1 = weight1.size(0);
    TORCH_CHECK(weight0.size(1) == K && weight1.size(1) == K && (K % 32) == 0,
                "K mismatch or K not divisible by 32");

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto out0 = at::empty({T, N0}, out0_fp32 ? x.options().dtype(torch::kFloat32) : x.options());
    auto out1 = at::empty({T, N1}, out1_fp32 ? x.options().dtype(torch::kFloat32) : x.options());
    if (T > 0 && (N0 > 0 || N1 > 0)) {
        indexer::IndexerBf16DualLinearParams p{};
        p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
        p.weight0 = reinterpret_cast<const __nv_bfloat16*>(weight0.data_ptr());
        p.weight1 = reinterpret_cast<const __nv_bfloat16*>(weight1.data_ptr());
        p.out0 = out0.data_ptr();
        p.out1 = out1.data_ptr();
        p.out0_fp32 = out0_fp32;
        p.out1_fp32 = out1_fp32;
        p.T = static_cast<std::int32_t>(T);
        p.N0 = static_cast<std::int32_t>(N0);
        p.N1 = static_cast<std::int32_t>(N1);
        p.K = static_cast<std::int32_t>(K);
        const cudaError_t st = indexer::launch_indexer_bf16_linear_dual_small_t(p, stream);
        TORCH_CHECK(st == cudaSuccess,
                    "indexer_bf16_linear_dual_small_t failed: ", cudaGetErrorString(st));
    }
    return std::make_tuple(out0, out1);
}

void indexer_wk_norm_rope_mxfp4_store_op(
    const torch::Tensor& latent,
    const torch::Tensor& wk_weight,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& rms_norm_weight,
    double rms_norm_eps,
    torch::Tensor k_cache,
    const torch::Tensor& kv_slot_mapping,
    std::int64_t compress_ratio,
    const std::optional<torch::Tensor>& env_valid) {
    TORCH_CHECK(latent.is_cuda() && wk_weight.is_cuda() && positions.is_cuda() &&
                    cos_sin_cache.is_cuda() && rms_norm_weight.is_cuda() &&
                    k_cache.is_cuda() && kv_slot_mapping.is_cuda(),
                "All tensors must be CUDA tensors");
    TORCH_CHECK(latent.scalar_type() == torch::kBFloat16 && latent.dim() == 2 &&
                    latent.size(1) == 512 && latent.stride(1) == 1,
                "latent must be [T, 512] bfloat16 contiguous along dim 1");
    TORCH_CHECK(wk_weight.scalar_type() == torch::kBFloat16 && wk_weight.dim() == 2 &&
                    wk_weight.size(0) == kIndexHeadDim && wk_weight.size(1) == 512 &&
                    wk_weight.is_contiguous(),
                "wk_weight must be contiguous [128, 512] bfloat16");
    TORCH_CHECK(positions.dim() == 1 && positions.is_contiguous() &&
                    (positions.scalar_type() == torch::kInt64 || positions.scalar_type() == torch::kInt32),
                "positions must be contiguous 1D int64 or int32");
    TORCH_CHECK(cos_sin_cache.scalar_type() == torch::kFloat32 && cos_sin_cache.dim() == 2 &&
                    cos_sin_cache.size(0) > 0 && cos_sin_cache.size(1) == kRopeDim &&
                    cos_sin_cache.stride(1) == 1,
                "cos_sin_cache must be [max_pos, 64] float32 contiguous along dim 1");
    TORCH_CHECK(rms_norm_weight.dim() == 1 && rms_norm_weight.size(0) == kIndexHeadDim &&
                    rms_norm_weight.is_contiguous() &&
                    (rms_norm_weight.scalar_type() == torch::kBFloat16 ||
                     rms_norm_weight.scalar_type() == torch::kFloat32),
                "rms_norm_weight must be contiguous [128] bf16 or fp32");
    TORCH_CHECK(k_cache.scalar_type() == torch::kUInt8 && k_cache.dim() == 3 && k_cache.size(2) == 68 &&
                    k_cache.stride(2) == 1 && k_cache.stride(1) == 68,
                "k_cache must be [num_pages, tokens_per_page, 68] uint8");
    TORCH_CHECK(kv_slot_mapping.dim() == 1 && kv_slot_mapping.is_contiguous() &&
                    (kv_slot_mapping.scalar_type() == torch::kInt64 ||
                     kv_slot_mapping.scalar_type() == torch::kInt32),
                "kv_slot_mapping must be contiguous 1D int64 or int32");
    TORCH_CHECK(compress_ratio == 1 || compress_ratio == 2,
                "compress_ratio must be 1 or 2, got ", compress_ratio);

    const std::int64_t num_tokens = kv_slot_mapping.size(0);
    if (num_tokens == 0) return;
    TORCH_CHECK(latent.size(0) >= num_tokens && positions.size(0) >= num_tokens,
                "latent and positions must have at least num_tokens rows");

    c10::cuda::CUDAGuard device_guard(latent.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    indexer::IndexerFusedWkStoreParams p{};
    p.latent = reinterpret_cast<const __nv_bfloat16*>(latent.data_ptr());
    p.latent_row_stride = latent.stride(0);
    p.wk_weight = reinterpret_cast<const __nv_bfloat16*>(wk_weight.data_ptr());
    p.pos_is_i64 = positions.scalar_type() == torch::kInt64;
    p.positions_i64 = p.pos_is_i64 ? positions.data_ptr<std::int64_t>() : nullptr;
    p.positions_i32 = p.pos_is_i64 ? nullptr : positions.data_ptr<std::int32_t>();
    p.cos_sin_cache = cos_sin_cache.data_ptr<float>();
    p.cos_sin_row_stride = cos_sin_cache.stride(0);
    p.cos_sin_rows = cos_sin_cache.size(0);
    p.weight_is_bf16 = rms_norm_weight.scalar_type() == torch::kBFloat16;
    p.rms_weight_bf16 = p.weight_is_bf16
                            ? reinterpret_cast<const __nv_bfloat16*>(rms_norm_weight.data_ptr())
                            : nullptr;
    p.rms_weight_f32 = p.weight_is_bf16 ? nullptr : rms_norm_weight.data_ptr<float>();
    p.rms_norm_eps = static_cast<float>(rms_norm_eps);
    p.k_cache = k_cache.data_ptr<std::uint8_t>();
    p.k_page_stride_bytes = k_cache.stride(0);
    p.num_pages = k_cache.size(0);
    p.tokens_per_page = static_cast<std::int32_t>(k_cache.size(1));
    p.slot_is_i64 = kv_slot_mapping.scalar_type() == torch::kInt64;
    p.slot_mapping_i64 = p.slot_is_i64 ? kv_slot_mapping.data_ptr<std::int64_t>() : nullptr;
    p.slot_mapping_i32 = p.slot_is_i64 ? nullptr : kv_slot_mapping.data_ptr<std::int32_t>();
    p.compress_ratio = static_cast<std::int32_t>(compress_ratio);
    p.num_tokens = static_cast<std::int32_t>(num_tokens);
    if (env_valid.has_value() && env_valid->defined() && env_valid->numel() > 0) {
        TORCH_CHECK(env_valid->is_cuda() && env_valid->scalar_type() == torch::kUInt8 &&
                        env_valid->is_contiguous() && env_valid->numel() >= k_cache.size(0),
                    "env_valid must be contiguous CUDA uint8 [>=num_pages]");
        p.env_valid = env_valid->data_ptr<std::uint8_t>();
    }

    const cudaError_t st = indexer::launch_indexer_wk_norm_rope_mxfp4_store(p, stream);
    TORCH_CHECK(st == cudaSuccess,
                "indexer_wk_norm_rope_mxfp4_store failed: ", cudaGetErrorString(st));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> indexer_wq_b_rope_mxfp4_quant_op(
    const torch::Tensor& qr,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& weight_scale,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& weights,
    double softmax_scale,
    double head_scale) {
    TORCH_CHECK(qr.is_cuda() && weight.is_cuda() && positions.is_cuda() &&
                    cos_sin_cache.is_cuda() && weights.is_cuda(),
                "All tensors must be CUDA tensors");
    TORCH_CHECK(qr.device() == weight.device() && qr.device() == positions.device() &&
                    qr.device() == cos_sin_cache.device() && qr.device() == weights.device(),
                "All WQ-B inputs must be on the same CUDA device");
    TORCH_CHECK(qr.scalar_type() == torch::kBFloat16 && qr.dim() == 2 &&
                    qr.size(1) == 1280 && qr.stride(1) == 1,
                "qr must be [T, 1280] bfloat16 contiguous along dim 1");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == kIndexHeads * kIndexHeadDim &&
                    weight.size(1) == 1280 && weight.is_contiguous(),
                "weight must be contiguous [4096, 1280]");
    const bool is_fp8 = (weight.scalar_type() == torch::kFloat8_e4m3fn);
    TORCH_CHECK(is_fp8 || weight.scalar_type() == torch::kBFloat16,
                "weight must be bfloat16 or float8_e4m3fn");
    TORCH_CHECK(positions.dim() == 1 && positions.is_contiguous() &&
                    (positions.scalar_type() == torch::kInt64 || positions.scalar_type() == torch::kInt32),
                "positions must be contiguous 1D int64 or int32");
    TORCH_CHECK(cos_sin_cache.scalar_type() == torch::kFloat32 && cos_sin_cache.dim() == 2 &&
                    cos_sin_cache.size(0) > 0 && cos_sin_cache.size(1) == kRopeDim &&
                    cos_sin_cache.stride(1) == 1,
                "cos_sin_cache must be [max_pos, 64] float32 contiguous along dim 1");
    TORCH_CHECK(weights.dim() == 2 && weights.size(1) == kIndexHeads && weights.stride(1) == 1 &&
                    (weights.scalar_type() == torch::kBFloat16 || weights.scalar_type() == torch::kFloat32),
                "weights must be [T, 32] bf16 or fp32 contiguous along heads");

    const std::int64_t num_tokens = positions.size(0);
    TORCH_CHECK(qr.size(0) >= num_tokens && weights.size(0) >= num_tokens,
                "qr and weights must have at least num_tokens rows");

    c10::cuda::CUDAGuard device_guard(qr.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto q_packed = at::empty({num_tokens, kIndexHeads, kIndexHeadDim / 2},
                              qr.options().dtype(torch::kUInt8));
    auto q_scale = at::empty({num_tokens, kIndexHeads}, qr.options().dtype(torch::kInt32));
    auto weights_out = at::empty({num_tokens, kIndexHeads}, qr.options().dtype(torch::kFloat32));

    if (num_tokens > 0) {
        indexer::IndexerFusedWqbQuantParams p{};
        const auto aligned_qr = aligned_projection_rows(qr);
        const auto aligned_weight = aligned_projection_rows(weight);
        p.qr = reinterpret_cast<const __nv_bfloat16*>(aligned_qr.data_ptr());
        p.qr_row_stride = aligned_qr.stride(0);
        p.weight = aligned_weight.data_ptr();
        p.weight_is_fp8 = is_fp8;
        if (is_fp8) {
            TORCH_CHECK(weight_scale.has_value() && weight_scale->device() == qr.device() &&
                            weight_scale->dim() == 2 && weight_scale->is_contiguous(),
                        "FP8 weight requires contiguous 2D CUDA weight_scale");
            const auto& ws = *weight_scale;
            const bool is_e8m0 = (ws.scalar_type() == torch::kUInt8 ||
                                  ws.scalar_type() == torch::kFloat8_e8m0fnu);
            TORCH_CHECK(is_e8m0 || ws.scalar_type() == torch::kFloat32,
                        "weight_scale must be uint8/e8m0 or float32");
            const std::int64_t s_rows = ws.size(0);
            const std::int64_t s_cols = ws.size(1);
            p.weight_scale = ws.data_ptr();
            p.scale_is_e8m0 = is_e8m0;
            p.scale_stride = static_cast<std::int32_t>(ws.stride(0));
            if (s_rows == 4096) p.scale_bn_shift = 0;
            else if (s_rows == 4096 / 32) p.scale_bn_shift = 5;
            else if (s_rows == 4096 / 128) p.scale_bn_shift = 7;
            else TORCH_CHECK(false, "Unsupported weight_scale rows: ", s_rows);
            if (s_cols >= 1280 / 32 && (is_e8m0 || s_cols == 1280 / 32)) p.scale_bk_shift = 5;
            else if (s_cols >= 1280 / 128) p.scale_bk_shift = 7;
            else TORCH_CHECK(false, "Unsupported weight_scale cols: ", s_cols);
        }
        p.pos_is_i64 = positions.scalar_type() == torch::kInt64;
        p.positions_i64 = p.pos_is_i64 ? positions.data_ptr<std::int64_t>() : nullptr;
        p.positions_i32 = p.pos_is_i64 ? nullptr : positions.data_ptr<std::int32_t>();
        p.cos_sin_cache = cos_sin_cache.data_ptr<float>();
        p.cos_sin_row_stride = cos_sin_cache.stride(0);
        p.cos_sin_rows = cos_sin_cache.size(0);
        p.weights_is_bf16 = weights.scalar_type() == torch::kBFloat16;
        p.weights_in_bf16 = p.weights_is_bf16
                                ? reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr())
                                : nullptr;
        p.weights_in_f32 = p.weights_is_bf16 ? nullptr : weights.data_ptr<float>();
        p.weights_in_row_stride = weights.stride(0);
        p.softmax_scale = static_cast<float>(softmax_scale);
        p.head_scale = static_cast<float>(head_scale);
        p.q_packed = q_packed.data_ptr<std::uint8_t>();
        p.q_packed_row_stride = q_packed.stride(0);
        p.q_scales = reinterpret_cast<std::uint32_t*>(q_scale.data_ptr());
        p.q_scales_row_stride = q_scale.stride(0);
        p.weights_out = weights_out.data_ptr<float>();
        p.weights_out_row_stride = weights_out.stride(0);
        std::int64_t chunk_t = num_tokens;
        if (is_fp8 && num_tokens > 1024) {
            const char* chunk_env = std::getenv("KEEL_DEEPSEEK_V41_INDEXER_WQB_CHUNK_T");
            std::int64_t cfg_chunk = 16384;
            if (chunk_env != nullptr && chunk_env[0] != '\0') {
                const long parsed = std::strtol(chunk_env, nullptr, 10);
                if (parsed >= 128) cfg_chunk = static_cast<std::int64_t>(parsed);
            }
            chunk_t = std::min<std::int64_t>(num_tokens, cfg_chunk);
        }
        for (std::int64_t off = 0; off < num_tokens; off += chunk_t) {
            const std::int64_t cur = std::min<std::int64_t>(chunk_t, num_tokens - off);
            indexer::IndexerFusedWqbQuantParams cp = p;
            cp.qr = p.qr + off * p.qr_row_stride;
            cp.positions_i64 = p.pos_is_i64 ? (p.positions_i64 + off) : nullptr;
            cp.positions_i32 = p.pos_is_i64 ? nullptr : (p.positions_i32 + off);
            cp.weights_in_bf16 =
                p.weights_is_bf16 ? (p.weights_in_bf16 + off * p.weights_in_row_stride) : nullptr;
            cp.weights_in_f32 =
                p.weights_is_bf16 ? nullptr : (p.weights_in_f32 + off * p.weights_in_row_stride);
            cp.q_packed = p.q_packed + off * p.q_packed_row_stride;
            cp.q_scales = p.q_scales + off * p.q_scales_row_stride;
            cp.weights_out = p.weights_out + off * p.weights_out_row_stride;
            cp.num_tokens = static_cast<std::int32_t>(cur);

            const cudaError_t st = indexer::launch_indexer_wq_b_rope_mxfp4_quant(cp, stream);
            TORCH_CHECK(st == cudaSuccess,
                        "indexer_wq_b_rope_mxfp4_quant failed: ", cudaGetErrorString(st));
        }
    }
    return std::make_tuple(q_packed, q_scale, weights_out);
}

torch::Tensor indexer_fp8_linear_from_prequant_op(
    const torch::Tensor& x_fp8,
    const torch::Tensor& x_scale,
    const torch::Tensor& weight_fp8,
    const torch::Tensor& weight_scale,
    bool out_fp32) {
    TORCH_CHECK(x_fp8.is_cuda() && x_scale.is_cuda() && weight_fp8.is_cuda() && weight_scale.is_cuda(),
                "indexer_fp8_linear_from_prequant: all tensors must be CUDA");
    const auto dev = x_fp8.device();
    TORCH_CHECK(x_scale.device() == dev && weight_fp8.device() == dev && weight_scale.device() == dev,
                "indexer_fp8_linear_from_prequant: all tensors must be on the same device");
    TORCH_CHECK(x_fp8.dim() == 2 && x_fp8.is_contiguous() &&
                    (x_fp8.scalar_type() == torch::kUInt8 || x_fp8.scalar_type() == torch::kFloat8_e4m3fn),
                "indexer_fp8_linear_from_prequant: x_fp8 must be contiguous [T, K] uint8 or float8_e4m3fn");
    TORCH_CHECK(weight_fp8.dim() == 2 && weight_fp8.is_contiguous() &&
                    (weight_fp8.scalar_type() == torch::kUInt8 || weight_fp8.scalar_type() == torch::kFloat8_e4m3fn),
                "indexer_fp8_linear_from_prequant: weight_fp8 must be contiguous [N, K] uint8 or float8_e4m3fn");
    const std::int64_t T = x_fp8.size(0);
    const std::int64_t K = x_fp8.size(1);
    const std::int64_t N = weight_fp8.size(0);
    TORCH_CHECK(weight_fp8.size(1) == K && (K % 128) == 0 && (N % 32) == 0,
                "indexer_fp8_linear_from_prequant: K must be %128==0 and N must be %32==0");
    const std::int64_t k_chunks = K / 128;
    const std::int64_t t_need = ((T + 127) / 128) * 128;
    TORCH_CHECK(x_scale.dim() == 2 && x_scale.is_contiguous() &&
                    (x_scale.scalar_type() == torch::kInt32 || x_scale.scalar_type() == torch::kFloat32) &&
                    x_scale.size(0) == k_chunks && x_scale.size(1) >= t_need,
                "indexer_fp8_linear_from_prequant: x_scale must be contiguous [K/128, >=align128(T)] int32/float32");
    TORCH_CHECK(weight_scale.dim() == 2 && weight_scale.is_contiguous() &&
                    weight_scale.scalar_type() == torch::kFloat32 && weight_scale.size(1) == k_chunks,
                "indexer_fp8_linear_from_prequant: weight_scale must be contiguous [N/bn, K/128] float32");
    std::int32_t bn_shift = 0;
    if (weight_scale.size(0) == N) bn_shift = 0;
    else if (weight_scale.size(0) == N / 32) bn_shift = 5;
    else if (N >= 128 && weight_scale.size(0) == N / 128) bn_shift = 7;
    else TORCH_CHECK(false, "indexer_fp8_linear_from_prequant: unsupported weight_scale rows ", weight_scale.size(0));

    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto out = at::empty({T, N}, x_fp8.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
    if (T > 0) {
        indexer::IndexerFp8PrequantLinearParams p{};
        p.x_fp8 = reinterpret_cast<const std::uint8_t*>(x_fp8.data_ptr());
        p.x_scale = reinterpret_cast<const std::uint32_t*>(x_scale.data_ptr());
        p.weight_fp8 = reinterpret_cast<const std::uint8_t*>(weight_fp8.data_ptr());
        p.weight_scale = weight_scale.data_ptr<float>();
        p.out = out.data_ptr();
        p.out_fp32 = out_fp32;
        p.T = static_cast<std::int32_t>(T);
        p.T_aligned = static_cast<std::int32_t>(x_scale.size(1));
        p.N = static_cast<std::int32_t>(N);
        p.K = static_cast<std::int32_t>(K);
        p.weight_bn_shift = bn_shift;
        p.weight_scale_stride = static_cast<std::int32_t>(weight_scale.stride(0));
        const cudaError_t st = indexer::launch_indexer_fp8_linear_from_prequant(p, stream);
        TORCH_CHECK(st == cudaSuccess,
                    "indexer_fp8_linear_from_prequant failed: ", cudaGetErrorString(st));
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> indexer_quant_bf16_weight_fp8_k128_op(
    const torch::Tensor& weight_bf16,
    std::int64_t block_n) {
    TORCH_CHECK(weight_bf16.is_cuda() && weight_bf16.dim() == 2 && weight_bf16.is_contiguous() &&
                    weight_bf16.scalar_type() == torch::kBFloat16,
                "indexer_quant_bf16_weight_fp8_k128: weight_bf16 must be contiguous 2D CUDA bfloat16");
    const std::int64_t N = weight_bf16.size(0);
    const std::int64_t K = weight_bf16.size(1);
    TORCH_CHECK((K % 128) == 0, "indexer_quant_bf16_weight_fp8_k128: K must be divisible by 128");
    TORCH_CHECK(block_n == 1 || (block_n == 32 && (N % 32) == 0),
                "indexer_quant_bf16_weight_fp8_k128: block_n must be 1 or 32 (dividing N)");

    c10::cuda::CUDAGuard device_guard(weight_bf16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto w_fp8 = at::empty({N, K}, weight_bf16.options().dtype(torch::kFloat8_e4m3fn));
    auto w_scale = at::empty({N / block_n, K / 128}, weight_bf16.options().dtype(torch::kFloat32));
    const cudaError_t st = indexer::launch_indexer_quant_bf16_weight_fp8_k128(
        reinterpret_cast<const __nv_bfloat16*>(weight_bf16.data_ptr()),
        reinterpret_cast<std::uint8_t*>(w_fp8.data_ptr()),
        w_scale.data_ptr<float>(),
        static_cast<std::int32_t>(N),
        static_cast<std::int32_t>(K),
        static_cast<std::int32_t>(block_n),
        stream);
    TORCH_CHECK(st == cudaSuccess,
                "indexer_quant_bf16_weight_fp8_k128 failed: ", cudaGetErrorString(st));
    return std::make_tuple(w_fp8, w_scale);
}

void indexer_invalidate_page_envelopes_op(
    const torch::Tensor& slot_mapping,
    std::int64_t rows_per_page,
    torch::Tensor env_valid) {
    TORCH_CHECK(slot_mapping.is_cuda() && env_valid.is_cuda() && slot_mapping.device() == env_valid.device(),
                "slot_mapping and env_valid must be on the same CUDA device");
    TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.is_contiguous() &&
                    (slot_mapping.scalar_type() == torch::kInt64 || slot_mapping.scalar_type() == torch::kInt32),
                "slot_mapping must be contiguous 1D int64 or int32");
    TORCH_CHECK(env_valid.dim() == 1 && env_valid.is_contiguous() && env_valid.scalar_type() == torch::kUInt8,
                "env_valid must be contiguous 1D uint8");
    TORCH_CHECK(rows_per_page > 0, "rows_per_page must be positive");
    const std::int64_t num_tokens = slot_mapping.size(0);
    if (num_tokens == 0 || env_valid.size(0) == 0) return;

    c10::cuda::CUDAGuard device_guard(env_valid.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    indexer::IndexerEnvelopeUpdateParams p{};
    p.num_pages = env_valid.size(0);
    p.rows_per_page = static_cast<std::int32_t>(rows_per_page);
    p.slot_is_i64 = (slot_mapping.scalar_type() == torch::kInt64);
    p.slot_mapping_i64 = p.slot_is_i64 ? slot_mapping.data_ptr<std::int64_t>() : nullptr;
    p.slot_mapping_i32 = p.slot_is_i64 ? nullptr : slot_mapping.data_ptr<std::int32_t>();
    p.num_tokens = static_cast<std::int32_t>(num_tokens);
    p.env_valid = env_valid.data_ptr<std::uint8_t>();

    const cudaError_t st = indexer::launch_invalidate_index_k_page_envelopes(p, stream);
    TORCH_CHECK(st == cudaSuccess, "indexer_invalidate_page_envelopes failed: ", cudaGetErrorString(st));
}

void indexer_update_page_envelopes_op(
    const torch::Tensor& index_k_cache,
    const torch::Tensor& slot_mapping,
    std::int64_t rows_per_page,
    torch::Tensor env_data,
    torch::Tensor env_scales,
    torch::Tensor env_valid) {
    TORCH_CHECK(index_k_cache.is_cuda() && slot_mapping.is_cuda() &&
                    env_data.is_cuda() && env_scales.is_cuda() && env_valid.is_cuda(),
                "All tensors must be CUDA");
    const auto dev = index_k_cache.device();
    TORCH_CHECK(slot_mapping.device() == dev && env_data.device() == dev &&
                    env_scales.device() == dev && env_valid.device() == dev,
                "All tensors must reside on the same CUDA device");
    TORCH_CHECK(index_k_cache.scalar_type() == torch::kUInt8 && (index_k_cache.dim() == 2 || index_k_cache.dim() == 3),
                "index_k_cache must be 2D or 3D uint8");
    TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.is_contiguous() &&
                    (slot_mapping.scalar_type() == torch::kInt64 || slot_mapping.scalar_type() == torch::kInt32),
                "slot_mapping must be contiguous 1D int64 or int32");
    TORCH_CHECK(env_data.scalar_type() == torch::kUInt8 && env_data.dim() == 2 && env_data.size(1) == 256 && env_data.is_contiguous(),
                "env_data must be contiguous [num_pages, 256] uint8");
    TORCH_CHECK(env_scales.scalar_type() == torch::kFloat32 && env_scales.dim() == 2 && env_scales.size(1) == 2 && env_scales.is_contiguous(),
                "env_scales must be contiguous [num_pages, 2] float32");
    TORCH_CHECK(env_valid.scalar_type() == torch::kUInt8 && env_valid.dim() == 1 && env_valid.is_contiguous(),
                "env_valid must be contiguous [num_pages] uint8");
    TORCH_CHECK(rows_per_page > 0, "rows_per_page must be positive");
    const std::int64_t num_tokens = slot_mapping.size(0);
    const std::int64_t num_pages = std::min({index_k_cache.size(0), env_data.size(0), env_scales.size(0), env_valid.size(0)});
    if (num_tokens == 0 || num_pages == 0) return;

    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    indexer::IndexerEnvelopeUpdateParams p{};
    p.k_cache = index_k_cache.data_ptr<std::uint8_t>();
    p.k_page_stride_bytes = index_k_cache.stride(0);
    p.num_pages = num_pages;
    p.rows_per_page = static_cast<std::int32_t>(rows_per_page);
    p.slot_is_i64 = (slot_mapping.scalar_type() == torch::kInt64);
    p.slot_mapping_i64 = p.slot_is_i64 ? slot_mapping.data_ptr<std::int64_t>() : nullptr;
    p.slot_mapping_i32 = p.slot_is_i64 ? nullptr : slot_mapping.data_ptr<std::int32_t>();
    p.num_tokens = static_cast<std::int32_t>(num_tokens);
    p.env_data = env_data.data_ptr<std::uint8_t>();
    p.env_scales = env_scales.data_ptr<float>();
    p.env_valid = env_valid.data_ptr<std::uint8_t>();

    const cudaError_t st = indexer::launch_update_index_k_page_envelopes(p, stream);
    TORCH_CHECK(st == cudaSuccess, "indexer_update_page_envelopes failed: ", cudaGetErrorString(st));
}

void indexer_rebuild_page_envelopes_op(
    const torch::Tensor& index_k_cache,
    std::int64_t rows_per_page,
    torch::Tensor env_data,
    torch::Tensor env_scales,
    torch::Tensor env_valid,
    const std::optional<torch::Tensor>& page_ids,
    bool only_invalid) {
    TORCH_CHECK(index_k_cache.is_cuda() && env_data.is_cuda() && env_scales.is_cuda() && env_valid.is_cuda(),
                "All tensors must be CUDA");
    const auto dev = index_k_cache.device();
    TORCH_CHECK(env_data.device() == dev && env_scales.device() == dev && env_valid.device() == dev,
                "All tensors must reside on the same CUDA device");
    TORCH_CHECK(index_k_cache.scalar_type() == torch::kUInt8 && (index_k_cache.dim() == 2 || index_k_cache.dim() == 3),
                "index_k_cache must be 2D or 3D uint8");
    TORCH_CHECK(env_data.scalar_type() == torch::kUInt8 && env_data.dim() == 2 && env_data.size(1) == 256 && env_data.is_contiguous(),
                "env_data must be contiguous [num_pages, 256] uint8");
    TORCH_CHECK(env_scales.scalar_type() == torch::kFloat32 && env_scales.dim() == 2 && env_scales.size(1) == 2 && env_scales.is_contiguous(),
                "env_scales must be contiguous [num_pages, 2] float32");
    TORCH_CHECK(env_valid.scalar_type() == torch::kUInt8 && env_valid.dim() == 1 && env_valid.is_contiguous(),
                "env_valid must be contiguous [num_pages] uint8");
    TORCH_CHECK(rows_per_page > 0, "rows_per_page must be positive");
    const std::int64_t num_pages = std::min({index_k_cache.size(0), env_data.size(0), env_scales.size(0), env_valid.size(0)});
    if (num_pages == 0) return;

    indexer::IndexerEnvelopeRebuildParams p{};
    p.k_cache = index_k_cache.data_ptr<std::uint8_t>();
    p.k_page_stride_bytes = index_k_cache.stride(0);
    p.num_pages = num_pages;
    p.rows_per_page = static_cast<std::int32_t>(rows_per_page);
    p.only_invalid = only_invalid;
    p.env_data = env_data.data_ptr<std::uint8_t>();
    p.env_scales = env_scales.data_ptr<float>();
    p.env_valid = env_valid.data_ptr<std::uint8_t>();

    if (page_ids.has_value() && page_ids->numel() > 0) {
        const auto& pids = *page_ids;
        TORCH_CHECK(pids.is_cuda() && pids.device() == dev && pids.dim() == 1 &&
                        pids.is_contiguous() && pids.scalar_type() == torch::kInt32,
                    "page_ids must be contiguous 1D CUDA int32 tensor");
        p.page_ids = pids.data_ptr<std::int32_t>();
        p.num_page_ids = static_cast<std::int32_t>(pids.size(0));
    }

    c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const cudaError_t st = indexer::launch_rebuild_index_k_page_envelopes(p, stream);
    TORCH_CHECK(st == cudaSuccess, "indexer_rebuild_page_envelopes failed: ", cudaGetErrorString(st));
}

}  // namespace

void register_indexer_ops(torch::Library& m) {
    m.def("indexer_c1_rescore_workspace_bytes(int max_rows, int max_cand_blocks=2048) -> int");
    m.impl("indexer_c1_rescore_workspace_bytes", &indexer_c1_rescore_workspace_bytes_op);

    m.def(
        "indexer_c1_rescore("
        "Tensor q_quant, Tensor q_scale, Tensor weights, Tensor index_k_cache, "
        "Tensor page_table, Tensor row_requests, Tensor row_causal_limits, "
        "Tensor candidate_blocks, Tensor(a!) topk_indices_out, "
        "int tokens_per_page=64, int candidate_block_size=8, Tensor(b!)? workspace=None, "
        "Tensor(c!)? topk_positions_out=None, Tensor(d!)? topk_counts_out=None, "
        "Tensor? req_slot_ids=None"
        ") -> ()");
    m.impl("indexer_c1_rescore", torch::kCUDA, &indexer_c1_rescore_op);

    m.def(
        "indexer_k_norm_rope_mxfp4_store("
        "Tensor k_pre, Tensor positions, Tensor cos_sin_cache, Tensor rms_norm_weight, "
        "float rms_norm_eps, Tensor(a!) k_cache, Tensor kv_slot_mapping, int compress_ratio=1, "
        "Tensor(b!)? env_valid=None"
        ") -> ()");
    m.impl("indexer_k_norm_rope_mxfp4_store", torch::kCUDA, &indexer_k_norm_rope_mxfp4_store_op);

    m.def(
        "indexer_q_rope_mxfp4_quant("
        "Tensor positions, Tensor q, Tensor cos_sin_cache, Tensor weights, "
        "float softmax_scale, float head_scale"
        ") -> (Tensor, Tensor, Tensor)");
    m.impl("indexer_q_rope_mxfp4_quant", torch::kCUDA, &indexer_q_rope_mxfp4_quant_op);

    m.def(
        "indexer_full_scan_workspace_bytes("
        "int max_rows, int max_visible_hint=65536, int max_cand_blocks=0"
        ") -> int");
    m.impl("indexer_full_scan_workspace_bytes", &indexer_full_scan_workspace_bytes_op);

    m.def(
        "indexer_full_scan("
        "Tensor q_quant, Tensor q_scale, Tensor weights, Tensor index_k_cache, "
        "Tensor page_table, Tensor row_requests, Tensor row_causal_limits, "
        "Tensor(a!) topk_indices_out, Tensor(b!)? candidate_blocks_out=None, "
        "int rows_per_page=32, int candidate_block_size=8, int max_visible_hint=0, "
        "Tensor(c!)? workspace=None, Tensor(d!)? topk_positions_out=None, "
        "Tensor(e!)? topk_counts_out=None, bool allow_prefill_g32=True, int max_rows_per_req=0, "
        "Tensor? req_slot_ids=None, Tensor? env_data=None, Tensor? env_scales=None, "
        "Tensor? env_valid=None, int env_mode=0, int env_min_visible=131072, "
        "float env_keep_ratio=0.2, float env_alpha=0.25, "
        "int env_min_keep_pages=256, int env_local_keep_pages=8"
        ") -> ()");
    m.impl("indexer_full_scan", torch::kCUDA, &indexer_full_scan_op);

    m.def(
        "fill_short_context_packed_topk("
        "Tensor positions, Tensor(a!)? topk_indices_out=None, "
        "Tensor(b!)? topk_positions_out=None, Tensor(c!)? topk_counts_out=None, "
        "int compress_ratio=1, int top_k=512"
        ") -> ()");
    m.impl("fill_short_context_packed_topk", torch::kCUDA, &fill_short_context_packed_topk_op);

    m.def("indexer_tp_create(int rank, int tp_size, int row_capacity) -> int");
    m.impl("indexer_tp_create", &indexer_tp_create_op);

    m.def("indexer_tp_export_blob(int handle) -> Tensor");
    m.impl("indexer_tp_export_blob", &indexer_tp_export_blob_op);

    m.def("indexer_tp_import_blobs(int handle, Tensor all_blobs) -> ()");
    m.impl("indexer_tp_import_blobs", &indexer_tp_import_blobs_op);

    m.def("indexer_tp_close(int handle) -> ()");
    m.impl("indexer_tp_close", &indexer_tp_close_op);

    m.def(
        "indexer_full_scan_tp_sharded("
        "int tp_handle, Tensor q_quant, Tensor q_scale, Tensor weights, Tensor index_k_cache, "
        "Tensor page_table, Tensor row_requests, Tensor row_causal_limits, "
        "Tensor(a!) topk_indices_out, Tensor(b!)? candidate_blocks_out=None, "
        "int rows_per_page=32, int candidate_block_size=8, int max_visible_hint=0, "
        "Tensor(c!)? workspace=None, Tensor(d!)? topk_positions_out=None, "
        "Tensor(e!)? topk_counts_out=None, bool allow_prefill_g32=True, int max_rows_per_req=0, "
        "Tensor? req_slot_ids=None, Tensor? env_data=None, Tensor? env_scales=None, "
        "Tensor? env_valid=None, int env_mode=0, int env_min_visible=131072, "
        "float env_keep_ratio=0.2, float env_alpha=0.25, "
        "int env_min_keep_pages=256, int env_local_keep_pages=8"
        ") -> ()");
    m.impl("indexer_full_scan_tp_sharded", torch::kCUDA, &indexer_full_scan_tp_sharded_op);

    m.def(
        "indexer_c1_rescore_tp_sharded("
        "int tp_handle, Tensor q_quant, Tensor q_scale, Tensor weights, Tensor index_k_cache, "
        "Tensor page_table, Tensor row_requests, Tensor row_causal_limits, "
        "Tensor candidate_blocks, Tensor(a!) topk_indices_out, "
        "int tokens_per_page=64, int candidate_block_size=8, Tensor(b!)? workspace=None, "
        "Tensor(c!)? topk_positions_out=None, Tensor(d!)? topk_counts_out=None, "
        "Tensor? req_slot_ids=None"
        ") -> ()");
    m.impl("indexer_c1_rescore_tp_sharded", torch::kCUDA, &indexer_c1_rescore_tp_sharded_op);

    m.def(
        "indexer_invalidate_page_envelopes("
        "Tensor slot_mapping, int rows_per_page, Tensor(a!) env_valid"
        ") -> ()");
    m.impl("indexer_invalidate_page_envelopes", torch::kCUDA, &indexer_invalidate_page_envelopes_op);

    m.def(
        "indexer_update_page_envelopes("
        "Tensor index_k_cache, Tensor slot_mapping, int rows_per_page, "
        "Tensor(a!) env_data, Tensor(b!) env_scales, Tensor(c!) env_valid"
        ") -> ()");
    m.impl("indexer_update_page_envelopes", torch::kCUDA, &indexer_update_page_envelopes_op);

    m.def(
        "indexer_rebuild_page_envelopes("
        "Tensor index_k_cache, int rows_per_page, "
        "Tensor(a!) env_data, Tensor(b!) env_scales, Tensor(c!) env_valid, "
        "Tensor? page_ids=None, bool only_invalid=True"
        ") -> ()");
    m.impl("indexer_rebuild_page_envelopes", torch::kCUDA, &indexer_rebuild_page_envelopes_op);

    m.def(
        "indexer_full_scan_local_shard("
        "int shard_rank, int shard_count, Tensor q_quant, Tensor q_scale, Tensor weights, "
        "Tensor index_k_cache, Tensor page_table, Tensor row_requests, Tensor row_causal_limits, "
        "Tensor(a!) local_pos_entries_out, Tensor(b!) local_pos_counts_out, "
        "Tensor(c!)? local_blk_entries_out=None, Tensor(d!)? local_blk_counts_out=None, "
        "int max_cand_blocks=0, int rows_per_page=32, int candidate_block_size=8, "
        "int max_visible_hint=0, Tensor(e!)? workspace=None"
        ") -> ()");
    m.impl("indexer_full_scan_local_shard", torch::kCUDA, &indexer_full_scan_local_shard_op);

    m.def(
        "indexer_c1_rescore_local_shard("
        "int shard_rank, int shard_count, Tensor q_quant, Tensor q_scale, Tensor weights, "
        "Tensor index_k_cache, Tensor page_table, Tensor row_requests, Tensor row_causal_limits, "
        "Tensor candidate_blocks, Tensor(a!) local_pos_entries_out, Tensor(b!) local_pos_counts_out, "
        "int tokens_per_page=64, int candidate_block_size=8, Tensor(c!)? workspace=None"
        ") -> ()");
    m.impl("indexer_c1_rescore_local_shard", torch::kCUDA, &indexer_c1_rescore_local_shard_op);

    m.def(
        "indexer_merge_gathered_entries("
        "Tensor gathered_pos_entries, Tensor gathered_pos_counts, "
        "Tensor? gathered_blk_entries, Tensor? gathered_blk_counts, "
        "Tensor(a!) topk_indices_out, Tensor(b!)? candidate_blocks_out=None, "
        "Tensor(c!)? topk_positions_out=None, Tensor(d!)? topk_counts_out=None"
        ") -> ()");
    m.impl("indexer_merge_gathered_entries", torch::kCUDA, &indexer_merge_gathered_entries_op);

    m.def("indexer_bf16_linear_small_t(Tensor x, Tensor weight, bool out_fp32=False) -> Tensor");
    m.impl("indexer_bf16_linear_small_t", torch::kCUDA, &indexer_bf16_linear_small_t_op);

    m.def(
        "indexer_bf16_linear_dual_small_t("
        "Tensor x, Tensor weight0, Tensor weight1, bool out0_fp32=False, bool out1_fp32=True"
        ") -> (Tensor, Tensor)");
    m.impl("indexer_bf16_linear_dual_small_t", torch::kCUDA, &indexer_bf16_linear_dual_small_t_op);

    m.def(
        "indexer_wk_norm_rope_mxfp4_store("
        "Tensor latent, Tensor wk_weight, Tensor positions, Tensor cos_sin_cache, "
        "Tensor rms_norm_weight, float rms_norm_eps, Tensor(a!) k_cache, "
        "Tensor kv_slot_mapping, int compress_ratio=1, Tensor(b!)? env_valid=None"
        ") -> ()");
    m.impl("indexer_wk_norm_rope_mxfp4_store", torch::kCUDA, &indexer_wk_norm_rope_mxfp4_store_op);

    m.def(
        "indexer_wq_b_rope_mxfp4_quant("
        "Tensor qr, Tensor weight, Tensor? weight_scale, Tensor positions, "
        "Tensor cos_sin_cache, Tensor weights, float softmax_scale, float head_scale"
        ") -> (Tensor, Tensor, Tensor)");
    m.impl("indexer_wq_b_rope_mxfp4_quant", torch::kCUDA, &indexer_wq_b_rope_mxfp4_quant_op);

    m.def(
        "indexer_fp8_linear_from_prequant("
        "Tensor x_fp8, Tensor x_scale, Tensor weight_fp8, Tensor weight_scale, bool out_fp32=True"
        ") -> Tensor");
    m.impl("indexer_fp8_linear_from_prequant", torch::kCUDA, &indexer_fp8_linear_from_prequant_op);

    m.def(
        "indexer_quant_bf16_weight_fp8_k128("
        "Tensor weight_bf16, int block_n=32"
        ") -> (Tensor, Tensor)");
    m.impl("indexer_quant_bf16_weight_fp8_k128", torch::kCUDA, &indexer_quant_bf16_weight_fp8_k128_op);
}

}  // namespace keel_deepseek_v41
