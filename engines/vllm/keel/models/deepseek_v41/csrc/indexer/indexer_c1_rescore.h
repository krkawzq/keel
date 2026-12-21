#pragma once

// Host interface for SM90a Lightning Indexer C1 candidate-only rescore.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace keel_deepseek_v41::indexer {

#ifdef __CUDACC__
__device__ __forceinline__ const std::int32_t* rescore_resolve_page_table_row(
    const std::int32_t* page_table,
    std::int64_t page_table_row_stride,
    std::int32_t page_table_num_rows,
    const std::int32_t* req_slot_ids,
    std::int32_t num_reqs,
    std::int32_t req) {
    if (page_table == nullptr || req < 0 || req >= num_reqs) return nullptr;
    const std::int32_t pt_row = (req_slot_ids != nullptr) ? req_slot_ids[req] : req;
    const std::int32_t pt_rows = (page_table_num_rows > 0) ? page_table_num_rows : num_reqs;
    if (pt_row < 0 || pt_row >= pt_rows) return nullptr;
    return page_table + static_cast<std::int64_t>(pt_row) * page_table_row_stride;
}

__device__ __forceinline__ std::int32_t rescore_load_phys_page(
    const std::int32_t* req_pages,
    std::uint32_t page_idx,
    std::int32_t max_pages) {
    if (req_pages == nullptr || page_idx >= static_cast<std::uint32_t>(max_pages)) return -1;
    return req_pages[page_idx];
}
#endif

struct IndexerC1RescoreParams {
    // Query inputs (from vLLM fused_indexer_q_rope_quant(..., use_fp4=True)).
    const std::uint8_t* q_packed;        // [T, 32, 64] uint8
    const std::uint32_t* q_scales;       // [T, 32] uint32 (4 UE8M0 bytes per head)
    const float* weights;                // [T, 32] float32
    std::int64_t q_packed_row_stride;    // elements (bytes) between rows (>= 32*64)
    std::int64_t q_scales_row_stride;    // uint32 elements between rows (>= 32)
    std::int64_t weights_row_stride;     // float elements between rows (>= 32)

    // Paged MXFP4 Index K cache (vLLM planar layout per page: data [0, P*64), scales [P*64, P*68)).
    const std::uint8_t* k_cache;
    std::int64_t k_page_stride_bytes;    // byte stride between physical pages
    std::int32_t num_pages;
    std::int32_t tokens_per_page;        // power-of-2 (e.g. 64 or 128) or any positive int

    // Per-request page table & per-row descriptors.
    // When `req_slot_ids != nullptr`, `page_table` is indexed directly by `slot = req_slot_ids[req]`.
    const std::int32_t* page_table;      // [num_reqs or max_seqs, max_pages] int32
    std::int32_t num_reqs;
    std::int32_t max_pages;
    std::int64_t page_table_row_stride;  // int32 elements between requests
    const std::int32_t* req_slot_ids = nullptr;  // optional [num_reqs] int32 for zero-copy slot indexing
    std::int32_t page_table_num_rows = 0;        // rows in page_table (0 -> defaults to num_reqs)

    const std::int32_t* row_requests;       // [T] int32
    const std::int32_t* row_causal_limits;  // [T] int32 (visible token count per row)

    // Candidate blocks from Layer 20 (unsorted, sentinel < 0 for invalid entries).
    const std::int32_t* candidate_blocks;   // [T, max_cand_blocks] int32
    std::int64_t cand_row_stride;           // int32 elements between rows
    std::int32_t max_cand_blocks;

    // Output top-512 logical token indices per row (sorted ascending, -1 padded).
    std::int32_t* topk_indices_out;         // [T, 512] int32
    std::int64_t topk_row_stride;           // int32 elements between rows

    // Optional direct packed output (sorted ascending, 0 padded) + valid counts [T].
    std::int32_t* topk_positions_out;       // [T, 512] int32 or nullptr
    std::int64_t topk_pos_row_stride;
    std::int32_t* topk_counts_out;          // [T] int32 or nullptr

    std::int32_t num_rows;                  // T

    // Optional TP-sharded 1/TP candidate rescore parameters (shard_count == 1 -> unsharded).
    std::int64_t tp_handle = 0;                   // > 0: launch fused TP split+exchange+merge
    std::int32_t shard_rank = 0;
    std::int32_t shard_count = 1;
    void* local_pos_entries_out = nullptr;        // [T, 512] select::Entry when shard_count > 1
    std::uint32_t* local_pos_counts_out = nullptr; // [T] uint32 when shard_count > 1
};

// Choose split-K factor for small-T regimes so SMs stay saturated.
std::int32_t choose_rescore_splits(std::int32_t num_rows, std::int32_t max_cand_blocks);

// Required scratch workspace bytes for (num_rows, max_cand_blocks).
// Returns 0 when splits == 1 (no workspace needed).
std::size_t indexer_c1_rescore_workspace_bytes(std::int32_t max_rows, std::int32_t max_cand_blocks);

// Launch SM90a candidate-only C1 rescore (100% CUDA Graph capture-safe).
cudaError_t launch_indexer_c1_rescore(const IndexerC1RescoreParams& params,
                                      void* workspace,
                                      std::size_t workspace_bytes,
                                      cudaStream_t stream);

// Internal SM90a 4-WG direct-register C1 rescore launcher (defined in indexer_c1_rescore_4wg.cu).
void prepare_4wg_rescore_smem_attrs(cudaStream_t stream);

cudaError_t launch_4wg_rescore(const IndexerC1RescoreParams& params,
                               std::int32_t splits,
                               std::int32_t split_stride,
                               void* split_entries,
                               std::uint32_t* split_counts,
                               cudaStream_t stream);

// Single-kernel fused 4-WG C1 rescore + SMEM local top-512 + NVLink peer
// broadcast + deterministic global top-512 merge + ascending sort (ZERO workspace,
// ZERO split-merge kernel, ZERO global local_pos round-trip!).
// Requires eff_cand_blocks <= 512 (covers ALL TP4 & TP8 128K/512K C1 rescore!).
cudaError_t launch_4wg_rescore_tp_fused(const IndexerC1RescoreParams& params,
                                        cudaStream_t stream,
                                        void* workspace = nullptr,
                                        std::size_t workspace_bytes = 0);

// Wide G=16/32 TMA Prefill C1 rescore for unsharded TP1 (num_rows >= 512).
// Sets `*launched = true` when workspace is large enough and kernel was launched.
cudaError_t try_launch_4wg_rescore_tp1_gwide(const IndexerC1RescoreParams& params,
                                             void* workspace,
                                             std::size_t workspace_bytes,
                                             cudaStream_t stream,
                                             bool* launched);

// Multi-split last-CTA fused 4-WG C1 rescore + L2-coherent split-reduce +
// NVLink peer exchange + deterministic global top-512 merge in ONE single kernel launch!
// Eliminates the second kernel launch gap for small-T (B=1) while keeping
// 1-2 WGMMA steps/WG. Requires splits <= 16, splits * split_stride <= 4096.
cudaError_t launch_4wg_rescore_split_tp_fused(const IndexerC1RescoreParams& params,
                                              std::int32_t splits,
                                              std::int32_t split_stride,
                                              void* split_entries,
                                              std::uint32_t* split_counts,
                                              cudaStream_t stream);

// Multi-row Split-K TP-fused C1 rescore (B=1..66, R<=5): deduplicates candidate blocks across
// all verify tokens of a request with deterministic hash-bucket Split-K (splits = min(8, 132/B))
// and last-CTA L2 split reduction + NVLink bulk push.
cudaError_t launch_4wg_rescore_tp_fused_split_mr5(const IndexerC1RescoreParams& params,
                                                  std::int32_t max_splits,
                                                  void* workspace,
                                                  std::size_t workspace_bytes,
                                                  cudaStream_t stream);

struct IndexerKStoreParams {
    const void* k_pre_void;
    const __nv_bfloat16* k_pre;
    std::int64_t k_pre_row_stride;
    const std::int64_t* positions_i64;
    const std::int32_t* positions_i32;
    bool pos_is_i64;
    const float* cos_sin_cache;
    std::int64_t cos_sin_row_stride;
    std::int64_t cos_sin_rows = 0;
    const __nv_bfloat16* rms_weight_bf16;
    const float* rms_weight_f32;
    bool weight_is_bf16;
    float rms_norm_eps;
    std::uint8_t* k_cache;
    std::int64_t k_page_stride_bytes;
    std::int64_t num_pages;
    std::int32_t tokens_per_page;
    const std::int64_t* slot_mapping_i64;
    const std::int32_t* slot_mapping_i32;
    bool slot_is_i64;
    std::int32_t compress_ratio;
    std::int32_t num_tokens;
    std::uint8_t* env_valid = nullptr;
};

struct IndexerQQuantParams {
    const std::int64_t* positions_i64;
    const std::int32_t* positions_i32;
    bool pos_is_i64;
    const __nv_bfloat16* q_in;
    std::int64_t q_in_row_stride;
    std::int64_t q_in_head_stride;
    const float* cos_sin_cache;
    std::int64_t cos_sin_row_stride;
    std::int64_t cos_sin_rows = 0;
    const __nv_bfloat16* weights_in_bf16;
    const float* weights_in_f32;
    bool weights_is_bf16;
    std::int64_t weights_in_row_stride;
    float softmax_scale;
    float head_scale;
    std::uint8_t* q_packed;
    std::int64_t q_packed_row_stride;
    std::uint32_t* q_scales;
    std::int64_t q_scales_row_stride;
    float* weights_out;
    std::int64_t weights_out_row_stride;
    std::int32_t num_tokens;
};

struct FillShortCtxPackedTopkParams {
    const std::int64_t* positions_i64;
    const std::int32_t* positions_i32;
    bool pos_is_i64;
    std::int32_t* topk_indices_out;
    std::int64_t topk_indices_row_stride;
    std::int32_t* topk_positions_out;
    std::int64_t topk_positions_row_stride;
    std::int32_t* topk_counts_out;
    std::int32_t num_rows;
    std::int32_t top_k;
    std::int32_t compress_ratio;
};

cudaError_t launch_indexer_k_norm_rope_mxfp4_store(const IndexerKStoreParams& params,
                                                   cudaStream_t stream);

cudaError_t launch_indexer_q_rope_mxfp4_quant(const IndexerQQuantParams& params,
                                              cudaStream_t stream);

cudaError_t launch_fill_short_context_packed_topk(const FillShortCtxPackedTopkParams& params,
                                                  cudaStream_t stream);

}  // namespace keel_deepseek_v41::indexer
