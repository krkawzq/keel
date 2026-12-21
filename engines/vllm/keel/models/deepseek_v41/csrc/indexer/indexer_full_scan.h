#pragma once

// Host interface for SM90a Lightning Indexer full-scan (C2 plain and C1 candidate_source).

#include "indexer/indexer_page_envelope.h"

#include <cuda_runtime.h>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace keel_deepseek_v41::indexer {

inline constexpr int kMaxCandidateBlocks = 2048;

#ifdef __CUDACC__
// Belt-and-suspenders defense against corrupted/UAF causal_limit values:
// no row can ever address more positions than max_pages * rows_per_page.
__device__ __forceinline__ std::int32_t clamp_causal_limit(std::int32_t lim,
                                                           std::int32_t max_pages,
                                                           std::int32_t rows_per_page) {
    if (lim <= 0 || max_pages <= 0 || rows_per_page <= 0) return 0;
    const std::int64_t cap64 =
        static_cast<std::int64_t>(max_pages) * static_cast<std::int64_t>(rows_per_page);
    const std::int32_t cap =
        (cap64 >= static_cast<std::int64_t>(INT32_MAX)) ? INT32_MAX : static_cast<std::int32_t>(cap64);
    return (lim > cap) ? cap : lim;
}

__device__ __forceinline__ const std::int32_t* resolve_page_table_row(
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

__device__ __forceinline__ std::int32_t load_phys_page(
    const std::int32_t* req_pages,
    std::uint32_t page_idx,
    std::int32_t max_pages) {
    if (req_pages == nullptr || page_idx >= static_cast<std::uint32_t>(max_pages)) return -1;
    return req_pages[page_idx];
}
#endif

struct IndexerFullScanParams {
    // Query inputs (from indexer_q_rope_mxfp4_quant).
    const std::uint8_t* q_packed;        // [T, 32, 64] uint8
    const std::uint32_t* q_scales;       // [T, 32] uint32 (4 UE8M0 bytes per head)
    const float* weights;                // [T, 32] float32 (pre-scaled by 1/64)
    std::int64_t q_packed_row_stride;    // bytes between rows (>= 32*64)
    std::int64_t q_scales_row_stride;    // uint32 elements between rows (>= 32)
    std::int64_t weights_row_stride;     // float elements between rows (>= 32)

    // Paged planar 68B/row MXFP4 Index K cache: data [0, R*64), scales [R*64, R*68).
    const std::uint8_t* k_cache;
    std::int64_t k_page_stride_bytes;
    std::int32_t num_pages;
    std::int32_t rows_per_page;          // compressed K rows per page (= tokens_per_page / ratio)

    // Per-request page table & per-row descriptors.
    // When `req_slot_ids != nullptr`, `page_table` is indexed directly by `slot = req_slot_ids[req]`
    // (`[page_table_num_rows, max_pages]`) instead of copied per-step `[num_reqs, max_pages]`.
    const std::int32_t* page_table;      // [num_reqs or max_seqs, max_pages] int32
    std::int32_t num_reqs;
    std::int32_t max_pages;
    std::int64_t page_table_row_stride;
    const std::int32_t* req_slot_ids = nullptr;  // optional [num_reqs] int32 for zero-copy slot indexing
    std::int32_t page_table_num_rows = 0;        // rows in page_table (0 -> defaults to num_reqs)

    const std::int32_t* row_requests;       // [T] int32
    const std::int32_t* row_causal_limits;  // [T] int32 (visible compressed positions per row)

    // Output top-512 logical compressed positions per row (sorted ascending, -1 padded).
    std::int32_t* topk_indices_out;         // [T, 512] int32
    std::int64_t topk_row_stride;

    // Optional direct packed output (sorted ascending, 0 padded) + valid counts [T].
    std::int32_t* topk_positions_out;       // [T, 512] int32 or nullptr
    std::int64_t topk_pos_row_stride;
    std::int32_t* topk_counts_out;          // [T] int32 or nullptr

    // Optional Layer 20 candidate block outputs (sorted ascending, -1 padded, newest block pinned).
    std::int32_t* candidate_blocks_out;     // [T, max_cand_blocks] int32 or nullptr
    std::int64_t cand_row_stride;
    std::int32_t max_cand_blocks;           // 0 for plain mode, 1..2048 for candidate_source

    std::int32_t num_rows;                  // T
    std::int32_t max_visible_hint;          // upper bound on visible compressed positions (for split selection)

    // Optional TP-sharded 1/TP scan parameters (shard_count == 1 -> unsharded).
    std::int64_t tp_handle = 0;                   // > 0: launch fused TP split+exchange+merge
    std::int32_t shard_rank = 0;
    std::int32_t shard_count = 1;
    void* local_pos_entries_out = nullptr;        // [T, 512] select::Entry when shard_count > 1
    std::uint32_t* local_pos_counts_out = nullptr; // [T] uint32 when shard_count > 1
    void* local_blk_entries_out = nullptr;        // [T, max_cand_blocks] select::Entry when is_source & shard_count > 1
    std::uint32_t* local_blk_counts_out = nullptr; // [T] uint32 when is_source & shard_count > 1

    // Allow G=32 L2-tiled prefill super-batch path (set false on pure Decode/Verify
    // steps to avoid launching empty G=32 waves when no request has >= 32 consecutive tokens).
    bool allow_prefill_g32 = true;

    // Explicit max rows per request (e.g. 1 for decode, 4 for K=3 verify, 5 for K=4 verify;
    // 0 = auto-infer from num_rows/num_reqs). Eliminates (num_rows % 5) == 0 misclassification
    // on K=3 batches with B % 5 == 0 (B=65, 80, 100, 120).
    std::int32_t max_rows_per_req = 0;

    // Optional Hierarchical Page-Envelope coarse-to-fine pruning config.
    IndexerPageEnvelopeConfig envelope{};
};

inline std::int32_t resolve_mr5_max_group(const IndexerFullScanParams& params) {
    if (params.max_rows_per_req > 0) {
        return (params.max_rows_per_req >= 5) ? 5 : 4;
    }
    const std::int32_t T = params.num_rows;
    const std::int32_t R = params.num_reqs;
    if (R > 0) {
        const bool matches_r4 = (T == R * 4) || (R > 1 && T == (R - 1) * 4);
        const bool matches_r5 = (T == R * 5) || (R > 1 && T == (R - 1) * 5);
        if (matches_r4 && !matches_r5) {
            return 4;
        }
        if (matches_r5 && !matches_r4) {
            return 5;
        }
    }
    return ((T % 5) == 0) ? 5 : 4;
}

inline constexpr int kMaxMr5CondHandles = 16;

struct Mr5CondHandles {
    int count = 0;
    cudaGraphConditionalHandle handles[kMaxMr5CondHandles]{};
};

// Choose split-K factor without reading device memory.
std::int32_t choose_full_scan_splits(std::int32_t num_rows, std::int32_t max_visible_hint);

// Required scratch workspace bytes for (max_rows, max_visible_hint, max_cand_blocks).
// Strictly O(1) in context length (bounded across all max_visible_hint up to 1M+)
// and strictly non-decreasing in max_rows.
std::size_t indexer_full_scan_workspace_bytes(std::int32_t max_rows,
                                              std::int32_t max_visible_hint,
                                              std::int32_t max_cand_blocks);

// Pre-configure >48 KB dynamic shared-memory attributes for all full-scan variants on the
// current device when `stream` is not capturing a CUDA Graph.
void prepare_indexer_full_scan_smem_attrs(cudaStream_t stream);

// Launch SM90a full-scan (C2 plain or C1 candidate_source; 100% CUDA Graph capture-safe).
cudaError_t launch_indexer_full_scan(const IndexerFullScanParams& params,
                                     void* workspace,
                                     std::size_t workspace_bytes,
                                     cudaStream_t stream);

// Internal SM90a TMA 4-WG launchers (defined in indexer_full_scan_tma.cu).
void prepare_tma_full_scan_smem_attrs(cudaStream_t stream);

cudaError_t launch_tma_score_logits_r1(const IndexerFullScanParams& params,
                                       bool is_source,
                                       std::int32_t key_splits,
                                       float* pos_scores,
                                       std::int32_t pos_stride,
                                       float* blk_scores,
                                       std::int32_t blk_stride,
                                       cudaStream_t stream);

cudaError_t launch_tma_stream_r1(const IndexerFullScanParams& params,
                                 bool is_source,
                                 std::int32_t splits,
                                 std::int32_t pos_slot_stride,
                                 void* pos_entries,
                                 std::uint32_t* pos_counts,
                                 std::int32_t blk_slot_stride,
                                 void* blk_entries,
                                 std::uint32_t* blk_counts,
                                 cudaStream_t stream);

// Single-kernel last-split-CTA fused TMA 4-WG plain C2 full-scan + L2-coherent
// split-reduce + NVLink peer exchange + deterministic global top-512 merge (ZERO 2nd launch!).
// Requires !is_source, params.tp_handle > 0, splits <= 8 (splits * 512 <= 4096), num_rows <= 64.
cudaError_t launch_tma_stream_r1_tp_fused(const IndexerFullScanParams& params,
                                          std::int32_t splits,
                                          std::int32_t pos_slot_stride,
                                          void* pos_entries,
                                          std::uint32_t* pos_counts,
                                          cudaStream_t stream);

cudaError_t launch_fast_select_from_scores(const IndexerFullScanParams& params,
                                           bool is_source,
                                           const float* pos_scores,
                                           std::int32_t pos_stride,
                                           const float* blk_scores,
                                           std::int32_t blk_stride,
                                           cudaStream_t stream);

// Internal SM90a TMA 4-WG multi-row (R <= 5) Verify & Prefill launchers (indexer_full_scan_mr5.cu).
void prepare_tma_mr5_smem_attrs(cudaStream_t stream);

cudaError_t launch_build_row_groups(const std::int32_t* row_requests,
                                    const std::int32_t* row_causal_limits,
                                    std::int32_t num_rows,
                                    std::int32_t max_group_size,
                                    void* groups_out,
                                    std::uint32_t* group_count_out,
                                    cudaStream_t stream,
                                    std::int32_t max_dyn_splits = 1);

cudaError_t launch_tma_stream_mr5(const IndexerFullScanParams& params,
                                  bool is_source,
                                  const void* groups,
                                  const std::uint32_t* group_count,
                                  std::int32_t max_groups,
                                  std::int32_t splits,
                                  std::int32_t pos_slot_stride,
                                  void* pos_entries,
                                  std::uint32_t* pos_counts,
                                  std::int32_t blk_slot_stride,
                                  void* blk_entries,
                                  std::uint32_t* blk_counts,
                                  cudaStream_t stream,
                                  bool direct_blk = false,
                                  const std::uint32_t* dyn_splits_ptr = nullptr,
                                  std::int32_t dyn_max_ctas = 0);

// SM90a Prefill Super-Batch (G = 32) 2-Stage L2-Resident Score-Tiles + Fast Select
// (defined in indexer_full_scan_prefill.cu).
void prepare_tma_prefill_g32_smem_attrs(cudaStream_t stream);

cudaError_t launch_build_row_groups_dual(const std::int32_t* row_requests,
                                         const std::int32_t* row_causal_limits,
                                         std::int32_t num_rows,
                                         std::int32_t mr5_max_group_size,
                                         bool enable_g32,
                                         void* mr5_groups_out,
                                         std::uint32_t* mr5_group_count_out,
                                         void* g32_groups_out,
                                         std::uint32_t* g32_group_count_out,
                                         cudaStream_t stream,
                                         std::int32_t g32_min_partial = 17,
                                         std::int32_t max_g32_groups_cap = 0);

inline constexpr int kDefaultMinPartialG32 = 17;
inline constexpr int kMaxL2Waves = 256;
inline constexpr int kMaxPrefoldG32Groups = 8;
// Per-group pre-folded Q buffer layout (1024B aligned):
// 8 Q-groups * 16384 B (q) + 8 Q-groups * 2048 B (w2) + 1024 B (w2_inv[32] + pad) = 148,480 B.
inline constexpr std::size_t kPrefoldG32GroupBytes = 131072u + 16384u + 1024u;

// Per-wave descriptor for G=32 Prefill waves (48 bytes, 16B-aligned).
// Lets each G=32 wave carry its own tight pos_stride/blk_stride/fp16/prefold flags and
// exact dense row count (`wave_rows`) + slot metadata base (`meta_row_base`) so partial
// G=32 groups never waste L2 score buffer slots or selector CTAs!
struct alignas(16) G32WaveDesc {
    std::uint32_t g_start;          // first G=32 group index in this wave
    std::uint32_t g_count;          // number of G=32 groups in this wave
    std::uint32_t pos_stride;       // tight pos score stride (multiple of 64 elements)
    std::uint32_t blk_stride;       // tight blk score stride (multiple of 8 elements, or 0)
    std::uint32_t blk_offset_elems; // element offset (fp16 or fp32 elems) from score_ws to blk_scores (64-aligned)
    std::uint32_t max_useful_ks;    // max useful split-K for this wave
    std::uint32_t flags;            // bit 0: use_fp16_scores, bit 1: use_prefold_q
    std::uint32_t wave_rows;        // exact dense number of valid rows across g_count groups
    std::uint32_t meta_row_base;    // starting offset in slot_meta buffer for this wave's rows
    std::uint32_t pad0;
    std::uint32_t pad1;
    std::uint32_t pad2;
};

inline constexpr std::uint32_t kG32WaveFlagFp16 = 1u << 0;
inline constexpr std::uint32_t kG32WaveFlagPrefoldQ = 1u << 1;

// Device-computed dynamic context-bucketed L2 stride & wave execution plan.
// Recomputed on-GPU inside build_row_groups_l2_waves_kernel on EVERY call (including
// every CUDA Graph replay!) from actual clamped row_causal_limits so a 1M-captured graph
// automatically collapses to tight 16K/64K/128K/256K strides & waves with zero OOB risk.
struct alignas(16) L2WavePlan {
    std::uint32_t pos_stride;            // dynamic MR5 pos score stride (multiple of 64 elements)
    std::uint32_t blk_stride;            // dynamic MR5 blk score stride (multiple of 8 elements, or 0)
    std::uint32_t mr5_blk_offset_floats; // element offset (fp16 or fp32) from score_ws to MR5 blk_scores (64-aligned)
    std::uint32_t g32_blk_offset_floats; // legacy element offset for G32 blk_scores (64-aligned)
    std::uint32_t num_mr5_waves;         // actual active MR5 waves [0 .. host_max_mr5_waves]
    std::uint32_t g32_wave;              // legacy max G32 groups per wave
    std::uint32_t g32_num_waves;         // actual active G32 waves [0 .. host_max_g32_waves]
    std::uint32_t g32_max_useful_ks;     // legacy max useful split-K per G32 group
    std::uint32_t total_arrival_ctas;    // exact arriving CTAs across all active G32 + MR5 waves
    std::uint32_t mr5_use_fp16;          // 1 if MR5 score staging uses FP16 (pos_stride > 32768), else 0 (FP32)
    std::uint32_t pad1;
    std::uint32_t pad2;
};

cudaError_t launch_prefill_g32_wave(const IndexerFullScanParams& params,
                                    bool is_source,
                                    const void* groups,
                                    const std::uint32_t* group_count,
                                    std::int32_t g_start,
                                    std::int32_t g_wave,
                                    std::int32_t k_splits,
                                    float* pos_scores,
                                    std::int32_t pos_stride,
                                    float* blk_scores,
                                    std::int32_t blk_stride,
                                    bool to_local_arena,
                                    void* loc_pos_entries,
                                    std::uint32_t* loc_pos_counts,
                                    void* loc_blk_entries,
                                    std::uint32_t* loc_blk_counts,
                                    std::uint32_t* direct_blk_counts,
                                    cudaStream_t stream,
                                    std::int64_t tp_handle = 0,
                                    std::uint32_t total_arrival_ctas = 0,
                                    std::uint32_t bulk_sel_ctas = 0,
                                    const L2WavePlan* l2_plan = nullptr,
                                    std::int32_t g32_wave_idx = 0,
                                    std::int32_t g32_score_ctas = 0,
                                    const G32WaveDesc* g32_wave_descs = nullptr,
                                    void* q_prefold_buf = nullptr,
                                    bool use_fp16_scores = false,
                                    const void* slot_meta = nullptr);

// SM90a L2-Resident Multi-Row (R <= 5) Wave Builder + Pure-WGMMA Scorer + Fused Fast-Select & NVLink Bulk-Push
// (defined in indexer_full_scan_prefill.cu).
cudaError_t launch_build_row_groups_l2_waves(const std::int32_t* row_requests,
                                             const std::int32_t* row_causal_limits,
                                             std::int32_t num_rows,
                                             std::int32_t num_reqs,
                                             std::int32_t max_pages,
                                             std::int32_t rows_per_page,
                                             std::int32_t shard_count,
                                             bool is_source,
                                             std::int32_t mr5_max_group_size,
                                             bool enable_g32,
                                             std::size_t l2_avail_bytes,
                                             std::int32_t host_min_mr5_rw,
                                             std::int32_t host_max_mr5_rw,
                                             std::int32_t host_max_mr5_waves,
                                             std::int32_t host_min_g32_wave,
                                             std::int32_t host_max_g32_wave,
                                             std::int32_t host_max_g32_waves,
                                             std::uint32_t g32_sel_ctas,
                                             std::uint32_t mr5_sel_ctas,
                                             void* mr5_groups_out,       // uint4[num_rows]
                                             void* mr5_slot_meta_out,    // uint2[num_rows]
                                             void* wave_meta_out,        // uint4[kMaxL2Waves]
                                             std::uint32_t* wave_row_base_out,  // uint32[kMaxL2Waves]
                                             L2WavePlan* l2_plan_out,
                                             void* g32_groups_out,       // uint2[max(1, max_g32_groups_cap)]
                                             std::uint32_t* g32_group_count_out,
                                             cudaStream_t stream,
                                             Mr5CondHandles cond_handles = {},
                                             G32WaveDesc* g32_wave_descs_out = nullptr,
                                             bool enable_prefold_q = false,
                                             bool use_fp16_scores = false,
                                             std::int32_t g32_min_partial = kDefaultMinPartialG32,
                                             std::int32_t max_g32_groups_cap = 0,
                                             std::int32_t g32_bucket_mode = 1);

cudaError_t launch_mr5_l2_wave_bulk_push(const IndexerFullScanParams& params,
                                         bool is_source,
                                         bool has_row4,
                                         const void* mr5_groups,
                                         const void* mr5_slot_meta,
                                         const void* wave_meta,
                                         const std::uint32_t* wave_row_base,
                                         const L2WavePlan* l2_plan,
                                         std::int32_t wave_idx,
                                         std::int32_t score_ctas,
                                         std::uint32_t sel_ctas,
                                         float* score_ws,
                                         cudaStream_t stream,
                                         bool use_fp16_scores = false);

}  // namespace keel_deepseek_v41::indexer
