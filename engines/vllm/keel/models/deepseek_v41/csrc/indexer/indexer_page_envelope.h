#pragma once

// Host interface for Hierarchical Page-Envelope coarse-to-fine pruning
// (Prefill P2 + Decode/Verify D3) for the SM90a Lightning Indexer.
//
// Each physical KV page `p` (rows_per_page = 64 for C1 L20, 32 for C2 L2/8/14)
// stores an independent workspace-resident envelope without altering the shared
// Keel `index_k` pool layout:
//   - env_data:   [num_pages, 256] uint8  (E4M3FN bits: [0..127]=mid_q, [128..255]=rad_q)
//   - env_scales: [num_pages, 2]   float  ([0]=mid_scale, [1]=rad_scale)
//   - env_valid:  [num_pages]      uint8  (1 iff full page envelope is up to date; 0 -> never prune)
//
// Invariant for every valid page (`env_valid[p] == 1`), every row `j` in page `p`,
// and every channel `d in [0..128)`:
//   mid_dq[d] - rad_dq[d] <= k_j[d] <= mid_dq[d] + rad_dq[d]
// where `rad_q` is rounded strictly upward in E4M3FN. Therefore:
//   - Mode 1 (`kEnvelopeModeStrict`): alpha = 1.0 + exact seed threshold -> 100% lossless pruning.
//   - Mode 2 (`kEnvelopeModeTopM`):   alpha (default 0.25) + top-M surviving pages
//     (always preserving newest local pages and every `env_valid == 0` page).

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace keel_deepseek_v41::indexer {

struct IndexerFullScanParams;

inline constexpr std::int32_t kEnvelopeModeOff = 0;
inline constexpr std::int32_t kEnvelopeModeStrict = 1;
inline constexpr std::int32_t kEnvelopeModeTopM = 2;

struct IndexerPageEnvelopeConfig {
    const std::uint8_t* env_data = nullptr;     // [num_pages, 256] uint8 (E4M3 mid + rad)
    const float* env_scales = nullptr;          // [num_pages, 2] float32
    const std::uint8_t* env_valid = nullptr;    // [num_pages] uint8 (0=invalid/partial, 1=valid)
    std::int32_t env_num_pages = 0;

    std::int32_t mode = kEnvelopeModeOff;       // 0=off, 1=strict lossless, 2=topm coarse-to-fine
    std::int32_t min_visible = 131072;          // minimum visible compressed rows to activate
    float keep_ratio = 0.20f;                   // fraction of shard pages kept in topm mode
    float alpha = 0.25f;                        // radius weight in topm mode (forced 1.0 in strict)
    std::int32_t min_keep_pages = 256;          // floor on surviving pages per shard in topm mode
    std::int32_t local_keep_pages = 8;          // newest logical pages always kept unpruned
};

struct IndexerEnvelopeUpdateParams {
    const std::uint8_t* k_cache;
    std::int64_t k_page_stride_bytes;
    std::int64_t num_pages;
    std::int32_t rows_per_page;

    const std::int64_t* slot_mapping_i64;
    const std::int32_t* slot_mapping_i32;
    bool slot_is_i64;
    std::int32_t num_tokens;

    std::uint8_t* env_data;      // [num_pages, 256] uint8
    float* env_scales;           // [num_pages, 2] float
    std::uint8_t* env_valid;     // [num_pages] uint8
};

struct IndexerEnvelopeRebuildParams {
    const std::uint8_t* k_cache;
    std::int64_t k_page_stride_bytes;
    std::int64_t num_pages;
    std::int32_t rows_per_page;

    const std::int32_t* page_ids;   // [num_page_ids] int32 (optional: if nullptr, scan [0..num_pages))
    std::int32_t num_page_ids;
    bool only_invalid;              // true: only build pages with env_valid[p] == 0

    std::uint8_t* env_data;
    float* env_scales;
    std::uint8_t* env_valid;
};

// Invalidate `env_valid[page] = 0` for all pages touched by `slot_mapping` (before/during write).
cudaError_t launch_invalidate_index_k_page_envelopes(const IndexerEnvelopeUpdateParams& params,
                                                     cudaStream_t stream);

// Build exact post-MXFP4 `(mid_e4m3, rad_e4m3, mid_scale, rad_scale)` and set `env_valid[page] = 1`
// for every page whose closing row (`in_page == rows_per_page - 1`) appears in `slot_mapping`.
cudaError_t launch_update_index_k_page_envelopes(const IndexerEnvelopeUpdateParams& params,
                                                 cudaStream_t stream);

// Batch-rebuild page envelopes directly from `index_k_cache` (used after P->D handoff / restore).
cudaError_t launch_rebuild_index_k_page_envelopes(const IndexerEnvelopeRebuildParams& params,
                                                  cudaStream_t stream);

// Pre-configure >48 KB dynamic shared-memory attributes for Page-Envelope scan kernels.
void prepare_page_envelope_smem_attrs(cudaStream_t stream);

// Try running two-stage Page-Envelope coarse-to-fine scan for `params`.
// Sets `*handled = true` when envelope pruning executed; otherwise `*handled = false` and
// the caller proceeds with standard full-scan.
cudaError_t try_launch_indexer_full_scan_with_envelope(const IndexerFullScanParams& params,
                                                       void* workspace,
                                                       std::size_t workspace_bytes,
                                                       cudaStream_t stream,
                                                       bool* handled);

}  // namespace keel_deepseek_v41::indexer
