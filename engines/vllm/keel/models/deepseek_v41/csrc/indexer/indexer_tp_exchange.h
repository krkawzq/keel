#pragma once

// SM90a NVLink Peer-Memory Top-K Exchange & Deterministic Merge for TP-Sharded 1/TP Lightning Indexer.
//
// Each TP rank scans 1/TP of the context (or 1/TP of Layer 20's 2048 candidate blocks),
// writes its local top-512 (4 KiB/row) [and Layer 20 local top-2048 blocks (16 KiB/row)]
// into its symmetric arena, pushes via vectorized uint4 NVLink stores to all TP peers,
// and deterministically merges to bit-exact TP=1 parity in a single CUDA kernel launch.
//
// 100% CUDA Graph capture-safe and side-stream overlap safe (zero NCCL / zero host syncs).

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace keel_deepseek_v41::indexer {

inline constexpr int kIndexerTpMaxRanks = 8;
inline constexpr int kIndexerTpTopK = 512;
inline constexpr int kIndexerTpMaxCand = 2048;
inline constexpr std::uint32_t kIndexerTpLocalArenaReadyFlag = 0x40000000u;

struct IndexerTpArenaPointers {
    void* local_pos_entries = nullptr;            // [row_cap, 512] select::Entry
    std::uint32_t* local_pos_counts = nullptr;    // [row_cap]
    void* local_blk_entries = nullptr;            // [row_cap, 2048] select::Entry
    std::uint32_t* local_blk_counts = nullptr;    // [row_cap]
    std::int32_t rank = 0;
    std::int32_t tp_size = 1;
    std::int32_t row_capacity = 0;
};

// Create an opaque TP exchange channel on the current CUDA device. Returns handle >= 0.
std::int64_t indexer_tp_create(int rank, int tp_size, int row_capacity, std::string& error_out);

// Return byte length of one rank's serialized IPC/UVA blob.
std::size_t indexer_tp_blob_bytes();

// Export this rank's blob into `blob_out` (must have at least indexer_tp_blob_bytes()).
bool indexer_tp_export_blob(std::int64_t handle, std::uint8_t* blob_out, std::string& error_out);

// Import concatenated blobs `[tp_size * indexer_tp_blob_bytes()]` and open peer mappings.
bool indexer_tp_import_blobs(std::int64_t handle,
                             const std::uint8_t* all_blobs,
                             std::size_t total_bytes,
                             std::string& error_out);

// Close peer mappings and free device arena.
void indexer_tp_close(std::int64_t handle);

// Query local staging pointers inside the arena (zero dynamic allocation during CUDA Graph capture).
bool indexer_tp_get_local_ptrs(std::int64_t handle, IndexerTpArenaPointers& out);

// Launch single-kernel NVLink push + spin-wait + deterministic exact top-K merge.
// Reads from the arena's local_pos_entries/local_pos_counts (and local_blk_* when is_source).
cudaError_t launch_indexer_tp_exchange_merge(std::int64_t handle,
                                             std::int32_t num_rows,
                                             bool is_source,
                                             std::int32_t max_cand_blocks,
                                             std::int32_t* topk_indices_out,
                                             std::int64_t topk_row_stride,
                                             std::int32_t* candidate_blocks_out,
                                             std::int64_t cand_row_stride,
                                             std::int32_t* topk_positions_out,
                                             std::int64_t topk_pos_row_stride,
                                             std::int32_t* topk_counts_out,
                                             cudaStream_t stream);

// Launch FUSED split-merge + NVLink push + spin-wait + global deterministic exact top-K merge
// in ONE single CUDA kernel (eliminates separate full_scan_split_merge / rescore_split_merge!).
// Requires total local split entries per row <= 16384 for both pos and (when is_source) blk.
cudaError_t launch_indexer_tp_split_exchange_merge(std::int64_t handle,
                                                   const void* pos_split_entries,
                                                   const std::uint32_t* pos_split_counts,
                                                   std::int32_t pos_slot_stride,
                                                   const void* blk_split_entries,
                                                   const std::uint32_t* blk_split_counts,
                                                   std::int32_t blk_slot_stride,
                                                   std::int32_t splits,
                                                   std::int32_t num_rows,
                                                   bool is_source,
                                                   std::int32_t max_cand_blocks,
                                                   std::int32_t* topk_indices_out,
                                                   std::int64_t topk_row_stride,
                                                   std::int32_t* candidate_blocks_out,
                                                   std::int64_t cand_row_stride,
                                                   std::int32_t* topk_positions_out,
                                                   std::int64_t topk_pos_row_stride,
                                                   std::int32_t* topk_counts_out,
                                                   cudaStream_t stream,
                                                   const std::uint32_t* dyn_splits_ptr = nullptr,
                                                   std::int32_t max_blk_total_override = 0);

// Launch Stage B high-occupancy local merge after a bulk NVLink push (e.g. rescore_4wg_tp_push / L2 MR5).
cudaError_t launch_indexer_tp_bulk_merge_pos(std::int64_t handle,
                                             std::int32_t num_rows,
                                             std::int32_t* topk_indices_out,
                                             std::int64_t topk_row_stride,
                                             std::int32_t* topk_positions_out,
                                             std::int64_t topk_pos_row_stride,
                                             std::int32_t* topk_counts_out,
                                             cudaStream_t stream);

// Launch FUSED Stage B local Pos + Layer-20 Blk merge in ONE single kernel launch after a bulk NVLink push.
cudaError_t launch_indexer_tp_bulk_merge_pos_blk(std::int64_t handle,
                                                 std::int32_t num_rows,
                                                 std::int32_t max_cand_blocks,
                                                 std::int32_t* topk_indices_out,
                                                 std::int64_t topk_row_stride,
                                                 std::int32_t* candidate_blocks_out,
                                                 std::int64_t cand_row_stride,
                                                 std::int32_t* topk_positions_out,
                                                 std::int64_t topk_pos_row_stride,
                                                 std::int32_t* topk_counts_out,
                                                 cudaStream_t stream);

// Standalone local deterministic merge over pre-gathered `[tp_size, num_rows, stride]` entries
// (fallback when NVLink peer exchange is unavailable, and direct unit-test helper).
cudaError_t launch_indexer_merge_gathered_entries(const void* gathered_pos_entries,
                                                  const std::uint32_t* gathered_pos_counts,
                                                  std::int32_t pos_stride,
                                                  const void* gathered_blk_entries,
                                                  const std::uint32_t* gathered_blk_counts,
                                                  std::int32_t blk_stride,
                                                  std::int32_t tp_size,
                                                  std::int32_t num_rows,
                                                  std::int32_t max_cand_blocks,
                                                  std::int32_t* topk_indices_out,
                                                  std::int64_t topk_row_stride,
                                                  std::int32_t* candidate_blocks_out,
                                                  std::int64_t cand_row_stride,
                                                  std::int32_t* topk_positions_out,
                                                  std::int64_t topk_pos_row_stride,
                                                  std::int32_t* topk_counts_out,
                                                  cudaStream_t stream);

}  // namespace keel_deepseek_v41::indexer
