#pragma once

#include <c10/util/Optional.h>
#include <torch/types.h>

#include <cstddef>
#include <cstdint>
#include <tuple>

namespace keel_deepseek_v41 {

// ---------------------------------------------------------------------------
// FusedSpec Engram Zero-Copy GPU -> CPU Handoff ABI (B <= 8, vw <= 6)
// ---------------------------------------------------------------------------

inline constexpr std::int32_t kFusedEngramMaxReqs = 8;
inline constexpr std::int32_t kFusedEngramMaxVw = 6;
inline constexpr std::int32_t kFusedEngramLookbackDepth = 3;
inline constexpr std::int32_t kFusedEngramSlotBytes = 384;

// Ready-flag bit encoding shared between CPU Record272Store and GPU wait/dequant/commit
// kernels. Sequence numbers occupy bits [30:0] (1..0x7FFFFFFD); bit 31 flags error/abort
// so waiting GPU kernels unblock immediately without consuming stale rows or mask.
inline constexpr std::uint32_t kEngramReadyFlagErrorBit = 0x80000000u;
inline constexpr std::uint32_t kEngramReadyFlagSeqMask = 0x7FFFFFFFu;

// Cacheline-aligned zero-copy handoff slot written by GPU
// `publish_fused_engram_handoff_kernel` and polled by CPU `Record272Store::async_thread`.
// Active payload is 332 bytes, padded to 384 bytes (6 x 64B cachelines) so adjacent
// ring slots never false-share a cache line across Depth-2 overlap.
struct alignas(64) FusedEngramHandoff {
    std::uint32_t seq;
    std::int32_t num_reqs;
    std::int32_t vw;
    std::int32_t tokens[kFusedEngramMaxReqs * kFusedEngramMaxVw];
    std::int32_t lookback[kFusedEngramMaxReqs * kFusedEngramLookbackDepth];
    std::int32_t positions[kFusedEngramMaxReqs];
    std::uint32_t _pad[13];
};
static_assert(sizeof(FusedEngramHandoff) == kFusedEngramSlotBytes, "FusedEngramHandoff size mismatch");
static_assert(offsetof(FusedEngramHandoff, seq) == 0, "FusedEngramHandoff::seq offset mismatch");
static_assert(offsetof(FusedEngramHandoff, num_reqs) == 4, "FusedEngramHandoff::num_reqs offset mismatch");
static_assert(offsetof(FusedEngramHandoff, vw) == 8, "FusedEngramHandoff::vw offset mismatch");
static_assert(offsetof(FusedEngramHandoff, tokens) == 12, "FusedEngramHandoff::tokens offset mismatch");
static_assert(offsetof(FusedEngramHandoff, lookback) == 204, "FusedEngramHandoff::lookback offset mismatch");
static_assert(offsetof(FusedEngramHandoff, positions) == 300, "FusedEngramHandoff::positions offset mismatch");

// ---------------------------------------------------------------------------
// No-GIL C++ Record272 Direct SHM Lookup + Async Background Worker
// ---------------------------------------------------------------------------

std::int64_t engram_record272_create(
    const at::Tensor& layer_ids,
    const at::Tensor& num_embeddings,
    std::int64_t max_ngram_size,
    std::int64_t n_heads,
    std::int64_t head_dim,
    std::int64_t pad_compressed_id,
    const at::Tensor& source_lut,
    const at::Tensor& dead_tokens_oob,
    const at::Tensor& multipliers,
    const at::Tensor& primes,
    const at::Tensor& offsets,
    const at::Tensor& table_ptrs,
    const at::Tensor& table_byte_lens,
    std::int64_t num_threads);

void engram_record272_close(std::int64_t handle);

// Synchronous no-GIL hash + 264-byte Record272 gather into caller-provided
// (optionally pinned) uint8 `out_rows` and optional bool/uint8 `out_mask`.
// When `layer_idx < 0`, gathers all layers into `[L, T_cap, C, 264]`.
// When `layer_idx >= 0`, gathers only `layer_idx` into `[T_cap, C, 264]` or `[L, T_cap, C, 264]`.
std::int64_t engram_record272_gather_into_pinned(
    std::int64_t handle,
    const at::Tensor& query_starts,
    const at::Tensor& positions,
    const at::Tensor& lookback_tokens,
    const at::Tensor& tokens,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    std::int64_t layer_idx);

// Asynchronous no-GIL background submit for Layer-0 window hiding:
// - Copies lightweight token/metadata inputs (or waits on `cuda_d2h_event_ptr`
//   if tokens are being asynchronously D2H'd from GPU SPEC_DRAFT).
// - Gathers Layer 0 (lid=1) + mask first, release-stores `ready_flags[0] = target_seq`.
// - Then gathers remaining layers (lid=14, ...), release-storing `ready_flags[l] = target_seq`.
// Returns immediately with a monotonic job_id.
std::int64_t engram_record272_submit_async(
    std::int64_t handle,
    const at::Tensor& query_starts,
    const at::Tensor& positions,
    const at::Tensor& lookback_tokens,
    const at::Tensor& tokens,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    const at::Tensor& ready_flags,
    std::int64_t target_seq,
    std::int64_t cuda_d2h_event_ptr);

// Fused single-request async Record272 submission: combines lane event sync,
// optional draft-token D2H copy + event record, previous job/reader staging
// synchronization, target_seq/num_active publication, and worker enqueue in
// one native call.
std::int64_t engram_record272_submit_b1_async(
    std::int64_t handle,
    std::int64_t pos0,
    std::int64_t width,
    std::int64_t n_active,
    std::int64_t anchor_token,
    torch::IntArrayRef lookback_tokens,
    const c10::optional<at::Tensor>& draft_tokens_ws,
    std::int64_t draft_slot,
    torch::IntArrayRef host_tokens,
    const at::Tensor& tokens_d2h_pin,
    std::int64_t lane,
    std::int64_t d2h_event_ptr,
    std::int64_t reads_done_event_ptr,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    const at::Tensor& ready_flags,
    const at::Tensor& target_seq_pin,
    const at::Tensor& num_active_pin,
    std::int64_t target_seq,
    std::int64_t prev_job_id);

// Wait for an async job (or the latest submitted job when job_id <= 0) to complete.
// Re-throws any background error that occurred during the job.
void engram_record272_wait_async(std::int64_t handle, std::int64_t job_id);

// Submit a fused-graph zero-copy handoff job to `Record272Store::async_thread`.
// The worker polls `handoff_slab_pin[target_seq % num_slots].seq >= target_seq`
// (with `abort_flag`, store abort epoch, shutdown, and timeout_ms deadlock guards),
// then immediately gathers layer 0 (lid=1) -> release-stores `ready_flags[0] = target_seq`
// -> gathers remaining layers (lid=14, ...) -> release-stores `ready_flags[l] = target_seq`.
std::int64_t engram_record272_submit_fused_handoff(
    std::int64_t handle,
    const at::Tensor& handoff_slab_pin,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    const at::Tensor& ready_flags,
    std::int64_t target_seq,
    std::int64_t num_slots = 2,
    const c10::optional<at::Tensor>& abort_flag = c10::nullopt,
    std::int64_t timeout_ms = 30000);

// Atomically bump the store's fused-handoff abort epoch so any spinning or queued
// fused-handoff job exits immediately and unblocks waiting GPU ready_flags.
std::int64_t engram_record272_abort_fused(std::int64_t handle);

// Single-CTA CUDA-Graph-safe publisher executed right after SpecDraft inside
// the single FusedSpec CUDA Graph. Reads device-side slots/anchors/drafts/lookback/pos,
// writes `FusedEngramHandoff` to `handoff_slab_pin[seq % num_slots]`, issues a system
// fence, and release-stores `seq` so CPU `Record272Store::async_thread` wakes immediately.
// No-op when `*target_seq_dev == 0` (graph capture/warmup safe).
void engram_publish_fused_handoff(
    const at::Tensor& req_slot_ids,
    const at::Tensor& device_req_count,
    const at::Tensor& anchors,
    const at::Tensor& draft_tokens,
    const at::Tensor& ws_engram_lookback,
    const at::Tensor& resolved_pos,
    const at::Tensor& target_seq_dev,
    const at::Tensor& handoff_slab_pin,
    std::int64_t verify_width,
    std::int64_t num_slots = 2,
    std::int64_t vocab_size = 0,
    bool anchors_by_slot = false,
    bool drafts_by_slot = false,
    const c10::optional<at::Tensor>& gather_flags = c10::nullopt,
    const c10::optional<at::Tensor>& ws_draft_ve = c10::nullopt,
    const c10::optional<at::Tensor>& out_num_active_dev = c10::nullopt);

// Single-CTA zero-event Record272 token assembly directly into mapped pinned host memory.
// Writes `out_tokens_pin[b, 0] = first_tokens_pin[b]` and
// `out_tokens_pin[b, 1 + k] = draft_tokens_ws[req_slot_ids[b], k]` for `k in [0, spec_width)`,
// then issues `__threadfence_system()` and a system-scope release store to `ready_seq_pin[0] = seq`.
void engram_gather_rec272_tokens_to_pinned(
    const at::Tensor& first_tokens_pin,
    const at::Tensor& draft_tokens_ws,
    const at::Tensor& req_slot_ids,
    const at::Tensor& out_tokens_pin,
    const c10::optional<at::Tensor>& ready_seq_pin = c10::nullopt,
    std::int64_t seq = 0,
    std::int64_t num_reqs = -1,
    std::int64_t spec_width = -1,
    std::int64_t record_event_ptr = 0);

// Single-CTA mixed host+draft and ragged Record272 token assembly directly into
// host-mapped pinned memory. Caller pre-fills host rows and column-0 anchor tokens
// in `out_tokens_pin`; this kernel fills draft tail columns (`col >= 1`) for rows
// where `row_is_draft_pin[b] != 0`, then fences system memory and optionally
// release-stores `seq` to `ready_seq_pin[0]`.
void engram_gather_rec272_tokens_mixed_to_pinned(
    const at::Tensor& draft_tokens_ws,
    const at::Tensor& req_slot_ids,
    const at::Tensor& row_is_draft_pin,
    const c10::optional<at::Tensor>& qstarts_pin,
    const at::Tensor& out_tokens_pin,
    const c10::optional<at::Tensor>& ready_seq_pin = c10::nullopt,
    std::int64_t seq = 0,
    std::int64_t num_reqs = -1,
    std::int64_t max_qlen = -1,
    std::int64_t max_draft_cols = -1);

// Single-launch zero-copy dequantization + mask copy + pad-row zeroing from
// strided pinned Record272 staging `[L_pin, T_cap, C, 264]` directly into CUDA
// static graph buffers `[L_dst, bucket_rows, C*head_dim]` and `[bucket_rows]`.
void engram_stage_record272_pinned_into_static(
    const at::Tensor& rows_pin,
    const c10::optional<at::Tensor>& mask_pin,
    const at::Tensor& static_rows,
    const c10::optional<at::Tensor>& static_mask,
    std::int64_t n_rows,
    std::int64_t head_dim);

// ---------------------------------------------------------------------------
// SM90a Fused CUDA Engram Kernels (Zero-Div Dequant, Pinned Wait+Dequant, WKV)
// ---------------------------------------------------------------------------

// Fast zero-division warp-per-head FP8 E4M3 + UE8M0 -> BF16 dequantization.
// Supports both GPU device `packed` and CUDA-mapped pinned host `packed` tensors,
// optional GPU `row_indices` gather, preallocated `out`, `pad_rows`, and `layer_idx`.
at::Tensor engram_dequant_fp8_e8m0_to_bf16_fast(
    const at::Tensor& packed,
    std::int64_t head_dim,
    const c10::optional<at::Tensor>& row_indices,
    const c10::optional<at::Tensor>& out,
    std::int64_t pad_rows,
    std::int64_t layer_idx);

// CUDA-Graph-safe Layer-0 hiding wait + zero-copy pinned-memory dequantization:
// 1. Waits (1-thread sys-acquire poll with nanosleep backoff) until
//    `ready_flags_pin[layer_idx] >= *target_seq_dev` (no-op when *target_seq_dev == 0).
// 2. Dequantizes `packed_pin[layer_idx, :*num_active_dev]` directly over PCIe/C2C into
//    `out_rows[layer_idx]` (zeroing trailing pad rows) and copies `mask_pin` -> `out_mask`.
void engram_wait_and_dequant_pinned(
    const at::Tensor& packed_pin,
    const c10::optional<at::Tensor>& mask_pin,
    const at::Tensor& ready_flags_pin,
    const at::Tensor& target_seq_dev,
    const at::Tensor& num_active_dev,
    const at::Tensor& out_rows,
    const c10::optional<at::Tensor>& out_mask,
    std::int64_t head_dim,
    std::int64_t layer_idx,
    const c10::optional<at::Tensor>& row_map = c10::nullopt,
    const c10::optional<at::Tensor>& gather_flags = c10::nullopt);

// Zero-overhead 1-call static staging from host SHM (pinned or unpinned memfd mmap):
// Copies contiguous slice [s0 : s0 + n_rows] into caller's pinned ring scratch (skipping
// memcpy when `staging_is_pinned` and contiguous), then emits a single fused dequant+mask
// kernel (zero-copy direct pinned read for n_rows <= 16, or true-pinned async H2D + dequant
// for n_rows > 16), eliminating pageable cudaMemcpy stalls and Python dispatch overhead.
void engram_stage_static_from_host(
    const at::Tensor& staging_u8,
    std::int64_t rows_offset,
    std::int64_t mask_offset,
    std::int64_t num_layers_src,
    std::int64_t num_tokens_src,
    std::int64_t n_cols,
    std::int64_t head_dim,
    std::int64_t s0,
    std::int64_t n_rows,
    const at::Tensor& static_rows,
    const c10::optional<at::Tensor>& static_mask,
    const at::Tensor& pin_rows_scratch,
    const at::Tensor& pin_mask_scratch,
    const at::Tensor& dev_packed_scratch,
    std::int64_t single_layer_idx,
    bool staging_is_pinned,
    std::int64_t h2d_stream_ptr,
    std::int64_t main_stream_ptr,
    std::int64_t reuse_ev_ptr,
    std::int64_t done_ev_ptr,
    std::int64_t slot_ev_ptr,
    bool slot_used);

// Dedicated SM90a streaming-load (ld.global.cs) FP8 W8A16 GEMV for Engram `wkv`
// (K=6144 -> N=25600, 32x32 UE8M0 or 128x128 FP32 scales) with optional `max_ctas`
// cap to avoid L2/SM contention and TP rank skew during Layer 0 / Layers 2..13 overlap.
at::Tensor engram_wkv_fp8_gemv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& out,
    std::int64_t max_ctas);

// Pre-configure dynamic SMEM attributes for all SM90a `engram_wkv_fp8` templates
// before CUDA Graph capture (ensuring zero cudaFuncSetAttribute inside capture).
void engram_wkv_prepare();

// Hopper SM90a WGMMA FP8xFP8 linear for Engram `wkv` (K=6144 -> N=25600, 32x32 UE8M0,
// prealigned K128 transposed FP32, or 128x128 FP32 weight scales). Halves HBM3e weight
// traffic vs cuBLAS BF16 (157 MB vs 315 MB per layer = 315 MB saved per step!) and runs
// at Hopper Tensor Core roofline (`ACT_BLK128=true` for K128 prealigned / blk128 weights).
at::Tensor engram_wkv_fp8_linear(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& out,
    std::int64_t max_ctas);

// Direct Record272 packed FP8+UE8M0 -> 1x128 FP8 E4M3 + FP32 scale conversion.
// Eliminates the redundant Prefill FP8 -> BF16 -> FP8 round-trip (~402 MB VRAM & ~805 MB HBM).
std::tuple<at::Tensor, at::Tensor> engram_packed_to_fp8_k128(
    const at::Tensor& packed,
    std::int64_t head_dim,
    const c10::optional<at::Tensor>& row_indices,
    std::int64_t layer_idx);

// Hopper SM90a WGMMA FP8xFP8 linear consuming pre-quantized 1x128 FP8 activations directly
// (from `engram_packed_to_fp8_k128`), skipping activation quantization completely.
at::Tensor engram_wkv_fp8_linear_prequant(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scales,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& out,
    std::int64_t max_ctas);

}  // namespace keel_deepseek_v41
