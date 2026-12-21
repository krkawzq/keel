#pragma once

#include "sparse_mla.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a {

struct ShadowKvInputs {
    const std::uint8_t* kv = nullptr;             // [total_rows, 512] FP8 or [total_rows, 1024] FP16 (64-row aligned/req)
    const float* scales = nullptr;                // [total_rows] FP32 per-row scale (unused when is_fp16=true)
    const std::uint32_t* req_offsets = nullptr;   // [request_count] uint32 flat row start per req (64-aligned)
    const std::uint32_t* req_lens = nullptr;      // [request_count] uint32 valid compressed rows per req
    std::uint32_t total_rows = 0;                 // Allocated rows in kv/scales (multiple of 64)
    bool dense_causal = false;                    // True when every query sees [0, (pos+1)/compress_ratio)
    bool is_fp16 = false;                         // True for [total_rows, 512] FP16 shadow (1024 B/row)
};

struct BuildShadowKvParams {
    const std::uint8_t* latent_base = nullptr;
    std::size_t latent_page_stride_bytes = 0;
    std::size_t latent_scale_offset_bytes = 0;
    std::uint32_t latent_num_pages = 0;

    const std::uint32_t* page_table = nullptr;
    std::size_t page_table_stride_elems = 0;
    const std::uint32_t* page_counts = nullptr;
    const context::QuerySpan* query_spans = nullptr;
    const std::uint32_t* committed_tokens = nullptr;
    std::uint32_t num_requests = 0;
    std::uint32_t tokens_per_page = 64;
    std::uint32_t compress_ratio = 2;

    std::uint8_t* shadow_kv = nullptr;            // [cap_rows, 512] FP8 or [cap_rows, 1024] FP16
    float* shadow_scales = nullptr;               // [cap_rows] (FP8 only)
    std::uint32_t* req_offsets = nullptr;         // [num_requests]
    std::uint32_t* req_lens = nullptr;            // [num_requests]
    std::uint32_t cap_rows = 0;
    bool is_fp16 = false;
};

// Pre-decode B1 NVFP4 paged KV cache into L2-hot flat FP8 E4M3 shadow KV once per KV source.
cudaError_t launch_build_fp8_shadow_kv(const BuildShadowKvParams& params, cudaStream_t stream);

// Launch Flat FP8 Shadow SparseMLA (RowsFp8Shadow or DenseCausalBm64Fp8Shadow).
// Returns cudaErrorNotSupported if the configuration is not eligible (caller falls back to RowsS16).
cudaError_t launch_sparse_mla_fp8_shadow(
    int tp,
    std::uint32_t cap,
    const SparseMlaInputs& inputs,
    const SparseMlaOutputs& outputs,
    const ShadowKvInputs& shadow,
    void* workspace,
    std::size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl);

// Workspace bytes needed by RowsFp8Shadow (union scratch for sparse mode; 0 for dense causal).
std::size_t sparse_mla_shadow_workspace_bytes(int tp, bool dense_causal);

// Per-index-group pre-gathered flat FP16 Shadow KV for Decode/Verify.
struct GatherDecodeShadowParams {
    const std::uint8_t* latent_base = nullptr;
    std::size_t latent_page_stride_bytes = 0;
    std::size_t latent_scale_offset_bytes = 0;
    std::uint32_t latent_num_pages = 0;

    const std::uint32_t* page_table = nullptr;
    std::size_t page_table_stride_elems = 0;
    std::uint32_t page_table_num_rows = 0;
    const std::int32_t* page_table_slot_ids = nullptr;
    const std::uint32_t* page_counts = nullptr;
    const std::uint32_t* committed_tokens = nullptr;
    const context::QuerySpan* query_spans = nullptr;
    const std::uint32_t* topk_positions = nullptr;
    std::size_t topk_pos_stride = 0;
    const std::uint32_t* topk_counts = nullptr;
    const std::uint32_t* device_rows = nullptr;
    const std::uint32_t* device_requests = nullptr;
    std::uint32_t cap_rows = 0;
    std::uint32_t num_requests = 0;
    std::uint32_t tokens_per_page = 64;
    std::uint32_t compress_ratio = 2;

    std::uint8_t* shadow_kv = nullptr;       // [num_requests * max_u, 1024] FP16
    std::int32_t* union_counts = nullptr;    // [num_requests] int32 (-1 on overflow > max_u)
    std::uint8_t* union_masks = nullptr;     // [num_requests * max_u] uint8 (5-bit mask)
    std::uint32_t max_u = 1280;              // Per-request capacity (multiple of 64)
};

struct DecodeShadowKvInputs {
    const std::uint8_t* kv = nullptr;           // [cap_reqs * max_u, 1024] FP16
    const std::int32_t* union_counts = nullptr; // [cap_reqs] int32 (-1 -> native NVFP4 fallback)
    const std::uint8_t* union_masks = nullptr;  // [cap_reqs * max_u] uint8
    std::uint32_t total_rows = 0;               // cap_reqs * max_u
    std::uint32_t max_u = 1280;                 // multiple of 64
    void* split_workspace = nullptr;            // FP32 partials for splits > 1 (or union fallback)
    std::size_t split_workspace_bytes = 0;
    std::int32_t splits = 1;                    // 1 = fused; 2..16 = Split-KV (2/4/8 = DSMEM cluster for HG=2)
    std::int32_t head_groups = 1;               // 1 = H16 (1 CTA/req), 2 = H8 (2 CTAs/req, 0 o_part / cluster)
    std::int32_t max_rows_per_req = 5;          // max active rows per request (1..6)
};

cudaError_t launch_gather_topk_union_nvfp4_to_fp16(
    const GatherDecodeShadowParams& params, cudaStream_t stream);

std::size_t decode_mla_shadow_split_workspace_bytes(
    int tp, std::uint32_t max_rows, std::int32_t splits);

cudaError_t launch_sparse_mla_decode_shadow(
    int tp,
    std::uint32_t cap,
    const SparseMlaInputs& inputs,
    const SparseMlaOutputs& outputs,
    const DecodeShadowKvInputs& shadow,
    void* union_workspace,
    std::size_t union_workspace_bytes,
    cudaStream_t stream,
    bool pdl);

}  // namespace deepseek_v41::kernels::sm90a
