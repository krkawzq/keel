#pragma once

// Device kernels for building and invalidating exact post-MXFP4 Page-Envelopes.
// Included by `indexer_mxfp4_quant.cu` so no extra CMakeLists.txt source entry is required.

#include "indexer/indexer_fold_table.cuh"
#include "indexer/indexer_page_envelope.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace keel_deepseek_v41::indexer {
namespace env_build {

inline constexpr int kEnvHeadDim = 128;

__device__ __forceinline__ float e2m1_code_to_float(std::uint32_t code) {
    // E2M1 magnitude LUT: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    const std::uint32_t mag = code & 7u;
    float v;
    switch (mag) {
        case 0u: v = 0.0f; break;
        case 1u: v = 0.5f; break;
        case 2u: v = 1.0f; break;
        case 3u: v = 1.5f; break;
        case 4u: v = 2.0f; break;
        case 5u: v = 3.0f; break;
        case 6u: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float env_ue8m0_to_float(std::uint32_t e) {
    return (e == 0u) ? 0.0f : __uint_as_float(e << 23);
}

__device__ __forceinline__ float env_decode_e4m3(std::uint8_t code) {
    const std::uint32_t sign = code & 0x80u;
    const std::uint32_t exp = (code >> 3) & 0xfu;
    const std::uint32_t mant = code & 0x7u;
    float v;
    if (exp == 0u) {
        v = static_cast<float>(mant) * 0.001953125f;  // mant * 2^-9
    } else {
        v = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -v : v;
}

__device__ __forceinline__ std::uint8_t env_f32_to_e4m3_rn(float x) {
    std::uint16_t packed = 0u;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(x));
    std::uint8_t c = static_cast<std::uint8_t>(packed & 0xffu);
    if ((c & 0x7fu) == 0u) c = 0u;  // canonicalize -0.0 to +0.0
    return c;
}

// Round x >= 0 strictly UP to the smallest representable E4M3FN value >= x (in [0, 448]).
__device__ __forceinline__ std::uint8_t env_f32_to_e4m3_ceil_pos(float x) {
    if (!(x == x)) return 0x7eu;
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7eu;
    std::uint16_t packed = 0u;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(x));
    std::uint8_t code = static_cast<std::uint8_t>(packed & 0x7fu);
    if (code >= 0x7eu) return 0x7eu;
    const float dq = env_decode_e4m3(code);
    if (dq < x) ++code;
    return (code > 0x7eu) ? 0x7eu : code;
}

// Quantize rad >= 0 to the smallest E4M3FN code whose dequantized radius is >= rad.
__device__ __forceinline__ std::uint8_t env_quantize_rad_ceil(
    float rad, float rad_scale, float inv_rad_scale) {
    if (rad <= 0.0f) return 0u;
    std::uint8_t code = env_f32_to_e4m3_ceil_pos(rad * inv_rad_scale);
    if (code < 0x7eu && __fmul_rd(env_decode_e4m3(code), rad_scale) < rad) {
        ++code;
    }
    return code;
}

__device__ __forceinline__ float env_warp_reduce_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// One warp (32 lanes, 4 contiguous channels per lane) builds the exact post-MXFP4
// Page-Envelope for physical page `phys_page`.
__device__ __forceinline__ void build_single_page_envelope_warp(
    const std::uint8_t* __restrict__ k_cache,
    std::int64_t k_page_stride_bytes,
    std::int32_t rows_per_page,
    std::int64_t phys_page,
    std::uint8_t* __restrict__ env_data,
    float* __restrict__ env_scales,
    std::uint8_t* __restrict__ env_valid,
    int lane) {
    const std::uint8_t* page_ptr = k_cache + phys_page * k_page_stride_bytes;
    const std::uint32_t* scale_ptr =
        reinterpret_cast<const std::uint32_t*>(page_ptr + static_cast<std::int64_t>(rows_per_page) * 64);

    // Lane owns channels [4*lane .. 4*lane + 3], which lie inside a single 32-element MXFP4 scale group!
    const int scale_grp = lane >> 3;  // 0..3
    const int scale_shift = scale_grp * 8;

    float kmin0 = INFINITY, kmin1 = INFINITY, kmin2 = INFINITY, kmin3 = INFINITY;
    float kmax0 = -INFINITY, kmax1 = -INFINITY, kmax2 = -INFINITY, kmax3 = -INFINITY;
    bool local_nonfinite = false;

    static constexpr FoldTable kEnvFoldTable = make_fold_table();

    for (std::int32_t row = 0; row < rows_per_page; ++row) {
        const std::uint32_t sc_word = __ldg(scale_ptr + row);
        const std::uint32_t e0 = sc_word & 0xffu;
        const std::uint32_t e1 = (sc_word >> 8) & 0xffu;
        const std::uint32_t e2 = (sc_word >> 16) & 0xffu;
        const std::uint32_t e3 = (sc_word >> 24) & 0xffu;
        const std::uint32_t emax = max(max(e0, e1), max(e2, e3));
        const std::uint32_t eg = (sc_word >> scale_shift) & 0xffu;
        if (emax == 0xffu) {
            local_nonfinite = true;
        }
        // Match Stage-2 WGMMA E4M3 fold semantics exactly (14-entry FoldTable with subnormal rounding
        // for exp_diff 9..12 and flush-to-zero for eg == 0 or exp_diff >= 13).
        const std::uint32_t diff = (eg == 0u) ? 13u : min(13u, emax - eg);
        const float sc_max = env_ue8m0_to_float(emax);
        const std::uint16_t packed4 =
            *reinterpret_cast<const std::uint16_t*>(page_ptr + static_cast<std::int64_t>(row) * 64 + lane * 2);
        const std::uint32_t folded4 =
            fold_e4m3(static_cast<std::uint32_t>(packed4), kEnvFoldTable.lo[diff], kEnvFoldTable.hi[diff]);
        const float v0 = env_decode_e4m3(static_cast<std::uint8_t>(folded4 & 0xffu)) * sc_max;
        const float v1 = env_decode_e4m3(static_cast<std::uint8_t>((folded4 >> 8) & 0xffu)) * sc_max;
        const float v2 = env_decode_e4m3(static_cast<std::uint8_t>((folded4 >> 16) & 0xffu)) * sc_max;
        const float v3 = env_decode_e4m3(static_cast<std::uint8_t>((folded4 >> 24) & 0xffu)) * sc_max;
        if (!isfinite(sc_max) || !isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3)) {
            local_nonfinite = true;
        }
        kmin0 = fminf(kmin0, v0); kmax0 = fmaxf(kmax0, v0);
        kmin1 = fminf(kmin1, v1); kmax1 = fmaxf(kmax1, v1);
        kmin2 = fminf(kmin2, v2); kmax2 = fmaxf(kmax2, v2);
        kmin3 = fminf(kmin3, v3); kmax3 = fmaxf(kmax3, v3);
    }

    const float mid0 = 0.5f * kmin0 + 0.5f * kmax0;
    const float mid1 = 0.5f * kmin1 + 0.5f * kmax1;
    const float mid2 = 0.5f * kmin2 + 0.5f * kmax2;
    const float mid3 = 0.5f * kmin3 + 0.5f * kmax3;

    const float local_mid_amax = fmaxf(fmaxf(fabsf(mid0), fabsf(mid1)), fmaxf(fabsf(mid2), fabsf(mid3)));
    const float mid_amax = env_warp_reduce_max(local_mid_amax);
    const float mid_scale = (mid_amax > 0.0f) ? fmaxf(mid_amax * (1.0f / 448.0f), 1e-35f) : 1.0f;
    const float inv_mid_scale = (mid_amax > 0.0f) ? (1.0f / mid_scale) : 0.0f;

    const std::uint8_t mq0 = env_f32_to_e4m3_rn(mid0 * inv_mid_scale);
    const std::uint8_t mq1 = env_f32_to_e4m3_rn(mid1 * inv_mid_scale);
    const std::uint8_t mq2 = env_f32_to_e4m3_rn(mid2 * inv_mid_scale);
    const std::uint8_t mq3 = env_f32_to_e4m3_rn(mid3 * inv_mid_scale);

    // Exact dequantized midpoint -> directed-rounded residual radius covering 100% of mid quantization error.
    const float mdq0 = env_decode_e4m3(mq0) * mid_scale;
    const float mdq1 = env_decode_e4m3(mq1) * mid_scale;
    const float mdq2 = env_decode_e4m3(mq2) * mid_scale;
    const float mdq3 = env_decode_e4m3(mq3) * mid_scale;

    const float rad0 = fmaxf(fmaxf(__fsub_ru(kmax0, mdq0), __fsub_ru(mdq0, kmin0)), 0.0f);
    const float rad1 = fmaxf(fmaxf(__fsub_ru(kmax1, mdq1), __fsub_ru(mdq1, kmin1)), 0.0f);
    const float rad2 = fmaxf(fmaxf(__fsub_ru(kmax2, mdq2), __fsub_ru(mdq2, kmin2)), 0.0f);
    const float rad3 = fmaxf(fmaxf(__fsub_ru(kmax3, mdq3), __fsub_ru(mdq3, kmin3)), 0.0f);

    if (!isfinite(mid0) || !isfinite(mid1) || !isfinite(mid2) || !isfinite(mid3) ||
        !isfinite(rad0) || !isfinite(rad1) || !isfinite(rad2) || !isfinite(rad3)) {
        local_nonfinite = true;
    }

    const float local_rad_amax = fmaxf(fmaxf(rad0, rad1), fmaxf(rad2, rad3));
    const float rad_amax = env_warp_reduce_max(local_rad_amax);
    // Tiny safety factor (1 + 2^-12) and normal floor (1e-35f) prevent subnormal underflow and reciprocal overflow.
    const float rad_scale =
        (rad_amax > 0.0f) ? fmaxf(rad_amax * (1.000244140625f / 448.0f), 1e-35f) : 1.0f;
    const float inv_rad_scale = (rad_amax > 0.0f) ? (1.0f / rad_scale) : 0.0f;

    const std::uint8_t rq0 = env_quantize_rad_ceil(rad0, rad_scale, inv_rad_scale);
    const std::uint8_t rq1 = env_quantize_rad_ceil(rad1, rad_scale, inv_rad_scale);
    const std::uint8_t rq2 = env_quantize_rad_ceil(rad2, rad_scale, inv_rad_scale);
    const std::uint8_t rq3 = env_quantize_rad_ceil(rad3, rad_scale, inv_rad_scale);

    if ((rq0 == 0x7eu && __fmul_rd(448.0f, rad_scale) < rad0) ||
        (rq1 == 0x7eu && __fmul_rd(448.0f, rad_scale) < rad1) ||
        (rq2 == 0x7eu && __fmul_rd(448.0f, rad_scale) < rad2) ||
        (rq3 == 0x7eu && __fmul_rd(448.0f, rad_scale) < rad3)) {
        local_nonfinite = true;
    }

    const std::uint32_t mid_pack =
        static_cast<std::uint32_t>(mq0) | (static_cast<std::uint32_t>(mq1) << 8) |
        (static_cast<std::uint32_t>(mq2) << 16) | (static_cast<std::uint32_t>(mq3) << 24);
    const std::uint32_t rad_pack =
        static_cast<std::uint32_t>(rq0) | (static_cast<std::uint32_t>(rq1) << 8) |
        (static_cast<std::uint32_t>(rq2) << 16) | (static_cast<std::uint32_t>(rq3) << 24);

    const bool any_nonfinite = (__any_sync(0xffffffffu, local_nonfinite) != 0);
    const bool finite_bounds =
        (!any_nonfinite) &&
        isfinite(mid_amax) && isfinite(rad_amax) &&
        isfinite(mid_scale) && isfinite(inv_mid_scale) &&
        isfinite(rad_scale) && isfinite(inv_rad_scale) &&
        (rad_amax == 0.0f || rad_scale > 0.0f);
    std::uint8_t* dst = env_data + phys_page * 256;
    reinterpret_cast<std::uint32_t*>(dst)[lane] = mid_pack;
    reinterpret_cast<std::uint32_t*>(dst + 128)[lane] = rad_pack;
    if (lane == 0) {
        env_scales[phys_page * 2 + 0] = mid_scale;
        env_scales[phys_page * 2 + 1] = rad_scale;
    }
    __syncwarp();
    if (lane == 0) {
        env_valid[phys_page] = finite_bounds ? 1u : 0u;
    }
}

__global__ void __launch_bounds__(256)
invalidate_index_k_page_envelopes_kernel(IndexerEnvelopeUpdateParams p) {
    const std::int32_t tok = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tok >= p.num_tokens) return;
    const std::int64_t slot = p.slot_is_i64 ? p.slot_mapping_i64[tok]
                                            : static_cast<std::int64_t>(p.slot_mapping_i32[tok]);
    if (slot < 0) return;
    const std::int64_t page_idx = slot / p.rows_per_page;
    if (page_idx >= 0 && page_idx < p.num_pages) {
        p.env_valid[page_idx] = 0u;
    }
}

// 8 warps per CTA; each warp checks 1 token in slot_mapping and builds the page envelope
// iff the token writes the closing row of a full page (`in_page == rows_per_page - 1`).
__global__ void __launch_bounds__(256)
update_index_k_page_envelopes_kernel(IndexerEnvelopeUpdateParams p) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const std::int32_t tok = static_cast<std::int32_t>(blockIdx.x) * 8 + warp;
    if (tok >= p.num_tokens) return;

    const std::int64_t slot = p.slot_is_i64 ? p.slot_mapping_i64[tok]
                                            : static_cast<std::int64_t>(p.slot_mapping_i32[tok]);
    if (slot < 0) return;
    const std::int64_t in_page = slot % p.rows_per_page;
    if (in_page != static_cast<std::int64_t>(p.rows_per_page - 1)) return;
    const std::int64_t page_idx = slot / p.rows_per_page;
    if (page_idx < 0 || page_idx >= p.num_pages) return;

    build_single_page_envelope_warp(
        p.k_cache, p.k_page_stride_bytes, p.rows_per_page, page_idx,
        p.env_data, p.env_scales, p.env_valid, lane);
}

__global__ void __launch_bounds__(256)
rebuild_index_k_page_envelopes_kernel(IndexerEnvelopeRebuildParams p) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const std::int32_t item = static_cast<std::int32_t>(blockIdx.x) * 8 + warp;
    const std::int32_t total = (p.page_ids != nullptr) ? p.num_page_ids : static_cast<std::int32_t>(p.num_pages);
    if (item >= total) return;

    const std::int64_t phys_page =
        (p.page_ids != nullptr) ? static_cast<std::int64_t>(p.page_ids[item]) : static_cast<std::int64_t>(item);
    if (phys_page < 0 || phys_page >= p.num_pages) return;
    if (p.only_invalid && p.env_valid[phys_page] != 0u) return;

    build_single_page_envelope_warp(
        p.k_cache, p.k_page_stride_bytes, p.rows_per_page, phys_page,
        p.env_data, p.env_scales, p.env_valid, lane);
}

}  // namespace env_build

cudaError_t launch_invalidate_index_k_page_envelopes(const IndexerEnvelopeUpdateParams& params,
                                                     cudaStream_t stream) {
    if (params.num_tokens <= 0 || params.env_valid == nullptr || params.rows_per_page <= 0) {
        return cudaSuccess;
    }
    const unsigned grid = static_cast<unsigned>((params.num_tokens + 255) / 256);
    env_build::invalidate_index_k_page_envelopes_kernel<<<grid, 256, 0, stream>>>(params);
    return cudaGetLastError();
}

cudaError_t launch_update_index_k_page_envelopes(const IndexerEnvelopeUpdateParams& params,
                                                 cudaStream_t stream) {
    if (params.num_tokens <= 0 || params.env_data == nullptr || params.env_scales == nullptr ||
        params.env_valid == nullptr || params.rows_per_page <= 0) {
        return cudaSuccess;
    }
    const unsigned grid = static_cast<unsigned>((params.num_tokens + 7) / 8);
    env_build::update_index_k_page_envelopes_kernel<<<grid, 256, 0, stream>>>(params);
    return cudaGetLastError();
}

cudaError_t launch_rebuild_index_k_page_envelopes(const IndexerEnvelopeRebuildParams& params,
                                                  cudaStream_t stream) {
    if (params.env_data == nullptr || params.env_scales == nullptr || params.env_valid == nullptr ||
        params.rows_per_page <= 0) {
        return cudaSuccess;
    }
    const std::int32_t total =
        (params.page_ids != nullptr) ? params.num_page_ids : static_cast<std::int32_t>(params.num_pages);
    if (total <= 0) return cudaSuccess;
    const unsigned grid = static_cast<unsigned>((total + 7) / 8);
    env_build::rebuild_index_k_page_envelopes_kernel<<<grid, 256, 0, stream>>>(params);
    return cudaGetLastError();
}

}  // namespace keel_deepseek_v41::indexer
