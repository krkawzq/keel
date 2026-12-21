#pragma once

#include "mhc_k5_prequant.h"

#ifdef KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ
#include "attn_proj_common.cuh"
#include "attn_proj_mma.cuh"
#include "attn_proj_ops.h"
#include "attn_proj_qgmma_ws.cuh"
#endif

namespace keel_deepseek_v41::mhc {

#ifdef KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ
namespace {

using namespace keel_deepseek_v41::attn_proj;

// Static CG-safe K128 activation staging for prealigned small-T SWA K5 (T = 17..32, K = 5120).
__device__ alignas(128) std::uint8_t g_mhc_k5_small_act_fp8[32 * 5120];
__device__ alignas(128) std::uint32_t g_mhc_k5_small_act_scales[40 * 128];

template <int BM, int BN, int STAGES, bool WS_E8, bool STREAM_K, bool SINGLE_WG_128 = false, bool CLUSTER_MCAST_A = false>
void launch_mhc_k5_ws_inst(
    const CUtensorMap& amap,
    const CUtensorMap& bmap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint16_t* qr_out,
    std::uint16_t* kv_out,
    int T,
    int T_aligned,
    int N,
    int K,
    int q_dim,
    cudaStream_t stream) {
    constexpr int kNumConsWgs = SINGLE_WG_128 ? 1 : ((BM == 128 || BN == 128) ? 2 : 1);
    constexpr int kClusterX = CLUSTER_MCAST_A ? 2 : 1;
    constexpr std::size_t kSmemBytes = qgmma_ws_smem_bytes<BM, BN, STAGES, 2, true, SINGLE_WG_128>();
    const int m_tiles = (T + BM - 1) / BM;
    const int n_tiles = N / BN;
    const int eff_units = m_tiles * (CLUSTER_MCAST_A ? (n_tiles >> 1) : n_tiles);
    const int k_chunks = K >> 7;
    const dim3 block((1 + kNumConsWgs) * 128, 1, 1);
    if constexpr (STREAM_K) {
        auto* fn = attn_proj_qgmma_ws_sk_kernel<
            BM, BN, STAGES, WS_E8, true, false, 2, true, true, true, false, SINGLE_WG_128, CLUSTER_MCAST_A>;
        static bool configured = false;
        configure_max_smem_once(fn, kSmemBytes, stream, configured);
        float* sk_partials = nullptr;
        std::uint32_t* sk_ready = nullptr;
        at::Tensor sk_partials_owner, sk_ready_owner;
        get_attn_proj_sk_scratch(stream, &sk_partials, &sk_ready, sk_partials_owner, sk_ready_owner);
        static int max_res = 0;
        const int res_ctas = cached_max_resident_clusters(fn, block.x, kSmemBytes, kClusterX, max_res);
        const int max_units_cap = kMaxStreamKCtas / kClusterX;
        const int eff_cap = (res_ctas < max_units_cap) ? res_ctas : max_units_cap;
        const int total_work = eff_units * k_chunks;
        int num_ctas = ((total_work < eff_cap) ? total_work : eff_cap) * kClusterX;
        if constexpr (!CLUSTER_MCAST_A) {
            if ((eff_units == 28 || eff_units == 56) && k_chunks == 40 && num_ctas > 112) {
                num_ctas = 112;
            }
        }
        launch_sm90_kernel(
            fn, dim3(num_ctas, 1, 1), block, kSmemBytes, stream, kClusterX, true,
            amap, bmap, a_scales, sd, qr_out, kv_out, nullptr, false, nullptr,
            T, T_aligned, N, K, N, q_dim, 0, 0, sk_partials, sk_ready);
    } else {
        auto* fn = attn_proj_qgmma_ws_kernel<
            BM, BN, STAGES, WS_E8, true, false, 2, true, true, true, false, SINGLE_WG_128, CLUSTER_MCAST_A>;
        static bool configured = false;
        configure_max_smem_once(fn, kSmemBytes, stream, configured);
        int eff_cap = 0;
        if constexpr (CLUSTER_MCAST_A) {
            static int max_res = 0;
            eff_cap = cached_max_resident_clusters(fn, block.x, kSmemBytes, kClusterX, max_res);
            eff_cap = apply_tbo_reserve_sms_cap(eff_cap, kClusterX, 1);
        } else {
            constexpr int kMaxCtas =
                ((BM == 64 && BN == 64) || (BM == 64 && BN == 128 && SINGLE_WG_128 && STAGES <= 4)) ? 264 : 132;
            constexpr int kCtasPerSm = (kMaxCtas > 132) ? 2 : 1;
            eff_cap = apply_tbo_reserve_sms_cap(kMaxCtas / kClusterX, kClusterX, kCtasPerSm);
        }
        const int num_ctas = ((eff_units < eff_cap) ? eff_units : eff_cap) * kClusterX;
        launch_sm90_kernel(
            fn, dim3(num_ctas, 1, 1), block, kSmemBytes, stream, kClusterX, true,
            amap, bmap, a_scales, sd, qr_out, kv_out, nullptr, false, nullptr,
            T, T_aligned, N, K, N, q_dim, 0, 0);
    }
}

template <bool WS_E8>
void dispatch_mhc_k5_ws(
    const CUtensorMap& amap,
    const CUtensorMap& bmap,
    const std::uint32_t* a_scales,
    const ScaleDesc& sd,
    std::uint16_t* qr_out,
    std::uint16_t* kv_out,
    int T,
    int T_aligned,
    int N,
    int K,
    int q_dim,
    cudaStream_t stream) {
    if (T <= 128) {
        launch_mhc_k5_ws_inst<64, 64, 5, WS_E8, true>(
            amap, bmap, a_scales, sd, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
    } else if (T <= 256) {
        launch_mhc_k5_ws_inst<64, 64, 5, WS_E8, false>(
            amap, bmap, a_scales, sd, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
    } else if (T <= 512) {
        launch_mhc_k5_ws_inst<128, 64, 5, WS_E8, false>(
            amap, bmap, a_scales, sd, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
    } else if (T >= 4096 && (N % 256) == 0 && attn_proj_mcast_a_enabled("KEEL_DEEPSEEK_V41_MCAST_K5")) {
        launch_mhc_k5_ws_inst<128, 128, 5, WS_E8, false, false, true>(
            amap, bmap, a_scales, sd, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
    } else {
        launch_mhc_k5_ws_inst<128, 128, 5, WS_E8, false>(
            amap, bmap, a_scales, sd, qr_out, kv_out, T, T_aligned, N, K, q_dim, stream);
    }
}

struct K5SwaInsertParams {
    const void* positions;
    const float* cos_sin_cache;
    std::int64_t cos_sin_rows;
    std::int64_t cos_sin_stride;
    std::uint8_t* swa_rings;
    const void* req_slot_ids;
    const void* row_requests;
    const std::int32_t* req_min_write_pos;
    const std::int64_t* req_ring_byte_offsets;
    const std::int32_t* req_ring_caps;
    std::int64_t swa_total_bytes;
    std::int64_t ring_cap;
    std::int64_t ring_mask;
    std::int64_t ring_stride_bytes;
    std::int64_t num_requests;
    std::int64_t swa_num_rings;
    bool pos_is_i64;
    bool slot_is_i64;
    bool row_req_is_i64;
    bool has_row_requests;
};

__device__ __forceinline__ std::int64_t k5_swa_load_idx(const void* ptr, bool is_i64, std::int64_t idx) {
    return is_i64 ? static_cast<std::int64_t>(reinterpret_cast<const std::int64_t*>(ptr)[idx])
                  : static_cast<std::int64_t>(reinterpret_cast<const std::int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ std::int64_t k5_swa_fast_mod(std::int64_t pos, std::int64_t cap, std::int64_t cap_mask) {
    if (cap_mask >= 0) return pos & cap_mask;
    if (pos <= 0x7fffffffLL && cap <= 0x7fffffffLL) {
        return static_cast<std::int64_t>(static_cast<std::uint32_t>(pos) % static_cast<std::uint32_t>(cap));
    }
    return pos % cap;
}

__device__ __forceinline__ bool k5_swa_resolve_row(
    const K5SwaInsertParams& sp,
    int tok,
    const float*& rope_row_out,
    std::uint8_t*& dst_data_out,
    std::uint8_t*& dst_scales_out) {
    const std::int64_t r = static_cast<std::int64_t>(tok);
    const std::int64_t pos = k5_swa_load_idx(sp.positions, sp.pos_is_i64, r);
    if (pos < 0 || pos >= sp.cos_sin_rows) return false;
    const std::int64_t req = sp.has_row_requests ? k5_swa_load_idx(sp.row_requests, sp.row_req_is_i64, r) : r;
    if (req < 0 || req >= sp.num_requests) return false;
    if (sp.req_min_write_pos != nullptr && pos < static_cast<std::int64_t>(sp.req_min_write_pos[req])) {
        return false;
    }
    if (sp.req_ring_byte_offsets != nullptr) {
        const std::int64_t ring_off = sp.req_ring_byte_offsets[req];
        const std::int64_t cap = static_cast<std::int64_t>(sp.req_ring_caps[req]);
        if (ring_off < 0 || cap <= 0 || cap > sp.swa_total_bytes / 528LL ||
            ring_off > sp.swa_total_bytes - cap * 528LL) {
            return false;
        }
        const std::int64_t cap_mask = ((cap & (cap - 1)) == 0) ? (cap - 1) : -1;
        const std::int64_t slot = k5_swa_fast_mod(pos, cap, cap_mask);
        std::uint8_t* ring_base = sp.swa_rings + ring_off;
        dst_data_out = ring_base + slot * 512LL;
        dst_scales_out = ring_base + cap * 512LL + slot * 16LL;
        rope_row_out = sp.cos_sin_cache + pos * sp.cos_sin_stride;
        return true;
    }
    const std::int64_t ring_idx = k5_swa_load_idx(sp.req_slot_ids, sp.slot_is_i64, req);
    if (ring_idx < 0 || ring_idx >= sp.swa_num_rings) return false;
    const std::int64_t slot = k5_swa_fast_mod(pos, sp.ring_cap, sp.ring_mask);
    std::uint8_t* ring_base = sp.swa_rings + ring_idx * sp.ring_stride_bytes;
    dst_data_out = ring_base + slot * 512LL;
    dst_scales_out = ring_base + sp.ring_cap * 512LL + slot * 16LL;
    rope_row_out = sp.cos_sin_cache + pos * sp.cos_sin_stride;
    return true;
}

// Bit-exact match with kv_ops.cu::warp_swa_rope_quant_store_vec16 on 8 BF16-rounded channels/lane
// (4 consecutive lanes = 32-channel MXFP8 group; vc in 56..63 = 64 RoPE channels = 4 pairs/lane).
__device__ __forceinline__ void k5_swa_rope_quant_store_8ch(
    float (&v)[8],
    int vc,
    const float* __restrict__ rope_row,
    std::uint8_t* __restrict__ dst_data,
    std::uint8_t* __restrict__ dst_scales) {
    if (vc >= 56) {
        const int pair_base = (vc - 56) * 4;
        const float4 c4 = __ldg(reinterpret_cast<const float4*>(rope_row + pair_base));
        const float4 s4 = __ldg(reinterpret_cast<const float4*>(rope_row + 32 + pair_base));
        const float cs[4] = {c4.x, c4.y, c4.z, c4.w};
        const float sn[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 rot = __floats2bfloat162_rn(
                fmaf(-v[2 * i + 1], sn[i], v[2 * i] * cs[i]),
                fmaf(v[2 * i], sn[i], v[2 * i + 1] * cs[i]));
            v[2 * i + 0] = __low2float(rot);
            v[2 * i + 1] = __high2float(rot);
        }
    }

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const unsigned bits = __float_as_uint(fmaxf(amax, 1.0e-4f) * (1.0f / 448.0f));
    const unsigned scale = (bits >> 23) + ((bits & 0x007fffffu) != 0);
    const float inv = __uint_as_float((254u - scale) << 23);

    const std::uint16_t lo0 =
        __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t hi0 =
        __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t lo1 =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv, v[5] * inv), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t hi1 =
        __nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv, v[7] * inv), __NV_SATFINITE, __NV_E4M3);
    const uint2 packed = make_uint2(
        static_cast<std::uint32_t>(lo0) | (static_cast<std::uint32_t>(hi0) << 16),
        static_cast<std::uint32_t>(lo1) | (static_cast<std::uint32_t>(hi1) << 16));
    if ((reinterpret_cast<std::uintptr_t>(dst_data) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(dst_data + vc * 8) = packed;
    } else {
        std::uint8_t* dst_b = dst_data + vc * 8;
        dst_b[0] = static_cast<std::uint8_t>(packed.x & 0xffu);
        dst_b[1] = static_cast<std::uint8_t>((packed.x >> 8) & 0xffu);
        dst_b[2] = static_cast<std::uint8_t>((packed.x >> 16) & 0xffu);
        dst_b[3] = static_cast<std::uint8_t>((packed.x >> 24) & 0xffu);
        dst_b[4] = static_cast<std::uint8_t>(packed.y & 0xffu);
        dst_b[5] = static_cast<std::uint8_t>((packed.y >> 8) & 0xffu);
        dst_b[6] = static_cast<std::uint8_t>((packed.y >> 16) & 0xffu);
        dst_b[7] = static_cast<std::uint8_t>((packed.y >> 24) & 0xffu);
    }
    if ((vc & 3) == 0) {
        dst_scales[vc >> 2] = static_cast<std::uint8_t>(scale);
    }
}

// Low-T (T <= 64) 128-thread PDL DualRMSNorm + K128 FP8 qr handoff + fused SWA K-RoPE/MXFP8 ring insert.
template <bool QUANT_QR_BLK128>
__global__ void __launch_bounds__(128) k5_dual_rmsnorm_swa_pdl_kernel(
    std::uint16_t* __restrict__ qr_out,
    std::uint16_t* __restrict__ kv_out,
    const std::uint16_t* __restrict__ q_norm_w,
    const std::uint16_t* __restrict__ kv_norm_w,
    int T,
    int q_dim,
    int kv_dim,
    float rms_eps,
    std::uint8_t* __restrict__ qr_fp8_out,
    std::uint32_t* __restrict__ qr_sc_out,
    int T_aligned,
    const __grid_constant__ K5SwaInsertParams sp) {
    const int tok = blockIdx.x;
    const int seg = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if constexpr (QUANT_QR_BLK128) {
        if (tok >= T) {
            if (seg == 0 && tok < T_aligned && tid < (q_dim >> 7)) {
                qr_sc_out[static_cast<std::int64_t>(tid) * T_aligned + tok] = 0u;
            }
            pdl_trigger();
            return;
        }
    }

    std::uint16_t* row_ptr = (seg == 0)
        ? (qr_out + static_cast<std::int64_t>(tok) * q_dim)
        : (kv_out + static_cast<std::int64_t>(tok) * kv_dim);
    const std::uint16_t* w_ptr = (seg == 0) ? q_norm_w : kv_norm_w;
    const int dim = (seg == 0) ? q_dim : kv_dim;
    const int vec_cols = dim >> 3;

    uint4 w_reg[2];
    if (tid < vec_cols) {
        w_reg[0] = __ldg(reinterpret_cast<const uint4*>(w_ptr + tid * 8));
    }
    if (tid + 128 < vec_cols) {
        w_reg[1] = __ldg(reinterpret_cast<const uint4*>(w_ptr + (tid + 128) * 8));
    }

    const float* swa_rope_row = nullptr;
    std::uint8_t* swa_dst_data = nullptr;
    std::uint8_t* swa_dst_scales = nullptr;
    const bool do_swa = (seg == 1) && k5_swa_resolve_row(sp, tok, swa_rope_row, swa_dst_data, swa_dst_scales);

    pdl_wait();
    pdl_trigger();

    uint4 x_reg[2];
    float sq = 0.0f;
    if (tid < vec_cols) {
        x_reg[0] = ld_global_u4_coherent(row_ptr + tid * 8);
        const std::uint32_t xw[4] = {x_reg[0].x, x_reg[0].y, x_reg[0].z, x_reg[0].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = bf16_low_to_f32(xw[i]);
            const float b = bf16_high_to_f32(xw[i]);
            sq = fmaf(a, a, sq);
            sq = fmaf(b, b, sq);
        }
    }
    if (tid + 128 < vec_cols) {
        x_reg[1] = ld_global_u4_coherent(row_ptr + (tid + 128) * 8);
        const std::uint32_t xw[4] = {x_reg[1].x, x_reg[1].y, x_reg[1].z, x_reg[1].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = bf16_low_to_f32(xw[i]);
            const float b = bf16_high_to_f32(xw[i]);
            sq = fmaf(a, a, sq);
            sq = fmaf(b, b, sq);
        }
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float smem_sq[4];
    if (lane_id == 0) smem_sq[warp_id] = sq;
    __syncthreads();

    const float total_sq = (smem_sq[0] + smem_sq[1]) + (smem_sq[2] + smem_sq[3]);
    const float rrms = rsqrtf(total_sq / static_cast<float>(dim) + rms_eps);
    const unsigned hw_mask = (lane_id & 16) ? 0xffff0000u : 0x0000ffffu;
    const int hw_lane = lane_id & 15;

    auto apply_and_store = [&](int vc, uint4 xv, uint4 wv) {
        const std::uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        float v[8];
        std::uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = (bf16_low_to_f32(xw[i]) * rrms) * bf16_low_to_f32(ww[i]);
            const float b = (bf16_high_to_f32(xw[i]) * rrms) * bf16_high_to_f32(ww[i]);
            ow[i] = f32x2_to_bf16x2_bits(a, b);
            v[2 * i] = bf16_low_to_f32(ow[i]);
            v[2 * i + 1] = bf16_high_to_f32(ow[i]);
        }
        *reinterpret_cast<uint4*>(row_ptr + vc * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        if (seg == 0) {
            if constexpr (QUANT_QR_BLK128) {
                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));
                const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
                const float inv_scale = __fdividef(1.0f, scale);
                uint2 packed_fp8;
                packed_fp8.x = cvt_f32x4_to_e4m3x4(
                    v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale);
                packed_fp8.y = cvt_f32x4_to_e4m3x4(
                    v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale);
                *reinterpret_cast<uint2*>(
                    qr_fp8_out + static_cast<std::int64_t>(tok) * q_dim + vc * 8) = packed_fp8;
                if (hw_lane == 0) {
                    const int chunk = vc >> 4;
                    qr_sc_out[static_cast<std::int64_t>(chunk) * T_aligned + tok] = __float_as_uint(scale);
                }
            }
        } else if (do_swa) {
            k5_swa_rope_quant_store_8ch(v, vc, swa_rope_row, swa_dst_data, swa_dst_scales);
        }
    };

    if (tid < vec_cols) {
        apply_and_store(tid, x_reg[0], w_reg[0]);
    }
    if (tid + 128 < vec_cols) {
        apply_and_store(tid + 128, x_reg[1], w_reg[1]);
    }
}

// High-T (T > 64) warp-per-token PDL DualRMSNorm + K128 FP8 qr handoff + fused SWA K-RoPE/MXFP8 ring insert.
// Zero SMEM, zero __syncthreads(), 8 tokens/CTA, zero re-read of kv_out!
template <int VECS_PER_LANE, bool QUANT_QR_BLK128>
__global__ void __launch_bounds__(256) k5_dual_rmsnorm_warp_swa_pdl_kernel(
    std::uint16_t* __restrict__ qr_out,
    std::uint16_t* __restrict__ kv_out,
    const std::uint16_t* __restrict__ q_norm_w,
    const std::uint16_t* __restrict__ kv_norm_w,
    int T,
    int q_dim,
    int kv_dim,
    float rms_eps,
    std::uint8_t* __restrict__ qr_fp8_out,
    std::uint32_t* __restrict__ qr_sc_out,
    int T_aligned,
    const __grid_constant__ K5SwaInsertParams sp) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = static_cast<int>(blockIdx.x) * 8 + warp_id;
    const int seg = static_cast<int>(blockIdx.y);

    const std::uint16_t* w_ptr = (seg == 0) ? q_norm_w : kv_norm_w;
    const int dim = (seg == 0) ? q_dim : kv_dim;
    const int vec_cols = dim >> 3;

    uint4 w_reg[VECS_PER_LANE];
#pragma unroll
    for (int k = 0; k < VECS_PER_LANE; ++k) {
        const int vc = lane + k * 32;
        if (vc < vec_cols) {
            w_reg[k] = __ldg(reinterpret_cast<const uint4*>(w_ptr + vc * 8));
        }
    }

    pdl_wait();
    pdl_trigger();

    if (tok >= T) {
        if constexpr (QUANT_QR_BLK128) {
            if (seg == 0 && tok < T_aligned && lane < (q_dim >> 7)) {
                qr_sc_out[static_cast<std::int64_t>(lane) * T_aligned + tok] = 0u;
            }
        }
        return;
    }

    std::uint16_t* out_ptr = (seg == 0)
        ? (qr_out + static_cast<std::int64_t>(tok) * q_dim)
        : (kv_out + static_cast<std::int64_t>(tok) * kv_dim);

    const float* swa_rope_row = nullptr;
    std::uint8_t* swa_dst_data = nullptr;
    std::uint8_t* swa_dst_scales = nullptr;
    const bool do_swa = (seg == 1) && k5_swa_resolve_row(sp, tok, swa_rope_row, swa_dst_data, swa_dst_scales);

    uint4 x_reg[VECS_PER_LANE];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < VECS_PER_LANE; ++k) {
        const int vc = lane + k * 32;
        if (vc < vec_cols) {
            x_reg[k] = ld_global_u4_coherent(out_ptr + vc * 8);
            const std::uint32_t xw[4] = {x_reg[k].x, x_reg[k].y, x_reg[k].z, x_reg[k].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = bf16_low_to_f32(xw[i]);
                const float b = bf16_high_to_f32(xw[i]);
                sq = fmaf(a, a, sq);
                sq = fmaf(b, b, sq);
            }
        }
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    const float rrms = rsqrtf(sq / static_cast<float>(dim) + rms_eps);
    const unsigned hw_mask = (lane & 16) ? 0xffff0000u : 0x0000ffffu;
    const int hw_lane = lane & 15;

#pragma unroll
    for (int k = 0; k < VECS_PER_LANE; ++k) {
        const int vc = lane + k * 32;
        if (vc < vec_cols) {
            const std::uint32_t xw[4] = {x_reg[k].x, x_reg[k].y, x_reg[k].z, x_reg[k].w};
            const std::uint32_t ww[4] = {w_reg[k].x, w_reg[k].y, w_reg[k].z, w_reg[k].w};
            float v[8];
            std::uint32_t ow[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = (bf16_low_to_f32(xw[i]) * rrms) * bf16_low_to_f32(ww[i]);
                const float b = (bf16_high_to_f32(xw[i]) * rrms) * bf16_high_to_f32(ww[i]);
                ow[i] = f32x2_to_bf16x2_bits(a, b);
                v[2 * i] = bf16_low_to_f32(ow[i]);
                v[2 * i + 1] = bf16_high_to_f32(ow[i]);
            }
            *reinterpret_cast<uint4*>(out_ptr + vc * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            if (seg == 0) {
                if constexpr (QUANT_QR_BLK128) {
                    float amax = fmaxf(
                        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
                    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));
                    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
                    const float inv_scale = __fdividef(1.0f, scale);
                    uint2 packed_fp8;
                    packed_fp8.x = cvt_f32x4_to_e4m3x4(
                        v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale);
                    packed_fp8.y = cvt_f32x4_to_e4m3x4(
                        v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale);
                    *reinterpret_cast<uint2*>(
                        qr_fp8_out + static_cast<std::int64_t>(tok) * q_dim + vc * 8) = packed_fp8;
                    if (hw_lane == 0) {
                        const int chunk = vc >> 4;
                        qr_sc_out[static_cast<std::int64_t>(chunk) * T_aligned + tok] = __float_as_uint(scale);
                    }
                }
            } else if (do_swa) {
                k5_swa_rope_quant_store_8ch(v, vc, swa_rope_row, swa_dst_data, swa_dst_scales);
            }
        }
    }
}

void launch_k5_dual_rmsnorm_quant_qr_swa(
    const at::Tensor& qr_out,
    std::uint16_t* qr_ptr,
    std::uint16_t* kv_ptr,
    const std::uint16_t* q_norm_w,
    const std::uint16_t* kv_norm_w,
    int T,
    int q_dim,
    int kv_dim,
    float rms_eps,
    bool quant_qr_blk128,
    const K5SwaInsertParams& sp,
    cudaStream_t stream) {
    const bool qr_has_ver = qr_out.defined() && qr_out.unsafeGetTensorImpl()->version_counter().enabled();
    if (quant_qr_blk128 && qr_has_ver && (q_dim % 128) == 0) {
        const int T_aligned = ((T + 127) / 128) * 128;
        std::uint8_t* qr_fp8_ptr = nullptr;
        std::uint32_t* qr_sc_ptr = nullptr;
        at::Tensor qr_fp8_owner, qr_sc_owner;
        const int dev_idx = qr_out.device().index();
        invalidate_qr_fp8_handoff(dev_idx);
        prepare_qr_fp8_buffers(
            dev_idx, T, q_dim, T_aligned, stream, qr_out.options(),
            qr_fp8_ptr, qr_sc_ptr, qr_fp8_owner, qr_sc_owner);
        if (qr_out.defined()) {
        invalidate_qr_fp8_handoff(qr_out.device().index());
    }
    if (T > 64 && q_dim <= 1280 && kv_dim <= 1280) {
            launch_maybe_pdl(
                k5_dual_rmsnorm_warp_swa_pdl_kernel<5, true>,
                dim3((T_aligned + 7) / 8, 2, 1), dim3(256, 1, 1), 0, stream, true,
                qr_ptr, kv_ptr, q_norm_w, kv_norm_w, T, q_dim, kv_dim, rms_eps,
                qr_fp8_ptr, qr_sc_ptr, T_aligned, sp);
        } else {
            launch_maybe_pdl(
                k5_dual_rmsnorm_swa_pdl_kernel<true>,
                dim3(T_aligned, 2, 1), dim3(128, 1, 1), 0, stream, true,
                qr_ptr, kv_ptr, q_norm_w, kv_norm_w, T, q_dim, kv_dim, rms_eps,
                qr_fp8_ptr, qr_sc_ptr, T_aligned, sp);
        }
        publish_qr_fp8_handoff(
            dev_idx, qr_out, T, q_dim, T_aligned, stream,
            qr_fp8_ptr, qr_sc_ptr, std::move(qr_fp8_owner), std::move(qr_sc_owner));
        return;
    }

    if (qr_out.defined()) {
        invalidate_qr_fp8_handoff(qr_out.device().index());
    }
    if (T > 64 && q_dim <= 1280 && kv_dim <= 1280) {
        launch_maybe_pdl(
            k5_dual_rmsnorm_warp_swa_pdl_kernel<5, false>,
            dim3((T + 7) / 8, 2, 1), dim3(256, 1, 1), 0, stream, true,
            qr_ptr, kv_ptr, q_norm_w, kv_norm_w, T, q_dim, kv_dim, rms_eps,
            static_cast<std::uint8_t*>(nullptr), static_cast<std::uint32_t*>(nullptr), 0, sp);
    } else {
        launch_maybe_pdl(
            k5_dual_rmsnorm_swa_pdl_kernel<false>,
            dim3(T, 2, 1), dim3(128, 1, 1), 0, stream, true,
            qr_ptr, kv_ptr, q_norm_w, kv_norm_w, T, q_dim, kv_dim, rms_eps,
            static_cast<std::uint8_t*>(nullptr), static_cast<std::uint32_t*>(nullptr), 0, sp);
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> mhc_attn_k5_from_fp8_op(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps) {
    const auto dev = x_fp8.device();
    TORCH_CHECK(x_fp8.is_cuda() && x_scale.device() == dev && weight.device() == dev &&
                    weight_scale.device() == dev && q_norm_weight.device() == dev &&
                    kv_norm_weight.device() == dev,
                "mhc_attn_k5_from_fp8: all inputs must be on the same CUDA device");
    TORCH_CHECK(x_fp8.scalar_type() == at::kByte || x_fp8.scalar_type() == at::kFloat8_e4m3fn,
                "mhc_attn_k5_from_fp8: x_fp8 must be uint8 or float8_e4m3fn");
    TORCH_CHECK(x_scale.scalar_type() == at::kInt || x_scale.scalar_type() == at::kFloat,
                "mhc_attn_k5_from_fp8: x_scale must be int32 or float32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn,
                "mhc_attn_k5_from_fp8: weight must be float8_e4m3fn");
    TORCH_CHECK(q_norm_weight.dim() == 1 && kv_norm_weight.dim() == 1 &&
                    q_norm_weight.scalar_type() == at::kBFloat16 &&
                    kv_norm_weight.scalar_type() == at::kBFloat16,
                "mhc_attn_k5_from_fp8: norm weights must be BF16 vectors");
    TORCH_CHECK(x_fp8.dim() == 2 && x_scale.dim() == 2 && weight.dim() == 2,
                "mhc_attn_k5_from_fp8: x_fp8, x_scale, weight must be 2D");
    TORCH_CHECK(x_fp8.is_contiguous() && x_scale.is_contiguous() && weight.is_contiguous() &&
                q_norm_weight.is_contiguous() && kv_norm_weight.is_contiguous(),
                "mhc_attn_k5_from_fp8: inputs must be contiguous");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(x_fp8.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(x_scale.data_ptr()) % 4) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(q_norm_weight.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(kv_norm_weight.data_ptr()) % 16) == 0,
                "mhc_attn_k5_from_fp8: x_fp8, weight, and norm weights must be 16-byte aligned and x_scale 4-byte aligned");

    const int T = static_cast<int>(x_fp8.size(0));
    const int K = static_cast<int>(x_fp8.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int q_dim = static_cast<int>(q_norm_weight.size(0));
    const int kv_dim = static_cast<int>(kv_norm_weight.size(0));
    const int T_aligned = static_cast<int>(x_scale.size(1));

    TORCH_CHECK(T >= 1 && K > 0 && (K % 128) == 0, "mhc_attn_k5_from_fp8: invalid T=", T, " K=", K);
    TORCH_CHECK(x_scale.size(0) == K / 128 && T_aligned >= T && (T_aligned % 128) == 0,
                "mhc_attn_k5_from_fp8: x_scale shape mismatch, expected [", K / 128, ", >=T aligned 128], got [",
                x_scale.size(0), ", ", T_aligned, "]");
    TORCH_CHECK(weight.size(1) == K, "mhc_attn_k5_from_fp8: weight K mismatch");
    TORCH_CHECK(q_dim > 0 && kv_dim > 0 && q_dim + kv_dim == N,
                "mhc_attn_k5_from_fp8: expected nonempty Q and KV partitions of N");
    TORCH_CHECK(q_dim % 128 == 0 && kv_dim % 128 == 0 && q_dim <= 2048 && kv_dim <= 2048,
                "mhc_attn_k5_from_fp8: q_dim and kv_dim must be multiples of 128 (<= 2048)");

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(weight_scale, N, K, sd);

    const c10::cuda::CUDAGuard guard(x_fp8.device());
    const auto bf16_opts = q_norm_weight.options();
    at::Tensor qr_out = at::empty({T, q_dim}, bf16_opts);
    at::Tensor kv_out = at::empty({T, kv_dim}, bf16_opts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const void* w_tma_ptr = weight.data_ptr();
    ScaleDesc sd_eff = sd;
    at::Tensor w_al_dyn, sc_al_dyn;
    bool use_ws_e8 = false;
    if (is_e8m0) {
        TORCH_CHECK(sd.bn_shift >= 5 && (sd.bk_shift == 5 || sd.bk_shift == 7),
                    "mhc_attn_k5_from_fp8: E8M0 weight scale requires block_n >= 32 and block_k in {32, 128}");
        auto aligned = align_e8m0_weight_k128(
            weight.data_ptr(), sd, N, K, weight.options(), w_al_dyn, sc_al_dyn, stream);
        w_tma_ptr = aligned.first;
        sd_eff = aligned.second;
        use_ws_e8 = true;
    } else if (sd.is_transposed_k128) {
        use_ws_e8 = true;
    } else {
        TORCH_CHECK(sd.bn_shift == 7 && sd.bk_shift == 7,
                    "mhc_attn_k5_from_fp8: FP32 weight scale must be pre-aligned K128 or 128x128");
        use_ws_e8 = false;
    }

    const CUtensorMap amap = make_fp8_tma_map(x_fp8.data_ptr(), T, K, 64, 128);
    const CUtensorMap wmap = make_fp8_tma_map(w_tma_ptr, N, K, 64, 128);
    const auto* a_scales = reinterpret_cast<const std::uint32_t*>(x_scale.data_ptr());
    auto* qr_ptr = reinterpret_cast<std::uint16_t*>(qr_out.data_ptr());
    auto* kv_ptr = reinterpret_cast<std::uint16_t*>(kv_out.data_ptr());
    const auto* qw_ptr = reinterpret_cast<const std::uint16_t*>(q_norm_weight.data_ptr());
    const auto* kvw_ptr = reinterpret_cast<const std::uint16_t*>(kv_norm_weight.data_ptr());

    if (use_ws_e8) {
        dispatch_mhc_k5_ws<true>(
            amap, wmap, a_scales, sd_eff, qr_ptr, kv_ptr, T, T_aligned, N, K, q_dim, stream);
    } else {
        dispatch_mhc_k5_ws<false>(
            amap, wmap, a_scales, sd_eff, qr_ptr, kv_ptr, T, T_aligned, N, K, q_dim, stream);
    }

    // Fuse K128 FP8 qr quantization into DualRMSNorm and publish handoff for WQB
    // (eliminates 43x standalone fp8_quant_act_128 launches across Verify & Draft layers).
    const bool quant_qr_blk128 = (T > 8) && ((q_dim % 128) == 0);
    launch_k5_dual_rmsnorm_quant_qr(
        qr_out, qr_ptr, kv_ptr, qw_ptr, kvw_ptr, T, q_dim, kv_dim,
        static_cast<float>(rms_eps), quant_qr_blk128, stream);
    return std::make_tuple(qr_out, kv_out);
}

std::tuple<at::Tensor, at::Tensor> mhc_attn_k5_from_fp8_swa_op(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    at::Tensor swa_rings,
    const at::Tensor& req_slot_ids,
    const at::Tensor& row_requests,
    int64_t ring_cap,
    int64_t ring_stride_bytes,
    const std::optional<at::Tensor>& req_min_write_pos,
    const std::optional<at::Tensor>& req_ring_byte_offsets,
    const std::optional<at::Tensor>& req_ring_caps) {
    const auto dev = x_fp8.device();
    TORCH_CHECK(x_fp8.is_cuda() && x_scale.device() == dev && weight.device() == dev &&
                    weight_scale.device() == dev && q_norm_weight.device() == dev &&
                    kv_norm_weight.device() == dev && positions.device() == dev &&
                    cos_sin_cache.device() == dev && swa_rings.device() == dev &&
                    req_slot_ids.device() == dev && row_requests.device() == dev,
                "mhc_attn_k5_from_fp8_swa: all inputs must be on the same CUDA device");
    TORCH_CHECK(x_fp8.scalar_type() == at::kByte || x_fp8.scalar_type() == at::kFloat8_e4m3fn,
                "mhc_attn_k5_from_fp8_swa: x_fp8 must be uint8 or float8_e4m3fn");
    TORCH_CHECK(x_scale.scalar_type() == at::kInt || x_scale.scalar_type() == at::kFloat,
                "mhc_attn_k5_from_fp8_swa: x_scale must be int32 or float32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat8_e4m3fn,
                "mhc_attn_k5_from_fp8_swa: weight must be float8_e4m3fn");
    TORCH_CHECK(q_norm_weight.dim() == 1 && kv_norm_weight.dim() == 1 &&
                    q_norm_weight.scalar_type() == at::kBFloat16 &&
                    kv_norm_weight.scalar_type() == at::kBFloat16,
                "mhc_attn_k5_from_fp8_swa: norm weights must be BF16 vectors");
    TORCH_CHECK(x_fp8.dim() == 2 && x_scale.dim() == 2 && weight.dim() == 2,
                "mhc_attn_k5_from_fp8_swa: x_fp8, x_scale, weight must be 2D");
    TORCH_CHECK(x_fp8.is_contiguous() && x_scale.is_contiguous() && weight.is_contiguous() &&
                q_norm_weight.is_contiguous() && kv_norm_weight.is_contiguous(),
                "mhc_attn_k5_from_fp8_swa: K5 inputs must be contiguous");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(x_fp8.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(x_scale.data_ptr()) % 4) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(q_norm_weight.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(kv_norm_weight.data_ptr()) % 16) == 0,
                "mhc_attn_k5_from_fp8_swa: x_fp8, weight, and norm weights must be 16-byte aligned and x_scale 4-byte aligned");
    TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat && cos_sin_cache.dim() == 2 &&
                    cos_sin_cache.size(1) >= 64 && cos_sin_cache.stride(1) == 1 &&
                    cos_sin_cache.stride(0) % 4 == 0 &&
                    reinterpret_cast<std::uintptr_t>(cos_sin_cache.data_ptr()) % 16 == 0,
                "mhc_attn_k5_from_fp8_swa: cos_sin_cache must be 2D float32 [>=max_pos, >=64] contiguous on dim 1");
    TORCH_CHECK(swa_rings.scalar_type() == at::kByte && swa_rings.is_contiguous(),
                "mhc_attn_k5_from_fp8_swa: swa_rings must be contiguous uint8");
    TORCH_CHECK(positions.dim() == 1 && positions.is_contiguous() &&
                    (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
                "mhc_attn_k5_from_fp8_swa: positions must be contiguous 1D int32/int64");
    TORCH_CHECK(req_slot_ids.dim() == 1 && req_slot_ids.is_contiguous() &&
                    (req_slot_ids.scalar_type() == at::kInt || req_slot_ids.scalar_type() == at::kLong),
                "mhc_attn_k5_from_fp8_swa: req_slot_ids must be contiguous 1D int32/int64");
    TORCH_CHECK(row_requests.dim() == 1 && row_requests.is_contiguous() &&
                    (row_requests.scalar_type() == at::kInt || row_requests.scalar_type() == at::kLong),
                "mhc_attn_k5_from_fp8_swa: row_requests must be contiguous 1D int32/int64");

    const int T = static_cast<int>(x_fp8.size(0));
    const int K = static_cast<int>(x_fp8.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int q_dim = static_cast<int>(q_norm_weight.size(0));
    const int kv_dim = static_cast<int>(kv_norm_weight.size(0));
    const int T_aligned = static_cast<int>(x_scale.size(1));

    TORCH_CHECK(T >= 1 && K > 0 && (K % 128) == 0, "mhc_attn_k5_from_fp8_swa: invalid T=", T, " K=", K);
    TORCH_CHECK(positions.size(0) >= T, "mhc_attn_k5_from_fp8_swa: positions too short");
    TORCH_CHECK(row_requests.numel() == 0 || row_requests.size(0) >= T,
                "mhc_attn_k5_from_fp8_swa: row_requests too short");
    TORCH_CHECK(x_scale.size(0) == K / 128 && T_aligned >= T && (T_aligned % 128) == 0,
                "mhc_attn_k5_from_fp8_swa: x_scale shape mismatch");
    TORCH_CHECK(weight.size(1) == K, "mhc_attn_k5_from_fp8_swa: weight K mismatch");
    TORCH_CHECK(q_dim > 0 && kv_dim == 512 && q_dim + kv_dim == N && (q_dim % 128) == 0 && q_dim <= 2048,
                "mhc_attn_k5_from_fp8_swa: requires kv_dim==512, q_dim%128==0, q_dim+kv_dim==N");
    const bool has_req_offs = req_ring_byte_offsets.has_value() && req_ring_byte_offsets->numel() > 0;
    const bool has_req_caps = req_ring_caps.has_value() && req_ring_caps->numel() > 0;
    TORCH_CHECK(has_req_offs == has_req_caps,
                "mhc_attn_k5_from_fp8_swa: req_ring_byte_offsets and req_ring_caps must both be provided or both omitted");
    const std::int64_t* req_offs_ptr = nullptr;
    const std::int32_t* req_caps_ptr = nullptr;
    std::int64_t swa_num_rings = 0;
    if (has_req_offs) {
        const auto& ro = *req_ring_byte_offsets;
        const auto& rc = *req_ring_caps;
        TORCH_CHECK(ro.is_cuda() && ro.device() == dev && ro.scalar_type() == at::kLong &&
                        ro.dim() == 1 && ro.is_contiguous() && ro.size(0) >= req_slot_ids.size(0),
                    "mhc_attn_k5_from_fp8_swa: req_ring_byte_offsets must be contiguous 1D int64 [>=num_reqs]");
        TORCH_CHECK(rc.is_cuda() && rc.device() == dev && rc.scalar_type() == at::kInt &&
                        rc.dim() == 1 && rc.is_contiguous() && rc.size(0) >= req_slot_ids.size(0),
                    "mhc_attn_k5_from_fp8_swa: req_ring_caps must be contiguous 1D int32 [>=num_reqs]");
        TORCH_CHECK(swa_rings.numel() > 0 && reinterpret_cast<std::uintptr_t>(swa_rings.data_ptr()) % 8 == 0,
                    "mhc_attn_k5_from_fp8_swa: ragged swa_rings must be non-empty and 8-byte aligned");
        req_offs_ptr = ro.data_ptr<std::int64_t>();
        req_caps_ptr = rc.data_ptr<std::int32_t>();
        swa_num_rings = req_slot_ids.size(0);
    } else {
        TORCH_CHECK(ring_cap > 0 && ring_cap <= ring_stride_bytes / 528 &&
                        ring_stride_bytes % 8 == 0 &&
                        reinterpret_cast<std::uintptr_t>(swa_rings.data_ptr()) % 8 == 0,
                    "mhc_attn_k5_from_fp8_swa: invalid ring_cap or ring_stride_bytes");
        swa_num_rings = swa_rings.numel() / ring_stride_bytes;
        TORCH_CHECK(swa_num_rings > 0, "mhc_attn_k5_from_fp8_swa: swa_rings too small");
    }

    const std::int32_t* min_pos_ptr = nullptr;
    if (req_min_write_pos.has_value() && req_min_write_pos->numel() > 0) {
        const auto& mwp = *req_min_write_pos;
        TORCH_CHECK(mwp.is_cuda() && mwp.device() == dev && mwp.scalar_type() == at::kInt &&
                        mwp.dim() == 1 && mwp.is_contiguous() && mwp.size(0) >= req_slot_ids.size(0),
                    "mhc_attn_k5_from_fp8_swa: req_min_write_pos must be contiguous 1D int32 [>=num_reqs]");
        min_pos_ptr = mwp.data_ptr<std::int32_t>();
    }

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(weight_scale, N, K, sd);

    const c10::cuda::CUDAGuard guard(dev);
    const auto bf16_opts = q_norm_weight.options();
    at::Tensor qr_out = at::empty({T, q_dim}, bf16_opts);
    at::Tensor kv_out = at::empty({T, kv_dim}, bf16_opts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const void* w_tma_ptr = weight.data_ptr();
    ScaleDesc sd_eff = sd;
    at::Tensor w_al_dyn, sc_al_dyn;
    bool use_ws_e8 = false;
    if (is_e8m0) {
        TORCH_CHECK(sd.bn_shift >= 5 && (sd.bk_shift == 5 || sd.bk_shift == 7),
                    "mhc_attn_k5_from_fp8_swa: E8M0 weight scale requires block_n >= 32 and block_k in {32, 128}");
        auto aligned = align_e8m0_weight_k128(
            weight.data_ptr(), sd, N, K, weight.options(), w_al_dyn, sc_al_dyn, stream);
        w_tma_ptr = aligned.first;
        sd_eff = aligned.second;
        use_ws_e8 = true;
    } else if (sd.is_transposed_k128) {
        use_ws_e8 = true;
    } else {
        TORCH_CHECK(sd.bn_shift == 7 && sd.bk_shift == 7,
                    "mhc_attn_k5_from_fp8_swa: FP32 weight scale must be pre-aligned K128 or 128x128");
        use_ws_e8 = false;
    }

    const CUtensorMap amap = make_fp8_tma_map(x_fp8.data_ptr(), T, K, 64, 128);
    const CUtensorMap wmap = make_fp8_tma_map(w_tma_ptr, N, K, 64, 128);
    const auto* a_scales = reinterpret_cast<const std::uint32_t*>(x_scale.data_ptr());
    auto* qr_ptr = reinterpret_cast<std::uint16_t*>(qr_out.data_ptr());
    auto* kv_ptr = reinterpret_cast<std::uint16_t*>(kv_out.data_ptr());
    const auto* qw_ptr = reinterpret_cast<const std::uint16_t*>(q_norm_weight.data_ptr());
    const auto* kvw_ptr = reinterpret_cast<const std::uint16_t*>(kv_norm_weight.data_ptr());

    if (use_ws_e8) {
        dispatch_mhc_k5_ws<true>(
            amap, wmap, a_scales, sd_eff, qr_ptr, kv_ptr, T, T_aligned, N, K, q_dim, stream);
    } else {
        dispatch_mhc_k5_ws<false>(
            amap, wmap, a_scales, sd_eff, qr_ptr, kv_ptr, T, T_aligned, N, K, q_dim, stream);
    }

    K5SwaInsertParams sp{};
    sp.positions = positions.data_ptr();
    sp.cos_sin_cache = cos_sin_cache.data_ptr<float>();
    sp.cos_sin_rows = cos_sin_cache.size(0);
    sp.cos_sin_stride = cos_sin_cache.stride(0);
    sp.swa_rings = swa_rings.data_ptr<std::uint8_t>();
    sp.req_slot_ids = req_slot_ids.data_ptr();
    sp.row_requests = row_requests.data_ptr();
    sp.req_min_write_pos = min_pos_ptr;
    sp.req_ring_byte_offsets = req_offs_ptr;
    sp.req_ring_caps = req_caps_ptr;
    sp.swa_total_bytes = swa_rings.numel();
    sp.ring_cap = ring_cap;
    sp.ring_mask = (ring_cap > 0 && (ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;
    sp.ring_stride_bytes = ring_stride_bytes;
    sp.num_requests = req_slot_ids.size(0);
    sp.swa_num_rings = swa_num_rings;
    sp.pos_is_i64 = (positions.scalar_type() == at::kLong);
    sp.slot_is_i64 = (req_slot_ids.scalar_type() == at::kLong);
    sp.row_req_is_i64 = (row_requests.scalar_type() == at::kLong);
    sp.has_row_requests = (row_requests.numel() > 0);

    const bool quant_qr_blk128 = (T > 8) && ((q_dim % 128) == 0);
    launch_k5_dual_rmsnorm_quant_qr_swa(
        qr_out, qr_ptr, kv_ptr, qw_ptr, kvw_ptr, T, q_dim, kv_dim,
        static_cast<float>(rms_eps), quant_qr_blk128, sp, stream);
    return std::make_tuple(qr_out, kv_out);
}

std::tuple<at::Tensor, at::Tensor> mhc_attn_k5_small_t_swa_op(
    const at::Tensor& hidden_states,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& q_norm_weight,
    const at::Tensor& kv_norm_weight,
    double rms_eps,
    bool act_blk128,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    at::Tensor swa_rings,
    const at::Tensor& req_slot_ids,
    const at::Tensor& row_requests,
    int64_t ring_cap,
    int64_t ring_stride_bytes,
    const std::optional<at::Tensor>& req_min_write_pos,
    const std::optional<at::Tensor>& req_ring_byte_offsets,
    const std::optional<at::Tensor>& req_ring_caps) {
    const auto dev = hidden_states.device();
    TORCH_CHECK(hidden_states.is_cuda() && weight.device() == dev &&
                    weight_scale.device() == dev && q_norm_weight.device() == dev &&
                    kv_norm_weight.device() == dev && positions.device() == dev &&
                    cos_sin_cache.device() == dev && swa_rings.device() == dev &&
                    req_slot_ids.device() == dev && row_requests.device() == dev,
                "mhc_attn_k5_small_t_swa: all inputs must be on the same CUDA device");
    TORCH_CHECK(hidden_states.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kFloat8_e4m3fn,
                "mhc_attn_k5_small_t_swa: hidden_states must be BF16 and weight float8_e4m3fn");
    TORCH_CHECK(q_norm_weight.dim() == 1 && kv_norm_weight.dim() == 1 &&
                    q_norm_weight.scalar_type() == at::kBFloat16 &&
                    kv_norm_weight.scalar_type() == at::kBFloat16,
                "mhc_attn_k5_small_t_swa: norm weights must be BF16 vectors");
    TORCH_CHECK(hidden_states.dim() == 2 && weight.dim() == 2 &&
                    hidden_states.is_contiguous() && weight.is_contiguous() &&
                    q_norm_weight.is_contiguous() && kv_norm_weight.is_contiguous(),
                "mhc_attn_k5_small_t_swa: K5 inputs must be contiguous 2D/1D");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(hidden_states.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(q_norm_weight.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(kv_norm_weight.data_ptr()) % 16 == 0,
                "mhc_attn_k5_small_t_swa: hidden_states, weight, and norm weights must be 16-byte aligned");
    TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat && cos_sin_cache.dim() == 2 &&
                    cos_sin_cache.size(1) >= 64 && cos_sin_cache.stride(1) == 1 &&
                    cos_sin_cache.stride(0) % 4 == 0 &&
                    reinterpret_cast<std::uintptr_t>(cos_sin_cache.data_ptr()) % 16 == 0,
                "mhc_attn_k5_small_t_swa: cos_sin_cache must be 2D float32 [>=max_pos, >=64]");
    TORCH_CHECK(swa_rings.scalar_type() == at::kByte && swa_rings.is_contiguous(),
                "mhc_attn_k5_small_t_swa: swa_rings must be contiguous uint8");
    TORCH_CHECK(positions.dim() == 1 && positions.is_contiguous() &&
                    (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
                "mhc_attn_k5_small_t_swa: positions must be contiguous 1D int32/int64");
    TORCH_CHECK(req_slot_ids.dim() == 1 && req_slot_ids.is_contiguous() &&
                    (req_slot_ids.scalar_type() == at::kInt || req_slot_ids.scalar_type() == at::kLong),
                "mhc_attn_k5_small_t_swa: req_slot_ids must be contiguous 1D int32/int64");
    TORCH_CHECK(row_requests.dim() == 1 && row_requests.is_contiguous() &&
                    (row_requests.scalar_type() == at::kInt || row_requests.scalar_type() == at::kLong),
                "mhc_attn_k5_small_t_swa: row_requests must be contiguous 1D int32/int64");

    const int T = static_cast<int>(hidden_states.size(0));
    const int K = static_cast<int>(hidden_states.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int q_dim = static_cast<int>(q_norm_weight.size(0));
    const int kv_dim = static_cast<int>(kv_norm_weight.size(0));

    TORCH_CHECK(T >= 1 && T <= 32 && K == 5120 && N <= 4096,
                "mhc_attn_k5_small_t_swa requires 1<=T<=32, K==5120, N<=4096, got T=", T, " K=", K, " N=", N);
    TORCH_CHECK(weight.size(1) == K && q_dim > 0 && kv_dim == 512 && q_dim + kv_dim == N &&
                    (q_dim % 128) == 0 && q_dim <= 2048,
                "mhc_attn_k5_small_t_swa: shape mismatch");
    TORCH_CHECK(positions.size(0) >= T && (row_requests.numel() == 0 || row_requests.size(0) >= T),
                "mhc_attn_k5_small_t_swa: positions/row_requests too short");

    const bool has_req_offs = req_ring_byte_offsets.has_value() && req_ring_byte_offsets->numel() > 0;
    const bool has_req_caps = req_ring_caps.has_value() && req_ring_caps->numel() > 0;
    TORCH_CHECK(has_req_offs == has_req_caps,
                "mhc_attn_k5_small_t_swa: req_ring_byte_offsets and req_ring_caps mismatch");
    const std::int64_t* req_offs_ptr = nullptr;
    const std::int32_t* req_caps_ptr = nullptr;
    std::int64_t swa_num_rings = 0;
    if (has_req_offs) {
        const auto& ro = *req_ring_byte_offsets;
        const auto& rc = *req_ring_caps;
        TORCH_CHECK(ro.is_cuda() && ro.device() == dev && ro.scalar_type() == at::kLong &&
                        ro.dim() == 1 && ro.is_contiguous() && ro.size(0) >= req_slot_ids.size(0),
                    "mhc_attn_k5_small_t_swa: invalid req_ring_byte_offsets");
        TORCH_CHECK(rc.is_cuda() && rc.device() == dev && rc.scalar_type() == at::kInt &&
                        rc.dim() == 1 && rc.is_contiguous() && rc.size(0) >= req_slot_ids.size(0),
                    "mhc_attn_k5_small_t_swa: invalid req_ring_caps");
        TORCH_CHECK(swa_rings.numel() > 0 && reinterpret_cast<std::uintptr_t>(swa_rings.data_ptr()) % 8 == 0,
                    "mhc_attn_k5_small_t_swa: ragged swa_rings must be non-empty and 8-byte aligned");
        req_offs_ptr = ro.data_ptr<std::int64_t>();
        req_caps_ptr = rc.data_ptr<std::int32_t>();
        swa_num_rings = req_slot_ids.size(0);
    } else {
        TORCH_CHECK(ring_cap > 0 && ring_cap <= ring_stride_bytes / 528 &&
                        ring_stride_bytes % 8 == 0 &&
                        reinterpret_cast<std::uintptr_t>(swa_rings.data_ptr()) % 8 == 0,
                    "mhc_attn_k5_small_t_swa: invalid ring_cap or ring_stride_bytes");
        swa_num_rings = swa_rings.numel() / ring_stride_bytes;
        TORCH_CHECK(swa_num_rings > 0, "mhc_attn_k5_small_t_swa: swa_rings too small");
    }

    const std::int32_t* min_pos_ptr = nullptr;
    if (req_min_write_pos.has_value() && req_min_write_pos->numel() > 0) {
        const auto& mwp = *req_min_write_pos;
        TORCH_CHECK(mwp.is_cuda() && mwp.device() == dev && mwp.scalar_type() == at::kInt &&
                        mwp.dim() == 1 && mwp.is_contiguous() && mwp.size(0) >= req_slot_ids.size(0),
                    "mhc_attn_k5_small_t_swa: invalid req_min_write_pos");
        min_pos_ptr = mwp.data_ptr<std::int32_t>();
    }

    ScaleDesc sd{};
    const bool is_e8m0 = parse_scale_desc(weight_scale, N, K, sd);

    const c10::cuda::CUDAGuard guard(dev);
    const auto bf16_opts = hidden_states.options();
    at::Tensor qr_out = at::empty({T, q_dim}, bf16_opts);
    at::Tensor kv_out = at::empty({T, kv_dim}, bf16_opts);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const auto* x_ptr = reinterpret_cast<const std::uint16_t*>(hidden_states.data_ptr());
    const auto* w_ptr = reinterpret_cast<const std::uint8_t*>(weight.data_ptr());
    const auto* qw_ptr = reinterpret_cast<const std::uint16_t*>(q_norm_weight.data_ptr());
    const auto* kvw_ptr = reinterpret_cast<const std::uint16_t*>(kv_norm_weight.data_ptr());
    auto* qr_ptr = reinterpret_cast<std::uint16_t*>(qr_out.data_ptr());
    auto* kv_ptr = reinterpret_cast<std::uint16_t*>(kv_out.data_ptr());

    auto launch_gemm = [&](auto e8_tag) {
        constexpr bool IS_E8M0 = decltype(e8_tag)::value;
        if (T == 1) {
            constexpr int kWarps = 4;
            launch_maybe_pdl(
                attn_proj_multirow_w8a16_kernel<1, IS_E8M0, kWarps, false, true, false, true, true, true, false>,
                dim3(N / kWarps, 1, 1), dim3(kWarps * 32, 1, 1), 0, stream, true,
                x_ptr, w_ptr, sd, qr_ptr, kv_ptr, T, N, K, K, N, q_dim,
                ScratchPtrs{}, static_cast<const std::uint16_t*>(nullptr),
                static_cast<const std::uint16_t*>(nullptr), 0.0f);
            return;
        }
        const bool blk_ge_32 = (sd.bn_shift >= 5);
        const ScratchPtrs no_scr{};
        auto launch_t = [&](auto blk_tag) {
            constexpr bool BLK = decltype(blk_tag)::value;
            if (T <= 8) {
                launch_maybe_pdl(
                    attn_proj_mma_w8a16_kernel<8, IS_E8M0, 2, 20, false, true, false, true, true, false, BLK, false, false, false>,
                    dim3(N / 16, 1, 1), dim3(20 * 32, 1, 1), 0, stream, true,
                    x_ptr, w_ptr, sd, qr_ptr, kv_ptr, T, N, K, K, N, q_dim,
                    static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0);
            } else if (T <= 16) {
                launch_maybe_pdl(
                    attn_proj_mma128b_w8a16_kernel<16, IS_E8M0, 2, 20, false, true, false, true, true, false, BLK, false, false, false, false>,
                    dim3(N / 16, 1, 1), dim3(20 * 32, 1, 1), 0, stream, true,
                    x_ptr, w_ptr, sd, qr_ptr, kv_ptr, T, N, K, K, N, q_dim,
                    static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0,
                    no_scr, qw_ptr, kvw_ptr, static_cast<float>(rms_eps));
            } else {
                launch_maybe_pdl(
                    attn_proj_mma_w8a16_kernel<32, IS_E8M0, 2, 20, false, true, false, true, true, false, BLK, false, false, false>,
                    dim3(N / 16, 1, 1), dim3(20 * 32, 1, 1), 0, stream, true,
                    x_ptr, w_ptr, sd, qr_ptr, kv_ptr, T, N, K, K, N, q_dim,
                    static_cast<const void*>(nullptr), false, RopeCacheArg{}, 0, 0);
            }
        };
        if (blk_ge_32) launch_t(std::true_type{});
        else launch_t(std::false_type{});
    };

    const bool prealigned = (!is_e8m0 && sd.is_transposed_k128);
    if (prealigned && T > 16) {
        constexpr int T_aligned = 128;
        at::Tensor x_fp8_dyn, x_sc_dyn;
        std::uint8_t* x_fp8_ptr = nullptr;
        std::uint32_t* x_sc_ptr = nullptr;
        static std::array<StaticScratchOwner, kMaxScratchDevices> mhc_k5_small_static_owners;
        const int dev_idx = dev.index();
        if (dev_idx >= 0 && dev_idx < kMaxScratchDevices &&
            allow_static_scratch_for_stream(mhc_k5_small_static_owners[dev_idx], stream)) {
            TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&x_fp8_ptr), g_mhc_k5_small_act_fp8) == cudaSuccess);
            TORCH_CHECK(cudaGetSymbolAddress(reinterpret_cast<void**>(&x_sc_ptr), g_mhc_k5_small_act_scales) == cudaSuccess);
        } else {
            x_fp8_dyn = at::empty({T, K}, bf16_opts.dtype(at::kByte));
            x_sc_dyn = at::empty({K / 128, T_aligned}, bf16_opts.dtype(at::kInt));
            x_fp8_ptr = x_fp8_dyn.data_ptr<std::uint8_t>();
            x_sc_ptr = reinterpret_cast<std::uint32_t*>(x_sc_dyn.data_ptr<std::int32_t>());
        }
        const dim3 q_grid(K / 128, (T_aligned + 7) / 8, 1);
        launch_sm90_kernel(
            fp8_quant_act_128_mid_t_kernel<true, false>, q_grid, dim3(128, 1, 1), 0, stream, 1, false,
            x_ptr, x_fp8_ptr, x_sc_ptr, T, K, T_aligned);
        const CUtensorMap amap = make_fp8_tma_map(x_fp8_ptr, T, K, 64, 128);
        const CUtensorMap wmap = make_fp8_tma_map(weight.data_ptr(), N, K, 64, 128);
        dispatch_mhc_k5_ws<true>(
            amap, wmap, x_sc_ptr, sd, qr_ptr, kv_ptr, T, T_aligned, N, K, q_dim, stream);
    } else if (is_e8m0) {
        launch_gemm(std::true_type{});
    } else {
        launch_gemm(std::false_type{});
    }

    K5SwaInsertParams sp{};
    sp.positions = positions.data_ptr();
    sp.cos_sin_cache = cos_sin_cache.data_ptr<float>();
    sp.cos_sin_rows = cos_sin_cache.size(0);
    sp.cos_sin_stride = cos_sin_cache.stride(0);
    sp.swa_rings = swa_rings.data_ptr<std::uint8_t>();
    sp.req_slot_ids = req_slot_ids.data_ptr();
    sp.row_requests = row_requests.data_ptr();
    sp.req_min_write_pos = min_pos_ptr;
    sp.req_ring_byte_offsets = req_offs_ptr;
    sp.req_ring_caps = req_caps_ptr;
    sp.swa_total_bytes = swa_rings.numel();
    sp.ring_cap = ring_cap;
    sp.ring_mask = (ring_cap > 0 && (ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : -1;
    sp.ring_stride_bytes = ring_stride_bytes;
    sp.num_requests = req_slot_ids.size(0);
    sp.swa_num_rings = swa_num_rings;
    sp.pos_is_i64 = (positions.scalar_type() == at::kLong);
    sp.slot_is_i64 = (req_slot_ids.scalar_type() == at::kLong);
    sp.row_req_is_i64 = (row_requests.scalar_type() == at::kLong);
    sp.has_row_requests = (row_requests.numel() > 0);

    const bool quant_qr_blk128 =
        ((q_dim % 128) == 0) && (prealigned ? (T > 8) : (T > 16 && act_blk128));
    launch_k5_dual_rmsnorm_quant_qr_swa(
        qr_out, qr_ptr, kv_ptr, qw_ptr, kvw_ptr, T, q_dim, kv_dim,
        static_cast<float>(rms_eps), quant_qr_blk128, sp, stream);
    return std::make_tuple(qr_out, kv_out);
}
#else
std::tuple<at::Tensor, at::Tensor> mhc_attn_k5_from_fp8_op(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    double) {
    TORCH_CHECK(false, "mhc_attn_k5_from_fp8 requires KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ=1");
}

std::tuple<at::Tensor, at::Tensor> mhc_attn_k5_from_fp8_swa_op(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    double,
    const at::Tensor&,
    const at::Tensor&,
    at::Tensor,
    const at::Tensor&,
    const at::Tensor&,
    int64_t,
    int64_t,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&) {
    TORCH_CHECK(false, "mhc_attn_k5_from_fp8_swa requires KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ=1");
}

std::tuple<at::Tensor, at::Tensor> mhc_attn_k5_small_t_swa_op(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    double,
    bool,
    const at::Tensor&,
    const at::Tensor&,
    at::Tensor,
    const at::Tensor&,
    const at::Tensor&,
    int64_t,
    int64_t,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&) {
    TORCH_CHECK(false, "mhc_attn_k5_small_t_swa requires KEEL_DEEPSEEK_V41_ENABLE_ATTN_PROJ=1");
}
#endif

}  // namespace keel_deepseek_v41::mhc
