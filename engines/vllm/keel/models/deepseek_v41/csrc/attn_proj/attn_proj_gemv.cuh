#pragma once

#include "attn_proj_common.cuh"

namespace keel_deepseek_v41::attn_proj {

// Non-volatile streaming cache-bypass loads for FP8 weights so 5-10 MB weight
// streams do not evict L1/L2-hot BF16 activations (T=1..16).
__device__ __forceinline__ uint4 ld_global_cs_u4(const void* addr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(addr));
    return v;
}

__device__ __forceinline__ uint2 ld_global_cs_u2(const void* addr) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(addr));
    return v;
}

// High-bandwidth vectorized row-major W8A16 Warp-GEMV for T = 1..8.
//
// Design:
// - 8 warps (256 threads) per CTA, 16 lanes per output row -> 256 consecutive
// FP8 bytes (two full 128-byte cache lines) per row per step, BN = 16 rows/CTA.
// - Low register pressure (32-48 regs/thread, zero stack spills) sustains 32+
// warps/SM, keeping BF16 activations in Hopper's 256 KiB L1 cache with
// zero SMEM staging and zero __syncthreads() in the K-loop.
template <
    int T_MAX,
    bool IS_E8M0,
    int SPLIT_K,
    bool IS_GROUPED,
    bool FUSE_K5_NORM,
    bool OUT_FP32,
    bool PDL_WAIT,
    bool PDL_TRIGGER,
    bool FUSE_Q_ROPE = false>
__global__ void __launch_bounds__(256) attn_proj_gemv_kernel(
    const std::uint16_t* __restrict__ x_ptr,
    const std::uint8_t* __restrict__ w_ptr,
    ScaleDesc scale_desc,
    ScratchPtrs scratch,
    void* __restrict__ out0_ptr,
    void* __restrict__ out1_ptr,
    const std::uint16_t* __restrict__ q_norm_w,
    const std::uint16_t* __restrict__ kv_norm_w,
    int T,
    int N,
    int K,
    int x_row_stride,
    int group_n_size,
    int q_dim,
    float rms_eps,
    const void* __restrict__ positions_ptr = nullptr,
    bool pos_is_i64 = true,
    RopeCacheArg cos_sin = {},
    int head_dim = 512,
    int nope_dim = 448) {
    constexpr int kThreads = 256;
    constexpr int kWarps = 8;
    constexpr int kLanesPerRow = 16;
    constexpr int kRowsPerWarp = kWarpSize / kLanesPerRow;  // 2
    constexpr int kBN = kWarps * kRowsPerWarp;              // 16

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row_in_warp = lane_id >> 4;  // 0..1
    const int lane_in_row = lane_id & 15;  // 0..15

    const int n_tile = blockIdx.x;
    const int split_id = (SPLIT_K > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int n_tile_base = n_tile * kBN;

    const int group_id = IS_GROUPED ? (n_tile_base / group_n_size) : 0;
    const int x_group_offset = IS_GROUPED ? (group_id * K) : 0;

    const int total_k_chunks = K >> 8;
    const int chunks_per_split = (total_k_chunks + SPLIT_K - 1) / SPLIT_K;
    const int k_begin = (split_id * chunks_per_split) << 8;
    const int k_end_raw = ((split_id + 1) * chunks_per_split) << 8;
    const int k_end = (k_end_raw < K) ? k_end_raw : K;

    const int local_n = warp_id * kRowsPerWarp + row_in_warp;
    const int row = n_tile_base + local_n;

    const std::uint8_t* w_base =
        w_ptr + static_cast<std::int64_t>(row) * K + k_begin + lane_in_row * 16;
    const std::uint16_t* x_base = x_ptr + x_group_offset + k_begin + lane_in_row * 16;

    uint4 w_cur;
    float ws_cur = 0.0f;
    if (k_begin < k_end) {
        w_cur = ld_global_cs_u4(w_base);
        ws_cur = load_weight_scale<IS_E8M0>(scale_desc, row, k_begin + lane_in_row * 16);
    }
    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    float acc[T_MAX];
#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        acc[t] = 0.0f;
    }

    const int k_steps = (k_end - k_begin) >> 8;

#pragma unroll 2
    for (int step = 0; step < k_steps; ++step) {
        const int k_off = step << 8;

        uint4 w_nxt;
        float ws_nxt = 0.0f;
        if (step + 1 < k_steps) {
            const int next_off = (step + 1) << 8;
            w_nxt = ld_global_cs_u4(w_base + next_off);
            ws_nxt = load_weight_scale<IS_E8M0>(scale_desc, row, k_begin + next_off + lane_in_row * 16);
        }

        const float2 f0 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.x));
        const float2 f1 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.x >> 16));
        const float2 f2 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.y));
        const float2 f3 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.y >> 16));
        const float2 f4 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.z));
        const float2 f5 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.z >> 16));
        const float2 f6 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.w));
        const float2 f7 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.w >> 16));

#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                const std::uint16_t* xr = x_base + static_cast<std::int64_t>(t) * x_row_stride + k_off;
                const uint4 x_lo = PDL_WAIT ? ld_global_u4_coherent(xr) : __ldg(reinterpret_cast<const uint4*>(xr));
                const uint4 x_hi = PDL_WAIT ? ld_global_u4_coherent(xr + 8) : __ldg(reinterpret_cast<const uint4*>(xr + 8));

                float d0 = f0.x * bf16_low_to_f32(x_lo.x);
                float d1 = f0.y * bf16_high_to_f32(x_lo.x);
                float d2 = f1.x * bf16_low_to_f32(x_lo.y);
                float d3 = f1.y * bf16_high_to_f32(x_lo.y);
                d0 = fmaf(f2.x, bf16_low_to_f32(x_lo.z), d0);
                d1 = fmaf(f2.y, bf16_high_to_f32(x_lo.z), d1);
                d2 = fmaf(f3.x, bf16_low_to_f32(x_lo.w), d2);
                d3 = fmaf(f3.y, bf16_high_to_f32(x_lo.w), d3);
                d0 = fmaf(f4.x, bf16_low_to_f32(x_hi.x), d0);
                d1 = fmaf(f4.y, bf16_high_to_f32(x_hi.x), d1);
                d2 = fmaf(f5.x, bf16_low_to_f32(x_hi.y), d2);
                d3 = fmaf(f5.y, bf16_high_to_f32(x_hi.y), d3);
                d0 = fmaf(f6.x, bf16_low_to_f32(x_hi.z), d0);
                d1 = fmaf(f6.y, bf16_high_to_f32(x_hi.z), d1);
                d2 = fmaf(f7.x, bf16_low_to_f32(x_hi.w), d2);
                d3 = fmaf(f7.y, bf16_high_to_f32(x_hi.w), d3);
                acc[t] = fmaf((d0 + d1) + (d2 + d3), ws_cur, acc[t]);
            }
        }
        w_cur = w_nxt;
        ws_cur = ws_nxt;
    }

#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float v = acc[t];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            acc[t] = v;
        }
    }

    if constexpr (SPLIT_K == 1 && !FUSE_K5_NORM) {
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        if constexpr (FUSE_Q_ROPE) {
            const int in_head = row & (head_dim - 1);
            const bool is_rope = (in_head >= nope_dim);
            std::uint16_t* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
            if (is_rope) {
                const int rope_half = (head_dim - nope_dim) >> 1;
                const int p_idx = (in_head - nope_dim) >> 1;
#pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    if (t < T) {
                        const float self_bf = bf16_bits_to_f32(f32_to_bf16_bits(acc[t]));
                        const float peer_bf = __shfl_xor_sync(0xffffffffu, self_bf, 16);
                        if (lane_in_row == 0) {
                            const std::int64_t pos = pos_is_i64
                                ? __ldg(static_cast<const std::int64_t*>(positions_ptr) + t)
                                : static_cast<std::int64_t>(__ldg(static_cast<const std::int32_t*>(positions_ptr) + t));
                            if (pos >= 0 && pos < cos_sin.rows) {
                                const float* cs = cos_sin.ptr + pos * (rope_half * 2);
                                const float c = __ldg(cs + p_idx);
                                const float s = __ldg(cs + rope_half + p_idx);
                                const float ev = (row_in_warp == 0) ? self_bf : peer_bf;
                                const float od = (row_in_warp == 0) ? peer_bf : self_bf;
                                const float rot = (row_in_warp == 0) ? (ev * c - od * s) : (od * c + ev * s);
                                out_bf16[static_cast<std::int64_t>(t) * N + row] = f32_to_bf16_bits(rot);
                            } else {
                                out_bf16[static_cast<std::int64_t>(t) * N + row] = 0u;
                            }
                        }
                    }
                }
            } else if (lane_in_row == 0) {
#pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    if (t < T) {
                        out_bf16[static_cast<std::int64_t>(t) * N + row] = f32_to_bf16_bits(acc[t]);
                    }
                }
            }
            return;
        }
        if (lane_in_row == 0) {
            if constexpr (OUT_FP32) {
                float* out_f32 = static_cast<float*>(out0_ptr);
#pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    if (t < T) {
                        out_f32[static_cast<std::int64_t>(t) * N + row] = acc[t];
                    }
                }
            } else {
                std::uint16_t* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
#pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    if (t < T) {
                        out_bf16[static_cast<std::int64_t>(t) * N + row] = f32_to_bf16_bits(acc[t]);
                    }
                }
            }
        }
        return;
    }

    __shared__ alignas(16) float smem_out[T_MAX * kBN];
    __shared__ std::uint32_t smem_flag;
    __shared__ float smem_inv_rms[kMaxSmallT];

    if (lane_in_row == 0) {
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                smem_out[t * kBN + local_n] = acc[t];
            }
        }
    }
    __syncthreads();

    if constexpr (SPLIT_K > 1) {
        const int elems = T * kBN;
        const int tile_slot_stride = SPLIT_K * T * kBN;
        float* my_dst = scratch.splitk_buf + n_tile * tile_slot_stride + split_id * elems;
        for (int i = tid; i < elems; i += kThreads) {
            my_dst[i] = smem_out[i];
        }
        if (!arrive_last_cta(&scratch.splitk_counters[n_tile], SPLIT_K, &smem_flag)) {
            return;
        }
        const float* tile_base = scratch.splitk_buf + n_tile * tile_slot_stride;
        for (int i = tid; i < elems; i += kThreads) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < SPLIT_K; ++s) {
                sum += tile_base[s * elems + i];
            }
            smem_out[i] = sum;
        }
        __syncthreads();
    }

    if constexpr (PDL_TRIGGER) {
        pdl_trigger();
    }

    if constexpr (FUSE_K5_NORM) {
        const bool is_q = (n_tile_base < q_dim);
        std::uint16_t* seg_out = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
        const int seg_dim = is_q ? q_dim : (N - q_dim);
        const int seg_n_base = is_q ? n_tile_base : (n_tile_base - q_dim);

        const int half_warp = tid >> 4;
        const int hw_lane = tid & 15;
        const unsigned hw_mask = (half_warp & 1) ? 0xffff0000u : 0x0000ffffu;
        for (int t = half_warp; t < T; t += 16) {
            const std::uint16_t b = f32_to_bf16_bits(smem_out[t * kBN + hw_lane]);
            seg_out[t * seg_dim + seg_n_base + hw_lane] = b;
            const float xf = bf16_bits_to_f32(b);
            float sq = xf * xf;
            sq += __shfl_xor_sync(hw_mask, sq, 8);
            sq += __shfl_xor_sync(hw_mask, sq, 4);
            sq += __shfl_xor_sync(hw_mask, sq, 2);
            sq += __shfl_xor_sync(hw_mask, sq, 1);
            if (hw_lane == 0) {
                scratch.k5_sq_partials[n_tile * kMaxSmallT + t] = sq;
            }
        }

        const int seg_id = is_q ? 0 : 1;
        const int tile_begin = is_q ? 0 : (q_dim / kBN);
        const int num_seg_tiles = seg_dim / kBN;
        if (arrive_last_cta(&scratch.k5_norm_counters[seg_id], num_seg_tiles, &smem_flag)) {
            k5_finish_segment_rmsnorm<kThreads>(
                seg_out,
                is_q ? q_norm_w : kv_norm_w,
                scratch.k5_sq_partials,
                T,
                seg_dim,
                tile_begin,
                num_seg_tiles,
                rms_eps,
                smem_inv_rms);
        }
    } else if constexpr (OUT_FP32) {
        float* out_f32 = static_cast<float*>(out0_ptr);
        const int elems = T * kBN;
        for (int i = tid; i < elems; i += kThreads) {
            const int t = i / kBN;
            const int c = i - t * kBN;
            out_f32[t * N + n_tile_base + c] = smem_out[i];
        }
    } else {
        std::uint16_t* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
        const int elems = T * kBN;
        for (int i = tid; i < elems; i += kThreads) {
            const int t = i / kBN;
            const int c = i - t * kBN;
            out_bf16[t * N + n_tile_base + c] = f32_to_bf16_bits(smem_out[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Quant, Zero-Cluster, Zero-SplitK Multi-Row K5 + DualRMSNorm 1-Kernel.
//
// 8 warps (256 threads) per CTA, 1 warp (32 lanes) per output row -> kBN = 8,
// 512 consecutive FP8 bytes (4 full 128B cache lines) per warp per K-step.
// For K5 (N=1792, K=5120): 224 CTAs fit in 1 wave at 2 CTAs/SM on a 132-SM device, 10 steps/CTA,
// ZERO split-K writes/barriers, and warp-parallel last-CTA DualRMSNorm.
// ---------------------------------------------------------------------------
template <int T_MAX, bool IS_E8M0, int WARPS = 8, bool FUSED_NORM = true>
__global__ void __launch_bounds__(WARPS * 32, 2) attn_proj_k5_fused_gemv_kernel(
    const std::uint16_t* __restrict__ x_ptr,
    const std::uint8_t* __restrict__ w_ptr,
    ScaleDesc scale_desc,
    ScratchPtrs scratch,
    std::uint16_t* __restrict__ qr_out,
    std::uint16_t* __restrict__ kv_out,
    const std::uint16_t* __restrict__ q_norm_w,
    const std::uint16_t* __restrict__ kv_norm_w,
    int T,
    int N,
    int K,
    int q_dim,
    float rms_eps) {
    constexpr int kThreads = WARPS * 32;
    constexpr int kBN = WARPS;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..7 -> output row within tile
    const int lane_id = tid & 31;   // 0..31 -> 16 consecutive K elements each (512/step)

    const int n_tile = static_cast<int>(blockIdx.x);
    const int n_tile_base = n_tile * kBN;
    const int row = n_tile_base + warp_id;

    const std::uint8_t* w_base =
        w_ptr + static_cast<std::int64_t>(row) * K + lane_id * 16;
    const std::uint16_t* x_base = x_ptr + lane_id * 16;

    float acc[T_MAX];
#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        acc[t] = 0.0f;
    }

    const int k_steps = K >> 9;  // K / 512
#pragma unroll 2
    for (int step = 0; step < k_steps; ++step) {
        const int k_off = step << 9;
        const int k_col = k_off + lane_id * 16;

        const uint4 w_vec = __ldg(reinterpret_cast<const uint4*>(w_base + k_off));
        const float ws = load_weight_scale<IS_E8M0>(scale_desc, row, k_col);

        const float2 f0 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_vec.x));
        const float2 f1 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_vec.x >> 16));
        const float2 f2 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_vec.y));
        const float2 f3 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_vec.y >> 16));
        const float2 f4 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_vec.z));
        const float2 f5 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_vec.z >> 16));
        const float2 f6 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_vec.w));
        const float2 f7 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_vec.w >> 16));

#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                const std::uint16_t* xr = x_base + static_cast<std::int64_t>(t) * K + k_off;
                const uint4 x_lo = __ldg(reinterpret_cast<const uint4*>(xr));
                const uint4 x_hi = __ldg(reinterpret_cast<const uint4*>(xr + 8));

                float d0 = f0.x * bf16_low_to_f32(x_lo.x);
                float d1 = f0.y * bf16_high_to_f32(x_lo.x);
                float d2 = f1.x * bf16_low_to_f32(x_lo.y);
                float d3 = f1.y * bf16_high_to_f32(x_lo.y);

                d0 = fmaf(f2.x, bf16_low_to_f32(x_lo.z), d0);
                d1 = fmaf(f2.y, bf16_high_to_f32(x_lo.z), d1);
                d2 = fmaf(f3.x, bf16_low_to_f32(x_lo.w), d2);
                d3 = fmaf(f3.y, bf16_high_to_f32(x_lo.w), d3);

                d0 = fmaf(f4.x, bf16_low_to_f32(x_hi.x), d0);
                d1 = fmaf(f4.y, bf16_high_to_f32(x_hi.x), d1);
                d2 = fmaf(f5.x, bf16_low_to_f32(x_hi.y), d2);
                d3 = fmaf(f5.y, bf16_high_to_f32(x_hi.y), d3);

                d0 = fmaf(f6.x, bf16_low_to_f32(x_hi.z), d0);
                d1 = fmaf(f6.y, bf16_high_to_f32(x_hi.z), d1);
                d2 = fmaf(f7.x, bf16_low_to_f32(x_hi.w), d2);
                d3 = fmaf(f7.y, bf16_high_to_f32(x_hi.w), d3);

                acc[t] = fmaf((d0 + d1) + (d2 + d3), ws, acc[t]);
            }
        }
    }

    const bool is_q = (n_tile_base < q_dim);
    std::uint16_t* seg_out = is_q ? qr_out : kv_out;
    const int seg_dim = is_q ? q_dim : (N - q_dim);
    const int seg_n_base = is_q ? n_tile_base : (n_tile_base - q_dim);

    if constexpr (!FUSED_NORM) {
        __shared__ alignas(16) std::uint16_t smem_bf16[T_MAX * kBN];
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                float v = acc[t];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane_id == 0) {
                    smem_bf16[t * kBN + warp_id] = f32_to_bf16_bits(v);
                }
            }
        }
        __syncthreads();
        if (tid < T) {
            static_assert(kBN == 8);
            *reinterpret_cast<uint4*>(seg_out + static_cast<std::int64_t>(tid) * seg_dim + seg_n_base) =
                *reinterpret_cast<const uint4*>(&smem_bf16[tid * kBN]);
        }
    } else {
        __shared__ float smem_sq[T_MAX * kBN];
        __shared__ std::uint32_t smem_flag;
        __shared__ float smem_inv_rms[kMaxSmallT];

#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                float v = acc[t];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane_id == 0) {
                    const std::uint16_t b = f32_to_bf16_bits(v);
                    seg_out[static_cast<std::int64_t>(t) * seg_dim + seg_n_base + warp_id] = b;
                    const float xf = bf16_bits_to_f32(b);
                    smem_sq[t * kBN + warp_id] = xf * xf;
                }
            }
        }
        __syncthreads();

        if (tid < T) {
            float s = 0.0f;
#pragma unroll
            for (int r = 0; r < kBN; ++r) {
                s += smem_sq[tid * kBN + r];
            }
            scratch.k5_sq_partials[n_tile * kMaxSmallT + tid] = s;
        }

        const int seg_id = is_q ? 0 : 1;
        const int tile_begin = is_q ? 0 : (q_dim / kBN);
        const int num_seg_tiles = seg_dim / kBN;
        if (arrive_last_cta(&scratch.k5_norm_counters[seg_id], num_seg_tiles, &smem_flag)) {
            k5_finish_segment_rmsnorm<kThreads>(
                seg_out,
                is_q ? q_norm_w : kv_norm_w,
                scratch.k5_sq_partials,
                T,
                seg_dim,
                tile_begin,
                num_seg_tiles,
                rms_eps,
                smem_inv_rms);
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Quant, Zero-Cluster, Zero-SplitK, Software-Pipelined Multi-Row
// 32-lane/row W8A16 GEMV for K5 (K=5120), WO_A (K=4096), and WO_B (K=1024/2048).
//
// - 1 warp (32 lanes) per output row -> 512 consecutive FP8 bytes (4 x 128B cache
// lines) per step via non-polluting `ld.global.cs.v4.u32` + 2-stage prefetch.
// - Weight bytes are loaded & unpacked ONCE and reused across all T <= 8 tokens.
// - WARPS in {2, 4, 8} yields 256..896 CTAs on a 132-SM device (2..7 CTAs/SM, 95%+ SM balance),
// ZERO split-K global writes, ZERO atomics!
// - Strict PDL support: when PDL_WAIT=true, weight prefetch issues BEFORE pdl_wait()
// and all x loads AFTER pdl_wait() use ld_global_u4_coherent().
// ---------------------------------------------------------------------------
template <
    int T_MAX,
    bool IS_E8M0,
    int WARPS,
    bool IS_GROUPED,
    bool IS_K5,
    bool OUT_FP32,
    bool PDL_WAIT,
    bool PDL_TRIGGER,
    bool EXACT_T = false,
    bool FUSE_K5_NORM = false>
__global__ void __launch_bounds__(WARPS * 32) attn_proj_multirow_w8a16_kernel(
    const std::uint16_t* __restrict__ x_ptr,
    const std::uint8_t* __restrict__ w_ptr,
    ScaleDesc scale_desc,
    void* __restrict__ out0_ptr,
    void* __restrict__ out1_ptr,
    int T,
    int N,
    int K,
    int x_row_stride,
    int group_n_size,
    int q_dim,
    ScratchPtrs k5_scratch = {},
    const std::uint16_t* __restrict__ q_norm_w = nullptr,
    const std::uint16_t* __restrict__ kv_norm_w = nullptr,
    float rms_eps = 0.0f) {
    static_assert(WARPS == 2 || WARPS == 4 || WARPS == 8);
    // PDL Iron Rule: if a non-K5 kernel sets ProgrammaticStreamSerialization=1 (PDL_TRIGGER),
    // it MUST wait on any preceding PDL kernel via PDL_WAIT=true.
    static_assert(!PDL_TRIGGER || PDL_WAIT || IS_K5);
    static_assert(!FUSE_K5_NORM || (IS_K5 && !OUT_FP32));
    constexpr int kThreads = WARPS * 32;
    constexpr int kBN = WARPS;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int n_tile = static_cast<int>(blockIdx.x);
    const int n_tile_base = n_tile * kBN;
    const int row = n_tile_base + warp_id;

    const int group_id = IS_GROUPED ? (n_tile_base / group_n_size) : 0;
    const int x_group_offset = IS_GROUPED ? (group_id * K) : 0;

    const std::uint8_t* w_base = w_ptr + static_cast<std::int64_t>(row) * K + lane_id * 16;
    const std::uint16_t* x_base = x_ptr + x_group_offset + lane_id * 16;

    // Issue step-0 streaming weight + scale load BEFORE pdl_wait() to hide HBM latency!
    uint4 w_cur = ld_global_cs_u4(w_base);
    float ws_cur = load_weight_scale<IS_E8M0>(scale_desc, row, lane_id * 16);

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    float acc[T_MAX];
#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        acc[t] = 0.0f;
    }

    const int k_steps = K >> 9;  // K / 512
#pragma unroll 2
    for (int step = 0; step < k_steps; ++step) {
        const int k_off = step << 9;

        // Hoist x loads before w_nxt (safe for T_MAX <= 2 -> only 4 uint4 regs, zero spills!)
        // so PDL_WAIT's coherent loads never stall the next-step streaming weight prefetch.
        uint4 x_lo[T_MAX];
        uint4 x_hi[T_MAX];
#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (EXACT_T || t < T) {
                const std::uint16_t* xr = x_base + static_cast<std::int64_t>(t) * x_row_stride + k_off;
                x_lo[t] = PDL_WAIT ? ld_global_u4_coherent(xr) : __ldg(reinterpret_cast<const uint4*>(xr));
                x_hi[t] = PDL_WAIT ? ld_global_u4_coherent(xr + 8) : __ldg(reinterpret_cast<const uint4*>(xr + 8));
            }
        }

        uint4 w_nxt;
        float ws_nxt = 0.0f;
        if (step + 1 < k_steps) {
            const int next_off = (step + 1) << 9;
            w_nxt = ld_global_cs_u4(w_base + next_off);
            ws_nxt = load_weight_scale<IS_E8M0>(scale_desc, row, next_off + lane_id * 16);
        }

        const float2 f0 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.x));
        const float2 f1 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.x >> 16));
        const float2 f2 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.y));
        const float2 f3 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.y >> 16));
        const float2 f4 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.z));
        const float2 f5 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.z >> 16));
        const float2 f6 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.w));
        const float2 f7 = cvt_e4m3x2_to_f32x2(static_cast<std::uint16_t>(w_cur.w >> 16));

#pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (EXACT_T || t < T) {
                float d0 = f0.x * bf16_low_to_f32(x_lo[t].x);
                float d1 = f0.y * bf16_high_to_f32(x_lo[t].x);
                float d2 = f1.x * bf16_low_to_f32(x_lo[t].y);
                float d3 = f1.y * bf16_high_to_f32(x_lo[t].y);
                d0 = fmaf(f2.x, bf16_low_to_f32(x_lo[t].z), d0);
                d1 = fmaf(f2.y, bf16_high_to_f32(x_lo[t].z), d1);
                d2 = fmaf(f3.x, bf16_low_to_f32(x_lo[t].w), d2);
                d3 = fmaf(f3.y, bf16_high_to_f32(x_lo[t].w), d3);
                d0 = fmaf(f4.x, bf16_low_to_f32(x_hi[t].x), d0);
                d1 = fmaf(f4.y, bf16_high_to_f32(x_hi[t].x), d1);
                d2 = fmaf(f5.x, bf16_low_to_f32(x_hi[t].y), d2);
                d3 = fmaf(f5.y, bf16_high_to_f32(x_hi[t].y), d3);
                d0 = fmaf(f6.x, bf16_low_to_f32(x_hi[t].z), d0);
                d1 = fmaf(f6.y, bf16_high_to_f32(x_hi[t].z), d1);
                d2 = fmaf(f7.x, bf16_low_to_f32(x_hi[t].w), d2);
                d3 = fmaf(f7.y, bf16_high_to_f32(x_hi[t].w), d3);
                acc[t] = fmaf((d0 + d1) + (d2 + d3), ws_cur, acc[t]);
            }
        }
        w_cur = w_nxt;
        ws_cur = ws_nxt;
    }

#pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (EXACT_T || t < T) {
            float v = acc[t];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            acc[t] = v;
        }
    }

    if constexpr (PDL_TRIGGER) {
        pdl_trigger();
    }

    if constexpr (FUSE_K5_NORM) {
        __shared__ alignas(16) std::uint16_t smem_bf16[T_MAX * kBN];
        __shared__ float smem_sq[T_MAX * kBN];
        __shared__ std::uint32_t smem_flag;
        __shared__ float smem_inv_rms[kMaxSmallT];

        if (lane_id == 0) {
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (EXACT_T || t < T) {
                    const std::uint16_t b = f32_to_bf16_bits(acc[t]);
                    smem_bf16[t * kBN + warp_id] = b;
                    const float xf = bf16_bits_to_f32(b);
                    smem_sq[t * kBN + warp_id] = xf * xf;
                }
            }
        }
        __syncthreads();

        const bool is_q = (n_tile_base < q_dim);
        auto* seg_out = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
        const int seg_dim = is_q ? q_dim : (N - q_dim);
        const int seg_n_base = is_q ? n_tile_base : (n_tile_base - q_dim);

        if (tid < T) {
            std::uint16_t* dst = seg_out + static_cast<std::int64_t>(tid) * seg_dim + seg_n_base;
            if constexpr (kBN == 8) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&smem_bf16[tid * 8]);
            } else if constexpr (kBN == 4) {
                *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(&smem_bf16[tid * 4]);
            } else {
                *reinterpret_cast<std::uint32_t*>(dst) = *reinterpret_cast<const std::uint32_t*>(&smem_bf16[tid * 2]);
            }
            float s = 0.0f;
#pragma unroll
            for (int r = 0; r < kBN; ++r) {
                s += smem_sq[tid * kBN + r];
            }
            k5_scratch.k5_sq_partials[n_tile * kMaxSmallT + tid] = s;
        }

        const int seg_id = is_q ? 0 : 1;
        const int tile_begin = is_q ? 0 : (q_dim / kBN);
        const int num_seg_tiles = seg_dim / kBN;
        if (arrive_last_cta(&k5_scratch.k5_norm_counters[seg_id], static_cast<std::uint32_t>(num_seg_tiles), &smem_flag)) {
            k5_finish_segment_rmsnorm<kThreads>(
                seg_out,
                is_q ? q_norm_w : kv_norm_w,
                k5_scratch.k5_sq_partials,
                T,
                seg_dim,
                tile_begin,
                num_seg_tiles,
                rms_eps,
                smem_inv_rms);
        }
    } else if constexpr (OUT_FP32) {
        static_assert(!IS_K5);
        __shared__ alignas(16) float smem_f32[T_MAX * kBN];
        if (lane_id == 0) {
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (EXACT_T || t < T) {
                    smem_f32[t * kBN + warp_id] = acc[t];
                }
            }
        }
        __syncthreads();
        float* out_f32 = static_cast<float*>(out0_ptr);
        if (tid < T) {
            float* dst = out_f32 + static_cast<std::int64_t>(tid) * N + n_tile_base;
            if constexpr (kBN == 8) {
                reinterpret_cast<float4*>(dst)[0] = *reinterpret_cast<const float4*>(&smem_f32[tid * 8]);
                reinterpret_cast<float4*>(dst)[1] = *reinterpret_cast<const float4*>(&smem_f32[tid * 8 + 4]);
            } else if constexpr (kBN == 4) {
                *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(&smem_f32[tid * 4]);
            } else {
                *reinterpret_cast<float2*>(dst) = *reinterpret_cast<const float2*>(&smem_f32[tid * 2]);
            }
        }
    } else {
        __shared__ alignas(16) std::uint16_t smem_bf16[T_MAX * kBN];
        if (lane_id == 0) {
#pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (EXACT_T || t < T) {
                    smem_bf16[t * kBN + warp_id] = f32_to_bf16_bits(acc[t]);
                }
            }
        }
        __syncthreads();
        if (tid < T) {
            std::uint16_t* dst_base;
            int out_stride;
            int out_col;
            if constexpr (IS_K5) {
                const bool is_q = (n_tile_base < q_dim);
                dst_base = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
                out_stride = is_q ? q_dim : (N - q_dim);
                out_col = is_q ? n_tile_base : (n_tile_base - q_dim);
            } else {
                dst_base = static_cast<std::uint16_t*>(out0_ptr);
                out_stride = N;
                out_col = n_tile_base;
            }
            std::uint16_t* dst = dst_base + static_cast<std::int64_t>(tid) * out_stride + out_col;
            if constexpr (kBN == 8) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&smem_bf16[tid * 8]);
            } else if constexpr (kBN == 4) {
                *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(&smem_bf16[tid * 4]);
            } else {
                *reinterpret_cast<std::uint32_t*>(dst) = *reinterpret_cast<const std::uint32_t*>(&smem_bf16[tid * 2]);
            }
        }
    }
}

}  // namespace keel_deepseek_v41::attn_proj
