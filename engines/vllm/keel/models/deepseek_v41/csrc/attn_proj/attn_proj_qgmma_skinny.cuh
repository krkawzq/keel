#pragma once

#include "attn_proj_common.cuh"

namespace keel_deepseek_v41::attn_proj {

// Single-Warpgroup All-TMA SM90a QGMMA.E4M3 + Cluster DSM K-Split Kernel (T = 1..64).
//
// Key design:
// - Activations are pre-quantized ONCE to MXFP8 (by mxfp8_quant_act_kernel with PDL, or
// directly by wo_a for wo_b) so all 128 CTAs load 1 B/elem E4M3 via TMA 2D with ZERO
// redundant per-CTA quantization work.
// - On cycle 1 BEFORE pdl_wait(), thread 0 issues ALL STAGES weight TMA 2D boxes AND all
// 128 threads preload ALL weight scales into SMEM -> zero global loads in the K-loop.
// - When STAGES == CHUNKS (all primary shapes: CHUNKS in {4, 5, 8, 10}), ALL weight and
// activation TMA boxes are in flight simultaneously with ZERO __syncthreads() in the K-loop.
// - Cross-chunk double-buffered QGMMA.E4M3 with compile-time partial slots (zero spills).
template <
    int T_PAD,
    int CHUNKS,
    int STAGES,
    int CLUSTER_K,
    bool IS_E8M0,
    bool BLOCK_N_GE_32,
    bool IS_GROUPED,
    int EPI_MODE,
    bool PDL_WAIT,
    bool PDL_TRIGGER>
__global__ void __launch_bounds__(128) attn_proj_qgmma_skinny_kernel(
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap amap,
    const std::uint32_t* __restrict__ a_scales_ptr,
    ScaleDesc scale_desc,
    void* __restrict__ out0_ptr,
    void* __restrict__ out1_ptr,
    const void* __restrict__ positions_ptr,
    bool pos_is_i64,
    RopeCacheArg cos_sin,
    int T,
    int T_aligned,
    int N,
    int K_group,
    int group_n_size,
    int q_dim,
    int head_dim,
    int nope_dim) {
    static_assert(T_PAD == 8 || T_PAD == 16 || T_PAD == 32 || T_PAD == 64);
    static_assert(CLUSTER_K == 1 || CLUSTER_K == 2 || CLUSTER_K == 4 || CLUSTER_K == 8);
    static_assert(T_PAD % CLUSTER_K == 0);
    static_assert(STAGES >= 2 && STAGES <= CHUNKS);

    constexpr int kThreads = 128;
    constexpr int kBN = 64;
    constexpr int kBoxBytes = 64 * 128;
    constexpr int kActBytes = T_PAD * 128;
    constexpr int kAccElems = T_PAD / 2;
    constexpr int kToksPerCta = T_PAD / CLUSTER_K;
    constexpr int kWScaleRows = BLOCK_N_GE_32 ? 2 : 64;
    constexpr int kSliceBlocks = CHUNKS * 4;

    struct alignas(1024) Shared {
        std::uint8_t w[STAGES][kBoxBytes];
        std::uint8_t a[STAGES][kActBytes];
        alignas(16) std::uint32_t a_scales[CHUNKS][T_PAD];
        float w_scales[kWScaleRows][kSliceBlocks];
        float inbox[CLUSTER_K][kToksPerCta][kBN];
        std::uint64_t w_full[STAGES];
        std::uint64_t a_full[STAGES];
    };

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Shared& smem = *reinterpret_cast<Shared*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tl = lane & 3;

    const int n_tile = static_cast<int>(blockIdx.x) / CLUSTER_K;
    const int k_rank = (CLUSTER_K > 1) ? (static_cast<int>(blockIdx.x) % CLUSTER_K) : 0;
    const int m_base = static_cast<int>(blockIdx.y) * T_PAD;
    const int row_base = n_tile * kBN;
    const int k_first = k_rank * CHUNKS * 128;

    const int group_id = IS_GROUPED ? (row_base / group_n_size) : 0;
    const int x_group_offset = IS_GROUPED ? (group_id * K_group) : 0;

    // Cycle 1 BEFORE pdl_wait(): issue all initial TMA weight loads + preload all weight scales.
    if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"(&amap) : "memory");
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init_cta(&smem.w_full[s], 1);
            mbarrier_init_cta(&smem.a_full[s], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_arrive_expect_tx_cta(&smem.w_full[s], kBoxBytes);
            tma_load_2d_cta(smem.w[s], &wmap, &smem.w_full[s], k_first + s * 128, row_base);
        }
    }

    // Preload ALL weight scales for this CTA's K-slice while TMA weights stream.
    constexpr int kTotalWScales = kWScaleRows * kSliceBlocks;
    for (int idx = tid; idx < kTotalWScales; idx += kThreads) {
        const int sr = idx / kSliceBlocks;
        const int kb = idx - sr * kSliceBlocks;
        const int row_n = row_base + (BLOCK_N_GE_32 ? (sr * 32) : sr);
        smem.w_scales[sr][kb] = load_weight_scale<IS_E8M0>(scale_desc, row_n, k_first + kb * 32);
    }

    if constexpr (CLUSTER_K > 1) {
        asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    // Immediately issue all initial STAGES activation TMA 2D loads + load all packed a_scales.
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_arrive_expect_tx_cta(&smem.a_full[s], kActBytes);
            tma_load_2d_cta(smem.a[s], &amap, &smem.a_full[s], x_group_offset + k_first + s * 128, m_base);
        }
    }

    constexpr int kTotalAScales = CHUNKS * T_PAD;
    for (int idx = tid; idx < kTotalAScales; idx += kThreads) {
        const int c = idx / T_PAD;
        const int tok = idx - c * T_PAD;
        const int gtok = m_base + tok;
        const int chunk_global = (x_group_offset + k_first + c * 128) >> 7;
        const std::uint32_t* sc_src = a_scales_ptr + static_cast<std::int64_t>(chunk_global) * T_aligned + gtok;
        smem.a_scales[c][tok] = (gtok < T)
            ? (PDL_WAIT ? ld_global_u32_coherent(sc_src) : *sc_src)
            : 0u;
    }
    __syncthreads();

    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
    const int ws_row0 = BLOCK_N_GE_32 ? (r0 >> 5) : r0;
    const int ws_row1 = BLOCK_N_GE_32 ? (r1 >> 5) : r1;

    float acc[kAccElems];
#pragma unroll
    for (int e = 0; e < kAccElems; ++e) {
        acc[e] = 0.0f;
    }

    const std::uint32_t w_desc_lo0 = __shfl_sync(0xffffffffu, make_wgmma_desc_lo_128b(smem.w[0]), 0);
    const std::uint32_t a_desc_lo0 = __shfl_sync(0xffffffffu, make_wgmma_desc_lo_128b(smem.a[0]), 0);
    constexpr std::uint32_t kWStageStrideLo = kBoxBytes >> 4;
    constexpr std::uint32_t kAStageStrideLo = kActBytes >> 4;

    auto promote_p = [&](const float (&p)[kAccElems], int c_idx, int grp) {
        const int kb = c_idx * 4 + grp;
        const float sw0 = smem.w_scales[ws_row0][kb];
        const float sw1 = smem.w_scales[ws_row1][kb];
        const int shift = 8 * grp;
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            const int tok0 = (e >> 2) * 8 + tl * 2;
            const int tok1 = tok0 + 1;
            const float sa0 = decode_e8m0(static_cast<std::uint8_t>((smem.a_scales[c_idx][tok0] >> shift) & 0xffu));
            const float sa1 = decode_e8m0(static_cast<std::uint8_t>((smem.a_scales[c_idx][tok1] >> shift) & 0xffu));
            acc[e + 0] = fmaf(p[e + 0], sw0 * sa0, acc[e + 0]);
            acc[e + 1] = fmaf(p[e + 1], sw0 * sa1, acc[e + 1]);
            acc[e + 2] = fmaf(p[e + 2], sw1 * sa0, acc[e + 2]);
            acc[e + 3] = fmaf(p[e + 3], sw1 * sa1, acc[e + 3]);
        }
    };

    constexpr bool kFourBank = (T_PAD <= 32);
    if constexpr (kFourBank) {
        // 4-bank batch QGMMA: issue all 4 sub-K MMAs back-to-back in one commit batch!
        float p0[kAccElems], p1[kAccElems], p2[kAccElems], p3[kAccElems];
#pragma unroll 2
        for (int c = 0; c < CHUNKS; ++c) {
            const int s = (STAGES == CHUNKS) ? c : (c % STAGES);
            const std::uint32_t par = (STAGES == CHUNKS) ? 0u : static_cast<std::uint32_t>((c / STAGES) & 1);
            mbarrier_wait_parity_cta(&smem.w_full[s], par);
            mbarrier_wait_parity_cta(&smem.a_full[s], par);

            const std::uint32_t w_lo = w_desc_lo0 + static_cast<std::uint32_t>(s) * kWStageStrideLo;
            const std::uint32_t a_lo = a_desc_lo0 + static_cast<std::uint32_t>(s) * kAStageStrideLo;

            wgmma_fence_operands(p0);
            wgmma_fence_operands(p1);
            wgmma_fence_operands(p2);
            wgmma_fence_operands(p3);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 0), make_wgmma_desc_from_lo_128b(a_lo + 0), p0);
            wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 2), make_wgmma_desc_from_lo_128b(a_lo + 2), p1);
            wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 4), make_wgmma_desc_from_lo_128b(a_lo + 4), p2);
            wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 6), make_wgmma_desc_from_lo_128b(a_lo + 6), p3);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            wgmma_fence_operands(p0);
            wgmma_fence_operands(p1);
            wgmma_fence_operands(p2);
            wgmma_fence_operands(p3);
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

            if constexpr (STAGES < CHUNKS) {
                if (c + STAGES < CHUNKS) {
                    __syncthreads();
                    if (tid == 0) {
                        const int next_c = c + STAGES;
                        mbarrier_arrive_expect_tx_cta(&smem.w_full[s], kBoxBytes);
                        tma_load_2d_cta(smem.w[s], &wmap, &smem.w_full[s], k_first + next_c * 128, row_base);
                        mbarrier_arrive_expect_tx_cta(&smem.a_full[s], kActBytes);
                        tma_load_2d_cta(smem.a[s], &amap, &smem.a_full[s], x_group_offset + k_first + next_c * 128, m_base);
                    }
                }
            }

            promote_p(p0, c, 0);
            promote_p(p1, c, 1);
            promote_p(p2, c, 2);
            promote_p(p3, c, 3);
        }
    } else {
        // 2-bank intra-chunk overlap for T_PAD=64 (m64n64k32): zero cross-loop live groups!
        float p0[kAccElems], p1[kAccElems];
#pragma unroll 2
        for (int c = 0; c < CHUNKS; ++c) {
            const int s = (STAGES == CHUNKS) ? c : (c % STAGES);
            const std::uint32_t par = (STAGES == CHUNKS) ? 0u : static_cast<std::uint32_t>((c / STAGES) & 1);
            mbarrier_wait_parity_cta(&smem.w_full[s], par);
            mbarrier_wait_parity_cta(&smem.a_full[s], par);

            const std::uint32_t w_lo = w_desc_lo0 + static_cast<std::uint32_t>(s) * kWStageStrideLo;
            const std::uint32_t a_lo = a_desc_lo0 + static_cast<std::uint32_t>(s) * kAStageStrideLo;

            wgmma_fence_operands(p0);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 0), make_wgmma_desc_from_lo_128b(a_lo + 0), p0);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            wgmma_fence_operands(p0);

            wgmma_fence_operands(p1);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 2), make_wgmma_desc_from_lo_128b(a_lo + 2), p1);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            wgmma_fence_operands(p1);
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            promote_p(p0, c, 0);

            wgmma_fence_operands(p0);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 4), make_wgmma_desc_from_lo_128b(a_lo + 4), p0);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            wgmma_fence_operands(p0);
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            promote_p(p1, c, 1);

            wgmma_fence_operands(p1);
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 6), make_wgmma_desc_from_lo_128b(a_lo + 6), p1);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            wgmma_fence_operands(p1);
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            promote_p(p0, c, 2);

            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            if constexpr (STAGES < CHUNKS) {
                if (c + STAGES < CHUNKS) {
                    __syncthreads();
                    if (tid == 0) {
                        const int next_c = c + STAGES;
                        mbarrier_arrive_expect_tx_cta(&smem.w_full[s], kBoxBytes);
                        tma_load_2d_cta(smem.w[s], &wmap, &smem.w_full[s], k_first + next_c * 128, row_base);
                        mbarrier_arrive_expect_tx_cta(&smem.a_full[s], kActBytes);
                        tma_load_2d_cta(smem.a[s], &amap, &smem.a_full[s], x_group_offset + k_first + next_c * 128, m_base);
                    }
                }
            }
            promote_p(p1, c, 3);
        }
    }

    // Reduce across cluster via DSM push (zero global scratch, deterministic rank order).
    if constexpr (CLUSTER_K > 1) {
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            const int tok0 = (e >> 2) * 8 + tl * 2;
            const int tok1 = tok0 + 1;
            const int owner0 = tok0 / kToksPerCta;
            const int ltok0 = tok0 - owner0 * kToksPerCta;
            const int owner1 = tok1 / kToksPerCta;
            const int ltok1 = tok1 - owner1 * kToksPerCta;

            if (m_base + tok0 < T) {
                const std::uint32_t loc0 = smem_u32(&smem.inbox[k_rank][ltok0][r0]);
                const std::uint32_t loc2 = smem_u32(&smem.inbox[k_rank][ltok0][r1]);
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc0), "r"(owner0), "f"(acc[e + 0]) : "memory");
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc2), "r"(owner0), "f"(acc[e + 2]) : "memory");
            }
            if (m_base + tok1 < T) {
                const std::uint32_t loc1 = smem_u32(&smem.inbox[k_rank][ltok1][r0]);
                const std::uint32_t loc3 = smem_u32(&smem.inbox[k_rank][ltok1][r1]);
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc1), "r"(owner1), "f"(acc[e + 1]) : "memory");
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc3), "r"(owner1), "f"(acc[e + 3]) : "memory");
            }
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            const int tok0 = (e >> 2) * 8 + tl * 2;
            const int tok1 = tok0 + 1;
            smem.inbox[0][tok0][r0] = acc[e + 0];
            smem.inbox[0][tok0][r1] = acc[e + 2];
            smem.inbox[0][tok1][r0] = acc[e + 1];
            smem.inbox[0][tok1][r1] = acc[e + 3];
        }
        __syncthreads();
    }

    if constexpr (PDL_TRIGGER) {
        pdl_trigger();
    }

    const int tok_begin = m_base + k_rank * kToksPerCta;
    const int tok_end = (tok_begin + kToksPerCta < T) ? (tok_begin + kToksPerCta) : T;
    const int my_toks = (tok_end > tok_begin) ? (tok_end - tok_begin) : 0;

    if constexpr (EPI_MODE == 4) {
        const int pad_end = (tok_begin + kToksPerCta < T_aligned) ? (tok_begin + kToksPerCta) : T_aligned;
        if (pad_end > tok_begin + my_toks) {
            auto* z_scales_u16 = static_cast<std::uint16_t*>(out1_ptr);
            const int chunk_idx = n_tile >> 1;
            const int half_idx = n_tile & 1;
            for (int gtok = tok_begin + my_toks + tid; gtok < pad_end; gtok += kThreads) {
                z_scales_u16[(static_cast<std::int64_t>(chunk_idx) * T_aligned + gtok) * 2 + half_idx] = 0u;
            }
        }
    }

    if (my_toks == 0) {
        return;
    }

    if constexpr (CLUSTER_K > 1) {
        const int total_elems = my_toks * kBN;
        for (int i = tid; i < total_elems; i += kThreads) {
            const int ltok = i >> 6;
            const int col = i & 63;
            float sum = smem.inbox[0][ltok][col];
#pragma unroll
            for (int r = 1; r < CLUSTER_K; ++r) {
                sum += smem.inbox[r][ltok][col];
            }
            smem.inbox[0][ltok][col] = sum;
        }
        __syncthreads();
    }

    if constexpr (EPI_MODE == 0) {
        auto* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
        for (int ltok = warp; ltok < my_toks; ltok += 4) {
            const int tok = tok_begin + ltok;
            const float v0 = smem.inbox[0][ltok][2 * lane];
            const float v1 = smem.inbox[0][ltok][2 * lane + 1];
            *reinterpret_cast<std::uint32_t*>(
                out_bf16 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) =
                f32x2_to_bf16x2_bits(v0, v1);
        }
    } else if constexpr (EPI_MODE == 1) {
        auto* out_f32 = static_cast<float*>(out0_ptr);
        const int total_elems = my_toks * kBN;
        for (int i = tid; i < total_elems; i += kThreads) {
            const int ltok = i >> 6;
            const int col = i & 63;
            out_f32[static_cast<std::int64_t>(tok_begin + ltok) * N + row_base + col] =
                smem.inbox[0][ltok][col];
        }
    } else if constexpr (EPI_MODE == 2) {
        const bool is_q = (row_base < q_dim);
        auto* seg_out = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
        const int seg_dim = is_q ? q_dim : (N - q_dim);
        const int seg_n_base = is_q ? row_base : (row_base - q_dim);
        for (int ltok = warp; ltok < my_toks; ltok += 4) {
            const int tok = tok_begin + ltok;
            const float v0 = smem.inbox[0][ltok][2 * lane];
            const float v1 = smem.inbox[0][ltok][2 * lane + 1];
            *reinterpret_cast<std::uint32_t*>(
                seg_out + static_cast<std::int64_t>(tok) * seg_dim + seg_n_base + 2 * lane) =
                f32x2_to_bf16x2_bits(v0, v1);
        }
    } else if constexpr (EPI_MODE == 3) {
        auto* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
        const bool is_rope_tile = ((row_base & (head_dim - 1)) >= nope_dim);
        const int rope_half = (head_dim - nope_dim) >> 1;  // 32
        if (is_rope_tile) {
            for (int ltok = warp; ltok < my_toks; ltok += 4) {
                const int tok = tok_begin + ltok;
                const float even = bf16_bits_to_f32(f32_to_bf16_bits(smem.inbox[0][ltok][2 * lane]));
                const float odd = bf16_bits_to_f32(f32_to_bf16_bits(smem.inbox[0][ltok][2 * lane + 1]));
                const std::int64_t pos = pos_is_i64
                    ? __ldg(static_cast<const std::int64_t*>(positions_ptr) + tok)
                    : static_cast<std::int64_t>(__ldg(static_cast<const std::int32_t*>(positions_ptr) + tok));
                if (pos >= 0 && pos < cos_sin.rows) {
                    const float* cs_row = cos_sin.ptr + pos * (rope_half * 2);
                    const float c_val = __ldg(cs_row + lane);
                    const float s_val = __ldg(cs_row + rope_half + lane);
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) =
                        f32x2_to_bf16x2_bits(even * c_val - odd * s_val, odd * c_val + even * s_val);
                } else {
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) = 0u;
                }
            }
        } else {
            for (int ltok = warp; ltok < my_toks; ltok += 4) {
                const int tok = tok_begin + ltok;
                const float v0 = smem.inbox[0][ltok][2 * lane];
                const float v1 = smem.inbox[0][ltok][2 * lane + 1];
                *reinterpret_cast<std::uint32_t*>(
                    out_bf16 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) =
                    f32x2_to_bf16x2_bits(v0, v1);
            }
        }
    } else if constexpr (EPI_MODE == 4) {
        auto* z_fp8 = static_cast<std::uint8_t*>(out0_ptr);
        auto* z_scales_u16 = static_cast<std::uint16_t*>(out1_ptr);
        const int chunk_idx = n_tile >> 1;
        const int half_idx = n_tile & 1;
        for (int ltok = warp; ltok < my_toks; ltok += 4) {
            const int tok = tok_begin + ltok;
            std::uint8_t e8_pair[2];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const float v = bf16_bits_to_f32(f32_to_bf16_bits(smem.inbox[0][ltok][blk * 32 + lane]));
                float amax = fabsf(v);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                float inv_scale;
                e8_pair[blk] = encode_mxfp8_e8m0(amax, inv_scale);
                const float qv = v * inv_scale;
                const std::uint16_t fp8x2 = cvt_f32x2_to_e4m3x2(qv, 0.0f);
                z_fp8[static_cast<std::int64_t>(tok) * N + row_base + blk * 32 + lane] =
                    static_cast<std::uint8_t>(fp8x2 & 0xffu);
            }
            if (lane == 0) {
                const std::uint16_t packed_u16 =
                    static_cast<std::uint16_t>(e8_pair[0]) |
                    (static_cast<std::uint16_t>(e8_pair[1]) << 8);
                z_scales_u16[(static_cast<std::int64_t>(chunk_idx) * T_aligned + tok) * 2 + half_idx] =
                    packed_u16;
            }
        }
    }
}

// Single-Warpgroup In-CTA MXFP8 Quant + All-TMA SM90a QGMMA.E4M3 + Cluster DSM K-Split Kernel (T = 3..16).
//
// Eliminates the separate mxfp8_quant_act_kernel launch AND global FP8 activation write/read:
// - Cycle 1 BEFORE pdl_wait(): issues ALL CHUNKS weight TMA 2D loads + preloads all weight scales.
// - After pdl_wait(): all 128 threads (8 half-warps of 16 lanes) read BF16 activations directly
// from L2 (using ld_global_u4_coherent when PDL_WAIT=true), quantize 1x32 UE8M0 MXFP8 in
// registers with 2 warp shuffles, and write directly into 128B-swizzled smem.a[CHUNKS] +
// smem.a_scales[CHUNKS][T_PAD] — 100% hidden behind TMA weight HBM streaming!
// - Runs native FP8 E4M3 WGMMA (2x BF16 rate, zero cvt_e4m3x2_to_bf16x2!) + Cluster DSMEM reduce.
template <
    int T_PAD,
    int CHUNKS,
    int CLUSTER_K,
    bool IS_E8M0,
    bool BLOCK_N_GE_32,
    bool IS_GROUPED,
    int EPI_MODE,
    bool PDL_WAIT,
    bool PDL_TRIGGER>
__global__ void __launch_bounds__(128) attn_proj_qgmma_inquant_kernel(
    const __grid_constant__ CUtensorMap wmap,
    const std::uint16_t* __restrict__ x_bf16_ptr,
    ScaleDesc scale_desc,
    void* __restrict__ out0_ptr,
    void* __restrict__ out1_ptr,
    const void* __restrict__ positions_ptr,
    bool pos_is_i64,
    RopeCacheArg cos_sin,
    int T,
    int T_aligned,
    int N,
    int K_group,
    int x_row_stride,
    int group_n_size,
    int q_dim,
    int head_dim,
    int nope_dim,
    const std::uint16_t* __restrict__ q_norm_w = nullptr,
    const std::uint16_t* __restrict__ kv_norm_w = nullptr,
    float* __restrict__ k5_sq_partials = nullptr,
    std::uint32_t* __restrict__ k5_norm_counters = nullptr,
    float rms_eps = 0.0f) {
    static_assert(T_PAD == 8 || T_PAD == 16);
    static_assert(CLUSTER_K == 1 || CLUSTER_K == 2 || CLUSTER_K == 4 || CLUSTER_K == 8);
    static_assert(T_PAD % CLUSTER_K == 0);
    static_assert(CHUNKS >= 1 && CHUNKS <= 16);

    constexpr int kThreads = 128;
    constexpr int kBN = 64;
    constexpr int kBoxBytes = 64 * 128;
    constexpr int kActBytes = T_PAD * 128;
    constexpr int kAccElems = T_PAD / 2;
    constexpr int kToksPerCta = T_PAD / CLUSTER_K;
    constexpr int kWScaleRows = BLOCK_N_GE_32 ? 2 : 64;
    constexpr int kSliceBlocks = CHUNKS * 4;

    struct alignas(1024) Shared {
        std::uint8_t w[CHUNKS][kBoxBytes];
        std::uint8_t a[CHUNKS][kActBytes];
        alignas(16) std::uint32_t a_scales[CHUNKS][T_PAD];
        float w_scales[kWScaleRows][kSliceBlocks];
        float inbox[CLUSTER_K][kToksPerCta][kBN];
        std::uint64_t w_full[CHUNKS];
    };

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Shared& smem = *reinterpret_cast<Shared*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tl = lane & 3;

    const int n_tile = static_cast<int>(blockIdx.x) / CLUSTER_K;
    const int k_rank = (CLUSTER_K > 1) ? (static_cast<int>(blockIdx.x) % CLUSTER_K) : 0;
    const int m_base = static_cast<int>(blockIdx.y) * T_PAD;
    const int row_base = n_tile * kBN;
    const int k_first = k_rank * CHUNKS * 128;

    const int group_id = IS_GROUPED ? (row_base / group_n_size) : 0;
    const int x_group_offset = IS_GROUPED ? (group_id * K_group) : 0;

    // Cycle 1 BEFORE pdl_wait(): issue ALL weight TMA 2D loads + preload ALL weight scales.
    if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            mbarrier_init_cta(&smem.w_full[c], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            mbarrier_arrive_expect_tx_cta(&smem.w_full[c], kBoxBytes);
            tma_load_2d_cta(smem.w[c], &wmap, &smem.w_full[c], k_first + c * 128, row_base);
        }
    }

    constexpr int kTotalWScales = kWScaleRows * kSliceBlocks;
    for (int idx = tid; idx < kTotalWScales; idx += kThreads) {
        const int sr = idx / kSliceBlocks;
        const int kb = idx - sr * kSliceBlocks;
        const int row_n = row_base + (BLOCK_N_GE_32 ? (sr * 32) : sr);
        smem.w_scales[sr][kb] = load_weight_scale<IS_E8M0>(scale_desc, row_n, k_first + kb * 32);
    }

    if constexpr (CLUSTER_K > 1) {
        asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    // In-CTA BF16 -> 1x32 MXFP8 quantization directly into 128B-swizzled smem.a[CHUNKS].
    // 128 threads = 8 half-warps of 16 lanes; each half-warp quantizes one 128-elem row
    // (4 blocks of 32 elems, 4 lanes/block, 8 BF16 = 1 uint4/lane). Since T_PAD is 8 or 16,
    // CHUNKS * T_PAD is always divisible by 8 -> zero warp divergence across iterations!
    {
        const int hw = tid >> 4;           // 0..7
        const int h_lane = tid & 15;       // 0..15
        const int blk = h_lane >> 2;       // 0..3 (which 32-elem block)
        const int sub_lane = h_lane & 3;   // 0..3 (which 8-elem uint4)
        const int base_lane = lane & 16;   // 0 or 16 within warp
        const int col_elem = blk * 32 + sub_lane * 8;
        constexpr int kTotalRows = CHUNKS * T_PAD;

#pragma unroll
        for (int row_idx = hw; row_idx < kTotalRows; row_idx += 8) {
            const int c = row_idx / T_PAD;
            const int tok = row_idx - c * T_PAD;
            const int gtok = m_base + tok;
            const bool valid = (gtok < T);

            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                const std::uint16_t* src =
                    x_bf16_ptr + static_cast<std::int64_t>(gtok) * x_row_stride +
                    x_group_offset + k_first + c * 128 + col_elem;
                xv = PDL_WAIT ? ld_global_u4_coherent(src)
                              : __ldg(reinterpret_cast<const uint4*>(src));
            }

            const float f0 = bf16_low_to_f32(xv.x);
            const float f1 = bf16_high_to_f32(xv.x);
            const float f2 = bf16_low_to_f32(xv.y);
            const float f3 = bf16_high_to_f32(xv.y);
            const float f4 = bf16_low_to_f32(xv.z);
            const float f5 = bf16_high_to_f32(xv.z);
            const float f6 = bf16_low_to_f32(xv.w);
            const float f7 = bf16_high_to_f32(xv.w);

            float amax = fmaxf(
                fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

            float inv_scale;
            const std::uint8_t e8_b = encode_mxfp8_e8m0(amax, inv_scale);
            const std::uint32_t q0 = valid
                ? cvt_f32x4_to_e4m3x4(f0 * inv_scale, f1 * inv_scale, f2 * inv_scale, f3 * inv_scale)
                : 0u;
            const std::uint32_t q1 = valid
                ? cvt_f32x4_to_e4m3x4(f4 * inv_scale, f5 * inv_scale, f6 * inv_scale, f7 * inv_scale)
                : 0u;
            *reinterpret_cast<uint2*>(smem.a[c] + swizzle_128b(tok, col_elem)) = make_uint2(q0, q1);

            const std::uint32_t e8 = valid ? static_cast<std::uint32_t>(e8_b) : 0u;
            const std::uint32_t s0 = __shfl_sync(0xffffffffu, e8, base_lane + 0);
            const std::uint32_t s1 = __shfl_sync(0xffffffffu, e8, base_lane + 4);
            const std::uint32_t s2 = __shfl_sync(0xffffffffu, e8, base_lane + 8);
            const std::uint32_t s3 = __shfl_sync(0xffffffffu, e8, base_lane + 12);
            if (h_lane == 0) {
                smem.a_scales[c][tok] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
        }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
    const int ws_row0 = BLOCK_N_GE_32 ? (r0 >> 5) : r0;
    const int ws_row1 = BLOCK_N_GE_32 ? (r1 >> 5) : r1;

    float acc[kAccElems];
#pragma unroll
    for (int e = 0; e < kAccElems; ++e) {
        acc[e] = 0.0f;
    }

    const std::uint32_t w_desc_lo0 = __shfl_sync(0xffffffffu, make_wgmma_desc_lo_128b(smem.w[0]), 0);
    const std::uint32_t a_desc_lo0 = __shfl_sync(0xffffffffu, make_wgmma_desc_lo_128b(smem.a[0]), 0);
    constexpr std::uint32_t kWStageStrideLo = kBoxBytes >> 4;
    constexpr std::uint32_t kAStageStrideLo = kActBytes >> 4;

    auto promote_p = [&](const float (&p)[kAccElems], int c_idx, int grp) {
        const int kb = c_idx * 4 + grp;
        const float sw0 = smem.w_scales[ws_row0][kb];
        const float sw1 = smem.w_scales[ws_row1][kb];
        const int shift = 8 * grp;
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            const int tok0 = (e >> 2) * 8 + tl * 2;
            const int tok1 = tok0 + 1;
            const float sa0 = decode_e8m0(static_cast<std::uint8_t>((smem.a_scales[c_idx][tok0] >> shift) & 0xffu));
            const float sa1 = decode_e8m0(static_cast<std::uint8_t>((smem.a_scales[c_idx][tok1] >> shift) & 0xffu));
            acc[e + 0] = fmaf(p[e + 0], sw0 * sa0, acc[e + 0]);
            acc[e + 1] = fmaf(p[e + 1], sw0 * sa1, acc[e + 1]);
            acc[e + 2] = fmaf(p[e + 2], sw1 * sa0, acc[e + 2]);
            acc[e + 3] = fmaf(p[e + 3], sw1 * sa1, acc[e + 3]);
        }
    };

    float p0[kAccElems], p1[kAccElems], p2[kAccElems], p3[kAccElems];
#pragma unroll 2
    for (int c = 0; c < CHUNKS; ++c) {
        mbarrier_wait_parity_cta(&smem.w_full[c], 0u);

        const std::uint32_t w_lo = w_desc_lo0 + static_cast<std::uint32_t>(c) * kWStageStrideLo;
        const std::uint32_t a_lo = a_desc_lo0 + static_cast<std::uint32_t>(c) * kAStageStrideLo;

        wgmma_fence_operands(p0);
        wgmma_fence_operands(p1);
        wgmma_fence_operands(p2);
        wgmma_fence_operands(p3);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 0), make_wgmma_desc_from_lo_128b(a_lo + 0), p0);
        wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 2), make_wgmma_desc_from_lo_128b(a_lo + 2), p1);
        wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 4), make_wgmma_desc_from_lo_128b(a_lo + 4), p2);
        wgmma_e4m3_overwrite<T_PAD>(make_wgmma_desc_from_lo_128b(w_lo + 6), make_wgmma_desc_from_lo_128b(a_lo + 6), p3);
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        wgmma_fence_operands(p0);
        wgmma_fence_operands(p1);
        wgmma_fence_operands(p2);
        wgmma_fence_operands(p3);
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

        promote_p(p0, c, 0);
        promote_p(p1, c, 1);
        promote_p(p2, c, 2);
        promote_p(p3, c, 3);
    }

    if constexpr (CLUSTER_K > 1) {
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            const int tok0 = (e >> 2) * 8 + tl * 2;
            const int tok1 = tok0 + 1;
            const int owner0 = tok0 / kToksPerCta;
            const int ltok0 = tok0 - owner0 * kToksPerCta;
            const int owner1 = tok1 / kToksPerCta;
            const int ltok1 = tok1 - owner1 * kToksPerCta;

            if (m_base + tok0 < T) {
                const std::uint32_t loc0 = smem_u32(&smem.inbox[k_rank][ltok0][r0]);
                const std::uint32_t loc2 = smem_u32(&smem.inbox[k_rank][ltok0][r1]);
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc0), "r"(owner0), "f"(acc[e + 0]) : "memory");
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc2), "r"(owner0), "f"(acc[e + 2]) : "memory");
            }
            if (m_base + tok1 < T) {
                const std::uint32_t loc1 = smem_u32(&smem.inbox[k_rank][ltok1][r0]);
                const std::uint32_t loc3 = smem_u32(&smem.inbox[k_rank][ltok1][r1]);
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc1), "r"(owner1), "f"(acc[e + 1]) : "memory");
                asm volatile("{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, %1; st.shared::cluster.f32 [rem], %2; }"
                             :: "r"(loc3), "r"(owner1), "f"(acc[e + 3]) : "memory");
            }
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            const int tok0 = (e >> 2) * 8 + tl * 2;
            const int tok1 = tok0 + 1;
            smem.inbox[0][tok0][r0] = acc[e + 0];
            smem.inbox[0][tok0][r1] = acc[e + 2];
            smem.inbox[0][tok1][r0] = acc[e + 1];
            smem.inbox[0][tok1][r1] = acc[e + 3];
        }
        __syncthreads();
    }

    if constexpr (PDL_TRIGGER) {
        pdl_trigger();
    }

    const int tok_begin = m_base + k_rank * kToksPerCta;
    const int tok_end = (tok_begin + kToksPerCta < T) ? (tok_begin + kToksPerCta) : T;
    const int my_toks = (tok_end > tok_begin) ? (tok_end - tok_begin) : 0;

    if constexpr (EPI_MODE == 4) {
        const int pad_end = (tok_begin + kToksPerCta < T_aligned) ? (tok_begin + kToksPerCta) : T_aligned;
        if (pad_end > tok_begin + my_toks) {
            auto* z_scales_u16 = static_cast<std::uint16_t*>(out1_ptr);
            const int chunk_idx = n_tile >> 1;
            const int half_idx = n_tile & 1;
            for (int gtok = tok_begin + my_toks + tid; gtok < pad_end; gtok += kThreads) {
                z_scales_u16[(static_cast<std::int64_t>(chunk_idx) * T_aligned + gtok) * 2 + half_idx] = 0u;
            }
        }
    }

    if (my_toks == 0) {
        return;
    }

    if constexpr (CLUSTER_K > 1) {
        const int total_elems = my_toks * kBN;
        for (int i = tid; i < total_elems; i += kThreads) {
            const int ltok = i >> 6;
            const int col = i & 63;
            float sum = smem.inbox[0][ltok][col];
#pragma unroll
            for (int r = 1; r < CLUSTER_K; ++r) {
                sum += smem.inbox[r][ltok][col];
            }
            smem.inbox[0][ltok][col] = sum;
        }
        __syncthreads();
    }

    if constexpr (EPI_MODE == 0) {
        auto* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
        for (int ltok = warp; ltok < my_toks; ltok += 4) {
            const int tok = tok_begin + ltok;
            const float v0 = smem.inbox[0][ltok][2 * lane];
            const float v1 = smem.inbox[0][ltok][2 * lane + 1];
            *reinterpret_cast<std::uint32_t*>(
                out_bf16 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) =
                f32x2_to_bf16x2_bits(v0, v1);
        }
    } else if constexpr (EPI_MODE == 1) {
        auto* out_f32 = static_cast<float*>(out0_ptr);
        const int total_elems = my_toks * kBN;
        for (int i = tid; i < total_elems; i += kThreads) {
            const int ltok = i >> 6;
            const int col = i & 63;
            out_f32[static_cast<std::int64_t>(tok_begin + ltok) * N + row_base + col] =
                smem.inbox[0][ltok][col];
        }
    } else if constexpr (EPI_MODE == 2) {
        const bool is_q = (row_base < q_dim);
        auto* seg_out = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
        const int seg_dim = is_q ? q_dim : (N - q_dim);
        const int seg_n_base = is_q ? row_base : (row_base - q_dim);
        for (int ltok = warp; ltok < my_toks; ltok += 4) {
            const int tok = tok_begin + ltok;
            const float v0 = smem.inbox[0][ltok][2 * lane];
            const float v1 = smem.inbox[0][ltok][2 * lane + 1];
            *reinterpret_cast<std::uint32_t*>(
                seg_out + static_cast<std::int64_t>(tok) * seg_dim + seg_n_base + 2 * lane) =
                f32x2_to_bf16x2_bits(v0, v1);
        }
    } else if constexpr (EPI_MODE == 5) {
        // 1-Kernel Fused K5 + Per-Token Parallel DualRMSNorm!
        // Each k_rank owns a disjoint slice of my_toks (1 or 2) tokens, so all 2*T
        // (segment, k_rank) RMSNorms execute in parallel across 2*T independent SMs!
        const bool is_q = (row_base < q_dim);
        auto* seg_out = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
        const int seg_dim = is_q ? q_dim : (N - q_dim);
        const int seg_n_base = is_q ? row_base : (row_base - q_dim);
        for (int ltok = warp; ltok < my_toks; ltok += 4) {
            const int tok = tok_begin + ltok;
            const std::uint16_t b0 = f32_to_bf16_bits(smem.inbox[0][ltok][2 * lane]);
            const std::uint16_t b1 = f32_to_bf16_bits(smem.inbox[0][ltok][2 * lane + 1]);
            *reinterpret_cast<std::uint32_t*>(
                seg_out + static_cast<std::int64_t>(tok) * seg_dim + seg_n_base + 2 * lane) =
                static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16);
            const float f0 = bf16_bits_to_f32(b0);
            const float f1 = bf16_bits_to_f32(b1);
            float sq = f0 * f0 + f1 * f1;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
            }
            if (lane == 0) {
                k5_sq_partials[n_tile * 16 + tok] = sq;
            }
        }

        const int seg_id = is_q ? 0 : 1;
        const int tile_begin = is_q ? 0 : (q_dim / kBN);
        const int num_seg_tiles = seg_dim / kBN;
        const int counter_idx = seg_id * CLUSTER_K + k_rank;
        __shared__ std::uint32_t smem_flag;
        __shared__ float smem_rrms[4];
        if (arrive_last_cta(&k5_norm_counters[counter_idx], static_cast<std::uint32_t>(num_seg_tiles), &smem_flag)) {
            const float inv_dim = 1.0f / static_cast<float>(seg_dim);
            if (warp < my_toks) {
                const int tok = tok_begin + warp;
                float sum_sq = 0.0f;
                for (int tile = lane; tile < num_seg_tiles; tile += 32) {
                    sum_sq += ld_global_f32_coherent(&k5_sq_partials[(tile_begin + tile) * 16 + tok]);
                }
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
                }
                if (lane == 0) {
                    smem_rrms[warp] = rsqrtf(sum_sq * inv_dim + rms_eps);
                }
            }
            __syncthreads();
            const std::uint16_t* norm_w = is_q ? q_norm_w : kv_norm_w;
            const int vec_cols = seg_dim >> 3;
            uint4 w_reg[2];
            if (tid < vec_cols) {
                w_reg[0] = __ldg(reinterpret_cast<const uint4*>(norm_w + tid * 8));
            }
            if (tid + 128 < vec_cols) {
                w_reg[1] = __ldg(reinterpret_cast<const uint4*>(norm_w + (tid + 128) * 8));
            }
            auto norm_store = [&](std::uint16_t* row_ptr, int vc, uint4 wv, float rrms) {
                const uint4 xv = ld_global_u4_coherent(row_ptr + vc * 8);
                const std::uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                const std::uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                std::uint32_t ow[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ow[i] = f32x2_to_bf16x2_bits(
                        (bf16_low_to_f32(xw[i]) * rrms) * bf16_low_to_f32(ww[i]),
                        (bf16_high_to_f32(xw[i]) * rrms) * bf16_high_to_f32(ww[i]));
                }
                *reinterpret_cast<uint4*>(row_ptr + vc * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            };
            for (int ltok = 0; ltok < my_toks; ++ltok) {
                const int tok = tok_begin + ltok;
                const float rrms = smem_rrms[ltok];
                std::uint16_t* row_ptr = seg_out + static_cast<std::int64_t>(tok) * seg_dim;
                if (tid < vec_cols) {
                    norm_store(row_ptr, tid, w_reg[0], rrms);
                }
                if (tid + 128 < vec_cols) {
                    norm_store(row_ptr, tid + 128, w_reg[1], rrms);
                }
            }
        }
    } else if constexpr (EPI_MODE == 3) {
        auto* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
        const bool is_rope_tile = ((row_base & (head_dim - 1)) >= nope_dim);
        const int rope_half = (head_dim - nope_dim) >> 1;
        if (is_rope_tile) {
            for (int ltok = warp; ltok < my_toks; ltok += 4) {
                const int tok = tok_begin + ltok;
                const float even = bf16_bits_to_f32(f32_to_bf16_bits(smem.inbox[0][ltok][2 * lane]));
                const float odd = bf16_bits_to_f32(f32_to_bf16_bits(smem.inbox[0][ltok][2 * lane + 1]));
                const std::int64_t pos = pos_is_i64
                    ? __ldg(static_cast<const std::int64_t*>(positions_ptr) + tok)
                    : static_cast<std::int64_t>(__ldg(static_cast<const std::int32_t*>(positions_ptr) + tok));
                if (pos >= 0 && pos < cos_sin.rows) {
                    const float* cs_row = cos_sin.ptr + pos * (rope_half * 2);
                    const float c_val = __ldg(cs_row + lane);
                    const float s_val = __ldg(cs_row + rope_half + lane);
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) =
                        f32x2_to_bf16x2_bits(even * c_val - odd * s_val, odd * c_val + even * s_val);
                } else {
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) = 0u;
                }
            }
        } else {
            for (int ltok = warp; ltok < my_toks; ltok += 4) {
                const int tok = tok_begin + ltok;
                const float v0 = smem.inbox[0][ltok][2 * lane];
                const float v1 = smem.inbox[0][ltok][2 * lane + 1];
                *reinterpret_cast<std::uint32_t*>(
                    out_bf16 + static_cast<std::int64_t>(tok) * N + row_base + 2 * lane) =
                    f32x2_to_bf16x2_bits(v0, v1);
            }
        }
    } else if constexpr (EPI_MODE == 4) {
        auto* z_fp8 = static_cast<std::uint8_t*>(out0_ptr);
        auto* z_scales_u16 = static_cast<std::uint16_t*>(out1_ptr);
        const int chunk_idx = n_tile >> 1;
        const int half_idx = n_tile & 1;
        for (int ltok = warp; ltok < my_toks; ltok += 4) {
            const int tok = tok_begin + ltok;
            std::uint8_t e8_pair[2];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const float v = bf16_bits_to_f32(f32_to_bf16_bits(smem.inbox[0][ltok][blk * 32 + lane]));
                float amax = fabsf(v);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                float inv_scale;
                e8_pair[blk] = encode_mxfp8_e8m0(amax, inv_scale);
                const float qv = v * inv_scale;
                const std::uint16_t fp8x2 = cvt_f32x2_to_e4m3x2(qv, 0.0f);
                z_fp8[static_cast<std::int64_t>(tok) * N + row_base + blk * 32 + lane] =
                    static_cast<std::uint8_t>(fp8x2 & 0xffu);
            }
            if (lane == 0) {
                const std::uint16_t packed_u16 =
                    static_cast<std::uint16_t>(e8_pair[0]) |
                    (static_cast<std::uint16_t>(e8_pair[1]) << 8);
                z_scales_u16[(static_cast<std::int64_t>(chunk_idx) * T_aligned + tok) * 2 + half_idx] =
                    packed_u16;
            }
        }
    }
}

}  // namespace keel_deepseek_v41::attn_proj
