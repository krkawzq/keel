#pragma once

#include "attn_proj_common.cuh"

namespace keel_deepseek_v41::attn_proj {

// Exact shared-memory layout shared between host launcher and kernel.
template <
    int BM,
    int BN,
    int STAGES,
    int EPI_MODE,
    bool ACT_BLK128,
    bool SINGLE_WG_128>
struct alignas(1024) QgmmaWsShared {
    static constexpr int kNumConsWgs =
        SINGLE_WG_128 ? 1 : ((BM == 128 || BN == 128 || BN == 256) ? 2 : 1);
    static constexpr int kMmaN =
        (SINGLE_WG_128 || (BM == 128 && BN == 128) || (BM == 64 && BN == 256)) ? 128 : 64;
    static constexpr bool kWide128Epi =
        (kMmaN == 128 && !SINGLE_WG_128 && (EPI_MODE == 0 || EPI_MODE == 2 || EPI_MODE == 3));
    static constexpr int kOutSmemStride =
        (EPI_MODE == 4) ? 64 : (kWide128Epi ? 136 : 72);

    std::uint8_t a[STAGES][BM * 128];
    std::uint8_t b[STAGES][BN * 128];
    alignas(16) std::uint32_t a_scales[STAGES][BM];
    alignas(16) std::uint16_t out_bf16[EPI_MODE == 1 ? 1 : kNumConsWgs]
                                      [EPI_MODE == 1 ? 1 : 64]
                                      [EPI_MODE == 1 ? 1 : kOutSmemStride];
    std::uint64_t full[STAGES];
    std::uint64_t empty[STAGES];
};

template <
    int BM,
    int BN,
    int STAGES,
    int EPI_MODE,
    bool ACT_BLK128 = false,
    bool SINGLE_WG_128 = false>
constexpr std::size_t qgmma_ws_smem_bytes() {
    return sizeof(QgmmaWsShared<BM, BN, STAGES, EPI_MODE, ACT_BLK128, SINGLE_WG_128>);
}

__device__ __forceinline__ void decode_ws_unit_swizzled(
    int unit, int m_tiles, int n_tiles, int& m_tile, int& n_tile) {
    if (m_tiles >= 4 && n_tiles >= 4) {
        constexpr int kGroupM = 4;
        const int units_per_strip = kGroupM * n_tiles;
        const int strip = unit / units_per_strip;
        const int m_start = strip * kGroupM;
        const int m_rem = m_tiles - m_start;
        const int strip_m = (m_rem < kGroupM) ? m_rem : kGroupM;
        const int local = unit - strip * units_per_strip;
        n_tile = local / strip_m;
        m_tile = m_start + (local - n_tile * strip_m);
    } else {
        n_tile = unit / m_tiles;
        m_tile = unit - n_tile * m_tiles;
    }
}

// Warp-Specialized Persistent SM90a TMA 2D + QGMMA.E4M3 Kernel with optional
// Deterministic Stream-K load balancing (eliminates SM wave quantization!).
//
// Tile geometries (all zero register spills, zero serialized QGMMA):
// - (BM=64, BN=64, STAGES=5): 1 Prod (40r) + 1 Cons WG (168r), 2 CTAs/SM, m64n64k32.
// - (BM=64, BN=128, STAGES=4, SINGLE_WG_128=true, ACT_BLK128=true): 1 Prod (40r) + 1 Cons WG (216r),
// 2 CTAs/SM, native m64n128k32 (~109 KiB SMEM x 2 <= 227 KiB).
// - (BM=64, BN=128, STAGES=5, SINGLE_WG_128=false): 1 Prod (40r) + 2 Cons WGs split-N (232r), m64n64k32.
// - (BM=128, BN=64, STAGES=5): 1 Prod (40r) + 2 Cons WGs split-M (232r), m64n64k32.
// - (BM=128, BN=128, STAGES=5): 1 Prod (40r) + 2 Cons WGs split-M (232r), native m64n128k32, 1-bar epilogue.
// - (BM=64, BN=256, STAGES=4): 1 Prod (40r) + 2 Cons WGs split-N (232r), native m64n128k32, 1-bar epilogue.
//
// Scaling modes:
// - ACT_BLK128 == true (fp32_blk128 real checkpoint weights, bk=128 & bn=128):
// 4x hardware-accumulated QGMMA per K=128 chunk + 2x-unrolled cross-chunk ping-pong
// (p0/p1) + direct L1 __ldg weight scale (zero sfb bar.sync!).
// - ACT_BLK128 == false (e8m0_blk32 / general scales, bk=32):
// 2-bank intra-chunk overlapped QGMMA across every geometry.
//
// Stream-K protocol (STREAM_K == true, requires gridDim.x <= resident CTAs, e.g. 132):
// - Contiguous partition of total_work = total_units * k_chunks across gridDim.x CTAs.
// - Every CTA is a helper (c_start > 0) for AT MOST ONE tile (its first segment).
// - Helper writes coalesced FP32 partials to sk_partials[cta_id] and sets sk_ready[cta_id] = 1
// with st.release.gpu.global.u32.
// - Owner (c_start == 0, c_end < k_chunks) waits for helpers cta_id+1 .. last_helper in fixed
// ascending order (100% bit-exact deterministic!), accumulates partials, resets sk_ready[h] = 0
// (self-resetting, zero memset between CUDA Graph replays!), and runs the normal epilogue.
template <
    int BM,
    int BN,
    int STAGES,
    bool IS_E8M0,
    bool BLOCK_N_GE_32,
    bool IS_GROUPED,
    int EPI_MODE,
    bool PDL_WAIT,
    bool PDL_TRIGGER,
    bool ACT_BLK128 = false,
    bool OUT_BLK128 = false,
    bool SINGLE_WG_128 = false,
    bool STREAM_K = false,
    bool CLUSTER_MCAST_A = false>
__device__ __forceinline__ void attn_proj_qgmma_ws_impl(
    const CUtensorMap& amap,
    const CUtensorMap& bmap,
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
    int nope_dim,
    float* __restrict__ sk_partials,
    std::uint32_t* __restrict__ sk_ready) {
    static_assert(
        (BM == 64 && BN == 64 && !SINGLE_WG_128) ||
        (BM == 64 && BN == 128) ||
        (BM == 128 && BN == 64 && !SINGLE_WG_128) ||
        (BM == 128 && BN == 128 && !SINGLE_WG_128) ||
        (BM == 64 && BN == 256 && !SINGLE_WG_128));
    static_assert(STAGES >= 3 && STAGES <= 6);
    static_assert(!ACT_BLK128 || BLOCK_N_GE_32);
    constexpr bool kE8M0Rescale = (ACT_BLK128 && IS_E8M0);

    constexpr int kNumConsWgs =
        SINGLE_WG_128 ? 1 : ((BM == 128 || BN == 128 || BN == 256) ? 2 : 1);
    constexpr int kConsThreads = kNumConsWgs * 128;
    constexpr int kConsWarps = kConsThreads / 32;
    constexpr bool kSplitN = (!SINGLE_WG_128 && BM == 64 && (BN == 128 || BN == 256));
    constexpr bool kSplitM = (BM == 128);
    constexpr int kMmaN =
        (SINGLE_WG_128 || (BM == 128 && BN == 128) || (BM == 64 && BN == 256)) ? 128 : 64;
    static_assert(!OUT_BLK128 || kMmaN == 128);
    constexpr bool kWide128Epi =
        (kMmaN == 128 && !SINGLE_WG_128 && (EPI_MODE == 0 || EPI_MODE == 2 || EPI_MODE == 3));
    constexpr int kAccElems = kMmaN / 2;  // 32 for m64n64k32, 64 for m64n128k32
    constexpr int kConsRegs =
        SINGLE_WG_128 ? ((STREAM_K || STAGES > 4) ? 240 : 216) : ((kNumConsWgs == 1) ? 168 : 232);
    constexpr int kABoxes = BM / 64;
    constexpr int kBBoxes = BN / 64;
    constexpr int kBoxBytes = 64 * 128;
    constexpr int kAScaleBytes = BM * sizeof(std::uint32_t);
    constexpr int kStageTxBytes = (kABoxes + kBBoxes) * kBoxBytes + kAScaleBytes;
    constexpr std::size_t kSkSlotFloats = static_cast<std::size_t>(BM) * static_cast<std::size_t>(BN);

    using Shared = QgmmaWsShared<BM, BN, STAGES, EPI_MODE, ACT_BLK128, SINGLE_WG_128>;
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Shared& smem = *reinterpret_cast<Shared*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::uint32_t cta_rank = CLUSTER_MCAST_A ? cluster_cta_rank() : 0u;

    if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&amap) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"(&bmap) : "memory");
        const std::uint32_t empty_arrivals =
            (CLUSTER_MCAST_A && cta_rank == 0u) ? static_cast<std::uint32_t>(2 * kConsWarps)
                                                : static_cast<std::uint32_t>(kConsWarps);
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init_cta(&smem.full[s], 1);
            mbarrier_init_cta(&smem.empty[s], empty_arrivals);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if constexpr (CLUSTER_MCAST_A) {
        cluster_arrive_wait();
    }

    const int m_tiles = (T + BM - 1) / BM;
    const int n_tiles = N / BN;
    const int eff_n_tiles = CLUSTER_MCAST_A ? (n_tiles >> 1) : n_tiles;
    const int total_units = m_tiles * eff_n_tiles;
    const int k_chunks = K_group >> 7;
    const int num_ctas = static_cast<int>(gridDim.x);
    const int cta_id = static_cast<int>(blockIdx.x);
    const int eff_ctas = CLUSTER_MCAST_A ? (num_ctas >> 1) : num_ctas;
    const int eff_id = CLUSTER_MCAST_A ? (cta_id >> 1) : cta_id;

    const int total_work = total_units * k_chunks;
    const int work_begin = STREAM_K ? ((eff_id * total_work) / eff_ctas) : 0;
    const int work_end = STREAM_K ? (((eff_id + 1) * total_work) / eff_ctas) : 0;

    if (warp < 4) {
        setmaxnreg_dec<40>();
        if (warp == 0 && lane == 0) {
            if constexpr (STREAM_K) {
                int prefetched = 0;
                if constexpr (PDL_WAIT) {
                    if (work_begin < work_end) {
                        const int unit0 = work_begin / k_chunks;
                        const int c_start0 = work_begin - unit0 * k_chunks;
                        const int unit0_end_w = (unit0 + 1) * k_chunks;
                        const int c_end0 = ((work_end < unit0_end_w) ? work_end : unit0_end_w) - unit0 * k_chunks;
                        int m_tile0 = 0, eff_nt0 = 0;
                        decode_ws_unit_swizzled(unit0, m_tiles, eff_n_tiles, m_tile0, eff_nt0);
                        const int n_tile0 = CLUSTER_MCAST_A ? (eff_nt0 * 2 + static_cast<int>(cta_rank)) : eff_nt0;
                        const int n_base0 = n_tile0 * BN;
                        const int seg0_len = c_end0 - c_start0;
                        prefetched = (seg0_len < STAGES) ? seg0_len : STAGES;
                        for (int s = 0; s < prefetched; ++s) {
                            mbarrier_arrive_expect_tx_cta(&smem.full[s], kStageTxBytes);
#pragma unroll
                            for (int bb = 0; bb < kBBoxes; ++bb) {
                                tma_load_2d_cta(
                                    smem.b[s] + bb * kBoxBytes, &bmap, &smem.full[s],
                                    (c_start0 + s) * 128, n_base0 + bb * 64);
                            }
                        }
                    }
                    pdl_wait();
                }

                std::uint32_t fill = 0;
                int cur_w = work_begin;
                while (cur_w < work_end) {
                    const int unit = cur_w / k_chunks;
                    const int c_start = cur_w - unit * k_chunks;
                    const int unit_end_w = (unit + 1) * k_chunks;
                    const int c_end = ((work_end < unit_end_w) ? work_end : unit_end_w) - unit * k_chunks;
                    int m_tile = 0, eff_nt = 0;
                    decode_ws_unit_swizzled(unit, m_tiles, eff_n_tiles, m_tile, eff_nt);
                    const int n_tile = CLUSTER_MCAST_A ? (eff_nt * 2 + static_cast<int>(cta_rank)) : eff_nt;
                    const int m_base = m_tile * BM;
                    const int n_base = n_tile * BN;
                    const int group_id = IS_GROUPED ? (n_base / group_n_size) : 0;
                    const int k_a_offset = IS_GROUPED ? (group_id * K_group) : 0;

                    for (int c = c_start; c < c_end; ++c, ++fill) {
                        const int s = static_cast<int>(fill % STAGES);
                        if (fill >= static_cast<std::uint32_t>(STAGES)) {
                            const std::uint32_t empty_par = ((fill / STAGES) - 1u) & 1u;
                            mbarrier_wait_parity_cta(&smem.empty[s], empty_par);
                        }
                        const int k_b = c * 128;
                        const int k_a = k_a_offset + k_b;
                        if (fill >= static_cast<std::uint32_t>(prefetched)) {
                            mbarrier_arrive_expect_tx_cta(&smem.full[s], kStageTxBytes);
#pragma unroll
                            for (int bb = 0; bb < kBBoxes; ++bb) {
                                tma_load_2d_cta(
                                    smem.b[s] + bb * kBoxBytes, &bmap, &smem.full[s],
                                    k_b, n_base + bb * 64);
                            }
                        }
                        if constexpr (CLUSTER_MCAST_A) {
                            if (cta_rank == 0u) {
#pragma unroll
                                for (int ab = 0; ab < kABoxes; ++ab) {
                                    tma_load_2d_multicast(
                                        smem.a[s] + ab * kBoxBytes, &amap, &smem.full[s],
                                        k_a, m_base + ab * 64, 0x3u);
                                }
                                const int chunk_global = k_a >> 7;
                                tma_bulk_1d_multicast(
                                    smem.a_scales[s],
                                    a_scales_ptr + static_cast<std::int64_t>(chunk_global) * T_aligned + m_base,
                                    kAScaleBytes,
                                    &smem.full[s],
                                    0x3u);
                            }
                        } else {
#pragma unroll
                            for (int ab = 0; ab < kABoxes; ++ab) {
                                tma_load_2d_cta(
                                    smem.a[s] + ab * kBoxBytes, &amap, &smem.full[s],
                                    k_a, m_base + ab * 64);
                            }
                            const int chunk_global = k_a >> 7;
                            tma_bulk_1d_cta(
                                smem.a_scales[s],
                                a_scales_ptr + static_cast<std::int64_t>(chunk_global) * T_aligned + m_base,
                                kAScaleBytes,
                                &smem.full[s]);
                        }
                    }
                    cur_w += (c_end - c_start);
                }
            } else {
                int prefetched = 0;
                if constexpr (PDL_WAIT) {
                    if (eff_id < total_units) {
                        int m_tile0 = 0, eff_nt0 = 0;
                        decode_ws_unit_swizzled(eff_id, m_tiles, eff_n_tiles, m_tile0, eff_nt0);
                        const int n_tile0 = CLUSTER_MCAST_A ? (eff_nt0 * 2 + static_cast<int>(cta_rank)) : eff_nt0;
                        const int n_base0 = n_tile0 * BN;
                        prefetched = (k_chunks < STAGES) ? k_chunks : STAGES;
                        for (int s = 0; s < prefetched; ++s) {
                            mbarrier_arrive_expect_tx_cta(&smem.full[s], kStageTxBytes);
#pragma unroll
                            for (int bb = 0; bb < kBBoxes; ++bb) {
                                tma_load_2d_cta(
                                    smem.b[s] + bb * kBoxBytes, &bmap, &smem.full[s],
                                    s * 128, n_base0 + bb * 64);
                            }
                        }
                    }
                    pdl_wait();
                }

                std::uint32_t fill = 0;
                for (int unit = eff_id; unit < total_units; unit += eff_ctas) {
                    int m_tile = 0, eff_nt = 0;
                    decode_ws_unit_swizzled(unit, m_tiles, eff_n_tiles, m_tile, eff_nt);
                    const int n_tile = CLUSTER_MCAST_A ? (eff_nt * 2 + static_cast<int>(cta_rank)) : eff_nt;
                    const int m_base = m_tile * BM;
                    const int n_base = n_tile * BN;
                    const int group_id = IS_GROUPED ? (n_base / group_n_size) : 0;
                    const int k_a_offset = IS_GROUPED ? (group_id * K_group) : 0;

                    for (int c = 0; c < k_chunks; ++c, ++fill) {
                        const int s = static_cast<int>(fill % STAGES);
                        if (fill >= static_cast<std::uint32_t>(STAGES)) {
                            const std::uint32_t empty_par = ((fill / STAGES) - 1u) & 1u;
                            mbarrier_wait_parity_cta(&smem.empty[s], empty_par);
                        }
                        const int k_b = c * 128;
                        const int k_a = k_a_offset + k_b;
                        if (fill >= static_cast<std::uint32_t>(prefetched)) {
                            mbarrier_arrive_expect_tx_cta(&smem.full[s], kStageTxBytes);
#pragma unroll
                            for (int bb = 0; bb < kBBoxes; ++bb) {
                                tma_load_2d_cta(
                                    smem.b[s] + bb * kBoxBytes, &bmap, &smem.full[s],
                                    k_b, n_base + bb * 64);
                            }
                        }
                        if constexpr (CLUSTER_MCAST_A) {
                            if (cta_rank == 0u) {
#pragma unroll
                                for (int ab = 0; ab < kABoxes; ++ab) {
                                    tma_load_2d_multicast(
                                        smem.a[s] + ab * kBoxBytes, &amap, &smem.full[s],
                                        k_a, m_base + ab * 64, 0x3u);
                                }
                                const int chunk_global = k_a >> 7;
                                tma_bulk_1d_multicast(
                                    smem.a_scales[s],
                                    a_scales_ptr + static_cast<std::int64_t>(chunk_global) * T_aligned + m_base,
                                    kAScaleBytes,
                                    &smem.full[s],
                                    0x3u);
                            }
                        } else {
#pragma unroll
                            for (int ab = 0; ab < kABoxes; ++ab) {
                                tma_load_2d_cta(
                                    smem.a[s] + ab * kBoxBytes, &amap, &smem.full[s],
                                    k_a, m_base + ab * 64);
                            }
                            const int chunk_global = k_a >> 7;
                            tma_bulk_1d_cta(
                                smem.a_scales[s],
                                a_scales_ptr + static_cast<std::int64_t>(chunk_global) * T_aligned + m_base,
                                kAScaleBytes,
                                &smem.full[s]);
                        }
                    }
                }
            }
            if constexpr (PDL_TRIGGER) {
                pdl_trigger();
            }
        }
    } else {
    // Consumer warpgroup(s).
    setmaxnreg_inc<kConsRegs>();
    const int c_tid = tid - 128;
    const int c_wg = __shfl_sync(0xffffffffu, c_tid >> 7, 0);
    const int wg_tid = c_tid & 127;
    const int wg_warp = wg_tid >> 5;
    const int wg_lane = wg_tid & 31;
    const int g = wg_lane >> 2;
    const int tl = wg_lane & 3;

    const int m_wg_off = kSplitM ? (c_wg * 64) : 0;
    const int n_wg_off = kSplitN ? (c_wg * kMmaN) : 0;
    const int r0 = wg_warp * 16 + g;
    const int r1 = r0 + 8;

    const std::uint32_t a_desc_lo0 = __shfl_sync(
        0xffffffffu, make_wgmma_desc_lo_128b(smem.a[0] + m_wg_off * 128), 0);
    const std::uint32_t b_desc_lo0 = __shfl_sync(
        0xffffffffu, make_wgmma_desc_lo_128b(smem.b[0] + n_wg_off * 128), 0);
    constexpr std::uint32_t kAStageStrideLo = (BM * 128) >> 4;
    constexpr std::uint32_t kBStageStrideLo = (BN * 128) >> 4;

    std::uint32_t fill = 0;

    auto run_segment = [&](int unit, int c_start, int c_end) {
        int m_tile = 0, eff_nt = 0;
        decode_ws_unit_swizzled(unit, m_tiles, eff_n_tiles, m_tile, eff_nt);
        const int n_tile = CLUSTER_MCAST_A ? (eff_nt * 2 + static_cast<int>(cta_rank)) : eff_nt;
        const int m_base = m_tile * BM;
        const int n_base = n_tile * BN;

        constexpr bool kDirectFp32Blk128 = (!IS_E8M0 && BLOCK_N_GE_32);
        constexpr bool kDirectE8M0Blk = (IS_E8M0 && BLOCK_N_GE_32);

        auto release_stage = [&](int s_rel) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (wg_lane == 0) {
                mbarrier_arrive_cta(&smem.empty[s_rel]);
                if constexpr (CLUSTER_MCAST_A) {
                    if (cta_rank != 0u) {
                        mbarrier_arrive_cluster(&smem.empty[s_rel], 0u);
                    }
                }
            }
        };

        float acc[kAccElems];
#pragma unroll
        for (int e = 0; e < kAccElems; ++e) {
            acc[e] = 0.0f;
        }

        if constexpr (ACT_BLK128) {
            // BLK128 Fast Path (BOTH fp32_blk128 AND 1-pass aligned e8m0_blk32!):
            // - 4x hardware-accumulated QGMMA per K=128 chunk + 2x-unrolled cross-chunk ping-pong
            // (p0/p1) -> ZERO C7514, ZERO spills, 100% WARPGROUP.DEPBAR.LE gsb0, 0x1!
            // - For fp32_blk128: 1 direct L1 __ldg float weight scale per WG prefetched before WGMMA.
            // - For e8m0_blk32: 1 single coalesced float4 (kMmaN=128) or float2 (kMmaN=64) __ldg from
            // transposed [K/128, N/32] aligned scale table prefetched BEFORE WGMMA (zero post-wait LDG!).
            const float* sb_base_ptr = kE8M0Rescale
                ? (static_cast<const float*>(scale_desc.ptr) + ((n_base + n_wg_off) >> 5))
                : (static_cast<const float*>(scale_desc.ptr) +
                   static_cast<std::int64_t>((n_base + n_wg_off) >> 7) * scale_desc.stride_n);

            using SbReg = std::conditional_t<
                !kE8M0Rescale, float,
                std::conditional_t<kMmaN == 128, float4, float2>>;

            auto load_sb_chunk = [&](int c_cur) -> SbReg {
                if constexpr (!kE8M0Rescale) {
                    return __ldg(sb_base_ptr + c_cur);
                } else if constexpr (kMmaN == 128) {
                    return __ldg(reinterpret_cast<const float4*>(
                        sb_base_ptr + static_cast<std::int64_t>(c_cur) * scale_desc.stride_n));
                } else {
                    return __ldg(reinterpret_cast<const float2*>(
                        sb_base_ptr + static_cast<std::int64_t>(c_cur) * scale_desc.stride_n));
                }
            };

            auto issue_4x_wgmma = [&](int s_cur, float (&p)[kAccElems]) {
                const std::uint32_t a_lo = a_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kAStageStrideLo;
                const std::uint32_t b_lo = b_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kBStageStrideLo;
                wgmma_fence_operands(p);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                wgmma_e4m3_overwrite<kMmaN>(
                    make_wgmma_desc_from_lo_128b(a_lo + 0), make_wgmma_desc_from_lo_128b(b_lo + 0), p);
                wgmma_e4m3_acc<kMmaN>(
                    make_wgmma_desc_from_lo_128b(a_lo + 2), make_wgmma_desc_from_lo_128b(b_lo + 2), p);
                wgmma_e4m3_acc<kMmaN>(
                    make_wgmma_desc_from_lo_128b(a_lo + 4), make_wgmma_desc_from_lo_128b(b_lo + 4), p);
                wgmma_e4m3_acc<kMmaN>(
                    make_wgmma_desc_from_lo_128b(a_lo + 6), make_wgmma_desc_from_lo_128b(b_lo + 6), p);
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                wgmma_fence_operands(p);
            };

            auto promote_blk128 = [&](const float (&p)[kAccElems], float sa0, float sa1, const SbReg& sb_reg) {
                if constexpr (kE8M0Rescale) {
                    if constexpr (kMmaN == 128) {
                        const float sb_arr[4] = {sb_reg.x, sb_reg.y, sb_reg.z, sb_reg.w};
#pragma unroll
                        for (int nb = 0; nb < 4; ++nb) {
                            const float sc0 = sa0 * sb_arr[nb];
                            const float sc1 = sa1 * sb_arr[nb];
                            const int e_base = nb * 16;
#pragma unroll
                            for (int e = e_base; e < e_base + 16; e += 4) {
                                acc[e + 0] = fmaf(p[e + 0], sc0, acc[e + 0]);
                                acc[e + 1] = fmaf(p[e + 1], sc0, acc[e + 1]);
                                acc[e + 2] = fmaf(p[e + 2], sc1, acc[e + 2]);
                                acc[e + 3] = fmaf(p[e + 3], sc1, acc[e + 3]);
                            }
                        }
                    } else {
                        const float sb_arr[2] = {sb_reg.x, sb_reg.y};
#pragma unroll
                        for (int nb = 0; nb < 2; ++nb) {
                            const float sc0 = sa0 * sb_arr[nb];
                            const float sc1 = sa1 * sb_arr[nb];
                            const int e_base = nb * 16;
#pragma unroll
                            for (int e = e_base; e < e_base + 16; e += 4) {
                                acc[e + 0] = fmaf(p[e + 0], sc0, acc[e + 0]);
                                acc[e + 1] = fmaf(p[e + 1], sc0, acc[e + 1]);
                                acc[e + 2] = fmaf(p[e + 2], sc1, acc[e + 2]);
                                acc[e + 3] = fmaf(p[e + 3], sc1, acc[e + 3]);
                            }
                        }
                    }
                } else {
                    const float sc0 = sa0 * sb_reg;
                    const float sc1 = sa1 * sb_reg;
#pragma unroll
                    for (int e = 0; e < kAccElems; e += 4) {
                        acc[e + 0] = fmaf(p[e + 0], sc0, acc[e + 0]);
                        acc[e + 1] = fmaf(p[e + 1], sc0, acc[e + 1]);
                        acc[e + 2] = fmaf(p[e + 2], sc1, acc[e + 2]);
                        acc[e + 3] = fmaf(p[e + 3], sc1, acc[e + 3]);
                    }
                }
            };

            float p0[kAccElems], p1[kAccElems];
            int s_prev = static_cast<int>(fill % STAGES);
            {
                const std::uint32_t par0 = (fill / STAGES) & 1u;
                mbarrier_wait_parity_cta(&smem.full[s_prev], par0);
            }
            float sa0_0 = __uint_as_float(smem.a_scales[s_prev][m_wg_off + r0]);
            float sa1_0 = __uint_as_float(smem.a_scales[s_prev][m_wg_off + r1]);
            constexpr bool kDeferSbLoad = (SINGLE_WG_128 && !STREAM_K && kE8M0Rescale);
            SbReg sb_0{};
            if constexpr (!kDeferSbLoad) {
                sb_0 = load_sb_chunk(c_start);
            }
            issue_4x_wgmma(s_prev, p0);
            ++fill;

            int c = c_start + 1;
            for (; c + 1 < c_end; c += 2) {
                const int s1 = static_cast<int>(fill % STAGES);
                const std::uint32_t par1 = (fill / STAGES) & 1u;
                mbarrier_wait_parity_cta(&smem.full[s1], par1);
                const float sa0_1 = __uint_as_float(smem.a_scales[s1][m_wg_off + r0]);
                const float sa1_1 = __uint_as_float(smem.a_scales[s1][m_wg_off + r1]);
                SbReg sb_1{};
                if constexpr (!kDeferSbLoad) {
                    sb_1 = load_sb_chunk(c);
                }
                issue_4x_wgmma(s1, p1);
                ++fill;

                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                release_stage(s_prev);
                if constexpr (kDeferSbLoad) {
                    promote_blk128(p0, sa0_0, sa1_0, load_sb_chunk(c - 1));
                } else {
                    promote_blk128(p0, sa0_0, sa1_0, sb_0);
                }

                const int s2 = static_cast<int>(fill % STAGES);
                const std::uint32_t par2 = (fill / STAGES) & 1u;
                mbarrier_wait_parity_cta(&smem.full[s2], par2);
                sa0_0 = __uint_as_float(smem.a_scales[s2][m_wg_off + r0]);
                sa1_0 = __uint_as_float(smem.a_scales[s2][m_wg_off + r1]);
                if constexpr (!kDeferSbLoad) {
                    sb_0 = load_sb_chunk(c + 1);
                }
                issue_4x_wgmma(s2, p0);
                ++fill;

                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                release_stage(s1);
                if constexpr (kDeferSbLoad) {
                    promote_blk128(p1, sa0_1, sa1_1, load_sb_chunk(c));
                } else {
                    promote_blk128(p1, sa0_1, sa1_1, sb_1);
                }
                s_prev = s2;
            }
            if (c < c_end) {
                const int s1 = static_cast<int>(fill % STAGES);
                const std::uint32_t par1 = (fill / STAGES) & 1u;
                mbarrier_wait_parity_cta(&smem.full[s1], par1);
                const float sa0_1 = __uint_as_float(smem.a_scales[s1][m_wg_off + r0]);
                const float sa1_1 = __uint_as_float(smem.a_scales[s1][m_wg_off + r1]);
                SbReg sb_1{};
                if constexpr (!kDeferSbLoad) {
                    sb_1 = load_sb_chunk(c);
                }
                issue_4x_wgmma(s1, p1);
                ++fill;

                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                release_stage(s_prev);
                if constexpr (kDeferSbLoad) {
                    promote_blk128(p0, sa0_0, sa1_0, load_sb_chunk(c - 1));
                } else {
                    promote_blk128(p0, sa0_0, sa1_0, sb_0);
                }

                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                release_stage(s1);
                if constexpr (kDeferSbLoad) {
                    promote_blk128(p1, sa0_1, sa1_1, load_sb_chunk(c));
                } else {
                    promote_blk128(p1, sa0_1, sa1_1, sb_1);
                }
            } else {
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                release_stage(s_prev);
                if constexpr (kDeferSbLoad) {
                    promote_blk128(p0, sa0_0, sa1_0, load_sb_chunk(c - 1));
                } else {
                    promote_blk128(p0, sa0_0, sa1_0, sb_0);
                }
            }
        } else if constexpr (kDirectE8M0Blk) {
            // Fast e8m0_blk32 Path (native m64n128k32 or m64n64k32):
            // - Direct L1 __ldg uint32_t packed UE8M0 weight scales (ZERO smem.sfb, ZERO bar.sync 4!)
            // - Unified 2-step ping-pong loop (p0/p1) with post-wait CFG split -> ZERO ptxas C7514,
            // ZERO register spills, and 100% WARPGROUP.DEPBAR.LE gsb0, 0x1 QGMMA+FFMA overlap!
            constexpr int kNScaleBlocks = kMmaN / 32;  // 4 for m64n128k32, 2 for m64n64k32
            const std::uint8_t* sb_base = static_cast<const std::uint8_t*>(scale_desc.ptr);
            const int n_wg_base = n_base + n_wg_off;
            std::int64_t sb_offs[kNScaleBlocks];
#pragma unroll
            for (int nb = 0; nb < kNScaleBlocks; ++nb) {
                sb_offs[nb] = static_cast<std::int64_t>((n_wg_base + nb * 32) >> scale_desc.bn_shift) *
                              scale_desc.stride_n;
            }
            const bool bk32 = (scale_desc.bk_shift == 5);

            auto load_sb = [&](int c_cur, std::uint32_t (&sb_u)[kNScaleBlocks]) {
                if (bk32) {
                    const int koff = c_cur << 2;
#pragma unroll
                    for (int nb = 0; nb < kNScaleBlocks; ++nb) {
                        sb_u[nb] = __ldg(reinterpret_cast<const std::uint32_t*>(sb_base + sb_offs[nb] + koff));
                    }
                } else {
#pragma unroll
                    for (int nb = 0; nb < kNScaleBlocks; ++nb) {
                        sb_u[nb] = static_cast<std::uint32_t>(__ldg(sb_base + sb_offs[nb] + c_cur)) * 0x01010101u;
                    }
                }
            };

            auto issue_sub = [&](std::uint32_t a_lo, std::uint32_t b_lo, int sub_off, float (&p)[kAccElems]) {
                wgmma_fence_operands(p);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                wgmma_e4m3_overwrite<kMmaN>(
                    make_wgmma_desc_from_lo_128b(a_lo + sub_off),
                    make_wgmma_desc_from_lo_128b(b_lo + sub_off),
                    p);
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                wgmma_fence_operands(p);
            };

            // Uniform never-taken CFG split after wgmma.wait_group 1 prevents ptxas from hoisting
            // FFMA accumulator reads above wait_group 1 (which otherwise triggers C7514),
            // with ZERO warp divergence and ZERO WARPSYNC overhead.
            auto post_wait_cfg_split = [&]() {
                if (__builtin_expect(N < 0, 0)) {
                    asm volatile("membar.cta;" ::: "memory");
                }
            };

            auto promote_e8m0 = [&](const float (&p)[kAccElems],
                                    std::uint32_t asc0, std::uint32_t asc1,
                                    const std::uint32_t (&sb_u)[kNScaleBlocks], int sh) {
                const int ea0_bias = static_cast<int>((asc0 >> sh) & 0xffu) - 127;
                const int ea1_bias = static_cast<int>((asc1 >> sh) & 0xffu) - 127;
#pragma unroll
                for (int nb = 0; nb < kNScaleBlocks; ++nb) {
                    const int eb = static_cast<int>((sb_u[nb] >> sh) & 0xffu);
                    const int e0 = ea0_bias + eb;
                    const int e1 = ea1_bias + eb;
                    const float sc0 = __uint_as_float(static_cast<std::uint32_t>(e0 > 0 ? e0 : 0) << 23);
                    const float sc1 = __uint_as_float(static_cast<std::uint32_t>(e1 > 0 ? e1 : 0) << 23);
                    const int e_base = nb * 16;
#pragma unroll
                    for (int e = e_base; e < e_base + 16; e += 4) {
                        acc[e + 0] = fmaf(p[e + 0], sc0, acc[e + 0]);
                        acc[e + 1] = fmaf(p[e + 1], sc0, acc[e + 1]);
                        acc[e + 2] = fmaf(p[e + 2], sc1, acc[e + 2]);
                        acc[e + 3] = fmaf(p[e + 3], sc1, acc[e + 3]);
                    }
                }
            };

            float p0[kAccElems], p1[kAccElems];
            int s_cur = static_cast<int>(fill % STAGES);
            {
                const std::uint32_t par0 = (fill / STAGES) & 1u;
                mbarrier_wait_parity_cta(&smem.full[s_cur], par0);
            }
            ++fill;
            std::uint32_t asc0 = smem.a_scales[s_cur][m_wg_off + r0];
            std::uint32_t asc1 = smem.a_scales[s_cur][m_wg_off + r1];
            std::uint32_t sb_u[kNScaleBlocks];
            load_sb(c_start, sb_u);
            std::uint32_t a_lo = a_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kAStageStrideLo;
            std::uint32_t b_lo = b_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kBStageStrideLo;

            issue_sub(a_lo, b_lo, 0, p0);
            int sh_p0 = 0;
            const int total_steps = (c_end - c_start) << 2;
            int step = 1;
            for (; step + 1 < total_steps; step += 2) {
                // Odd step (sub1 in {1, 3}): always within current stage s_cur.
                const int sub1 = step & 3;
                issue_sub(a_lo, b_lo, sub1 << 1, p1);
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                post_wait_cfg_split();
                promote_e8m0(p0, asc0, asc1, sb_u, sh_p0);

                const std::uint32_t asc0_p1 = asc0;
                const std::uint32_t asc1_p1 = asc1;
                std::uint32_t sb_p1[kNScaleBlocks];
#pragma unroll
                for (int nb = 0; nb < kNScaleBlocks; ++nb) {
                    sb_p1[nb] = sb_u[nb];
                }
                const int sh_p1 = sub1 << 3;

                // Even step (sub2 in {2, 0}): if sub2 == 0, advance to next K=128 stage.
                const int sub2 = (step + 1) & 3;
                const int s_prev = s_cur;
                if (sub2 == 0) {
                    const int c_cur = c_start + ((step + 1) >> 2);
                    s_cur = static_cast<int>(fill % STAGES);
                    const std::uint32_t par = (fill / STAGES) & 1u;
                    mbarrier_wait_parity_cta(&smem.full[s_cur], par);
                    ++fill;
                    asc0 = smem.a_scales[s_cur][m_wg_off + r0];
                    asc1 = smem.a_scales[s_cur][m_wg_off + r1];
                    load_sb(c_cur, sb_u);
                    a_lo = a_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kAStageStrideLo;
                    b_lo = b_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kBStageStrideLo;
                }
                issue_sub(a_lo, b_lo, sub2 << 1, p0);
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                if (sub2 == 0) {
                    release_stage(s_prev);
                } else {
                    post_wait_cfg_split();
                }
                promote_e8m0(p1, asc0_p1, asc1_p1, sb_p1, sh_p1);
                sh_p0 = sub2 << 3;
            }
            if (step < total_steps) {
                issue_sub(a_lo, b_lo, 6, p1);
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                post_wait_cfg_split();
                promote_e8m0(p0, asc0, asc1, sb_u, sh_p0);

                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                release_stage(s_cur);
                promote_e8m0(p1, asc0, asc1, sb_u, 24);
            } else {
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                release_stage(s_cur);
                promote_e8m0(p0, asc0, asc1, sb_u, sh_p0);
            }
        } else {
            // General bk=32 / row-wise UE8M0 / fp32_blk128 (with MX32 act) path:
            // Also uses the unified 2-step ping-pong loop for ZERO ptxas C7514 serialization.
            const float* sb_row_ptr = (kDirectFp32Blk128 && !scale_desc.is_transposed_k128)
                ? (static_cast<const float*>(scale_desc.ptr) + ((n_base + n_wg_off) >> 7) * scale_desc.stride_n)
                : nullptr;
            const float* sb_t128_base = (kDirectFp32Blk128 && scale_desc.is_transposed_k128)
                ? (static_cast<const float*>(scale_desc.ptr) + ((n_base + n_wg_off) >> 5))
                : nullptr;

            auto promote = [&](const float (&p)[kAccElems], int kb_global,
                               std::uint32_t asc0, std::uint32_t asc1, int sh, float sb_val) {
                const float sa0 = decode_e8m0(static_cast<std::uint8_t>((asc0 >> sh) & 0xffu));
                const float sa1 = decode_e8m0(static_cast<std::uint8_t>((asc1 >> sh) & 0xffu));
                if constexpr (kDirectFp32Blk128) {
                    if (!scale_desc.is_transposed_k128) {
                        const float sc0 = sa0 * sb_val;
                        const float sc1 = sa1 * sb_val;
#pragma unroll
                        for (int e = 0; e < kAccElems; e += 4) {
                            acc[e + 0] = fmaf(p[e + 0], sc0, acc[e + 0]);
                            acc[e + 1] = fmaf(p[e + 1], sc0, acc[e + 1]);
                            acc[e + 2] = fmaf(p[e + 2], sc1, acc[e + 2]);
                            acc[e + 3] = fmaf(p[e + 3], sc1, acc[e + 3]);
                        }
                        return;
                    } else {
                        const int c_k128 = kb_global >> 2;
                        const float* sp = sb_t128_base + static_cast<std::int64_t>(c_k128) * scale_desc.stride_n;
                        if constexpr (kMmaN == 128) {
                            const float4 sv = __ldg(reinterpret_cast<const float4*>(sp));
                            const float sarr[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
                            for (int nb = 0; nb < 4; ++nb) {
                                const float sc0 = sa0 * sarr[nb];
                                const float sc1 = sa1 * sarr[nb];
                                const int eb = nb * 16;
#pragma unroll
                                for (int e = eb; e < eb + 16; e += 4) {
                                    acc[e + 0] = fmaf(p[e + 0], sc0, acc[e + 0]);
                                    acc[e + 1] = fmaf(p[e + 1], sc0, acc[e + 1]);
                                    acc[e + 2] = fmaf(p[e + 2], sc1, acc[e + 2]);
                                    acc[e + 3] = fmaf(p[e + 3], sc1, acc[e + 3]);
                                }
                            }
                        } else {
                            const float2 sv = __ldg(reinterpret_cast<const float2*>(sp));
                            const float sarr[2] = {sv.x, sv.y};
#pragma unroll
                            for (int nb = 0; nb < 2; ++nb) {
                                const float sc0 = sa0 * sarr[nb];
                                const float sc1 = sa1 * sarr[nb];
                                const int eb = nb * 16;
#pragma unroll
                                for (int e = eb; e < eb + 16; e += 4) {
                                    acc[e + 0] = fmaf(p[e + 0], sc0, acc[e + 0]);
                                    acc[e + 1] = fmaf(p[e + 1], sc0, acc[e + 1]);
                                    acc[e + 2] = fmaf(p[e + 2], sc1, acc[e + 2]);
                                    acc[e + 3] = fmaf(p[e + 3], sc1, acc[e + 3]);
                                }
                            }
                        }
                        return;
                    }
                }
                const int k_col = kb_global * 32;
#pragma unroll
                for (int e = 0; e < kAccElems; e += 4) {
                    const int col0 = n_base + n_wg_off + (e >> 2) * 8 + tl * 2;
                    const float sw0 = load_weight_scale<IS_E8M0>(scale_desc, col0, k_col);
                    const float sw1 = load_weight_scale<IS_E8M0>(scale_desc, col0 + 1, k_col);
                    acc[e + 0] = fmaf(p[e + 0], sa0 * sw0, acc[e + 0]);
                    acc[e + 1] = fmaf(p[e + 1], sa0 * sw1, acc[e + 1]);
                    acc[e + 2] = fmaf(p[e + 2], sa1 * sw0, acc[e + 2]);
                    acc[e + 3] = fmaf(p[e + 3], sa1 * sw1, acc[e + 3]);
                }
            };

            auto issue_sub = [&](std::uint32_t a_lo, std::uint32_t b_lo, int sub_off, float (&p)[kAccElems]) {
                wgmma_fence_operands(p);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                wgmma_e4m3_overwrite<kMmaN>(
                    make_wgmma_desc_from_lo_128b(a_lo + sub_off),
                    make_wgmma_desc_from_lo_128b(b_lo + sub_off),
                    p);
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                wgmma_fence_operands(p);
            };

            auto post_wait_cfg_split = [&]() {
                if (__builtin_expect(N < 0, 0)) {
                    asm volatile("membar.cta;" ::: "memory");
                }
            };

            float p0[kAccElems], p1[kAccElems];
            int s_cur = static_cast<int>(fill % STAGES);
            {
                const std::uint32_t par0 = (fill / STAGES) & 1u;
                mbarrier_wait_parity_cta(&smem.full[s_cur], par0);
            }
            ++fill;
            std::uint32_t asc0 = smem.a_scales[s_cur][m_wg_off + r0];
            std::uint32_t asc1 = smem.a_scales[s_cur][m_wg_off + r1];
            float sb_val = (sb_row_ptr != nullptr) ? __ldg(sb_row_ptr + c_start) : 0.0f;
            std::uint32_t a_lo = a_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kAStageStrideLo;
            std::uint32_t b_lo = b_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kBStageStrideLo;

            issue_sub(a_lo, b_lo, 0, p0);
            int sh_p0 = 0;
            int kb_p0 = c_start << 2;
            const int total_steps = (c_end - c_start) << 2;
            int step = 1;
            for (; step + 1 < total_steps; step += 2) {
                const int sub1 = step & 3;
                issue_sub(a_lo, b_lo, sub1 << 1, p1);
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                post_wait_cfg_split();
                promote(p0, kb_p0, asc0, asc1, sh_p0, sb_val);

                const std::uint32_t asc0_p1 = asc0;
                const std::uint32_t asc1_p1 = asc1;
                const float sb_p1 = sb_val;
                const int sh_p1 = sub1 << 3;
                const int kb_p1 = (c_start << 2) + step;

                const int sub2 = (step + 1) & 3;
                const int s_prev = s_cur;
                if (sub2 == 0) {
                    const int c_cur = c_start + ((step + 1) >> 2);
                    s_cur = static_cast<int>(fill % STAGES);
                    const std::uint32_t par = (fill / STAGES) & 1u;
                    mbarrier_wait_parity_cta(&smem.full[s_cur], par);
                    ++fill;
                    asc0 = smem.a_scales[s_cur][m_wg_off + r0];
                    asc1 = smem.a_scales[s_cur][m_wg_off + r1];
                    sb_val = (sb_row_ptr != nullptr) ? __ldg(sb_row_ptr + c_cur) : 0.0f;
                    a_lo = a_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kAStageStrideLo;
                    b_lo = b_desc_lo0 + static_cast<std::uint32_t>(s_cur) * kBStageStrideLo;
                }
                issue_sub(a_lo, b_lo, sub2 << 1, p0);
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                if (sub2 == 0) {
                    release_stage(s_prev);
                } else {
                    post_wait_cfg_split();
                }
                promote(p1, kb_p1, asc0_p1, asc1_p1, sh_p1, sb_p1);
                sh_p0 = sub2 << 3;
                kb_p0 = (c_start << 2) + step + 1;
            }
            if (step < total_steps) {
                issue_sub(a_lo, b_lo, 6, p1);
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
                post_wait_cfg_split();
                promote(p0, kb_p0, asc0, asc1, sh_p0, sb_val);

                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                release_stage(s_cur);
                promote(p1, (c_start << 2) + step, asc0, asc1, 24, sb_val);
            } else {
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                release_stage(s_cur);
                promote(p0, kb_p0, asc0, asc1, sh_p0, sb_val);
            }
        }

        // Deterministic Stream-K partial handoff / reduction.
        if constexpr (STREAM_K) {
            if (c_start > 0) {
                // Helper CTA (guaranteed at most once per CTA): write coalesced FP32 partials & signal.
                float* my_buf = sk_partials + static_cast<std::size_t>(cta_id) * kSkSlotFloats;
#pragma unroll
                for (int e = 0; e < kAccElems; ++e) {
                    my_buf[e * kConsThreads + c_tid] = acc[e];
                }
                asm volatile("barrier.sync 4, %0;" :: "n"(kConsThreads) : "memory");
                if (c_tid == 0) {
                    asm volatile("st.release.gpu.global.u32 [%0], 1;" :: "l"(sk_ready + cta_id) : "memory");
                }
                return;
            }
            if (c_end < k_chunks) {
                // Owner CTA: wait for helpers in fixed ascending order, accumulate, and self-reset flags.
                const int unit_end_w = (unit + 1) * k_chunks;
                for (int he = eff_id + 1; he < eff_ctas; ++he) {
                    const int h_begin = (he * total_work) / eff_ctas;
                    if (h_begin >= unit_end_w) break;
                    const int h_cta = CLUSTER_MCAST_A ? (he * 2 + static_cast<int>(cta_rank)) : he;
                    if (c_tid == 0) {
                        std::uint32_t flag = 0u;
                        do {
                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                                         : "=r"(flag) : "l"(sk_ready + h_cta) : "memory");
                        } while (flag == 0u);
                    }
                    asm volatile("barrier.sync 4, %0;" :: "n"(kConsThreads) : "memory");
                    const float* h_buf = sk_partials + static_cast<std::size_t>(h_cta) * kSkSlotFloats;
#pragma unroll
                    for (int e = 0; e < kAccElems; ++e) {
                        acc[e] += ld_global_f32_coherent(h_buf + e * kConsThreads + c_tid);
                    }
                    asm volatile("barrier.sync 4, %0;" :: "n"(kConsThreads) : "memory");
                    if (c_tid == 0) {
                        asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(sk_ready + h_cta) : "memory");
                    }
                }
            }
        }

        // Epilogue.
        if constexpr (EPI_MODE == 4 && OUT_BLK128) {
            const int gm0 = m_base + m_wg_off + r0;
            const int gm1 = m_base + m_wg_off + r1;
            const int gn_base = n_base + n_wg_off;
            auto* z_fp8 = static_cast<std::uint8_t*>(out0_ptr);
            auto* z_sc_f32 = static_cast<float*>(out1_ptr);
            auto* z_smem = reinterpret_cast<std::uint8_t*>(&smem.out_bf16[c_wg][0][0]);

            float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
            for (int e = 0; e < 64; e += 4) {
                amax0 = fmaxf(amax0, fmaxf(fabsf(acc[e + 0]), fabsf(acc[e + 1])));
                amax1 = fmaxf(amax1, fmaxf(fabsf(acc[e + 2]), fabsf(acc[e + 3])));
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

            const float sc0 = fmaxf(amax0, 1e-10f) * (1.0f / 448.0f);
            const float sc1 = fmaxf(amax1, 1e-10f) * (1.0f / 448.0f);
            const float inv0 = 1.0f / sc0;
            const float inv1 = 1.0f / sc1;

#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int ee = i * 4;
                const int local_c = i * 8 + tl * 2;
                *reinterpret_cast<std::uint16_t*>(z_smem + r0 * 128 + local_c) =
                    cvt_f32x2_to_e4m3x2(acc[ee + 0] * inv0, acc[ee + 1] * inv0);
                *reinterpret_cast<std::uint16_t*>(z_smem + r1 * 128 + local_c) =
                    cvt_f32x2_to_e4m3x2(acc[ee + 2] * inv1, acc[ee + 3] * inv1);
            }
            if (tl == 0) {
                const int chunk_idx = gn_base >> 7;
                if (gm0 < T_aligned) {
                    z_sc_f32[static_cast<std::int64_t>(chunk_idx) * T_aligned + gm0] =
                        (gm0 < T) ? sc0 : 0.0f;
                }
                if (gm1 < T_aligned) {
                    z_sc_f32[static_cast<std::int64_t>(chunk_idx) * T_aligned + gm1] =
                        (gm1 < T) ? sc1 : 0.0f;
                }
            }
            asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int idx = wg_tid + k * 128;
                const int row_l = idx >> 3;
                const int vc = idx & 7;
                const int gm = m_base + m_wg_off + row_l;
                if (gm < T) {
                    const uint4 v = *reinterpret_cast<const uint4*>(z_smem + row_l * 128 + vc * 16);
                    *reinterpret_cast<uint4*>(
                        z_fp8 + static_cast<std::int64_t>(gm) * N + gn_base + vc * 16) = v;
                }
            }
            asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");
        } else if constexpr (EPI_MODE == 4 && !OUT_BLK128 && kMmaN == 128) {
            // Single-barrier 128-column fused MXFP8 (1x32 UE8M0) epilogue for WO_A -> WO_B!
            const int gm0 = m_base + m_wg_off + r0;
            const int gm1 = m_base + m_wg_off + r1;
            const int gn_base = n_base + n_wg_off;
            auto* z_fp8 = static_cast<std::uint8_t*>(out0_ptr);
            auto* z_sc_u32 = static_cast<std::uint32_t*>(out1_ptr);
            auto* z_smem = reinterpret_cast<std::uint8_t*>(&smem.out_bf16[c_wg][0][0]);

            std::uint32_t packed_r0 = 0u, packed_r1 = 0u;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                const int e_base = blk * 16;
                float v0[8], v1[8];
                float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
                for (int o = 0; o < 4; ++o) {
                    const int ee = e_base + o * 4;
                    v0[2 * o + 0] = bf16_bits_to_f32(f32_to_bf16_bits(acc[ee + 0]));
                    v0[2 * o + 1] = bf16_bits_to_f32(f32_to_bf16_bits(acc[ee + 1]));
                    v1[2 * o + 0] = bf16_bits_to_f32(f32_to_bf16_bits(acc[ee + 2]));
                    v1[2 * o + 1] = bf16_bits_to_f32(f32_to_bf16_bits(acc[ee + 3]));
                    amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * o + 0]), fabsf(v0[2 * o + 1])));
                    amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * o + 0]), fabsf(v1[2 * o + 1])));
                }
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

                float inv0, inv1;
                const std::uint8_t e8_0 = encode_mxfp8_e8m0(amax0, inv0);
                const std::uint8_t e8_1 = encode_mxfp8_e8m0(amax1, inv1);
                packed_r0 |= (static_cast<std::uint32_t>(e8_0) << (8 * blk));
                packed_r1 |= (static_cast<std::uint32_t>(e8_1) << (8 * blk));
#pragma unroll
                for (int o = 0; o < 4; ++o) {
                    const int local_c = blk * 32 + o * 8 + tl * 2;
                    *reinterpret_cast<std::uint16_t*>(z_smem + r0 * 128 + local_c) =
                        cvt_f32x2_to_e4m3x2(v0[2 * o + 0] * inv0, v0[2 * o + 1] * inv0);
                    *reinterpret_cast<std::uint16_t*>(z_smem + r1 * 128 + local_c) =
                        cvt_f32x2_to_e4m3x2(v1[2 * o + 0] * inv1, v1[2 * o + 1] * inv1);
                }
            }
            if (tl == 0) {
                const int chunk_idx = gn_base >> 7;
                if (gm0 < T_aligned) {
                    z_sc_u32[static_cast<std::int64_t>(chunk_idx) * T_aligned + gm0] =
                        (gm0 < T) ? packed_r0 : 0u;
                }
                if (gm1 < T_aligned) {
                    z_sc_u32[static_cast<std::int64_t>(chunk_idx) * T_aligned + gm1] =
                        (gm1 < T) ? packed_r1 : 0u;
                }
            }
            asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int idx = wg_tid + k * 128;
                const int row_l = idx >> 3;
                const int vc = idx & 7;
                const int gm = m_base + m_wg_off + row_l;
                if (gm < T) {
                    const uint4 v = *reinterpret_cast<const uint4*>(z_smem + row_l * 128 + vc * 16);
                    *reinterpret_cast<uint4*>(
                        z_fp8 + static_cast<std::int64_t>(gm) * N + gn_base + vc * 16) = v;
                }
            }
            asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");
        } else if constexpr (kWide128Epi) {
            // Single-barrier 128-column BF16 epilogue for 128x128 and 64x256!
            const int gm0 = m_base + m_wg_off + r0;
            const int gm1 = m_base + m_wg_off + r1;
            const int gn_base = n_base + n_wg_off;

            // First 64 columns (never RoPE since nope_dim=448, head_dim=512, gn_base%128==0).
#pragma unroll
            for (int e = 0; e < 32; e += 4) {
                const int local_c = (e >> 2) * 8 + tl * 2;
                *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r0][local_c]) =
                    f32x2_to_bf16x2_bits(acc[e + 0], acc[e + 1]);
                *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r1][local_c]) =
                    f32x2_to_bf16x2_bits(acc[e + 2], acc[e + 3]);
            }
            // Second 64 columns (cols 64..127).
            if constexpr (EPI_MODE == 3) {
                const bool is_rope_hi = (((gn_base + 64) & (head_dim - 1)) >= nope_dim);
                if (is_rope_hi) {
                    const int rope_half = (head_dim - nope_dim) >> 1;
                    auto load_pos = [&](int row) -> std::int64_t {
                        if (row >= T) return -1;
                        if (pos_is_i64) {
                            return __ldg(static_cast<const std::int64_t*>(positions_ptr) + row);
                        }
                        return static_cast<std::int64_t>(__ldg(static_cast<const std::int32_t*>(positions_ptr) + row));
                    };
                    const std::int64_t pos0 = load_pos(gm0);
                    const std::int64_t pos1 = load_pos(gm1);
                    const bool ok0 = (pos0 >= 0 && pos0 < cos_sin.rows);
                    const bool ok1 = (pos1 >= 0 && pos1 < cos_sin.rows);
                    const float* cs0 = ok0 ? (cos_sin.ptr + pos0 * (rope_half * 2)) : nullptr;
                    const float* cs1 = ok1 ? (cos_sin.ptr + pos1 * (rope_half * 2)) : nullptr;
#pragma unroll
                    for (int e = 0; e < 32; e += 4) {
                        const int local_c = (e >> 2) * 8 + tl * 2;
                        const int p_idx = local_c >> 1;
                        if (ok0) {
                            const float c0 = __ldg(cs0 + p_idx);
                            const float s0 = __ldg(cs0 + rope_half + p_idx);
                            const float e0 = bf16_bits_to_f32(f32_to_bf16_bits(acc[32 + e + 0]));
                            const float o0 = bf16_bits_to_f32(f32_to_bf16_bits(acc[32 + e + 1]));
                            *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r0][64 + local_c]) =
                                f32x2_to_bf16x2_bits(e0 * c0 - o0 * s0, o0 * c0 + e0 * s0);
                        } else {
                            *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r0][64 + local_c]) = 0u;
                        }

                        if (ok1) {
                            const float c1 = __ldg(cs1 + p_idx);
                            const float s1 = __ldg(cs1 + rope_half + p_idx);
                            const float e1 = bf16_bits_to_f32(f32_to_bf16_bits(acc[32 + e + 2]));
                            const float o1 = bf16_bits_to_f32(f32_to_bf16_bits(acc[32 + e + 3]));
                            *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r1][64 + local_c]) =
                                f32x2_to_bf16x2_bits(e1 * c1 - o1 * s1, o1 * c1 + e1 * s1);
                        } else {
                            *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r1][64 + local_c]) = 0u;
                        }
                    }
                } else {
#pragma unroll
                    for (int e = 32; e < 64; e += 4) {
                        const int local_c = (e >> 2) * 8 + tl * 2;
                        *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r0][local_c]) =
                            f32x2_to_bf16x2_bits(acc[e + 0], acc[e + 1]);
                        *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r1][local_c]) =
                            f32x2_to_bf16x2_bits(acc[e + 2], acc[e + 3]);
                    }
                }
            } else {
#pragma unroll
                for (int e = 32; e < 64; e += 4) {
                    const int local_c = (e >> 2) * 8 + tl * 2;
                    *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r0][local_c]) =
                        f32x2_to_bf16x2_bits(acc[e + 0], acc[e + 1]);
                    *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r1][local_c]) =
                        f32x2_to_bf16x2_bits(acc[e + 2], acc[e + 3]);
                }
            }

            asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");

            if constexpr (EPI_MODE == 2) {
                const bool is_q = (gn_base < q_dim);
                auto* seg_out = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
                const int seg_dim = is_q ? q_dim : (N - q_dim);
                const int seg_n_base = is_q ? gn_base : (gn_base - q_dim);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int idx = wg_tid + k * 128;  // 0..1023 -> 64 rows x 16 uint4
                    const int row_l = idx >> 4;
                    const int vc = idx & 15;
                    const int gm = m_base + m_wg_off + row_l;
                    if (gm < T) {
                        const uint4 v = *reinterpret_cast<const uint4*>(&smem.out_bf16[c_wg][row_l][vc * 8]);
                        *reinterpret_cast<uint4*>(
                            seg_out + static_cast<std::int64_t>(gm) * seg_dim + seg_n_base + vc * 8) = v;
                    }
                }
            } else {
                auto* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int idx = wg_tid + k * 128;
                    const int row_l = idx >> 4;
                    const int vc = idx & 15;
                    const int gm = m_base + m_wg_off + row_l;
                    if (gm < T) {
                        const uint4 v = *reinterpret_cast<const uint4*>(&smem.out_bf16[c_wg][row_l][vc * 8]);
                        *reinterpret_cast<uint4*>(
                            out_bf16 + static_cast<std::int64_t>(gm) * N + gn_base + vc * 8) = v;
                    }
                }
            }
            asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");
        } else {
            auto flush_64_epilogue = [&](const float* slice_acc, int sub_n_off) {
                const int gm0 = m_base + m_wg_off + r0;
                const int gm1 = m_base + m_wg_off + r1;
                const int gn_base = n_base + n_wg_off + sub_n_off;

                if constexpr (EPI_MODE == 1) {
                    auto* out_f32 = static_cast<float*>(out0_ptr);
#pragma unroll
                    for (int e = 0; e < 32; e += 4) {
                        const int col0 = gn_base + (e >> 2) * 8 + tl * 2;
                        if (gm0 < T) {
                            *reinterpret_cast<float2*>(out_f32 + static_cast<std::int64_t>(gm0) * N + col0) =
                                make_float2(slice_acc[e + 0], slice_acc[e + 1]);
                        }
                        if (gm1 < T) {
                            *reinterpret_cast<float2*>(out_f32 + static_cast<std::int64_t>(gm1) * N + col0) =
                                make_float2(slice_acc[e + 2], slice_acc[e + 3]);
                        }
                    }
                } else if constexpr (EPI_MODE == 0 || EPI_MODE == 2 || EPI_MODE == 3) {
                    if constexpr (EPI_MODE == 3) {
                        const bool is_rope_slice = ((gn_base & (head_dim - 1)) >= nope_dim);
                        if (is_rope_slice) {
                            const int rope_half = (head_dim - nope_dim) >> 1;
                            auto load_pos = [&](int row) -> std::int64_t {
                                if (row >= T) return -1;
                                if (pos_is_i64) {
                                    return __ldg(static_cast<const std::int64_t*>(positions_ptr) + row);
                                }
                                return static_cast<std::int64_t>(__ldg(static_cast<const std::int32_t*>(positions_ptr) + row));
                            };
                            const std::int64_t pos0 = load_pos(gm0);
                            const std::int64_t pos1 = load_pos(gm1);
                            const bool ok0 = (pos0 >= 0 && pos0 < cos_sin.rows);
                            const bool ok1 = (pos1 >= 0 && pos1 < cos_sin.rows);
                            const float* cs0 = ok0 ? (cos_sin.ptr + pos0 * (rope_half * 2)) : nullptr;
                            const float* cs1 = ok1 ? (cos_sin.ptr + pos1 * (rope_half * 2)) : nullptr;
#pragma unroll
                            for (int e = 0; e < 32; e += 4) {
                                const int local_c = (e >> 2) * 8 + tl * 2;
                                const int p_idx = local_c >> 1;
                                if (ok0) {
                                    const float c0 = __ldg(cs0 + p_idx);
                                    const float s0 = __ldg(cs0 + rope_half + p_idx);
                                    const float e0 = bf16_bits_to_f32(f32_to_bf16_bits(slice_acc[e + 0]));
                                    const float o0 = bf16_bits_to_f32(f32_to_bf16_bits(slice_acc[e + 1]));
                                    *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r0][local_c]) =
                                        f32x2_to_bf16x2_bits(e0 * c0 - o0 * s0, o0 * c0 + e0 * s0);
                                } else {
                                    *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r0][local_c]) = 0u;
                                }

                                if (ok1) {
                                    const float c1 = __ldg(cs1 + p_idx);
                                    const float s1 = __ldg(cs1 + rope_half + p_idx);
                                    const float e1 = bf16_bits_to_f32(f32_to_bf16_bits(slice_acc[e + 2]));
                                    const float o1 = bf16_bits_to_f32(f32_to_bf16_bits(slice_acc[e + 3]));
                                    *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r1][local_c]) =
                                        f32x2_to_bf16x2_bits(e1 * c1 - o1 * s1, o1 * c1 + e1 * s1);
                                } else {
                                    *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r1][local_c]) = 0u;
                                }
                            }
                        } else {
#pragma unroll
                            for (int e = 0; e < 32; e += 4) {
                                const int local_c = (e >> 2) * 8 + tl * 2;
                                *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r0][local_c]) =
                                    f32x2_to_bf16x2_bits(slice_acc[e + 0], slice_acc[e + 1]);
                                *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r1][local_c]) =
                                    f32x2_to_bf16x2_bits(slice_acc[e + 2], slice_acc[e + 3]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int e = 0; e < 32; e += 4) {
                            const int local_c = (e >> 2) * 8 + tl * 2;
                            *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r0][local_c]) =
                                f32x2_to_bf16x2_bits(slice_acc[e + 0], slice_acc[e + 1]);
                            *reinterpret_cast<std::uint32_t*>(&smem.out_bf16[c_wg][r1][local_c]) =
                                f32x2_to_bf16x2_bits(slice_acc[e + 2], slice_acc[e + 3]);
                        }
                    }
                    asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");

                    if constexpr (EPI_MODE == 2) {
                        const bool is_q = (gn_base < q_dim);
                        auto* seg_out = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
                        const int seg_dim = is_q ? q_dim : (N - q_dim);
                        const int seg_n_base = is_q ? gn_base : (gn_base - q_dim);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int idx = wg_tid + k * 128;
                            const int row_l = idx >> 3;
                            const int vc = idx & 7;
                            const int gm = m_base + m_wg_off + row_l;
                            if (gm < T) {
                                const uint4 v = *reinterpret_cast<const uint4*>(&smem.out_bf16[c_wg][row_l][vc * 8]);
                                *reinterpret_cast<uint4*>(
                                    seg_out + static_cast<std::int64_t>(gm) * seg_dim + seg_n_base + vc * 8) = v;
                            }
                        }
                    } else {
                        auto* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int idx = wg_tid + k * 128;
                            const int row_l = idx >> 3;
                            const int vc = idx & 7;
                            const int gm = m_base + m_wg_off + row_l;
                            if (gm < T) {
                                const uint4 v = *reinterpret_cast<const uint4*>(&smem.out_bf16[c_wg][row_l][vc * 8]);
                                *reinterpret_cast<uint4*>(
                                    out_bf16 + static_cast<std::int64_t>(gm) * N + gn_base + vc * 8) = v;
                            }
                        }
                    }
                    asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");
                } else if constexpr (EPI_MODE == 4 && !OUT_BLK128) {
                    auto* z_fp8 = static_cast<std::uint8_t*>(out0_ptr);
                    auto* z_sc_u16 = static_cast<std::uint16_t*>(out1_ptr);
                    auto* z_smem = reinterpret_cast<std::uint8_t*>(&smem.out_bf16[c_wg][0][0]);

                    std::uint8_t e8_r0[2], e8_r1[2];
#pragma unroll
                    for (int blk = 0; blk < 2; ++blk) {
                        const int e_base = blk * 16;
                        float v0[8], v1[8];
                        float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
                        for (int o = 0; o < 4; ++o) {
                            const int ee = e_base + o * 4;
                            v0[2 * o + 0] = bf16_bits_to_f32(f32_to_bf16_bits(slice_acc[ee + 0]));
                            v0[2 * o + 1] = bf16_bits_to_f32(f32_to_bf16_bits(slice_acc[ee + 1]));
                            v1[2 * o + 0] = bf16_bits_to_f32(f32_to_bf16_bits(slice_acc[ee + 2]));
                            v1[2 * o + 1] = bf16_bits_to_f32(f32_to_bf16_bits(slice_acc[ee + 3]));
                            amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * o + 0]), fabsf(v0[2 * o + 1])));
                            amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * o + 0]), fabsf(v1[2 * o + 1])));
                        }
                        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
                        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
                        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
                        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));

                        float inv0, inv1;
                        e8_r0[blk] = encode_mxfp8_e8m0(amax0, inv0);
                        e8_r1[blk] = encode_mxfp8_e8m0(amax1, inv1);
#pragma unroll
                        for (int o = 0; o < 4; ++o) {
                            const int local_c = blk * 32 + o * 8 + tl * 2;
                            *reinterpret_cast<std::uint16_t*>(z_smem + r0 * 64 + local_c) =
                                cvt_f32x2_to_e4m3x2(v0[2 * o + 0] * inv0, v0[2 * o + 1] * inv0);
                            *reinterpret_cast<std::uint16_t*>(z_smem + r1 * 64 + local_c) =
                                cvt_f32x2_to_e4m3x2(v1[2 * o + 0] * inv1, v1[2 * o + 1] * inv1);
                        }
                    }
                    if (tl == 0) {
                        const int chunk_idx = gn_base >> 7;
                        const int half_idx = (gn_base >> 6) & 1;
                        if (gm0 < T_aligned) {
                            z_sc_u16[(static_cast<std::int64_t>(chunk_idx) * T_aligned + gm0) * 2 + half_idx] =
                                (gm0 < T)
                                ? (static_cast<std::uint16_t>(e8_r0[0]) | (static_cast<std::uint16_t>(e8_r0[1]) << 8))
                                : 0u;
                        }
                        if (gm1 < T_aligned) {
                            z_sc_u16[(static_cast<std::int64_t>(chunk_idx) * T_aligned + gm1) * 2 + half_idx] =
                                (gm1 < T)
                                ? (static_cast<std::uint16_t>(e8_r1[0]) | (static_cast<std::uint16_t>(e8_r1[1]) << 8))
                                : 0u;
                        }
                    }
                    asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int idx = wg_tid + k * 128;
                        const int row_l = idx >> 2;
                        const int vc = idx & 3;
                        const int gm = m_base + m_wg_off + row_l;
                        if (gm < T) {
                            const uint4 v = *reinterpret_cast<const uint4*>(z_smem + row_l * 64 + vc * 16);
                            *reinterpret_cast<uint4*>(
                                z_fp8 + static_cast<std::int64_t>(gm) * N + gn_base + vc * 16) = v;
                        }
                    }
                    asm volatile("barrier.sync %0, 128;" :: "r"(5 + c_wg) : "memory");
                }
            };

            if constexpr (kMmaN == 64) {
                flush_64_epilogue(acc, 0);
            } else {
                flush_64_epilogue(&acc[0], 0);
                flush_64_epilogue(&acc[32], 64);
            }
        }
    };

    if constexpr (STREAM_K) {
        int cur_w = work_begin;
        while (cur_w < work_end) {
            const int unit = cur_w / k_chunks;
            const int c_start = cur_w - unit * k_chunks;
            const int unit_end_w = (unit + 1) * k_chunks;
            const int c_end = ((work_end < unit_end_w) ? work_end : unit_end_w) - unit * k_chunks;
            run_segment(unit, c_start, c_end);
            cur_w += (c_end - c_start);
        }
    } else {
        for (int unit = eff_id; unit < total_units; unit += eff_ctas) {
            run_segment(unit, 0, k_chunks);
        }
    }
    }  // end Consumer else

    if constexpr (CLUSTER_MCAST_A) {
        cluster_arrive_wait();
    }
}

// Standard persistent WS entrypoint (17 args — preserves exact signature for external callers like lm_head/edge_ops.cu).
template <
    int BM,
    int BN,
    int STAGES,
    bool IS_E8M0,
    bool BLOCK_N_GE_32,
    bool IS_GROUPED,
    int EPI_MODE,
    bool PDL_WAIT,
    bool PDL_TRIGGER,
    bool ACT_BLK128 = false,
    bool OUT_BLK128 = false,
    bool SINGLE_WG_128 = false,
    bool CLUSTER_MCAST_A = false>
__global__ void __launch_bounds__(
    (SINGLE_WG_128 ? 256 : ((BM == 128 || BN == 128 || BN == 256) ? 384 : 256)),
    ((BM == 64 && BN == 64) || (BM == 64 && BN == 128 && SINGLE_WG_128 && STAGES <= 4)) ? 2 : 1)
attn_proj_qgmma_ws_kernel(
    const __grid_constant__ CUtensorMap amap,
    const __grid_constant__ CUtensorMap bmap,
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
    attn_proj_qgmma_ws_impl<
        BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, IS_GROUPED, EPI_MODE,
        PDL_WAIT, PDL_TRIGGER, ACT_BLK128, OUT_BLK128, SINGLE_WG_128, false, CLUSTER_MCAST_A>(
        amap, bmap, a_scales_ptr, scale_desc, out0_ptr, out1_ptr,
        positions_ptr, pos_is_i64, cos_sin,
        T, T_aligned, N, K_group, group_n_size, q_dim, head_dim, nope_dim,
        nullptr, nullptr);
}

// Deterministic Stream-K persistent WS entrypoint (19 args).
template <
    int BM,
    int BN,
    int STAGES,
    bool IS_E8M0,
    bool BLOCK_N_GE_32,
    bool IS_GROUPED,
    int EPI_MODE,
    bool PDL_WAIT,
    bool PDL_TRIGGER,
    bool ACT_BLK128 = false,
    bool OUT_BLK128 = false,
    bool SINGLE_WG_128 = false,
    bool CLUSTER_MCAST_A = false>
__global__ void __launch_bounds__(
    (SINGLE_WG_128 ? 256 : ((BM == 128 || BN == 128 || BN == 256) ? 384 : 256)),
    1)
attn_proj_qgmma_ws_sk_kernel(
    const __grid_constant__ CUtensorMap amap,
    const __grid_constant__ CUtensorMap bmap,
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
    int nope_dim,
    float* __restrict__ sk_partials,
    std::uint32_t* __restrict__ sk_ready) {
    attn_proj_qgmma_ws_impl<
        BM, BN, STAGES, IS_E8M0, BLOCK_N_GE_32, IS_GROUPED, EPI_MODE,
        PDL_WAIT, PDL_TRIGGER, ACT_BLK128, OUT_BLK128, SINGLE_WG_128, true, CLUSTER_MCAST_A>(
        amap, bmap, a_scales_ptr, scale_desc, out0_ptr, out1_ptr,
        positions_ptr, pos_is_i64, cos_sin,
        T, T_aligned, N, K_group, group_n_size, q_dim, head_dim, nope_dim,
        sk_partials, sk_ready);
}

}  // namespace keel_deepseek_v41::attn_proj
