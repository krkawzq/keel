#pragma once

#include "attn_proj_common.cuh"

namespace keel_deepseek_v41::attn_proj {

// SM90a 4-Warpgroup TMA 2D + Register-Sourced BF16 WGMMA W8A16 Kernel (T <= 32).
//
// Design:
// - 4 warpgroups (512 threads = 16 warps/SM) share one 64-row weight tile.
// - On cycle 1 (and before pdl_wait() when chained), thread 0 issues ALL CHUNKS
// TMA 2D bulk loads (64 x 128 B, 128B swizzled) simultaneously into Hopper's
// TMA engine so HBM3e weight streaming saturates without thread-side load loops.
// - In parallel, all 512 threads stage the BF16 activation slice into 128B-swizzled
// shared memory (ZERO FP8 activation quantization; exact BF16 precision).
// - Each warpgroup wg in 0..3 owns quantization block kb = wg inside every 128-byte
// chunk, issuing pairs of register-sourced wgmma.m64n{8,16,32}k16.f32.bf16.bf16
// instructions back-to-back with zero compiler-injected serialization stalls.
// - Supports UE8M0 and FP32 weight scales across block_n in {1, 32, 128} and
// block_k in {32, 128}, grouped wo_a, Split-K deterministic reduction, fused K5
// single-kernel RMSNorm (K5_MODE=1) or PDL parallel RMSNorm (K5_MODE=2).
template <
    int T_PAD,
    int CHUNKS,
    bool IS_E8M0,
    int SPLIT_K,
    bool IS_GROUPED,
    int K5_MODE,
    bool OUT_FP32,
    bool PDL_WAIT,
    bool PDL_TRIGGER,
    bool FUSE_Q_ROPE = false,
    bool USE_CLUSTER = false>
__global__ void __launch_bounds__(512) attn_proj_wgmma_4wg_kernel(
    const __grid_constant__ CUtensorMap wmap,
    const std::uint16_t* __restrict__ x_ptr,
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
    static_assert(T_PAD == 8 || T_PAD == 16 || T_PAD == 32);
    static_assert(CHUNKS >= 1 && CHUNKS <= 16);

    constexpr int kThreads = 512;
    constexpr int kBN = 64;
    constexpr int kBoxBytes = 64 * 128;         // 8 KiB per 128-byte K chunk
    constexpr int kXSubBytes = T_PAD * 128;     // 64 BF16 elements (128 B) per row
    constexpr int kAccElems = T_PAD / 2;        // 4, 8, or 16 FP32 regs/thread

    // Dynamic SMEM: w_boxes[CHUNKS][8192] then x_tiles[CHUNKS * 2][T_PAD * 128].
    // Reused in epilogue as float smem_out[4 * T_PAD * 64] (<= 32 KiB).
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    std::uint8_t* w_boxes = smem_raw;
    std::uint8_t* x_tiles = smem_raw + CHUNKS * kBoxBytes;

    __shared__ std::uint64_t full[CHUNKS];
    __shared__ std::uint32_t smem_flag;
    __shared__ float smem_inv_rms[kMaxSmallT];

    const int tid = threadIdx.x;
    const int wg = tid >> 7;         // 0..3 -> owns kb = wg in every chunk
    const int wg_tid = tid & 127;
    const int warp = wg_tid >> 5;
    const int lane = wg_tid & 31;
    const int g = lane >> 2;         // 0..7
    const int tl = lane & 3;         // 0..3

    const int n_tile = (SPLIT_K > 1 && USE_CLUSTER) ? (static_cast<int>(blockIdx.x) / SPLIT_K) : static_cast<int>(blockIdx.x);
    const int split_id = (SPLIT_K > 1) ? (USE_CLUSTER ? (static_cast<int>(blockIdx.x) % SPLIT_K) : static_cast<int>(blockIdx.y)) : 0;
    const int row_base = n_tile * kBN;
    const int k_first = split_id * CHUNKS * 128;

    const int group_id = IS_GROUPED ? (row_base / group_n_size) : 0;
    const int x_group_offset = IS_GROUPED ? (group_id * K) : 0;

    // Issue all TMA 2D weight loads on cycle 1 (before pdl_wait() so wo_b weight
    // HBM streaming overlaps wo_a's epilogue!).
    if (tid == 0) {
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                         :: "r"(smem_u32(&full[c])) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(smem_u32(&full[c])), "r"(kBoxBytes) : "memory");
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                "[%0], [%1, {%2, %3}], [%4];"
                :: "r"(smem_u32(w_boxes + c * kBoxBytes)), "l"(&wmap),
                   "r"(k_first + c * 128), "r"(row_base), "r"(smem_u32(&full[c]))
                : "memory");
        }
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    // Stage BF16 activation slice into 128B-swizzled 64-BF16 sub-tiles while TMA streams weights.
    constexpr int kSubTiles = CHUNKS * 2;
    constexpr int kTotalU4 = kSubTiles * T_PAD * 8;
    for (int idx = tid; idx < kTotalU4; idx += kThreads) {
        const int st = idx / (T_PAD * 8);
        const int rem = idx - st * (T_PAD * 8);
        const int tok = rem >> 3;
        const int chunk16 = rem & 7;
        const std::uint16_t* x_src =
            x_ptr + static_cast<std::int64_t>(tok) * x_row_stride +
            x_group_offset + k_first + st * 64 + chunk16 * 8;
        const uint4 v = (tok < T)
            ? (PDL_WAIT ? ld_global_u4_coherent(x_src) : *reinterpret_cast<const uint4*>(x_src))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(x_tiles + st * kXSubBytes + swizzle_128b(tok, chunk16 * 16)) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    float acc[kAccElems];
#pragma unroll
    for (int e = 0; e < kAccElems; ++e) {
        acc[e] = 0.0f;
    }

    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
    const int kb_byte = wg * 32;

    auto load_chunk_a = [&](const std::uint8_t* box, std::uint32_t (&a0)[4], std::uint32_t (&a1)[4]) {
        a0[0] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const std::uint16_t*>(box + swizzle_128b(r0, kb_byte + 2 * tl)));
        a0[1] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const std::uint16_t*>(box + swizzle_128b(r1, kb_byte + 2 * tl)));
        a0[2] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const std::uint16_t*>(box + swizzle_128b(r0, kb_byte + 8 + 2 * tl)));
        a0[3] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const std::uint16_t*>(box + swizzle_128b(r1, kb_byte + 8 + 2 * tl)));
        a1[0] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const std::uint16_t*>(box + swizzle_128b(r0, kb_byte + 16 + 2 * tl)));
        a1[1] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const std::uint16_t*>(box + swizzle_128b(r1, kb_byte + 16 + 2 * tl)));
        a1[2] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const std::uint16_t*>(box + swizzle_128b(r0, kb_byte + 24 + 2 * tl)));
        a1[3] = cvt_e4m3x2_to_bf16x2(*reinterpret_cast<const std::uint16_t*>(box + swizzle_128b(r1, kb_byte + 24 + 2 * tl)));
    };

    auto promote_partial = [&](const float (&p)[kAccElems], float s0, float s1) {
#pragma unroll
        for (int e = 0; e < kAccElems; e += 4) {
            acc[e + 0] = fmaf(p[e + 0], s0, acc[e + 0]);
            acc[e + 1] = fmaf(p[e + 1], s0, acc[e + 1]);
            acc[e + 2] = fmaf(p[e + 2], s1, acc[e + 2]);
            acc[e + 3] = fmaf(p[e + 3], s1, acc[e + 3]);
        }
    };

    // Process chunks in pairs so two independent WGMMA chains issue back-to-back.
#pragma unroll
    for (int c = 0; c + 1 < CHUNKS; c += 2) {
        asm volatile(
            "{ .reg .pred p; W0%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W0%=; }"
            :: "r"(smem_u32(&full[c])) : "memory");
        asm volatile(
            "{ .reg .pred p; W1%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W1%=; }"
            :: "r"(smem_u32(&full[c + 1])) : "memory");

        std::uint32_t a0[4], a1[4], b0_a[4], b1_a[4];
        load_chunk_a(w_boxes + c * kBoxBytes, a0, a1);
        load_chunk_a(w_boxes + (c + 1) * kBoxBytes, b0_a, b1_a);

        const int grp0 = c * 4 + wg;
        const int grp1 = (c + 1) * 4 + wg;
        const std::uint8_t* x0 = x_tiles + (grp0 >> 1) * kXSubBytes + (grp0 & 1) * 64;
        const std::uint8_t* x1 = x_tiles + (grp1 >> 1) * kXSubBytes + (grp1 & 1) * 64;
        const std::uint64_t bd00 = make_wgmma_desc_128b(x0);
        const std::uint64_t bd01 = make_wgmma_desc_128b(x0 + 32);
        const std::uint64_t bd10 = make_wgmma_desc_128b(x1);
        const std::uint64_t bd11 = make_wgmma_desc_128b(x1 + 32);

        float p0[kAccElems], p1[kAccElems];
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        if constexpr (T_PAD == 8) {
            wgmma_rs_bf16_8<0>(a0, bd00, p0);
            wgmma_rs_bf16_8<1>(a1, bd01, p0);
            wgmma_rs_bf16_8<0>(b0_a, bd10, p1);
            wgmma_rs_bf16_8<1>(b1_a, bd11, p1);
        } else if constexpr (T_PAD == 16) {
            wgmma_rs_bf16_16<0>(a0, bd00, p0);
            wgmma_rs_bf16_16<1>(a1, bd01, p0);
            wgmma_rs_bf16_16<0>(b0_a, bd10, p1);
            wgmma_rs_bf16_16<1>(b1_a, bd11, p1);
        } else {
            wgmma_rs_bf16_32<0>(a0, bd00, p0);
            wgmma_rs_bf16_32<1>(a1, bd01, p0);
            wgmma_rs_bf16_32<0>(b0_a, bd10, p1);
            wgmma_rs_bf16_32<1>(b1_a, bd11, p1);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

        // Overlap weight scale loads with in-flight WGMMA execution.
        const int k_col0 = k_first + grp0 * 32;
        const int k_col1 = k_first + grp1 * 32;
        const float s0_0 = load_weight_scale<IS_E8M0>(scale_desc, row_base + r0, k_col0);
        const float s0_1 = (scale_desc.bn_shift >= 5) ? s0_0 : load_weight_scale<IS_E8M0>(scale_desc, row_base + r1, k_col0);
        const float s1_0 = load_weight_scale<IS_E8M0>(scale_desc, row_base + r0, k_col1);
        const float s1_1 = (scale_desc.bn_shift >= 5) ? s1_0 : load_weight_scale<IS_E8M0>(scale_desc, row_base + r1, k_col1);

        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        promote_partial(p0, s0_0, s0_1);
        promote_partial(p1, s1_0, s1_1);
    }

    // Handle final chunk when CHUNKS is odd (e.g. CHUNKS = 5 for wq_b TP8 SplitK=2).
    if constexpr ((CHUNKS & 1) != 0) {
        constexpr int c = CHUNKS - 1;
        asm volatile(
            "{ .reg .pred p; Wt%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra Wt%=; }"
            :: "r"(smem_u32(&full[c])) : "memory");
        std::uint32_t a0[4], a1[4];
        load_chunk_a(w_boxes + c * kBoxBytes, a0, a1);
        const int grp = c * 4 + wg;
        const std::uint8_t* x0 = x_tiles + (grp >> 1) * kXSubBytes + (grp & 1) * 64;
        const std::uint64_t bd0 = make_wgmma_desc_128b(x0);
        const std::uint64_t bd1 = make_wgmma_desc_128b(x0 + 32);

        float p0[kAccElems];
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        if constexpr (T_PAD == 8) {
            wgmma_rs_bf16_8<0>(a0, bd0, p0);
            wgmma_rs_bf16_8<1>(a1, bd1, p0);
        } else if constexpr (T_PAD == 16) {
            wgmma_rs_bf16_16<0>(a0, bd0, p0);
            wgmma_rs_bf16_16<1>(a1, bd1, p0);
        } else {
            wgmma_rs_bf16_32<0>(a0, bd0, p0);
            wgmma_rs_bf16_32<1>(a1, bd1, p0);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        const int k_col = k_first + grp * 32;
        const float s0 = load_weight_scale<IS_E8M0>(scale_desc, row_base + r0, k_col);
        const float s1 = (scale_desc.bn_shift >= 5) ? s0 : load_weight_scale<IS_E8M0>(scale_desc, row_base + r1, k_col);
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        promote_partial(p0, s0, s1);
    }

    // Reduce the 4 warpgroups' FP32 accumulators in shared memory.
    __syncthreads();
    float* smem_out = reinterpret_cast<float*>(smem_raw);
    const int wg_stride = T_PAD * kBN;
#pragma unroll
    for (int e = 0; e < kAccElems; e += 4) {
        const int col_base = (e / 4) * 8 + tl * 2;
        smem_out[wg * wg_stride + col_base * kBN + r0] = acc[e + 0];
        smem_out[wg * wg_stride + (col_base + 1) * kBN + r0] = acc[e + 1];
        smem_out[wg * wg_stride + col_base * kBN + r1] = acc[e + 2];
        smem_out[wg * wg_stride + (col_base + 1) * kBN + r1] = acc[e + 3];
    }
    __syncthreads();

    const int elems = T * kBN;
    for (int i = tid; i < elems; i += kThreads) {
        smem_out[i] = (smem_out[i] + smem_out[wg_stride + i]) +
                      (smem_out[2 * wg_stride + i] + smem_out[3 * wg_stride + i]);
    }
    __syncthreads();

    if constexpr (SPLIT_K > 1 && USE_CLUSTER) {
        // Cluster DSMEM split-K reduction (ideal for SPLIT_K=2 WQB TP8 with zero PDL tail).
        asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if (split_id > 0) {
            const int elems_v4 = elems >> 2;
            const auto* src_v4 = reinterpret_cast<const float4*>(smem_out);
            for (int i = tid; i < elems_v4; i += kThreads) {
                const float4 v = src_v4[i];
                const std::uint32_t dst_loc = smem_u32(smem_out + split_id * elems + (i << 2));
                asm volatile(
                    "{ .reg .b32 rem; mapa.shared::cluster.u32 rem, %0, 0; "
                    "st.shared::cluster.v4.f32 [rem], {%1, %2, %3, %4}; }"
                    :: "r"(dst_loc), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                    : "memory");
            }
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (split_id != 0) {
            return;
        }
        for (int i = tid; i < elems; i += kThreads) {
            float sum = smem_out[i];
#pragma unroll
            for (int s = 1; s < SPLIT_K; ++s) {
                sum += smem_out[s * elems + i];
            }
            smem_out[i] = sum;
        }
        __syncthreads();
    } else if constexpr (SPLIT_K > 1) {
        // Vectorized 16B float4 global split-K reduction (zero cluster scheduling overhead,
        // allows individual CTAs to exit immediately for seamless PDL consumer overlap!).
        const int elems_v4 = elems >> 2;
        const int tile_slot_stride = SPLIT_K * elems;
        float* my_dst = scratch.splitk_buf + n_tile * tile_slot_stride + split_id * elems;
        const auto* src_v4 = reinterpret_cast<const float4*>(smem_out);
        auto* dst_v4 = reinterpret_cast<float4*>(my_dst);
        for (int i = tid; i < elems_v4; i += kThreads) {
            dst_v4[i] = src_v4[i];
        }
        if (!arrive_last_cta(&scratch.splitk_counters[n_tile], SPLIT_K, &smem_flag)) {
            return;
        }
        const float* tile_base = scratch.splitk_buf + n_tile * tile_slot_stride;
        auto* out_v4 = reinterpret_cast<float4*>(smem_out);
        for (int i = tid; i < elems_v4; i += kThreads) {
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int s = 0; s < SPLIT_K; ++s) {
                const uint4 raw = ld_global_u4_coherent(&tile_base[s * elems + (i << 2)]);
                sum.x += __uint_as_float(raw.x);
                sum.y += __uint_as_float(raw.y);
                sum.z += __uint_as_float(raw.z);
                sum.w += __uint_as_float(raw.w);
            }
            out_v4[i] = sum;
        }
        __syncthreads();
    }

    if constexpr (PDL_TRIGGER || K5_MODE == 2) {
        pdl_trigger();
    }

    if constexpr (K5_MODE == 1) {
        const bool is_q = (row_base < q_dim);
        std::uint16_t* seg_out = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
        const int seg_dim = is_q ? q_dim : (N - q_dim);
        const int seg_n_base = is_q ? row_base : (row_base - q_dim);
        const int global_warp = tid >> 5;   // 0..15 (16 warps = up to 16 tokens in parallel!)
        const int global_lane = tid & 31;

        for (int t = global_warp; t < T; t += 16) {
            const std::uint16_t b0 = f32_to_bf16_bits(smem_out[t * kBN + 2 * global_lane]);
            const std::uint16_t b1 = f32_to_bf16_bits(smem_out[t * kBN + 2 * global_lane + 1]);
            *reinterpret_cast<std::uint32_t*>(
                seg_out + static_cast<std::int64_t>(t) * seg_dim + seg_n_base + 2 * global_lane) =
                static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 16);
            const float f0 = bf16_bits_to_f32(b0);
            const float f1 = bf16_bits_to_f32(b1);
            float sq = f0 * f0 + f1 * f1;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
            }
            if (global_lane == 0) {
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
    } else if constexpr (K5_MODE == 2) {
        const bool is_q = (row_base < q_dim);
        std::uint16_t* seg_out = static_cast<std::uint16_t*>(is_q ? out0_ptr : out1_ptr);
        const int seg_dim = is_q ? q_dim : (N - q_dim);
        const int seg_n_base = is_q ? row_base : (row_base - q_dim);
        const int pairs = elems >> 1;
        for (int i = tid; i < pairs; i += kThreads) {
            const int t = i >> 5;
            const int p = i & 31;
            *reinterpret_cast<std::uint32_t*>(
                seg_out + static_cast<std::int64_t>(t) * seg_dim + seg_n_base + (p << 1)) =
                f32x2_to_bf16x2_bits(smem_out[i << 1], smem_out[(i << 1) + 1]);
        }
    } else if constexpr (K5_MODE == 3) {
        // Fused 1x32 MXFP8 epilogue for WO_A -> WO_B (out0=z_fp8, out1=z_scales_u16, q_dim=T_aligned).
        // 16 warps handle up to 16 tokens in parallel in a single pass!
        auto* z_fp8 = static_cast<std::uint8_t*>(out0_ptr);
        auto* z_scales_u16 = static_cast<std::uint16_t*>(out1_ptr);
        const int chunk_idx = n_tile >> 1;
        const int half_idx = n_tile & 1;
        const int global_warp = tid >> 5;
        const int global_lane = tid & 31;
        for (int tok = global_warp; tok < T; tok += 16) {
            std::uint8_t e8_pair[2];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const float v = bf16_bits_to_f32(f32_to_bf16_bits(smem_out[tok * kBN + blk * 32 + global_lane]));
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
                z_fp8[static_cast<std::int64_t>(tok) * N + row_base + blk * 32 + global_lane] =
                    static_cast<std::uint8_t>(fp8x2 & 0xffu);
            }
            if (global_lane == 0) {
                const std::uint16_t packed_u16 =
                    static_cast<std::uint16_t>(e8_pair[0]) |
                    (static_cast<std::uint16_t>(e8_pair[1]) << 8);
                z_scales_u16[(static_cast<std::int64_t>(chunk_idx) * q_dim + tok) * 2 + half_idx] =
                    packed_u16;
            }
        }
    } else if constexpr (OUT_FP32) {
        float* out_f32 = static_cast<float*>(out0_ptr);
        for (int i = tid; i < elems; i += kThreads) {
            const int t = i >> 6;
            const int c = i & 63;
            out_f32[t * N + row_base + c] = smem_out[i];
        }
    } else if constexpr (FUSE_Q_ROPE) {
        std::uint16_t* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
        const bool is_rope_tile = ((row_base & (head_dim - 1)) >= nope_dim);
        if (is_rope_tile) {
            const int rope_half = (head_dim - nope_dim) >> 1;  // 32
            const int total_pairs = T * 32;
            for (int i = tid; i < total_pairs; i += kThreads) {
                const int t = i >> 5;
                const int p = i & 31;
                const float ev = bf16_bits_to_f32(f32_to_bf16_bits(smem_out[t * kBN + 2 * p]));
                const float od = bf16_bits_to_f32(f32_to_bf16_bits(smem_out[t * kBN + 2 * p + 1]));
                const std::int64_t pos = pos_is_i64
                    ? __ldg(static_cast<const std::int64_t*>(positions_ptr) + t)
                    : static_cast<std::int64_t>(__ldg(static_cast<const std::int32_t*>(positions_ptr) + t));
                if (pos >= 0 && pos < cos_sin.rows) {
                    const float* cs = cos_sin.ptr + pos * (rope_half * 2);
                    const float c_val = __ldg(cs + p);
                    const float s_val = __ldg(cs + rope_half + p);
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(t) * N + row_base + 2 * p) =
                        f32x2_to_bf16x2_bits(ev * c_val - od * s_val, od * c_val + ev * s_val);
                } else {
                    *reinterpret_cast<std::uint32_t*>(
                        out_bf16 + static_cast<std::int64_t>(t) * N + row_base + 2 * p) = 0u;
                }
            }
        } else {
            const int pairs = elems >> 1;
            for (int i = tid; i < pairs; i += kThreads) {
                const int t = i >> 5;
                const int p = i & 31;
                *reinterpret_cast<std::uint32_t*>(
                    out_bf16 + static_cast<std::int64_t>(t) * N + row_base + (p << 1)) =
                    f32x2_to_bf16x2_bits(smem_out[i << 1], smem_out[(i << 1) + 1]);
            }
        }
    } else {
        std::uint16_t* out_bf16 = static_cast<std::uint16_t*>(out0_ptr);
        const int pairs = elems >> 1;
        for (int i = tid; i < pairs; i += kThreads) {
            const int t = i >> 5;
            const int p = i & 31;
            *reinterpret_cast<std::uint32_t*>(
                out_bf16 + static_cast<std::int64_t>(t) * N + row_base + (p << 1)) =
                f32x2_to_bf16x2_bits(smem_out[i << 1], smem_out[(i << 1) + 1]);
        }
    }
}

}  // namespace keel_deepseek_v41::attn_proj
