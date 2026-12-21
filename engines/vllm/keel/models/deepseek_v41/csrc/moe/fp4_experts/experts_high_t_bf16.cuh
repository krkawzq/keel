#pragma once

// High-T B1->BF16 WGMMA Routed Expert Kernels:
// Consumes the EXACT same packed B1 MXFP4 weights (`b1_w13`, `b1_w2`) with ZERO extra VRAM.
//
// Why this crushes fp4_moe (B1 FP8 + per-k32 promote_b1) at high T (T >= 320..640):
// 1. In-register B1->BF16 weight decode (E2M1 * E8M0 -> BF16) + BF16 RS-WGMMA (`scale_d=1`):
// eliminates 100% of per-k32 FP32 CUDA-core `promote_b1` ops and removes `part` registers,
// unlocking BM = 32 / 64 / 128 tokens per virtual expert with zero spilling!
// 2. Exact K-permutation invariance: B1's `fp8_slot_k` maps to `bf16_slot_k` by simply unzipping
// even/odd uint32 (bf16x2) pairs inside each 16-BF16 (32-byte) activation chunk as activations
// are loaded into SMEM — zero warp shuffles, 100% 128B coalesced LDG + conflict-free STS.128!
// 3. Zero `x_bf16 -> x_fp8` and zero `h_bf16 -> h_fp8` quantization!
// 4. Multi-warpgroup activation reuse:
// - `experts_fp4_high_t_bf16_w13_kernel`: WGS=3 (192 weight rows) share one unzipped `x_bf16` SMEM ring (3x fewer
// x loads than fp4_moe's single-tile workers, 4x more producer threads loading x), with fused
// in-register Clamp + SwiGLU + RoutingWeight -> coalesced STG.128 `h_bf16`.
// - `experts_fp4_high_t_bf16_w2_kernel`: keeps the ENTIRE `h_bf16` chunk resident in SMEM across 16 row tiles
// (1024 output channels per work item, 5x fewer h loads) while streaming `w2` via TMA!
// 5. Adaptive per-expert L2 cache policy (`evict_first` when expert has 1 chunk, normal L2 when
// hot expert has >1 chunks) + streaming stores (`st.global.cs`) for output slots.

#include "moe/fp4_experts/common.cuh"
#include "moe/fp4_experts/contract.h"
#include "moe/fp4_experts/w4a8.cuh"
#include "moe/fp4_experts/w4a8_layout.h"
#include "moe/fp4_experts/w4a8_wgmma.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a::moe::fp4_high_t_bf16 {

using fp4_common::smem_u32;
namespace w4 = deepseek_v41::kernels::sm90a::moe::w4a8;
namespace wgm = deepseek_v41::kernels::sm90a::wgmma;

inline constexpr int kRowTiles = kHidden / 64;  // 80
inline constexpr int kMaxExperts = 384;
inline constexpr int kW1Window = 16;
inline constexpr int kWinCount = kHiddenGroups / kW1Window;  // 10
inline constexpr int kB13BlockBytes = kW1Window * 1024 + (kW1Window / 4) * 256;  // 17408

__host__ __device__ constexpr int w2_block_bytes(int g2) {
    return g2 * 1024 + ((g2 + 3) / 4) * 256;
}

__device__ __forceinline__ void named_bar(int id, int n) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// Fast branchless exact B1 packed word (8 E2M1 nibbles in fp8_slot_k order) * E8M0 scale -> 4 bf16x2 regs.
// r[0] = (slot 0, slot 1) -> bf16 k16 #0 a0/a1
// r[1] = (slot 2, slot 3) -> bf16 k16 #0 a2/a3
// r[2] = (slot 4, slot 5) -> bf16 k16 #1 a0/a1
// r[3] = (slot 6, slot 7) -> bf16 k16 #1 a2/a3
// Exact for ALL 16 E2M1 codes (including +/-0.5 subnormal) and E8M0 scales ew <= 128 (matches w4a8::b3_weight_scale2).
__device__ __forceinline__ w4::Bf16x2x4 decode_b1_to_bf16(std::uint32_t w, std::uint32_t ew) {
    constexpr std::uint32_t kLutSelBA = (0xCC & 0xAA) | (0xF0 & 0x55);  // 0xD8
    const std::uint32_t hi = w4::lop3<kLutSelBA>(w4::shl<2>(w), w4::shr<2>(w), 0x10101010u);

    constexpr std::uint32_t kMask = 0x81C081C0u;
    const std::uint32_t r0 = (w4::prmt(w, 0u, 0x9180u) << 4) & kMask;
    const std::uint32_t r1 = (w4::prmt(w, 0u, 0xB3A2u) << 4) & kMask;
    const std::uint32_t r2 = (w4::prmt(hi, 0u, 0x9180u) << 4) & kMask;
    const std::uint32_t r3 = (w4::prmt(hi, 0u, 0xB3A2u) << 4) & kMask;
    const std::uint32_t sc = w4::b3_weight_scale2(ew);

    w4::Bf16x2x4 out;
    out.r[0] = w4::mul_bf16x2(r0, sc);
    out.r[1] = w4::mul_bf16x2(r1, sc);
    out.r[2] = w4::mul_bf16x2(r2, sc);
    out.r[3] = w4::mul_bf16x2(r3, sc);
    return out;
}

// Unzip 16 BF16 elements (32 bytes = v0, v1) into even/odd bf16x2 pairs and store into a
// K-major wgmma core-matrix tile (Swizzle::none, lbo=128, sbo=256, 32 bytes/col):
// col in [0, BM), half=0 -> even pairs {p0, p2, p4, p6}, half=1 -> odd pairs {p1, p3, p5, p7}.
__device__ __forceinline__ void store_unzipped_k16(
    std::uint8_t* k16_tile,
    int col,
    uint4 v0,
    uint4 v1) {
    const int base = (col >> 3) * 256 + (col & 7) * 16;
    *reinterpret_cast<uint4*>(k16_tile + base) = make_uint4(v0.x, v0.z, v1.x, v1.z);
    *reinterpret_cast<uint4*>(k16_tile + base + 128) = make_uint4(v0.y, v0.w, v1.y, v1.w);
}

__device__ __forceinline__ wgm::SharedDescriptor bdesc_k16(const std::uint8_t* k16_tile) {
    return wgm::make_shared_descriptor(k16_tile, 128, 256, wgm::Swizzle::none);
}

__device__ __forceinline__ uint4 ldg_nc_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

struct HighTBf16Params {
    const __nv_bfloat16* x_bf16 = nullptr;   // pre-unzipped [T, 5120] BF16 (even 16B, odd 16B per 16 elems)
    const std::uint8_t* w13 = nullptr;
    const std::uint8_t* w2 = nullptr;
    __nv_bfloat16* h_bf16 = nullptr;         // pre-unzipped [T*K, D] sorted-slot order
    void* slots = nullptr;                   // [T*K, 5120] float32 or bfloat16
    const std::int32_t* expert_count = nullptr;
    const std::int32_t* expert_offset = nullptr;
    const std::int32_t* sorted_slot = nullptr;
    const std::int32_t* active_experts = nullptr;
    const std::int32_t* num_active = nullptr;
    const float* topk_weight = nullptr;
    int* work_next = nullptr;                // [1] zero-once, self-reset
    int* cta_done = nullptr;                 // [1] zero-once, self-reset
    int rows = 0;
    int top_k = 6;
    int experts = 384;
};

// Shared routing-prefix helper (1 warp builds prefix sum of chunk counts in active-list order).
template <int BM>
__device__ __forceinline__ void build_routing_prefix(
    const HighTBf16Params& p,
    int* s_act,
    int* s_cnt,
    int* s_offs,
    int* s_pre,
    int& out_V,
    int& out_na,
    int tid) {
    if (tid < 32) {
        const int na = *p.num_active;
        for (int i = tid; i < p.experts; i += 32) {
            s_act[i] = p.active_experts[i];
            s_cnt[i] = p.expert_count[i];
            s_offs[i] = p.expert_offset[i];
        }
        __syncwarp();
        int base = 0;
        for (int i0 = 0; i0 < na; i0 += 32) {
            const int i = i0 + tid;
            int nv = 0;
            if (i < na) {
                const int e = s_act[i];
                const int n = s_cnt[e];
                nv = (n + BM - 1) / BM;
            }
            int incl = nv;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int o = __shfl_up_sync(0xffffffffu, incl, d);
                if (tid >= d) incl += o;
            }
            if (i < na) s_pre[i] = base + incl;
            base += __shfl_sync(0xffffffffu, incl, 31);
        }
        if (tid == 0) {
            out_V = base;
            out_na = na;
        }
    }
}

template <int BM>
__device__ __forceinline__ void vfind_chunk(
    const int* s_act,
    const int* s_cnt,
    const int* s_offs,
    const int* s_pre,
    int na,
    int v,
    int& out_e,
    int& out_off,
    int& out_n,
    int& out_nv) {
    int lo = 0, hi = na - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (s_pre[mid] > v) hi = mid;
        else lo = mid + 1;
    }
    const int prev = (lo > 0) ? s_pre[lo - 1] : 0;
    const int c = v - prev;
    const int e = s_act[lo];
    const int cnt = s_cnt[e];
    out_e = e;
    out_off = s_offs[e] + c * BM;
    out_n = min(BM, cnt - c * BM);
    out_nv = s_pre[lo] - prev;
}

// ============================================================================
// Kernel 1: High-T W13 + Fused Clamp/SwiGLU/RoutingWeight -> h_bf16 [T*K, D]
// ============================================================================
// Each work item = (virtual expert v, tile_group tg in [0, TILES/WGS)).
// WGS=3 consumer warpgroups share one unzipped x_bf16 SMEM ring (`STAGES` deep, K_STEP=128 = 4 k32 groups).
template <int D_, int BM_, int WGS_, int STAGES_ = 4>
struct W13Cfg {
    static constexpr int D = D_;
    static constexpr int BM = BM_;
    static constexpr int WGS = WGS_;
    static constexpr int STAGES = STAGES_;
    static constexpr int NA = BM / 2;
    static constexpr int TILES = 2 * D / 64;  // 18 (TP4), 9 (TP8)
    static constexpr int TGROUPS = (TILES + WGS - 1) / WGS;
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kKStep = 128;   // 4 k32 groups = 8 k16 tiles per stage
    static constexpr int kTotalStages = kHidden / kKStep;  // 40
    static constexpr int kXStageBytes = BM * kKStep * 2;   // 8K (BM=32), 16K (BM=64), 20K (BM=80), 24K (BM=96), 32K (BM=128)
    static constexpr int kWStageBytes = 4096;              // 4 k32 groups for 1 tile (64 rows)
    static constexpr int kMetaWinBytes = 1024;             // 16 k32 groups meta for 1 tile
    static constexpr int kProdRegs = 56;
    static constexpr int kConsRegs = (WGS == 3) ? 152 : 224;
    static_assert(kProdRegs + WGS * kConsRegs <= 512);
    static_assert(BM % 8 == 0 && BM >= 16 && BM <= 160);
    static_assert(STAGES <= 5, "m_ring[2] requires STAGES <= 5 so win-2 meta is drained before reuse");
};

template <class C>
struct W13Smem {
    alignas(1024) std::uint8_t x_ring[C::STAGES][C::kXStageBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::WGS][C::kWStageBytes];
    alignas(256) std::uint8_t m_ring[2][C::WGS][C::kMetaWinBytes];
    alignas(128) __nv_bfloat16 epi[C::WGS][C::BM * 32];
    int toks[C::BM];
    float colw[C::BM];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];  // [0]=V, [1]=na, [2]=item_id, [3]=e, [4]=off, [5]=n, [6]=nv, [7]=done_old
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
};

template <class C>
__global__ void __launch_bounds__(C::kThreads, 1) experts_fp4_high_t_bf16_w13_kernel(const __grid_constant__ HighTBf16Params p) {
    constexpr int BM = C::BM, NA = C::NA, WGS = C::WGS, STAGES = C::STAGES;
    constexpr int TILES = C::TILES, TGROUPS = C::TGROUPS;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W13Smem<C>& sm = *reinterpret_cast<W13Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            // Producer: tid==0 arrives once with TMA expect_tx, plus all 128 threads arrive after x_ring STS.128 -> count=129
            fp4_common::mbar_init(&sm.full[s], 129);
            // Consumers: WGS * 128 threads arrive after WGMMA retires -> count = WGS * 128
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    fp4_common::pdl_wait();

    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix<BM>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * TGROUPS;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const int warp = tid >> 5;
        const int lane = tid & 31;
        // Conflict-free 8-row x 4-chunk cp.async.cg layout for K_STEP=128 (256B = 16 chunks of 16B):
        // r_in_w = lane & 7 (0..7 -> 8 distinct SMEM banks -> ZERO SMEM bank conflicts!)
        // q = warp * 4 + (lane >> 3) (0..15 -> 4 warps cover all 256B = 2 full 128B cache lines!)
        const int r_in_w = lane & 7;
        const int q = warp * 4 + (lane >> 3);
        const int k16_loc = q >> 1;
        const int half = q & 1;
        const int x_dst_lane_off = k16_loc * (BM * 32) + half * 128 + r_in_w * 16;
        const std::uint64_t evict = fp4_common::policy_evict_first();
        const std::uint8_t* x_u8 = reinterpret_cast<const std::uint8_t*>(p.x_bf16) + q * 16;

        int global_stage = 0;
        for (;;) {
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / TGROUPS;
                    int e, off, n, nv;
                    vfind_chunk<BM>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            __syncthreads();  // broadcast item & synchronize with consumers before reusing toks/colw!
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int tg = item % TGROUPS;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const bool use_evict = (nv == 1);

            for (int idx = tid; idx < BM; idx += 128) {
                if (idx < n) {
                    const int slot = p.sorted_slot[off + idx];
                    sm.toks[idx] = slot / p.top_k;
                    sm.colw[idx] = p.topk_weight[slot];
                } else {
                    sm.toks[idx] = 0;
                    sm.colw[idx] = 0.0f;
                }
            }
            __syncthreads();

            const std::size_t exp_w13_base =
                static_cast<std::size_t>(e) * TILES * kWinCount * kB13BlockBytes;
            const int tile0 = tg * WGS;
            const int active_wgs = min(WGS, TILES - tile0);

            for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                if (global_stage >= STAGES) {
                    fp4_common::mbar_wait(&sm.empty[s], phase ^ 1);
                }

                const int win = st >> 2;   // 0..9
                const int sub = st & 3;    // 0..3 (each 4096B = 4 k32 groups)
                const int k_byte_off = st * 256;

                // Issue TMA weight copies for active consumer warpgroups (tid == 0 -> 1 arrival + tx bytes)
                if (tid == 0) {
                    const std::uint32_t w_tx = static_cast<std::uint32_t>(active_wgs * C::kWStageBytes);
                    const std::uint32_t m_tx = (sub == 0) ? static_cast<std::uint32_t>(active_wgs * C::kMetaWinBytes) : 0u;
                    fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                    const int m_slot = win & 1;
#pragma unroll
                    for (int cw = 0; cw < WGS; ++cw) {
                        if (cw >= active_wgs) break;
                        const std::size_t blk_off =
                            exp_w13_base + (static_cast<std::size_t>(tile0 + cw) * kWinCount + win) * kB13BlockBytes;
                        const std::uint8_t* w_src = p.w13 + blk_off + sub * C::kWStageBytes;
                        if (use_evict) {
                            fp4_common::bulk_g2s(sm.w_ring[s][cw], w_src, C::kWStageBytes, &sm.full[s], evict);
                        } else {
                            fp4_common::bulk_g2s_plain(sm.w_ring[s][cw], w_src, C::kWStageBytes, &sm.full[s]);
                        }
                        if (sub == 0) {
                            const std::uint8_t* m_src = p.w13 + blk_off + kW1Window * 1024;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.m_ring[m_slot][cw], m_src, C::kMetaWinBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][cw], m_src, C::kMetaWinBytes, &sm.full[s]);
                            }
                        }
                    }
                }

                // 100% Asynchronous, bank-conflict-free cp.async.cg of pre-unzipped x_bf16!
                // Reads sm.toks[col] directly from SMEM -> keeps Producer WG well within kProdRegs=56!
                std::uint8_t* x_dst_base = sm.x_ring[s] + x_dst_lane_off;
                const std::uint8_t* x_src_k = x_u8 + k_byte_off;
                constexpr int kRowGroups = BM / 8;
#pragma unroll
                for (int ri = 0; ri < kRowGroups; ++ri) {
                    const int col = ri * 8 + r_in_w;
                    const bool valid = (col < n);
                    const int tok = sm.toks[col];
                    const std::uint32_t dst = smem_u32(x_dst_base + ri * 256);
                    const std::uint8_t* src = x_src_k + static_cast<std::size_t>(tok) * (kHidden * 2);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
                }
                // 128 thread arrivals (deferred until every thread's cp.async.cg completes!) -> total 129 with tid==0!
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                             :: "r"(smem_u32(&sm.full[s])) : "memory");
            }
        }
        // Final CTA-wide sync before self-reset
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        __syncthreads();
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    // Consumer Warpgroups (wg = 1..WGS)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    const int bar = 1 + cw;

    int global_stage = 0;
    for (;;) {
        __syncthreads();  // matches producer item-fetch sync
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int tg = item % TGROUPS;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];
        const int tile = tg * WGS + cw;
        const bool active_tile = (TILES % WGS == 0) ? true : (tile < TILES);

        __syncthreads();  // matches producer toks/colw fill sync

        float acc[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

        std::uint32_t a0[4], a1[4], a2[4], a3[4];

        // Prologue: wait for stage 0 and pre-decode Group 0 into a0/a1 so the main loop
        // overlaps every subsequent stage's mbar_wait + LDS + Group-0 decode behind Group-3 WGMMA!
        int cur_s = global_stage % STAGES;
        int cur_phase = (global_stage / STAGES) & 1;
        fp4_common::mbar_wait(&sm.full[cur_s], cur_phase);
        fp4_common::fence_proxy_async();
        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
        uint2 mv = make_uint2(0u, 0u);
        if (active_tile) {
            wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][cw] + t * 16);
            wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][cw] + 2048 + t * 16);
            mv = *reinterpret_cast<const uint2*>(
                sm.m_ring[0][cw] + w4::meta_index(0, 0, kW1Window, t, 0));
            const w4::Bf16x2x4 d_lo = decode_b1_to_bf16(wv0.x, mv.x & 0xffu);
            const w4::Bf16x2x4 d_hi = decode_b1_to_bf16(wv0.y, (mv.x >> 8) & 0xffu);
            a0[0] = d_lo.r[0]; a0[1] = d_hi.r[0]; a0[2] = d_lo.r[1]; a0[3] = d_hi.r[1];
            a1[0] = d_lo.r[2]; a1[1] = d_hi.r[2]; a1[2] = d_lo.r[3]; a1[3] = d_hi.r[3];
        }

        for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
            const int s = cur_s;
            const std::uint8_t* x_base = sm.x_ring[s];

            if (active_tile) {
                // Group 0 (already decoded in a0/a1!)
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::bf16(a0, bdesc_k16(x_base + 0 * BM * 32), acc, 1);
                w4::MmaRs<BM>::bf16(a1, bdesc_k16(x_base + 1 * BM * 32), acc, 1);
                fp4_common::wgmma_commit();

                // Group 1 (k32 #1 -> k16 #2, #3)
                {
                    const w4::Bf16x2x4 d_lo = decode_b1_to_bf16(wv0.z, (mv.x >> 16) & 0xffu);
                    const w4::Bf16x2x4 d_hi = decode_b1_to_bf16(wv0.w, (mv.x >> 24) & 0xffu);
                    a2[0] = d_lo.r[0]; a2[1] = d_hi.r[0]; a2[2] = d_lo.r[1]; a2[3] = d_hi.r[1];
                    a3[0] = d_lo.r[2]; a3[1] = d_hi.r[2]; a3[2] = d_lo.r[3]; a3[3] = d_hi.r[3];
                    fp4_common::wgmma_fence();
                    w4::MmaRs<BM>::bf16(a2, bdesc_k16(x_base + 2 * BM * 32), acc, 1);
                    w4::MmaRs<BM>::bf16(a3, bdesc_k16(x_base + 3 * BM * 32), acc, 1);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        fp4_common::fence_reg(a0[r]);
                        fp4_common::fence_reg(a1[r]);
                    }
                }
                // Group 2 (k32 #2 -> k16 #4, #5)
                {
                    const w4::Bf16x2x4 d_lo = decode_b1_to_bf16(wv1.x, mv.y & 0xffu);
                    const w4::Bf16x2x4 d_hi = decode_b1_to_bf16(wv1.y, (mv.y >> 8) & 0xffu);
                    a0[0] = d_lo.r[0]; a0[1] = d_hi.r[0]; a0[2] = d_lo.r[1]; a0[3] = d_hi.r[1];
                    a1[0] = d_lo.r[2]; a1[1] = d_hi.r[2]; a1[2] = d_lo.r[3]; a1[3] = d_hi.r[3];
                    fp4_common::wgmma_fence();
                    w4::MmaRs<BM>::bf16(a0, bdesc_k16(x_base + 4 * BM * 32), acc, 1);
                    w4::MmaRs<BM>::bf16(a1, bdesc_k16(x_base + 5 * BM * 32), acc, 1);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        fp4_common::fence_reg(a2[r]);
                        fp4_common::fence_reg(a3[r]);
                    }
                }
                // Group 3 (k32 #3 -> k16 #6, #7)
                {
                    const w4::Bf16x2x4 d_lo = decode_b1_to_bf16(wv1.z, (mv.y >> 16) & 0xffu);
                    const w4::Bf16x2x4 d_hi = decode_b1_to_bf16(wv1.w, (mv.y >> 24) & 0xffu);
                    a2[0] = d_lo.r[0]; a2[1] = d_hi.r[0]; a2[2] = d_lo.r[1]; a2[3] = d_hi.r[1];
                    a3[0] = d_lo.r[2]; a3[1] = d_hi.r[2]; a3[2] = d_lo.r[3]; a3[3] = d_hi.r[3];
                    fp4_common::wgmma_fence();
                    w4::MmaRs<BM>::bf16(a2, bdesc_k16(x_base + 6 * BM * 32), acc, 1);
                    w4::MmaRs<BM>::bf16(a3, bdesc_k16(x_base + 7 * BM * 32), acc, 1);
                    fp4_common::wgmma_commit();
                }

                // Overlap next stage's mbar_wait + LDS + Group-0 decode BEHIND Group-3 WGMMA!
                // Wait<1> frees a0/a1 (Group 2 retired) while Group 3 stays in flight on Tensor Cores!
                if (st + 1 < C::kTotalStages) {
                    const int next_gs = global_stage + 1;
                    const int next_s = next_gs % STAGES;
                    const int next_phase = (next_gs / STAGES) & 1;
                    const int next_st = st + 1;
                    const int next_win = next_st >> 2;
                    const int next_sub = next_st & 3;
                    fp4_common::mbar_wait(&sm.full[next_s], next_phase);
                    fp4_common::fence_proxy_async();
                    wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + t * 16);
                    wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + 2048 + t * 16);
                    mv = *reinterpret_cast<const uint2*>(
                        sm.m_ring[next_win & 1][cw] + w4::meta_index(0, 4 * next_sub, kW1Window, t, 0));
                    fp4_common::wgmma_wait<1>();
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        fp4_common::fence_reg(a0[r]);
                        fp4_common::fence_reg(a1[r]);
                    }
                    const w4::Bf16x2x4 d_lo = decode_b1_to_bf16(wv0.x, mv.x & 0xffu);
                    const w4::Bf16x2x4 d_hi = decode_b1_to_bf16(wv0.y, (mv.x >> 8) & 0xffu);
                    a0[0] = d_lo.r[0]; a0[1] = d_hi.r[0]; a0[2] = d_lo.r[1]; a0[3] = d_hi.r[1];
                    a1[0] = d_lo.r[2]; a1[1] = d_hi.r[2]; a1[2] = d_lo.r[3]; a1[3] = d_hi.r[3];
                    cur_s = next_s;
                }
                // Drain Group 3 before releasing empty[s] and crossing loop back-edge (ZERO C7517!)
                fp4_common::wgmma_wait<0>();
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    fp4_common::fence_reg(a2[r]);
                    fp4_common::fence_reg(a3[r]);
                }
                fp4_common::fence_proxy_async();
            } else if (st + 1 < C::kTotalStages) {
                const int next_gs = global_stage + 1;
                cur_s = next_gs % STAGES;
                fp4_common::mbar_wait(&sm.full[cur_s], (next_gs / STAGES) & 1);
            }
            fp4_common::mbar_arrive(&sm.empty[s]);
        }

        if (active_tile) {
            fp4_common::fence_regs(acc);
        }

        if (active_tile) {
            // Fused epilogue: Clamp + SwiGLU + RoutingWeight -> stage PRE-UNZIPPED in sm.epi[cw][BM][32] -> STG.128!
            const int ch = 8 * warp + (lane >> 2);  // 0..31
            const int half16 = ch >> 4;
            const int c16 = ch & 15;
            const int pair = c16 >> 1;
            const int dst_ch = (half16 << 4) | ((pair & 1) << 3) | ((pair >> 1) << 1) | (c16 & 1);
            __nv_bfloat16* my_epi = sm.epi[cw];
#pragma unroll
            for (int jj = 0; jj < BM / 8; ++jj) {
#pragma unroll
                for (int qq = 0; qq < 2; ++qq) {
                    const int col = 8 * jj + 2 * quad + qq;
                    if (col >= n) continue;
                    float gv = fp4_common::bf16_round(acc[4 * jj + qq]);
                    float uv = fp4_common::bf16_round(acc[4 * jj + 2 + qq]);
                    uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                    gv = fminf(gv, kSwigluLimit);
                    const float sl = __fdiv_rn(gv, __fadd_rn(1.0f, expf(-gv)));
                    const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
                    my_epi[col * 32 + dst_ch] = __float2bfloat16_rn(v);
                }
            }
            named_bar(bar, 128);
            // Coalesced 16-byte (8 BF16) stores: 4 uint4 per token row (32 BF16 = 64B)
            const int total_v4 = n * 4;
            for (int idx = t; idx < total_v4; idx += 128) {
                const int col = idx >> 2;
                const int c4 = idx & 3;
                const uint4 val = *reinterpret_cast<const uint4*>(my_epi + col * 32 + c4 * 8);
                __nv_bfloat16* dst = p.h_bf16 + static_cast<std::size_t>(off + col) * C::D + tile * 32 + c4 * 8;
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
            }
            named_bar(bar, 128);
        }
    }

    __syncthreads();
    __syncthreads();
    fp4_common::pdl_trigger();
}

// ============================================================================
// Kernel 2: High-T W2 with Resident Unzipped h_bf16 in SMEM -> slots_fp32 or slots_bf16
// ============================================================================
// Each work item = (virtual expert v, rt_chunk in [0, kRowTiles / kChunkTiles)).
// Loads h_bf16 [BM, D] ONCE into SMEM (unzipped to k16 core-matrix layout), then computes
// `kChunkTiles` (16) row tiles using WGS=2 consumer warpgroups (8 iterations of 2 row tiles)!
// Streams w2 weights in contiguous `kChunkG` k32-group slices via TMA (6 groups for TP4, 9 for TP8).
template <int D_, int BM_, int WGS_ = 2, int CHUNK_TILES_ = 16, int STAGES_ = 3>
struct W2Cfg {
    static constexpr int D = D_;
    static constexpr int BM = BM_;
    static constexpr int WGS = WGS_;
    static constexpr int G2 = D / 32;            // 18 (TP4), 9 (TP8)
    static constexpr int B2 = w2_block_bytes(G2);
    static constexpr int NA = BM / 2;
    static constexpr int kChunkTiles = CHUNK_TILES_;  // 16 row tiles = 1024 output channels per work item
    static constexpr int kChunksPerV = kRowTiles / kChunkTiles;  // 5
    static constexpr int kSteps = kChunkTiles / WGS;             // 8
    // Stream 6 k32 groups (6144B) at a time on TP4 (3 sub-stages/tile), or all 9 groups (9216B) on TP8 (1 sub-stage/tile)
    static constexpr int kSubG = (G2 == 18) ? 6 : 9;
    static constexpr int kSubStages = G2 / kSubG;      // 3 (TP4), 1 (TP8)
    static constexpr int kWSubBytes = kSubG * 1024;    // 6144 (TP4), 9216 (TP8)
    static constexpr int kMetaBytes = ((G2 + 3) / 4) * 256;  // 1280 (TP4), 768 (TP8)
    static constexpr int STAGES = STAGES_;
    static constexpr int kHBytes = BM * D * 2;         // 72K..144K
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kProdRegs = 40;
    static constexpr int kConsRegs = (WGS == 2) ? 232 : 152;
    static_assert(kRowTiles % kChunkTiles == 0);
    static_assert(kChunkTiles % WGS == 0);
    static_assert(G2 % kSubG == 0);
    static_assert(kProdRegs + WGS * kConsRegs <= 512);
};

template <class C>
struct W2Smem {
    alignas(1024) std::uint8_t h_smem[C::kHBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::WGS][C::kWSubBytes];
    alignas(256) std::uint8_t m_ring[C::STAGES][C::WGS][C::kMetaBytes];
    alignas(128) std::uint8_t epi[C::WGS][16 * 64 * 4];  // 4KB/WG coalesced 16-col epilogue staging
    int slots_idx[C::BM];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
};

template <class C>
__device__ __forceinline__ void load_h_smem_coop(
    const HighTBf16Params& p,
    W2Smem<C>& sm,
    int tid,
    int off,
    int n) {
    constexpr int BM = C::BM;
    constexpr int kChunks16B = C::D / 8;  // 72 (TP4), 36 (TP8)
    constexpr int kC4 = kChunks16B / 4;   // 18 (TP4), 9 (TP8)
    constexpr int kR8 = BM / 8;
    constexpr int kTotalGroups = kR8 * kC4;
    constexpr int kNumWarps = C::kThreads >> 5;
    if (tid < BM) {
        sm.slots_idx[tid] = (tid < n) ? p.sorted_slot[off + tid] : 0;
    }
    const int g_warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_w = lane & 7;
    const int c_in_w = lane >> 3;
    const std::uint8_t* h_u8 = reinterpret_cast<const std::uint8_t*>(p.h_bf16);
    for (int g = g_warp; g < kTotalGroups; g += kNumWarps) {
        const int r8 = g / kC4;
        const int c4 = g - r8 * kC4;
        const int col = r8 * 8 + r_in_w;
        const int c16 = c4 * 4 + c_in_w;
        const int k16 = c16 >> 1;
        const int half = c16 & 1;
        const bool valid = (col < n);
        const std::uint8_t* src =
            h_u8 + static_cast<std::size_t>(off + (valid ? col : 0)) * (C::D * 2) + c16 * 16;
        const std::uint32_t dst =
            smem_u32(sm.h_smem + k16 * (BM * 32) + r8 * 256 + half * 128 + r_in_w * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    fp4_common::fence_proxy_async();
    __syncthreads();
}

template <class C, bool Bf16Slots>
__global__ void __launch_bounds__(C::kThreads, 1) experts_fp4_high_t_bf16_w2_kernel(const __grid_constant__ HighTBf16Params p) {
    constexpr int BM = C::BM, NA = C::NA, WGS = C::WGS, G2 = C::G2, STAGES = C::STAGES;
    constexpr int kSubG = C::kSubG, kSubStages = C::kSubStages;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W2Smem<C>& sm = *reinterpret_cast<W2Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 1);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    fp4_common::pdl_wait();

    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix<BM>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * C::kChunksPerV;

    // Non-merging warp-specialized Producer/Consumer split so ptxas honors setmaxnreg with ZERO C7507!
    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const std::uint64_t evict = fp4_common::policy_evict_first();
        int global_stage = 0;
        for (;;) {
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / C::kChunksPerV;
                    int e, off, n, nv;
                    vfind_chunk<BM>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            __syncthreads();
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int ck = item % C::kChunksPerV;
            const int rt0 = ck * C::kChunkTiles;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const bool use_evict = (nv == 1);

            load_h_smem_coop<C>(p, sm, tid, off, n);

            const std::size_t exp_w2_base = static_cast<std::size_t>(e) * kRowTiles * C::B2;
            if (tid == 0) {
                for (int step = 0; step < C::kSteps; ++step) {
                    for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                        const int s = global_stage % STAGES;
                        const int phase = (global_stage / STAGES) & 1;
                        if (global_stage >= STAGES) {
                            fp4_common::mbar_wait(&sm.empty[s], phase ^ 1);
                        }
                        const std::uint32_t w_tx = static_cast<std::uint32_t>(WGS * C::kWSubBytes);
                        const std::uint32_t m_tx = (ss == 0) ? static_cast<std::uint32_t>(WGS * C::kMetaBytes) : 0u;
                        fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
#pragma unroll
                        for (int w_idx = 0; w_idx < WGS; ++w_idx) {
                            const int rt = rt0 + step * WGS + w_idx;
                            const std::size_t blk_off = exp_w2_base + static_cast<std::size_t>(rt) * C::B2;
                            const std::uint8_t* w_src = p.w2 + blk_off + ss * C::kWSubBytes;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.w_ring[s][w_idx], w_src, C::kWSubBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.w_ring[s][w_idx], w_src, C::kWSubBytes, &sm.full[s]);
                            }
                            if (ss == 0) {
                                const std::uint8_t* m_src = p.w2 + blk_off + G2 * 1024;
                                if (use_evict) {
                                    fp4_common::bulk_g2s(sm.m_ring[s][w_idx], m_src, C::kMetaBytes, &sm.full[s], evict);
                                } else {
                                    fp4_common::bulk_g2s_plain(sm.m_ring[s][w_idx], m_src, C::kMetaBytes, &sm.full[s]);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        __syncthreads();
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    // Consumer Warpgroups (wg = 1..WGS)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    std::uint32_t a0[4], a1[4], a2[4], a3[4];
    int global_stage = 0;

    for (;;) {
        __syncthreads();
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int ck = item % C::kChunksPerV;
        const int rt0 = ck * C::kChunkTiles;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];

        load_h_smem_coop<C>(p, sm, tid, off, n);

        for (int step = 0; step < C::kSteps; ++step) {
            const int rt = rt0 + step * WGS + cw;

            float acc[NA];
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

            constexpr int kMetaChunks = (G2 + 3) / 4;
            uint2 mv_all[kMetaChunks];

            for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                fp4_common::mbar_wait(&sm.full[s], phase);

                if (ss == 0) {
#pragma unroll
                    for (int mc = 0; mc < kMetaChunks; ++mc) {
                        mv_all[mc] = *reinterpret_cast<const uint2*>(
                            sm.m_ring[s][cw] + w4::meta_index(0, 4 * mc, G2, t, 0));
                    }
                }

                constexpr int kPairs = kSubG / 2;  // 3 (TP4), 4 (TP8)
                uint4 wv[kPairs];
                uint2 wt = make_uint2(0u, 0u);
#pragma unroll
                for (int pi = 0; pi < kPairs; ++pi) {
                    wv[pi] = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16);
                }
                if constexpr (kSubG % 2 == 1) {
                    wt = *reinterpret_cast<const uint2*>(sm.w_ring[s][cw] + kPairs * 2048 + t * 8);
                }
                fp4_common::fence_proxy_async();
                fp4_common::mbar_arrive(&sm.empty[s]);

                const int g_base = ss * kSubG;
                auto get_ew = [&](int g_global, std::uint32_t& ew_lo, std::uint32_t& ew_hi) {
                    const uint2 m = mv_all[g_global >> 2];
                    const std::uint32_t mw = ((g_global & 3) < 2) ? m.x : m.y;
                    const int sh = 16 * (g_global & 1);
                    ew_lo = (mw >> sh) & 0xffu;
                    ew_hi = (mw >> (sh + 8)) & 0xffu;
                };

#pragma unroll
                for (int pi = 0; pi < kPairs; ++pi) {
                    const int g0 = g_base + 2 * pi;
                    const int g1 = g0 + 1;
                    std::uint32_t e0l, e0h, e1l, e1h;
                    get_ew(g0, e0l, e0h);
                    const w4::Bf16x2x4 d0_lo = decode_b1_to_bf16(wv[pi].x, e0l);
                    const w4::Bf16x2x4 d0_hi = decode_b1_to_bf16(wv[pi].y, e0h);
                    a0[0] = d0_lo.r[0]; a0[1] = d0_hi.r[0]; a0[2] = d0_lo.r[1]; a0[3] = d0_hi.r[1];
                    a1[0] = d0_lo.r[2]; a1[1] = d0_hi.r[2]; a1[2] = d0_lo.r[3]; a1[3] = d0_hi.r[3];

                    fp4_common::wgmma_fence();
                    w4::MmaRs<BM>::bf16(a0, bdesc_k16(sm.h_smem + (2 * g0 + 0) * BM * 32), acc, 1);
                    w4::MmaRs<BM>::bf16(a1, bdesc_k16(sm.h_smem + (2 * g0 + 1) * BM * 32), acc, 1);
                    fp4_common::wgmma_commit();
                    if (ss > 0 || pi > 0) {
                        fp4_common::wgmma_wait<1>();
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            fp4_common::fence_reg(a2[r]);
                            fp4_common::fence_reg(a3[r]);
                        }
                    }

                    get_ew(g1, e1l, e1h);
                    const w4::Bf16x2x4 d1_lo = decode_b1_to_bf16(wv[pi].z, e1l);
                    const w4::Bf16x2x4 d1_hi = decode_b1_to_bf16(wv[pi].w, e1h);
                    a2[0] = d1_lo.r[0]; a2[1] = d1_hi.r[0]; a2[2] = d1_lo.r[1]; a2[3] = d1_hi.r[1];
                    a3[0] = d1_lo.r[2]; a3[1] = d1_hi.r[2]; a3[2] = d1_lo.r[3]; a3[3] = d1_hi.r[3];

                    fp4_common::wgmma_fence();
                    w4::MmaRs<BM>::bf16(a2, bdesc_k16(sm.h_smem + (2 * g1 + 0) * BM * 32), acc, 1);
                    w4::MmaRs<BM>::bf16(a3, bdesc_k16(sm.h_smem + (2 * g1 + 1) * BM * 32), acc, 1);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        fp4_common::fence_reg(a0[r]);
                        fp4_common::fence_reg(a1[r]);
                    }
                }
                if constexpr (kSubG % 2 == 1) {
                    const int gt = g_base + 2 * kPairs;
                    std::uint32_t etl, eth;
                    get_ew(gt, etl, eth);
                    const w4::Bf16x2x4 dt_lo = decode_b1_to_bf16(wt.x, etl);
                    const w4::Bf16x2x4 dt_hi = decode_b1_to_bf16(wt.y, eth);
                    a0[0] = dt_lo.r[0]; a0[1] = dt_hi.r[0]; a0[2] = dt_lo.r[1]; a0[3] = dt_hi.r[1];
                    a1[0] = dt_lo.r[2]; a1[1] = dt_hi.r[2]; a1[2] = dt_lo.r[3]; a1[3] = dt_hi.r[3];
                    fp4_common::wgmma_fence();
                    w4::MmaRs<BM>::bf16(a0, bdesc_k16(sm.h_smem + (2 * gt + 0) * BM * 32), acc, 1);
                    w4::MmaRs<BM>::bf16(a1, bdesc_k16(sm.h_smem + (2 * gt + 1) * BM * 32), acc, 1);
                    fp4_common::wgmma_commit();
                }
            }

            fp4_common::wgmma_wait<0>();
            fp4_common::fence_regs(acc);

            // Coalesced 128B cache-line streaming stores (`st.global.cs.v4`) via 4KB/WG SMEM epilogue!
            // Eliminates 100% of scalar u16/f32 stores (8x fewer store instructions, 4x fewer L2 sectors).
            const int bar = 1 + cw;
            const int r0_loc = 16 * warp + (lane >> 2);  // 0..63
            constexpr int kColBlks = BM / 16;
            static_assert(BM % 16 == 0);
            if constexpr (Bf16Slots) {
                auto* dst_base = static_cast<__nv_bfloat16*>(p.slots);
                auto* my_epi = reinterpret_cast<__nv_bfloat16*>(sm.epi[cw]);
                const int st_col = t >> 3;   // 0..15
                const int st_c8 = t & 7;     // 0..7 (8 BF16 = 16B; 8 threads = full 128B line!)
#pragma unroll
                for (int blk = 0; blk < kColBlks; ++blk) {
                    const int col0 = blk * 16;
                    if (col0 >= n) break;
#pragma unroll
                    for (int j2 = 0; j2 < 2; ++j2) {
                        const int jj = blk * 2 + j2;
#pragma unroll
                        for (int qq = 0; qq < 2; ++qq) {
                            const int lcol = j2 * 8 + 2 * quad + qq;
                            my_epi[lcol * 64 + r0_loc] = __float2bfloat16_rn(acc[4 * jj + qq]);
                            my_epi[lcol * 64 + r0_loc + 8] = __float2bfloat16_rn(acc[4 * jj + 2 + qq]);
                        }
                    }
                    named_bar(bar, 128);
                    if (col0 + st_col < n) {
                        const int slot = sm.slots_idx[col0 + st_col];
                        const uint4 val = *reinterpret_cast<const uint4*>(my_epi + st_col * 64 + st_c8 * 8);
                        __nv_bfloat16* out = dst_base + static_cast<std::size_t>(slot) * kHidden + rt * 64 + st_c8 * 8;
                        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    }
                    named_bar(bar, 128);
                }
            } else {
                auto* dst_base = static_cast<float*>(p.slots);
                auto* my_epi = reinterpret_cast<float*>(sm.epi[cw]);
#pragma unroll
                for (int blk = 0; blk < kColBlks; ++blk) {
                    const int col0 = blk * 16;
                    if (col0 >= n) break;
#pragma unroll
                    for (int j2 = 0; j2 < 2; ++j2) {
                        const int jj = blk * 2 + j2;
#pragma unroll
                        for (int qq = 0; qq < 2; ++qq) {
                            const int lcol = j2 * 8 + 2 * quad + qq;
                            my_epi[lcol * 64 + r0_loc] = acc[4 * jj + qq];
                            my_epi[lcol * 64 + r0_loc + 8] = acc[4 * jj + 2 + qq];
                        }
                    }
                    named_bar(bar, 128);
#pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int idx = pass * 128 + t;
                        const int st_col = idx >> 4;  // 0..15
                        const int st_c4 = idx & 15;   // 0..15 (4 FP32 = 16B; 16 threads = 256B!)
                        if (col0 + st_col < n) {
                            const int slot = sm.slots_idx[col0 + st_col];
                            const float4 val = *reinterpret_cast<const float4*>(my_epi + st_col * 64 + st_c4 * 4);
                            float* out = dst_base + static_cast<std::size_t>(slot) * kHidden + rt * 64 + st_c4 * 4;
                            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                                         :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                        }
                    }
                    named_bar(bar, 128);
                }
            }
        }
        // Sync all warpgroups before next work item overwrites sm.h_smem!
        __syncthreads();
    }

    __syncthreads();
    __syncthreads();
    fp4_common::pdl_trigger();
}

template <class C>
constexpr std::size_t w13_smem_bytes() {
    return sizeof(W13Smem<C>);
}

template <class C>
constexpr std::size_t w2_smem_bytes() {
    return sizeof(W2Smem<C>);
}

}  // namespace deepseek_v41::kernels::sm90a::moe::fp4_high_t_bf16
