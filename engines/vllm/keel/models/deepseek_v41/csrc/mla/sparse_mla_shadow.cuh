#pragma once

// Per-KV-Source L2-Hot Flat FP8 Shadow SparseMLA + Dense Causal Fast-Path (Hopper SM90a).
//
// Design:
// 1. Pre-decode B1 NVFP4 pages once per KV source (L2, L8, L14) into a flat contiguous
//    FP8 E4M3 buffer [total_rows, 512] + FP32 per-row scales [total_rows] (~2-4 MiB at 8K/16K,
//    100% resident in Hopper's 50 MiB L2 across all 6 layers sharing each KV source).
// 2. RowsFp8Shadow<Heads, R, DenseCausal>:
//    - 3 warpgroups (384 threads): WG0 (208r), WG1 (192r), 1 Producer WG (40r) -> 0 spills.
//    - 3-stage K_fp8 (96 KiB) + 2-stage V_fp8_T (64 KiB) + Q_fp8 (32 KiB) + 2-stage P_fp8 (8 KiB).
//    - Overlaps PV_lo(b) with QK^T(b+1) in WG0 and PV_hi(b) with transpose_k_to_v(b+1) in WG1.
//    - Releases empty_k[stage] immediately after QK^T & transpose (before PV starts).
//    - Sparse mode: 4-warp coalesced 1-warp-per-key cp.async.cg (512B/warp) from L2-hot flat
//      shadow KV directly into 128B-swizzled K_fp8 (zero NVFP4 decode, zero page-table lookup).
//    - DenseCausal mode: skips build_union completely and uses 1-thread 2D TMA
//      (CU_TENSOR_MAP_SWIZZLE_128B) + 1D TMA scales for contiguous Long KV blocks.
// 3. DenseCausalBm64Fp8Shadow<Heads>:
//    - BM=64 consecutive query rows x 1 head per CTA (grid = [num_m64_tiles, Heads]) with
//      1-thread 2D TMA Long KV loads, 3-stage K pipeline, and overlapped PV / QK^T & transpose.

#include "sparse_mla_rows.cuh"
#include "sparse_mla_shadow.h"

namespace deepseek_v41::kernels::sm90a::sparse_mla::shadow {

using namespace rows;

struct ShadowArguments {
    SparseMlaInputs in;
    SparseMlaOutputs out;
    ShadowKvInputs shadow;
    CUtensorMap shadow_map;
    std::uint32_t* unions;
    bool has_tma_map;
};

__device__ __forceinline__ void mbarrier_arrive_expect_tx_shadow(std::uint64_t* barrier, std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(shared_address(barrier)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void tma_load_2d_cta_shadow(
    void* dst, const CUtensorMap* map, std::uint64_t* bar, int col, int row) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(shared_address(dst)), "l"(map), "r"(col), "r"(row), "r"(shared_address(bar))
        : "memory");
}

__device__ __forceinline__ void tma_bulk_1d_cta_shadow(
    void* dst, const void* src, std::uint32_t bytes, std::uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        :: "r"(shared_address(dst)), "l"(src), "r"(bytes), "r"(shared_address(bar))
        : "memory");
}

__device__ __forceinline__ void cp_async_mbarrier_arrive_cta(std::uint64_t* barrier) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                 :: "r"(shared_address(barrier)) : "memory");
}

// 128-thread (1 Producer WG, 4 warps) top-k union builder for RowsFp8Shadow.
// Writes owner-major entries (pos | row_mask << 24) into `out` and returns union size.
template <int R>
__device__ __forceinline__ std::uint32_t build_union_128(
    const SparseMlaInputs& in,
    const Group& grp,
    std::uint32_t* out,
    std::uint32_t* scan,
    std::uint8_t* scratch,
    int bar_id) {
    constexpr int kProdThreads = 128;
    constexpr int kProdWarps = 4;
    constexpr int kPerThread = kSparseMlaTopK / kProdThreads;  // 4
    constexpr std::uint32_t kEnd = 0xffffffffu;
    const int pt = threadIdx.x - 2 * kWarpgroup;
    const int lane = pt & 31;
    const int warp = pt >> 5;
    const std::uint32_t active_rows = min_u32(grp.rows, static_cast<std::uint32_t>(R));

    if (active_rows == 0) return 0u;
    if (active_rows == 1) {
        const std::int32_t raw_cnt = static_cast<std::int32_t>(load_global(in.topk_counts + grp.row0));
        const std::uint32_t cnt =
            raw_cnt > 0 ? min_u32(static_cast<std::uint32_t>(raw_cnt), kSparseMlaTopK) : 0u;
        const std::uint32_t* src = in.topk_positions.row(grp.row0);
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            const std::uint32_t i = static_cast<std::uint32_t>(pt + p * kProdThreads);
            if (i < cnt) out[i] = (load_global(src + i) & 0xffffffu) | (1u << 24);
        }
        __threadfence_block();
        named_barrier(bar_id, kProdThreads);
        return cnt;
    }

    auto* lists = reinterpret_cast<std::uint32_t*>(scratch);
    std::uint32_t cnt0 = 0;
    for (std::uint32_t r = 0; r < active_rows; ++r) {
        const std::int32_t raw_cnt = static_cast<std::int32_t>(load_global(in.topk_counts + grp.row0 + r));
        const std::uint32_t cnt =
            raw_cnt > 0 ? min_u32(static_cast<std::uint32_t>(raw_cnt), kSparseMlaTopK) : 0u;
        if (r == 0) cnt0 = cnt;
        const std::uint32_t* src = in.topk_positions.row(grp.row0 + r);
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            const std::uint32_t i = static_cast<std::uint32_t>(pt + p * kProdThreads);
            lists[r * kSparseMlaTopK + i] = i < cnt ? load_global(src + i) : kEnd;
        }
    }
    named_barrier(bar_id, kProdThreads);

    // Row 0 owns all its valid keys directly at out[0..cnt0).
    {
        std::uint32_t x[kPerThread];
        unsigned m[kPerThread];
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            x[p] = lists[pt + p * kProdThreads];
            m[p] = 1u;
        }
        for (std::uint32_t k = 1; k < active_rows; ++k) {
            const std::uint32_t* other = lists + k * kSparseMlaTopK;
            #pragma unroll
            for (int p = 0; p < kPerThread; ++p) {
                const int idx = pt + p * kProdThreads;
                const bool hit = (other[idx] == x[p]);
                if (hit) m[p] |= (1u << k);
                if (!__all_sync(0xffffffffu, hit)) {
                    std::uint32_t c = 0;
                    #pragma unroll
                    for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                        c += other[c + step - 1] < x[p] ? step : 0;
                    }
                    if (!hit && other[c] == x[p]) m[p] |= (1u << k);
                }
            }
        }
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            const std::uint32_t idx = static_cast<std::uint32_t>(pt + p * kProdThreads);
            if (idx < cnt0) out[idx] = (x[p] & 0xffffffu) | (m[p] << 24);
        }
    }

    auto* row_scans = lists + R * kSparseMlaTopK;
    std::uint32_t total = cnt0;
    for (std::uint32_t r = 1; r < active_rows; ++r) {
        const std::uint32_t* mine_list = lists + r * kSparseMlaTopK;
        std::uint32_t x[kPerThread];
        unsigned m[kPerThread];
        bool drop[kPerThread];
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            x[p] = mine_list[pt + p * kProdThreads];
            m[p] = 1u << r;
            drop[p] = (x[p] == kEnd);
        }
        for (std::uint32_t k = 0; k < r; ++k) {
            bool all_drop = true;
            #pragma unroll
            for (int p = 0; p < kPerThread; ++p) all_drop = all_drop && drop[p];
            if (__all_sync(0xffffffffu, all_drop)) break;
            const std::uint32_t* other = lists + k * kSparseMlaTopK;
            #pragma unroll
            for (int p = 0; p < kPerThread; ++p) {
                const int idx = pt + p * kProdThreads;
                if (!drop[p] && other[idx] == x[p]) drop[p] = true;
                if (!__all_sync(0xffffffffu, drop[p])) {
                    std::uint32_t c = 0;
                    #pragma unroll
                    for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                        c += other[c + step - 1] < x[p] ? step : 0;
                    }
                    if (!drop[p] && other[c] == x[p]) drop[p] = true;
                }
            }
        }
        bool any_keep = false;
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) any_keep = any_keep || !drop[p];
        if (!__all_sync(0xffffffffu, !any_keep)) {
            for (std::uint32_t k = r + 1; k < active_rows; ++k) {
                const std::uint32_t* other = lists + k * kSparseMlaTopK;
                #pragma unroll
                for (int p = 0; p < kPerThread; ++p) {
                    const int idx = pt + p * kProdThreads;
                    const bool skip = drop[p];
                    const bool hit = !skip && (other[idx] == x[p]);
                    if (hit) m[p] |= (1u << k);
                    if (!__all_sync(0xffffffffu, skip || hit)) {
                        std::uint32_t c = 0;
                        #pragma unroll
                        for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                            c += other[c + step - 1] < x[p] ? step : 0;
                        }
                        if (!skip && !hit && other[c] == x[p]) m[p] |= (1u << k);
                    }
                }
            }
        }
        // Warp-level exclusive prefix sum over the 4 elements per thread.
        std::uint32_t my_cnt = 0;
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) my_cnt += drop[p] ? 0u : 1u;
        std::uint32_t w_incl = my_cnt;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, w_incl, d);
            if (lane >= d) w_incl += v;
        }
        std::uint32_t* rscan = row_scans + (r - 1) * kProdWarps;
        if (lane == 31) rscan[warp] = w_incl;
        named_barrier(bar_id, kProdThreads);
        std::uint32_t warp_base = 0;
        #pragma unroll
        for (int w = 0; w < kProdWarps; ++w) {
            if (w < warp) warp_base += rscan[w];
        }
        std::uint32_t row_total = 0;
        #pragma unroll
        for (int w = 0; w < kProdWarps; ++w) row_total += rscan[w];
        std::uint32_t pos_out = total + warp_base + (w_incl - my_cnt);
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            if (!drop[p]) {
                out[pos_out++] = (x[p] & 0xffffffu) | (m[p] << 24);
            }
        }
        total += row_total;
    }
    __threadfence_block();
    named_barrier(bar_id, kProdThreads);
    return total;
}

// ============================================================================
// Kernel 1: RowsFp8Shadow<Heads, R, DenseCausal>
// 1 Producer WG (40r) + 2 Consumer WGs (208r + 192r), 3-stage K_fp8, 2-stage V_fp8_T,
// overlapped PV(b) / QK^T(b+1) & PV(b) / transpose(b+1), L2-hot flat FP8 shadow KV.
// ============================================================================
template <int Heads, int R, bool DenseCausal>
struct RowsFp8Shadow {
    static constexpr int H = Heads;
    static constexpr int kCtxHeads = Heads;
    static_assert(R * H <= 64 && R >= 1 && R <= 8);
    static constexpr int kBlock = 64;
    static constexpr int kStagesK = 3;
    static constexpr int kProducerWgs = 2;
    static constexpr int kProducerThreads = kProducerWgs * kWarpgroup;  // 256
    static constexpr int kThreads = (2 + kProducerWgs) * kWarpgroup;    // 512
    static constexpr int kMaxUnion = R * kSparseMlaTopK;

    // Shared memory (1024-aligned base, ~205 KiB <= 227 KiB).
    static constexpr int kQOffset = 0;                                         // 32 KiB
    static constexpr int kQBytes = 64 * kDim;                                  // 32 KiB
    static constexpr int kKBytes = kBlock * kDim;                              // 32 KiB per stage
    static constexpr int kKOffset = kQOffset + kQBytes;                        // 3 stages = 96 KiB
    static constexpr int kVBytes = kDim * kBlock;                              // 32 KiB per stage
    static constexpr int kVOffset = kKOffset + kStagesK * kKBytes;             // 2 stages = 64 KiB
    static constexpr int kPBytes = 64 * kBlock;                                // 4 KiB per stage
    static constexpr int kPOffset = kVOffset + 2 * kVBytes;                    // 2 stages = 8 KiB
    static constexpr int kAlphaOffset = kPOffset + 2 * kPBytes;                // 2 x 64 floats = 512 B
    static constexpr int kInvOffset = kAlphaOffset + 2 * 64 * 4;               // 64 floats = 256 B
    static constexpr int kOScaleOffset = kInvOffset + 64 * 4;                  // 64 floats = 256 B
    static constexpr int kQScaleOffset = kOScaleOffset + 64 * 4;               // 64 floats = 256 B
    static constexpr int kKScaleOffset = kQScaleOffset + 64 * 4;               // 3 x 64 floats = 768 B
    static constexpr int kMaskOffset = kKScaleOffset + kStagesK * 64 * 4;      // 3 x 64 bytes = 192 B
    static constexpr int kMetaOffset = kMaskOffset + kStagesK * kBlock;        // 16 B
    static constexpr int kBarrierOffset = (kMetaOffset + 16 + 15) & ~15;       // full[3], empty_k[3] = 48 B
    static constexpr int kScanOffset = kBarrierOffset + 64;                    // 32 B
    static constexpr int kSwaUnionOffset = kScanOffset + 32;                   // SwaUnion<R>
    static constexpr int kSharedBytes = kSwaUnionOffset + sizeof(SwaUnion<R>) + 1024;
    static_assert(kSharedBytes <= 227 * 1024);

    static constexpr int kSmSlots = 256;
    static std::size_t workspace_bytes() {
        return DenseCausal ? 0u : (static_cast<std::size_t>(kSmSlots) * kMaxUnion * 4);
    }

    static constexpr int kBarPReady0 = 1;
    static constexpr int kBarPReady1 = 2;
    static constexpr int kBarConsumers = 5;
    static constexpr int kBarProducer = 6;
    static constexpr int kBarInv = 7;

    static constexpr int kWg0Registers = 200;
    static constexpr int kWg1Registers = 168;
    static constexpr int kProducerRegisters = 72;
    static_assert(kWg0Registers + kWg1Registers + kProducerWgs * kProducerRegisters <= 512);

    using BaseFp8 = RowsFp8Qk<Heads, R, LongCodecId::b1, CtxForm::bf16_raw>;
    using BaseS16 = RowsS16<Heads, R, mma::Type::f16, LongCodecId::b1, CtxForm::bf16_raw, false>;
    using Acc256 = mma::Acc<256>;

    __device__ __forceinline__ static std::uint32_t* union_slot(const ShadowArguments& args) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (smid >= kSmSlots) __trap();
        return args.unions + static_cast<std::size_t>(smid) * kMaxUnion;
    }

    __device__ __forceinline__ static void load_swa_key_to_smem(
        const SparseMlaInputs& in,
        const SwaUnion<R>& su,
        std::uint32_t request,
        std::uint32_t s_idx,
        std::uint32_t k_stage_base,
        float* k_scale_stage,
        std::uint8_t* mask_stage,
        int u_idx,
        int lane) {
        const std::uint32_t su_hist = su.history();
        const std::uint8_t* data = nullptr;
        const std::uint8_t* scales = nullptr;
        unsigned mask = 0u;
        if (s_idx < su_hist) {
            const std::uint32_t q = su.hb + s_idx;
            const auto history = in.swa_history[request].ring;
            const auto row = history.row(history.layout.slot_for_position(q));
            data = row.data;
            scales = row.scales;
            #pragma unroll
            for (int i = 0; i < R; ++i) mask |= static_cast<unsigned>(q >= su.row_hb[i]) << i;
        } else {
            const std::uint32_t q = su.cb + (s_idx - su_hist);
            const auto current = in.swa_current[request].ring;
            const auto row = current.row(current.layout.slot_for_position(q));
            data = row.data;
            scales = row.scales;
            #pragma unroll
            for (int i = 0; i < R; ++i) mask |= static_cast<unsigned>(q >= su.row_cb[i] && q < su.row_ce[i]) << i;
        }
        const uint4 rx = *(reinterpret_cast<const uint4*>(data) + lane);
        const unsigned re = scales[lane >> 1];
        unsigned k_out[4];
        float ks = 0.0f;
        BaseFp8::quant_swa_to_fp8(rx, re, k_out, ks);
        const std::uint32_t k_addr =
            k_stage_base + static_cast<std::uint32_t>((lane >> 3) * (kBlock * 128) + u_idx * 128 +
                                                      (((lane & 7) ^ (u_idx & 7)) << 4));
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "r"(k_addr), "r"(k_out[0]), "r"(k_out[1]), "r"(k_out[2]), "r"(k_out[3]) : "memory");
        if (lane == 0) {
            k_scale_stage[u_idx] = ks;
            mask_stage[u_idx] = static_cast<std::uint8_t>(mask);
        }
    }

    __device__ __forceinline__ static void zero_key_smem(
        std::uint32_t k_stage_base,
        float* k_scale_stage,
        std::uint8_t* mask_stage,
        int u_idx,
        int lane) {
        const std::uint32_t k_addr =
            k_stage_base + static_cast<std::uint32_t>((lane >> 3) * (kBlock * 128) + u_idx * 128 +
                                                      (((lane & 7) ^ (u_idx & 7)) << 4));
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "r"(k_addr), "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
        if (lane == 0) {
            k_scale_stage[u_idx] = 0.0f;
            mask_stage[u_idx] = 0u;
        }
    }

    __device__ __forceinline__ static void producer(const ShadowArguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const auto& sh = args.shadow;
        const int pt = threadIdx.x - 2 * kWarpgroup;
        const int warp = pt >> 5;  // 0..3
        const int lane = pt & 31;  // 0..31
        const std::uint32_t smem_base = shared_address(smem);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty_k = full + kStagesK;
        auto* scan = reinterpret_cast<std::uint32_t*>(smem + kScanOffset);
        auto* meta = reinterpret_cast<std::uint32_t*>(smem + kMetaOffset);
        auto* su_smem = reinterpret_cast<SwaUnion<R>*>(smem + kSwaUnionOffset);
        auto* k_scale = reinterpret_cast<float*>(smem + kKScaleOffset);

        if (pt == 0) *su_smem = swa_union<R>(in, grp);
        named_barrier(kBarProducer, kProducerThreads);

        const std::uint32_t ns = su_smem->count();
        const std::uint32_t req_off = sh.req_offsets[grp.request];
        const std::uint32_t req_len = sh.req_lens[grp.request];
        const bool has_long = (in.long_kv != SparseMlaLongKv::none) && (req_len > 0u);

        if constexpr (DenseCausal) {
            const std::uint32_t cr = (in.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
            std::uint32_t row_lim[R];
            std::uint32_t nu = 0u;
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                if (has_long && static_cast<std::uint32_t>(i) < grp.rows) {
                    std::uint32_t lim = (grp.position0 + static_cast<std::uint32_t>(i) + 1u) / cr;
                    if (lim > static_cast<std::uint32_t>(kSparseMlaTopK)) lim = kSparseMlaTopK;
                    if (lim > req_len) lim = req_len;
                    row_lim[i] = lim;
                    if (lim > nu) nu = lim;
                } else {
                    row_lim[i] = 0u;
                }
            }
            const std::uint32_t swa_blocks = (ns + kBlock - 1u) / kBlock;
            const std::uint32_t long_blocks = (nu + kBlock - 1u) / kBlock;
            const std::uint32_t blocks = (swa_blocks + long_blocks == 0u) ? 1u : (swa_blocks + long_blocks);
            if (pt == 0) {
                meta[0] = blocks;
                meta[1] = nu;
            }

            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int stage = static_cast<int>(b % kStagesK);
                if (b >= kStagesK) {
                    wait_phase(empty_k + stage, ((b / kStagesK) - 1u) & 1u);
                }
                const std::uint32_t k_stage_base = smem_base + kKOffset + static_cast<std::uint32_t>(stage * kKBytes);
                float* k_scale_stage = k_scale + stage * 64;
                std::uint8_t* mask_stage = smem + kMaskOffset + stage * kBlock;

                if (b < swa_blocks) {
                    const std::uint32_t base_s = b * kBlock;
                    #pragma unroll 1
                    for (int k_loc = 0; k_loc < 8; ++k_loc) {
                        const int u_idx = warp * 8 + k_loc;
                        const std::uint32_t s_idx = base_s + static_cast<std::uint32_t>(u_idx);
                        if (s_idx < ns) {
                            load_swa_key_to_smem(in, *su_smem, grp.request, s_idx, k_stage_base, k_scale_stage, mask_stage, u_idx, lane);
                        } else {
                            zero_key_smem(k_stage_base, k_scale_stage, mask_stage, u_idx, lane);
                        }
                    }
                    fence_proxy_async_shared();
                    mbarrier_arrive(full + stage);
                } else if (long_blocks > 0u) {
                    const std::uint32_t bl = b - swa_blocks;
                    const std::uint32_t c_base = bl * kBlock;
                    if (pt < kBlock) {
                        const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(pt);
                        unsigned m = 0u;
                        if (c_pos < nu) {
                            #pragma unroll
                            for (int i = 0; i < R; ++i) {
                                if (c_pos < row_lim[i]) m |= (1u << i);
                            }
                        }
                        mask_stage[pt] = static_cast<std::uint8_t>(m);
                    }
                    if (args.has_tma_map && (req_off + c_base + kBlock <= sh.total_rows)) {
                        if (pt == 0) {
                            constexpr std::uint32_t kTx = static_cast<std::uint32_t>(kKBytes + kBlock * sizeof(float));
                            mbarrier_arrive_expect_tx_shadow(full + stage, kTx);
                            const int flat_row0 = static_cast<int>(req_off + c_base);
                            std::uint8_t* k_ptr = smem + kKOffset + stage * kKBytes;
                            #pragma unroll
                            for (int plane = 0; plane < 4; ++plane) {
                                tma_load_2d_cta_shadow(
                                    k_ptr + plane * (kBlock * 128), &args.shadow_map, full + stage,
                                    plane * 128, flat_row0);
                            }
                            tma_bulk_1d_cta_shadow(
                                k_scale_stage, sh.scales + flat_row0,
                                static_cast<std::uint32_t>(kBlock * sizeof(float)), full + stage);
                        } else {
                            mbarrier_arrive(full + stage);
                        }
                    } else {
                        #pragma unroll 1
                        for (int k_loc = 0; k_loc < 8; ++k_loc) {
                            const int u_idx = warp * 8 + k_loc;
                            const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(u_idx);
                            if (c_pos < nu) {
                                const std::uint32_t flat_row = req_off + c_pos;
                                const std::uint32_t k_addr =
                                    k_stage_base + static_cast<std::uint32_t>(
                                        (lane >> 3) * (kBlock * 128) + u_idx * 128 + (((lane & 7) ^ (u_idx & 7)) << 4));
                                cp_async16_raw(
                                    k_addr,
                                    sh.kv + static_cast<std::size_t>(flat_row) * kDim + static_cast<std::size_t>(lane) * 16u);
                                if (lane == 0) k_scale_stage[u_idx] = sh.scales[flat_row];
                            } else {
                                zero_key_smem(k_stage_base, k_scale_stage, mask_stage, u_idx, lane);
                            }
                        }
                        fence_proxy_async_shared();
                        cp_async_mbarrier_arrive_cta(full + stage);
                    }
                } else {
                    #pragma unroll 1
                    for (int k_loc = 0; k_loc < 8; ++k_loc) {
                        zero_key_smem(k_stage_base, k_scale_stage, mask_stage, warp * 8 + k_loc, lane);
                    }
                    fence_proxy_async_shared();
                    mbarrier_arrive(full + stage);
                }
            }
            return;
        }

        // Sparse mode: 2 Producer WGs (256 threads) overlap BaseS16::build_union with SWA block 0
        // and prefetch all 8 warp entries in one coalesced load before issuing cp.async.cg.
        const bool overlap_union = has_long && (ns > kBlock);
        const rows::Arguments row_args{args.in, args.out, nullptr, args.unions};
        std::uint32_t nu = 0u;
        std::uint32_t* unions = has_long ? union_slot(args) : nullptr;
        std::uint32_t total = ns;
        std::uint32_t blocks = 1u;
        std::uint32_t b_start = 0u;

        if (!overlap_union) {
            if (has_long) {
                nu = BaseS16::build_union(row_args, in, grp, unions, scan, smem + kKOffset + kKBytes);
            }
            total = ns + nu;
            blocks = total == 0u ? 1u : (total + kBlock - 1u) / kBlock;
            if (pt == 0) {
                meta[0] = blocks;
                meta[1] = nu;
            }
        } else {
            // Emit SWA block 0 into stage 0 first so WG0/WG1 start computing while Producer builds union in stage 1!
            const std::uint32_t k_stage0 = smem_base + kKOffset;
            float* ks0 = k_scale;
            std::uint8_t* mk0 = smem + kMaskOffset;
            #pragma unroll 1
            for (int k_loc = 0; k_loc < 8; ++k_loc) {
                const int u_idx = warp * 8 + k_loc;
                load_swa_key_to_smem(in, *su_smem, grp.request, static_cast<std::uint32_t>(u_idx), k_stage0, ks0, mk0, u_idx, lane);
            }
            if (pt == 0) meta[0] = 0xffffffffu;
            fence_proxy_async_shared();
            mbarrier_arrive(full + 0);

            nu = BaseS16::build_union(row_args, in, grp, unions, scan, smem + kKOffset + kKBytes);
            total = ns + nu;
            blocks = (total + kBlock - 1u) / kBlock;
            if (pt == 0) {
                meta[0] = blocks;
                meta[1] = nu;
            }
            b_start = 1u;
        }

        // Prefetch 8 union entries per warp for block b_start ahead of the loop.
        auto fetch_entries_8 = [&](std::uint32_t blk) -> std::uint32_t {
            const std::uint32_t s_lane = blk * kBlock + static_cast<std::uint32_t>(warp * 8 + lane);
            return (lane < 8 && s_lane >= ns && s_lane < total) ? __ldcg(unions + (s_lane - ns)) : 0u;
        };
        std::uint32_t cur_entries = (b_start < blocks && nu > 0u) ? fetch_entries_8(b_start) : 0u;

        for (std::uint32_t b = b_start; b < blocks; ++b) {
            const std::uint32_t next_entries = (b + 1u < blocks && nu > 0u) ? fetch_entries_8(b + 1u) : 0u;
            const int stage = static_cast<int>(b % kStagesK);
            if (b >= kStagesK) {
                wait_phase(empty_k + stage, ((b / kStagesK) - 1u) & 1u);
            }
            const std::uint32_t k_stage_base = smem_base + kKOffset + static_cast<std::uint32_t>(stage * kKBytes);
            float* k_scale_stage = k_scale + stage * 64;
            std::uint8_t* mask_stage = smem + kMaskOffset + stage * kBlock;
            const std::uint32_t s_base = b * kBlock;
            const bool pure_long = (s_base >= ns);

            if (pure_long) {
                // Fast path: 100% Long KV from L2-hot flat FP8 shadow via coalesced 512B/warp cp.async.cg!
                if (lane < 8) {
                    const std::uint32_t s_l = s_base + static_cast<std::uint32_t>(warp * 8 + lane);
                    const std::uint32_t pos_l = cur_entries & 0xffffffu;
                    const bool ok = (s_l < total) && (pos_l < req_len);
                    k_scale_stage[warp * 8 + lane] = ok ? sh.scales[req_off + pos_l] : 0.0f;
                    mask_stage[warp * 8 + lane] = ok ? static_cast<std::uint8_t>(cur_entries >> 24) : 0u;
                }
                #pragma unroll
                for (int k_loc = 0; k_loc < 8; ++k_loc) {
                    const int u_idx = warp * 8 + k_loc;
                    const std::uint32_t s_idx = s_base + static_cast<std::uint32_t>(u_idx);
                    const std::uint32_t entry = __shfl_sync(0xffffffffu, cur_entries, k_loc);
                    const std::uint32_t pos = entry & 0xffffffu;
                    const std::uint32_t k_addr =
                        k_stage_base + static_cast<std::uint32_t>(
                            (lane >> 3) * (kBlock * 128) + u_idx * 128 + (((lane & 7) ^ (u_idx & 7)) << 4));
                    if (s_idx < total && pos < req_len) {
                        const std::uint32_t flat_row = req_off + pos;
                        cp_async16_raw(
                            k_addr,
                            sh.kv + static_cast<std::size_t>(flat_row) * kDim + static_cast<std::size_t>(lane) * 16u);
                    } else {
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                                     :: "r"(k_addr), "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
                    }
                }
                fence_proxy_async_shared();
                cp_async_mbarrier_arrive_cta(full + stage);
            } else {
                // SWA or mixed SWA + Long KV transition block.
                #pragma unroll 1
                for (int k_loc = 0; k_loc < 8; ++k_loc) {
                    const int u_idx = warp * 8 + k_loc;
                    const std::uint32_t s_idx = s_base + static_cast<std::uint32_t>(u_idx);
                    if (s_idx < ns) {
                        load_swa_key_to_smem(in, *su_smem, grp.request, s_idx, k_stage_base, k_scale_stage, mask_stage, u_idx, lane);
                    } else if (s_idx < total) {
                        const std::uint32_t entry = __shfl_sync(0xffffffffu, cur_entries, k_loc);
                        const std::uint32_t pos = entry & 0xffffffu;
                        if (pos < req_len) {
                            const std::uint32_t flat_row = req_off + pos;
                            const std::uint32_t k_addr =
                                k_stage_base + static_cast<std::uint32_t>(
                                    (lane >> 3) * (kBlock * 128) + u_idx * 128 + (((lane & 7) ^ (u_idx & 7)) << 4));
                            cp_async16_raw(
                                k_addr,
                                sh.kv + static_cast<std::size_t>(flat_row) * kDim + static_cast<std::size_t>(lane) * 16u);
                            if (lane == 0) {
                                k_scale_stage[u_idx] = sh.scales[flat_row];
                                mask_stage[u_idx] = static_cast<std::uint8_t>(entry >> 24);
                            }
                        } else {
                            zero_key_smem(k_stage_base, k_scale_stage, mask_stage, u_idx, lane);
                        }
                    } else {
                        zero_key_smem(k_stage_base, k_scale_stage, mask_stage, u_idx, lane);
                    }
                }
                fence_proxy_async_shared();
                cp_async_mbarrier_arrive_cta(full + stage);
            }
            cur_entries = next_entries;
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void consumer(const ShadowArguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const int ct = threadIdx.x;
        const int wt = ct % kWarpgroup;
        const int warp = wt / 32;
        const int lane = wt % 32;
        const int g = lane / 4;
        const int t = lane % 4;
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty_k = full + kStagesK;

        allow_dependent_grid();
        BaseFp8::load_q_fp8(in, grp, smem + kQOffset, reinterpret_cast<float*>(smem + kQScaleOffset), ct);
        fence_proxy_async_shared();
        named_barrier(kBarConsumers, 2 * kWarpgroup);

        Acc256 o;
        #pragma unroll
        for (int i = 0; i < 128; ++i) o.v[i] = 0.0f;

        if constexpr (Wg == 0) {
            const int m0 = 16 * warp + g;
            if (t == 0) {
                reinterpret_cast<float*>(smem + kOScaleOffset)[m0] = 0.0f;
                reinterpret_cast<float*>(smem + kOScaleOffset)[m0 + 8] = 0.0f;
            }
            float m_run[2] = {-INFINITY, -INFINITY};
            float l_run[2] = {0.0f, 0.0f};
            const float qs0 = reinterpret_cast<const float*>(smem + kQScaleOffset)[m0];
            const float qs1 = reinterpret_cast<const float*>(smem + kQScaleOffset)[m0 + 8];
            const int row_bit0 = m0 < R * H ? m0 / H : 16;
            const int row_bit1 = m0 + 8 < R * H ? (m0 + 8) / H : 16;

            auto issue_qkt = [&](int k_stage, wgmma::Accumulator<64>& s) {
                const auto q_desc = BaseFp8::kmajor128(smem + kQOffset);
                const auto k_desc = BaseFp8::kmajor128(smem + kKOffset + k_stage * kKBytes);
                wgmma::fence();
                #pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const auto a = BaseFp8::advance(q_desc, kc * 64 * 128 + ks * 32);
                        const auto bdesc = BaseFp8::advance(k_desc, kc * kBlock * 128 + ks * 32);
                        if (kc == 0 && ks == 0) wgmma::Mma<64>::e4m3<wgmma::Accumulate::overwrite>(a, bdesc, s);
                        else wgmma::Mma<64>::e4m3<wgmma::Accumulate::add>(a, bdesc, s);
                    }
                }
                wgmma::commit_group();
            };

            auto run_softmax_and_store_p = [&](int k_stage, int v_stage, wgmma::Accumulator<64>& s) {
                const auto* mask_bytes = smem + kMaskOffset + k_stage * kBlock;
                const float* ks_stage = reinterpret_cast<const float*>(smem + kKScaleOffset) + k_stage * 64;
                float mx[2] = {-INFINITY, -INFINITY};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned mk_j = *reinterpret_cast<const std::uint16_t*>(mask_bytes + 8 * j + 2 * t);
                    const float2 ksc = *reinterpret_cast<const float2*>(ks_stage + 8 * j + 2 * t);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int hh = q / 2;
                        const bool vis = (mk_j >> (8 * (q & 1) + (hh ? row_bit1 : row_bit0))) & 1u;
                        const float sc = (hh ? qs1 : qs0) * ((q & 1) ? ksc.y : ksc.x);
                        const float sv = vis ? (s.values[4 * j + q] * sc) : -INFINITY;
                        s.values[4 * j + q] = sv;
                        mx[hh] = fmaxf(mx[hh], sv);
                    }
                }
                float* alpha_buf = reinterpret_cast<float*>(smem + kAlphaOffset) + v_stage * 64;
                float* o_scale_smem = reinterpret_cast<float*>(smem + kOScaleOffset);
                float m_use[2];
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
                    const float m_new = fmaxf(m_run[hh], mx[hh]);
                    m_use[hh] = m_new == -INFINITY ? 0.0f : m_new;
                    const float a_soft = fast_exp2(m_run[hh] - m_use[hh]);
                    m_run[hh] = m_new;
                    l_run[hh] *= a_soft;
                    if (t == 0) alpha_buf[m0 + 8 * hh] = o_scale_smem[m0 + 8 * hh] * a_soft;
                }
                float p_amax[2] = {0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 ksc = *reinterpret_cast<const float2*>(ks_stage + 8 * j + 2 * t);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int hh = q / 2;
                        const float pv = fast_exp2(s.values[4 * j + q] - m_use[hh]);
                        l_run[hh] += pv;
                        const float pvs = pv * ((q & 1) ? ksc.y : ksc.x);
                        s.values[4 * j + q] = pvs;
                        p_amax[hh] = fmaxf(p_amax[hh], pvs);
                    }
                }
                float inv_s[2];
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    p_amax[hh] = fmaxf(p_amax[hh], __shfl_xor_sync(0xffffffffu, p_amax[hh], 1));
                    p_amax[hh] = fmaxf(p_amax[hh], __shfl_xor_sync(0xffffffffu, p_amax[hh], 2));
                    const float o_prev = alpha_buf[m0 + 8 * hh];
                    const float s_new = fmaxf(o_prev, p_amax[hh] * (1.0f / 448.0f));
                    const float o_alpha = (s_new > 0.0f) ? (o_prev * __frcp_rn(s_new)) : 1.0f;
                    if (t == 0) {
                        alpha_buf[m0 + 8 * hh] = o_alpha;
                        o_scale_smem[m0 + 8 * hh] = s_new;
                    }
                    inv_s[hh] = (s_new > 0.0f) ? __frcp_rn(s_new) : 0.0f;
                }
                std::uint8_t* p_smem = smem + kPOffset + v_stage * kPBytes;
                const int p_row = m0 + 8 * (t & 1);
                const int p_swz = (p_row >> 1) & 3;
                const int p_rem_t = 2 * (t & 2);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned c0 = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
                        make_float2(s.values[4 * j + 0] * inv_s[0], s.values[4 * j + 1] * inv_s[0]),
                        __NV_SATFINITE, __NV_E4M3));
                    const unsigned c1 = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
                        make_float2(s.values[4 * j + 2] * inv_s[1], s.values[4 * j + 3] * inv_s[1]),
                        __NV_SATFINITE, __NV_E4M3));
                    const unsigned mine = (t & 1) ? c1 : c0;
                    const unsigned other = (t & 1) ? c0 : c1;
                    const unsigned peer = __shfl_xor_sync(0xffffffffu, other, 1);
                    const unsigned w32 = (t & 1) ? (peer | (mine << 16)) : (mine | (peer << 16));
                    const int c16 = j >> 1;
                    const int rem = (j & 1) * 8 + p_rem_t;
                    *reinterpret_cast<unsigned*>(p_smem + p_row * 64 + ((c16 ^ p_swz) << 4) + rem) = w32;
                }
            };

            auto issue_pv_lo = [&](int v_stage) {
                const auto p_desc = BaseFp8::kmajor64(smem + kPOffset + v_stage * kPBytes);
                const std::uint8_t* tile_v = smem + kVOffset + v_stage * kVBytes;
                const auto v_desc0 = BaseFp8::kmajor64(tile_v);
                const auto v_desc1 = BaseFp8::kmajor64(tile_v + 8192);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const auto pd = BaseFp8::advance(p_desc, ks * 32);
                    BaseFp8::wgmma_m64n128k32_ss_e4m3_add(pd, BaseFp8::advance(v_desc0, ks * 32), o.v);
                    BaseFp8::wgmma_m64n128k32_ss_e4m3_add(pd, BaseFp8::advance(v_desc1, ks * 32), o.v + 64);
                }
                wgmma::commit_group();
            };

            // Prologue: block 0 QK^T + Softmax.
            wgmma::Accumulator<64> s;
            wait_phase(full + 0, 0);
            std::uint32_t raw_meta = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
            std::uint32_t blocks = (raw_meta == 0xffffffffu) ? 2u : raw_meta;
            issue_qkt(0, s);
            wgmma::wait_group<0>();
            run_softmax_and_store_p(0, 0, s);
            mbarrier_arrive(empty_k + 0);
            fence_proxy_async_shared();
            named_barrier(kBarPReady0, 2 * kWarpgroup);

            // Pipelined main loop: overlap PV_lo(b) with QK^T(b+1)!
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int vs = static_cast<int>(b & 1u);
                const float* alpha_buf = reinterpret_cast<const float*>(smem + kAlphaOffset) + vs * 64;
                const float a0 = alpha_buf[m0];
                const float a1 = alpha_buf[m0 + 8];
                if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= a0;
                        o.v[4 * jj + 1] *= a0;
                        o.v[4 * jj + 2] *= a1;
                        o.v[4 * jj + 3] *= a1;
                    }
                }
                issue_pv_lo(vs);

                const std::uint32_t nb = b + 1u;
                if (nb < blocks) {
                    const int nks = static_cast<int>(nb % kStagesK);
                    const std::uint32_t nkp = (nb / kStagesK) & 1u;
                    const int nvs = static_cast<int>(nb & 1u);
                    wait_phase(full + nks, nkp);
                    if (nb == 1u) {
                        blocks = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
                    }
                    issue_qkt(nks, s);
                    wgmma::wait_group<0>();
                    run_softmax_and_store_p(nks, nvs, s);
                    mbarrier_arrive(empty_k + nks);
                    fence_proxy_async_shared();
                    named_barrier(nvs == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                } else {
                    wgmma::wait_group<0>();
                }
            }

            const auto* o_scale_smem = reinterpret_cast<const float*>(smem + kOScaleOffset);
            float inv[2];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float l = l_run[hh];
                l += __shfl_xor_sync(0xffffffffu, l, 1);
                l += __shfl_xor_sync(0xffffffffu, l, 2);
                const int m = m0 + 8 * hh;
                inv[hh] = (m_run[hh] == -INFINITY) ? 0.0f : (o_scale_smem[m] * __frcp_rn(l + exp2f(BaseFp8::row_sink2(in, m) - m_run[hh])));
            }
            auto* inv_buf = reinterpret_cast<float*>(smem + kInvOffset);
            if (t == 0) {
                inv_buf[m0] = inv[0];
                inv_buf[m0 + 8] = inv[1];
            }
            bar_arrive(kBarInv, 2 * kWarpgroup);
            const rows::Arguments row_args{args.in, args.out, nullptr, args.unions};
            BaseS16::template epilogue<0>(row_args, grp, smem, o, inv[0], inv[1], warp, g, t);
        } else {
            const int m0 = 16 * warp + g;
            const std::uint32_t smem_base = shared_address(smem);

            auto issue_pv_hi = [&](int v_stage) {
                const auto p_desc = BaseFp8::kmajor64(smem + kPOffset + v_stage * kPBytes);
                const std::uint8_t* tile_v = smem + kVOffset + v_stage * kVBytes;
                const auto v_desc0 = BaseFp8::kmajor64(tile_v + 16384);
                const auto v_desc1 = BaseFp8::kmajor64(tile_v + 24576);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const auto pd = BaseFp8::advance(p_desc, ks * 32);
                    BaseFp8::wgmma_m64n128k32_ss_e4m3_add(pd, BaseFp8::advance(v_desc0, ks * 32), o.v);
                    BaseFp8::wgmma_m64n128k32_ss_e4m3_add(pd, BaseFp8::advance(v_desc1, ks * 32), o.v + 64);
                }
                wgmma::commit_group();
            };

            // Prologue: transpose K[0] -> V[0].
            wait_phase(full + 0, 0);
            std::uint32_t raw_meta = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
            std::uint32_t blocks = (raw_meta == 0xffffffffu) ? 2u : raw_meta;
            BaseFp8::transpose_k_to_v_wg1(smem_base + kKOffset, smem_base + kVOffset, warp, lane);
            mbarrier_arrive(empty_k + 0);
            fence_proxy_async_shared();
            named_barrier(kBarPReady0, 2 * kWarpgroup);

            // Pipelined main loop: overlap PV_hi(b) with transpose_k_to_v(b+1)!
            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int vs = static_cast<int>(b & 1u);
                const float* alpha_buf = reinterpret_cast<const float*>(smem + kAlphaOffset) + vs * 64;
                const float a0 = alpha_buf[m0];
                const float a1 = alpha_buf[m0 + 8];
                if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= a0;
                        o.v[4 * jj + 1] *= a0;
                        o.v[4 * jj + 2] *= a1;
                        o.v[4 * jj + 3] *= a1;
                    }
                }
                issue_pv_hi(vs);

                const std::uint32_t nb = b + 1u;
                if (nb < blocks) {
                    const int nks = static_cast<int>(nb % kStagesK);
                    const std::uint32_t nkp = (nb / kStagesK) & 1u;
                    const int nvs = static_cast<int>(nb & 1u);
                    wait_phase(full + nks, nkp);
                    if (nb == 1u) {
                        blocks = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
                    }
                    BaseFp8::transpose_k_to_v_wg1(
                        smem_base + kKOffset + static_cast<std::uint32_t>(nks * kKBytes),
                        smem_base + kVOffset + static_cast<std::uint32_t>(nvs * kVBytes),
                        warp, lane);
                    wgmma::wait_group<0>();
                    mbarrier_arrive(empty_k + nks);
                    fence_proxy_async_shared();
                    named_barrier(nvs == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                } else {
                    wgmma::wait_group<0>();
                }
            }

            named_barrier(kBarInv, 2 * kWarpgroup);
            const auto* inv_buf = reinterpret_cast<const float*>(smem + kInvOffset);
            const rows::Arguments row_args{args.in, args.out, nullptr, args.unions};
            BaseS16::template epilogue<1>(row_args, grp, smem, o, inv_buf[m0], inv_buf[m0 + 8], warp, g, t);
        }
    }

    __device__ __forceinline__ static void run(const ShadowArguments& args, std::uint32_t cap) {
        extern __shared__ unsigned char raw_shared[];
        std::uint8_t* smem = raw_shared + ((1024u - (shared_address(raw_shared) & 1023u)) & 1023u);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty_k = full + kStagesK;
        const auto& in = args.in;

        wait_prerequisite_grid();
        Group grp;
        if (!find_group<R, true>(in, blockIdx.x, grp, cap)) {
            allow_dependent_grid();
            return;
        }
        if (in.swa_current[grp.request].ring.block.data == nullptr &&
            in.swa_history[grp.request].ring.block.data == nullptr &&
            !request_has_long_kv(in, grp.request)) {
            allow_dependent_grid();
            zero_ctx_rows<H, kThreads>(args.out, grp.row0, grp.rows, 0, H, threadIdx.x);
            return;
        }

        if (threadIdx.x == 0) {
            if constexpr (DenseCausal) {
                if (args.has_tma_map) prefetch_tensor_map(&args.shadow_map);
            }
            #pragma unroll
            for (int s = 0; s < kStagesK; ++s) {
                mbarrier_init(full + s, kProducerThreads);
                mbarrier_init(empty_k + s, 2 * kWarpgroup);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x >= 2 * kWarpgroup) {
            set_max_registers_dec<kProducerRegisters>();
            producer(args, grp, smem);
            return;
        }
        if (threadIdx.x < kWarpgroup) {
            set_max_registers_inc<kWg0Registers>();
            consumer<0>(args, grp, smem);
            set_max_registers_dec<kProducerRegisters>();
        } else {
            set_max_registers_inc<kWg1Registers>();
            consumer<1>(args, grp, smem);
            set_max_registers_dec<kProducerRegisters>();
        }
    }
};

// ============================================================================
// Kernel 2: DenseCausalBm64Fp8Shadow<Heads>
// BM=64 consecutive query rows x 1 head per CTA (grid = [num_m64_tiles, Heads])
// for short-context dense causal batches (16x512, 8x1K) where Indexer is bypassed.
// Uses 1-thread 2D TMA (CU_TENSOR_MAP_SWIZZLE_128B) for Long KV, 3-stage K pipeline,
// overlapped PV / QK^T & transpose, and register-computed exact causal masking.
// ============================================================================
template <int Heads>
struct DenseCausalBm64Fp8Shadow {
    static constexpr int H = Heads;
    static constexpr int kCtxHeads = Heads;
    static constexpr int kBM = 64;
    static constexpr int kBlock = 64;
    static constexpr int kStagesK = 3;
    static constexpr int kProducerWgs = 1;
    static constexpr int kProducerThreads = kProducerWgs * kWarpgroup;  // 128
    static constexpr int kThreads = (2 + kProducerWgs) * kWarpgroup;    // 384

    static constexpr int kQOffset = 0;                                         // 32 KiB
    static constexpr int kQBytes = 64 * kDim;                                  // 32 KiB
    static constexpr int kKBytes = kBlock * kDim;                              // 32 KiB per stage
    static constexpr int kKOffset = kQOffset + kQBytes;                        // 3 stages = 96 KiB
    static constexpr int kVBytes = kDim * kBlock;                              // 32 KiB per stage
    static constexpr int kVOffset = kKOffset + kStagesK * kKBytes;             // 2 stages = 64 KiB
    static constexpr int kPBytes = 64 * kBlock;                                // 4 KiB per stage
    static constexpr int kPOffset = kVOffset + 2 * kVBytes;                    // 2 stages = 8 KiB
    static constexpr int kAlphaOffset = kPOffset + 2 * kPBytes;                // 2 x 64 floats = 512 B
    static constexpr int kInvOffset = kAlphaOffset + 2 * 64 * 4;               // 64 floats = 256 B
    static constexpr int kOScaleOffset = kInvOffset + 64 * 4;                  // 64 floats = 256 B
    static constexpr int kQScaleOffset = kOScaleOffset + 64 * 4;               // 64 floats = 256 B
    static constexpr int kKScaleOffset = kQScaleOffset + 64 * 4;               // 3 x 64 floats = 768 B
    static constexpr int kKeyPosOffset = kKScaleOffset + kStagesK * 64 * 4;    // 3 x 64 uint32 = 768 B
    static constexpr int kStageKindOffset = kKeyPosOffset + kStagesK * 64 * 4; // 16 B (is_long[3])
    static constexpr int kMetaOffset = kStageKindOffset + 16;                  // 16 B (blocks, nu)
    static constexpr int kBarrierOffset = (kMetaOffset + 16 + 15) & ~15;       // full[3], empty_k[3] = 48 B
    static constexpr int kSharedBytes = kBarrierOffset + 1024;
    static_assert(kSharedBytes <= 227 * 1024);

    static constexpr int kBarPReady0 = 1;
    static constexpr int kBarPReady1 = 2;
    static constexpr int kBarConsumers = 5;
    static constexpr int kBarProducer = 6;
    static constexpr int kBarInv = 7;
    static constexpr int kBarEpi0 = 8;
    static constexpr int kBarEpi1 = 9;

    static constexpr int kWg0Registers = 208;
    static constexpr int kWg1Registers = 192;
    static constexpr int kProducerRegisters = 96;

    using BaseFp8 = RowsFp8Qk<Heads, 1, LongCodecId::b1, CtxForm::bf16_raw>;
    using Acc256 = mma::Acc<256>;

    __device__ __forceinline__ static void load_q_bm64_fp8(
        const SparseMlaInputs& in, const Group& grp, int head, std::uint8_t* q_smem, float* q_scale, int ct) {
        const int warp = ct >> 5;  // 0..7
        const int lane = ct & 31;  // 0..31 -> 16 channels/lane
        constexpr float kScale2 = kSoftmaxScale * kLog2e;
        uint4 raw0[8], raw1[8];
        #pragma unroll
        for (int r_loc = 0; r_loc < 8; ++r_loc) {
            const int m = warp * 8 + r_loc;
            if (m < static_cast<int>(grp.rows)) {
                const auto* q = in.q.row(grp.row0 + m) + head * kDim + 16 * lane;
                raw0[r_loc] = *reinterpret_cast<const uint4*>(q);
                raw1[r_loc] = *reinterpret_cast<const uint4*>(q + 8);
            } else {
                raw0[r_loc] = make_uint4(0u, 0u, 0u, 0u);
                raw1[r_loc] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int r_loc = 0; r_loc < 8; ++r_loc) {
            const int m = warp * 8 + r_loc;
            const std::uint32_t w[8] = {
                raw0[r_loc].x, raw0[r_loc].y, raw0[r_loc].z, raw0[r_loc].w,
                raw1[r_loc].x, raw1[r_loc].y, raw1[r_loc].z, raw1[r_loc].w};
            unsigned mx2 = w[0] & 0x7fff7fffu;
            #pragma unroll
            for (int k = 1; k < 8; ++k) {
                const unsigned ak = w[k] & 0x7fff7fffu;
                asm("max.bf16x2 %0, %1, %2;" : "=r"(mx2) : "r"(mx2), "r"(ak));
            }
            float amax = fmaxf(__uint_as_float(mx2 << 16), __uint_as_float(mx2 & 0xffff0000u));
            amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(amax)));
            if (lane == 0) {
                q_scale[m] = (amax > 0.0f) ? (amax * (kScale2 / 448.0f)) : 0.0f;
            }
            uint4 q_fp8 = make_uint4(0u, 0u, 0u, 0u);
            if (amax > 0.0f) {
                const float inv = 448.0f / amax;
                auto pack4 = [&](std::uint32_t a, std::uint32_t b) __attribute__((always_inline)) -> std::uint32_t {
                    const __nv_fp8x2_storage_t c0 = __nv_cvt_float2_to_fp8x2(
                        make_float2(__fmul_rn(__uint_as_float(a << 16), inv),
                                    __fmul_rn(__uint_as_float(a & 0xffff0000u), inv)),
                        __NV_SATFINITE, __NV_E4M3);
                    const __nv_fp8x2_storage_t c1 = __nv_cvt_float2_to_fp8x2(
                        make_float2(__fmul_rn(__uint_as_float(b << 16), inv),
                                    __fmul_rn(__uint_as_float(b & 0xffff0000u), inv)),
                        __NV_SATFINITE, __NV_E4M3);
                    return static_cast<std::uint32_t>(c0) | (static_cast<std::uint32_t>(c1) << 16);
                };
                q_fp8.x = pack4(w[0], w[1]);
                q_fp8.y = pack4(w[2], w[3]);
                q_fp8.z = pack4(w[4], w[5]);
                q_fp8.w = pack4(w[6], w[7]);
            }
            *reinterpret_cast<uint4*>(q_smem + BaseFp8::fp8_unit_offset(m, lane, 64)) = q_fp8;
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void epilogue_bm64(
        const ShadowArguments& args, const Group& grp, int head,
        std::uint8_t* smem, const Acc256& o, float inv0, float inv1, int warp, int g, int t) {
        const auto& in = args.in;
        constexpr std::size_t width = static_cast<std::size_t>(H) * kDim;
        auto* epi_smem = smem + kQOffset + Wg * (64 * 256 * 2);
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * warp + g + 8 * hh;
            const bool valid = m < static_cast<int>(grp.rows);
            const float inv = hh ? inv1 : inv0;
            if (!valid) continue;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = 4 * q + jj;
                    unsigned packed;
                    if constexpr (Wg == 1) {
                        const int d = 256 + 8 * j + 2 * t;
                        if (d >= kRopeBegin) {
                            const float* rope = in.rope.row(grp.position0 + m);
                            const float x = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh] * inv));
                            const float y = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh + 1] * inv));
                            const int pair = (d - kRopeBegin) / 2;
                            const float c = __ldg(rope + pair);
                            const float sn = __ldg(rope + kRopePairs + pair);
                            packed = pack_bf162(fmaf(y, sn, x * c), fmaf(-x, sn, y * c));
                        } else {
                            packed = pack_bf162(o.v[4 * j + 2 * hh] * inv, o.v[4 * j + 2 * hh + 1] * inv);
                        }
                    } else {
                        packed = pack_bf162(o.v[4 * j + 2 * hh] * inv, o.v[4 * j + 2 * hh + 1] * inv);
                    }
                    const int swiz_u = j ^ (m & 31);
                    *reinterpret_cast<unsigned*>(epi_smem + (m * 512) + (swiz_u << 4) + (t << 2)) = packed;
                }
            }
        }
        named_barrier(Wg == 0 ? kBarEpi0 : kBarEpi1, kWarpgroup);
        const int lane = (g << 2) + t;
        const std::uint32_t head_base = static_cast<std::uint32_t>(head) * kDim + 256u * Wg;
        if (args.out.fp8_blk128) {
            const bool write_bf16 = (args.out.ctx_bf16.data != nullptr);
            #pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                const int m = warp * 16 + r;
                if (m >= static_cast<int>(grp.rows)) break;
                const std::uint32_t row = grp.row0 + static_cast<std::uint32_t>(m);
                const int swiz_u = lane ^ (m & 31);
                const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
                if (write_bf16) {
                    reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + head_base)[lane] = v;
                }
                quant_store_k128_from_bf16_u4(
                    v, args.out, row, width, head_base + static_cast<std::uint32_t>(lane) * 8u, lane);
            }
            return;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int m = warp * 16 + r;
            if (m >= static_cast<int>(grp.rows)) break;
            const std::uint32_t row = grp.row0 + static_cast<std::uint32_t>(m);
            const int swiz_u = lane ^ (m & 31);
            const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
            reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + head_base)[lane] = v;
        }
    }

    __device__ __forceinline__ static void producer(const ShadowArguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const auto& sh = args.shadow;
        const int pt = threadIdx.x - 2 * kWarpgroup;
        const int warp = pt >> 5;
        const int lane = pt & 31;
        const std::uint32_t smem_base = shared_address(smem);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty_k = full + kStagesK;
        auto* meta = reinterpret_cast<std::uint32_t*>(smem + kMetaOffset);
        auto* k_scale = reinterpret_cast<float*>(smem + kKScaleOffset);
        auto* k_pos = reinterpret_cast<std::uint32_t*>(smem + kKeyPosOffset);
        auto* st_kind = smem + kStageKindOffset;

        // Compute SWA union bounds for 64 consecutive rows [grp.position0 .. grp.position0 + grp.rows - 1].
        const auto& hist_view = in.swa_history[grp.request];
        const bool has_hist = (hist_view.ring.block.data != nullptr);
        const bool has_cur = (in.swa_current[grp.request].ring.block.data != nullptr);
        auto clamp_swa = [&](SwaKeys k) {
            if (!has_hist) k.history_begin = k.history_end = 0u;
            if (!has_cur) k.current_begin = k.current_end = 0u;
            return k;
        };
        const SwaKeys k0 = clamp_swa(swa_keys(in.mode, grp.position0, grp.span, hist_view.history));
        const SwaKeys kl = clamp_swa(swa_keys(in.mode, grp.position0 + grp.rows - 1u, grp.span, hist_view.history));
        const std::uint32_t hb = k0.history_begin;
        const std::uint32_t he = k0.history_end > hb ? k0.history_end : hb;
        const std::uint32_t cb = k0.current_begin;
        const std::uint32_t ce = kl.current_end > cb ? kl.current_end : cb;
        const std::uint32_t su_hist = he - hb;
        const std::uint32_t ns = su_hist + (ce - cb);

        const std::uint32_t req_off = sh.req_offsets[grp.request];
        const std::uint32_t req_len = sh.req_lens[grp.request];
        const std::uint32_t cr = (in.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
        std::uint32_t nu = (in.long_kv != SparseMlaLongKv::none && req_len > 0u)
            ? ((grp.position0 + grp.rows) / cr)
            : 0u;
        if (nu > static_cast<std::uint32_t>(kSparseMlaTopK)) nu = kSparseMlaTopK;
        if (nu > req_len) nu = req_len;

        const std::uint32_t swa_blocks = (ns + kBlock - 1u) / kBlock;
        const std::uint32_t long_blocks = (nu + kBlock - 1u) / kBlock;
        const std::uint32_t blocks = (swa_blocks + long_blocks == 0u) ? 1u : (swa_blocks + long_blocks);
        if (pt == 0) {
            meta[0] = blocks;
            meta[1] = nu;
        }

        for (std::uint32_t b = 0; b < blocks; ++b) {
            const int stage = static_cast<int>(b % kStagesK);
            if (b >= kStagesK) {
                wait_phase(empty_k + stage, ((b / kStagesK) - 1u) & 1u);
            }
            const std::uint32_t k_stage_base = smem_base + kKOffset + static_cast<std::uint32_t>(stage * kKBytes);
            float* k_scale_stage = k_scale + stage * 64;
            std::uint32_t* k_pos_stage = k_pos + stage * 64;

            if (b < swa_blocks) {
                if (pt == 0) st_kind[stage] = 0u;
                const std::uint32_t base_s = b * kBlock;
                #pragma unroll 1
                for (int k_loc = 0; k_loc < 16; ++k_loc) {
                    const int u_idx = warp * 16 + k_loc;
                    const std::uint32_t s_idx = base_s + static_cast<std::uint32_t>(u_idx);
                    const std::uint32_t k_addr =
                        k_stage_base + static_cast<std::uint32_t>(
                            (lane >> 3) * (kBlock * 128) + u_idx * 128 + (((lane & 7) ^ (u_idx & 7)) << 4));
                    if (s_idx < ns) {
                        std::uint32_t q_pos = 0u;
                        const std::uint8_t* data = nullptr;
                        const std::uint8_t* scales = nullptr;
                        if (s_idx < su_hist) {
                            q_pos = hb + s_idx;
                            const auto ring = hist_view.ring;
                            const auto row = ring.row(ring.layout.slot_for_position(q_pos));
                            data = row.data;
                            scales = row.scales;
                        } else {
                            q_pos = cb + (s_idx - su_hist);
                            const auto ring = in.swa_current[grp.request].ring;
                            const auto row = ring.row(ring.layout.slot_for_position(q_pos));
                            data = row.data;
                            scales = row.scales;
                        }
                        const uint4 rx = *(reinterpret_cast<const uint4*>(data) + lane);
                        const unsigned re = scales[lane >> 1];
                        unsigned k_out[4];
                        float ks = 0.0f;
                        BaseFp8::quant_swa_to_fp8(rx, re, k_out, ks);
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                                     :: "r"(k_addr), "r"(k_out[0]), "r"(k_out[1]), "r"(k_out[2]), "r"(k_out[3]) : "memory");
                        if (lane == 0) {
                            k_scale_stage[u_idx] = ks;
                            k_pos_stage[u_idx] = q_pos;
                        }
                    } else {
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                                     :: "r"(k_addr), "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
                        if (lane == 0) {
                            k_scale_stage[u_idx] = 0.0f;
                            k_pos_stage[u_idx] = 0xffffffffu;
                        }
                    }
                }
                fence_proxy_async_shared();
                mbarrier_arrive(full + stage);
            } else if (long_blocks > 0u) {
                const std::uint32_t bl = b - swa_blocks;
                const std::uint32_t c_base = bl * kBlock;
                if (pt == 0) st_kind[stage] = 1u;
                if (pt < kBlock) {
                    const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(pt);
                    k_pos_stage[pt] = (c_pos < nu) ? c_pos : 0xffffffffu;
                }
                if (args.has_tma_map && (req_off + c_base + kBlock <= sh.total_rows)) {
                    if (pt == 0) {
                        constexpr std::uint32_t kTx = static_cast<std::uint32_t>(kKBytes + kBlock * sizeof(float));
                        mbarrier_arrive_expect_tx_shadow(full + stage, kTx);
                        const int flat_row0 = static_cast<int>(req_off + c_base);
                        std::uint8_t* k_ptr = smem + kKOffset + stage * kKBytes;
                        #pragma unroll
                        for (int plane = 0; plane < 4; ++plane) {
                            tma_load_2d_cta_shadow(
                                k_ptr + plane * (kBlock * 128), &args.shadow_map, full + stage,
                                plane * 128, flat_row0);
                        }
                        tma_bulk_1d_cta_shadow(
                            k_scale_stage, sh.scales + flat_row0,
                            static_cast<std::uint32_t>(kBlock * sizeof(float)), full + stage);
                    } else {
                        mbarrier_arrive(full + stage);
                    }
                } else {
                    #pragma unroll 1
                    for (int k_loc = 0; k_loc < 16; ++k_loc) {
                        const int u_idx = warp * 16 + k_loc;
                        const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(u_idx);
                        const std::uint32_t k_addr =
                            k_stage_base + static_cast<std::uint32_t>(
                                (lane >> 3) * (kBlock * 128) + u_idx * 128 + (((lane & 7) ^ (u_idx & 7)) << 4));
                        if (c_pos < nu) {
                            const std::uint32_t flat_row = req_off + c_pos;
                            cp_async16_raw(
                                k_addr,
                                sh.kv + static_cast<std::size_t>(flat_row) * kDim + static_cast<std::size_t>(lane) * 16u);
                            if (lane == 0) k_scale_stage[u_idx] = sh.scales[flat_row];
                        } else {
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                                         :: "r"(k_addr), "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
                            if (lane == 0) k_scale_stage[u_idx] = 0.0f;
                        }
                    }
                    fence_proxy_async_shared();
                    cp_async_mbarrier_arrive_cta(full + stage);
                }
            } else {
                if (pt == 0) st_kind[stage] = 0u;
                #pragma unroll 1
                for (int k_loc = 0; k_loc < 16; ++k_loc) {
                    const int u_idx = warp * 16 + k_loc;
                    const std::uint32_t k_addr =
                        k_stage_base + static_cast<std::uint32_t>(
                            (lane >> 3) * (kBlock * 128) + u_idx * 128 + (((lane & 7) ^ (u_idx & 7)) << 4));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                                 :: "r"(k_addr), "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
                    if (lane == 0) {
                        k_scale_stage[u_idx] = 0.0f;
                        k_pos_stage[u_idx] = 0xffffffffu;
                    }
                }
                fence_proxy_async_shared();
                mbarrier_arrive(full + stage);
            }
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void consumer(const ShadowArguments& args, const Group& grp, int head, std::uint8_t* smem) {
        const auto& in = args.in;
        const int ct = threadIdx.x;
        const int wt = ct % kWarpgroup;
        const int warp = wt / 32;
        const int lane = wt % 32;
        const int g = lane / 4;
        const int t = lane % 4;
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty_k = full + kStagesK;

        allow_dependent_grid();
        load_q_bm64_fp8(in, grp, head, smem + kQOffset, reinterpret_cast<float*>(smem + kQScaleOffset), ct);
        fence_proxy_async_shared();
        named_barrier(kBarConsumers, 2 * kWarpgroup);

        Acc256 o;
        #pragma unroll
        for (int i = 0; i < 128; ++i) o.v[i] = 0.0f;

        if constexpr (Wg == 0) {
            const int m0 = 16 * warp + g;
            const int m1 = m0 + 8;
            if (t == 0) {
                reinterpret_cast<float*>(smem + kOScaleOffset)[m0] = 0.0f;
                reinterpret_cast<float*>(smem + kOScaleOffset)[m1] = 0.0f;
            }
            float m_run[2] = {-INFINITY, -INFINITY};
            float l_run[2] = {0.0f, 0.0f};
            const float qs0 = reinterpret_cast<const float*>(smem + kQScaleOffset)[m0];
            const float qs1 = reinterpret_cast<const float*>(smem + kQScaleOffset)[m1];
            const bool v0 = (m0 < static_cast<int>(grp.rows));
            const bool v1 = (m1 < static_cast<int>(grp.rows));
            const std::uint32_t p0 = grp.position0 + static_cast<std::uint32_t>(m0);
            const std::uint32_t p1 = grp.position0 + static_cast<std::uint32_t>(m1);
            const std::uint32_t cr = (in.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
            const std::uint32_t lim0 = v0 ? min_u32((p0 + 1u) / cr, kSparseMlaTopK) : 0u;
            const std::uint32_t lim1 = v1 ? min_u32((p1 + 1u) / cr, kSparseMlaTopK) : 0u;
            const std::uint32_t swa_lo0 = (p0 >= kSparseMlaWindow) ? (p0 - (kSparseMlaWindow - 1u)) : 0u;
            const std::uint32_t swa_lo1 = (p1 >= kSparseMlaWindow) ? (p1 - (kSparseMlaWindow - 1u)) : 0u;

            auto issue_qkt = [&](int k_stage, wgmma::Accumulator<64>& s) {
                const auto q_desc = BaseFp8::kmajor128(smem + kQOffset);
                const auto k_desc = BaseFp8::kmajor128(smem + kKOffset + k_stage * kKBytes);
                wgmma::fence();
                #pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const auto a = BaseFp8::advance(q_desc, kc * 64 * 128 + ks * 32);
                        const auto bdesc = BaseFp8::advance(k_desc, kc * kBlock * 128 + ks * 32);
                        if (kc == 0 && ks == 0) wgmma::Mma<64>::e4m3<wgmma::Accumulate::overwrite>(a, bdesc, s);
                        else wgmma::Mma<64>::e4m3<wgmma::Accumulate::add>(a, bdesc, s);
                    }
                }
                wgmma::commit_group();
            };

            auto run_softmax_and_store_p = [&](int k_stage, int v_stage, wgmma::Accumulator<64>& s) {
                const bool is_long = (smem[kStageKindOffset + k_stage] != 0u);
                const auto* k_pos_stage = reinterpret_cast<const std::uint32_t*>(smem + kKeyPosOffset) + k_stage * 64;
                const float* ks_stage = reinterpret_cast<const float*>(smem + kKScaleOffset) + k_stage * 64;
                float mx[2] = {-INFINITY, -INFINITY};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint2 kp = *reinterpret_cast<const uint2*>(k_pos_stage + 8 * j + 2 * t);
                    const float2 ksc = *reinterpret_cast<const float2*>(ks_stage + 8 * j + 2 * t);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int hh = q / 2;
                        const std::uint32_t kpos = (q & 1) ? kp.y : kp.x;
                        bool vis = false;
                        if (kpos != 0xffffffffu) {
                            if (is_long) {
                                vis = kpos < (hh ? lim1 : lim0);
                            } else {
                                vis = (hh ? v1 : v0) && (kpos >= (hh ? swa_lo1 : swa_lo0)) && (kpos <= (hh ? p1 : p0));
                            }
                        }
                        const float sc = (hh ? qs1 : qs0) * ((q & 1) ? ksc.y : ksc.x);
                        const float sv = vis ? (s.values[4 * j + q] * sc) : -INFINITY;
                        s.values[4 * j + q] = sv;
                        mx[hh] = fmaxf(mx[hh], sv);
                    }
                }
                float* alpha_buf = reinterpret_cast<float*>(smem + kAlphaOffset) + v_stage * 64;
                float* o_scale_smem = reinterpret_cast<float*>(smem + kOScaleOffset);
                float m_use[2];
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
                    const float m_new = fmaxf(m_run[hh], mx[hh]);
                    m_use[hh] = m_new == -INFINITY ? 0.0f : m_new;
                    const float a_soft = fast_exp2(m_run[hh] - m_use[hh]);
                    m_run[hh] = m_new;
                    l_run[hh] *= a_soft;
                    if (t == 0) alpha_buf[m0 + 8 * hh] = o_scale_smem[m0 + 8 * hh] * a_soft;
                }
                float p_amax[2] = {0.0f, 0.0f};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 ksc = *reinterpret_cast<const float2*>(ks_stage + 8 * j + 2 * t);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int hh = q / 2;
                        const float pv = fast_exp2(s.values[4 * j + q] - m_use[hh]);
                        l_run[hh] += pv;
                        const float pvs = pv * ((q & 1) ? ksc.y : ksc.x);
                        s.values[4 * j + q] = pvs;
                        p_amax[hh] = fmaxf(p_amax[hh], pvs);
                    }
                }
                float inv_s[2];
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    p_amax[hh] = fmaxf(p_amax[hh], __shfl_xor_sync(0xffffffffu, p_amax[hh], 1));
                    p_amax[hh] = fmaxf(p_amax[hh], __shfl_xor_sync(0xffffffffu, p_amax[hh], 2));
                    const float o_prev = alpha_buf[m0 + 8 * hh];
                    const float s_new = fmaxf(o_prev, p_amax[hh] * (1.0f / 448.0f));
                    const float o_alpha = (s_new > 0.0f) ? (o_prev * __frcp_rn(s_new)) : 1.0f;
                    if (t == 0) {
                        alpha_buf[m0 + 8 * hh] = o_alpha;
                        o_scale_smem[m0 + 8 * hh] = s_new;
                    }
                    inv_s[hh] = (s_new > 0.0f) ? __frcp_rn(s_new) : 0.0f;
                }
                std::uint8_t* p_smem = smem + kPOffset + v_stage * kPBytes;
                const int p_row = m0 + 8 * (t & 1);
                const int p_swz = (p_row >> 1) & 3;
                const int p_rem_t = 2 * (t & 2);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned c0 = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
                        make_float2(s.values[4 * j + 0] * inv_s[0], s.values[4 * j + 1] * inv_s[0]),
                        __NV_SATFINITE, __NV_E4M3));
                    const unsigned c1 = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
                        make_float2(s.values[4 * j + 2] * inv_s[1], s.values[4 * j + 3] * inv_s[1]),
                        __NV_SATFINITE, __NV_E4M3));
                    const unsigned mine = (t & 1) ? c1 : c0;
                    const unsigned other = (t & 1) ? c0 : c1;
                    const unsigned peer = __shfl_xor_sync(0xffffffffu, other, 1);
                    const unsigned w32 = (t & 1) ? (peer | (mine << 16)) : (mine | (peer << 16));
                    const int c16 = j >> 1;
                    const int rem = (j & 1) * 8 + p_rem_t;
                    *reinterpret_cast<unsigned*>(p_smem + p_row * 64 + ((c16 ^ p_swz) << 4) + rem) = w32;
                }
            };

            auto issue_pv_lo = [&](int v_stage) {
                const auto p_desc = BaseFp8::kmajor64(smem + kPOffset + v_stage * kPBytes);
                const std::uint8_t* tile_v = smem + kVOffset + v_stage * kVBytes;
                const auto v_desc0 = BaseFp8::kmajor64(tile_v);
                const auto v_desc1 = BaseFp8::kmajor64(tile_v + 8192);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const auto pd = BaseFp8::advance(p_desc, ks * 32);
                    BaseFp8::wgmma_m64n128k32_ss_e4m3_add(pd, BaseFp8::advance(v_desc0, ks * 32), o.v);
                    BaseFp8::wgmma_m64n128k32_ss_e4m3_add(pd, BaseFp8::advance(v_desc1, ks * 32), o.v + 64);
                }
                wgmma::commit_group();
            };

            wgmma::Accumulator<64> s;
            wait_phase(full + 0, 0);
            const std::uint32_t blocks = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
            issue_qkt(0, s);
            wgmma::wait_group<0>();
            run_softmax_and_store_p(0, 0, s);
            mbarrier_arrive(empty_k + 0);
            fence_proxy_async_shared();
            named_barrier(kBarPReady0, 2 * kWarpgroup);

            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int vs = static_cast<int>(b & 1u);
                const float* alpha_buf = reinterpret_cast<const float*>(smem + kAlphaOffset) + vs * 64;
                const float a0 = alpha_buf[m0];
                const float a1 = alpha_buf[m1];
                if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= a0;
                        o.v[4 * jj + 1] *= a0;
                        o.v[4 * jj + 2] *= a1;
                        o.v[4 * jj + 3] *= a1;
                    }
                }
                issue_pv_lo(vs);

                const std::uint32_t nb = b + 1u;
                if (nb < blocks) {
                    const int nks = static_cast<int>(nb % kStagesK);
                    const std::uint32_t nkp = (nb / kStagesK) & 1u;
                    const int nvs = static_cast<int>(nb & 1u);
                    wait_phase(full + nks, nkp);
                    issue_qkt(nks, s);
                    wgmma::wait_group<0>();
                    run_softmax_and_store_p(nks, nvs, s);
                    mbarrier_arrive(empty_k + nks);
                    fence_proxy_async_shared();
                    named_barrier(nvs == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                } else {
                    wgmma::wait_group<0>();
                }
            }

            const float sink2 = in.sink[head] * kLog2e;
            const auto* o_scale_smem = reinterpret_cast<const float*>(smem + kOScaleOffset);
            float inv[2];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float l = l_run[hh];
                l += __shfl_xor_sync(0xffffffffu, l, 1);
                l += __shfl_xor_sync(0xffffffffu, l, 2);
                const int m = m0 + 8 * hh;
                inv[hh] = (m_run[hh] == -INFINITY) ? 0.0f : (o_scale_smem[m] * __frcp_rn(l + exp2f(sink2 - m_run[hh])));
            }
            auto* inv_buf = reinterpret_cast<float*>(smem + kInvOffset);
            if (t == 0) {
                inv_buf[m0] = inv[0];
                inv_buf[m1] = inv[1];
            }
            bar_arrive(kBarInv, 2 * kWarpgroup);
            epilogue_bm64<0>(args, grp, head, smem, o, inv[0], inv[1], warp, g, t);
        } else {
            const int m0 = 16 * warp + g;
            const int m1 = m0 + 8;
            const std::uint32_t smem_base = shared_address(smem);

            auto issue_pv_hi = [&](int v_stage) {
                const auto p_desc = BaseFp8::kmajor64(smem + kPOffset + v_stage * kPBytes);
                const std::uint8_t* tile_v = smem + kVOffset + v_stage * kVBytes;
                const auto v_desc0 = BaseFp8::kmajor64(tile_v + 16384);
                const auto v_desc1 = BaseFp8::kmajor64(tile_v + 24576);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const auto pd = BaseFp8::advance(p_desc, ks * 32);
                    BaseFp8::wgmma_m64n128k32_ss_e4m3_add(pd, BaseFp8::advance(v_desc0, ks * 32), o.v);
                    BaseFp8::wgmma_m64n128k32_ss_e4m3_add(pd, BaseFp8::advance(v_desc1, ks * 32), o.v + 64);
                }
                wgmma::commit_group();
            };

            wait_phase(full + 0, 0);
            const std::uint32_t blocks = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];
            BaseFp8::transpose_k_to_v_wg1(smem_base + kKOffset, smem_base + kVOffset, warp, lane);
            mbarrier_arrive(empty_k + 0);
            fence_proxy_async_shared();
            named_barrier(kBarPReady0, 2 * kWarpgroup);

            for (std::uint32_t b = 0; b < blocks; ++b) {
                const int vs = static_cast<int>(b & 1u);
                const float* alpha_buf = reinterpret_cast<const float*>(smem + kAlphaOffset) + vs * 64;
                const float a0 = alpha_buf[m0];
                const float a1 = alpha_buf[m1];
                if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= a0;
                        o.v[4 * jj + 1] *= a0;
                        o.v[4 * jj + 2] *= a1;
                        o.v[4 * jj + 3] *= a1;
                    }
                }
                issue_pv_hi(vs);

                const std::uint32_t nb = b + 1u;
                if (nb < blocks) {
                    const int nks = static_cast<int>(nb % kStagesK);
                    const std::uint32_t nkp = (nb / kStagesK) & 1u;
                    const int nvs = static_cast<int>(nb & 1u);
                    wait_phase(full + nks, nkp);
                    BaseFp8::transpose_k_to_v_wg1(
                        smem_base + kKOffset + static_cast<std::uint32_t>(nks * kKBytes),
                        smem_base + kVOffset + static_cast<std::uint32_t>(nvs * kVBytes),
                        warp, lane);
                    wgmma::wait_group<0>();
                    mbarrier_arrive(empty_k + nks);
                    fence_proxy_async_shared();
                    named_barrier(nvs == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                } else {
                    wgmma::wait_group<0>();
                }
            }

            named_barrier(kBarInv, 2 * kWarpgroup);
            const auto* inv_buf = reinterpret_cast<const float*>(smem + kInvOffset);
            epilogue_bm64<1>(args, grp, head, smem, o, inv_buf[m0], inv_buf[m1], warp, g, t);
        }
    }

    __device__ __forceinline__ static void run(const ShadowArguments& args, std::uint32_t cap) {
        extern __shared__ unsigned char raw_shared[];
        std::uint8_t* smem = raw_shared + ((1024u - (shared_address(raw_shared) & 1023u)) & 1023u);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty_k = full + kStagesK;
        const auto& in = args.in;
        const int head = static_cast<int>(blockIdx.y);

        wait_prerequisite_grid();
        Group grp;
        if (!find_group<kBM, true>(in, blockIdx.x, grp, cap)) {
            allow_dependent_grid();
            return;
        }
        if (in.swa_current[grp.request].ring.block.data == nullptr &&
            in.swa_history[grp.request].ring.block.data == nullptr &&
            !request_has_long_kv(in, grp.request)) {
            allow_dependent_grid();
            zero_ctx_rows<H, kThreads>(args.out, grp.row0, grp.rows, head, 1, threadIdx.x);
            return;
        }

        if (threadIdx.x == 0) {
            if (args.has_tma_map) prefetch_tensor_map(&args.shadow_map);
            #pragma unroll
            for (int s = 0; s < kStagesK; ++s) {
                mbarrier_init(full + s, kProducerThreads);
                mbarrier_init(empty_k + s, 2 * kWarpgroup);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x >= 2 * kWarpgroup) {
            set_max_registers_dec<kProducerRegisters>();
            producer(args, grp, smem);
            return;
        }
        if (threadIdx.x < kWarpgroup) {
            set_max_registers_inc<kWg0Registers>();
            consumer<0>(args, grp, head, smem);
            set_max_registers_dec<kProducerRegisters>();
        } else {
            set_max_registers_inc<kWg1Registers>();
            consumer<1>(args, grp, head, smem);
            set_max_registers_dec<kProducerRegisters>();
        }
    }
};

// ============================================================================
// Kernel 3: RowsS16Shadow<Heads, R, DenseCausal>
// Reuses RowsS16's zero-transpose FP16 consumer verbatim (cos=1.000000 parity)
// while feeding it from L2-hot flat FP16 Shadow KV via coalesced 1024B/warp
// cp.async.cg (Sparse) or 1-thread 2D TMA with zero build_union (DenseCausal).
// ============================================================================
template <int Heads, int R, bool DenseCausal>
struct RowsS16Shadow {
    using BaseS16 = RowsS16<Heads, R, mma::Type::f16, LongCodecId::b1, CtxForm::bf16_raw, false>;
    static constexpr int H = Heads;
    static constexpr int kCtxHeads = Heads;
    static constexpr int kBlock = BaseS16::kBlock;
    static constexpr int kProducerThreads = BaseS16::kProducerThreads;  // 256
    static constexpr int kThreads = BaseS16::kThreads;                  // 512
    static constexpr int kSharedBytes = BaseS16::kSharedBytes;
    static constexpr int kMaxUnion = BaseS16::kMaxUnion;

    __device__ __forceinline__ static std::uint32_t* union_slot(const ShadowArguments& args) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (smid >= 256u) __trap();
        return args.unions + static_cast<std::size_t>(smid) * kMaxUnion;
    }

    __device__ __forceinline__ static void load_swa_key_fp16_smem(
        const SparseMlaInputs& in,
        const SwaUnion<R>& su,
        std::uint32_t request,
        std::uint32_t s_idx,
        std::uint32_t tile_stage_base,
        std::uint8_t* mask_stage,
        int u_idx,
        int lane) {
        const std::uint32_t su_hist = su.history();
        const std::uint8_t* data = nullptr;
        const std::uint8_t* scales = nullptr;
        unsigned mask = 0u;
        if (s_idx < su_hist) {
            const std::uint32_t q = su.hb + s_idx;
            const auto history = in.swa_history[request].ring;
            const auto row = history.row(history.layout.slot_for_position(q));
            data = row.data;
            scales = row.scales;
            #pragma unroll
            for (int i = 0; i < R; ++i) mask |= static_cast<unsigned>(q >= su.row_hb[i]) << i;
        } else {
            const std::uint32_t q = su.cb + (s_idx - su_hist);
            const auto current = in.swa_current[request].ring;
            const auto row = current.row(current.layout.slot_for_position(q));
            data = row.data;
            scales = row.scales;
            #pragma unroll
            for (int i = 0; i < R; ++i) mask |= static_cast<unsigned>(q >= su.row_cb[i] && q < su.row_ce[i]) << i;
        }
        const uint4 rx = *(reinterpret_cast<const uint4*>(data) + lane);
        const unsigned re = scales[lane >> 1];
        const unsigned h = __half_as_ushort(__float2half_rn(__uint_as_float(re << 23)));
        const unsigned s = h * 0x00010001u;
        const int plane = lane >> 2;
        const int sub = lane & 3;
        const std::uint32_t row_base =
            tile_stage_base + static_cast<std::uint32_t>(plane * (kBlock * 128) + u_idx * 128);
        const int u_lo = 2 * sub;
        const int u_hi = u_lo + 1;
        unsigned a[2], b2[2];
        mxfp8_swa::decode_f16(rx.x, s, a);
        mxfp8_swa::decode_f16(rx.y, s, b2);
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "r"(row_base + static_cast<std::uint32_t>((u_lo ^ (u_idx & 7)) << 4)),
                        "r"(a[0]), "r"(a[1]), "r"(b2[0]), "r"(b2[1]) : "memory");
        mxfp8_swa::decode_f16(rx.z, s, a);
        mxfp8_swa::decode_f16(rx.w, s, b2);
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "r"(row_base + static_cast<std::uint32_t>((u_hi ^ (u_idx & 7)) << 4)),
                        "r"(a[0]), "r"(a[1]), "r"(b2[0]), "r"(b2[1]) : "memory");
        if (lane == 0) mask_stage[u_idx] = static_cast<std::uint8_t>(mask);
    }

    __device__ __forceinline__ static void zero_key_fp16_smem(
        std::uint32_t tile_stage_base,
        std::uint8_t* mask_stage,
        int u_idx,
        int lane) {
        const int plane = lane >> 2;
        const int sub = lane & 3;
        const std::uint32_t row_base =
            tile_stage_base + static_cast<std::uint32_t>(plane * (kBlock * 128) + u_idx * 128);
        const int u_lo = 2 * sub;
        const int u_hi = u_lo + 1;
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "r"(row_base + static_cast<std::uint32_t>((u_lo ^ (u_idx & 7)) << 4)),
                        "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "r"(row_base + static_cast<std::uint32_t>((u_hi ^ (u_idx & 7)) << 4)),
                        "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
        if (lane == 0) mask_stage[u_idx] = 0u;
    }

    __device__ __forceinline__ static void cp_async_fp16_row(
        std::uint32_t tile_stage_base,
        const std::uint8_t* shadow_fp16,
        std::uint32_t flat_row,
        int u_idx,
        int lane) {
        const int plane = lane >> 2;
        const int sub = lane & 3;
        const std::uint32_t row_base =
            tile_stage_base + static_cast<std::uint32_t>(plane * (kBlock * 128) + u_idx * 128);
        const int u_lo = 2 * sub;
        const int u_hi = u_lo + 1;
        const std::uint8_t* src =
            shadow_fp16 + static_cast<std::size_t>(flat_row) * 1024u + static_cast<std::size_t>(lane) * 32u;
        cp_async16_raw(row_base + static_cast<std::uint32_t>((u_lo ^ (u_idx & 7)) << 4), src);
        cp_async16_raw(row_base + static_cast<std::uint32_t>((u_hi ^ (u_idx & 7)) << 4), src + 16u);
    }

    __device__ __forceinline__ static void producer(const ShadowArguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const auto& sh = args.shadow;
        const int pt = threadIdx.x - 2 * kWarpgroup;
        const int warp = pt >> 5;  // 0..7
        const int lane = pt & 31;  // 0..31
        const std::uint32_t smem_base = shared_address(smem);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + BaseS16::kBarrierOffset);
        auto* empty = full + 2;
        auto* scan = reinterpret_cast<std::uint32_t*>(smem + BaseS16::kScanOffset);
        auto* meta = reinterpret_cast<std::uint32_t*>(smem + BaseS16::kMetaOffset);
        auto* su_smem = reinterpret_cast<SwaUnion<R>*>(smem + BaseS16::kSwaUnionOffset);

        if (pt == 0) *su_smem = swa_union<R>(in, grp);
        named_barrier(BaseS16::kBarProducer, kProducerThreads);

        const std::uint32_t ns = su_smem->count();
        const std::uint32_t req_off = sh.req_offsets[grp.request];
        const std::uint32_t req_len = sh.req_lens[grp.request];
        const bool has_long = (in.long_kv != SparseMlaLongKv::none) && (req_len > 0u);

        if constexpr (DenseCausal) {
            const std::uint32_t cr = (in.long_kv == SparseMlaLongKv::c2) ? 2u : 1u;
            std::uint32_t row_lim[R];
            std::uint32_t nu = 0u;
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                if (has_long && static_cast<std::uint32_t>(i) < grp.rows) {
                    std::uint32_t lim = (grp.position0 + static_cast<std::uint32_t>(i) + 1u) / cr;
                    if (lim > static_cast<std::uint32_t>(kSparseMlaTopK)) lim = kSparseMlaTopK;
                    if (lim > req_len) lim = req_len;
                    row_lim[i] = lim;
                    if (lim > nu) nu = lim;
                } else {
                    row_lim[i] = 0u;
                }
            }
            const std::uint32_t swa_blocks = (ns + kBlock - 1u) / kBlock;
            const std::uint32_t long_blocks = (nu + kBlock - 1u) / kBlock;
            const std::uint32_t blocks = (swa_blocks + long_blocks == 0u) ? 1u : (swa_blocks + long_blocks);
            if (pt == 0) {
                meta[0] = blocks * kBlock;
                meta[1] = nu;
            }

            for (std::uint32_t b = 0u; b < blocks; ++b) {
                const int stage = static_cast<int>(b & 1u);
                if (b >= 2u) wait_phase(empty + stage, ((b >> 1) - 1u) & 1u);
                const std::uint32_t tile_base =
                    smem_base + BaseS16::kTileOffset + static_cast<std::uint32_t>(stage * BaseS16::kTileBytes);
                std::uint8_t* mask_stage = smem + BaseS16::kMaskOffset + stage * kBlock;

                if (b < swa_blocks) {
                    const std::uint32_t base_s = b * kBlock;
                    #pragma unroll 1
                    for (int k_loc = 0; k_loc < 8; ++k_loc) {
                        const int u_idx = warp * 8 + k_loc;
                        const std::uint32_t s_idx = base_s + static_cast<std::uint32_t>(u_idx);
                        if (s_idx < ns) {
                            load_swa_key_fp16_smem(in, *su_smem, grp.request, s_idx, tile_base, mask_stage, u_idx, lane);
                        } else {
                            zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                        }
                    }
                    fence_proxy_async_shared();
                    mbarrier_arrive(full + stage);
                } else if (long_blocks > 0u) {
                    const std::uint32_t bl = b - swa_blocks;
                    const std::uint32_t c_base = bl * kBlock;
                    if (pt < kBlock) {
                        const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(pt);
                        unsigned m = 0u;
                        if (c_pos < nu) {
                            #pragma unroll
                            for (int i = 0; i < R; ++i) {
                                if (c_pos < row_lim[i]) m |= (1u << i);
                            }
                        }
                        mask_stage[pt] = static_cast<std::uint8_t>(m);
                    }
                    if (args.has_tma_map && (req_off + c_base + kBlock <= sh.total_rows)) {
                        if (pt == 0) {
                            mbarrier_arrive_expect_tx_shadow(full + stage, static_cast<std::uint32_t>(BaseS16::kTileBytes));
                            const int flat_row0 = static_cast<int>(req_off + c_base);
                            std::uint8_t* tile_ptr = smem + BaseS16::kTileOffset + stage * BaseS16::kTileBytes;
                            #pragma unroll
                            for (int plane = 0; plane < 8; ++plane) {
                                tma_load_2d_cta_shadow(
                                    tile_ptr + plane * (kBlock * 128), &args.shadow_map, full + stage,
                                    plane * 64, flat_row0);
                            }
                        } else {
                            mbarrier_arrive(full + stage);
                        }
                    } else {
                        #pragma unroll 1
                        for (int k_loc = 0; k_loc < 8; ++k_loc) {
                            const int u_idx = warp * 8 + k_loc;
                            const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(u_idx);
                            if (c_pos < nu) {
                                cp_async_fp16_row(tile_base, sh.kv, req_off + c_pos, u_idx, lane);
                            } else {
                                zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                            }
                        }
                        fence_proxy_async_shared();
                        cp_async_mbarrier_arrive_cta(full + stage);
                    }
                } else {
                    #pragma unroll 1
                    for (int k_loc = 0; k_loc < 8; ++k_loc) {
                        zero_key_fp16_smem(tile_base, mask_stage, warp * 8 + k_loc, lane);
                    }
                    fence_proxy_async_shared();
                    mbarrier_arrive(full + stage);
                }
            }
            return;
        }

        // Sparse mode: overlap BaseS16::build_union with SWA block 0, then stream L2-hot flat FP16 via cp.async.cg.
        const bool overlap_union = has_long && (ns > kBlock);
        const rows::Arguments row_args{args.in, args.out, nullptr, args.unions};
        std::uint32_t nu = 0u;
        std::uint32_t* unions = has_long ? union_slot(args) : nullptr;
        std::uint32_t total = ns;
        std::uint32_t blocks = 1u;
        std::uint32_t b_start = 0u;

        if (!overlap_union) {
            if (has_long) {
                nu = BaseS16::build_union(row_args, in, grp, unions, scan, smem + BaseS16::kTileOffset + BaseS16::kTileBytes);
            }
            total = ns + nu;
            blocks = total == 0u ? 1u : (total + kBlock - 1u) / kBlock;
            if (pt == 0) {
                meta[0] = total;
                meta[1] = nu;
            }
        } else {
            const std::uint32_t tile0 = smem_base + BaseS16::kTileOffset;
            std::uint8_t* mk0 = smem + BaseS16::kMaskOffset;
            #pragma unroll 1
            for (int k_loc = 0; k_loc < 8; ++k_loc) {
                const int u_idx = warp * 8 + k_loc;
                load_swa_key_fp16_smem(in, *su_smem, grp.request, static_cast<std::uint32_t>(u_idx), tile0, mk0, u_idx, lane);
            }
            if (pt == 0) meta[0] = 0xffffffffu;
            fence_proxy_async_shared();
            mbarrier_arrive(full + 0);

            nu = BaseS16::build_union(row_args, in, grp, unions, scan, smem + BaseS16::kTileOffset + BaseS16::kTileBytes);
            total = ns + nu;
            blocks = (total + kBlock - 1u) / kBlock;
            if (pt == 0) {
                meta[0] = total;
                meta[1] = nu;
            }
            b_start = 1u;
        }

        auto fetch_entries_8 = [&](std::uint32_t blk) -> std::uint32_t {
            const std::uint32_t s_lane = blk * kBlock + static_cast<std::uint32_t>(warp * 8 + lane);
            return (lane < 8 && s_lane >= ns && s_lane < total) ? __ldcg(unions + (s_lane - ns)) : 0u;
        };
        std::uint32_t cur_entries = (b_start < blocks && nu > 0u) ? fetch_entries_8(b_start) : 0u;

        for (std::uint32_t b = b_start; b < blocks; ++b) {
            const std::uint32_t next_entries = (b + 1u < blocks && nu > 0u) ? fetch_entries_8(b + 1u) : 0u;
            const int stage = static_cast<int>(b & 1u);
            if (b >= 2u) wait_phase(empty + stage, ((b >> 1) - 1u) & 1u);
            const std::uint32_t tile_base =
                smem_base + BaseS16::kTileOffset + static_cast<std::uint32_t>(stage * BaseS16::kTileBytes);
            std::uint8_t* mask_stage = smem + BaseS16::kMaskOffset + stage * kBlock;
            const std::uint32_t s_base = b * kBlock;

            if (s_base >= ns) {
                if (lane < 8) {
                    const std::uint32_t s_l = s_base + static_cast<std::uint32_t>(warp * 8 + lane);
                    const std::uint32_t pos_l = cur_entries & 0xffffffu;
                    const bool ok = (s_l < total) && (pos_l < req_len);
                    mask_stage[warp * 8 + lane] = ok ? static_cast<std::uint8_t>(cur_entries >> 24) : 0u;
                }
                #pragma unroll
                for (int k_loc = 0; k_loc < 8; ++k_loc) {
                    const int u_idx = warp * 8 + k_loc;
                    const std::uint32_t s_idx = s_base + static_cast<std::uint32_t>(u_idx);
                    const std::uint32_t entry = __shfl_sync(0xffffffffu, cur_entries, k_loc);
                    const std::uint32_t pos = entry & 0xffffffu;
                    if (s_idx < total && pos < req_len) {
                        cp_async_fp16_row(tile_base, sh.kv, req_off + pos, u_idx, lane);
                    } else {
                        const int plane = lane >> 2;
                        const int sub = lane & 3;
                        const std::uint32_t row_base =
                            tile_base + static_cast<std::uint32_t>(plane * (kBlock * 128) + u_idx * 128);
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                                     :: "r"(row_base + static_cast<std::uint32_t>(((2 * sub) ^ (u_idx & 7)) << 4)),
                                        "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                                     :: "r"(row_base + static_cast<std::uint32_t>(((2 * sub + 1) ^ (u_idx & 7)) << 4)),
                                        "r"(0u), "r"(0u), "r"(0u), "r"(0u) : "memory");
                    }
                }
                fence_proxy_async_shared();
                cp_async_mbarrier_arrive_cta(full + stage);
            } else {
                #pragma unroll 1
                for (int k_loc = 0; k_loc < 8; ++k_loc) {
                    const int u_idx = warp * 8 + k_loc;
                    const std::uint32_t s_idx = s_base + static_cast<std::uint32_t>(u_idx);
                    if (s_idx < ns) {
                        load_swa_key_fp16_smem(in, *su_smem, grp.request, s_idx, tile_base, mask_stage, u_idx, lane);
                    } else if (s_idx < total) {
                        const std::uint32_t entry = __shfl_sync(0xffffffffu, cur_entries, k_loc);
                        const std::uint32_t pos = entry & 0xffffffu;
                        if (pos < req_len) {
                            cp_async_fp16_row(tile_base, sh.kv, req_off + pos, u_idx, lane);
                            if (lane == 0) mask_stage[u_idx] = static_cast<std::uint8_t>(entry >> 24);
                        } else {
                            zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                        }
                    } else {
                        zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                    }
                }
                fence_proxy_async_shared();
                cp_async_mbarrier_arrive_cta(full + stage);
            }
            cur_entries = next_entries;
        }
    }

    __device__ __forceinline__ static void run(const ShadowArguments& args, std::uint32_t cap) {
        extern __shared__ unsigned char raw_shared[];
        std::uint8_t* smem = raw_shared + ((1024u - (shared_address(raw_shared) & 1023u)) & 1023u);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + BaseS16::kBarrierOffset);
        auto* empty = full + 2;
        const auto& in = args.in;

        wait_prerequisite_grid();
        Group grp;
        if (!find_group<R, true>(in, blockIdx.x, grp, cap)) {
            allow_dependent_grid();
            return;
        }
        if (in.swa_current[grp.request].ring.block.data == nullptr &&
            in.swa_history[grp.request].ring.block.data == nullptr &&
            !request_has_long_kv(in, grp.request)) {
            allow_dependent_grid();
            zero_ctx_rows<H, kThreads>(args.out, grp.row0, grp.rows, 0, H, threadIdx.x);
            return;
        }

        if (threadIdx.x == 0) {
            if constexpr (DenseCausal) {
                if (args.has_tma_map) prefetch_tensor_map(&args.shadow_map);
            }
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                mbarrier_init(full + s, kProducerThreads);
                mbarrier_init(empty + s, 2 * kWarpgroup);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x >= 2 * kWarpgroup) {
            set_max_registers_dec<BaseS16::kProducerRegisters>();
            producer(args, grp, smem);
            return;
        }
        const rows::Arguments row_args{args.in, args.out, nullptr, args.unions};
        if (threadIdx.x < kWarpgroup) {
            set_max_registers_inc<BaseS16::kWg0Registers>();
            BaseS16::template consumer<0>(row_args, grp, smem);
            set_max_registers_dec<BaseS16::kProducerRegisters>();
        } else {
            set_max_registers_inc<BaseS16::kWg1Registers>();
            BaseS16::template consumer<1>(row_args, grp, smem);
            set_max_registers_dec<BaseS16::kProducerRegisters>();
        }
    }
};

template <class Kernel>
__global__ void __launch_bounds__(Kernel::kThreads, 1) shadow_mla_kernel(
    const __grid_constant__ ShadowArguments args, std::uint32_t cap) {
    wait_prerequisite_grid();
    if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u) {
        const std::uint32_t valid_rows = live_rows(args.in, cap);
        zero_fp8_blk128_tail_scales<Kernel::kCtxHeads>(args.out, valid_rows, threadIdx.x, Kernel::kThreads);
    }
    Kernel::run(args, cap);
}

// ============================================================================
// Decode/Verify Pre-Gathered Flat FP16 Shadow SparseMLA
// RowsS16ShadowDecode<16, 5, SplitKv>
//
// 4 Warpgroups (512 threads, ~220 KiB SMEM <= 227 KiB):
// - WG0 (176 regs): Rows 0..3 QK (m64n64k16) + Softmax + PV0_03 (dims 0..255).
// - WG1 (160 regs): Rows 0..3 PV1_03 (dims 256..511) ONLY (no Row 4 serialization).
// - WG2 (128 regs): Dedicated Row 4 QK_4 + Softmax_4 + PV_4 with ALL 8 Acc16
//   o4[0..7] resident in registers (zero SMEM spill, runs in parallel with WG0/WG1).
// - WG3 ( 48 regs): Single Producer WG — 4-warp SWA decode + 1-thread 2D TMA
//   (8x 64x64 FP16 tiles, 128B swizzle) from per-index-group flat FP16 shadow KV,
//   with per-request native NVFP4 B1 fallback when union_counts[req] < 0.
// ============================================================================

struct DecodeShadowArguments {
    SparseMlaInputs in;
    SparseMlaOutputs out;
    DecodeShadowKvInputs shadow;
    CUtensorMap shadow_map;
    std::uint32_t* unions;
    float* o_part;
    float* m_part;
    float* l_part;
    std::uint32_t splits;
    bool has_tma_map;
};

// 128-thread producer-WG owner-major top-k union builder
// for per-request overflow fallback (nu > max_u).
template <int R, int ProdBaseThread>
__device__ __forceinline__ std::uint32_t build_union_prod_wg(
    const SparseMlaInputs& in,
    const Group& grp,
    std::uint32_t* out,
    std::uint8_t* scratch,
    int bar_id) {
    constexpr int kProdThreads = 128;
    constexpr int kProdWarps = 4;
    constexpr int kPerThread = kSparseMlaTopK / kProdThreads;  // 4
    constexpr std::uint32_t kEnd = 0xffffffffu;
    const int pt = threadIdx.x - ProdBaseThread;
    const int lane = pt & 31;
    const int warp = pt >> 5;
    const std::uint32_t active_rows = min_u32(grp.rows, static_cast<std::uint32_t>(R));

    if (active_rows == 0u) return 0u;
    if (active_rows == 1u) {
        const std::int32_t raw_cnt = static_cast<std::int32_t>(load_global(in.topk_counts + grp.row0));
        const std::uint32_t cnt =
            raw_cnt > 0 ? min_u32(static_cast<std::uint32_t>(raw_cnt), kSparseMlaTopK) : 0u;
        const std::uint32_t* src = in.topk_positions.row(grp.row0);
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            const std::uint32_t i = static_cast<std::uint32_t>(pt + p * kProdThreads);
            if (i < cnt) out[i] = (load_global(src + i) & 0xffffffu) | (1u << 24);
        }
        __threadfence_block();
        named_barrier(bar_id, kProdThreads);
        return cnt;
    }

    auto* lists = reinterpret_cast<std::uint32_t*>(scratch);
    std::uint32_t cnt0 = 0u;
    for (std::uint32_t r = 0u; r < active_rows; ++r) {
        const std::int32_t raw_cnt = static_cast<std::int32_t>(load_global(in.topk_counts + grp.row0 + r));
        const std::uint32_t cnt =
            raw_cnt > 0 ? min_u32(static_cast<std::uint32_t>(raw_cnt), kSparseMlaTopK) : 0u;
        if (r == 0u) cnt0 = cnt;
        const std::uint32_t* src = in.topk_positions.row(grp.row0 + r);
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            const std::uint32_t i = static_cast<std::uint32_t>(pt + p * kProdThreads);
            lists[r * kSparseMlaTopK + i] = i < cnt ? (load_global(src + i) & 0xffffffu) : kEnd;
        }
    }
    named_barrier(bar_id, kProdThreads);

    {
        std::uint32_t x[kPerThread];
        unsigned m[kPerThread];
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            x[p] = lists[pt + p * kProdThreads];
            m[p] = 1u;
        }
        for (std::uint32_t k = 1u; k < active_rows; ++k) {
            const std::uint32_t* other = lists + k * kSparseMlaTopK;
            #pragma unroll
            for (int p = 0; p < kPerThread; ++p) {
                const int idx = pt + p * kProdThreads;
                const bool hit = (other[idx] == x[p]);
                if (hit) m[p] |= (1u << k);
                if (!__all_sync(0xffffffffu, hit)) {
                    std::uint32_t c = 0u;
                    #pragma unroll
                    for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                        c += other[c + step - 1] < x[p] ? step : 0u;
                    }
                    if (!hit && other[c] == x[p]) m[p] |= (1u << k);
                }
            }
        }
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            const std::uint32_t idx = static_cast<std::uint32_t>(pt + p * kProdThreads);
            if (idx < cnt0) out[idx] = (x[p] & 0xffffffu) | (m[p] << 24);
        }
    }

    auto* row_scans = lists + R * kSparseMlaTopK;
    std::uint32_t total = cnt0;
    for (std::uint32_t r = 1u; r < active_rows; ++r) {
        const std::uint32_t* mine_list = lists + r * kSparseMlaTopK;
        std::uint32_t x[kPerThread];
        unsigned m[kPerThread];
        bool drop[kPerThread];
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            x[p] = mine_list[pt + p * kProdThreads];
            m[p] = 1u << r;
            drop[p] = (x[p] == kEnd);
        }
        for (std::uint32_t k = 0u; k < r; ++k) {
            bool all_drop = true;
            #pragma unroll
            for (int p = 0; p < kPerThread; ++p) all_drop = all_drop && drop[p];
            if (__all_sync(0xffffffffu, all_drop)) break;
            const std::uint32_t* other = lists + k * kSparseMlaTopK;
            #pragma unroll
            for (int p = 0; p < kPerThread; ++p) {
                const int idx = pt + p * kProdThreads;
                if (!drop[p] && other[idx] == x[p]) drop[p] = true;
                if (!__all_sync(0xffffffffu, drop[p])) {
                    std::uint32_t c = 0u;
                    #pragma unroll
                    for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                        c += other[c + step - 1] < x[p] ? step : 0u;
                    }
                    if (!drop[p] && other[c] == x[p]) drop[p] = true;
                }
            }
        }
        bool any_keep = false;
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) any_keep = any_keep || !drop[p];
        if (!__all_sync(0xffffffffu, !any_keep)) {
            for (std::uint32_t k = r + 1u; k < active_rows; ++k) {
                const std::uint32_t* other = lists + k * kSparseMlaTopK;
                #pragma unroll
                for (int p = 0; p < kPerThread; ++p) {
                    const int idx = pt + p * kProdThreads;
                    const bool skip = drop[p];
                    const bool hit = !skip && (other[idx] == x[p]);
                    if (hit) m[p] |= (1u << k);
                    if (!__all_sync(0xffffffffu, skip || hit)) {
                        std::uint32_t c = 0u;
                        #pragma unroll
                        for (int step = kSparseMlaTopK / 2; step >= 1; step >>= 1) {
                            c += other[c + step - 1] < x[p] ? step : 0u;
                        }
                        if (!skip && !hit && other[c] == x[p]) m[p] |= (1u << k);
                    }
                }
            }
        }
        std::uint32_t my_cnt = 0u;
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) my_cnt += drop[p] ? 0u : 1u;
        std::uint32_t w_incl = my_cnt;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::uint32_t v = __shfl_up_sync(0xffffffffu, w_incl, d);
            if (lane >= d) w_incl += v;
        }
        std::uint32_t* rscan = row_scans + (r - 1u) * kProdWarps;
        if (lane == 31) rscan[warp] = w_incl;
        named_barrier(bar_id, kProdThreads);
        std::uint32_t warp_base = 0u;
        std::uint32_t row_total = 0u;
        #pragma unroll
        for (int w = 0; w < kProdWarps; ++w) {
            const std::uint32_t c = rscan[w];
            if (w < warp) warp_base += c;
            row_total += c;
        }
        std::uint32_t pos_out = total + warp_base + (w_incl - my_cnt);
        #pragma unroll
        for (int p = 0; p < kPerThread; ++p) {
            if (!drop[p]) out[pos_out++] = (x[p] & 0xffffffu) | (m[p] << 24);
        }
        total += row_total;
    }
    __threadfence_block();
    named_barrier(bar_id, kProdThreads);
    return total;
}

template <int R>
__device__ __forceinline__ void decode_shadow_load_swa_key_fp16_smem(
    const SparseMlaInputs& in,
    const SwaUnion<R>& su,
    std::uint32_t request,
    std::uint32_t s_idx,
    std::uint32_t tile_stage_base,
    std::uint8_t* mask_stage,
    int u_idx,
    int lane) {
    constexpr int kBlock = 64;
    const std::uint32_t su_hist = su.history();
    const std::uint8_t* data = nullptr;
    const std::uint8_t* scales = nullptr;
    unsigned mask = 0u;
    if (s_idx < su_hist) {
        const std::uint32_t q = su.hb + s_idx;
        const auto history = in.swa_history[request].ring;
        const auto row = history.row(history.layout.slot_for_position(q));
        data = row.data;
        scales = row.scales;
        #pragma unroll
        for (int i = 0; i < R; ++i) mask |= static_cast<unsigned>(q >= su.row_hb[i]) << i;
    } else {
        const std::uint32_t q = su.cb + (s_idx - su_hist);
        const auto current = in.swa_current[request].ring;
        const auto row = current.row(current.layout.slot_for_position(q));
        data = row.data;
        scales = row.scales;
        #pragma unroll
        for (int i = 0; i < R; ++i) mask |= static_cast<unsigned>(q >= su.row_cb[i] && q < su.row_ce[i]) << i;
    }
    const uint4 rx = *(reinterpret_cast<const uint4*>(data) + lane);
    const unsigned re = scales[lane >> 1];
    const unsigned h = __half_as_ushort(__float2half_rn(__uint_as_float(re << 23)));
    const unsigned s = h * 0x00010001u;
    const int plane = lane >> 2;
    const int sub = lane & 3;
    const std::uint32_t row_base =
        tile_stage_base + static_cast<std::uint32_t>(plane * (kBlock * 128) + u_idx * 128);
    const int u_lo = 2 * sub;
    const int u_hi = u_lo + 1;
    unsigned a[2], b2[2];
    mxfp8_swa::decode_f16(rx.x, s, a);
    mxfp8_swa::decode_f16(rx.y, s, b2);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(row_base + static_cast<std::uint32_t>((u_lo ^ (u_idx & 7)) << 4)),
                    "r"(a[0]), "r"(a[1]), "r"(b2[0]), "r"(b2[1]) : "memory");
    mxfp8_swa::decode_f16(rx.z, s, a);
    mxfp8_swa::decode_f16(rx.w, s, b2);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(row_base + static_cast<std::uint32_t>((u_hi ^ (u_idx & 7)) << 4)),
                    "r"(a[0]), "r"(a[1]), "r"(b2[0]), "r"(b2[1]) : "memory");
    if (lane == 0) mask_stage[u_idx] = static_cast<std::uint8_t>(mask);
}

template <int Heads, int R, bool SplitKv>
struct RowsS16ShadowDecode {
    static_assert(Heads == 16 && (R == 4 || R == 5), "RowsS16ShadowDecode supports TP4 (H=16, R in {4, 5})");
    static constexpr int H = 16;
    static constexpr int kCtxHeads = 16;
    static constexpr bool kIsSplitKv = SplitKv;
    static constexpr int kClusterSize = 1;
    static constexpr bool kHasRow4 = (R == 5);
    static constexpr int kBlock = 64;
    static constexpr int kConsumerWgs = kHasRow4 ? 3 : 2;
    static constexpr int kProducerWgs = 1;
    static constexpr int kConsumerThreads = kConsumerWgs * kWarpgroup;  // 256 (R=4) or 384 (R=5)
    static constexpr int kProducerThreads = kProducerWgs * kWarpgroup;  // 128
    static constexpr int kThreads = (kConsumerWgs + 1) * kWarpgroup;    // 384 (R=4) or 512 (R=5)
    static constexpr int kMaxUnion = 6 * kSparseMlaTopK;                // 3072 (aligned with workspace)
    static constexpr int kSmSlots = 256;

    // Shared memory layout (0 static __shared__ -> raw_shared at 0 is already 1024-byte aligned,
    // double-buffered P03[2] & alpha03[2] eliminate kBarPFree stalls, <= 227 KiB).
    static constexpr int kQ03Offset = 0;                                // 64 KiB (reused by WG0+WG1 epilogue)
    static constexpr int kQ4Offset = kQ03Offset + 64 * kDim * 2;        // 16 KiB (R=5 only)
    static constexpr int kTileBytes = kBlock * kDim * 2;                // 64 KiB per stage
    static constexpr int kTileOffset = kHasRow4 ? (kQ4Offset + 16 * kDim * 2) : kQ4Offset;
    static constexpr int kP03Bytes = 64 * kBlock * 2;                   // 8 KiB per stage
    static constexpr int kP03Offset = kTileOffset + 2 * kTileBytes;     // 2 stages x 8 KiB = 16 KiB
    static constexpr int kP4Bytes = 16 * kBlock * 2;                    // 2 KiB (R=5 only)
    static constexpr int kP4Offset = kP03Offset + 2 * kP03Bytes;
    static constexpr int kMax4Offset = kP4Offset;                       // 4 warps x 16 floats = 256 B (dead before P4 write)
    static constexpr int kL4RedOffset = kP4Offset;                      // 4 warps x 16 floats = 256 B (post-loop only)
    static constexpr int kInv4Offset = kP4Offset + 256;                 // 16 floats = 64 B (post-loop only)
    static constexpr int kAlpha03Offset = kHasRow4 ? (kP4Offset + kP4Bytes) : kP4Offset;
    static constexpr int kInv03Offset = kAlpha03Offset;
    static constexpr int kM4RunOffset = kAlpha03Offset + 2 * 64 * 4;    // 16 floats = 64 B (R=5 only)
    static constexpr int kMaskOffset = kHasRow4 ? (kM4RunOffset + 16 * 4) : kM4RunOffset;
    static constexpr int kMetaOffset = kMaskOffset + 2 * kBlock;        // 16 B
    static constexpr int kBarrierOffset = kMetaOffset + 16;             // 32 B (full[2], empty[2])
    static constexpr int kSwaUnionOffset = kBarrierOffset + 32;         // SwaUnion<R>
    static constexpr int kSharedBytes = (kSwaUnionOffset + sizeof(SwaUnion<R>) + 15) & ~15;
    static_assert(kSharedBytes <= 227 * 1024, "RowsS16ShadowDecode SMEM exceeds 227 KiB SMEM limit");

    static constexpr int kBarPReady0 = 1;
    static constexpr int kBarPReady1 = 2;
    static constexpr int kBarWg2 = 3;
    static constexpr int kBarConsumers01 = 5;
    static constexpr int kBarProducer = 6;
    static constexpr int kBarInv = 7;
    static constexpr int kBarEpi0 = 8;
    static constexpr int kBarEpi1 = 9;
    static constexpr int kBarEpi2 = 10;

    // Register partition:
    // - R=5 (512T, initial 128): 192 (inc) + 160 (inc) + 112 (dec) + 48 (dec) = 512.
    // - R=4 (384T, initial 168): 224 (inc) + 208 (inc) + 64 (dec) = 496 <= 512.
    static constexpr int kWg0Registers = kHasRow4 ? 192 : 224;
    static constexpr int kWg1Registers = kHasRow4 ? 160 : 208;
    static constexpr int kWg2Registers = 112;
    static constexpr int kProducerRegisters = kHasRow4 ? 48 : 64;
    static_assert((kHasRow4 ? (kWg0Registers + kWg1Registers + kWg2Registers + kProducerRegisters)
                            : (kWg0Registers + kWg1Registers + kProducerRegisters)) <= 4 * 128);

    using Mma64 = mma::Wgmma<64, mma::Type::f16>;
    using Mma16 = mma::Wgmma<16, mma::Type::f16>;
    using Mma256 = mma::WgmmaTransB256<mma::Type::f16>;
    using Acc64 = mma::Acc<64>;
    using Acc16 = mma::Acc<16>;
    using Acc256 = mma::Acc<256>;
    using S16Helper = RowsS16Shadow<16, 5, false>;

    __device__ __forceinline__ static mma::SharedDescriptor kmajor(const void* p) {
        return wgmma::make_shared_descriptor(p, 16, 1024, wgmma::Swizzle::bytes_128);
    }
    __device__ __forceinline__ static mma::SharedDescriptor mnmajor(const void* p) {
        return wgmma::make_shared_descriptor(p, kBlock * 128, 1024, wgmma::Swizzle::bytes_128);
    }
    __device__ __forceinline__ static mma::SharedDescriptor advance(mma::SharedDescriptor base, std::uint32_t bytes) {
        mma::SharedDescriptor r;
        asm volatile("add.s64 %0, %1, %2;" : "=l"(r.bits) : "l"(base.bits), "l"(static_cast<std::uint64_t>(bytes >> 4)));
        return r;
    }
    __device__ __forceinline__ static std::uint32_t unit_offset(std::uint32_t r, std::uint32_t u, std::uint32_t rows) {
        return (u / 8) * rows * 128 + r * 128 + (((u % 8) ^ (r % 8)) << 4);
    }
    __device__ __forceinline__ static float row_sink2(const SparseMlaInputs& in, int m) {
        return in.sink[m % H] * kLog2e;
    }
    __device__ __forceinline__ static std::uint32_t* union_slot(const DecodeShadowArguments& args) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (smid >= kSmSlots) __trap();
        return args.unions + static_cast<std::size_t>(smid) * kMaxUnion;
    }

    __device__ __forceinline__ static void load_q_03(
        const SparseMlaInputs& in, const Group& grp, std::uint8_t* q03_smem, int ct) {
        auto cv_u4 = [](uint4 v) -> uint4 {
            auto cv = [](unsigned x) {
                return pack_half2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
            };
            return make_uint4(cv(v.x), cv(v.y), cv(v.z), cv(v.w));
        };
        constexpr int kUnits03 = 64 * kDim / 8;
        constexpr int kPerThread03 = kUnits03 / 256;
        uint4 raw03[kPerThread03];
        #pragma unroll
        for (int k = 0; k < kPerThread03; ++k) {
            const int u = ct + 256 * k;
            const int m = u / 64;
            const int i = m / H;
            const int h = m % H;
            raw03[k] = make_uint4(0u, 0u, 0u, 0u);
            if (i < static_cast<int>(grp.rows)) {
                const auto* q = in.q.row(grp.row0 + i) + h * kDim;
                raw03[k] = *reinterpret_cast<const uint4*>(q + 8 * (u % 64));
            }
        }
        #pragma unroll
        for (int k = 0; k < kPerThread03; ++k) {
            const int u = ct + 256 * k;
            const int m = u / 64;
            *reinterpret_cast<uint4*>(q03_smem + unit_offset(m, u % 64, 64)) = cv_u4(raw03[k]);
        }
    }

    __device__ __forceinline__ static void load_q_4(
        const SparseMlaInputs& in, const Group& grp, std::uint8_t* q4_smem, int wt) {
        if (grp.rows < 5u) return;
        auto cv_u4 = [](uint4 v) -> uint4 {
            auto cv = [](unsigned x) {
                return pack_half2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
            };
            return make_uint4(cv(v.x), cv(v.y), cv(v.z), cv(v.w));
        };
        constexpr int kUnits4 = 16 * kDim / 8;
        constexpr int kPerThread4 = kUnits4 / 128;  // 8
        uint4 raw4[kPerThread4];
        const auto* q_row4 = in.q.row(grp.row0 + 4u);
        #pragma unroll
        for (int k = 0; k < kPerThread4; ++k) {
            const int u = wt + 128 * k;
            const int h = u / 64;
            raw4[k] = *reinterpret_cast<const uint4*>(q_row4 + h * kDim + 8 * (u % 64));
        }
        #pragma unroll
        for (int k = 0; k < kPerThread4; ++k) {
            const int u = wt + 128 * k;
            const int h = u / 64;
            *reinterpret_cast<uint4*>(q4_smem + unit_offset(h, u % 64, 16)) = cv_u4(raw4[k]);
        }
    }

    __device__ __forceinline__ static void decode_long_nvfp4_b1_smem(
        const SparseMlaInputs& in,
        const std::uint32_t* page_ids,
        std::uint32_t page_count,
        int rpp_shift,
        std::uint32_t rpp_mask,
        std::uint32_t entry,
        std::uint32_t tile_base,
        std::uint8_t* mask_stage,
        int u_idx,
        int lane) {
        const std::uint32_t pos = entry & 0xffffffu;
        const std::uint32_t p_idx = pos >> rpp_shift;
        std::uint32_t phys_page = 0xffffffffu;
        if (p_idx < page_count) phys_page = page_ids[p_idx];
        if (phys_page < in.latent.num_pages) {
            namespace cd = nvfp4_kv::codec;
            const auto row = in.latent.page(phys_page).row(pos & rpp_mask);
            const uint2 v = *(reinterpret_cast<const uint2*>(row.data) + lane);
            const unsigned re = row.scales[lane];
            const unsigned s16 = e4m3_scale_half2(re);
            const unsigned s = hmul2(s16, 0x54005400u);
            unsigned lo[4], hi[4];
            cd::decode_b1<cd::Mix::fma>(v.x, s, s, lo);
            cd::decode_b1<cd::Mix::fma>(v.y, s, s, hi);
            const int plane = lane >> 2;
            const int sub = lane & 3;
            const std::uint32_t row_base =
                tile_base + static_cast<std::uint32_t>(plane * (kBlock * 128) + u_idx * 128);
            const int u_lo = 2 * sub;
            const int u_hi = u_lo + 1;
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                         :: "r"(row_base + static_cast<std::uint32_t>((u_lo ^ (u_idx & 7)) << 4)),
                            "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                         :: "r"(row_base + static_cast<std::uint32_t>((u_hi ^ (u_idx & 7)) << 4)),
                            "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
            if (lane == 0) mask_stage[u_idx] = static_cast<std::uint8_t>(entry >> 24);
        } else {
            S16Helper::zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
        }
    }

    __device__ __forceinline__ static void producer(
        const DecodeShadowArguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const auto& sh = args.shadow;
        const int pt = threadIdx.x - kConsumerThreads;  // 0..127
        const int warp = pt >> 5;                     // 0..3
        const int lane = pt & 31;                     // 0..31
        const std::uint32_t smem_base = shared_address(smem);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        auto* meta = reinterpret_cast<std::uint32_t*>(smem + kMetaOffset);
        auto* su_smem = reinterpret_cast<SwaUnion<R>*>(smem + kSwaUnionOffset);

        if (pt == 0) *su_smem = swa_union<R>(in, grp);
        named_barrier(kBarProducer, kProducerThreads);

        const std::uint32_t ns = su_smem->count();
        const bool has_long = request_has_long_kv(in, grp.request);
        const std::int32_t nu_raw = has_long ? sh.union_counts[grp.request] : 0;
        const bool overflow_fallback = has_long && (nu_raw < 0);

        std::uint32_t nu = 0u;
        std::uint32_t* unions = nullptr;
        if (overflow_fallback) {
            unions = union_slot(args);
            nu = build_union_prod_wg<R, kConsumerThreads>(in, grp, unions, smem + kTileOffset + kTileBytes, kBarProducer);
        } else if (has_long && nu_raw > 0) {
            nu = static_cast<std::uint32_t>(nu_raw);
        }

        const std::uint32_t swa_blocks = (ns + kBlock - 1u) / kBlock;
        const std::uint32_t long_blocks = (nu + kBlock - 1u) / kBlock;
        const std::uint32_t total_blocks = swa_blocks + long_blocks;

        std::uint32_t b_begin = 0u;
        std::uint32_t b_end = total_blocks;
        if constexpr (SplitKv) {
            const std::uint32_t sp = blockIdx.y;
            const std::uint32_t splits = args.splits;
            b_begin = (total_blocks * sp) / splits;
            b_end = (total_blocks * (sp + 1u)) / splits;
        }
        const std::uint32_t my_blocks = (b_end > b_begin) ? (b_end - b_begin) : 0u;
        if (pt == 0) {
            meta[0] = my_blocks;
            meta[1] = nu;
        }
        if (my_blocks == 0u) {
            fence_proxy_async_shared();
            mbarrier_arrive(full + 0);
            return;
        }

        const std::uint32_t req_off = grp.request * sh.max_u;
        const std::uint32_t* page_ids = overflow_fallback ? in.pages.requests[grp.request].page_ids : nullptr;
        const std::uint32_t page_count = overflow_fallback ? in.pages.requests[grp.request].page_count : 0u;
        const std::uint32_t rows_per_page =
            overflow_fallback ? (in.pages.tokens_per_page / (in.long_kv == SparseMlaLongKv::c2 ? 2u : 1u)) : 1u;
        const int rpp_shift = overflow_fallback ? (__ffs(rows_per_page) - 1) : 0;
        const std::uint32_t rpp_mask = rows_per_page - 1u;

        for (std::uint32_t lb = 0u; lb < my_blocks; ++lb) {
            const std::uint32_t b = b_begin + lb;
            const int stage = static_cast<int>(lb & 1u);
            if (lb >= 2u) wait_phase(empty + stage, ((lb >> 1) - 1u) & 1u);

            const std::uint32_t tile_base =
                smem_base + kTileOffset + static_cast<std::uint32_t>(stage * kTileBytes);
            std::uint8_t* mask_stage = smem + kMaskOffset + stage * kBlock;

            if (b < swa_blocks) {
                const std::uint32_t base_s = b * kBlock;
                #pragma unroll 1
                for (int k_loc = 0; k_loc < 16; ++k_loc) {
                    const int u_idx = warp * 16 + k_loc;
                    const std::uint32_t s_idx = base_s + static_cast<std::uint32_t>(u_idx);
                    if (s_idx < ns) {
                        decode_shadow_load_swa_key_fp16_smem<R>(
                            in, *su_smem, grp.request, s_idx, tile_base, mask_stage, u_idx, lane);
                    } else {
                        S16Helper::zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                    }
                }
                fence_proxy_async_shared();
                mbarrier_arrive(full + stage);
            } else if (!overflow_fallback) {
                const std::uint32_t bl = b - swa_blocks;
                const std::uint32_t c_base = bl * kBlock;
                const std::uint32_t flat_row0 = req_off + c_base;
                if (pt < kBlock) {
                    mask_stage[pt] = sh.union_masks[flat_row0 + pt];
                }
                if (args.has_tma_map && (flat_row0 + kBlock <= sh.total_rows)) {
                    if (pt == 0) {
                        mbarrier_arrive_expect_tx_shadow(full + stage, static_cast<std::uint32_t>(kTileBytes));
                        std::uint8_t* tile_ptr = smem + kTileOffset + stage * kTileBytes;
                        #pragma unroll
                        for (int plane = 0; plane < 8; ++plane) {
                            tma_load_2d_cta_shadow(
                                tile_ptr + plane * (kBlock * 128), &args.shadow_map, full + stage,
                                plane * 64, static_cast<int>(flat_row0));
                        }
                    } else {
                        mbarrier_arrive(full + stage);
                    }
                } else {
                    #pragma unroll 1
                    for (int k_loc = 0; k_loc < 16; ++k_loc) {
                        const int u_idx = warp * 16 + k_loc;
                        const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(u_idx);
                        if (c_pos < nu) {
                            S16Helper::cp_async_fp16_row(tile_base, sh.kv, req_off + c_pos, u_idx, lane);
                        } else {
                            S16Helper::zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                        }
                    }
                    fence_proxy_async_shared();
                    cp_async_mbarrier_arrive_cta(full + stage);
                }
            } else {
                const std::uint32_t bl = b - swa_blocks;
                const std::uint32_t c_base = bl * kBlock;
                #pragma unroll 1
                for (int k_loc = 0; k_loc < 16; ++k_loc) {
                    const int u_idx = warp * 16 + k_loc;
                    const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(u_idx);
                    if (c_pos < nu) {
                        const std::uint32_t entry = __ldcg(unions + c_pos);
                        decode_long_nvfp4_b1_smem(
                            in, page_ids, page_count, rpp_shift, rpp_mask,
                            entry, tile_base, mask_stage, u_idx, lane);
                    } else {
                        S16Helper::zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                    }
                }
                fence_proxy_async_shared();
                mbarrier_arrive(full + stage);
            }
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void epilogue_03_fused(
        const DecodeShadowArguments& args, const Group& grp,
        std::uint8_t* smem, const Acc256& o, float inv0, float inv1,
        int warp, int g, int t) {
        const auto& in = args.in;
        constexpr int wg = Wg;
        constexpr std::size_t width = static_cast<std::size_t>(H) * kDim;
        const int rows03 = grp.rows < 4u ? static_cast<int>(grp.rows) : 4;
        auto* epi_smem = smem + kQ03Offset + wg * (64 * 256 * 2);
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * warp + g + 8 * hh;
            const int i = m / H;
            if (i >= rows03) continue;
            const float inv = hh ? inv1 : inv0;
            const float* rope = (wg == 1) ? in.rope.row(grp.position0 + i) : nullptr;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = 4 * q + jj;
                    unsigned packed;
                    if constexpr (wg == 1) {
                        const int d = 256 + 8 * j + 2 * t;
                        if (d >= kRopeBegin) {
                            const float x = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh] * inv));
                            const float y = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh + 1] * inv));
                            const int pair = (d - kRopeBegin) / 2;
                            const float c = __ldg(rope + pair);
                            const float sn = __ldg(rope + kRopePairs + pair);
                            packed = pack_bf162(fmaf(y, sn, x * c), fmaf(-x, sn, y * c));
                        } else {
                            packed = pack_bf162(o.v[4 * j + 2 * hh] * inv, o.v[4 * j + 2 * hh + 1] * inv);
                        }
                    } else {
                        packed = pack_bf162(o.v[4 * j + 2 * hh] * inv, o.v[4 * j + 2 * hh + 1] * inv);
                    }
                    const int swiz_u = j ^ (m & 31);
                    *reinterpret_cast<unsigned*>(epi_smem + (m * 512) + (swiz_u << 4) + (t << 2)) = packed;
                }
            }
        }
        named_barrier(wg == 0 ? kBarEpi0 : kBarEpi1, kWarpgroup);
        const int lane = (g << 2) + t;
        if (args.out.fp8_blk128) {
            const bool write_bf16 = (args.out.ctx_bf16.data != nullptr);
            #pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                const int m = warp * 16 + r;
                const int i = m / H;
                if (i >= rows03) break;
                const int head = m % H;
                const std::uint32_t row = grp.row0 + i;
                const int swiz_u = lane ^ (m & 31);
                const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
                const std::uint32_t head_base = static_cast<std::uint32_t>(head) * kDim + 256u * wg;
                if (write_bf16) {
                    reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + head_base)[lane] = v;
                }
                quant_store_k128_from_bf16_u4(
                    v, args.out, row, width, head_base + static_cast<std::uint32_t>(lane) * 8u, lane);
            }
            return;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int m = warp * 16 + r;
            const int i = m / H;
            if (i >= rows03) continue;
            const int head = m % H;
            const std::uint32_t row = grp.row0 + i;
            const int swiz_u = lane ^ (m & 31);
            const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
            reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + static_cast<std::size_t>(head) * kDim + 256 * wg)[lane] = v;
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void store_partial_03(
        const DecodeShadowArguments& args, const Group& grp,
        std::uint8_t* smem, const Acc256& o, int warp, int g, int t) {
        constexpr int wg = Wg;
        const int rows03 = grp.rows < 4u ? static_cast<int>(grp.rows) : 4;
        const std::uint32_t sp = blockIdx.y;
        const std::uint32_t splits = args.splits;
        const int lane = (g << 2) + t;
        float* f_smem = reinterpret_cast<float*>(smem + kQ03Offset + wg * (64 * 256 * 2));
        #pragma unroll
        for (int half128 = 0; half128 < 2; ++half128) {
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = 16 * warp + g + 8 * hh;
                const int i = m / H;
                if (i >= rows03) continue;
                #pragma unroll
                for (int jl = 0; jl < 16; ++jl) {
                    const int j = half128 * 16 + jl;
                    const int d_loc = 8 * jl + 2 * t;
                    f_smem[m * 128 + d_loc] = o.v[4 * j + 2 * hh];
                    f_smem[m * 128 + d_loc + 1] = o.v[4 * j + 2 * hh + 1];
                }
            }
            named_barrier(wg == 0 ? kBarEpi0 : kBarEpi1, kWarpgroup);
            #pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                const int m = warp * 16 + r;
                const int i = m / H;
                if (i >= rows03) break;
                const int head = m % H;
                const std::uint32_t row = grp.row0 + static_cast<std::uint32_t>(i);
                const float4 v = *reinterpret_cast<const float4*>(f_smem + m * 128 + lane * 4);
                float* dst = args.o_part +
                             ((static_cast<std::size_t>(row) * splits + sp) * H + head) * kDim +
                             wg * 256 + half128 * 128 + lane * 4;
                *reinterpret_cast<float4*>(dst) = v;
            }
            if (half128 == 0) named_barrier(wg == 0 ? kBarEpi0 : kBarEpi1, kWarpgroup);
        }
    }

    __device__ __forceinline__ static void epilogue_row4_wg2_fused(
        const DecodeShadowArguments& args, const Group& grp,
        std::uint8_t* smem, const Acc16 (&o4)[8], int wt, int warp, int lane, int g, int t) {
        const auto& in = args.in;
        constexpr std::size_t width = static_cast<std::size_t>(H) * kDim;
        float* r4_smem = reinterpret_cast<float*>(smem + kQ4Offset);  // 16 * 256 * 4 = 16 KiB private to WG2
        const float* inv4_buf = reinterpret_cast<const float*>(smem + kInv4Offset);
        const std::uint32_t row = grp.row0 + 4u;
        const float* rope = in.rope.row(grp.position0 + 4u);

        float inv_h[2][2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) inv_h[j][e] = inv4_buf[8 * j + 2 * t + e];
        }

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half > 0) named_barrier(kBarEpi2, kWarpgroup);
            #pragma unroll
            for (int ml = 0; ml < 4; ++ml) {
                const int mt = 4 * half + ml;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int d_local = 64 * ml + 16 * warp + g + 8 * h;
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int head = 8 * j + 2 * t + e;
                            r4_smem[head * 256 + d_local] = o4[mt].v[4 * j + 2 * h + e] * inv_h[j][e];
                        }
                    }
                }
            }
            named_barrier(kBarEpi2, kWarpgroup);

            if (args.out.fp8_blk128) {
                const bool write_bf16 = (args.out.ctx_bf16.data != nullptr);
                #pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    const int idx = wt + 128 * c;
                    const int head = idx >> 5;
                    const int chunk = idx & 31;
                    const int d_local = chunk * 8;
                    const int d0 = 256 * half + d_local;
                    const float* src = r4_smem + head * 256 + d_local;
                    unsigned packed[4];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float x0 = src[2 * p];
                        const float y0 = src[2 * p + 1];
                        const int d = d0 + 2 * p;
                        if (half == 1 && d >= kRopeBegin) {
                            const float x = __bfloat162float(__float2bfloat16_rn(x0));
                            const float y = __bfloat162float(__float2bfloat16_rn(y0));
                            const int pair = (d - kRopeBegin) / 2;
                            const float cs = __ldg(rope + pair);
                            const float sn = __ldg(rope + kRopePairs + pair);
                            packed[p] = pack_bf162(fmaf(y, sn, x * cs), fmaf(-x, sn, y * cs));
                        } else {
                            packed[p] = pack_bf162(x0, y0);
                        }
                    }
                    const uint4 v = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                    const std::uint32_t col_base =
                        static_cast<std::uint32_t>(head) * kDim + static_cast<std::uint32_t>(d0);
                    if (write_bf16) {
                        reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + col_base)[0] = v;
                    }
                    quant_store_k128_from_bf16_u4(v, args.out, row, width, col_base, lane);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = wt + 128 * c;
                    const int head = idx >> 5;
                    const int chunk = idx & 31;
                    const int d_local = chunk * 8;
                    const int d0 = 256 * half + d_local;
                    const float* src = r4_smem + head * 256 + d_local;
                    unsigned packed[4];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float x0 = src[2 * p];
                        const float y0 = src[2 * p + 1];
                        const int d = d0 + 2 * p;
                        if (half == 1 && d >= kRopeBegin) {
                            const float x = __bfloat162float(__float2bfloat16_rn(x0));
                            const float y = __bfloat162float(__float2bfloat16_rn(y0));
                            const int pair = (d - kRopeBegin) / 2;
                            const float cs = __ldg(rope + pair);
                            const float sn = __ldg(rope + kRopePairs + pair);
                            packed[p] = pack_bf162(fmaf(y, sn, x * cs), fmaf(-x, sn, y * cs));
                        } else {
                            packed[p] = pack_bf162(x0, y0);
                        }
                    }
                    reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + static_cast<std::size_t>(head) * kDim + d0)[0] =
                        make_uint4(packed[0], packed[1], packed[2], packed[3]);
                }
            }
        }
    }

    __device__ __forceinline__ static void store_partial_row4_wg2(
        const DecodeShadowArguments& args, const Group& grp,
        std::uint8_t* smem, const Acc16 (&o4)[8], int wt, int warp, int g, int t) {
        const std::uint32_t row = grp.row0 + 4u;
        const std::uint32_t sp = blockIdx.y;
        const std::uint32_t splits = args.splits;
        float* r4_smem = reinterpret_cast<float*>(smem + kQ4Offset);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half > 0) named_barrier(kBarEpi2, kWarpgroup);
            #pragma unroll
            for (int ml = 0; ml < 4; ++ml) {
                const int mt = 4 * half + ml;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int d_local = 64 * ml + 16 * warp + g + 8 * h;
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int head = 8 * j + 2 * t + e;
                            r4_smem[head * 256 + d_local] = o4[mt].v[4 * j + 2 * h + e];
                        }
                    }
                }
            }
            named_barrier(kBarEpi2, kWarpgroup);
            #pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                const int idx = wt + 128 * c;
                const int head = idx >> 6;
                const int chunk4 = idx & 63;
                const float4 v = *reinterpret_cast<const float4*>(r4_smem + head * 256 + chunk4 * 4);
                float* dst = args.o_part +
                             ((static_cast<std::size_t>(row) * splits + sp) * H + head) * kDim +
                             256 * half + chunk4 * 4;
                *reinterpret_cast<float4*>(dst) = v;
            }
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void consumer(
        const DecodeShadowArguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const int ct = threadIdx.x;
        const int wt = ct % kWarpgroup;
        const int warp = wt / 32;
        const int lane = wt % 32;
        const int g = lane / 4;
        const int t = lane % 4;
        constexpr float scale2 = kSoftmaxScale * kLog2e;
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;

        if constexpr (Wg == 0 || Wg == 1) {
            load_q_03(in, grp, smem + kQ03Offset, ct);
            fence_proxy_async_shared();
            named_barrier(kBarConsumers01, 2 * kWarpgroup);

            Acc256 o;
            #pragma unroll
            for (int i = 0; i < 128; ++i) o.v[i] = 0.0f;
            const int m0 = 16 * warp + g;

            wait_phase(full + 0, 0);
            const std::uint32_t my_blocks = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];

            if constexpr (Wg == 0) {
                float m_run[2] = {-INFINITY, -INFINITY};
                float l_run[2] = {0.0f, 0.0f};

                for (std::uint32_t lb = 0u; lb < my_blocks; ++lb) {
                    const int stage = static_cast<int>(lb & 1u);
                    if (lb > 0u) wait_phase(full + stage, (lb >> 1) & 1u);
                    const std::uint8_t* tile = smem + kTileOffset + stage * kTileBytes;
                    Acc64 s;
                    {
                        const auto q_desc = kmajor(smem + kQ03Offset);
                        const auto k_desc = kmajor(tile);
                        wgmma::fence();
                        #pragma unroll
                        for (int kc = 0; kc < 8; ++kc) {
                            #pragma unroll
                            for (int ks = 0; ks < 4; ++ks) {
                                const auto a = advance(q_desc, kc * 64 * 128 + ks * 32);
                                const auto bdesc = advance(k_desc, kc * kBlock * 128 + ks * 32);
                                if (kc == 0 && ks == 0) Mma64::template ss<wgmma::Accumulate::overwrite>(a, bdesc, s);
                                else Mma64::template ss<wgmma::Accumulate::add>(a, bdesc, s);
                            }
                        }
                        wgmma::commit_group();
                        wgmma::wait_group<0>();
                    }

                    const auto* mask_bytes = smem + kMaskOffset + stage * kBlock;
                    const int row_bit0 = m0 / H;
                    const int row_bit1 = (m0 + 8) / H;
                    float mx[2] = {-INFINITY, -INFINITY};
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const unsigned mk = *reinterpret_cast<const std::uint16_t*>(mask_bytes + 8 * j + 2 * t);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int hh = q / 2;
                            const bool vis = (mk >> (8 * (q & 1) + (hh ? row_bit1 : row_bit0))) & 1u;
                            const float sv = vis ? __fmul_rn(s.v[4 * j + q], scale2) : -INFINITY;
                            s.v[4 * j + q] = sv;
                            mx[hh] = fmaxf(mx[hh], sv);
                        }
                    }
                    float m_use[2];
                    float alpha[2];
                    auto* alpha03_buf = reinterpret_cast<float*>(smem + kAlpha03Offset) + stage * 64;
                    #pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
                        mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
                        const float m_new = fmaxf(m_run[hh], mx[hh]);
                        m_use[hh] = m_new == -INFINITY ? 0.0f : m_new;
                        alpha[hh] = fast_exp2(m_run[hh] - m_use[hh]);
                        if (t == 0) alpha03_buf[m0 + 8 * hh] = alpha[hh];
                        m_run[hh] = m_new;
                        l_run[hh] *= alpha[hh];
                    }
                    unsigned pa[4][4];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float p[4];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            p[q] = fast_exp2(s.v[4 * j + q] - m_use[q / 2]);
                            l_run[q / 2] += p[q];
                        }
                        const unsigned lo = pack_half2(p[0], p[1]);
                        const unsigned hi = pack_half2(p[2], p[3]);
                        pa[j / 2][2 * (j % 2)] = lo;
                        pa[j / 2][2 * (j % 2) + 1] = hi;
                    }
                    std::uint8_t* p03_smem = smem + kP03Offset + stage * kP03Bytes;
                    {
                        const int mrow = 16 * warp + (lane % 8) + 8 * ((lane / 8) % 2);
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const int unit = 2 * ks + lane / 16;
                            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                                         :: "r"(shared_address(p03_smem + unit_offset(mrow, unit, 64))),
                                            "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3])
                                         : "memory");
                        }
                    }
                    fence_proxy_async_shared();
                    named_barrier(stage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);

                    if (!__all_sync(0xffffffffu, alpha[0] == 1.0f && alpha[1] == 1.0f)) {
                        #pragma unroll
                        for (int jj = 0; jj < 32; ++jj) {
                            o.v[4 * jj] *= alpha[0];
                            o.v[4 * jj + 1] *= alpha[0];
                            o.v[4 * jj + 2] *= alpha[1];
                            o.v[4 * jj + 3] *= alpha[1];
                        }
                    }
                    const auto v_desc = mnmajor(tile);
                    wgmma::fence();
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        Mma256::rs(pa[ks], advance(v_desc, ks * 16 * 128), o);
                    }
                    wgmma::commit_group();
                    wgmma::wait_group<0>();
                    mbarrier_arrive(empty + stage);
                }

                if constexpr (!SplitKv) {
                    float inv03[2];
                    #pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        float l = l_run[hh];
                        l += __shfl_xor_sync(0xffffffffu, l, 1);
                        l += __shfl_xor_sync(0xffffffffu, l, 2);
                        const int m = m0 + 8 * hh;
                        inv03[hh] = (m_run[hh] == -INFINITY)
                                        ? 0.0f
                                        : __frcp_rn(l + exp2f(row_sink2(in, m) - m_run[hh]));
                    }
                    named_barrier(kBarConsumers01, 2 * kWarpgroup);
                    if (t == 0) {
                        auto* inv03_buf = reinterpret_cast<float*>(smem + kInv03Offset);
                        inv03_buf[m0] = inv03[0];
                        inv03_buf[m0 + 8] = inv03[1];
                    }
                    bar_arrive(kBarInv, 2 * kWarpgroup);
                    allow_dependent_grid();
                    epilogue_03_fused<0>(args, grp, smem, o, inv03[0], inv03[1], warp, g, t);
                } else {
                    const int rows03 = grp.rows < 4u ? static_cast<int>(grp.rows) : 4;
                    const std::uint32_t sp = blockIdx.y;
                    const std::uint32_t splits = args.splits;
                    #pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        float l = l_run[hh];
                        l += __shfl_xor_sync(0xffffffffu, l, 1);
                        l += __shfl_xor_sync(0xffffffffu, l, 2);
                        const int m = m0 + 8 * hh;
                        const int i = m / H;
                        if (t == 0 && i < rows03) {
                            const int head = m % H;
                            const std::size_t off =
                                (static_cast<std::size_t>(grp.row0 + i) * splits + sp) * H + head;
                            args.m_part[off] = m_run[hh];
                            args.l_part[off] = l;
                        }
                    }
                    allow_dependent_grid();
                    if (my_blocks > 0u) {
                        store_partial_03<0>(args, grp, smem, o, warp, g, t);
                    }
                }
            } else {
                // WG1 (160 regs): Rows 0..3 PV1_03 ONLY — double-buffered P03/alpha03, zero kBarPFree!
                for (std::uint32_t lb = 0u; lb < my_blocks; ++lb) {
                    const int stage = static_cast<int>(lb & 1u);
                    if (lb > 0u) wait_phase(full + stage, (lb >> 1) & 1u);
                    const std::uint8_t* tile = smem + kTileOffset + stage * kTileBytes;
                    named_barrier(stage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                    const auto* alpha03_buf = reinterpret_cast<const float*>(smem + kAlpha03Offset) + stage * 64;
                    const float a0 = alpha03_buf[m0];
                    const float a1 = alpha03_buf[m0 + 8];
                    if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                        #pragma unroll
                        for (int jj = 0; jj < 32; ++jj) {
                            o.v[4 * jj] *= a0;
                            o.v[4 * jj + 1] *= a0;
                            o.v[4 * jj + 2] *= a1;
                            o.v[4 * jj + 3] *= a1;
                        }
                    }
                    const auto p_desc = kmajor(smem + kP03Offset + stage * kP03Bytes);
                    const auto v_desc = mnmajor(tile + 4 * kBlock * 128);
                    wgmma::fence();
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        Mma256::ss(advance(p_desc, ks * 32), advance(v_desc, ks * 16 * 128), o);
                    }
                    wgmma::commit_group();
                    wgmma::wait_group<0>();
                    mbarrier_arrive(empty + stage);
                }
                if constexpr (!SplitKv) {
                    named_barrier(kBarConsumers01, 2 * kWarpgroup);
                    named_barrier(kBarInv, 2 * kWarpgroup);
                    allow_dependent_grid();
                    const auto* inv03_buf = reinterpret_cast<const float*>(smem + kInv03Offset);
                    epilogue_03_fused<1>(args, grp, smem, o, inv03_buf[m0], inv03_buf[m0 + 8], warp, g, t);
                } else {
                    allow_dependent_grid();
                    if (my_blocks > 0u) {
                        store_partial_03<1>(args, grp, smem, o, warp, g, t);
                    }
                }
            }
        } else if constexpr (kHasRow4) {
            // WG2 (112 regs): Dedicated Row 4 with ALL 8 Acc16 o4[0..7] + l4_reg in registers!
            const bool has_r4 = (grp.rows >= 5u);
            if (has_r4) {
                load_q_4(in, grp, smem + kQ4Offset, wt);
                if (wt < 16) reinterpret_cast<float*>(smem + kM4RunOffset)[wt] = -INFINITY;
                fence_proxy_async_shared();
                named_barrier(kBarWg2, kWarpgroup);
            }

            wait_phase(full + 0, 0);
            const std::uint32_t my_blocks = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];

            if (!has_r4) {
                for (std::uint32_t lb = 0u; lb < my_blocks; ++lb) {
                    const int stage = static_cast<int>(lb & 1u);
                    if (lb > 0u) wait_phase(full + stage, (lb >> 1) & 1u);
                    mbarrier_arrive(empty + stage);
                }
                return;
            }

            Acc16 o4[8];
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o4[mt].v[i] = 0.0f;
            }
            float l4_reg[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

            for (std::uint32_t lb = 0u; lb < my_blocks; ++lb) {
                const int stage = static_cast<int>(lb & 1u);
                if (lb > 0u) wait_phase(full + stage, (lb >> 1) & 1u);
                const std::uint8_t* tile = smem + kTileOffset + stage * kTileBytes;

                Acc16 s4;
                {
                    const auto k_desc = kmajor(tile);
                    const auto q4_desc = kmajor(smem + kQ4Offset);
                    wgmma::fence();
                    #pragma unroll
                    for (int kc = 0; kc < 8; ++kc) {
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const auto a = advance(k_desc, kc * kBlock * 128 + ks * 32);
                            const auto bdesc = advance(q4_desc, kc * 16 * 128 + ks * 32);
                            if (kc == 0 && ks == 0) Mma16::template ss<wgmma::Accumulate::overwrite>(a, bdesc, s4);
                            else Mma16::template ss<wgmma::Accumulate::add>(a, bdesc, s4);
                        }
                    }
                    wgmma::commit_group();
                    wgmma::wait_group<0>();
                }

                const auto* mask_bytes = smem + kMaskOffset + stage * kBlock;
                const bool vis0 = ((mask_bytes[16 * warp + g] >> 4) & 1u) != 0u;
                const bool vis1 = ((mask_bytes[16 * warp + g + 8] >> 4) & 1u) != 0u;
                // kMax4Offset aliases kP4Offset; prior PV_4 already finished wait_group<0>().
                auto* max4_buf = reinterpret_cast<float*>(smem + kMax4Offset);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        s4.v[4 * j + q] = (q < 2 ? vis0 : vis1) ? __fmul_rn(s4.v[4 * j + q], scale2) : -INFINITY;
                    }
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float v = fmaxf(s4.v[4 * j + e], s4.v[4 * j + 2 + e]);
                        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
                        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
                        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
                        if (g == 0) max4_buf[warp * 16 + 8 * j + 2 * t + e] = v;
                    }
                }
                named_barrier(kBarWg2, kWarpgroup);
                auto* m4_buf = reinterpret_cast<float*>(smem + kM4RunOffset);
                unsigned p4_cur[2][2];
                float alpha4[2][2];
                float m_new_r[2][2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float m_use[2];
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int col = 8 * j + 2 * t + e;
                        const float v = fmaxf(fmaxf(max4_buf[col], max4_buf[16 + col]),
                                              fmaxf(max4_buf[32 + col], max4_buf[48 + col]));
                        const float m_prev = m4_buf[col];
                        const float m_n = fmaxf(m_prev, v);
                        m_new_r[j][e] = m_n;
                        m_use[e] = m_n == -INFINITY ? 0.0f : m_n;
                        alpha4[j][e] = fast_exp2(m_prev - m_use[e]);
                    }
                    float p[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) p[q] = fast_exp2(s4.v[4 * j + q] - m_use[q & 1]);
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float ls = p[e] + p[2 + e];
                        ls += __shfl_xor_sync(0xffffffffu, ls, 4);
                        ls += __shfl_xor_sync(0xffffffffu, ls, 8);
                        ls += __shfl_xor_sync(0xffffffffu, ls, 16);
                        l4_reg[j][e] = l4_reg[j][e] * alpha4[j][e] + ls;
                    }
                    p4_cur[j][0] = pack_half2(p[0], p[1]);
                    p4_cur[j][1] = pack_half2(p[2], p[3]);
                    if (!__all_sync(0xffffffffu, alpha4[j][0] == 1.0f && alpha4[j][1] == 1.0f)) {
                        #pragma unroll
                        for (int mt = 0; mt < 8; ++mt) {
                            o4[mt].v[4 * j + 0] *= alpha4[j][0];
                            o4[mt].v[4 * j + 1] *= alpha4[j][1];
                            o4[mt].v[4 * j + 2] *= alpha4[j][0];
                            o4[mt].v[4 * j + 3] *= alpha4[j][1];
                        }
                    }
                }
                // Wait for all 4 warps to finish reading max4_buf before writing P4 into the same SMEM!
                named_barrier(kBarWg2, kWarpgroup);
                if (warp == 0 && g == 0) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            m4_buf[8 * j + 2 * t + e] = m_new_r[j][e];
                        }
                    }
                }
                const int qm = lane >> 3;
                const int rr = lane & 7;
                const int n = 8 * (qm >> 1) + rr;
                stmatrix_x4_trans(smem + kP4Offset + swizzle_chunk(n, 2 * warp + (qm & 1)),
                                  p4_cur[0][0], p4_cur[0][1], p4_cur[1][0], p4_cur[1][1]);
                fence_proxy_async_shared();
                named_barrier(kBarWg2, kWarpgroup);
                const auto k_desc = kmajor(tile);
                const auto pd4 = kmajor(smem + kP4Offset);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        Mma16::template ss<wgmma::Accumulate::add, 1, 0>(
                            advance(k_desc, mt * 8192 + ks * 2048), advance(pd4, ks * 32), o4[mt]);
                    }
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
                mbarrier_arrive(empty + stage);
            }

            // Reduce per-warp l4_reg through dead kP4Offset (kL4RedOffset).
            auto* l4_red = reinterpret_cast<float*>(smem + kL4RedOffset);
            if (g == 0) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        l4_red[warp * 16 + 8 * j + 2 * t + e] = l4_reg[j][e];
                    }
                }
            }
            named_barrier(kBarWg2, kWarpgroup);
            if constexpr (!SplitKv) {
                if (warp == 0 && g == 0) {
                    const auto* m4_buf = reinterpret_cast<const float*>(smem + kM4RunOffset);
                    auto* inv4_buf = reinterpret_cast<float*>(smem + kInv4Offset);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int col = 8 * j + 2 * t + e;
                            const float lsum = (l4_red[col] + l4_red[16 + col]) +
                                               (l4_red[32 + col] + l4_red[48 + col]);
                            inv4_buf[col] = (m4_buf[col] == -INFINITY)
                                                ? 0.0f
                                                : __frcp_rn(lsum + exp2f(in.sink[col] * kLog2e - m4_buf[col]));
                        }
                    }
                }
                named_barrier(kBarWg2, kWarpgroup);
                allow_dependent_grid();
                epilogue_row4_wg2_fused(args, grp, smem, o4, wt, warp, lane, g, t);
            } else {
                const std::uint32_t sp = blockIdx.y;
                const std::uint32_t splits = args.splits;
                if (warp == 0 && g == 0) {
                    const auto* m4_buf = reinterpret_cast<const float*>(smem + kM4RunOffset);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int col = 8 * j + 2 * t + e;
                            const float lsum = (l4_red[col] + l4_red[16 + col]) +
                                               (l4_red[32 + col] + l4_red[48 + col]);
                            const std::size_t off =
                                (static_cast<std::size_t>(grp.row0 + 4u) * splits + sp) * H + col;
                            args.m_part[off] = m4_buf[col];
                            args.l_part[off] = lsum;
                        }
                    }
                }
                allow_dependent_grid();
                if (my_blocks > 0u) {
                    store_partial_row4_wg2(args, grp, smem, o4, wt, warp, g, t);
                }
            }
        }
    }

    __device__ __forceinline__ static void run(const DecodeShadowArguments& args, std::uint32_t cap) {
        extern __shared__ unsigned char raw_shared[];
        std::uint8_t* smem = raw_shared;
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        const auto& in = args.in;

        wait_prerequisite_grid();
        const std::uint32_t req = blockIdx.x;
        const std::uint32_t live_req = live_requests(in);
        const std::uint32_t live_r = live_rows(in, cap);
        if (req >= live_req) {
            allow_dependent_grid();
            return;
        }
        auto span = in.query_spans[req];
        if (span.row_begin >= live_r || span.row_count == 0u) {
            allow_dependent_grid();
            return;
        }
        span.row_count = min_u32(span.row_count, live_r - span.row_begin);
        const Group grp{req, span.row_begin, span.row_count, span.first_position, span};

        if (in.swa_current[grp.request].ring.block.data == nullptr &&
            in.swa_history[grp.request].ring.block.data == nullptr &&
            !request_has_long_kv(in, grp.request)) {
            allow_dependent_grid();
            if constexpr (!SplitKv) {
                zero_ctx_rows<H, kThreads>(args.out, grp.row0, grp.rows, 0, H, threadIdx.x);
            } else {
                const std::uint32_t sp = blockIdx.y;
                const std::uint32_t splits = args.splits;
                const std::uint32_t total_rh = grp.rows * H;
                for (std::uint32_t idx = threadIdx.x; idx < total_rh; idx += kThreads) {
                    const std::uint32_t i = idx / H;
                    const std::uint32_t head = idx % H;
                    const std::size_t off =
                        (static_cast<std::size_t>(grp.row0 + i) * splits + sp) * H + head;
                    args.m_part[off] = -INFINITY;
                    args.l_part[off] = 0.0f;
                }
            }
            return;
        }

        if (threadIdx.x == 0) {
            if (args.has_tma_map) prefetch_tensor_map(&args.shadow_map);
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                mbarrier_init(full + s, kProducerThreads);
                mbarrier_init(empty + s, kConsumerThreads);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x >= kConsumerThreads) {
            set_max_registers_dec<kProducerRegisters>();
            producer(args, grp, smem);
            return;
        }
        if (threadIdx.x < kWarpgroup) {
            set_max_registers_inc<kWg0Registers>();
            consumer<0>(args, grp, smem);
            set_max_registers_dec<kProducerRegisters>();
        } else if (threadIdx.x < 2 * kWarpgroup) {
            set_max_registers_inc<kWg1Registers>();
            consumer<1>(args, grp, smem);
            set_max_registers_dec<kProducerRegisters>();
        } else if constexpr (kHasRow4) {
            set_max_registers_dec<kWg2Registers>();
            consumer<2>(args, grp, smem);
        }
    }
};

// ============================================================================
// Head-Group-2 Decode/Verify Flat FP16 Shadow SparseMLA (8 heads/CTA, R <= 6):
//   - ClusterSplits == 1: grid(B, 1, 2) -> 80..132 CTAs for B=40..66 (1 full SM wave,
//     ZERO o_part global write/reduce, M = R*8 <= 48 <= 64 fits in 1 single WGMMA!).
//   - ClusterSplits in {2, 4, 8}: grid(B, ClusterSplits, 2), cluster(1, ClusterSplits, 1)
//     -> DSMEM Cluster Split-KV for B=1..16 (ZERO o_part HBM, supports R <= 6 for K=5!).
// 3 Warpgroups (384 threads, ~209 KiB SMEM <= 227 KiB):
//   - WG0 (224 regs): QK + Softmax + PV0 (dims 0..255)
//   - WG1 (208 regs): PV1 (dims 256..511)
//   - WG2 ( 64 regs): Producer (4-warp SWA decode + 1-thread 2D TMA from flat FP16 shadow KV)
// ============================================================================
template <int RMax, int ClusterSplits>
struct RowsS16ShadowDecodeHg2 {
    static_assert(RMax >= 1 && RMax <= 6, "RowsS16ShadowDecodeHg2 supports R <= 6 (M = R*8 <= 48 <= 64)");
    static_assert(ClusterSplits == 1 || ClusterSplits == 2 || ClusterSplits == 4 || ClusterSplits == 8,
                  "ClusterSplits must be 1, 2, 4, or 8");
    static constexpr int H = 8;
    static constexpr int kTotalHeads = 16;
    static constexpr int kCtxHeads = 16;
    static constexpr bool kIsSplitKv = false;
    static constexpr int kClusterSize = ClusterSplits;
    static constexpr int kBlock = 64;
    static constexpr int kConsumerWgs = 2;
    static constexpr int kProducerWgs = 1;
    static constexpr int kConsumerThreads = kConsumerWgs * kWarpgroup;  // 256
    static constexpr int kProducerThreads = kProducerWgs * kWarpgroup;  // 128
    static constexpr int kThreads = 3 * kWarpgroup;                     // 384
    static constexpr int kMaxUnion = 6 * kSparseMlaTopK;                // 3072
    static constexpr int kSmSlots = 256;

    // Shared memory layout (~209 KiB <= 227 KiB).
    // In ClusterSplits > 1 mode, after the KV loop completes and all 384 threads synchronize,
    // kTileOffset (128 KiB) holds [64, 512] FP32 partial O, and kP0Offset holds m_run[64] + l_run[64].
    static constexpr int kQ0Offset = 0;                                 // 64 KiB
    static constexpr int kTileBytes = kBlock * kDim * 2;                // 64 KiB per stage
    static constexpr int kTileOffset = kQ0Offset + 64 * kDim * 2;       // 2 stages x 64 KiB = 128 KiB
    static constexpr int kP0Bytes = 64 * kBlock * 2;                    // 8 KiB per stage
    static constexpr int kP0Offset = kTileOffset + 2 * kTileBytes;      // 2 stages x 8 KiB = 16 KiB
    static constexpr int kAlpha0Offset = kP0Offset + 2 * kP0Bytes;      // 2 stages x 64 floats = 512 B
    static constexpr int kInv0Offset = kAlpha0Offset;
    static constexpr int kMaskOffset = kAlpha0Offset + 2 * 64 * 4;      // 2 stages x 64 B = 128 B
    static constexpr int kMetaOffset = kMaskOffset + 2 * kBlock;        // 16 B
    static constexpr int kBarrierOffset = kMetaOffset + 16;             // 32 B (full[2], empty[2])
    static constexpr int kSwaUnionOffset = kBarrierOffset + 32;         // SwaUnion<RMax>
    static constexpr int kSharedBytes = (kSwaUnionOffset + sizeof(SwaUnion<RMax>) + 15) & ~15;
    static_assert(kSharedBytes <= 227 * 1024, "RowsS16ShadowDecodeHg2 SMEM exceeds 227 KiB SMEM limit");
    static_assert(2 * kTileBytes >= 64 * kDim * 4, "kTileOffset must hold [64, 512] FP32 for DSMEM reduce");

    static constexpr int kBarPReady0 = 1;
    static constexpr int kBarPReady1 = 2;
    static constexpr int kBarConsumers01 = 5;
    static constexpr int kBarProducer = 6;
    static constexpr int kBarInv = 7;
    static constexpr int kBarEpi0 = 8;
    static constexpr int kBarEpi1 = 9;

    static constexpr int kWg0Registers = 224;
    static constexpr int kWg1Registers = 208;
    static constexpr int kProducerRegisters = 64;
    static_assert(kWg0Registers + kWg1Registers + kProducerRegisters <= 4 * 128);

    using Mma64 = mma::Wgmma<64, mma::Type::f16>;
    using Mma256 = mma::WgmmaTransB256<mma::Type::f16>;
    using Acc64 = mma::Acc<64>;
    using Acc256 = mma::Acc<256>;
    using S16Helper = RowsS16Shadow<16, 5, false>;
    using BaseDecode = RowsS16ShadowDecode<16, 4, false>;

    __device__ __forceinline__ static mma::SharedDescriptor kmajor(const void* p) {
        return wgmma::make_shared_descriptor(p, 16, 1024, wgmma::Swizzle::bytes_128);
    }
    __device__ __forceinline__ static mma::SharedDescriptor mnmajor(const void* p) {
        return wgmma::make_shared_descriptor(p, kBlock * 128, 1024, wgmma::Swizzle::bytes_128);
    }
    __device__ __forceinline__ static mma::SharedDescriptor advance(mma::SharedDescriptor base, std::uint32_t bytes) {
        mma::SharedDescriptor r;
        asm volatile("add.s64 %0, %1, %2;" : "=l"(r.bits) : "l"(base.bits), "l"(static_cast<std::uint64_t>(bytes >> 4)));
        return r;
    }
    __device__ __forceinline__ static std::uint32_t unit_offset(std::uint32_t r, std::uint32_t u, std::uint32_t rows) {
        return (u / 8) * rows * 128 + r * 128 + (((u % 8) ^ (r % 8)) << 4);
    }
    __device__ __forceinline__ static std::uint32_t* union_slot(const DecodeShadowArguments& args) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (smid >= kSmSlots) __trap();
        return args.unions + static_cast<std::size_t>(smid) * kMaxUnion;
    }

    __device__ __forceinline__ static void load_q_hg(
        const SparseMlaInputs& in, const Group& grp, int head_base, std::uint8_t* q_smem, int ct) {
        auto cv_u4 = [](uint4 v) -> uint4 {
            auto cv = [](unsigned x) {
                return pack_half2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
            };
            return make_uint4(cv(v.x), cv(v.y), cv(v.z), cv(v.w));
        };
        constexpr int kUnits = 64 * kDim / 8;
        constexpr int kPerThread = kUnits / 256;
        uint4 raw[kPerThread];
        #pragma unroll
        for (int k = 0; k < kPerThread; ++k) {
            const int u = ct + 256 * k;
            const int m = u / 64;
            const int i = m / H;
            const int h = head_base + (m % H);
            raw[k] = make_uint4(0u, 0u, 0u, 0u);
            if (i < static_cast<int>(grp.rows) && i < RMax) {
                const auto* q = in.q.row(grp.row0 + i) + h * kDim;
                raw[k] = *reinterpret_cast<const uint4*>(q + 8 * (u % 64));
            }
        }
        #pragma unroll
        for (int k = 0; k < kPerThread; ++k) {
            const int u = ct + 256 * k;
            const int m = u / 64;
            *reinterpret_cast<uint4*>(q_smem + unit_offset(m, u % 64, 64)) = cv_u4(raw[k]);
        }
    }

    __device__ __forceinline__ static void producer(
        const DecodeShadowArguments& args, const Group& grp, std::uint8_t* smem) {
        const auto& in = args.in;
        const auto& sh = args.shadow;
        const int pt = threadIdx.x - kConsumerThreads;  // 0..127
        const int warp = pt >> 5;                       // 0..3
        const int lane = pt & 31;                       // 0..31
        const std::uint32_t smem_base = shared_address(smem);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        auto* meta = reinterpret_cast<std::uint32_t*>(smem + kMetaOffset);
        auto* su_smem = reinterpret_cast<SwaUnion<RMax>*>(smem + kSwaUnionOffset);

        if (pt == 0) *su_smem = swa_union<RMax>(in, grp);
        named_barrier(kBarProducer, kProducerThreads);

        const std::uint32_t ns = su_smem->count();
        const bool has_long = request_has_long_kv(in, grp.request);
        const std::int32_t nu_raw = has_long ? sh.union_counts[grp.request] : 0;
        const bool overflow_fallback = has_long && (nu_raw < 0);

        std::uint32_t nu = 0u;
        std::uint32_t* unions = nullptr;
        if (overflow_fallback) {
            unions = union_slot(args);
            nu = build_union_prod_wg<RMax, kConsumerThreads>(
                in, grp, unions, smem + kTileOffset + kTileBytes, kBarProducer);
        } else if (has_long && nu_raw > 0) {
            nu = static_cast<std::uint32_t>(nu_raw);
        }

        const std::uint32_t swa_blocks = (ns + kBlock - 1u) / kBlock;
        const std::uint32_t long_blocks = (nu + kBlock - 1u) / kBlock;
        const std::uint32_t total_blocks = swa_blocks + long_blocks;

        std::uint32_t b_begin = 0u;
        std::uint32_t b_end = total_blocks;
        if constexpr (ClusterSplits > 1) {
            const std::uint32_t sp = cluster_rank();
            b_begin = (total_blocks * sp) / static_cast<std::uint32_t>(ClusterSplits);
            b_end = (total_blocks * (sp + 1u)) / static_cast<std::uint32_t>(ClusterSplits);
        }
        const std::uint32_t my_blocks = (b_end > b_begin) ? (b_end - b_begin) : 0u;
        if (pt == 0) {
            meta[0] = my_blocks;
            meta[1] = nu;
        }
        if (my_blocks == 0u) {
            fence_proxy_async_shared();
            mbarrier_arrive(full + 0);
            return;
        }

        const std::uint32_t req_off = grp.request * sh.max_u;
        const std::uint32_t* page_ids = overflow_fallback ? in.pages.requests[grp.request].page_ids : nullptr;
        const std::uint32_t page_count = overflow_fallback ? in.pages.requests[grp.request].page_count : 0u;
        const std::uint32_t rows_per_page =
            overflow_fallback ? (in.pages.tokens_per_page / (in.long_kv == SparseMlaLongKv::c2 ? 2u : 1u)) : 1u;
        const int rpp_shift = overflow_fallback ? (__ffs(rows_per_page) - 1) : 0;
        const std::uint32_t rpp_mask = rows_per_page - 1u;

        for (std::uint32_t lb = 0u; lb < my_blocks; ++lb) {
            const std::uint32_t b = b_begin + lb;
            const int stage = static_cast<int>(lb & 1u);
            if (lb >= 2u) wait_phase(empty + stage, ((lb >> 1) - 1u) & 1u);

            const std::uint32_t tile_base =
                smem_base + kTileOffset + static_cast<std::uint32_t>(stage * kTileBytes);
            std::uint8_t* mask_stage = smem + kMaskOffset + stage * kBlock;

            if (b < swa_blocks) {
                const std::uint32_t base_s = b * kBlock;
                #pragma unroll 1
                for (int k_loc = 0; k_loc < 16; ++k_loc) {
                    const int u_idx = warp * 16 + k_loc;
                    const std::uint32_t s_idx = base_s + static_cast<std::uint32_t>(u_idx);
                    if (s_idx < ns) {
                        decode_shadow_load_swa_key_fp16_smem<RMax>(
                            in, *su_smem, grp.request, s_idx, tile_base, mask_stage, u_idx, lane);
                    } else {
                        S16Helper::zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                    }
                }
                fence_proxy_async_shared();
                mbarrier_arrive(full + stage);
            } else if (!overflow_fallback) {
                const std::uint32_t bl = b - swa_blocks;
                const std::uint32_t c_base = bl * kBlock;
                const std::uint32_t flat_row0 = req_off + c_base;
                if (pt < kBlock) {
                    mask_stage[pt] = sh.union_masks[flat_row0 + pt];
                }
                if (args.has_tma_map && (flat_row0 + kBlock <= sh.total_rows)) {
                    if (pt == 0) {
                        mbarrier_arrive_expect_tx_shadow(full + stage, static_cast<std::uint32_t>(kTileBytes));
                        std::uint8_t* tile_ptr = smem + kTileOffset + stage * kTileBytes;
                        #pragma unroll
                        for (int plane = 0; plane < 8; ++plane) {
                            tma_load_2d_cta_shadow(
                                tile_ptr + plane * (kBlock * 128), &args.shadow_map, full + stage,
                                plane * 64, static_cast<int>(flat_row0));
                        }
                    } else {
                        mbarrier_arrive(full + stage);
                    }
                } else {
                    #pragma unroll 1
                    for (int k_loc = 0; k_loc < 16; ++k_loc) {
                        const int u_idx = warp * 16 + k_loc;
                        const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(u_idx);
                        if (c_pos < nu) {
                            S16Helper::cp_async_fp16_row(tile_base, sh.kv, req_off + c_pos, u_idx, lane);
                        } else {
                            S16Helper::zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                        }
                    }
                    fence_proxy_async_shared();
                    cp_async_mbarrier_arrive_cta(full + stage);
                }
            } else {
                const std::uint32_t bl = b - swa_blocks;
                const std::uint32_t c_base = bl * kBlock;
                #pragma unroll 1
                for (int k_loc = 0; k_loc < 16; ++k_loc) {
                    const int u_idx = warp * 16 + k_loc;
                    const std::uint32_t c_pos = c_base + static_cast<std::uint32_t>(u_idx);
                    if (c_pos < nu) {
                        const std::uint32_t entry = __ldcg(unions + c_pos);
                        BaseDecode::decode_long_nvfp4_b1_smem(
                            in, page_ids, page_count, rpp_shift, rpp_mask,
                            entry, tile_base, mask_stage, u_idx, lane);
                    } else {
                        S16Helper::zero_key_fp16_smem(tile_base, mask_stage, u_idx, lane);
                    }
                }
                fence_proxy_async_shared();
                mbarrier_arrive(full + stage);
            }
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void epilogue_fused(
        const DecodeShadowArguments& args, const Group& grp, int head_base,
        std::uint8_t* smem, const Acc256& o, float inv0, float inv1,
        int warp, int g, int t) {
        const auto& in = args.in;
        constexpr int wg = Wg;
        constexpr std::size_t width = static_cast<std::size_t>(kTotalHeads) * kDim;
        const int rows_act = grp.rows < static_cast<std::uint32_t>(RMax) ? static_cast<int>(grp.rows) : RMax;
        auto* epi_smem = smem + kQ0Offset + wg * (64 * 256 * 2);
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * warp + g + 8 * hh;
            const int i = m / H;
            if (i >= rows_act) continue;
            const float inv = hh ? inv1 : inv0;
            const float* rope = (wg == 1) ? in.rope.row(grp.position0 + i) : nullptr;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int j = 4 * q + jj;
                    unsigned packed;
                    if constexpr (wg == 1) {
                        const int d = 256 + 8 * j + 2 * t;
                        if (d >= kRopeBegin) {
                            const float x = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh] * inv));
                            const float y = __bfloat162float(__float2bfloat16_rn(o.v[4 * j + 2 * hh + 1] * inv));
                            const int pair = (d - kRopeBegin) / 2;
                            const float c = __ldg(rope + pair);
                            const float sn = __ldg(rope + kRopePairs + pair);
                            packed = pack_bf162(fmaf(y, sn, x * c), fmaf(-x, sn, y * c));
                        } else {
                            packed = pack_bf162(o.v[4 * j + 2 * hh] * inv, o.v[4 * j + 2 * hh + 1] * inv);
                        }
                    } else {
                        packed = pack_bf162(o.v[4 * j + 2 * hh] * inv, o.v[4 * j + 2 * hh + 1] * inv);
                    }
                    const int swiz_u = j ^ (m & 31);
                    *reinterpret_cast<unsigned*>(epi_smem + (m * 512) + (swiz_u << 4) + (t << 2)) = packed;
                }
            }
        }
        named_barrier(wg == 0 ? kBarEpi0 : kBarEpi1, kWarpgroup);
        const int lane = (g << 2) + t;
        if (args.out.fp8_blk128) {
            const bool write_bf16 = (args.out.ctx_bf16.data != nullptr);
            #pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                const int m = warp * 16 + r;
                const int i = m / H;
                if (i >= rows_act) break;
                const int head = head_base + (m % H);
                const std::uint32_t row = grp.row0 + static_cast<std::uint32_t>(i);
                const int swiz_u = lane ^ (m & 31);
                const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
                const std::uint32_t head_col = static_cast<std::uint32_t>(head) * kDim + 256u * wg;
                if (write_bf16) {
                    reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + head_col)[lane] = v;
                }
                quant_store_k128_from_bf16_u4(
                    v, args.out, row, width, head_col + static_cast<std::uint32_t>(lane) * 8u, lane);
            }
            return;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int m = warp * 16 + r;
            const int i = m / H;
            if (i >= rows_act) continue;
            const int head = head_base + (m % H);
            const std::uint32_t row = grp.row0 + static_cast<std::uint32_t>(i);
            const int swiz_u = lane ^ (m & 31);
            const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
            reinterpret_cast<uint4*>(
                args.out.ctx_bf16.row(row) + static_cast<std::size_t>(head) * kDim + 256 * wg)[lane] = v;
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void consumer(
        const DecodeShadowArguments& args, const Group& grp, int head_base, std::uint8_t* smem) {
        const auto& in = args.in;
        const int ct = threadIdx.x;
        const int wt = ct % kWarpgroup;
        const int warp = wt / 32;
        const int lane = wt % 32;
        const int g = lane / 4;
        const int t = lane % 4;
        constexpr float scale2 = kSoftmaxScale * kLog2e;
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;

        load_q_hg(in, grp, head_base, smem + kQ0Offset, ct);
        fence_proxy_async_shared();
        named_barrier(kBarConsumers01, 2 * kWarpgroup);

        Acc256 o;
        #pragma unroll
        for (int i = 0; i < 128; ++i) o.v[i] = 0.0f;
        const int m0 = 16 * warp + g;

        wait_phase(full + 0, 0);
        const std::uint32_t my_blocks = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset)[0];

        if constexpr (Wg == 0) {
            float m_run[2] = {-INFINITY, -INFINITY};
            float l_run[2] = {0.0f, 0.0f};
            const int rows_act = grp.rows < static_cast<std::uint32_t>(RMax) ? static_cast<int>(grp.rows) : RMax;

            for (std::uint32_t lb = 0u; lb < my_blocks; ++lb) {
                const int stage = static_cast<int>(lb & 1u);
                if (lb > 0u) wait_phase(full + stage, (lb >> 1) & 1u);
                const std::uint8_t* tile = smem + kTileOffset + stage * kTileBytes;
                Acc64 s;
                {
                    const auto q_desc = kmajor(smem + kQ0Offset);
                    const auto k_desc = kmajor(tile);
                    wgmma::fence();
                    #pragma unroll
                    for (int kc = 0; kc < 8; ++kc) {
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const auto a = advance(q_desc, kc * 64 * 128 + ks * 32);
                            const auto bdesc = advance(k_desc, kc * kBlock * 128 + ks * 32);
                            if (kc == 0 && ks == 0) Mma64::template ss<wgmma::Accumulate::overwrite>(a, bdesc, s);
                            else Mma64::template ss<wgmma::Accumulate::add>(a, bdesc, s);
                        }
                    }
                    wgmma::commit_group();
                    wgmma::wait_group<0>();
                }

                const auto* mask_bytes = smem + kMaskOffset + stage * kBlock;
                const int row_bit0 = m0 / H;
                const int row_bit1 = (m0 + 8) / H;
                float mx[2] = {-INFINITY, -INFINITY};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned mk = *reinterpret_cast<const std::uint16_t*>(mask_bytes + 8 * j + 2 * t);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int hh = q / 2;
                        const int rb = hh ? row_bit1 : row_bit0;
                        const bool vis = (rb < rows_act) && (((mk >> (8 * (q & 1) + rb)) & 1u) != 0u);
                        const float sv = vis ? __fmul_rn(s.v[4 * j + q], scale2) : -INFINITY;
                        s.v[4 * j + q] = sv;
                        mx[hh] = fmaxf(mx[hh], sv);
                    }
                }
                float m_use[2];
                float alpha[2];
                auto* alpha0_buf = reinterpret_cast<float*>(smem + kAlpha0Offset) + stage * 64;
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
                    const float m_new = fmaxf(m_run[hh], mx[hh]);
                    m_use[hh] = m_new == -INFINITY ? 0.0f : m_new;
                    alpha[hh] = fast_exp2(m_run[hh] - m_use[hh]);
                    if (t == 0) alpha0_buf[m0 + 8 * hh] = alpha[hh];
                    m_run[hh] = m_new;
                    l_run[hh] *= alpha[hh];
                }
                unsigned pa[4][4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float p[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        p[q] = fast_exp2(s.v[4 * j + q] - m_use[q / 2]);
                        l_run[q / 2] += p[q];
                    }
                    const unsigned lo = pack_half2(p[0], p[1]);
                    const unsigned hi = pack_half2(p[2], p[3]);
                    pa[j / 2][2 * (j % 2)] = lo;
                    pa[j / 2][2 * (j % 2) + 1] = hi;
                }
                std::uint8_t* p0_smem = smem + kP0Offset + stage * kP0Bytes;
                {
                    const int mrow = 16 * warp + (lane % 8) + 8 * ((lane / 8) % 2);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int unit = 2 * ks + lane / 16;
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                                     :: "r"(shared_address(p0_smem + unit_offset(mrow, unit, 64))),
                                        "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3])
                                     : "memory");
                    }
                }
                fence_proxy_async_shared();
                named_barrier(stage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);

                if (!__all_sync(0xffffffffu, alpha[0] == 1.0f && alpha[1] == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= alpha[0];
                        o.v[4 * jj + 1] *= alpha[0];
                        o.v[4 * jj + 2] *= alpha[1];
                        o.v[4 * jj + 3] *= alpha[1];
                    }
                }
                const auto v_desc = mnmajor(tile);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    Mma256::rs(pa[ks], advance(v_desc, ks * 16 * 128), o);
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
                mbarrier_arrive(empty + stage);
            }

            if constexpr (ClusterSplits == 1) {
                float inv0[2];
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    float l = l_run[hh];
                    l += __shfl_xor_sync(0xffffffffu, l, 1);
                    l += __shfl_xor_sync(0xffffffffu, l, 2);
                    const int m = m0 + 8 * hh;
                    const float sink2 = in.sink[head_base + (m % H)] * kLog2e;
                    inv0[hh] = (m_run[hh] == -INFINITY)
                                   ? 0.0f
                                   : __frcp_rn(l + exp2f(sink2 - m_run[hh]));
                }
                named_barrier(kBarConsumers01, 2 * kWarpgroup);
                if (t == 0) {
                    auto* inv0_buf = reinterpret_cast<float*>(smem + kInv0Offset);
                    inv0_buf[m0] = inv0[0];
                    inv0_buf[m0 + 8] = inv0[1];
                }
                bar_arrive(kBarInv, 2 * kWarpgroup);
                allow_dependent_grid();
                epilogue_fused<0>(args, grp, head_base, smem, o, inv0[0], inv0[1], warp, g, t);
            } else {
                // Ensure producer WG has exited and no longer touches kTileOffset before staging FP32 O.
                __syncthreads();
                float* m_smem = reinterpret_cast<float*>(smem + kP0Offset);
                float* l_smem = m_smem + 64;
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    float l = l_run[hh];
                    l += __shfl_xor_sync(0xffffffffu, l, 1);
                    l += __shfl_xor_sync(0xffffffffu, l, 2);
                    if (t == 0) {
                        m_smem[m0 + 8 * hh] = m_run[hh];
                        l_smem[m0 + 8 * hh] = l;
                    }
                }
                float* o_smem = reinterpret_cast<float*>(smem + kTileOffset);
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int m = m0 + 8 * hh;
                    if (m / H < rows_act) {
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            const int d = 8 * j + 2 * t;
                            o_smem[m * kDim + d] = o.v[4 * j + 2 * hh];
                            o_smem[m * kDim + d + 1] = o.v[4 * j + 2 * hh + 1];
                        }
                    }
                }
            }
        } else {
            const int rows_act = grp.rows < static_cast<std::uint32_t>(RMax) ? static_cast<int>(grp.rows) : RMax;
            for (std::uint32_t lb = 0u; lb < my_blocks; ++lb) {
                const int stage = static_cast<int>(lb & 1u);
                if (lb > 0u) wait_phase(full + stage, (lb >> 1) & 1u);
                const std::uint8_t* tile = smem + kTileOffset + stage * kTileBytes;
                named_barrier(stage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                const auto* alpha0_buf = reinterpret_cast<const float*>(smem + kAlpha0Offset) + stage * 64;
                const float a0 = alpha0_buf[m0];
                const float a1 = alpha0_buf[m0 + 8];
                if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; ++jj) {
                        o.v[4 * jj] *= a0;
                        o.v[4 * jj + 1] *= a0;
                        o.v[4 * jj + 2] *= a1;
                        o.v[4 * jj + 3] *= a1;
                    }
                }
                const auto p_desc = kmajor(smem + kP0Offset + stage * kP0Bytes);
                const auto v_desc = mnmajor(tile + 4 * kBlock * 128);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    Mma256::ss(advance(p_desc, ks * 32), advance(v_desc, ks * 16 * 128), o);
                }
                wgmma::commit_group();
                wgmma::wait_group<0>();
                mbarrier_arrive(empty + stage);
            }
            if constexpr (ClusterSplits == 1) {
                named_barrier(kBarConsumers01, 2 * kWarpgroup);
                named_barrier(kBarInv, 2 * kWarpgroup);
                allow_dependent_grid();
                const auto* inv0_buf = reinterpret_cast<const float*>(smem + kInv0Offset);
                epilogue_fused<1>(args, grp, head_base, smem, o, inv0_buf[m0], inv0_buf[m0 + 8], warp, g, t);
            } else {
                __syncthreads();
                float* o_smem = reinterpret_cast<float*>(smem + kTileOffset);
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int m = m0 + 8 * hh;
                    if (m / H < rows_act) {
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            const int d = 256 + 8 * j + 2 * t;
                            o_smem[m * kDim + d] = o.v[4 * j + 2 * hh];
                            o_smem[m * kDim + d + 1] = o.v[4 * j + 2 * hh + 1];
                        }
                    }
                }
            }
        }
    }

    __device__ __forceinline__ static void cluster_dsmem_reduce_and_store(
        const DecodeShadowArguments& args, const Group& grp, int head_base, std::uint8_t* smem) {
        const std::uint32_t sp = cluster_rank();
        const int tid = threadIdx.x;        // 0..383 (6 groups of 64 threads)
        const int row_slot = tid >> 6;      // 0..5
        const int lane64 = tid & 63;        // 0..63 -> 8 dims [lane64*8, lane64*8+8)
        const int lane32 = lane64 & 31;
        const int d0 = lane64 * 8;
        const int rows_act = grp.rows < static_cast<std::uint32_t>(RMax) ? static_cast<int>(grp.rows) : RMax;
        const int total_m = rows_act * H;

        const float* m_smem = reinterpret_cast<const float*>(smem + kP0Offset);
        const float* l_smem = m_smem + 64;
        const float* o_smem = reinterpret_cast<const float*>(smem + kTileOffset);
        constexpr std::size_t width = static_cast<std::size_t>(kTotalHeads) * kDim;

        allow_dependent_grid();

        for (int idx = static_cast<int>(sp) + row_slot * ClusterSplits;
             idx < total_m;
             idx += 6 * ClusterSplits) {
            const int m = idx;
            const int i = m / H;
            const int head = head_base + (m % H);
            const std::uint32_t row = grp.row0 + static_cast<std::uint32_t>(i);

            float m_g = -INFINITY;
            float ms_arr[ClusterSplits];
            #pragma unroll
            for (int s = 0; s < ClusterSplits; ++s) {
                ms_arr[s] = ld_cluster_f32(remote_address(m_smem + m, static_cast<std::uint32_t>(s)));
                m_g = fmaxf(m_g, ms_arr[s]);
            }

            float l_sum = 0.0f;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (m_g > -INFINITY) {
                #pragma unroll
                for (int s = 0; s < ClusterSplits; ++s) {
                    if (ms_arr[s] > -INFINITY) {
                        const float scale_s = exp2f(ms_arr[s] - m_g);
                        const float ls = ld_cluster_f32(remote_address(l_smem + m, static_cast<std::uint32_t>(s)));
                        l_sum = fmaf(scale_s, ls, l_sum);
                        if (scale_s > 0.0f) {
                            const float* op = o_smem + m * kDim + d0;
                            const float4 v0 = ld_cluster_f4(remote_address(op, static_cast<std::uint32_t>(s)));
                            const float4 v1 = ld_cluster_f4(remote_address(op + 4, static_cast<std::uint32_t>(s)));
                            acc[0] = fmaf(scale_s, v0.x, acc[0]);
                            acc[1] = fmaf(scale_s, v0.y, acc[1]);
                            acc[2] = fmaf(scale_s, v0.z, acc[2]);
                            acc[3] = fmaf(scale_s, v0.w, acc[3]);
                            acc[4] = fmaf(scale_s, v1.x, acc[4]);
                            acc[5] = fmaf(scale_s, v1.y, acc[5]);
                            acc[6] = fmaf(scale_s, v1.z, acc[6]);
                            acc[7] = fmaf(scale_s, v1.w, acc[7]);
                        }
                    }
                }
            }

            const float sink2 = __ldg(args.in.sink + head) * kLog2e;
            const float inv = (m_g == -INFINITY) ? 0.0f : __frcp_rn(l_sum + exp2f(sink2 - m_g));
            const float* rope = (d0 >= kRopeBegin) ? args.in.rope.row(grp.position0 + static_cast<std::uint32_t>(i)) : nullptr;

            unsigned packed[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int d = d0 + 2 * p;
                if (d >= kRopeBegin) {
                    const float x = __bfloat162float(__float2bfloat16_rn(acc[2 * p] * inv));
                    const float y = __bfloat162float(__float2bfloat16_rn(acc[2 * p + 1] * inv));
                    const int pair = (d - kRopeBegin) / 2;
                    const float cs = __ldg(rope + pair);
                    const float sn = __ldg(rope + kRopePairs + pair);
                    packed[p] = pack_bf162(fmaf(y, sn, x * cs), fmaf(-x, sn, y * cs));
                } else {
                    packed[p] = pack_bf162(acc[2 * p] * inv, acc[2 * p + 1] * inv);
                }
            }

            const uint4 v = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            const std::uint32_t col_base = static_cast<std::uint32_t>(head) * kDim + static_cast<std::uint32_t>(d0);
            if (args.out.fp8_blk128) {
                if (args.out.ctx_bf16.data != nullptr) {
                    reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + col_base)[0] = v;
                }
                quant_store_k128_from_bf16_u4(v, args.out, row, width, col_base, lane32);
            } else {
                reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + col_base)[0] = v;
            }
        }
    }

    __device__ __forceinline__ static void run(const DecodeShadowArguments& args, std::uint32_t cap) {
        extern __shared__ unsigned char raw_shared[];
        std::uint8_t* smem = raw_shared;
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        const auto& in = args.in;

        wait_prerequisite_grid();
        const std::uint32_t req = blockIdx.x;
        const int head_base = static_cast<int>(blockIdx.z) * H;
        const std::uint32_t live_req = live_requests(in);
        const std::uint32_t live_r = live_rows(in, cap);
        if (req >= live_req) {
            allow_dependent_grid();
            return;
        }
        auto span = in.query_spans[req];
        if (span.row_begin >= live_r || span.row_count == 0u) {
            allow_dependent_grid();
            return;
        }
        span.row_count = min_u32(span.row_count, live_r - span.row_begin);
        const Group grp{req, span.row_begin, span.row_count, span.first_position, span};

        if (in.swa_current[grp.request].ring.block.data == nullptr &&
            in.swa_history[grp.request].ring.block.data == nullptr &&
            !request_has_long_kv(in, grp.request)) {
            allow_dependent_grid();
            if constexpr (ClusterSplits == 1) {
                zero_ctx_rows<kTotalHeads, kThreads>(args.out, grp.row0, grp.rows, head_base, H, threadIdx.x);
            } else {
                if (cluster_rank() == 0u) {
                    zero_ctx_rows<kTotalHeads, kThreads>(args.out, grp.row0, grp.rows, head_base, H, threadIdx.x);
                }
            }
            return;
        }

        if (threadIdx.x == 0) {
            if (args.has_tma_map) prefetch_tensor_map(&args.shadow_map);
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                mbarrier_init(full + s, kProducerThreads);
                mbarrier_init(empty + s, kConsumerThreads);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x >= kConsumerThreads) {
            set_max_registers_dec<kProducerRegisters>();
            producer(args, grp, smem);
            if constexpr (ClusterSplits > 1) {
                __syncthreads();
            } else {
                return;
            }
        } else if (threadIdx.x < kWarpgroup) {
            set_max_registers_inc<kWg0Registers>();
            consumer<0>(args, grp, head_base, smem);
            set_max_registers_dec<kProducerRegisters>();
        } else {
            set_max_registers_inc<kWg1Registers>();
            consumer<1>(args, grp, head_base, smem);
            set_max_registers_dec<kProducerRegisters>();
        }

        if constexpr (ClusterSplits > 1) {
            cluster_sync();
            cluster_dsmem_reduce_and_store(args, grp, head_base, smem);
            cluster_sync();
        }
    }
};

template <class Kernel>
__global__ void __launch_bounds__(Kernel::kThreads, 1) decode_shadow_mla_kernel(
    const __grid_constant__ DecodeShadowArguments args, std::uint32_t cap) {
    wait_prerequisite_grid();
    if constexpr (!Kernel::kIsSplitKv) {
        if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u) {
            const std::uint32_t valid_rows = live_rows(args.in, cap);
            zero_fp8_blk128_tail_scales<Kernel::kCtxHeads>(args.out, valid_rows, threadIdx.x, Kernel::kThreads);
        }
    }
    Kernel::run(args, cap);
}

// Split-KV reduction kernel for RowsS16ShadowDecode<16, R, true>.
// Grid: (cap, 16), Block: 64 threads (2 warps = 4 half-warps = 4 x 128 dims).
__global__ void __launch_bounds__(64) reduce_decode_shadow_split_kv_kernel(
    const __grid_constant__ DecodeShadowArguments args, std::uint32_t cap) {
    wait_prerequisite_grid();
    const std::uint32_t valid_rows = live_rows(args.in, cap);
    if (blockIdx.x == 0u && blockIdx.y == 0u) {
        zero_fp8_blk128_tail_scales<16>(args.out, valid_rows, threadIdx.x, 64);
    }
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t head = blockIdx.y;
    if (row >= valid_rows || head >= 16u) {
        allow_dependent_grid();
        return;
    }

    const std::uint32_t splits = args.splits;
    const int tid = threadIdx.x;  // 0..63 -> 8 dims [tid*8, tid*8+8)
    const int lane = tid & 31;
    const int d0 = tid * 8;

    float m_g = -INFINITY;
    for (std::uint32_t s = 0u; s < splits; ++s) {
        const float ms = args.m_part[(static_cast<std::size_t>(row) * splits + s) * 16u + head];
        m_g = fmaxf(m_g, ms);
    }

    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (m_g > -INFINITY) {
        for (std::uint32_t s = 0u; s < splits; ++s) {
            const std::size_t ml_off = (static_cast<std::size_t>(row) * splits + s) * 16u + head;
            const float ms = args.m_part[ml_off];
            if (ms > -INFINITY) {
                const float scale_s = exp2f(ms - m_g);
                l_sum = fmaf(scale_s, args.l_part[ml_off], l_sum);
                if (scale_s > 0.0f) {
                    const float* op = args.o_part + ml_off * kDim + d0;
                    const float4 v0 = *reinterpret_cast<const float4*>(op);
                    const float4 v1 = *reinterpret_cast<const float4*>(op + 4);
                    acc[0] = fmaf(scale_s, v0.x, acc[0]);
                    acc[1] = fmaf(scale_s, v0.y, acc[1]);
                    acc[2] = fmaf(scale_s, v0.z, acc[2]);
                    acc[3] = fmaf(scale_s, v0.w, acc[3]);
                    acc[4] = fmaf(scale_s, v1.x, acc[4]);
                    acc[5] = fmaf(scale_s, v1.y, acc[5]);
                    acc[6] = fmaf(scale_s, v1.z, acc[6]);
                    acc[7] = fmaf(scale_s, v1.w, acc[7]);
                }
            }
        }
    }

    const float sink2 = __ldg(args.in.sink + head) * kLog2e;
    const float inv = (m_g == -INFINITY) ? 0.0f : __frcp_rn(l_sum + exp2f(sink2 - m_g));

    const float* rope = nullptr;
    if (d0 >= kRopeBegin) {
        const std::uint32_t req = args.in.row_requests != nullptr ? args.in.row_requests[row] : row;
        const auto span = args.in.query_spans[req];
        const std::uint32_t pos = span.first_position + (row - span.row_begin);
        rope = args.in.rope.row(pos);
    }

    unsigned packed[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int d = d0 + 2 * p;
        if (d >= kRopeBegin) {
            const float x = __bfloat162float(__float2bfloat16_rn(acc[2 * p] * inv));
            const float y = __bfloat162float(__float2bfloat16_rn(acc[2 * p + 1] * inv));
            const int pair = (d - kRopeBegin) / 2;
            const float cs = __ldg(rope + pair);
            const float sn = __ldg(rope + kRopePairs + pair);
            packed[p] = pack_bf162(fmaf(y, sn, x * cs), fmaf(-x, sn, y * cs));
        } else {
            packed[p] = pack_bf162(acc[2 * p] * inv, acc[2 * p + 1] * inv);
        }
    }

    allow_dependent_grid();
    const uint4 v = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    const std::uint32_t col_base = head * kDim + static_cast<std::uint32_t>(d0);
    if (args.out.fp8_blk128) {
        if (args.out.ctx_bf16.data != nullptr) {
            reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + col_base)[0] = v;
        }
        quant_store_k128_from_bf16_u4(v, args.out, row, static_cast<std::size_t>(16u) * kDim, col_base, lane);
    } else {
        reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + col_base)[0] = v;
    }
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla::shadow
