#pragma once

// High-throughput SM90a Prefill SparseMLA kernel (PrefillWgmmaBm64).
//
// Design:
// - Two-phase execution for long-range KV (C1/C2):
//   1. High-occupancy pre-pass (`build_unions_prepass_kernel<R>`) performs
//      bank-conflict-free parallel Merge-Path union deduplication in ascending
//      key order and resolves logical positions through the request page table
//      into packed 24-bit physical latent row slots + 8-bit row masks. Slices
//      are indexed by `grp.row0`, bounding workspace strictly by `cap * 512`
//      entries regardless of `R` or ragged `request_count`.
//   2. Main kernel (`PrefillWgmmaBm64<Heads, R>`) runs 4 warpgroups (512
//      threads: WG0 QK^T+Softmax+PV0_rs at 192 regs, WG1 PV1_ss at 160 regs,
//      2 Producer WGs at 80 regs) with zero in-CTA union stalls, zero page-table
//      indirection, zero register spills, streaming L2-preserving Q loads and
//      BF16/FP8_BLK128 stores, and L2::256B NVFP4 latent prefetch.
// - SWA-only layers skip the pre-pass completely (0 workspace bytes).

#include "common/kv_format.cuh"
#include "sparse_mla_common.cuh"
#include "sparse_mla_rows.cuh"
#include "sparse_mla_rows_wgmma.cuh"

#include <type_traits>

namespace deepseek_v41::kernels::sm90a::sparse_mla::prefill {

using namespace rows;

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_global_256b_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned ld_global_u8(const void* p) {
    unsigned v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st4_global_cs(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st2_global_cs(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                 :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st1_global_cs(void* p, std::uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void quant_store_k128_from_bf16_u4_cs(
    uint4 v,
    const SparseMlaOutputs& out,
    std::uint32_t row,
    std::size_t row_width,
    std::uint32_t col_base,
    int lane) {
    const float f0 = __uint_as_float(v.x << 16);
    const float f1 = __uint_as_float(v.x & 0xffff0000u);
    const float f2 = __uint_as_float(v.y << 16);
    const float f3 = __uint_as_float(v.y & 0xffff0000u);
    const float f4 = __uint_as_float(v.z << 16);
    const float f5 = __uint_as_float(v.z & 0xffff0000u);
    const float f6 = __uint_as_float(v.w << 16);
    const float f7 = __uint_as_float(v.w & 0xffff0000u);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
        fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    const unsigned hw_mask = (lane & 16) ? 0xffff0000u : 0x0000ffffu;
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));

    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    const float inv = __fdividef(1.0f, scale);
    const uint2 q = make_uint2(
        fp8x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv),
        fp8x4(f4 * inv, f5 * inv, f6 * inv, f7 * inv));
    st2_global_cs(out.ctx + static_cast<std::size_t>(row) * row_width + col_base, q);
    if ((lane & 15) == 0) {
        st1_global_cs(
            reinterpret_cast<std::uint32_t*>(out.ctx_scales) +
                static_cast<std::size_t>(col_base >> 7) * out.scale_rows + row,
            __float_as_uint(scale));
    }
}

__host__ __device__ __forceinline__ std::size_t align_up_256_prefill(std::size_t n) {
    return (n + 255u) & ~static_cast<std::size_t>(255u);
}

__host__ __device__ __forceinline__ std::size_t prefill_unions_region_bytes(std::uint32_t cap) {
    return align_up_256_prefill(static_cast<std::size_t>(cap) * kSparseMlaTopK * sizeof(std::uint64_t));
}

__host__ __device__ __forceinline__ std::size_t prefill_counts_region_bytes(std::uint32_t cap) {
    return align_up_256_prefill(static_cast<std::size_t>(cap) * sizeof(std::uint32_t));
}

__host__ __device__ __forceinline__ std::size_t prefill_total_workspace_bytes(std::uint32_t cap) {
    return prefill_unions_region_bytes(cap) + prefill_counts_region_bytes(cap);
}

// Parallel Merge-Path deduplicating merge of two ascending-sorted packed
// (pos | mask << 24) arrays A[0..na) and B[0..nb). Odd per-thread scratch
// stride eliminates SMEM bank conflicts, and register-cached boundary positions
// avoid repeated SMEM lookbacks. When ResolveToGlobal is true, physical-slot
// resolution is fused directly into the coalesced global write.
template <int NThreads, int MaxPerThread, bool ResolveToGlobal, typename DstT, class ResolveFn>
__device__ __forceinline__ std::uint32_t merge_dedup_sorted_fast(
    const std::uint32_t* __restrict__ A,
    std::uint32_t na,
    const std::uint32_t* __restrict__ B,
    std::uint32_t nb,
    DstT* __restrict__ dst,
    std::uint32_t* __restrict__ tmp_smem,
    std::uint32_t* __restrict__ scan_buf,
    int tid,
    int bar_id,
    ResolveFn&& resolve_fn) {
    constexpr int kWarps = NThreads / 32;
    constexpr int kStride = MaxPerThread + 1;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const std::uint32_t total_in = na + nb;
    if (total_in == 0u) return 0u;

    const std::uint32_t per_t = (total_in + static_cast<std::uint32_t>(NThreads) - 1u) /
                                static_cast<std::uint32_t>(NThreads);
    const std::uint32_t d0 = min_u32(static_cast<std::uint32_t>(tid) * per_t, total_in);
    const std::uint32_t d1 = min_u32(d0 + per_t, total_in);

    std::uint32_t lo = (d0 > nb) ? (d0 - nb) : 0u;
    std::uint32_t hi = (d0 < na) ? d0 : na;
    while (lo < hi) {
        const std::uint32_t mid = (lo + hi) >> 1;
        const std::uint32_t j = d0 - mid;
        if ((A[mid] & 0xffffffu) <= (B[j - 1u] & 0xffffffu)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    std::uint32_t a = lo;
    std::uint32_t b = d0 - lo;

    std::uint32_t prev_a = (a > 0u) ? (A[a - 1u] & 0xffffffu) : 0xffffffffu;
    std::uint32_t prev_b = (b > 0u) ? (B[b - 1u] & 0xffffffu) : 0xffffffffu;
    std::uint32_t cur_a = (a < na) ? A[a] : 0xffffffffu;
    std::uint32_t cur_b = (b < nb) ? B[b] : 0xffffffffu;

    std::uint32_t* local_out = tmp_smem + static_cast<std::uint32_t>(tid) * kStride;
    int local_cnt = 0;
    const std::uint32_t steps = d1 - d0;
    for (std::uint32_t s = 0u; s < steps; ++s) {
        const std::uint32_t pa = cur_a & 0xffffffu;
        const std::uint32_t pb = cur_b & 0xffffffu;
        const bool take_a = (a < na) && (b >= nb || pa <= pb);
        if (take_a) {
            const bool dup_a = (pa == prev_a);
            prev_a = pa;
            ++a;
            if (!dup_a) {
                std::uint32_t entry = cur_a;
                if (b < nb && pb == pa) entry |= (cur_b & 0xff000000u);
                local_out[local_cnt++] = entry;
            }
            cur_a = (a < na) ? A[a] : 0xffffffffu;
        } else {
            const bool dup_b = (pb == prev_b) || (pb == prev_a);
            prev_b = pb;
            ++b;
            if (!dup_b) local_out[local_cnt++] = cur_b;
            cur_b = (b < nb) ? B[b] : 0xffffffffu;
        }
    }

    std::uint32_t incl = static_cast<std::uint32_t>(local_cnt);
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const std::uint32_t v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += v;
    }
    if (lane == 31) scan_buf[warp] = incl;
    named_barrier(bar_id, NThreads);

    std::uint32_t warp_base = 0u;
    std::uint32_t total_out = 0u;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        const std::uint32_t c = scan_buf[w];
        if (w < warp) warp_base += c;
        total_out += c;
    }
    const std::uint32_t out_idx = warp_base + incl - static_cast<std::uint32_t>(local_cnt);
    if constexpr (ResolveToGlobal) {
        for (int i = 0; i < local_cnt; ++i) {
            dst[out_idx + static_cast<std::uint32_t>(i)] = resolve_fn(local_out[i]);
        }
    } else {
        for (int i = 0; i < local_cnt; ++i) {
            dst[out_idx + static_cast<std::uint32_t>(i)] = local_out[i];
        }
        named_barrier(bar_id, NThreads);
    }
    return total_out;
}

template <int R>
struct PrepassSmem;

template <>
struct PrepassSmem<1> {
    std::uint32_t dummy[1];
};

template <>
struct PrepassSmem<2> {
    std::uint32_t lists[2 * kSparseMlaTopK];
    std::uint32_t tmp_smem[256 * 9];
    std::uint32_t scan[20];
};

template <>
struct PrepassSmem<4> {
    std::uint32_t lists[4 * kSparseMlaTopK];
    std::uint32_t pair01[2 * kSparseMlaTopK];
    std::uint32_t pair23[2 * kSparseMlaTopK];
    std::uint32_t tmp_smem[256 * 9];
    std::uint32_t scan[20];
};

template <>
struct PrepassSmem<8> {
    std::uint32_t buf_a[8 * kSparseMlaTopK];
    std::uint32_t buf_b[8 * kSparseMlaTopK];
    std::uint32_t tmp_smem[256 * 17];
    std::uint32_t scan[24];
};

template <int R>
__global__ void __launch_bounds__(256, (R == 8 ? 2 : 4))
build_unions_prepass_kernel(
    const __grid_constant__ SparseMlaInputs in,
    std::uint32_t cap,
    std::uint64_t* __restrict__ out_unions,
    std::uint32_t* __restrict__ out_counts) {
    extern __shared__ unsigned char prepass_raw_smem[];
    auto& sm = *reinterpret_cast<PrepassSmem<R>*>(prepass_raw_smem);

    const std::uint32_t g = blockIdx.x;
    const int tid = threadIdx.x;
    wait_prerequisite_grid();

    Group grp;
    if (!find_group<R, true>(in, g, grp, cap)) {
        allow_dependent_grid();
        return;
    }
    if (!request_has_long_kv(in, grp.request) || grp.rows == 0u) {
        if (tid == 0) out_counts[grp.row0] = 0u;
        allow_dependent_grid();
        return;
    }

    const std::uint32_t active_rows = grp.rows;
    const std::uint32_t* page_ids = in.pages.requests[grp.request].page_ids;
    const std::uint32_t page_count = in.pages.requests[grp.request].page_count;
    const std::uint32_t rows_per_page =
        in.pages.tokens_per_page / (in.long_kv == SparseMlaLongKv::c2 ? 2u : 1u);
    const int rpp_shift = __ffs(rows_per_page) - 1;
    const std::uint32_t rpp_mask = rows_per_page - 1u;
    const std::uint32_t latent_num_pages = in.latent.num_pages;

    // Slice indexed by grp.row0 guarantees disjointness and <= cap * 512 entries
    // for arbitrary ragged batches and request counts. Packed as 64-bit
    // (row_mask << 56) | (phys_page << rpp_shift) | row_in_page so physical
    // page pools of any size (including >262K pages on C1) never truncate.
    std::uint64_t* g_out = out_unions + static_cast<std::size_t>(grp.row0) * kSparseMlaTopK;

    auto resolve_entry = [&](std::uint32_t e) -> std::uint64_t {
        const std::uint32_t pos = e & 0xffffffu;
        if (pos == 0x00ffffffu) return 0ull;
        const std::uint32_t p_idx = pos >> rpp_shift;
        if (p_idx < page_count) {
            const std::uint32_t pg = page_ids[p_idx];
            if (pg < latent_num_pages) {
                const std::uint64_t slot =
                    (static_cast<std::uint64_t>(pg) << rpp_shift) | static_cast<std::uint64_t>(pos & rpp_mask);
                const std::uint64_t mask = static_cast<std::uint64_t>(e >> 24u);
                return slot | (mask << 56u);
            }
        }
        return 0ull;
    };
    auto sanitize_pos = [](std::uint32_t v) -> std::uint32_t {
        return (v >= 0x00ffffffu) ? 0x00ffffffu : v;
    };

    if constexpr (R == 1) {
        const std::int32_t rc = *reinterpret_cast<const std::int32_t*>(in.topk_counts + grp.row0);
        const std::uint32_t cnt = rc > 0 ? min_u32(static_cast<std::uint32_t>(rc), kSparseMlaTopK) : 0u;
        const std::uint32_t* src = in.topk_positions.row(grp.row0);
        constexpr std::uint32_t tag = 1u << 24u;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const std::uint32_t i = static_cast<std::uint32_t>(tid + p * 256);
            if (i < cnt) g_out[i] = resolve_entry(sanitize_pos(src[i]) | tag);
        }
        if (tid == 0) out_counts[grp.row0] = cnt;
        allow_dependent_grid();
        return;
    } else {
        std::uint32_t cnts[R];
        bool all_full_aligned = (active_rows == static_cast<std::uint32_t>(R));
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (static_cast<std::uint32_t>(r) < active_rows) {
                const std::int32_t rc = *reinterpret_cast<const std::int32_t*>(in.topk_counts + grp.row0 + r);
                cnts[r] = rc > 0 ? min_u32(static_cast<std::uint32_t>(rc), kSparseMlaTopK) : 0u;
                const auto* src = in.topk_positions.row(grp.row0 + r);
                if (cnts[r] != kSparseMlaTopK || (reinterpret_cast<std::uintptr_t>(src) & 15u) != 0u) {
                    all_full_aligned = false;
                }
            } else {
                cnts[r] = 0u;
            }
        }

        std::uint32_t* lists = [&]() -> std::uint32_t* {
            if constexpr (R == 8) return sm.buf_a;
            else return sm.lists;
        }();

        if (all_full_aligned) {
            const int rbase = tid >> 7;
            const int c0 = tid & 127;
            #pragma unroll
            for (int k = 0; k < R / 2; ++k) {
                const int r = rbase + 2 * k;
                const uint4 v = *(reinterpret_cast<const uint4*>(in.topk_positions.row(grp.row0 + r)) + c0);
                const std::uint32_t tg = 1u << (24u + r);
                *reinterpret_cast<uint4*>(lists + r * kSparseMlaTopK + c0 * 4) = make_uint4(
                    sanitize_pos(v.x) | tg, sanitize_pos(v.y) | tg,
                    sanitize_pos(v.z) | tg, sanitize_pos(v.w) | tg);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (static_cast<std::uint32_t>(r) < active_rows) {
                    const std::uint32_t* src = in.topk_positions.row(grp.row0 + r);
                    const std::uint32_t tag = 1u << (24u + r);
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const std::uint32_t i = static_cast<std::uint32_t>(tid + p * 256);
                        if (i < cnts[r]) lists[r * kSparseMlaTopK + i] = sanitize_pos(src[i]) | tag;
                    }
                }
            }
        }
        if (tid == 0) sm.scan[16] = 0u;
        __syncthreads();

        if (active_rows == 1u) {
            const std::uint32_t cnt0 = cnts[0];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const std::uint32_t i = static_cast<std::uint32_t>(tid + p * 256);
                if (i < cnt0) g_out[i] = resolve_entry(lists[i]);
            }
            if (tid == 0) out_counts[grp.row0] = cnt0;
            allow_dependent_grid();
            return;
        }

        // Fast 1-pass check for identical top-k across all active rows.
        bool same_cnts = true;
        #pragma unroll
        for (int r = 1; r < R; ++r) {
            if (static_cast<std::uint32_t>(r) < active_rows && cnts[r] != cnts[0]) same_cnts = false;
        }
        if (same_cnts && cnts[0] > 0u) {
            const std::uint32_t cnt0 = cnts[0];
            bool diff = false;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const std::uint32_t i = static_cast<std::uint32_t>(tid + p * 256);
                if (i < cnt0) {
                    const std::uint32_t bp = lists[i] & 0xffffffu;
                    #pragma unroll
                    for (int r = 1; r < R; ++r) {
                        if (static_cast<std::uint32_t>(r) < active_rows &&
                            (lists[r * kSparseMlaTopK + i] & 0xffffffu) != bp) {
                            diff = true;
                        }
                    }
                }
            }
            if (__any_sync(0xffffffffu, diff) && (tid & 31) == 0) sm.scan[16] = 1u;
            __syncthreads();
            if (sm.scan[16] == 0u) {
                const std::uint32_t fm = ((1u << active_rows) - 1u) << 24u;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const std::uint32_t i = static_cast<std::uint32_t>(tid + p * 256);
                    if (i < cnt0) g_out[i] = resolve_entry((lists[i] & 0xffffffu) | fm);
                }
                if (tid == 0) out_counts[grp.row0] = cnt0;
                allow_dependent_grid();
                return;
            }
        }

        auto noop = [](std::uint32_t e) { return e; };
        std::uint32_t nu = 0u;
        if constexpr (R == 2) {
            nu = merge_dedup_sorted_fast<256, 8, true>(
                lists, cnts[0], lists + kSparseMlaTopK, cnts[1],
                g_out, sm.tmp_smem, sm.scan, tid, 1, resolve_entry);
        } else if constexpr (R == 4) {
            if (active_rows == 2u) {
                nu = merge_dedup_sorted_fast<256, 8, true>(
                    lists, cnts[0], lists + kSparseMlaTopK, cnts[1],
                    g_out, sm.tmp_smem, sm.scan, tid, 1, resolve_entry);
            } else {
                if (tid < 128) {
                    const std::uint32_t n01 = merge_dedup_sorted_fast<128, 8, false>(
                        lists, cnts[0], lists + kSparseMlaTopK, cnts[1],
                        sm.pair01, sm.tmp_smem, sm.scan, tid, 2, noop);
                    if (tid == 0) sm.scan[12] = n01;
                } else if (active_rows == 4u) {
                    const std::uint32_t n23 = merge_dedup_sorted_fast<128, 8, false>(
                        lists + 2 * kSparseMlaTopK, cnts[2], lists + 3 * kSparseMlaTopK, cnts[3],
                        sm.pair23, sm.tmp_smem + 128 * 9, sm.scan + 4, tid - 128, 3, noop);
                    if (tid == 128) sm.scan[13] = n23;
                } else {
                    if (tid == 128) sm.scan[13] = cnts[2];
                }
                __syncthreads();
                const std::uint32_t n01 = sm.scan[12];
                const std::uint32_t n23 = sm.scan[13];
                const std::uint32_t* src2 = (active_rows == 4u) ? sm.pair23 : (lists + 2 * kSparseMlaTopK);
                nu = merge_dedup_sorted_fast<256, 8, true>(
                    sm.pair01, n01, src2, n23, g_out, sm.tmp_smem, sm.scan, tid, 1, resolve_entry);
            }
        } else {
            static_assert(R == 8);
            const int g4 = tid >> 6;
            const int lt4 = tid & 63;
            const int bar4 = 2 + g4;
            const std::uint32_t n1 = merge_dedup_sorted_fast<64, 16, false>(
                sm.buf_a + (2 * g4) * kSparseMlaTopK, cnts[2 * g4],
                sm.buf_a + (2 * g4 + 1) * kSparseMlaTopK, cnts[2 * g4 + 1],
                sm.buf_b + g4 * (2 * kSparseMlaTopK), sm.tmp_smem + g4 * (64 * 17),
                sm.scan + 2 * g4, lt4, bar4, noop);
            if (lt4 == 0) sm.scan[8 + g4] = n1;
            __syncthreads();

            if (tid < 128) {
                const std::uint32_t n2 = merge_dedup_sorted_fast<128, 16, false>(
                    sm.buf_b, sm.scan[8], sm.buf_b + 2 * kSparseMlaTopK, sm.scan[9],
                    sm.buf_a, sm.tmp_smem, sm.scan, tid, 2, noop);
                if (tid == 0) sm.scan[12] = n2;
            } else {
                const std::uint32_t n2 = merge_dedup_sorted_fast<128, 16, false>(
                    sm.buf_b + 4 * kSparseMlaTopK, sm.scan[10], sm.buf_b + 6 * kSparseMlaTopK, sm.scan[11],
                    sm.buf_a + 4 * kSparseMlaTopK, sm.tmp_smem + 128 * 17, sm.scan + 4, tid - 128, 3, noop);
                if (tid == 128) sm.scan[13] = n2;
            }
            __syncthreads();

            nu = merge_dedup_sorted_fast<256, 16, true>(
                sm.buf_a, sm.scan[12], sm.buf_a + 4 * kSparseMlaTopK, sm.scan[13],
                g_out, sm.tmp_smem, sm.scan, tid, 1, resolve_entry);
        }
        if (tid == 0) out_counts[grp.row0] = nu;
        allow_dependent_grid();
    }
}

template <int Heads, int R, CtxForm Ctx = CtxForm::bf16_raw>
struct PrefillWgmmaBm64 {
    static constexpr int H = Heads;
    static constexpr int kCtxHeads = Heads;
    static_assert(R * H <= 64 && R >= 1 && R <= 8);
    static_assert(Ctx == CtxForm::bf16_raw);

    static constexpr int kBlock = 64;
    static constexpr int kProducerWgs = 2;
    static constexpr int kProducerThreads = kProducerWgs * kWarpgroup;  // 256
    static constexpr int kThreads = (2 + kProducerWgs) * kWarpgroup;    // 512

    // Shared memory layout (from 1024-aligned base, ~215 KiB <= 227 KiB).
    static constexpr int kQOffset = 0;                                    // 65,536 B (64 KiB)
    static constexpr int kTileBytes = kBlock * kDim * 2;                  // 65,536 B/stage
    static constexpr int kTileOffset = kQOffset + 64 * kDim * 2;          // 131,072 B (2 stages)
    static constexpr int kPBytes = 64 * kBlock * 2;                       // 8,192 B/stage
    static constexpr int kPOffset = kTileOffset + 2 * kTileBytes;         // 196,608 B (2 stages = 16 KiB)
    static constexpr int kAlphaOffset = kPOffset + 2 * kPBytes;           // 212,992 B (2 x 64 floats = 512 B)
    static constexpr int kInvOffset = kAlphaOffset + 2 * 64 * 4;          // 213,504 B (64 floats = 256 B)
    static constexpr int kRowMaskOffset = kInvOffset + 64 * 4;            // 213,760 B (2 x 8 uint64_t = 128 B)
    static constexpr int kMetaOffset = kRowMaskOffset + 2 * 8 * 8;        // 213,888 B (32 B)
    static constexpr int kBarrierOffset = kMetaOffset + 32;               // 213,920 B (32 B: full[2], empty[2])
    static constexpr int kSwaUnionOffset = kBarrierOffset + 32;           // 213,952 B (SwaUnion<R>)
    static constexpr int kSharedBytes = kSwaUnionOffset + sizeof(SwaUnion<R>) + 1024;
    static_assert(kSharedBytes <= 227 * 1024);

    static constexpr int kBarPReady0 = 1;
    static constexpr int kBarPReady1 = 2;
    static constexpr int kBarPReadyWg0 = 3;
    static constexpr int kBarConsumers = 5;
    static constexpr int kBarProducer = 6;
    static constexpr int kBarInv = 7;
    static constexpr int kBarEpi0 = 8;
    static constexpr int kBarEpi1 = 9;

    static constexpr int kWg0Registers = 192;
    static constexpr int kWg1Registers = 160;
    static constexpr int kProducerRegisters = 80;
    static_assert(kWg0Registers + kWg1Registers + kProducerWgs * kProducerRegisters <= 4 * 128);

    using Mma64 = mma::Wgmma<64, mma::Type::f16>;
    using Mma256 = mma::WgmmaTransB256<mma::Type::f16>;
    using Acc64 = mma::Acc<64>;
    using Acc256 = mma::Acc<256>;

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
    __device__ __forceinline__ static void st4_smem(std::uint32_t addr, const unsigned (&v)[4]) {
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
    }
    __device__ __forceinline__ static void publish_warp_row_masks(
        std::uint64_t* row_mask_stage, unsigned key_mask, int warp, int lane) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const unsigned b8 = __ballot_sync(0xffffffffu, lane < 8 && ((key_mask >> r) & 1u)) & 0xffu;
            if (lane == 0) reinterpret_cast<std::uint8_t*>(row_mask_stage + r)[warp] = static_cast<std::uint8_t>(b8);
        }
    }

    __device__ __forceinline__ static void producer(
        const Arguments& args, const Group& grp, std::uint8_t* smem,
        const std::uint64_t* __restrict__ group_unions, std::uint32_t nu) {
        const auto& in = args.in;
        const int pt = threadIdx.x - 2 * kWarpgroup;
        const int warp = pt >> 5;
        const int lane = pt & 31;
        const std::uint32_t smem_base = shared_address(smem);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        auto* meta = reinterpret_cast<std::uint32_t*>(smem + kMetaOffset);
        auto* su_smem = reinterpret_cast<SwaUnion<R>*>(smem + kSwaUnionOffset);

        if (pt == 0) {
            *su_smem = swa_union<R>(in, grp);
            meta[0] = su_smem->count() + nu;
            meta[1] = nu;
        }
        named_barrier(kBarProducer, kProducerThreads);

        const std::uint32_t ns = su_smem->count();
        const std::uint32_t su_hist = su_smem->history();
        const std::uint32_t total = ns + nu;
        const std::uint32_t blocks = total == 0u ? 1u : (total + kBlock - 1u) / kBlock;
        const bool has_long = (nu > 0u);
        const std::uint32_t rows_per_page =
            has_long ? (in.pages.tokens_per_page / (in.long_kv == SparseMlaLongKv::c2 ? 2u : 1u)) : 1u;
        const int rpp_shift = __ffs(rows_per_page) - 1;
        const std::uint32_t rpp_mask = rows_per_page - 1u;

        const int swap = (lane >> 2) & 1;
        const int unit_a = (2 * lane + swap) & 7;
        const int unit_b = (2 * lane + 1 - swap) & 7;

        auto decode_store_swa = [&](std::uint32_t tile_base, int u, uint4 rx, unsigned re) {
            const std::uint32_t row = tile_base + static_cast<std::uint32_t>(u * 128);
            const unsigned h = __half_as_ushort(__float2half_rn(__uint_as_float(re << 23)));
            const unsigned s = h * 0x00010001u;
            unsigned a[2], b2[2], out[4];
            mxfp8_swa::decode_f16(swap ? rx.z : rx.x, s, a);
            mxfp8_swa::decode_f16(swap ? rx.w : rx.y, s, b2);
            out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
            st4_smem(row + ((unit_a ^ (u & 7)) << 4), out);
            mxfp8_swa::decode_f16(swap ? rx.x : rx.z, s, a);
            mxfp8_swa::decode_f16(swap ? rx.y : rx.w, s, b2);
            out[0] = a[0]; out[1] = a[1]; out[2] = b2[0]; out[3] = b2[1];
            st4_smem(row + ((unit_b ^ (u & 7)) << 4), out);
        };
        auto decode_store_long = [&](std::uint32_t tile_base, int u, uint2 d, unsigned re) {
            namespace cd = nvfp4_kv::codec;
            const std::uint32_t row = tile_base + static_cast<std::uint32_t>(u * 128);
            const unsigned s = hmul2(e4m3_scale_half2(re), 0x54005400u);
            unsigned out[4];
            cd::decode_b1<cd::Mix::fma>(swap ? d.y : d.x, s, s, out);
            st4_smem(row + ((unit_a ^ (u & 7)) << 4), out);
            cd::decode_b1<cd::Mix::fma>(swap ? d.x : d.y, s, s, out);
            st4_smem(row + ((unit_b ^ (u & 7)) << 4), out);
        };

        // Phase 1: Pure-SWA and mixed SWA/Long boundary blocks.
        const std::uint32_t first_pure_long = (ns + kBlock - 1u) / kBlock;
        const std::uint32_t mixed_end = min_u32(blocks, first_pure_long);

        for (std::uint32_t b = 0u; b < mixed_end; ++b) {
            const int stage = static_cast<int>(b & 1u);
            if (b >= 2u) wait_phase(empty + stage, ((b >> 1) - 1u) & 1u);
            const std::uint32_t s_base = b * kBlock;
            const std::uint32_t tile_base =
                smem_base + kTileOffset + static_cast<std::uint32_t>(stage * kTileBytes) +
                (lane >> 2) * (kBlock * 128) + 8 * warp * 128;
            const std::uint8_t *dp = nullptr, *sp = nullptr;
            unsigned km = 0u, kind = 0u;
            if (lane < 8) {
                const std::uint32_t s = s_base + static_cast<std::uint32_t>(8 * warp + lane);
                if (s < ns) {
                    if (s < su_hist) {
                        const std::uint32_t q = su_smem->hb + s;
                        const auto row = in.swa_history[grp.request].ring.row(
                            in.swa_history[grp.request].ring.layout.slot_for_position(q));
                        dp = row.data; sp = row.scales;
                        #pragma unroll
                        for (int i = 0; i < R; ++i) km |= static_cast<unsigned>(q >= su_smem->row_hb[i]) << i;
                    } else {
                        const std::uint32_t q = su_smem->cb + (s - su_hist);
                        const auto row = in.swa_current[grp.request].ring.row(
                            in.swa_current[grp.request].ring.layout.slot_for_position(q));
                        dp = row.data; sp = row.scales;
                        #pragma unroll
                        for (int i = 0; i < R; ++i)
                            km |= static_cast<unsigned>(q >= su_smem->row_cb[i] && q < su_smem->row_ce[i]) << i;
                    }
                    kind = 1u;
                } else if (s < total) {
                    const std::uint64_t entry = group_unions[s - ns];
                    km = static_cast<unsigned>(entry >> 56u);
                    if (km != 0u) {
                        const std::uint64_t slot = entry & 0x00ffffffffffffffull;
                        const auto row = in.latent.page(static_cast<std::uint32_t>(slot >> rpp_shift))
                                                  .row(static_cast<std::uint32_t>(slot & rpp_mask));
                        dp = row.data; sp = row.scales; kind = 2u;
                    }
                }
            }
            if (s_base + kBlock <= ns) {
                uint4 rx[4];
                unsigned re[4];
                auto lp = [&](int sl, int u0) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const auto* d_u = reinterpret_cast<const std::uint8_t*>(
                            __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(dp), u0 + i));
                        const auto* s_u = reinterpret_cast<const std::uint8_t*>(
                            __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(sp), u0 + i));
                        rx[2 * sl + i] = *(reinterpret_cast<const uint4*>(d_u) + lane);
                        re[2 * sl + i] = s_u[lane >> 1];
                    }
                };
                lp(0, 0);
                lp(1, 2);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int sl = q & 1;
                    decode_store_swa(tile_base, 2 * q + 0, rx[2 * sl + 0], re[2 * sl + 0]);
                    decode_store_swa(tile_base, 2 * q + 1, rx[2 * sl + 1], re[2 * sl + 1]);
                    if (q < 2) lp(sl, 2 * (q + 2));
                }
            } else {
                #pragma unroll 1
                for (int u = 0; u < 8; ++u) {
                    const unsigned ku = __shfl_sync(0xffffffffu, kind, u);
                    const auto* d_u = reinterpret_cast<const std::uint8_t*>(
                        __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(dp), u));
                    const auto* s_u = reinterpret_cast<const std::uint8_t*>(
                        __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(sp), u));
                    if (ku == 1u) {
                        decode_store_swa(tile_base, u, *(reinterpret_cast<const uint4*>(d_u) + lane),
                                         s_u[lane >> 1]);
                    } else if (ku == 2u) {
                        decode_store_long(tile_base, u, ld_global_256b_u2(reinterpret_cast<const uint2*>(d_u) + lane),
                                          ld_global_u8(s_u + lane));
                    } else {
                        const unsigned z[4] = {0u, 0u, 0u, 0u};
                        const std::uint32_t row = tile_base + static_cast<std::uint32_t>(u * 128);
                        st4_smem(row + ((unit_a ^ (u & 7)) << 4), z);
                        st4_smem(row + ((unit_b ^ (u & 7)) << 4), z);
                    }
                }
            }
            publish_warp_row_masks(
                reinterpret_cast<std::uint64_t*>(smem + kRowMaskOffset) + stage * 8, km, warp, lane);
            fence_proxy_async_shared();
            mbarrier_arrive(full + stage);
        }

        // Phase 2: Pure-Long fast loop with pre-resolved physical slots, L2::256B
        // NVFP4 loads, and a 10-register compact 4-key ring (zero spills in 80 regs).
        if (mixed_end < blocks) {
            auto resolve_pre = [&](std::uint32_t b, const std::uint8_t*& dp, const std::uint8_t*& sp, unsigned& km) {
                dp = nullptr; sp = nullptr; km = 0u;
                const std::uint32_t s = b * kBlock + static_cast<std::uint32_t>(8 * warp + lane);
                if (lane < 8 && s < total) {
                    const std::uint64_t entry = group_unions[s - ns];
                    km = static_cast<unsigned>(entry >> 56u);
                    if (km != 0u) {
                        const std::uint64_t slot = entry & 0x00ffffffffffffffull;
                        const auto row = in.latent.page(static_cast<std::uint32_t>(slot >> rpp_shift))
                                                  .row(static_cast<std::uint32_t>(slot & rpp_mask));
                        dp = row.data; sp = row.scales;
                    }
                }
            };
            const std::uint8_t *cur_dp, *cur_sp, *nxt_dp, *nxt_sp;
            unsigned cur_km, nxt_km;
            resolve_pre(mixed_end, cur_dp, cur_sp, cur_km);
            resolve_pre(mixed_end + 1u, nxt_dp, nxt_sp, nxt_km);
            unsigned cur_v8 = __ballot_sync(0xffffffffu, lane < 8 && cur_km != 0u) & 0xffu;
            unsigned nxt_v8 = __ballot_sync(0xffffffffu, lane < 8 && nxt_km != 0u) & 0xffu;

            uint2 d_ring[4];
            unsigned s_pack[2];
            auto load_q2 = [&](const std::uint8_t* dp, const std::uint8_t* sp, unsigned v8, int sl, int q) {
                unsigned spk = 0u;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int u = 2 * q + i;
                    const auto* d_u = reinterpret_cast<const std::uint8_t*>(
                        __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(dp), u));
                    const auto* s_u = reinterpret_cast<const std::uint8_t*>(
                        __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(sp), u));
                    if ((v8 >> u) & 1u) {
                        d_ring[2 * sl + i] = ld_global_256b_u2(reinterpret_cast<const uint2*>(d_u) + lane);
                        spk |= (ld_global_u8(s_u + lane) << (8 * i));
                    } else {
                        d_ring[2 * sl + i] = make_uint2(0u, 0u);
                    }
                }
                s_pack[sl] = spk;
            };
            load_q2(cur_dp, cur_sp, cur_v8, 0, 0);
            load_q2(cur_dp, cur_sp, cur_v8, 1, 1);

            for (std::uint32_t b = mixed_end; b < blocks; ++b) {
                const int stage = static_cast<int>(b & 1u);
                if (b >= 2u) wait_phase(empty + stage, ((b >> 1) - 1u) & 1u);
                const std::uint32_t tile_base =
                    smem_base + kTileOffset + static_cast<std::uint32_t>(stage * kTileBytes) +
                    (lane >> 2) * (kBlock * 128) + 8 * warp * 128;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int sl = q & 1;
                    const unsigned spk = s_pack[sl];
                    decode_store_long(tile_base, 2 * q + 0, d_ring[2 * sl + 0], spk & 0xffu);
                    decode_store_long(tile_base, 2 * q + 1, d_ring[2 * sl + 1], (spk >> 8) & 0xffu);
                    if (q < 2) load_q2(cur_dp, cur_sp, cur_v8, sl, q + 2);
                    else if (b + 1u < blocks) load_q2(nxt_dp, nxt_sp, nxt_v8, sl, q - 2);
                }
                publish_warp_row_masks(
                    reinterpret_cast<std::uint64_t*>(smem + kRowMaskOffset) + stage * 8, cur_km, warp, lane);
                fence_proxy_async_shared();
                mbarrier_arrive(full + stage);

                cur_dp = nxt_dp; cur_sp = nxt_sp; cur_km = nxt_km; cur_v8 = nxt_v8;
                resolve_pre(b + 2u, nxt_dp, nxt_sp, nxt_km);
                nxt_v8 = __ballot_sync(0xffffffffu, lane < 8 && nxt_km != 0u) & 0xffu;
            }
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void epilogue(
        const Arguments& args, const Group& grp,
        std::uint8_t* smem, const Acc256& o, float inv0, float inv1,
        int warp, int g, int t) {
        const auto& in = args.in;
        constexpr int wg = Wg;
        constexpr std::size_t width = static_cast<std::size_t>(H) * kDim;
        auto* epi_smem = smem + kQOffset + wg * (64 * 256 * 2);
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = 16 * warp + g + 8 * hh;
            const int i = m / H;
            const bool valid = i < static_cast<int>(grp.rows) && m < R * H;
            const float inv = hh ? inv1 : inv0;
            if (!valid) continue;
            const float* rope = wg == 1 ? in.rope.row(grp.position0 + i) : nullptr;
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
                if (i >= static_cast<int>(grp.rows) || m >= R * H) break;
                const int head = m % H;
                const std::uint32_t row = grp.row0 + i;
                const int swiz_u = lane ^ (m & 31);
                const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
                const std::uint32_t head_base = static_cast<std::uint32_t>(head) * kDim + 256u * wg;
                if (write_bf16) {
                    st4_global_cs(reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + head_base) + lane, v);
                }
                quant_store_k128_from_bf16_u4_cs(
                    v, args.out, row, width, head_base + static_cast<std::uint32_t>(lane) * 8u, lane);
            }
            return;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int m = warp * 16 + r;
            const int i = m / H;
            if (i >= static_cast<int>(grp.rows) || m >= R * H) continue;
            const int head = m % H;
            const std::uint32_t row = grp.row0 + i;
            const int swiz_u = lane ^ (m & 31);
            const uint4 v = *reinterpret_cast<const uint4*>(epi_smem + (m * 512) + (swiz_u << 4));
            st4_global_cs(
                reinterpret_cast<uint4*>(args.out.ctx_bf16.row(row) + static_cast<std::size_t>(head) * kDim + 256 * wg) + lane,
                v);
        }
    }

    template <int Wg>
    __device__ __forceinline__ static void consumer(const Arguments& args, const Group& grp, std::uint8_t* smem) {
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
        auto* empty = full + 2;
        const auto& in = args.in;
        const int ct = threadIdx.x;
        const int wt = ct % kWarpgroup;
        const int warp = wt / 32;
        const int lane = wt % 32;
        const int g = lane / 4;
        const int t = lane % 4;

        // Streaming L2-preserving Q load (evict-first so one-shot Q never evicts hot KV pages).
        {
            constexpr int kPerThread = (64 * kDim / 8) / 256;
            uint4 raw[kPerThread];
            #pragma unroll
            for (int k = 0; k < kPerThread; ++k) {
                const int u = ct + 256 * k;
                const int m = u >> 6;
                const int i = m / H;
                const int h = m % H;
                raw[k] = make_uint4(0u, 0u, 0u, 0u);
                if (i < static_cast<int>(grp.rows) && m < R * H) {
                    const auto* q = in.q.row(grp.row0 + i) + h * kDim;
                    raw[k] = ld_global_cs_u4(reinterpret_cast<const uint4*>(q + 8 * (u & 63)));
                }
            }
            #pragma unroll
            for (int k = 0; k < kPerThread; ++k) {
                const int u = ct + 256 * k;
                const int m = u >> 6;
                auto cv = [](unsigned x) {
                    return pack_half2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
                };
                *reinterpret_cast<uint4*>(smem + kQOffset + unit_offset(m, u & 63, 64)) =
                    make_uint4(cv(raw[k].x), cv(raw[k].y), cv(raw[k].z), cv(raw[k].w));
            }
        }
        fence_proxy_async_shared();
        named_barrier(kBarConsumers, 2 * kWarpgroup);

        Acc256 o;
        #pragma unroll
        for (int i = 0; i < 128; ++i) o.v[i] = 0.0f;
        const auto* meta = reinterpret_cast<const std::uint32_t*>(smem + kMetaOffset);
        auto* alpha_base = reinterpret_cast<float*>(smem + kAlphaOffset);
        auto* inv_buf = reinterpret_cast<float*>(smem + kInvOffset);
        const int m0 = 16 * warp + g;

        auto rescale_o_vals = [&](float a0, float a1) {
            if (!__all_sync(0xffffffffu, a0 == 1.0f && a1 == 1.0f)) {
                #pragma unroll
                for (int jj = 0; jj < 32; ++jj) {
                    o.v[4 * jj] *= a0;
                    o.v[4 * jj + 1] *= a0;
                    o.v[4 * jj + 2] *= a1;
                    o.v[4 * jj + 3] *= a1;
                }
            }
        };
        auto rescale_o = [&](int stage) {
            const float* ab = alpha_base + stage * 64;
            rescale_o_vals(ab[m0], ab[m0 + 8]);
        };

        if constexpr (Wg == 0) {
            float m_run[2] = {-INFINITY, -INFINITY};
            float l_run[2] = {0.0f, 0.0f};
            wait_phase(full + 0, 0);
            const std::uint32_t total = meta[0];
            const std::uint32_t blocks = total == 0u ? 1u : (total + kBlock - 1u) / kBlock;

            for (std::uint32_t b = 0u; b < blocks; ++b) {
                const int stage = static_cast<int>(b & 1u);
                if (b > 0u) wait_phase(full + stage, (b >> 1) & 1u);

                Acc64 s;
                {
                    const auto q_desc = kmajor(smem + kQOffset);
                    const auto k_desc = kmajor(smem + kTileOffset + stage * kTileBytes);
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

                const int rb0 = m0 < R * H ? m0 / H : 7;
                const int rb1 = m0 + 8 < R * H ? (m0 + 8) / H : 7;
                const bool vm0 = (m0 < R * H) && ((m0 / H) < static_cast<int>(grp.rows));
                const bool vm1 = (m0 + 8 < R * H) && (((m0 + 8) / H) < static_cast<int>(grp.rows));
                const auto* rm = reinterpret_cast<const std::uint64_t*>(smem + kRowMaskOffset) + stage * 8;
                const std::uint64_t mask0 = vm0 ? rm[rb0] : 0ull;
                const std::uint64_t mask1 = vm1 ? rm[rb1] : 0ull;
                constexpr float scale2 = kSoftmaxScale * kLog2e;
                float mx[2] = {-INFINITY, -INFINITY};
                if (__all_sync(0xffffffffu, mask0 == ~0ull && mask1 == ~0ull)) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float s0 = __fmul_rn(s.v[4 * j + 0], scale2);
                        const float s1 = __fmul_rn(s.v[4 * j + 1], scale2);
                        const float s2 = __fmul_rn(s.v[4 * j + 2], scale2);
                        const float s3 = __fmul_rn(s.v[4 * j + 3], scale2);
                        s.v[4 * j + 0] = s0; s.v[4 * j + 1] = s1;
                        s.v[4 * j + 2] = s2; s.v[4 * j + 3] = s3;
                        mx[0] = fmaxf(mx[0], fmaxf(s0, s1));
                        mx[1] = fmaxf(mx[1], fmaxf(s2, s3));
                    }
                } else {
                    const std::uint64_t m0s = mask0 >> (2 * t);
                    const std::uint64_t m1s = mask1 >> (2 * t);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const unsigned b0 = static_cast<unsigned>(m0s >> (8 * j));
                        const unsigned b1 = static_cast<unsigned>(m1s >> (8 * j));
                        const float s0 = (b0 & 1u) ? __fmul_rn(s.v[4 * j + 0], scale2) : -INFINITY;
                        const float s1 = (b0 & 2u) ? __fmul_rn(s.v[4 * j + 1], scale2) : -INFINITY;
                        const float s2 = (b1 & 1u) ? __fmul_rn(s.v[4 * j + 2], scale2) : -INFINITY;
                        const float s3 = (b1 & 2u) ? __fmul_rn(s.v[4 * j + 3], scale2) : -INFINITY;
                        s.v[4 * j + 0] = s0; s.v[4 * j + 1] = s1;
                        s.v[4 * j + 2] = s2; s.v[4 * j + 3] = s3;
                        mx[0] = fmaxf(mx[0], fmaxf(s0, s1));
                        mx[1] = fmaxf(mx[1], fmaxf(s2, s3));
                    }
                }
                float* ab = alpha_base + stage * 64;
                float m_use[2];
                float a_reg[2];
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
                    mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
                    const float m_new = fmaxf(m_run[hh], mx[hh]);
                    m_use[hh] = m_new == -INFINITY ? 0.0f : m_new;
                    const float a = fast_exp2(m_run[hh] - m_use[hh]);
                    a_reg[hh] = a;
                    if (t == 0) ab[m0 + 8 * hh] = a;
                    m_run[hh] = m_new;
                    l_run[hh] *= a;
                }

                std::uint8_t* p_smem = smem + kPOffset + stage * kPBytes;
                const int mrow = 16 * warp + (lane % 8) + 8 * ((lane / 8) % 2);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    unsigned pa0, pa1, pa2, pa3;
                    {
                        const int j = 2 * ks;
                        const float p0 = fast_exp2(s.v[4 * j + 0] - m_use[0]);
                        const float p1 = fast_exp2(s.v[4 * j + 1] - m_use[0]);
                        const float p2 = fast_exp2(s.v[4 * j + 2] - m_use[1]);
                        const float p3 = fast_exp2(s.v[4 * j + 3] - m_use[1]);
                        l_run[0] += p0 + p1;
                        l_run[1] += p2 + p3;
                        pa0 = pack_half2(p0, p1);
                        pa1 = pack_half2(p2, p3);
                    }
                    {
                        const int j = 2 * ks + 1;
                        const float p0 = fast_exp2(s.v[4 * j + 0] - m_use[0]);
                        const float p1 = fast_exp2(s.v[4 * j + 1] - m_use[0]);
                        const float p2 = fast_exp2(s.v[4 * j + 2] - m_use[1]);
                        const float p3 = fast_exp2(s.v[4 * j + 3] - m_use[1]);
                        l_run[0] += p0 + p1;
                        l_run[1] += p2 + p3;
                        pa2 = pack_half2(p0, p1);
                        pa3 = pack_half2(p2, p3);
                    }
                    const int unit = 2 * ks + (lane >> 4);
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                                 :: "r"(shared_address(p_smem + unit_offset(mrow, unit, 64))),
                                    "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3) : "memory");
                }
                fence_proxy_async_shared();
                // Non-blocking arrive notifies WG1 while kBarPReadyWg0 synchronizes WG0's
                // own warps before Mma256::ss reads P[stage] from shared memory.
                bar_arrive(stage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                named_barrier(kBarPReadyWg0, kWarpgroup);

                if (b > 0u) rescale_o_vals(a_reg[0], a_reg[1]);
                const auto p_desc = kmajor(p_smem);
                const auto v_desc = mnmajor(smem + kTileOffset + stage * kTileBytes);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) Mma256::ss(advance(p_desc, ks * 32), advance(v_desc, ks * 16 * 128), o);
                wgmma::commit_group();
                wgmma::wait_group<0>();
                mbarrier_arrive(empty + stage);
            }

            float inv[2];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float l = l_run[hh];
                l += __shfl_xor_sync(0xffffffffu, l, 1);
                l += __shfl_xor_sync(0xffffffffu, l, 2);
                inv[hh] = (m_run[hh] == -INFINITY)
                              ? 0.0f
                              : __frcp_rn(l + exp2f(in.sink[(m0 + 8 * hh) % H] * kLog2e - m_run[hh]));
            }
            if (t == 0) {
                inv_buf[m0] = inv[0];
                inv_buf[m0 + 8] = inv[1];
            }
            bar_arrive(kBarInv, 2 * kWarpgroup);
            epilogue<0>(args, grp, smem, o, inv[0], inv[1], warp, g, t);
        } else {
            named_barrier(kBarPReady0, 2 * kWarpgroup);
            const std::uint32_t total = meta[0];
            const std::uint32_t blocks = total == 0u ? 1u : (total + kBlock - 1u) / kBlock;
            for (std::uint32_t b = 0u; b < blocks; ++b) {
                const int stage = static_cast<int>(b & 1u);
                if (b > 0u) rescale_o(stage);
                const auto p_desc = kmajor(smem + kPOffset + stage * kPBytes);
                const auto v_desc = mnmajor(smem + kTileOffset + stage * kTileBytes + 4 * kBlock * 128);
                wgmma::fence();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) Mma256::ss(advance(p_desc, ks * 32), advance(v_desc, ks * 16 * 128), o);
                wgmma::commit_group();
                wgmma::wait_group<0>();
                mbarrier_arrive(empty + stage);

                const std::uint32_t nb = b + 1u;
                if (nb < blocks) {
                    const int nstage = static_cast<int>(nb & 1u);
                    named_barrier(nstage == 0 ? kBarPReady0 : kBarPReady1, 2 * kWarpgroup);
                }
            }
            named_barrier(kBarInv, 2 * kWarpgroup);
            epilogue<1>(args, grp, smem, o, inv_buf[m0], inv_buf[m0 + 8], warp, g, t);
        }
    }

    __device__ __forceinline__ static void run(
        const Arguments& args,
        std::uint32_t cap,
        const std::uint64_t* __restrict__ all_unions,
        const std::uint32_t* __restrict__ all_counts) {
        extern __shared__ unsigned char raw_shared[];
        std::uint8_t* smem = raw_shared + ((1024u - (shared_address(raw_shared) & 1023u)) & 1023u);
        auto* full = reinterpret_cast<std::uint64_t*>(smem + kBarrierOffset);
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
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                mbarrier_init(full + s, kProducerThreads);
                mbarrier_init(empty + s, 2 * kWarpgroup);
            }
            fence_barrier_init();
        }
        __syncthreads();

        if (threadIdx.x >= 2 * kWarpgroup) {
            set_max_registers_dec<kProducerRegisters>();
            const std::uint32_t nu = all_counts ? all_counts[grp.row0] : 0u;
            const std::uint64_t* gu = all_unions
                                          ? (all_unions + static_cast<std::size_t>(grp.row0) * kSparseMlaTopK)
                                          : nullptr;
            producer(args, grp, smem, gu, nu);
            return;
        }
        allow_dependent_grid();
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

template <class Kernel>
__global__ void __launch_bounds__(Kernel::kThreads, 1) prefill_mla_kernel(
    const __grid_constant__ Arguments args,
    std::uint32_t cap,
    const std::uint64_t* __restrict__ all_unions,
    const std::uint32_t* __restrict__ all_counts) {
    wait_prerequisite_grid();
    if (blockIdx.x == 0u && blockIdx.y == 0u && blockIdx.z == 0u) {
        const std::uint32_t valid_rows = live_rows(args.in, cap);
        zero_fp8_blk128_tail_scales<Kernel::kCtxHeads>(args.out, valid_rows, threadIdx.x, Kernel::kThreads);
    }
    Kernel::run(args, cap, all_unions, all_counts);
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla::prefill
