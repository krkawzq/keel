#include "mhc_device.cuh"
#include "mhc_kernels.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

namespace keel_deepseek_v41::mhc {
namespace {

enum class FnFmt : int {
    kF32 = 0,
    kF16 = 1,
    kBf16Split = 2,
};

inline constexpr int kMaxSetupDevices = 64;
inline constexpr int kMultiRowMaxT = 64;
[[maybe_unused]] inline constexpr int kMultiRowTileT = 32;
[[maybe_unused]] inline constexpr int kMultiRowMaxSplits = 128;
inline constexpr int kMultiRowRowStride = 32;  // 128-byte aligned per (row, split)
inline constexpr std::size_t kHighTMaxRowSplits = 65536u;
inline constexpr std::size_t kHighTMaxMBlocks = 512u;
inline constexpr std::size_t kCounterLineU32 = 32u;  // 128-byte cache line per counter

struct MixesSplitScratch {
    static inline std::atomic<bool> ready[kMaxSetupDevices] = {};
    static inline float* partials[kMaxSetupDevices][2] = {};
    static inline std::uint32_t* counters[kMaxSetupDevices][2] = {};
    static inline std::atomic<std::uint32_t> slot_seq[kMaxSetupDevices] = {};
    static inline std::mutex mu;

    static cudaError_t get(float*& out_partials, std::uint32_t*& out_counter) {
        int device = 0;
        if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return e;
        if (device < 0 || device >= kMaxSetupDevices) return cudaErrorInvalidDevice;
        if (!ready[device].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mu);
            if (!ready[device].load(std::memory_order_relaxed)) {
                const std::size_t slot_elems = kHighTMaxRowSplits * static_cast<std::size_t>(kMultiRowRowStride);
                const std::size_t slot_bytes = slot_elems * sizeof(float);
                float* p = nullptr;
                cudaError_t e = cudaMalloc(&p, 2u * slot_bytes);
                if (e != cudaSuccess) return e;
                const std::size_t counter_slot_u32 = kHighTMaxMBlocks * kCounterLineU32;
                std::uint32_t* c = nullptr;
                e = cudaMalloc(&c, 2u * counter_slot_u32 * sizeof(std::uint32_t));
                if (e != cudaSuccess) {
                    (void)cudaFree(p);
                    return e;
                }
                e = cudaMemset(c, 0, 2u * counter_slot_u32 * sizeof(std::uint32_t));
                if (e != cudaSuccess) {
                    (void)cudaFree(c);
                    (void)cudaFree(p);
                    return e;
                }
                e = cudaStreamSynchronize(nullptr);
                if (e != cudaSuccess) {
                    (void)cudaFree(c);
                    (void)cudaFree(p);
                    return e;
                }
                partials[device][0] = p;
                partials[device][1] = p + slot_elems;
                counters[device][0] = c;
                counters[device][1] = c + counter_slot_u32;
                ready[device].store(true, std::memory_order_release);
            }
        }
        const std::uint32_t s = slot_seq[device].fetch_add(1u, std::memory_order_relaxed) & 1u;
        out_partials = partials[device][s];
        out_counter = counters[device][s];
        return cudaSuccess;
    }

    static cudaError_t get(float*& out_partials) {
        std::uint32_t* dummy_counter = nullptr;
        return get(out_partials, dummy_counter);
    }
};

template <auto Kernel>
struct KernelAttrCache {
    static inline std::atomic<bool> done[kMaxSetupDevices] = {};
    static inline cudaError_t status[kMaxSetupDevices] = {};
    static inline std::mutex mu;

    template <class ConfigureFn>
    static cudaError_t ensure(ConfigureFn&& configure) {
        int device = 0;
        if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return e;
        if (device < 0 || device >= kMaxSetupDevices) return cudaErrorInvalidDevice;
        if (!done[device].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mu);
            if (!done[device].load(std::memory_order_relaxed)) {
                status[device] = configure(device);
                done[device].store(true, std::memory_order_release);
            }
        }
        return status[device];
    }
};

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const std::uint32_t (&a)[4],
                                                  const std::uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(std::uint32_t (&dst)[4], const void* smem_ptr) {
    const auto smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(smem_addr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const auto smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ std::uint64_t l2_policy_evict_first() {
    std::uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void cp_async_cg_16_hint(void* smem_ptr, const void* gmem_ptr, std::uint64_t policy) {
    const auto smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(smem_addr), "l"(gmem_ptr),
                 "l"(policy)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// Fast 2-term BF16 split of 2 FP32 values into packed hi/lo bf16x2 words.
__device__ __forceinline__ void split_f32x2_to_bf16x2(float f0, float f1, std::uint32_t& hi_word,
                                                      std::uint32_t& lo_word) {
    hi_word = pack_bf16(f0, f1);
    const float r0 = __fsub_rn(f0, lo_bf16(hi_word));
    const float r1 = __fsub_rn(f1, hi_bf16(hi_word));
    lo_word = pack_bf16(r0, r1);
}

__device__ __forceinline__ void split_f16x2_to_bf16x2(std::uint32_t h2_bits, std::uint32_t& hi_word,
                                                      std::uint32_t& lo_word) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    split_f32x2_to_bf16x2(f.x, f.y, hi_word, lo_word);
}

// ============================================================================
// High-bandwidth Split-K Cluster 2-term BF16 MMA hc_mixes + Sinkhorn (T > 64)
// ============================================================================
// BlockM = 16, kTileK = 128, 256 threads (8 warps: each warp owns one k16
// slice of the 128-wide K tile). Every thread issues 1 cp.async (16 B) for A
// and 3 float4 loads for hc_fn per iteration. 2-stage pipeline overlaps A
// cp.async with MMA, and DSM partial reduction distributes Sinkhorn across
// all Cluster CTAs so every CTA keeps <36 KB smem and high warp occupancy.

template <int KDim, int Cluster, FnFmt Fmt = FnFmt::kF32>
__global__ void __launch_bounds__(256, 2)
    mhc_mixes_mma_m16_kernel(const Bf16Bits* __restrict__ act, std::size_t act_row_stride,
                             const void* __restrict__ hc_fn,
                             const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
                             float* __restrict__ post_out, float* __restrict__ res_out, float* __restrict__ pre_out,
                             std::uint32_t rows, MhcHyperParams hp) {
    constexpr int kM = 16;
    constexpr int kTileK = 128;
    constexpr int kStrideU32 = 68;  // 136 BF16s (64 + 4 pad) to avoid bank conflicts
    static_assert(KDim % (Cluster * kTileK) == 0);
    static_assert(kM % Cluster == 0);
    constexpr int kIters = KDim / (Cluster * kTileK);
    constexpr int kOwnedRows = kM / Cluster;

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    struct StageSmem {
        std::uint32_t a[2][kM][kStrideU32];       // 8,704 B
        std::uint32_t b_hi[2][kMix][kStrideU32];  // 13,056 B
        std::uint32_t b_lo[2][kMix][kStrideU32];  // 13,056 B
    };
    struct ReduceSmem {
        float warp_out[8][kM][kMix + 1];              // 12,800 B
        float cta_out[kM][kMix + 1];                  // 1,600 B
        float dsm_in[Cluster][kOwnedRows][kMix + 1];  // 1,600 B
    };
    __shared__ union {
        StageSmem st;
        ReduceSmem rd;
    } smem;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cr = static_cast<int>(cluster.block_rank());
    const std::uint32_t row_base = (blockIdx.x / static_cast<std::uint32_t>(Cluster)) * kM;

    if constexpr (Cluster > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    pdl_wait();
    pdl_trigger();
    if (row_base >= rows) {
        if constexpr (Cluster > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        return;
    }
    const int valid_rows = static_cast<int>(min(static_cast<std::uint32_t>(kM), rows - row_base));
    const int k_start = cr * kIters * kTileK;

    // 256 threads load A [16, 128] BF16 = 256 uint4s (1 per thread).
    const int a_r = static_cast<int>(threadIdx.x) >> 4;    // 0..15
    const int a_c = static_cast<int>(threadIdx.x) & 15;    // 0..15 (16 uint4s = 128 BF16s)
    const bool a_valid = (a_r < valid_rows);
    const Bf16Bits* a_row_ptr =
        act + static_cast<std::size_t>(row_base + (a_valid ? a_r : 0)) * act_row_stride + a_c * 8;

    auto issue_a = [&](int stage, int k_base) {
        std::uint32_t* dst = &smem.st.a[stage][a_r][a_c * 4];
        if (a_valid) {
            cp_async_cg_16(dst, a_row_ptr + k_base);
        } else {
            dst[0] = dst[1] = dst[2] = dst[3] = 0u;
        }
        if constexpr (Fmt == FnFmt::kBf16Split) {
            const auto* hi_base = static_cast<const Bf16Bits*>(hc_fn);
            const auto* lo_base = hi_base + static_cast<std::size_t>(kMix) * KDim;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                if (idx < 384) {
                    const int m = idx >> 4;
                    const int col_u4 = idx & 15;
                    const std::size_t off = static_cast<std::size_t>(m) * KDim + k_base + col_u4 * 8;
                    cp_async_cg_16(&smem.st.b_hi[stage][m][col_u4 * 4], hi_base + off);
                    cp_async_cg_16(&smem.st.b_lo[stage][m][col_u4 * 4], lo_base + off);
                }
            }
        }
        cp_async_commit();
    };

    // 256 threads load hc_fn [24, 128] FP32 (768 float4s = 3/thread) or FP16 (384 uint4s = 1.5/thread).
    constexpr bool FnIsF16 = (Fmt == FnFmt::kF16);
    using BRegT = std::conditional_t<FnIsF16, uint4, float4>;
    constexpr int kBRegCount = (Fmt == FnFmt::kBf16Split) ? 1 : (FnIsF16 ? 2 : 3);
    auto load_b_regs = [&](int k_base, BRegT (&fb)[kBRegCount]) {
        if constexpr (Fmt == FnFmt::kBf16Split) {
            (void)k_base;
            (void)fb;
        } else if constexpr (FnIsF16) {
            const auto* fn16 = static_cast<const std::uint16_t*>(hc_fn);
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                if (idx < 384) {
                    const int m = idx >> 4;
                    const int col_u4 = idx & 15;
                    fb[step] = load_nc_u4(fn16 + static_cast<std::size_t>(m) * KDim + k_base + col_u4 * 8);
                }
            }
        } else {
            const auto* fn32 = static_cast<const float*>(hc_fn);
#pragma unroll
            for (int step = 0; step < 3; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                const int m = idx >> 5;
                const int col_f4 = idx & 31;
                fb[step] = load_nc_f4(fn32 + static_cast<std::size_t>(m) * KDim + k_base + col_f4 * 4);
            }
        }
    };
    auto store_b_regs = [&](int stage, const BRegT (&fb)[kBRegCount]) {
        if constexpr (Fmt == FnFmt::kBf16Split) {
            (void)stage;
            (void)fb;
        } else if constexpr (FnIsF16) {
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                if (idx < 384) {
                    const int m = idx >> 4;
                    const int col_u4 = idx & 15;
                    std::uint32_t hi0, lo0, hi1, lo1, hi2, lo2, hi3, lo3;
                    split_f16x2_to_bf16x2(fb[step].x, hi0, lo0);
                    split_f16x2_to_bf16x2(fb[step].y, hi1, lo1);
                    split_f16x2_to_bf16x2(fb[step].z, hi2, lo2);
                    split_f16x2_to_bf16x2(fb[step].w, hi3, lo3);
                    const int u32_col = col_u4 * 4;
                    smem.st.b_hi[stage][m][u32_col] = hi0;
                    smem.st.b_hi[stage][m][u32_col + 1] = hi1;
                    smem.st.b_hi[stage][m][u32_col + 2] = hi2;
                    smem.st.b_hi[stage][m][u32_col + 3] = hi3;
                    smem.st.b_lo[stage][m][u32_col] = lo0;
                    smem.st.b_lo[stage][m][u32_col + 1] = lo1;
                    smem.st.b_lo[stage][m][u32_col + 2] = lo2;
                    smem.st.b_lo[stage][m][u32_col + 3] = lo3;
                }
            }
        } else {
#pragma unroll
            for (int step = 0; step < 3; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                const int m = idx >> 5;
                const int col_f4 = idx & 31;
                std::uint32_t hi0, lo0, hi1, lo1;
                split_f32x2_to_bf16x2(fb[step].x, fb[step].y, hi0, lo0);
                split_f32x2_to_bf16x2(fb[step].z, fb[step].w, hi1, lo1);
                const int u32_col = col_f4 * 2;
                smem.st.b_hi[stage][m][u32_col] = hi0;
                smem.st.b_hi[stage][m][u32_col + 1] = hi1;
                smem.st.b_lo[stage][m][u32_col] = lo0;
                smem.st.b_lo[stage][m][u32_col + 1] = lo1;
            }
        }
    };

    // Prime stage 0.
    issue_a(0, k_start);
    {
        BRegT fb0[kBRegCount];
        load_b_regs(k_start, fb0);
        store_b_regs(0, fb0);
    }
    cp_async_wait<0>();
    __syncthreads();

    const int gid = lane >> 2;  // 0..7
    const int tid = lane & 3;   // 0..3
    const int ku = warp * 8;    // each warp owns 16 BF16s = 8 u32s (one k16 MMA step)

    float acc[3][4];
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }
    float r_sq_lo = 0.0f;
    float r_sq_hi = 0.0f;

    for (int it = 0; it < kIters; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        BRegT fb_nxt[kBRegCount];
        if (it + 1 < kIters) {
            const int next_k = k_start + (it + 1) * kTileK;
            issue_a(nxt, next_k);
            load_b_regs(next_k, fb_nxt);
        }

        // Compute this warp's k16 slice while A cp.async and next B loads run in flight.
        std::uint32_t a_frag[4];
        a_frag[0] = smem.st.a[cur][gid][ku + tid];
        a_frag[1] = smem.st.a[cur][gid + 8][ku + tid];
        a_frag[2] = smem.st.a[cur][gid][ku + tid + 4];
        a_frag[3] = smem.st.a[cur][gid + 8][ku + tid + 4];

        {
            const float x0 = lo_bf16(a_frag[0]), x1 = hi_bf16(a_frag[0]);
            const float x2 = lo_bf16(a_frag[2]), x3 = hi_bf16(a_frag[2]);
            r_sq_lo = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, __fmaf_rn(x3, x3, r_sq_lo))));
            const float y0 = lo_bf16(a_frag[1]), y1 = hi_bf16(a_frag[1]);
            const float y2 = lo_bf16(a_frag[3]), y3 = hi_bf16(a_frag[3]);
            r_sq_hi = __fmaf_rn(y0, y0, __fmaf_rn(y1, y1, __fmaf_rn(y2, y2, __fmaf_rn(y3, y3, r_sq_hi))));
        }

#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int n_row = nt * 8 + gid;
            const std::uint32_t b_hi[2] = {smem.st.b_hi[cur][n_row][ku + tid],
                                           smem.st.b_hi[cur][n_row][ku + tid + 4]};
            mma_m16n8k16_bf16(acc[nt], a_frag, b_hi);
            const std::uint32_t b_lo[2] = {smem.st.b_lo[cur][n_row][ku + tid],
                                           smem.st.b_lo[cur][n_row][ku + tid + 4]};
            mma_m16n8k16_bf16(acc[nt], a_frag, b_lo);
        }

        if (it + 1 < kIters) {
            store_b_regs(nxt, fb_nxt);
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    r_sq_lo = __fadd_rn(r_sq_lo, __shfl_xor_sync(kFullMask, r_sq_lo, 1));
    r_sq_lo = __fadd_rn(r_sq_lo, __shfl_xor_sync(kFullMask, r_sq_lo, 2));
    r_sq_hi = __fadd_rn(r_sq_hi, __shfl_xor_sync(kFullMask, r_sq_hi, 1));
    r_sq_hi = __fadd_rn(r_sq_hi, __shfl_xor_sync(kFullMask, r_sq_hi, 2));

    __syncthreads();  // Done reading smem.st; switch union to smem.rd.

#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        const int n0 = nt * 8 + 2 * tid;
        smem.rd.warp_out[warp][gid][n0] = acc[nt][0];
        smem.rd.warp_out[warp][gid][n0 + 1] = acc[nt][1];
        smem.rd.warp_out[warp][gid + 8][n0] = acc[nt][2];
        smem.rd.warp_out[warp][gid + 8][n0 + 1] = acc[nt][3];
    }
    if (tid == 0) {
        smem.rd.warp_out[warp][gid][kMix] = r_sq_lo;
        smem.rd.warp_out[warp][gid + 8][kMix] = r_sq_hi;
    }
    __syncthreads();

    // Sum all 8 warps into smem.rd.cta_out[16][25] (400 elements).
    for (int idx = static_cast<int>(threadIdx.x); idx < kM * (kMix + 1); idx += 256) {
        const int r = idx / (kMix + 1);
        const int c = idx % (kMix + 1);
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum = __fadd_rn(sum, smem.rd.warp_out[w][r][c]);
        smem.rd.cta_out[r][c] = sum;
    }
    __syncthreads();

    if constexpr (Cluster > 1) {
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        cluster.sync();
        const int total_elems = valid_rows * (kMix + 1);
        for (int idx = static_cast<int>(threadIdx.x); idx < total_elems; idx += 256) {
            const int r = idx / (kMix + 1);
            const int c = idx % (kMix + 1);
            const int owner = r / kOwnedRows;
            const int local_r = r % kOwnedRows;
            *cluster.map_shared_rank(&smem.rd.dsm_in[cr][local_r][c], owner) = smem.rd.cta_out[r][c];
        }
        cluster.sync();

        if (threadIdx.x < static_cast<unsigned>(kOwnedRows)) {
            const int local_r = static_cast<int>(threadIdx.x);
            const int r = cr * kOwnedRows + local_r;
            if (r < valid_rows) {
                const std::size_t row = row_base + r;
                float mixes[kMix];
#pragma unroll
                for (int m = 0; m < kMix; ++m) {
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < Cluster; ++c) sum = __fadd_rn(sum, smem.rd.dsm_in[c][local_r][m]);
                    mixes[m] = sum;
                }
                float r_sq = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) r_sq = __fadd_rn(r_sq, smem.rd.dsm_in[c][local_r][kMix]);
                mixes_finalize(mixes, r_sq, static_cast<float>(KDim), hc_scale, hc_base, hp, post_out + row * kStreams,
                               res_out + row * (kStreams * kStreams), pre_out + row * kStreams);
            }
        }
    } else {
        if (threadIdx.x < static_cast<unsigned>(valid_rows)) {
            const int r = static_cast<int>(threadIdx.x);
            const std::size_t row = row_base + r;
            float mixes[kMix];
#pragma unroll
            for (int m = 0; m < kMix; ++m) mixes[m] = smem.rd.cta_out[r][m];
            mixes_finalize(mixes, smem.rd.cta_out[r][kMix], static_cast<float>(KDim), hc_scale, hc_base, hp,
                           post_out + row * kStreams, res_out + row * (kStreams * kStreams), pre_out + row * kStreams);
        }
    }
}

// ============================================================================
// Large-T Split-K MMA hc_mixes (BlockM=32, kTileK=128, 256 threads = 2M x 4K)
// ============================================================================
// Reuses hc_fn across 32 rows per CTA (2x lower L2 traffic than BlockM=16)
// while keeping full kTileK=128, zero load_b divergence, and static smem
// <= 43.5 KB for 2 CTAs/SM occupancy across T=256..4096.

template <int KDim, int Cluster, FnFmt Fmt = FnFmt::kF32>
__global__ void __launch_bounds__(256, 2)
    mhc_mixes_mma_m32_kernel(const Bf16Bits* __restrict__ act, std::size_t act_row_stride,
                             const void* __restrict__ hc_fn,
                             const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
                             float* __restrict__ post_out, float* __restrict__ res_out, float* __restrict__ pre_out,
                             std::uint32_t rows, MhcHyperParams hp) {
    constexpr int kM = 32;
    constexpr int kTileK = 128;
    constexpr int kStrideU32 = 68;  // 136 BF16s (64 + 4 pad)
    static_assert(KDim % (Cluster * kTileK) == 0);
    static_assert(kM % Cluster == 0);
    constexpr int kIters = KDim / (Cluster * kTileK);
    constexpr int kOwnedRows = kM / Cluster;

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    struct StageSmem {
        std::uint32_t a[2][kM][kStrideU32];       // 17,408 B
        std::uint32_t b_hi[2][kMix][kStrideU32];  // 13,056 B
        std::uint32_t b_lo[2][kMix][kStrideU32];  // 13,056 B
    };
    struct ReduceSmem {
        float warp_out[4][kM][kMix + 1];              // 12,800 B (4 K-warps per 16-row group)
        float cta_out[kM][kMix + 1];                  // 3,200 B
        float dsm_in[Cluster][kOwnedRows][kMix + 1];  // 3,200 B
    };
    __shared__ union {
        StageSmem st;
        ReduceSmem rd;
    } smem;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int mw = warp >> 2;  // 0..1 (16 rows each)
    const int kw = warp & 3;   // 0..3 (32 BF16s = 2 k16 steps each)
    const int cr = static_cast<int>(cluster.block_rank());
    const std::uint32_t row_base = (blockIdx.x / static_cast<std::uint32_t>(Cluster)) * kM;

    if constexpr (Cluster > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    pdl_wait();
    pdl_trigger();
    if (row_base >= rows) {
        if constexpr (Cluster > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        return;
    }
    const int valid_rows = static_cast<int>(min(static_cast<std::uint32_t>(kM), rows - row_base));
    const int k_start = cr * kIters * kTileK;

    // 256 threads load A [32, 128] BF16 = 512 uint4s (2 per thread: 16 uint4s/row x 16 rows x 2).
    const int a_r0 = static_cast<int>(threadIdx.x) >> 4;  // 0..15
    const int a_c = static_cast<int>(threadIdx.x) & 15;   // 0..15 (16 uint4s = 128 BF16s)
    const bool a_v0 = (a_r0 < valid_rows);
    const bool a_v1 = (a_r0 + 16 < valid_rows);
    const Bf16Bits* a_ptr0 =
        act + static_cast<std::size_t>(row_base + (a_v0 ? a_r0 : 0)) * act_row_stride + a_c * 8;
    const Bf16Bits* a_ptr1 =
        act + static_cast<std::size_t>(row_base + (a_v1 ? (a_r0 + 16) : 0)) * act_row_stride + a_c * 8;

    auto issue_a = [&](int stage, int k_base) {
        std::uint32_t* d0 = &smem.st.a[stage][a_r0][a_c * 4];
        std::uint32_t* d1 = &smem.st.a[stage][a_r0 + 16][a_c * 4];
        if (a_v0) {
            cp_async_cg_16(d0, a_ptr0 + k_base);
        } else {
            d0[0] = d0[1] = d0[2] = d0[3] = 0u;
        }
        if (a_v1) {
            cp_async_cg_16(d1, a_ptr1 + k_base);
        } else {
            d1[0] = d1[1] = d1[2] = d1[3] = 0u;
        }
        if constexpr (Fmt == FnFmt::kBf16Split) {
            const auto* hi_base = static_cast<const Bf16Bits*>(hc_fn);
            const auto* lo_base = hi_base + static_cast<std::size_t>(kMix) * KDim;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                if (idx < 384) {
                    const int m = idx >> 4;
                    const int col_u4 = idx & 15;
                    const std::size_t off = static_cast<std::size_t>(m) * KDim + k_base + col_u4 * 8;
                    cp_async_cg_16(&smem.st.b_hi[stage][m][col_u4 * 4], hi_base + off);
                    cp_async_cg_16(&smem.st.b_lo[stage][m][col_u4 * 4], lo_base + off);
                }
            }
        }
        cp_async_commit();
    };

    // 256 threads load hc_fn [24, 128] FP32 (3 float4/thread) or FP16 (2 uint4/thread).
    constexpr bool FnIsF16 = (Fmt == FnFmt::kF16);
    using BRegT = std::conditional_t<FnIsF16, uint4, float4>;
    constexpr int kBRegCount = (Fmt == FnFmt::kBf16Split) ? 1 : (FnIsF16 ? 2 : 3);
    auto load_b_regs = [&](int k_base, BRegT (&fb)[kBRegCount]) {
        if constexpr (Fmt == FnFmt::kBf16Split) {
            (void)k_base;
            (void)fb;
        } else if constexpr (FnIsF16) {
            const auto* fn16 = static_cast<const std::uint16_t*>(hc_fn);
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                if (idx < 384) {
                    const int m = idx >> 4;
                    const int col_u4 = idx & 15;
                    fb[step] = load_nc_u4(fn16 + static_cast<std::size_t>(m) * KDim + k_base + col_u4 * 8);
                }
            }
        } else {
            const auto* fn32 = static_cast<const float*>(hc_fn);
#pragma unroll
            for (int step = 0; step < 3; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                const int m = idx >> 5;
                const int col_f4 = idx & 31;
                fb[step] = load_nc_f4(fn32 + static_cast<std::size_t>(m) * KDim + k_base + col_f4 * 4);
            }
        }
    };
    auto store_b_regs = [&](int stage, const BRegT (&fb)[kBRegCount]) {
        if constexpr (Fmt == FnFmt::kBf16Split) {
            (void)stage;
            (void)fb;
        } else if constexpr (FnIsF16) {
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                if (idx < 384) {
                    const int m = idx >> 4;
                    const int col_u4 = idx & 15;
                    std::uint32_t hi0, lo0, hi1, lo1, hi2, lo2, hi3, lo3;
                    split_f16x2_to_bf16x2(fb[step].x, hi0, lo0);
                    split_f16x2_to_bf16x2(fb[step].y, hi1, lo1);
                    split_f16x2_to_bf16x2(fb[step].z, hi2, lo2);
                    split_f16x2_to_bf16x2(fb[step].w, hi3, lo3);
                    const int u32_col = col_u4 * 4;
                    smem.st.b_hi[stage][m][u32_col] = hi0;
                    smem.st.b_hi[stage][m][u32_col + 1] = hi1;
                    smem.st.b_hi[stage][m][u32_col + 2] = hi2;
                    smem.st.b_hi[stage][m][u32_col + 3] = hi3;
                    smem.st.b_lo[stage][m][u32_col] = lo0;
                    smem.st.b_lo[stage][m][u32_col + 1] = lo1;
                    smem.st.b_lo[stage][m][u32_col + 2] = lo2;
                    smem.st.b_lo[stage][m][u32_col + 3] = lo3;
                }
            }
        } else {
#pragma unroll
            for (int step = 0; step < 3; ++step) {
                const int idx = step * 256 + static_cast<int>(threadIdx.x);
                const int m = idx >> 5;
                const int col_f4 = idx & 31;
                std::uint32_t hi0, lo0, hi1, lo1;
                split_f32x2_to_bf16x2(fb[step].x, fb[step].y, hi0, lo0);
                split_f32x2_to_bf16x2(fb[step].z, fb[step].w, hi1, lo1);
                const int u32_col = col_f4 * 2;
                smem.st.b_hi[stage][m][u32_col] = hi0;
                smem.st.b_hi[stage][m][u32_col + 1] = hi1;
                smem.st.b_lo[stage][m][u32_col] = lo0;
                smem.st.b_lo[stage][m][u32_col + 1] = lo1;
            }
        }
    };

    issue_a(0, k_start);
    {
        BRegT fb0[kBRegCount];
        load_b_regs(k_start, fb0);
        store_b_regs(0, fb0);
    }
    cp_async_wait<0>();
    __syncthreads();

    const int gid = lane >> 2;  // 0..7
    const int tid = lane & 3;   // 0..3
    const int r_lo = mw * 16 + gid;
    const int r_hi = r_lo + 8;

    float acc[3][4];
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }
    float r_sq_lo = 0.0f;
    float r_sq_hi = 0.0f;

    for (int it = 0; it < kIters; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        BRegT fb_nxt[kBRegCount];
        if (it + 1 < kIters) {
            const int next_k = k_start + (it + 1) * kTileK;
            issue_a(nxt, next_k);
            load_b_regs(next_k, fb_nxt);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ku = (kw * 2 + ks) * 8;
            std::uint32_t a_frag[4];
            a_frag[0] = smem.st.a[cur][r_lo][ku + tid];
            a_frag[1] = smem.st.a[cur][r_hi][ku + tid];
            a_frag[2] = smem.st.a[cur][r_lo][ku + tid + 4];
            a_frag[3] = smem.st.a[cur][r_hi][ku + tid + 4];

            {
                const float x0 = lo_bf16(a_frag[0]), x1 = hi_bf16(a_frag[0]);
                const float x2 = lo_bf16(a_frag[2]), x3 = hi_bf16(a_frag[2]);
                r_sq_lo = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, __fmaf_rn(x3, x3, r_sq_lo))));
                const float y0 = lo_bf16(a_frag[1]), y1 = hi_bf16(a_frag[1]);
                const float y2 = lo_bf16(a_frag[3]), y3 = hi_bf16(a_frag[3]);
                r_sq_hi = __fmaf_rn(y0, y0, __fmaf_rn(y1, y1, __fmaf_rn(y2, y2, __fmaf_rn(y3, y3, r_sq_hi))));
            }

#pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int n_row = nt * 8 + gid;
                const std::uint32_t b_hi[2] = {smem.st.b_hi[cur][n_row][ku + tid],
                                               smem.st.b_hi[cur][n_row][ku + tid + 4]};
                mma_m16n8k16_bf16(acc[nt], a_frag, b_hi);
                const std::uint32_t b_lo[2] = {smem.st.b_lo[cur][n_row][ku + tid],
                                               smem.st.b_lo[cur][n_row][ku + tid + 4]};
                mma_m16n8k16_bf16(acc[nt], a_frag, b_lo);
            }
        }

        if (it + 1 < kIters) {
            store_b_regs(nxt, fb_nxt);
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    r_sq_lo = __fadd_rn(r_sq_lo, __shfl_xor_sync(kFullMask, r_sq_lo, 1));
    r_sq_lo = __fadd_rn(r_sq_lo, __shfl_xor_sync(kFullMask, r_sq_lo, 2));
    r_sq_hi = __fadd_rn(r_sq_hi, __shfl_xor_sync(kFullMask, r_sq_hi, 1));
    r_sq_hi = __fadd_rn(r_sq_hi, __shfl_xor_sync(kFullMask, r_sq_hi, 2));

    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        const int n0 = nt * 8 + 2 * tid;
        smem.rd.warp_out[kw][r_lo][n0] = acc[nt][0];
        smem.rd.warp_out[kw][r_lo][n0 + 1] = acc[nt][1];
        smem.rd.warp_out[kw][r_hi][n0] = acc[nt][2];
        smem.rd.warp_out[kw][r_hi][n0 + 1] = acc[nt][3];
    }
    if (tid == 0) {
        smem.rd.warp_out[kw][r_lo][kMix] = r_sq_lo;
        smem.rd.warp_out[kw][r_hi][kMix] = r_sq_hi;
    }
    __syncthreads();

    // Sum 4 K-warps into smem.rd.cta_out[32][25] (800 elements).
    for (int idx = static_cast<int>(threadIdx.x); idx < kM * (kMix + 1); idx += 256) {
        const int r = idx / (kMix + 1);
        const int c = idx % (kMix + 1);
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) sum = __fadd_rn(sum, smem.rd.warp_out[w][r][c]);
        smem.rd.cta_out[r][c] = sum;
    }
    __syncthreads();

    if constexpr (Cluster > 1) {
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        cluster.sync();
        const int total_elems = valid_rows * (kMix + 1);
        for (int idx = static_cast<int>(threadIdx.x); idx < total_elems; idx += 256) {
            const int r = idx / (kMix + 1);
            const int c = idx % (kMix + 1);
            const int owner = r / kOwnedRows;
            const int local_r = r % kOwnedRows;
            *cluster.map_shared_rank(&smem.rd.dsm_in[cr][local_r][c], owner) = smem.rd.cta_out[r][c];
        }
        cluster.sync();

        if (threadIdx.x < static_cast<unsigned>(kOwnedRows)) {
            const int local_r = static_cast<int>(threadIdx.x);
            const int r = cr * kOwnedRows + local_r;
            if (r < valid_rows) {
                const std::size_t row = row_base + r;
                float mixes[kMix];
#pragma unroll
                for (int m = 0; m < kMix; ++m) {
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < Cluster; ++c) sum = __fadd_rn(sum, smem.rd.dsm_in[c][local_r][m]);
                    mixes[m] = sum;
                }
                float r_sq = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) r_sq = __fadd_rn(r_sq, smem.rd.dsm_in[c][local_r][kMix]);
                mixes_finalize(mixes, r_sq, static_cast<float>(KDim), hc_scale, hc_base, hp, post_out + row * kStreams,
                               res_out + row * (kStreams * kStreams), pre_out + row * kStreams);
            }
        }
    } else {
        if (threadIdx.x < static_cast<unsigned>(valid_rows)) {
            const int r = static_cast<int>(threadIdx.x);
            const std::size_t row = row_base + r;
            float mixes[kMix];
#pragma unroll
            for (int m = 0; m < kMix; ++m) mixes[m] = smem.rd.cta_out[r][m];
            mixes_finalize(mixes, smem.rd.cta_out[r][kMix], static_cast<float>(KDim), hc_scale, hc_base, hp,
                           post_out + row * kStreams, res_out + row * (kStreams * kStreams), pre_out + row * kStreams);
        }
    }
}

// ============================================================================
// High-T Non-Cluster Dynamic Split-K MMA hc_mixes (T > 64)
// ============================================================================
// Eliminates Cluster=4/8/16 GPC scheduling fragmentation and redundant B reloads:
// - Stage 1: kM = 64 (kStages = 3, 128 threads = 4 M-warps) for T <= 1536,
// kM = 128 (kStages = 2, 256 threads = 8 M-warps) for T > 1536.
// kTileK = 128 (256 B coalesced rows), 1 warp = 16 rows x full 128 K-cols -> ZERO K-warp reduction!
// Dynamic num_splits matched to 2x SM waves (~264 CTAs on 132 SMs) -> ZERO wave tail!
// When num_splits == 1, finalizes Sinkhorn directly in-kernel (zero Stage 2 launch).
// When num_splits > 1, stages partials through SMEM for 100B-coalesced L2-hot stores + PDL trigger.
// - Stage 2: Parallel PDL-overlapped deterministic L2 reduction + Sinkhorn across ALL SMs
// (4 warps/row CTA-parallel for T <= 256; 1 warp/row zero-__syncthreads for T > 256).
// - 100% bit-exact FP32 hc_fn default + planar bf16_split + optional f16.

template <int KDim, int kM, int kStages, FnFmt Fmt = FnFmt::kF32>
__global__ void __launch_bounds__(kM * 2, 2)
    mhc_mixes_splitk_high_t_stage1_kernel(const Bf16Bits* __restrict__ act, std::size_t act_row_stride,
                                          const void* __restrict__ hc_fn, const float* __restrict__ hc_scale,
                                          const float* __restrict__ hc_base, float* __restrict__ post_out,
                                          float* __restrict__ res_out, float* __restrict__ pre_out,
                                          float* __restrict__ partials, std::uint32_t rows, int num_splits,
                                          MhcHyperParams hp) {
    constexpr int kTileK = 128;
    constexpr int kTotalKTiles = KDim / kTileK;
    constexpr int kStrideU32 = 68;  // 64 u32 (128 bf16) + 4 pad
    constexpr int kWarps = kM / 16;
    constexpr int kThreads = kWarps * 32;
    static_assert(KDim % kTileK == 0);
    static_assert(kM == 64 || kM == 128);
    static_assert(kStages == 2 || kStages == 3);

    struct StageSmem {
        std::uint32_t a[kStages][kM][kStrideU32];
        std::uint32_t b_hi[kStages][kMix][kStrideU32];
        std::uint32_t b_lo[kStages][kMix][kStrideU32];
    };
    struct FinalSmem {
        float final_rows[kM][kMix + 1];
    };
    extern __shared__ unsigned char smem_raw[];
    auto& st = *reinterpret_cast<StageSmem*>(smem_raw);
    auto& fn = *reinterpret_cast<FinalSmem*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int split = static_cast<int>(blockIdx.x);
    const int m_block = static_cast<int>(blockIdx.y);
    const int row_base = m_block * kM;
    const int kt_begin = (kTotalKTiles * split) / num_splits;
    const int kt_end = (kTotalKTiles * (split + 1)) / num_splits;
    const int iters = kt_end - kt_begin;
    const int k_start = kt_begin * kTileK;
    const std::uint64_t evict_first = l2_policy_evict_first();

    constexpr bool FnIsSplit = (Fmt == FnFmt::kBf16Split);
    constexpr bool FnIsF16 = (Fmt == FnFmt::kF16);
    constexpr int kF32PerThread = 768 / kThreads;  // 6 for kM=64, 3 for kM=128

    auto prefetch_b_f32 = [&](int k_base, float4 (&regs)[kF32PerThread]) {
        const auto* fn32 = static_cast<const float*>(hc_fn);
#pragma unroll
        for (int i = 0; i < kF32PerThread; ++i) {
            const int idx = i * kThreads + tid;
            const int m = idx >> 5;
            const int col_f4 = idx & 31;
            regs[i] = __ldg(reinterpret_cast<const float4*>(fn32 + static_cast<std::size_t>(m) * KDim + k_base +
                                                            col_f4 * 4));
        }
    };

    auto store_b_f32 = [&](int stage, const float4 (&regs)[kF32PerThread]) {
#pragma unroll
        for (int i = 0; i < kF32PerThread; ++i) {
            const int idx = i * kThreads + tid;
            const int m = idx >> 5;
            const int col_f4 = idx & 31;
            const float4 f = regs[i];
            std::uint32_t hi0, lo0, hi1, lo1;
            split_f32x2_to_bf16x2(f.x, f.y, hi0, lo0);
            split_f32x2_to_bf16x2(f.z, f.w, hi1, lo1);
            const int u32_col = col_f4 * 2;
            st.b_hi[stage][m][u32_col] = hi0;
            st.b_hi[stage][m][u32_col + 1] = hi1;
            st.b_lo[stage][m][u32_col] = lo0;
            st.b_lo[stage][m][u32_col + 1] = lo1;
        }
    };

    auto load_b_sync = [&](int stage, int k_base) {
        if constexpr (FnIsF16) {
            const auto* fn16 = static_cast<const std::uint16_t*>(hc_fn);
#pragma unroll
            for (int idx = tid; idx < 384; idx += kThreads) {
                const int m = idx >> 4;
                const int c = idx & 15;
                const uint4 raw = load_nc_u4_pipe(fn16 + static_cast<std::size_t>(m) * KDim + k_base + c * 8);
                std::uint32_t hi0, lo0, hi1, lo1, hi2, lo2, hi3, lo3;
                split_f16x2_to_bf16x2(raw.x, hi0, lo0);
                split_f16x2_to_bf16x2(raw.y, hi1, lo1);
                split_f16x2_to_bf16x2(raw.z, hi2, lo2);
                split_f16x2_to_bf16x2(raw.w, hi3, lo3);
                const int u32_col = c * 4;
                st.b_hi[stage][m][u32_col] = hi0;
                st.b_hi[stage][m][u32_col + 1] = hi1;
                st.b_hi[stage][m][u32_col + 2] = hi2;
                st.b_hi[stage][m][u32_col + 3] = hi3;
                st.b_lo[stage][m][u32_col] = lo0;
                st.b_lo[stage][m][u32_col + 1] = lo1;
                st.b_lo[stage][m][u32_col + 2] = lo2;
                st.b_lo[stage][m][u32_col + 3] = lo3;
            }
        } else if constexpr (!FnIsSplit) {
            float4 regs[kF32PerThread];
            prefetch_b_f32(k_base, regs);
            store_b_f32(stage, regs);
        }
    };

    // Prefetch read-only hc_fn stage 0 BEFORE pdl_wait() (overlap weight fetch with producer tail)!
    if (row_base < static_cast<int>(rows) && iters > 0) {
        if constexpr (FnIsSplit) {
            const auto* hi_base = static_cast<const Bf16Bits*>(hc_fn);
            const auto* lo_base = hi_base + static_cast<std::size_t>(kMix) * KDim;
#pragma unroll
            for (int idx = tid; idx < 384; idx += kThreads) {
                const int m = idx >> 4;
                const int c = idx & 15;
                const std::size_t off = static_cast<std::size_t>(m) * KDim + k_start + c * 8;
                cp_async_cg_16(&st.b_hi[0][m][c * 4], hi_base + off);
                cp_async_cg_16(&st.b_lo[0][m][c * 4], lo_base + off);
            }
        } else {
            load_b_sync(0, k_start);
        }
    }

    pdl_wait();

    if (row_base >= static_cast<int>(rows)) {
        pdl_trigger();
        return;
    }
    const int valid_rows = min(kM, static_cast<int>(rows) - row_base);

    auto issue_a_cpasync = [&](int stage, int k_base) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int idx = s * kThreads + tid;
            const int r = idx >> 4;
            const int c = idx & 15;
            std::uint32_t* dst = &st.a[stage][r][c * 4];
            if (r < valid_rows) {
                cp_async_cg_16_hint(dst, act + static_cast<std::size_t>(row_base + r) * act_row_stride + k_base + c * 8,
                                    evict_first);
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = 0u;
            }
        }
    };

    auto issue_a_and_b_cpasync = [&](int stage, int k_base) {
        issue_a_cpasync(stage, k_base);
        if constexpr (FnIsSplit) {
            const auto* hi_base = static_cast<const Bf16Bits*>(hc_fn);
            const auto* lo_base = hi_base + static_cast<std::size_t>(kMix) * KDim;
#pragma unroll
            for (int idx = tid; idx < 384; idx += kThreads) {
                const int m = idx >> 4;
                const int c = idx & 15;
                const std::size_t off = static_cast<std::size_t>(m) * KDim + k_base + c * 8;
                cp_async_cg_16(&st.b_hi[stage][m][c * 4], hi_base + off);
                cp_async_cg_16(&st.b_lo[stage][m][c * 4], lo_base + off);
            }
        }
        cp_async_commit();
    };

    constexpr int kPrime = kStages - 1;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int r_lo = warp * 16 + gid;
    const int r_hi = r_lo + 8;

    float acc[3][4];
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = 0.0f;
    }
    float r_sq_lo = 0.0f;
    float r_sq_hi = 0.0f;

    if (iters > 0) {
        issue_a_cpasync(0, k_start);
        cp_async_commit();
        if constexpr (kStages == 3) {
            if (iters >= 2) {
                issue_a_and_b_cpasync(1, k_start + kTileK);
                load_b_sync(1, k_start + kTileK);
            }
        }
        if constexpr (kStages == 3) {
            if (iters >= 2)
                cp_async_wait<1>();
            else
                cp_async_wait<0>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int a_ld_row = warp * 16 + (lane & 15);
        const int a_ld_col = (lane >= 16) ? 4 : 0;
        const int b_ld_row = lane & 7;
        const int b_ld_col = (lane & 8) ? 4 : 0;
        const bool b_ld_lo = (lane >= 16);

        for (int it = 0; it < iters; ++it) {
            const int cur = it % kStages;
            const bool has_next = (it + kPrime < iters);
            const int nxt_stage = (it + kPrime) % kStages;
            const int nxt_k = k_start + (it + kPrime) * kTileK;
            float4 b_pref[kF32PerThread];
            if (has_next) {
                issue_a_and_b_cpasync(nxt_stage, nxt_k);
                if constexpr (!FnIsSplit && !FnIsF16) {
                    prefetch_b_f32(nxt_k, b_pref);
                } else if constexpr (FnIsF16) {
                    load_b_sync(nxt_stage, nxt_k);
                }
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ku = ks * 8;
                std::uint32_t af[4];
                ldmatrix_x4(af, &st.a[cur][a_ld_row][ku + a_ld_col]);
                {
                    const float x0 = lo_bf16(af[0]), x1 = hi_bf16(af[0]);
                    const float x2 = lo_bf16(af[2]), x3 = hi_bf16(af[2]);
                    r_sq_lo = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, __fmaf_rn(x3, x3, r_sq_lo))));
                    const float y0 = lo_bf16(af[1]), y1 = hi_bf16(af[1]);
                    const float y2 = lo_bf16(af[3]), y3 = hi_bf16(af[3]);
                    r_sq_hi = __fmaf_rn(y0, y0, __fmaf_rn(y1, y1, __fmaf_rn(y2, y2, __fmaf_rn(y3, y3, r_sq_hi))));
                }
#pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const void* b_ptr = b_ld_lo
                                            ? static_cast<const void*>(&st.b_lo[cur][nt * 8 + b_ld_row][ku + b_ld_col])
                                            : static_cast<const void*>(&st.b_hi[cur][nt * 8 + b_ld_row][ku + b_ld_col]);
                    std::uint32_t b4[4];
                    ldmatrix_x4(b4, b_ptr);
                    const std::uint32_t bhi[2] = {b4[0], b4[1]};
                    const std::uint32_t blo[2] = {b4[2], b4[3]};
                    mma_m16n8k16_bf16(acc[nt], af, bhi);
                    mma_m16n8k16_bf16(acc[nt], af, blo);
                }
            }
            if constexpr (!FnIsSplit && !FnIsF16) {
                if (has_next) {
                    store_b_f32(nxt_stage, b_pref);
                }
            }
            if (it + 1 < iters) {
                if constexpr (kStages == 3) {
                    if (it + 2 < iters)
                        cp_async_wait<1>();
                    else
                        cp_async_wait<0>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
            }
        }
    }

    r_sq_lo = __fadd_rn(r_sq_lo, __shfl_xor_sync(kFullMask, r_sq_lo, 1));
    r_sq_lo = __fadd_rn(r_sq_lo, __shfl_xor_sync(kFullMask, r_sq_lo, 2));
    r_sq_hi = __fadd_rn(r_sq_hi, __shfl_xor_sync(kFullMask, r_sq_hi, 1));
    r_sq_hi = __fadd_rn(r_sq_hi, __shfl_xor_sync(kFullMask, r_sq_hi, 2));

    __syncthreads();
    if (r_lo < valid_rows) {
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int n0 = nt * 8 + 2 * lid;
            fn.final_rows[r_lo][n0] = acc[nt][0];
            fn.final_rows[r_lo][n0 + 1] = acc[nt][1];
        }
        if (lid == 0) fn.final_rows[r_lo][kMix] = r_sq_lo;
    }
    if (r_hi < valid_rows) {
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int n0 = nt * 8 + 2 * lid;
            fn.final_rows[r_hi][n0] = acc[nt][2];
            fn.final_rows[r_hi][n0 + 1] = acc[nt][3];
        }
        if (lid == 0) fn.final_rows[r_hi][kMix] = r_sq_hi;
    }
    __syncthreads();

    if (num_splits == 1) {
        if (tid < valid_rows) {
            const std::size_t row = static_cast<std::size_t>(row_base + tid);
            float mixes[kMix];
#pragma unroll
            for (int m = 0; m < kMix; ++m) mixes[m] = fn.final_rows[tid][m];
            mixes_finalize(mixes, fn.final_rows[tid][kMix], static_cast<float>(KDim), hc_scale, hc_base, hp,
                           post_out + row * kStreams, res_out + row * (kStreams * kStreams), pre_out + row * kStreams);
        }
        pdl_trigger();
        return;
    }

    for (int r = warp; r < valid_rows; r += kWarps) {
        if (lane < kMix + 1) {
            const std::size_t dst_off =
                (static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(num_splits) +
                 static_cast<std::size_t>(split)) *
                    kMultiRowRowStride +
                lane;
            partials[dst_off] = fn.final_rows[r][lane];
        }
    }
    pdl_trigger();
}

// High-T 3-CTA/SM 3-stage kM=128 kTileK=64 Stage-1 kernel:
// 74.25 KB SMEM -> 3 CTAs/SM (222.75 KB <= 228 KB) = 24 warps/SM (+50% occupancy vs 16 warps/SM)
// with 3-stage cp_async_wait<1>() pipeline and zero extra __syncthreads() or swizzle ALU!
// Supports FP32 exact default, bit-exact planar bf16_split, and optional f16 with identical schedules.
template <int KDim, FnFmt Fmt = FnFmt::kF32>
__global__ void __launch_bounds__(256, 3)
    mhc_mixes_splitk_high_t_tk64_s3_kernel(const Bf16Bits* __restrict__ act, std::size_t act_row_stride,
                                           const void* __restrict__ hc_fn, const float* __restrict__ hc_scale,
                                           const float* __restrict__ hc_base, float* __restrict__ post_out,
                                           float* __restrict__ res_out, float* __restrict__ pre_out,
                                           float* __restrict__ partials, std::uint32_t rows, int num_splits,
                                           MhcHyperParams hp) {
    constexpr int kM = 128;
    constexpr int kStages = 3;
    constexpr int kTileK = 64;
    constexpr int kTotalKTiles = KDim / kTileK;
    constexpr int kStrideU32 = 36;  // 32 u32 (64 bf16) + 4 pad (zero bank conflicts)
    constexpr int kWarps = 8;
    constexpr int kThreads = 256;
    static_assert(KDim % kTileK == 0);

    struct StageSmem {
        std::uint32_t a[kStages][kM][kStrideU32];      // 55,296 B
        std::uint32_t b_hi[kStages][kMix][kStrideU32]; // 10,368 B
        std::uint32_t b_lo[kStages][kMix][kStrideU32]; // 10,368 B
    };  // Total = 76,032 B (74.25 KB -> 3 CTAs/SM = 222.75 KB <= 228 KB!)
    struct FinalSmem {
        float final_rows[kM][kMix + 1];
    };
    extern __shared__ unsigned char smem_raw[];
    auto& st = *reinterpret_cast<StageSmem*>(smem_raw);
    auto& fn = *reinterpret_cast<FinalSmem*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int split = static_cast<int>(blockIdx.x);
    const int m_block = static_cast<int>(blockIdx.y);
    const int row_base = m_block * kM;
    const int kt_begin = (kTotalKTiles * split) / num_splits;
    const int kt_end = (kTotalKTiles * (split + 1)) / num_splits;
    const int iters = kt_end - kt_begin;
    const int k_start = kt_begin * kTileK;
    const std::uint64_t evict_first = l2_policy_evict_first();

    constexpr bool FnIsSplit = (Fmt == FnFmt::kBf16Split);
    constexpr bool FnIsF16 = (Fmt == FnFmt::kF16);

    // 24 x 64 FP32 = 384 float4s across 256 threads (tid < 128 loads 2, tid >= 128 loads 1).
    auto prefetch_b_f32 = [&](int k_base, float4& r0, float4& r1) {
        const auto* fn32 = static_cast<const float*>(hc_fn);
        {
            const int m = tid >> 4;      // 0..15
            const int c4 = tid & 15;     // 0..15 (16 float4 = 64 floats)
            r0 = __ldg(reinterpret_cast<const float4*>(fn32 + static_cast<std::size_t>(m) * KDim + k_base + c4 * 4));
        }
        if (tid < 128) {
            const int idx = 256 + tid;   // 256..383
            const int m = idx >> 4;      // 16..23
            const int c4 = idx & 15;     // 0..15
            r1 = __ldg(reinterpret_cast<const float4*>(fn32 + static_cast<std::size_t>(m) * KDim + k_base + c4 * 4));
        }
    };

    auto store_b_f32 = [&](int stage, const float4& r0, const float4& r1) {
        {
            const int m = tid >> 4;
            const int c4 = tid & 15;
            std::uint32_t hi0, lo0, hi1, lo1;
            split_f32x2_to_bf16x2(r0.x, r0.y, hi0, lo0);
            split_f32x2_to_bf16x2(r0.z, r0.w, hi1, lo1);
            const int u32_col = c4 * 2;
            st.b_hi[stage][m][u32_col] = hi0;
            st.b_hi[stage][m][u32_col + 1] = hi1;
            st.b_lo[stage][m][u32_col] = lo0;
            st.b_lo[stage][m][u32_col + 1] = lo1;
        }
        if (tid < 128) {
            const int idx = 256 + tid;
            const int m = idx >> 4;
            const int c4 = idx & 15;
            std::uint32_t hi0, lo0, hi1, lo1;
            split_f32x2_to_bf16x2(r1.x, r1.y, hi0, lo0);
            split_f32x2_to_bf16x2(r1.z, r1.w, hi1, lo1);
            const int u32_col = c4 * 2;
            st.b_hi[stage][m][u32_col] = hi0;
            st.b_hi[stage][m][u32_col + 1] = hi1;
            st.b_lo[stage][m][u32_col] = lo0;
            st.b_lo[stage][m][u32_col + 1] = lo1;
        }
    };

    auto load_b_sync = [&](int stage, int k_base) {
        if constexpr (FnIsF16) {
            // 24 x 64 FP16 = 192 uint4s across 256 threads
            if (tid < 192) {
                const auto* fn16 = static_cast<const std::uint16_t*>(hc_fn);
                const int m = tid >> 3;
                const int c = tid & 7;
                const uint4 raw = load_nc_u4_pipe(fn16 + static_cast<std::size_t>(m) * KDim + k_base + c * 8);
                std::uint32_t hi0, lo0, hi1, lo1, hi2, lo2, hi3, lo3;
                split_f16x2_to_bf16x2(raw.x, hi0, lo0);
                split_f16x2_to_bf16x2(raw.y, hi1, lo1);
                split_f16x2_to_bf16x2(raw.z, hi2, lo2);
                split_f16x2_to_bf16x2(raw.w, hi3, lo3);
                const int u32_col = c * 4;
                st.b_hi[stage][m][u32_col] = hi0;
                st.b_hi[stage][m][u32_col + 1] = hi1;
                st.b_hi[stage][m][u32_col + 2] = hi2;
                st.b_hi[stage][m][u32_col + 3] = hi3;
                st.b_lo[stage][m][u32_col] = lo0;
                st.b_lo[stage][m][u32_col + 1] = lo1;
                st.b_lo[stage][m][u32_col + 2] = lo2;
                st.b_lo[stage][m][u32_col + 3] = lo3;
            }
        } else if constexpr (!FnIsSplit) {
            float4 r0{}, r1{};
            prefetch_b_f32(k_base, r0, r1);
            store_b_f32(stage, r0, r1);
        }
    };

    if (row_base < static_cast<int>(rows) && iters > 0) {
        if constexpr (FnIsSplit) {
            if (tid < 192) {
                const auto* hi_base = static_cast<const Bf16Bits*>(hc_fn);
                const auto* lo_base = hi_base + static_cast<std::size_t>(kMix) * KDim;
                const int m = tid >> 3;
                const int c = tid & 7;
                const std::size_t off = static_cast<std::size_t>(m) * KDim + k_start + c * 8;
                cp_async_cg_16(&st.b_hi[0][m][c * 4], hi_base + off);
                cp_async_cg_16(&st.b_lo[0][m][c * 4], lo_base + off);
            }
        } else {
            load_b_sync(0, k_start);
        }
    }

    pdl_wait();

    if (row_base >= static_cast<int>(rows)) {
        pdl_trigger();
        return;
    }
    const int valid_rows = min(kM, static_cast<int>(rows) - row_base);

    // 128 x 64 BF16 = 1024 uint4s -> 4 cp.async.cg.16 per thread!
    auto issue_a_cpasync = [&](int stage, int k_base) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = s * kThreads + tid;
            const int r = idx >> 3;  // 0..127
            const int c = idx & 7;   // 0..7 (8 uint4 = 64 bf16)
            std::uint32_t* dst = &st.a[stage][r][c * 4];
            if (r < valid_rows) {
                cp_async_cg_16_hint(dst, act + static_cast<std::size_t>(row_base + r) * act_row_stride + k_base + c * 8,
                                    evict_first);
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = 0u;
            }
        }
    };

    auto issue_a_and_b_cpasync = [&](int stage, int k_base) {
        issue_a_cpasync(stage, k_base);
        if constexpr (FnIsSplit) {
            if (tid < 192) {
                const auto* hi_base = static_cast<const Bf16Bits*>(hc_fn);
                const auto* lo_base = hi_base + static_cast<std::size_t>(kMix) * KDim;
                const int m = tid >> 3;
                const int c = tid & 7;
                const std::size_t off = static_cast<std::size_t>(m) * KDim + k_base + c * 8;
                cp_async_cg_16(&st.b_hi[stage][m][c * 4], hi_base + off);
                cp_async_cg_16(&st.b_lo[stage][m][c * 4], lo_base + off);
            }
        }
        cp_async_commit();
    };

    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int r_lo = warp * 16 + gid;
    const int r_hi = r_lo + 8;

    float acc[3][4];
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = 0.0f;
    }
    float r_sq_lo = 0.0f;
    float r_sq_hi = 0.0f;

    if (iters > 0) {
        issue_a_cpasync(0, k_start);
        cp_async_commit();
        if (iters >= 2) {
            issue_a_and_b_cpasync(1, k_start + kTileK);
            load_b_sync(1, k_start + kTileK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int a_ld_row = warp * 16 + (lane & 15);
        const int a_ld_col = (lane >= 16) ? 4 : 0;
        const int b_ld_row = lane & 7;
        const int b_ld_col = (lane & 8) ? 4 : 0;
        const bool b_ld_lo = (lane >= 16);

        for (int it = 0; it < iters; ++it) {
            const int cur = it % kStages;
            const bool has_next = (it + 2 < iters);
            const int nxt_stage = (it + 2) % kStages;
            const int nxt_k = k_start + (it + 2) * kTileK;
            float4 br0{}, br1{};
            if (has_next) {
                issue_a_and_b_cpasync(nxt_stage, nxt_k);
                if constexpr (!FnIsSplit && !FnIsF16) {
                    prefetch_b_f32(nxt_k, br0, br1);
                } else if constexpr (FnIsF16) {
                    load_b_sync(nxt_stage, nxt_k);
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ku = ks * 8;
                std::uint32_t af[4];
                ldmatrix_x4(af, &st.a[cur][a_ld_row][ku + a_ld_col]);
                {
                    const float x0 = lo_bf16(af[0]), x1 = hi_bf16(af[0]);
                    const float x2 = lo_bf16(af[2]), x3 = hi_bf16(af[2]);
                    r_sq_lo = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, __fmaf_rn(x3, x3, r_sq_lo))));
                    const float y0 = lo_bf16(af[1]), y1 = hi_bf16(af[1]);
                    const float y2 = lo_bf16(af[3]), y3 = hi_bf16(af[3]);
                    r_sq_hi = __fmaf_rn(y0, y0, __fmaf_rn(y1, y1, __fmaf_rn(y2, y2, __fmaf_rn(y3, y3, r_sq_hi))));
                }
#pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const void* b_ptr = b_ld_lo
                                            ? static_cast<const void*>(&st.b_lo[cur][nt * 8 + b_ld_row][ku + b_ld_col])
                                            : static_cast<const void*>(&st.b_hi[cur][nt * 8 + b_ld_row][ku + b_ld_col]);
                    std::uint32_t b4[4];
                    ldmatrix_x4(b4, b_ptr);
                    const std::uint32_t bhi[2] = {b4[0], b4[1]};
                    const std::uint32_t blo[2] = {b4[2], b4[3]};
                    mma_m16n8k16_bf16(acc[nt], af, bhi);
                    mma_m16n8k16_bf16(acc[nt], af, blo);
                }
            }
            if constexpr (!FnIsSplit && !FnIsF16) {
                if (has_next) {
                    store_b_f32(nxt_stage, br0, br1);
                }
            }
            if (it + 1 < iters) {
                if (it + 2 < iters)
                    cp_async_wait<1>();
                else
                    cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    r_sq_lo = __fadd_rn(r_sq_lo, __shfl_xor_sync(kFullMask, r_sq_lo, 1));
    r_sq_lo = __fadd_rn(r_sq_lo, __shfl_xor_sync(kFullMask, r_sq_lo, 2));
    r_sq_hi = __fadd_rn(r_sq_hi, __shfl_xor_sync(kFullMask, r_sq_hi, 1));
    r_sq_hi = __fadd_rn(r_sq_hi, __shfl_xor_sync(kFullMask, r_sq_hi, 2));

    __syncthreads();
    if (r_lo < valid_rows) {
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int n0 = nt * 8 + 2 * lid;
            fn.final_rows[r_lo][n0] = acc[nt][0];
            fn.final_rows[r_lo][n0 + 1] = acc[nt][1];
        }
        if (lid == 0) fn.final_rows[r_lo][kMix] = r_sq_lo;
    }
    if (r_hi < valid_rows) {
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int n0 = nt * 8 + 2 * lid;
            fn.final_rows[r_hi][n0] = acc[nt][2];
            fn.final_rows[r_hi][n0 + 1] = acc[nt][3];
        }
        if (lid == 0) fn.final_rows[r_hi][kMix] = r_sq_hi;
    }
    __syncthreads();

    if (num_splits == 1) {
        if (tid < valid_rows) {
            const std::size_t row = static_cast<std::size_t>(row_base + tid);
            float mixes[kMix];
#pragma unroll
            for (int m = 0; m < kMix; ++m) mixes[m] = fn.final_rows[tid][m];
            mixes_finalize(mixes, fn.final_rows[tid][kMix], static_cast<float>(KDim), hc_scale, hc_base, hp,
                           post_out + row * kStreams, res_out + row * (kStreams * kStreams), pre_out + row * kStreams);
        }
        pdl_trigger();
        return;
    }

    for (int r = warp; r < valid_rows; r += kWarps) {
        if (lane < kMix + 1) {
            const std::size_t dst_off =
                (static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(num_splits) +
                 static_cast<std::size_t>(split)) *
                    kMultiRowRowStride +
                lane;
            partials[dst_off] = fn.final_rows[r][lane];
        }
    }
    pdl_trigger();
}

// High-T Stage 2A (rows <= 256): 1 CTA/row x 4 warps cooperatively reduce num_splits in deterministic order.
template <int KDim>
__global__ void __launch_bounds__(128)
    mhc_mixes_splitk_high_t_reduce_cta_kernel(const float* __restrict__ partials, const float* __restrict__ hc_scale,
                                              const float* __restrict__ hc_base, float* __restrict__ post_out,
                                              float* __restrict__ res_out, float* __restrict__ pre_out,
                                              std::uint32_t rows, int num_splits, MhcHyperParams hp) {
    __shared__ float s_wred[4][32];
    __shared__ float s_final[32];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::uint32_t row = blockIdx.x;

    pdl_wait();
    if (row >= rows) {
        pdl_trigger();
        return;
    }

    const int s_begin = (num_splits * warp) / 4;
    const int s_end = (num_splits * (warp + 1)) / 4;
    if (lane < kMix + 1) {
        const float* base =
            partials + static_cast<std::size_t>(row) * static_cast<std::size_t>(num_splits) * kMultiRowRowStride + lane;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int s = s_begin;
        for (; s + 3 < s_end; s += 4) {
            const float v0 = load_cg_f32_pipe(base + (s + 0) * kMultiRowRowStride);
            const float v1 = load_cg_f32_pipe(base + (s + 1) * kMultiRowRowStride);
            const float v2 = load_cg_f32_pipe(base + (s + 2) * kMultiRowRowStride);
            const float v3 = load_cg_f32_pipe(base + (s + 3) * kMultiRowRowStride);
            s0 = __fadd_rn(s0, v0);
            s1 = __fadd_rn(s1, v1);
            s2 = __fadd_rn(s2, v2);
            s3 = __fadd_rn(s3, v3);
        }
        float sum = __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
        for (; s < s_end; ++s) {
            sum = __fadd_rn(sum, load_cg_f32_pipe(base + s * kMultiRowRowStride));
        }
        s_wred[warp][lane] = sum;
    }
    __syncthreads();
    pdl_trigger();

    if (warp == 0 && lane < kMix + 1) {
        s_final[lane] = __fadd_rn(__fadd_rn(s_wred[0][lane], s_wred[1][lane]),
                                  __fadd_rn(s_wred[2][lane], s_wred[3][lane]));
    }
    __syncwarp();

    if (threadIdx.x == 0) {
        float mixes[kMix];
#pragma unroll
        for (int m = 0; m < kMix; ++m) mixes[m] = s_final[m];
        mixes_finalize(mixes, s_final[kMix], static_cast<float>(KDim), hc_scale, hc_base, hp,
                       post_out + static_cast<std::size_t>(row) * kStreams,
                       res_out + static_cast<std::size_t>(row) * (kStreams * kStreams),
                       pre_out + static_cast<std::size_t>(row) * kStreams);
    }
}

// High-T Stage 2B (256 < rows <= 768): 8 warps/CTA = 4 rows/CTA x 2 warps/row (160 CTAs @ T=640 = all 132 SMs!).
// Warps 0..7 cooperatively reduce splits in parallel, trigger PDL, then warp 0 runs 4-lane lockstep Sinkhorn!
template <int KDim>
__global__ void __launch_bounds__(256)
    mhc_mixes_splitk_high_t_reduce_2w_kernel(const float* __restrict__ partials, const float* __restrict__ hc_scale,
                                             const float* __restrict__ hc_base, float* __restrict__ post_out,
                                             float* __restrict__ res_out, float* __restrict__ pre_out,
                                             std::uint32_t rows, int num_splits, MhcHyperParams hp) {
    __shared__ float s_wred[8][32];
    __shared__ float s_final[4][32];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int local_r = warp >> 1;  // 0..3
    const int sub = warp & 1;       // 0..1
    const std::uint32_t row_base = blockIdx.x * 4u;
    const std::uint32_t row = row_base + static_cast<std::uint32_t>(local_r);

    pdl_wait();
    if (row < rows && lane < kMix + 1) {
        const int half = num_splits >> 1;
        const int s_begin = (sub == 0) ? 0 : half;
        const int s_end = (sub == 0) ? half : num_splits;
        const float* base =
            partials + static_cast<std::size_t>(row) * static_cast<std::size_t>(num_splits) * kMultiRowRowStride + lane;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int s = s_begin;
        for (; s + 3 < s_end; s += 4) {
            const float v0 = load_cg_f32_pipe(base + (s + 0) * kMultiRowRowStride);
            const float v1 = load_cg_f32_pipe(base + (s + 1) * kMultiRowRowStride);
            const float v2 = load_cg_f32_pipe(base + (s + 2) * kMultiRowRowStride);
            const float v3 = load_cg_f32_pipe(base + (s + 3) * kMultiRowRowStride);
            s0 = __fadd_rn(s0, v0);
            s1 = __fadd_rn(s1, v1);
            s2 = __fadd_rn(s2, v2);
            s3 = __fadd_rn(s3, v3);
        }
        float sum = __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
        for (; s < s_end; ++s) {
            sum = __fadd_rn(sum, load_cg_f32_pipe(base + s * kMultiRowRowStride));
        }
        s_wred[warp][lane] = sum;
    }
    __syncthreads();
    pdl_trigger();

    if (sub == 0 && row < rows && lane < kMix + 1) {
        s_final[local_r][lane] = __fadd_rn(s_wred[warp][lane], s_wred[warp + 1][lane]);
    }
    __syncthreads();

    if (warp == 0 && lane < 4) {
        const std::uint32_t out_row = row_base + static_cast<std::uint32_t>(lane);
        if (out_row < rows) {
            float mixes[kMix];
#pragma unroll
            for (int m = 0; m < kMix; ++m) mixes[m] = s_final[lane][m];
            mixes_finalize(mixes, s_final[lane][kMix], static_cast<float>(KDim), hc_scale, hc_base, hp,
                           post_out + static_cast<std::size_t>(out_row) * kStreams,
                           res_out + static_cast<std::size_t>(out_row) * (kStreams * kStreams),
                           pre_out + static_cast<std::size_t>(out_row) * kStreams);
        }
    }
}

// High-T Stage 2C (rows > 768): 8 warps/CTA = 8 rows/CTA x 1 warp/row, then warp 0 runs 8-lane lockstep Sinkhorn!
template <int KDim>
__global__ void __launch_bounds__(256)
    mhc_mixes_splitk_high_t_reduce_warp_kernel(const float* __restrict__ partials, const float* __restrict__ hc_scale,
                                               const float* __restrict__ hc_base, float* __restrict__ post_out,
                                               float* __restrict__ res_out, float* __restrict__ pre_out,
                                               std::uint32_t rows, int num_splits, MhcHyperParams hp) {
    __shared__ float s_row[8][32];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::uint32_t row_base = blockIdx.x * 8u;
    const std::uint32_t row = row_base + static_cast<std::uint32_t>(warp);

    pdl_wait();
    if (row < rows && lane < kMix + 1) {
        const float* base =
            partials + static_cast<std::size_t>(row) * static_cast<std::size_t>(num_splits) * kMultiRowRowStride + lane;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int s = 0;
        for (; s + 3 < num_splits; s += 4) {
            const float v0 = load_cg_f32_pipe(base + (s + 0) * kMultiRowRowStride);
            const float v1 = load_cg_f32_pipe(base + (s + 1) * kMultiRowRowStride);
            const float v2 = load_cg_f32_pipe(base + (s + 2) * kMultiRowRowStride);
            const float v3 = load_cg_f32_pipe(base + (s + 3) * kMultiRowRowStride);
            s0 = __fadd_rn(s0, v0);
            s1 = __fadd_rn(s1, v1);
            s2 = __fadd_rn(s2, v2);
            s3 = __fadd_rn(s3, v3);
        }
        float sum = __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
        for (; s < num_splits; ++s) {
            sum = __fadd_rn(sum, load_cg_f32_pipe(base + s * kMultiRowRowStride));
        }
        s_row[warp][lane] = sum;
    }
    __syncthreads();
    pdl_trigger();

    if (warp == 0 && lane < 8) {
        const std::uint32_t out_row = row_base + static_cast<std::uint32_t>(lane);
        if (out_row < rows) {
            float mixes[kMix];
#pragma unroll
            for (int m = 0; m < kMix; ++m) mixes[m] = s_row[lane][m];
            mixes_finalize(mixes, s_row[lane][kMix], static_cast<float>(KDim), hc_scale, hc_base, hp,
                           post_out + static_cast<std::size_t>(out_row) * kStreams,
                           res_out + static_cast<std::size_t>(out_row) * (kStreams * kStreams),
                           pre_out + static_cast<std::size_t>(out_row) * kStreams);
        }
    }
}

// Pipelined deterministic L2 sum over [0, Count) contiguous splits (stride = 32 floats).
template <int Count>
__device__ __forceinline__ float sum_splits_pipe_contig(const float* base_ptr) {
    if constexpr ((Count % 8) == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int i = 0; i < Count; i += 8) {
            const float v0 = load_cg_f32_pipe(base_ptr + (i + 0) * kMultiRowRowStride);
            const float v1 = load_cg_f32_pipe(base_ptr + (i + 1) * kMultiRowRowStride);
            const float v2 = load_cg_f32_pipe(base_ptr + (i + 2) * kMultiRowRowStride);
            const float v3 = load_cg_f32_pipe(base_ptr + (i + 3) * kMultiRowRowStride);
            const float v4 = load_cg_f32_pipe(base_ptr + (i + 4) * kMultiRowRowStride);
            const float v5 = load_cg_f32_pipe(base_ptr + (i + 5) * kMultiRowRowStride);
            const float v6 = load_cg_f32_pipe(base_ptr + (i + 6) * kMultiRowRowStride);
            const float v7 = load_cg_f32_pipe(base_ptr + (i + 7) * kMultiRowRowStride);
            s0 = __fadd_rn(s0, __fadd_rn(v0, v4));
            s1 = __fadd_rn(s1, __fadd_rn(v1, v5));
            s2 = __fadd_rn(s2, __fadd_rn(v2, v6));
            s3 = __fadd_rn(s3, __fadd_rn(v3, v7));
        }
        return __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
    } else if constexpr ((Count % 4) == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int i = 0; i < Count; i += 4) {
            const float v0 = load_cg_f32_pipe(base_ptr + (i + 0) * kMultiRowRowStride);
            const float v1 = load_cg_f32_pipe(base_ptr + (i + 1) * kMultiRowRowStride);
            const float v2 = load_cg_f32_pipe(base_ptr + (i + 2) * kMultiRowRowStride);
            const float v3 = load_cg_f32_pipe(base_ptr + (i + 3) * kMultiRowRowStride);
            s0 = __fadd_rn(s0, v0);
            s1 = __fadd_rn(s1, v1);
            s2 = __fadd_rn(s2, v2);
            s3 = __fadd_rn(s3, v3);
        }
        return __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
    } else {
        float v[Count];
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            v[i] = load_cg_f32_pipe(base_ptr + i * kMultiRowRowStride);
        }
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < Count; ++i) sum = __fadd_rn(sum, v[i]);
        return sum;
    }
}

// ============================================================================
// Multi-Row Shared-Weight 2-Stage PDL Split-K hc_mixes + Sinkhorn (Non-Cluster!)
// ============================================================================
// Stage 1: 80-128 non-cluster CTAs prefetch hc_fn ([24, KDim] FP32) ONCE before
// pdl_wait(), then reuse weights in registers across ALL T rows (4-row unrolled
// shuffle interleaving in 16-20 KB SMEM) and write row-major contiguous L2
// partials[row][split][0..24] with ZERO atomics and immediate pdl_trigger().
// Stage 2: T parallel CTAs (1 CTA/row, PDL-overlapped!) reduce each row's contiguous
// [Splits, 32] L2 slice across 5-8 warps (16 L2 loads/thread!), call pdl_trigger()
// on the 2-slot ping-pong buffer so the next call prefetches immediately, and run
// Sinkhorn in parallel across all T SMs!

template <int KDim, int Splits, int RedWarps>
__global__ void __launch_bounds__(RedWarps * 32)
    mhc_mixes_stage2_reduce_kernel(const __grid_constant__ MhcMixesParams p,
                                   const float* __restrict__ partials) {
    static_assert((Splits % (RedWarps * 8)) == 0);
    constexpr int kChunk = Splits / RedWarps;

    __shared__ float s_wred[RedWarps][32];
    __shared__ float s_final[32];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x);

    // Wait for Stage 1 to finish writing partials; coherent ld.global.cg follows!
    pdl_wait();
    if (row >= static_cast<int>(p.rows)) {
        pdl_trigger();
        return;
    }

    const float* row_base =
        partials + static_cast<std::size_t>(row) * static_cast<std::size_t>(Splits) * kMultiRowRowStride;
    if (lane < kMix + 1) {
        const float* ptr = row_base + static_cast<std::size_t>(warp * kChunk) * kMultiRowRowStride + lane;
        s_wred[warp][lane] = sum_splits_pipe_contig<kChunk>(ptr);
    }
    __syncthreads();
    // All reads from partials[slot] are complete; next call uses the opposite ping-pong slot!
    pdl_trigger();

    if (warp == 0 && lane < kMix + 1) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < RedWarps; ++w) sum = __fadd_rn(sum, s_wred[w][lane]);
        s_final[lane] = sum;
    }
    __syncwarp();

    if (threadIdx.x == 0) {
        float mixes[kMix];
#pragma unroll
        for (int m = 0; m < kMix; ++m) mixes[m] = s_final[m];
        mixes_finalize(mixes, s_final[kMix], static_cast<float>(KDim), p.hc_scale, p.hc_base, p.hp,
                       p.post_mix_out + static_cast<std::size_t>(row) * kStreams,
                       p.res_mix_out + static_cast<std::size_t>(row) * (kStreams * kStreams),
                       p.next_pre_mix_out + static_cast<std::size_t>(row) * kStreams);
    }
}

// ============================================================================
// Single-Kernel Deterministic Last-CTA Fused Split-K MMA hc_mixes + Sinkhorn
// ============================================================================
// Eliminates the 2nd kernel launch (stage2_reduce) completely (-84 CUDA Graph
// launches/round, zero PDL handoff, zero extra CTA startup):
// - KDim=20480 (T <= 12): 80 CTAs x 256 threads (8 warps), kTileK=256 (kIters=1!),
// with 100% of hc_fn prefetched via cache-streaming ld.global.cs before pdl_wait().
// - KDim=5120 (T <= 16): 40 CTAs x 256 threads (8 warps), kTileK=128 (kIters=1!).
// - Last arriving CTA (detected via atom.add.acq_rel.gpu.global.u32 on the
// self-resetting per-slot arrival counter) deterministically sums
// partials[row][0..Splits-1] in fixed order using warp-parallel L2 loads and
// runs SIMT lockstep Sinkhorn (1 lane/row, 4-way ILP fast_rcp).

template <int Splits, int Warps>
__device__ __forceinline__ void fused_last_cta_finalize(
    const MhcMixesParams& p, const float* __restrict__ partials, int rows, float rms_numel,
    float (&s_final)[kMultiRowMaxT][kMix + 1], float (&s_wred)[Warps][32]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Phase 1: Cooperative warp-parallel deterministic L2 reduction -> s_final[row][0..24]
    if (rows == 1) {
        constexpr int kRedWarps =
            (Splits % 8 == 0 && Warps >= 8) ? 8
                                            : ((Splits % 5 == 0 && Warps >= 5) ? 5
                                                                               : ((Splits % 4 == 0 && Warps >= 4) ? 4 : 1));
        constexpr int kChunk = Splits / kRedWarps;
        static_assert((Splits % kRedWarps) == 0);
        if (warp < kRedWarps && lane < kMix + 1) {
            const float* ptr = partials + static_cast<std::size_t>(warp * kChunk) * kMultiRowRowStride + lane;
            s_wred[warp][lane] = sum_splits_pipe_contig<kChunk>(ptr);
        }
        __syncthreads();
        if (warp == 0 && lane < kMix + 1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kRedWarps; ++w) sum = __fadd_rn(sum, s_wred[w][lane]);
            s_final[0][lane] = sum;
        }
        __syncthreads();
    } else if constexpr ((Splits % 2) == 0) {
        if (rows <= (Warps / 2)) {
            // 2 warps per row (T=2..4 on 8 warps -> halves L2 read latency!).
            constexpr int kHalf = Splits / 2;
            const int r = warp >> 1;
            const int sub = warp & 1;
            if (r < rows && lane < kMix + 1) {
                const float* row_base =
                    partials + static_cast<std::size_t>(r) * static_cast<std::size_t>(Splits) * kMultiRowRowStride;
                s_wred[warp][lane] = sum_splits_pipe_contig<kHalf>(
                    row_base + static_cast<std::size_t>(sub * kHalf) * kMultiRowRowStride + lane);
            }
            __syncthreads();
            if (sub == 0 && r < rows && lane < kMix + 1) {
                s_final[r][lane] = __fadd_rn(s_wred[warp][lane], s_wred[warp + 1][lane]);
            }
            __syncthreads();
        } else {
            for (int r = warp; r < rows; r += Warps) {
                const float* row_base =
                    partials + static_cast<std::size_t>(r) * static_cast<std::size_t>(Splits) * kMultiRowRowStride;
                if (lane < kMix + 1) {
                    s_final[r][lane] = sum_splits_pipe_contig<Splits>(row_base + lane);
                }
            }
            __syncthreads();
        }
    } else {
        for (int r = warp; r < rows; r += Warps) {
            const float* row_base =
                partials + static_cast<std::size_t>(r) * static_cast<std::size_t>(Splits) * kMultiRowRowStride;
            if (lane < kMix + 1) {
                s_final[r][lane] = sum_splits_pipe_contig<Splits>(row_base + lane);
            }
        }
        __syncthreads();
    }

    // Phase 2: 100% SIMT lockstep Sinkhorn (1 lane per row: T=1..32 in 1 warp, T=33..64 in 2 warps!).
    // Zero subpartition contention and zero SMEM bank conflicts (gcd(kMix+1=25, 32) == 1).
    if (tid < rows) {
        float mixes[kMix];
#pragma unroll
        for (int m = 0; m < kMix; ++m) mixes[m] = s_final[tid][m];
        mixes_finalize(mixes, s_final[tid][kMix], rms_numel, p.hc_scale, p.hc_base, p.hp,
                       p.post_mix_out + static_cast<std::size_t>(tid) * kStreams,
                       p.res_mix_out + static_cast<std::size_t>(tid) * (kStreams * kStreams),
                       p.next_pre_mix_out + static_cast<std::size_t>(tid) * kStreams);
    }
}

// Ultra-low-latency Single-Kernel 128-CTA FP32 FMA hc_mixes + Sinkhorn (T = 1, KDim=20480).
// 128 CTAs (97% of 132 SMs in 1 wave) x 192 threads (6 warps x 4 hc_fn rows/warp):
// - Zero BF16 splitting, zero B-matrix SMEM writes, <1.5 KB total SMEM.
// - Loads 100% of hc_fn [24, 160] FP32 into registers BEFORE pdl_wait() via ld.global.cs.
// - Last CTA reduces 128 L2 partials across 4 warps (32 splits/warp) and runs Sinkhorn.
template <int KDim>
__global__ void __launch_bounds__(192)
    mhc_mixes_fused_t1_160_fma_kernel(const __grid_constant__ MhcMixesParams p,
                                      float* __restrict__ partials,
                                      std::uint32_t* __restrict__ arrival_counter) {
    constexpr int kTileK = 160;
    constexpr int kSplits = KDim / kTileK;  // 128 for KDim=20480
    static_assert(KDim % kTileK == 0 && kSplits <= kMultiRowMaxSplits);

    struct StageSmem {
        uint2 s_act[40];         // 320 B
        float s_out[kMix + 1];   // 100 B
    };
    struct FinalSmem {
        float wred[4][32];       // 512 B
        float final_row[kMix + 1];
    };
    __shared__ union {
        StageSmem st;
        FinalSmem fn;
    } smem;
    __shared__ std::uint32_t s_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..5
    const int lane = tid & 31;   // 0..31
    const int split = static_cast<int>(blockIdx.x);
    const int k_cta = split * kTileK;
    const int m_base = warp * 4;
    const int sub_m = lane >> 3;  // 0..3
    const int sub_c = lane & 7;   // 0..7

    float4 f_a[4];
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
        f_a[rm] = load_cs_f4(p.hc_fn + static_cast<std::size_t>(m_base + rm) * KDim + k_cta + lane * 4);
    }
    const float4 f_b = load_cs_f4(p.hc_fn + static_cast<std::size_t>(m_base + sub_m) * KDim + k_cta + 128 + sub_c * 4);

    pdl_wait();
    pdl_trigger();

    if (warp == 0) {
        float sq = 0.0f;
        if (lane < 20) {
            const uint4 v = load_nc_u4(p.act + k_cta + lane * 8);
            smem.st.s_act[lane * 2] = make_uint2(v.x, v.y);
            smem.st.s_act[lane * 2 + 1] = make_uint2(v.z, v.w);
            float x8[8];
            unpack_bf16_8(v, x8);
            sq = sq_sum_8(x8);
        }
        sq = warp_sum(sq);
        if (lane == 0) {
            smem.st.s_out[kMix] = sq;
        }
    }
    __syncthreads();

    float xa[4], xb[4];
    unpack_bf16_4(smem.st.s_act[lane], xa);
    unpack_bf16_4(smem.st.s_act[32 + sub_c], xb);
    const float d0 =
        __fmaf_rn(f_a[0].w, xa[3], __fmaf_rn(f_a[0].z, xa[2], __fmaf_rn(f_a[0].y, xa[1], __fmul_rn(f_a[0].x, xa[0]))));
    const float d1 =
        __fmaf_rn(f_a[1].w, xa[3], __fmaf_rn(f_a[1].z, xa[2], __fmaf_rn(f_a[1].y, xa[1], __fmul_rn(f_a[1].x, xa[0]))));
    const float d2 =
        __fmaf_rn(f_a[2].w, xa[3], __fmaf_rn(f_a[2].z, xa[2], __fmaf_rn(f_a[2].y, xa[1], __fmul_rn(f_a[2].x, xa[0]))));
    const float d3 =
        __fmaf_rn(f_a[3].w, xa[3], __fmaf_rn(f_a[3].z, xa[2], __fmaf_rn(f_a[3].y, xa[1], __fmul_rn(f_a[3].x, xa[0]))));
    float db = __fmaf_rn(f_b.w, xb[3], __fmaf_rn(f_b.z, xb[2], __fmaf_rn(f_b.y, xb[1], __fmul_rn(f_b.x, xb[0]))));
    db = __fadd_rn(db, __shfl_xor_sync(kFullMask, db, 1));
    db = __fadd_rn(db, __shfl_xor_sync(kFullMask, db, 2));
    db = __fadd_rn(db, __shfl_xor_sync(kFullMask, db, 4));
    const float db_for_rm = __shfl_sync(kFullMask, db, (lane & 3) * 8);
    const bool odd1 = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;
    const float a = __fadd_rn(odd1 ? d1 : d0, __shfl_xor_sync(kFullMask, odd1 ? d0 : d1, 1));
    const float b = __fadd_rn(odd1 ? d3 : d2, __shfl_xor_sync(kFullMask, odd1 ? d2 : d3, 1));
    float c = __fadd_rn(hi2 ? b : a, __shfl_xor_sync(kFullMask, hi2 ? a : b, 2));
    c = __fadd_rn(c, __shfl_xor_sync(kFullMask, c, 4));
    c = __fadd_rn(c, __shfl_xor_sync(kFullMask, c, 8));
    c = __fadd_rn(c, __shfl_xor_sync(kFullMask, c, 16));
    if (lane < 4) {
        smem.st.s_out[m_base + lane] = __fadd_rn(c, db_for_rm);
    }
    __syncthreads();

    if (warp == 0 && lane < kMix + 1) {
        partials[static_cast<std::size_t>(split) * kMultiRowRowStride + lane] = smem.st.s_out[lane];
    }

    __syncthreads();
    if (tid == 0) {
        std::uint32_t old = 0u;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(old)
                     : "l"(arrival_counter)
                     : "memory");
        s_is_last = (old == static_cast<std::uint32_t>(kSplits - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;

    if (tid == 0) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" ::"l"(arrival_counter) : "memory");
    }

    if (warp < 4 && lane < kMix + 1) {
        smem.fn.wred[warp][lane] =
            sum_splits_pipe_contig<32>(partials + static_cast<std::size_t>(warp * 32) * kMultiRowRowStride + lane);
    }
    __syncthreads();
    if (warp == 0 && lane < kMix + 1) {
        smem.fn.final_row[lane] = __fadd_rn(__fadd_rn(smem.fn.wred[0][lane], smem.fn.wred[1][lane]),
                                            __fadd_rn(smem.fn.wred[2][lane], smem.fn.wred[3][lane]));
    }
    __syncwarp();
    if (tid == 0) {
        float mixes[kMix];
#pragma unroll
        for (int m = 0; m < kMix; ++m) mixes[m] = smem.fn.final_row[m];
        mixes_finalize(mixes, smem.fn.final_row[kMix], static_cast<float>(KDim), p.hc_scale, p.hc_base, p.hp,
                       p.post_mix_out, p.res_mix_out, p.next_pre_mix_out);
    }
}

// Non-cluster Single-Kernel Fused Split-K MMA with kIters=1 (100% hc_fn prefetched before pdl_wait!),
// immediate pdl_trigger() after pdl_wait() so Call k+1 overlaps on free SMs,
// zero redundant __threadfence() (atom.add.acq_rel.gpu provides release-acquire ordering after bar.sync),
// and SIMT 32-row-parallel Sinkhorn with 4-way ILP fast_rcp!
template <int KDim, int Splits, int Warps, int MaxMTiles, bool UseCacheStream = (KDim == kFlat)>
__global__ void __launch_bounds__(Warps * 32, 2)
    mhc_mixes_fused_k1_mma_kernel(const __grid_constant__ MhcMixesParams p,
                                  float* __restrict__ partials,
                                  std::uint32_t* __restrict__ arrival_counter) {
    constexpr int kTileK = KDim / Splits;
    constexpr int kWarps = Warps;
    constexpr int kThreads = Warps * 32;
    static_assert(KDim % Splits == 0);
    static_assert(kTileK % (kWarps * 16) == 0);
    constexpr int kStepsPerWarp = kTileK / (kWarps * 16);
    constexpr int kTileU32 = kTileK / 2;
    constexpr int kStrideU32 = kTileU32 + 4;               // +4 u32 pad -> zero SMEM bank conflicts
    constexpr int kBF4Cols = kTileK / 4;
    constexpr int kBSteps = (kMix * kBF4Cols) / kThreads;
    constexpr int kAU4Cols = kTileK / 8;
    constexpr int kASteps = (16 * kAU4Cols) / kThreads;
    static_assert((kMix * kBF4Cols) % kThreads == 0);
    static_assert((16 * kAU4Cols) % kThreads == 0);

    struct MmaSmem {
        std::uint32_t a[16][kStrideU32];
        std::uint32_t b_hi[kMix][kStrideU32];
        std::uint32_t b_lo[kMix][kStrideU32];
    };
    struct RedSmem {
        float warp_out[kWarps][16][kMix + 1];
    };
    struct FinalSmem {
        float final_rows[kMultiRowMaxT][kMix + 1];
        float wred[kWarps][32];
    };
    __shared__ union {
        MmaSmem st;
        RedSmem rd;
        FinalSmem fn;
    } smem;
    __shared__ std::uint32_t s_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int split = static_cast<int>(blockIdx.x);
    const int k_base = split * kTileK;

    // Prefetch 100% of this CTA's hc_fn [24, kTileK] FP32 BEFORE pdl_wait()!
#pragma unroll
    for (int step = 0; step < kBSteps; ++step) {
        const int idx = step * kThreads + tid;
        const int m = idx / kBF4Cols;
        const int col_f4 = idx - m * kBF4Cols;
        const float* fn_ptr = p.hc_fn + static_cast<std::size_t>(m) * KDim + k_base + col_f4 * 4;
        const float4 f = UseCacheStream ? load_cs_f4(fn_ptr) : load_nc_f4(fn_ptr);
        std::uint32_t hi0, lo0, hi1, lo1;
        split_f32x2_to_bf16x2(f.x, f.y, hi0, lo0);
        split_f32x2_to_bf16x2(f.z, f.w, hi1, lo1);
        const int u32_col = col_f4 * 2;
        smem.st.b_hi[m][u32_col] = hi0;
        smem.st.b_hi[m][u32_col + 1] = hi1;
        smem.st.b_lo[m][u32_col] = lo0;
        smem.st.b_lo[m][u32_col + 1] = lo1;
    }

    pdl_wait();
    // Immediately allow next kernel to launch & prefetch read-only weights on free SMs!
    pdl_trigger();

    const int rows = static_cast<int>(p.rows);
    const int num_mt = (rows + 15) >> 4;
    const std::size_t row_stride = (p.act_row_stride != 0) ? p.act_row_stride : static_cast<std::size_t>(KDim);

    const int gid = lane >> 2;
    const int lid = lane & 3;

    float acc[MaxMTiles][3][4];
    float r_sq_lo[MaxMTiles];
    float r_sq_hi[MaxMTiles];
#pragma unroll
    for (int mt = 0; mt < MaxMTiles; ++mt) {
        r_sq_lo[mt] = 0.0f;
        r_sq_hi[mt] = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;
        }
    }

#pragma unroll
    for (int mt = 0; mt < MaxMTiles; ++mt) {
        if (mt < num_mt) {
#pragma unroll
            for (int step = 0; step < kASteps; ++step) {
                const int idx = step * kThreads + tid;
                const int a_r = idx / kAU4Cols;
                const int a_c = idx - a_r * kAU4Cols;
                const int r_global = mt * 16 + a_r;
                std::uint32_t* dst = &smem.st.a[a_r][a_c * 4];
                if (r_global < rows) {
                    const uint4 v =
                        load_nc_u4(p.act + static_cast<std::size_t>(r_global) * row_stride + k_base + a_c * 8);
                    dst[0] = v.x;
                    dst[1] = v.y;
                    dst[2] = v.z;
                    dst[3] = v.w;
                } else {
                    dst[0] = dst[1] = dst[2] = dst[3] = 0u;
                }
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < kStepsPerWarp; ++ks) {
                const int ku = (warp * kStepsPerWarp + ks) * 8;
                std::uint32_t a_frag[4];
                a_frag[0] = smem.st.a[gid][ku + lid];
                a_frag[1] = smem.st.a[gid + 8][ku + lid];
                a_frag[2] = smem.st.a[gid][ku + lid + 4];
                a_frag[3] = smem.st.a[gid + 8][ku + lid + 4];

                {
                    const float x0 = lo_bf16(a_frag[0]), x1 = hi_bf16(a_frag[0]);
                    const float x2 = lo_bf16(a_frag[2]), x3 = hi_bf16(a_frag[2]);
                    r_sq_lo[mt] = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, __fmaf_rn(x3, x3, r_sq_lo[mt]))));
                    const float y0 = lo_bf16(a_frag[1]), y1 = hi_bf16(a_frag[1]);
                    const float y2 = lo_bf16(a_frag[3]), y3 = hi_bf16(a_frag[3]);
                    r_sq_hi[mt] = __fmaf_rn(y0, y0, __fmaf_rn(y1, y1, __fmaf_rn(y2, y2, __fmaf_rn(y3, y3, r_sq_hi[mt]))));
                }

#pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const int n_row = nt * 8 + gid;
                    const std::uint32_t b_hi[2] = {smem.st.b_hi[n_row][ku + lid], smem.st.b_hi[n_row][ku + lid + 4]};
                    mma_m16n8k16_bf16(acc[mt][nt], a_frag, b_hi);
                    const std::uint32_t b_lo[2] = {smem.st.b_lo[n_row][ku + lid], smem.st.b_lo[n_row][ku + lid + 4]};
                    mma_m16n8k16_bf16(acc[mt][nt], a_frag, b_lo);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int mt = 0; mt < MaxMTiles; ++mt) {
        if (mt < num_mt) {
            const int r_base = mt * 16;
            const int valid_m = min(16, rows - r_base);

            float sq_lo = r_sq_lo[mt];
            float sq_hi = r_sq_hi[mt];
            sq_lo = __fadd_rn(sq_lo, __shfl_xor_sync(kFullMask, sq_lo, 1));
            sq_lo = __fadd_rn(sq_lo, __shfl_xor_sync(kFullMask, sq_lo, 2));
            sq_hi = __fadd_rn(sq_hi, __shfl_xor_sync(kFullMask, sq_hi, 1));
            sq_hi = __fadd_rn(sq_hi, __shfl_xor_sync(kFullMask, sq_hi, 2));

#pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int n0 = nt * 8 + 2 * lid;
                smem.rd.warp_out[warp][gid][n0] = acc[mt][nt][0];
                smem.rd.warp_out[warp][gid][n0 + 1] = acc[mt][nt][1];
                smem.rd.warp_out[warp][gid + 8][n0] = acc[mt][nt][2];
                smem.rd.warp_out[warp][gid + 8][n0 + 1] = acc[mt][nt][3];
            }
            if (lid == 0) {
                smem.rd.warp_out[warp][gid][kMix] = sq_lo;
                smem.rd.warp_out[warp][gid + 8][kMix] = sq_hi;
            }
            __syncthreads();

            for (int r = warp; r < valid_m; r += kWarps) {
                if (lane < kMix + 1) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) sum = __fadd_rn(sum, smem.rd.warp_out[w][r][lane]);
                    const std::size_t dst_off =
                        (static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(Splits) + split) *
                            kMultiRowRowStride +
                        lane;
                    partials[dst_off] = sum;
                }
            }
            if (mt + 1 < num_mt) __syncthreads();
        }
    }

    __syncthreads();
    if (tid == 0) {
        std::uint32_t old = 0u;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(old)
                     : "l"(arrival_counter)
                     : "memory");
        s_is_last = (old == static_cast<std::uint32_t>(Splits - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;

    if (tid == 0) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" ::"l"(arrival_counter) : "memory");
    }
    fused_last_cta_finalize<Splits, kWarps>(p, partials, rows, static_cast<float>(KDim), smem.fn.final_rows,
                                            smem.fn.wred);
}

// Unified Single-Kernel Deterministic Last-CTA Fused Split-K MMA hc_mixes + Sinkhorn.
// Supports arbitrary compact Splits (e.g., 20/32/40 CTAs for low-contention mixes_stream!),
// both KDim=5120 (Layer 0 / Draft L0) and KDim=20480, both FP32 and FP16 (0.5x HBM) hc_fn,
// and all T=1..64 (MaxMTiles in {1, 2, 4}) with zero stage2 launch overhead.
template <int KDim, int Splits, int TileK, int Warps, int MaxMTiles, bool UseCacheStream, FnFmt Fmt>
__global__ void __launch_bounds__(Warps * 32, 2)
    mhc_mixes_fused_mma_kernel(const __grid_constant__ MhcMixesParams p,
                               float* __restrict__ partials,
                               std::uint32_t* __restrict__ arrival_counter) {
    constexpr int kPerSplit = KDim / Splits;
    constexpr int kIters = kPerSplit / TileK;
    constexpr int kWarps = Warps;
    constexpr int kThreads = Warps * 32;
    static_assert(KDim % Splits == 0);
    static_assert(kPerSplit % TileK == 0);
    static_assert(TileK % (kWarps * 16) == 0);
    constexpr int kStepsPerWarp = TileK / (kWarps * 16);
    constexpr int kTileU32 = TileK / 2;
    constexpr int kStrideU32 = kTileU32 + 4;
    constexpr int kAU4Cols = TileK / 8;
    constexpr int kASteps = (16 * kAU4Cols) / kThreads;
    static_assert((16 * kAU4Cols) % kThreads == 0);

    struct MmaSmem {
        std::uint32_t a[16][kStrideU32];
        std::uint32_t b_hi[kMix][kStrideU32];
        std::uint32_t b_lo[kMix][kStrideU32];
    };
    struct RedSmem {
        float warp_out[kWarps][16][kMix + 1];
    };
    struct FinalSmem {
        float final_rows[kMultiRowMaxT][kMix + 1];
        float wred[kWarps][32];
    };
    __shared__ union {
        MmaSmem st;
        RedSmem rd;
        FinalSmem fn;
    } smem;
    __shared__ std::uint32_t s_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int split = static_cast<int>(blockIdx.x);
    const int k_split_base = split * kPerSplit;

    auto load_b = [&](int k_base) {
        if constexpr (Fmt == FnFmt::kBf16Split) {
            // Planar [2, 24, KDim] BF16: 128B-coalesced streaming ld.global.cs.v4.u32 + 128-bit st.shared.v4.u32!
            constexpr int kBU4Cols = TileK / 8;
            constexpr int kTotalU4 = kMix * kBU4Cols;
            constexpr int kBSteps16 = (kTotalU4 + kThreads - 1) / kThreads;
            const Bf16Bits* hi_base = p.hc_fn_bf16_split;
            const Bf16Bits* lo_base = p.hc_fn_bf16_split + static_cast<std::size_t>(kMix) * KDim;
#pragma unroll
            for (int step = 0; step < kBSteps16; ++step) {
                const int idx = step * kThreads + tid;
                if (idx < kTotalU4) {
                    const int m = idx / kBU4Cols;
                    const int col_u4 = idx - m * kBU4Cols;
                    const std::size_t off = static_cast<std::size_t>(m) * KDim + k_base + col_u4 * 8;
                    const uint4 v_hi = UseCacheStream ? load_cs_u4(hi_base + off) : load_nc_u4(hi_base + off);
                    const uint4 v_lo = UseCacheStream ? load_cs_u4(lo_base + off) : load_nc_u4(lo_base + off);
                    const int u32_col = col_u4 * 4;
                    *reinterpret_cast<uint4*>(&smem.st.b_hi[m][u32_col]) = v_hi;
                    *reinterpret_cast<uint4*>(&smem.st.b_lo[m][u32_col]) = v_lo;
                }
            }
        } else if constexpr (Fmt == FnFmt::kF16) {
            constexpr int kBU4Cols = TileK / 8;
            constexpr int kTotalU4 = kMix * kBU4Cols;
            constexpr int kBSteps16 = (kTotalU4 + kThreads - 1) / kThreads;
#pragma unroll
            for (int step = 0; step < kBSteps16; ++step) {
                const int idx = step * kThreads + tid;
                if (idx < kTotalU4) {
                    const int m = idx / kBU4Cols;
                    const int col_u4 = idx - m * kBU4Cols;
                    const std::uint16_t* fn_ptr =
                        p.hc_fn_f16 + static_cast<std::size_t>(m) * KDim + k_base + col_u4 * 8;
                    const uint4 raw = UseCacheStream ? load_cs_u4(fn_ptr) : load_nc_u4(fn_ptr);
                    std::uint32_t hi0, lo0, hi1, lo1, hi2, lo2, hi3, lo3;
                    split_f16x2_to_bf16x2(raw.x, hi0, lo0);
                    split_f16x2_to_bf16x2(raw.y, hi1, lo1);
                    split_f16x2_to_bf16x2(raw.z, hi2, lo2);
                    split_f16x2_to_bf16x2(raw.w, hi3, lo3);
                    const int u32_col = col_u4 * 4;
                    smem.st.b_hi[m][u32_col] = hi0;
                    smem.st.b_hi[m][u32_col + 1] = hi1;
                    smem.st.b_hi[m][u32_col + 2] = hi2;
                    smem.st.b_hi[m][u32_col + 3] = hi3;
                    smem.st.b_lo[m][u32_col] = lo0;
                    smem.st.b_lo[m][u32_col + 1] = lo1;
                    smem.st.b_lo[m][u32_col + 2] = lo2;
                    smem.st.b_lo[m][u32_col + 3] = lo3;
                }
            }
        } else {
            constexpr int kBF4Cols = TileK / 4;
            constexpr int kBSteps32 = (kMix * kBF4Cols) / kThreads;
            static_assert((kMix * kBF4Cols) % kThreads == 0);
#pragma unroll
            for (int step = 0; step < kBSteps32; ++step) {
                const int idx = step * kThreads + tid;
                const int m = idx / kBF4Cols;
                const int col_f4 = idx - m * kBF4Cols;
                const float* fn_ptr = p.hc_fn + static_cast<std::size_t>(m) * KDim + k_base + col_f4 * 4;
                const float4 f = UseCacheStream ? load_cs_f4(fn_ptr) : load_nc_f4(fn_ptr);
                std::uint32_t hi0, lo0, hi1, lo1;
                split_f32x2_to_bf16x2(f.x, f.y, hi0, lo0);
                split_f32x2_to_bf16x2(f.z, f.w, hi1, lo1);
                const int u32_col = col_f4 * 2;
                smem.st.b_hi[m][u32_col] = hi0;
                smem.st.b_hi[m][u32_col + 1] = hi1;
                smem.st.b_lo[m][u32_col] = lo0;
                smem.st.b_lo[m][u32_col + 1] = lo1;
            }
        }
    };

    // Prefetch first K-tile of read-only hc_fn BEFORE pdl_wait()!
    load_b(k_split_base);
    pdl_enter<true, true>();

    const int rows = static_cast<int>(p.rows);
    const int num_mt = (rows + 15) >> 4;
    const std::size_t row_stride = (p.act_row_stride != 0) ? p.act_row_stride : static_cast<std::size_t>(KDim);

    const int gid = lane >> 2;
    const int lid = lane & 3;

    float acc[MaxMTiles][3][4];
    float r_sq_lo[MaxMTiles];
    float r_sq_hi[MaxMTiles];
#pragma unroll
    for (int mt = 0; mt < MaxMTiles; ++mt) {
        r_sq_lo[mt] = 0.0f;
        r_sq_hi[mt] = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;
        }
    }

#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int k_base = k_split_base + it * TileK;
        if (it > 0) {
            load_b(k_base);
        }

#pragma unroll
        for (int mt = 0; mt < MaxMTiles; ++mt) {
            if (mt < num_mt) {
                const int tile_rows = min(16, rows - mt * 16);
#pragma unroll
                for (int step = 0; step < kASteps; ++step) {
                    const int idx = step * kThreads + tid;
                    const int a_r = idx / kAU4Cols;
                    const int a_c = idx - a_r * kAU4Cols;
                    if (tile_rows <= 8 && a_r >= 8) continue;
                    const int r_global = mt * 16 + a_r;
                    std::uint32_t* dst = &smem.st.a[a_r][a_c * 4];
                    if (r_global < rows) {
                        const uint4 v =
                            load_nc_u4(p.act + static_cast<std::size_t>(r_global) * row_stride + k_base + a_c * 8);
                        *reinterpret_cast<uint4*>(dst) = v;
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

#pragma unroll
                for (int ks = 0; ks < kStepsPerWarp; ++ks) {
                    const int ku = (warp * kStepsPerWarp + ks) * 8;
                    std::uint32_t a_frag[4];
                    a_frag[0] = smem.st.a[gid][ku + lid];
                    a_frag[1] = (tile_rows > 8) ? smem.st.a[gid + 8][ku + lid] : 0u;
                    a_frag[2] = smem.st.a[gid][ku + lid + 4];
                    a_frag[3] = (tile_rows > 8) ? smem.st.a[gid + 8][ku + lid + 4] : 0u;

                    {
                        const float x0 = lo_bf16(a_frag[0]), x1 = hi_bf16(a_frag[0]);
                        const float x2 = lo_bf16(a_frag[2]), x3 = hi_bf16(a_frag[2]);
                        r_sq_lo[mt] =
                            __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, __fmaf_rn(x3, x3, r_sq_lo[mt]))));
                        if (tile_rows > 8) {
                            const float y0 = lo_bf16(a_frag[1]), y1 = hi_bf16(a_frag[1]);
                            const float y2 = lo_bf16(a_frag[3]), y3 = hi_bf16(a_frag[3]);
                            r_sq_hi[mt] =
                                __fmaf_rn(y0, y0, __fmaf_rn(y1, y1, __fmaf_rn(y2, y2, __fmaf_rn(y3, y3, r_sq_hi[mt]))));
                        }
                    }

#pragma unroll
                    for (int nt = 0; nt < 3; ++nt) {
                        const int n_row = nt * 8 + gid;
                        const std::uint32_t b_hi[2] = {smem.st.b_hi[n_row][ku + lid],
                                                       smem.st.b_hi[n_row][ku + lid + 4]};
                        mma_m16n8k16_bf16(acc[mt][nt], a_frag, b_hi);
                        const std::uint32_t b_lo[2] = {smem.st.b_lo[n_row][ku + lid],
                                                       smem.st.b_lo[n_row][ku + lid + 4]};
                        mma_m16n8k16_bf16(acc[mt][nt], a_frag, b_lo);
                    }
                }
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < MaxMTiles; ++mt) {
        if (mt < num_mt) {
            const int r_base = mt * 16;
            const int valid_m = min(16, rows - r_base);

            float sq_lo = r_sq_lo[mt];
            float sq_hi = r_sq_hi[mt];
            sq_lo = __fadd_rn(sq_lo, __shfl_xor_sync(kFullMask, sq_lo, 1));
            sq_lo = __fadd_rn(sq_lo, __shfl_xor_sync(kFullMask, sq_lo, 2));
            sq_hi = __fadd_rn(sq_hi, __shfl_xor_sync(kFullMask, sq_hi, 1));
            sq_hi = __fadd_rn(sq_hi, __shfl_xor_sync(kFullMask, sq_hi, 2));

#pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int n0 = nt * 8 + 2 * lid;
                smem.rd.warp_out[warp][gid][n0] = acc[mt][nt][0];
                smem.rd.warp_out[warp][gid][n0 + 1] = acc[mt][nt][1];
                smem.rd.warp_out[warp][gid + 8][n0] = acc[mt][nt][2];
                smem.rd.warp_out[warp][gid + 8][n0 + 1] = acc[mt][nt][3];
            }
            if (lid == 0) {
                smem.rd.warp_out[warp][gid][kMix] = sq_lo;
                smem.rd.warp_out[warp][gid + 8][kMix] = sq_hi;
            }
            __syncthreads();

            for (int r = warp; r < valid_m; r += kWarps) {
                if (lane < kMix + 1) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) sum = __fadd_rn(sum, smem.rd.warp_out[w][r][lane]);
                    const std::size_t dst_off =
                        (static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(Splits) + split) *
                            kMultiRowRowStride +
                        lane;
                    partials[dst_off] = sum;
                }
            }
            if (mt + 1 < num_mt) __syncthreads();
        }
    }

    __syncthreads();
    if (tid == 0) {
        std::uint32_t old = 0u;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(old)
                     : "l"(arrival_counter)
                     : "memory");
        s_is_last = (old == static_cast<std::uint32_t>(Splits - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;

    if (tid == 0) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" ::"l"(arrival_counter) : "memory");
    }
    fused_last_cta_finalize<Splits, kWarps>(p, partials, rows, static_cast<float>(KDim), smem.fn.final_rows,
                                            smem.fn.wred);
}

// Zero-Weight-SMEM Direct-FMA Single-Kernel Split-K hc_mixes + Sinkhorn (T = 1..16).
// Eliminates all BF16 splitting, weight SMEM writes/reads, and zero-padded MMA rows:
// - 192 threads (6 warps x 4 hc_fn rows/warp), <9 KB SMEM, 100% coalesced 16 B loads.
// - FP16 hc_fn halves HBM traffic (0.98 MB for K=20480, 0.24 MB for K=5120) and fits
// completely in registers before pdl_wait() (16-32 u32 regs/thread, zero spills!).
// - Supports compact Splits (e.g. 40 CTAs = 30% SMs for K=20480, 20 CTAs = 15% for K=5120).
template <int KDim, int Splits, bool FnIsF16>
__global__ void __launch_bounds__(192, 4)
    mhc_mixes_fused_fma_small_t_kernel(const __grid_constant__ MhcMixesParams p,
                                       float* __restrict__ partials,
                                       std::uint32_t* __restrict__ arrival_counter) {
    constexpr int kTileK = KDim / Splits;
    constexpr int kChunks = kTileK / 256;
    constexpr int kWarps = 6;
    constexpr int kMaxT = 16;
    static_assert(KDim % Splits == 0);
    static_assert(kTileK % 256 == 0 && kChunks >= 1 && kChunks <= 5);

    struct StageSmem {
        uint4 s_act[kMaxT][32];         // 8,192 B (16 rows x 256 BF16s)
        float s_out[kMaxT][kMix + 1];   // 1,600 B
    };
    struct FinalSmem {
        float final_rows[kMaxT][kMix + 1];
        float wred[kWarps][32];
    };
    __shared__ union {
        StageSmem st;
        FinalSmem fn;
    } smem;
    __shared__ std::uint32_t s_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..5
    const int lane = tid & 31;   // 0..31
    const int split = static_cast<int>(blockIdx.x);
    const int k_cta = split * kTileK;
    const int m_base = warp * 4;

    // Prefetch 100% of this CTA's hc_fn weights BEFORE pdl_wait()!
    // For kChunks == 1, keep unpacked floats; for kChunks > 1 (FP16), keep packed uint4s.
    uint4 w16_packed[FnIsF16 ? kChunks : 1][FnIsF16 ? 4 : 1];
    float w32_a[(!FnIsF16 && kChunks == 1) ? 4 : 1][4];
    float w32_b[(!FnIsF16 && kChunks == 1) ? 4 : 1][4];

    if constexpr (FnIsF16) {
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            const int k_off = k_cta + ch * 256 + lane * 8;
#pragma unroll
            for (int rm = 0; rm < 4; ++rm) {
                w16_packed[ch][rm] =
                    load_cs_u4(p.hc_fn_f16 + static_cast<std::size_t>(m_base + rm) * KDim + k_off);
            }
        }
    } else if constexpr (kChunks == 1) {
        const int k_off = k_cta + lane * 8;
#pragma unroll
        for (int rm = 0; rm < 4; ++rm) {
            const float* ptr = p.hc_fn + static_cast<std::size_t>(m_base + rm) * KDim + k_off;
            const float4 a = load_cs_f4(ptr);
            const float4 b = load_cs_f4(ptr + 4);
            w32_a[rm][0] = a.x;
            w32_a[rm][1] = a.y;
            w32_a[rm][2] = a.z;
            w32_a[rm][3] = a.w;
            w32_b[rm][0] = b.x;
            w32_b[rm][1] = b.y;
            w32_b[rm][2] = b.z;
            w32_b[rm][3] = b.w;
        }
    }

    pdl_enter<true, true>();

    const int rows = static_cast<int>(p.rows);
    const std::size_t row_stride = (p.act_row_stride != 0) ? p.act_row_stride : static_cast<std::size_t>(KDim);
    const bool odd1 = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;

    float acc_m[kMaxT];
#pragma unroll
    for (int r = 0; r < kMaxT; ++r) acc_m[r] = 0.0f;

    if (warp == 0) {
        for (int r = lane; r < rows; r += 32) smem.st.s_out[r][kMix] = 0.0f;
    }

#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int k_off = k_cta + ch * 256 + lane * 8;

        // Load weights for this chunk into registers (already prefetched for FP16 or kChunks==1).
        float wa[4][4], wb[4][4];
        if constexpr (FnIsF16) {
#pragma unroll
            for (int rm = 0; rm < 4; ++rm) {
                const uint4 raw = w16_packed[ch][rm];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
                wa[rm][0] = f0.x;
                wa[rm][1] = f0.y;
                wa[rm][2] = f1.x;
                wa[rm][3] = f1.y;
                wb[rm][0] = f2.x;
                wb[rm][1] = f2.y;
                wb[rm][2] = f3.x;
                wb[rm][3] = f3.y;
            }
        } else if constexpr (kChunks == 1) {
#pragma unroll
            for (int rm = 0; rm < 4; ++rm) {
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    wa[rm][d] = w32_a[rm][d];
                    wb[rm][d] = w32_b[rm][d];
                }
            }
        } else {
#pragma unroll
            for (int rm = 0; rm < 4; ++rm) {
                const float* ptr = p.hc_fn + static_cast<std::size_t>(m_base + rm) * KDim + k_off;
                const float4 a = load_cs_f4(ptr);
                const float4 b = load_cs_f4(ptr + 4);
                wa[rm][0] = a.x;
                wa[rm][1] = a.y;
                wa[rm][2] = a.z;
                wa[rm][3] = a.w;
                wb[rm][0] = b.x;
                wb[rm][1] = b.y;
                wb[rm][2] = b.z;
                wb[rm][3] = b.w;
            }
        }

        // Load 256-dim activation strip for all rows + accumulate row square sums.
        for (int r = warp; r < rows; r += kWarps) {
            const uint4 v = load_nc_u4(p.act + static_cast<std::size_t>(r) * row_stride + k_off);
            smem.st.s_act[r][lane] = v;
            float x8[8];
            unpack_bf16_8(v, x8);
            const float sq = warp_sum(sq_sum_8(x8));
            if (lane == 0) {
                smem.st.s_out[r][kMix] = (ch == 0) ? sq : __fadd_rn(smem.st.s_out[r][kMix], sq);
            }
        }
        __syncthreads();

        // 4-row unrolled FMA + interleaved butterfly shuffles.
        int r = 0;
        for (; r + 3 < rows; r += 4) {
            float c4[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float x[8];
                unpack_bf16_8(smem.st.s_act[r + u][lane], x);
                float d[4];
#pragma unroll
                for (int rm = 0; rm < 4; ++rm) {
                    float s0 = __fmaf_rn(wa[rm][3], x[3],
                                         __fmaf_rn(wa[rm][2], x[2], __fmaf_rn(wa[rm][1], x[1], __fmul_rn(wa[rm][0], x[0]))));
                    s0 = __fmaf_rn(wb[rm][3], x[7],
                                   __fmaf_rn(wb[rm][2], x[6], __fmaf_rn(wb[rm][1], x[5], __fmaf_rn(wb[rm][0], x[4], s0))));
                    d[rm] = s0;
                }
                const float a = __fadd_rn(odd1 ? d[1] : d[0], __shfl_xor_sync(kFullMask, odd1 ? d[0] : d[1], 1));
                const float b = __fadd_rn(odd1 ? d[3] : d[2], __shfl_xor_sync(kFullMask, odd1 ? d[2] : d[3], 1));
                c4[u] = __fadd_rn(hi2 ? b : a, __shfl_xor_sync(kFullMask, hi2 ? a : b, 2));
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) c4[u] = __fadd_rn(c4[u], __shfl_xor_sync(kFullMask, c4[u], 4));
#pragma unroll
            for (int u = 0; u < 4; ++u) c4[u] = __fadd_rn(c4[u], __shfl_xor_sync(kFullMask, c4[u], 8));
#pragma unroll
            for (int u = 0; u < 4; ++u) c4[u] = __fadd_rn(c4[u], __shfl_xor_sync(kFullMask, c4[u], 16));
#pragma unroll
            for (int u = 0; u < 4; ++u) acc_m[r + u] = __fadd_rn(acc_m[r + u], c4[u]);
        }
        for (; r < rows; ++r) {
            float x[8];
            unpack_bf16_8(smem.st.s_act[r][lane], x);
            float d[4];
#pragma unroll
            for (int rm = 0; rm < 4; ++rm) {
                float s0 = __fmaf_rn(wa[rm][3], x[3],
                                     __fmaf_rn(wa[rm][2], x[2], __fmaf_rn(wa[rm][1], x[1], __fmul_rn(wa[rm][0], x[0]))));
                s0 = __fmaf_rn(wb[rm][3], x[7],
                               __fmaf_rn(wb[rm][2], x[6], __fmaf_rn(wb[rm][1], x[5], __fmaf_rn(wb[rm][0], x[4], s0))));
                d[rm] = s0;
            }
            const float a = __fadd_rn(odd1 ? d[1] : d[0], __shfl_xor_sync(kFullMask, odd1 ? d[0] : d[1], 1));
            const float b = __fadd_rn(odd1 ? d[3] : d[2], __shfl_xor_sync(kFullMask, odd1 ? d[2] : d[3], 1));
            float c = __fadd_rn(hi2 ? b : a, __shfl_xor_sync(kFullMask, hi2 ? a : b, 2));
            c = __fadd_rn(c, __shfl_xor_sync(kFullMask, c, 4));
            c = __fadd_rn(c, __shfl_xor_sync(kFullMask, c, 8));
            c = __fadd_rn(c, __shfl_xor_sync(kFullMask, c, 16));
            acc_m[r] = __fadd_rn(acc_m[r], c);
        }
        if (ch + 1 < kChunks) __syncthreads();
    }

    if (lane < 4) {
        for (int r = 0; r < rows; ++r) {
            smem.st.s_out[r][m_base + lane] = acc_m[r];
        }
    }
    __syncthreads();

    for (int r = warp; r < rows; r += kWarps) {
        if (lane < kMix + 1) {
            const std::size_t dst_off =
                (static_cast<std::size_t>(r) * static_cast<std::size_t>(Splits) + split) * kMultiRowRowStride + lane;
            partials[dst_off] = smem.st.s_out[r][lane];
        }
    }

    __syncthreads();
    if (tid == 0) {
        std::uint32_t old = 0u;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(old)
                     : "l"(arrival_counter)
                     : "memory");
        s_is_last = (old == static_cast<std::uint32_t>(Splits - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;

    if (tid == 0) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" ::"l"(arrival_counter) : "memory");
    }

    // Phase 1: Cooperative warp-parallel deterministic L2 reduction -> smem.fn.final_rows[row][0..24]
    if (rows == 1) {
        constexpr int kRedWarps = (Splits % 5 == 0) ? 5 : ((Splits % 4 == 0) ? 4 : 1);
        constexpr int kChunk = Splits / kRedWarps;
        static_assert((Splits % kRedWarps) == 0);
        if (warp < kRedWarps && lane < kMix + 1) {
            const float* ptr = partials + static_cast<std::size_t>(warp * kChunk) * kMultiRowRowStride + lane;
            smem.fn.wred[warp][lane] = sum_splits_pipe_contig<kChunk>(ptr);
        }
        __syncthreads();
        if (warp == 0 && lane < kMix + 1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kRedWarps; ++w) sum = __fadd_rn(sum, smem.fn.wred[w][lane]);
            smem.fn.final_rows[0][lane] = sum;
        }
        __syncthreads();
    } else if constexpr ((Splits % 2) == 0) {
        if (rows <= (kWarps / 2)) {
            constexpr int kHalf = Splits / 2;
            const int r = warp >> 1;
            const int sub = warp & 1;
            if (r < rows && lane < kMix + 1) {
                const float* row_base =
                    partials + static_cast<std::size_t>(r) * static_cast<std::size_t>(Splits) * kMultiRowRowStride;
                smem.fn.wred[warp][lane] = sum_splits_pipe_contig<kHalf>(
                    row_base + static_cast<std::size_t>(sub * kHalf) * kMultiRowRowStride + lane);
            }
            __syncthreads();
            if (sub == 0 && r < rows && lane < kMix + 1) {
                smem.fn.final_rows[r][lane] = __fadd_rn(smem.fn.wred[warp][lane], smem.fn.wred[warp + 1][lane]);
            }
            __syncthreads();
        } else {
            for (int r = warp; r < rows; r += kWarps) {
                const float* row_base =
                    partials + static_cast<std::size_t>(r) * static_cast<std::size_t>(Splits) * kMultiRowRowStride;
                if (lane < kMix + 1) {
                    smem.fn.final_rows[r][lane] = sum_splits_pipe_contig<Splits>(row_base + lane);
                }
            }
            __syncthreads();
        }
    }

    if (tid < rows) {
        float mixes[kMix];
#pragma unroll
        for (int m = 0; m < kMix; ++m) mixes[m] = smem.fn.final_rows[tid][m];
        mixes_finalize(mixes, smem.fn.final_rows[tid][kMix], static_cast<float>(KDim), p.hc_scale, p.hc_base, p.hp,
                       p.post_mix_out + static_cast<std::size_t>(tid) * kStreams,
                       p.res_mix_out + static_cast<std::size_t>(tid) * (kStreams * kStreams),
                       p.next_pre_mix_out + static_cast<std::size_t>(tid) * kStreams);
    }
}

// Stage 1 MMA Variant: Non-cluster Split-K 2-term BF16 Tensor Core (mma.sync.m16n8k16).
// Reads hc_fn ([24, KPerSplit] FP32 or FP16) ONCE into 13 KB SMEM (b_hi/b_lo) and reuses it across
// MaxMTiles (1 for T<=16 -> 12 acc regs; 4 for T<=64 -> 48 acc regs) in 12-48 MMAs.
template <int KDim, int Splits, int MaxMTiles, FnFmt Fmt = FnFmt::kF32>
__global__ void __launch_bounds__(256, 2)
    mhc_mixes_stage1_mma_kernel(const __grid_constant__ MhcMixesParams p,
                                float* __restrict__ partials) {
    constexpr int kTileK = 128;
    constexpr int kStrideU32 = 68;
    static_assert(KDim % (Splits * kTileK) == 0);
    constexpr int kIters = KDim / (Splits * kTileK);  // 2 for KDim=20480/80, 1 for KDim=5120/40

    struct MmaSmem {
        std::uint32_t a[16][kStrideU32];       // 4,352 B
        std::uint32_t b_hi[kMix][kStrideU32];  // 6,528 B
        std::uint32_t b_lo[kMix][kStrideU32];  // 6,528 B
    };
    struct RedSmem {
        float warp_out[8][16][kMix + 1];       // 12,800 B
    };
    __shared__ union {
        MmaSmem st;
        RedSmem rd;
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int split = static_cast<int>(blockIdx.x);
    const int k_split_base = split * (kIters * kTileK);

    auto load_b = [&](int k_base) {
        if constexpr (Fmt == FnFmt::kBf16Split) {
            const Bf16Bits* hi_base = p.hc_fn_bf16_split;
            const Bf16Bits* lo_base = p.hc_fn_bf16_split + static_cast<std::size_t>(kMix) * KDim;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = step * 256 + tid;
                if (idx < 384) {
                    const int m = idx >> 4;
                    const int col_u4 = idx & 15;
                    const std::size_t off = static_cast<std::size_t>(m) * KDim + k_base + col_u4 * 8;
                    const uint4 v_hi = load_nc_u4(hi_base + off);
                    const uint4 v_lo = load_nc_u4(lo_base + off);
                    const int u32_col = col_u4 * 4;
                    *reinterpret_cast<uint4*>(&smem.st.b_hi[m][u32_col]) = v_hi;
                    *reinterpret_cast<uint4*>(&smem.st.b_lo[m][u32_col]) = v_lo;
                }
            }
        } else if constexpr (Fmt == FnFmt::kF16) {
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int idx = step * 256 + tid;
                if (idx < 384) {
                    const int m = idx >> 4;       // 0..23
                    const int col_u4 = idx & 15;  // 0..15 (16 uint4s = 128 FP16s)
                    const uint4 raw = load_nc_u4(p.hc_fn_f16 + static_cast<std::size_t>(m) * KDim + k_base + col_u4 * 8);
                    std::uint32_t hi0, lo0, hi1, lo1, hi2, lo2, hi3, lo3;
                    split_f16x2_to_bf16x2(raw.x, hi0, lo0);
                    split_f16x2_to_bf16x2(raw.y, hi1, lo1);
                    split_f16x2_to_bf16x2(raw.z, hi2, lo2);
                    split_f16x2_to_bf16x2(raw.w, hi3, lo3);
                    const int u32_col = col_u4 * 4;
                    smem.st.b_hi[m][u32_col] = hi0;
                    smem.st.b_hi[m][u32_col + 1] = hi1;
                    smem.st.b_hi[m][u32_col + 2] = hi2;
                    smem.st.b_hi[m][u32_col + 3] = hi3;
                    smem.st.b_lo[m][u32_col] = lo0;
                    smem.st.b_lo[m][u32_col + 1] = lo1;
                    smem.st.b_lo[m][u32_col + 2] = lo2;
                    smem.st.b_lo[m][u32_col + 3] = lo3;
                }
            }
        } else {
#pragma unroll
            for (int step = 0; step < 3; ++step) {
                const int idx = step * 256 + tid;
                const int m = idx >> 5;       // 0..23
                const int col_f4 = idx & 31;  // 0..31
                const float4 f = load_nc_f4(p.hc_fn + static_cast<std::size_t>(m) * KDim + k_base + col_f4 * 4);
                std::uint32_t hi0, lo0, hi1, lo1;
                split_f32x2_to_bf16x2(f.x, f.y, hi0, lo0);
                split_f32x2_to_bf16x2(f.z, f.w, hi1, lo1);
                const int u32_col = col_f4 * 2;
                smem.st.b_hi[m][u32_col] = hi0;
                smem.st.b_hi[m][u32_col + 1] = hi1;
                smem.st.b_lo[m][u32_col] = lo0;
                smem.st.b_lo[m][u32_col + 1] = lo1;
            }
        }
    };

    // Prefetch first K-tile of read-only hc_fn before pdl_wait()!
    load_b(k_split_base);
    pdl_wait();

    const int rows = static_cast<int>(p.rows);
    const int num_mt = (rows + 15) >> 4;
    const std::size_t row_stride = (p.act_row_stride != 0) ? p.act_row_stride : static_cast<std::size_t>(KDim);

    const int a_r = tid >> 4;   // 0..15
    const int a_c = tid & 15;   // 0..15 (16 uint4s = 128 BF16s)
    const int gid = lane >> 2;  // 0..7
    const int lid = lane & 3;   // 0..3
    const int ku = warp * 8;

    float acc[MaxMTiles][3][4];
    float r_sq_lo[MaxMTiles];
    float r_sq_hi[MaxMTiles];
#pragma unroll
    for (int mt = 0; mt < MaxMTiles; ++mt) {
        r_sq_lo[mt] = 0.0f;
        r_sq_hi[mt] = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;
        }
    }

#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int k_base = k_split_base + it * kTileK;
        if (it > 0) {
            load_b(k_base);
        }
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < MaxMTiles; ++mt) {
            if (mt < num_mt) {
                const int r_global = mt * 16 + a_r;
                std::uint32_t* dst = &smem.st.a[a_r][a_c * 4];
                if (r_global < rows) {
                    const uint4 v =
                        load_nc_u4(p.act + static_cast<std::size_t>(r_global) * row_stride + k_base + a_c * 8);
                    dst[0] = v.x;
                    dst[1] = v.y;
                    dst[2] = v.z;
                    dst[3] = v.w;
                } else {
                    dst[0] = dst[1] = dst[2] = dst[3] = 0u;
                }
                __syncthreads();

                std::uint32_t a_frag[4];
                a_frag[0] = smem.st.a[gid][ku + lid];
                a_frag[1] = smem.st.a[gid + 8][ku + lid];
                a_frag[2] = smem.st.a[gid][ku + lid + 4];
                a_frag[3] = smem.st.a[gid + 8][ku + lid + 4];

                {
                    const float x0 = lo_bf16(a_frag[0]), x1 = hi_bf16(a_frag[0]);
                    const float x2 = lo_bf16(a_frag[2]), x3 = hi_bf16(a_frag[2]);
                    r_sq_lo[mt] = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, __fmaf_rn(x3, x3, r_sq_lo[mt]))));
                    const float y0 = lo_bf16(a_frag[1]), y1 = hi_bf16(a_frag[1]);
                    const float y2 = lo_bf16(a_frag[3]), y3 = hi_bf16(a_frag[3]);
                    r_sq_hi[mt] = __fmaf_rn(y0, y0, __fmaf_rn(y1, y1, __fmaf_rn(y2, y2, __fmaf_rn(y3, y3, r_sq_hi[mt]))));
                }

#pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    const int n_row = nt * 8 + gid;
                    const std::uint32_t b_hi[2] = {smem.st.b_hi[n_row][ku + lid], smem.st.b_hi[n_row][ku + lid + 4]};
                    mma_m16n8k16_bf16(acc[mt][nt], a_frag, b_hi);
                    const std::uint32_t b_lo[2] = {smem.st.b_lo[n_row][ku + lid], smem.st.b_lo[n_row][ku + lid + 4]};
                    mma_m16n8k16_bf16(acc[mt][nt], a_frag, b_lo);
                }
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < MaxMTiles; ++mt) {
        if (mt < num_mt) {
            const int r_base = mt * 16;
            const int valid_m = min(16, rows - r_base);

            float sq_lo = r_sq_lo[mt];
            float sq_hi = r_sq_hi[mt];
            sq_lo = __fadd_rn(sq_lo, __shfl_xor_sync(kFullMask, sq_lo, 1));
            sq_lo = __fadd_rn(sq_lo, __shfl_xor_sync(kFullMask, sq_lo, 2));
            sq_hi = __fadd_rn(sq_hi, __shfl_xor_sync(kFullMask, sq_hi, 1));
            sq_hi = __fadd_rn(sq_hi, __shfl_xor_sync(kFullMask, sq_hi, 2));

#pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int n0 = nt * 8 + 2 * lid;
                smem.rd.warp_out[warp][gid][n0] = acc[mt][nt][0];
                smem.rd.warp_out[warp][gid][n0 + 1] = acc[mt][nt][1];
                smem.rd.warp_out[warp][gid + 8][n0] = acc[mt][nt][2];
                smem.rd.warp_out[warp][gid + 8][n0 + 1] = acc[mt][nt][3];
            }
            if (lid == 0) {
                smem.rd.warp_out[warp][gid][kMix] = sq_lo;
                smem.rd.warp_out[warp][gid + 8][kMix] = sq_hi;
            }
            __syncthreads();

            for (int r = warp; r < valid_m; r += 8) {
                if (lane < kMix + 1) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) sum = __fadd_rn(sum, smem.rd.warp_out[w][r][lane]);
                    const std::size_t dst_off =
                        (static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(Splits) + split) *
                            kMultiRowRowStride +
                        lane;
                    partials[dst_off] = sum;
                }
            }
            if (mt + 1 < num_mt) __syncthreads();
        }
    }
    pdl_trigger();
}

// Stage 1 Variant B: kTileK=160 (Splits=128 for KDim=20480 -> 97% of 132 SMs in 1 wave),
// 192 threads (6 warps x 4 hc_fn rows/warp), 4-row unrolled shuffle interleaving.
template <int KDim>
__global__ void __launch_bounds__(192)
    mhc_mixes_stage1_160_kernel(const __grid_constant__ MhcMixesParams p,
                                float* __restrict__ partials) {
    constexpr int kTileK = 160;
    constexpr int kSplits = KDim / kTileK;  // 128 for KDim=20480
    constexpr int kWarps = 6;
    static_assert(KDim % kTileK == 0 && kSplits <= kMultiRowMaxSplits);

    __shared__ uint2 s_act[kMultiRowTileT][40];
    __shared__ float s_out[kMultiRowTileT][kMix + 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..5
    const int lane = tid & 31;   // 0..31
    const int split = static_cast<int>(blockIdx.x);
    const int k_cta = split * kTileK;
    const int m_base = warp * 4;
    const int sub_m = lane >> 3;  // 0..3
    const int sub_c = lane & 7;   // 0..7

    float4 f_a[4];
#pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
        f_a[rm] = load_nc_f4(p.hc_fn + static_cast<std::size_t>(m_base + rm) * KDim + k_cta + lane * 4);
    }
    const float4 f_b = load_nc_f4(p.hc_fn + static_cast<std::size_t>(m_base + sub_m) * KDim + k_cta + 128 + sub_c * 4);

    pdl_wait();

    const int rows = static_cast<int>(p.rows);
    const std::size_t row_stride = (p.act_row_stride != 0) ? p.act_row_stride : static_cast<std::size_t>(KDim);
    const int b_src_lane = (lane & 3) * 8;
    const bool odd1 = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;

    for (int t_base = 0; t_base < rows; t_base += kMultiRowTileT) {
        const int t_cnt = min(kMultiRowTileT, rows - t_base);
        for (int lt = warp; lt < t_cnt; lt += kWarps) {
            float sq = 0.0f;
            if (lane < 20) {
                const uint4 v = load_nc_u4(p.act + static_cast<std::size_t>(t_base + lt) * row_stride + k_cta + lane * 8);
                s_act[lt][lane * 2] = make_uint2(v.x, v.y);
                s_act[lt][lane * 2 + 1] = make_uint2(v.z, v.w);
                float x8[8];
                unpack_bf16_8(v, x8);
                sq = sq_sum_8(x8);
            }
            sq = warp_sum(sq);
            if (lane == 0) {
                s_out[lt][kMix] = sq;
            }
        }
        __syncthreads();

        int lt = 0;
        for (; lt + 3 < t_cnt; lt += 4) {
            float c4[4], db4[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float xa[4], xb[4];
                unpack_bf16_4(s_act[lt + u][lane], xa);
                unpack_bf16_4(s_act[lt + u][32 + sub_c], xb);
                const float d0 = __fmaf_rn(
                    f_a[0].w, xa[3], __fmaf_rn(f_a[0].z, xa[2], __fmaf_rn(f_a[0].y, xa[1], __fmul_rn(f_a[0].x, xa[0]))));
                const float d1 = __fmaf_rn(
                    f_a[1].w, xa[3], __fmaf_rn(f_a[1].z, xa[2], __fmaf_rn(f_a[1].y, xa[1], __fmul_rn(f_a[1].x, xa[0]))));
                const float d2 = __fmaf_rn(
                    f_a[2].w, xa[3], __fmaf_rn(f_a[2].z, xa[2], __fmaf_rn(f_a[2].y, xa[1], __fmul_rn(f_a[2].x, xa[0]))));
                const float d3 = __fmaf_rn(
                    f_a[3].w, xa[3], __fmaf_rn(f_a[3].z, xa[2], __fmaf_rn(f_a[3].y, xa[1], __fmul_rn(f_a[3].x, xa[0]))));
                db4[u] = __fmaf_rn(f_b.w, xb[3], __fmaf_rn(f_b.z, xb[2], __fmaf_rn(f_b.y, xb[1], __fmul_rn(f_b.x, xb[0]))));
                const float a = __fadd_rn(odd1 ? d1 : d0, __shfl_xor_sync(kFullMask, odd1 ? d0 : d1, 1));
                const float b = __fadd_rn(odd1 ? d3 : d2, __shfl_xor_sync(kFullMask, odd1 ? d2 : d3, 1));
                c4[u] = __fadd_rn(hi2 ? b : a, __shfl_xor_sync(kFullMask, hi2 ? a : b, 2));
            }
            // Interleaved shuffles across all 4 rows -> hides 24-cycle shfl latency!
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                db4[u] = __fadd_rn(db4[u], __shfl_xor_sync(kFullMask, db4[u], 1));
                c4[u] = __fadd_rn(c4[u], __shfl_xor_sync(kFullMask, c4[u], 4));
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                db4[u] = __fadd_rn(db4[u], __shfl_xor_sync(kFullMask, db4[u], 2));
                c4[u] = __fadd_rn(c4[u], __shfl_xor_sync(kFullMask, c4[u], 8));
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                db4[u] = __fadd_rn(db4[u], __shfl_xor_sync(kFullMask, db4[u], 4));
                c4[u] = __fadd_rn(c4[u], __shfl_xor_sync(kFullMask, c4[u], 16));
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float db_rm = __shfl_sync(kFullMask, db4[u], b_src_lane);
                if (lane < 4) s_out[lt + u][m_base + lane] = __fadd_rn(c4[u], db_rm);
            }
        }
        for (; lt < t_cnt; ++lt) {
            float xa[4], xb[4];
            unpack_bf16_4(s_act[lt][lane], xa);
            unpack_bf16_4(s_act[lt][32 + sub_c], xb);
            const float d0 =
                __fmaf_rn(f_a[0].w, xa[3], __fmaf_rn(f_a[0].z, xa[2], __fmaf_rn(f_a[0].y, xa[1], __fmul_rn(f_a[0].x, xa[0]))));
            const float d1 =
                __fmaf_rn(f_a[1].w, xa[3], __fmaf_rn(f_a[1].z, xa[2], __fmaf_rn(f_a[1].y, xa[1], __fmul_rn(f_a[1].x, xa[0]))));
            const float d2 =
                __fmaf_rn(f_a[2].w, xa[3], __fmaf_rn(f_a[2].z, xa[2], __fmaf_rn(f_a[2].y, xa[1], __fmul_rn(f_a[2].x, xa[0]))));
            const float d3 =
                __fmaf_rn(f_a[3].w, xa[3], __fmaf_rn(f_a[3].z, xa[2], __fmaf_rn(f_a[3].y, xa[1], __fmul_rn(f_a[3].x, xa[0]))));
            float db = __fmaf_rn(f_b.w, xb[3], __fmaf_rn(f_b.z, xb[2], __fmaf_rn(f_b.y, xb[1], __fmul_rn(f_b.x, xb[0]))));
            db = __fadd_rn(db, __shfl_xor_sync(kFullMask, db, 1));
            db = __fadd_rn(db, __shfl_xor_sync(kFullMask, db, 2));
            db = __fadd_rn(db, __shfl_xor_sync(kFullMask, db, 4));
            const float db_for_rm = __shfl_sync(kFullMask, db, b_src_lane);
            const float a = __fadd_rn(odd1 ? d1 : d0, __shfl_xor_sync(kFullMask, odd1 ? d0 : d1, 1));
            const float b = __fadd_rn(odd1 ? d3 : d2, __shfl_xor_sync(kFullMask, odd1 ? d2 : d3, 1));
            float c = __fadd_rn(hi2 ? b : a, __shfl_xor_sync(kFullMask, hi2 ? a : b, 2));
            c = __fadd_rn(c, __shfl_xor_sync(kFullMask, c, 4));
            c = __fadd_rn(c, __shfl_xor_sync(kFullMask, c, 8));
            c = __fadd_rn(c, __shfl_xor_sync(kFullMask, c, 16));
            if (lane < 4) {
                s_out[lt][m_base + lane] = __fadd_rn(c, db_for_rm);
            }
        }
        __syncthreads();

        for (int lt_w = warp; lt_w < t_cnt; lt_w += kWarps) {
            if (lane < kMix + 1) {
                const std::size_t dst_off =
                    (static_cast<std::size_t>(t_base + lt_w) * static_cast<std::size_t>(kSplits) + split) * kMultiRowRowStride +
                    lane;
                partials[dst_off] = s_out[lt_w][lane];
            }
        }
        if (t_base + kMultiRowTileT < rows) __syncthreads();
    }
    pdl_trigger();
}

// ============================================================================
// Standalone Small-T hc_mixes + Sinkhorn (40-warp coalesced FP32 FMA)
// ============================================================================
// Keeps 4-10 warps/CTA and low register count (<60 regs) for high SM occupancy
// across T=1..64.

template <int KDim, int Cluster>
__global__ void __launch_bounds__(32 * (kWarpSlices / Cluster))
    mhc_mixes_small_t_kernel(const __grid_constant__ MhcMixesParams p) {
    constexpr int Warps = kWarpSlices / Cluster;
    static_assert(kWarpSlices % Cluster == 0);
    static_assert(KDim == kHidden || KDim == kFlat);

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    __shared__ float s_mix_warps[Warps][kMix + 1];
    __shared__ float s_mix_cluster[Cluster][kMix + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cr = static_cast<int>(cluster.block_rank());
    const int slice = cr * Warps + warp;
    const int dim = slice * kWarpDims + lane * kLaneDims;
    const std::uint32_t row = blockIdx.x / static_cast<std::uint32_t>(Cluster);

    if constexpr (Cluster > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    pdl_wait();
    pdl_trigger();
    if constexpr (Cluster > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (row >= p.rows) return;

    float acc[kMix + 1];
#pragma unroll
    for (int m = 0; m < kMix + 1; ++m) acc[m] = 0.0f;

    const std::size_t row_stride = (p.act_row_stride != 0) ? p.act_row_stride : static_cast<std::size_t>(KDim);
    if constexpr (KDim == kHidden) {
        float x[4];
        unpack_bf16_4(load_nc_u2(p.act + static_cast<std::size_t>(row) * row_stride + dim), x);
        acc[kMix] = sq_sum_4(x);
#pragma unroll
        for (int m = 0; m < kMix; ++m) {
            const float4 f = load_nc_f4(p.hc_fn + static_cast<std::size_t>(m) * kHidden + dim);
            acc[m] = __fmaf_rn(f.w, x[3], __fmaf_rn(f.z, x[2], __fmaf_rn(f.y, x[1], __fmul_rn(f.x, x[0]))));
        }
    } else {
        const Bf16Bits* res_row = p.act + static_cast<std::size_t>(row) * row_stride;
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            float x[4];
            unpack_bf16_4(load_nc_u2(res_row + static_cast<std::size_t>(j) * kHidden + dim), x);
            acc[kMix] = __fadd_rn(acc[kMix], sq_sum_4(x));
            const float* fn_stream = p.hc_fn + static_cast<std::size_t>(j) * kHidden + dim;
            for (int m = 0; m < kMix; ++m) {
                const float4 f = load_nc_f4(fn_stream + static_cast<std::size_t>(m) * kFlat);
                acc[m] = __fmaf_rn(
                    f.w, x[3],
                    __fmaf_rn(f.z, x[2], __fmaf_rn(f.y, x[1], __fmaf_rn(f.x, x[0], acc[m]))));
            }
        }
    }

    const float w_mix = warp_transpose_sum(acc);
    if (lane < kMix + 1) s_mix_warps[warp][lane] = w_mix;
    __syncthreads();
    if (threadIdx.x < kMix + 1) {
        float cta_m = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) cta_m = __fadd_rn(cta_m, s_mix_warps[w][threadIdx.x]);
        if constexpr (Cluster > 1) {
            *cluster.map_shared_rank(&s_mix_cluster[cr][threadIdx.x], 0) = cta_m;
        } else {
            s_mix_cluster[0][threadIdx.x] = cta_m;
        }
    }
    if constexpr (Cluster > 1) cluster.sync();

    if (cr == 0 && threadIdx.x == 0) {
        float mixes[kMix];
#pragma unroll
        for (int m = 0; m < kMix; ++m) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < Cluster; ++c) sum = __fadd_rn(sum, s_mix_cluster[c][m]);
            mixes[m] = sum;
        }
        float r_sq = 0.0f;
#pragma unroll
        for (int c = 0; c < Cluster; ++c) r_sq = __fadd_rn(r_sq, s_mix_cluster[c][kMix]);
        mixes_finalize(mixes, r_sq, static_cast<float>(KDim), p.hc_scale, p.hc_base, p.hp,
                       p.post_mix_out + static_cast<std::size_t>(row) * kStreams,
                       p.res_mix_out + static_cast<std::size_t>(row) * (kStreams * kStreams),
                       p.next_pre_mix_out + static_cast<std::size_t>(row) * kStreams);
    }
}

// ============================================================================
// 1. mhc_expand_pre (Layer 0: x [T, 5120] -> residual, post, res, normed, pre)
// ============================================================================

__device__ __forceinline__ const Bf16Bits* resolve_expand_x_base(const MhcExpandParams& p) {
    if (p.ag_base != nullptr) {
        const std::uint32_t parity = load_cg_u32(p.ag_epoch) & 1u;
        return reinterpret_cast<const Bf16Bits*>(p.ag_base + static_cast<std::size_t>(parity) * p.ag_parity_stride);
    }
    return p.x;
}

template <int Cluster, bool ComputeMixes>
__global__ void __launch_bounds__(32 * ((ComputeMixes ? kWarpSlices : kChunkSlices) / Cluster))
    mhc_expand_pre_cluster_kernel(const __grid_constant__ MhcExpandParams p, bool weight_is_f32) {
    constexpr int Slices = ComputeMixes ? kWarpSlices : kChunkSlices;
    constexpr int Warps = Slices / Cluster;
    static_assert(Slices % Cluster == 0);

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    __shared__ float s_xsq[Slices];
    __shared__ float s_mix_warps[ComputeMixes ? Warps : 1][ComputeMixes ? kMix : 1];
    __shared__ float s_mix_cluster[ComputeMixes ? Cluster : 1][ComputeMixes ? kMix : 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cr = static_cast<int>(cluster.block_rank());
    const int slice = cr * Warps + warp;
    const std::uint32_t row = blockIdx.x / Cluster;

    if constexpr (Cluster > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if constexpr (!ComputeMixes) {
        const int dim = slice * kChunkWarpDims + lane * kChunkDims;
        float w[8];
        if (weight_is_f32) {
            load_weight_8<float>(p.norm_weight, dim, w);
        } else {
            load_weight_8<Bf16Bits>(p.norm_weight, dim, w);
        }
        pdl_wait();
        pdl_trigger();
        if constexpr (Cluster > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if (row >= p.rows) return;

        const Bf16Bits* x_base = resolve_expand_x_base(p);
        const uint4 x_raw = load_nc_u4(x_base + static_cast<std::size_t>(row) * kHidden + dim);
        float x[8];
        unpack_bf16_8(x_raw, x);
        Bf16Bits* res_row = p.residual_out + static_cast<std::size_t>(row) * kFlat;
#pragma unroll
        for (int j = 0; j < kStreams; ++j) store_u4(res_row + static_cast<std::size_t>(j) * kHidden + dim, x_raw);

        const float warp_sq = warp_sum(sq_sum_8(x));
        if constexpr (Cluster > 1) {
            if (lane < Cluster) *cluster.map_shared_rank(&s_xsq[slice], lane) = warp_sq;
            cluster.sync();
        } else {
            if (lane == 0) s_xsq[slice] = warp_sq;
            __syncthreads();
        }
        const float total_sq = warp_sum(lane < kChunkSlices ? s_xsq[lane] : 0.0f);
        const float rstd = rsqrtf(__fdiv_rn(total_sq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[8];
        rms_norm_8(x, w, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u4(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
            if (blockIdx.x == 0) zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
        }
    } else {
        const int dim = slice * kWarpDims + lane * kLaneDims;
        float w[4];
        if (weight_is_f32) {
            load_weight_4<float>(p.norm_weight, dim, w);
        } else {
            load_weight_4<Bf16Bits>(p.norm_weight, dim, w);
        }
        pdl_wait();
        pdl_trigger();
        if constexpr (Cluster > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if (row >= p.rows) return;

        const Bf16Bits* x_base = resolve_expand_x_base(p);
        const uint2 x_raw = load_nc_u2(x_base + static_cast<std::size_t>(row) * kHidden + dim);
        float x[4];
        unpack_bf16_4(x_raw, x);
        Bf16Bits* res_row = p.residual_out + static_cast<std::size_t>(row) * kFlat;
#pragma unroll
        for (int j = 0; j < kStreams; ++j) store_u2(res_row + static_cast<std::size_t>(j) * kHidden + dim, x_raw);

        const float warp_sq = warp_sum(sq_sum_4(x));
        if constexpr (Cluster > 1) {
            if (lane < Cluster) *cluster.map_shared_rank(&s_xsq[slice], lane) = warp_sq;
            cluster.sync();
        } else {
            if (lane == 0) s_xsq[slice] = warp_sq;
            __syncthreads();
        }
        const float sq_pair = __fadd_rn(s_xsq[lane], lane + 32 < Slices ? s_xsq[lane + 32] : 0.0f);
        const float total_sq = warp_sum(sq_pair);
        const float rstd = rsqrtf(__fdiv_rn(total_sq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[4];
        rms_norm_4(x, w, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u2(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_4(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_4(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
            if (blockIdx.x == 0) zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
        }

        float acc[kMix];
#pragma unroll
        for (int m = 0; m < kMix; ++m) {
            float4 f;
            if (p.broadcast_fn) {
                f = load_nc_f4(p.hc_fn + static_cast<std::size_t>(m) * kHidden + dim);
            } else {
                const float* row_fn = p.hc_fn + static_cast<std::size_t>(m) * kFlat + dim;
                const float4 f0 = load_nc_f4(row_fn);
                const float4 f1 = load_nc_f4(row_fn + kHidden);
                const float4 f2 = load_nc_f4(row_fn + 2 * kHidden);
                const float4 f3 = load_nc_f4(row_fn + 3 * kHidden);
                f.x = __fadd_rn(__fadd_rn(f0.x, f1.x), __fadd_rn(f2.x, f3.x));
                f.y = __fadd_rn(__fadd_rn(f0.y, f1.y), __fadd_rn(f2.y, f3.y));
                f.z = __fadd_rn(__fadd_rn(f0.z, f1.z), __fadd_rn(f2.z, f3.z));
                f.w = __fadd_rn(__fadd_rn(f0.w, f1.w), __fadd_rn(f2.w, f3.w));
            }
            acc[m] = __fmaf_rn(f.w, x[3], __fmaf_rn(f.z, x[2], __fmaf_rn(f.y, x[1], __fmul_rn(f.x, x[0]))));
        }

        const float w_mix = warp_transpose_sum(acc);
        if (lane < kMix) s_mix_warps[warp][lane] = w_mix;
        __syncthreads();
        if (threadIdx.x < kMix) {
            float cta_m = 0.0f;
#pragma unroll
            for (int w_idx = 0; w_idx < Warps; ++w_idx) cta_m = __fadd_rn(cta_m, s_mix_warps[w_idx][threadIdx.x]);
            if constexpr (Cluster > 1) {
                *cluster.map_shared_rank(&s_mix_cluster[cr][threadIdx.x], 0) = cta_m;
            } else {
                s_mix_cluster[0][threadIdx.x] = cta_m;
            }
        }
        if constexpr (Cluster > 1) cluster.sync();

        if (cr == 0 && threadIdx.x == 0) {
            float mixes[kMix];
#pragma unroll
            for (int m = 0; m < kMix; ++m) {
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) sum = __fadd_rn(sum, s_mix_cluster[c][m]);
                mixes[m] = sum;
            }
            mixes_finalize(mixes, total_sq, static_cast<float>(kHidden), p.hc_scale, p.hc_base, p.hp,
                           p.post_mix_out + static_cast<std::size_t>(row) * kStreams,
                           p.res_mix_out + static_cast<std::size_t>(row) * (kStreams * kStreams),
                           p.next_pre_mix_out + static_cast<std::size_t>(row) * kStreams);
        }
    }
}

// Large-T expand + RMSNorm: 1 CTA per row, 640 threads (20 warps) x 1 tile x 8 dims (uint4) = 5120 dims.
__global__ void __launch_bounds__(640)
    mhc_expand_norm_row_kernel(const __grid_constant__ MhcExpandParams p, bool weight_is_f32) {
    pdl_wait();
    const std::uint32_t row = blockIdx.x;
    if (row >= p.rows) {
        pdl_trigger();
        return;
    }
    __shared__ float s_warps[20];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int dim = static_cast<int>(threadIdx.x) * 8;

    const Bf16Bits* x_row = resolve_expand_x_base(p) + static_cast<std::size_t>(row) * kHidden;
    Bf16Bits* res_row = p.residual_out + static_cast<std::size_t>(row) * kFlat;

    const uint4 raw = load_noalloc_u4_pipe(x_row + dim);
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        store_noalloc_u4(res_row + static_cast<std::size_t>(j) * kHidden + dim, raw);
    }

    float xv[8];
    unpack_bf16_8(raw, xv);
    float sq = warp_sum(sq_sum_8(xv));
    if (lane == 0) s_warps[warp] = sq;
    __syncthreads();
    const float total_sq = warp_sum(lane < 20 ? s_warps[lane] : 0.0f);
    const float rstd = rsqrtf(__fdiv_rn(total_sq, static_cast<float>(kHidden)) + p.hp.norm_eps);

    float nw[8], normed[8];
    if (weight_is_f32) {
        load_weight_8_pipe<float>(p.norm_weight, dim, nw);
    } else {
        load_weight_8_pipe<Bf16Bits>(p.norm_weight, dim, nw);
    }
    rms_norm_8(xv, nw, rstd, normed);
    if (!p.skip_bf16_normed) {
        store_noalloc_u4(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(normed));
    }
    if (p.fp8_out != nullptr) {
        quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
        if (blockIdx.x == 0) zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
    pdl_trigger();
}

// ============================================================================
// 2. mhc_fused_post_pre (Local + Exchange post-AR K2)
// ============================================================================

__device__ __forceinline__ const void* resolve_x_base(const MhcPostPreParams& p) {
    if (p.ag_base != nullptr) {
        const std::uint32_t parity = load_cg_u32(p.ag_epoch) & 1u;
        return p.ag_base + static_cast<std::size_t>(parity) * p.ag_parity_stride;
    }
    return p.x;
}

// Critical-path (ComputeMixes=false) uses 20-slice uint4 vectorization.
// Inline mixes (ComputeMixes=true) uses 40-slice 4-dim layout so each CTA keeps
// 4-10 warps and low register pressure while streaming hc_fn.
template <int Cluster, bool XIsF32, bool ComputeMixes>
__global__ void __launch_bounds__(32 * ((ComputeMixes ? kWarpSlices : kChunkSlices) / Cluster))
    mhc_fused_post_pre_cluster_kernel(const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    constexpr int Slices = ComputeMixes ? kWarpSlices : kChunkSlices;
    constexpr int Warps = Slices / Cluster;
    static_assert(Slices % Cluster == 0);

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    __shared__ float s_xsq[Slices];
    __shared__ float s_amax[Slices];
    __shared__ float s_eng_warps[Warps][12];
    __shared__ float s_eng_cluster[Cluster][12];
    __shared__ float s_mix_warps[ComputeMixes ? Warps : 1][ComputeMixes ? (kMix + 1) : 1];
    __shared__ float s_mix_cluster[ComputeMixes ? Cluster : 1][ComputeMixes ? (kMix + 1) : 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cr = static_cast<int>(cluster.block_rank());
    const int slice = cr * Warps + warp;
    const std::uint32_t row = blockIdx.x / Cluster;

    if constexpr (Cluster > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if constexpr (!ComputeMixes) {
        const int dim = slice * kChunkWarpDims + lane * kChunkDims;
        float nw[8];
        if (weight_is_f32) {
            load_weight_8<float>(p.norm_weight, dim, nw);
        } else {
            load_weight_8<Bf16Bits>(p.norm_weight, dim, nw);
        }
        pdl_wait();
        pdl_trigger();
        if constexpr (Cluster > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if (row >= p.rows) return;

        const void* x_base = resolve_x_base(p);
        float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
        load_row_mix_coeffs(p, row, post_c, comb_c, pre_c);

        float y[8];
        if constexpr (XIsF32) {
            load_x_8<float>(x_base, row, dim, y);
        } else {
            load_x_8<Bf16Bits>(x_base, row, dim, y);
        }
        maybe_store_reduced_y_f8(p, static_cast<std::size_t>(row), dim, y);
        float r_in[kStreams][8], next[kStreams][8];
        load_residual_8(p.residual_in + static_cast<std::size_t>(row) * kFlat, dim, r_in);
        hc_post_8(y, r_in, post_c, comb_c, next);

        if (p.aux_out != nullptr) {
            store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(next));
        }

        if (p.engram_kv != nullptr) {
            const Bf16Bits* kv_row = p.engram_kv + static_cast<std::size_t>(row) * kEngramKv;
            float val[8];
            unpack_bf16_8(load_nc_u4(kv_row + static_cast<std::size_t>(kStreams) * kHidden + dim), val);
            float stats[12];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float key[8], qk[8];
                unpack_bf16_8(load_nc_u4(kv_row + static_cast<std::size_t>(j) * kHidden + dim), key);
                load_engram_qk_8(p, j, dim, qk);
                float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    hh = __fmaf_rn(next[j][d], next[j][d], hh);
                    kk = __fmaf_rn(key[d], key[d], kk);
                    dot = __fmaf_rn(__fmul_rn(next[j][d], qk[d]), key[d], dot);
                }
                stats[3 * j] = hh;
                stats[3 * j + 1] = kk;
                stats[3 * j + 2] = dot;
            }
            const float w_stat = warp_transpose_sum(stats);
            if (lane < 12) s_eng_warps[warp][lane] = w_stat;
            __syncthreads();
            if (threadIdx.x < 12) {
                float cta_s = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) cta_s = __fadd_rn(cta_s, s_eng_warps[w][threadIdx.x]);
                s_eng_cluster[cr][threadIdx.x] = cta_s;
            }
            __syncthreads();
            if constexpr (Cluster > 1) {
                for (int idx = threadIdx.x; idx < 12 * (Cluster - 1); idx += 32 * Warps) {
                    const int peer_idx = idx / 12;
                    const int peer = peer_idx + (peer_idx >= cr ? 1 : 0);
                    const int k = idx % 12;
                    *cluster.map_shared_rank(&s_eng_cluster[cr][k], peer) = s_eng_cluster[cr][k];
                }
                cluster.sync();
            }
            const bool masked_zero = (p.engram_mask != nullptr && p.engram_mask[row] == 0);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) {
                    hh = __fadd_rn(hh, s_eng_cluster[c][3 * j]);
                    kk = __fadd_rn(kk, s_eng_cluster[c][3 * j + 1]);
                    dot = __fadd_rn(dot, s_eng_cluster[c][3 * j + 2]);
                }
                const float g = engram_gate_scalar(hh, kk, dot, p.hp, masked_zero);
#pragma unroll
                for (int d = 0; d < 8; ++d) next[j][d] = round_bf16(__fmaf_rn(g, val[d], next[j][d]));
            }
        }

        if (!p.norm_only) {
            store_residual_8(p.residual_out + static_cast<std::size_t>(row) * kFlat, dim, next);
        }

        float x_col[8];
        hc_pre_8(next, pre_c, x_col);
        const float warp_xsq = warp_sum(sq_sum_8(x_col));
        if constexpr (Cluster > 1) {
            if (lane < Cluster) *cluster.map_shared_rank(&s_xsq[slice], lane) = warp_xsq;
            cluster.sync();
        } else {
            if (lane == 0) s_xsq[slice] = warp_xsq;
            __syncthreads();
        }
        const float total_xsq = warp_sum(lane < kChunkSlices ? s_xsq[lane] : 0.0f);
        const float rstd = rsqrtf(__fdiv_rn(total_xsq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[8];
        rms_norm_8(x_col, nw, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u4(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
            if (blockIdx.x == 0) zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
        }
        if (p.fp8_tok_out != nullptr) {
            const float warp_amax = warp_max(amax_8(normed));
            if constexpr (Cluster > 1) {
                if (lane < Cluster) *cluster.map_shared_rank(&s_amax[slice], lane) = warp_amax;
                cluster.sync();
            } else {
                if (lane == 0) s_amax[slice] = warp_amax;
                __syncthreads();
            }
            const float row_amax = warp_max(lane < kChunkSlices ? s_amax[lane] : 0.0f);
            if (cr == 0 && threadIdx.x == 0) {
                p.fp8_tok_scale_out[row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
            }
            quant_store_fp8_tok_8(normed, row_amax, p.fp8_tok_out, row, dim);
        }
    } else {
        const int dim = slice * kWarpDims + lane * kLaneDims;
        float nw[4];
        if (weight_is_f32) {
            load_weight_4<float>(p.norm_weight, dim, nw);
        } else {
            load_weight_4<Bf16Bits>(p.norm_weight, dim, nw);
        }
        pdl_wait();
        pdl_trigger();
        if constexpr (Cluster > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if (row >= p.rows) return;

        const void* x_base = resolve_x_base(p);
        float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
        load_row_mix_coeffs(p, row, post_c, comb_c, pre_c);

        float y[4];
        if constexpr (XIsF32) {
            load_x_4<float>(x_base, row, dim, y);
        } else {
            load_x_4<Bf16Bits>(x_base, row, dim, y);
        }
        maybe_store_reduced_y_f4(p, static_cast<std::size_t>(row), dim, y);
        float r_in[kStreams][4], next[kStreams][4];
        load_residual_4(p.residual_in + static_cast<std::size_t>(row) * kFlat, dim, r_in);
        hc_post_4(y, r_in, post_c, comb_c, next);

        if (p.aux_out != nullptr) {
            store_u2(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_4(next));
        }

        if (p.engram_kv != nullptr) {
            const Bf16Bits* kv_row = p.engram_kv + static_cast<std::size_t>(row) * kEngramKv;
            float val[4];
            unpack_bf16_4(load_nc_u2(kv_row + static_cast<std::size_t>(kStreams) * kHidden + dim), val);
            float stats[12];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float key[4], qk[4];
                unpack_bf16_4(load_nc_u2(kv_row + static_cast<std::size_t>(j) * kHidden + dim), key);
                load_engram_qk_4(p, j, dim, qk);
                float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    hh = __fmaf_rn(next[j][d], next[j][d], hh);
                    kk = __fmaf_rn(key[d], key[d], kk);
                    dot = __fmaf_rn(__fmul_rn(next[j][d], qk[d]), key[d], dot);
                }
                stats[3 * j] = hh;
                stats[3 * j + 1] = kk;
                stats[3 * j + 2] = dot;
            }
            const float w_stat = warp_transpose_sum(stats);
            if (lane < 12) s_eng_warps[warp][lane] = w_stat;
            __syncthreads();
            if (threadIdx.x < 12) {
                float cta_s = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) cta_s = __fadd_rn(cta_s, s_eng_warps[w][threadIdx.x]);
                s_eng_cluster[cr][threadIdx.x] = cta_s;
            }
            __syncthreads();
            if constexpr (Cluster > 1) {
                for (int idx = threadIdx.x; idx < 12 * (Cluster - 1); idx += 32 * Warps) {
                    const int peer_idx = idx / 12;
                    const int peer = peer_idx + (peer_idx >= cr ? 1 : 0);
                    const int k = idx % 12;
                    *cluster.map_shared_rank(&s_eng_cluster[cr][k], peer) = s_eng_cluster[cr][k];
                }
                cluster.sync();
            }
            const bool masked_zero = (p.engram_mask != nullptr && p.engram_mask[row] == 0);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) {
                    hh = __fadd_rn(hh, s_eng_cluster[c][3 * j]);
                    kk = __fadd_rn(kk, s_eng_cluster[c][3 * j + 1]);
                    dot = __fadd_rn(dot, s_eng_cluster[c][3 * j + 2]);
                }
                const float g = engram_gate_scalar(hh, kk, dot, p.hp, masked_zero);
#pragma unroll
                for (int d = 0; d < 4; ++d) next[j][d] = round_bf16(__fmaf_rn(g, val[d], next[j][d]));
            }
        }

        if (!p.norm_only) {
            store_residual_4(p.residual_out + static_cast<std::size_t>(row) * kFlat, dim, next);
        }

        float x_col[4];
        hc_pre_4(next, pre_c, x_col);
        const float warp_xsq = warp_sum(sq_sum_4(x_col));
        if constexpr (Cluster > 1) {
            if (lane < Cluster) *cluster.map_shared_rank(&s_xsq[slice], lane) = warp_xsq;
            cluster.sync();
        } else {
            if (lane == 0) s_xsq[slice] = warp_xsq;
            __syncthreads();
        }
        const float sq_pair = __fadd_rn(s_xsq[lane], lane + 32 < Slices ? s_xsq[lane + 32] : 0.0f);
        const float total_xsq = warp_sum(sq_pair);
        const float rstd = rsqrtf(__fdiv_rn(total_xsq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[4];
        rms_norm_4(x_col, nw, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u2(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_4(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_4(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
            if (blockIdx.x == 0) zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
        }
        if (p.fp8_tok_out != nullptr) {
            const float warp_amax = warp_max(amax_4(normed));
            if constexpr (Cluster > 1) {
                if (lane < Cluster) *cluster.map_shared_rank(&s_amax[slice], lane) = warp_amax;
                cluster.sync();
            } else {
                if (lane == 0) s_amax[slice] = warp_amax;
                __syncthreads();
            }
            const float amax_pair = fmaxf(s_amax[lane], lane + 32 < Slices ? s_amax[lane + 32] : 0.0f);
            const float row_amax = warp_max(amax_pair);
            if (cr == 0 && threadIdx.x == 0) {
                p.fp8_tok_scale_out[row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
            }
            quant_store_fp8_tok_4(normed, row_amax, p.fp8_tok_out, row, dim);
        }

        float acc[kMix + 1];
#pragma unroll
        for (int m = 0; m < kMix + 1; ++m) acc[m] = 0.0f;
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            acc[kMix] = __fadd_rn(acc[kMix], sq_sum_4(next[j]));
            const float* fn_stream = p.hc_fn + static_cast<std::size_t>(j) * kHidden + dim;
            for (int m = 0; m < kMix; ++m) {
                const float4 f = load_nc_f4(fn_stream + static_cast<std::size_t>(m) * kFlat);
                acc[m] = __fmaf_rn(
                    f.w, next[j][3],
                    __fmaf_rn(f.z, next[j][2], __fmaf_rn(f.y, next[j][1], __fmaf_rn(f.x, next[j][0], acc[m]))));
            }
        }

        const float w_mix = warp_transpose_sum(acc);
        if (lane < kMix + 1) s_mix_warps[warp][lane] = w_mix;
        __syncthreads();
        if (threadIdx.x < kMix + 1) {
            float cta_m = 0.0f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) cta_m = __fadd_rn(cta_m, s_mix_warps[w][threadIdx.x]);
            if constexpr (Cluster > 1) {
                *cluster.map_shared_rank(&s_mix_cluster[cr][threadIdx.x], 0) = cta_m;
            } else {
                s_mix_cluster[0][threadIdx.x] = cta_m;
            }
        }
        if constexpr (Cluster > 1) cluster.sync();

        if (cr == 0 && threadIdx.x == 0) {
            float mixes[kMix];
#pragma unroll
            for (int m = 0; m < kMix; ++m) {
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) sum = __fadd_rn(sum, s_mix_cluster[c][m]);
                mixes[m] = sum;
            }
            float r_sq = 0.0f;
#pragma unroll
            for (int c = 0; c < Cluster; ++c) r_sq = __fadd_rn(r_sq, s_mix_cluster[c][kMix]);
            mixes_finalize(mixes, r_sq, static_cast<float>(kFlat), p.hc_scale, p.hc_base, p.hp,
                           p.post_mix_out + static_cast<std::size_t>(row) * kStreams,
                           p.res_mix_out + static_cast<std::size_t>(row) * (kStreams * kStreams),
                           p.next_pre_mix_out + static_cast<std::size_t>(row) * kStreams);
        }
    }
}

// Large-T (T > 64) critical path: 1 CTA per row, 320 threads (10 warps),
// 2 tiles of 2560 dims (8 dims/thread = uint4 16B). Pipelined non-volatile loads
// strictly after pdl_wait(), <=64 regs (0 stack spills -> 3 CTAs/SM = 30 warps/SM),
// and end-of-kernel pdl_trigger to avoid SM contention.
template <bool XIsF32, bool HasEngram>
__global__ void __launch_bounds__(320, 3)
    mhc_post_pre_norm_row_kernel(const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    pdl_wait();
    const std::uint32_t row = blockIdx.x;
    if (row >= p.rows) {
        pdl_trigger();
        return;
    }
    __shared__ float s_warps[10];
    __shared__ float s_amax[10];
    __shared__ float s_eng[HasEngram ? 10 : 1][HasEngram ? 12 : 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const void* x_base = resolve_x_base(p);

    float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
    load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);

    const Bf16Bits* r_in_row = p.residual_in + static_cast<std::size_t>(row) * kFlat;
    Bf16Bits* r_out_row = p.residual_out + static_cast<std::size_t>(row) * kFlat;

    float eng_gate[kStreams];
    if constexpr (HasEngram) {
        const Bf16Bits* kv_row = p.engram_kv + static_cast<std::size_t>(row) * kEngramKv;
        float stats[12];
#pragma unroll
        for (int k = 0; k < 12; ++k) stats[k] = 0.0f;

#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
            float y[8];
            if constexpr (XIsF32) {
                load_x_8_noalloc_pipe<float>(x_base, row, dim, y);
            } else {
                load_x_8_noalloc_pipe<Bf16Bits>(x_base, row, dim, y);
            }
            float r_in[kStreams][8], prev_post[kStreams][8];
            load_residual_8_noalloc_pipe(r_in_row, dim, r_in);
            hc_post_8(y, r_in, post_c, comb_c, prev_post);
            store_residual_8(r_out_row, dim, prev_post);
            if (p.aux_out != nullptr) {
                store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(prev_post));
            }
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float key[8], qk[8];
                unpack_bf16_8(load_nc_u4_pipe(kv_row + static_cast<std::size_t>(j) * kHidden + dim), key);
                load_engram_qk_8(p, j, dim, qk);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    stats[3 * j] = __fmaf_rn(prev_post[j][d], prev_post[j][d], stats[3 * j]);
                    stats[3 * j + 1] = __fmaf_rn(key[d], key[d], stats[3 * j + 1]);
                    stats[3 * j + 2] = __fmaf_rn(__fmul_rn(prev_post[j][d], qk[d]), key[d], stats[3 * j + 2]);
                }
            }
        }
        const float w_stat = warp_transpose_sum(stats);
        if (lane < 12) s_eng[warp][lane] = w_stat;
        __syncthreads();
        const bool masked_zero = (p.engram_mask != nullptr && p.engram_mask[row] == 0);
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
            for (int w = 0; w < 10; ++w) {
                hh = __fadd_rn(hh, s_eng[w][3 * j]);
                kk = __fadd_rn(kk, s_eng[w][3 * j + 1]);
                dot = __fadd_rn(dot, s_eng[w][3 * j + 2]);
            }
            eng_gate[j] = engram_gate_scalar(hh, kk, dot, p.hp, masked_zero);
        }
    }

    uint4 x_col_reg[2];
    float sq = 0.0f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
        float next[kStreams][8];
        if constexpr (HasEngram) {
            float staged[kStreams][8], val[8];
            load_residual_8_noalloc_pipe(r_out_row, dim, staged);
            unpack_bf16_8(load_nc_u4_pipe(p.engram_kv + static_cast<std::size_t>(row) * kEngramKv +
                                          static_cast<std::size_t>(kStreams) * kHidden + dim),
                          val);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    next[j][d] = round_bf16(__fmaf_rn(eng_gate[j], val[d], staged[j][d]));
                }
            }
            store_residual_8(r_out_row, dim, next);
        } else {
            float y[8];
            if constexpr (XIsF32) {
                load_x_8_noalloc_pipe<float>(x_base, row, dim, y);
            } else {
                load_x_8_noalloc_pipe<Bf16Bits>(x_base, row, dim, y);
            }
            maybe_store_reduced_y_f8(p, static_cast<std::size_t>(row), dim, y);
            float r_in[kStreams][8];
            load_residual_8_noalloc_pipe(r_in_row, dim, r_in);
            hc_post_8(y, r_in, post_c, comb_c, next);
            if (p.aux_out != nullptr) {
                store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(next));
            }
            if (!p.norm_only) {
                store_residual_8_cs(r_out_row, dim, next);
            }
        }
        float x_col[8];
        hc_pre_8(next, pre_c, x_col);
        sq = __fadd_rn(sq, sq_sum_8(x_col));
        x_col_reg[t] = pack_bf16_8(x_col);
    }

    sq = warp_sum(sq);
    if (lane == 0) s_warps[warp] = sq;
    __syncthreads();
    const float total_sq = warp_sum(lane < 10 ? s_warps[lane] : 0.0f);
    const float rstd = rsqrtf(__fdiv_rn(total_sq, static_cast<float>(kHidden)) + p.hp.norm_eps);

    Bf16Bits* out_row = p.normed_out + static_cast<std::size_t>(row) * kHidden;
    float tok_amax = 0.0f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
        float x_col[8], nw[8], normed[8];
        unpack_bf16_8(x_col_reg[t], x_col);
        if (weight_is_f32) {
            load_weight_8_pipe<float>(p.norm_weight, dim, nw);
        } else {
            load_weight_8_pipe<Bf16Bits>(p.norm_weight, dim, nw);
        }
        rms_norm_8(x_col, nw, rstd, normed);
        const uint4 n_raw = pack_bf16_8(normed);
        if (!p.skip_bf16_normed) {
            store_u4(out_row + dim, n_raw);
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
        }
        if (p.fp8_tok_out != nullptr) {
            x_col_reg[t] = n_raw;
            tok_amax = fmaxf(tok_amax, amax_8(normed));
        }
    }
    if (p.fp8_tok_out != nullptr) {
        tok_amax = warp_max(tok_amax);
        if (lane == 0) s_amax[warp] = tok_amax;
        __syncthreads();
        const float row_amax = warp_max(lane < 10 ? s_amax[lane] : 0.0f);
        if (threadIdx.x == 0) {
            p.fp8_tok_scale_out[row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
            float normed[8];
            unpack_bf16_8(x_col_reg[t], normed);
            quant_store_fp8_tok_8(normed, row_amax, p.fp8_tok_out, row, dim);
        }
    }
    if (blockIdx.x == 0 && p.fp8_out != nullptr) {
        zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
    pdl_trigger();
}

// ============================================================================
// 3. mhc_final_collapse (uint4 8-dim vectorization: 2 CTAs x 320 threads = 5120)
// ============================================================================

template <bool XIsF32>
__global__ void __launch_bounds__(320, 3)
    mhc_final_collapse_kernel(const __grid_constant__ MhcFinalCollapseParams p) {
    pdl_wait();
    const std::uint32_t row = blockIdx.y;
    if (row >= p.rows) {
        pdl_trigger();
        return;
    }
    const int dim = static_cast<int>(blockIdx.x) * 2560 + static_cast<int>(threadIdx.x) * 8;

    const void* x_base = p.x;
    if (p.ag_base != nullptr) {
        const std::uint32_t parity = load_cg_u32(p.ag_epoch) & 1u;
        x_base = p.ag_base + static_cast<std::size_t>(parity) * p.ag_parity_stride;
    }

    float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
    load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);

    float y[8];
    if constexpr (XIsF32) {
        load_x_8_noalloc_pipe<float>(x_base, row, dim, y);
    } else {
        load_x_8_noalloc_pipe<Bf16Bits>(x_base, row, dim, y);
    }
    float r_in[kStreams][8], post_res[kStreams][8];
    load_residual_8_noalloc_pipe(p.residual_in + static_cast<std::size_t>(row) * kFlat, dim, r_in);
    hc_post_8(y, r_in, post_c, comb_c, post_res);

    if (p.aux_out != nullptr) {
        store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(post_res));
    }

    float collapsed[8];
    hc_pre_8(post_res, pre_c, collapsed);
    store_u4(p.collapsed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(collapsed));
    pdl_trigger();
}

// ============================================================================
// Launchers & attribute preparation
// ============================================================================

template <auto Kernel, int Cluster>
cudaError_t ensure_cluster_attrs() {
    return KernelAttrCache<Kernel>::ensure([](int) {
        cudaError_t status = cudaSuccess;
        if constexpr (Cluster > 8) {
            status = cudaFuncSetAttribute(Kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        }
        return status;
    });
}

template <class KernelT, class... Args>
cudaError_t launch_pdl_1d(KernelT kernel, dim3 grid, dim3 block, cudaStream_t stream, Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

template <int TotalWarps, int Cluster, auto Kernel, class... Args>
cudaError_t launch_cluster_t(std::uint32_t rows, cudaStream_t stream, Args&&... args) {
    if (auto e = ensure_cluster_attrs<Kernel, Cluster>(); e != cudaSuccess) return e;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(rows * static_cast<std::uint32_t>(Cluster));
    cfg.blockDim = dim3(32 * (TotalWarps / Cluster));
    cfg.stream = stream;
    if constexpr (Cluster > 1) {
        cudaLaunchAttribute attrs[2]{};
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = Cluster;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 2;
        return cudaLaunchKernelEx(&cfg, Kernel, std::forward<Args>(args)...);
    } else {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, std::forward<Args>(args)...);
    }
}

template <int KDim, int Cluster, FnFmt Fmt = FnFmt::kF32>
cudaError_t launch_mixes_mma_m16(const Bf16Bits* act, std::size_t act_row_stride, const void* hc_fn,
                                 const float* hc_scale, const float* hc_base, float* post_out, float* res_out,
                                 float* pre_out, std::uint32_t rows, MhcHyperParams hp, cudaStream_t stream) {
    if (auto e = ensure_cluster_attrs<mhc_mixes_mma_m16_kernel<KDim, Cluster, Fmt>, Cluster>(); e != cudaSuccess)
        return e;
    const std::uint32_t row_clusters = (rows + 15u) / 16u;
    const std::size_t eff_stride = (act_row_stride != 0) ? act_row_stride : static_cast<std::size_t>(KDim);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(row_clusters * static_cast<std::uint32_t>(Cluster));
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    if constexpr (Cluster > 1) {
        cudaLaunchAttribute attrs[2]{};
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = Cluster;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 2;
        return cudaLaunchKernelEx(&cfg, mhc_mixes_mma_m16_kernel<KDim, Cluster, Fmt>, act, eff_stride, hc_fn,
                                  hc_scale, hc_base, post_out, res_out, pre_out, rows, hp);
    } else {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, mhc_mixes_mma_m16_kernel<KDim, Cluster, Fmt>, act, eff_stride, hc_fn,
                                  hc_scale, hc_base, post_out, res_out, pre_out, rows, hp);
    }
}

template <int KDim, int Cluster, FnFmt Fmt = FnFmt::kF32>
cudaError_t launch_mixes_mma_m32(const Bf16Bits* act, std::size_t act_row_stride, const void* hc_fn,
                                 const float* hc_scale, const float* hc_base, float* post_out, float* res_out,
                                 float* pre_out, std::uint32_t rows, MhcHyperParams hp, cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    constexpr auto Kernel = mhc_mixes_mma_m32_kernel<KDim, Cluster, Fmt>;
    if (auto e = ensure_cluster_attrs<Kernel, Cluster>(); e != cudaSuccess) return e;
    const std::uint32_t m_tiles = (rows + 31u) / 32u;
    const std::size_t eff_stride = (act_row_stride != 0) ? act_row_stride : static_cast<std::size_t>(KDim);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(m_tiles * static_cast<std::uint32_t>(Cluster));
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    if constexpr (Cluster > 1) {
        cudaLaunchAttribute attrs[2]{};
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = Cluster;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 2;
        return cudaLaunchKernelEx(&cfg, Kernel, act, eff_stride, hc_fn, hc_scale, hc_base, post_out, res_out, pre_out,
                                  rows, hp);
    } else {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, act, eff_stride, hc_fn, hc_scale, hc_base, post_out, res_out, pre_out,
                                  rows, hp);
    }
}

template <auto Kernel, int SmemBytes>
cudaError_t ensure_dynamic_smem_attrs() {
    return KernelAttrCache<Kernel>::ensure([](int) {
        return cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes);
    });
}

inline std::uint32_t mhc_mixes_low_contention_max_t() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MHC_MIXES_LC_MAX_T");
    if (!s || !s[0]) return 640u;
    const int v = std::atoi(s);
    return (v > 0) ? static_cast<std::uint32_t>(v) : 0u;
}

inline bool mhc_mixes_prefer_f16() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MHC_MIXES_PREFER_F16");
    if (!s || !s[0]) return false;
    return std::atoi(s) != 0;
}

template <int KDim, int kM>
inline int select_high_t_mixes_splits(std::uint32_t rows, bool low_contention) {
    constexpr int kTileK = 128;
    constexpr int kTotalKTiles = KDim / kTileK;
    const std::uint32_t m_blocks = (rows + static_cast<std::uint32_t>(kM) - 1u) / static_cast<std::uint32_t>(kM);
    // On side mixes_stream, cap to 1 SM wave (132 CTAs) across Decode regimes to leave SM headroom
    // for concurrent main-stream kernels; saturate 2 waves (264 CTAs) only outside low_contention.
    const int target_ctas = (low_contention && rows <= mhc_mixes_low_contention_max_t()) ? 132 : 264;
    int desired = target_ctas / static_cast<int>(m_blocks);
    if (desired < 1) desired = 1;
    const int max_by_k = kTotalKTiles < 64 ? kTotalKTiles : 64;
    if (desired > max_by_k) desired = max_by_k;
    const int max_by_scratch = static_cast<int>(kHighTMaxRowSplits / static_cast<std::size_t>(rows));
    if (desired > max_by_scratch) desired = max_by_scratch > 0 ? max_by_scratch : 1;
    // Compact splits to the smallest count achieving the exact same max K-tiles per CTA:
    // eliminates redundant Stage-2 reduction work without changing Stage-1 critical path!
    if (desired > 1) {
        const int max_iters = (kTotalKTiles + desired - 1) / desired;
        desired = (kTotalKTiles + max_iters - 1) / max_iters;
    }
    return desired;
}

template <int KDim, int kM, int kStages, FnFmt Fmt>
cudaError_t launch_mixes_splitk_high_t(const Bf16Bits* act, std::size_t act_row_stride, const void* hc_fn,
                                       const float* hc_scale, const float* hc_base, float* post_out, float* res_out,
                                       float* pre_out, std::uint32_t rows, MhcHyperParams hp, bool low_contention,
                                       cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    const std::uint32_t m_blocks = (rows + static_cast<std::uint32_t>(kM) - 1u) / static_cast<std::uint32_t>(kM);
    const int num_splits = select_high_t_mixes_splits<KDim, kM>(rows, low_contention);

    float* partials = nullptr;
    if (num_splits > 1) {
        if (auto e = MixesSplitScratch::get(partials); e != cudaSuccess) return e;
    }
    const std::size_t eff_stride = (act_row_stride != 0) ? act_row_stride : static_cast<std::size_t>(KDim);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(num_splits), m_blocks);
    cfg.blockDim = dim3(static_cast<unsigned>(kM * 2));
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;

    if constexpr (kM == 128 && kStages == 3) {
        constexpr int kEffStages = 2;
        constexpr int kStrideU32 = 68;
        constexpr int kSmemBytes = kEffStages * (kM + 2 * kMix) * kStrideU32 * static_cast<int>(sizeof(std::uint32_t));
        constexpr auto Kernel = mhc_mixes_splitk_high_t_stage1_kernel<KDim, kM, kEffStages, Fmt>;
        if (auto e = ensure_dynamic_smem_attrs<Kernel, kSmemBytes>(); e != cudaSuccess) return e;
        cfg.dynamicSmemBytes = static_cast<std::size_t>(kSmemBytes);
        if (auto e = cudaLaunchKernelEx(&cfg, Kernel, act, eff_stride, hc_fn, hc_scale, hc_base, post_out, res_out,
                                        pre_out, partials, rows, num_splits, hp);
            e != cudaSuccess) {
            return e;
        }
    } else {
        constexpr int kStrideU32 = 68;
        constexpr int kSmemBytes = kStages * (kM + 2 * kMix) * kStrideU32 * static_cast<int>(sizeof(std::uint32_t));
        constexpr auto Kernel = mhc_mixes_splitk_high_t_stage1_kernel<KDim, kM, kStages, Fmt>;
        if (auto e = ensure_dynamic_smem_attrs<Kernel, kSmemBytes>(); e != cudaSuccess) return e;
        cfg.dynamicSmemBytes = static_cast<std::size_t>(kSmemBytes);
        if (auto e = cudaLaunchKernelEx(&cfg, Kernel, act, eff_stride, hc_fn, hc_scale, hc_base, post_out, res_out,
                                        pre_out, partials, rows, num_splits, hp);
            e != cudaSuccess) {
            return e;
        }
    }
    if (num_splits == 1) return cudaSuccess;

    if (rows <= 256u) {
        return launch_pdl_1d(mhc_mixes_splitk_high_t_reduce_cta_kernel<KDim>, dim3(rows), dim3(128u), stream,
                             partials, hc_scale, hc_base, post_out, res_out, pre_out, rows, num_splits, hp);
    }
    if (rows <= 768u) {
        return launch_pdl_1d(mhc_mixes_splitk_high_t_reduce_2w_kernel<KDim>, dim3((rows + 3u) / 4u), dim3(256u),
                             stream, partials, hc_scale, hc_base, post_out, res_out, pre_out, rows, num_splits, hp);
    }
    return launch_pdl_1d(mhc_mixes_splitk_high_t_reduce_warp_kernel<KDim>, dim3((rows + 7u) / 8u), dim3(256u), stream,
                         partials, hc_scale, hc_base, post_out, res_out, pre_out, rows, num_splits, hp);
}

template <int KDim, FnFmt Fmt>
cudaError_t launch_mixes_splitk_high_t_tk64_s3(const Bf16Bits* act, std::size_t act_row_stride, const void* hc_fn,
                                               const float* hc_scale, const float* hc_base, float* post_out,
                                               float* res_out, float* pre_out, std::uint32_t rows, MhcHyperParams hp,
                                               bool low_contention, cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    constexpr int kM = 128;
    constexpr int kTileK = 64;
    constexpr int kTotalKTiles = KDim / kTileK;
    constexpr int kSmemBytes = 3 * (kM + 2 * kMix) * 36 * static_cast<int>(sizeof(std::uint32_t));
    constexpr auto Kernel = mhc_mixes_splitk_high_t_tk64_s3_kernel<KDim, Fmt>;
    if (auto e = ensure_dynamic_smem_attrs<Kernel, kSmemBytes>(); e != cudaSuccess) return e;

    const std::uint32_t m_blocks = (rows + static_cast<std::uint32_t>(kM) - 1u) / static_cast<std::uint32_t>(kM);
    // 3 CTAs/SM -> saturate 396 CTAs (or 132 on low_contention).
    const int target_ctas = (low_contention && rows <= mhc_mixes_low_contention_max_t()) ? 132 : 396;
    int desired = target_ctas / static_cast<int>(m_blocks);
    if (desired < 1) desired = 1;
    const int max_by_k = kTotalKTiles < 64 ? kTotalKTiles : 64;
    if (desired > max_by_k) desired = max_by_k;
    const int max_by_scratch = static_cast<int>(kHighTMaxRowSplits / static_cast<std::size_t>(rows));
    if (desired > max_by_scratch) desired = max_by_scratch > 0 ? max_by_scratch : 1;
    if (desired > 1) {
        const int max_iters = (kTotalKTiles + desired - 1) / desired;
        desired = (kTotalKTiles + max_iters - 1) / max_iters;
    }
    const int num_splits = desired;

    float* partials = nullptr;
    if (num_splits > 1) {
        if (auto e = MixesSplitScratch::get(partials); e != cudaSuccess) return e;
    }
    const std::size_t eff_stride = (act_row_stride != 0) ? act_row_stride : static_cast<std::size_t>(KDim);

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(num_splits), m_blocks);
    cfg.blockDim = dim3(256u);
    cfg.dynamicSmemBytes = static_cast<std::size_t>(kSmemBytes);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    if (auto e = cudaLaunchKernelEx(&cfg, Kernel, act, eff_stride, hc_fn, hc_scale, hc_base, post_out, res_out,
                                    pre_out, partials, rows, num_splits, hp);
        e != cudaSuccess) {
        return e;
    }
    if (num_splits == 1) return cudaSuccess;

    if (rows <= 256u) {
        return launch_pdl_1d(mhc_mixes_splitk_high_t_reduce_cta_kernel<KDim>, dim3(rows), dim3(128u), stream,
                             partials, hc_scale, hc_base, post_out, res_out, pre_out, rows, num_splits, hp);
    }
    if (rows <= 768u) {
        return launch_pdl_1d(mhc_mixes_splitk_high_t_reduce_2w_kernel<KDim>, dim3((rows + 3u) / 4u), dim3(256u),
                             stream, partials, hc_scale, hc_base, post_out, res_out, pre_out, rows, num_splits, hp);
    }
    return launch_pdl_1d(mhc_mixes_splitk_high_t_reduce_warp_kernel<KDim>, dim3((rows + 7u) / 8u), dim3(256u), stream,
                         partials, hc_scale, hc_base, post_out, res_out, pre_out, rows, num_splits, hp);
}

template <int KDim, FnFmt Fmt = FnFmt::kF32>
cudaError_t dispatch_mixes_mma(const Bf16Bits* act, std::size_t act_row_stride, const void* hc_fn,
                               const float* hc_scale, const float* hc_base, float* post_out, float* res_out,
                               float* pre_out, std::uint32_t rows, MhcHyperParams hp, bool low_contention,
                               cudaStream_t stream) {
    // Format-independent schedule guarantees 100% bit-exact FP32 <-> planar bf16_split parity.
    if constexpr (KDim == kFlat) {
        if (rows <= 512u) {
            return launch_mixes_splitk_high_t<kFlat, 64, 3, Fmt>(act, act_row_stride, hc_fn, hc_scale, hc_base,
                                                                 post_out, res_out, pre_out, rows, hp, low_contention,
                                                                 stream);
        }
        if ((rows > 4096u && rows <= 6144u) || (rows > 8192u && rows <= 13312u)) {
            return launch_mixes_splitk_high_t_tk64_s3<kFlat, Fmt>(act, act_row_stride, hc_fn, hc_scale, hc_base,
                                                                  post_out, res_out, pre_out, rows, hp, low_contention,
                                                                  stream);
        }
        return launch_mixes_splitk_high_t<kFlat, 128, 2, Fmt>(act, act_row_stride, hc_fn, hc_scale, hc_base, post_out,
                                                              res_out, pre_out, rows, hp, low_contention, stream);
    } else {
        if (rows <= 512u) {
            return launch_mixes_splitk_high_t<kHidden, 64, 3, Fmt>(act, act_row_stride, hc_fn, hc_scale, hc_base,
                                                                   post_out, res_out, pre_out, rows, hp, low_contention,
                                                                   stream);
        }
        if ((rows > 4096u && rows <= 6144u) || (rows > 8192u && rows <= 13312u)) {
            return launch_mixes_splitk_high_t_tk64_s3<kHidden, Fmt>(act, act_row_stride, hc_fn, hc_scale, hc_base,
                                                                    post_out, res_out, pre_out, rows, hp,
                                                                    low_contention, stream);
        }
        return launch_mixes_splitk_high_t<kHidden, 128, 2, Fmt>(act, act_row_stride, hc_fn, hc_scale, hc_base, post_out,
                                                                res_out, pre_out, rows, hp, low_contention, stream);
    }
}

template <bool XIsF32, bool ComputeMixes>
cudaError_t dispatch_fused_post_pre_cluster(const MhcPostPreParams& params, bool weight_is_f32, cudaStream_t stream) {
    constexpr int Slices = ComputeMixes ? kWarpSlices : kChunkSlices;
    if (params.rows <= 8) {
        return launch_cluster_t<Slices, 10, mhc_fused_post_pre_cluster_kernel<10, XIsF32, ComputeMixes>>(
            params.rows, stream, params, weight_is_f32);
    }
    if (params.rows <= 20) {
        return launch_cluster_t<Slices, 5, mhc_fused_post_pre_cluster_kernel<5, XIsF32, ComputeMixes>>(
            params.rows, stream, params, weight_is_f32);
    }
    if (params.rows <= 32) {
        return launch_cluster_t<Slices, 4, mhc_fused_post_pre_cluster_kernel<4, XIsF32, ComputeMixes>>(
            params.rows, stream, params, weight_is_f32);
    }
    return launch_cluster_t<Slices, 2, mhc_fused_post_pre_cluster_kernel<2, XIsF32, ComputeMixes>>(
        params.rows, stream, params, weight_is_f32);
}

}  // namespace

cudaError_t prepare_local_mhc_kernels() {
    cudaError_t e = cudaSuccess;
#define KEEL_PREP_CL(KERNEL, CL)                                 \
    if ((e = ensure_cluster_attrs<KERNEL, CL>()) != cudaSuccess) return e
    KEEL_PREP_CL((mhc_expand_pre_cluster_kernel<10, true>), 10);
    KEEL_PREP_CL((mhc_expand_pre_cluster_kernel<10, false>), 10);
    KEEL_PREP_CL((mhc_expand_pre_cluster_kernel<5, true>), 5);
    KEEL_PREP_CL((mhc_expand_pre_cluster_kernel<5, false>), 5);
    KEEL_PREP_CL((mhc_expand_pre_cluster_kernel<4, true>), 4);
    KEEL_PREP_CL((mhc_expand_pre_cluster_kernel<4, false>), 4);
    KEEL_PREP_CL((mhc_expand_pre_cluster_kernel<2, true>), 2);
    KEEL_PREP_CL((mhc_expand_pre_cluster_kernel<2, false>), 2);

    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<10, false, true>), 10);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<10, false, false>), 10);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<10, true, true>), 10);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<10, true, false>), 10);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<5, false, true>), 5);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<5, false, false>), 5);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<5, true, true>), 5);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<5, true, false>), 5);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<4, false, true>), 4);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<4, false, false>), 4);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<4, true, true>), 4);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<4, true, false>), 4);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<2, false, true>), 2);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<2, false, false>), 2);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<2, true, true>), 2);
    KEEL_PREP_CL((mhc_fused_post_pre_cluster_kernel<2, true, false>), 2);

    KEEL_PREP_CL((mhc_mixes_small_t_kernel<kFlat, 10>), 10);
    KEEL_PREP_CL((mhc_mixes_small_t_kernel<kFlat, 5>), 5);
    KEEL_PREP_CL((mhc_mixes_small_t_kernel<kFlat, 4>), 4);
    KEEL_PREP_CL((mhc_mixes_small_t_kernel<kHidden, 10>), 10);
    KEEL_PREP_CL((mhc_mixes_small_t_kernel<kHidden, 5>), 5);
    KEEL_PREP_CL((mhc_mixes_small_t_kernel<kHidden, 4>), 4);

    KEEL_PREP_CL((mhc_mixes_mma_m16_kernel<kFlat, 16, FnFmt::kF32>), 16);
    KEEL_PREP_CL((mhc_mixes_mma_m16_kernel<kHidden, 8, FnFmt::kF32>), 8);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 16, FnFmt::kF32>), 16);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 8, FnFmt::kF32>), 8);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 4, FnFmt::kF32>), 4);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 2, FnFmt::kF32>), 2);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kHidden, 8, FnFmt::kF32>), 8);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kHidden, 4, FnFmt::kF32>), 4);

    KEEL_PREP_CL((mhc_mixes_mma_m16_kernel<kFlat, 16, FnFmt::kF16>), 16);
    KEEL_PREP_CL((mhc_mixes_mma_m16_kernel<kHidden, 8, FnFmt::kF16>), 8);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 16, FnFmt::kF16>), 16);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 8, FnFmt::kF16>), 8);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 4, FnFmt::kF16>), 4);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 2, FnFmt::kF16>), 2);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kHidden, 8, FnFmt::kF16>), 8);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kHidden, 4, FnFmt::kF16>), 4);

    KEEL_PREP_CL((mhc_mixes_mma_m16_kernel<kFlat, 16, FnFmt::kBf16Split>), 16);
    KEEL_PREP_CL((mhc_mixes_mma_m16_kernel<kHidden, 8, FnFmt::kBf16Split>), 8);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 16, FnFmt::kBf16Split>), 16);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 8, FnFmt::kBf16Split>), 8);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 4, FnFmt::kBf16Split>), 4);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kFlat, 2, FnFmt::kBf16Split>), 2);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kHidden, 8, FnFmt::kBf16Split>), 8);
    KEEL_PREP_CL((mhc_mixes_mma_m32_kernel<kHidden, 4, FnFmt::kBf16Split>), 4);
#undef KEEL_PREP_CL
#define KEEL_PREP_SMEM(KERNEL, BYTES)                                    \
    if ((e = ensure_dynamic_smem_attrs<KERNEL, BYTES>()) != cudaSuccess) return e
    constexpr int kSmemM64S3 = 3 * (64 + 2 * kMix) * 68 * static_cast<int>(sizeof(std::uint32_t));
    constexpr int kSmemM128S2 = 2 * (128 + 2 * kMix) * 68 * static_cast<int>(sizeof(std::uint32_t));
    constexpr int kSmemTk64S3 = 3 * (128 + 2 * kMix) * 36 * static_cast<int>(sizeof(std::uint32_t));
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_tk64_s3_kernel<kFlat, FnFmt::kF32>), kSmemTk64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_tk64_s3_kernel<kHidden, FnFmt::kF32>), kSmemTk64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_tk64_s3_kernel<kFlat, FnFmt::kF16>), kSmemTk64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_tk64_s3_kernel<kHidden, FnFmt::kF16>), kSmemTk64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_tk64_s3_kernel<kFlat, FnFmt::kBf16Split>), kSmemTk64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_tk64_s3_kernel<kHidden, FnFmt::kBf16Split>), kSmemTk64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kFlat, 64, 3, FnFmt::kF32>), kSmemM64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kFlat, 128, 2, FnFmt::kF32>), kSmemM128S2);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kHidden, 64, 3, FnFmt::kF32>), kSmemM64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kHidden, 128, 2, FnFmt::kF32>), kSmemM128S2);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kFlat, 64, 3, FnFmt::kF16>), kSmemM64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kFlat, 128, 2, FnFmt::kF16>), kSmemM128S2);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kHidden, 64, 3, FnFmt::kF16>), kSmemM64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kHidden, 128, 2, FnFmt::kF16>), kSmemM128S2);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kFlat, 64, 3, FnFmt::kBf16Split>), kSmemM64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kFlat, 128, 2, FnFmt::kBf16Split>), kSmemM128S2);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kHidden, 64, 3, FnFmt::kBf16Split>), kSmemM64S3);
    KEEL_PREP_SMEM((mhc_mixes_splitk_high_t_stage1_kernel<kHidden, 128, 2, FnFmt::kBf16Split>), kSmemM128S2);
#undef KEEL_PREP_SMEM
    float* tmp_p = nullptr;
    if ((e = MixesSplitScratch::get(tmp_p)) != cudaSuccess) return e;
    return cudaSuccess;
}

template <FnFmt Fmt>
cudaError_t launch_mhc_mixes_fmt(const MhcMixesParams& params, const void* fn_ptr, cudaStream_t stream) {
    if (params.broadcast_fn) {
        if (params.rows <= 16u) {
            float* partials = nullptr;
            std::uint32_t* counter = nullptr;
            if (auto e = MixesSplitScratch::get(partials, counter); e != cudaSuccess) return e;
            if (params.low_contention) {
                return launch_pdl_1d(mhc_mixes_fused_mma_kernel<kHidden, 20, 256, 8, 1, true, Fmt>, dim3(20u),
                                     dim3(256u), stream, params, partials, counter);
            }
            return launch_pdl_1d(mhc_mixes_fused_mma_kernel<kHidden, 40, 128, 8, 1, true, Fmt>, dim3(40u),
                                 dim3(256u), stream, params, partials, counter);
        }
        if (params.rows <= 64u) {
            float* partials = nullptr;
            if (auto e = MixesSplitScratch::get(partials); e != cudaSuccess) return e;
            cudaError_t e = (params.rows <= 32u)
                                ? launch_pdl_1d(mhc_mixes_stage1_mma_kernel<kHidden, 40, 2, Fmt>, dim3(40u), dim3(256u),
                                                stream, params, partials)
                                : launch_pdl_1d(mhc_mixes_stage1_mma_kernel<kHidden, 40, 4, Fmt>, dim3(40u), dim3(256u),
                                                stream, params, partials);
            if (e != cudaSuccess) return e;
            return launch_pdl_1d(mhc_mixes_stage2_reduce_kernel<kHidden, 40, 5>, dim3(params.rows), dim3(160u), stream,
                                 params, partials);
        }
        return dispatch_mixes_mma<kHidden, Fmt>(params.act, params.act_row_stride, fn_ptr, params.hc_scale,
                                                params.hc_base, params.post_mix_out, params.res_mix_out,
                                                params.next_pre_mix_out, params.rows, params.hp, params.low_contention,
                                                stream);
    }

    if (params.rows <= 16u) {
        float* partials = nullptr;
        std::uint32_t* counter = nullptr;
        if (auto e = MixesSplitScratch::get(partials, counter); e != cudaSuccess) return e;
        if (params.low_contention) {
            // A smaller 40-CTA grid in low-contention mode reduces SM contention with
            // K5/WQB, Router, and SharedMLP while keeping mixes latency short enough to fit
            // inside both Main and Draft layers without spilling past short fp4_moe_low_lat windows.
            return launch_pdl_1d(mhc_mixes_fused_mma_kernel<kFlat, 40, 256, 8, 1, true, Fmt>, dim3(40u), dim3(256u),
                                 stream, params, partials, counter);
        }
        return launch_pdl_1d(mhc_mixes_fused_mma_kernel<kFlat, 80, 256, 8, 1, true, Fmt>, dim3(80u), dim3(256u),
                             stream, params, partials, counter);
    }

    if (params.rows <= 64u) {
        float* partials = nullptr;
        if (auto e = MixesSplitScratch::get(partials); e != cudaSuccess) return e;
        cudaError_t e = (params.rows <= 32u)
                            ? launch_pdl_1d(mhc_mixes_stage1_mma_kernel<kFlat, 80, 2, Fmt>, dim3(80u), dim3(256u),
                                            stream, params, partials)
                            : launch_pdl_1d(mhc_mixes_stage1_mma_kernel<kFlat, 80, 4, Fmt>, dim3(80u), dim3(256u),
                                            stream, params, partials);
        if (e != cudaSuccess) return e;
        return launch_pdl_1d(mhc_mixes_stage2_reduce_kernel<kFlat, 80, 5>, dim3(params.rows), dim3(160u), stream,
                             params, partials);
    }

    return dispatch_mixes_mma<kFlat, Fmt>(params.act, params.act_row_stride, fn_ptr, params.hc_scale, params.hc_base,
                                          params.post_mix_out, params.res_mix_out, params.next_pre_mix_out, params.rows,
                                          params.hp, params.low_contention, stream);
}

cudaError_t launch_mhc_mixes(const MhcMixesParams& params, cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (mhc_mixes_prefer_f16() && params.hc_fn_f16 != nullptr) {
        return launch_mhc_mixes_fmt<FnFmt::kF16>(params, static_cast<const void*>(params.hc_fn_f16), stream);
    }
    if (params.hc_fn_bf16_split != nullptr) {
        return launch_mhc_mixes_fmt<FnFmt::kBf16Split>(params, static_cast<const void*>(params.hc_fn_bf16_split),
                                                       stream);
    }
    if (params.hc_fn_f16 != nullptr) {
        return launch_mhc_mixes_fmt<FnFmt::kF16>(params, static_cast<const void*>(params.hc_fn_f16), stream);
    }
    return launch_mhc_mixes_fmt<FnFmt::kF32>(params, static_cast<const void*>(params.hc_fn), stream);
}

cudaError_t launch_mhc_expand_pre(const MhcExpandParams& params, bool weight_is_f32, cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    const bool inline_mixes = !params.skip_mixes;
    if (!inline_mixes) {
        // Non-cluster 1 CTA/row (640 threads x 1 tile x uint4): zero Cluster startup latency across all T.
        return launch_pdl_1d(mhc_expand_norm_row_kernel, dim3(params.rows), dim3(640), stream, params, weight_is_f32);
    }
    if (params.rows <= 8) {
        return launch_cluster_t<kWarpSlices, 10, mhc_expand_pre_cluster_kernel<10, true>>(params.rows, stream, params,
                                                                                          weight_is_f32);
    }
    if (params.rows <= 20) {
        return launch_cluster_t<kWarpSlices, 5, mhc_expand_pre_cluster_kernel<5, true>>(params.rows, stream, params,
                                                                                        weight_is_f32);
    }
    if (params.rows <= 32) {
        return launch_cluster_t<kWarpSlices, 4, mhc_expand_pre_cluster_kernel<4, true>>(params.rows, stream, params,
                                                                                        weight_is_f32);
    }
    if (params.rows <= 48u) {
        return launch_cluster_t<kWarpSlices, 2, mhc_expand_pre_cluster_kernel<2, true>>(params.rows, stream, params,
                                                                                        weight_is_f32);
    }
    if (auto e = launch_pdl_1d(mhc_expand_norm_row_kernel, dim3(params.rows), dim3(640), stream, params, weight_is_f32);
        e != cudaSuccess) {
        return e;
    }
    MhcMixesParams mp{};
    mp.hc_fn = params.hc_fn;
    mp.hc_scale = params.hc_scale;
    mp.hc_base = params.hc_base;
    mp.post_mix_out = params.post_mix_out;
    mp.res_mix_out = params.res_mix_out;
    mp.next_pre_mix_out = params.next_pre_mix_out;
    mp.rows = params.rows;
    mp.hp = params.hp;
    if (params.broadcast_fn) {
        mp.act = (params.ag_base != nullptr) ? params.residual_out : params.x;
        mp.act_row_stride = (params.ag_base != nullptr) ? static_cast<std::size_t>(kFlat) : 0u;
        mp.broadcast_fn = true;
    } else {
        mp.act = params.residual_out;
        mp.act_row_stride = 0u;
        mp.broadcast_fn = false;
    }
    return launch_mhc_mixes(mp, stream);
}

cudaError_t launch_mhc_fused_post_pre(const MhcPostPreParams& params, bool x_is_f32, bool weight_is_f32,
                                      cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    const bool effective_f32 = (params.ag_base == nullptr) && x_is_f32;
    const bool has_engram = (params.engram_kv != nullptr);
    const bool inline_mixes = !params.skip_mixes && !params.norm_only;

    const std::uint32_t cluster_max_rows = inline_mixes ? 48u : 64u;
    if (params.rows <= cluster_max_rows) {
        if (effective_f32) {
            return inline_mixes ? dispatch_fused_post_pre_cluster<true, true>(params, weight_is_f32, stream)
                                : dispatch_fused_post_pre_cluster<true, false>(params, weight_is_f32, stream);
        }
        return inline_mixes ? dispatch_fused_post_pre_cluster<false, true>(params, weight_is_f32, stream)
                            : dispatch_fused_post_pre_cluster<false, false>(params, weight_is_f32, stream);
    }

    cudaError_t row_err = cudaSuccess;
    if (effective_f32) {
        row_err = has_engram
                      ? launch_pdl_1d(mhc_post_pre_norm_row_kernel<true, true>, dim3(params.rows), dim3(320), stream,
                                      params, weight_is_f32)
                      : launch_pdl_1d(mhc_post_pre_norm_row_kernel<true, false>, dim3(params.rows), dim3(320), stream,
                                      params, weight_is_f32);
    } else {
        row_err = has_engram
                      ? launch_pdl_1d(mhc_post_pre_norm_row_kernel<false, true>, dim3(params.rows), dim3(320), stream,
                                      params, weight_is_f32)
                      : launch_pdl_1d(mhc_post_pre_norm_row_kernel<false, false>, dim3(params.rows), dim3(320), stream,
                                      params, weight_is_f32);
    }
    if (row_err != cudaSuccess) return row_err;
    if (!inline_mixes) return cudaSuccess;

    MhcMixesParams mp{};
    mp.act = params.residual_out;
    mp.act_row_stride = 0u;
    mp.hc_fn = params.hc_fn;
    mp.hc_scale = params.hc_scale;
    mp.hc_base = params.hc_base;
    mp.post_mix_out = params.post_mix_out;
    mp.res_mix_out = params.res_mix_out;
    mp.next_pre_mix_out = params.next_pre_mix_out;
    mp.rows = params.rows;
    mp.hp = params.hp;
    mp.broadcast_fn = false;
    return launch_mhc_mixes(mp, stream);
}

__global__ void __launch_bounds__(256)
    mhc_trim_block_rows_quad_kernel(const Bf16Bits* __restrict__ res_in, Bf16Bits* __restrict__ res_out,
                                    const float* __restrict__ pre_in, float* __restrict__ pre_out,
                                    const float* __restrict__ post_in, float* __restrict__ post_out,
                                    const float* __restrict__ rmix_in, float* __restrict__ rmix_out,
                                    std::uint32_t num_blocks, std::uint32_t block_size, std::uint32_t active_steps) {
    const std::uint32_t dst_row = blockIdx.x;
    const std::uint32_t total_dst = num_blocks * active_steps;
    if (dst_row >= total_dst) return;
    const std::uint32_t blk = dst_row / active_steps;
    const std::uint32_t step = dst_row - blk * active_steps;
    const std::uint32_t src_row = blk * block_size + step;

    const std::uint32_t tid = threadIdx.x;
    // Copy tiny mixes (4 + 4 + 16 floats) in the first threads while all 256 threads stream residual [4, 5120] BF16.
    if (tid < 4u) {
        pre_out[static_cast<std::size_t>(dst_row) * 4u + tid] = pre_in[static_cast<std::size_t>(src_row) * 4u + tid];
    } else if (tid < 8u) {
        const std::uint32_t c = tid - 4u;
        post_out[static_cast<std::size_t>(dst_row) * 4u + c] = post_in[static_cast<std::size_t>(src_row) * 4u + c];
    } else if (tid < 24u) {
        const std::uint32_t c = tid - 8u;
        rmix_out[static_cast<std::size_t>(dst_row) * 16u + c] = rmix_in[static_cast<std::size_t>(src_row) * 16u + c];
    }

    constexpr std::size_t kResVecs = kFlat / 8u;  // 20480 / 8 = 2560 uint4 per row (40 KiB)
    const auto* src_v = reinterpret_cast<const uint4*>(res_in + static_cast<std::size_t>(src_row) * kFlat);
    auto* dst_v = reinterpret_cast<uint4*>(res_out + static_cast<std::size_t>(dst_row) * kFlat);
    for (std::size_t v = tid; v < kResVecs; v += 256u) {
        dst_v[v] = src_v[v];
    }
}

cudaError_t launch_mhc_trim_block_rows_quad(const Bf16Bits* res_in, Bf16Bits* res_out, const float* pre_in,
                                            float* pre_out, const float* post_in, float* post_out,
                                            const float* rmix_in, float* rmix_out, std::uint32_t num_blocks,
                                            std::uint32_t block_size, std::uint32_t active_steps,
                                            cudaStream_t stream) {
    const std::uint32_t total_dst = num_blocks * active_steps;
    if (total_dst == 0u) return cudaSuccess;
    mhc_trim_block_rows_quad_kernel<<<dim3(total_dst), dim3(256u), 0, stream>>>(
        res_in, res_out, pre_in, pre_out, post_in, post_out, rmix_in, rmix_out, num_blocks, block_size, active_steps);
    return cudaGetLastError();
}

cudaError_t launch_mhc_final_collapse(const MhcFinalCollapseParams& params, bool x_is_f32, cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    const dim3 grid(2u, params.rows);
    if (x_is_f32) {
        return launch_pdl_1d(mhc_final_collapse_kernel<true>, grid, dim3(320), stream, params);
    }
    return launch_pdl_1d(mhc_final_collapse_kernel<false>, grid, dim3(320), stream, params);
}

}  // namespace keel_deepseek_v41::mhc
