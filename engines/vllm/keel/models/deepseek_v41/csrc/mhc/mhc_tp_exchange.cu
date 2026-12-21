#include "common/keel_deepseek_v41_contract.h"
#include "mhc_comm_context.h"
#include "mhc_device.cuh"
#include "mhc_exchange_protocol.cuh"
#include "mhc_kernels.h"

#include <cooperative_groups.h>

#include <atomic>
#include <cstdlib>

namespace keel_deepseek_v41::mhc {
namespace {

inline constexpr int kExchangeGroups = 5;     // 5 * 1024 = 5120 dims (Lamport / Pull AR kernels)
inline constexpr int kExchangeThreads = 128;  // 128 * 8 dims (uint4 BF16) = 1024 dims/CTA
inline constexpr std::uint32_t kMaxArCtas = 264u;
inline constexpr std::uint32_t kPhase2SlotOffset = 320u;  // cta_slots = 640; disjoint from Phase 1 [0..319]
inline constexpr int kUnwatchedPolls = 256;
inline constexpr int kMaxExchDevices = 64;
// Dynamic SMEM for ch4 overlapped residual_in prefetch + quarter-0 self-AG bypass:
// s_rbase[2 * 4 * 8 * 320] FP32 (81920 B) + s_y_self[160] uint4 (2560 B) = 84480 B (2 CTAs/SM).
inline constexpr std::size_t kCh4RbaseFloats = 2u * 4u * 8u * 320u;
inline constexpr std::size_t kCh4OverlapSmemBytes = kCh4RbaseFloats * sizeof(float) + 160u * sizeof(uint4);

inline bool mhc_ch4_overlap_enabled() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MHC_CH4_OVERLAP");
    if (!s || !s[0]) return true;
    return std::atoi(s) != 0;
}

// 0 = single-wave ch2 (2 * shard_cap <= max_even_2; default),
// 1 = balanced multi-wave ch2 up to shard_cap <= max_even_2 (opt-in),
// 2 = max_even_2 CTAs ch2 for T > 512 (opt-in).
inline int mhc_ch2_high_t_mode() {
    const char* s = std::getenv("KEEL_DEEPSEEK_V41_MHC_CH2_HIGH_T");
    if (!s || !s[0]) return 0;
    return std::atoi(s);
}

template <auto Kernel, std::uint32_t Cap = kMaxArCtas, std::size_t DynamicSmem = 0u>
std::uint32_t cached_max_ar_ctas(int block_threads) {
    static std::atomic<std::uint32_t> cap_cache[kMaxExchDevices] = {};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxExchDevices) return 128u;
    std::uint32_t c = cap_cache[device].load(std::memory_order_acquire);
    if (c != 0u) return c;
    bool attr_ok = true;
    if constexpr (DynamicSmem > 49152u) {
        attr_ok = (cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(DynamicSmem)) == cudaSuccess);
    }
    int sm_count = 0;
    int blocks_per_sm = 0;
    if (!attr_ok ||
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, Kernel, block_threads, DynamicSmem) !=
            cudaSuccess ||
        sm_count <= 0 || blocks_per_sm <= 0) {
        // Do not cache fallback occupancy on transient/capture-time attribute failure.
        return 128u;
    }
    const std::uint32_t total = static_cast<std::uint32_t>(sm_count) * static_cast<std::uint32_t>(blocks_per_sm);
    // Reserve 8 CTA slots (4 SMs at 2 CTAs/SM) so cross-GPU
    // barrier grids leave side-stream headroom while unlocking exact 256-CTA
    // grids (0 tail wave at T=512 ch2 and T=1024 ch1 on TP4).
    const std::uint32_t safe_total = (total > 8u) ? (total - 8u) : total;
    c = safe_total < Cap ? safe_total : Cap;
    if (c == 0u) c = 1u;
    cap_cache[device].store(c, std::memory_order_release);
    return c;
}

inline std::uint32_t apply_tbo_comm_cta_cap(std::uint32_t ctas) {
    const int cap = keel_deepseek_v41::get_tbo_comm_ctas();
    if (cap > 0 && static_cast<std::uint32_t>(cap) < ctas) {
        return static_cast<std::uint32_t>(cap);
    }
    return ctas;
}

__device__ __forceinline__ unsigned char* mc_ag_target(const PartialSource& s, std::uint32_t e) {
    return static_cast<unsigned char*>(s.multicast_ag) + static_cast<std::size_t>(e & 1u) * s.ag_parity_stride;
}

__device__ __forceinline__ unsigned char* uc_ag_target(const PartialSource& s, std::uint32_t e) {
    return static_cast<unsigned char*>(s.unicast_ag) + static_cast<std::size_t>(e & 1u) * s.ag_parity_stride;
}

// Warp-transposes 2 coalesced 16-byte float4 vectors (a = dims 0..127, b = dims 128..255 across 32 lanes)
// into a single coalesced 16-byte uint4 of 8 BF16 elements per lane (dims lane*8..lane*8+7).
__device__ __forceinline__ uint4 pack_coalesced_f32x2_to_bf16_u4(float4 a, float4 b, int lane) {
    const uint2 pa{pack_bf16(a.x, a.y), pack_bf16(a.z, a.w)};
    const uint2 pb{pack_bf16(b.x, b.y), pack_bf16(b.z, b.w)};
    const int lo = (lane & 15) * 2;
    const int hi = lo + 1;
    const std::uint32_t ax0 = __shfl_sync(0xffffffffu, pa.x, lo);
    const std::uint32_t ax1 = __shfl_sync(0xffffffffu, pa.y, lo);
    const std::uint32_t ax2 = __shfl_sync(0xffffffffu, pa.x, hi);
    const std::uint32_t ax3 = __shfl_sync(0xffffffffu, pa.y, hi);
    const std::uint32_t bx0 = __shfl_sync(0xffffffffu, pb.x, lo);
    const std::uint32_t bx1 = __shfl_sync(0xffffffffu, pb.y, lo);
    const std::uint32_t bx2 = __shfl_sync(0xffffffffu, pb.x, hi);
    const std::uint32_t bx3 = __shfl_sync(0xffffffffu, pb.y, hi);
    return (lane < 16) ? make_uint4(ax0, ax1, ax2, ax3) : make_uint4(bx0, bx1, bx2, bx3);
}

template <bool XIsF32>
__device__ __forceinline__ void nvls_stage_tile(unsigned char* my_uc, const void* x_partial, std::size_t gr,
                                                int base_tile_dim, int tid_in_tile, int warp_in_tile, int lane) {
    if constexpr (XIsF32) {
        const int wdim = base_tile_dim + warp_in_tile * 256;
        const std::size_t off0 = (gr * kHidden + wdim + lane * 4) * sizeof(float);
        const std::size_t off1 = (gr * kHidden + wdim + 128 + lane * 4) * sizeof(float);
        const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off0);
        const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off1);
        *reinterpret_cast<uint4*>(my_uc + off0) = v0;
        *reinterpret_cast<uint4*>(my_uc + off1) = v1;
    } else {
        const std::size_t off = (gr * kHidden + base_tile_dim + tid_in_tile * 8) * sizeof(Bf16Bits);
        *reinterpret_cast<uint4*>(my_uc + off) =
            load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off);
    }
}

template <bool XIsF32>
__device__ __forceinline__ void nvls_stage_tile_loc(unsigned char* my_uc, const void* x_partial, std::size_t loc_r,
                                                    std::size_t gr, int base_tile_dim, int tid_in_tile,
                                                    int warp_in_tile, int lane) {
    if constexpr (XIsF32) {
        const int wdim = base_tile_dim + warp_in_tile * 256;
        const std::size_t src0 = (gr * kHidden + wdim + lane * 4) * sizeof(float);
        const std::size_t src1 = (gr * kHidden + wdim + 128 + lane * 4) * sizeof(float);
        const std::size_t dst0 = (loc_r * kHidden + wdim + lane * 4) * sizeof(float);
        const std::size_t dst1 = (loc_r * kHidden + wdim + 128 + lane * 4) * sizeof(float);
        const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + src0);
        const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + src1);
        *reinterpret_cast<uint4*>(my_uc + dst0) = v0;
        *reinterpret_cast<uint4*>(my_uc + dst1) = v1;
    } else {
        const std::size_t src = (gr * kHidden + base_tile_dim + tid_in_tile * 8) * sizeof(Bf16Bits);
        const std::size_t dst = (loc_r * kHidden + base_tile_dim + tid_in_tile * 8) * sizeof(Bf16Bits);
        *reinterpret_cast<uint4*>(my_uc + dst) =
            load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + src);
    }
}

template <bool XIsF32>
__device__ __forceinline__ uint4 nvls_reduce_tile(const unsigned char* mc_in, std::size_t gr, int base_tile_dim,
                                                  int tid_in_tile, int warp_in_tile, int lane) {
    if constexpr (XIsF32) {
        const int wdim = base_tile_dim + warp_in_tile * 256;
        const float4 a = xchg::multimem_sum_f32_4(mc_in + (gr * kHidden + wdim + lane * 4) * sizeof(float));
        const float4 b = xchg::multimem_sum_f32_4(mc_in + (gr * kHidden + wdim + 128 + lane * 4) * sizeof(float));
        return pack_coalesced_f32x2_to_bf16_u4(a, b, lane);
    } else {
        const std::size_t off = (gr * kHidden + base_tile_dim + tid_in_tile * 8) * sizeof(Bf16Bits);
        return xchg::multimem_sum_bf16_8(mc_in + off);
    }
}

__device__ __forceinline__ unsigned char* rs_slot(const PartialSource& s, int to, int from, std::uint32_t e) {
    return static_cast<unsigned char*>(s.rs_inbox[to]) +
           static_cast<std::size_t>(e & 1u) * s.rs_parity_stride +
           static_cast<std::size_t>(from) * s.rs_slot_stride;
}

__device__ __forceinline__ unsigned char* lamp_slot(const PartialSource& s, int to, int from, std::uint32_t e) {
    return static_cast<unsigned char*>(s.lamport_inbox[to]) +
           static_cast<std::size_t>(e & 1u) * s.lamport_parity_stride +
           static_cast<std::size_t>(from) * s.lamport_slot_stride;
}

__device__ __forceinline__ unsigned char* ag_target(const PartialSource& s, int to, std::uint32_t e) {
    return static_cast<unsigned char*>(s.ag_buf[to]) + static_cast<std::size_t>(e & 1u) * s.ag_parity_stride;
}

__device__ __forceinline__ unsigned char* partial_target(const PartialSource& s, int q, std::uint32_t e) {
    return static_cast<unsigned char*>(s.partial[q]) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
}

// ============================================================================
// High-Bandwidth Two-Step Exchange AR Kernels (Flattened Chunk Grid, <=128 CTAs)
// ============================================================================
// Flattening (local_row, chunk) across ctas = min(shard_cap * ChunksPerRow, 128)
// eliminates wave-tail imbalance when shard_cap is not divisible by gridDim,
// while keeping per-CTA slot pairing exact across all peers.

template <int ChunksPerRow>
struct ArChunkTraits {
    static_assert(ChunksPerRow == 2 || ChunksPerRow == 4 || ChunksPerRow == 5 || ChunksPerRow == 10);
    static constexpr int kChunkDims = kHidden / ChunksPerRow;  // 2560, 1280, 1024, or 512
    static constexpr int kThreads = kChunkDims / 8;            // 320 (10 warps), 160 (5 warps), 128 (4 warps), or 64 (2 warps)
};

// Flattened Two-Step P2P RS + staggered-ring P2P AG (L2-cached ag_buf, 100% rank-order bit-exact).
template <int Tp, bool XIsF32, int ChunksPerRow>
__global__ void __launch_bounds__(ArChunkTraits<ChunksPerRow>::kThreads)
    exchange_two_step_p2p_ar_kernel(const __grid_constant__ PartialSource s, const void* x_partial,
                                    std::uint32_t rows) {
    constexpr int ChunkDims = ArChunkTraits<ChunksPerRow>::kChunkDims;

    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    // Phase 1: Staggered-ring 16 B uint4 RS push into peers' rs_inbox.
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            if constexpr (XIsF32) {
                const std::size_t src_off = (gr * kHidden + dim) * sizeof(float);
                const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(float);
                const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + src_off);
                const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + src_off + 16u);
                *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
            } else {
                const std::size_t src_off = (gr * kHidden + dim) * sizeof(Bf16Bits);
                const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(Bf16Bits);
                *reinterpret_cast<uint4*>(dst_base + dst_off) =
                    load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + src_off);
            }
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    // Phase 2: Exact rank-order FP32 sum on own shard -> BF16 uint4 AG broadcast.
    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const std::uint32_t my_chunks = my_count * static_cast<std::uint32_t>(ChunksPerRow);

    for (std::uint32_t idx = slot; idx < my_chunks; idx += ctas) {
        const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
        const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
        const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
        const int dim = ch * ChunkDims + tid_dim;
        float vals[Tp][8];
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if constexpr (XIsF32) {
                uint4 w0, w1;
                if (q == s.rank) {
                    const std::size_t off = (gr * kHidden + dim) * sizeof(float);
                    w0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off);
                    w1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off + 16u);
                } else {
                    const std::size_t off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(float);
                    const unsigned char* src = rs_slot(s, s.rank, q, e) + off;
                    w0 = load_cg_u4_pipe(src);
                    w1 = load_cg_u4_pipe(src + 16u);
                }
                vals[q][0] = __uint_as_float(w0.x);
                vals[q][1] = __uint_as_float(w0.y);
                vals[q][2] = __uint_as_float(w0.z);
                vals[q][3] = __uint_as_float(w0.w);
                vals[q][4] = __uint_as_float(w1.x);
                vals[q][5] = __uint_as_float(w1.y);
                vals[q][6] = __uint_as_float(w1.z);
                vals[q][7] = __uint_as_float(w1.w);
            } else {
                uint4 w;
                if (q == s.rank) {
                    const std::size_t off = (gr * kHidden + dim) * sizeof(Bf16Bits);
                    w = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off);
                } else {
                    const std::size_t off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(Bf16Bits);
                    w = load_cg_u4_pipe(rs_slot(s, s.rank, q, e) + off);
                }
                unpack_bf16_8(w, vals[q]);
            }
        }
        float y[8];
        xchg::rank_order_sum_8<Tp>(vals, y);
        const uint4 packed = pack_bf16_8(y);
        const std::size_t ag_off = (gr * kHidden + dim) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 0; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = packed;
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

// Flattened Two-Step Pure NVLS AR:
// Phase 1: Local HBM copy x_partial -> unicast[e & 1] + slot sync.
// Phase 2: 1/Tp shard 4-in-flight coalesced multimem.ld_reduce
// overlapped full-duplex with multimem.st AG into multicast_ag[e & 1].
template <int Tp, bool XIsF32, int ChunksPerRow>
__global__ void __launch_bounds__(ArChunkTraits<ChunksPerRow>::kThreads)
    exchange_two_step_nvls_ar_kernel(const __grid_constant__ PartialSource s, const void* x_partial,
                                     std::uint32_t rows) {
    constexpr int ChunkDims = ArChunkTraits<ChunksPerRow>::kChunkDims;

    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    // Phase 1: Stage every peer's shard chunks matching this CTA's slot into local unicast[e & 1].
    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            if constexpr (XIsF32) {
                const int base_dim = ch * ChunkDims + warp * 256;
                const std::size_t off0 = (gr * kHidden + base_dim + lane * 4) * sizeof(float);
                const std::size_t off1 = (gr * kHidden + base_dim + 128 + lane * 4) * sizeof(float);
                const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off0);
                const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off1);
                *reinterpret_cast<uint4*>(my_uc + off0) = v0;
                *reinterpret_cast<uint4*>(my_uc + off1) = v1;
            } else {
                const int dim = ch * ChunkDims + tid_dim;
                const std::size_t off = (gr * kHidden + dim) * sizeof(Bf16Bits);
                *reinterpret_cast<uint4*>(my_uc + off) =
                    load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off);
            }
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    // Phase 2: Pipelined 4-in-flight coalesced 16 B multimem.ld_reduce -> immediate multimem.st AG.
    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const std::uint32_t my_chunks = my_count * static_cast<std::uint32_t>(ChunksPerRow);

    if constexpr (XIsF32) {
        std::uint32_t idx = slot;
        for (; idx + ctas < my_chunks; idx += 2u * ctas) {
            const std::uint32_t i0 = idx;
            const std::uint32_t i1 = idx + ctas;
            const std::size_t gr0 = static_cast<std::size_t>(my_begin + i0 / static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr1 = static_cast<std::size_t>(my_begin + i1 / static_cast<std::uint32_t>(ChunksPerRow));
            const int d0 = static_cast<int>(i0 % static_cast<std::uint32_t>(ChunksPerRow)) * ChunkDims + warp * 256;
            const int d1 = static_cast<int>(i1 % static_cast<std::uint32_t>(ChunksPerRow)) * ChunkDims + warp * 256;
            const float4 a0 = xchg::multimem_sum_f32_4(mc_in + (gr0 * kHidden + d0 + lane * 4) * sizeof(float));
            const float4 b0 = xchg::multimem_sum_f32_4(mc_in + (gr0 * kHidden + d0 + 128 + lane * 4) * sizeof(float));
            const float4 a1 = xchg::multimem_sum_f32_4(mc_in + (gr1 * kHidden + d1 + lane * 4) * sizeof(float));
            const float4 b1 = xchg::multimem_sum_f32_4(mc_in + (gr1 * kHidden + d1 + 128 + lane * 4) * sizeof(float));
            const uint4 p0 = pack_coalesced_f32x2_to_bf16_u4(a0, b0, lane);
            const uint4 p1 = pack_coalesced_f32x2_to_bf16_u4(a1, b1, lane);
            xchg::multimem_st_u4(mc_out + (gr0 * kHidden + d0 + lane * 8) * sizeof(Bf16Bits), p0);
            xchg::multimem_st_u4(mc_out + (gr1 * kHidden + d1 + lane * 8) * sizeof(Bf16Bits), p1);
        }
        if (idx < my_chunks) {
            const std::size_t gr0 =
                static_cast<std::size_t>(my_begin + idx / static_cast<std::uint32_t>(ChunksPerRow));
            const int d0 = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow)) * ChunkDims + warp * 256;
            const float4 a0 = xchg::multimem_sum_f32_4(mc_in + (gr0 * kHidden + d0 + lane * 4) * sizeof(float));
            const float4 b0 = xchg::multimem_sum_f32_4(mc_in + (gr0 * kHidden + d0 + 128 + lane * 4) * sizeof(float));
            const uint4 p0 = pack_coalesced_f32x2_to_bf16_u4(a0, b0, lane);
            xchg::multimem_st_u4(mc_out + (gr0 * kHidden + d0 + lane * 8) * sizeof(Bf16Bits), p0);
        }
    } else {
        std::uint32_t idx = slot;
        for (; idx + 3u * ctas < my_chunks; idx += 4u * ctas) {
            std::size_t off[4];
            uint4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const std::uint32_t iu = idx + static_cast<std::uint32_t>(u) * ctas;
                const std::size_t gr =
                    static_cast<std::size_t>(my_begin + iu / static_cast<std::uint32_t>(ChunksPerRow));
                const int dim = static_cast<int>(iu % static_cast<std::uint32_t>(ChunksPerRow)) * ChunkDims + tid_dim;
                off[u] = (gr * kHidden + dim) * sizeof(Bf16Bits);
                v[u] = xchg::multimem_sum_bf16_8(mc_in + off[u]);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                xchg::multimem_st_u4(mc_out + off[u], v[u]);
            }
        }
        for (; idx < my_chunks; idx += ctas) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + idx / static_cast<std::uint32_t>(ChunksPerRow));
            const int dim = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow)) * ChunkDims + tid_dim;
            const std::size_t off = (gr * kHidden + dim) * sizeof(Bf16Bits);
            xchg::multimem_st_u4(mc_out + off, xchg::multimem_sum_bf16_8(mc_in + off));
        }
    }

    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, bool XIsF32>
__global__ void __launch_bounds__(kExchangeThreads)
    exchange_lamport_ar_kernel(const __grid_constant__ PartialSource s, const void* x_partial, std::uint32_t rows) {
    pdl_wait();
    pdl_trigger();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    xchg::rank_handshake<Tp>(s, static_cast<int>(threadIdx.x), e);
    __syncthreads();

    const int group = static_cast<int>(blockIdx.x);
    const std::uint32_t rb = blockIdx.y;
    const std::uint32_t row_blocks = gridDim.y;
    const std::uint32_t ctas = row_blocks * kExchangeGroups;
    const int dim = group * 1024 + static_cast<int>(threadIdx.x) * 8;
    unsigned char* ag_dst = ag_target(s, s.rank, e);

    for (std::uint32_t r = rb; r < rows; r += row_blocks) {
        float y[8];
        if constexpr (XIsF32) {
            const std::size_t off0 = (static_cast<std::size_t>(r) * kHidden + dim) * sizeof(float);
            const std::size_t off1 = off0 + 16u;
            const uint4 own0 = load_nc_u4(static_cast<const unsigned char*>(x_partial) + off0);
            const uint4 own1 = load_nc_u4(static_cast<const unsigned char*>(x_partial) + off1);
            const uint4 enc0 = xchg::lamport_encode_f32(own0);
            const uint4 enc1 = xchg::lamport_encode_f32(own1);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* dst = lamp_slot(s, q, s.rank, e);
                xchg::st_relaxed_sys_u4(dst + off0, enc0);
                xchg::st_relaxed_sys_u4(dst + off1, enc1);
            }
            uint4 w0[Tp], w1[Tp];
            bool got[Tp];
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                got[q] = (q == s.rank);
                w0[q] = own0;
                w1[q] = own1;
            }
            xchg::SpinWatch watch;
            bool done = false;
#pragma unroll 1
            for (int attempt = 0; attempt < kUnwatchedPolls; ++attempt) {
                done = true;
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (got[q]) continue;
                    const unsigned char* src = lamp_slot(s, s.rank, q, e);
                    const uint4 s0 = xchg::ld_relaxed_sys_u4(src + off0);
                    const uint4 s1 = xchg::ld_relaxed_sys_u4(src + off1);
                    if (xchg::lamport_ready_u4(s0) && xchg::lamport_ready_u4(s1)) {
                        w0[q] = s0;
                        w1[q] = s1;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (done) break;
            }
            while (!done) {
                done = true;
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (got[q]) continue;
                    const unsigned char* src = lamp_slot(s, s.rank, q, e);
                    const uint4 s0 = xchg::ld_relaxed_sys_u4(src + off0);
                    const uint4 s1 = xchg::ld_relaxed_sys_u4(src + off1);
                    if (xchg::lamport_ready_u4(s0) && xchg::lamport_ready_u4(s1)) {
                        w0[q] = s0;
                        w1[q] = s1;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitLamport>(watch, s, e, r, dim, got);
            }
            const uint4 empty =
                make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != s.rank) {
                    unsigned char* dst = lamp_slot(s, s.rank, q, e);
                    *reinterpret_cast<uint4*>(dst + off0) = empty;
                    *reinterpret_cast<uint4*>(dst + off1) = empty;
                }
            }
            float vals[Tp][8];
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                vals[q][0] = __uint_as_float(w0[q].x);
                vals[q][1] = __uint_as_float(w0[q].y);
                vals[q][2] = __uint_as_float(w0[q].z);
                vals[q][3] = __uint_as_float(w0[q].w);
                vals[q][4] = __uint_as_float(w1[q].x);
                vals[q][5] = __uint_as_float(w1[q].y);
                vals[q][6] = __uint_as_float(w1[q].z);
                vals[q][7] = __uint_as_float(w1[q].w);
            }
            xchg::rank_order_sum_8<Tp>(vals, y);
        } else {
            const std::size_t in_off = (static_cast<std::size_t>(r) * kHidden + dim) * sizeof(Bf16Bits);
            const std::size_t box_off = (static_cast<std::size_t>(r) * kHidden + dim) * sizeof(float);
            const uint4 own = load_nc_u4(static_cast<const unsigned char*>(x_partial) + in_off);
            const uint4 enc = xchg::lamport_encode_bf16_u4(own);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                xchg::st_relaxed_sys_u4(lamp_slot(s, q, s.rank, e) + box_off, enc);
            }
            uint4 w[Tp];
            bool got[Tp];
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                got[q] = (q == s.rank);
                w[q] = own;
            }
            xchg::SpinWatch watch;
            bool done = false;
#pragma unroll 1
            for (int attempt = 0; attempt < kUnwatchedPolls; ++attempt) {
                done = true;
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (got[q]) continue;
                    const uint4 seen = xchg::ld_relaxed_sys_u4(lamp_slot(s, s.rank, q, e) + box_off);
                    if (xchg::lamport_ready_u4(seen)) {
                        w[q] = seen;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (done) break;
            }
            while (!done) {
                done = true;
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (got[q]) continue;
                    const uint4 seen = xchg::ld_relaxed_sys_u4(lamp_slot(s, s.rank, q, e) + box_off);
                    if (xchg::lamport_ready_u4(seen)) {
                        w[q] = seen;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitLamport>(watch, s, e, r, dim, got);
            }
            const uint4 empty =
                make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != s.rank) *reinterpret_cast<uint4*>(lamp_slot(s, s.rank, q, e) + box_off) = empty;
            }
            float vals[Tp][8];
#pragma unroll
            for (int q = 0; q < Tp; ++q) unpack_bf16_8(w[q], vals[q]);
            xchg::rank_order_sum_8<Tp>(vals, y);
        }
        *reinterpret_cast<uint4*>(ag_dst + (static_cast<std::size_t>(r) * kHidden + dim) * sizeof(Bf16Bits)) =
            pack_bf16_8(y);
    }

    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
}

template <int Tp, bool XIsF32>
__global__ void __launch_bounds__(kExchangeThreads)
    exchange_pull_ar_kernel(const __grid_constant__ PartialSource s, const void* x_partial, std::uint32_t rows) {
    pdl_wait();
    pdl_trigger();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const int group = static_cast<int>(blockIdx.x);
    const std::uint32_t rb = blockIdx.y;
    const std::uint32_t row_blocks = gridDim.y;
    const std::uint32_t slot = rb * kExchangeGroups + static_cast<std::uint32_t>(group);
    const std::uint32_t ctas = row_blocks * kExchangeGroups;
    const int dim = group * 1024 + static_cast<int>(threadIdx.x) * 8;

    unsigned char* my_partial = partial_target(s, s.rank, e);
    for (std::uint32_t r = rb; r < rows; r += row_blocks) {
        if constexpr (XIsF32) {
            const std::size_t off = (static_cast<std::size_t>(r) * kHidden + dim) * sizeof(float);
            *reinterpret_cast<uint4*>(my_partial + off) =
                load_nc_u4(static_cast<const unsigned char*>(x_partial) + off);
            *reinterpret_cast<uint4*>(my_partial + off + 16u) =
                load_nc_u4(static_cast<const unsigned char*>(x_partial) + off + 16u);
        } else {
            const std::size_t off = (static_cast<std::size_t>(r) * kHidden + dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(my_partial + off) =
                load_nc_u4(static_cast<const unsigned char*>(x_partial) + off);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    unsigned char* ag_dst = ag_target(s, s.rank, e);
    for (std::uint32_t r = rb; r < rows; r += row_blocks) {
        float vals[Tp][8];
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if constexpr (XIsF32) {
                const std::size_t off = (static_cast<std::size_t>(r) * kHidden + dim) * sizeof(float);
                const unsigned char* src = partial_target(s, q, e) + off;
                const uint4 w0 = xchg::ld_cg_u4(src);
                const uint4 w1 = xchg::ld_cg_u4(src + 16u);
                vals[q][0] = __uint_as_float(w0.x);
                vals[q][1] = __uint_as_float(w0.y);
                vals[q][2] = __uint_as_float(w0.z);
                vals[q][3] = __uint_as_float(w0.w);
                vals[q][4] = __uint_as_float(w1.x);
                vals[q][5] = __uint_as_float(w1.y);
                vals[q][6] = __uint_as_float(w1.z);
                vals[q][7] = __uint_as_float(w1.w);
            } else {
                const std::size_t off = (static_cast<std::size_t>(r) * kHidden + dim) * sizeof(Bf16Bits);
                const uint4 w = xchg::ld_cg_u4(partial_target(s, q, e) + off);
                unpack_bf16_8(w, vals[q]);
            }
        }
        float y[8];
        xchg::rank_order_sum_8<Tp>(vals, y);
        *reinterpret_cast<uint4*>(ag_dst + (static_cast<std::size_t>(r) * kHidden + dim) * sizeof(Bf16Bits)) =
            pack_bf16_8(y);
    }

    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + ctas, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + ctas, e);
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
}

// Fused MoE Combine + Two-Step P2P Exchange AR (for T > oneshot_max_rows, broad-batch T=65..640+).
template <int Tp, int ChunksPerRow, int K>
__global__ void __launch_bounds__(ArChunkTraits<ChunksPerRow>::kThreads)
    exchange_two_step_p2p_ar_combine_kernel(const __grid_constant__ PartialSource s,
                                            const __grid_constant__ MhcCombineParams combine,
                                            std::uint32_t rows) {
    constexpr int ChunkDims = ArChunkTraits<ChunksPerRow>::kChunkDims;
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);

    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    // Phase 1: Combine slots_fp32 + shared_out directly into peer rs_inbox (zero intermediate HBM!).
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(dst_base + dst_off) = combine_slots_to_bf16_u4<K>(combine, gr, dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    // Phase 2: Combine own shard + sum peer rs_inbox in rank order -> AG broadcast.
    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const std::uint32_t my_chunks = my_count * static_cast<std::uint32_t>(ChunksPerRow);

    for (std::uint32_t idx = slot; idx < my_chunks; idx += ctas) {
        const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
        const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
        const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
        const int dim = ch * ChunkDims + tid_dim;
        std::uint32_t order = 0u;
        if (lane == 0) order = combine_row_order_masked<K>(combine.topk_ids + gr * K);
        order = __shfl_sync(kFullMask, order, 0);
        float vals[Tp][8];
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            uint4 w;
            if (q == s.rank) {
                w = combine_slots_to_bf16_u4<K>(combine, gr, dim, order);
            } else {
                const std::size_t off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(Bf16Bits);
                w = load_cg_u4_pipe(rs_slot(s, s.rank, q, e) + off);
            }
            unpack_bf16_8(w, vals[q]);
        }
        float y[8];
        xchg::rank_order_sum_8<Tp>(vals, y);
        const uint4 packed = pack_bf16_8(y);
        const std::size_t ag_off = (gr * kHidden + dim) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 0; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = packed;
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

// Fused MoE Combine + Two-Step Pure NVLS AR (TP8 T=25..384): combines directly into unicast[e & 1].
template <int Tp, int ChunksPerRow, int K>
__global__ void __launch_bounds__(ArChunkTraits<ChunksPerRow>::kThreads)
    exchange_two_step_nvls_ar_combine_kernel(const __grid_constant__ PartialSource s,
                                             const __grid_constant__ MhcCombineParams combine,
                                             std::uint32_t rows) {
    constexpr int ChunkDims = ArChunkTraits<ChunksPerRow>::kChunkDims;
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);

    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t off = (gr * kHidden + dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(my_uc + off) = combine_slots_to_bf16_u4<K>(combine, gr, dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const std::uint32_t my_chunks = my_count * static_cast<std::uint32_t>(ChunksPerRow);

    std::uint32_t idx = slot;
    for (; idx + 3u * ctas < my_chunks; idx += 4u * ctas) {
        std::size_t off[4];
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const std::uint32_t iu = idx + static_cast<std::uint32_t>(u) * ctas;
            const std::size_t gr =
                static_cast<std::size_t>(my_begin + iu / static_cast<std::uint32_t>(ChunksPerRow));
            const int dim = static_cast<int>(iu % static_cast<std::uint32_t>(ChunksPerRow)) * ChunkDims + tid_dim;
            off[u] = (gr * kHidden + dim) * sizeof(Bf16Bits);
            v[u] = xchg::multimem_sum_bf16_8(mc_in + off[u]);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            xchg::multimem_st_u4(mc_out + off[u], v[u]);
        }
    }
    for (; idx < my_chunks; idx += ctas) {
        const std::size_t gr = static_cast<std::size_t>(my_begin + idx / static_cast<std::uint32_t>(ChunksPerRow));
        const int dim = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow)) * ChunkDims + tid_dim;
        const std::size_t off = (gr * kHidden + dim) * sizeof(Bf16Bits);
        xchg::multimem_st_u4(mc_out + off, xchg::multimem_sum_bf16_8(mc_in + off));
    }

    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

// ============================================================================
// Fused Two-Step P2P Exchange + Post-Pre-Norm & Final-Collapse Kernels
// ============================================================================
// Eliminates the separate mhc_post_pre_norm / mhc_final_collapse kernel launch,
// skips local ag_buf write+read for own 1/Tp shard (in-register overlap with
// NVLink AG + publish/await RTT!), and reads peer shards immediately from
// L2-hot ag_buf right after per-slot await_slot returns.

template <bool StreamStore = false, bool HasAux = false, bool WriteFp8 = false, bool LoadYFromAg = false>
__device__ __forceinline__ void fused_post_pre_norm_row_320(const MhcPostPreParams& p, bool weight_is_f32,
                                                            std::size_t gr, uint4 y_u4_0, uint4 y_u4_1, int lane,
                                                            int warp, float (&s_warps)[10],
                                                            const unsigned char* ag_base = nullptr) {
    float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
    load_row_mix_coeffs_pipe(p, gr, post_c, comb_c, pre_c);

    const Bf16Bits* r_in_row = p.residual_in + gr * kFlat;
    Bf16Bits* r_out_row = p.residual_out + gr * kFlat;

    uint4 x_col_reg0{}, x_col_reg1{};
    float sq = 0.0f;
    if constexpr (LoadYFromAg) {
#pragma unroll 1
        for (int t = 0; t < 2; ++t) {
            const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
            const uint4 y_u4 = load_cg_u4_pipe(ag_base + (gr * kHidden + dim) * sizeof(Bf16Bits));
            maybe_store_reduced_y_u4(p, gr, dim, y_u4);
            const uint4 r0 = load_noalloc_u4_pipe(r_in_row + dim);
            const uint4 r1 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(1) * kHidden + dim);
            const uint4 r2 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(2) * kHidden + dim);
            const uint4 r3 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(3) * kHidden + dim);
            const std::uint32_t yw[4] = {y_u4.x, y_u4.y, y_u4.z, y_u4.w};
            const std::uint32_t rw[4][4] = {
                {r0.x, r0.y, r0.z, r0.w},
                {r1.x, r1.y, r1.z, r1.w},
                {r2.x, r2.y, r2.z, r2.w},
                {r3.x, r3.y, r3.z, r3.w},
            };
            float x_col[8];
            float aux01[HasAux ? 8 : 1];
            float aux23[HasAux ? 8 : 1];
#pragma unroll
            for (int k = 0; k < kStreams; ++k) {
                const float c0 = comb_c[0][k], c1 = comb_c[1][k], c2 = comb_c[2][k], c3 = comb_c[3][k];
                const float pk = post_c[k], prk = pre_c[k];
                std::uint32_t pw[4];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float a0 = __fmaf_rn(
                        c3, lo_bf16(rw[3][w]),
                        __fmaf_rn(c2, lo_bf16(rw[2][w]), __fmaf_rn(c1, lo_bf16(rw[1][w]), __fmul_rn(c0, lo_bf16(rw[0][w])))));
                    const float a1 = __fmaf_rn(
                        c3, hi_bf16(rw[3][w]),
                        __fmaf_rn(c2, hi_bf16(rw[2][w]), __fmaf_rn(c1, hi_bf16(rw[1][w]), __fmul_rn(c0, hi_bf16(rw[0][w])))));
                    const float nv0 = round_bf16(__fmaf_rn(pk, lo_bf16(yw[w]), a0));
                    const float nv1 = round_bf16(__fmaf_rn(pk, hi_bf16(yw[w]), a1));
                    pw[w] = pack_bf16(nv0, nv1);
                    const int d0 = w * 2, d1 = w * 2 + 1;
                    x_col[d0] = (k == 0) ? __fmul_rn(prk, nv0) : __fmaf_rn(prk, nv0, x_col[d0]);
                    x_col[d1] = (k == 0) ? __fmul_rn(prk, nv1) : __fmaf_rn(prk, nv1, x_col[d1]);
                    if constexpr (HasAux) {
                        if (k == 0) {
                            aux01[d0] = nv0;
                            aux01[d1] = nv1;
                        } else if (k == 1) {
                            aux01[d0] = __fadd_rn(aux01[d0], nv0);
                            aux01[d1] = __fadd_rn(aux01[d1], nv1);
                        } else if (k == 2) {
                            aux23[d0] = nv0;
                            aux23[d1] = nv1;
                        } else {
                            aux23[d0] = __fadd_rn(aux23[d0], nv0);
                            aux23[d1] = __fadd_rn(aux23[d1], nv1);
                        }
                    }
                }
                if (!p.norm_only) {
                    const uint4 packed = make_uint4(pw[0], pw[1], pw[2], pw[3]);
                    store_cs_u4(r_out_row + static_cast<std::size_t>(k) * kHidden + dim, packed);
                }
            }
            if constexpr (HasAux) {
                float m[8];
#pragma unroll
                for (int d = 0; d < 8; ++d) m[d] = __fmul_rn(__fadd_rn(aux01[d], aux23[d]), 0.25f);
                store_u4(p.aux_out + gr * p.aux_row_stride + dim, pack_bf16_8(m));
            }
#pragma unroll
            for (int d = 0; d < 8; ++d) x_col[d] = round_bf16(x_col[d]);
            sq = __fadd_rn(sq, sq_sum_8(x_col));
            if (t == 0)
                x_col_reg0 = pack_bf16_8(x_col);
            else
                x_col_reg1 = pack_bf16_8(x_col);
        }
    } else {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
            const uint4 y_u4 = (t == 0) ? y_u4_0 : y_u4_1;
            maybe_store_reduced_y_u4(p, gr, dim, y_u4);
        const uint4 r0 = load_noalloc_u4_pipe(r_in_row + dim);
        const uint4 r1 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(1) * kHidden + dim);
        const uint4 r2 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(2) * kHidden + dim);
        const uint4 r3 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(3) * kHidden + dim);
        const std::uint32_t yw[4] = {y_u4.x, y_u4.y, y_u4.z, y_u4.w};
        const std::uint32_t rw[4][4] = {
            {r0.x, r0.y, r0.z, r0.w},
            {r1.x, r1.y, r1.z, r1.w},
            {r2.x, r2.y, r2.z, r2.w},
            {r3.x, r3.y, r3.z, r3.w},
        };
        float x_col[8];
        float aux01[HasAux ? 8 : 1];
        float aux23[HasAux ? 8 : 1];
#pragma unroll
        for (int k = 0; k < kStreams; ++k) {
            const float c0 = comb_c[0][k], c1 = comb_c[1][k], c2 = comb_c[2][k], c3 = comb_c[3][k];
            const float pk = post_c[k], prk = pre_c[k];
            std::uint32_t pw[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float a0 = __fmaf_rn(
                    c3, lo_bf16(rw[3][w]),
                    __fmaf_rn(c2, lo_bf16(rw[2][w]), __fmaf_rn(c1, lo_bf16(rw[1][w]), __fmul_rn(c0, lo_bf16(rw[0][w])))));
                const float a1 = __fmaf_rn(
                    c3, hi_bf16(rw[3][w]),
                    __fmaf_rn(c2, hi_bf16(rw[2][w]), __fmaf_rn(c1, hi_bf16(rw[1][w]), __fmul_rn(c0, hi_bf16(rw[0][w])))));
                const float nv0 = round_bf16(__fmaf_rn(pk, lo_bf16(yw[w]), a0));
                const float nv1 = round_bf16(__fmaf_rn(pk, hi_bf16(yw[w]), a1));
                pw[w] = pack_bf16(nv0, nv1);
                const int d0 = w * 2, d1 = w * 2 + 1;
                x_col[d0] = (k == 0) ? __fmul_rn(prk, nv0) : __fmaf_rn(prk, nv0, x_col[d0]);
                x_col[d1] = (k == 0) ? __fmul_rn(prk, nv1) : __fmaf_rn(prk, nv1, x_col[d1]);
                if constexpr (HasAux) {
                    if (k == 0) {
                        aux01[d0] = nv0;
                        aux01[d1] = nv1;
                    } else if (k == 1) {
                        aux01[d0] = __fadd_rn(aux01[d0], nv0);
                        aux01[d1] = __fadd_rn(aux01[d1], nv1);
                    } else if (k == 2) {
                        aux23[d0] = nv0;
                        aux23[d1] = nv1;
                    } else {
                        aux23[d0] = __fadd_rn(aux23[d0], nv0);
                        aux23[d1] = __fadd_rn(aux23[d1], nv1);
                    }
                }
            }
            if (!p.norm_only) {
                const uint4 packed = make_uint4(pw[0], pw[1], pw[2], pw[3]);
                store_cs_u4(r_out_row + static_cast<std::size_t>(k) * kHidden + dim, packed);
            }
        }
        if constexpr (HasAux) {
            float m[8];
#pragma unroll
            for (int d = 0; d < 8; ++d) m[d] = __fmul_rn(__fadd_rn(aux01[d], aux23[d]), 0.25f);
            store_u4(p.aux_out + gr * p.aux_row_stride + dim, pack_bf16_8(m));
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) x_col[d] = round_bf16(x_col[d]);
        sq = __fadd_rn(sq, sq_sum_8(x_col));
        if (t == 0)
            x_col_reg0 = pack_bf16_8(x_col);
        else
            x_col_reg1 = pack_bf16_8(x_col);
        }
    }

    sq = warp_sum(sq);
    __syncthreads();
    if (lane == 0) s_warps[warp] = sq;
    __syncthreads();
    const float total_sq = warp_sum(lane < 10 ? s_warps[lane] : 0.0f);
    const float rstd = rsqrtf(__fdiv_rn(total_sq, static_cast<float>(kHidden)) + p.hp.norm_eps);

    Bf16Bits* out_row = p.normed_out + gr * kHidden;
    if constexpr (WriteFp8 || LoadYFromAg) {
        float tok_amax = 0.0f;
#pragma unroll 1
        for (int t = 0; t < 2; ++t) {
            const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
            float x_col[8], nw[8];
            unpack_bf16_8(t == 0 ? x_col_reg0 : x_col_reg1, x_col);
            if (weight_is_f32) {
                load_weight_8_pipe<float>(p.norm_weight, dim, nw);
            } else {
                load_weight_8_pipe<Bf16Bits>(p.norm_weight, dim, nw);
            }
            rms_norm_8(x_col, nw, rstd, x_col);
            if constexpr (WriteFp8) {
                const uint4 n_raw = pack_bf16_8(x_col);
                if (!p.skip_bf16_normed) {
                    if constexpr (StreamStore) {
                        store_cs_u4(out_row + dim, n_raw);
                    } else {
                        store_u4(out_row + dim, n_raw);
                    }
                }
                if (p.fp8_out != nullptr) {
                    quant_store_fp8_128_8<StreamStore>(x_col, p.fp8_out, p.fp8_scale_out, gr, dim, p.fp8_t_aligned);
                }
                if (p.fp8_tok_out != nullptr) {
                    if (t == 0)
                        x_col_reg0 = n_raw;
                    else
                        x_col_reg1 = n_raw;
                    tok_amax = fmaxf(tok_amax, amax_8(x_col));
                }
            } else {
                if constexpr (StreamStore) {
                    store_cs_u4(out_row + dim, pack_bf16_8(x_col));
                } else {
                    store_u4(out_row + dim, pack_bf16_8(x_col));
                }
            }
        }
        if constexpr (WriteFp8) {
            if (p.fp8_tok_out != nullptr) {
                tok_amax = warp_max(tok_amax);
                __syncthreads();
                if (lane == 0) s_warps[warp] = tok_amax;
                __syncthreads();
                const float row_amax = warp_max(lane < 10 ? s_warps[lane] : 0.0f);
                __syncthreads();
                if (threadIdx.x == 0) {
                    p.fp8_tok_scale_out[gr] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
                }
#pragma unroll 1
                for (int t = 0; t < 2; ++t) {
                    const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
                    float normed[8];
                    unpack_bf16_8(t == 0 ? x_col_reg0 : x_col_reg1, normed);
                    quant_store_fp8_tok_8<StreamStore>(normed, row_amax, p.fp8_tok_out, gr, dim);
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
            float x_col[8], nw[8], normed[8];
            unpack_bf16_8(t == 0 ? x_col_reg0 : x_col_reg1, x_col);
            if (weight_is_f32) {
                load_weight_8_pipe<float>(p.norm_weight, dim, nw);
            } else {
                load_weight_8_pipe<Bf16Bits>(p.norm_weight, dim, nw);
            }
            rms_norm_8(x_col, nw, rstd, normed);
            if constexpr (StreamStore) {
                store_cs_u4(out_row + dim, pack_bf16_8(normed));
            } else {
                store_u4(out_row + dim, pack_bf16_8(normed));
            }
        }
    }
}

template <bool LoadYFromAg = false>
__device__ __forceinline__ void fused_post_pre_norm_row_320_engram(const MhcPostPreParams& p, bool weight_is_f32,
                                                                   std::size_t gr, uint4 y_u4_0, uint4 y_u4_1,
                                                                   int lane, int warp, float (&s_warps)[10],
                                                                   float (&s_eng)[10][12],
                                                                   const unsigned char* ag_base = nullptr) {
    float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
    load_row_mix_coeffs_pipe(p, gr, post_c, comb_c, pre_c);

    const Bf16Bits* r_in_row = p.residual_in + gr * kFlat;
    Bf16Bits* r_out_row = p.residual_out + gr * kFlat;
    const Bf16Bits* kv_row = p.engram_kv + gr * kEngramKv;

    float stats[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) stats[k] = 0.0f;

#pragma unroll 1
    for (int t = 0; t < 2; ++t) {
        const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
        const uint4 y_u4 = LoadYFromAg ? load_cg_u4_pipe(ag_base + (gr * kHidden + dim) * sizeof(Bf16Bits))
                                       : ((t == 0) ? y_u4_0 : y_u4_1);
        float y[8];
        unpack_bf16_8(y_u4, y);
        float r_in[kStreams][8], prev_post[kStreams][8];
        load_residual_8_noalloc_pipe(r_in_row, dim, r_in);
        hc_post_8(y, r_in, post_c, comb_c, prev_post);
        store_residual_8(r_out_row, dim, prev_post);
        if (p.aux_out != nullptr) {
            store_u4(p.aux_out + gr * p.aux_row_stride + dim, stream_mean_8(prev_post));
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
    __syncthreads();
    if (lane < 12) s_eng[warp][lane] = w_stat;
    __syncthreads();
    const bool masked_zero = (p.engram_mask != nullptr && p.engram_mask[gr] == 0);
    float eng_gate[kStreams];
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

    uint4 x_col_reg0{}, x_col_reg1{};
    float sq = 0.0f;
#pragma unroll 1
    for (int t = 0; t < 2; ++t) {
        const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
        float staged[kStreams][8], val[8], next[kStreams][8];
        load_residual_8_noalloc_pipe(r_out_row, dim, staged);
        unpack_bf16_8(load_nc_u4_pipe(kv_row + static_cast<std::size_t>(kStreams) * kHidden + dim), val);
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                next[j][d] = round_bf16(__fmaf_rn(eng_gate[j], val[d], staged[j][d]));
            }
        }
        store_residual_8(r_out_row, dim, next);
        float x_col[8];
        hc_pre_8(next, pre_c, x_col);
        sq = __fadd_rn(sq, sq_sum_8(x_col));
        if (t == 0)
            x_col_reg0 = pack_bf16_8(x_col);
        else
            x_col_reg1 = pack_bf16_8(x_col);
    }

    sq = warp_sum(sq);
    __syncthreads();
    if (lane == 0) s_warps[warp] = sq;
    __syncthreads();
    const float total_sq = warp_sum(lane < 10 ? s_warps[lane] : 0.0f);
    const float rstd = rsqrtf(__fdiv_rn(total_sq, static_cast<float>(kHidden)) + p.hp.norm_eps);

    Bf16Bits* out_row = p.normed_out + gr * kHidden;
    float tok_amax = 0.0f;
#pragma unroll 1
    for (int t = 0; t < 2; ++t) {
        const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
        float x_col[8], nw[8];
        unpack_bf16_8(t == 0 ? x_col_reg0 : x_col_reg1, x_col);
        if (weight_is_f32) {
            load_weight_8_pipe<float>(p.norm_weight, dim, nw);
        } else {
            load_weight_8_pipe<Bf16Bits>(p.norm_weight, dim, nw);
        }
        rms_norm_8(x_col, nw, rstd, x_col);
        const uint4 n_raw = pack_bf16_8(x_col);
        if (!p.skip_bf16_normed) {
            store_u4(out_row + dim, n_raw);
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8<false>(x_col, p.fp8_out, p.fp8_scale_out, gr, dim, p.fp8_t_aligned);
        }
        if (p.fp8_tok_out != nullptr) {
            if (t == 0)
                x_col_reg0 = n_raw;
            else
                x_col_reg1 = n_raw;
            tok_amax = fmaxf(tok_amax, amax_8(x_col));
        }
    }
    if (p.fp8_tok_out != nullptr) {
        tok_amax = warp_max(tok_amax);
        __syncthreads();
        if (lane == 0) s_warps[warp] = tok_amax;
        __syncthreads();
        const float row_amax = warp_max(lane < 10 ? s_warps[lane] : 0.0f);
        __syncthreads();
        if (threadIdx.x == 0) {
            p.fp8_tok_scale_out[gr] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
        }
#pragma unroll 1
        for (int t = 0; t < 2; ++t) {
            const int dim = t * 2560 + static_cast<int>(threadIdx.x) * 8;
            float normed[8];
            unpack_bf16_8(t == 0 ? x_col_reg0 : x_col_reg1, normed);
            quant_store_fp8_tok_8<false>(normed, row_amax, p.fp8_tok_out, gr, dim);
        }
    }
}

// Bit-exact rank-order FP32 accumulation of Tp packed BF16x8 vectors without local-memory array indexing.
template <int Tp>
__device__ __forceinline__ uint4 rank_order_pack_u4_8_own(const uint4 (&peer_w)[Tp], uint4 own_w, int rank) {
    float y[8];
#pragma unroll
    for (int q = 0; q < Tp; ++q) {
        const uint4 wq = (q == rank) ? own_w : peer_w[q];
        if (q == 0) {
            unpack_bf16_8(wq, y);
        } else {
            float tmp[8];
            unpack_bf16_8(wq, tmp);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                y[d] = __fadd_rn(y[d], tmp[d]);
            }
        }
    }
    return pack_bf16_8(y);
}

template <int Tp, bool XIsF32>
__device__ __forceinline__ uint4 reduce_own_tile(const PartialSource& s, const void* x_partial, std::uint32_t e,
                                                 std::size_t gr, std::uint32_t lr, int dim) {
    if constexpr (XIsF32) {
        float y[8];
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            uint4 w0, w1;
            if (q == s.rank) {
                const std::size_t off = (gr * kHidden + dim) * sizeof(float);
                w0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off);
                w1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + off + 16u);
            } else {
                const std::size_t off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(float);
                const unsigned char* src = rs_slot(s, s.rank, q, e) + off;
                w0 = load_cg_u4_pipe(src);
                w1 = load_cg_u4_pipe(src + 16u);
            }
            const float f[8] = {
                __uint_as_float(w0.x), __uint_as_float(w0.y), __uint_as_float(w0.z), __uint_as_float(w0.w),
                __uint_as_float(w1.x), __uint_as_float(w1.y), __uint_as_float(w1.z), __uint_as_float(w1.w),
            };
            if (q == 0) {
#pragma unroll
                for (int d = 0; d < 8; ++d) y[d] = f[d];
            } else {
#pragma unroll
                for (int d = 0; d < 8; ++d) y[d] = __fadd_rn(y[d], f[d]);
            }
        }
        return pack_bf16_8(y);
    } else {
        uint4 w[Tp];
        const std::size_t x_off = (gr * kHidden + dim) * sizeof(Bf16Bits);
        const std::size_t r_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(Bf16Bits);
        const uint4 own = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + x_off);
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            w[q] = (q == s.rank) ? own : load_cg_u4_pipe(rs_slot(s, s.rank, q, e) + r_off);
        }
        return rank_order_pack_u4_8_own<Tp>(w, own, s.rank);
    }
}

template <int Tp, int K, bool SplitRegs = false>
__device__ __forceinline__ uint4 reduce_own_combine_tile(const PartialSource& s, const MhcCombineParams& combine,
                                                         std::uint32_t e, std::size_t gr, std::uint32_t lr, int dim,
                                                         std::uint32_t order) {
    const uint4 own = combine_slots_to_bf16_u4<K, SplitRegs>(combine, gr, dim, order);
    uint4 peer_w[Tp];
    const std::size_t r_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(Bf16Bits);
#pragma unroll
    for (int q = 0; q < Tp; ++q) {
        if (q != s.rank) {
            peer_w[q] = load_cg_u4_pipe(rs_slot(s, s.rank, q, e) + r_off);
        } else {
            peer_w[q] = own;
        }
    }
    return rank_order_pack_u4_8_own<Tp>(peer_w, own, s.rank);
}

// Issues all Tp x 2 tile loads up front on TP4 (or 1 tile at a time on TP8 for 0 spills),
// then accumulates in strict rank order without holding float[Tp][8] live.
template <int Tp, bool XIsF32>
__device__ __forceinline__ void reduce_own_two_tiles(const PartialSource& s, const void* x_partial, std::uint32_t e,
                                                     std::size_t gr, std::uint32_t lr, int tid_dim, uint4& out0,
                                                     uint4& out1) {
    if constexpr (XIsF32 || Tp > 4) {
        out0 = reduce_own_tile<Tp, XIsF32>(s, x_partial, e, gr, lr, tid_dim);
        out1 = reduce_own_tile<Tp, XIsF32>(s, x_partial, e, gr, lr, 2560 + tid_dim);
    } else {
        uint4 w0[Tp], w1[Tp];
        const std::size_t x_off0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
        const std::size_t x_off1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
        const std::size_t r_off0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
        const std::size_t r_off1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
        const uint4 own0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + x_off0);
        const uint4 own1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(x_partial) + x_off1);
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if (q == s.rank) {
                w0[q] = own0;
                w1[q] = own1;
            } else {
                const unsigned char* src = rs_slot(s, s.rank, q, e);
                w0[q] = load_cg_u4_pipe(src + r_off0);
                w1[q] = load_cg_u4_pipe(src + r_off1);
            }
        }
        out0 = rank_order_pack_u4_8_own<Tp>(w0, own0, s.rank);
        out1 = rank_order_pack_u4_8_own<Tp>(w1, own1, s.rank);
    }
}

template <int Tp, int K>
__device__ __forceinline__ void reduce_own_combine_two_tiles(const PartialSource& s, const MhcCombineParams& combine,
                                                             std::uint32_t e, std::size_t gr, std::uint32_t lr,
                                                             int tid_dim, std::uint32_t order, uint4& out0,
                                                             uint4& out1) {
    out0 = reduce_own_combine_tile<Tp, K, true>(s, combine, e, gr, lr, tid_dim, order);
    out1 = reduce_own_combine_tile<Tp, K, true>(s, combine, e, gr, lr, 2560 + tid_dim, order);
}

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_post_pre_kernel(const __grid_constant__ PartialSource s,
                                          const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    // Phase 1: Staggered-ring RS push (2 tiles/row = 5120 dims) into peers' rs_inbox.
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            if constexpr (XIsF32) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int dim = t * 2560 + tid_dim;
                    const std::size_t src_off = (gr * kHidden + dim) * sizeof(float);
                    const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(float);
                    const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                    const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off + 16u);
                    *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                    *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
                }
            } else {
                const std::size_t src0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t src1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src0);
                const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src1);
                *reinterpret_cast<uint4*>(dst_base + dst0) = v0;
                *reinterpret_cast<uint4*>(dst_base + dst1) = v1;
            }
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    // Phase 2: Reduce own shard -> AG push to peers (q != rank) -> overlap own-shard post_pre_norm!
    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const bool has_own = (slot < my_count);
    const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;

    uint4 y_last0{}, y_last1{};
    if (has_own) {
        for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            uint4 y0, y1;
            reduce_own_two_tiles<Tp, XIsF32>(s, p.x, e, gr, lr, tid_dim, y0, y1);
            const std::size_t ag0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y1;
            }
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
        }
        // Final own row: push AG to peers FIRST, then publish_slot immediately, then overlap post_pre with await_slot!
        const std::size_t gr_last = static_cast<std::size_t>(my_begin + lr_last);
        reduce_own_two_tiles<Tp, XIsF32>(s, p.x, e, gr_last, lr_last, tid_dim, y_last0, y_last1);
        const std::size_t ag0 = (gr_last * kHidden + tid_dim) * sizeof(Bf16Bits);
        const std::size_t ag1 = (gr_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            unsigned char* ag_q = ag_target(s, q, e);
            *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
            *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32, static_cast<std::size_t>(my_begin + lr_last), y_last0,
                                                             y_last1, lane, warp, s_warps);
    }
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();

    // Phase 3: Peer shards are now L2-hot in local ag_buf[rank][e & 1] -> post_pre_norm!
    const unsigned char* my_ag = ag_target(s, s.rank, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const uint4 y0 = load_cg_u4_pipe(my_ag + (gr * kHidden + tid_dim) * sizeof(Bf16Bits));
            const uint4 y1 = load_cg_u4_pipe(my_ag + (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int K, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_combine_post_pre_kernel(const __grid_constant__ PartialSource s,
                                                  const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    // Phase 1: Combine slots_fp32 + shared_out -> push 2 tiles/row directly into peers' rs_inbox!
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(dst_base + dst0) = combine_slots_to_bf16_u4<K, true>(p.combine, gr, tid_dim, order);
            *reinterpret_cast<uint4*>(dst_base + dst1) =
                combine_slots_to_bf16_u4<K, true>(p.combine, gr, 2560 + tid_dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    // Phase 2: Combine own shard + sum peer rs_inbox -> AG push to peers -> overlap own-shard post_pre_norm!
    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const bool has_own = (slot < my_count);
    const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;

    uint4 y_last0{}, y_last1{};
    if (has_own) {
        for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            uint4 y0, y1;
            reduce_own_combine_two_tiles<Tp, K>(s, p.combine, e, gr, lr, tid_dim, order, y0, y1);
            const std::size_t ag0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y1;
            }
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
        }
        const std::size_t gr_last = static_cast<std::size_t>(my_begin + lr_last);
        std::uint32_t order = 0u;
        if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr_last * K);
        order = __shfl_sync(kFullMask, order, 0);
        reduce_own_combine_two_tiles<Tp, K>(s, p.combine, e, gr_last, lr_last, tid_dim, order, y_last0, y_last1);
        const std::size_t ag0 = (gr_last * kHidden + tid_dim) * sizeof(Bf16Bits);
        const std::size_t ag1 = (gr_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            unsigned char* ag_q = ag_target(s, q, e);
            *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
            *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32, static_cast<std::size_t>(my_begin + lr_last), y_last0,
                                                             y_last1, lane, warp, s_warps);
    }
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();

    // Phase 3: Peer shards from L2-hot local ag_buf[rank][e & 1] -> post_pre_norm!
    const unsigned char* my_ag = ag_target(s, s.rank, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const uint4 y0 = load_cg_u4_pipe(my_ag + (gr * kHidden + tid_dim) * sizeof(Bf16Bits));
            const uint4 y1 = load_cg_u4_pipe(my_ag + (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

// ============================================================================
// High-Occupancy 2-Half-Row Fused Two-Step P2P + Post-Pre-Norm (+ FP8) Kernels
// ============================================================================
// Uses 2 CTAs per shard row (ctas = min(max_ar_ctas & ~1, 2 * shard_cap), up to
// 248 CTAs = 2 CTAs/SM on 132 SMs with 16-CTA headroom) so Phases 1 & 2
// run at full 2x NVLink CTA saturation (2560 dims/CTA), and Phase 3 runs full-row
// post_pre_norm (+ optional FP8 epilogue) at 2 CTAs/SM with 1 single inlined copy
// (zero register spills) and per-rank staggered await (own shard starts immediately
// while peers' NVLink AG is still in flight!).

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8 = false, int MinBlocksPerSm = 2>
__global__ void __launch_bounds__(320, MinBlocksPerSm)
    exchange_two_step_p2p_post_pre_ch2_kernel(const __grid_constant__ PartialSource s,
                                              const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;  // Strictly even (>= 2)
    const std::uint32_t num_pairs = ctas >> 1;
    const std::uint32_t pair = slot >> 1;
    const int half = static_cast<int>(slot & 1u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tid_dim = tid * 8;
    const int half_dim = half * 2560 + tid_dim;

    // Phase 1: Staggered-ring RS push (1 half-row = 2560 dims per CTA).
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t lr = pair; lr < q_count; lr += num_pairs) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            if constexpr (XIsF32) {
                const std::size_t src_off = (gr * kHidden + half_dim) * sizeof(float);
                const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + half_dim) * sizeof(float);
                const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off + 16u);
                *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
            } else {
                const std::size_t src_off = (gr * kHidden + half_dim) * sizeof(Bf16Bits);
                const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + half_dim) * sizeof(Bf16Bits);
                *reinterpret_cast<uint4*>(dst_base + dst_off) =
                    load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
            }
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    // Phase 2: Reduce own shard half-row -> AG push to all Tp ranks (including self L2-hot ag_buf).
    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    for (std::uint32_t lr = pair; lr < my_count; lr += num_pairs) {
        const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
        const uint4 y_half = reduce_own_tile<Tp, XIsF32>(s, p.x, e, gr, lr, half_dim);
        const std::size_t ag_off = (gr * kHidden + half_dim) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 0; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = y_half;
        }
    }
    __syncthreads();
    xchg::publish_slot_all_ranks<Tp>(s, tid, slot + kPhase2SlotOffset, e);

    // Phase 3: Even CTA processes steps [0..Tp/2-1] (starting with own shard q=rank with ~0 NVLink wait!),
    // Odd CTA processes steps [Tp/2..Tp-1]. Each rank q is awaited per-pair right before consumption.
    const unsigned char* my_ag = ag_target(s, s.rank, e);
    const std::uint32_t slot_even_p2 = (slot & ~1u) + kPhase2SlotOffset;
    const int step_begin = half * (Tp / 2);
    for (int i = 0; i < Tp / 2; ++i) {
        const int step = step_begin + i;
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        xchg::await_slot_pair_from_rank(s, tid, slot_even_p2, q, e);
        __syncthreads();
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = pair; lr < q_count; lr += num_pairs) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int K, bool HasAux, bool WriteFp8 = false, int MinBlocksPerSm = 2>
__global__ void __launch_bounds__(320, MinBlocksPerSm)
    exchange_two_step_p2p_combine_post_pre_ch2_kernel(const __grid_constant__ PartialSource s,
                                                      const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;  // Strictly even (>= 2)
    const std::uint32_t num_pairs = ctas >> 1;
    const std::uint32_t pair = slot >> 1;
    const int half = static_cast<int>(slot & 1u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tid_dim = tid * 8;
    const int half_dim = half * 2560 + tid_dim;

    // Phase 1: Combine slots_fp32 + shared_out -> RS push 1 half-row/CTA into peers' rs_inbox.
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t lr = pair; lr < q_count; lr += num_pairs) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + half_dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(dst_base + dst_off) =
                combine_slots_to_bf16_u4<K, true>(p.combine, gr, half_dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    // Phase 2: Combine own shard half-row + sum peer rs_inbox -> AG push to all Tp ranks.
    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    for (std::uint32_t lr = pair; lr < my_count; lr += num_pairs) {
        const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
        std::uint32_t order = 0u;
        if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
        order = __shfl_sync(kFullMask, order, 0);
        const uint4 y_half = reduce_own_combine_tile<Tp, K, true>(s, p.combine, e, gr, lr, half_dim, order);
        const std::size_t ag_off = (gr * kHidden + half_dim) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 0; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = y_half;
        }
    }
    __syncthreads();
    xchg::publish_slot_all_ranks<Tp>(s, tid, slot + kPhase2SlotOffset, e);

    // Phase 3: Full-row post_pre_norm (+ optional FP8 epilogue) at 2 CTAs/SM with staggered per-rank await.
    const unsigned char* my_ag = ag_target(s, s.rank, e);
    const std::uint32_t slot_even_p2 = (slot & ~1u) + kPhase2SlotOffset;
    const int step_begin = half * (Tp / 2);
    for (int i = 0; i < Tp / 2; ++i) {
        const int step = step_begin + i;
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        xchg::await_slot_pair_from_rank(s, tid, slot_even_p2, q, e);
        __syncthreads();
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = pair; lr < q_count; lr += num_pairs) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

// ============================================================================
// High-Occupancy 4-Quarter-Row Fused Two-Step P2P + Post-Pre-Norm (+ FP8) Kernels (TP4)
// ============================================================================
// Uses 4 CTAs per shard row (ctas = min(max_ar_ctas & ~3, 4 * shard_cap), up to
// 248 CTAs = 62 quads on 132 SMs with 16-CTA headroom):
// - Phases 1 & 2: threads 0..159 (5 full warps) handle 1 quarter-row (1280 dims)
//   at 4x NVLink CTA parallelism.
// - Phase 3: each CTA in the quad handles 1 TP4 rank (q_idx = slot & 3; q_idx=0
//   is own rank with ~0 NVLink wait!), awaiting only that rank's 4 quarter-slots.

// Local-GPU (.gpu scope) release/acquire helpers for intra-GPU ch4 quarter-CTA handoff
// (avoids redundant system-scope L2 flush/bypass when own rank's 4 quarter-CTAs sync locally).
__device__ __forceinline__ void st_release_gpu_u32(std::uint32_t* address, std::uint32_t value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ std::uint32_t ld_acquire_gpu_u32(const std::uint32_t* address) {
    std::uint32_t value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

template <int Tp>
__device__ __forceinline__ void publish_slot_all_ranks_ch4(const PartialSource& s, int tid, std::uint32_t slot_p2,
                                                           int q_idx, std::uint32_t e) {
    if (tid < Tp) {
        if (tid != s.rank) {
            xchg::st_release_sys(s.cta_flags[tid] + static_cast<std::size_t>(slot_p2) * kMaxTp + s.rank, e);
        } else if (q_idx != 0) {
            st_release_gpu_u32(s.cta_flags[s.rank] + static_cast<std::size_t>(slot_p2) * kMaxTp + s.rank, e);
        }
    }
}

__device__ __forceinline__ void await_slot_quad_from_rank_ch4(const PartialSource& s, int tid,
                                                              std::uint32_t slot_quad_p2, int peer, std::uint32_t e) {
    if (peer != s.rank) {
        xchg::await_slot_quad_from_rank(s, tid, slot_quad_p2, peer, e);
    } else if (tid >= 1 && tid < 4) {
        const std::uint32_t target_slot = slot_quad_p2 + static_cast<std::uint32_t>(tid);
        const std::uint32_t* flag = s.cta_flags[s.rank] + static_cast<std::size_t>(target_slot) * kMaxTp + s.rank;
        xchg::SpinWatch watch;
        for (;;) {
            const std::uint32_t seen = ld_acquire_gpu_u32(flag);
            if (xchg::reached(seen, e)) return;
            watch.check(s.arena[s.rank], [&](unsigned long long now, unsigned long long elapsed) {
                const std::uint32_t c =
                    (static_cast<std::uint32_t>(s.rank) << 24) | ((s.epoch ? xchg::ld_relaxed_gpu(s.epoch) : 0u) & 0xffffffu);
                xchg::wait_timeout(s.arena[s.rank], kWaitSlot, s.rank, e, target_slot, seen, c, now, elapsed);
            });
        }
    }
}

// Prefetches residual_in[gr] and precomputes exact FP32 r_base[4][5120] using the 5 idle warps (tid >= 160)
// concurrently with Phase 1/2 NVLink transfers. Bank-conflict-free layout: [t][k][d][tid320].
__device__ __forceinline__ void ch4_prefetch_rbase_row_160(const MhcPostPreParams& p, std::size_t gr, int t_hi,
                                                           float* __restrict__ s_rbase) {
    float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
    load_row_mix_coeffs_pipe(p, gr, post_c, comb_c, pre_c);
    const Bf16Bits* r_in_row = p.residual_in + gr * kFlat;

#pragma unroll 1
    for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tid320 = t_hi + h * 160;
            const int dim = t * 2560 + tid320 * 8;
            const uint4 r0 = load_noalloc_u4_pipe(r_in_row + dim);
            const uint4 r1 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(1) * kHidden + dim);
            const uint4 r2 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(2) * kHidden + dim);
            const uint4 r3 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(3) * kHidden + dim);
            const std::uint32_t rw[4][4] = {
                {r0.x, r0.y, r0.z, r0.w},
                {r1.x, r1.y, r1.z, r1.w},
                {r2.x, r2.y, r2.z, r2.w},
                {r3.x, r3.y, r3.z, r3.w},
            };
#pragma unroll
            for (int k = 0; k < kStreams; ++k) {
                const float c0 = comb_c[0][k], c1 = comb_c[1][k], c2 = comb_c[2][k], c3 = comb_c[3][k];
                const int base_tk = (t * kStreams + k) * 8;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float a0 = __fmaf_rn(
                        c3, lo_bf16(rw[3][w]),
                        __fmaf_rn(c2, lo_bf16(rw[2][w]),
                                  __fmaf_rn(c1, lo_bf16(rw[1][w]), __fmul_rn(c0, lo_bf16(rw[0][w])))));
                    const float a1 = __fmaf_rn(
                        c3, hi_bf16(rw[3][w]),
                        __fmaf_rn(c2, hi_bf16(rw[2][w]),
                                  __fmaf_rn(c1, hi_bf16(rw[1][w]), __fmul_rn(c0, hi_bf16(rw[0][w])))));
                    s_rbase[(base_tk + w * 2 + 0) * 320 + tid320] = a0;
                    s_rbase[(base_tk + w * 2 + 1) * 320 + tid320] = a1;
                }
            }
        }
    }
}

template <bool HasAux = false, bool WriteFp8 = false>
__device__ __forceinline__ void fused_post_pre_norm_row_320_ch4_precomp(
    const MhcPostPreParams& p, bool weight_is_f32, std::size_t gr, bool use_self_q0, int lane, int warp,
    float (&s_warps)[10], const unsigned char* ag_base, const float* __restrict__ s_rbase,
    const uint4* __restrict__ s_y_self) {
    float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
    load_row_mix_coeffs_pipe(p, gr, post_c, comb_c, pre_c);

    Bf16Bits* r_out_row = p.residual_out + gr * kFlat;
    const int tid = static_cast<int>(threadIdx.x);

    uint4 x_col_reg0{}, x_col_reg1{};
    float sq = 0.0f;
#pragma unroll 1
    for (int t = 0; t < 2; ++t) {
        const int dim = t * 2560 + tid * 8;
        const uint4 y_u4 = (use_self_q0 && t == 0 && tid < 160)
                               ? s_y_self[tid]
                               : load_cg_u4_pipe(ag_base + (gr * kHidden + dim) * sizeof(Bf16Bits));
        maybe_store_reduced_y_u4(p, gr, dim, y_u4);
        const std::uint32_t yw[4] = {y_u4.x, y_u4.y, y_u4.z, y_u4.w};
        float x_col[8];
        float aux01[HasAux ? 8 : 1];
        float aux23[HasAux ? 8 : 1];
#pragma unroll
        for (int k = 0; k < kStreams; ++k) {
            const float pk = post_c[k], prk = pre_c[k];
            const int base_tk = (t * kStreams + k) * 8;
            std::uint32_t pw[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float a0 = s_rbase[(base_tk + w * 2 + 0) * 320 + tid];
                const float a1 = s_rbase[(base_tk + w * 2 + 1) * 320 + tid];
                const float nv0 = round_bf16(__fmaf_rn(pk, lo_bf16(yw[w]), a0));
                const float nv1 = round_bf16(__fmaf_rn(pk, hi_bf16(yw[w]), a1));
                pw[w] = pack_bf16(nv0, nv1);
                const int d0 = w * 2, d1 = w * 2 + 1;
                x_col[d0] = (k == 0) ? __fmul_rn(prk, nv0) : __fmaf_rn(prk, nv0, x_col[d0]);
                x_col[d1] = (k == 0) ? __fmul_rn(prk, nv1) : __fmaf_rn(prk, nv1, x_col[d1]);
                if constexpr (HasAux) {
                    if (k == 0) {
                        aux01[d0] = nv0;
                        aux01[d1] = nv1;
                    } else if (k == 1) {
                        aux01[d0] = __fadd_rn(aux01[d0], nv0);
                        aux01[d1] = __fadd_rn(aux01[d1], nv1);
                    } else if (k == 2) {
                        aux23[d0] = nv0;
                        aux23[d1] = nv1;
                    } else {
                        aux23[d0] = __fadd_rn(aux23[d0], nv0);
                        aux23[d1] = __fadd_rn(aux23[d1], nv1);
                    }
                }
            }
            if (!p.norm_only) {
                const uint4 packed = make_uint4(pw[0], pw[1], pw[2], pw[3]);
                store_cs_u4(r_out_row + static_cast<std::size_t>(k) * kHidden + dim, packed);
            }
        }
        if constexpr (HasAux) {
            float m[8];
#pragma unroll
            for (int d = 0; d < 8; ++d) m[d] = __fmul_rn(__fadd_rn(aux01[d], aux23[d]), 0.25f);
            store_u4(p.aux_out + gr * p.aux_row_stride + dim, pack_bf16_8(m));
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) x_col[d] = round_bf16(x_col[d]);
        sq = __fadd_rn(sq, sq_sum_8(x_col));
        if (t == 0)
            x_col_reg0 = pack_bf16_8(x_col);
        else
            x_col_reg1 = pack_bf16_8(x_col);
    }

    sq = warp_sum(sq);
    __syncthreads();
    if (lane == 0) s_warps[warp] = sq;
    __syncthreads();
    const float total_sq = warp_sum(lane < 10 ? s_warps[lane] : 0.0f);
    const float rstd = rsqrtf(__fdiv_rn(total_sq, static_cast<float>(kHidden)) + p.hp.norm_eps);

    Bf16Bits* out_row = p.normed_out + gr * kHidden;
    float tok_amax = 0.0f;
#pragma unroll 1
    for (int t = 0; t < 2; ++t) {
        const int dim = t * 2560 + tid * 8;
        float x_col[8], nw[8];
        unpack_bf16_8(t == 0 ? x_col_reg0 : x_col_reg1, x_col);
        if (weight_is_f32) {
            load_weight_8_pipe<float>(p.norm_weight, dim, nw);
        } else {
            load_weight_8_pipe<Bf16Bits>(p.norm_weight, dim, nw);
        }
        rms_norm_8(x_col, nw, rstd, x_col);
        if constexpr (WriteFp8) {
            const uint4 n_raw = pack_bf16_8(x_col);
            if (!p.skip_bf16_normed) {
                store_u4(out_row + dim, n_raw);
            }
            if (p.fp8_out != nullptr) {
                quant_store_fp8_128_8<false>(x_col, p.fp8_out, p.fp8_scale_out, gr, dim, p.fp8_t_aligned);
            }
            if (p.fp8_tok_out != nullptr) {
                if (t == 0)
                    x_col_reg0 = n_raw;
                else
                    x_col_reg1 = n_raw;
                tok_amax = fmaxf(tok_amax, amax_8(x_col));
            }
        } else {
            store_u4(out_row + dim, pack_bf16_8(x_col));
        }
    }
    if constexpr (WriteFp8) {
        if (p.fp8_tok_out != nullptr) {
            tok_amax = warp_max(tok_amax);
            __syncthreads();
            if (lane == 0) s_warps[warp] = tok_amax;
            __syncthreads();
            const float row_amax = warp_max(lane < 10 ? s_warps[lane] : 0.0f);
            __syncthreads();
            if (threadIdx.x == 0) {
                p.fp8_tok_scale_out[gr] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
            }
#pragma unroll 1
            for (int t = 0; t < 2; ++t) {
                const int dim = t * 2560 + tid * 8;
                float normed[8];
                unpack_bf16_8(t == 0 ? x_col_reg0 : x_col_reg1, normed);
                quant_store_fp8_tok_8<false>(normed, row_amax, p.fp8_tok_out, gr, dim);
            }
        }
    }
}

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8 = false, bool OverlapPrefetch = true>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_post_pre_ch4_kernel(const __grid_constant__ PartialSource s,
                                              const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;  // Strictly multiple of 4 (>= 4, up to 256)
    const std::uint32_t num_quads = ctas >> 2;
    const std::uint32_t quad = slot >> 2;
    const int q_idx = static_cast<int>(slot & 3u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int quarter_dim = q_idx * 1280 + tid * 8;

    const unsigned char* my_ag = ag_target(s, s.rank, e);
    const std::uint32_t slot_quad_p2 = (slot & ~3u) + kPhase2SlotOffset;
    const int q_own = (s.rank + q_idx < Tp) ? (s.rank + q_idx) : (s.rank + q_idx - Tp);
    const std::uint32_t q_begin = shard_begin(rows, q_own, Tp);
    const std::uint32_t q_count = shard_begin(rows, q_own + 1, Tp) - q_begin;

    if constexpr (OverlapPrefetch) {
        extern __shared__ unsigned char ch4_dyn_smem[];
        float* s_rbase = reinterpret_cast<float*>(ch4_dyn_smem);
        uint4* s_y_self = reinterpret_cast<uint4*>(s_rbase + kCh4RbaseFloats);

        if (tid < 160) {
            // Phase 1: Staggered-ring RS push (1 quarter-row = 1280 dims, warps 0..4).
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                const std::uint32_t qb = shard_begin(rows, q, Tp);
                const std::uint32_t qc = shard_begin(rows, q + 1, Tp) - qb;
                unsigned char* dst_base = rs_slot(s, q, s.rank, e);
                for (std::uint32_t lr = quad; lr < qc; lr += num_quads) {
                    const std::size_t gr = static_cast<std::size_t>(qb + lr);
                    if constexpr (XIsF32) {
                        const std::size_t src_off = (gr * kHidden + quarter_dim) * sizeof(float);
                        const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + quarter_dim) * sizeof(float);
                        const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                        const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off + 16u);
                        *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                        *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
                    } else {
                        const std::size_t src_off = (gr * kHidden + quarter_dim) * sizeof(Bf16Bits);
                        const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + quarter_dim) * sizeof(Bf16Bits);
                        *reinterpret_cast<uint4*>(dst_base + dst_off) =
                            load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                    }
                }
            }
            asm volatile("bar.sync 1, 160;" ::: "memory");
            xchg::publish_slot<Tp>(s, tid, slot, e);
            xchg::await_slot<Tp>(s, tid, slot, e);
            asm volatile("bar.sync 1, 160;" ::: "memory");

            // Phase 2: Reduce own shard quarter-row -> AG push; q_idx=0 row-0 bypasses local self-AG global write.
            const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
            const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
            for (std::uint32_t lr = quad; lr < my_count; lr += num_quads) {
                const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
                const uint4 y_qtr = reduce_own_tile<Tp, XIsF32>(s, p.x, e, gr, lr, quarter_dim);
                const std::size_t ag_off = (gr * kHidden + quarter_dim) * sizeof(Bf16Bits);
#pragma unroll
                for (int step = 0; step < Tp; ++step) {
                    const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                    if (step == 0 && q_idx == 0 && lr == quad) {
                        s_y_self[tid] = y_qtr;
                    } else {
                        *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = y_qtr;
                    }
                }
            }
            asm volatile("bar.sync 1, 160;" ::: "memory");
            publish_slot_all_ranks_ch4<Tp>(s, tid, slot + kPhase2SlotOffset, q_idx, e);
            await_slot_quad_from_rank_ch4(s, tid, slot_quad_p2, q_own, e);
        } else {
            // Warps 5..9 run concurrently with Phase 1/2 NVLink transfer to prefetch residual_in & compute r_base.
            if (quad < q_count) {
                ch4_prefetch_rbase_row_160(p, static_cast<std::size_t>(q_begin + quad), tid - 160, s_rbase);
            }
        }
        __syncthreads();

        // Phase 3: Row 0 consumes precomputed SMEM r_base (+ s_y_self for q_idx=0); extra rows fall back cleanly.
        if (quad < q_count) {
            fused_post_pre_norm_row_320_ch4_precomp<HasAux, WriteFp8>(
                p, weight_is_f32, static_cast<std::size_t>(q_begin + quad), (q_idx == 0), lane, warp, s_warps, my_ag,
                s_rbase, s_y_self);
        }
        for (std::uint32_t lr = quad + num_quads; lr < q_count; lr += num_quads) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    } else {
        // Phase 1: Staggered-ring RS push (1 quarter-row = 1280 dims, threads 0..159 active).
        if (tid < 160) {
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                const std::uint32_t qb = shard_begin(rows, q, Tp);
                const std::uint32_t qc = shard_begin(rows, q + 1, Tp) - qb;
                unsigned char* dst_base = rs_slot(s, q, s.rank, e);
                for (std::uint32_t lr = quad; lr < qc; lr += num_quads) {
                    const std::size_t gr = static_cast<std::size_t>(qb + lr);
                    if constexpr (XIsF32) {
                        const std::size_t src_off = (gr * kHidden + quarter_dim) * sizeof(float);
                        const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + quarter_dim) * sizeof(float);
                        const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                        const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off + 16u);
                        *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                        *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
                    } else {
                        const std::size_t src_off = (gr * kHidden + quarter_dim) * sizeof(Bf16Bits);
                        const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + quarter_dim) * sizeof(Bf16Bits);
                        *reinterpret_cast<uint4*>(dst_base + dst_off) =
                            load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                    }
                }
            }
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, tid, slot, e);
        xchg::await_slot<Tp>(s, tid, slot, e);
        __syncthreads();

        // Phase 2: Reduce own shard quarter-row -> AG push to all Tp ranks.
        if (tid < 160) {
            const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
            const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
            for (std::uint32_t lr = quad; lr < my_count; lr += num_quads) {
                const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
                const uint4 y_qtr = reduce_own_tile<Tp, XIsF32>(s, p.x, e, gr, lr, quarter_dim);
                const std::size_t ag_off = (gr * kHidden + quarter_dim) * sizeof(Bf16Bits);
#pragma unroll
                for (int step = 0; step < Tp; ++step) {
                    const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                    *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = y_qtr;
                }
            }
        }
        __syncthreads();
        xchg::publish_slot_all_ranks<Tp>(s, tid, slot + kPhase2SlotOffset, e);
        xchg::await_slot_quad_from_rank(s, tid, slot_quad_p2, q_own, e);
        __syncthreads();
        for (std::uint32_t lr = quad; lr < q_count; lr += num_quads) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int K, bool HasAux, bool WriteFp8 = false, bool OverlapPrefetch = true>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_combine_post_pre_ch4_kernel(const __grid_constant__ PartialSource s,
                                                      const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;  // Strictly multiple of 4 (>= 4, up to 256)
    const std::uint32_t num_quads = ctas >> 2;
    const std::uint32_t quad = slot >> 2;
    const int q_idx = static_cast<int>(slot & 3u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int quarter_dim = q_idx * 1280 + tid * 8;

    const unsigned char* my_ag = ag_target(s, s.rank, e);
    const std::uint32_t slot_quad_p2 = (slot & ~3u) + kPhase2SlotOffset;
    const int q_own = (s.rank + q_idx < Tp) ? (s.rank + q_idx) : (s.rank + q_idx - Tp);
    const std::uint32_t q_begin = shard_begin(rows, q_own, Tp);
    const std::uint32_t q_count = shard_begin(rows, q_own + 1, Tp) - q_begin;

    if constexpr (OverlapPrefetch) {
        extern __shared__ unsigned char ch4_dyn_smem[];
        float* s_rbase = reinterpret_cast<float*>(ch4_dyn_smem);
        uint4* s_y_self = reinterpret_cast<uint4*>(s_rbase + kCh4RbaseFloats);

        if (tid < 160) {
            // Phase 1: Combine slots + shared_out -> staggered-ring RS push (warps 0..4).
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                const std::uint32_t qb = shard_begin(rows, q, Tp);
                const std::uint32_t qc = shard_begin(rows, q + 1, Tp) - qb;
                unsigned char* dst_base = rs_slot(s, q, s.rank, e);
                for (std::uint32_t lr = quad; lr < qc; lr += num_quads) {
                    const std::size_t gr = static_cast<std::size_t>(qb + lr);
                    std::uint32_t order = 0u;
                    if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
                    order = __shfl_sync(kFullMask, order, 0);
                    const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + quarter_dim) * sizeof(Bf16Bits);
                    *reinterpret_cast<uint4*>(dst_base + dst_off) =
                        combine_slots_to_bf16_u4<K, true>(p.combine, gr, quarter_dim, order);
                }
            }
            asm volatile("bar.sync 1, 160;" ::: "memory");
            xchg::publish_slot<Tp>(s, tid, slot, e);
            xchg::await_slot<Tp>(s, tid, slot, e);
            asm volatile("bar.sync 1, 160;" ::: "memory");

            // Phase 2: Combine own shard quarter-row + sum peer rs_inbox -> AG push.
            const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
            const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
            for (std::uint32_t lr = quad; lr < my_count; lr += num_quads) {
                const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
                std::uint32_t order = 0u;
                if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
                order = __shfl_sync(kFullMask, order, 0);
                const uint4 y_qtr = reduce_own_combine_tile<Tp, K, true>(s, p.combine, e, gr, lr, quarter_dim, order);
                const std::size_t ag_off = (gr * kHidden + quarter_dim) * sizeof(Bf16Bits);
#pragma unroll
                for (int step = 0; step < Tp; ++step) {
                    const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                    if (step == 0 && q_idx == 0 && lr == quad) {
                        s_y_self[tid] = y_qtr;
                    } else {
                        *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = y_qtr;
                    }
                }
            }
            asm volatile("bar.sync 1, 160;" ::: "memory");
            publish_slot_all_ranks_ch4<Tp>(s, tid, slot + kPhase2SlotOffset, q_idx, e);
            await_slot_quad_from_rank_ch4(s, tid, slot_quad_p2, q_own, e);
        } else {
            if (quad < q_count) {
                ch4_prefetch_rbase_row_160(p, static_cast<std::size_t>(q_begin + quad), tid - 160, s_rbase);
            }
        }
        __syncthreads();

        if (quad < q_count) {
            fused_post_pre_norm_row_320_ch4_precomp<HasAux, WriteFp8>(
                p, weight_is_f32, static_cast<std::size_t>(q_begin + quad), (q_idx == 0), lane, warp, s_warps, my_ag,
                s_rbase, s_y_self);
        }
        for (std::uint32_t lr = quad + num_quads; lr < q_count; lr += num_quads) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    } else {
        if (tid < 160) {
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                const std::uint32_t qb = shard_begin(rows, q, Tp);
                const std::uint32_t qc = shard_begin(rows, q + 1, Tp) - qb;
                unsigned char* dst_base = rs_slot(s, q, s.rank, e);
                for (std::uint32_t lr = quad; lr < qc; lr += num_quads) {
                    const std::size_t gr = static_cast<std::size_t>(qb + lr);
                    std::uint32_t order = 0u;
                    if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
                    order = __shfl_sync(kFullMask, order, 0);
                    const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + quarter_dim) * sizeof(Bf16Bits);
                    *reinterpret_cast<uint4*>(dst_base + dst_off) =
                        combine_slots_to_bf16_u4<K, true>(p.combine, gr, quarter_dim, order);
                }
            }
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, tid, slot, e);
        xchg::await_slot<Tp>(s, tid, slot, e);
        __syncthreads();

        if (tid < 160) {
            const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
            const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
            for (std::uint32_t lr = quad; lr < my_count; lr += num_quads) {
                const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
                std::uint32_t order = 0u;
                if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
                order = __shfl_sync(kFullMask, order, 0);
                const uint4 y_qtr = reduce_own_combine_tile<Tp, K, true>(s, p.combine, e, gr, lr, quarter_dim, order);
                const std::size_t ag_off = (gr * kHidden + quarter_dim) * sizeof(Bf16Bits);
#pragma unroll
                for (int step = 0; step < Tp; ++step) {
                    const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                    *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = y_qtr;
                }
            }
        }
        __syncthreads();
        xchg::publish_slot_all_ranks<Tp>(s, tid, slot + kPhase2SlotOffset, e);
        xchg::await_slot_quad_from_rank(s, tid, slot_quad_p2, q_own, e);
        __syncthreads();
        for (std::uint32_t lr = quad; lr < q_count; lr += num_quads) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

// Single-kernel fused P2P + Engram post-pre (lifts p.engram_kv == nullptr restriction).
template <int Tp, bool XIsF32>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_post_pre_engram_kernel(const __grid_constant__ PartialSource s,
                                                 const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ float s_eng[10][12];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            if constexpr (XIsF32) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int dim = t * 2560 + tid_dim;
                    const std::size_t src_off = (gr * kHidden + dim) * sizeof(float);
                    const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(float);
                    const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                    const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off + 16u);
                    *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                    *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
                }
            } else {
                const std::size_t src0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t src1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src0);
                const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src1);
                *reinterpret_cast<uint4*>(dst_base + dst0) = v0;
                *reinterpret_cast<uint4*>(dst_base + dst1) = v1;
            }
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const bool has_own = (slot < my_count);
    const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last0{}, y_last1{};
    if (has_own) {
        for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            uint4 y0, y1;
            reduce_own_two_tiles<Tp, XIsF32>(s, p.x, e, gr, lr, tid_dim, y0, y1);
            const std::size_t ag0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y1;
            }
            fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps, s_eng);
        }
        const std::size_t gr_last = static_cast<std::size_t>(my_begin + lr_last);
        reduce_own_two_tiles<Tp, XIsF32>(s, p.x, e, gr_last, lr_last, tid_dim, y_last0, y_last1);
        const std::size_t ag0 = (gr_last * kHidden + tid_dim) * sizeof(Bf16Bits);
        const std::size_t ag1 = (gr_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            unsigned char* ag_q = ag_target(s, q, e);
            *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
            *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, static_cast<std::size_t>(my_begin + lr_last),
                                                  y_last0, y_last1, lane, warp, s_warps, s_eng);
    }
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();

    const unsigned char* my_ag = ag_target(s, s.rank, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320_engram<true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane, warp, s_warps,
                                                     s_eng, my_ag);
        }
    }
    if (p.fp8_scale_out != nullptr && slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int K>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_combine_post_pre_engram_kernel(const __grid_constant__ PartialSource s,
                                                         const __grid_constant__ MhcPostPreParams p,
                                                         bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ float s_eng[10][12];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(dst_base + dst0) = combine_slots_to_bf16_u4<K, true>(p.combine, gr, tid_dim, order);
            *reinterpret_cast<uint4*>(dst_base + dst1) =
                combine_slots_to_bf16_u4<K, true>(p.combine, gr, 2560 + tid_dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const bool has_own = (slot < my_count);
    const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last0{}, y_last1{};
    if (has_own) {
        for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            uint4 y0, y1;
            reduce_own_combine_two_tiles<Tp, K>(s, p.combine, e, gr, lr, tid_dim, order, y0, y1);
            const std::size_t ag0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y1;
            }
            fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps, s_eng);
        }
        const std::size_t gr_last = static_cast<std::size_t>(my_begin + lr_last);
        std::uint32_t order = 0u;
        if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr_last * K);
        order = __shfl_sync(kFullMask, order, 0);
        reduce_own_combine_two_tiles<Tp, K>(s, p.combine, e, gr_last, lr_last, tid_dim, order, y_last0, y_last1);
        const std::size_t ag0 = (gr_last * kHidden + tid_dim) * sizeof(Bf16Bits);
        const std::size_t ag1 = (gr_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            unsigned char* ag_q = ag_target(s, q, e);
            *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
            *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, static_cast<std::size_t>(my_begin + lr_last),
                                                  y_last0, y_last1, lane, warp, s_warps, s_eng);
    }
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();

    const unsigned char* my_ag = ag_target(s, s.rank, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320_engram<true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane, warp, s_warps,
                                                     s_eng, my_ag);
        }
    }
    if (p.fp8_scale_out != nullptr && slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

// ============================================================================
// All-CTA Double-Buffered L2-Hot Software-Pipelined P2P Kernels
// ============================================================================
// Chunk size = 256 * Tp rows (1024 on TP4 -> 7.5 MB rs_inbox + 7.5 MB ag_buf = 15 MB << 50 MB L2!).
// All 256 CTAs execute AG(c) and RS(c+1) back-to-back on NVLink (zero gap), overlapping
// own-shard + peer-shard post_pre_norm(c) / final_collapse(c) from L2-hot ag_buf with peers' RS(c+1)!

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_post_pre_dbuf_kernel(const __grid_constant__ PartialSource s,
                                               const __grid_constant__ MhcPostPreParams p, bool weight_is_f32,
                                               std::uint32_t chunk_rows) {
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ uint4 s_ylast0[320];
    __shared__ uint4 s_ylast1[320];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e_base = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t num_chunks = (rows + chunk_rows - 1u) / chunk_rows;
    const std::uint32_t chunk_shard_cap = shard_capacity(chunk_rows, Tp);
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    auto push_rs_peer = [&](std::uint32_t c, int step) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
        const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e_c);
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
            if constexpr (XIsF32) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int dim = t * 2560 + tid_dim;
                    const std::size_t src_off = (gr * kHidden + dim) * sizeof(float);
                    const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(float);
                    const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                    const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off + 16u);
                    *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                    *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
                }
            } else {
                const std::size_t src0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t src1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src0);
                const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src1);
                *reinterpret_cast<uint4*>(dst_base + dst0) = v0;
                *reinterpret_cast<uint4*>(dst_base + dst1) = v1;
            }
        }
    };

    for (int step = 1; step < Tp; ++step) push_rs_peer(0u, step);
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    __syncthreads();

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const bool has_next = (c + 1u < num_chunks);

        const std::uint32_t my_begin = shard_begin(c_rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(c_rows, s.rank + 1, Tp) - my_begin;
        const bool has_own = (slot < my_count);
        if (has_own) {
            const std::size_t gr_last = static_cast<std::size_t>(c_begin + my_begin + slot);
            const std::size_t loc_last = static_cast<std::size_t>(s.rank) * chunk_shard_cap + slot;
            uint4 y_last0, y_last1;
            reduce_own_two_tiles<Tp, XIsF32>(s, p.x, e_c, gr_last, slot, tid_dim, y_last0, y_last1);
            s_ylast0[threadIdx.x] = y_last0;
            s_ylast1[threadIdx.x] = y_last1;
            const std::size_t ag0 = (loc_last * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (loc_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e_c);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
            }
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);

        // Interleave NVLink RS(c+1) peer-by-peer with local HBM post_pre_norm(c) so NVLink and HBM
        // both stay 100% saturated (zero NVLink bubble during peer HBM rows; publish Phase1(c+1)
        // before the final peer HBM row to hide await(Phase1, c+1) RTT!).
        if (has_next) push_rs_peer(c + 1u, 1);
        if (has_own) {
            fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(
                p, weight_is_f32, static_cast<std::size_t>(c_begin + my_begin + slot), s_ylast0[threadIdx.x],
                s_ylast1[threadIdx.x], lane, warp, s_warps);
        }

        xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);
        __syncthreads();

        const unsigned char* my_ag = ag_target(s, s.rank, e_c);
        auto consume_peer = [&](int step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            if (slot < q_count) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + slot);
                const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + slot;
                const uint4 y0 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits));
                const uint4 y1 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
                fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
            }
        };

        for (int step = 2; step < Tp; ++step) {
            if (has_next) push_rs_peer(c + 1u, step);
            consume_peer(step - 1);
        }
        if (has_next) {
            __syncthreads();
            xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
        }
        consume_peer(Tp - 1);

        if (has_next) {
            xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
            __syncthreads();
        }
    }

    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e_base + num_chunks - 1u);
    pdl_trigger();
}

template <int Tp, int K, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_combine_post_pre_dbuf_kernel(const __grid_constant__ PartialSource s,
                                                       const __grid_constant__ MhcPostPreParams p, bool weight_is_f32,
                                                       std::uint32_t chunk_rows) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ uint4 s_ylast0[320];
    __shared__ uint4 s_ylast1[320];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e_base = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t num_chunks = (rows + chunk_rows - 1u) / chunk_rows;
    const std::uint32_t chunk_shard_cap = shard_capacity(chunk_rows, Tp);
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    auto push_rs_peer = [&](std::uint32_t c, int step) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
        const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e_c);
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(dst_base + dst0) =
                combine_slots_to_bf16_u4<K, true>(p.combine, gr, tid_dim, order);
            *reinterpret_cast<uint4*>(dst_base + dst1) =
                combine_slots_to_bf16_u4<K, true>(p.combine, gr, 2560 + tid_dim, order);
        }
    };

    for (int step = 1; step < Tp; ++step) push_rs_peer(0u, step);
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    __syncthreads();

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const bool has_next = (c + 1u < num_chunks);

        const std::uint32_t my_begin = shard_begin(c_rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(c_rows, s.rank + 1, Tp) - my_begin;
        const bool has_own = (slot < my_count);
        if (has_own) {
            const std::size_t gr_last = static_cast<std::size_t>(c_begin + my_begin + slot);
            const std::size_t loc_last = static_cast<std::size_t>(s.rank) * chunk_shard_cap + slot;
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr_last * K);
            order = __shfl_sync(kFullMask, order, 0);
            uint4 y_last0, y_last1;
            reduce_own_combine_two_tiles<Tp, K>(s, p.combine, e_c, gr_last, slot, tid_dim, order, y_last0, y_last1);
            s_ylast0[threadIdx.x] = y_last0;
            s_ylast1[threadIdx.x] = y_last1;
            const std::size_t ag0 = (loc_last * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (loc_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e_c);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
            }
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);

        // Interleave NVLink RS(c+1) peer-by-peer with local HBM post_pre_norm(c) so NVLink and HBM
        // stay simultaneously saturated across chunk boundaries.
        if (has_next) push_rs_peer(c + 1u, 1);
        if (has_own) {
            fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(
                p, weight_is_f32, static_cast<std::size_t>(c_begin + my_begin + slot), s_ylast0[threadIdx.x],
                s_ylast1[threadIdx.x], lane, warp, s_warps);
        }

        xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);
        __syncthreads();

        const unsigned char* my_ag = ag_target(s, s.rank, e_c);
        auto consume_peer = [&](int step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            if (slot < q_count) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + slot);
                const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + slot;
                const uint4 y0 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits));
                const uint4 y1 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
                fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
            }
        };

        for (int step = 2; step < Tp; ++step) {
            if (has_next) push_rs_peer(c + 1u, step);
            consume_peer(step - 1);
        }
        if (has_next) {
            __syncthreads();
            xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
        }
        consume_peer(Tp - 1);

        if (has_next) {
            xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
            __syncthreads();
        }
    }

    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e_base + num_chunks - 1u);
    pdl_trigger();
}

template <int Tp, bool XIsF32>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_post_pre_engram_dbuf_kernel(const __grid_constant__ PartialSource s,
                                                      const __grid_constant__ MhcPostPreParams p, bool weight_is_f32,
                                                      std::uint32_t chunk_rows) {
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ float s_eng[10][12];
    __shared__ uint4 s_ylast0[320];
    __shared__ uint4 s_ylast1[320];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e_base = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t num_chunks = (rows + chunk_rows - 1u) / chunk_rows;
    const std::uint32_t chunk_shard_cap = shard_capacity(chunk_rows, Tp);
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    auto push_rs_peer = [&](std::uint32_t c, int step) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
        const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e_c);
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
            if constexpr (XIsF32) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int dim = t * 2560 + tid_dim;
                    const std::size_t src_off = (gr * kHidden + dim) * sizeof(float);
                    const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(float);
                    const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                    const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off + 16u);
                    *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                    *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
                }
            } else {
                const std::size_t src0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t src1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src0);
                const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src1);
                *reinterpret_cast<uint4*>(dst_base + dst0) = v0;
                *reinterpret_cast<uint4*>(dst_base + dst1) = v1;
            }
        }
    };

    for (int step = 1; step < Tp; ++step) push_rs_peer(0u, step);
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    __syncthreads();

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const bool has_next = (c + 1u < num_chunks);

        const std::uint32_t my_begin = shard_begin(c_rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(c_rows, s.rank + 1, Tp) - my_begin;
        const bool has_own = (slot < my_count);
        if (has_own) {
            const std::size_t gr_last = static_cast<std::size_t>(c_begin + my_begin + slot);
            const std::size_t loc_last = static_cast<std::size_t>(s.rank) * chunk_shard_cap + slot;
            uint4 y_last0, y_last1;
            reduce_own_two_tiles<Tp, XIsF32>(s, p.x, e_c, gr_last, slot, tid_dim, y_last0, y_last1);
            s_ylast0[threadIdx.x] = y_last0;
            s_ylast1[threadIdx.x] = y_last1;
            const std::size_t ag0 = (loc_last * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (loc_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e_c);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
            }
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);

        if (has_next) push_rs_peer(c + 1u, 1);
        if (has_own) {
            fused_post_pre_norm_row_320_engram<false>(
                p, weight_is_f32, static_cast<std::size_t>(c_begin + my_begin + slot), s_ylast0[threadIdx.x],
                s_ylast1[threadIdx.x], lane, warp, s_warps, s_eng);
        }

        xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);
        __syncthreads();

        const unsigned char* my_ag = ag_target(s, s.rank, e_c);
        auto consume_peer = [&](int step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            if (slot < q_count) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + slot);
                const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + slot;
                const uint4 y0 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits));
                const uint4 y1 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
                fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps, s_eng);
            }
        };

        for (int step = 2; step < Tp; ++step) {
            if (has_next) push_rs_peer(c + 1u, step);
            consume_peer(step - 1);
        }
        if (has_next) {
            __syncthreads();
            xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
        }
        consume_peer(Tp - 1);

        if (has_next) {
            xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
            __syncthreads();
        }
    }

    if (p.fp8_scale_out != nullptr && slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e_base + num_chunks - 1u);
    pdl_trigger();
}

template <int Tp, int K>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_combine_post_pre_engram_dbuf_kernel(const __grid_constant__ PartialSource s,
                                                              const __grid_constant__ MhcPostPreParams p,
                                                              bool weight_is_f32, std::uint32_t chunk_rows) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ float s_eng[10][12];
    __shared__ uint4 s_ylast0[320];
    __shared__ uint4 s_ylast1[320];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e_base = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t num_chunks = (rows + chunk_rows - 1u) / chunk_rows;
    const std::uint32_t chunk_shard_cap = shard_capacity(chunk_rows, Tp);
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    auto push_rs_chunk = [&](std::uint32_t c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            unsigned char* dst_base = rs_slot(s, q, s.rank, e_c);
            for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
                std::uint32_t order = 0u;
                if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
                order = __shfl_sync(kFullMask, order, 0);
                const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                *reinterpret_cast<uint4*>(dst_base + dst0) =
                    combine_slots_to_bf16_u4<K, true>(p.combine, gr, tid_dim, order);
                *reinterpret_cast<uint4*>(dst_base + dst1) =
                    combine_slots_to_bf16_u4<K, true>(p.combine, gr, 2560 + tid_dim, order);
            }
        }
    };

    push_rs_chunk(0u);
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    __syncthreads();

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;

        const std::uint32_t my_begin = shard_begin(c_rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(c_rows, s.rank + 1, Tp) - my_begin;
        const bool has_own = (slot < my_count);
        if (has_own) {
            const std::size_t gr_last = static_cast<std::size_t>(c_begin + my_begin + slot);
            const std::size_t loc_last = static_cast<std::size_t>(s.rank) * chunk_shard_cap + slot;
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr_last * K);
            order = __shfl_sync(kFullMask, order, 0);
            uint4 y_last0, y_last1;
            reduce_own_combine_two_tiles<Tp, K>(s, p.combine, e_c, gr_last, slot, tid_dim, order, y_last0, y_last1);
            s_ylast0[threadIdx.x] = y_last0;
            s_ylast1[threadIdx.x] = y_last1;
            const std::size_t ag0 = (loc_last * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (loc_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e_c);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
            }
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);

        if (c + 1u < num_chunks) {
            push_rs_chunk(c + 1u);
            __syncthreads();
            xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
        }
        if (has_own) {
            fused_post_pre_norm_row_320_engram<false>(
                p, weight_is_f32, static_cast<std::size_t>(c_begin + my_begin + slot), s_ylast0[threadIdx.x],
                s_ylast1[threadIdx.x], lane, warp, s_warps, s_eng);
        }

        xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);
        __syncthreads();

        const unsigned char* my_ag = ag_target(s, s.rank, e_c);
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            if (slot < q_count) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + slot);
                const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + slot;
                const uint4 y0 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits));
                const uint4 y1 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
                fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps, s_eng);
            }
        }

        if (c + 1u < num_chunks) {
            xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
            __syncthreads();
        }
    }

    if (p.fp8_scale_out != nullptr && slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e_base + num_chunks - 1u);
    pdl_trigger();
}

template <bool StreamStore = false, bool HasAux = false>
__device__ __forceinline__ void fused_final_collapse_row_320(const MhcFinalCollapseParams& p, std::size_t gr,
                                                             int tid_dim, uint4 y_u4_0, uint4 y_u4_1) {
    float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
    load_row_mix_coeffs_pipe(p, gr, post_c, comb_c, pre_c);
    const Bf16Bits* r_in_row = p.residual_in + gr * kFlat;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dim = t * 2560 + tid_dim;
        const uint4 y_u4 = (t == 0) ? y_u4_0 : y_u4_1;
        const uint4 r0 = load_noalloc_u4_pipe(r_in_row + dim);
        const uint4 r1 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(1) * kHidden + dim);
        const uint4 r2 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(2) * kHidden + dim);
        const uint4 r3 = load_noalloc_u4_pipe(r_in_row + static_cast<std::size_t>(3) * kHidden + dim);
        const std::uint32_t yw[4] = {y_u4.x, y_u4.y, y_u4.z, y_u4.w};
        const std::uint32_t rw[4][4] = {
            {r0.x, r0.y, r0.z, r0.w},
            {r1.x, r1.y, r1.z, r1.w},
            {r2.x, r2.y, r2.z, r2.w},
            {r3.x, r3.y, r3.z, r3.w},
        };
        float collapsed[8];
        float aux01[HasAux ? 8 : 1];
        float aux23[HasAux ? 8 : 1];
#pragma unroll
        for (int k = 0; k < kStreams; ++k) {
            const float c0 = comb_c[0][k], c1 = comb_c[1][k], c2 = comb_c[2][k], c3 = comb_c[3][k];
            const float pk = post_c[k], prk = pre_c[k];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float a0 = __fmaf_rn(
                    c3, lo_bf16(rw[3][w]),
                    __fmaf_rn(c2, lo_bf16(rw[2][w]), __fmaf_rn(c1, lo_bf16(rw[1][w]), __fmul_rn(c0, lo_bf16(rw[0][w])))));
                const float a1 = __fmaf_rn(
                    c3, hi_bf16(rw[3][w]),
                    __fmaf_rn(c2, hi_bf16(rw[2][w]), __fmaf_rn(c1, hi_bf16(rw[1][w]), __fmul_rn(c0, hi_bf16(rw[0][w])))));
                const float nv0 = round_bf16(__fmaf_rn(pk, lo_bf16(yw[w]), a0));
                const float nv1 = round_bf16(__fmaf_rn(pk, hi_bf16(yw[w]), a1));
                const int d0 = w * 2, d1 = w * 2 + 1;
                collapsed[d0] = (k == 0) ? __fmul_rn(prk, nv0) : __fmaf_rn(prk, nv0, collapsed[d0]);
                collapsed[d1] = (k == 0) ? __fmul_rn(prk, nv1) : __fmaf_rn(prk, nv1, collapsed[d1]);
                if constexpr (HasAux) {
                    if (k == 0) {
                        aux01[d0] = nv0;
                        aux01[d1] = nv1;
                    } else if (k == 1) {
                        aux01[d0] = __fadd_rn(aux01[d0], nv0);
                        aux01[d1] = __fadd_rn(aux01[d1], nv1);
                    } else if (k == 2) {
                        aux23[d0] = nv0;
                        aux23[d1] = nv1;
                    } else {
                        aux23[d0] = __fadd_rn(aux23[d0], nv0);
                        aux23[d1] = __fadd_rn(aux23[d1], nv1);
                    }
                }
            }
        }
        if constexpr (HasAux) {
            float m[8];
#pragma unroll
            for (int d = 0; d < 8; ++d) m[d] = __fmul_rn(__fadd_rn(aux01[d], aux23[d]), 0.25f);
            if constexpr (StreamStore) {
                store_cs_u4(p.aux_out + gr * p.aux_row_stride + dim, pack_bf16_8(m));
            } else {
                store_u4(p.aux_out + gr * p.aux_row_stride + dim, pack_bf16_8(m));
            }
        }
        if constexpr (StreamStore) {
            store_cs_u4(p.collapsed_out + gr * kHidden + dim, pack_bf16_8(collapsed));
        } else {
            store_u4(p.collapsed_out + gr * kHidden + dim, pack_bf16_8(collapsed));
        }
    }
}

__device__ __forceinline__ void fused_final_collapse_chunk(const MhcFinalCollapseParams& p, std::size_t gr, int dim,
                                                           uint4 y_u4) {
    float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
    load_row_mix_coeffs_pipe(p, gr, post_c, comb_c, pre_c);
    float y[8];
    unpack_bf16_8(y_u4, y);
    float r_in[kStreams][8], post_res[kStreams][8];
    load_residual_8_noalloc_pipe(p.residual_in + gr * kFlat, dim, r_in);
    hc_post_8(y, r_in, post_c, comb_c, post_res);
    if (p.aux_out != nullptr) {
        store_u4(p.aux_out + gr * p.aux_row_stride + dim, stream_mean_8(post_res));
    }
    float collapsed[8];
    hc_pre_8(post_res, pre_c, collapsed);
    store_u4(p.collapsed_out + gr * kHidden + dim, pack_bf16_8(collapsed));
}

template <int Tp, bool XIsF32, int ChunksPerRow>
__global__ void __launch_bounds__(ArChunkTraits<ChunksPerRow>::kThreads)
    exchange_two_step_p2p_final_collapse_kernel(const __grid_constant__ PartialSource s,
                                                const __grid_constant__ MhcFinalCollapseParams p) {
    constexpr int ChunkDims = ArChunkTraits<ChunksPerRow>::kChunkDims;
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            if constexpr (XIsF32) {
                const std::size_t src_off = (gr * kHidden + dim) * sizeof(float);
                const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(float);
                const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off + 16u);
                *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
            } else {
                const std::size_t src_off = (gr * kHidden + dim) * sizeof(Bf16Bits);
                const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(Bf16Bits);
                *reinterpret_cast<uint4*>(dst_base + dst_off) =
                    load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
            }
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const std::uint32_t my_chunks = my_count * static_cast<std::uint32_t>(ChunksPerRow);
    const bool has_own = (slot < my_chunks);
    const std::uint32_t idx_last = has_own ? (slot + ((my_chunks - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last{};
    std::size_t gr_last = 0;
    int dim_last = 0;

    if (has_own) {
        for (std::uint32_t idx = slot; idx < idx_last; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            const uint4 packed = reduce_own_tile<Tp, XIsF32>(s, p.x, e, gr, lr, dim);
            const std::size_t ag_off = (gr * kHidden + dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = packed;
            }
            fused_final_collapse_chunk(p, gr, dim, packed);
        }
        const std::uint32_t lr = idx_last / static_cast<std::uint32_t>(ChunksPerRow);
        const int ch = static_cast<int>(idx_last % static_cast<std::uint32_t>(ChunksPerRow));
        gr_last = static_cast<std::size_t>(my_begin + lr);
        dim_last = ch * ChunkDims + tid_dim;
        y_last = reduce_own_tile<Tp, XIsF32>(s, p.x, e, gr_last, lr, dim_last);
        const std::size_t ag_off = (gr_last * kHidden + dim_last) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = y_last;
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_final_collapse_chunk(p, gr_last, dim_last, y_last);
    }
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();

    const unsigned char* my_ag = ag_target(s, s.rank, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            const uint4 y_u4 = load_cg_u4_pipe(my_ag + (gr * kHidden + dim) * sizeof(Bf16Bits));
            fused_final_collapse_chunk(p, gr, dim, y_u4);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int ChunksPerRow, int K>
__global__ void __launch_bounds__(ArChunkTraits<ChunksPerRow>::kThreads)
    exchange_two_step_p2p_combine_final_collapse_kernel(const __grid_constant__ PartialSource s,
                                                        const __grid_constant__ MhcFinalCollapseParams p) {
    constexpr int ChunkDims = ArChunkTraits<ChunksPerRow>::kChunkDims;
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        unsigned char* dst_base = rs_slot(s, q, s.rank, e);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(dst_base + dst_off) = combine_slots_to_bf16_u4<K>(p.combine, gr, dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const std::uint32_t my_chunks = my_count * static_cast<std::uint32_t>(ChunksPerRow);
    const bool has_own = (slot < my_chunks);
    const std::uint32_t idx_last = has_own ? (slot + ((my_chunks - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last{};
    std::size_t gr_last = 0;
    int dim_last = 0;

    if (has_own) {
        for (std::uint32_t idx = slot; idx < idx_last; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const uint4 packed = reduce_own_combine_tile<Tp, K>(s, p.combine, e, gr, lr, dim, order);
            const std::size_t ag_off = (gr * kHidden + dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = packed;
            }
            fused_final_collapse_chunk(p, gr, dim, packed);
        }
        const std::uint32_t lr = idx_last / static_cast<std::uint32_t>(ChunksPerRow);
        const int ch = static_cast<int>(idx_last % static_cast<std::uint32_t>(ChunksPerRow));
        gr_last = static_cast<std::size_t>(my_begin + lr);
        dim_last = ch * ChunkDims + tid_dim;
        std::uint32_t order = 0u;
        if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr_last * K);
        order = __shfl_sync(kFullMask, order, 0);
        y_last = reduce_own_combine_tile<Tp, K>(s, p.combine, e, gr_last, lr, dim_last, order);
        const std::size_t ag_off = (gr_last * kHidden + dim_last) * sizeof(Bf16Bits);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            *reinterpret_cast<uint4*>(ag_target(s, q, e) + ag_off) = y_last;
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_final_collapse_chunk(p, gr_last, dim_last, y_last);
    }
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e);
    __syncthreads();

    const unsigned char* my_ag = ag_target(s, s.rank, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            const uint4 y_u4 = load_cg_u4_pipe(my_ag + (gr * kHidden + dim) * sizeof(Bf16Bits));
            fused_final_collapse_chunk(p, gr, dim, y_u4);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, bool XIsF32, bool HasAux>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_final_collapse_dbuf_kernel(const __grid_constant__ PartialSource s,
                                                     const __grid_constant__ MhcFinalCollapseParams p,
                                                     std::uint32_t chunk_rows) {
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ uint4 s_ylast0[320];
    __shared__ uint4 s_ylast1[320];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e_base = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t num_chunks = (rows + chunk_rows - 1u) / chunk_rows;
    const std::uint32_t chunk_shard_cap = shard_capacity(chunk_rows, Tp);
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    auto push_rs_peer = [&](std::uint32_t c, int step) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
        const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
        unsigned char* dst_base = rs_slot(s, q, s.rank, e_c);
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
            if constexpr (XIsF32) {
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int dim = t * 2560 + tid_dim;
                    const std::size_t src_off = (gr * kHidden + dim) * sizeof(float);
                    const std::size_t dst_off = (static_cast<std::size_t>(lr) * kHidden + dim) * sizeof(float);
                    const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off);
                    const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src_off + 16u);
                    *reinterpret_cast<uint4*>(dst_base + dst_off) = v0;
                    *reinterpret_cast<uint4*>(dst_base + dst_off + 16u) = v1;
                }
            } else {
                const std::size_t src0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t src1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                const uint4 v0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src0);
                const uint4 v1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + src1);
                *reinterpret_cast<uint4*>(dst_base + dst0) = v0;
                *reinterpret_cast<uint4*>(dst_base + dst1) = v1;
            }
        }
    };

    for (int step = 1; step < Tp; ++step) push_rs_peer(0u, step);
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    __syncthreads();

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const bool has_next = (c + 1u < num_chunks);

        const std::uint32_t my_begin = shard_begin(c_rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(c_rows, s.rank + 1, Tp) - my_begin;
        const bool has_own = (slot < my_count);
        const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;
        if (has_own) {
            for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + my_begin + lr);
                const std::size_t loc_r = static_cast<std::size_t>(s.rank) * chunk_shard_cap + lr;
                uint4 y0, y1;
                reduce_own_two_tiles<Tp, XIsF32>(s, p.x, e_c, gr, lr, tid_dim, y0, y1);
                const std::size_t ag0 = (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t ag1 = (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
                for (int step = 1; step < Tp; ++step) {
                    const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                    unsigned char* ag_q = ag_target(s, q, e_c);
                    *reinterpret_cast<uint4*>(ag_q + ag0) = y0;
                    *reinterpret_cast<uint4*>(ag_q + ag1) = y1;
                }
                fused_final_collapse_row_320<true, HasAux>(p, gr, tid_dim, y0, y1);
            }
            const std::size_t gr_last = static_cast<std::size_t>(c_begin + my_begin + lr_last);
            const std::size_t loc_last = static_cast<std::size_t>(s.rank) * chunk_shard_cap + lr_last;
            uint4 y_last0, y_last1;
            reduce_own_two_tiles<Tp, XIsF32>(s, p.x, e_c, gr_last, lr_last, tid_dim, y_last0, y_last1);
            s_ylast0[threadIdx.x] = y_last0;
            s_ylast1[threadIdx.x] = y_last1;
            const std::size_t ag0 = (loc_last * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (loc_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e_c);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
            }
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);

        if (has_next) push_rs_peer(c + 1u, 1);
        if (has_own) {
            const std::size_t gr_last = static_cast<std::size_t>(c_begin + my_begin + lr_last);
            fused_final_collapse_row_320<true, HasAux>(p, gr_last, tid_dim, s_ylast0[threadIdx.x], s_ylast1[threadIdx.x]);
        }

        xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);
        __syncthreads();

        const unsigned char* my_ag = ag_target(s, s.rank, e_c);
        auto consume_peer = [&](int step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
                const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + lr;
                const uint4 y0 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits));
                const uint4 y1 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
                fused_final_collapse_row_320<true, HasAux>(p, gr, tid_dim, y0, y1);
            }
        };

        for (int step = 2; step < Tp; ++step) {
            if (has_next) push_rs_peer(c + 1u, step);
            consume_peer(step - 1);
        }
        if (has_next) {
            __syncthreads();
            xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
        }
        consume_peer(Tp - 1);

        if (has_next) {
            xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
            __syncthreads();
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e_base + num_chunks - 1u);
    pdl_trigger();
}

template <int Tp, int K, bool HasAux>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_p2p_combine_final_collapse_dbuf_kernel(const __grid_constant__ PartialSource s,
                                                             const __grid_constant__ MhcFinalCollapseParams p,
                                                             std::uint32_t chunk_rows) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ uint4 s_ylast0[320];
    __shared__ uint4 s_ylast1[320];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e_base = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t num_chunks = (rows + chunk_rows - 1u) / chunk_rows;
    const std::uint32_t chunk_shard_cap = shard_capacity(chunk_rows, Tp);
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tid_dim = static_cast<int>(threadIdx.x) * 8;

    auto push_rs_chunk = [&](std::uint32_t c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            unsigned char* dst_base = rs_slot(s, q, s.rank, e_c);
            for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
                std::uint32_t order = 0u;
                if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
                order = __shfl_sync(kFullMask, order, 0);
                const std::size_t dst0 = (static_cast<std::size_t>(lr) * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t dst1 = (static_cast<std::size_t>(lr) * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
                *reinterpret_cast<uint4*>(dst_base + dst0) =
                    combine_slots_to_bf16_u4<K, true>(p.combine, gr, tid_dim, order);
                *reinterpret_cast<uint4*>(dst_base + dst1) =
                    combine_slots_to_bf16_u4<K, true>(p.combine, gr, 2560 + tid_dim, order);
            }
        }
    };

    push_rs_chunk(0u);
    __syncthreads();
    xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_base);
    __syncthreads();

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;

        const std::uint32_t my_begin = shard_begin(c_rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(c_rows, s.rank + 1, Tp) - my_begin;
        const bool has_own = (slot < my_count);
        const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;
        if (has_own) {
            for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + my_begin + lr);
                const std::size_t loc_r = static_cast<std::size_t>(s.rank) * chunk_shard_cap + lr;
                std::uint32_t order = 0u;
                if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
                order = __shfl_sync(kFullMask, order, 0);
                uint4 y0, y1;
                reduce_own_combine_two_tiles<Tp, K>(s, p.combine, e_c, gr, lr, tid_dim, order, y0, y1);
                const std::size_t ag0 = (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits);
                const std::size_t ag1 = (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
                for (int step = 1; step < Tp; ++step) {
                    const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                    unsigned char* ag_q = ag_target(s, q, e_c);
                    *reinterpret_cast<uint4*>(ag_q + ag0) = y0;
                    *reinterpret_cast<uint4*>(ag_q + ag1) = y1;
                }
                fused_final_collapse_row_320<true, HasAux>(p, gr, tid_dim, y0, y1);
            }
            const std::size_t gr_last = static_cast<std::size_t>(c_begin + my_begin + lr_last);
            const std::size_t loc_last = static_cast<std::size_t>(s.rank) * chunk_shard_cap + lr_last;
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr_last * K);
            order = __shfl_sync(kFullMask, order, 0);
            uint4 y_last0, y_last1;
            reduce_own_combine_two_tiles<Tp, K>(s, p.combine, e_c, gr_last, lr_last, tid_dim, order, y_last0, y_last1);
            s_ylast0[threadIdx.x] = y_last0;
            s_ylast1[threadIdx.x] = y_last1;
            const std::size_t ag0 = (loc_last * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t ag1 = (loc_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* ag_q = ag_target(s, q, e_c);
                *reinterpret_cast<uint4*>(ag_q + ag0) = y_last0;
                *reinterpret_cast<uint4*>(ag_q + ag1) = y_last1;
            }
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);

        if (c + 1u < num_chunks) {
            push_rs_chunk(c + 1u);
            __syncthreads();
            xchg::publish_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
        }
        if (has_own) {
            const std::size_t gr_last = static_cast<std::size_t>(c_begin + my_begin + lr_last);
            fused_final_collapse_row_320<true, HasAux>(p, gr_last, tid_dim, s_ylast0[threadIdx.x], s_ylast1[threadIdx.x]);
        }

        xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot + kPhase2SlotOffset, e_c);
        __syncthreads();

        const unsigned char* my_ag = ag_target(s, s.rank, e_c);
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
                const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + lr;
                const uint4 y0 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits));
                const uint4 y1 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
                fused_final_collapse_row_320<true, HasAux>(p, gr, tid_dim, y0, y1);
            }
        }

        if (c + 1u < num_chunks) {
            xchg::await_slot<Tp>(s, static_cast<int>(threadIdx.x), slot, e_c + 1u);
            __syncthreads();
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) xchg::arrive(s, ctas, e_base + num_chunks - 1u);
    pdl_trigger();
}

template <int Tp, int ChunksPerRow, int K>
cudaError_t launch_two_step_p2p_ar_combine_impl(const PartialSource& s, const MhcCombineParams& combine,
                                                std::uint32_t rows, std::uint32_t soft_max_ctas, cudaStream_t stream) {
    constexpr auto Kernel = exchange_two_step_p2p_ar_combine_kernel<Tp, ChunksPerRow, K>;
    constexpr int Threads = ArChunkTraits<ChunksPerRow>::kThreads;
    const std::uint32_t total_chunks = shard_capacity(rows, Tp) * static_cast<std::uint32_t>(ChunksPerRow);
    const std::uint32_t hw_cap = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(Threads));
    const std::uint32_t max_ctas = soft_max_ctas < hw_cap ? soft_max_ctas : hw_cap;
    const std::uint32_t ctas = total_chunks < max_ctas ? (total_chunks > 0u ? total_chunks : 1u) : max_ctas;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(Threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, Kernel, s, combine, rows);
}

template <int Tp, int ChunksPerRow, int K>
cudaError_t launch_two_step_nvls_ar_combine_impl(const PartialSource& s, const MhcCombineParams& combine,
                                                 std::uint32_t rows, std::uint32_t soft_max_ctas,
                                                 cudaStream_t stream) {
    constexpr auto Kernel = exchange_two_step_nvls_ar_combine_kernel<Tp, ChunksPerRow, K>;
    constexpr int Threads = ArChunkTraits<ChunksPerRow>::kThreads;
    const std::uint32_t total_chunks = shard_capacity(rows, Tp) * static_cast<std::uint32_t>(ChunksPerRow);
    const std::uint32_t hw_cap = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(Threads));
    const std::uint32_t max_ctas = soft_max_ctas < hw_cap ? soft_max_ctas : hw_cap;
    const std::uint32_t ctas = total_chunks < max_ctas ? (total_chunks > 0u ? total_chunks : 1u) : max_ctas;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(Threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, Kernel, s, combine, rows);
}

template <int Tp, int K>
cudaError_t dispatch_exchange_combine(const PartialSource& s, const MhcCombineParams& combine, std::uint32_t rows,
                                      CommMode mode, cudaStream_t stream) {
    const std::uint32_t shard_cap = shard_capacity(rows, Tp);
    const std::uint32_t soft_cap = 256u;  // Bounded by hw_cap = cached_max_ar_ctas (16-CTA headroom preserved)
    if (mode == CommMode::kExchangeNvls) {
        if (s.multicast == nullptr || s.unicast == nullptr || s.multicast_ag == nullptr) return cudaErrorNotSupported;
        if (shard_cap <= 12u) return launch_two_step_nvls_ar_combine_impl<Tp, 5, K>(s, combine, rows, soft_cap, stream);
        if (shard_cap <= 32u) return launch_two_step_nvls_ar_combine_impl<Tp, 4, K>(s, combine, rows, soft_cap, stream);
        return launch_two_step_nvls_ar_combine_impl<Tp, 2, K>(s, combine, rows, soft_cap, stream);
    }
    if (shard_cap <= 12u) return launch_two_step_p2p_ar_combine_impl<Tp, 5, K>(s, combine, rows, soft_cap, stream);
    if (shard_cap <= 80u) return launch_two_step_p2p_ar_combine_impl<Tp, 4, K>(s, combine, rows, soft_cap, stream);
    return launch_two_step_p2p_ar_combine_impl<Tp, 2, K>(s, combine, rows, soft_cap, stream);
}

template <int Tp, bool XIsF32, int ChunksPerRow>
cudaError_t launch_two_step_p2p_ar_impl(const PartialSource& s, const void* x_partial, std::uint32_t rows,
                                        std::uint32_t soft_max_ctas, cudaStream_t stream) {
    constexpr auto Kernel = exchange_two_step_p2p_ar_kernel<Tp, XIsF32, ChunksPerRow>;
    constexpr int Threads = ArChunkTraits<ChunksPerRow>::kThreads;
    const std::uint32_t total_chunks = shard_capacity(rows, Tp) * static_cast<std::uint32_t>(ChunksPerRow);
    const std::uint32_t hw_cap = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(Threads));
    const std::uint32_t max_ctas = soft_max_ctas < hw_cap ? soft_max_ctas : hw_cap;
    const std::uint32_t ctas = total_chunks < max_ctas ? (total_chunks > 0u ? total_chunks : 1u) : max_ctas;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(Threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, Kernel, s, x_partial, rows);
}

template <int Tp, bool XIsF32, int ChunksPerRow>
cudaError_t launch_two_step_nvls_ar_impl(const PartialSource& s, const void* x_partial, std::uint32_t rows,
                                         std::uint32_t soft_max_ctas, cudaStream_t stream) {
    constexpr auto Kernel = exchange_two_step_nvls_ar_kernel<Tp, XIsF32, ChunksPerRow>;
    constexpr int Threads = ArChunkTraits<ChunksPerRow>::kThreads;
    const std::uint32_t total_chunks = shard_capacity(rows, Tp) * static_cast<std::uint32_t>(ChunksPerRow);
    const std::uint32_t hw_cap = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(Threads));
    const std::uint32_t max_ctas = soft_max_ctas < hw_cap ? soft_max_ctas : hw_cap;
    const std::uint32_t ctas = total_chunks < max_ctas ? (total_chunks > 0u ? total_chunks : 1u) : max_ctas;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(Threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, Kernel, s, x_partial, rows);
}

template <int Tp, bool XIsF32>
cudaError_t dispatch_two_step_p2p_ar(const PartialSource& s, const void* x_partial, std::uint32_t rows,
                                     cudaStream_t stream) {
    const std::uint32_t shard_cap = shard_capacity(rows, Tp);
    if (shard_cap <= 12u) return launch_two_step_p2p_ar_impl<Tp, XIsF32, 10>(s, x_partial, rows, 128u, stream);
    if (shard_cap <= 100u) return launch_two_step_p2p_ar_impl<Tp, XIsF32, 5>(s, x_partial, rows, 128u, stream);
    return launch_two_step_p2p_ar_impl<Tp, XIsF32, 2>(s, x_partial, rows, 256u, stream);
}

template <int Tp, bool XIsF32>
cudaError_t dispatch_two_step_nvls_ar(const PartialSource& s, const void* x_partial, std::uint32_t rows,
                                      cudaStream_t stream) {
    const std::uint32_t shard_cap = shard_capacity(rows, Tp);
    if (shard_cap <= 12u) return launch_two_step_nvls_ar_impl<Tp, XIsF32, 10>(s, x_partial, rows, 128u, stream);
    if (shard_cap <= 100u) return launch_two_step_nvls_ar_impl<Tp, XIsF32, 5>(s, x_partial, rows, 128u, stream);
    return launch_two_step_nvls_ar_impl<Tp, XIsF32, 2>(s, x_partial, rows, 256u, stream);
}

// ============================================================================
// Single-Kernel Fused NVLS (multimem.ld_reduce + multimem.st) + mHC Post-Pre
// & Combine + Final-Collapse Kernels
// ============================================================================

// ============================================================================
// Chunked L2-Hot Double-Buffered NVLS SHARP + mHC Post-Pre Kernels
// ============================================================================
// Chunk size = 256 * Tp rows (1024 on TP4 -> 10.5 MB my_uc + 10.5 MB my_ag << 50 MB L2!).
// Executes multimem.ld_reduce + multimem.st (1.0xS NVLink SHARP vs 1.5xS P2P) while
// overlapping local staging of chunk (c+1) with L2-hot post_pre_norm of chunk (c)!

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_nvls_post_pre_dbuf_kernel(const __grid_constant__ PartialSource s,
                                       const __grid_constant__ MhcPostPreParams p, bool weight_is_f32,
                                       std::uint32_t chunk_rows) {
    static_assert(Tp == 4 || Tp == 8);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ uint4 s_ylast0[320];
    __shared__ uint4 s_ylast1[320];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e_base = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t num_chunks = (rows + chunk_rows - 1u) / chunk_rows;
    const std::uint32_t chunk_shard_cap = shard_capacity(chunk_rows, Tp);
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tid_dim = tid * 8;

    auto stage_shard = [&](std::uint32_t c, int q) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        unsigned char* my_uc =
            static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e_c & 1u) * s.parity_stride;
        const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
        const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
            const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + lr;
            nvls_stage_tile_loc<XIsF32>(my_uc, p.x, loc_r, gr, 0, tid, warp, lane);
            nvls_stage_tile_loc<XIsF32>(my_uc, p.x, loc_r, gr, 2560, tid, warp, lane);
        }
    };

    for (int q = 0; q < Tp; ++q) stage_shard(0u, q);
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e_base);
    xchg::await_slot<Tp>(s, tid, slot, e_base);
    __syncthreads();

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const bool has_next = (c + 1u < num_chunks);

        const unsigned char* mc_in =
            static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e_c & 1u) * s.parity_stride;
        unsigned char* mc_out = mc_ag_target(s, e_c);

        const std::uint32_t my_begin = shard_begin(c_rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(c_rows, s.rank + 1, Tp) - my_begin;
        const bool has_own = (slot < my_count);
        std::size_t gr_last = 0u;
        if (has_own) {
            const std::uint32_t lr0 = slot;
            const std::size_t loc0 = static_cast<std::size_t>(s.rank) * chunk_shard_cap + lr0;
            uint4 prev0 = nvls_reduce_tile<XIsF32>(mc_in, loc0, 0, tid, warp, lane);
            uint4 prev1 = nvls_reduce_tile<XIsF32>(mc_in, loc0, 2560, tid, warp, lane);
            std::size_t prev_loc = loc0;
            std::size_t prev_gr = static_cast<std::size_t>(c_begin + my_begin + lr0);
            for (std::uint32_t lr = slot + ctas; lr < my_count; lr += ctas) {
                const std::size_t loc = static_cast<std::size_t>(s.rank) * chunk_shard_cap + lr;
                xchg::multimem_st_u4(mc_out + (prev_loc * kHidden + tid_dim) * sizeof(Bf16Bits), prev0);
                const uint4 cur0 = nvls_reduce_tile<XIsF32>(mc_in, loc, 0, tid, warp, lane);
                xchg::multimem_st_u4(mc_out + (prev_loc * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits), prev1);
                const uint4 cur1 = nvls_reduce_tile<XIsF32>(mc_in, loc, 2560, tid, warp, lane);
                fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(
                    p, weight_is_f32, prev_gr, prev0, prev1, lane, warp, s_warps);
                prev0 = cur0;
                prev1 = cur1;
                prev_loc = loc;
                prev_gr = static_cast<std::size_t>(c_begin + my_begin + lr);
            }
            xchg::multimem_st_u4(mc_out + (prev_loc * kHidden + tid_dim) * sizeof(Bf16Bits), prev0);
            xchg::multimem_st_u4(mc_out + (prev_loc * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits), prev1);
            s_ylast0[tid] = prev0;
            s_ylast1[tid] = prev1;
            gr_last = prev_gr;
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e_c);

        // Interleave local stage of chunk (c+1) with own-shard post_pre_norm(c) while
        // peers complete their SHARP multimem.ld_reduce + multimem.st for chunk (c).
        if (has_next) stage_shard(c + 1u, 0);
        if (has_own) {
            fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(
                p, weight_is_f32, gr_last, s_ylast0[tid], s_ylast1[tid], lane, warp, s_warps);
        }

        xchg::await_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e_c);
        __syncthreads();

        const unsigned char* my_ag = uc_ag_target(s, e_c);
        auto consume_peer = [&](int step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
                const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + lr;
                const uint4 y0 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits));
                const uint4 y1 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
                fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
            }
        };

        for (int step = 1; step < Tp - 1; ++step) {
            if (has_next) stage_shard(c + 1u, step);
            consume_peer(step);
        }
        if (has_next) {
            stage_shard(c + 1u, Tp - 1);
            __syncthreads();
            xchg::publish_slot<Tp>(s, tid, slot, e_c + 1u);
        }
        consume_peer(Tp - 1);

        if (has_next) {
            xchg::await_slot<Tp>(s, tid, slot, e_c + 1u);
            __syncthreads();
        }
    }

    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e_base + num_chunks - 1u);
    pdl_trigger();
}

template <int Tp, int K, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_nvls_combine_post_pre_dbuf_kernel(const __grid_constant__ PartialSource s,
                                               const __grid_constant__ MhcPostPreParams p, bool weight_is_f32,
                                               std::uint32_t chunk_rows) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ uint4 s_ylast0[320];
    __shared__ uint4 s_ylast1[320];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e_base = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t num_chunks = (rows + chunk_rows - 1u) / chunk_rows;
    const std::uint32_t chunk_shard_cap = shard_capacity(chunk_rows, Tp);
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tid_dim = tid * 8;

    auto stage_combine_shard = [&](std::uint32_t c, int q) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        unsigned char* my_uc =
            static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e_c & 1u) * s.parity_stride;
        const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
        const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
            const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + lr;
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t dst0 = (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t dst1 = (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(my_uc + dst0) =
                combine_slots_to_bf16_u4<K, true>(p.combine, gr, tid_dim, order);
            *reinterpret_cast<uint4*>(my_uc + dst1) =
                combine_slots_to_bf16_u4<K, true>(p.combine, gr, 2560 + tid_dim, order);
        }
    };

    for (int q = 0; q < Tp; ++q) stage_combine_shard(0u, q);
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e_base);
    xchg::await_slot<Tp>(s, tid, slot, e_base);
    __syncthreads();

    for (std::uint32_t c = 0u; c < num_chunks; ++c) {
        const std::uint32_t c_begin = c * chunk_rows;
        const std::uint32_t c_rows = min(chunk_rows, rows - c_begin);
        const std::uint32_t e_c = e_base + c;
        const bool has_next = (c + 1u < num_chunks);

        const unsigned char* mc_in =
            static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e_c & 1u) * s.parity_stride;
        unsigned char* mc_out = mc_ag_target(s, e_c);

        const std::uint32_t my_begin = shard_begin(c_rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(c_rows, s.rank + 1, Tp) - my_begin;
        const bool has_own = (slot < my_count);
        std::size_t gr_last = 0u;
        if (has_own) {
            const std::uint32_t lr0 = slot;
            const std::size_t loc0 = static_cast<std::size_t>(s.rank) * chunk_shard_cap + lr0;
            uint4 prev0 = xchg::multimem_sum_bf16_8(mc_in + (loc0 * kHidden + tid_dim) * sizeof(Bf16Bits));
            uint4 prev1 = xchg::multimem_sum_bf16_8(mc_in + (loc0 * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
            std::size_t prev_loc = loc0;
            std::size_t prev_gr = static_cast<std::size_t>(c_begin + my_begin + lr0);
            for (std::uint32_t lr = slot + ctas; lr < my_count; lr += ctas) {
                const std::size_t loc = static_cast<std::size_t>(s.rank) * chunk_shard_cap + lr;
                xchg::multimem_st_u4(mc_out + (prev_loc * kHidden + tid_dim) * sizeof(Bf16Bits), prev0);
                const uint4 cur0 = xchg::multimem_sum_bf16_8(mc_in + (loc * kHidden + tid_dim) * sizeof(Bf16Bits));
                xchg::multimem_st_u4(mc_out + (prev_loc * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits), prev1);
                const uint4 cur1 = xchg::multimem_sum_bf16_8(mc_in + (loc * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
                fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(
                    p, weight_is_f32, prev_gr, prev0, prev1, lane, warp, s_warps);
                prev0 = cur0;
                prev1 = cur1;
                prev_loc = loc;
                prev_gr = static_cast<std::size_t>(c_begin + my_begin + lr);
            }
            xchg::multimem_st_u4(mc_out + (prev_loc * kHidden + tid_dim) * sizeof(Bf16Bits), prev0);
            xchg::multimem_st_u4(mc_out + (prev_loc * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits), prev1);
            s_ylast0[tid] = prev0;
            s_ylast1[tid] = prev1;
            gr_last = prev_gr;
        }
        __syncthreads();
        xchg::publish_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e_c);

        if (has_next) stage_combine_shard(c + 1u, 0);
        if (has_own) {
            fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(
                p, weight_is_f32, gr_last, s_ylast0[tid], s_ylast1[tid], lane, warp, s_warps);
        }

        xchg::await_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e_c);
        __syncthreads();

        const unsigned char* my_ag = uc_ag_target(s, e_c);
        auto consume_peer = [&](int step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            const std::uint32_t q_begin = shard_begin(c_rows, q, Tp);
            const std::uint32_t q_count = shard_begin(c_rows, q + 1, Tp) - q_begin;
            for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
                const std::size_t gr = static_cast<std::size_t>(c_begin + q_begin + lr);
                const std::size_t loc_r = static_cast<std::size_t>(q) * chunk_shard_cap + lr;
                const uint4 y0 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + tid_dim) * sizeof(Bf16Bits));
                const uint4 y1 = load_cg_u4_pipe(my_ag + (loc_r * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits));
                fused_post_pre_norm_row_320<true, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
            }
        };

        for (int step = 1; step < Tp - 1; ++step) {
            if (has_next) stage_combine_shard(c + 1u, step);
            consume_peer(step);
        }
        if (has_next) {
            stage_combine_shard(c + 1u, Tp - 1);
            __syncthreads();
            xchg::publish_slot<Tp>(s, tid, slot, e_c + 1u);
        }
        consume_peer(Tp - 1);

        if (has_next) {
            xchg::await_slot<Tp>(s, tid, slot, e_c + 1u);
            __syncthreads();
        }
    }

    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e_base + num_chunks - 1u);
    pdl_trigger();
}

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_nvls_post_pre_ch1_kernel(const __grid_constant__ PartialSource s,
                                               const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tid_dim = tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    // Phase 1: Stage all Tp shards matching this CTA's slot into local unicast[e & 1].
    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            nvls_stage_tile<XIsF32>(my_uc, p.x, gr, 0, tid, warp, lane);
            nvls_stage_tile<XIsF32>(my_uc, p.x, gr, 2560, tid, warp, lane);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    // Phase 2: 2-tile-in-flight multimem.ld_reduce -> multimem.st -> overlapped own-shard post_pre_norm!
    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const bool has_own = (slot < my_count);
    const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last0{}, y_last1{};
    if (has_own) {
        for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            const uint4 y0 = nvls_reduce_tile<XIsF32>(mc_in, gr, 0, tid, warp, lane);
            const uint4 y1 = nvls_reduce_tile<XIsF32>(mc_in, gr, 2560, tid, warp, lane);
            xchg::multimem_st_u4(mc_out + (gr * kHidden + tid_dim) * sizeof(Bf16Bits), y0);
            xchg::multimem_st_u4(mc_out + (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits), y1);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
        }
        const std::size_t gr_last = static_cast<std::size_t>(my_begin + lr_last);
        y_last0 = nvls_reduce_tile<XIsF32>(mc_in, gr_last, 0, tid, warp, lane);
        y_last1 = nvls_reduce_tile<XIsF32>(mc_in, gr_last, 2560, tid, warp, lane);
        xchg::multimem_st_u4(mc_out + (gr_last * kHidden + tid_dim) * sizeof(Bf16Bits), y_last0);
        xchg::multimem_st_u4(mc_out + (gr_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits), y_last1);
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32,
                                                             static_cast<std::size_t>(my_begin + lr_last), y_last0,
                                                             y_last1, lane, warp, s_warps);
    }
    xchg::await_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    __syncthreads();

    // Phase 3: Consume peers' shards from L2-hot local unicast_ag[e & 1].
    const unsigned char* my_ag = uc_ag_target(s, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_nvls_post_pre_ch2_kernel(const __grid_constant__ PartialSource s,
                                               const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;  // Strictly even (>= 2)
    const std::uint32_t num_pairs = ctas >> 1;
    const std::uint32_t pair = slot >> 1;
    const int half = static_cast<int>(slot & 1u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base_tile_dim = half * 2560;
    const int half_dim = base_tile_dim + tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    // Phase 1: Stage half-row for all Tp shards into local unicast[e & 1].
    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = pair; lr < q_count; lr += num_pairs) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            nvls_stage_tile<XIsF32>(my_uc, p.x, gr, base_tile_dim, tid, warp, lane);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    // Phase 2: Pipelined 2-in-flight multimem.ld_reduce -> multimem.st AG.
    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    std::uint32_t lr = pair;
    for (; lr + num_pairs < my_count; lr += 2u * num_pairs) {
        const std::size_t gr0 = static_cast<std::size_t>(my_begin + lr);
        const std::size_t gr1 = static_cast<std::size_t>(my_begin + lr + num_pairs);
        const uint4 y0 = nvls_reduce_tile<XIsF32>(mc_in, gr0, base_tile_dim, tid, warp, lane);
        const uint4 y1 = nvls_reduce_tile<XIsF32>(mc_in, gr1, base_tile_dim, tid, warp, lane);
        xchg::multimem_st_u4(mc_out + (gr0 * kHidden + half_dim) * sizeof(Bf16Bits), y0);
        xchg::multimem_st_u4(mc_out + (gr1 * kHidden + half_dim) * sizeof(Bf16Bits), y1);
    }
    if (lr < my_count) {
        const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
        const uint4 y = nvls_reduce_tile<XIsF32>(mc_in, gr, base_tile_dim, tid, warp, lane);
        xchg::multimem_st_u4(mc_out + (gr * kHidden + half_dim) * sizeof(Bf16Bits), y);
    }
    __syncthreads();
    xchg::publish_slot_all_ranks<Tp>(s, tid, slot + kPhase2SlotOffset, e);

    // Phase 3: Staggered per-rank await -> full-row post_pre_norm from L2-hot unicast_ag.
    const unsigned char* my_ag = uc_ag_target(s, e);
    const std::uint32_t slot_even_p2 = (slot & ~1u) + kPhase2SlotOffset;
    const int step_begin = half * (Tp / 2);
    for (int i = 0; i < Tp / 2; ++i) {
        const int step = step_begin + i;
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        xchg::await_slot_pair_from_rank(s, tid, slot_even_p2, q, e);
        __syncthreads();
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr_q = pair; lr_q < q_count; lr_q += num_pairs) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr_q);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_nvls_post_pre_ch4_kernel(const __grid_constant__ PartialSource s,
                                               const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;  // Strictly multiple of 4 (>= 4, up to 256)
    const std::uint32_t num_quads = ctas >> 2;
    const std::uint32_t quad = slot >> 2;
    const int q_idx = static_cast<int>(slot & 3u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base_tile_dim = q_idx * 1280;
    const int quarter_dim = base_tile_dim + tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    if (tid < 160) {
        for (int q = 0; q < Tp; ++q) {
            const std::uint32_t q_begin = shard_begin(rows, q, Tp);
            const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
            for (std::uint32_t lr = quad; lr < q_count; lr += num_quads) {
                const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
                nvls_stage_tile<XIsF32>(my_uc, p.x, gr, base_tile_dim, tid, warp, lane);
            }
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    if (tid < 160) {
        const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
        std::uint32_t lr = quad;
        for (; lr + num_quads < my_count; lr += 2u * num_quads) {
            const std::size_t gr0 = static_cast<std::size_t>(my_begin + lr);
            const std::size_t gr1 = static_cast<std::size_t>(my_begin + lr + num_quads);
            const uint4 y0 = nvls_reduce_tile<XIsF32>(mc_in, gr0, base_tile_dim, tid, warp, lane);
            const uint4 y1 = nvls_reduce_tile<XIsF32>(mc_in, gr1, base_tile_dim, tid, warp, lane);
            xchg::multimem_st_u4(mc_out + (gr0 * kHidden + quarter_dim) * sizeof(Bf16Bits), y0);
            xchg::multimem_st_u4(mc_out + (gr1 * kHidden + quarter_dim) * sizeof(Bf16Bits), y1);
        }
        if (lr < my_count) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            const uint4 y = nvls_reduce_tile<XIsF32>(mc_in, gr, base_tile_dim, tid, warp, lane);
            xchg::multimem_st_u4(mc_out + (gr * kHidden + quarter_dim) * sizeof(Bf16Bits), y);
        }
    }
    __syncthreads();
    xchg::publish_slot_all_ranks<Tp>(s, tid, slot + kPhase2SlotOffset, e);

    const unsigned char* my_ag = uc_ag_target(s, e);
    const std::uint32_t slot_quad_p2 = (slot & ~3u) + kPhase2SlotOffset;
    const int q = (s.rank + q_idx < Tp) ? (s.rank + q_idx) : (s.rank + q_idx - Tp);
    xchg::await_slot_quad_from_rank(s, tid, slot_quad_p2, q, e);
    __syncthreads();
    const std::uint32_t q_begin = shard_begin(rows, q, Tp);
    const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
    for (std::uint32_t lr_q = quad; lr_q < q_count; lr_q += num_quads) {
        const std::size_t gr = static_cast<std::size_t>(q_begin + lr_q);
        fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane, warp,
                                                                   s_warps, my_ag);
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int K, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_nvls_combine_post_pre_ch1_kernel(const __grid_constant__ PartialSource s,
                                                       const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tid_dim = tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t off0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t off1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(my_uc + off0) = combine_slots_to_bf16_u4<K, true>(p.combine, gr, tid_dim, order);
            *reinterpret_cast<uint4*>(my_uc + off1) =
                combine_slots_to_bf16_u4<K, true>(p.combine, gr, 2560 + tid_dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const bool has_own = (slot < my_count);
    const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last0{}, y_last1{};
    if (has_own) {
        for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            const std::size_t off0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t off1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
            const uint4 y0 = xchg::multimem_sum_bf16_8(mc_in + off0);
            const uint4 y1 = xchg::multimem_sum_bf16_8(mc_in + off1);
            xchg::multimem_st_u4(mc_out + off0, y0);
            xchg::multimem_st_u4(mc_out + off1, y1);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps);
        }
        const std::size_t gr_last = static_cast<std::size_t>(my_begin + lr_last);
        const std::size_t off0 = (gr_last * kHidden + tid_dim) * sizeof(Bf16Bits);
        const std::size_t off1 = (gr_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
        y_last0 = xchg::multimem_sum_bf16_8(mc_in + off0);
        y_last1 = xchg::multimem_sum_bf16_8(mc_in + off1);
        xchg::multimem_st_u4(mc_out + off0, y_last0);
        xchg::multimem_st_u4(mc_out + off1, y_last1);
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_post_pre_norm_row_320<false, HasAux, WriteFp8>(p, weight_is_f32,
                                                             static_cast<std::size_t>(my_begin + lr_last), y_last0,
                                                             y_last1, lane, warp, s_warps);
    }
    xchg::await_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    __syncthreads();

    const unsigned char* my_ag = uc_ag_target(s, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int K, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_nvls_combine_post_pre_ch2_kernel(const __grid_constant__ PartialSource s,
                                                       const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const std::uint32_t num_pairs = ctas >> 1;
    const std::uint32_t pair = slot >> 1;
    const int half = static_cast<int>(slot & 1u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int half_dim = half * 2560 + tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = pair; lr < q_count; lr += num_pairs) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t off = (gr * kHidden + half_dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(my_uc + off) = combine_slots_to_bf16_u4<K, true>(p.combine, gr, half_dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    std::uint32_t lr = pair;
    for (; lr + num_pairs < my_count; lr += 2u * num_pairs) {
        const std::size_t off0 = (static_cast<std::size_t>(my_begin + lr) * kHidden + half_dim) * sizeof(Bf16Bits);
        const std::size_t off1 =
            (static_cast<std::size_t>(my_begin + lr + num_pairs) * kHidden + half_dim) * sizeof(Bf16Bits);
        const uint4 y0 = xchg::multimem_sum_bf16_8(mc_in + off0);
        const uint4 y1 = xchg::multimem_sum_bf16_8(mc_in + off1);
        xchg::multimem_st_u4(mc_out + off0, y0);
        xchg::multimem_st_u4(mc_out + off1, y1);
    }
    if (lr < my_count) {
        const std::size_t off = (static_cast<std::size_t>(my_begin + lr) * kHidden + half_dim) * sizeof(Bf16Bits);
        xchg::multimem_st_u4(mc_out + off, xchg::multimem_sum_bf16_8(mc_in + off));
    }
    __syncthreads();
    xchg::publish_slot_all_ranks<Tp>(s, tid, slot + kPhase2SlotOffset, e);

    const unsigned char* my_ag = uc_ag_target(s, e);
    const std::uint32_t slot_even_p2 = (slot & ~1u) + kPhase2SlotOffset;
    const int step_begin = half * (Tp / 2);
    for (int i = 0; i < Tp / 2; ++i) {
        const int step = step_begin + i;
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        xchg::await_slot_pair_from_rank(s, tid, slot_even_p2, q, e);
        __syncthreads();
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr_q = pair; lr_q < q_count; lr_q += num_pairs) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr_q);
            fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane,
                                                                       warp, s_warps, my_ag);
        }
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int K, bool HasAux, bool WriteFp8 = false>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_nvls_combine_post_pre_ch4_kernel(const __grid_constant__ PartialSource s,
                                                       const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const std::uint32_t num_quads = ctas >> 2;
    const std::uint32_t quad = slot >> 2;
    const int q_idx = static_cast<int>(slot & 3u);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int quarter_dim = q_idx * 1280 + tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    if (tid < 160) {
        for (int q = 0; q < Tp; ++q) {
            const std::uint32_t q_begin = shard_begin(rows, q, Tp);
            const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
            for (std::uint32_t lr = quad; lr < q_count; lr += num_quads) {
                const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
                std::uint32_t order = 0u;
                if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
                order = __shfl_sync(kFullMask, order, 0);
                const std::size_t off = (gr * kHidden + quarter_dim) * sizeof(Bf16Bits);
                *reinterpret_cast<uint4*>(my_uc + off) =
                    combine_slots_to_bf16_u4<K, true>(p.combine, gr, quarter_dim, order);
            }
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    if (tid < 160) {
        const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
        const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
        std::uint32_t lr = quad;
        for (; lr + num_quads < my_count; lr += 2u * num_quads) {
            const std::size_t off0 =
                (static_cast<std::size_t>(my_begin + lr) * kHidden + quarter_dim) * sizeof(Bf16Bits);
            const std::size_t off1 =
                (static_cast<std::size_t>(my_begin + lr + num_quads) * kHidden + quarter_dim) * sizeof(Bf16Bits);
            const uint4 y0 = xchg::multimem_sum_bf16_8(mc_in + off0);
            const uint4 y1 = xchg::multimem_sum_bf16_8(mc_in + off1);
            xchg::multimem_st_u4(mc_out + off0, y0);
            xchg::multimem_st_u4(mc_out + off1, y1);
        }
        if (lr < my_count) {
            const std::size_t off =
                (static_cast<std::size_t>(my_begin + lr) * kHidden + quarter_dim) * sizeof(Bf16Bits);
            xchg::multimem_st_u4(mc_out + off, xchg::multimem_sum_bf16_8(mc_in + off));
        }
    }
    __syncthreads();
    xchg::publish_slot_all_ranks<Tp>(s, tid, slot + kPhase2SlotOffset, e);

    const unsigned char* my_ag = uc_ag_target(s, e);
    const std::uint32_t slot_quad_p2 = (slot & ~3u) + kPhase2SlotOffset;
    const int q = (s.rank + q_idx < Tp) ? (s.rank + q_idx) : (s.rank + q_idx - Tp);
    xchg::await_slot_quad_from_rank(s, tid, slot_quad_p2, q, e);
    __syncthreads();
    const std::uint32_t q_begin = shard_begin(rows, q, Tp);
    const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
    for (std::uint32_t lr_q = quad; lr_q < q_count; lr_q += num_quads) {
        const std::size_t gr = static_cast<std::size_t>(q_begin + lr_q);
        fused_post_pre_norm_row_320<false, HasAux, WriteFp8, true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane, warp,
                                                                   s_warps, my_ag);
    }
    if constexpr (WriteFp8) {
        if (slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, bool XIsF32>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_nvls_post_pre_engram_kernel(const __grid_constant__ PartialSource s,
                                                  const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ float s_eng[10][12];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tid_dim = tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            nvls_stage_tile<XIsF32>(my_uc, p.x, gr, 0, tid, warp, lane);
            nvls_stage_tile<XIsF32>(my_uc, p.x, gr, 2560, tid, warp, lane);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const bool has_own = (slot < my_count);
    const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last0{}, y_last1{};
    if (has_own) {
        for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            const uint4 y0 = nvls_reduce_tile<XIsF32>(mc_in, gr, 0, tid, warp, lane);
            const uint4 y1 = nvls_reduce_tile<XIsF32>(mc_in, gr, 2560, tid, warp, lane);
            xchg::multimem_st_u4(mc_out + (gr * kHidden + tid_dim) * sizeof(Bf16Bits), y0);
            xchg::multimem_st_u4(mc_out + (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits), y1);
            fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps, s_eng);
        }
        const std::size_t gr_last = static_cast<std::size_t>(my_begin + lr_last);
        y_last0 = nvls_reduce_tile<XIsF32>(mc_in, gr_last, 0, tid, warp, lane);
        y_last1 = nvls_reduce_tile<XIsF32>(mc_in, gr_last, 2560, tid, warp, lane);
        xchg::multimem_st_u4(mc_out + (gr_last * kHidden + tid_dim) * sizeof(Bf16Bits), y_last0);
        xchg::multimem_st_u4(mc_out + (gr_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits), y_last1);
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, static_cast<std::size_t>(my_begin + lr_last),
                                                  y_last0, y_last1, lane, warp, s_warps, s_eng);
    }
    xchg::await_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    __syncthreads();

    const unsigned char* my_ag = uc_ag_target(s, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320_engram<true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane, warp, s_warps,
                                                     s_eng, my_ag);
        }
    }
    if (p.fp8_scale_out != nullptr && slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int K>
__global__ void __launch_bounds__(320, 2)
    exchange_two_step_nvls_combine_post_pre_engram_kernel(const __grid_constant__ PartialSource s,
                                                          const __grid_constant__ MhcPostPreParams p,
                                                          bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    __shared__ float s_warps[10];
    __shared__ float s_eng[10][12];
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tid_dim = tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t off0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t off1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(my_uc + off0) = combine_slots_to_bf16_u4<K, true>(p.combine, gr, tid_dim, order);
            *reinterpret_cast<uint4*>(my_uc + off1) =
                combine_slots_to_bf16_u4<K, true>(p.combine, gr, 2560 + tid_dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const bool has_own = (slot < my_count);
    const std::uint32_t lr_last = has_own ? (slot + ((my_count - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last0{}, y_last1{};
    if (has_own) {
        for (std::uint32_t lr = slot; lr < lr_last; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            const std::size_t off0 = (gr * kHidden + tid_dim) * sizeof(Bf16Bits);
            const std::size_t off1 = (gr * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
            const uint4 y0 = xchg::multimem_sum_bf16_8(mc_in + off0);
            const uint4 y1 = xchg::multimem_sum_bf16_8(mc_in + off1);
            xchg::multimem_st_u4(mc_out + off0, y0);
            xchg::multimem_st_u4(mc_out + off1, y1);
            fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, gr, y0, y1, lane, warp, s_warps, s_eng);
        }
        const std::size_t gr_last = static_cast<std::size_t>(my_begin + lr_last);
        const std::size_t off0 = (gr_last * kHidden + tid_dim) * sizeof(Bf16Bits);
        const std::size_t off1 = (gr_last * kHidden + 2560 + tid_dim) * sizeof(Bf16Bits);
        y_last0 = xchg::multimem_sum_bf16_8(mc_in + off0);
        y_last1 = xchg::multimem_sum_bf16_8(mc_in + off1);
        xchg::multimem_st_u4(mc_out + off0, y_last0);
        xchg::multimem_st_u4(mc_out + off1, y_last1);
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_post_pre_norm_row_320_engram<false>(p, weight_is_f32, static_cast<std::size_t>(my_begin + lr_last),
                                                  y_last0, y_last1, lane, warp, s_warps, s_eng);
    }
    xchg::await_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    __syncthreads();

    const unsigned char* my_ag = uc_ag_target(s, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        for (std::uint32_t lr = slot; lr < q_count; lr += ctas) {
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            fused_post_pre_norm_row_320_engram<true>(p, weight_is_f32, gr, uint4{}, uint4{}, lane, warp, s_warps,
                                                     s_eng, my_ag);
        }
    }
    if (p.fp8_scale_out != nullptr && slot == 0u) zero_fp8_scale_tail(p.fp8_scale_out, rows, p.fp8_t_aligned);
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, bool XIsF32, int ChunksPerRow>
__global__ void __launch_bounds__(ArChunkTraits<ChunksPerRow>::kThreads)
    exchange_two_step_nvls_final_collapse_kernel(const __grid_constant__ PartialSource s,
                                                 const __grid_constant__ MhcFinalCollapseParams p) {
    constexpr int ChunkDims = ArChunkTraits<ChunksPerRow>::kChunkDims;
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tid_dim = tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            nvls_stage_tile<XIsF32>(my_uc, p.x, gr, ch * ChunkDims, tid, warp, lane);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const std::uint32_t my_chunks = my_count * static_cast<std::uint32_t>(ChunksPerRow);
    const bool has_own = (slot < my_chunks);
    const std::uint32_t idx_last = has_own ? (slot + ((my_chunks - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last{};
    std::size_t gr_last = 0;
    int dim_last = 0;

    if (has_own) {
        for (std::uint32_t idx = slot; idx < idx_last; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            const uint4 packed = nvls_reduce_tile<XIsF32>(mc_in, gr, ch * ChunkDims, tid, warp, lane);
            xchg::multimem_st_u4(mc_out + (gr * kHidden + dim) * sizeof(Bf16Bits), packed);
            fused_final_collapse_chunk(p, gr, dim, packed);
        }
        const std::uint32_t lr = idx_last / static_cast<std::uint32_t>(ChunksPerRow);
        const int ch = static_cast<int>(idx_last % static_cast<std::uint32_t>(ChunksPerRow));
        gr_last = static_cast<std::size_t>(my_begin + lr);
        dim_last = ch * ChunkDims + tid_dim;
        y_last = nvls_reduce_tile<XIsF32>(mc_in, gr_last, ch * ChunkDims, tid, warp, lane);
        xchg::multimem_st_u4(mc_out + (gr_last * kHidden + dim_last) * sizeof(Bf16Bits), y_last);
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_final_collapse_chunk(p, gr_last, dim_last, y_last);
    }
    xchg::await_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    __syncthreads();

    const unsigned char* my_ag = uc_ag_target(s, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            const uint4 y_u4 = load_cg_u4_pipe(my_ag + (gr * kHidden + dim) * sizeof(Bf16Bits));
            fused_final_collapse_chunk(p, gr, dim, y_u4);
        }
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, int ChunksPerRow, int K>
__global__ void __launch_bounds__(ArChunkTraits<ChunksPerRow>::kThreads)
    exchange_two_step_nvls_combine_final_collapse_kernel(const __grid_constant__ PartialSource s,
                                                         const __grid_constant__ MhcFinalCollapseParams p) {
    constexpr int ChunkDims = ArChunkTraits<ChunksPerRow>::kChunkDims;
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);
    pdl_wait();
    __shared__ std::uint32_t s_epoch;
    if (threadIdx.x == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    const std::uint32_t rows = p.rows;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int tid_dim = tid * 8;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    unsigned char* mc_out = mc_ag_target(s, e);

    for (int q = 0; q < Tp; ++q) {
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            std::uint32_t order = 0u;
            if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + gr * K);
            order = __shfl_sync(kFullMask, order, 0);
            const std::size_t off = (gr * kHidden + dim) * sizeof(Bf16Bits);
            *reinterpret_cast<uint4*>(my_uc + off) = combine_slots_to_bf16_u4<K>(p.combine, gr, dim, order);
        }
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);
    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    const std::uint32_t my_begin = shard_begin(rows, s.rank, Tp);
    const std::uint32_t my_count = shard_begin(rows, s.rank + 1, Tp) - my_begin;
    const std::uint32_t my_chunks = my_count * static_cast<std::uint32_t>(ChunksPerRow);
    const bool has_own = (slot < my_chunks);
    const std::uint32_t idx_last = has_own ? (slot + ((my_chunks - 1u - slot) / ctas) * ctas) : 0u;
    uint4 y_last{};
    std::size_t gr_last = 0;
    int dim_last = 0;

    if (has_own) {
        for (std::uint32_t idx = slot; idx < idx_last; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(my_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            const std::size_t off = (gr * kHidden + dim) * sizeof(Bf16Bits);
            const uint4 packed = xchg::multimem_sum_bf16_8(mc_in + off);
            xchg::multimem_st_u4(mc_out + off, packed);
            fused_final_collapse_chunk(p, gr, dim, packed);
        }
        const std::uint32_t lr = idx_last / static_cast<std::uint32_t>(ChunksPerRow);
        const int ch = static_cast<int>(idx_last % static_cast<std::uint32_t>(ChunksPerRow));
        gr_last = static_cast<std::size_t>(my_begin + lr);
        dim_last = ch * ChunkDims + tid_dim;
        const std::size_t off = (gr_last * kHidden + dim_last) * sizeof(Bf16Bits);
        y_last = xchg::multimem_sum_bf16_8(mc_in + off);
        xchg::multimem_st_u4(mc_out + off, y_last);
    }
    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    if (has_own) {
        fused_final_collapse_chunk(p, gr_last, dim_last, y_last);
    }
    xchg::await_slot<Tp>(s, tid, slot + kPhase2SlotOffset, e);
    __syncthreads();

    const unsigned char* my_ag = uc_ag_target(s, e);
    for (int step = 1; step < Tp; ++step) {
        const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
        const std::uint32_t q_begin = shard_begin(rows, q, Tp);
        const std::uint32_t q_count = shard_begin(rows, q + 1, Tp) - q_begin;
        const std::uint32_t q_chunks = q_count * static_cast<std::uint32_t>(ChunksPerRow);
        for (std::uint32_t idx = slot; idx < q_chunks; idx += ctas) {
            const std::uint32_t lr = idx / static_cast<std::uint32_t>(ChunksPerRow);
            const int ch = static_cast<int>(idx % static_cast<std::uint32_t>(ChunksPerRow));
            const std::size_t gr = static_cast<std::size_t>(q_begin + lr);
            const int dim = ch * ChunkDims + tid_dim;
            const uint4 y_u4 = load_cg_u4_pipe(my_ag + (gr * kHidden + dim) * sizeof(Bf16Bits));
            fused_final_collapse_chunk(p, gr, dim, y_u4);
        }
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp>
inline void compute_balanced_dbuf_geometry(std::uint32_t rows, std::uint32_t max_ctas, std::uint32_t& chunk_rows_out,
                                           std::uint32_t& ctas_out) {
    const std::uint32_t max_chunk_rows = max_ctas * static_cast<std::uint32_t>(Tp);
    const std::uint32_t num_chunks = (rows + max_chunk_rows - 1u) / max_chunk_rows;
    const std::uint32_t denom = num_chunks * static_cast<std::uint32_t>(Tp);
    std::uint32_t chunk_shard = (rows + denom - 1u) / denom;
    if (chunk_shard > max_ctas) chunk_shard = max_ctas;
    if (chunk_shard == 0u) chunk_shard = 1u;
    chunk_rows_out = chunk_shard * static_cast<std::uint32_t>(Tp);
    ctas_out = chunk_shard;
}

inline std::uint32_t compute_balanced_pair_ctas(std::uint32_t shard_cap, std::uint32_t max_even_ctas) {
    const std::uint32_t max_pairs = max_even_ctas >> 1;
    if (shard_cap == 0u || max_pairs == 0u) return 0u;
    const std::uint32_t waves = (shard_cap + max_pairs - 1u) / max_pairs;
    const std::uint32_t balanced_pairs = (shard_cap + waves - 1u) / waves;
    const std::uint32_t pairs = balanced_pairs < max_pairs ? balanced_pairs : max_pairs;
    return pairs << 1;
}

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8>
cudaError_t launch_fused_p2p_post_pre_aux_impl(const PartialSource& s, const MhcPostPreParams& p, bool weight_is_f32,
                                               cudaStream_t stream) {
    const std::uint32_t shard_cap = shard_capacity(p.rows, Tp);
    const int tbo_cap = keel_deepseek_v41::get_tbo_comm_ctas();
    const bool tbo_capped = (tbo_cap > 0);
    const bool tbo_skip_dbuf = (tbo_cap > 0 && tbo_cap * Tp < 768);
    constexpr auto DbufKernel = exchange_two_step_p2p_post_pre_dbuf_kernel<Tp, XIsF32, HasAux, WriteFp8>;
    const std::uint32_t dbuf_max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<DbufKernel>(320));

    auto launch_block = [&]<auto Kernel, int Threads>(std::uint32_t ctas, std::size_t dyn_smem = 0u) -> cudaError_t {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(Threads);
        cfg.dynamicSmemBytes = dyn_smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, s, p, weight_is_f32);
    };

    if (!tbo_skip_dbuf && p.rows > dbuf_max_ctas * static_cast<std::uint32_t>(Tp)) {
        std::uint32_t chunk_rows = 0u, ctas = 0u;
        compute_balanced_dbuf_geometry<Tp>(p.rows, dbuf_max_ctas, chunk_rows, ctas);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(320);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, DbufKernel, s, p, weight_is_f32, chunk_rows);
    }
    if (!tbo_capped) {
        if constexpr (Tp == 4) {
            if (shard_cap >= 1u && shard_cap <= 80u) {
                if (mhc_ch4_overlap_enabled()) {
                    constexpr auto Ch4Kernel =
                        exchange_two_step_p2p_post_pre_ch4_kernel<4, XIsF32, HasAux, WriteFp8, true>;
                    const std::uint32_t max_quad =
                        cached_max_ar_ctas<Ch4Kernel, kMaxArCtas, kCh4OverlapSmemBytes>(320) & ~3u;
                    const std::uint32_t want4 = 4u * shard_cap;
                    const std::uint32_t ctas = want4 < max_quad ? want4 : max_quad;
                    if (ctas >= 4u) return launch_block.template operator()<Ch4Kernel, 320>(ctas, kCh4OverlapSmemBytes);
                } else {
                    constexpr auto Ch4Kernel =
                        exchange_two_step_p2p_post_pre_ch4_kernel<4, XIsF32, HasAux, WriteFp8, false>;
                    const std::uint32_t max_quad = cached_max_ar_ctas<Ch4Kernel>(320) & ~3u;
                    const std::uint32_t want4 = 4u * shard_cap;
                    const std::uint32_t ctas = want4 < max_quad ? want4 : max_quad;
                    if (ctas >= 4u) return launch_block.template operator()<Ch4Kernel, 320>(ctas);
                }
            }
        }
        constexpr auto Ch2Kernel2 = exchange_two_step_p2p_post_pre_ch2_kernel<Tp, XIsF32, HasAux, WriteFp8, 2>;
        const std::uint32_t max_even_2 = cached_max_ar_ctas<Ch2Kernel2>(320) & ~1u;
        const int ch2_mode = mhc_ch2_high_t_mode();
        const bool allow_ch2 =
            (ch2_mode != 0) ? (shard_cap <= max_even_2) : (2u * shard_cap <= max_even_2);
        if (max_even_2 >= 2u && shard_cap >= 1u && allow_ch2) {
            const std::uint32_t ctas =
                (ch2_mode == 2 && 2u * shard_cap > max_even_2) ? max_even_2
                                                               : compute_balanced_pair_ctas(shard_cap, max_even_2);
            if (ctas >= 2u) return launch_block.template operator()<Ch2Kernel2, 320>(ctas);
        }
    }
    constexpr auto Kernel = exchange_two_step_p2p_post_pre_kernel<Tp, XIsF32, HasAux, WriteFp8>;
    const std::uint32_t max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(320));
    const std::uint32_t ctas = shard_cap < max_ctas ? (shard_cap > 0u ? shard_cap : 1u) : max_ctas;
    return launch_block.template operator()<Kernel, 320>(ctas);
}

template <int Tp, bool XIsF32>
cudaError_t launch_fused_p2p_post_pre_impl(const PartialSource& s, const MhcPostPreParams& p, bool weight_is_f32,
                                           cudaStream_t stream) {
    if (p.engram_kv != nullptr) {
        const int tbo_cap = keel_deepseek_v41::get_tbo_comm_ctas();
        const bool tbo_skip_dbuf = (tbo_cap > 0 && tbo_cap * Tp < 768);
        constexpr auto DbufKernel = exchange_two_step_p2p_post_pre_engram_dbuf_kernel<Tp, XIsF32>;
        const std::uint32_t dbuf_max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<DbufKernel>(320));
        if (!tbo_skip_dbuf && p.rows > dbuf_max_ctas * static_cast<std::uint32_t>(Tp)) {
            std::uint32_t chunk_rows = 0u, ctas = 0u;
            compute_balanced_dbuf_geometry<Tp>(p.rows, dbuf_max_ctas, chunk_rows, ctas);
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(ctas);
            cfg.blockDim = dim3(320);
            cfg.stream = stream;
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            return cudaLaunchKernelEx(&cfg, DbufKernel, s, p, weight_is_f32, chunk_rows);
        }
        constexpr auto Kernel = exchange_two_step_p2p_post_pre_engram_kernel<Tp, XIsF32>;
        const std::uint32_t shard_cap = shard_capacity(p.rows, Tp);
        const std::uint32_t max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(320));
        const std::uint32_t ctas = shard_cap < max_ctas ? (shard_cap > 0u ? shard_cap : 1u) : max_ctas;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(320);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, s, p, weight_is_f32);
    }
    const bool has_aux = (p.aux_out != nullptr);
    const bool write_fp8 = (p.fp8_out != nullptr || p.fp8_tok_out != nullptr);
    if (write_fp8) {
        return has_aux ? launch_fused_p2p_post_pre_aux_impl<Tp, XIsF32, true, true>(s, p, weight_is_f32, stream)
                       : launch_fused_p2p_post_pre_aux_impl<Tp, XIsF32, false, true>(s, p, weight_is_f32, stream);
    }
    return has_aux ? launch_fused_p2p_post_pre_aux_impl<Tp, XIsF32, true, false>(s, p, weight_is_f32, stream)
                   : launch_fused_p2p_post_pre_aux_impl<Tp, XIsF32, false, false>(s, p, weight_is_f32, stream);
}

template <int Tp, int K, bool HasAux, bool WriteFp8>
cudaError_t launch_fused_p2p_combine_post_pre_aux_impl(const PartialSource& s, const MhcPostPreParams& p,
                                                       bool weight_is_f32, cudaStream_t stream) {
    const std::uint32_t shard_cap = shard_capacity(p.rows, Tp);
    const int tbo_cap = keel_deepseek_v41::get_tbo_comm_ctas();
    const bool tbo_capped = (tbo_cap > 0);
    const bool tbo_skip_dbuf = (tbo_cap > 0 && tbo_cap * Tp < 768);
    constexpr auto DbufKernel = exchange_two_step_p2p_combine_post_pre_dbuf_kernel<Tp, K, HasAux, WriteFp8>;
    const std::uint32_t dbuf_max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<DbufKernel>(320));

    auto launch_block = [&]<auto Kernel, int Threads>(std::uint32_t ctas, std::size_t dyn_smem = 0u) -> cudaError_t {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(Threads);
        cfg.dynamicSmemBytes = dyn_smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, s, p, weight_is_f32);
    };

    const std::uint32_t cap_thresh = dbuf_max_ctas * static_cast<std::uint32_t>(Tp);
    const std::uint32_t dbuf_thresh = (Tp == 4 && !tbo_capped) ? 1536u : cap_thresh;
    if (!tbo_skip_dbuf && p.rows > dbuf_thresh) {
        std::uint32_t chunk_rows = 0u, ctas = 0u;
        compute_balanced_dbuf_geometry<Tp>(p.rows, dbuf_max_ctas, chunk_rows, ctas);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(320);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, DbufKernel, s, p, weight_is_f32, chunk_rows);
    }
    if (!tbo_capped) {
        const int ch2_mode = mhc_ch2_high_t_mode();
        if constexpr (Tp == 4) {
            if (shard_cap >= 1u && shard_cap <= 80u) {
                if (mhc_ch4_overlap_enabled()) {
                    constexpr auto Ch4Kernel =
                        exchange_two_step_p2p_combine_post_pre_ch4_kernel<4, K, HasAux, WriteFp8, true>;
                    const std::uint32_t max_quad =
                        cached_max_ar_ctas<Ch4Kernel, kMaxArCtas, kCh4OverlapSmemBytes>(320) & ~3u;
                    const std::uint32_t want4 = 4u * shard_cap;
                    const std::uint32_t ctas = want4 < max_quad ? want4 : max_quad;
                    if (ctas >= 4u) return launch_block.template operator()<Ch4Kernel, 320>(ctas, kCh4OverlapSmemBytes);
                } else {
                    constexpr auto Ch4Kernel =
                        exchange_two_step_p2p_combine_post_pre_ch4_kernel<4, K, HasAux, WriteFp8, false>;
                    const std::uint32_t max_quad = cached_max_ar_ctas<Ch4Kernel>(320) & ~3u;
                    const std::uint32_t want4 = 4u * shard_cap;
                    const std::uint32_t ctas = want4 < max_quad ? want4 : max_quad;
                    if (ctas >= 4u) return launch_block.template operator()<Ch4Kernel, 320>(ctas);
                }
            }
            if (ch2_mode == 0 && shard_cap > 128u && p.combine.slots_is_bf16) {
                constexpr auto Kernel = exchange_two_step_p2p_combine_post_pre_kernel<4, K, HasAux, WriteFp8>;
                const std::uint32_t max_ctas = cached_max_ar_ctas<Kernel>(320);
                const std::uint32_t ctas = shard_cap < max_ctas ? shard_cap : max_ctas;
                return launch_block.template operator()<Kernel, 320>(ctas);
            }
            constexpr auto Ch2Kernel2 = exchange_two_step_p2p_combine_post_pre_ch2_kernel<4, K, HasAux, WriteFp8, 2>;
            const std::uint32_t max_even_2 = cached_max_ar_ctas<Ch2Kernel2>(320) & ~1u;
            const bool allow_ch2 =
                (ch2_mode != 0) ? (shard_cap >= 1u) : (shard_cap >= 1u && (shard_cap <= 128u || shard_cap > 160u));
            if (max_even_2 >= 2u && allow_ch2) {
                const std::uint32_t ctas =
                    (ch2_mode == 2 && 2u * shard_cap > max_even_2) ? max_even_2
                                                                   : compute_balanced_pair_ctas(shard_cap, max_even_2);
                if (ctas >= 2u) return launch_block.template operator()<Ch2Kernel2, 320>(ctas);
            }
        } else {
            constexpr auto Ch2Kernel2 = exchange_two_step_p2p_combine_post_pre_ch2_kernel<Tp, K, HasAux, WriteFp8, 2>;
            const std::uint32_t max_even_2 = cached_max_ar_ctas<Ch2Kernel2>(320) & ~1u;
            const bool allow_ch2 =
                (ch2_mode != 0) ? (shard_cap <= max_even_2) : (2u * shard_cap <= max_even_2);
            if (max_even_2 >= 2u && shard_cap >= 1u && allow_ch2) {
                const std::uint32_t ctas = compute_balanced_pair_ctas(shard_cap, max_even_2);
                if (ctas >= 2u) return launch_block.template operator()<Ch2Kernel2, 320>(ctas);
            }
        }
    }
    constexpr auto Kernel = exchange_two_step_p2p_combine_post_pre_kernel<Tp, K, HasAux, WriteFp8>;
    const std::uint32_t max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(320));
    const std::uint32_t ctas = shard_cap < max_ctas ? (shard_cap > 0u ? shard_cap : 1u) : max_ctas;
    return launch_block.template operator()<Kernel, 320>(ctas);
}

template <int Tp, int K>
cudaError_t launch_fused_p2p_combine_post_pre_impl(const PartialSource& s, const MhcPostPreParams& p,
                                                   bool weight_is_f32, cudaStream_t stream) {
    if (p.engram_kv != nullptr) {
        const int tbo_cap = keel_deepseek_v41::get_tbo_comm_ctas();
        const bool tbo_skip_dbuf = (tbo_cap > 0 && tbo_cap * Tp < 768);
        constexpr auto DbufKernel = exchange_two_step_p2p_combine_post_pre_engram_dbuf_kernel<Tp, K>;
        const std::uint32_t dbuf_max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<DbufKernel>(320));
        if (!tbo_skip_dbuf && p.rows > dbuf_max_ctas * static_cast<std::uint32_t>(Tp)) {
            std::uint32_t chunk_rows = 0u, ctas = 0u;
            compute_balanced_dbuf_geometry<Tp>(p.rows, dbuf_max_ctas, chunk_rows, ctas);
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(ctas);
            cfg.blockDim = dim3(320);
            cfg.stream = stream;
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            return cudaLaunchKernelEx(&cfg, DbufKernel, s, p, weight_is_f32, chunk_rows);
        }
        constexpr auto Kernel = exchange_two_step_p2p_combine_post_pre_engram_kernel<Tp, K>;
        const std::uint32_t shard_cap = shard_capacity(p.rows, Tp);
        const std::uint32_t max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(320));
        const std::uint32_t ctas = shard_cap < max_ctas ? (shard_cap > 0u ? shard_cap : 1u) : max_ctas;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(320);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, s, p, weight_is_f32);
    }
    const bool has_aux = (p.aux_out != nullptr);
    const bool write_fp8 = (p.fp8_out != nullptr || p.fp8_tok_out != nullptr);
    if (write_fp8) {
        return has_aux ? launch_fused_p2p_combine_post_pre_aux_impl<Tp, K, true, true>(s, p, weight_is_f32, stream)
                       : launch_fused_p2p_combine_post_pre_aux_impl<Tp, K, false, true>(s, p, weight_is_f32, stream);
    }
    return has_aux ? launch_fused_p2p_combine_post_pre_aux_impl<Tp, K, true, false>(s, p, weight_is_f32, stream)
                   : launch_fused_p2p_combine_post_pre_aux_impl<Tp, K, false, false>(s, p, weight_is_f32, stream);
}

template <int Tp, bool XIsF32, bool HasAux, bool WriteFp8>
cudaError_t launch_fused_nvls_post_pre_aux_impl(const PartialSource& s, const MhcPostPreParams& p, bool weight_is_f32,
                                                cudaStream_t stream) {
    const std::uint32_t shard_cap = shard_capacity(p.rows, Tp);
    const int tbo_cap = keel_deepseek_v41::get_tbo_comm_ctas();
    const bool tbo_capped = (tbo_cap > 0);
    const bool tbo_skip_dbuf = (tbo_cap > 0 && tbo_cap * Tp < 768);
    constexpr auto DbufKernel = exchange_nvls_post_pre_dbuf_kernel<Tp, XIsF32, HasAux, WriteFp8>;
    const std::uint32_t dbuf_max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<DbufKernel>(320));
    if (!tbo_skip_dbuf && p.rows > dbuf_max_ctas * static_cast<std::uint32_t>(Tp)) {
        std::uint32_t chunk_rows = 0u, ctas = 0u;
        compute_balanced_dbuf_geometry<Tp>(p.rows, dbuf_max_ctas, chunk_rows, ctas);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(320);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, DbufKernel, s, p, weight_is_f32, chunk_rows);
    }
    auto launch_block = [&]<auto Kernel, int Threads>(std::uint32_t ctas) -> cudaError_t {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(Threads);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, s, p, weight_is_f32);
    };
    if (!tbo_capped) {
        if constexpr (Tp == 4) {
            if (shard_cap >= 1u && shard_cap <= 80u) {
                constexpr auto Ch4Kernel = exchange_two_step_nvls_post_pre_ch4_kernel<4, XIsF32, HasAux, WriteFp8>;
                const std::uint32_t max_quad = cached_max_ar_ctas<Ch4Kernel>(320) & ~3u;
                const std::uint32_t want4 = 4u * shard_cap;
                const std::uint32_t ctas = want4 < max_quad ? want4 : max_quad;
                if (ctas >= 4u) return launch_block.template operator()<Ch4Kernel, 320>(ctas);
            }
        }
        constexpr auto Ch2Kernel = exchange_two_step_nvls_post_pre_ch2_kernel<Tp, XIsF32, HasAux, WriteFp8>;
        const std::uint32_t max_even = cached_max_ar_ctas<Ch2Kernel>(320) & ~1u;
        if (max_even >= 2u && shard_cap >= 1u && 2u * shard_cap <= max_even) {
            const std::uint32_t ctas = compute_balanced_pair_ctas(shard_cap, max_even);
            if (ctas >= 2u) return launch_block.template operator()<Ch2Kernel, 320>(ctas);
        }
    }
    constexpr auto Ch1Kernel = exchange_two_step_nvls_post_pre_ch1_kernel<Tp, XIsF32, HasAux, WriteFp8>;
    const std::uint32_t max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Ch1Kernel>(320));
    const std::uint32_t ctas = shard_cap < max_ctas ? (shard_cap > 0u ? shard_cap : 1u) : max_ctas;
    return launch_block.template operator()<Ch1Kernel, 320>(ctas);
}

// ============================================================================
// Small-T One-Shot NVLS SHARP + Fused mHC Post-Pre / Combine (TP8, T <= 24)
// ============================================================================
// Single cross-GPU slot barrier + single hardware multimem.ld_reduce per row,
// overlapping local residual loads and res_mix FMAs inside the barrier RTT.
// Eliminates 7-way Lamport P2P fanout/polling/clearing and Two-Step AG hops.

template <int Tp, bool XIsF32, int Cluster, bool HasEngram, bool IsCombine, int K>
__global__ void __launch_bounds__(32 * (kChunkSlices / Cluster))
    exchange_oneshot_nvls_core_kernel(const __grid_constant__ PartialSource s,
                                      const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    constexpr int Warps = kChunkSlices / Cluster;
    static_assert(kChunkSlices % Cluster == 0);
    static_assert(Tp == 4 || Tp == 8);
    static_assert(!IsCombine || (K == 3 || K == 6));

    namespace cg = cooperative_groups;

    __shared__ std::uint32_t s_epoch;
    __shared__ float s_xsq[kChunkSlices];
    __shared__ float s_amax[kChunkSlices];
    __shared__ float s_eng_warps[HasEngram ? Warps : 1][HasEngram ? 12 : 1];
    __shared__ float s_eng_cluster[HasEngram ? Cluster : 1][HasEngram ? 12 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int cr = 0;
    if constexpr (Cluster > 1) {
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
        cr = static_cast<int>(cg::this_cluster().block_rank());
    }
    const int slice = cr * Warps + warp;
    const int dim = slice * kChunkWarpDims + lane * kChunkDims;
    const std::uint32_t slot = blockIdx.x;
    const std::uint32_t ctas = gridDim.x;
    const std::size_t row =
        static_cast<std::size_t>((Cluster > 1) ? (blockIdx.x / static_cast<std::uint32_t>(Cluster)) : blockIdx.x);

    float nw[8];
    if (weight_is_f32) {
        load_weight_8<float>(p.norm_weight, dim, nw);
    } else {
        load_weight_8<Bf16Bits>(p.norm_weight, dim, nw);
    }

    pdl_wait();

    if (tid == 0) s_epoch = xchg::read_epoch(s);
    __syncthreads();
    const std::uint32_t e = s_epoch;

    unsigned char* my_uc =
        static_cast<unsigned char*>(s.unicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;
    const unsigned char* mc_in =
        static_cast<const unsigned char*>(s.multicast) + static_cast<std::size_t>(e & 1u) * s.parity_stride;

    // Phase 1: Stage this rank's slice into local unicast[e & 1] (zero remote writes).
    if constexpr (IsCombine) {
        std::uint32_t order = 0u;
        if (lane == 0) order = combine_row_order_masked<K>(p.combine.topk_ids + row * K);
        order = __shfl_sync(kFullMask, order, 0);
        const uint4 own = combine_slots_to_bf16_u4<K>(p.combine, row, dim, order);
        const std::size_t off = (row * kHidden + dim) * sizeof(Bf16Bits);
        *reinterpret_cast<uint4*>(my_uc + off) = own;
    } else if constexpr (XIsF32) {
        const std::size_t off0 = (row * kHidden + dim) * sizeof(float);
        const uint4 own0 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + off0);
        const uint4 own1 = load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + off0 + 16u);
        *reinterpret_cast<uint4*>(my_uc + off0) = own0;
        *reinterpret_cast<uint4*>(my_uc + off0 + 16u) = own1;
    } else {
        const std::size_t off = (row * kHidden + dim) * sizeof(Bf16Bits);
        *reinterpret_cast<uint4*>(my_uc + off) =
            load_noalloc_u4_pipe(static_cast<const unsigned char*>(p.x) + off);
    }

    __syncthreads();
    xchg::publish_slot<Tp>(s, tid, slot, e);

    // Hide residual HBM loads and res_mix @ residual (128 FMAs) inside cross-GPU barrier RTT.
    const Bf16Bits* r_in_row = p.residual_in + row * kFlat;
    uint4 r_raw[kStreams];
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        r_raw[j] = load_nc_u4_pipe(r_in_row + static_cast<std::size_t>(j) * kHidden + dim);
    }
    float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
    load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);
    float r_in[kStreams][8], r_base[kStreams][8];
#pragma unroll
    for (int j = 0; j < kStreams; ++j) unpack_bf16_8(r_raw[j], r_in[j]);
    hc_post_res_8(r_in, comb_c, r_base);

    xchg::await_slot<Tp>(s, tid, slot, e);
    __syncthreads();

    // Phase 2: Single in-network NVLS SHARP reduction directly into registers.
    float y[8];
    if constexpr (!IsCombine && XIsF32) {
        const std::size_t off0 = (row * kHidden + dim) * sizeof(float);
        const float4 a = xchg::multimem_sum_f32_4(mc_in + off0);
        const float4 b = xchg::multimem_sum_f32_4(mc_in + off0 + 16u);
        y[0] = round_bf16(a.x);
        y[1] = round_bf16(a.y);
        y[2] = round_bf16(a.z);
        y[3] = round_bf16(a.w);
        y[4] = round_bf16(b.x);
        y[5] = round_bf16(b.y);
        y[6] = round_bf16(b.z);
        y[7] = round_bf16(b.w);
    } else {
        const std::size_t off = (row * kHidden + dim) * sizeof(Bf16Bits);
        const uint4 y_raw = xchg::multimem_sum_bf16_8(mc_in + off);
        unpack_bf16_8(y_raw, y);
    }

    maybe_store_reduced_y_f8(p, row, dim, y);
    float next[kStreams][8];
    hc_post_finish_8(y, r_base, post_c, next);

    if (p.aux_out != nullptr) {
        store_u4(p.aux_out + row * p.aux_row_stride + dim, stream_mean_8(next));
    }

    if constexpr (HasEngram) {
        if constexpr (Cluster > 1) {
            asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        }
        const Bf16Bits* kv_row = p.engram_kv + row * kEngramKv;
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
        if (tid < 12) {
            float cta_s = 0.0f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) cta_s = __fadd_rn(cta_s, s_eng_warps[w][tid]);
            s_eng_cluster[cr][tid] = cta_s;
        }
        __syncthreads();
        if constexpr (Cluster > 1) {
            cg::cluster_group cluster = cg::this_cluster();
            for (int idx = tid; idx < 12 * (Cluster - 1); idx += 32 * Warps) {
                const int peer_idx = idx / 12;
                const int peer = peer_idx + (peer_idx >= cr ? 1 : 0);
                const int k_i = idx % 12;
                *cluster.map_shared_rank(&s_eng_cluster[cr][k_i], peer) = s_eng_cluster[cr][k_i];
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
            for (int d = 0; d < 8; ++d) {
                next[j][d] = round_bf16(__fmaf_rn(g, val[d], next[j][d]));
            }
        }
    }

    float x_col[8];
    hc_pre_8(next, pre_c, x_col);
    const float warp_xsq = warp_sum(sq_sum_8(x_col));
    if constexpr (Cluster > 1) {
        cg::cluster_group cluster = cg::this_cluster();
        if constexpr (!HasEngram) {
            asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        }
        if (lane < Cluster) *cluster.map_shared_rank(&s_xsq[slice], lane) = warp_xsq;
        if (!p.norm_only) {
            store_residual_8(p.residual_out + row * kFlat, dim, next);
        }
        cluster.sync();
    } else {
        if (lane == 0) s_xsq[slice] = warp_xsq;
        if (!p.norm_only) {
            store_residual_8(p.residual_out + row * kFlat, dim, next);
        }
        __syncthreads();
    }

    const float total_xsq = warp_sum(lane < kChunkSlices ? s_xsq[lane] : 0.0f);
    const float rstd = rsqrtf(__fdiv_rn(total_xsq, static_cast<float>(kHidden)) + p.hp.norm_eps);
    float normed[8];
    rms_norm_8(x_col, nw, rstd, normed);
    if (!p.skip_bf16_normed) {
        store_u4(p.normed_out + row * kHidden + dim, pack_bf16_8(normed));
    }
    if (p.fp8_out != nullptr) {
        quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
    }
    if (p.fp8_tok_out != nullptr) {
        const float warp_amax = warp_max(amax_8(normed));
        if constexpr (Cluster > 1) {
            cg::cluster_group cluster = cg::this_cluster();
            if (lane < Cluster) *cluster.map_shared_rank(&s_amax[slice], lane) = warp_amax;
            cluster.sync();
        } else {
            if (lane == 0) s_amax[slice] = warp_amax;
            __syncthreads();
        }
        const float row_amax = warp_max(lane < kChunkSlices ? s_amax[lane] : 0.0f);
        if (cr == 0 && tid == 0) {
            p.fp8_tok_scale_out[row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
        }
        quant_store_fp8_tok_8(normed, row_amax, p.fp8_tok_out, row, dim);
    }
    if (slot == 0u && p.fp8_out != nullptr) {
        zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
    __syncthreads();
    if (tid == 0) xchg::arrive(s, ctas, e);
    pdl_trigger();
}

template <int Tp, bool XIsF32, int Cluster, bool HasEngram, bool IsCombine, int K>
cudaError_t launch_oneshot_nvls_core_typed(const PartialSource& s, const MhcPostPreParams& p, bool weight_is_f32,
                                           cudaStream_t stream) {
    constexpr int kBlockThreads = 32 * (kChunkSlices / Cluster);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(p.rows * static_cast<std::uint32_t>(Cluster));
    cfg.blockDim = dim3(static_cast<unsigned>(kBlockThreads));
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
        return cudaLaunchKernelEx(&cfg, exchange_oneshot_nvls_core_kernel<Tp, XIsF32, Cluster, HasEngram, IsCombine, K>,
                                  s, p, weight_is_f32);
    } else {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, exchange_oneshot_nvls_core_kernel<Tp, XIsF32, 1, HasEngram, IsCombine, K>,
                                  s, p, weight_is_f32);
    }
}

template <int Tp, bool XIsF32, bool IsCombine, int K>
cudaError_t launch_oneshot_nvls_dispatch(const PartialSource& s, const MhcPostPreParams& p, bool weight_is_f32,
                                         cudaStream_t stream) {
    const bool has_engram = (p.engram_kv != nullptr);
    if (p.rows <= 12u) {
        return has_engram
                   ? launch_oneshot_nvls_core_typed<Tp, XIsF32, 5, true, IsCombine, K>(s, p, weight_is_f32, stream)
                   : launch_oneshot_nvls_core_typed<Tp, XIsF32, 5, false, IsCombine, K>(s, p, weight_is_f32, stream);
    }
    return has_engram
               ? launch_oneshot_nvls_core_typed<Tp, XIsF32, 2, true, IsCombine, K>(s, p, weight_is_f32, stream)
               : launch_oneshot_nvls_core_typed<Tp, XIsF32, 2, false, IsCombine, K>(s, p, weight_is_f32, stream);
}

template <int Tp, bool XIsF32>
cudaError_t launch_fused_nvls_post_pre_impl(const PartialSource& s, const MhcPostPreParams& p, bool weight_is_f32,
                                            cudaStream_t stream) {
    if constexpr (Tp == 8) {
        if (p.rows <= 24u) {
            return launch_oneshot_nvls_dispatch<8, XIsF32, false, 6>(s, p, weight_is_f32, stream);
        }
    }
    if (p.engram_kv != nullptr) {
        constexpr auto Kernel = exchange_two_step_nvls_post_pre_engram_kernel<Tp, XIsF32>;
        const std::uint32_t shard_cap = shard_capacity(p.rows, Tp);
        const std::uint32_t max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(320));
        const std::uint32_t ctas = shard_cap < max_ctas ? (shard_cap > 0u ? shard_cap : 1u) : max_ctas;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(320);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, s, p, weight_is_f32);
    }
    const bool has_aux = (p.aux_out != nullptr);
    const bool write_fp8 = (p.fp8_out != nullptr || p.fp8_tok_out != nullptr);
    if (write_fp8) {
        return has_aux ? launch_fused_nvls_post_pre_aux_impl<Tp, XIsF32, true, true>(s, p, weight_is_f32, stream)
                       : launch_fused_nvls_post_pre_aux_impl<Tp, XIsF32, false, true>(s, p, weight_is_f32, stream);
    }
    return has_aux ? launch_fused_nvls_post_pre_aux_impl<Tp, XIsF32, true, false>(s, p, weight_is_f32, stream)
                   : launch_fused_nvls_post_pre_aux_impl<Tp, XIsF32, false, false>(s, p, weight_is_f32, stream);
}

template <int Tp, int K, bool HasAux, bool WriteFp8>
cudaError_t launch_fused_nvls_combine_post_pre_aux_impl(const PartialSource& s, const MhcPostPreParams& p,
                                                        bool weight_is_f32, cudaStream_t stream) {
    const std::uint32_t shard_cap = shard_capacity(p.rows, Tp);
    const int tbo_cap = keel_deepseek_v41::get_tbo_comm_ctas();
    const bool tbo_capped = (tbo_cap > 0);
    const bool tbo_skip_dbuf = (tbo_cap > 0 && tbo_cap * Tp < 768);
    constexpr auto DbufKernel = exchange_nvls_combine_post_pre_dbuf_kernel<Tp, K, HasAux, WriteFp8>;
    const std::uint32_t dbuf_max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<DbufKernel>(320));
    if (!tbo_skip_dbuf && p.rows > dbuf_max_ctas * static_cast<std::uint32_t>(Tp)) {
        std::uint32_t chunk_rows = 0u, ctas = 0u;
        compute_balanced_dbuf_geometry<Tp>(p.rows, dbuf_max_ctas, chunk_rows, ctas);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(320);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, DbufKernel, s, p, weight_is_f32, chunk_rows);
    }
    auto launch_block = [&]<auto Kernel, int Threads>(std::uint32_t ctas) -> cudaError_t {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(Threads);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, s, p, weight_is_f32);
    };
    if (!tbo_capped) {
        if constexpr (Tp == 4) {
            if (shard_cap >= 1u && shard_cap <= 80u) {
                constexpr auto Ch4Kernel = exchange_two_step_nvls_combine_post_pre_ch4_kernel<4, K, HasAux, WriteFp8>;
                const std::uint32_t max_quad = cached_max_ar_ctas<Ch4Kernel>(320) & ~3u;
                const std::uint32_t want4 = 4u * shard_cap;
                const std::uint32_t ctas = want4 < max_quad ? want4 : max_quad;
                if (ctas >= 4u) return launch_block.template operator()<Ch4Kernel, 320>(ctas);
            }
        }
        constexpr auto Ch2Kernel = exchange_two_step_nvls_combine_post_pre_ch2_kernel<Tp, K, HasAux, WriteFp8>;
        const std::uint32_t max_even = cached_max_ar_ctas<Ch2Kernel>(320) & ~1u;
        if (max_even >= 2u && shard_cap >= 1u && 2u * shard_cap <= max_even) {
            const std::uint32_t ctas = compute_balanced_pair_ctas(shard_cap, max_even);
            if (ctas >= 2u) return launch_block.template operator()<Ch2Kernel, 320>(ctas);
        }
    }
    constexpr auto Ch1Kernel = exchange_two_step_nvls_combine_post_pre_ch1_kernel<Tp, K, HasAux, WriteFp8>;
    const std::uint32_t max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Ch1Kernel>(320));
    const std::uint32_t ctas = shard_cap < max_ctas ? (shard_cap > 0u ? shard_cap : 1u) : max_ctas;
    return launch_block.template operator()<Ch1Kernel, 320>(ctas);
}

template <int Tp, int K>
cudaError_t launch_fused_nvls_combine_post_pre_impl(const PartialSource& s, const MhcPostPreParams& p,
                                                    bool weight_is_f32, cudaStream_t stream) {
    if constexpr (Tp == 8) {
        if (p.rows <= 24u) {
            return launch_oneshot_nvls_dispatch<8, false, true, K>(s, p, weight_is_f32, stream);
        }
    }
    if (p.engram_kv != nullptr) {
        constexpr auto Kernel = exchange_two_step_nvls_combine_post_pre_engram_kernel<Tp, K>;
        const std::uint32_t shard_cap = shard_capacity(p.rows, Tp);
        const std::uint32_t max_ctas = apply_tbo_comm_cta_cap(cached_max_ar_ctas<Kernel>(320));
        const std::uint32_t ctas = shard_cap < max_ctas ? (shard_cap > 0u ? shard_cap : 1u) : max_ctas;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(ctas);
        cfg.blockDim = dim3(320);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, s, p, weight_is_f32);
    }
    const bool has_aux = (p.aux_out != nullptr);
    const bool write_fp8 = (p.fp8_out != nullptr || p.fp8_tok_out != nullptr);
    if (write_fp8) {
        return has_aux ? launch_fused_nvls_combine_post_pre_aux_impl<Tp, K, true, true>(s, p, weight_is_f32, stream)
                       : launch_fused_nvls_combine_post_pre_aux_impl<Tp, K, false, true>(s, p, weight_is_f32, stream);
    }
    return has_aux ? launch_fused_nvls_combine_post_pre_aux_impl<Tp, K, true, false>(s, p, weight_is_f32, stream)
                   : launch_fused_nvls_combine_post_pre_aux_impl<Tp, K, false, false>(s, p, weight_is_f32, stream);
}

template <int Tp, bool XIsF32, int ChunksPerRow>
cudaError_t launch_fused_nvls_final_collapse_impl(const PartialSource& s, const MhcFinalCollapseParams& p,
                                                  std::uint32_t soft_max_ctas, cudaStream_t stream) {
    constexpr auto Kernel = exchange_two_step_nvls_final_collapse_kernel<Tp, XIsF32, ChunksPerRow>;
    constexpr int Threads = ArChunkTraits<ChunksPerRow>::kThreads;
    const std::uint32_t total_chunks = shard_capacity(p.rows, Tp) * static_cast<std::uint32_t>(ChunksPerRow);
    const std::uint32_t hw_cap = cached_max_ar_ctas<Kernel>(Threads);
    const std::uint32_t max_ctas = soft_max_ctas < hw_cap ? soft_max_ctas : hw_cap;
    const std::uint32_t ctas = total_chunks < max_ctas ? (total_chunks > 0u ? total_chunks : 1u) : max_ctas;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(Threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, Kernel, s, p);
}

template <int Tp, int ChunksPerRow, int K>
cudaError_t launch_fused_nvls_combine_final_collapse_impl(const PartialSource& s, const MhcFinalCollapseParams& p,
                                                          std::uint32_t soft_max_ctas, cudaStream_t stream) {
    constexpr auto Kernel = exchange_two_step_nvls_combine_final_collapse_kernel<Tp, ChunksPerRow, K>;
    constexpr int Threads = ArChunkTraits<ChunksPerRow>::kThreads;
    const std::uint32_t total_chunks = shard_capacity(p.rows, Tp) * static_cast<std::uint32_t>(ChunksPerRow);
    const std::uint32_t hw_cap = cached_max_ar_ctas<Kernel>(Threads);
    const std::uint32_t max_ctas = soft_max_ctas < hw_cap ? soft_max_ctas : hw_cap;
    const std::uint32_t ctas = total_chunks < max_ctas ? (total_chunks > 0u ? total_chunks : 1u) : max_ctas;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(Threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, Kernel, s, p);
}

template <int Tp, bool XIsF32, int ChunksPerRow>
cudaError_t launch_fused_p2p_final_collapse_impl(const PartialSource& s, const MhcFinalCollapseParams& p,
                                                 std::uint32_t soft_max_ctas, cudaStream_t stream) {
    constexpr auto Kernel = exchange_two_step_p2p_final_collapse_kernel<Tp, XIsF32, ChunksPerRow>;
    constexpr int Threads = ArChunkTraits<ChunksPerRow>::kThreads;
    const std::uint32_t total_chunks = shard_capacity(p.rows, Tp) * static_cast<std::uint32_t>(ChunksPerRow);
    const std::uint32_t hw_cap = cached_max_ar_ctas<Kernel>(Threads);
    const std::uint32_t max_ctas = soft_max_ctas < hw_cap ? soft_max_ctas : hw_cap;
    const std::uint32_t ctas = total_chunks < max_ctas ? (total_chunks > 0u ? total_chunks : 1u) : max_ctas;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(Threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, Kernel, s, p);
}

template <int Tp, int ChunksPerRow, int K>
cudaError_t launch_fused_p2p_combine_final_collapse_impl(const PartialSource& s, const MhcFinalCollapseParams& p,
                                                         std::uint32_t soft_max_ctas, cudaStream_t stream) {
    constexpr auto Kernel = exchange_two_step_p2p_combine_final_collapse_kernel<Tp, ChunksPerRow, K>;
    constexpr int Threads = ArChunkTraits<ChunksPerRow>::kThreads;
    const std::uint32_t total_chunks = shard_capacity(p.rows, Tp) * static_cast<std::uint32_t>(ChunksPerRow);
    const std::uint32_t hw_cap = cached_max_ar_ctas<Kernel>(Threads);
    const std::uint32_t max_ctas = soft_max_ctas < hw_cap ? soft_max_ctas : hw_cap;
    const std::uint32_t ctas = total_chunks < max_ctas ? (total_chunks > 0u ? total_chunks : 1u) : max_ctas;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(Threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, Kernel, s, p);
}

template <int Tp, bool XIsF32>
cudaError_t dispatch_mode(const PartialSource& s, const void* x_partial, std::uint32_t rows, CommMode mode,
                          cudaStream_t stream) {
    if (mode == CommMode::kExchangeTwoStep) {
        return dispatch_two_step_p2p_ar<Tp, XIsF32>(s, x_partial, rows, stream);
    }
    if (mode == CommMode::kExchangeNvls) {
        if (s.multicast == nullptr || s.unicast == nullptr || s.multicast_ag == nullptr) return cudaErrorNotSupported;
        return dispatch_two_step_nvls_ar<Tp, XIsF32>(s, x_partial, rows, stream);
    }
    const dim3 grid(kExchangeGroups, static_cast<unsigned>(s.fixed_row_blocks));
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(kExchangeThreads);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    switch (mode) {
        case CommMode::kExchangeLamport:
            if (rows > s.lamport_capacity) return cudaErrorInvalidValue;
            return cudaLaunchKernelEx(&cfg, exchange_lamport_ar_kernel<Tp, XIsF32>, s, x_partial, rows);
        case CommMode::kExchangePull:
            return cudaLaunchKernelEx(&cfg, exchange_pull_ar_kernel<Tp, XIsF32>, s, x_partial, rows);
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace

cudaError_t launch_mhc_exchange_ar(const PartialSource& source, const void* x_partial, std::uint32_t rows, int tp,
                                   bool x_is_f32, CommMode mode, cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    if (rows > source.capacity) return cudaErrorInvalidValue;
    if (tp == 4) {
        return x_is_f32 ? dispatch_mode<4, true>(source, x_partial, rows, mode, stream)
                        : dispatch_mode<4, false>(source, x_partial, rows, mode, stream);
    }
    if (tp == 8) {
        return x_is_f32 ? dispatch_mode<8, true>(source, x_partial, rows, mode, stream)
                        : dispatch_mode<8, false>(source, x_partial, rows, mode, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_exchange_ar_combine(const PartialSource& source, const MhcCombineParams& combine,
                                           std::uint32_t rows, int tp, CommMode mode, cudaStream_t stream) {
    if (rows == 0) return cudaSuccess;
    if (rows > source.capacity) return cudaErrorInvalidValue;
    if (combine.top_k != 6 && combine.top_k != 3) return cudaErrorInvalidValue;
    if (tp == 4) {
        return (combine.top_k == 6) ? dispatch_exchange_combine<4, 6>(source, combine, rows, mode, stream)
                                    : dispatch_exchange_combine<4, 3>(source, combine, rows, mode, stream);
    }
    if (tp == 8) {
        return (combine.top_k == 6) ? dispatch_exchange_combine<8, 6>(source, combine, rows, mode, stream)
                                    : dispatch_exchange_combine<8, 3>(source, combine, rows, mode, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_exchange_p2p_post_pre(const PartialSource& source, const MhcPostPreParams& params, int tp,
                                             bool x_is_f32, bool weight_is_f32, cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > source.capacity) return cudaErrorInvalidValue;
    if (tp == 4) {
        return x_is_f32 ? launch_fused_p2p_post_pre_impl<4, true>(source, params, weight_is_f32, stream)
                        : launch_fused_p2p_post_pre_impl<4, false>(source, params, weight_is_f32, stream);
    }
    if (tp == 8) {
        return x_is_f32 ? launch_fused_p2p_post_pre_impl<8, true>(source, params, weight_is_f32, stream)
                        : launch_fused_p2p_post_pre_impl<8, false>(source, params, weight_is_f32, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_exchange_p2p_combine_post_pre(const PartialSource& source, const MhcPostPreParams& params,
                                                     int tp, bool weight_is_f32, cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > source.capacity) return cudaErrorInvalidValue;
    if (params.combine.top_k != 6 && params.combine.top_k != 3) return cudaErrorInvalidValue;
    if (tp == 4) {
        return (params.combine.top_k == 6)
                   ? launch_fused_p2p_combine_post_pre_impl<4, 6>(source, params, weight_is_f32, stream)
                   : launch_fused_p2p_combine_post_pre_impl<4, 3>(source, params, weight_is_f32, stream);
    }
    if (tp == 8) {
        return (params.combine.top_k == 6)
                   ? launch_fused_p2p_combine_post_pre_impl<8, 6>(source, params, weight_is_f32, stream)
                   : launch_fused_p2p_combine_post_pre_impl<8, 3>(source, params, weight_is_f32, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_exchange_p2p_final_collapse(const PartialSource& source, const MhcFinalCollapseParams& params,
                                                   int tp, bool x_is_f32, cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > source.capacity) return cudaErrorInvalidValue;
    const std::uint32_t shard_cap = shard_capacity(params.rows, tp);
    const std::uint32_t soft_cap = (shard_cap >= 64u) ? kMaxArCtas : 128u;
    auto dispatch_tp = [&]<int Tp>() -> cudaError_t {
        auto launch_dbuf = [&]<bool F32, bool HasAux>() -> cudaError_t {
            constexpr auto K = exchange_two_step_p2p_final_collapse_dbuf_kernel<Tp, F32, HasAux>;
            const std::uint32_t mc = cached_max_ar_ctas<K>(320);
            std::uint32_t chunk_rows = 0u, ctas = 0u;
            compute_balanced_dbuf_geometry<Tp>(params.rows, mc, chunk_rows, ctas);
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(ctas);
            cfg.blockDim = dim3(320);
            cfg.stream = stream;
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            return cudaLaunchKernelEx(&cfg, K, source, params, chunk_rows);
        };
        if (params.rows >= 512u * static_cast<std::uint32_t>(Tp)) {
            const bool has_aux = (params.aux_out != nullptr);
            if (x_is_f32) {
                return has_aux ? launch_dbuf.template operator()<true, true>()
                               : launch_dbuf.template operator()<true, false>();
            }
            return has_aux ? launch_dbuf.template operator()<false, true>()
                           : launch_dbuf.template operator()<false, false>();
        }
        if (x_is_f32) {
            if (shard_cap <= 12u)
                return launch_fused_p2p_final_collapse_impl<Tp, true, 10>(source, params, 128u, stream);
            if (shard_cap <= 64u)
                return launch_fused_p2p_final_collapse_impl<Tp, true, 5>(source, params, 128u, stream);
            return launch_fused_p2p_final_collapse_impl<Tp, true, 2>(source, params, soft_cap, stream);
        }
        if (shard_cap <= 12u)
            return launch_fused_p2p_final_collapse_impl<Tp, false, 10>(source, params, 128u, stream);
        if (shard_cap <= 64u)
            return launch_fused_p2p_final_collapse_impl<Tp, false, 5>(source, params, 128u, stream);
        return launch_fused_p2p_final_collapse_impl<Tp, false, 2>(source, params, soft_cap, stream);
    };
    if (tp == 4) return dispatch_tp.template operator()<4>();
    if (tp == 8) return dispatch_tp.template operator()<8>();
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_exchange_p2p_combine_final_collapse(const PartialSource& source,
                                                           const MhcFinalCollapseParams& params, int tp,
                                                           cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > source.capacity) return cudaErrorInvalidValue;
    if (params.combine.top_k != 6 && params.combine.top_k != 3) return cudaErrorInvalidValue;
    const std::uint32_t shard_cap = shard_capacity(params.rows, tp);
    const std::uint32_t soft_cap = (shard_cap >= 64u) ? kMaxArCtas : 128u;
    auto dispatch_tp_k = [&]<int Tp, int K>() -> cudaError_t {
        if (params.rows >= 4096u) {
            auto launch_dbuf = [&]<bool HasAux>() -> cudaError_t {
                constexpr auto DbufK = exchange_two_step_p2p_combine_final_collapse_dbuf_kernel<Tp, K, HasAux>;
                const std::uint32_t mc = cached_max_ar_ctas<DbufK>(320);
                std::uint32_t chunk_rows = 0u, ctas = 0u;
                compute_balanced_dbuf_geometry<Tp>(params.rows, mc, chunk_rows, ctas);
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(ctas);
                cfg.blockDim = dim3(320);
                cfg.stream = stream;
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                return cudaLaunchKernelEx(&cfg, DbufK, source, params, chunk_rows);
            };
            return (params.aux_out != nullptr) ? launch_dbuf.template operator()<true>()
                                               : launch_dbuf.template operator()<false>();
        }
        if (shard_cap <= 12u)
            return launch_fused_p2p_combine_final_collapse_impl<Tp, 5, K>(source, params, 128u, stream);
        if (shard_cap <= 32u)
            return launch_fused_p2p_combine_final_collapse_impl<Tp, 4, K>(source, params, 128u, stream);
        return launch_fused_p2p_combine_final_collapse_impl<Tp, 2, K>(source, params, soft_cap, stream);
    };
    if (tp == 4) {
        return (params.combine.top_k == 6) ? dispatch_tp_k.template operator()<4, 6>()
                                           : dispatch_tp_k.template operator()<4, 3>();
    }
    if (tp == 8) {
        return (params.combine.top_k == 6) ? dispatch_tp_k.template operator()<8, 6>()
                                           : dispatch_tp_k.template operator()<8, 3>();
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_exchange_nvls_post_pre(const PartialSource& source, const MhcPostPreParams& params, int tp,
                                              bool x_is_f32, bool weight_is_f32, cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > source.capacity) return cudaErrorInvalidValue;
    if (source.multicast == nullptr || source.unicast == nullptr || source.multicast_ag == nullptr ||
        source.unicast_ag == nullptr) {
        return cudaErrorNotSupported;
    }
    if (tp == 4) {
        return x_is_f32 ? launch_fused_nvls_post_pre_impl<4, true>(source, params, weight_is_f32, stream)
                        : launch_fused_nvls_post_pre_impl<4, false>(source, params, weight_is_f32, stream);
    }
    if (tp == 8) {
        return x_is_f32 ? launch_fused_nvls_post_pre_impl<8, true>(source, params, weight_is_f32, stream)
                        : launch_fused_nvls_post_pre_impl<8, false>(source, params, weight_is_f32, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_exchange_nvls_combine_post_pre(const PartialSource& source, const MhcPostPreParams& params,
                                                      int tp, bool weight_is_f32, cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > source.capacity) return cudaErrorInvalidValue;
    if (params.combine.top_k != 6 && params.combine.top_k != 3) return cudaErrorInvalidValue;
    if (source.multicast == nullptr || source.unicast == nullptr || source.multicast_ag == nullptr ||
        source.unicast_ag == nullptr) {
        return cudaErrorNotSupported;
    }
    if (tp == 4) {
        return (params.combine.top_k == 6)
                   ? launch_fused_nvls_combine_post_pre_impl<4, 6>(source, params, weight_is_f32, stream)
                   : launch_fused_nvls_combine_post_pre_impl<4, 3>(source, params, weight_is_f32, stream);
    }
    if (tp == 8) {
        return (params.combine.top_k == 6)
                   ? launch_fused_nvls_combine_post_pre_impl<8, 6>(source, params, weight_is_f32, stream)
                   : launch_fused_nvls_combine_post_pre_impl<8, 3>(source, params, weight_is_f32, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_exchange_nvls_final_collapse(const PartialSource& source, const MhcFinalCollapseParams& params,
                                                    int tp, bool x_is_f32, cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > source.capacity) return cudaErrorInvalidValue;
    if (source.multicast == nullptr || source.unicast == nullptr || source.multicast_ag == nullptr ||
        source.unicast_ag == nullptr) {
        return cudaErrorNotSupported;
    }
    const std::uint32_t shard_cap = shard_capacity(params.rows, tp);
    const std::uint32_t soft_cap = (shard_cap >= 64u) ? kMaxArCtas : 128u;
    auto dispatch_tp = [&]<int Tp>() -> cudaError_t {
        if (x_is_f32) {
            if (shard_cap <= 12u)
                return launch_fused_nvls_final_collapse_impl<Tp, true, 10>(source, params, 128u, stream);
            if (shard_cap <= 64u)
                return launch_fused_nvls_final_collapse_impl<Tp, true, 5>(source, params, 128u, stream);
            return launch_fused_nvls_final_collapse_impl<Tp, true, 2>(source, params, soft_cap, stream);
        }
        if (shard_cap <= 12u)
            return launch_fused_nvls_final_collapse_impl<Tp, false, 10>(source, params, 128u, stream);
        if (shard_cap <= 64u)
            return launch_fused_nvls_final_collapse_impl<Tp, false, 5>(source, params, 128u, stream);
        return launch_fused_nvls_final_collapse_impl<Tp, false, 2>(source, params, soft_cap, stream);
    };
    if (tp == 4) return dispatch_tp.template operator()<4>();
    if (tp == 8) return dispatch_tp.template operator()<8>();
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_exchange_nvls_combine_final_collapse(const PartialSource& source,
                                                            const MhcFinalCollapseParams& params, int tp,
                                                            cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > source.capacity) return cudaErrorInvalidValue;
    if (params.combine.top_k != 6 && params.combine.top_k != 3) return cudaErrorInvalidValue;
    if (source.multicast == nullptr || source.unicast == nullptr || source.multicast_ag == nullptr ||
        source.unicast_ag == nullptr) {
        return cudaErrorNotSupported;
    }
    const std::uint32_t shard_cap = shard_capacity(params.rows, tp);
    const std::uint32_t soft_cap = (shard_cap >= 64u) ? kMaxArCtas : 128u;
    auto dispatch_tp_k = [&]<int Tp, int K>() -> cudaError_t {
        if (shard_cap <= 12u)
            return launch_fused_nvls_combine_final_collapse_impl<Tp, 5, K>(source, params, 128u, stream);
        if (shard_cap <= 32u)
            return launch_fused_nvls_combine_final_collapse_impl<Tp, 4, K>(source, params, 128u, stream);
        return launch_fused_nvls_combine_final_collapse_impl<Tp, 2, K>(source, params, soft_cap, stream);
    };
    if (tp == 4) {
        return (params.combine.top_k == 6) ? dispatch_tp_k.template operator()<4, 6>()
                                           : dispatch_tp_k.template operator()<4, 3>();
    }
    if (tp == 8) {
        return (params.combine.top_k == 6) ? dispatch_tp_k.template operator()<8, 6>()
                                           : dispatch_tp_k.template operator()<8, 3>();
    }
    return cudaErrorInvalidValue;
}

}  // namespace keel_deepseek_v41::mhc
