#include "mhc_device.cuh"
#include "mhc_exchange_protocol.cuh"
#include "mhc_kernels.h"

#include <cooperative_groups.h>

#include <atomic>
#include <mutex>

namespace keel_deepseek_v41::mhc {

cudaError_t prepare_local_mhc_kernels();

namespace {

inline constexpr int kMaxSetupDevices = 64;
inline constexpr int kUnwatchedPolls = 256;

inline bool is_oneshot_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &cap_status);
    if (err == cudaErrorStreamCaptureImplicit) return true;
    return (err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
}

template <auto Kernel>
struct OneshotAttrCache {
    static inline std::atomic<bool> done[kMaxSetupDevices] = {};
    static inline int sm_count[kMaxSetupDevices] = {};
    static inline int max_active_clusters[kMaxSetupDevices] = {};
    static inline std::mutex mu;

    template <int Cluster, int BlockThreads = 0>
    static cudaError_t ensure(int& out_sms, int* out_max_clusters = nullptr, cudaStream_t stream = nullptr) {
        int device = 0;
        if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return e;
        if (device < 0 || device >= kMaxSetupDevices) return cudaErrorInvalidDevice;
        if (!done[device].load(std::memory_order_acquire)) {
            if (is_oneshot_stream_capturing(stream)) {
                return cudaErrorStreamCaptureUnsupported;
            }
            std::lock_guard<std::mutex> lock(mu);
            if (!done[device].load(std::memory_order_relaxed)) {
                if (is_oneshot_stream_capturing(stream)) {
                    return cudaErrorStreamCaptureUnsupported;
                }
                int count = 0;
                cudaError_t st = cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
                if (st != cudaSuccess || count <= 0) {
                    return (st != cudaSuccess) ? st : cudaErrorInvalidValue;
                }
                if constexpr (Cluster > 8) {
                    st = cudaFuncSetAttribute(Kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
                    if (st != cudaSuccess) return st;
                }
                int max_cl = (Cluster > 0 && count / Cluster > 0) ? (count / Cluster) : 1;
                if constexpr (Cluster > 1 && BlockThreads > 0) {
                    cudaLaunchConfig_t qcfg{};
                    qcfg.gridDim = dim3(static_cast<unsigned>(Cluster));
                    qcfg.blockDim = dim3(static_cast<unsigned>(BlockThreads));
                    cudaLaunchAttribute qattr{};
                    qattr.id = cudaLaunchAttributeClusterDimension;
                    qattr.val.clusterDim.x = Cluster;
                    qattr.val.clusterDim.y = 1;
                    qattr.val.clusterDim.z = 1;
                    qcfg.attrs = &qattr;
                    qcfg.numAttrs = 1;
                    int occ_cl = 0;
                    st = cudaOccupancyMaxActiveClusters(&occ_cl, Kernel, &qcfg);
                    if (st != cudaSuccess || occ_cl <= 0) {
                        return (st != cudaSuccess) ? st : cudaErrorLaunchOutOfResources;
                    }
                    max_cl = occ_cl;
                }
                sm_count[device] = count;
                max_active_clusters[device] = max_cl;
                done[device].store(true, std::memory_order_release);
            }
        }
        out_sms = sm_count[device];
        if (out_max_clusters != nullptr) *out_max_clusters = max_active_clusters[device];
        return cudaSuccess;
    }
};

__device__ __forceinline__ unsigned char* oneshot_slot(const PartialSource& s, int to, int from, std::uint32_t half) {
    return static_cast<unsigned char*>(s.lamport_inbox[to]) +
           static_cast<std::size_t>(half) * s.lamport_parity_stride +
           static_cast<std::size_t>(from) * s.lamport_slot_stride;
}

// ============================================================================
// Non-Cluster Single-CTA Oneshot (zero Cluster/DSM launch overhead!)
// ============================================================================
// 640 threads (20 warps/CTA, 1 CTA/row): 1 warp = 1 256-dim slice (uint4 16 B).
// Eliminates Hopper Cluster launch & barrier.cluster latency completely at
// T = 33..64 (where 1 CTA/row already saturates NVLink + HBM across 33-64 SMs!)
// while preserving exact epoch parity (2*slice, 2*slice+1) with all other
// Oneshot kernels.
template <int Tp, bool XIsF32, bool HasEngram>
__global__ void __launch_bounds__(32 * kChunkSlices)
    mhc_oneshot_u4_nomix_nocluster_kernel(const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);

    __shared__ float s_xsq[kChunkSlices];
    __shared__ float s_eng_warps[HasEngram ? kChunkSlices : 1][HasEngram ? 12 : 1];

    const PartialSource& s = p.partials;
    const int lane = threadIdx.x & 31;
    const int slice = threadIdx.x >> 5;
    const int dim = slice * kChunkWarpDims + lane * kChunkDims;

    float nw[8];
    if (weight_is_f32) {
        load_weight_8<float>(p.norm_weight, dim, nw);
    } else {
        load_weight_8<Bf16Bits>(p.norm_weight, dim, nw);
    }

    pdl_wait();
    pdl_trigger();

    for (std::uint32_t row = blockIdx.x; row < p.rows; row += gridDim.x) {
        const std::size_t ep_idx =
            static_cast<std::size_t>(row) * kWarpSlices + static_cast<std::size_t>(slice) * 2u;
        std::uint32_t uses = 0;
        if (lane == 0) {
            uses = s.epoch[ep_idx];
        }

        const std::size_t region_off =
            (static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(slice) * kChunkWarpDims) *
            sizeof(float);
        const std::size_t lane_off0 = region_off + static_cast<std::size_t>(lane) * sizeof(uint4);

        const Bf16Bits* r_in_row = p.residual_in + static_cast<std::size_t>(row) * kFlat;
        uint4 r_raw[kStreams];
        float post_c[kStreams], pre_c[kStreams];
        float r_base[Tp == 4 ? kStreams : 1][Tp == 4 ? 8 : 1];
        float y[8];
        std::uint32_t half = 0u;

        auto overlap_res_compute = [&]() {
            if (lane == 0) {
                s.epoch[ep_idx] = uses + 1u;
                s.epoch[ep_idx + 1u] = uses + 1u;
            }
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                r_raw[j] = load_nc_u4_pipe(r_in_row + static_cast<std::size_t>(j) * kHidden + dim);
            }
            if constexpr (Tp == 4) {
                float comb_c[kStreams][kStreams];
                load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);
                float r_in[kStreams][8];
#pragma unroll
                for (int j = 0; j < kStreams; ++j) unpack_bf16_8(r_raw[j], r_in[j]);
                hc_post_res_8(r_in, comb_c, r_base);
            }
        };

        if constexpr (XIsF32) {
            const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(float);
            const std::size_t lane_off1 = lane_off0 + 512u;
            const uint4 own0 = load_nc_u4_pipe(static_cast<const unsigned char*>(s.local) + in_off);
            const uint4 own1 = load_nc_u4_pipe(static_cast<const unsigned char*>(s.local) + in_off + sizeof(uint4));
            uses = __shfl_sync(kFullMask, uses, 0);
            half = uses & 1u;
            const uint4 enc0 = xchg::lamport_encode_f32(own0);
            const uint4 enc1 = xchg::lamport_encode_f32(own1);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* dst = oneshot_slot(s, q, s.rank, half);
                xchg::st_relaxed_sys_u4(dst + lane_off0, enc0);
                xchg::st_relaxed_sys_u4(dst + lane_off1, enc1);
            }
            // Hide epoch write + residual load + unpack + res_mix @ residual (128 FMAs) inside NVLink RTT!
            overlap_res_compute();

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
                    const unsigned char* src = oneshot_slot(s, s.rank, q, half);
                    const uint4 s0 = xchg::ld_relaxed_sys_u4(src + lane_off0);
                    const uint4 s1 = xchg::ld_relaxed_sys_u4(src + lane_off1);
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
                    const unsigned char* src = oneshot_slot(s, s.rank, q, half);
                    const uint4 s0 = xchg::ld_relaxed_sys_u4(src + lane_off0);
                    const uint4 s1 = xchg::ld_relaxed_sys_u4(src + lane_off1);
                    if (xchg::lamport_ready_u4(s0) && xchg::lamport_ready_u4(s1)) {
                        w0[q] = s0;
                        w1[q] = s1;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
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
            const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(Bf16Bits);
            const uint4 own = load_nc_u4_pipe(static_cast<const unsigned char*>(s.local) + in_off);
            uses = __shfl_sync(kFullMask, uses, 0);
            half = uses & 1u;
            const uint4 enc = xchg::lamport_encode_bf16_u4(own);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                xchg::st_relaxed_sys_u4(oneshot_slot(s, q, s.rank, half) + lane_off0, enc);
            }
            // Hide epoch write + residual load + unpack + res_mix @ residual (128 FMAs) inside NVLink RTT!
            overlap_res_compute();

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
                    const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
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
                    const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
                    if (xchg::lamport_ready_u4(seen)) {
                        w[q] = seen;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
            }

            float vals[Tp][8];
#pragma unroll
            for (int q = 0; q < Tp; ++q) unpack_bf16_8(w[q], vals[q]);
            xchg::rank_order_sum_8<Tp>(vals, y);
        }

        maybe_store_reduced_y_f8(p, static_cast<std::size_t>(row), dim, y);
        float next[kStreams][8];
        if constexpr (Tp == 4) {
            hc_post_finish_8(y, r_base, post_c, next);
        } else {
            float comb_c[kStreams][kStreams];
            load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);
            float r_in[kStreams][8];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) unpack_bf16_8(r_raw[j], r_in[j]);
            hc_post_8(y, r_in, post_c, comb_c, next);
        }

        if (p.aux_out != nullptr) {
            store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(next));
        }

        if constexpr (HasEngram) {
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
            if (lane < 12) s_eng_warps[slice][lane] = w_stat;
            __syncthreads();
            const bool masked_zero = (p.engram_mask != nullptr && p.engram_mask[row] == 0);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
                for (int w = 0; w < kChunkSlices; ++w) {
                    hh = __fadd_rn(hh, s_eng_warps[w][3 * j]);
                    kk = __fadd_rn(kk, s_eng_warps[w][3 * j + 1]);
                    dot = __fadd_rn(dot, s_eng_warps[w][3 * j + 2]);
                }
                const float g = engram_gate_scalar(hh, kk, dot, p.hp, masked_zero);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    next[j][d] = round_bf16(__fmaf_rn(g, val[d], next[j][d]));
                }
            }
        }

        if (!p.norm_only) {
            store_residual_8(p.residual_out + static_cast<std::size_t>(row) * kFlat, dim, next);
        }

        float x_col[8];
        hc_pre_8(next, pre_c, x_col);
        const float warp_xsq = warp_sum(sq_sum_8(x_col));
        if (lane == 0) s_xsq[slice] = warp_xsq;
        {
            const uint4 empty =
                make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != s.rank) {
                    unsigned char* dst = oneshot_slot(s, s.rank, q, half);
                    *reinterpret_cast<uint4*>(dst + lane_off0) = empty;
                    if constexpr (XIsF32) {
                        *reinterpret_cast<uint4*>(dst + lane_off0 + 512u) = empty;
                    }
                }
            }
        }
        __syncthreads();
        const float total_xsq = warp_sum(lane < kChunkSlices ? s_xsq[lane] : 0.0f);

        const float rstd = rsqrtf(__fdiv_rn(total_xsq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[8];
        rms_norm_8(x_col, nw, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u4(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
        }
        if (p.fp8_tok_out != nullptr) {
            const float warp_amax = warp_max(amax_8(normed));
            __syncthreads();
            if (lane == 0) s_xsq[slice] = warp_amax;
            __syncthreads();
            const float row_amax = warp_max(lane < kChunkSlices ? s_xsq[lane] : 0.0f);
            __syncthreads();
            if (threadIdx.x == 0) {
                p.fp8_tok_scale_out[row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
            }
            quant_store_fp8_tok_8(normed, row_amax, p.fp8_tok_out, row, dim);
        }
    }
    if (blockIdx.x == 0 && p.fp8_out != nullptr) {
        zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
}

// ============================================================================
// Fused MoE Combine + Oneshot Lamport AR + mHC Post/Engram/Pre/RMSNorm
// ============================================================================
// Eliminates standalone moe_combine_slots kernel launch + [T, 5120] BF16 HBM
// round-trip: each lane sums K in {3, 6} FP32 routed slots (canonical ascending
// expert order with negative-ID masking) + optional shared_out directly into
// BF16 uint4 and pushes straight to peers' Lamport NVLink inboxes.
template <int Tp, bool HasEngram, int K>
__global__ void __launch_bounds__(32 * kChunkSlices)
    mhc_oneshot_u4_nomix_nocluster_combine_kernel(const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);

    __shared__ float s_xsq[kChunkSlices];
    __shared__ float s_eng_warps[HasEngram ? kChunkSlices : 1][HasEngram ? 12 : 1];

    const PartialSource& s = p.partials;
    const int lane = threadIdx.x & 31;
    const int slice = threadIdx.x >> 5;
    const int dim = slice * kChunkWarpDims + lane * kChunkDims;

    float nw[8];
    if (weight_is_f32) {
        load_weight_8<float>(p.norm_weight, dim, nw);
    } else {
        load_weight_8<Bf16Bits>(p.norm_weight, dim, nw);
    }

    pdl_enter<true, true>();

    for (std::uint32_t row = blockIdx.x; row < p.rows; row += gridDim.x) {
        const std::size_t ep_idx =
            static_cast<std::size_t>(row) * kWarpSlices + static_cast<std::size_t>(slice) * 2u;
        std::uint32_t uses = 0;
        std::uint32_t order = 0;
        if (lane == 0) {
            uses = s.epoch[ep_idx];
            order = combine_row_order_masked<K>(p.combine.topk_ids + static_cast<std::size_t>(row) * K);
        }
        uses = __shfl_sync(kFullMask, uses, 0);
        order = __shfl_sync(kFullMask, order, 0);
        const std::uint32_t half = uses & 1u;

        const std::size_t region_off =
            (static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(slice) * kChunkWarpDims) *
            sizeof(float);
        const std::size_t lane_off0 = region_off + static_cast<std::size_t>(lane) * sizeof(uint4);

        const uint4 own = combine_slots_to_bf16_u4<K>(p.combine, row, dim, order);
        const uint4 enc = xchg::lamport_encode_bf16_u4(own);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            xchg::st_relaxed_sys_u4(oneshot_slot(s, q, s.rank, half) + lane_off0, enc);
        }
        if (lane == 0) {
            s.epoch[ep_idx] = uses + 1u;
            s.epoch[ep_idx + 1u] = uses + 1u;
        }

        const Bf16Bits* r_in_row = p.residual_in + static_cast<std::size_t>(row) * kFlat;
        uint4 r_raw[kStreams];
        float post_c[kStreams], pre_c[kStreams];
        float r_base[Tp == 4 ? kStreams : 1][Tp == 4 ? 8 : 1];
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            r_raw[j] = load_nc_u4_pipe(r_in_row + static_cast<std::size_t>(j) * kHidden + dim);
        }
        if constexpr (Tp == 4) {
            float comb_c[kStreams][kStreams];
            load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);
            float r_in[kStreams][8];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) unpack_bf16_8(r_raw[j], r_in[j]);
            hc_post_res_8(r_in, comb_c, r_base);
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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
                if (xchg::lamport_ready_u4(seen)) {
                    w[q] = seen;
                    got[q] = true;
                } else {
                    done = false;
                }
            }
            if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
        }

        float vals[Tp][8], y[8];
#pragma unroll
        for (int q = 0; q < Tp; ++q) unpack_bf16_8(w[q], vals[q]);
        xchg::rank_order_sum_8<Tp>(vals, y);

        maybe_store_reduced_y_f8(p, static_cast<std::size_t>(row), dim, y);
        float next[kStreams][8];
        if constexpr (Tp == 4) {
            hc_post_finish_8(y, r_base, post_c, next);
        } else {
            float comb_c[kStreams][kStreams];
            load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);
            float r_in[kStreams][8];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) unpack_bf16_8(r_raw[j], r_in[j]);
            hc_post_8(y, r_in, post_c, comb_c, next);
        }

        if (p.aux_out != nullptr) {
            store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(next));
        }

        if constexpr (HasEngram) {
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
            if (lane < 12) s_eng_warps[slice][lane] = w_stat;
            __syncthreads();
            const bool masked_zero = (p.engram_mask != nullptr && p.engram_mask[row] == 0);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
                for (int w_i = 0; w_i < kChunkSlices; ++w_i) {
                    hh = __fadd_rn(hh, s_eng_warps[w_i][3 * j]);
                    kk = __fadd_rn(kk, s_eng_warps[w_i][3 * j + 1]);
                    dot = __fadd_rn(dot, s_eng_warps[w_i][3 * j + 2]);
                }
                const float g = engram_gate_scalar(hh, kk, dot, p.hp, masked_zero);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    next[j][d] = round_bf16(__fmaf_rn(g, val[d], next[j][d]));
                }
            }
        }

        if (!p.norm_only) {
            store_residual_8(p.residual_out + static_cast<std::size_t>(row) * kFlat, dim, next);
        }

        float x_col[8];
        hc_pre_8(next, pre_c, x_col);
        const float warp_xsq = warp_sum(sq_sum_8(x_col));
        if (lane == 0) s_xsq[slice] = warp_xsq;
        {
            const uint4 empty =
                make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != s.rank) *reinterpret_cast<uint4*>(oneshot_slot(s, s.rank, q, half) + lane_off0) = empty;
            }
        }
        __syncthreads();
        const float total_xsq = warp_sum(lane < kChunkSlices ? s_xsq[lane] : 0.0f);

        const float rstd = rsqrtf(__fdiv_rn(total_xsq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[8];
        rms_norm_8(x_col, nw, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u4(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
        }
    }
    if (blockIdx.x == 0 && p.fp8_out != nullptr) {
        zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
}

template <int Tp, int Cluster, bool HasEngram, int K>
__global__ void __launch_bounds__(32 * (kChunkSlices / Cluster))
    mhc_oneshot_u4_nomix_combine_kernel(const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    constexpr int Warps = kChunkSlices / Cluster;
    static_assert(kChunkSlices % Cluster == 0 && Cluster > 1);
    static_assert(Tp == 4 || Tp == 8);
    static_assert(K == 3 || K == 6);

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    __shared__ float s_xsq[2][kChunkSlices];
    __shared__ float s_eng_warps[HasEngram ? Warps : 1][HasEngram ? 12 : 1];
    __shared__ float s_eng_cluster[HasEngram ? 2 : 1][HasEngram ? Cluster : 1][HasEngram ? 12 : 1];

    const PartialSource& s = p.partials;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cr = static_cast<int>(cluster.block_rank());
    const int slice = cr * Warps + warp;
    const int dim = slice * kChunkWarpDims + lane * kChunkDims;
    const std::uint32_t num_clusters = gridDim.x / static_cast<std::uint32_t>(Cluster);

    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    float nw[8];
    if (weight_is_f32) {
        load_weight_8<float>(p.norm_weight, dim, nw);
    } else {
        load_weight_8<Bf16Bits>(p.norm_weight, dim, nw);
    }

    pdl_enter<true, true>();

    int it = 0;
    for (std::uint32_t row = blockIdx.x / static_cast<std::uint32_t>(Cluster); row < p.rows;
         row += num_clusters, ++it) {
        const int buf = it & 1;

        const std::size_t ep_idx =
            static_cast<std::size_t>(row) * kWarpSlices + static_cast<std::size_t>(slice) * 2u;
        std::uint32_t uses = 0;
        std::uint32_t order = 0;
        if (lane == 0) {
            uses = s.epoch[ep_idx];
            order = combine_row_order_masked<K>(p.combine.topk_ids + static_cast<std::size_t>(row) * K);
        }
        uses = __shfl_sync(kFullMask, uses, 0);
        order = __shfl_sync(kFullMask, order, 0);
        const std::uint32_t half = uses & 1u;

        const std::size_t region_off =
            (static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(slice) * kChunkWarpDims) *
            sizeof(float);
        const std::size_t lane_off0 = region_off + static_cast<std::size_t>(lane) * sizeof(uint4);

        const uint4 own = combine_slots_to_bf16_u4<K>(p.combine, row, dim, order);
        const uint4 enc = xchg::lamport_encode_bf16_u4(own);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            xchg::st_relaxed_sys_u4(oneshot_slot(s, q, s.rank, half) + lane_off0, enc);
        }
        if (lane == 0) {
            s.epoch[ep_idx] = uses + 1u;
            s.epoch[ep_idx + 1u] = uses + 1u;
        }

        const Bf16Bits* r_in_row = p.residual_in + static_cast<std::size_t>(row) * kFlat;
        uint4 r_raw[kStreams];
        float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            r_raw[j] = load_nc_u4_pipe(r_in_row + static_cast<std::size_t>(j) * kHidden + dim);
        }
        load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);
        float r_in[kStreams][8], r_base[kStreams][8];
#pragma unroll
        for (int j = 0; j < kStreams; ++j) unpack_bf16_8(r_raw[j], r_in[j]);
        hc_post_res_8(r_in, comb_c, r_base);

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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
                if (xchg::lamport_ready_u4(seen)) {
                    w[q] = seen;
                    got[q] = true;
                } else {
                    done = false;
                }
            }
            if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
        }

        float vals[Tp][8], y[8];
#pragma unroll
        for (int q = 0; q < Tp; ++q) unpack_bf16_8(w[q], vals[q]);
        xchg::rank_order_sum_8<Tp>(vals, y);

        maybe_store_reduced_y_f8(p, static_cast<std::size_t>(row), dim, y);
        float next[kStreams][8];
        hc_post_finish_8(y, r_base, post_c, next);

        if (p.aux_out != nullptr) {
            store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(next));
        }

        if constexpr (HasEngram) {
            if (it == 0) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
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
                for (int w_i = 0; w_i < Warps; ++w_i) cta_s = __fadd_rn(cta_s, s_eng_warps[w_i][threadIdx.x]);
                s_eng_cluster[buf][cr][threadIdx.x] = cta_s;
            }
            __syncthreads();
            for (int idx = threadIdx.x; idx < 12 * (Cluster - 1); idx += 32 * Warps) {
                const int peer_idx = idx / 12;
                const int peer = peer_idx + (peer_idx >= cr ? 1 : 0);
                const int k_i = idx % 12;
                *cluster.map_shared_rank(&s_eng_cluster[buf][cr][k_i], peer) = s_eng_cluster[buf][cr][k_i];
            }
            cluster.sync();
            const bool masked_zero = (p.engram_mask != nullptr && p.engram_mask[row] == 0);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) {
                    hh = __fadd_rn(hh, s_eng_cluster[buf][c][3 * j]);
                    kk = __fadd_rn(kk, s_eng_cluster[buf][c][3 * j + 1]);
                    dot = __fadd_rn(dot, s_eng_cluster[buf][c][3 * j + 2]);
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
        if constexpr (!HasEngram) {
            if (it == 0) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        }
        if (lane < Cluster) *cluster.map_shared_rank(&s_xsq[buf][slice], lane) = warp_xsq;
        // Overlap residual_out & Lamport inbox clear stores with DSMEM broadcast & cluster.sync()!
        if (!p.norm_only) {
            store_residual_8(p.residual_out + static_cast<std::size_t>(row) * kFlat, dim, next);
        }
        {
            const uint4 empty =
                make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != s.rank) *reinterpret_cast<uint4*>(oneshot_slot(s, s.rank, q, half) + lane_off0) = empty;
            }
        }
        cluster.sync();
        const float total_xsq = warp_sum(lane < kChunkSlices ? s_xsq[buf][lane] : 0.0f);

        const float rstd = rsqrtf(__fdiv_rn(total_xsq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[8];
        rms_norm_8(x_col, nw, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u4(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
        }
    }
    if (blockIdx.x == 0 && p.fp8_out != nullptr) {
        zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
}

// ============================================================================
// Critical-Path Oneshot (split_mixes=True / norm_only): 20-slice uint4 (16 B)
// ============================================================================
// 8 dims per lane (16 B uint4 for BF16, 2 x 16 B uint4 warp-contiguous strips
// for FP32), 256 dims per warp, 20 warp slices covering H=5120.
// Maintains epoch parity with the 40-slice inline-mixes kernel by updating
// both 40-slice sub-counters (2*slice, 2*slice+1) on lane 0.
template <int Tp, bool XIsF32, int Cluster, bool HasEngram>
__global__ void __launch_bounds__(32 * (kChunkSlices / Cluster))
    mhc_oneshot_u4_nomix_kernel(const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    constexpr int Warps = kChunkSlices / Cluster;
    static_assert(kChunkSlices % Cluster == 0);
    static_assert(Tp == 4 || Tp == 8);

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    __shared__ float s_xsq[2][kChunkSlices];
    __shared__ float s_amax[2][kChunkSlices];
    __shared__ float s_eng_warps[HasEngram ? Warps : 1][HasEngram ? 12 : 1];
    __shared__ float s_eng_cluster[HasEngram ? 2 : 1][HasEngram ? Cluster : 1][HasEngram ? 12 : 1];

    const PartialSource& s = p.partials;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cr = static_cast<int>(cluster.block_rank());
    const int slice = cr * Warps + warp;
    const int dim = slice * kChunkWarpDims + lane * kChunkDims;
    const std::uint32_t num_clusters = gridDim.x / static_cast<std::uint32_t>(Cluster);

    if constexpr (Cluster > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    float nw[8];
    if (weight_is_f32) {
        load_weight_8<float>(p.norm_weight, dim, nw);
    } else {
        load_weight_8<Bf16Bits>(p.norm_weight, dim, nw);
    }

    pdl_wait();
    pdl_trigger();

    int it = 0;
    for (std::uint32_t row = blockIdx.x / static_cast<std::uint32_t>(Cluster); row < p.rows;
         row += num_clusters, ++it) {
        const int buf = it & 1;

        const std::size_t ep_idx =
            static_cast<std::size_t>(row) * kWarpSlices + static_cast<std::size_t>(slice) * 2u;
        std::uint32_t uses = 0;
        if (lane == 0) {
            uses = s.epoch[ep_idx];
        }

        // Every (row, slice) owns a fixed 1024-byte region (256 * 4 B).
        const std::size_t region_off =
            (static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(slice) * kChunkWarpDims) *
            sizeof(float);
        const std::size_t lane_off0 = region_off + static_cast<std::size_t>(lane) * sizeof(uint4);

        const Bf16Bits* r_in_row = p.residual_in + static_cast<std::size_t>(row) * kFlat;
        float post_c[kStreams], pre_c[kStreams];
        float r_base[kStreams][8];
        float y[8];
        std::uint32_t half = 0u;

        auto overlap_res_compute = [&]() {
            if (lane == 0) {
                s.epoch[ep_idx] = uses + 1u;
                s.epoch[ep_idx + 1u] = uses + 1u;
            }
            uint4 r_raw[kStreams];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                r_raw[j] = load_nc_u4_pipe(r_in_row + static_cast<std::size_t>(j) * kHidden + dim);
            }
            float comb_c[kStreams][kStreams];
            load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);
            float r_in[kStreams][8];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) unpack_bf16_8(r_raw[j], r_in[j]);
            hc_post_res_8(r_in, comb_c, r_base);
        };

        if constexpr (XIsF32) {
            const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(float);
            const std::size_t lane_off1 = lane_off0 + 512u;
            const uint4 own0 = load_nc_u4_pipe(static_cast<const unsigned char*>(s.local) + in_off);
            const uint4 own1 = load_nc_u4_pipe(static_cast<const unsigned char*>(s.local) + in_off + sizeof(uint4));
            uses = __shfl_sync(kFullMask, uses, 0);
            half = uses & 1u;
            const uint4 enc0 = xchg::lamport_encode_f32(own0);
            const uint4 enc1 = xchg::lamport_encode_f32(own1);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* dst = oneshot_slot(s, q, s.rank, half);
                xchg::st_relaxed_sys_u4(dst + lane_off0, enc0);
                xchg::st_relaxed_sys_u4(dst + lane_off1, enc1);
            }
            overlap_res_compute();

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
                    const unsigned char* src = oneshot_slot(s, s.rank, q, half);
                    const uint4 s0 = xchg::ld_relaxed_sys_u4(src + lane_off0);
                    const uint4 s1 = xchg::ld_relaxed_sys_u4(src + lane_off1);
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
                    const unsigned char* src = oneshot_slot(s, s.rank, q, half);
                    const uint4 s0 = xchg::ld_relaxed_sys_u4(src + lane_off0);
                    const uint4 s1 = xchg::ld_relaxed_sys_u4(src + lane_off1);
                    if (xchg::lamport_ready_u4(s0) && xchg::lamport_ready_u4(s1)) {
                        w0[q] = s0;
                        w1[q] = s1;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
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
            const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(Bf16Bits);
            const uint4 own = load_nc_u4_pipe(static_cast<const unsigned char*>(s.local) + in_off);
            uses = __shfl_sync(kFullMask, uses, 0);
            half = uses & 1u;
            const uint4 enc = xchg::lamport_encode_bf16_u4(own);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                xchg::st_relaxed_sys_u4(oneshot_slot(s, q, s.rank, half) + lane_off0, enc);
            }
            overlap_res_compute();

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
                    const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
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
                    const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
                    if (xchg::lamport_ready_u4(seen)) {
                        w[q] = seen;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
            }

            float vals[Tp][8];
#pragma unroll
            for (int q = 0; q < Tp; ++q) unpack_bf16_8(w[q], vals[q]);
            xchg::rank_order_sum_8<Tp>(vals, y);
        }

        maybe_store_reduced_y_f8(p, static_cast<std::size_t>(row), dim, y);
        float next[kStreams][8];
        hc_post_finish_8(y, r_base, post_c, next);

        if (p.aux_out != nullptr) {
            store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(next));
        }

        if constexpr (HasEngram) {
            if constexpr (Cluster > 1) {
                if (it == 0) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
            }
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
                s_eng_cluster[buf][cr][threadIdx.x] = cta_s;
            }
            __syncthreads();
            if constexpr (Cluster > 1) {
                for (int idx = threadIdx.x; idx < 12 * (Cluster - 1); idx += 32 * Warps) {
                    const int peer_idx = idx / 12;
                    const int peer = peer_idx + (peer_idx >= cr ? 1 : 0);
                    const int k = idx % 12;
                    *cluster.map_shared_rank(&s_eng_cluster[buf][cr][k], peer) = s_eng_cluster[buf][cr][k];
                }
                cluster.sync();
            }
            const bool masked_zero = (p.engram_mask != nullptr && p.engram_mask[row] == 0);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) {
                    hh = __fadd_rn(hh, s_eng_cluster[buf][c][3 * j]);
                    kk = __fadd_rn(kk, s_eng_cluster[buf][c][3 * j + 1]);
                    dot = __fadd_rn(dot, s_eng_cluster[buf][c][3 * j + 2]);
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
            if constexpr (!HasEngram) {
                if (it == 0) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
            }
            if (lane < Cluster) *cluster.map_shared_rank(&s_xsq[buf][slice], lane) = warp_xsq;
            // Overlap residual_out & Lamport inbox clear stores with DSMEM broadcast & cluster.sync()!
            if (!p.norm_only) {
                store_residual_8(p.residual_out + static_cast<std::size_t>(row) * kFlat, dim, next);
            }
            {
                const uint4 empty =
                    make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (q != s.rank) {
                        unsigned char* dst = oneshot_slot(s, s.rank, q, half);
                        *reinterpret_cast<uint4*>(dst + lane_off0) = empty;
                        if constexpr (XIsF32) {
                            *reinterpret_cast<uint4*>(dst + lane_off0 + 512u) = empty;
                        }
                    }
                }
            }
            cluster.sync();
        } else {
            if (lane == 0) s_xsq[0][slice] = warp_xsq;
            if (!p.norm_only) {
                store_residual_8(p.residual_out + static_cast<std::size_t>(row) * kFlat, dim, next);
            }
            {
                const uint4 empty =
                    make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
                for (int q = 0; q < Tp; ++q) {
                    if (q != s.rank) {
                        unsigned char* dst = oneshot_slot(s, s.rank, q, half);
                        *reinterpret_cast<uint4*>(dst + lane_off0) = empty;
                        if constexpr (XIsF32) {
                            *reinterpret_cast<uint4*>(dst + lane_off0 + 512u) = empty;
                        }
                    }
                }
            }
            __syncthreads();
        }
        const float total_xsq = warp_sum(lane < kChunkSlices ? s_xsq[Cluster > 1 ? buf : 0][lane] : 0.0f);

        const float rstd = rsqrtf(__fdiv_rn(total_xsq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[8];
        rms_norm_8(x_col, nw, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u4(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
        }
        if (p.fp8_tok_out != nullptr) {
            const float warp_amax = warp_max(amax_8(normed));
            if constexpr (Cluster > 1) {
                if (lane < Cluster) *cluster.map_shared_rank(&s_amax[buf][slice], lane) = warp_amax;
                cluster.sync();
            } else {
                if (lane == 0) s_amax[0][slice] = warp_amax;
                __syncthreads();
            }
            const float row_amax = warp_max(lane < kChunkSlices ? s_amax[Cluster > 1 ? buf : 0][lane] : 0.0f);
            if constexpr (Cluster == 1) {
                __syncthreads();
            }
            if (cr == 0 && threadIdx.x == 0) {
                p.fp8_tok_scale_out[row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
            }
            quant_store_fp8_tok_8(normed, row_amax, p.fp8_tok_out, row, dim);
        }
    }
    if (blockIdx.x == 0 && p.fp8_out != nullptr) {
        zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
}

// ============================================================================
// Inline-Mixes Oneshot (split_mixes=False): 40-slice 4-dim (zero spills!)
// ============================================================================
// Keeps 4-20 warps/CTA and zero register spills while streaming 24 x 20480
// FP32 hc_fn inline. Supports Cluster in {10, 5, 4, 2}.
template <int Tp, bool XIsF32, int Cluster, bool ComputeMixes>
__global__ void __launch_bounds__(32 * (kWarpSlices / Cluster))
    mhc_oneshot_40s_kernel(const __grid_constant__ MhcPostPreParams p, bool weight_is_f32) {
    constexpr int Warps = kWarpSlices / Cluster;
    static_assert(kWarpSlices % Cluster == 0);
    static_assert(Tp == 4 || Tp == 8);

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    __shared__ float s_xsq[2][kWarpSlices];
    __shared__ float s_amax[2][kWarpSlices];
    __shared__ float s_eng_warps[Warps][12];
    __shared__ float s_eng_cluster[2][Cluster][12];
    __shared__ float s_mix_warps[ComputeMixes ? Warps : 1][ComputeMixes ? (kMix + 1) : 1];
    __shared__ float s_mix_cluster[ComputeMixes ? 2 : 1][ComputeMixes ? Cluster : 1][ComputeMixes ? (kMix + 1) : 1];

    const PartialSource& s = p.partials;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cr = static_cast<int>(cluster.block_rank());
    const int slice = cr * Warps + warp;
    const int dim = slice * kWarpDims + lane * kLaneDims;
    const std::uint32_t num_clusters = gridDim.x / static_cast<std::uint32_t>(Cluster);

    if constexpr (Cluster > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    float nw[4];
    if (weight_is_f32) {
        load_weight_4<float>(p.norm_weight, dim, nw);
    } else {
        load_weight_4<Bf16Bits>(p.norm_weight, dim, nw);
    }

    pdl_wait();
    pdl_trigger();
    if constexpr (Cluster > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");

    int it = 0;
    for (std::uint32_t row = blockIdx.x / static_cast<std::uint32_t>(Cluster); row < p.rows;
         row += num_clusters, ++it) {
        const int buf = it & 1;

        std::uint32_t uses = 0;
        if (lane == 0) {
            uses = s.epoch[row * kWarpSlices + slice];
            s.epoch[row * kWarpSlices + slice] = uses + 1u;
        }
        uses = __shfl_sync(kFullMask, uses, 0);
        const std::uint32_t half = uses & 1u;

        const std::size_t region_off =
            (static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(slice) * kWarpDims) * sizeof(float);

        const Bf16Bits* r_in_row = p.residual_in + static_cast<std::size_t>(row) * kFlat;
        uint2 r_raw[kStreams];
        float y[4];

        if constexpr (XIsF32) {
            const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(float);
            const std::size_t lane_off = region_off + static_cast<std::size_t>(lane) * sizeof(uint4);
            const uint4 own = load_nc_u4(static_cast<const unsigned char*>(s.local) + in_off);
            const uint4 encoded = xchg::lamport_encode_f32(own);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                xchg::st_relaxed_sys_u4(oneshot_slot(s, q, s.rank, half) + lane_off, encoded);
            }
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                r_raw[j] = load_nc_u2(r_in_row + static_cast<std::size_t>(j) * kHidden + dim);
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
                    const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off);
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
                    const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off);
                    if (xchg::lamport_ready_u4(seen)) {
                        w[q] = seen;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
            }

            const uint4 empty =
                make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != s.rank) *reinterpret_cast<uint4*>(oneshot_slot(s, s.rank, q, half) + lane_off) = empty;
            }

            float vals[Tp][4];
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                vals[q][0] = __uint_as_float(w[q].x);
                vals[q][1] = __uint_as_float(w[q].y);
                vals[q][2] = __uint_as_float(w[q].z);
                vals[q][3] = __uint_as_float(w[q].w);
            }
            xchg::rank_order_sum_4<Tp>(vals, y);
        } else {
            const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(Bf16Bits);
            const std::size_t lane_off = region_off + static_cast<std::size_t>(lane) * sizeof(uint2);
            const uint2 own = load_nc_u2(static_cast<const unsigned char*>(s.local) + in_off);
            const uint2 encoded = xchg::lamport_encode_bf16(own);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                xchg::st_relaxed_sys_u2(oneshot_slot(s, q, s.rank, half) + lane_off, encoded);
            }
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                r_raw[j] = load_nc_u2(r_in_row + static_cast<std::size_t>(j) * kHidden + dim);
            }

            uint2 w[Tp];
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
                    const uint2 seen = xchg::ld_relaxed_sys_u2(oneshot_slot(s, s.rank, q, half) + lane_off);
                    if (xchg::lamport_ready_u2(seen)) {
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
                    const uint2 seen = xchg::ld_relaxed_sys_u2(oneshot_slot(s, s.rank, q, half) + lane_off);
                    if (xchg::lamport_ready_u2(seen)) {
                        w[q] = seen;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
            }

            const uint2 empty = make_uint2(xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != s.rank) *reinterpret_cast<uint2*>(oneshot_slot(s, s.rank, q, half) + lane_off) = empty;
            }

            float vals[Tp][4];
#pragma unroll
            for (int q = 0; q < Tp; ++q) unpack_bf16_4(w[q], vals[q]);
            xchg::rank_order_sum_4<Tp>(vals, y);
        }

        float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
        load_row_mix_coeffs(p, row, post_c, comb_c, pre_c);

        float r_in[kStreams][4], next[kStreams][4];
#pragma unroll
        for (int j = 0; j < kStreams; ++j) unpack_bf16_4(r_raw[j], r_in[j]);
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
                s_eng_cluster[buf][cr][threadIdx.x] = cta_s;
            }
            __syncthreads();
            if constexpr (Cluster > 1) {
                for (int idx = threadIdx.x; idx < 12 * (Cluster - 1); idx += 32 * Warps) {
                    const int peer_idx = idx / 12;
                    const int peer = peer_idx + (peer_idx >= cr ? 1 : 0);
                    const int k = idx % 12;
                    *cluster.map_shared_rank(&s_eng_cluster[buf][cr][k], peer) = s_eng_cluster[buf][cr][k];
                }
                cluster.sync();
            }
            const bool masked_zero = (p.engram_mask != nullptr && p.engram_mask[row] == 0);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                float hh = 0.0f, kk = 0.0f, dot = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) {
                    hh = __fadd_rn(hh, s_eng_cluster[buf][c][3 * j]);
                    kk = __fadd_rn(kk, s_eng_cluster[buf][c][3 * j + 1]);
                    dot = __fadd_rn(dot, s_eng_cluster[buf][c][3 * j + 2]);
                }
                const float g = engram_gate_scalar(hh, kk, dot, p.hp, masked_zero);
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    next[j][d] = round_bf16(__fmaf_rn(g, val[d], next[j][d]));
                }
            }
        }

        store_residual_4(p.residual_out + static_cast<std::size_t>(row) * kFlat, dim, next);

        float x_col[4];
        hc_pre_4(next, pre_c, x_col);
        const float warp_xsq = warp_sum(sq_sum_4(x_col));
        if constexpr (Cluster > 1) {
            if (lane < Cluster) *cluster.map_shared_rank(&s_xsq[buf][slice], lane) = warp_xsq;
            cluster.sync();
        } else {
            if (lane == 0) s_xsq[0][slice] = warp_xsq;
            __syncthreads();
        }
        const float sq_pair = __fadd_rn(s_xsq[buf][lane], lane + 32 < kWarpSlices ? s_xsq[buf][lane + 32] : 0.0f);
        const float total_xsq = warp_sum(sq_pair);

        const float rstd = rsqrtf(__fdiv_rn(total_xsq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[4];
        rms_norm_4(x_col, nw, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u2(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_4(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_4(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
        }
        if (p.fp8_tok_out != nullptr) {
            const float warp_amax = warp_max(amax_4(normed));
            if constexpr (Cluster > 1) {
                if (lane < Cluster) *cluster.map_shared_rank(&s_amax[buf][slice], lane) = warp_amax;
                cluster.sync();
            } else {
                if (lane == 0) s_amax[0][slice] = warp_amax;
                __syncthreads();
            }
            const float amax_pair = fmaxf(s_amax[Cluster > 1 ? buf : 0][lane],
                                          lane + 32 < kWarpSlices ? s_amax[Cluster > 1 ? buf : 0][lane + 32] : 0.0f);
            const float row_amax = warp_max(amax_pair);
            if constexpr (Cluster == 1) {
                __syncthreads();
            }
            if (cr == 0 && threadIdx.x == 0) {
                p.fp8_tok_scale_out[row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f;
            }
            quant_store_fp8_tok_4(normed, row_amax, p.fp8_tok_out, row, dim);
        }

        if constexpr (ComputeMixes) {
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
                    *cluster.map_shared_rank(&s_mix_cluster[buf][cr][threadIdx.x], 0) = cta_m;
                } else {
                    s_mix_cluster[0][0][threadIdx.x] = cta_m;
                }
            }
            if constexpr (Cluster > 1) cluster.sync();

            if (cr == 0 && threadIdx.x == 0) {
                float mixes[kMix];
#pragma unroll
                for (int m = 0; m < kMix; ++m) {
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < Cluster; ++c) sum = __fadd_rn(sum, s_mix_cluster[buf][c][m]);
                    mixes[m] = sum;
                }
                float r_sq = 0.0f;
#pragma unroll
                for (int c = 0; c < Cluster; ++c) r_sq = __fadd_rn(r_sq, s_mix_cluster[buf][c][kMix]);
                mixes_finalize(mixes, r_sq, static_cast<float>(kFlat), p.hc_scale, p.hc_base, p.hp,
                               p.post_mix_out + static_cast<std::size_t>(row) * kStreams,
                               p.res_mix_out + static_cast<std::size_t>(row) * (kStreams * kStreams),
                               p.next_pre_mix_out + static_cast<std::size_t>(row) * kStreams);
            }
        }
    }
    if (blockIdx.x == 0 && p.fp8_out != nullptr) {
        zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
}

template <int TotalWarps, int Cluster, auto Kernel>
cudaError_t launch_oneshot_kernel(const MhcPostPreParams& p, bool weight_is_f32, cudaStream_t stream) {
    constexpr int kBlockThreads = 32 * (TotalWarps / Cluster);
    int sms = 80;
    int max_cl = 1;
    if (auto e = OneshotAttrCache<Kernel>::template ensure<Cluster, kBlockThreads>(sms, &max_cl, stream); e != cudaSuccess) {
        return e;
    }
    const std::uint32_t sms_cap = static_cast<std::uint32_t>(sms / Cluster > 0 ? sms / Cluster : 1);
    const std::uint32_t occ_cap = static_cast<std::uint32_t>(max_cl > 0 ? max_cl : 1);
    const std::uint32_t max_clusters = occ_cap < sms_cap ? occ_cap : sms_cap;
    const std::uint32_t clusters = p.rows < max_clusters ? p.rows : max_clusters;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(clusters * static_cast<std::uint32_t>(Cluster));
    cfg.blockDim = dim3(kBlockThreads);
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
        return cudaLaunchKernelEx(&cfg, Kernel, p, weight_is_f32);
    } else {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, Kernel, p, weight_is_f32);
    }
}

template <auto Kernel>
cudaError_t launch_oneshot_nocluster(const MhcPostPreParams& p, int block_threads, bool weight_is_f32,
                                     cudaStream_t stream) {
    int sms = 80;
    if (auto e = OneshotAttrCache<Kernel>::template ensure<1>(sms, nullptr, stream); e != cudaSuccess) {
        return e;
    }
    // Reserve 16 SMs headroom so cross-GPU Lamport oneshot grids never starve concurrent side streams.
    const std::uint32_t max_ctas = static_cast<std::uint32_t>(sms > 16 ? (sms - 16) : (sms > 0 ? sms : 1));
    const std::uint32_t ctas = p.rows < max_ctas ? p.rows : max_ctas;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(static_cast<unsigned>(block_threads));
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, Kernel, p, weight_is_f32);
}

template <int Tp, bool XIsF32>
cudaError_t dispatch_oneshot(const MhcPostPreParams& p, bool weight_is_f32, cudaStream_t stream) {
    if (p.skip_mixes || p.norm_only) {
        const bool has_engram = (p.engram_kv != nullptr);
        if constexpr (!XIsF32) {
            auto launch_cl = [&](auto cl_tag) -> cudaError_t {
                constexpr int CL = decltype(cl_tag)::value;
                if constexpr (CL == 1) {
                    if (has_engram) {
                        return launch_oneshot_nocluster<mhc_oneshot_u4_nomix_nocluster_kernel<Tp, false, true>>(
                            p, 32 * kChunkSlices, weight_is_f32, stream);
                    }
                    return launch_oneshot_nocluster<mhc_oneshot_u4_nomix_nocluster_kernel<Tp, false, false>>(
                        p, 32 * kChunkSlices, weight_is_f32, stream);
                } else {
                    if (has_engram) {
                        return launch_oneshot_kernel<kChunkSlices, CL, mhc_oneshot_u4_nomix_kernel<Tp, false, CL, true>>(
                            p, weight_is_f32, stream);
                    }
                    return launch_oneshot_kernel<kChunkSlices, CL, mhc_oneshot_u4_nomix_kernel<Tp, false, CL, false>>(
                        p, weight_is_f32, stream);
                }
            };
            if constexpr (Tp == 4) {
                // The GPU has 8 GPCs (<=18 SMs/GPC): CL=10 fits at most 1 cluster/GPC (8 clusters/wave),
                // so rows > 8 must drop to CL=5 to avoid Wave-2 spill!
                if (p.rows <= 8) return launch_cl(std::integral_constant<int, 10>{});
                if (p.rows <= 20) return launch_cl(std::integral_constant<int, 5>{});
            } else {
                // TP8: CL=5 avoids 8-rank NVLink cluster barrier congestion.
                if (p.rows <= 20) return launch_cl(std::integral_constant<int, 5>{});
            }
            if (p.rows <= 32) return launch_cl(std::integral_constant<int, 4>{});
            if (p.rows <= 66) return launch_cl(std::integral_constant<int, 2>{});
            return launch_cl(std::integral_constant<int, 1>{});
        } else {
            if (p.rows > 32) {
                if (has_engram) {
                    return launch_oneshot_nocluster<mhc_oneshot_u4_nomix_nocluster_kernel<Tp, true, true>>(
                        p, 32 * kChunkSlices, weight_is_f32, stream);
                }
                return launch_oneshot_nocluster<mhc_oneshot_u4_nomix_nocluster_kernel<Tp, true, false>>(
                    p, 32 * kChunkSlices, weight_is_f32, stream);
            }
            // FP32: 40-slice 16 B uint4 keeps full 40 warps/row and 1 uint4/lane (2x warp parallelism).
            if constexpr (Tp == 4) {
                if (p.rows <= 8) {
                    return launch_oneshot_kernel<kWarpSlices, 10, mhc_oneshot_40s_kernel<Tp, true, 10, false>>(
                        p, weight_is_f32, stream);
                }
            }
            if (p.rows <= 20) {
                return launch_oneshot_kernel<kWarpSlices, 5, mhc_oneshot_40s_kernel<Tp, true, 5, false>>(
                    p, weight_is_f32, stream);
            }
            if (p.rows <= 32 || Tp >= 8) {
                return launch_oneshot_kernel<kWarpSlices, 4, mhc_oneshot_40s_kernel<Tp, true, 4, false>>(
                    p, weight_is_f32, stream);
            }
            if constexpr (Tp == 4) {
                return launch_oneshot_kernel<kWarpSlices, 2, mhc_oneshot_40s_kernel<4, true, 2, false>>(
                    p, weight_is_f32, stream);
            }
            return launch_oneshot_kernel<kWarpSlices, 4, mhc_oneshot_40s_kernel<Tp, true, 4, false>>(
                p, weight_is_f32, stream);
        }
    }

    // Inline mixes (split_mixes=False): 40-slice zero-spill layout.
    // TP8 stops at Cluster=4 (10 warps/CTA) to stay within the 96-reg spill-free budget.
    if (p.rows <= 8) {
        return launch_oneshot_kernel<kWarpSlices, 10, mhc_oneshot_40s_kernel<Tp, XIsF32, 10, true>>(
            p, weight_is_f32, stream);
    }
    if (p.rows <= 20) {
        return launch_oneshot_kernel<kWarpSlices, 5, mhc_oneshot_40s_kernel<Tp, XIsF32, 5, true>>(
            p, weight_is_f32, stream);
    }
    if (p.rows <= 32 || Tp >= 8) {
        return launch_oneshot_kernel<kWarpSlices, 4, mhc_oneshot_40s_kernel<Tp, XIsF32, 4, true>>(
            p, weight_is_f32, stream);
    }
    if constexpr (Tp == 4) {
        return launch_oneshot_kernel<kWarpSlices, 2, mhc_oneshot_40s_kernel<4, XIsF32, 2, true>>(
            p, weight_is_f32, stream);
    }
    return launch_oneshot_kernel<kWarpSlices, 4, mhc_oneshot_40s_kernel<Tp, XIsF32, 4, true>>(
        p, weight_is_f32, stream);
}

// ============================================================================
// Fused Oneshot Lamport AR + Final Collapse (warp-independent, zero cluster sync)
// ============================================================================
// Adaptive 10/5/2 CTAs per row (2/4/10 warps/CTA) covering H=5120.
// Maintains exact epoch parity with the 20-slice / 40-slice junction kernels.
template <int Tp, bool XIsF32, int WarpsPerCta>
__global__ void __launch_bounds__(32 * WarpsPerCta)
    mhc_oneshot_final_collapse_kernel(const __grid_constant__ MhcFinalCollapseParams p) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(kChunkSlices % WarpsPerCta == 0);
    const PartialSource& s = p.partials;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int slice = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;
    const int dim = slice * kChunkWarpDims + lane * kChunkDims;

    pdl_wait();
    pdl_trigger();

    for (std::uint32_t row = blockIdx.y; row < p.rows; row += gridDim.y) {
        std::uint32_t uses = 0;
        if (lane == 0) {
            const std::size_t ep_idx = static_cast<std::size_t>(row) * kWarpSlices + static_cast<std::size_t>(slice) * 2u;
            uses = s.epoch[ep_idx];
            s.epoch[ep_idx] = uses + 1u;
            s.epoch[ep_idx + 1u] = uses + 1u;
        }
        uses = __shfl_sync(kFullMask, uses, 0);
        const std::uint32_t half = uses & 1u;

        const std::size_t region_off =
            (static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(slice) * kChunkWarpDims) *
            sizeof(float);
        const std::size_t lane_off0 = region_off + static_cast<std::size_t>(lane) * sizeof(uint4);

        const Bf16Bits* r_in_row = p.residual_in + static_cast<std::size_t>(row) * kFlat;
        float post_c[kStreams], pre_c[kStreams];
        float r_base[kStreams][8];
        float y[8];

        auto overlap_res_compute = [&]() {
            uint4 r_raw[kStreams];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) {
                r_raw[j] = load_nc_u4_pipe(r_in_row + static_cast<std::size_t>(j) * kHidden + dim);
            }
            float comb_c[kStreams][kStreams];
            load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);
            float r_in[kStreams][8];
#pragma unroll
            for (int j = 0; j < kStreams; ++j) unpack_bf16_8(r_raw[j], r_in[j]);
            hc_post_res_8(r_in, comb_c, r_base);
        };

        if constexpr (XIsF32) {
            const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(float);
            const std::size_t lane_off1 = lane_off0 + 512u;
            const uint4 own0 = load_nc_u4_pipe(static_cast<const unsigned char*>(s.local) + in_off);
            const uint4 own1 = load_nc_u4_pipe(static_cast<const unsigned char*>(s.local) + in_off + sizeof(uint4));
            const uint4 enc0 = xchg::lamport_encode_f32(own0);
            const uint4 enc1 = xchg::lamport_encode_f32(own1);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                unsigned char* dst = oneshot_slot(s, q, s.rank, half);
                xchg::st_relaxed_sys_u4(dst + lane_off0, enc0);
                xchg::st_relaxed_sys_u4(dst + lane_off1, enc1);
            }
            overlap_res_compute();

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
                    const unsigned char* src = oneshot_slot(s, s.rank, q, half);
                    const uint4 s0 = xchg::ld_relaxed_sys_u4(src + lane_off0);
                    const uint4 s1 = xchg::ld_relaxed_sys_u4(src + lane_off1);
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
                    const unsigned char* src = oneshot_slot(s, s.rank, q, half);
                    const uint4 s0 = xchg::ld_relaxed_sys_u4(src + lane_off0);
                    const uint4 s1 = xchg::ld_relaxed_sys_u4(src + lane_off1);
                    if (xchg::lamport_ready_u4(s0) && xchg::lamport_ready_u4(s1)) {
                        w0[q] = s0;
                        w1[q] = s1;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
            }

            const uint4 empty =
                make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != s.rank) {
                    unsigned char* dst = oneshot_slot(s, s.rank, q, half);
                    *reinterpret_cast<uint4*>(dst + lane_off0) = empty;
                    *reinterpret_cast<uint4*>(dst + lane_off1) = empty;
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
            const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(Bf16Bits);
            const uint4 own = load_nc_u4_pipe(static_cast<const unsigned char*>(s.local) + in_off);
            const uint4 enc = xchg::lamport_encode_bf16_u4(own);
#pragma unroll
            for (int step = 1; step < Tp; ++step) {
                const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
                xchg::st_relaxed_sys_u4(oneshot_slot(s, q, s.rank, half) + lane_off0, enc);
            }
            overlap_res_compute();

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
                    const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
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
                    const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
                    if (xchg::lamport_ready_u4(seen)) {
                        w[q] = seen;
                        got[q] = true;
                    } else {
                        done = false;
                    }
                }
                if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
            }

            const uint4 empty =
                make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
            for (int q = 0; q < Tp; ++q) {
                if (q != s.rank) *reinterpret_cast<uint4*>(oneshot_slot(s, s.rank, q, half) + lane_off0) = empty;
            }

            float vals[Tp][8];
#pragma unroll
            for (int q = 0; q < Tp; ++q) unpack_bf16_8(w[q], vals[q]);
            xchg::rank_order_sum_8<Tp>(vals, y);
        }

        float post_res[kStreams][8];
        hc_post_finish_8(y, r_base, post_c, post_res);

        if (p.aux_out != nullptr) {
            store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(post_res));
        }

        float collapsed[8];
        hc_pre_8(post_res, pre_c, collapsed);
        store_u4(p.collapsed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(collapsed));
    }
}

template <int Tp, bool XIsF32>
cudaError_t launch_oneshot_final_collapse_typed(const MhcFinalCollapseParams& p, cudaStream_t stream) {
    auto launch_w = [&](auto w_tag) -> cudaError_t {
        constexpr int W = decltype(w_tag)::value;
        constexpr std::uint32_t kColCtas = static_cast<std::uint32_t>(kChunkSlices / W);
        const std::uint32_t max_rows = 128u / kColCtas;
        const std::uint32_t row_blocks = std::min<std::uint32_t>(p.rows, max_rows > 0u ? max_rows : 1u);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(kColCtas, row_blocks, 1u);
        cfg.blockDim = dim3(static_cast<unsigned>(32 * W), 1u, 1u);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, mhc_oneshot_final_collapse_kernel<Tp, XIsF32, W>, p);
    };
    if (p.rows <= 12u) return launch_w(std::integral_constant<int, 2>{});   // 10 CTAs/row
    if (p.rows <= 26u) return launch_w(std::integral_constant<int, 4>{});   // 5 CTAs/row
    return launch_w(std::integral_constant<int, 10>{});                     // 2 CTAs/row
}

// Fused MoE Combine + Oneshot Lamport AR + Final Collapse (zero cluster sync, warp-independent).
template <int Tp, int WarpsPerCta, int K>
__global__ void __launch_bounds__(32 * WarpsPerCta)
    mhc_oneshot_final_collapse_combine_kernel(const __grid_constant__ MhcFinalCollapseParams p) {
    static_assert(Tp == 4 || Tp == 8);
    static_assert(kChunkSlices % WarpsPerCta == 0);
    static_assert(K == 3 || K == 6);
    const PartialSource& s = p.partials;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int slice = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;
    const int dim = slice * kChunkWarpDims + lane * kChunkDims;

    pdl_enter<true, true>();

    for (std::uint32_t row = blockIdx.y; row < p.rows; row += gridDim.y) {
        std::uint32_t uses = 0;
        std::uint32_t order = 0;
        if (lane == 0) {
            const std::size_t ep_idx =
                static_cast<std::size_t>(row) * kWarpSlices + static_cast<std::size_t>(slice) * 2u;
            uses = s.epoch[ep_idx];
            s.epoch[ep_idx] = uses + 1u;
            s.epoch[ep_idx + 1u] = uses + 1u;
            order = combine_row_order_masked<K>(p.combine.topk_ids + static_cast<std::size_t>(row) * K);
        }
        uses = __shfl_sync(kFullMask, uses, 0);
        order = __shfl_sync(kFullMask, order, 0);
        const std::uint32_t half = uses & 1u;

        const std::size_t region_off =
            (static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(slice) * kChunkWarpDims) *
            sizeof(float);
        const std::size_t lane_off0 = region_off + static_cast<std::size_t>(lane) * sizeof(uint4);

        const uint4 own = combine_slots_to_bf16_u4<K>(p.combine, row, dim, order);
        const uint4 enc = xchg::lamport_encode_bf16_u4(own);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            xchg::st_relaxed_sys_u4(oneshot_slot(s, q, s.rank, half) + lane_off0, enc);
        }

        const Bf16Bits* r_in_row = p.residual_in + static_cast<std::size_t>(row) * kFlat;
        uint4 r_raw[kStreams];
        float post_c[kStreams], comb_c[kStreams][kStreams], pre_c[kStreams];
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            r_raw[j] = load_nc_u4_pipe(r_in_row + static_cast<std::size_t>(j) * kHidden + dim);
        }
        load_row_mix_coeffs_pipe(p, row, post_c, comb_c, pre_c);
        float r_in[kStreams][8], r_base[kStreams][8];
#pragma unroll
        for (int j = 0; j < kStreams; ++j) unpack_bf16_8(r_raw[j], r_in[j]);
        hc_post_res_8(r_in, comb_c, r_base);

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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
                if (xchg::lamport_ready_u4(seen)) {
                    w[q] = seen;
                    got[q] = true;
                } else {
                    done = false;
                }
            }
            if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
        }

        const uint4 empty =
            make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if (q != s.rank) *reinterpret_cast<uint4*>(oneshot_slot(s, s.rank, q, half) + lane_off0) = empty;
        }

        float vals[Tp][8], y[8];
#pragma unroll
        for (int q = 0; q < Tp; ++q) unpack_bf16_8(w[q], vals[q]);
        xchg::rank_order_sum_8<Tp>(vals, y);

        float post_res[kStreams][8];
        hc_post_finish_8(y, r_base, post_c, post_res);

        if (p.aux_out != nullptr) {
            store_u4(p.aux_out + static_cast<std::size_t>(row) * p.aux_row_stride + dim, stream_mean_8(post_res));
        }

        float collapsed[8];
        hc_pre_8(post_res, pre_c, collapsed);
        store_u4(p.collapsed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(collapsed));
    }
}

template <int Tp, int K>
cudaError_t launch_oneshot_final_collapse_combine_typed(const MhcFinalCollapseParams& p, cudaStream_t stream) {
    auto launch_w = [&](auto w_tag) -> cudaError_t {
        constexpr int W = decltype(w_tag)::value;
        constexpr std::uint32_t kColCtas = static_cast<std::uint32_t>(kChunkSlices / W);
        const std::uint32_t max_rows = 128u / kColCtas;
        const std::uint32_t row_blocks = std::min<std::uint32_t>(p.rows, max_rows > 0u ? max_rows : 1u);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(kColCtas, row_blocks, 1u);
        cfg.blockDim = dim3(static_cast<unsigned>(32 * W), 1u, 1u);
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, mhc_oneshot_final_collapse_combine_kernel<Tp, W, K>, p);
    };
    if (p.rows <= 12u) return launch_w(std::integral_constant<int, 2>{});   // 10 CTAs/row
    if (p.rows <= 26u) return launch_w(std::integral_constant<int, 4>{});   // 5 CTAs/row
    return launch_w(std::integral_constant<int, 10>{});                     // 2 CTAs/row
}

template <int Tp, int K>
cudaError_t dispatch_oneshot_combine(const MhcPostPreParams& p, bool weight_is_f32, cudaStream_t stream) {
    const bool has_engram = (p.engram_kv != nullptr);
    auto launch_cl = [&](auto cl_tag) -> cudaError_t {
        constexpr int CL = decltype(cl_tag)::value;
        if constexpr (CL == 1) {
            if (has_engram) {
                return launch_oneshot_nocluster<mhc_oneshot_u4_nomix_nocluster_combine_kernel<Tp, true, K>>(
                    p, 32 * kChunkSlices, weight_is_f32, stream);
            }
            return launch_oneshot_nocluster<mhc_oneshot_u4_nomix_nocluster_combine_kernel<Tp, false, K>>(
                p, 32 * kChunkSlices, weight_is_f32, stream);
        } else {
            if (has_engram) {
                return launch_oneshot_kernel<kChunkSlices, CL, mhc_oneshot_u4_nomix_combine_kernel<Tp, CL, true, K>>(
                    p, weight_is_f32, stream);
            }
            return launch_oneshot_kernel<kChunkSlices, CL, mhc_oneshot_u4_nomix_combine_kernel<Tp, CL, false, K>>(
                p, weight_is_f32, stream);
        }
    };
    if constexpr (Tp == 4) {
        // Combine gathers K=3/6 FP32 expert slots per row before the Lamport all-reduce, so
        // CL=10 (2 warps/CTA = 10x slot-gather MLP) is kept at T=9..10, unlike
        // BF16/FP32/expand_pre which drop to CL=5 at rows > 8 to avoid 8-GPC Wave-2 spill.
        if (p.rows <= 10) return launch_cl(std::integral_constant<int, 10>{});
        if (p.rows <= 20) return launch_cl(std::integral_constant<int, 5>{});
    } else {
        if (p.rows <= 20) return launch_cl(std::integral_constant<int, 5>{});
    }
    if (p.rows <= 32) return launch_cl(std::integral_constant<int, 4>{});
    if (p.rows <= 66) return launch_cl(std::integral_constant<int, 2>{});
    return launch_cl(std::integral_constant<int, 1>{});
}

// ============================================================================
// Fused Oneshot Lamport AR + Expand + RMSNorm (Layer 0 end-cap, non-cluster!)
// ============================================================================
// 640 threads (20 warps/CTA, 1 CTA/row): fuses VocabParallelEmbedding TP AR
// directly into mhc_expand_pre (4-stream expand + warp-shuffle RMSNorm).
template <int Tp>
__global__ void __launch_bounds__(32 * kChunkSlices)
    mhc_oneshot_expand_pre_u4_kernel(const __grid_constant__ MhcExpandParams p, bool weight_is_f32) {
    static_assert(Tp == 4 || Tp == 8);
    __shared__ float s_xsq[kChunkSlices];

    const PartialSource& s = p.partials;
    const int lane = threadIdx.x & 31;
    const int slice = threadIdx.x >> 5;
    const int dim = slice * kChunkWarpDims + lane * kChunkDims;

    float nw[8];
    if (weight_is_f32) {
        load_weight_8<float>(p.norm_weight, dim, nw);
    } else {
        load_weight_8<Bf16Bits>(p.norm_weight, dim, nw);
    }

    pdl_wait();
    pdl_trigger();

    for (std::uint32_t row = blockIdx.x; row < p.rows; row += gridDim.x) {
        std::uint32_t uses = 0;
        if (lane == 0) {
            const std::size_t ep_idx =
                static_cast<std::size_t>(row) * kWarpSlices + static_cast<std::size_t>(slice) * 2u;
            uses = s.epoch[ep_idx];
            s.epoch[ep_idx] = uses + 1u;
            s.epoch[ep_idx + 1u] = uses + 1u;
        }
        uses = __shfl_sync(kFullMask, uses, 0);
        const std::uint32_t half = uses & 1u;

        const std::size_t region_off =
            (static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(slice) * kChunkWarpDims) *
            sizeof(float);
        const std::size_t lane_off0 = region_off + static_cast<std::size_t>(lane) * sizeof(uint4);
        const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(Bf16Bits);

        const uint4 own = load_nc_u4(static_cast<const unsigned char*>(s.local) + in_off);
        const uint4 enc = xchg::lamport_encode_bf16_u4(own);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            xchg::st_relaxed_sys_u4(oneshot_slot(s, q, s.rank, half) + lane_off0, enc);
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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
                if (xchg::lamport_ready_u4(seen)) {
                    w[q] = seen;
                    got[q] = true;
                } else {
                    done = false;
                }
            }
            if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
        }

        const uint4 empty =
            make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if (q != s.rank) *reinterpret_cast<uint4*>(oneshot_slot(s, s.rank, q, half) + lane_off0) = empty;
        }

        float vals[Tp][8], x[8];
#pragma unroll
        for (int q = 0; q < Tp; ++q) unpack_bf16_8(w[q], vals[q]);
        xchg::rank_order_sum_8<Tp>(vals, x);

        const uint4 x_raw = pack_bf16_8(x);
        Bf16Bits* res_row = p.residual_out + static_cast<std::size_t>(row) * kFlat;
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            store_u4(res_row + static_cast<std::size_t>(j) * kHidden + dim, x_raw);
        }

        const float warp_sq = warp_sum(sq_sum_8(x));
        if (lane == 0) s_xsq[slice] = warp_sq;
        __syncthreads();
        const float total_sq = warp_sum(lane < kChunkSlices ? s_xsq[lane] : 0.0f);
        const float rstd = rsqrtf(__fdiv_rn(total_sq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[8];
        rms_norm_8(x, nw, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u4(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
        }
    }
    if (blockIdx.x == 0 && p.fp8_out != nullptr) {
        zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
}

template <int Tp, int Cluster>
__global__ void __launch_bounds__(32 * (kChunkSlices / Cluster))
    mhc_oneshot_expand_pre_cluster_kernel(const __grid_constant__ MhcExpandParams p, bool weight_is_f32) {
    constexpr int Warps = kChunkSlices / Cluster;
    static_assert(kChunkSlices % Cluster == 0 && Cluster > 1);
    static_assert(Tp == 4 || Tp == 8);

    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();

    __shared__ float s_xsq[2][kChunkSlices];

    const PartialSource& s = p.partials;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cr = static_cast<int>(cluster.block_rank());
    const int slice = cr * Warps + warp;
    const int dim = slice * kChunkWarpDims + lane * kChunkDims;
    const std::uint32_t cluster_id = blockIdx.x / Cluster;
    const std::uint32_t num_clusters = gridDim.x / Cluster;

    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    float nw[8];
    if (weight_is_f32) {
        load_weight_8<float>(p.norm_weight, dim, nw);
    } else {
        load_weight_8<Bf16Bits>(p.norm_weight, dim, nw);
    }

    pdl_wait();
    pdl_trigger();

    int it = 0;
    for (std::uint32_t row = cluster_id; row < p.rows; row += num_clusters, ++it) {
        const int buf = it & 1;
        std::uint32_t uses = 0;
        if (lane == 0) {
            const std::size_t ep_idx =
                static_cast<std::size_t>(row) * kWarpSlices + static_cast<std::size_t>(slice) * 2u;
            uses = s.epoch[ep_idx];
            s.epoch[ep_idx] = uses + 1u;
            s.epoch[ep_idx + 1u] = uses + 1u;
        }
        uses = __shfl_sync(kFullMask, uses, 0);
        const std::uint32_t half = uses & 1u;

        const std::size_t region_off =
            (static_cast<std::size_t>(row) * kHidden + static_cast<std::size_t>(slice) * kChunkWarpDims) *
            sizeof(float);
        const std::size_t lane_off0 = region_off + static_cast<std::size_t>(lane) * sizeof(uint4);
        const std::size_t in_off = (static_cast<std::size_t>(row) * kHidden + dim) * sizeof(Bf16Bits);

        const uint4 own = load_nc_u4(static_cast<const unsigned char*>(s.local) + in_off);
        const uint4 enc = xchg::lamport_encode_bf16_u4(own);
#pragma unroll
        for (int step = 1; step < Tp; ++step) {
            const int q = (s.rank + step < Tp) ? (s.rank + step) : (s.rank + step - Tp);
            xchg::st_relaxed_sys_u4(oneshot_slot(s, q, s.rank, half) + lane_off0, enc);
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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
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
                const uint4 seen = xchg::ld_relaxed_sys_u4(oneshot_slot(s, s.rank, q, half) + lane_off0);
                if (xchg::lamport_ready_u4(seen)) {
                    w[q] = seen;
                    got[q] = true;
                } else {
                    done = false;
                }
            }
            if (!done) xchg::watch_inbox<kWaitOneshot>(watch, s, uses + 1u, row, slice, got);
        }

        const uint4 empty =
            make_uint4(xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty, xchg::kLamportEmpty);
#pragma unroll
        for (int q = 0; q < Tp; ++q) {
            if (q != s.rank) *reinterpret_cast<uint4*>(oneshot_slot(s, s.rank, q, half) + lane_off0) = empty;
        }

        float vals[Tp][8], x[8];
#pragma unroll
        for (int q = 0; q < Tp; ++q) unpack_bf16_8(w[q], vals[q]);
        xchg::rank_order_sum_8<Tp>(vals, x);

        const uint4 x_raw = pack_bf16_8(x);
        Bf16Bits* res_row = p.residual_out + static_cast<std::size_t>(row) * kFlat;
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            store_u4(res_row + static_cast<std::size_t>(j) * kHidden + dim, x_raw);
        }

        const float warp_sq = warp_sum(sq_sum_8(x));
        if (it == 0) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if (lane < Cluster) *cluster.map_shared_rank(&s_xsq[buf][slice], lane) = warp_sq;
        cluster.sync();

        const float total_sq = warp_sum(lane < kChunkSlices ? s_xsq[buf][lane] : 0.0f);
        const float rstd = rsqrtf(__fdiv_rn(total_sq, static_cast<float>(kHidden)) + p.hp.norm_eps);
        float normed[8];
        rms_norm_8(x, nw, rstd, normed);
        if (!p.skip_bf16_normed) {
            store_u4(p.normed_out + static_cast<std::size_t>(row) * kHidden + dim, pack_bf16_8(normed));
        }
        if (p.fp8_out != nullptr) {
            quant_store_fp8_128_8(normed, p.fp8_out, p.fp8_scale_out, row, dim, p.fp8_t_aligned);
        }
    }
    if (blockIdx.x == 0 && p.fp8_out != nullptr) {
        zero_fp8_scale_tail(p.fp8_scale_out, p.rows, p.fp8_t_aligned);
    }
}

template <int Tp, int Cluster>
cudaError_t launch_oneshot_expand_pre_cluster(const MhcExpandParams& p, bool weight_is_f32, cudaStream_t stream) {
    int sms = 80;
    constexpr int kBlockThreads = 32 * (kChunkSlices / Cluster);
    constexpr auto Kernel = mhc_oneshot_expand_pre_cluster_kernel<Tp, Cluster>;
    int max_cl = 1;
    if (auto e = OneshotAttrCache<Kernel>::template ensure<Cluster, kBlockThreads>(sms, &max_cl, stream); e != cudaSuccess) {
        return e;
    }
    const std::uint32_t sms_cap = static_cast<std::uint32_t>(sms / Cluster > 0 ? sms / Cluster : 1);
    const std::uint32_t occ_cap = static_cast<std::uint32_t>(max_cl > 0 ? max_cl : 1);
    const std::uint32_t max_clusters = occ_cap < sms_cap ? occ_cap : sms_cap;
    const std::uint32_t clusters = p.rows < max_clusters ? p.rows : max_clusters;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(clusters * static_cast<std::uint32_t>(Cluster));
    cfg.blockDim = dim3(static_cast<unsigned>(kBlockThreads));
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = Cluster;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, Kernel, p, weight_is_f32);
}

template <int Tp>
cudaError_t launch_oneshot_expand_pre_typed(const MhcExpandParams& p, bool weight_is_f32, cudaStream_t stream) {
    if constexpr (Tp == 4) {
        if (p.rows <= 8) {
            return launch_oneshot_expand_pre_cluster<Tp, 10>(p, weight_is_f32, stream);
        }
    }
    if (p.rows <= 26) {
        return launch_oneshot_expand_pre_cluster<Tp, 5>(p, weight_is_f32, stream);
    }
    if (p.rows <= 32) {
        return launch_oneshot_expand_pre_cluster<Tp, 4>(p, weight_is_f32, stream);
    }
    if (p.rows <= 66) {
        return launch_oneshot_expand_pre_cluster<Tp, 2>(p, weight_is_f32, stream);
    }
    int sms = 80;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_u4_kernel<Tp>>::template ensure<1>(sms, nullptr, stream); e != cudaSuccess) {
        return e;
    }
    // Reserve 16 SMs headroom so cross-GPU Lamport oneshot grids never starve concurrent side streams.
    const std::uint32_t max_ctas = static_cast<std::uint32_t>(sms > 16 ? (sms - 16) : (sms > 0 ? sms : 1));
    const std::uint32_t ctas = p.rows < max_ctas ? p.rows : max_ctas;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(32u * kChunkSlices);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, mhc_oneshot_expand_pre_u4_kernel<Tp>, p, weight_is_f32);
}

}  // namespace

cudaError_t launch_mhc_oneshot_expand_pre_tp_step(const MhcExpandParams& params, int tp, bool weight_is_f32,
                                                  cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > params.partials.capacity) return cudaErrorInvalidValue;
    if (tp == 4) return launch_oneshot_expand_pre_typed<4>(params, weight_is_f32, stream);
    if (tp == 8) return launch_oneshot_expand_pre_typed<8>(params, weight_is_f32, stream);
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_oneshot_final_collapse_tp_step(const MhcFinalCollapseParams& params, int tp, bool x_is_f32,
                                                      cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > params.partials.capacity) return cudaErrorInvalidValue;
    if (tp == 4) {
        return x_is_f32 ? launch_oneshot_final_collapse_typed<4, true>(params, stream)
                        : launch_oneshot_final_collapse_typed<4, false>(params, stream);
    }
    if (tp == 8) {
        return x_is_f32 ? launch_oneshot_final_collapse_typed<8, true>(params, stream)
                        : launch_oneshot_final_collapse_typed<8, false>(params, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_oneshot_final_collapse_tp_step_combine(const MhcFinalCollapseParams& params, int tp,
                                                              cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > params.partials.capacity) return cudaErrorInvalidValue;
    if (params.combine.top_k != 6 && params.combine.top_k != 3) return cudaErrorInvalidValue;
    if (tp == 4) {
        return (params.combine.top_k == 6) ? launch_oneshot_final_collapse_combine_typed<4, 6>(params, stream)
                                           : launch_oneshot_final_collapse_combine_typed<4, 3>(params, stream);
    }
    if (tp == 8) {
        return (params.combine.top_k == 6) ? launch_oneshot_final_collapse_combine_typed<8, 6>(params, stream)
                                           : launch_oneshot_final_collapse_combine_typed<8, 3>(params, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t prepare_mhc_kernels() {
    if (auto e = prepare_local_mhc_kernels(); e != cudaSuccess) return e;
    int sms = 0;
#define KEEL_PREP_U4(TP, CL)                                                                                          \
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_kernel<TP, false, CL, false>>::template ensure<                \
            CL, 32 * (kChunkSlices / (CL))>(sms);                                                                     \
        e != cudaSuccess)                                                                                             \
        return e;                                                                                                     \
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_kernel<TP, false, CL, true>>::template ensure<                 \
            CL, 32 * (kChunkSlices / (CL))>(sms);                                                                     \
        e != cudaSuccess)                                                                                             \
        return e
#define KEEL_PREP_40S(TP, F32, CL, MIX)                                                                        \
    if (auto e = OneshotAttrCache<mhc_oneshot_40s_kernel<TP, F32, CL, MIX>>::template ensure<                  \
            CL, 32 * (kWarpSlices / (CL))>(sms);                                                               \
        e != cudaSuccess)                                                                                      \
        return e

#define KEEL_PREP_TP_COMMON(TP)         \
    KEEL_PREP_U4(TP, 10);               \
    KEEL_PREP_U4(TP, 5);                \
    KEEL_PREP_U4(TP, 4);                \
    KEEL_PREP_U4(TP, 2);                \
    KEEL_PREP_40S(TP, true, 10, false); \
    KEEL_PREP_40S(TP, true, 5, false);  \
    KEEL_PREP_40S(TP, true, 4, false);  \
    KEEL_PREP_40S(TP, false, 10, true); \
    KEEL_PREP_40S(TP, false, 5, true);  \
    KEEL_PREP_40S(TP, false, 4, true);  \
    KEEL_PREP_40S(TP, true, 10, true);  \
    KEEL_PREP_40S(TP, true, 5, true);   \
    KEEL_PREP_40S(TP, true, 4, true)

    KEEL_PREP_TP_COMMON(4);
    KEEL_PREP_40S(4, true, 2, false);
    KEEL_PREP_40S(4, false, 2, true);
    KEEL_PREP_40S(4, true, 2, true);
    KEEL_PREP_TP_COMMON(8);
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_kernel<4, false, false>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_kernel<4, false, true>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_kernel<4, true, false>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_kernel<4, true, true>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_u4_kernel<4>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_cluster_kernel<4, 10>>::template ensure<10, 32 * (kChunkSlices / 10)>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_cluster_kernel<4, 5>>::template ensure<5, 32 * (kChunkSlices / 5)>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_cluster_kernel<4, 4>>::template ensure<4, 32 * (kChunkSlices / 4)>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_cluster_kernel<4, 2>>::template ensure<2, 32 * (kChunkSlices / 2)>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_kernel<8, false, false>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_kernel<8, false, true>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_kernel<8, true, false>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_kernel<8, true, true>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_u4_kernel<8>>::template ensure<1>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_cluster_kernel<8, 10>>::template ensure<10, 32 * (kChunkSlices / 10)>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_cluster_kernel<8, 5>>::template ensure<5, 32 * (kChunkSlices / 5)>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_cluster_kernel<8, 4>>::template ensure<4, 32 * (kChunkSlices / 4)>(sms); e != cudaSuccess) return e;
    if (auto e = OneshotAttrCache<mhc_oneshot_expand_pre_cluster_kernel<8, 2>>::template ensure<2, 32 * (kChunkSlices / 2)>(sms); e != cudaSuccess) return e;
#define KEEL_PREP_U4_COMB(TP, CL, K)                                                                                 \
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_combine_kernel<TP, CL, false, K>>::template ensure<           \
            CL, 32 * (kChunkSlices / (CL))>(sms);                                                                    \
        e != cudaSuccess)                                                                                            \
        return e;                                                                                                    \
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_combine_kernel<TP, CL, true, K>>::template ensure<            \
            CL, 32 * (kChunkSlices / (CL))>(sms);                                                                    \
        e != cudaSuccess)                                                                                            \
        return e
#define KEEL_PREP_COMB_TP_K(TP, K)                                                                                   \
    KEEL_PREP_U4_COMB(TP, 10, K);                                                                                    \
    KEEL_PREP_U4_COMB(TP, 5, K);                                                                                     \
    KEEL_PREP_U4_COMB(TP, 4, K);                                                                                     \
    KEEL_PREP_U4_COMB(TP, 2, K);                                                                                     \
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_combine_kernel<TP, false, K>>::template ensure<1>(  \
            sms);                                                                                                    \
        e != cudaSuccess)                                                                                            \
        return e;                                                                                                    \
    if (auto e = OneshotAttrCache<mhc_oneshot_u4_nomix_nocluster_combine_kernel<TP, true, K>>::template ensure<1>(   \
            sms);                                                                                                    \
        e != cudaSuccess)                                                                                            \
        return e
    KEEL_PREP_COMB_TP_K(4, 6);
    KEEL_PREP_COMB_TP_K(4, 3);
    KEEL_PREP_COMB_TP_K(8, 6);
    KEEL_PREP_COMB_TP_K(8, 3);
#undef KEEL_PREP_COMB_TP_K
#undef KEEL_PREP_U4_COMB
#undef KEEL_PREP_TP_COMMON
#undef KEEL_PREP_40S
#undef KEEL_PREP_U4
    return cudaSuccess;
}

cudaError_t launch_mhc_oneshot_tp_step(const MhcPostPreParams& params, int tp, bool x_is_f32, bool weight_is_f32,
                                       cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > params.partials.capacity) return cudaErrorInvalidValue;
    if (tp == 4) {
        return x_is_f32 ? dispatch_oneshot<4, true>(params, weight_is_f32, stream)
                        : dispatch_oneshot<4, false>(params, weight_is_f32, stream);
    }
    if (tp == 8) {
        return x_is_f32 ? dispatch_oneshot<8, true>(params, weight_is_f32, stream)
                        : dispatch_oneshot<8, false>(params, weight_is_f32, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_mhc_oneshot_tp_step_combine(const MhcPostPreParams& params, int tp, bool weight_is_f32,
                                               cudaStream_t stream) {
    if (params.rows == 0) return cudaSuccess;
    if (params.rows > params.partials.capacity) return cudaErrorInvalidValue;
    if (params.combine.top_k != 6 && params.combine.top_k != 3) return cudaErrorInvalidValue;
    if (tp == 4) {
        return (params.combine.top_k == 6) ? dispatch_oneshot_combine<4, 6>(params, weight_is_f32, stream)
                                           : dispatch_oneshot_combine<4, 3>(params, weight_is_f32, stream);
    }
    if (tp == 8) {
        return (params.combine.top_k == 6) ? dispatch_oneshot_combine<8, 6>(params, weight_is_f32, stream)
                                           : dispatch_oneshot_combine<8, 3>(params, weight_is_f32, stream);
    }
    return cudaErrorInvalidValue;
}

}  // namespace keel_deepseek_v41::mhc
