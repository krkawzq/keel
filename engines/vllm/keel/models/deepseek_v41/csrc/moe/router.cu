// SM90a Fused MoE Router (`moe_router_topk`):
// logits = hidden_states [T, H] @ gate_weight [E, H]^T (row-major, zero weight copy)
// scores = scoring_func(logits) (sqrtsoftplus / sigmoid / softmax)
// topk_ids = topk(scores + e_score_correction_bias, K) (deterministic lower-id tie-break)
// topk_weights = renormalize(scores[topk_ids]) * routed_scaling_factor
//
// Regimes:
// 1. Small-T (T <= 16, H = 5120, E in {384, 128}, BF16 or FP32 gate_weight):
// 128-CTA split-E full-K register-reused GEMM+score kernel with batched L2
// activation loads, PDL-chained into a warp-tree top-k tail kernel.
// 2. Medium/Large-T (T > 16, H = 5120, E in {384, 128}, BF16 gate_weight):
// Single-kernel Hopper 2D TMA + WGMMA fused tile kernel (CW=1 BM=64 for
// medium T, CW=2 BM=128 for large T) with portable cluster K-split DSM
// reduction and in-epilogue warp-tree top-k (zero [T, E] global buffer).
// 3. General fallback (FP32 T > 16 or arbitrary E/K/H):
// ATen/cuBLAS FP32 GEMM + PDL-chained top-k tail kernel.

#include "common/keel_deepseek_v41_contract.h"
#include "common/sm90_tma.cuh"
#include "common/sm90_wgmma.cuh"
#include "moe/moe_ops.h"
#include "moe/router_common.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace keel_deepseek_v41 {
namespace {

using keel_deepseek_v41::moe::ScoringFunc;
using keel_deepseek_v41::moe::apply_elementwise_score;
using keel_deepseek_v41::moe::block_exclusive_scan_e;
using keel_deepseek_v41::moe::dot8_bf16;
using keel_deepseek_v41::moe::dot8_fp32w_bf16x;
using keel_deepseek_v41::moe::kFullMask;
using keel_deepseek_v41::moe::load_global_v4_nc;
using keel_deepseek_v41::moe::load_global_v4_prewait_cs;
using keel_deepseek_v41::moe::order_key;
using keel_deepseek_v41::moe::pdl_trigger;
using keel_deepseek_v41::moe::pdl_wait;
using keel_deepseek_v41::moe::quantize_row_bf16_to_mxfp8_160;
using keel_deepseek_v41::moe::quantize_row_bf16_to_mxfp8_320;
using keel_deepseek_v41::moe::quantize_row_bf16_to_mxfp8_640;
using keel_deepseek_v41::moe::warp_topk_tree;
using keel_deepseek_v41::moe::warp_topk_tree_coalesced;

namespace sm90 = deepseek_v41::kernels::sm90a;
namespace wgmma = deepseek_v41::kernels::sm90a::wgmma;

ScoringFunc parse_scoring_func(const std::string& name) {
    if (name == "sqrtsoftplus") return ScoringFunc::kSqrtSoftplus;
    if (name == "sigmoid") return ScoringFunc::kSigmoid;
    if (name == "softmax") return ScoringFunc::kSoftmax;
    TORCH_CHECK(false, "moe_router_topk: unsupported scoring_func '", name,
                "' (expected 'sqrtsoftplus', 'sigmoid', or 'softmax')");
}

template <auto Kernel, int SmemBytes>
void ensure_max_dynamic_smem(int device) {
    static std::mutex mu;
    static std::unordered_set<int> configured;
    std::lock_guard<std::mutex> lock(mu);
    if (configured.count(device) > 0) return;
    cudaError_t err = cudaFuncSetAttribute(
        Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SmemBytes);
    TORCH_CHECK(err == cudaSuccess,
                "cudaFuncSetAttribute(MaxDynamicSharedMemorySize) failed: ",
                cudaGetErrorString(err));
    configured.insert(device);
}

struct RouterScratch {
    std::mutex mu;
    at::Tensor scores_buf;
    at::Tensor counter_buf;
    std::size_t scores_cap = 0;
    // Keep replaced scratch buffers alive so captured CUDA Graphs never UAF on growth.
    std::vector<at::Tensor> retired_scores;
};

struct RouterScratchPtrs {
    float* scores;
    unsigned* counter;
};

RouterScratchPtrs get_router_scratch(int device, std::size_t need_floats, cudaStream_t stream, at::Tensor& holder) {
    static constexpr int kMaxDevs = 64;
    static auto* table = new std::array<RouterScratch, kMaxDevs>();
    TORCH_CHECK(device >= 0 && device < kMaxDevs, "moe_router_topk: invalid device ", device);
    auto& st = (*table)[device];

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &cap_status);
    const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

    std::lock_guard<std::mutex> lock(st.mu);
    const auto dev = at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device));
    if (!st.counter_buf.defined()) {
        TORCH_CHECK(!capturing, "moe_router_topk: warmup required before CUDA Graph capture");
        st.counter_buf = at::zeros({128}, at::TensorOptions().dtype(at::kInt).device(dev));
    }
    unsigned* counter_ptr = reinterpret_cast<unsigned*>(st.counter_buf.data_ptr<int32_t>());

    if (st.scores_cap >= need_floats && st.scores_buf.defined()) {
        return {st.scores_buf.data_ptr<float>(), counter_ptr};
    }
    if (capturing) {
        holder = at::empty({static_cast<int64_t>(need_floats)}, at::TensorOptions().dtype(at::kFloat).device(dev));
        return {holder.data_ptr<float>(), counter_ptr};
    }
    const std::size_t alloc = std::max<std::size_t>(need_floats, std::size_t{2048u} * 384u);
    if (st.scores_buf.defined()) {
        st.retired_scores.push_back(std::move(st.scores_buf));
    }
    st.scores_buf = at::empty({static_cast<int64_t>(alloc)}, at::TensorOptions().dtype(at::kFloat).device(dev));
    st.scores_cap = alloc;
    return {st.scores_buf.data_ptr<float>(), counter_ptr};
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// Regime 1A: Single-Kernel / Streaming Split-E x Split-K BF16 Tensor-Core Router
// ============================================================================
// Reads row-major BF16 gate_weight [E, 5120] with zero repacking via K-permutation-
// invariant mma.sync.aligned.m16n8k16. Each CTA owns 16 experts x (5120 / KS) K-slice;
// cluster of KS CTAs reduces partial logits via DSM; when FusedTail=true, the last
// arriving CTA runs warp_topk_tree in-kernel (zero second launch) and resets *counter.

template <int E, int K, int KG, int KS, int NT, ScoringFunc Func, bool FusedTail>
__global__ void __launch_bounds__(KG * 32) router_split_mma_h5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_weight,
    const float* __restrict__ bias,
    float* __restrict__ scores,
    unsigned* __restrict__ counter,
    float* __restrict__ topk_weights,
    std::int32_t* __restrict__ topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor) {
    constexpr int kHidden = 5120;
    constexpr int kEB = 16;
    constexpr int kEBlocks = E / kEB;
    constexpr int kThreads = KG * 32;
    constexpr int kTotalChunks = kHidden / 32;  // 160 chunks of 32 BF16
    constexpr int kSlices = KG * KS;
    constexpr int CH = kTotalChunks / kSlices;
    constexpr int kRowStride = 20;  // padded from 16 to eliminate 4-way bank conflicts
    constexpr int kTiles = NT / 8;
    static_assert(E % kEB == 0 && kTotalChunks % kSlices == 0 && NT % 8 == 0);
    static_assert(KS >= 1 && KS <= 8);

    constexpr std::size_t kPartFloats = static_cast<std::size_t>(KG) * NT * kRowStride;
    constexpr std::size_t kCtaFloats = static_cast<std::size_t>(NT) * kEB;
    constexpr std::size_t kTailFloats = FusedTail ? static_cast<std::size_t>(KG) * E : 0;
    constexpr std::size_t kWorkFloats =
        (kPartFloats + kCtaFloats > kTailFloats) ? (kPartFloats + kCtaFloats) : kTailFloats;

    __shared__ __align__(16) float bias_smem[FusedTail ? E : 1];
    __shared__ __align__(16) float work_smem[kWorkFloats];
    float* part = work_smem;
    float* cta = work_smem + kPartFloats;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int eb = static_cast<int>(blockIdx.x);
    const int ks = static_cast<int>(blockIdx.y);
    const int slice = ks * KG + warp;
    const int k_slice_base = slice * CH * 32 + 8 * t;

    // Preload this warp's 16-expert x K-slice weights before pdl_wait.
    uint4 w0[CH];
    uint4 w1[CH];
    const __nv_bfloat16* w_row0 =
        gate_weight + static_cast<std::size_t>(eb * kEB + g) * kHidden + k_slice_base;
    const __nv_bfloat16* w_row1 =
        gate_weight + static_cast<std::size_t>(eb * kEB + g + 8) * kHidden + k_slice_base;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        w0[c] = load_global_v4_prewait_cs(w_row0 + c * 32);
        w1[c] = load_global_v4_prewait_cs(w_row1 + c * 32);
    }

    if constexpr (FusedTail) {
        if (bias != nullptr) {
            for (int e = threadIdx.x; e < E; e += kThreads) {
                bias_smem[e] = bias[e];
            }
        } else {
            for (int e = threadIdx.x; e < E; e += kThreads) {
                bias_smem[e] = 0.0f;
            }
        }
    }

    pdl_wait();
    if constexpr (!FusedTail) {
        pdl_trigger();
    }

    namespace cg = cooperative_groups;
    float* my_part = part + static_cast<std::size_t>(warp) * NT * kRowStride;
    const __nv_bfloat16* x_base = x + k_slice_base;

    for (int t_base = 0; t_base < T; t_base += NT) {
        const int rows = (T - t_base < NT) ? (T - t_base) : NT;

#pragma unroll
        for (int nt = 0; nt < kTiles; ++nt) {
            const int r_tile = nt * 8;
            if (r_tile >= rows) break;
            const int gr = t_base + r_tile + g;
            const bool valid_r = (r_tile + g < rows);
            const __nv_bfloat16* x_row =
                x_base + static_cast<std::size_t>(valid_r ? gr : 0) * kHidden;

            uint4 xv[CH];
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                xv[c] = valid_r ? load_global_v4_nc(x_row + c * 32) : make_uint4(0u, 0u, 0u, 0u);
            }

            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                mma_m16n8k16_bf16(acc0, w0[c].x, w1[c].x, w0[c].y, w1[c].y, xv[c].x, xv[c].y);
                mma_m16n8k16_bf16(acc1, w0[c].z, w1[c].z, w0[c].w, w1[c].w, xv[c].z, xv[c].w);
            }

            const int r0 = r_tile + 2 * t;
            my_part[r0 * kRowStride + g] = acc0[0] + acc1[0];
            my_part[(r0 + 1) * kRowStride + g] = acc0[1] + acc1[1];
            my_part[r0 * kRowStride + g + 8] = acc0[2] + acc1[2];
            my_part[(r0 + 1) * kRowStride + g + 8] = acc0[3] + acc1[3];
        }

        __syncthreads();

        const int n_elems = rows * kEB;
        for (int i = threadIdx.x; i < n_elems; i += kThreads) {
            const int r = i >> 4;
            const int e_loc = i & 15;
            const int off = r * kRowStride + e_loc;
            float v = part[off];
#pragma unroll
            for (int q = 1; q < KG; ++q) {
                v += part[static_cast<std::size_t>(q) * NT * kRowStride + off];
            }
            cta[i] = v;
        }

        if constexpr (KS > 1) {
            cg::cluster_group cluster = cg::this_cluster();
            const int rank = static_cast<int>(cluster.block_rank());
            cluster.sync();
            const float* remote[KS];
#pragma unroll
            for (int q = 0; q < KS; ++q) {
                remote[q] = cluster.map_shared_rank(cta, q);
            }
            const int begin = (n_elems * rank) / KS;
            const int end = (n_elems * (rank + 1)) / KS;
            for (int i = begin + threadIdx.x; i < end; i += kThreads) {
                float v = remote[0][i];
#pragma unroll
                for (int q = 1; q < KS; ++q) {
                    v += remote[q][i];
                }
                const int r = t_base + (i >> 4);
                const int e = eb * kEB + (i & 15);
                scores[static_cast<std::size_t>(r) * E + e] = apply_elementwise_score<Func>(v);
            }
            cluster.sync();
        } else {
            __syncthreads();
            for (int i = threadIdx.x; i < n_elems; i += kThreads) {
                const int r = t_base + (i >> 4);
                const int e = eb * kEB + (i & 15);
                scores[static_cast<std::size_t>(r) * E + e] = apply_elementwise_score<Func>(cta[i]);
            }
            if (t_base + NT < T) {
                __syncthreads();
            }
        }
    }

    if constexpr (FusedTail) {
        constexpr unsigned kTotalCtas = static_cast<unsigned>(kEBlocks * KS);
        __shared__ unsigned is_last;
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned old;
            asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                         : "=r"(old) : "l"(counter) : "memory");
            if (old == kTotalCtas - 1u) {
                is_last = 1u;
                atomicExch(counter, 0u);
            } else {
                is_last = 0u;
            }
        }
        __syncthreads();
        if (!is_last) return;

        pdl_trigger();

        constexpr int J = E / 32;
        float* row_buf = work_smem + static_cast<std::size_t>(warp) * E;
        float b[J];
#pragma unroll
        for (int q = 0; q < J / 4; ++q) {
            if (bias != nullptr) {
                const float4 bv = reinterpret_cast<const float4*>(bias + lane * J)[q];
                b[4 * q + 0] = bv.x;
                b[4 * q + 1] = bv.y;
                b[4 * q + 2] = bv.z;
                b[4 * q + 3] = bv.w;
            } else {
                b[4 * q + 0] = 0.0f;
                b[4 * q + 1] = 0.0f;
                b[4 * q + 2] = 0.0f;
                b[4 * q + 3] = 0.0f;
            }
        }

        for (int row = warp; row < T; row += KG) {
            const float* row_in = scores + static_cast<std::size_t>(row) * E;
            float s[J];
#pragma unroll
            for (int q = 0; q < J / 4; ++q) {
                const float4 v = __ldcg(reinterpret_cast<const float4*>(row_in + lane * J) + q);
                s[4 * q + 0] = v.x;
                s[4 * q + 1] = v.y;
                s[4 * q + 2] = v.z;
                s[4 * q + 3] = v.w;
            }

            int out_idx;
            float out_weight;
            warp_topk_tree<E, K, Func>(
                s, b, row_buf, lane, renormalize, routed_scaling_factor, out_idx, out_weight);

            if (lane < K) {
                topk_ids[static_cast<std::size_t>(row) * K + lane] = out_idx;
                topk_weights[static_cast<std::size_t>(row) * K + lane] = out_weight;
            }
        }
    }
}

template <int E, int K, int KG, int KS, int NT, ScoringFunc Func, bool FusedTail>
void launch_split_mma_h5120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const float* bias,
    float* scores,
    unsigned* counter,
    float* topk_weights,
    std::int32_t* topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    cudaStream_t stream) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(E / 16, KS, 1);
    config.blockDim = dim3(KG * 32);
    config.stream = stream;

    cudaLaunchAttribute attrs[2];
    int num_attrs = 0;
    attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
    ++num_attrs;
    if constexpr (KS > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim.x = 1;
        attrs[num_attrs].val.clusterDim.y = KS;
        attrs[num_attrs].val.clusterDim.z = 1;
        ++num_attrs;
    }
    config.attrs = attrs;
    config.numAttrs = num_attrs;

    const cudaError_t err = cudaLaunchKernelEx(
        &config,
        router_split_mma_h5120_kernel<E, K, KG, KS, NT, Func, FusedTail>,
        x, w, bias, scores, counter, topk_weights, topk_ids, T, renormalize, routed_scaling_factor);
    TORCH_CHECK(err == cudaSuccess, "router_split_mma_h5120 launch failed: ", cudaGetErrorString(err));
}

// ============================================================================
// Regime 1A-FullK: Cluster-free Full-K MMA Router (48 CTAs Main / 16 CTAs Draft)
// ============================================================================
// Each CTA owns 8 experts over the entire K = 5120 (zero cluster sync, zero cross-CTA K reduction).
// 20 warps split K into 8 chunks of 32 BF16 each. Uses mma.m16n8k16 with M=16 tokens, N=8 experts
// so NT = 16/32/64 tokens reuse preloaded weights in registers.
// Supports:
// - FusedTail=true: last-arriving router CTA runs warp_topk_tree in-kernel (zero second launch).
// - FusedPrep=true (requires FusedTail=true): grid launches kBlocks + T CTAs so CTAs [kBlocks, kBlocks+T)
// quantize x_bf16 -> (x_fp8, x_scale) in parallel with routing, and the last router CTA immediately
// runs bitmap-popc deterministic counting sort in SMEM -> 1 single kernel for Router + TopK + Prep!

template <int E, int K, int kEB, int KW, int NT, ScoringFunc Func, bool FusedTail, bool FusedPrep = false>
__global__ void __launch_bounds__(KW * 32) router_fullk_mma_h5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_weight,
    const float* __restrict__ bias,
    float* __restrict__ scores,
    unsigned* __restrict__ counter,
    float* __restrict__ topk_weights,
    std::int32_t* __restrict__ topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    std::uint8_t* __restrict__ x_fp8 = nullptr,
    std::uint8_t* __restrict__ x_scale = nullptr,
    std::int32_t* __restrict__ expert_count = nullptr,
    std::int32_t* __restrict__ expert_offset = nullptr,
    std::int32_t* __restrict__ sorted_slot = nullptr,
    std::int32_t* __restrict__ active_experts = nullptr,
    std::int32_t* __restrict__ num_active = nullptr) {
    constexpr int kHidden = 5120;
    constexpr int kBlocks = E / kEB;
    constexpr int kThreads = KW * 32;
    constexpr int kTotalChunks = kHidden / 32;  // 160
    constexpr int CH = kTotalChunks / KW;       // 8 for KW=20, 10 for KW=16
    constexpr int kMTiles = (NT + 15) / 16;
    static_assert(E % kEB == 0 && kEB >= 1 && kEB <= 8 && (kEB & (kEB - 1)) == 0);
    static_assert(kTotalChunks % KW == 0);
    static_assert(!FusedPrep || (FusedTail && kThreads >= E && kThreads >= 160 && NT <= 64));

    const int eb = static_cast<int>(blockIdx.x);
    if constexpr (FusedPrep) {
        if (eb >= kBlocks) {
            pdl_wait();
            const int q_ctas = static_cast<int>(gridDim.x) - kBlocks;
            for (int row = eb - kBlocks; row < T; row += q_ctas) {
                if constexpr (kThreads >= 640) {
                    quantize_row_bf16_to_mxfp8_640(x, x_fp8, x_scale, static_cast<std::size_t>(row));
                } else if constexpr (kThreads >= 320) {
                    quantize_row_bf16_to_mxfp8_320(x, x_fp8, x_scale, static_cast<std::size_t>(row));
                } else {
                    quantize_row_bf16_to_mxfp8_160(x, x_fp8, x_scale, static_cast<std::size_t>(row));
                }
            }
            return;
        }
    }

    constexpr int kMaxWords = (NT + 31) >> 5;
    constexpr int kPartStride = NT * kEB + 4;  // padded to avoid 4-way SMEM bank conflicts
    constexpr std::size_t kPartFloats = static_cast<std::size_t>(KW) * kPartStride;
    constexpr std::size_t kPrepFloats = FusedPrep ? (static_cast<std::size_t>(E * (kMaxWords + 1)) + 16) : 0;
    constexpr std::size_t kWorkFloats = (kPartFloats > kPrepFloats) ? kPartFloats : kPrepFloats;

    __shared__ __align__(16) float work_smem[kWorkFloats];
    __shared__ std::int32_t s_idx[FusedPrep ? (NT * K) : 1];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3
    const int k_warp_base = warp * CH * 32 + 8 * t;

    // Preload this CTA's kEB experts x warp's K-slice into CH uint4s before pdl_wait.
    uint4 wv[CH];
    const __nv_bfloat16* w_row =
        gate_weight + static_cast<std::size_t>(eb * kEB + (g < kEB ? g : 0)) * kHidden + k_warp_base;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        wv[c] = (g < kEB) ? load_global_v4_prewait_cs(w_row + c * 32) : make_uint4(0u, 0u, 0u, 0u);
    }

    pdl_wait();
    if constexpr (!FusedTail) {
        pdl_trigger();
    }

    float* my_part = work_smem + static_cast<std::size_t>(warp) * kPartStride;
    const __nv_bfloat16* x_base = x + k_warp_base;

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int r0 = mt * 16 + g;
        const bool v0 = (r0 < T);
        const __nv_bfloat16* x_r0 = x_base + static_cast<std::size_t>(v0 ? r0 : 0) * kHidden;

        if constexpr (NT <= 8) {
            uint4 xa[CH];
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                xa[c] = v0 ? load_global_v4_nc(x_r0 + c * 32) : make_uint4(0u, 0u, 0u, 0u);
            }

            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                mma_m16n8k16_bf16(acc0, xa[c].x, 0u, xa[c].y, 0u, wv[c].x, wv[c].y);
                mma_m16n8k16_bf16(acc1, xa[c].z, 0u, xa[c].w, 0u, wv[c].z, wv[c].w);
            }

            if (r0 < NT) {
                if (2 * t < kEB) my_part[r0 * kEB + 2 * t] = acc0[0] + acc1[0];
                if (2 * t + 1 < kEB) my_part[r0 * kEB + 2 * t + 1] = acc0[1] + acc1[1];
            }
        } else {
            // Mini-batch x loads in groups of 2 chunks to avoid register spilling wv[CH] to local memory!
            const int r1 = r0 + 8;
            const bool v1 = (r1 < T);
            const __nv_bfloat16* x_r1 = x_base + static_cast<std::size_t>(v1 ? r1 : 0) * kHidden;

            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            constexpr int kStep = 2;
#pragma unroll
            for (int c0 = 0; c0 < CH; c0 += kStep) {
                uint4 xa[kStep];
                uint4 xb[kStep];
#pragma unroll
                for (int j = 0; j < kStep; ++j) {
                    if (c0 + j < CH) {
                        xa[j] = v0 ? load_global_v4_nc(x_r0 + (c0 + j) * 32) : make_uint4(0u, 0u, 0u, 0u);
                        xb[j] = v1 ? load_global_v4_nc(x_r1 + (c0 + j) * 32) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
#pragma unroll
                for (int j = 0; j < kStep; ++j) {
                    if (c0 + j < CH) {
                        const int c = c0 + j;
                        mma_m16n8k16_bf16(acc0, xa[j].x, xb[j].x, xa[j].y, xb[j].y, wv[c].x, wv[c].y);
                        mma_m16n8k16_bf16(acc1, xa[j].z, xb[j].z, xa[j].w, xb[j].w, wv[c].z, wv[c].w);
                    }
                }
            }

            if (r0 < NT) {
                if (2 * t < kEB) my_part[r0 * kEB + 2 * t] = acc0[0] + acc1[0];
                if (2 * t + 1 < kEB) my_part[r0 * kEB + 2 * t + 1] = acc0[1] + acc1[1];
            }
            if (r1 < NT) {
                if (2 * t < kEB) my_part[r1 * kEB + 2 * t] = acc0[2] + acc1[2];
                if (2 * t + 1 < kEB) my_part[r1 * kEB + 2 * t + 1] = acc0[3] + acc1[3];
            }
        }
    }

    __syncthreads();

    const int n_elems = T * kEB;
    for (int i = threadIdx.x; i < n_elems; i += kThreads) {
        float v = work_smem[i];
#pragma unroll
        for (int q = 1; q < KW; ++q) {
            v += work_smem[static_cast<std::size_t>(q) * kPartStride + i];
        }
        const int r = i / kEB;
        const int e = eb * kEB + (i % kEB);
        scores[static_cast<std::size_t>(r) * E + e] = apply_elementwise_score<Func>(v);
    }

    if constexpr (FusedTail) {
        __shared__ unsigned is_last;
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned old;
            asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                         : "=r"(old) : "l"(counter) : "memory");
            if (old == static_cast<unsigned>(kBlocks - 1)) {
                is_last = 1u;
                atomicExch(counter, 0u);
            } else {
                is_last = 0u;
            }
        }
        __syncthreads();
        if (!is_last) return;

        pdl_trigger();

        const int tid = static_cast<int>(threadIdx.x);
        if constexpr (FusedPrep) {
            auto* s_bitmap = reinterpret_cast<std::uint32_t*>(work_smem);
            const int nwords = (kMaxWords == 1) ? 1 : ((T + 31) >> 5);
            for (int i = tid; i < E * nwords; i += kThreads) {
                s_bitmap[i] = 0u;
            }
        }

        constexpr int J = E / 32;
        if (warp < T) {
            float b[J];
#pragma unroll
            for (int q = 0; q < J / 4; ++q) {
                if (bias != nullptr) {
                    const float4 bv = reinterpret_cast<const float4*>(bias + lane * J)[q];
                    b[4 * q + 0] = bv.x;
                    b[4 * q + 1] = bv.y;
                    b[4 * q + 2] = bv.z;
                    b[4 * q + 3] = bv.w;
                } else {
                    b[4 * q + 0] = 0.0f;
                    b[4 * q + 1] = 0.0f;
                    b[4 * q + 2] = 0.0f;
                    b[4 * q + 3] = 0.0f;
                }
            }

            for (int row = warp; row < T; row += KW) {
                const float* row_in = scores + static_cast<std::size_t>(row) * E;
                float s[J];
#pragma unroll
                for (int q = 0; q < J / 4; ++q) {
                    const float4 v = __ldcg(reinterpret_cast<const float4*>(row_in + lane * J) + q);
                    s[4 * q + 0] = v.x;
                    s[4 * q + 1] = v.y;
                    s[4 * q + 2] = v.z;
                    s[4 * q + 3] = v.w;
                }
                int out_idx;
                float out_weight;
                warp_topk_tree<E, K, Func>(
                    s, b, nullptr, lane, renormalize, routed_scaling_factor, out_idx, out_weight);
                if (lane < K) {
                    const int slot = row * K + lane;
                    topk_ids[slot] = out_idx;
                    topk_weights[slot] = out_weight;
                    if constexpr (FusedPrep) {
                        s_idx[slot] = out_idx;
                    }
                }
            }
        }

        if constexpr (FusedPrep) {
            __syncthreads();
            // Reuse work_smem for bitmap-popc deterministic counting sort (already zeroed!).
            auto* s_bitmap = reinterpret_cast<std::uint32_t*>(work_smem);
            auto* s_off = reinterpret_cast<std::int32_t*>(s_bitmap + E * kMaxWords);
            auto* s_warp = reinterpret_cast<std::uint32_t*>(s_off + E);
            const int total_slots = T * K;

            if constexpr (kMaxWords == 1) {
                if (tid < total_slots) {
                    const std::int32_t eid = s_idx[tid];
                    if (eid >= 0 && eid < E) {
                        const int row = tid / K;
                        atomicOr(&s_bitmap[eid], 1u << row);
                    }
                }
                __syncthreads();

                const std::uint32_t bm = (tid < E) ? s_bitmap[tid] : 0u;
                const std::uint32_t cnt = static_cast<std::uint32_t>(__popc(bm));
                const std::uint32_t packed = cnt | ((cnt > 0u ? 1u : 0u) << 20);
                std::uint32_t total_packed = 0u;
                const std::uint32_t prefix = block_exclusive_scan_e<E>(packed, s_warp, total_packed);

                if (tid < E) {
                    const std::int32_t off = static_cast<std::int32_t>(prefix & 0xfffffu);
                    const std::int32_t act_pos = static_cast<std::int32_t>(prefix >> 20);
                    s_off[tid] = off;
                    expert_count[tid] = static_cast<std::int32_t>(cnt);
                    expert_offset[tid] = off;
                    if (cnt > 0u) {
                        active_experts[act_pos] = tid;
                    }
                    if (tid == 0) {
                        expert_offset[E] = static_cast<std::int32_t>(total_packed & 0xfffffu);
                        num_active[0] = static_cast<std::int32_t>(total_packed >> 20);
                    }
                }
                __syncthreads();

                if (tid < total_slots) {
                    const std::int32_t eid = s_idx[tid];
                    if (eid >= 0 && eid < E) {
                        const int row = tid / K;
                        const int rank = __popc(s_bitmap[eid] & ((1u << row) - 1u));
                        sorted_slot[s_off[eid] + rank] = tid;
                    }
                }
            } else {
                const int nwords = (T + 31) >> 5;
                for (int s = tid; s < total_slots; s += kThreads) {
                    const std::int32_t eid = s_idx[s];
                    if (eid >= 0 && eid < E) {
                        const int row = s / K;
                        atomicOr(&s_bitmap[eid * nwords + (row >> 5)], 1u << (row & 31));
                    }
                }
                __syncthreads();

                std::uint32_t cnt = 0u;
                if (tid < E) {
                    const std::uint32_t* bm = &s_bitmap[tid * nwords];
                    for (int w = 0; w < nwords; ++w) {
                        cnt += static_cast<std::uint32_t>(__popc(bm[w]));
                    }
                }
                const std::uint32_t packed = cnt | ((cnt > 0u ? 1u : 0u) << 20);
                std::uint32_t total_packed = 0u;
                const std::uint32_t prefix = block_exclusive_scan_e<E>(packed, s_warp, total_packed);

                if (tid < E) {
                    const std::int32_t off = static_cast<std::int32_t>(prefix & 0xfffffu);
                    const std::int32_t act_pos = static_cast<std::int32_t>(prefix >> 20);
                    s_off[tid] = off;
                    expert_count[tid] = static_cast<std::int32_t>(cnt);
                    expert_offset[tid] = off;
                    if (cnt > 0u) {
                        active_experts[act_pos] = tid;
                    }
                    if (tid == 0) {
                        expert_offset[E] = static_cast<std::int32_t>(total_packed & 0xfffffu);
                        num_active[0] = static_cast<std::int32_t>(total_packed >> 20);
                    }
                }
                __syncthreads();

                for (int s = tid; s < total_slots; s += kThreads) {
                    const std::int32_t eid = s_idx[s];
                    if (eid >= 0 && eid < E) {
                        const int row = s / K;
                        const int word = row >> 5;
                        const std::uint32_t* bm = &s_bitmap[eid * nwords];
                        int rank = __popc(bm[word] & ((1u << (row & 31)) - 1u));
                        for (int w = 0; w < word; ++w) {
                            rank += __popc(bm[w]);
                        }
                        sorted_slot[s_off[eid] + rank] = s;
                    }
                }
            }
        }
    }
}

// Single-kernel 128-CTA (+ up to 4 quant CTAs when FusedPrep=true -> <= 132 CTAs = 1 SM wave!)
// fused multi-row (MT in {1, 5, 8}) dot-product + last-CTA parallel warp_topk_tree (+ in-SMEM prep).
template <int E, int K, int EPerCta, int KW, int MT, ScoringFunc Func, bool FusedPrep = false>
__global__ void __launch_bounds__(EPerCta * KW * 32) router_smallt_128cta_fused_h5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_weight,
    const float* __restrict__ bias,
    float* __restrict__ scores,
    unsigned* __restrict__ counter,
    float* __restrict__ topk_weights,
    std::int32_t* __restrict__ topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    std::uint8_t* __restrict__ x_fp8 = nullptr,
    std::uint8_t* __restrict__ x_scale = nullptr,
    std::int32_t* __restrict__ expert_count = nullptr,
    std::int32_t* __restrict__ expert_offset = nullptr,
    std::int32_t* __restrict__ sorted_slot = nullptr,
    std::int32_t* __restrict__ active_experts = nullptr,
    std::int32_t* __restrict__ num_active = nullptr) {
    constexpr int kHidden = 5120;
    constexpr int kTotalChunks = kHidden / 256;  // 20
    constexpr int kWarpChunks = kTotalChunks / KW;
    constexpr int kBlocks = E / EPerCta;
    constexpr int kWarps = EPerCta * KW;
    constexpr int kThreads = kWarps * 32;
    static_assert(E % EPerCta == 0 && kTotalChunks % KW == 0);
    static_assert(MT >= 1 && MT <= kWarps && MT <= 8);
    static_assert(!FusedPrep || (kThreads >= 320 && kThreads >= E));

    const int bid = static_cast<int>(blockIdx.x);
    if constexpr (FusedPrep) {
        if (bid >= kBlocks) {
            pdl_wait();
            const int q_ctas = static_cast<int>(gridDim.x) - kBlocks;
            for (int row = bid - kBlocks; row < T; row += q_ctas) {
                quantize_row_bf16_to_mxfp8_320(x, x_fp8, x_scale, static_cast<std::size_t>(row));
            }
            return;
        }
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e_local = warp_id / KW;
    const int kw = warp_id % KW;
    const int expert_id = bid * EPerCta + e_local;

    uint4 w_bf16[kWarpChunks];
    const __nv_bfloat16* w_row = gate_weight + static_cast<std::size_t>(expert_id) * kHidden;
#pragma unroll
    for (int c = 0; c < kWarpChunks; ++c) {
        const int k_off = (kw * kWarpChunks + c) * 256 + lane * 8;
        w_bf16[c] = load_global_v4_prewait_cs(w_row + k_off);
    }

    pdl_wait();

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    if constexpr (MT == 1) {
        uint4 xv[kWarpChunks];
#pragma unroll
        for (int c = 0; c < kWarpChunks; ++c) {
            const int k_off = (kw * kWarpChunks + c) * 256 + lane * 8;
            xv[c] = load_global_v4_nc(x + k_off);
        }
#pragma unroll
        for (int c = 0; c < kWarpChunks; ++c) {
            acc[0] = dot8_bf16(w_bf16[c], xv[c], acc[0]);
        }
    } else {
        const __nv_bfloat16* x_rows[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int r = (m < T) ? m : (T - 1);
            x_rows[m] = x + static_cast<std::size_t>(r) * kHidden;
        }
#pragma unroll
        for (int c = 0; c < kWarpChunks; ++c) {
            const int k_off = (kw * kWarpChunks + c) * 256 + lane * 8;
            uint4 xv[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                xv[m] = load_global_v4_nc(x_rows[m] + k_off);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = dot8_bf16(w_bf16[c], xv[m], acc[m]);
            }
        }
    }

    constexpr std::size_t kPartFloats = static_cast<std::size_t>(EPerCta) * KW * MT;
    constexpr std::size_t kPrepFloats = FusedPrep ? (static_cast<std::size_t>(2 * E) + 16) : 0;
    constexpr std::size_t kWorkFloats = (kPartFloats > kPrepFloats) ? kPartFloats : kPrepFloats;
    __shared__ __align__(16) float work_smem[kWorkFloats];

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < T) {
            float v = acc[m];
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                v += __shfl_xor_sync(kFullMask, v, mask);
            }
            if (lane == 0) {
                work_smem[(e_local * KW + kw) * MT + m] = v;
            }
        }
    }
    __syncthreads();

    const int total_out = T * EPerCta;
    for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kThreads) {
        const int m = idx / EPerCta;
        const int el = idx % EPerCta;
        float sum = work_smem[(el * KW + 0) * MT + m];
#pragma unroll
        for (int q = 1; q < KW; ++q) sum += work_smem[(el * KW + q) * MT + m];
        scores[static_cast<std::size_t>(m) * E + bid * EPerCta + el] = apply_elementwise_score<Func>(sum);
    }

    __shared__ unsigned is_last;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned old;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(counter) : "memory");
        if (old == static_cast<unsigned>(kBlocks - 1)) {
            is_last = 1u;
            atomicExch(counter, 0u);
        } else {
            is_last = 0u;
        }
    }
    __syncthreads();
    if (!is_last) return;

    pdl_trigger();

    // Pre-zero s_bitmap in work_smem before/during warp_topk_tree (which no longer uses work_smem!)
    if constexpr (FusedPrep && MT > 1) {
        auto* s_bitmap = reinterpret_cast<std::uint32_t*>(work_smem);
        const int tid = static_cast<int>(threadIdx.x);
        if (tid < E) {
            s_bitmap[tid] = 0u;
        }
    }

    __shared__ std::int32_t s_ids[FusedPrep ? (MT * K) : 1];
    __shared__ std::int32_t s_t1_slot[FusedPrep && MT == 1 ? K : 1];
    if (warp_id < T) {
        constexpr int J = E / 32;
        const float* row_in = scores + static_cast<std::size_t>(warp_id) * E;
        float s[J];
        float b[J];
#pragma unroll
        for (int q = 0; q < J / 4; ++q) {
            const float4 v = __ldcg(reinterpret_cast<const float4*>(row_in + lane * J) + q);
            s[4 * q + 0] = v.x;
            s[4 * q + 1] = v.y;
            s[4 * q + 2] = v.z;
            s[4 * q + 3] = v.w;
            if (bias != nullptr) {
                const float4 bv = reinterpret_cast<const float4*>(bias + lane * J)[q];
                b[4 * q + 0] = bv.x;
                b[4 * q + 1] = bv.y;
                b[4 * q + 2] = bv.z;
                b[4 * q + 3] = bv.w;
            } else {
                b[4 * q + 0] = 0.0f;
                b[4 * q + 1] = 0.0f;
                b[4 * q + 2] = 0.0f;
                b[4 * q + 3] = 0.0f;
            }
        }
        int out_idx;
        float out_weight;
        warp_topk_tree<E, K, Func>(
            s, b, nullptr, lane, renormalize, routed_scaling_factor, out_idx, out_weight);
        if (lane < K) {
            const int slot = warp_id * K + lane;
            topk_ids[slot] = out_idx;
            topk_weights[slot] = out_weight;
            if constexpr (FusedPrep && MT > 1) {
                s_ids[slot] = out_idx;
            }
        }
        if constexpr (FusedPrep && MT == 1) {
            int ke[K];
            int ks_arr[K];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                ke[k] = __shfl_sync(kFullMask, out_idx, k);
                ks_arr[k] = k;
            }
            if (lane == 0) {
#pragma unroll
                for (int pass = 0; pass < K; ++pass) {
#pragma unroll
                    for (int i = pass & 1; i + 1 < K; i += 2) {
                        if (ke[i] > ke[i + 1]) {
                            const int te = ke[i];
                            ke[i] = ke[i + 1];
                            ke[i + 1] = te;
                            const int ts = ks_arr[i];
                            ks_arr[i] = ks_arr[i + 1];
                            ks_arr[i + 1] = ts;
                        }
                    }
                }
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    s_ids[k] = ke[k];
                    s_t1_slot[k] = ks_arr[k];
                }
            }
        }
    }

    if constexpr (FusedPrep) {
        __syncthreads();
        const int tid = static_cast<int>(threadIdx.x);
        if constexpr (MT == 1) {
            if (tid < E) {
                int cnt = 0;
                int off = 0;
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    const int ek = s_ids[k];
                    cnt += (ek == tid) ? 1 : 0;
                    off += (ek < tid) ? 1 : 0;
                }
                expert_count[tid] = cnt;
                expert_offset[tid] = off;
                if (tid < K) {
                    active_experts[tid] = s_ids[tid];
                    sorted_slot[tid] = s_t1_slot[tid];
                }
                if (tid == 0) {
                    expert_offset[E] = K;
                    num_active[0] = K;
                }
            }
            return;
        }
        // Reuse work_smem for 1-word (T <= 8 <= 32) bitmap-popc deterministic counting sort.
        // s_bitmap was already zeroed before the __syncthreads() above!
        auto* s_bitmap = reinterpret_cast<std::uint32_t*>(work_smem);
        auto* s_off = reinterpret_cast<std::int32_t*>(s_bitmap + E);
        auto* s_warp = reinterpret_cast<std::uint32_t*>(s_off + E);
        const int total_slots = T * K;

        if (tid < total_slots) {
            const std::int32_t eid = s_ids[tid];
            if (eid >= 0 && eid < E) {
                const int row = tid / K;
                atomicOr(&s_bitmap[eid], 1u << row);
            }
        }
        __syncthreads();

        const std::uint32_t bm = (tid < E) ? s_bitmap[tid] : 0u;
        const std::uint32_t cnt = static_cast<std::uint32_t>(__popc(bm));
        const std::uint32_t packed = cnt | ((cnt > 0u ? 1u : 0u) << 20);
        std::uint32_t total_packed = 0u;
        const std::uint32_t prefix = block_exclusive_scan_e<E>(packed, s_warp, total_packed);

        if (tid < E) {
            const std::int32_t off = static_cast<std::int32_t>(prefix & 0xfffffu);
            const std::int32_t act_pos = static_cast<std::int32_t>(prefix >> 20);
            s_off[tid] = off;
            expert_count[tid] = static_cast<std::int32_t>(cnt);
            expert_offset[tid] = off;
            if (cnt > 0u) {
                active_experts[act_pos] = tid;
            }
            if (tid == 0) {
                expert_offset[E] = static_cast<std::int32_t>(total_packed & 0xfffffu);
                num_active[0] = static_cast<std::int32_t>(total_packed >> 20);
            }
        }
        __syncthreads();

        if (tid < total_slots) {
            const std::int32_t eid = s_ids[tid];
            if (eid >= 0 && eid < E) {
                const int row = tid / K;
                const int rank = __popc(s_bitmap[eid] & ((1u << row) - 1u));
                sorted_slot[s_off[eid] + rank] = tid;
            }
        }
    }
}

// ============================================================================
// Regime 1A-SplitK: Cluster-Free Split-K MMA Router (64 CTAs Draft)
// ============================================================================
// Splits K=5120 across KS CTAs (no cluster sync!). Each CTA writes raw partial logits
// [T, 8] to L2 scratch `scores[(ks * T + r) * E + e]`. The last-arriving CTA sums
// the KS partials in deterministic order, applies scoring_func, runs register-only
// warp_topk_tree, and (when FusedPrep=true) runs bitmap-popc counting sort in SMEM.
template <int E, int K, int KW, int KS, int NT, ScoringFunc Func, bool FusedPrep = false>
__global__ void __launch_bounds__(KW * 32) router_splitk_mma_h5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_weight,
    const float* __restrict__ bias,
    float* __restrict__ scores,
    unsigned* __restrict__ counter,
    float* __restrict__ topk_weights,
    std::int32_t* __restrict__ topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    std::uint8_t* __restrict__ x_fp8 = nullptr,
    std::uint8_t* __restrict__ x_scale = nullptr,
    std::int32_t* __restrict__ expert_count = nullptr,
    std::int32_t* __restrict__ expert_offset = nullptr,
    std::int32_t* __restrict__ sorted_slot = nullptr,
    std::int32_t* __restrict__ active_experts = nullptr,
    std::int32_t* __restrict__ num_active = nullptr) {
    constexpr int kHidden = 5120;
    constexpr int kEB = 8;
    constexpr int kEBlocks = E / kEB;
    constexpr int kBlocks = kEBlocks * KS;
    constexpr int kThreads = KW * 32;
    constexpr int kTotalChunks = kHidden / 32;  // 160
    constexpr int CH = kTotalChunks / (KW * KS);
    constexpr int kMTiles = (NT + 15) / 16;
    static_assert(E % kEB == 0 && kTotalChunks % (KW * KS) == 0 && KS >= 2);
    static_assert(!FusedPrep || (kThreads >= E && kThreads >= 160 && NT <= 64));

    const int bid = static_cast<int>(blockIdx.x);
    if constexpr (FusedPrep) {
        if (bid >= kBlocks) {
            pdl_wait();
            const int q_ctas = static_cast<int>(gridDim.x) - kBlocks;
            for (int row = bid - kBlocks; row < T; row += q_ctas) {
                if constexpr (kThreads >= 640) {
                    quantize_row_bf16_to_mxfp8_640(x, x_fp8, x_scale, static_cast<std::size_t>(row));
                } else if constexpr (kThreads >= 320) {
                    quantize_row_bf16_to_mxfp8_320(x, x_fp8, x_scale, static_cast<std::size_t>(row));
                } else {
                    quantize_row_bf16_to_mxfp8_160(x, x_fp8, x_scale, static_cast<std::size_t>(row));
                }
            }
            return;
        }
    }

    constexpr int kMaxWords = (NT + 31) >> 5;
    constexpr int kPartStride = NT * kEB + 4;  // padded to eliminate 4-way SMEM bank conflicts
    constexpr std::size_t kPartFloats = static_cast<std::size_t>(KW) * kPartStride;
    constexpr std::size_t kPrepFloats = FusedPrep ? (static_cast<std::size_t>(E * (kMaxWords + 1)) + 16) : 0;
    constexpr std::size_t kWorkFloats = (kPartFloats > kPrepFloats) ? kPartFloats : kPrepFloats;

    __shared__ __align__(16) float work_smem[kWorkFloats];
    __shared__ std::int32_t s_idx[FusedPrep ? (NT * K) : 1];

    const int eb = bid / KS;
    const int ks = bid % KS;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3
    const int slice = ks * KW + warp;
    const int k_warp_base = slice * CH * 32 + 8 * t;

    uint4 wv[CH];
    const __nv_bfloat16* w_row =
        gate_weight + static_cast<std::size_t>(eb * kEB + g) * kHidden + k_warp_base;
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        wv[c] = load_global_v4_prewait_cs(w_row + c * 32);
    }

    pdl_wait();

    float* my_part = work_smem + static_cast<std::size_t>(warp) * kPartStride;
    const __nv_bfloat16* x_base = x + k_warp_base;

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int r0 = mt * 16 + g;
        const bool v0 = (r0 < T);
        const __nv_bfloat16* x_r0 = x_base + static_cast<std::size_t>(v0 ? r0 : 0) * kHidden;

        if constexpr (NT <= 8) {
            uint4 xa[CH];
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                xa[c] = v0 ? load_global_v4_nc(x_r0 + c * 32) : make_uint4(0u, 0u, 0u, 0u);
            }
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                mma_m16n8k16_bf16(acc0, xa[c].x, 0u, xa[c].y, 0u, wv[c].x, wv[c].y);
                mma_m16n8k16_bf16(acc1, xa[c].z, 0u, xa[c].w, 0u, wv[c].z, wv[c].w);
            }
            if (r0 < NT) {
                my_part[r0 * kEB + 2 * t] = acc0[0] + acc1[0];
                my_part[r0 * kEB + 2 * t + 1] = acc0[1] + acc1[1];
            }
        } else {
            const int r1 = r0 + 8;
            const bool v1 = (r1 < T);
            const __nv_bfloat16* x_r1 = x_base + static_cast<std::size_t>(v1 ? r1 : 0) * kHidden;
            uint4 xa[CH];
            uint4 xb[CH];
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                xa[c] = v0 ? load_global_v4_nc(x_r0 + c * 32) : make_uint4(0u, 0u, 0u, 0u);
                xb[c] = v1 ? load_global_v4_nc(x_r1 + c * 32) : make_uint4(0u, 0u, 0u, 0u);
            }
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                mma_m16n8k16_bf16(acc0, xa[c].x, xb[c].x, xa[c].y, xb[c].y, wv[c].x, wv[c].y);
                mma_m16n8k16_bf16(acc1, xa[c].z, xb[c].z, xa[c].w, xb[c].w, wv[c].z, wv[c].w);
            }
            if (r0 < NT) {
                my_part[r0 * kEB + 2 * t] = acc0[0] + acc1[0];
                my_part[r0 * kEB + 2 * t + 1] = acc0[1] + acc1[1];
            }
            if (r1 < NT) {
                my_part[r1 * kEB + 2 * t] = acc0[2] + acc1[2];
                my_part[r1 * kEB + 2 * t + 1] = acc0[3] + acc1[3];
            }
        }
    }

    __syncthreads();

    const int n_elems = T * kEB;
    const std::size_t ks_stride = static_cast<std::size_t>(T) * E;
    float* ks_out = scores + static_cast<std::size_t>(ks) * ks_stride;
    for (int i = static_cast<int>(threadIdx.x); i < n_elems; i += kThreads) {
        float v = work_smem[i];
#pragma unroll
        for (int q = 1; q < KW; ++q) {
            v += work_smem[static_cast<std::size_t>(q) * kPartStride + i];
        }
        const int r = i >> 3;
        const int e = eb * kEB + (i & 7);
        ks_out[static_cast<std::size_t>(r) * E + e] = v;
    }

    __shared__ unsigned is_last;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned old;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(counter) : "memory");
        if (old == static_cast<unsigned>(kBlocks - 1)) {
            is_last = 1u;
            atomicExch(counter, 0u);
        } else {
            is_last = 0u;
        }
    }
    __syncthreads();
    if (!is_last) return;

    pdl_trigger();

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (FusedPrep) {
        auto* s_bitmap = reinterpret_cast<std::uint32_t*>(work_smem);
        const int nwords = (kMaxWords == 1) ? 1 : ((T + 31) >> 5);
        for (int i = tid; i < E * nwords; i += kThreads) {
            s_bitmap[i] = 0u;
        }
    }

    constexpr int J = E / 32;
    float b[J];
#pragma unroll
    for (int q = 0; q < J / 4; ++q) {
        if (bias != nullptr) {
            const float4 bv = reinterpret_cast<const float4*>(bias + lane * J)[q];
            b[4 * q + 0] = bv.x;
            b[4 * q + 1] = bv.y;
            b[4 * q + 2] = bv.z;
            b[4 * q + 3] = bv.w;
        } else {
            b[4 * q + 0] = 0.0f;
            b[4 * q + 1] = 0.0f;
            b[4 * q + 2] = 0.0f;
            b[4 * q + 3] = 0.0f;
        }
    }

    for (int row = warp; row < T; row += KW) {
        float s[J];
#pragma unroll
        for (int q = 0; q < J / 4; ++q) {
            const float4 v0 = __ldcg(reinterpret_cast<const float4*>(scores + static_cast<std::size_t>(row) * E + lane * J) + q);
            float x0 = v0.x, x1 = v0.y, x2 = v0.z, x3 = v0.w;
#pragma unroll
            for (int kk = 1; kk < KS; ++kk) {
                const float4 vk = __ldcg(
                    reinterpret_cast<const float4*>(scores + (static_cast<std::size_t>(kk) * ks_stride + static_cast<std::size_t>(row) * E) + lane * J) + q);
                x0 += vk.x;
                x1 += vk.y;
                x2 += vk.z;
                x3 += vk.w;
            }
            s[4 * q + 0] = apply_elementwise_score<Func>(x0);
            s[4 * q + 1] = apply_elementwise_score<Func>(x1);
            s[4 * q + 2] = apply_elementwise_score<Func>(x2);
            s[4 * q + 3] = apply_elementwise_score<Func>(x3);
        }
        int out_idx;
        float out_weight;
        warp_topk_tree<E, K, Func>(
            s, b, nullptr, lane, renormalize, routed_scaling_factor, out_idx, out_weight);
        if (lane < K) {
            const int slot = row * K + lane;
            topk_ids[slot] = out_idx;
            topk_weights[slot] = out_weight;
            if constexpr (FusedPrep) {
                s_idx[slot] = out_idx;
            }
        }
    }

    if constexpr (FusedPrep) {
        __syncthreads();
        auto* s_bitmap = reinterpret_cast<std::uint32_t*>(work_smem);
        auto* s_off = reinterpret_cast<std::int32_t*>(s_bitmap + E * kMaxWords);
        auto* s_warp = reinterpret_cast<std::uint32_t*>(s_off + E);
        const int total_slots = T * K;

        if constexpr (kMaxWords == 1) {
            if (tid < total_slots) {
                const std::int32_t eid = s_idx[tid];
                if (eid >= 0 && eid < E) {
                    const int row = tid / K;
                    atomicOr(&s_bitmap[eid], 1u << row);
                }
            }
            __syncthreads();

            const std::uint32_t bm = (tid < E) ? s_bitmap[tid] : 0u;
            const std::uint32_t cnt = static_cast<std::uint32_t>(__popc(bm));
            const std::uint32_t packed = cnt | ((cnt > 0u ? 1u : 0u) << 20);
            std::uint32_t total_packed = 0u;
            const std::uint32_t prefix = block_exclusive_scan_e<E>(packed, s_warp, total_packed);

            if (tid < E) {
                const std::int32_t off = static_cast<std::int32_t>(prefix & 0xfffffu);
                const std::int32_t act_pos = static_cast<std::int32_t>(prefix >> 20);
                s_off[tid] = off;
                expert_count[tid] = static_cast<std::int32_t>(cnt);
                expert_offset[tid] = off;
                if (cnt > 0u) {
                    active_experts[act_pos] = tid;
                }
                if (tid == 0) {
                    expert_offset[E] = static_cast<std::int32_t>(total_packed & 0xfffffu);
                    num_active[0] = static_cast<std::int32_t>(total_packed >> 20);
                }
            }
            __syncthreads();

            if (tid < total_slots) {
                const std::int32_t eid = s_idx[tid];
                if (eid >= 0 && eid < E) {
                    const int row = tid / K;
                    const int rank = __popc(s_bitmap[eid] & ((1u << row) - 1u));
                    sorted_slot[s_off[eid] + rank] = tid;
                }
            }
        } else {
            const int nwords = (T + 31) >> 5;
            for (int s = tid; s < total_slots; s += kThreads) {
                const std::int32_t eid = s_idx[s];
                if (eid >= 0 && eid < E) {
                    const int row = s / K;
                    atomicOr(&s_bitmap[eid * nwords + (row >> 5)], 1u << (row & 31));
                }
            }
            __syncthreads();

            std::uint32_t cnt = 0u;
            if (tid < E) {
                const std::uint32_t* bm = &s_bitmap[tid * nwords];
                for (int w = 0; w < nwords; ++w) {
                    cnt += static_cast<std::uint32_t>(__popc(bm[w]));
                }
            }
            const std::uint32_t packed = cnt | ((cnt > 0u ? 1u : 0u) << 20);
            std::uint32_t total_packed = 0u;
            const std::uint32_t prefix = block_exclusive_scan_e<E>(packed, s_warp, total_packed);

            if (tid < E) {
                const std::int32_t off = static_cast<std::int32_t>(prefix & 0xfffffu);
                const std::int32_t act_pos = static_cast<std::int32_t>(prefix >> 20);
                s_off[tid] = off;
                expert_count[tid] = static_cast<std::int32_t>(cnt);
                expert_offset[tid] = off;
                if (cnt > 0u) {
                    active_experts[act_pos] = tid;
                }
                if (tid == 0) {
                    expert_offset[E] = static_cast<std::int32_t>(total_packed & 0xfffffu);
                    num_active[0] = static_cast<std::int32_t>(total_packed >> 20);
                }
            }
            __syncthreads();

            for (int s = tid; s < total_slots; s += kThreads) {
                const std::int32_t eid = s_idx[s];
                if (eid >= 0 && eid < E) {
                    const int row = s / K;
                    const int word = row >> 5;
                    const std::uint32_t* bm = &s_bitmap[eid * nwords];
                    int rank = __popc(bm[word] & ((1u << (row & 31)) - 1u));
                    for (int w = 0; w < word; ++w) {
                        rank += __popc(bm[w]);
                    }
                    sorted_slot[s_off[eid] + rank] = s;
                }
            }
        }
    }
}

template <int E, int K, int KW, int KS, int NT, ScoringFunc Func, bool FusedPrep = false>
void launch_splitk_mma_h5120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const float* bias,
    float* scores,
    unsigned* counter,
    float* topk_weights,
    std::int32_t* topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    cudaStream_t stream,
    std::uint8_t* x_fp8 = nullptr,
    std::uint8_t* x_scale = nullptr,
    std::int32_t* expert_count = nullptr,
    std::int32_t* expert_offset = nullptr,
    std::int32_t* sorted_slot = nullptr,
    std::int32_t* active_experts = nullptr,
    std::int32_t* num_active = nullptr) {
    constexpr int kBlocks = (E / 8) * KS;
    const int max_q = (132 > kBlocks) ? (132 - kBlocks) : 4;
    const int q_ctas = FusedPrep ? ((T < max_q) ? T : max_q) : 0;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kBlocks + q_ctas);
    config.blockDim = dim3(KW * 32);
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(
        &config,
        router_splitk_mma_h5120_kernel<E, K, KW, KS, NT, Func, FusedPrep>,
        x, w, bias, scores, counter, topk_weights, topk_ids, T, renormalize, routed_scaling_factor,
        x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
    TORCH_CHECK(err == cudaSuccess, "router_splitk_mma_h5120 launch failed: ", cudaGetErrorString(err));
}

template <int E, int K, int kEB, int KW, int NT, ScoringFunc Func, bool FusedTail, bool FusedPrep = false>
void launch_fullk_mma_h5120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const float* bias,
    float* scores,
    unsigned* counter,
    float* topk_weights,
    std::int32_t* topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    cudaStream_t stream,
    std::uint8_t* x_fp8 = nullptr,
    std::uint8_t* x_scale = nullptr,
    std::int32_t* expert_count = nullptr,
    std::int32_t* expert_offset = nullptr,
    std::int32_t* sorted_slot = nullptr,
    std::int32_t* active_experts = nullptr,
    std::int32_t* num_active = nullptr) {
    constexpr int kBlocks = E / kEB;
    const int max_q = (132 > kBlocks) ? (132 - kBlocks) : 4;
    const int q_ctas = FusedPrep ? ((T < max_q) ? T : max_q) : 0;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kBlocks + q_ctas);
    config.blockDim = dim3(KW * 32);
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(
        &config,
        router_fullk_mma_h5120_kernel<E, K, kEB, KW, NT, Func, FusedTail, FusedPrep>,
        x, w, bias, scores, counter, topk_weights, topk_ids, T, renormalize, routed_scaling_factor,
        x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
    TORCH_CHECK(err == cudaSuccess, "router_fullk_mma_h5120 launch failed: ", cudaGetErrorString(err));
}

template <int E, int K, int EPerCta, int KW, int MT, ScoringFunc Func, bool FusedPrep = false>
void launch_smallt_128cta_fused_h5120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const float* bias,
    float* scores,
    unsigned* counter,
    float* topk_weights,
    std::int32_t* topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    cudaStream_t stream,
    std::uint8_t* x_fp8 = nullptr,
    std::uint8_t* x_scale = nullptr,
    std::int32_t* expert_count = nullptr,
    std::int32_t* expert_offset = nullptr,
    std::int32_t* sorted_slot = nullptr,
    std::int32_t* active_experts = nullptr,
    std::int32_t* num_active = nullptr) {
    const int q_ctas = FusedPrep ? ((T < 4) ? T : 4) : 0;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(E / EPerCta + q_ctas);
    config.blockDim = dim3(EPerCta * KW * 32);
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(
        &config,
        router_smallt_128cta_fused_h5120_kernel<E, K, EPerCta, KW, MT, Func, FusedPrep>,
        x, w, bias, scores, counter, topk_weights, topk_ids, T, renormalize, routed_scaling_factor,
        x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
    TORCH_CHECK(err == cudaSuccess, "router_smallt_128cta_fused_h5120 launch failed: ", cudaGetErrorString(err));
}

// ============================================================================
// Regime 1B: FP32-Weight Small-T (T <= 16) Split-E Full-K GEMM + Score Kernel
// ============================================================================
// Directly reads standard row-major gate_weight [E, 5120] (BF16 or FP32).
// Preloads this warp's K-slice of weights into registers ahead of pdl_wait,
// issues all MT L2 activation loads back-to-back per chunk before FMA to avoid
// serialized L2 stalls, and reduces across KW warps in deterministic order.

template <typename WeightT, int EPerCta, int KW, int MT, ScoringFunc Func>
__global__ void __launch_bounds__(EPerCta * KW * 32) router_small_t_gemm_h5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const WeightT* __restrict__ gate_weight,
    float* __restrict__ scores,
    int T,
    int E) {
    constexpr int kHidden = 5120;
    constexpr int kTotalChunks = kHidden / 256;  // 20 warp-wide 16B loads per row
    constexpr int kWarpChunks = kTotalChunks / KW;
    static_assert(kTotalChunks % KW == 0);

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int e_local = warp_id / KW;
    const int kw = warp_id % KW;
    const int expert_id = static_cast<int>(blockIdx.x) * EPerCta + e_local;
    const bool valid_e = (expert_id < E);

    uint4 w_bf16[std::is_same_v<WeightT, __nv_bfloat16> ? kWarpChunks : 1];
    float4 w_f32_lo[std::is_same_v<WeightT, float> ? kWarpChunks : 1];
    float4 w_f32_hi[std::is_same_v<WeightT, float> ? kWarpChunks : 1];

    if (valid_e) {
        const WeightT* w_row = gate_weight + static_cast<std::size_t>(expert_id) * kHidden;
#pragma unroll
        for (int c = 0; c < kWarpChunks; ++c) {
            const int k_off = (kw * kWarpChunks + c) * 256 + lane * 8;
            if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
                w_bf16[c] = load_global_v4_prewait_cs(w_row + k_off);
            } else {
                const uint4 r0 = load_global_v4_prewait_cs(w_row + k_off);
                const uint4 r1 = load_global_v4_prewait_cs(w_row + k_off + 4);
                w_f32_lo[c] = make_float4(
                    __uint_as_float(r0.x), __uint_as_float(r0.y),
                    __uint_as_float(r0.z), __uint_as_float(r0.w));
                w_f32_hi[c] = make_float4(
                    __uint_as_float(r1.x), __uint_as_float(r1.y),
                    __uint_as_float(r1.z), __uint_as_float(r1.w));
            }
        }
    }

    pdl_wait();
    pdl_trigger();

    __shared__ float smem_part[EPerCta][KW][MT];

    for (int t0 = 0; t0 < T; t0 += MT) {
        const int count = (T - t0 < MT) ? (T - t0) : MT;
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        if (valid_e) {
            // Clamp out-of-bounds row indices so all MT loads issue unconditionally
            // in parallel; extra slots are discarded on writeback.
            const __nv_bfloat16* x_rows[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int row = (t0 + m < T) ? (t0 + m) : (T - 1);
                x_rows[m] = x + static_cast<std::size_t>(row) * kHidden;
            }

            if constexpr (MT == 1) {
                // Batch all kWarpChunks loads for single-token decode before FMA.
                uint4 xv[kWarpChunks];
#pragma unroll
                for (int c = 0; c < kWarpChunks; ++c) {
                    const int k_off = (kw * kWarpChunks + c) * 256 + lane * 8;
                    xv[c] = load_global_v4_nc(x_rows[0] + k_off);
                }
#pragma unroll
                for (int c = 0; c < kWarpChunks; ++c) {
                    if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
                        acc[0] = dot8_bf16(w_bf16[c], xv[c], acc[0]);
                    } else {
                        acc[0] = dot8_fp32w_bf16x(w_f32_lo[c], w_f32_hi[c], xv[c], acc[0]);
                    }
                }
            } else {
#pragma unroll
                for (int c = 0; c < kWarpChunks; ++c) {
                    const int k_off = (kw * kWarpChunks + c) * 256 + lane * 8;
                    uint4 xv[MT];
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        xv[m] = load_global_v4_nc(x_rows[m] + k_off);
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
                            acc[m] = dot8_bf16(w_bf16[c], xv[m], acc[m]);
                        } else {
                            acc[m] = dot8_fp32w_bf16x(w_f32_lo[c], w_f32_hi[c], xv[m], acc[m]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < count) {
                float v = acc[m];
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    v += __shfl_xor_sync(kFullMask, v, mask);
                }
                if (lane == 0) {
                    smem_part[e_local][kw][m] = v;
                }
            }
        }

        __syncthreads();

        const int total_out = count * EPerCta;
        for (int idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
            const int m = idx / EPerCta;
            const int el = idx % EPerCta;
            const int eid = static_cast<int>(blockIdx.x) * EPerCta + el;
            if (eid < E) {
                float sum = smem_part[el][0][m];
#pragma unroll
                for (int q = 1; q < KW; ++q) {
                    sum += smem_part[el][q][m];
                }
                scores[static_cast<std::size_t>(t0 + m) * E + eid] =
                    apply_elementwise_score<Func>(sum);
            }
        }

        if (t0 + MT < T) {
            __syncthreads();
        }
    }
}

// ============================================================================
// PDL-chained Top-K Tail Kernels (Specialized E=384/K=6, E=128/K=3 & Generic)
// ============================================================================

template <int E, int K, ScoringFunc Func, bool ScoresAlreadyApplied, bool HasVlBias = false>
__global__ void __launch_bounds__(256) router_topk_tail_specialized_kernel(
    const float* __restrict__ scores_or_logits,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const bool* __restrict__ image_mask,
    float* __restrict__ topk_weights,
    std::int32_t* __restrict__ topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor) {
    constexpr int kWarps = 8;
    constexpr int J = E / 32;
    static_assert(E % 32 == 0);

    __shared__ float bias_smem[E];
    __shared__ float bias_vl_smem[HasVlBias ? E : 1];

    if (bias != nullptr) {
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            bias_smem[e] = bias[e];
        }
    } else {
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            bias_smem[e] = 0.0f;
        }
    }
    if constexpr (HasVlBias) {
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            bias_vl_smem[e] = bias_vl[e];
        }
    }
    __syncthreads();

    pdl_wait();
    pdl_trigger();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = static_cast<int>(gridDim.x) * kWarps;

    float b_txt[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        b_txt[j] = bias_smem[j * 32 + lane];
    }

    for (int row = static_cast<int>(blockIdx.x) * kWarps + warp; row < T; row += stride) {
        const float* row_in = scores_or_logits + static_cast<std::size_t>(row) * E;
        float s[J];
#pragma unroll
        for (int j = 0; j < J; ++j) {
            float v;
            asm volatile("ld.global.L1::no_allocate.f32 %0, [%1];"
                         : "=f"(v) : "l"(row_in + j * 32 + lane) : "memory");
            if constexpr (ScoresAlreadyApplied || Func == ScoringFunc::kSoftmax) {
                s[j] = v;
            } else {
                s[j] = apply_elementwise_score<Func>(v);
            }
        }

        int out_idx;
        float out_weight;
        if constexpr (HasVlBias) {
            const bool is_img = image_mask[row];
            float b_row[J];
            if (is_img) {
#pragma unroll
                for (int j = 0; j < J; ++j) {
                    b_row[j] = bias_vl_smem[j * 32 + lane];
                }
            } else {
#pragma unroll
                for (int j = 0; j < J; ++j) {
                    b_row[j] = b_txt[j];
                }
            }
            warp_topk_tree_coalesced<E, K, Func>(
                s, b_row, lane, renormalize, routed_scaling_factor, out_idx, out_weight);
        } else {
            warp_topk_tree_coalesced<E, K, Func>(
                s, b_txt, lane, renormalize, routed_scaling_factor, out_idx, out_weight);
        }

        if (lane < K) {
            topk_ids[static_cast<std::size_t>(row) * K + lane] = out_idx;
            topk_weights[static_cast<std::size_t>(row) * K + lane] = out_weight;
        }
    }
}

template <ScoringFunc Func, bool ScoresAlreadyApplied>
__global__ void __launch_bounds__(128) router_topk_tail_generic_kernel(
    const float* __restrict__ scores_or_logits,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const bool* __restrict__ image_mask,
    float* __restrict__ topk_weights,
    std::int32_t* __restrict__ topk_ids,
    int T,
    int E,
    int K,
    bool renormalize,
    float routed_scaling_factor) {
    extern __shared__ float smem[];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;

    pdl_wait();
    pdl_trigger();
    if (row >= T) return;

    float* s_buf = smem + static_cast<std::size_t>(warp) * E;
    std::uint32_t* key_buf = reinterpret_cast<std::uint32_t*>(smem + static_cast<std::size_t>(4) * E) +
                             static_cast<std::size_t>(warp) * E;

    const float* row_in = scores_or_logits + static_cast<std::size_t>(row) * E;
    const float* row_bias = (bias_vl != nullptr && image_mask != nullptr && image_mask[row]) ? bias_vl : bias;

    if constexpr (Func == ScoringFunc::kSoftmax) {
        float local_max = -INFINITY;
        for (int e = lane; e < E; e += 32) {
            local_max = fmaxf(local_max, row_in[e]);
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(kFullMask, local_max, mask));
        }
        float local_sum = 0.0f;
        for (int e = lane; e < E; e += 32) {
            const float v = expf(row_in[e] - local_max);
            s_buf[e] = v;
            local_sum += v;
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            local_sum += __shfl_xor_sync(kFullMask, local_sum, mask);
        }
        const float inv_sum = local_sum > 0.0f ? (1.0f / local_sum) : 0.0f;
        for (int e = lane; e < E; e += 32) {
            const float sv = s_buf[e] * inv_sum;
            s_buf[e] = sv;
            const float bv = row_bias != nullptr ? row_bias[e] : 0.0f;
            key_buf[e] = order_key(sv + bv);
        }
    } else {
        for (int e = lane; e < E; e += 32) {
            const float raw = row_in[e];
            const float sv = ScoresAlreadyApplied ? raw : apply_elementwise_score<Func>(raw);
            s_buf[e] = sv;
            const float bv = row_bias != nullptr ? row_bias[e] : 0.0f;
            key_buf[e] = order_key(sv + bv);
        }
    }
    __syncwarp();

    float sum = 0.0f;
    for (int r = 0; r < K; ++r) {
        std::uint32_t best_k = 0u;
        int best_e = E;
        for (int e = lane; e < E; e += 32) {
            const std::uint32_t k = key_buf[e];
            if (k > best_k || (k == best_k && k != 0u && e < best_e)) {
                best_k = k;
                best_e = e;
            }
        }
        const std::uint32_t mk = __reduce_max_sync(kFullMask, best_k);
        const std::uint32_t cand = (best_k == mk) ? static_cast<std::uint32_t>(best_e) : 0xffffffffu;
        const int win_e = static_cast<int>(__reduce_min_sync(kFullMask, cand));
        const float win_s = s_buf[win_e];
        sum += win_s;
        if (lane == 0) {
            key_buf[win_e] = 0u;
            topk_ids[static_cast<std::size_t>(row) * K + r] = win_e;
            topk_weights[static_cast<std::size_t>(row) * K + r] = win_s;
        }
        __syncwarp();
    }

    const float scale = renormalize
                            ? (routed_scaling_factor / (sum > 0.0f ? sum : 1.0f))
                            : routed_scaling_factor;
    for (int r = lane; r < K; r += 32) {
        topk_weights[static_cast<std::size_t>(row) * K + r] *= scale;
    }
}

// ============================================================================
// Regime 2: SM90a 2D TMA + WGMMA Fused Tile Kernel (T > 16, BF16 gate_weight)
// ============================================================================
// Supports CW = 1 (BM = 64, 256 threads) for medium T and CW = 2 (BM = 128,
// 384 threads, two consumer warpgroups sharing gate weight tiles) for large T.

template <int E_, int K_, int CW_, int BN_, int Stages_, int KS_>
struct WgmmaTileConfig {
    static constexpr int E = E_;
    static constexpr int K = K_;
    static constexpr int kBM = 64 * CW_;
    static constexpr int kBN = BN_;
    static constexpr int kStages = Stages_;
    static constexpr int kKS = KS_;
    static constexpr int kCN = E / kBN;  // 2 for E=384, 1 for E=128
    static constexpr int kClusterSize = kCN * kKS;
    static constexpr int kThreads = 128 * (CW_ + 1);
    static constexpr int kWarps = 4 * (CW_ + 1);
    static constexpr int kEmptyArrivals = 4 * CW_;
    static constexpr int kKStep = 64;
    static constexpr int kKSteps = 5120 / kKStep / kKS;
    static constexpr int kABytes = kBM * kKStep * 2;
    static constexpr int kBBytes = kBN * kKStep * 2;
    static constexpr int kStageBytes = kABytes + kBBytes;
    static constexpr std::size_t kPipeBytes = static_cast<std::size_t>(kStages) * kStageBytes;
    static constexpr int kScoreStride = kBN + 8;
    static constexpr std::size_t kScoreBytes = static_cast<std::size_t>(kBM) * kScoreStride * 4;
    static constexpr std::size_t kRowBufBytes = static_cast<std::size_t>(kWarps) * E * 4;
    static constexpr std::size_t kEpilogueBytes = kScoreBytes + kRowBufBytes;
    static constexpr std::size_t kMainBytes = kPipeBytes > kEpilogueBytes ? kPipeBytes : kEpilogueBytes;
    static constexpr int kSliceRows = kBM / kKS;
    static constexpr int kMyRows = kBM / (kCN * kKS);
    static constexpr std::size_t kSharedBytes =
        1024 + kMainBytes + static_cast<std::size_t>(E) * 4 + 2 * kStages * 8 + 64;

    static_assert(E % kBN == 0 && (kCN == 1 || kCN == 2));
    static_assert(5120 % (kKStep * kKS) == 0);
    static_assert(kBM % (kCN * kKS) == 0);
    static_assert(kClusterSize <= 8);
    static_assert(kSharedBytes <= 227 * 1024);
};

struct WgmmaTileParams {
    CUtensorMap x_map;
    CUtensorMap w_map;
    const float* bias;
    float* topk_weights;
    std::int32_t* topk_ids;
    int T;
    bool renormalize;
    float routed_scaling_factor;
};

__device__ __forceinline__ void mbar_arrive_cta(std::uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "r"(sm90::shared_address(bar)) : "memory");
}

template <class Cfg, ScoringFunc Func>
__global__ void __launch_bounds__(Cfg::kThreads, 1) router_tile_wgmma_kernel(
    const __grid_constant__ WgmmaTileParams p) {
    constexpr int E = Cfg::E;
    constexpr int K = Cfg::K;
    constexpr int BM = Cfg::kBM;
    constexpr int BN = Cfg::kBN;
    constexpr int S = Cfg::kStages;
    constexpr int KS = Cfg::kKS;
    constexpr int CN = Cfg::kCN;
    constexpr int N0 = BN > 128 ? 128 : BN;
    constexpr int N1 = BN - N0;

    extern __shared__ std::uint8_t raw[];
    std::uint8_t* base = reinterpret_cast<std::uint8_t*>(
        (reinterpret_cast<std::uintptr_t>(raw) + 1023u) & ~std::uintptr_t{1023u});
    std::uint8_t* pipe = base;
    float* scores = reinterpret_cast<float*>(base);
    float* row_buffers = scores + BM * Cfg::kScoreStride;
    float* bias_shared = reinterpret_cast<float*>(base + Cfg::kMainBytes);
    auto* full = reinterpret_cast<std::uint64_t*>(
        (reinterpret_cast<std::uintptr_t>(bias_shared + E) + 7u) & ~std::uintptr_t{7u});
    std::uint64_t* empty = full + S;

    const int wg = threadIdx.x / 128;
    const int tid = threadIdx.x % 128;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    const int n_rank = (CN == 2) ? static_cast<int>(blockIdx.x) : 0;
    const int row_tile = static_cast<int>(blockIdx.y);
    const int kz = (KS > 1) ? static_cast<int>(blockIdx.z) : 0;
    const int first_row = row_tile * BM;
    const int first_expert = n_rank * BN;

    if (threadIdx.x == 0) {
        sm90::prefetch_tensor_map(&p.x_map);
        sm90::prefetch_tensor_map(&p.w_map);
        for (int s = 0; s < S; ++s) {
            sm90::mbarrier_init(&full[s], 1);
            sm90::mbarrier_init(&empty[s], Cfg::kEmptyArrivals);
        }
        sm90::fence_barrier_init();
    }

    if (p.bias != nullptr) {
        for (int e = threadIdx.x; e < E; e += Cfg::kThreads) {
            bias_shared[e] = p.bias[e];
        }
    } else {
        for (int e = threadIdx.x; e < E; e += Cfg::kThreads) {
            bias_shared[e] = 0.0f;
        }
    }
    __syncthreads();

    pdl_wait();
    if (wg == 0) pdl_trigger();

    wgmma::Accumulator<N0> acc0;
    wgmma::Accumulator<N1 == 0 ? 8 : N1> acc1;
#pragma unroll
    for (int i = 0; i < N0 / 2; ++i) acc0.values[i] = 0.0f;
#pragma unroll
    for (int i = 0; i < (N1 == 0 ? 4 : N1 / 2); ++i) acc1.values[i] = 0.0f;

    if (wg == 0) {
        if (tid == 0) {
            for (int ks = 0; ks < Cfg::kKSteps; ++ks) {
                const int s = ks % S;
                if (ks >= S) {
                    sm90::mbarrier_wait(&empty[s], ((ks / S) - 1) & 1);
                }
                std::uint8_t* a = pipe + s * Cfg::kStageBytes;
                std::uint8_t* b = a + Cfg::kABytes;
                sm90::mbarrier_arrive_expect_tx(&full[s], Cfg::kStageBytes);
                const int k0 = (kz * Cfg::kKSteps + ks) * Cfg::kKStep;
                sm90::tma_load_2d(a, &p.x_map, &full[s], k0, first_row);
                sm90::tma_load_2d(b, &p.w_map, &full[s], k0, first_expert);
            }
        }
    } else {
        const int c_wg = wg - 1;
        for (int ks = 0; ks < Cfg::kKSteps; ++ks) {
            const int s = ks % S;
            sm90::mbarrier_wait(&full[s], (ks / S) & 1);
            const std::uint8_t* a = pipe + s * Cfg::kStageBytes + c_wg * 64 * 128;
            const std::uint8_t* b = pipe + s * Cfg::kStageBytes + Cfg::kABytes;
            wgmma::fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const auto da = wgmma::make_shared_descriptor(
                    a + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128);
                const auto db0 = wgmma::make_shared_descriptor(
                    b + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128);
                wgmma::Mma<N0>::template bf16<wgmma::Accumulate::add>(da, db0, acc0);
                if constexpr (N1 > 0) {
                    const auto db1 = wgmma::make_shared_descriptor(
                        b + N0 * 128 + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128);
                    wgmma::Mma<N1>::template bf16<wgmma::Accumulate::add>(da, db1, acc1);
                }
            }
            wgmma::commit_group();
            wgmma::wait_group<1>();
            if (ks > 0 && lane == 0) {
                mbar_arrive_cta(&empty[(ks - 1) % S]);
            }
        }
        wgmma::wait_group<0>();
    }

    __syncthreads();

    if (wg >= 1) {
        const int c_wg = wg - 1;
#pragma unroll
        for (int e = 0; e < N0 / 2; ++e) {
            const int r = c_wg * 64 + wgmma::accumulator_row(tid, e % 4);
            const int c = 8 * (e / 4) + wgmma::accumulator_col(tid, e % 4);
            const float val = acc0.values[e];
            scores[r * Cfg::kScoreStride + c] =
                (KS == 1) ? apply_elementwise_score<Func>(val) : val;
        }
        if constexpr (N1 > 0) {
#pragma unroll
            for (int e = 0; e < N1 / 2; ++e) {
                const int r = c_wg * 64 + wgmma::accumulator_row(tid, e % 4);
                const int c = N0 + 8 * (e / 4) + wgmma::accumulator_col(tid, e % 4);
                const float val = acc1.values[e];
                scores[r * Cfg::kScoreStride + c] =
                    (KS == 1) ? apply_elementwise_score<Func>(val) : val;
            }
        }
    }

    namespace cg = cooperative_groups;
    if constexpr (Cfg::kClusterSize > 1) {
        cg::this_cluster().sync();
    } else {
        __syncthreads();
    }

    if constexpr (KS > 1) {
        const float* peer[KS];
#pragma unroll
        for (int q = 0; q < KS; ++q) {
            peer[q] = cg::this_cluster().map_shared_rank(scores, n_rank + q * CN);
        }
        for (int i = threadIdx.x; i < Cfg::kSliceRows * BN; i += Cfg::kThreads) {
            const int r = kz * Cfg::kSliceRows + i / BN;
            const int c = i % BN;
            float v = peer[0][r * Cfg::kScoreStride + c];
#pragma unroll
            for (int q = 1; q < KS; ++q) {
                v += peer[q][r * Cfg::kScoreStride + c];
            }
            scores[r * Cfg::kScoreStride + c] = apply_elementwise_score<Func>(v);
        }
        cg::this_cluster().sync();
    }

    constexpr int J = E / 32;
    const float* half[2] = {scores, scores};
    if constexpr (CN == 2) {
        half[0] = cg::this_cluster().map_shared_rank(scores, kz * 2 + 0);
        half[1] = cg::this_cluster().map_shared_rank(scores, kz * 2 + 1);
    }

    const int e0 = lane * J;
    const float* src_tile = half[e0 / BN];
    const int col0 = e0 % BN;
    const int local_r_base = kz * Cfg::kSliceRows + n_rank * Cfg::kMyRows;
    float* my_row_buf = row_buffers + warp * E;

    for (int r_idx = warp; r_idx < Cfg::kMyRows; r_idx += Cfg::kWarps) {
        const int local_r = local_r_base + r_idx;
        const int global_r = first_row + local_r;
        if (global_r >= p.T) continue;

        float s[J];
        float b[J];
        const float* row_src = src_tile + local_r * Cfg::kScoreStride + col0;
#pragma unroll
        for (int j = 0; j < J; ++j) {
            s[j] = row_src[j];
            b[j] = bias_shared[e0 + j];
        }

        int out_idx;
        float out_weight;
        warp_topk_tree<E, K, Func>(
            s, b, my_row_buf, lane, p.renormalize, p.routed_scaling_factor, out_idx, out_weight);

        if (lane < K) {
            p.topk_ids[static_cast<std::size_t>(global_r) * K + lane] = out_idx;
            p.topk_weights[static_cast<std::size_t>(global_r) * K + lane] = out_weight;
        }
    }

    if constexpr (Cfg::kClusterSize > 1) {
        cg::this_cluster().sync();
    }
}

void make_bf16_tma_map(CUtensorMap* map, const void* ptr, int rows, int cols, int box_rows, int box_cols) {
    const cuuint64_t global_dim[2] = {
        static_cast<cuuint64_t>(cols),
        static_cast<cuuint64_t>(rows),
    };
    const cuuint64_t global_strides[1] = {
        static_cast<cuuint64_t>(cols) * sizeof(__nv_bfloat16),
    };
    const cuuint32_t box_dim[2] = {
        static_cast<cuuint32_t>(box_cols),
        static_cast<cuuint32_t>(box_rows),
    };
    const cuuint32_t elem_strides[2] = {1, 1};
    const CUresult res = cuTensorMapEncodeTiled(
        map,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        const_cast<void*>(ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed with code ", static_cast<int>(res));
}

template <class Cfg, ScoringFunc Func>
void launch_wgmma_tile(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const float* bias,
    float* topk_weights,
    std::int32_t* topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    int device,
    cudaStream_t stream) {
    ensure_max_dynamic_smem<router_tile_wgmma_kernel<Cfg, Func>, static_cast<int>(Cfg::kSharedBytes)>(device);

    WgmmaTileParams params{};
    make_bf16_tma_map(&params.x_map, x, T, 5120, Cfg::kBM, Cfg::kKStep);
    make_bf16_tma_map(&params.w_map, w, Cfg::E, 5120, Cfg::kBN, Cfg::kKStep);
    params.bias = bias;
    params.topk_weights = topk_weights;
    params.topk_ids = topk_ids;
    params.T = T;
    params.renormalize = renormalize;
    params.routed_scaling_factor = routed_scaling_factor;

    const int row_tiles = (T + Cfg::kBM - 1) / Cfg::kBM;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(Cfg::kCN, row_tiles, Cfg::kKS);
    config.blockDim = dim3(Cfg::kThreads);
    config.dynamicSmemBytes = Cfg::kSharedBytes;
    config.stream = stream;

    cudaLaunchAttribute attrs[2];
    int num_attrs = 0;
    attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
    ++num_attrs;
    if constexpr (Cfg::kClusterSize > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim.x = Cfg::kCN;
        attrs[num_attrs].val.clusterDim.y = 1;
        attrs[num_attrs].val.clusterDim.z = Cfg::kKS;
        ++num_attrs;
    }
    config.attrs = attrs;
    config.numAttrs = num_attrs;

    cudaError_t err = cudaLaunchKernelEx(&config, router_tile_wgmma_kernel<Cfg, Func>, params);
    TORCH_CHECK(err == cudaSuccess, "router_tile_wgmma_kernel launch failed: ", cudaGetErrorString(err));
}

struct WgmmaTileFp8Params {
    CUtensorMap w_map;
    const std::uint8_t* x_fp8;
    const float* x_scale;
    const float* bias;
    float* topk_weights;
    std::int32_t* topk_ids;
    int T;
    bool renormalize;
    float routed_scaling_factor;
};

__device__ __forceinline__ std::uint32_t e4m3x2_to_bf16x2(std::uint16_t pair) {
    std::uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    const float2 f2 = __half22float2(h2);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const std::uint32_t*>(&b2);
}

__device__ __forceinline__ uint4 e4m3x8_to_bf16x8(std::uint32_t lo, std::uint32_t hi) {
    return make_uint4(
        e4m3x2_to_bf16x2(static_cast<std::uint16_t>(lo & 0xffffu)),
        e4m3x2_to_bf16x2(static_cast<std::uint16_t>(lo >> 16)),
        e4m3x2_to_bf16x2(static_cast<std::uint16_t>(hi & 0xffffu)),
        e4m3x2_to_bf16x2(static_cast<std::uint16_t>(hi >> 16)));
}

// SM90a Fused FP8-Input Router Tile Kernel (CW=1, BM=64, H=5120, BF16 gate_weight):
// Reads prequantized per-token FP8 E4M3 activations (2x less HBM read, eliminates BF16
// ffn_in write from mhc.ffn_entry), unpacks bit-exact E4M3->BF16 into 128B-swizzled SMEM
// across all 128 producer threads while TMA loads exact BF16 gate_weight, runs BF16 WGMMA,
// and rescales reduced logits by x_scale[row] before scoring and warp-tree top-k.
template <class Cfg, ScoringFunc Func>
__global__ void __launch_bounds__(Cfg::kThreads, 1) router_tile_wgmma_fp8_kernel(
    const __grid_constant__ WgmmaTileFp8Params p) {
    static_assert(Cfg::kBM == 64 && Cfg::kKStep == 64 && Cfg::kThreads == 256);
    constexpr int E = Cfg::E;
    constexpr int K = Cfg::K;
    constexpr int BM = Cfg::kBM;
    constexpr int BN = Cfg::kBN;
    constexpr int S = Cfg::kStages;
    constexpr int KS = Cfg::kKS;
    constexpr int CN = Cfg::kCN;
    constexpr int N0 = BN > 128 ? 128 : BN;
    constexpr int N1 = BN - N0;

    extern __shared__ std::uint8_t raw[];
    std::uint8_t* base = reinterpret_cast<std::uint8_t*>(
        (reinterpret_cast<std::uintptr_t>(raw) + 1023u) & ~std::uintptr_t{1023u});
    std::uint8_t* pipe = base;
    float* scores = reinterpret_cast<float*>(base);
    float* row_buffers = scores + BM * Cfg::kScoreStride;
    float* bias_shared = reinterpret_cast<float*>(base + Cfg::kMainBytes);
    auto* full = reinterpret_cast<std::uint64_t*>(
        (reinterpret_cast<std::uintptr_t>(bias_shared + E) + 7u) & ~std::uintptr_t{7u});
    std::uint64_t* empty = full + S;

    const int wg = threadIdx.x / 128;
    const int tid = threadIdx.x % 128;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    const int n_rank = (CN == 2) ? static_cast<int>(blockIdx.x) : 0;
    const int row_tile = static_cast<int>(blockIdx.y);
    const int kz = (KS > 1) ? static_cast<int>(blockIdx.z) : 0;
    const int first_row = row_tile * BM;
    const int first_expert = n_rank * BN;

    if (threadIdx.x == 0) {
        sm90::prefetch_tensor_map(&p.w_map);
        for (int s = 0; s < S; ++s) {
            sm90::mbarrier_init(&full[s], 128);
            sm90::mbarrier_init(&empty[s], Cfg::kEmptyArrivals);
        }
        sm90::fence_barrier_init();
    }

    if (p.bias != nullptr) {
        for (int e = threadIdx.x; e < E; e += Cfg::kThreads) {
            bias_shared[e] = p.bias[e];
        }
    } else {
        for (int e = threadIdx.x; e < E; e += Cfg::kThreads) {
            bias_shared[e] = 0.0f;
        }
    }
    __syncthreads();

    pdl_wait();
    if (wg == 0) pdl_trigger();

    wgmma::Accumulator<N0> acc0;
    wgmma::Accumulator<N1 == 0 ? 8 : N1> acc1;
#pragma unroll
    for (int i = 0; i < N0 / 2; ++i) acc0.values[i] = 0.0f;
#pragma unroll
    for (int i = 0; i < (N1 == 0 ? 4 : N1 / 2); ++i) acc1.values[i] = 0.0f;

    if (wg == 0) {
        const int r = tid >> 1;          // 0..63
        const int c_half = tid & 1;      // 0 -> cols 0..31, 1 -> cols 32..63
        const int g_row = first_row + r;
        const bool valid_row = (g_row < p.T);
        const std::uint8_t* x_row = p.x_fp8 + static_cast<std::size_t>(valid_row ? g_row : 0) * 5120 + c_half * 32;
        const int c_base = c_half * 4;   // 16B chunk index in 0..7
        const int swz0 = (c_base + 0) ^ (r & 7);
        const int swz1 = (c_base + 1) ^ (r & 7);
        const int swz2 = (c_base + 2) ^ (r & 7);
        const int swz3 = (c_base + 3) ^ (r & 7);

        for (int ks = 0; ks < Cfg::kKSteps; ++ks) {
            const int s = ks % S;
            if (ks >= S) {
                sm90::mbarrier_wait(&empty[s], ((ks / S) - 1) & 1);
            }
            std::uint8_t* a = pipe + s * Cfg::kStageBytes;
            std::uint8_t* b = a + Cfg::kABytes;
            const int k0 = (kz * Cfg::kKSteps + ks) * Cfg::kKStep;

            uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_row) {
                v0 = load_global_v4_nc(x_row + k0);
                v1 = load_global_v4_nc(x_row + k0 + 16);
            }
            std::uint8_t* a_row = a + r * 128;
            *reinterpret_cast<uint4*>(a_row + swz0 * 16) = e4m3x8_to_bf16x8(v0.x, v0.y);
            *reinterpret_cast<uint4*>(a_row + swz1 * 16) = e4m3x8_to_bf16x8(v0.z, v0.w);
            *reinterpret_cast<uint4*>(a_row + swz2 * 16) = e4m3x8_to_bf16x8(v1.x, v1.y);
            *reinterpret_cast<uint4*>(a_row + swz3 * 16) = e4m3x8_to_bf16x8(v1.z, v1.w);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

            if (tid == 0) {
                sm90::mbarrier_arrive_expect_tx(&full[s], Cfg::kBBytes);
                sm90::tma_load_2d(b, &p.w_map, &full[s], k0, first_expert);
            } else {
                mbar_arrive_cta(&full[s]);
            }
        }
    } else {
        for (int ks = 0; ks < Cfg::kKSteps; ++ks) {
            const int s = ks % S;
            sm90::mbarrier_wait(&full[s], (ks / S) & 1);
            const std::uint8_t* a = pipe + s * Cfg::kStageBytes;
            const std::uint8_t* b = a + Cfg::kABytes;
            wgmma::fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const auto da = wgmma::make_shared_descriptor(
                    a + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128);
                const auto db0 = wgmma::make_shared_descriptor(
                    b + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128);
                wgmma::Mma<N0>::template bf16<wgmma::Accumulate::add>(da, db0, acc0);
                if constexpr (N1 > 0) {
                    const auto db1 = wgmma::make_shared_descriptor(
                        b + N0 * 128 + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128);
                    wgmma::Mma<N1>::template bf16<wgmma::Accumulate::add>(da, db1, acc1);
                }
            }
            wgmma::commit_group();
            wgmma::wait_group<1>();
            if (ks > 0 && lane == 0) {
                mbar_arrive_cta(&empty[(ks - 1) % S]);
            }
        }
        wgmma::wait_group<0>();
    }

    __syncthreads();

    if (wg >= 1) {
#pragma unroll
        for (int e = 0; e < N0 / 2; ++e) {
            const int r = wgmma::accumulator_row(tid, e % 4);
            const int c = 8 * (e / 4) + wgmma::accumulator_col(tid, e % 4);
            const float val = acc0.values[e];
            if constexpr (KS == 1) {
                const float sc = (first_row + r < p.T) ? p.x_scale[first_row + r] : 0.0f;
                scores[r * Cfg::kScoreStride + c] = apply_elementwise_score<Func>(val * sc);
            } else {
                scores[r * Cfg::kScoreStride + c] = val;
            }
        }
        if constexpr (N1 > 0) {
#pragma unroll
            for (int e = 0; e < N1 / 2; ++e) {
                const int r = wgmma::accumulator_row(tid, e % 4);
                const int c = N0 + 8 * (e / 4) + wgmma::accumulator_col(tid, e % 4);
                const float val = acc1.values[e];
                if constexpr (KS == 1) {
                    const float sc = (first_row + r < p.T) ? p.x_scale[first_row + r] : 0.0f;
                    scores[r * Cfg::kScoreStride + c] = apply_elementwise_score<Func>(val * sc);
                } else {
                    scores[r * Cfg::kScoreStride + c] = val;
                }
            }
        }
    }

    namespace cg = cooperative_groups;
    if constexpr (Cfg::kClusterSize > 1) {
        cg::this_cluster().sync();
    } else {
        __syncthreads();
    }

    if constexpr (KS > 1) {
        const float* peer[KS];
#pragma unroll
        for (int q = 0; q < KS; ++q) {
            peer[q] = cg::this_cluster().map_shared_rank(scores, n_rank + q * CN);
        }
        for (int i = threadIdx.x; i < Cfg::kSliceRows * BN; i += Cfg::kThreads) {
            const int r = kz * Cfg::kSliceRows + i / BN;
            const int c = i % BN;
            float v = peer[0][r * Cfg::kScoreStride + c];
#pragma unroll
            for (int q = 1; q < KS; ++q) {
                v += peer[q][r * Cfg::kScoreStride + c];
            }
            const float sc = (first_row + r < p.T) ? p.x_scale[first_row + r] : 0.0f;
            scores[r * Cfg::kScoreStride + c] = apply_elementwise_score<Func>(v * sc);
        }
        cg::this_cluster().sync();
    }

    constexpr int J = E / 32;
    const float* half[2] = {scores, scores};
    if constexpr (CN == 2) {
        half[0] = cg::this_cluster().map_shared_rank(scores, kz * 2 + 0);
        half[1] = cg::this_cluster().map_shared_rank(scores, kz * 2 + 1);
    }

    const int e0 = lane * J;
    const float* src_tile = half[e0 / BN];
    const int col0 = e0 % BN;
    const int local_r_base = kz * Cfg::kSliceRows + n_rank * Cfg::kMyRows;
    float* my_row_buf = row_buffers + warp * E;

    for (int r_idx = warp; r_idx < Cfg::kMyRows; r_idx += Cfg::kWarps) {
        const int local_r = local_r_base + r_idx;
        const int global_r = first_row + local_r;
        if (global_r >= p.T) continue;

        float s[J];
        float b[J];
        const float* row_src = src_tile + local_r * Cfg::kScoreStride + col0;
#pragma unroll
        for (int j = 0; j < J; ++j) {
            s[j] = row_src[j];
            b[j] = bias_shared[e0 + j];
        }

        int out_idx;
        float out_weight;
        warp_topk_tree<E, K, Func>(
            s, b, my_row_buf, lane, p.renormalize, p.routed_scaling_factor, out_idx, out_weight);

        if (lane < K) {
            p.topk_ids[static_cast<std::size_t>(global_r) * K + lane] = out_idx;
            p.topk_weights[static_cast<std::size_t>(global_r) * K + lane] = out_weight;
        }
    }

    if constexpr (Cfg::kClusterSize > 1) {
        cg::this_cluster().sync();
    }
}

template <class Cfg, ScoringFunc Func>
void launch_wgmma_tile_fp8(
    const std::uint8_t* x_fp8,
    const float* x_scale,
    const __nv_bfloat16* w,
    const float* bias,
    float* topk_weights,
    std::int32_t* topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    int device,
    cudaStream_t stream) {
    ensure_max_dynamic_smem<router_tile_wgmma_fp8_kernel<Cfg, Func>, static_cast<int>(Cfg::kSharedBytes)>(device);

    WgmmaTileFp8Params params{};
    make_bf16_tma_map(&params.w_map, w, Cfg::E, 5120, Cfg::kBN, Cfg::kKStep);
    params.x_fp8 = x_fp8;
    params.x_scale = x_scale;
    params.bias = bias;
    params.topk_weights = topk_weights;
    params.topk_ids = topk_ids;
    params.T = T;
    params.renormalize = renormalize;
    params.routed_scaling_factor = routed_scaling_factor;

    const int row_tiles = (T + Cfg::kBM - 1) / Cfg::kBM;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(Cfg::kCN, row_tiles, Cfg::kKS);
    config.blockDim = dim3(Cfg::kThreads);
    config.dynamicSmemBytes = Cfg::kSharedBytes;
    config.stream = stream;

    cudaLaunchAttribute attrs[2];
    int num_attrs = 0;
    attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
    ++num_attrs;
    if constexpr (Cfg::kClusterSize > 1) {
        attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
        attrs[num_attrs].val.clusterDim.x = Cfg::kCN;
        attrs[num_attrs].val.clusterDim.y = 1;
        attrs[num_attrs].val.clusterDim.z = Cfg::kKS;
        ++num_attrs;
    }
    config.attrs = attrs;
    config.numAttrs = num_attrs;

    cudaError_t err = cudaLaunchKernelEx(&config, router_tile_wgmma_fp8_kernel<Cfg, Func>, params);
    TORCH_CHECK(err == cudaSuccess, "router_tile_wgmma_fp8_kernel launch failed: ", cudaGetErrorString(err));
}

// High-parallelism 48-CTA/tile (6 N-blocks x 8 K-splits) SM90a 2D TMA + WGMMA
// router for E=384, K=6 (T=33..256). Uses portable cluster=(1,1,8) for DSM K-reduction,
// writes scores to L2 scratch, optionally quantizes x -> (x_fp8, x_scale) in parallel
// across all 48 CTAs, and elects the last-arriving CTA per 64-row tile for coalesced
// warp_topk_tree + optional in-SMEM bitmap counting sort (single-kernel Router+Prep).
struct WgmmaBn64Params {
    CUtensorMap x_map;
    CUtensorMap w_map;
    const __nv_bfloat16* x_raw;
    const float* bias;
    float* scores;
    unsigned* counters;
    float* topk_weights;
    std::int32_t* topk_ids;
    std::uint8_t* x_fp8;
    std::uint8_t* x_scale;
    std::int32_t* expert_count;
    std::int32_t* expert_offset;
    std::int32_t* sorted_slot;
    std::int32_t* active_experts;
    std::int32_t* num_active;
    int T;
    bool renormalize;
    float routed_scaling_factor;
};

template <int E_, int K_, int BN_, int Stages_, int KS_>
struct WgmmaBn64Config {
    static constexpr int E = E_;
    static constexpr int K = K_;
    static constexpr int kBM = 64;
    static constexpr int kBN = BN_;
    static constexpr int kNBlocks = E / kBN;
    static constexpr int kStages = Stages_;
    static constexpr int kKS = KS_;
    static constexpr int kBlocksPerTile = kNBlocks * kKS;
    static constexpr int kThreads = 256;
    static constexpr int kWarps = 8;
    static constexpr int kKStep = 64;
    static constexpr int kKSteps = 5120 / kKStep / kKS;
    static constexpr int kABytes = kBM * kKStep * 2;
    static constexpr int kBBytes = kBN * kKStep * 2;
    static constexpr int kStageBytes = kABytes + kBBytes;
    static constexpr std::size_t kPipeBytes = static_cast<std::size_t>(kStages) * kStageBytes;
    static constexpr int kScoreStride = kBN + 8;
    static constexpr std::size_t kScoreBytes = static_cast<std::size_t>(kBM) * kScoreStride * 4;
    static constexpr std::size_t kMainBytes = kPipeBytes > kScoreBytes ? kPipeBytes : kScoreBytes;
    static constexpr int kSliceRows = kBM / kKS;
    static constexpr std::size_t kSharedBytes =
        1024 + kMainBytes + static_cast<std::size_t>(E) * 4 + 2 * kStages * 8 + 64;

    static_assert(E % kBN == 0 && kBN == 64);
    static_assert(5120 % (kKStep * kKS) == 0);
    static_assert(kBM % kKS == 0 && kKS <= 8);
    static_assert(kSharedBytes <= 112 * 1024);
};

template <class Cfg, ScoringFunc Func, bool FusedPrep>
__global__ void __launch_bounds__(Cfg::kThreads, 2) router_wgmma_bn64_kernel(
    const __grid_constant__ WgmmaBn64Params p) {
    constexpr int E = Cfg::E;
    constexpr int K = Cfg::K;
    constexpr int BM = Cfg::kBM;
    constexpr int BN = Cfg::kBN;
    constexpr int S = Cfg::kStages;
    constexpr int KS = Cfg::kKS;

    extern __shared__ std::uint8_t raw[];
    std::uint8_t* base = reinterpret_cast<std::uint8_t*>(
        (reinterpret_cast<std::uintptr_t>(raw) + 1023u) & ~std::uintptr_t{1023u});
    std::uint8_t* pipe = base;
    float* scores_smem = reinterpret_cast<float*>(base);
    float* bias_shared = reinterpret_cast<float*>(base + Cfg::kMainBytes);
    auto* full = reinterpret_cast<std::uint64_t*>(
        (reinterpret_cast<std::uintptr_t>(bias_shared + E) + 7u) & ~std::uintptr_t{7u});
    std::uint64_t* empty = full + S;

    const int wg = threadIdx.x >> 7;
    const int tid_wg = threadIdx.x & 127;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int n_block = static_cast<int>(blockIdx.x);
    const int row_tile = static_cast<int>(blockIdx.y);
    const int kz = static_cast<int>(blockIdx.z);
    const int first_row = row_tile * BM;
    const int first_expert = n_block * BN;

    if (threadIdx.x == 0) {
        sm90::prefetch_tensor_map(&p.x_map);
        sm90::prefetch_tensor_map(&p.w_map);
        for (int s = 0; s < S; ++s) {
            sm90::mbarrier_init(&full[s], 1);
            sm90::mbarrier_init(&empty[s], 4);
        }
        sm90::fence_barrier_init();
    }

    if (p.bias != nullptr) {
        for (int e = static_cast<int>(threadIdx.x); e < E; e += Cfg::kThreads) {
            bias_shared[e] = p.bias[e];
        }
    } else {
        for (int e = static_cast<int>(threadIdx.x); e < E; e += Cfg::kThreads) {
            bias_shared[e] = 0.0f;
        }
    }
    __syncthreads();

    pdl_wait();

    wgmma::Accumulator<BN> acc;
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) acc.values[i] = 0.0f;

    if (wg == 0) {
        if (tid_wg == 0) {
            for (int ks = 0; ks < Cfg::kKSteps; ++ks) {
                const int s = ks % S;
                if (ks >= S) {
                    sm90::mbarrier_wait(&empty[s], ((ks / S) - 1) & 1);
                }
                std::uint8_t* a = pipe + s * Cfg::kStageBytes;
                std::uint8_t* b = a + Cfg::kABytes;
                sm90::mbarrier_arrive_expect_tx(&full[s], Cfg::kStageBytes);
                const int k0 = (kz * Cfg::kKSteps + ks) * Cfg::kKStep;
                sm90::tma_load_2d(a, &p.x_map, &full[s], k0, first_row);
                sm90::tma_load_2d(b, &p.w_map, &full[s], k0, first_expert);
            }
        }
    } else {
        for (int ks = 0; ks < Cfg::kKSteps; ++ks) {
            const int s = ks % S;
            sm90::mbarrier_wait(&full[s], (ks / S) & 1);
            const std::uint8_t* a = pipe + s * Cfg::kStageBytes;
            const std::uint8_t* b = a + Cfg::kABytes;
            wgmma::fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const auto da = wgmma::make_shared_descriptor(
                    a + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128);
                const auto db = wgmma::make_shared_descriptor(
                    b + kk * 32, 16, 1024, wgmma::Swizzle::bytes_128);
                wgmma::Mma<BN>::template bf16<wgmma::Accumulate::add>(da, db, acc);
            }
            wgmma::commit_group();
            wgmma::wait_group<1>();
            if (ks > 0 && lane == 0) {
                mbar_arrive_cta(&empty[(ks - 1) % S]);
            }
        }
        wgmma::wait_group<0>();
    }

    __syncthreads();

    if (wg == 1) {
#pragma unroll
        for (int e = 0; e < BN / 2; ++e) {
            const int r = wgmma::accumulator_row(tid_wg, e % 4);
            const int c = 8 * (e / 4) + wgmma::accumulator_col(tid_wg, e % 4);
            scores_smem[r * Cfg::kScoreStride + c] = acc.values[e];
        }
    }

    namespace cg = cooperative_groups;
    cg::this_cluster().sync();

    const float* peer[KS];
#pragma unroll
    for (int q = 0; q < KS; ++q) {
        peer[q] = cg::this_cluster().map_shared_rank(scores_smem, q);
    }

    for (int i = static_cast<int>(threadIdx.x); i < Cfg::kSliceRows * BN; i += Cfg::kThreads) {
        const int r = kz * Cfg::kSliceRows + (i / BN);
        const int global_r = first_row + r;
        if (global_r < p.T) {
            const int c = i % BN;
            float v = peer[0][r * Cfg::kScoreStride + c];
#pragma unroll
            for (int q = 1; q < KS; ++q) {
                v += peer[q][r * Cfg::kScoreStride + c];
            }
            p.scores[static_cast<std::size_t>(global_r) * E + first_expert + c] =
                apply_elementwise_score<Func>(v);
        }
    }

    if constexpr (FusedPrep) {
        const int cta_in_tile = n_block * KS + kz;
        for (int row = first_row + cta_in_tile; row < p.T; row += Cfg::kBlocksPerTile) {
            quantize_row_bf16_to_mxfp8_160(p.x_raw, p.x_fp8, p.x_scale, static_cast<std::size_t>(row));
        }
    }

    // Complete all DSM reads in this cluster before any CTA exits or reuses SMEM.
    cg::this_cluster().sync();

    unsigned* cnt_ptr = p.counters + row_tile * 2;
    unsigned* gen_ptr = p.counters + row_tile * 2 + 1;
    if (threadIdx.x == 0) {
        unsigned my_gen = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(my_gen) : "l"(gen_ptr) : "memory");
        unsigned old = 0u;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(cnt_ptr) : "memory");
        if (old == static_cast<unsigned>(Cfg::kBlocksPerTile - 1)) {
            *cnt_ptr = 0u;
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(gen_ptr), "r"(my_gen + 1u) : "memory");
        } else if (n_block == 0) {
            unsigned cur = my_gen;
            while (cur == my_gen) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(gen_ptr) : "memory");
            }
        }
    }
    __syncthreads();
    if (n_block != 0) return;

    pdl_trigger();

    const int tid = static_cast<int>(threadIdx.x);
    auto* s_idx = reinterpret_cast<std::int32_t*>(base);
    auto* s_bitmap = reinterpret_cast<std::uint32_t*>(s_idx + BM * K);
    auto* s_off = reinterpret_cast<std::int32_t*>(s_bitmap + E * 2);
    auto* s_warp = reinterpret_cast<std::uint32_t*>(s_off + E);

    std::int32_t* s_idx_root = nullptr;
    if constexpr (FusedPrep) {
        s_idx_root = cg::this_cluster().map_shared_rank(s_idx, 0);
        if (kz == 0) {
            const int nwords = (p.T + 31) >> 5;
            for (int i = tid; i < E * nwords; i += Cfg::kThreads) {
                s_bitmap[i] = 0u;
            }
        }
    }

    // All 8 CTAs in cluster n_block == 0 (64 warps total) run 1 row per warp in parallel!
    const int local_r = kz * Cfg::kWarps + warp;
    const int global_r = first_row + local_r;
    if (global_r < p.T) {
        constexpr int J = E / 32;
        const float* row_in = p.scores + static_cast<std::size_t>(global_r) * E;
        float s_reg[J];
        float b_reg[J];
#pragma unroll
        for (int j = 0; j < J; ++j) {
            s_reg[j] = __ldcg(row_in + j * 32 + lane);
            b_reg[j] = bias_shared[j * 32 + lane];
        }
        int out_idx;
        float out_weight;
        warp_topk_tree_coalesced<E, K, Func>(
            s_reg, b_reg, lane, p.renormalize, p.routed_scaling_factor, out_idx, out_weight);
        if (lane < K) {
            const int slot = global_r * K + lane;
            p.topk_ids[slot] = out_idx;
            p.topk_weights[slot] = out_weight;
            if constexpr (FusedPrep) {
                s_idx_root[local_r * K + lane] = out_idx;
            }
        }
    }

    if constexpr (FusedPrep) {
        cg::this_cluster().sync();
        if (kz != 0) return;

        const int total_slots = p.T * K;
        const int nwords = (p.T + 31) >> 5;
        for (int s = tid; s < total_slots; s += Cfg::kThreads) {
            const std::int32_t eid = s_idx[s];
            if (eid >= 0 && eid < E) {
                const int row = s / K;
                atomicOr(&s_bitmap[eid * nwords + (row >> 5)], 1u << (row & 31));
            }
        }
        __syncthreads();

        // Exclusive scan across E = 384 (12 warps) using 256 threads (8 warps):
        // pass 0 handles experts [0, 256), pass 1 handles experts [256, 384).
        auto pack_expert = [&](int e) -> std::uint32_t {
            const std::uint32_t* bm = &s_bitmap[e * nwords];
            std::uint32_t c = 0u;
            for (int w = 0; w < nwords; ++w) c += static_cast<std::uint32_t>(__popc(bm[w]));
            return c | ((c > 0u ? 1u : 0u) << 20);
        };
        const std::uint32_t p0 = pack_expert(tid);
        std::uint32_t inc0 = p0;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const std::uint32_t up = __shfl_up_sync(kFullMask, inc0, off);
            if (lane >= off) inc0 += up;
        }
        if (lane == 31) s_warp[warp] = inc0;

        std::uint32_t p1 = 0u;
        std::uint32_t inc1 = 0u;
        if (tid + 256 < E) {
            p1 = pack_expert(tid + 256);
            inc1 = p1;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const std::uint32_t up = __shfl_up_sync(kFullMask, inc1, off);
                if (lane >= off) inc1 += up;
            }
            if (lane == 31) s_warp[8 + warp] = inc1;
        }
        __syncthreads();

        constexpr int kScanWarps = E / 32;  // 12
        if (warp == 0) {
            std::uint32_t wv = (lane < kScanWarps) ? s_warp[lane] : 0u;
#pragma unroll
            for (int off = 1; off < kScanWarps; off <<= 1) {
                const std::uint32_t up = __shfl_up_sync(kFullMask, wv, off);
                if (lane >= off) wv += up;
            }
            if (lane < kScanWarps) s_warp[lane] = wv;
        }
        __syncthreads();

        const std::uint32_t total_packed = s_warp[kScanWarps - 1];
        {
            const std::uint32_t wb = (warp > 0) ? s_warp[warp - 1] : 0u;
            const std::uint32_t pref = wb + inc0 - p0;
            const std::uint32_t cnt = p0 & 0xfffffu;
            const std::int32_t off = static_cast<std::int32_t>(pref & 0xfffffu);
            const std::int32_t act_pos = static_cast<std::int32_t>(pref >> 20);
            s_off[tid] = off;
            p.expert_count[tid] = static_cast<std::int32_t>(cnt);
            p.expert_offset[tid] = off;
            if (cnt > 0u) p.active_experts[act_pos] = tid;
            if (tid == 0) {
                p.expert_offset[E] = static_cast<std::int32_t>(total_packed & 0xfffffu);
                p.num_active[0] = static_cast<std::int32_t>(total_packed >> 20);
            }
        }
        if (tid + 256 < E) {
            const int e = tid + 256;
            const std::uint32_t wb = s_warp[7 + warp];
            const std::uint32_t pref = wb + inc1 - p1;
            const std::uint32_t cnt = p1 & 0xfffffu;
            const std::int32_t off = static_cast<std::int32_t>(pref & 0xfffffu);
            const std::int32_t act_pos = static_cast<std::int32_t>(pref >> 20);
            s_off[e] = off;
            p.expert_count[e] = static_cast<std::int32_t>(cnt);
            p.expert_offset[e] = off;
            if (cnt > 0u) p.active_experts[act_pos] = e;
        }
        __syncthreads();

        for (int s = tid; s < total_slots; s += Cfg::kThreads) {
            const std::int32_t eid = s_idx[s];
            if (eid >= 0 && eid < E) {
                const int row = s / K;
                const int word = row >> 5;
                const std::uint32_t* bm = &s_bitmap[eid * nwords];
                int rank = __popc(bm[word] & ((1u << (row & 31)) - 1u));
                for (int w = 0; w < word; ++w) {
                    rank += __popc(bm[w]);
                }
                p.sorted_slot[s_off[eid] + rank] = s;
            }
        }
    }
}

template <class Cfg, ScoringFunc Func, bool FusedPrep>
bool wgmma_bn64_fits_device(int device, int row_tiles) {
    static std::array<int, 64> cached{};
    if (device < 0 || device >= 64) return false;
    int cap = cached[device];
    if (cap == 0) {
        ensure_max_dynamic_smem<
            router_wgmma_bn64_kernel<Cfg, Func, FusedPrep>,
            static_cast<int>(Cfg::kSharedBytes)>(device);
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(Cfg::kNBlocks, 1, Cfg::kKS);
        config.blockDim = dim3(Cfg::kThreads);
        config.dynamicSmemBytes = Cfg::kSharedBytes;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim.x = 1;
        attr.val.clusterDim.y = 1;
        attr.val.clusterDim.z = Cfg::kKS;
        config.attrs = &attr;
        config.numAttrs = 1;
        int max_clusters = 0;
        if (cudaOccupancyMaxActiveClusters(
                &max_clusters, router_wgmma_bn64_kernel<Cfg, Func, FusedPrep>, &config) == cudaSuccess) {
            cap = max_clusters > 0 ? max_clusters : -1;
        } else {
            cap = -1;
        }
        cached[device] = cap;
    }
    return cap >= Cfg::kNBlocks * row_tiles;
}

template <class Cfg, ScoringFunc Func, bool FusedPrep>
void launch_wgmma_bn64(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const float* bias,
    float* scores,
    unsigned* counters,
    float* topk_weights,
    std::int32_t* topk_ids,
    int T,
    bool renormalize,
    float routed_scaling_factor,
    int device,
    cudaStream_t stream,
    std::uint8_t* x_fp8 = nullptr,
    std::uint8_t* x_scale = nullptr,
    std::int32_t* expert_count = nullptr,
    std::int32_t* expert_offset = nullptr,
    std::int32_t* sorted_slot = nullptr,
    std::int32_t* active_experts = nullptr,
    std::int32_t* num_active = nullptr) {
    ensure_max_dynamic_smem<
        router_wgmma_bn64_kernel<Cfg, Func, FusedPrep>,
        static_cast<int>(Cfg::kSharedBytes)>(device);

    WgmmaBn64Params params{};
    make_bf16_tma_map(&params.x_map, x, T, 5120, Cfg::kBM, Cfg::kKStep);
    make_bf16_tma_map(&params.w_map, w, Cfg::E, 5120, Cfg::kBN, Cfg::kKStep);
    params.x_raw = x;
    params.bias = bias;
    params.scores = scores;
    params.counters = counters;
    params.topk_weights = topk_weights;
    params.topk_ids = topk_ids;
    params.x_fp8 = x_fp8;
    params.x_scale = x_scale;
    params.expert_count = expert_count;
    params.expert_offset = expert_offset;
    params.sorted_slot = sorted_slot;
    params.active_experts = active_experts;
    params.num_active = num_active;
    params.T = T;
    params.renormalize = renormalize;
    params.routed_scaling_factor = routed_scaling_factor;

    const int row_tiles = (T + Cfg::kBM - 1) / Cfg::kBM;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(Cfg::kNBlocks, row_tiles, Cfg::kKS);
    config.blockDim = dim3(Cfg::kThreads);
    config.dynamicSmemBytes = Cfg::kSharedBytes;
    config.stream = stream;

    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    attrs[1].id = cudaLaunchAttributeClusterDimension;
    attrs[1].val.clusterDim.x = 1;
    attrs[1].val.clusterDim.y = 1;
    attrs[1].val.clusterDim.z = Cfg::kKS;
    config.attrs = attrs;
    config.numAttrs = 2;

    cudaError_t err = cudaLaunchKernelEx(&config, router_wgmma_bn64_kernel<Cfg, Func, FusedPrep>, params);
    TORCH_CHECK(err == cudaSuccess, "router_wgmma_bn64_kernel launch failed: ", cudaGetErrorString(err));
}

template <ScoringFunc Func, bool ScoresAlreadyApplied>
void launch_topk_tail(
    const float* scores_or_logits,
    const float* bias,
    float* topk_weights,
    std::int32_t* topk_ids,
    int T,
    int E,
    int K,
    bool renormalize,
    float routed_scaling_factor,
    cudaStream_t stream,
    const float* bias_vl = nullptr,
    const bool* image_mask = nullptr) {
    const int blocks = (T + 3) / 4;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(128);
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;

    const bool has_vl = (bias_vl != nullptr && image_mask != nullptr);
    cudaError_t err = cudaSuccess;
    if (E == 384 && K == 6) {
        config.gridDim = dim3(std::min((T + 7) / 8, 528));
        config.blockDim = dim3(256);
        if (has_vl) {
            err = cudaLaunchKernelEx(
                &config,
                router_topk_tail_specialized_kernel<384, 6, Func, ScoresAlreadyApplied, true>,
                scores_or_logits, bias, bias_vl, image_mask, topk_weights, topk_ids, T, renormalize, routed_scaling_factor);
        } else {
            err = cudaLaunchKernelEx(
                &config,
                router_topk_tail_specialized_kernel<384, 6, Func, ScoresAlreadyApplied, false>,
                scores_or_logits, bias, nullptr, nullptr, topk_weights, topk_ids, T, renormalize, routed_scaling_factor);
        }
    } else if (E == 128 && K == 3) {
        config.gridDim = dim3(std::min((T + 7) / 8, 528));
        config.blockDim = dim3(256);
        if (has_vl) {
            err = cudaLaunchKernelEx(
                &config,
                router_topk_tail_specialized_kernel<128, 3, Func, ScoresAlreadyApplied, true>,
                scores_or_logits, bias, bias_vl, image_mask, topk_weights, topk_ids, T, renormalize, routed_scaling_factor);
        } else {
            err = cudaLaunchKernelEx(
                &config,
                router_topk_tail_specialized_kernel<128, 3, Func, ScoresAlreadyApplied, false>,
                scores_or_logits, bias, nullptr, nullptr, topk_weights, topk_ids, T, renormalize, routed_scaling_factor);
        }
    } else {
        config.dynamicSmemBytes = static_cast<std::size_t>(4) * E * (sizeof(float) + sizeof(std::uint32_t));
        err = cudaLaunchKernelEx(
            &config,
            router_topk_tail_generic_kernel<Func, ScoresAlreadyApplied>,
            scores_or_logits, bias, has_vl ? bias_vl : nullptr, has_vl ? image_mask : nullptr,
            topk_weights, topk_ids, T, E, K, renormalize, routed_scaling_factor);
    }
    TORCH_CHECK(err == cudaSuccess, "router_topk_tail launch failed: ", cudaGetErrorString(err));
}

template <typename WeightT, int EPerCta, int KW, ScoringFunc Func>
void launch_small_t_gemm_h5120(
    const __nv_bfloat16* x,
    const WeightT* w,
    float* scores,
    int T,
    int E,
    cudaStream_t stream) {
    const int blocks = (E + EPerCta - 1) / EPerCta;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(EPerCta * KW * 32);
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;

    cudaError_t err = cudaSuccess;
    if (T == 1) {
        err = cudaLaunchKernelEx(
            &config,
            router_small_t_gemm_h5120_kernel<WeightT, EPerCta, KW, 1, Func>,
            x, w, scores, T, E);
    } else if (T <= 5) {
        err = cudaLaunchKernelEx(
            &config,
            router_small_t_gemm_h5120_kernel<WeightT, EPerCta, KW, 5, Func>,
            x, w, scores, T, E);
    } else {
        err = cudaLaunchKernelEx(
            &config,
            router_small_t_gemm_h5120_kernel<WeightT, EPerCta, KW, 8, Func>,
            x, w, scores, T, E);
    }
    TORCH_CHECK(err == cudaSuccess, "router_small_t_gemm launch failed: ", cudaGetErrorString(err));
}

template <ScoringFunc Func, bool FusedPrep>
static bool dispatch_router_small_bf16(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* w_ptr,
    const float* bias_ptr,
    float* tw_ptr,
    std::int32_t* ti_ptr,
    int T,
    int E,
    int K,
    bool renormalize,
    float routed_scaling_factor,
    int device,
    cudaStream_t stream,
    std::uint8_t* x_fp8 = nullptr,
    std::uint8_t* x_scale = nullptr,
    std::int32_t* expert_count = nullptr,
    std::int32_t* expert_offset = nullptr,
    std::int32_t* sorted_slot = nullptr,
    std::int32_t* active_experts = nullptr,
    std::int32_t* num_active = nullptr) {
    if (T <= 0 || T > 64) return false;
    at::Tensor holder;

    if (T == 1) {
        auto sc = get_router_scratch(device, static_cast<std::size_t>(E), stream, holder);
        if (E == 384 && K == 6) {
            launch_smallt_128cta_fused_h5120<384, 6, 3, 4, 1, Func, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, 1,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
            return true;
        }
        if (E == 128 && K == 3) {
            launch_smallt_128cta_fused_h5120<128, 3, 1, 10, 1, Func, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, 1,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
            return true;
        }
        return false;
    }

    if (E == 384 && K == 6) {
        auto sc = get_router_scratch(device, static_cast<std::size_t>(T) * E, stream, holder);
        if (T == 2) {
            launch_smallt_128cta_fused_h5120<384, 6, 3, 4, 2, Func, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, 2,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
        } else if (T <= 8) {
            launch_fullk_mma_h5120<384, 6, 8, 20, 8, Func, true, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, T,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
        } else if (T <= 16) {
            launch_fullk_mma_h5120<384, 6, 8, 20, 16, Func, true, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, T,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
        } else if (T <= 32) {
            launch_fullk_mma_h5120<384, 6, 8, 20, 32, Func, true, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, T,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
        } else {
            using Cfg = WgmmaBn64Config<384, 6, 64, 4, 8>;
            if (!wgmma_bn64_fits_device<Cfg, Func, FusedPrep>(device, 1)) {
                return false;
            }
            launch_wgmma_bn64<Cfg, Func, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, T,
                renormalize, routed_scaling_factor, device, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
        }
        return true;
    }

    if (E == 128 && K == 3) {
        if (T > 32) return false;
        if (T == 2) {
            auto sc = get_router_scratch(device, static_cast<std::size_t>(T) * E, stream, holder);
            launch_smallt_128cta_fused_h5120<128, 3, 1, 10, 2, Func, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, 2,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
        } else if (T <= 8) {
            auto sc = get_router_scratch(device, 4u * static_cast<std::size_t>(T) * E, stream, holder);
            launch_splitk_mma_h5120<128, 3, 8, 4, 8, Func, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, T,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
        } else if (T <= 16) {
            auto sc = get_router_scratch(device, static_cast<std::size_t>(T) * E, stream, holder);
            launch_fullk_mma_h5120<128, 3, 8, 20, 16, Func, true, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, T,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
        } else {
            auto sc = get_router_scratch(device, static_cast<std::size_t>(T) * E, stream, holder);
            launch_fullk_mma_h5120<128, 3, 2, 20, 32, Func, true, FusedPrep>(
                x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, T,
                renormalize, routed_scaling_factor, stream,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
        }
        return true;
    }
    return false;
}

template <ScoringFunc Func>
void dispatch_router_scoring(
    const at::Tensor& x,
    const at::Tensor& w,
    const float* bias_ptr,
    const float* bias_vl_ptr,
    const bool* image_mask_ptr,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    int T,
    int H,
    int E,
    int K,
    bool renormalize,
    float routed_scaling_factor,
    int device,
    cudaStream_t stream) {
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* tw_ptr = topk_weights.data_ptr<float>();
    auto* ti_ptr = topk_ids.data_ptr<std::int32_t>();
    const bool is_bf16_w = (w.scalar_type() == at::kBFloat16);
    const bool has_vl_bias = (bias_vl_ptr != nullptr && image_mask_ptr != nullptr);

    // BF16 gate_weight H=5120 multi-regime dispatch for Main (384/6) and Draft (128/3).
    if (!has_vl_bias && is_bf16_w && H == 5120 && ((E == 384 && K == 6) || (E == 128 && K == 3))) {
        // Pre-configure dynamic SMEM for both WGMMA tile templates on the first eager call
        // so fast precapture (eff_warmup=0) never invokes cudaFuncSetAttribute during capture.
        {
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            (void)cudaStreamIsCapturing(stream, &cap_status);
            if (cap_status == cudaStreamCaptureStatusNone) {
                using MainCfg = WgmmaTileConfig<384, 6, 1, 192, 4, 4>;
                using DraftCfg = WgmmaTileConfig<128, 3, 1, 128, 4, 8>;
                using MainBn64Cfg = WgmmaBn64Config<384, 6, 64, 4, 8>;
                ensure_max_dynamic_smem<
                    router_tile_wgmma_kernel<MainCfg, Func>,
                    static_cast<int>(MainCfg::kSharedBytes)>(device);
                ensure_max_dynamic_smem<
                    router_tile_wgmma_kernel<DraftCfg, Func>,
                    static_cast<int>(DraftCfg::kSharedBytes)>(device);
                ensure_max_dynamic_smem<
                    router_tile_wgmma_fp8_kernel<MainCfg, Func>,
                    static_cast<int>(MainCfg::kSharedBytes)>(device);
                ensure_max_dynamic_smem<
                    router_tile_wgmma_fp8_kernel<DraftCfg, Func>,
                    static_cast<int>(DraftCfg::kSharedBytes)>(device);
                ensure_max_dynamic_smem<
                    router_wgmma_bn64_kernel<MainBn64Cfg, Func, false>,
                    static_cast<int>(MainBn64Cfg::kSharedBytes)>(device);
                ensure_max_dynamic_smem<
                    router_wgmma_bn64_kernel<MainBn64Cfg, Func, true>,
                    static_cast<int>(MainBn64Cfg::kSharedBytes)>(device);
                (void)wgmma_bn64_fits_device<MainBn64Cfg, Func, false>(device, 2);
                (void)wgmma_bn64_fits_device<MainBn64Cfg, Func, true>(device, 1);
            }
        }
        const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
        if (dispatch_router_small_bf16<Func, false>(
                x_ptr, w_ptr, bias_ptr, tw_ptr, ti_ptr, T, E, K,
                renormalize, routed_scaling_factor, device, stream)) {
            return;
        }
        if (E == 384) {
            if (T > 64 && T <= 128) {
                using Cfg = WgmmaBn64Config<384, 6, 64, 4, 8>;
                if (wgmma_bn64_fits_device<Cfg, Func, false>(device, 2)) {
                    at::Tensor holder;
                    auto sc = get_router_scratch(device, static_cast<std::size_t>(T) * E, stream, holder);
                    launch_wgmma_bn64<Cfg, Func, false>(
                        x_ptr, w_ptr, bias_ptr, sc.scores, sc.counter, tw_ptr, ti_ptr, T,
                        renormalize, routed_scaling_factor, device, stream);
                    return;
                }
            }
            if (T > 64 && T <= 768) {
                using Cfg = WgmmaTileConfig<384, 6, 1, 192, 4, 4>;
                launch_wgmma_tile<Cfg, Func>(
                    x_ptr, w_ptr, bias_ptr, tw_ptr, ti_ptr, T, renormalize, routed_scaling_factor, device, stream);
                return;
            }
            // T > 768: cuBLASLt split-K BF16->FP32 GEMM + PDL-chained top-k tail.
            at::Tensor logits = at::mm(x, w.t(), at::kFloat);
            launch_topk_tail<Func, false>(
                logits.data_ptr<float>(), bias_ptr, tw_ptr, ti_ptr, T, E, K, renormalize, routed_scaling_factor, stream);
            return;
        }
        if (T <= 768) {
            using Cfg = WgmmaTileConfig<128, 3, 1, 128, 4, 8>;
            launch_wgmma_tile<Cfg, Func>(
                x_ptr, w_ptr, bias_ptr, tw_ptr, ti_ptr, T, renormalize, routed_scaling_factor, device, stream);
            return;
        }
        at::Tensor logits = at::mm(x, w.t(), at::kFloat);
        launch_topk_tail<Func, false>(
            logits.data_ptr<float>(), bias_ptr, tw_ptr, ti_ptr, T, E, K, renormalize, routed_scaling_factor, stream);
        return;
    }

    // Regime 1B: FP32 gate_weight Small-T (T <= 16) 128-CTA Split-E Full-K GEMM + PDL-chained top-k tail.
    if (!has_vl_bias && H == 5120 && T <= 16 && (E == 384 || E == 128)) {
        at::Tensor scores = at::empty({T, E}, x.options().dtype(at::kFloat));
        float* scores_ptr = scores.data_ptr<float>();
        if (is_bf16_w) {
            const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
            if (E == 384) {
                launch_small_t_gemm_h5120<__nv_bfloat16, 3, 4, Func>(x_ptr, w_ptr, scores_ptr, T, E, stream);
            } else {
                launch_small_t_gemm_h5120<__nv_bfloat16, 1, 10, Func>(x_ptr, w_ptr, scores_ptr, T, E, stream);
            }
        } else {
            const float* w_ptr = w.data_ptr<float>();
            if (E == 384) {
                launch_small_t_gemm_h5120<float, 3, 4, Func>(x_ptr, w_ptr, scores_ptr, T, E, stream);
            } else {
                launch_small_t_gemm_h5120<float, 1, 10, Func>(x_ptr, w_ptr, scores_ptr, T, E, stream);
            }
        }
        launch_topk_tail<Func, true>(
            scores_ptr, bias_ptr, tw_ptr, ti_ptr, T, E, K, renormalize, routed_scaling_factor, stream);
        return;
    }

    // Regime 3: Large-T (and VLM bias_vl) cuBLASLt GEMM (BF16->FP32 via at::mm out_dtype, or FP32) + PDL-chained top-k tail.
    at::Tensor logits = is_bf16_w
                            ? at::mm(x, w.t(), at::kFloat)
                            : at::mm(x.to(at::kFloat), w.to(at::kFloat).t());
    launch_topk_tail<Func, false>(
        logits.data_ptr<float>(), bias_ptr, tw_ptr, ti_ptr, T, E, K, renormalize, routed_scaling_factor, stream,
        bias_vl_ptr, image_mask_ptr);
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> moe_router_topk(
    const at::Tensor& hidden_states,
    const at::Tensor& gate_weight,
    const c10::optional<at::Tensor>& e_score_correction_bias,
    int64_t top_k,
    bool renormalize,
    double routed_scaling_factor,
    const std::string& scoring_func,
    const c10::optional<at::Tensor>& bias_vl,
    const c10::optional<at::Tensor>& image_mask) {
    TORCH_CHECK(hidden_states.is_cuda(), "moe_router_topk: hidden_states must be a CUDA tensor");
    TORCH_CHECK(gate_weight.is_cuda(), "moe_router_topk: gate_weight must be a CUDA tensor");
    TORCH_CHECK(hidden_states.dim() == 2, "moe_router_topk: hidden_states must be 2D [T, H]");
    TORCH_CHECK(gate_weight.dim() == 2, "moe_router_topk: gate_weight must be 2D [E, H]");
    TORCH_CHECK(
        hidden_states.scalar_type() == at::kBFloat16,
        "moe_router_topk: hidden_states must be bfloat16");
    TORCH_CHECK(
        gate_weight.scalar_type() == at::kBFloat16 || gate_weight.scalar_type() == at::kFloat,
        "moe_router_topk: gate_weight must be bfloat16 or float32");

    const int64_t T = hidden_states.size(0);
    const int64_t H = hidden_states.size(1);
    const int64_t E = gate_weight.size(0);
    TORCH_CHECK(gate_weight.size(1) == H, "moe_router_topk: hidden dim mismatch");
    TORCH_CHECK(top_k >= 1 && top_k <= E, "moe_router_topk: top_k out of range");

    c10::cuda::CUDAGuard device_guard(hidden_states.device());
    at::Tensor topk_weights = at::empty({T, top_k}, hidden_states.options().dtype(at::kFloat));
    at::Tensor topk_ids = at::empty({T, top_k}, hidden_states.options().dtype(at::kInt));
    if (T == 0) {
        return std::make_tuple(topk_weights, topk_ids);
    }

    at::Tensor x_contig = hidden_states.contiguous();
    at::Tensor w_contig = gate_weight.contiguous();
    at::Tensor bias_contig;
    const float* bias_ptr = nullptr;
    if (e_score_correction_bias.has_value() && e_score_correction_bias->defined()) {
        TORCH_CHECK(e_score_correction_bias->is_cuda(), "moe_router_topk: bias must be a CUDA tensor");
        TORCH_CHECK(
            e_score_correction_bias->dim() == 1 && e_score_correction_bias->size(0) == E,
            "moe_router_topk: bias shape must be [E]");
        TORCH_CHECK(
            e_score_correction_bias->scalar_type() == at::kFloat,
            "moe_router_topk: bias must be float32");
        bias_contig = e_score_correction_bias->contiguous();
        bias_ptr = bias_contig.data_ptr<float>();
    }

    at::Tensor bias_vl_contig;
    at::Tensor image_mask_contig;
    const float* bias_vl_ptr = nullptr;
    const bool* image_mask_ptr = nullptr;
    if (bias_vl.has_value() && bias_vl->defined() && image_mask.has_value() && image_mask->defined()) {
        TORCH_CHECK(bias_vl->is_cuda() && bias_vl->device() == hidden_states.device(),
                    "moe_router_topk: bias_vl must be a CUDA tensor on hidden_states device");
        TORCH_CHECK(bias_vl->dim() == 1 && bias_vl->size(0) == E,
                    "moe_router_topk: bias_vl shape must be [E]");
        bias_vl_contig = (bias_vl->scalar_type() == at::kFloat) ? bias_vl->contiguous()
                                                                 : bias_vl->to(at::kFloat).contiguous();
        bias_vl_ptr = bias_vl_contig.data_ptr<float>();

        TORCH_CHECK(image_mask->is_cuda() && image_mask->device() == hidden_states.device(),
                    "moe_router_topk: image_mask must be a CUDA tensor on hidden_states device");
        TORCH_CHECK(image_mask->dim() == 1 && image_mask->size(0) == T,
                    "moe_router_topk: image_mask shape must be [T]");
        image_mask_contig = (image_mask->scalar_type() == at::kBool) ? image_mask->contiguous()
                                                                      : image_mask->to(at::kBool).contiguous();
        image_mask_ptr = image_mask_contig.data_ptr<bool>();
    }

    const ScoringFunc sf = parse_scoring_func(scoring_func);
    const int device = x_contig.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
    const float scale = static_cast<float>(routed_scaling_factor);

    switch (sf) {
        case ScoringFunc::kSqrtSoftplus:
            dispatch_router_scoring<ScoringFunc::kSqrtSoftplus>(
                x_contig, w_contig, bias_ptr, bias_vl_ptr, image_mask_ptr, topk_weights, topk_ids,
                static_cast<int>(T), static_cast<int>(H), static_cast<int>(E), static_cast<int>(top_k),
                renormalize, scale, device, stream);
            break;
        case ScoringFunc::kSigmoid:
            dispatch_router_scoring<ScoringFunc::kSigmoid>(
                x_contig, w_contig, bias_ptr, bias_vl_ptr, image_mask_ptr, topk_weights, topk_ids,
                static_cast<int>(T), static_cast<int>(H), static_cast<int>(E), static_cast<int>(top_k),
                renormalize, scale, device, stream);
            break;
        case ScoringFunc::kSoftmax:
            dispatch_router_scoring<ScoringFunc::kSoftmax>(
                x_contig, w_contig, bias_ptr, bias_vl_ptr, image_mask_ptr, topk_weights, topk_ids,
                static_cast<int>(T), static_cast<int>(H), static_cast<int>(E), static_cast<int>(top_k),
                renormalize, scale, device, stream);
            break;
    }

    return std::make_tuple(topk_weights, topk_ids);
}

std::tuple<at::Tensor, at::Tensor> moe_router_topk_fp8(
    const at::Tensor& x_fp8,
    const at::Tensor& x_scale,
    const at::Tensor& gate_weight,
    const c10::optional<at::Tensor>& e_score_correction_bias,
    int64_t top_k,
    bool renormalize,
    double routed_scaling_factor,
    const std::string& scoring_func) {
    TORCH_CHECK(x_fp8.is_cuda() && x_scale.is_cuda() && gate_weight.is_cuda(),
                "moe_router_topk_fp8: inputs must be CUDA tensors");
    TORCH_CHECK(x_fp8.dim() == 2 && x_scale.dim() == 1 && gate_weight.dim() == 2,
                "moe_router_topk_fp8: expected x_fp8 [T, H], x_scale [T], gate_weight [E, H]");
    TORCH_CHECK(x_fp8.scalar_type() == at::kByte || x_fp8.scalar_type() == at::kFloat8_e4m3fn,
                "moe_router_topk_fp8: x_fp8 must be uint8 or float8_e4m3fn");
    TORCH_CHECK(x_scale.scalar_type() == at::kFloat, "moe_router_topk_fp8: x_scale must be float32");
    TORCH_CHECK(gate_weight.scalar_type() == at::kBFloat16 || gate_weight.scalar_type() == at::kFloat,
                "moe_router_topk_fp8: gate_weight must be bfloat16 or float32");

    const int64_t T = x_fp8.size(0);
    const int64_t H = x_fp8.size(1);
    const int64_t E = gate_weight.size(0);
    TORCH_CHECK(x_scale.size(0) == T && gate_weight.size(1) == H, "moe_router_topk_fp8: shape mismatch");
    TORCH_CHECK(top_k >= 1 && top_k <= E, "moe_router_topk_fp8: top_k out of range");

    c10::cuda::CUDAGuard device_guard(x_fp8.device());
    at::Tensor topk_weights = at::empty({T, top_k}, x_scale.options().dtype(at::kFloat));
    at::Tensor topk_ids = at::empty({T, top_k}, x_scale.options().dtype(at::kInt));
    if (T == 0) {
        return std::make_tuple(topk_weights, topk_ids);
    }

    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(x_fp8.data_ptr()) & 15u) == 0u,
                "moe_router_topk_fp8: x_fp8 base pointer must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(x_scale.data_ptr()) & (alignof(float) - 1u)) == 0u,
                "moe_router_topk_fp8: x_scale base pointer must be 4-byte aligned");

    at::Tensor xf_c = x_fp8.contiguous();
    at::Tensor xs_c = x_scale.contiguous();
    at::Tensor w_c = gate_weight.contiguous();

    if (w_c.scalar_type() != at::kBFloat16 || H != 5120 || T > 768 ||
        !((E == 384 && top_k == 6) || (E == 128 && top_k == 3))) {
        at::Tensor x_bf16 =
            xf_c.view(at::kFloat8_e4m3fn).to(at::kFloat).mul(xs_c.unsqueeze(1)).to(at::kBFloat16);
        return moe_router_topk(
            x_bf16, w_c, e_score_correction_bias, top_k, renormalize, routed_scaling_factor, scoring_func);
    }

    at::Tensor bias_c;
    const float* bias_ptr = nullptr;
    if (e_score_correction_bias.has_value() && e_score_correction_bias->defined()) {
        TORCH_CHECK(e_score_correction_bias->is_cuda() && e_score_correction_bias->dim() == 1 &&
                        e_score_correction_bias->size(0) == E && e_score_correction_bias->scalar_type() == at::kFloat,
                    "moe_router_topk_fp8: invalid bias");
        bias_c = e_score_correction_bias->contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    const ScoringFunc sf = parse_scoring_func(scoring_func);
    const int device = xf_c.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
    const auto* xf_ptr = reinterpret_cast<const std::uint8_t*>(xf_c.data_ptr());
    const float* xs_ptr = xs_c.data_ptr<float>();
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(xf_ptr) & 15u) == 0u,
                "moe_router_topk_fp8: x_fp8 base pointer must be 16-byte aligned");
    TORCH_CHECK((reinterpret_cast<std::uintptr_t>(xs_ptr) & (alignof(float) - 1u)) == 0u,
                "moe_router_topk_fp8: x_scale base pointer must be 4-byte aligned");
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr());
    float* tw_ptr = topk_weights.data_ptr<float>();
    auto* ti_ptr = topk_ids.data_ptr<std::int32_t>();
    const float scale = static_cast<float>(routed_scaling_factor);

    auto run_sf = [&]<ScoringFunc Func>() {
        if (E == 384) {
            using MainCfg = WgmmaTileConfig<384, 6, 1, 192, 4, 4>;
            launch_wgmma_tile_fp8<MainCfg, Func>(
                xf_ptr, xs_ptr, w_ptr, bias_ptr, tw_ptr, ti_ptr, static_cast<int>(T),
                renormalize, scale, device, stream);
        } else {
            using DraftCfg = WgmmaTileConfig<128, 3, 1, 128, 4, 8>;
            launch_wgmma_tile_fp8<DraftCfg, Func>(
                xf_ptr, xs_ptr, w_ptr, bias_ptr, tw_ptr, ti_ptr, static_cast<int>(T),
                renormalize, scale, device, stream);
        }
    };
    switch (sf) {
        case ScoringFunc::kSqrtSoftplus: run_sf.template operator()<ScoringFunc::kSqrtSoftplus>(); break;
        case ScoringFunc::kSigmoid: run_sf.template operator()<ScoringFunc::kSigmoid>(); break;
        case ScoringFunc::kSoftmax: run_sf.template operator()<ScoringFunc::kSoftmax>(); break;
    }
    return std::make_tuple(topk_weights, topk_ids);
}

template <ScoringFunc Func>
static bool dispatch_router_topk_prep_scoring(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* w_ptr,
    const float* bias_ptr,
    float* tw_ptr,
    std::int32_t* ti_ptr,
    std::uint8_t* x_fp8,
    std::uint8_t* x_scale,
    std::int32_t* expert_count,
    std::int32_t* expert_offset,
    std::int32_t* sorted_slot,
    std::int32_t* active_experts,
    std::int32_t* num_active,
    int T,
    int E,
    int K,
    bool renormalize,
    float routed_scaling_factor,
    int device,
    cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    (void)cudaStreamIsCapturing(stream, &cap_status);
    if (cap_status == cudaStreamCaptureStatusNone) {
        using MainBn64Cfg = WgmmaBn64Config<384, 6, 64, 4, 8>;
        ensure_max_dynamic_smem<
            router_wgmma_bn64_kernel<MainBn64Cfg, Func, false>,
            static_cast<int>(MainBn64Cfg::kSharedBytes)>(device);
        ensure_max_dynamic_smem<
            router_wgmma_bn64_kernel<MainBn64Cfg, Func, true>,
            static_cast<int>(MainBn64Cfg::kSharedBytes)>(device);
        (void)wgmma_bn64_fits_device<MainBn64Cfg, Func, false>(device, 2);
        (void)wgmma_bn64_fits_device<MainBn64Cfg, Func, true>(device, 1);
    }
    return dispatch_router_small_bf16<Func, true>(
        x_ptr, w_ptr, bias_ptr, tw_ptr, ti_ptr, T, E, K,
        renormalize, routed_scaling_factor, device, stream,
        x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active);
}

bool try_launch_router_topk_prep_fp4(
    const at::Tensor& x_contig,
    const at::Tensor& w_contig,
    const float* bias_ptr,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    std::uint8_t* x_fp8,
    std::uint8_t* x_scale,
    std::int32_t* expert_count,
    std::int32_t* expert_offset,
    std::int32_t* sorted_slot,
    std::int32_t* active_experts,
    std::int32_t* num_active,
    int T,
    int H,
    int E,
    int K,
    bool renormalize,
    float routed_scaling_factor,
    const std::string& scoring_func,
    int device,
    cudaStream_t stream) {
    if (w_contig.scalar_type() != at::kBFloat16 || H != 5120 || T <= 0 || T > 64) {
        return false;
    }
    if (!((E == 384 && K == 6) || (E == 128 && K == 3))) {
        return false;
    }
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x_contig.data_ptr());
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_contig.data_ptr());
    auto* tw_ptr = topk_weights.data_ptr<float>();
    auto* ti_ptr = topk_ids.data_ptr<std::int32_t>();
    const ScoringFunc sf = parse_scoring_func(scoring_func);
    switch (sf) {
        case ScoringFunc::kSqrtSoftplus:
            return dispatch_router_topk_prep_scoring<ScoringFunc::kSqrtSoftplus>(
                x_ptr, w_ptr, bias_ptr, tw_ptr, ti_ptr,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active,
                T, E, K, renormalize, routed_scaling_factor, device, stream);
        case ScoringFunc::kSigmoid:
            return dispatch_router_topk_prep_scoring<ScoringFunc::kSigmoid>(
                x_ptr, w_ptr, bias_ptr, tw_ptr, ti_ptr,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active,
                T, E, K, renormalize, routed_scaling_factor, device, stream);
        case ScoringFunc::kSoftmax:
            return dispatch_router_topk_prep_scoring<ScoringFunc::kSoftmax>(
                x_ptr, w_ptr, bias_ptr, tw_ptr, ti_ptr,
                x_fp8, x_scale, expert_count, expert_offset, sorted_slot, active_experts, num_active,
                T, E, K, renormalize, routed_scaling_factor, device, stream);
    }
    return false;
}

}  // namespace keel_deepseek_v41
