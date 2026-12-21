#pragma once

// Shared SM90a device primitives for MoE routing: scoring functions, deterministic
// ordering keys, warp-level top-k selection, and PDL helpers.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace keel_deepseek_v41::moe {

inline constexpr unsigned kFullMask = 0xffffffffu;

enum class ScoringFunc : int {
    kSqrtSoftplus = 0,
    kSigmoid = 1,
    kSoftmax = 2,
};

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Coherent global loads ordered strictly with respect to pdl_wait (griddepcontrol.wait).
// Do not use ld.global.nc on activation inputs under PDL: ptxas is allowed to hoist
// non-coherent constant loads above griddepcontrol.wait (ACQBULK).
__device__ __forceinline__ uint4 load_global_v4_nc(const void* address) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 load_global_v4_stream(const void* address) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 load_global_v4_prewait(const void* address) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 load_global_v4_prewait_cs(const void* address) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

// Matches PyTorch softplus(beta=1, threshold=20).sqrt().
__device__ __forceinline__ float sqrt_softplus_f32(float z) {
    const float sp = z > 20.0f ? z : log1pf(expf(z));
    return sqrtf(sp);
}

__device__ __forceinline__ float sigmoid_f32(float z) {
    return 1.0f / (1.0f + expf(-z));
}

template <ScoringFunc Func>
__device__ __forceinline__ float apply_elementwise_score(float z) {
    if constexpr (Func == ScoringFunc::kSqrtSoftplus) {
        return sqrt_softplus_f32(z);
    } else if constexpr (Func == ScoringFunc::kSigmoid) {
        return sigmoid_f32(z);
    } else {
        return z;
    }
}

// Order-preserving uint32 key for IEEE-754 FP32 descending top-k.
// Key 0u is reserved for already-selected entries; NaN maps to 1u so finite
// values always beat NaN. -0.0f maps to +0.0f.
__device__ __forceinline__ std::uint32_t order_key(float v) {
    std::uint32_t b = __float_as_uint(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 1u;
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Balanced-tree argmax within one lane's contiguous expert slice.
// Ties strictly prefer the lower local index (lower expert id).
template <int J>
__device__ __forceinline__ void lane_argmax(const std::uint32_t (&key)[J], std::uint32_t& best, int& best_j) {
    std::uint32_t k[J];
    int jj[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        k[j] = key[j];
        jj[j] = j;
    }
#pragma unroll
    for (int width = 1; width < J; width *= 2) {
#pragma unroll
        for (int j = 0; j + width < J; j += 2 * width) {
            const bool right = k[j + width] > k[j];
            k[j] = right ? k[j + width] : k[j];
            jj[j] = right ? jj[j + width] : jj[j];
        }
    }
    best = k[0];
    best_j = jj[0];
}

// Row-wise softmax in-place across 32 lanes holding contiguous [lane*J, (lane+1)*J).
template <int J>
__device__ __forceinline__ void warp_softmax_inplace(float (&s)[J]) {
    float local_max = s[0];
#pragma unroll
    for (int j = 1; j < J; ++j) local_max = fmaxf(local_max, s[j]);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(kFullMask, local_max, mask));
    }
    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        s[j] = expf(s[j] - local_max);
        local_sum += s[j];
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_sum += __shfl_xor_sync(kFullMask, local_sum, mask);
    }
    const float inv_sum = local_sum > 0.0f ? (1.0f / local_sum) : 0.0f;
#pragma unroll
    for (int j = 0; j < J; ++j) s[j] *= inv_sum;
}

// Exact warp-level top-k for E divisible by 32 (E = 384/K = 6, E = 128/K = 3).
// Lane `lane` holds contiguous experts [lane * J, lane * J + J) in `s` and `b`.
// If `Func == kSoftmax`, `s` holds raw FP32 logits and softmax is applied first.
// Selected weights are gathered from `row_shared` (unbiased scores), optionally
// renormalized, and multiplied by `routed_scaling_factor`.
// On return, lanes [0, K) hold the selected expert id and final weight.
template <int E, int K, ScoringFunc Func>
__device__ __forceinline__ void warp_topk_tree(
    float (&s)[E / 32],
    const float (&b)[E / 32],
    float* row_shared,
    int lane,
    bool renormalize,
    float routed_scaling_factor,
    int& out_idx,
    float& out_weight) {
    (void)row_shared;
    constexpr int J = E / 32;
    static_assert(E % 32 == 0 && K <= 32);

    if constexpr (Func == ScoringFunc::kSoftmax) {
        warp_softmax_inplace<J>(s);
    }

    std::uint32_t key[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        key[j] = order_key(s[j] + b[j]);
    }

    std::uint32_t head;
    int head_j;
    lane_argmax<J>(key, head, head_j);

    int sel = 0;
    float mine = 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < K; ++r) {
        const std::uint32_t mk = __reduce_max_sync(kFullMask, head);
        const int wl = __ffs(__ballot_sync(kFullMask, head == mk)) - 1;
        const int wj = __shfl_sync(kFullMask, head_j, wl);
        float my_s = 0.0f;
        if (lane == wl) {
#pragma unroll
            for (int j = 0; j < J; ++j) {
                if (j == head_j) {
                    my_s = s[j];
                    key[j] = 0u;
                }
            }
            if (r + 1 < K) {
                lane_argmax<J>(key, head, head_j);
            }
        }
        const float ws = __shfl_sync(kFullMask, my_s, wl);
        sum = (r == 0) ? ws : (sum + ws);
        if (lane == r) {
            sel = wl * J + wj;
            mine = ws;
        }
    }

    out_idx = sel;
    if (renormalize) {
        const float denom = sum > 0.0f ? sum : 1.0f;
        out_weight = mine * (routed_scaling_factor / denom);
    } else {
        out_weight = mine * routed_scaling_factor;
    }
}

// Coalesced-layout exact warp-level top-k: lane `lane` holds strided experts
// `e = j * 32 + lane` (j in [0, E/32)), enabling 100% 128-byte coalesced global loads
// and zero SMEM bank conflicts on bias_smem while preserving bit-exact smallest-expert-id
// tie-breaking via `__reduce_min_sync`.
template <int E, int K, ScoringFunc Func>
__device__ __forceinline__ void warp_topk_tree_coalesced(
    float (&s)[E / 32],
    const float (&b)[E / 32],
    int lane,
    bool renormalize,
    float routed_scaling_factor,
    int& out_idx,
    float& out_weight) {
    constexpr int J = E / 32;
    static_assert(E % 32 == 0 && K <= 32);

    if constexpr (Func == ScoringFunc::kSoftmax) {
        warp_softmax_inplace<J>(s);
    }

    std::uint32_t key[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        key[j] = order_key(s[j] + b[j]);
    }

    std::uint32_t head;
    int head_j;
    lane_argmax<J>(key, head, head_j);

    int sel = 0;
    float mine = 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < K; ++r) {
        const std::uint32_t mk = __reduce_max_sync(kFullMask, head);
        const int best_e = __reduce_min_sync(kFullMask, (head == mk) ? (head_j * 32 + lane) : 0x7fffffff);
        const int wl = best_e & 31;
        float my_s = 0.0f;
        if (lane == wl) {
#pragma unroll
            for (int j = 0; j < J; ++j) {
                if (j == head_j) {
                    my_s = s[j];
                    key[j] = 0u;
                }
            }
            if (r + 1 < K) {
                lane_argmax<J>(key, head, head_j);
            }
        }
        const float ws = __shfl_sync(kFullMask, my_s, wl);
        sum = (r == 0) ? ws : (sum + ws);
        if (lane == r) {
            sel = best_e;
            mine = ws;
        }
    }

    out_idx = sel;
    if (renormalize) {
        const float denom = sum > 0.0f ? sum : 1.0f;
        out_weight = mine * (routed_scaling_factor / denom);
    } else {
        out_weight = mine * routed_scaling_factor;
    }
}

// Helper to accumulate 8 BF16 products (packed in two uint4) into FP32 in ascending k order.
__device__ __forceinline__ float dot8_bf16(uint4 w, uint4 x, float acc) {
    const std::uint32_t wv[4] = {w.x, w.y, w.z, w.w};
    const std::uint32_t xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = fmaf(__uint_as_float(wv[i] << 16), __uint_as_float(xv[i] << 16), acc);
        acc = fmaf(__uint_as_float(wv[i] & 0xffff0000u), __uint_as_float(xv[i] & 0xffff0000u), acc);
    }
    return acc;
}

// Helper to accumulate 8 FP32 weights (two float4) with 8 BF16 activations (one uint4) in FP32.
__device__ __forceinline__ float dot8_fp32w_bf16x(float4 w0, float4 w1, uint4 x, float acc) {
    acc = fmaf(w0.x, __uint_as_float(x.x << 16), acc);
    acc = fmaf(w0.y, __uint_as_float(x.x & 0xffff0000u), acc);
    acc = fmaf(w0.z, __uint_as_float(x.y << 16), acc);
    acc = fmaf(w0.w, __uint_as_float(x.y & 0xffff0000u), acc);
    acc = fmaf(w1.x, __uint_as_float(x.z << 16), acc);
    acc = fmaf(w1.y, __uint_as_float(x.z & 0xffff0000u), acc);
    acc = fmaf(w1.z, __uint_as_float(x.w << 16), acc);
    acc = fmaf(w1.w, __uint_as_float(x.w & 0xffff0000u), acc);
    return acc;
}

__device__ __forceinline__ std::uint32_t ue8m0_exponent_f32(float amax) {
    const float scaled = __fmul_rn(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
    const std::uint32_t bits = __float_as_uint(scaled);
    return ((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u);
}

// Exclusive scan over E threads (E = 384 -> 12 warps, E = 128 -> 4 warps).
// Packed value format: low 20 bits = count, high 12 bits = active flag (0 or 1).
template <int E>
__device__ __forceinline__ std::uint32_t block_exclusive_scan_e(
    std::uint32_t val,
    std::uint32_t* s_warp,
    std::uint32_t& total_out) {
    constexpr int kWarps = E / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    std::uint32_t inc = val;
    if (tid < E) {
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const std::uint32_t up = __shfl_up_sync(kFullMask, inc, off);
            if (lane >= off) inc += up;
        }
        if (lane == 31) {
            s_warp[warp] = inc;
        }
    }
    __syncthreads();

    if (warp == 0) {
        std::uint32_t wv = (lane < kWarps) ? s_warp[lane] : 0u;
#pragma unroll
        for (int off = 1; off < kWarps; off <<= 1) {
            const std::uint32_t up = __shfl_up_sync(kFullMask, wv, off);
            if (lane >= off) wv += up;
        }
        if (lane < kWarps) {
            s_warp[lane] = wv;
        }
    }
    __syncthreads();

    total_out = s_warp[kWarps - 1];
    if (tid < E) {
        const std::uint32_t warp_base = (warp > 0) ? s_warp[warp - 1] : 0u;
        return warp_base + inc - val;
    }
    return 0u;
}

// 640-thread BF16 -> MXFP8 E4M3 + UE8M0 quantization for one H=5120 row (4 threads / 32-elem group).
__device__ __forceinline__ void quantize_row_bf16_to_mxfp8_640(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    std::uint8_t* __restrict__ x_scale,
    std::size_t row) {
    constexpr int kHidden = 5120;
    constexpr int kHiddenGroups = 160;
    const int tid = static_cast<int>(threadIdx.x);  // 0..639
    const int group = tid >> 2;                     // 0..159
    const int q = tid & 3;                          // 0..3 (8 elems each)
    const uint4 raw = load_global_v4_stream(x_bf16 + row * kHidden + tid * 8);
    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float y[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[2 * i] = __uint_as_float(words[i] << 16);
        y[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
        amax = fmaxf(amax, fabsf(y[2 * i]));
        amax = fmaxf(amax, fabsf(y[2 * i + 1]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 2));
    const std::uint32_t exp = ue8m0_exponent_f32(amax);
    const float inv = __uint_as_float((254u - exp) << 23);

    std::uint32_t out_w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        std::uint32_t w = 0;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 pair = make_float2(
                __fmul_rn(y[4 * h + 2 * p], inv),
                __fmul_rn(y[4 * h + 2 * p + 1], inv));
            const __nv_fp8x2_storage_t codes = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
            w |= static_cast<std::uint32_t>(codes) << (16 * p);
        }
        out_w[h] = w;
    }
    *reinterpret_cast<uint2*>(x_fp8 + row * kHidden + tid * 8) = make_uint2(out_w[0], out_w[1]);
    if (q == 0) {
        x_scale[row * kHiddenGroups + group] = static_cast<std::uint8_t>(exp);
    }
}

// 320-thread BF16 -> MXFP8 E4M3 + UE8M0 quantization for one H=5120 row (2 threads / 32-elem group).
// Bit-exact with quantize_row_bf16_to_mxfp8_640.
__device__ __forceinline__ void quantize_row_bf16_to_mxfp8_320(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    std::uint8_t* __restrict__ x_scale,
    std::size_t row) {
    constexpr int kHidden = 5120;
    constexpr int kHiddenGroups = 160;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= 320) return;
    const int group = tid >> 1;  // 0..159
    const int half = tid & 1;    // 0..1 (16 elems each)
    const __nv_bfloat16* src = x_bf16 + row * kHidden + tid * 16;
    const uint4 r0 = load_global_v4_stream(src);
    const uint4 r1 = load_global_v4_stream(src + 8);
    const std::uint32_t words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    float y[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        y[2 * i] = __uint_as_float(words[i] << 16);
        y[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
        amax = fmaxf(amax, fabsf(y[2 * i]));
        amax = fmaxf(amax, fabsf(y[2 * i + 1]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 1));
    const std::uint32_t exp = ue8m0_exponent_f32(amax);
    const float inv = __uint_as_float((254u - exp) << 23);

    std::uint32_t out_w[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        std::uint32_t w = 0;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 pair = make_float2(
                __fmul_rn(y[4 * h + 2 * p], inv),
                __fmul_rn(y[4 * h + 2 * p + 1], inv));
            const __nv_fp8x2_storage_t codes = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
            w |= static_cast<std::uint32_t>(codes) << (16 * p);
        }
        out_w[h] = w;
    }
    *reinterpret_cast<uint4*>(x_fp8 + row * kHidden + tid * 16) =
        make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    if (half == 0) {
        x_scale[row * kHiddenGroups + group] = static_cast<std::uint8_t>(exp);
    }
}

// 160-thread BF16 -> MXFP8 E4M3 + UE8M0 quantization for one H=5120 row (1 thread / 32-elem group).
// Zero warp shuffles needed; bit-exact with quantize_row_bf16_to_mxfp8_320/640.
__device__ __forceinline__ void quantize_row_bf16_to_mxfp8_160(
    const __nv_bfloat16* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    std::uint8_t* __restrict__ x_scale,
    std::size_t row) {
    constexpr int kHidden = 5120;
    constexpr int kHiddenGroups = 160;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= kHiddenGroups) return;
    const __nv_bfloat16* src = x_bf16 + row * kHidden + tid * 32;
    const uint4 r0 = load_global_v4_stream(src);
    const uint4 r1 = load_global_v4_stream(src + 8);
    const uint4 r2 = load_global_v4_stream(src + 16);
    const uint4 r3 = load_global_v4_stream(src + 24);
    const std::uint32_t words[16] = {
        r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w,
        r2.x, r2.y, r2.z, r2.w, r3.x, r3.y, r3.z, r3.w};
    float y[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        y[2 * i] = __uint_as_float(words[i] << 16);
        y[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
        amax = fmaxf(amax, fabsf(y[2 * i]));
        amax = fmaxf(amax, fabsf(y[2 * i + 1]));
    }
    const std::uint32_t exp = ue8m0_exponent_f32(amax);
    const float inv = __uint_as_float((254u - exp) << 23);

    std::uint8_t* dst = x_fp8 + row * kHidden + tid * 32;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        std::uint32_t out_w[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            std::uint32_t w = 0;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = half * 16 + 4 * h + 2 * p;
                const float2 pair = make_float2(
                    __fmul_rn(y[idx], inv),
                    __fmul_rn(y[idx + 1], inv));
                const __nv_fp8x2_storage_t codes = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
                w |= static_cast<std::uint32_t>(codes) << (16 * p);
            }
            out_w[h] = w;
        }
        *reinterpret_cast<uint4*>(dst + half * 16) =
            make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
    x_scale[row * kHiddenGroups + tid] = static_cast<std::uint8_t>(exp);
}

}  // namespace keel_deepseek_v41::moe
