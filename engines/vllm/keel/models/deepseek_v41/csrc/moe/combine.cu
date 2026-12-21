// SM90a vectorized deterministic MoE combine kernel:
// out[t, d] = routed_scale * routed_out[t, d] + shared_scale * shared_out[t, d]
// Accumulated in FP32 with IEEE-754 round-to-nearest-even; supports BF16/FP32
// inputs and BF16/FP32 output (including direct in-place writes into pre-allocated
// mHC partial buffers).

#include "moe/moe_ops.h"
#include "moe/router_common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/types.h>

#include <cstddef>
#include <cstdint>

namespace keel_deepseek_v41 {
namespace {

using keel_deepseek_v41::moe::load_global_v4_stream;
using keel_deepseek_v41::moe::pdl_trigger;
using keel_deepseek_v41::moe::pdl_wait;

template <typename T>
__device__ __forceinline__ void load8_as_f32(const T* ptr, float (&dst)[8]) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const uint4 raw = load_global_v4_stream(ptr);
        const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[2 * i] = __uint_as_float(words[i] << 16);
            dst[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
        }
    } else {
        const uint4 r0 = load_global_v4_stream(ptr);
        const uint4 r1 = load_global_v4_stream(ptr + 4);
        dst[0] = __uint_as_float(r0.x);
        dst[1] = __uint_as_float(r0.y);
        dst[2] = __uint_as_float(r0.z);
        dst[3] = __uint_as_float(r0.w);
        dst[4] = __uint_as_float(r1.x);
        dst[5] = __uint_as_float(r1.y);
        dst[6] = __uint_as_float(r1.z);
        dst[7] = __uint_as_float(r1.w);
    }
}

template <typename T>
__device__ __forceinline__ void store8_from_f32(T* ptr, const float (&src)[8]) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        uint4 raw;
        auto pack2 = [](float a, float b) -> std::uint32_t {
            const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<const std::uint32_t*>(&v);
        };
        raw.x = pack2(src[0], src[1]);
        raw.y = pack2(src[2], src[3]);
        raw.z = pack2(src[4], src[5]);
        raw.w = pack2(src[6], src[7]);
        *reinterpret_cast<uint4*>(ptr) = raw;
    } else {
        *reinterpret_cast<float4*>(ptr) = make_float4(src[0], src[1], src[2], src[3]);
        *reinterpret_cast<float4*>(ptr + 4) = make_float4(src[4], src[5], src[6], src[7]);
    }
}

template <typename T>
__device__ __forceinline__ float load1_as_f32(const T* ptr) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __bfloat162float(*ptr);
    } else {
        return *ptr;
    }
}

template <typename T>
__device__ __forceinline__ void store1_from_f32(T* ptr, float v) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        *ptr = __float2bfloat16_rn(v);
    } else {
        *ptr = v;
    }
}

template <typename RoutedT, typename SharedT, typename OutT, bool HasShared, bool Scaled>
__global__ void __launch_bounds__(256) moe_combine_add_vec8_kernel(
    const RoutedT* __restrict__ routed,
    const SharedT* __restrict__ shared,
    OutT* __restrict__ out,
    std::int64_t total_vec8,
    float routed_scale,
    float shared_scale) {
    pdl_wait();
    pdl_trigger();

    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t v = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < total_vec8;
         v += stride) {
        const std::int64_t off = v * 8;
        float r[8];
        load8_as_f32(routed + off, r);
        if constexpr (HasShared) {
            float s[8];
            load8_as_f32(shared + off, s);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (Scaled) {
                    r[i] = __fadd_rn(__fmul_rn(r[i], routed_scale), __fmul_rn(s[i], shared_scale));
                } else {
                    r[i] = __fadd_rn(r[i], s[i]);
                }
            }
        } else if constexpr (Scaled) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                r[i] = __fmul_rn(r[i], routed_scale);
            }
        }
        store8_from_f32(out + off, r);
    }
}

template <typename RoutedT, typename SharedT, typename OutT, bool HasShared>
__global__ void __launch_bounds__(256) moe_combine_add_scalar_kernel(
    const RoutedT* __restrict__ routed,
    const SharedT* __restrict__ shared,
    OutT* __restrict__ out,
    std::int64_t total_elems,
    float routed_scale,
    float shared_scale) {
    pdl_wait();
    pdl_trigger();

    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += stride) {
        float acc = __fmul_rn(load1_as_f32(routed + idx), routed_scale);
        if constexpr (HasShared) {
            acc = __fadd_rn(acc, __fmul_rn(load1_as_f32(shared + idx), shared_scale));
        }
        store1_from_f32(out + idx, acc);
    }
}

template <typename RoutedT, typename SharedT, typename OutT>
void dispatch_combine_typed(
    const void* routed_ptr,
    const void* shared_ptr,
    void* out_ptr,
    std::int64_t numel,
    float routed_scale,
    float shared_scale,
    cudaStream_t stream) {
    const auto* r = static_cast<const RoutedT*>(routed_ptr);
    const auto* s = static_cast<const SharedT*>(shared_ptr);
    auto* o = static_cast<OutT*>(out_ptr);

    const bool has_shared = (s != nullptr);
    const bool scaled = (routed_scale != 1.0f) || (has_shared && shared_scale != 1.0f);
    const bool aligned16 =
        (numel % 8 == 0) &&
        ((reinterpret_cast<std::uintptr_t>(routed_ptr) & 15u) == 0) &&
        ((reinterpret_cast<std::uintptr_t>(out_ptr) & 15u) == 0) &&
        (!has_shared || ((reinterpret_cast<std::uintptr_t>(shared_ptr) & 15u) == 0));

    constexpr int kThreads = 256;
    cudaLaunchConfig_t config{};
    config.blockDim = dim3(kThreads);
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = 1;

    cudaError_t err = cudaSuccess;
    if (aligned16) {
        const std::int64_t total_vec8 = numel / 8;
        const int blocks = static_cast<int>(std::min<std::int64_t>((total_vec8 + kThreads - 1) / kThreads, 4096));
        config.gridDim = dim3(blocks);
        if (has_shared) {
            if (scaled) {
                err = cudaLaunchKernelEx(
                    &config,
                    moe_combine_add_vec8_kernel<RoutedT, SharedT, OutT, true, true>,
                    r, s, o, total_vec8, routed_scale, shared_scale);
            } else {
                err = cudaLaunchKernelEx(
                    &config,
                    moe_combine_add_vec8_kernel<RoutedT, SharedT, OutT, true, false>,
                    r, s, o, total_vec8, routed_scale, shared_scale);
            }
        } else {
            if (scaled) {
                err = cudaLaunchKernelEx(
                    &config,
                    moe_combine_add_vec8_kernel<RoutedT, SharedT, OutT, false, true>,
                    r, s, o, total_vec8, routed_scale, shared_scale);
            } else {
                err = cudaLaunchKernelEx(
                    &config,
                    moe_combine_add_vec8_kernel<RoutedT, SharedT, OutT, false, false>,
                    r, s, o, total_vec8, routed_scale, shared_scale);
            }
        }
    } else {
        const int blocks = static_cast<int>(std::min<std::int64_t>((numel + kThreads - 1) / kThreads, 4096));
        config.gridDim = dim3(blocks);
        if (has_shared) {
            err = cudaLaunchKernelEx(
                &config,
                moe_combine_add_scalar_kernel<RoutedT, SharedT, OutT, true>,
                r, s, o, numel, routed_scale, shared_scale);
        } else {
            err = cudaLaunchKernelEx(
                &config,
                moe_combine_add_scalar_kernel<RoutedT, SharedT, OutT, false>,
                r, s, o, numel, routed_scale, shared_scale);
        }
    }
    TORCH_CHECK(err == cudaSuccess, "moe_combine_add launch failed: ", cudaGetErrorString(err));
}

}  // namespace

at::Tensor moe_combine_add(
    const at::Tensor& routed_out,
    const c10::optional<at::Tensor>& shared_out,
    const c10::optional<at::Tensor>& out,
    double routed_scale,
    double shared_scale,
    bool out_fp32) {
    TORCH_CHECK(routed_out.is_cuda(), "moe_combine_add: routed_out must be a CUDA tensor");
    TORCH_CHECK(
        routed_out.scalar_type() == at::kBFloat16 || routed_out.scalar_type() == at::kFloat,
        "moe_combine_add: routed_out must be bfloat16 or float32");

    c10::cuda::CUDAGuard device_guard(routed_out.device());
    at::Tensor r_contig = routed_out.contiguous();

    at::Tensor s_contig;
    const bool has_shared = shared_out.has_value() && shared_out->defined();
    if (has_shared) {
        TORCH_CHECK(shared_out->is_cuda(), "moe_combine_add: shared_out must be a CUDA tensor");
        TORCH_CHECK(
            shared_out->sizes() == r_contig.sizes(),
            "moe_combine_add: shared_out shape mismatch");
        TORCH_CHECK(
            shared_out->scalar_type() == at::kBFloat16 || shared_out->scalar_type() == at::kFloat,
            "moe_combine_add: shared_out must be bfloat16 or float32");
        s_contig = shared_out->contiguous();
    }

    at::Tensor dst;
    if (out.has_value() && out->defined()) {
        TORCH_CHECK(out->is_cuda(), "moe_combine_add: out must be a CUDA tensor");
        TORCH_CHECK(out->is_contiguous(), "moe_combine_add: out must be contiguous");
        TORCH_CHECK(out->sizes() == r_contig.sizes(), "moe_combine_add: out shape mismatch");
        TORCH_CHECK(
            out->scalar_type() == at::kBFloat16 || out->scalar_type() == at::kFloat,
            "moe_combine_add: out must be bfloat16 or float32");
        dst = *out;
    } else {
        const auto dst_dtype = out_fp32 ? at::kFloat : at::kBFloat16;
        dst = at::empty(r_contig.sizes(), r_contig.options().dtype(dst_dtype));
    }

    const std::int64_t numel = r_contig.numel();
    if (numel == 0) {
        return dst;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(r_contig.get_device()).stream();
    const bool r_f32 = (r_contig.scalar_type() == at::kFloat);
    const bool s_f32 = has_shared ? (s_contig.scalar_type() == at::kFloat) : r_f32;
    const bool o_f32 = (dst.scalar_type() == at::kFloat);
    const void* r_ptr = r_contig.data_ptr();
    const void* s_ptr = has_shared ? s_contig.data_ptr() : nullptr;
    void* o_ptr = dst.data_ptr();
    const float rs = static_cast<float>(routed_scale);
    const float ss = static_cast<float>(shared_scale);

    if (!r_f32 && !s_f32 && !o_f32) {
        dispatch_combine_typed<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(r_ptr, s_ptr, o_ptr, numel, rs, ss, stream);
    } else if (!r_f32 && !s_f32 && o_f32) {
        dispatch_combine_typed<__nv_bfloat16, __nv_bfloat16, float>(r_ptr, s_ptr, o_ptr, numel, rs, ss, stream);
    } else if (!r_f32 && s_f32 && !o_f32) {
        dispatch_combine_typed<__nv_bfloat16, float, __nv_bfloat16>(r_ptr, s_ptr, o_ptr, numel, rs, ss, stream);
    } else if (!r_f32 && s_f32 && o_f32) {
        dispatch_combine_typed<__nv_bfloat16, float, float>(r_ptr, s_ptr, o_ptr, numel, rs, ss, stream);
    } else if (r_f32 && !s_f32 && !o_f32) {
        dispatch_combine_typed<float, __nv_bfloat16, __nv_bfloat16>(r_ptr, s_ptr, o_ptr, numel, rs, ss, stream);
    } else if (r_f32 && !s_f32 && o_f32) {
        dispatch_combine_typed<float, __nv_bfloat16, float>(r_ptr, s_ptr, o_ptr, numel, rs, ss, stream);
    } else if (r_f32 && s_f32 && !o_f32) {
        dispatch_combine_typed<float, float, __nv_bfloat16>(r_ptr, s_ptr, o_ptr, numel, rs, ss, stream);
    } else {
        dispatch_combine_typed<float, float, float>(r_ptr, s_ptr, o_ptr, numel, rs, ss, stream);
    }

    return dst;
}

}  // namespace keel_deepseek_v41
