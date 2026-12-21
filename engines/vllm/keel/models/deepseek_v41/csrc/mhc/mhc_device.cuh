#pragma once

// SM90a device math primitives for mHC junction, Sinkhorn, RMSNorm, and fused
// Engram gate. All reductions and roundings follow the DeepSeek V4.1 spec.

#include "mhc_types.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace keel_deepseek_v41::mhc {

inline constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

template <bool PdlWait, bool PdlTrigger>
__device__ __forceinline__ void pdl_enter() {
    static_assert(!PdlTrigger || PdlWait, "PDL Iron Rule: pdl_trigger requires pdl_wait before reading inputs");
    if constexpr (PdlWait) pdl_wait();
    if constexpr (PdlTrigger) pdl_trigger();
}

__device__ __forceinline__ float bf16_to_float(std::uint32_t bits16) {
    return __uint_as_float(bits16 << 16);
}

__device__ __forceinline__ std::uint32_t float_to_bf16(float value) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float round_bf16(float value) {
    return bf16_to_float(float_to_bf16(value));
}

__device__ __forceinline__ float lo_bf16(std::uint32_t word) { return __uint_as_float(word << 16); }
__device__ __forceinline__ float hi_bf16(std::uint32_t word) { return __uint_as_float(word & 0xffff0000u); }

__device__ __forceinline__ std::uint32_t pack_bf16(float lo, float hi) {
    std::uint32_t word;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(word) : "f"(hi), "f"(lo));
    return word;
}

__device__ __forceinline__ uint2 pack_bf16_4(const float (&x)[4]) {
    return make_uint2(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]));
}

__device__ __forceinline__ void unpack_bf16_4(uint2 v, float (&x)[4]) {
    x[0] = lo_bf16(v.x);
    x[1] = hi_bf16(v.x);
    x[2] = lo_bf16(v.y);
    x[3] = hi_bf16(v.y);
}

// Coherent global loads ordered strictly with respect to pdl_wait (griddepcontrol.wait).
__device__ __forceinline__ uint2 load_nc_u2(const void* address) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ uint2 load_cg_u2(const void* address) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ float4 load_nc_f4(const void* address) {
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ float4 load_cs_f4(const void* address) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ float4 load_f4(const void* address) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ float4 load_f4_noalloc(const void* address) {
    float4 v;
    asm volatile("ld.global.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

// Pipelined (asm volatile without memory clobber) loads strictly for use AFTER
// pdl_wait() / await_slot() / __syncthreads(): volatile prevents NVCC from hoisting
// loads across prior barriers while still allowing ptxas to pipeline multiple loads.
__device__ __forceinline__ float4 load_f4_noalloc_pipe(const void* address) {
    float4 v;
    asm volatile("ld.global.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(address));
    return v;
}

__device__ __forceinline__ uint4 load_noalloc_u4_pipe(const void* address) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address));
    return v;
}

__device__ __forceinline__ uint4 load_nc_u4_pipe(const void* address) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address));
    return v;
}

__device__ __forceinline__ uint4 load_cg_u4_pipe(const void* address) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address));
    return v;
}

__device__ __forceinline__ float4 load_cg_f4_pipe(const void* address) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(address));
    return v;
}

__device__ __forceinline__ std::uint32_t load_cg_u32(const void* address) {
    std::uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ void store_noalloc_u4(void* address, uint4 v) {
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
                 ::"l"(address), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void store_cs_u4(void* address, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 ::"l"(address), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ float4 load_f4_pipe(const void* address) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(address));
    return v;
}

__device__ __forceinline__ std::int32_t load_i32_pipe(const void* address) {
    std::int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(address));
    return v;
}

__device__ __forceinline__ std::int32_t load_i32(const void* address) {
    std::int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ uint4 load_cs_u4(const void* address) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 load_noalloc_u4(const void* address) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ float load_cg_f32(const void* address) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(address) : "memory");
    return v;
}

// Pipelined L2-cached global load for use strictly AFTER an acquire barrier with a
// memory clobber (allows NVCC to issue 8-16 L2 loads in flight concurrently).
__device__ __forceinline__ float load_cg_f32_pipe(const void* address) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(address));
    return v;
}

__device__ __forceinline__ uint4 load_nc_u4(const void* address) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

__device__ __forceinline__ void store_cs_u2(void* address, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" ::"l"(address), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void store_cs_u32(void* address, std::uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(address), "r"(v) : "memory");
}

__device__ __forceinline__ void store_u2(void* address, uint2 v) {
    *reinterpret_cast<uint2*>(address) = v;
}

__device__ __forceinline__ void store_u4(void* address, uint4 v) {
    *reinterpret_cast<uint4*>(address) = v;
}

__device__ __forceinline__ uint4 pack_bf16_8(const float (&x)[8]) {
    return make_uint4(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]), pack_bf16(x[4], x[5]), pack_bf16(x[6], x[7]));
}

__device__ __forceinline__ void unpack_bf16_8(uint4 v, float (&x)[8]) {
    x[0] = lo_bf16(v.x);
    x[1] = hi_bf16(v.x);
    x[2] = lo_bf16(v.y);
    x[3] = hi_bf16(v.y);
    x[4] = lo_bf16(v.z);
    x[5] = hi_bf16(v.z);
    x[6] = lo_bf16(v.w);
    x[7] = hi_bf16(v.w);
}

__device__ __forceinline__ uint4 load_cg_u4(const void* address) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(address)
                 : "memory");
    return v;
}

template <class WeightT>
__device__ __forceinline__ void load_weight_8(const void* base, int dim, float (&w)[8]) {
    if constexpr (sizeof(WeightT) == 2) {
        unpack_bf16_8(load_nc_u4(static_cast<const Bf16Bits*>(base) + dim), w);
    } else {
        const float4 f0 = load_nc_f4(static_cast<const float*>(base) + dim);
        const float4 f1 = load_nc_f4(static_cast<const float*>(base) + dim + 4);
        w[0] = f0.x;
        w[1] = f0.y;
        w[2] = f0.z;
        w[3] = f0.w;
        w[4] = f1.x;
        w[5] = f1.y;
        w[6] = f1.z;
        w[7] = f1.w;
    }
}

template <class InputT>
__device__ __forceinline__ void load_x_8(const void* base, std::size_t row, int dim, float (&y)[8]) {
    const std::size_t idx = row * kHidden + static_cast<std::size_t>(dim);
    if constexpr (sizeof(InputT) == 2) {
        unpack_bf16_8(load_nc_u4(static_cast<const Bf16Bits*>(base) + idx), y);
    } else {
        const float4 f0 = load_f4(static_cast<const float*>(base) + idx);
        const float4 f1 = load_f4(static_cast<const float*>(base) + idx + 4);
        y[0] = round_bf16(f0.x);
        y[1] = round_bf16(f0.y);
        y[2] = round_bf16(f0.z);
        y[3] = round_bf16(f0.w);
        y[4] = round_bf16(f1.x);
        y[5] = round_bf16(f1.y);
        y[6] = round_bf16(f1.z);
        y[7] = round_bf16(f1.w);
    }
}

__device__ __forceinline__ void load_residual_8(const Bf16Bits* row_base, int dim, float (&r)[kStreams][8]) {
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        unpack_bf16_8(load_nc_u4(row_base + static_cast<std::size_t>(j) * kHidden + dim), r[j]);
    }
}

__device__ __forceinline__ void store_residual_8(Bf16Bits* row_base, int dim, const float (&r)[kStreams][8]) {
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        store_u4(row_base + static_cast<std::size_t>(j) * kHidden + dim, pack_bf16_8(r[j]));
    }
}

__device__ __forceinline__ void store_residual_8_cs(Bf16Bits* row_base, int dim, const float (&r)[kStreams][8]) {
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        store_cs_u4(row_base + static_cast<std::size_t>(j) * kHidden + dim, pack_bf16_8(r[j]));
    }
}

template <class WeightT>
__device__ __forceinline__ void load_weight_8_pipe(const void* base, int dim, float (&w)[8]) {
    if constexpr (sizeof(WeightT) == 2) {
        unpack_bf16_8(load_nc_u4_pipe(static_cast<const Bf16Bits*>(base) + dim), w);
    } else {
        const float4 f0 = load_f4_pipe(static_cast<const float*>(base) + dim);
        const float4 f1 = load_f4_pipe(static_cast<const float*>(base) + dim + 4);
        w[0] = f0.x;
        w[1] = f0.y;
        w[2] = f0.z;
        w[3] = f0.w;
        w[4] = f1.x;
        w[5] = f1.y;
        w[6] = f1.z;
        w[7] = f1.w;
    }
}

template <class InputT>
__device__ __forceinline__ void load_x_8_noalloc_pipe(const void* base, std::size_t row, int dim, float (&y)[8]) {
    const std::size_t idx = row * kHidden + static_cast<std::size_t>(dim);
    if constexpr (sizeof(InputT) == 2) {
        unpack_bf16_8(load_noalloc_u4_pipe(static_cast<const Bf16Bits*>(base) + idx), y);
    } else {
        const float4 f0 = load_f4_noalloc_pipe(static_cast<const float*>(base) + idx);
        const float4 f1 = load_f4_noalloc_pipe(static_cast<const float*>(base) + idx + 4);
        y[0] = round_bf16(f0.x);
        y[1] = round_bf16(f0.y);
        y[2] = round_bf16(f0.z);
        y[3] = round_bf16(f0.w);
        y[4] = round_bf16(f1.x);
        y[5] = round_bf16(f1.y);
        y[6] = round_bf16(f1.z);
        y[7] = round_bf16(f1.w);
    }
}

__device__ __forceinline__ void load_residual_8_noalloc_pipe(const Bf16Bits* row_base, int dim,
                                                             float (&r)[kStreams][8]) {
    const uint4 v0 = load_noalloc_u4_pipe(row_base + dim);
    const uint4 v1 = load_noalloc_u4_pipe(row_base + static_cast<std::size_t>(1) * kHidden + dim);
    const uint4 v2 = load_noalloc_u4_pipe(row_base + static_cast<std::size_t>(2) * kHidden + dim);
    const uint4 v3 = load_noalloc_u4_pipe(row_base + static_cast<std::size_t>(3) * kHidden + dim);
    unpack_bf16_8(v0, r[0]);
    unpack_bf16_8(v1, r[1]);
    unpack_bf16_8(v2, r[2]);
    unpack_bf16_8(v3, r[3]);
}

// Precompute R_base[k][d] = sum_j comb[j][k] * R_old[j][d] (independent of y, hides inside NVLink RTT).
__device__ __forceinline__ void hc_post_res_8(const float (&r_in)[kStreams][8],
                                              const float (&comb)[kStreams][kStreams],
                                              float (&r_base)[kStreams][8]) {
#pragma unroll
    for (int k = 0; k < kStreams; ++k) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            float acc = __fmul_rn(comb[0][k], r_in[0][d]);
            acc = __fmaf_rn(comb[1][k], r_in[1][d], acc);
            acc = __fmaf_rn(comb[2][k], r_in[2][d], acc);
            acc = __fmaf_rn(comb[3][k], r_in[3][d], acc);
            r_base[k][d] = acc;
        }
    }
}

__device__ __forceinline__ void hc_post_finish_8(const float (&y)[8], const float (&r_base)[kStreams][8],
                                                 const float (&post)[kStreams], float (&r_out)[kStreams][8]) {
#pragma unroll
    for (int k = 0; k < kStreams; ++k) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            r_out[k][d] = round_bf16(__fmaf_rn(post[k], y[d], r_base[k][d]));
        }
    }
}

__device__ __forceinline__ void hc_post_8(const float (&y)[8], const float (&r_in)[kStreams][8],
                                          const float (&post)[kStreams], const float (&comb)[kStreams][kStreams],
                                          float (&r_out)[kStreams][8]) {
#pragma unroll
    for (int k = 0; k < kStreams; ++k) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            float acc = __fmul_rn(comb[0][k], r_in[0][d]);
            acc = __fmaf_rn(comb[1][k], r_in[1][d], acc);
            acc = __fmaf_rn(comb[2][k], r_in[2][d], acc);
            acc = __fmaf_rn(comb[3][k], r_in[3][d], acc);
            r_out[k][d] = round_bf16(__fmaf_rn(post[k], y[d], acc));
        }
    }
}

__device__ __forceinline__ void hc_pre_8(const float (&r)[kStreams][8], const float (&pre)[kStreams], float (&x)[8]) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        float acc = __fmul_rn(pre[0], r[0][d]);
#pragma unroll
        for (int j = 1; j < kStreams; ++j) {
            acc = __fmaf_rn(pre[j], r[j][d], acc);
        }
        x[d] = round_bf16(acc);
    }
}

__device__ __forceinline__ uint4 stream_mean_8(const float (&r)[kStreams][8]) {
    float m[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        const float sum = __fadd_rn(__fadd_rn(r[0][d], r[1][d]), __fadd_rn(r[2][d], r[3][d]));
        m[d] = __fmul_rn(sum, 0.25f);
    }
    return pack_bf16_8(m);
}

// Canonical ascending-expert ordering over K slots (K in {3, 6}) with negative-ID masking.
// Valid slot j (topk_ids[j] >= 0) encodes nibble j; masked slot (topk_ids[j] < 0) encodes 0xf.
template <int K>
__device__ __forceinline__ std::uint32_t combine_row_order_masked(const std::int32_t* idx) {
    static_assert(K == 3 || K == 6);
    int key[K];
    int order[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const int id = load_i32_pipe(idx + j);
        if (id < 0) {
            key[j] = 0x7fffffff;
            order[j] = 0xf;
        } else {
            key[j] = id;
            order[j] = j;
        }
    }
#pragma unroll
    for (int pass = 0; pass < K; ++pass) {
#pragma unroll
        for (int i = pass & 1; i + 1 < K; i += 2) {
            if (key[i] > key[i + 1]) {
                const int tk = key[i];
                key[i] = key[i + 1];
                key[i + 1] = tk;
                const int to = order[i];
                order[i] = order[i + 1];
                order[i + 1] = to;
            }
        }
    }
    std::uint32_t word = 0u;
#pragma unroll
    for (int i = 0; i < K; ++i) {
        word |= static_cast<std::uint32_t>(order[i]) << (4 * i);
    }
    return word;
}

// Fused MoE slot combine -> BF16 uint4 (8 dims/lane) for mHC Oneshot & Exchange prologues.
// Issues all K slot pairs + optional shared_out loads up front via non-volatile pipelined
// L1::no_allocate loads (strictly after pdl_wait()) for maximum memory-level parallelism,
// then sums in canonical ascending-expert FP32 order before BF16 rounding.
template <int K, bool SplitRegs = false>
__device__ __forceinline__ uint4 combine_slots_to_bf16_u4(
    const MhcCombineParams& c,
    std::size_t row,
    int dim,
    std::uint32_t order) {
    static_assert(K == 3 || K == 6);
    const std::size_t row_slot_base = row * static_cast<std::size_t>(K);
    const bool has_shared = (c.shared_out != nullptr);
    const std::size_t sh_off = row * kHidden + static_cast<std::size_t>(dim);

    if (c.slots_is_bf16) {
        uint4 raw[K];
#pragma unroll
        for (int i = 0; i < K; ++i) {
            const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
            if (j < K) {
                const Bf16Bits* slot_ptr = c.slots_bf16 + (row_slot_base + static_cast<std::size_t>(j)) * kHidden + dim;
                raw[i] = load_noalloc_u4_pipe(slot_ptr);
            } else {
                raw[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        float sh[8];
        if (has_shared) {
            if (c.shared_is_f32) {
                const float* sp = static_cast<const float*>(c.shared_out) + sh_off;
                const float4 a = load_f4_noalloc_pipe(sp);
                const float4 b = load_f4_noalloc_pipe(sp + 4);
                sh[0] = a.x;
                sh[1] = a.y;
                sh[2] = a.z;
                sh[3] = a.w;
                sh[4] = b.x;
                sh[5] = b.y;
                sh[6] = b.z;
                sh[7] = b.w;
            } else {
                unpack_bf16_8(load_noalloc_u4_pipe(static_cast<const Bf16Bits*>(c.shared_out) + sh_off), sh);
            }
        }
        float sum[8];
        unpack_bf16_8(raw[0], sum);
#pragma unroll
        for (int i = 1; i < K; ++i) {
            float tmp[8];
            unpack_bf16_8(raw[i], tmp);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                sum[d] = __fadd_rn(sum[d], tmp[d]);
            }
        }
        if (has_shared) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                sum[d] = __fadd_rn(sum[d], sh[d]);
            }
        }
        return pack_bf16_8(sum);
    }

    if constexpr (!SplitRegs) {
        float4 p0[K];
        float4 p1[K];
#pragma unroll
        for (int i = 0; i < K; ++i) {
            const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
            if (j < K) {
                const float* slot_ptr = c.slots_fp32 + (row_slot_base + static_cast<std::size_t>(j)) * kHidden + dim;
                p0[i] = load_f4_noalloc_pipe(slot_ptr);
                p1[i] = load_f4_noalloc_pipe(slot_ptr + 4);
            } else {
                p0[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                p1[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        float sh[8];
        if (has_shared) {
            if (c.shared_is_f32) {
                const float* sp = static_cast<const float*>(c.shared_out) + sh_off;
                const float4 a = load_f4_noalloc_pipe(sp);
                const float4 b = load_f4_noalloc_pipe(sp + 4);
                sh[0] = a.x;
                sh[1] = a.y;
                sh[2] = a.z;
                sh[3] = a.w;
                sh[4] = b.x;
                sh[5] = b.y;
                sh[6] = b.z;
                sh[7] = b.w;
            } else {
                unpack_bf16_8(load_noalloc_u4_pipe(static_cast<const Bf16Bits*>(c.shared_out) + sh_off), sh);
            }
        }

        float sum[8] = {p0[0].x, p0[0].y, p0[0].z, p0[0].w, p1[0].x, p1[0].y, p1[0].z, p1[0].w};
#pragma unroll
        for (int i = 1; i < K; ++i) {
            sum[0] = __fadd_rn(sum[0], p0[i].x);
            sum[1] = __fadd_rn(sum[1], p0[i].y);
            sum[2] = __fadd_rn(sum[2], p0[i].z);
            sum[3] = __fadd_rn(sum[3], p0[i].w);
            sum[4] = __fadd_rn(sum[4], p1[i].x);
            sum[5] = __fadd_rn(sum[5], p1[i].y);
            sum[6] = __fadd_rn(sum[6], p1[i].z);
            sum[7] = __fadd_rn(sum[7], p1[i].w);
        }
        if (has_shared) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                sum[d] = __fadd_rn(sum[d], sh[d]);
            }
        }
        return pack_bf16_8(sum);
    }

    uint4 sh_bf16{};
    float4 sh_f0{}, sh_f1{};
    if (has_shared) {
        if (c.shared_is_f32) {
            const float* sp = static_cast<const float*>(c.shared_out) + sh_off;
            sh_f0 = load_f4_noalloc_pipe(sp);
            sh_f1 = load_f4_noalloc_pipe(sp + 4);
        } else {
            sh_bf16 = load_noalloc_u4_pipe(static_cast<const Bf16Bits*>(c.shared_out) + sh_off);
        }
    }

    // Half 0 (dims 0..3): issue all K float4 HBM loads concurrently, then accumulate in canonical order.
    float4 p0[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
        if (j < K) {
            const float* slot_ptr = c.slots_fp32 + (row_slot_base + static_cast<std::size_t>(j)) * kHidden + dim;
            p0[i] = load_f4_noalloc_pipe(slot_ptr);
        } else {
            p0[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    float s0 = p0[0].x, s1 = p0[0].y, s2 = p0[0].z, s3 = p0[0].w;
#pragma unroll
    for (int i = 1; i < K; ++i) {
        s0 = __fadd_rn(s0, p0[i].x);
        s1 = __fadd_rn(s1, p0[i].y);
        s2 = __fadd_rn(s2, p0[i].z);
        s3 = __fadd_rn(s3, p0[i].w);
    }
    if (has_shared) {
        if (c.shared_is_f32) {
            s0 = __fadd_rn(s0, sh_f0.x);
            s1 = __fadd_rn(s1, sh_f0.y);
            s2 = __fadd_rn(s2, sh_f0.z);
            s3 = __fadd_rn(s3, sh_f0.w);
        } else {
            s0 = __fadd_rn(s0, lo_bf16(sh_bf16.x));
            s1 = __fadd_rn(s1, hi_bf16(sh_bf16.x));
            s2 = __fadd_rn(s2, lo_bf16(sh_bf16.y));
            s3 = __fadd_rn(s3, hi_bf16(sh_bf16.y));
        }
    }
    const std::uint32_t out_x = pack_bf16(s0, s1);
    const std::uint32_t out_y = pack_bf16(s2, s3);

    // Half 1 (dims 4..7): issue all K float4 HBM loads concurrently, then accumulate in canonical order.
    float4 p1[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        const int j = static_cast<int>((order >> (4 * i)) & 0xfu);
        if (j < K) {
            const float* slot_ptr = c.slots_fp32 + (row_slot_base + static_cast<std::size_t>(j)) * kHidden + dim + 4;
            p1[i] = load_f4_noalloc_pipe(slot_ptr);
        } else {
            p1[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    float s4 = p1[0].x, s5 = p1[0].y, s6 = p1[0].z, s7 = p1[0].w;
#pragma unroll
    for (int i = 1; i < K; ++i) {
        s4 = __fadd_rn(s4, p1[i].x);
        s5 = __fadd_rn(s5, p1[i].y);
        s6 = __fadd_rn(s6, p1[i].z);
        s7 = __fadd_rn(s7, p1[i].w);
    }
    if (has_shared) {
        if (c.shared_is_f32) {
            s4 = __fadd_rn(s4, sh_f1.x);
            s5 = __fadd_rn(s5, sh_f1.y);
            s6 = __fadd_rn(s6, sh_f1.z);
            s7 = __fadd_rn(s7, sh_f1.w);
        } else {
            s4 = __fadd_rn(s4, lo_bf16(sh_bf16.z));
            s5 = __fadd_rn(s5, hi_bf16(sh_bf16.z));
            s6 = __fadd_rn(s6, lo_bf16(sh_bf16.w));
            s7 = __fadd_rn(s7, hi_bf16(sh_bf16.w));
        }
    }
    return make_uint4(out_x, out_y, pack_bf16(s4, s5), pack_bf16(s6, s7));
}

__device__ __forceinline__ float sq_sum_8(const float (&x)[8]) {
    const float a = __fadd_rn(__fadd_rn(__fmul_rn(x[0], x[0]), __fmul_rn(x[1], x[1])),
                              __fadd_rn(__fmul_rn(x[2], x[2]), __fmul_rn(x[3], x[3])));
    const float b = __fadd_rn(__fadd_rn(__fmul_rn(x[4], x[4]), __fmul_rn(x[5], x[5])),
                              __fadd_rn(__fmul_rn(x[6], x[6]), __fmul_rn(x[7], x[7])));
    return __fadd_rn(a, b);
}

__device__ __forceinline__ void rms_norm_8(const float (&x)[8], const float (&w)[8], float rstd, float (&out)[8]) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        out[d] = round_bf16(__fmul_rn(w[d], __fmul_rn(x[d], rstd)));
    }
}

// ============================================================================
// Fused 1x128 FP32-scale FP8 E4M3 Activation Quantization Epilogue
// ============================================================================
// Bit-exact with attn_proj::fp8_quant_act_128[_mid_t]_kernel:
//   scale = fmaxf(amax_128, 1e-10f) * (1.0f / 448.0f)
//   inv_scale = 1.0f / scale
//   fp8_out[row, dim..dim+7] = cvt.rn.satfinite.e4m3x2.f32(normed[d] * inv_scale)
//   fp8_scale_out[(dim >> 7) * t_aligned + row] = __float_as_uint(scale)

__device__ __forceinline__ std::uint16_t mhc_cvt_f32x2_to_e4m3x2(float lo, float hi) {
    std::uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ std::uint32_t mhc_cvt_f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
    const std::uint16_t p0 = mhc_cvt_f32x2_to_e4m3x2(v0, v1);
    const std::uint16_t p1 = mhc_cvt_f32x2_to_e4m3x2(v2, v3);
    return static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16);
}

// 8-dim/lane variant: 16 consecutive lanes (half-warp) = 128 contiguous dims.
template <bool StreamStore = false>
__device__ __forceinline__ void quant_store_fp8_128_8(const float (&v)[8], std::uint8_t* fp8_out,
                                                      std::uint32_t* fp8_scale_out, std::size_t row, int dim,
                                                      std::uint32_t t_aligned) {
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    // XOR offsets 8, 4, 2, 1 strictly partition [0..15] and [16..31] without crossing half-warps.
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 1));

    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    float inv_scale;
    asm("rcp.rn.f32 %0, %1;" : "=f"(inv_scale) : "f"(scale));
    uint2 packed;
    packed.x = mhc_cvt_f32x4_to_e4m3x4(v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale);
    packed.y = mhc_cvt_f32x4_to_e4m3x4(v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale);
    if constexpr (StreamStore) {
        store_cs_u2(fp8_out + row * kHidden + dim, packed);
    } else {
        *reinterpret_cast<uint2*>(fp8_out + row * kHidden + dim) = packed;
    }
    if ((threadIdx.x & 15u) == 0u) {
        const std::size_t chunk = static_cast<std::size_t>(dim >> 7);
        std::uint32_t* sc_ptr = fp8_scale_out + chunk * static_cast<std::size_t>(t_aligned) + row;
        if constexpr (StreamStore) {
            store_cs_u32(sc_ptr, __float_as_uint(scale));
        } else {
            *sc_ptr = __float_as_uint(scale);
        }
    }
}

// 4-dim/lane variant: 32 consecutive lanes (full warp) = 128 contiguous dims.
__device__ __forceinline__ void quant_store_fp8_128_4(const float (&v)[4], std::uint8_t* fp8_out,
                                                      std::uint32_t* fp8_scale_out, std::size_t row, int dim,
                                                      std::uint32_t t_aligned) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, 1));

    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    float inv_scale;
    asm("rcp.rn.f32 %0, %1;" : "=f"(inv_scale) : "f"(scale));
    const std::uint32_t packed =
        mhc_cvt_f32x4_to_e4m3x4(v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale);
    *reinterpret_cast<std::uint32_t*>(fp8_out + row * kHidden + dim) = packed;
    if ((threadIdx.x & 31u) == 0u) {
        const std::size_t chunk = static_cast<std::size_t>(dim >> 7);
        fp8_scale_out[chunk * static_cast<std::size_t>(t_aligned) + row] = __float_as_uint(scale);
    }
}

// Optionally write reduced y row slice (used at Stage-1 -> Stage-2 cut boundary so Stage 2 skips a duplicate AR).
__device__ __forceinline__ int resolve_reduced_y_dst(const MhcPostPreParams& p, std::size_t gr) {
    if (p.reduced_y_out == nullptr) return -1;
    if (p.reduced_y_row_map != nullptr) {
        return __ldg(p.reduced_y_row_map + gr);
    }
    const std::uint32_t r = static_cast<std::uint32_t>(gr);
    if (r >= p.reduced_y_begin && r < p.reduced_y_end) {
        return static_cast<int>(r - p.reduced_y_begin);
    }
    return -1;
}

__device__ __forceinline__ void maybe_store_reduced_y_u4(
    const MhcPostPreParams& p, std::size_t gr, int dim, uint4 y_u4) {
    const int dst = resolve_reduced_y_dst(p, gr);
    if (dst >= 0) {
        store_cs_u4(p.reduced_y_out + static_cast<std::size_t>(dst) * kHidden + dim, y_u4);
    }
}

__device__ __forceinline__ void maybe_store_reduced_y_f8(
    const MhcPostPreParams& p, std::size_t gr, int dim, const float (&y)[8]) {
    const int dst = resolve_reduced_y_dst(p, gr);
    if (dst >= 0) {
        store_cs_u4(p.reduced_y_out + static_cast<std::size_t>(dst) * kHidden + dim, pack_bf16_8(y));
    }
}

__device__ __forceinline__ void maybe_store_reduced_y_f4(
    const MhcPostPreParams& p, std::size_t gr, int dim, const float (&y)[4]) {
    const int dst = resolve_reduced_y_dst(p, gr);
    if (dst >= 0) {
        store_u2(p.reduced_y_out + static_cast<std::size_t>(dst) * kHidden + dim, pack_bf16_4(y));
    }
}

// Zero padding rows [rows, t_aligned) in transposed [40, t_aligned] scale table (called by CTA 0).
__device__ __forceinline__ void zero_fp8_scale_tail(std::uint32_t* fp8_scale_out, std::uint32_t rows,
                                                    std::uint32_t t_aligned) {
    if (fp8_scale_out == nullptr || t_aligned <= rows) return;
    const std::uint32_t pad = t_aligned - rows;
    const std::uint32_t total = static_cast<std::uint32_t>(kHidden / 128) * pad;
    for (std::uint32_t i = threadIdx.x; i < total; i += blockDim.x) {
        const std::uint32_t ch = i / pad;
        const std::uint32_t tok = rows + (i - ch * pad);
        fp8_scale_out[static_cast<std::size_t>(ch) * static_cast<std::size_t>(t_aligned) + tok] = 0u;
    }
}

// ============================================================================
// Fused Per-Token FP32-scale FP8 E4M3 Activation Quantization Epilogue
// ============================================================================
// Bit-exact with fp4_moe_high_t::quant_x_fp8_row_640:
//   x_scale[row] = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 0.0f
//   inv = (row_amax > 0.0f) ? (448.0f / row_amax) : 0.0f
//   fp8_tok_out[row, dim..dim+7] = cvt.rn.satfinite.e4m3x2.f32(__fmul_rn(normed[d], inv))

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 16));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 8));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

__device__ __forceinline__ float amax_8(const float (&v)[8]) {
    return fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
}

__device__ __forceinline__ float amax_4(const float (&v)[4]) {
    return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
}

template <bool StreamStore = false>
__device__ __forceinline__ void quant_store_fp8_tok_8(const float (&v)[8], float row_amax,
                                                      std::uint8_t* fp8_tok_out, std::size_t row, int dim) {
    uint2 packed = make_uint2(0u, 0u);
    if (row_amax > 0.0f) {
        const float inv = 448.0f / row_amax;
        packed.x = mhc_cvt_f32x4_to_e4m3x4(
            __fmul_rn(v[0], inv), __fmul_rn(v[1], inv), __fmul_rn(v[2], inv), __fmul_rn(v[3], inv));
        packed.y = mhc_cvt_f32x4_to_e4m3x4(
            __fmul_rn(v[4], inv), __fmul_rn(v[5], inv), __fmul_rn(v[6], inv), __fmul_rn(v[7], inv));
    }
    if constexpr (StreamStore) {
        store_cs_u2(fp8_tok_out + row * kHidden + dim, packed);
    } else {
        *reinterpret_cast<uint2*>(fp8_tok_out + row * kHidden + dim) = packed;
    }
}

__device__ __forceinline__ void quant_store_fp8_tok_4(const float (&v)[4], float row_amax,
                                                      std::uint8_t* fp8_tok_out, std::size_t row, int dim) {
    std::uint32_t packed = 0u;
    if (row_amax > 0.0f) {
        const float inv = 448.0f / row_amax;
        packed = mhc_cvt_f32x4_to_e4m3x4(
            __fmul_rn(v[0], inv), __fmul_rn(v[1], inv), __fmul_rn(v[2], inv), __fmul_rn(v[3], inv));
    }
    *reinterpret_cast<std::uint32_t*>(fp8_tok_out + row * kHidden + dim) = packed;
}

__device__ __forceinline__ void load_engram_qk_8(const MhcPostPreParams& p, int stream_idx, int dim, float (&qk)[8]) {
    const std::size_t off = static_cast<std::size_t>(stream_idx) * kHidden + dim;
    if (p.engram_weight != nullptr) {
        const float4 f0 = load_nc_f4(p.engram_weight + off);
        const float4 f1 = load_nc_f4(p.engram_weight + off + 4);
        qk[0] = f0.x;
        qk[1] = f0.y;
        qk[2] = f0.z;
        qk[3] = f0.w;
        qk[4] = f1.x;
        qk[5] = f1.y;
        qk[6] = f1.z;
        qk[7] = f1.w;
    } else {
        float qw[8], kw[8];
        unpack_bf16_8(load_nc_u4(p.engram_q_weight + off), qw);
        unpack_bf16_8(load_nc_u4(p.engram_k_weight + off), kw);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            qk[d] = __fmul_rn(qw[d], kw[d]);
        }
    }
}

template <class Params>
__device__ __forceinline__ void load_row_mix_coeffs_pipe(const Params& p, std::size_t row,
                                                         float (&post_c)[kStreams], float (&comb_c)[kStreams][kStreams],
                                                         float (&pre_c)[kStreams]) {
    const float4 post4 = load_cg_f4_pipe(p.post_mix_in + row * kStreams);
    post_c[0] = post4.x;
    post_c[1] = post4.y;
    post_c[2] = post4.z;
    post_c[3] = post4.w;
    const float* res_ptr = p.res_mix_in + row * 16;
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        const float4 r4 = load_cg_f4_pipe(res_ptr + j * 4);
        comb_c[j][0] = r4.x;
        comb_c[j][1] = r4.y;
        comb_c[j][2] = r4.z;
        comb_c[j][3] = r4.w;
    }
    if (p.pre_mix_in != nullptr) {
        const float4 pre4 = load_cg_f4_pipe(p.pre_mix_in + row * kStreams);
        pre_c[0] = pre4.x;
        pre_c[1] = pre4.y;
        pre_c[2] = pre4.z;
        pre_c[3] = pre4.w;
    } else {
        pre_c[0] = 1.0f;
        pre_c[1] = 0.0f;
        pre_c[2] = 0.0f;
        pre_c[3] = 0.0f;
    }
}

template <class Params>
__device__ __forceinline__ void load_row_mix_coeffs(const Params& p, std::size_t row,
                                                    float (&post_c)[kStreams], float (&comb_c)[kStreams][kStreams],
                                                    float (&pre_c)[kStreams]) {
    const float4 post4 = load_f4(p.post_mix_in + row * kStreams);
    post_c[0] = post4.x;
    post_c[1] = post4.y;
    post_c[2] = post4.z;
    post_c[3] = post4.w;
    const float* res_ptr = p.res_mix_in + row * 16;
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        const float4 r4 = load_f4(res_ptr + j * 4);
        comb_c[j][0] = r4.x;
        comb_c[j][1] = r4.y;
        comb_c[j][2] = r4.z;
        comb_c[j][3] = r4.w;
    }
    if (p.pre_mix_in != nullptr) {
        const float4 pre4 = load_f4(p.pre_mix_in + row * kStreams);
        pre_c[0] = pre4.x;
        pre_c[1] = pre4.y;
        pre_c[2] = pre4.z;
        pre_c[3] = pre4.w;
    } else {
        pre_c[0] = 1.0f;
        pre_c[1] = 0.0f;
        pre_c[2] = 0.0f;
        pre_c[3] = 0.0f;
    }
}

template <class WeightT>
__device__ __forceinline__ void load_weight_4(const void* base, int dim, float (&w)[4]) {
    if constexpr (sizeof(WeightT) == 2) {
        unpack_bf16_4(load_nc_u2(static_cast<const Bf16Bits*>(base) + dim), w);
    } else {
        const float4 f = load_nc_f4(static_cast<const float*>(base) + dim);
        w[0] = f.x;
        w[1] = f.y;
        w[2] = f.z;
        w[3] = f.w;
    }
}

template <class InputT>
__device__ __forceinline__ void load_x_4(const void* base, std::size_t row, int dim, float (&y)[4]) {
    const std::size_t idx = row * kHidden + static_cast<std::size_t>(dim);
    if constexpr (sizeof(InputT) == 2) {
        unpack_bf16_4(load_nc_u2(static_cast<const Bf16Bits*>(base) + idx), y);
    } else {
        const float4 f = load_f4(static_cast<const float*>(base) + idx);
        y[0] = round_bf16(f.x);
        y[1] = round_bf16(f.y);
        y[2] = round_bf16(f.z);
        y[3] = round_bf16(f.w);
    }
}

// ------------------------------------------------------------ warp reductions

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, offset));
    }
    return v;
}

template <int Half>
__device__ __forceinline__ void transpose_level(float (&v)[32], int lane) {
    const std::uint32_t upper = (lane & Half) != 0 ? 0xffffffffu : 0u;
#pragma unroll
    for (int i = 0; i < Half; ++i) {
        const std::uint32_t low = __float_as_uint(v[i]);
        const std::uint32_t high = __float_as_uint(v[i + Half]);
        const float send = __uint_as_float((low & upper) | (high & ~upper));
        const float keep = __uint_as_float((high & upper) | (low & ~upper));
        v[i] = __fadd_rn(keep, __shfl_xor_sync(kFullMask, send, Half));
    }
    if constexpr (Half > 1) transpose_level<Half / 2>(v, lane);
}

// Lane l receives the sum across all 32 lanes of values[l] (for l < N <= 32).
template <int N>
__device__ __forceinline__ float warp_transpose_sum(const float (&values)[N]) {
    static_assert(N <= 32);
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = i < N ? values[i] : 0.0f;
    }
    transpose_level<16>(v, threadIdx.x & 31);
    return v[0];
}

// ------------------------------------------------------------ mHC math

__device__ __forceinline__ float fast_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float mhc_sigmoid(float x) {
    return fast_rcp(__fadd_rn(1.0f, __expf(-x)));
}

// Loads 4 streams x 4 dims of BF16 residual for one row.
__device__ __forceinline__ void load_residual_4(const Bf16Bits* row_base, int dim, float (&r)[kStreams][4]) {
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        unpack_bf16_4(load_nc_u2(row_base + static_cast<std::size_t>(j) * kHidden + dim), r[j]);
    }
}

__device__ __forceinline__ void store_residual_4(Bf16Bits* row_base, int dim, const float (&r)[kStreams][4]) {
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        store_u2(row_base + static_cast<std::size_t>(j) * kHidden + dim, pack_bf16_4(r[j]));
    }
}

// R_new[k][d] = bf16(post[k] * y[d] + sum_j comb[j][k] * R_old[j][d]).
__device__ __forceinline__ void hc_post_res_4(const float (&r_in)[kStreams][4],
                                              const float (&comb)[kStreams][kStreams],
                                              float (&r_base)[kStreams][4]) {
#pragma unroll
    for (int k = 0; k < kStreams; ++k) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            float acc = __fmul_rn(comb[0][k], r_in[0][d]);
            acc = __fmaf_rn(comb[1][k], r_in[1][d], acc);
            acc = __fmaf_rn(comb[2][k], r_in[2][d], acc);
            acc = __fmaf_rn(comb[3][k], r_in[3][d], acc);
            r_base[k][d] = acc;
        }
    }
}

__device__ __forceinline__ void hc_post_finish_4(const float (&y)[4], const float (&r_base)[kStreams][4],
                                                 const float (&post)[kStreams], float (&r_out)[kStreams][4]) {
#pragma unroll
    for (int k = 0; k < kStreams; ++k) {
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            r_out[k][d] = round_bf16(__fmaf_rn(post[k], y[d], r_base[k][d]));
        }
    }
}

__device__ __forceinline__ void hc_post_4(const float (&y)[4], const float (&r_in)[kStreams][4],
                                          const float (&post)[kStreams], const float (&comb)[kStreams][kStreams],
                                          float (&r_out)[kStreams][4]) {
    float r_base[kStreams][4];
    hc_post_res_4(r_in, comb, r_base);
    hc_post_finish_4(y, r_base, post, r_out);
}

// x[d] = bf16(sum_j pre[j] * r[j][d]).
__device__ __forceinline__ void hc_pre_4(const float (&r)[kStreams][4], const float (&pre)[kStreams], float (&x)[4]) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        float acc = __fmul_rn(pre[0], r[0][d]);
#pragma unroll
        for (int j = 1; j < kStreams; ++j) {
            acc = __fmaf_rn(pre[j], r[j][d], acc);
        }
        x[d] = round_bf16(acc);
    }
}

__device__ __forceinline__ uint2 stream_mean_4(const float (&r)[kStreams][4]) {
    float m[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const float sum = __fadd_rn(__fadd_rn(r[0][d], r[1][d]), __fadd_rn(r[2][d], r[3][d]));
        m[d] = __fmul_rn(sum, 0.25f);
    }
    return pack_bf16_4(m);
}

__device__ __forceinline__ float sq_sum_4(const float (&x)[4]) {
    return __fadd_rn(__fadd_rn(__fmul_rn(x[0], x[0]), __fmul_rn(x[1], x[1])),
                     __fadd_rn(__fmul_rn(x[2], x[2]), __fmul_rn(x[3], x[3])));
}

__device__ __forceinline__ void rms_norm_4(const float (&x)[4], const float (&w)[4], float rstd, float (&out)[4]) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        out[d] = round_bf16(__fmul_rn(w[d], __fmul_rn(x[d], rstd)));
    }
}

__device__ __forceinline__ void load_engram_qk_4(const MhcPostPreParams& p, int stream_idx, int dim, float (&qk)[4]) {
    const std::size_t off = static_cast<std::size_t>(stream_idx) * kHidden + dim;
    if (p.engram_weight != nullptr) {
        const float4 f = load_nc_f4(p.engram_weight + off);
        qk[0] = f.x;
        qk[1] = f.y;
        qk[2] = f.z;
        qk[3] = f.w;
    } else {
        float qw[4], kw[4];
        unpack_bf16_4(load_nc_u2(p.engram_q_weight + off), qw);
        unpack_bf16_4(load_nc_u2(p.engram_k_weight + off), kw);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            qk[d] = __fmul_rn(qw[d], kw[d]);
        }
    }
}

__device__ __forceinline__ float engram_gate_scalar(float hh, float kk, float dot, const MhcHyperParams& hp,
                                                    bool masked_zero) {
    if (masked_zero) return 0.0f;
    const float h_rstd = rsqrtf(__fdiv_rn(hh, static_cast<float>(kHidden)) + hp.rms_norm_eps);
    const float k_rstd = rsqrtf(__fdiv_rn(kk, static_cast<float>(kHidden)) + hp.rms_norm_eps);
    const float score = __fmul_rn(__fmul_rn(dot, __fmul_rn(h_rstd, k_rstd)), rsqrtf(static_cast<float>(kHidden)));
    const float mag = sqrtf(fmaxf(fabsf(score), hp.engram_clamp));
    const float gate_in = score < 0.0f ? -mag : mag;
    return mhc_sigmoid(gate_in);
}

// Finalize 24 raw dot products + square sum into next (pre, post, res_mix).
__device__ __forceinline__ void mixes_finalize(const float (&mixes)[kMix], float square_sum, float rms_numel,
                                               const float* scale, const float* base, const MhcHyperParams& hp,
                                               float* post_out, float* res_out, float* pre_out) {
    const float r = rsqrtf(__fdiv_rn(square_sum, rms_numel) + hp.rms_norm_eps);
    const float s0 = scale[0];
    const float s1 = scale[1];
    const float s2 = scale[2];
    const float hc_eps = hp.hc_eps;
    const float post_alpha = hp.hc_post_alpha;

#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        pre_out[j] = __fadd_rn(mhc_sigmoid(__fmaf_rn(__fmul_rn(mixes[j], r), s0, base[j])), hc_eps);
        post_out[j] =
            __fmul_rn(post_alpha, mhc_sigmoid(__fmaf_rn(__fmul_rn(mixes[kStreams + j], r), s1, base[kStreams + j])));
    }

    float c[kStreams][kStreams];
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
#pragma unroll
        for (int k = 0; k < kStreams; ++k) {
            const int m = 2 * kStreams + j * kStreams + k;
            c[j][k] = __fmaf_rn(__fmul_rn(mixes[m], r), s2, base[m]);
        }
    }

    // Initial row-wise softmax + hc_eps.
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        const float mx = fmaxf(fmaxf(c[j][0], c[j][1]), fmaxf(c[j][2], c[j][3]));
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < kStreams; ++k) {
            c[j][k] = __expf(c[j][k] - mx);
            sum = __fadd_rn(sum, c[j][k]);
        }
        const float inv = fast_rcp(sum);
#pragma unroll
        for (int k = 0; k < kStreams; ++k) {
            c[j][k] = __fadd_rn(__fmul_rn(c[j][k], inv), hc_eps);
        }
    }

    auto norm_rows = [&] {
        const float ir0 =
            fast_rcp(__fadd_rn(__fadd_rn(c[0][0], c[0][1]), __fadd_rn(__fadd_rn(c[0][2], c[0][3]), hc_eps)));
        const float ir1 =
            fast_rcp(__fadd_rn(__fadd_rn(c[1][0], c[1][1]), __fadd_rn(__fadd_rn(c[1][2], c[1][3]), hc_eps)));
        const float ir2 =
            fast_rcp(__fadd_rn(__fadd_rn(c[2][0], c[2][1]), __fadd_rn(__fadd_rn(c[2][2], c[2][3]), hc_eps)));
        const float ir3 =
            fast_rcp(__fadd_rn(__fadd_rn(c[3][0], c[3][1]), __fadd_rn(__fadd_rn(c[3][2], c[3][3]), hc_eps)));
#pragma unroll
        for (int k = 0; k < kStreams; ++k) {
            c[0][k] = __fmul_rn(c[0][k], ir0);
            c[1][k] = __fmul_rn(c[1][k], ir1);
            c[2][k] = __fmul_rn(c[2][k], ir2);
            c[3][k] = __fmul_rn(c[3][k], ir3);
        }
    };

    auto norm_cols = [&] {
        const float ic0 =
            fast_rcp(__fadd_rn(__fadd_rn(c[0][0], c[1][0]), __fadd_rn(__fadd_rn(c[2][0], c[3][0]), hc_eps)));
        const float ic1 =
            fast_rcp(__fadd_rn(__fadd_rn(c[0][1], c[1][1]), __fadd_rn(__fadd_rn(c[2][1], c[3][1]), hc_eps)));
        const float ic2 =
            fast_rcp(__fadd_rn(__fadd_rn(c[0][2], c[1][2]), __fadd_rn(__fadd_rn(c[2][2], c[3][2]), hc_eps)));
        const float ic3 =
            fast_rcp(__fadd_rn(__fadd_rn(c[0][3], c[1][3]), __fadd_rn(__fadd_rn(c[2][3], c[3][3]), hc_eps)));
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
            c[j][0] = __fmul_rn(c[j][0], ic0);
            c[j][1] = __fmul_rn(c[j][1], ic1);
            c[j][2] = __fmul_rn(c[j][2], ic2);
            c[j][3] = __fmul_rn(c[j][3], ic3);
        }
    };

    norm_cols();
    if (r >= 0.0f) {
        const int iters = hp.hc_sinkhorn_iters;
        if (iters == 20) {
#pragma unroll 4
            for (int iter = 1; iter < 20; ++iter) {
                norm_rows();
                norm_cols();
            }
        } else {
#pragma unroll 1
            for (int iter = 1; iter < iters; ++iter) {
                norm_rows();
                norm_cols();
            }
        }
    }

#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
        reinterpret_cast<float4*>(res_out)[j] = make_float4(c[j][0], c[j][1], c[j][2], c[j][3]);
    }
}

}  // namespace keel_deepseek_v41::mhc
