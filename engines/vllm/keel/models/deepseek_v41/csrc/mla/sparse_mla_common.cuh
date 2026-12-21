#pragma once

// Device components shared by the sparse MLA kernel families: record decode,
// fragment-order dimension maps, barriers and bulk copies, softmax helpers
// and the ctx epilogue (inverse RoPE + act_quant).

#include "common/kv_format.cuh"
#include "sparse_mla_keys.h"
#include "sparse_mla_wgmma.cuh"
#include "common/sm90_tma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace deepseek_v41::kernels::sm90a::sparse_mla {

__device__ __forceinline__ std::uint32_t live_rows(const SparseMlaInputs& in, std::uint32_t cap) {
    const std::uint32_t rows = in.device_rows ? *in.device_rows : in.row_count;
    return rows < cap ? rows : cap;
}

__device__ __forceinline__ std::uint32_t live_requests(const SparseMlaInputs& in) {
    if (in.device_requests == nullptr) return in.request_count;
    const std::uint32_t requests = *in.device_requests;
    return requests < in.request_count ? requests : in.request_count;
}


inline constexpr int kDim = kSparseMlaHeadDim;
inline constexpr int kTileKeys = 64;
inline constexpr int kRopeBegin = kDim - kSparseMlaRopeDim;
inline constexpr int kRopePairs = kSparseMlaRopeDim / 2;
inline constexpr float kLog2e = 1.4426950408889634f;
inline constexpr float kSoftmaxScale = 0.044194173824159216f;  // 512^-0.5
inline constexpr int kWarpgroup = 128;

using SwaFormat = state::cache::Mxfp8Row512;
using LongFormat = state::cache::Nvfp4Row512;
inline constexpr int kSwaDataBytes = static_cast<int>(SwaFormat::kDataBytes);    // 512
inline constexpr int kSwaScaleBytes = static_cast<int>(SwaFormat::kScaleBytes);  // 16
inline constexpr int kLongDataBytes = static_cast<int>(LongFormat::kDataBytes);  // 256
inline constexpr int kLongScaleBytes = static_cast<int>(LongFormat::kScaleBytes);  // 32

// ---------------------------------------------------------------------------
// Dimension orders.
//
// Keys-as-M fragments (swap-AB): K^T is never formed; each thread decodes
// its own A-fragment elements straight from the record. A thread (lane quad
// index t) of a warp owns, per 128-dim block u, the 32 dims [128u + 32t,
// +32): for SWA two 16-byte loads, for the long record one 16-byte load (4
// words of 8 channels). Within those 32 dims, k-step 8u + m (m < 8) takes
// dims 4m, 4m+1 as columns (2t, 2t+1) and 4m+2, 4m+3 as (2t+8, 2t+9). Q is
// stored in the same logical order so the dot product is unchanged.
HOST_DEVICE constexpr int fragment_dim(int k) {
    const int s = k / 16;
    const int col = k % 16;
    const int u = s / 8;
    const int m = s % 8;
    const int t = (col % 8) / 2;
    const int e = col % 2;
    const int hi = col / 8;
    return 128 * u + 32 * t + 4 * m + 2 * hi + e;
}

// Dims as M (O^T = V^T P^T): row 16i + g + 8h of m-tile mt in a warpgroup is
// dim 16 (8i + g) + 2 mt + h, so each thread holds 16 consecutive dims.
HOST_DEVICE constexpr int output_dim(int mtile, int row) {
    const int i = row / 16;
    const int g = row % 8;
    const int h = (row % 16) / 8;
    return 16 * (8 * i + g) + 2 * mtile + h;
}

// ---------------------------------------------------------------------------
// Scalar helpers.

__device__ __forceinline__ unsigned pack_half2(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ unsigned pack_bf162(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned selector) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(selector));
    return r;
}

__device__ __forceinline__ unsigned cvt_e4m3x2_f16x2(unsigned two_bytes) {
    unsigned r;
    const unsigned short v = static_cast<unsigned short>(two_bytes);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

__device__ __forceinline__ unsigned hmul2(unsigned a, unsigned b) {
    unsigned r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ unsigned bmul2(unsigned a, unsigned b) {
    unsigned r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// f16x2 holding E4M3 values (all normal or zero as halves) to bf16x2 scaled
// by 2^-112: the exponent and mantissa bits move down by 3, signs stay.
__device__ __forceinline__ unsigned f16x2_to_bf16x2_scaled(unsigned h) {
    return ((h >> 3) & 0x0fff0fffu) | (h & 0x80008000u);
}

// UE8M0 -> the multiplier of the decoded domain.
template <mma::Type T>
__device__ __forceinline__ unsigned swa_scale_pair(unsigned exponent) {
    if constexpr (T == mma::Type::f16) {
        const float s = __uint_as_float(exponent << 23);  // 2^(e-127); e = 0 maps to 0
        return pack_half2(s, s);
    } else {
        // bf16 path carries the 2^-112 of f16x2_to_bf16x2_scaled.
        const unsigned b = ((exponent + 112u) << 7) & 0x7f80u;
        return b | (b << 16);
    }
}

template <mma::Type T>
__device__ __forceinline__ unsigned swa_scale_pair2(unsigned e0, unsigned e1) {
    if constexpr (T == mma::Type::f16) {
        return pack_half2(__uint_as_float(e0 << 23), __uint_as_float(e1 << 23));
    } else {
        const unsigned b0 = ((e0 + 112u) << 7) & 0x7f80u;
        const unsigned b1 = ((e1 + 112u) << 7) & 0x7f80u;
        return b0 | (b1 << 16);
    }
}

// Two E4M3 bytes (low byte first) times a scale pair, in the MMA domain.
template <mma::Type T>
__device__ __forceinline__ unsigned decode_e4m3x2(unsigned two_bytes, unsigned scale) {
    const unsigned h = cvt_e4m3x2_f16x2(two_bytes);
    if constexpr (T == mma::Type::f16) {
        return hmul2(h, scale);
    } else {
        return bmul2(f16x2_to_bf16x2_scaled(h), scale);
    }
}

// UE8M0 scales as an f16x2 pair, branch-free: 2^(e - 127) in FP32 rounded
// to FP16 by the converter gives the exact power of two, an FP16 subnormal
// down to 2^-24, zero below and infinity above 2^15.
__device__ __forceinline__ unsigned ue8m0_f16x2(unsigned e_lo, unsigned e_hi) {
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(__uint_as_float(e_hi << 23)), "f"(__uint_as_float(e_lo << 23)));
    return r;
}

__device__ __forceinline__ unsigned ue8m0_f16x2(unsigned e) { return ue8m0_f16x2(e, e); }

// E4M3 scale byte as a half2 pair (exact: every E4M3 value is a normal half).
__device__ __forceinline__ unsigned e4m3_scale_half2(unsigned byte) {
    const unsigned h = cvt_e4m3x2_f16x2(byte & 0xffu);
    return (h & 0xffffu) | (h << 16);
}

__device__ __forceinline__ float e4m3_float(unsigned bits) {
    __nv_fp8_e4m3 v;
    v.__x = static_cast<__nv_fp8_storage_t>(bits);
    return static_cast<float>(v);
}

// ---------------------------------------------------------------------------
// Barriers and copies.

// Named and CTA-wide barriers in the non-aligned form. The roles of a
// warp-specialized kernel reach the same barrier from different code (the
// .aligned form, i.e. bar.sync and __syncthreads, requires one instruction
// for every participant), and a warp may arrive straight after a divergent
// spin; barrier.sync is defined for both. Converged warps take the same
// BAR.SYNC behind one uniform divergence test.
__device__ __forceinline__ void named_barrier(int id, int threads) {
    asm volatile("barrier.sync %0, %1;" :: "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void cta_barrier() { asm volatile("barrier.sync 0;" ::: "memory"); }

__device__ __forceinline__ void named_barrier_arrive(int id, int threads) {
    asm volatile("barrier.arrive %0, %1;" :: "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(std::uint64_t* barrier) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(shared_address(barrier)) : "memory");
}

__device__ __forceinline__ void bulk_load(void* destination, const void* source, std::uint32_t bytes,
                                          std::uint64_t* barrier) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(shared_address(destination)), "l"(source), "r"(bytes), "r"(shared_address(barrier))
        : "memory");
}

__device__ __forceinline__ void cp_async16(void* destination, const void* source) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(shared_address(destination)), "l"(source)
                 : "memory");
}

// One arrival on the barrier once this thread's prior cp.async complete.
__device__ __forceinline__ void cp_async_arrive(std::uint64_t* barrier) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(shared_address(barrier)) : "memory");
}

template <int Registers>
__device__ __forceinline__ void set_max_registers_inc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(Registers));
}

template <int Registers>
__device__ __forceinline__ void set_max_registers_dec() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(Registers));
}

// Plain coherent global load: for data the preceding grid wrote (read after
// griddepcontrol.wait) and for prefetches that must stay where they are.
__device__ __forceinline__ std::uint32_t load_global(const std::uint32_t* pointer) {
    std::uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(pointer) : "memory");
    return v;
}

__device__ __forceinline__ uint4 lds128(const void* pointer) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(shared_address(pointer)));
    return v;
}

__device__ __forceinline__ uint2 lds64(const void* pointer) {
    uint2 v;
    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(shared_address(pointer)));
    return v;
}

__device__ __forceinline__ unsigned lds8(const void* pointer) {
    unsigned v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(shared_address(pointer)));
    return v;
}

__device__ __forceinline__ unsigned lds32(const void* pointer) {
    unsigned v;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(shared_address(pointer)));
    return v;
}

__device__ __forceinline__ void stmatrix_x4_trans(void* pointer, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(shared_address(pointer)), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ void stmatrix_x2_trans(void* pointer, unsigned r0, unsigned r1) {
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};"
                 :: "r"(shared_address(pointer)), "r"(r0), "r"(r1) : "memory");
}

// A shared-memory descriptor moved by a byte offset inside the same swizzle
// layout: the start-address field holds address >> 4 in 14 bits, and shared
// addresses stay below 2^18, so the add never carries out of the field.
__device__ __forceinline__ wgmma::SharedDescriptor advance(wgmma::SharedDescriptor d, std::uint32_t bytes) {
    const std::uint32_t lo = static_cast<std::uint32_t>(d.bits) + (bytes >> 4);
    return {(d.bits & 0xffffffff00000000ull) | lo};
}

// Thread-block cluster helpers (E1). Every thread of every CTA in the
// cluster takes part in each barrier.
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ std::uint32_t cluster_rank() {
    std::uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

// Shared address of the same location in cluster CTA `rank`.
__device__ __forceinline__ std::uint32_t remote_address(const void* local, std::uint32_t rank) {
    std::uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(shared_address(local)), "r"(rank));
    return r;
}

__device__ __forceinline__ float4 ld_cluster_f4(std::uint32_t address) {
    float4 v;
    asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"(address) : "memory");
    return v;
}

__device__ __forceinline__ float ld_cluster_f32(std::uint32_t address) {
    float v;
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(address) : "memory");
    return v;
}

// Keep a value in its register until this point (async WGMMA operands).
__device__ __forceinline__ void pin(unsigned& v) { asm volatile("" : "+r"(v) :: "memory"); }
__device__ __forceinline__ void pin(float& v) { asm volatile("" : "+f"(v) :: "memory"); }

template <int N>
__device__ __forceinline__ void pin(mma::Acc<N>& acc) {
    #pragma unroll
    for (int i = 0; i < N / 2; ++i) pin(acc.v[i]);
}

// 128-byte swizzled K-major tile row: byte offset of 16-byte chunk c in row r.
__device__ __forceinline__ std::uint32_t swizzle_chunk(std::uint32_t row, std::uint32_t chunk) {
    return row * 128 + (((chunk ^ row) & 7) << 4);
}

// ---------------------------------------------------------------------------
// Epilogue: act_quant of 16 consecutive BF16-rounded values held by one
// thread, with the other half of the 32-group in lane ^ partner_mask.

__device__ __forceinline__ int ue8m0_exponent(float amax) {
    // Smallest power of two at or above max(amax, 1e-4) / 448, biased.
    const float x = fmaxf(amax, 1.0e-4f) * (1.0f / 448.0f);
    const unsigned bits = __float_as_uint(x);
    const int exponent = static_cast<int>(bits >> 23);
    return (bits & 0x7fffff) != 0 ? exponent + 1 : exponent;
}

__device__ __forceinline__ unsigned fp8x4(float a, float b, float c, float d) {
    const unsigned lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const unsigned hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}

// 1x128 FP32-scale E4M3 quantization of 8 BF16 values held in a uint4 by one
// lane of a converged half-warp (16 consecutive lanes = 128 consecutive dims).
// Exact bit-for-bit match with attn_proj fp8_quant_act_128_mid_t_kernel.
__device__ __forceinline__ void quant_store_k128_from_bf16_u4(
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
    *reinterpret_cast<uint2*>(out.ctx + static_cast<std::size_t>(row) * row_width + col_base) = q;
    if ((lane & 15) == 0) {
        reinterpret_cast<std::uint32_t*>(out.ctx_scales)[
            static_cast<std::size_t>(col_base >> 7) * out.scale_rows + row] = __float_as_uint(scale);
    }
}

// Count (8 or 16) BF16-rounded values of one row at ctx columns [k0,
// k0 + Count), k0 a multiple of Count. The other members of the 32-group
// are the lanes that differ by 4 (and 8 when Count is 8). Writes the E4M3
// codes, the UE8M0 scale byte from the lane holding k0 % 32 == 0, and the
// dequantized BF16 copy when ctx_bf16 is bound.
template <int Count>
__device__ __forceinline__ void store_ctx(const float (&values)[Count], const SparseMlaOutputs& out,
                                          std::uint32_t row, std::size_t row_width, std::uint32_t k0) {
    static_assert(Count == 8 || Count == 16);
    if (out.bf16_raw) {
        if (out.ctx_bf16.data != nullptr) {
            unsigned b[Count / 2];
            #pragma unroll
            for (int i = 0; i < Count / 2; ++i) {
                b[i] = pack_bf162(values[2 * i], values[2 * i + 1]);
            }
            auto* bdst = reinterpret_cast<uint4*>(out.ctx_bf16.row(row) + k0);
            #pragma unroll
            for (int i = 0; i < Count / 8; ++i) {
                bdst[i] = make_uint4(b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]);
            }
        }
        if (out.fp8_blk128 && out.ctx != nullptr) {
            if constexpr (Count == 16) {
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(values[i]));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
                const float inv = __fdividef(1.0f, scale);
                unsigned codes[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    codes[i] = fp8x4(values[4 * i] * inv, values[4 * i + 1] * inv,
                                     values[4 * i + 2] * inv, values[4 * i + 3] * inv);
                }
                *reinterpret_cast<uint4*>(out.ctx + static_cast<std::size_t>(row) * row_width + k0) =
                    make_uint4(codes[0], codes[1], codes[2], codes[3]);
                if ((k0 & 127u) == 0u) {
                    reinterpret_cast<std::uint32_t*>(out.ctx_scales)[
                        static_cast<std::size_t>(k0 >> 7) * out.scale_rows + row] = __float_as_uint(scale);
                }
            }
        }
        return;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < Count; ++i) amax = fmaxf(amax, fabsf(values[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    if constexpr (Count == 8) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    const int exponent = ue8m0_exponent(amax);
    const float inverse = __uint_as_float(static_cast<unsigned>(254 - exponent) << 23);
    unsigned codes[Count / 4];
    #pragma unroll
    for (int i = 0; i < Count / 4; ++i) {
        codes[i] = fp8x4(values[4 * i] * inverse, values[4 * i + 1] * inverse, values[4 * i + 2] * inverse,
                         values[4 * i + 3] * inverse);
    }
    if (out.ctx != nullptr) {
        std::uint8_t* dst = out.ctx + row * row_width + k0;
        if constexpr (Count == 16) {
            *reinterpret_cast<uint4*>(dst) = make_uint4(codes[0], codes[1], codes[2], codes[3]);
        } else {
            *reinterpret_cast<uint2*>(dst) = make_uint2(codes[0], codes[1]);
        }
        if (k0 % 32 == 0) {
            out.ctx_scales[((k0 / 128) * out.scale_rows + row) * 4 + (k0 / 32) % 4] =
                static_cast<std::uint8_t>(exponent);
        }
    }
    if (out.ctx_bf16.data != nullptr) {
        const float scale = __uint_as_float(static_cast<unsigned>(exponent) << 23);
        unsigned b[Count / 2];
        #pragma unroll
        for (int i = 0; i < Count / 4; ++i) {
            const unsigned lo = cvt_e4m3x2_f16x2(codes[i] & 0xffffu);
            const unsigned hi = cvt_e4m3x2_f16x2(codes[i] >> 16);
            const __half2 hl = *reinterpret_cast<const __half2*>(&lo);
            const __half2 hh = *reinterpret_cast<const __half2*>(&hi);
            b[2 * i] = pack_bf162(__low2float(hl) * scale, __high2float(hl) * scale);
            b[2 * i + 1] = pack_bf162(__low2float(hh) * scale, __high2float(hh) * scale);
        }
        auto* bdst = reinterpret_cast<uint4*>(out.ctx_bf16.row(row) + k0);
        #pragma unroll
        for (int i = 0; i < Count / 8; ++i) bdst[i] = make_uint4(b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]);
    }
}

// O(1) padded dummy-row zero-fill: writes finite 0.0 (BF16 / FP8 + valid UE8M0 or K128 scale)
// with zero KV, page-table, Q, or RoPE loads and zero NaNs.
template <int TotalHeads, int Threads>
__device__ __noinline__ void zero_ctx_rows(const SparseMlaOutputs& out, std::uint32_t row_begin,
                                           std::uint32_t row_count, int head_begin, int head_count, int tid) {
    if (row_count == 0u || head_count <= 0) return;
    const std::size_t row_width = static_cast<std::size_t>(TotalHeads) * kDim;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (out.ctx_bf16.data != nullptr) {
        // 512 BF16 elements = 1024 bytes = 64 uint4 chunks per head.
        const std::uint32_t total_u4 = row_count * static_cast<std::uint32_t>(head_count) * 64u;
        for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total_u4; idx += Threads) {
            const std::uint32_t r = idx / (static_cast<std::uint32_t>(head_count) * 64u);
            const std::uint32_t rem = idx - r * static_cast<std::uint32_t>(head_count) * 64u;
            const std::uint32_t h = rem >> 6;
            const std::uint32_t c = rem & 63u;
            const std::uint32_t k0 = static_cast<std::uint32_t>(head_begin + static_cast<int>(h)) * kDim + c * 8u;
            *reinterpret_cast<uint4*>(out.ctx_bf16.row(row_begin + r) + k0) = z4;
        }
    }
    if (out.ctx != nullptr && (!out.bf16_raw || out.fp8_blk128)) {
        // 512 FP8 elements = 512 bytes = 32 uint4 chunks per head, 16 (32-elem) or 4 (128-elem) scales per head.
        const std::uint32_t total_u4 = row_count * static_cast<std::uint32_t>(head_count) * 32u;
        for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < total_u4; idx += Threads) {
            const std::uint32_t r = idx / (static_cast<std::uint32_t>(head_count) * 32u);
            const std::uint32_t rem = idx - r * static_cast<std::uint32_t>(head_count) * 32u;
            const std::uint32_t h = rem >> 5;
            const std::uint32_t c = rem & 31u;
            const std::uint32_t k0 = static_cast<std::uint32_t>(head_begin + static_cast<int>(h)) * kDim + c * 16u;
            *reinterpret_cast<uint4*>(out.ctx + static_cast<std::size_t>(row_begin + r) * row_width + k0) = z4;
            if (out.fp8_blk128) {
                if ((c & 7u) == 0u) {
                    reinterpret_cast<std::uint32_t*>(out.ctx_scales)[
                        static_cast<std::size_t>(k0 >> 7) * out.scale_rows + (row_begin + r)] = 0u;
                }
            } else if ((c & 1u) == 0u) {
                out.ctx_scales[((k0 / 128u) * out.scale_rows + (row_begin + r)) * 4u + (k0 / 32u) % 4u] =
                    static_cast<std::uint8_t>(ue8m0_exponent(0.0f));
            }
        }
    }
}

// Zero trailing 128-row-padded K128 FP8 scale slots [valid_rows, out.scale_rows)
// directly inside CTA (0,0,0) of SparseMLA, eliminating per-layer cudaMemset2DAsync!
template <int TotalHeads>
__device__ __forceinline__ void zero_fp8_blk128_tail_scales(
    const SparseMlaOutputs& out,
    std::uint32_t valid_rows,
    unsigned int tid,
    unsigned int num_threads) {
    if (!out.fp8_blk128 || out.ctx_scales == nullptr || valid_rows >= out.scale_rows) return;
    wait_prerequisite_grid();
    constexpr std::uint32_t kChunks = static_cast<std::uint32_t>(TotalHeads) * (kDim / 128u);
    const std::uint32_t tail = out.scale_rows - valid_rows;
    const std::uint32_t total = kChunks * tail;
    auto* scales = reinterpret_cast<std::uint32_t*>(out.ctx_scales);
    for (std::uint32_t idx = tid; idx < total; idx += num_threads) {
        const std::uint32_t c = idx / tail;
        const std::uint32_t r = valid_rows + (idx - c * tail);
        scales[static_cast<std::size_t>(c) * out.scale_rows + r] = 0u;
    }
}

}  // namespace deepseek_v41::kernels::sm90a::sparse_mla
