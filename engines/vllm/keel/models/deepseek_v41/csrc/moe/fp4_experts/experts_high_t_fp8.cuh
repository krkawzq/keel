#pragma once

// High-T B1->FP8 E4M3 WGMMA Routed Expert Kernels:
// Consumes the EXACT same packed B1 MXFP4 weights (`b1_w13`, `b1_w2`) with ZERO extra persistent weight VRAM.
//
// Key Hopper SM90a Architectural Features:
// 1. Register-only PRMT B1->FP8 E4M3 folded decoder (`decode_b1_to_fp8_prmt`):
// - Unpacks MXFP4 E2M1 nibbles bit-exactly into FP8 E4M3 with window-relative UE8M0 scale folding
// (12 powers of 2 = 2048x dynamic range, zero SMEM bank conflicts).
// 2. ZERO `part[NA]` registers & `WGS = 3` (192 weight rows/CTA) in BOTH `W13` AND `W2` across BM=32..160!
// - `W13`: 10-window x 4-substage compile-time unrolled pipeline with ZERO inner-window `wgmma_wait<0>()`
// drains (deferred `empty[prev_s]` release after next-stage Group-0 WGMMA + `wait<1>`) and fast-skip
// window exponent rescaling (0 FMUL when window max unchanged).
// - `W2`: `WGS = 3` + 21/27-tile chunking (3/4 chunks/V, <=1.2% tail waste), 32-col BF16-slot epilogue,
// ZERO inner-loop `wgmma_wait<0>()`, ZERO inner-loop `promote`, 100% continuous FP8 WGMMA across
// all 18 (TP4) / 9 (TP8) k32 groups, scaling ONCE in the epilogue.
// 3. Zero ptxas register spills, zero C7507/C7512/C7514/C7515/C7517 warnings, strict PDL Iron Rules #1 & #2.

#include "moe/fp4_experts/common.cuh"
#include "moe/fp4_experts/contract.h"
#include "moe/fp4_experts/w4a8.cuh"
#include "moe/fp4_experts/w4a8_layout.h"
#include "moe/fp4_experts/w4a8_wgmma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a::moe::fp4_high_t_fp8 {

using fp4_common::smem_u32;
namespace w4 = deepseek_v41::kernels::sm90a::moe::w4a8;
namespace wgm = deepseek_v41::kernels::sm90a::wgmma;

inline constexpr int kRowTiles = kHidden / 64;   // 80
inline constexpr int kMaxExperts = 384;
inline constexpr int kW1Window = 16;
inline constexpr int kWinCount = kHiddenGroups / kW1Window;  // 10
inline constexpr int kB13BlockBytes = kW1Window * 1024 + (kW1Window / 4) * 256;  // 17408

__host__ __device__ constexpr int w2_block_bytes(int g2) {
    return g2 * 1024 + ((g2 + 3) / 4) * 256;
}

__device__ __forceinline__ void named_bar(int id, int n) {
    asm volatile("barrier.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// Warp-convergent mbarrier wait: mbarrier.try_wait.parity can observe completion on
// different loop iterations across lanes under ITS, so reconverge the full warp
// before issuing any warpgroup (wgmma) or collective instruction.
__device__ __forceinline__ void mbar_wait_wg(std::uint64_t* b, std::uint32_t parity) {
#ifdef DEEPSEEK_V41_DECODE_WATCHDOG
    fp4_common::mbar_wait(b, parity);
    __syncwarp(0xffffffffu);
#else
    asm volatile(
        "{ .reg .pred p;\n"
        "L_mwg_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "  @!p bra L_mwg_%=;\n"
        "  bar.warp.sync 0xffffffff;\n"
        "}"
        :: "r"(smem_u32(b)), "r"(parity)
        : "memory");
#endif
}

// Single-thread mbarrier wait without warp reconvergence (for tid == 0 TMA loops).
__device__ __forceinline__ void mbar_wait_single(std::uint64_t* b, std::uint32_t parity) {
#ifdef DEEPSEEK_V41_DECODE_WATCHDOG
    fp4_common::mbar_wait(b, parity);
#else
    asm volatile(
        "{ .reg .pred p;\n"
        "L_mws_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "  @!p bra L_mws_%=;\n"
        "}"
        :: "r"(smem_u32(b)), "r"(parity)
        : "memory");
#endif
}

__device__ __forceinline__ float scale_to_fp8_range(float v, float amax, float inv) {
    return (amax >= 1.0e-30f) ? __fmul_rn(v, inv) : __fmul_rn(__fdividef(v, amax), 448.0f);
}

// Uniform never-taken CFG basic-block split after wgmma.wait_group prevents ptxas
// from hoisting RS-A decodes or accumulator reads/writes across the wait boundary.
__device__ __forceinline__ void post_wait_cfg_split(int rows) {
    if (__builtin_expect(rows < 0, 0)) {
        asm volatile("membar.cta;" ::: "memory");
    }
}

__device__ __forceinline__ void copy_a_regs_pinned(
    const std::uint32_t (&src)[4],
    std::uint32_t (&dst)[4]) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        asm volatile("mov.b32 %0, %1;" : "=r"(dst[r]) : "r"(src[r]));
    }
}

__device__ __forceinline__ wgm::SharedDescriptor bdesc_fp8(const std::uint8_t* k32_tile) {
    return wgm::make_shared_descriptor(k32_tile, 128, 256, wgm::Swizzle::none);
}

// Pure overwrite (scale_d = 0) m64n{BM}k32 FP8 WGMMA with "=f" output constraints.
// Avoids false read-modify-write aliasing on reused partial accumulators across M-tiles
// and eliminates the per-WGMMA setp.ne.b32 predicate instruction.
template <int BM>
__device__ __forceinline__ void wgmma_e4m3_zero(
    const std::uint32_t (&a)[4],
    wgm::SharedDescriptor b,
    float (&d)[BM / 2]);

template <>
__device__ __forceinline__ void wgmma_e4m3_zero<8>(
    const std::uint32_t (&a)[4],
    wgm::SharedDescriptor b,
    float (&d)[4]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 0, 1, 1;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits)
        : "memory");
}

template <>
__device__ __forceinline__ void wgmma_e4m3_zero<16>(
    const std::uint32_t (&a)[4],
    wgm::SharedDescriptor b,
    float (&d)[8]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 0, 1, 1;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
          "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits)
        : "memory");
}

template <>
__device__ __forceinline__ void wgmma_e4m3_zero<24>(
    const std::uint32_t (&a)[4],
    wgm::SharedDescriptor b,
    float (&d)[12]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 0, 1, 1;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]),
          "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits)
        : "memory");
}

template <>
__device__ __forceinline__ void wgmma_e4m3_zero<32>(
    const std::uint32_t (&a)[4],
    wgm::SharedDescriptor b,
    float (&d)[16]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 0, 1, 1;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
          "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits)
        : "memory");
}

template <>
__device__ __forceinline__ void wgmma_e4m3_zero<40>(
    const std::uint32_t (&a)[4],
    wgm::SharedDescriptor b,
    float (&d)[20]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 0, 1, 1;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
          "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
          "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits)
        : "memory");
}

template <>
__device__ __forceinline__ void wgmma_e4m3_zero<48>(
    const std::uint32_t (&a)[4],
    wgm::SharedDescriptor b,
    float (&d)[24]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 0, 1, 1;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
          "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
          "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits)
        : "memory");
}

template <>
__device__ __forceinline__ void wgmma_e4m3_zero<64>(
    const std::uint32_t (&a)[4],
    wgm::SharedDescriptor b,
    float (&d)[32]) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 0, 1, 1;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
          "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
          "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
          "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b.bits)
        : "memory");
}

__device__ __forceinline__ void wgmma_m64n16k32_e4m3_zero(
    const std::uint32_t (&a)[4],
    wgm::SharedDescriptor b,
    float (&d)[8]) {
    wgmma_e4m3_zero<16>(a, b, d);
}

// Fast B1-packed -> FP8 E4M3 decoder + per-k32 UE8M0 FP32 FMA promotion:
// - decode_b1 is ONLY 5 ALU ops/word (10 ops/k32, zero PRMT, zero LDS.64, zero SMEM LUT!).
// - Per-k32 UE8M0 scale = __uint_as_float((byte << shift) & 0x7F800000u) = 2^(ew - 127) (exact 0 for ew==0);
//   the constant 2^6 = 64.0f factor of B1 is folded once into sm.xsc / sm.hs_smem!
// - Double-buffered part[2][NA] keeps 2 consecutive WGMMAs in flight with scale_d=0 (zero accumulator RAW
//   stalls, zero window rescaling, zero wgmma_wait<0>() drains across all 160 K-groups!).
__device__ __forceinline__ void decode_b1_pair(
    std::uint32_t w_lo,
    std::uint32_t w_hi,
    std::uint32_t (&a)[4]) {
    const uint2 dl = w4::decode_b1(w_lo);
    const uint2 dh = w4::decode_b1(w_hi);
    a[0] = dl.x;
    a[1] = dh.x;
    a[2] = dl.y;
    a[3] = dh.y;
}

template <int ByteIdx>
__device__ __forceinline__ float e8m0_byte_to_f32(std::uint32_t m) {
    if constexpr (ByteIdx == 0) return __uint_as_float((m << 23) & 0x7F800000u);
    else if constexpr (ByteIdx == 1) return __uint_as_float((m << 15) & 0x7F800000u);
    else if constexpr (ByteIdx == 2) return __uint_as_float((m << 7) & 0x7F800000u);
    else return __uint_as_float((m >> 1) & 0x7F800000u);
}

template <int BM>
__device__ __forceinline__ void promote_b1(
    float (&acc)[BM / 2],
    const float (&part)[BM / 2],
    float ws_lo,
    float ws_hi) {
#pragma unroll
    for (int jj = 0; jj < BM / 8; ++jj) {
        acc[4 * jj + 0] = __fmaf_rn(part[4 * jj + 0], ws_lo, acc[4 * jj + 0]);
        acc[4 * jj + 1] = __fmaf_rn(part[4 * jj + 1], ws_lo, acc[4 * jj + 1]);
        acc[4 * jj + 2] = __fmaf_rn(part[4 * jj + 2], ws_hi, acc[4 * jj + 2]);
        acc[4 * jj + 3] = __fmaf_rn(part[4 * jj + 3], ws_hi, acc[4 * jj + 3]);
    }
}

template <int BM>
__device__ __forceinline__ void promote_b1_hs(
    float (&acc)[BM / 2],
    const float (&part)[BM / 2],
    float ws_lo,
    float ws_hi,
    const float (&hs)[BM / 4]) {
#pragma unroll
    for (int jj = 0; jj < BM / 8; ++jj) {
        const float h0 = hs[2 * jj + 0];
        const float h1 = hs[2 * jj + 1];
        acc[4 * jj + 0] = __fmaf_rn(part[4 * jj + 0], __fmul_rn(ws_lo, h0), acc[4 * jj + 0]);
        acc[4 * jj + 1] = __fmaf_rn(part[4 * jj + 1], __fmul_rn(ws_lo, h1), acc[4 * jj + 1]);
        acc[4 * jj + 2] = __fmaf_rn(part[4 * jj + 2], __fmul_rn(ws_hi, h0), acc[4 * jj + 2]);
        acc[4 * jj + 3] = __fmaf_rn(part[4 * jj + 3], __fmul_rn(ws_hi, h1), acc[4 * jj + 3]);
    }
}

template <int BM>
__device__ __forceinline__ void promote_b1_hs_ptr(
    float (&acc)[BM / 2],
    const float (&part)[BM / 2],
    float ws_lo,
    float ws_hi,
    const float* __restrict__ hs_row,
    int quad) {
#pragma unroll
    for (int jj = 0; jj < BM / 8; ++jj) {
        const float h0 = hs_row[8 * jj + 2 * quad + 0];
        const float h1 = hs_row[8 * jj + 2 * quad + 1];
        acc[4 * jj + 0] = __fmaf_rn(part[4 * jj + 0], __fmul_rn(ws_lo, h0), acc[4 * jj + 0]);
        acc[4 * jj + 1] = __fmaf_rn(part[4 * jj + 1], __fmul_rn(ws_lo, h1), acc[4 * jj + 1]);
        acc[4 * jj + 2] = __fmaf_rn(part[4 * jj + 2], __fmul_rn(ws_hi, h0), acc[4 * jj + 2]);
        acc[4 * jj + 3] = __fmaf_rn(part[4 * jj + 3], __fmul_rn(ws_hi, h1), acc[4 * jj + 3]);
    }
}

// Fast B1-packed -> FP8 E4M3 folded decoder via 16-entry SMEM LUT (for BM >= 80 zero-part WGS=3!).
// Consumes the EXACT same Path::b1 weights with 0 B extra VRAM and 16384x dynamic range.
__device__ __forceinline__ void init_b2_lut_smem(uint2* s_lut, int tid) {
    if (tid < 16) {
        if (tid < 15) {
            const w4::B2Table t = w4::b2_table(12 - tid);
            s_lut[tid] = make_uint2(t.lo, t.hi);
        } else {
            s_lut[tid] = make_uint2(0u, 0u);
        }
    }
}

__device__ __forceinline__ void decode_b1_lut(
    std::uint32_t w,
    std::uint32_t diff,
    const std::uint8_t* __restrict__ s_lut_bytes,
    std::uint32_t& out_lo,
    std::uint32_t& out_hi) {
    const std::uint32_t off = min(diff, 15u) << 3;
    const uint2 tbl = *reinterpret_cast<const uint2*>(s_lut_bytes + off);
    // lo: signs at bit 7 of each byte, 3-bit mag at bits [4:2] of each byte
    const std::uint32_t p0l = ((w >> 2) & 0x00070007u) | ((w >> 6) & 0x00700070u);
    const std::uint32_t sel_l = p0l | (p0l >> 8);
    const std::uint32_t ml = w4::prmt(tbl.x, tbl.y, sel_l);
    out_lo = w4::lop3<w4::kLutAndOr>(w, 0x80808080u, ml);
    // hi: direct Path::b1 extraction (e1@6, sign@5, e0@1, m@0 per byte -> 4 ops fewer!)
    const std::uint32_t p0h =
        (w & 0x00030003u) | ((w >> 4) & 0x00340034u) | ((w >> 8) & 0x00400040u);
    const std::uint32_t sel_h = p0h | (p0h >> 8);
    const std::uint32_t mh = w4::prmt(tbl.x, tbl.y, sel_h);
    out_hi = w4::lop3<w4::kLutAndOr>(w << 2, 0x80808080u, mh);
}

__device__ __forceinline__ float folded_wscale(std::uint32_t ew_max) {
    return (ew_max >= 7u) ? __uint_as_float((ew_max - 6u) << 23)
                          : (w4::e8m0_to_float(ew_max) * (1.0f / 64.0f));
}

__device__ __forceinline__ float exp2_diff_f32(std::uint32_t from_exp, std::uint32_t to_exp) {
    int d = static_cast<int>(from_exp) - static_cast<int>(to_exp);
    d = max(-126, min(126, d));
    return __uint_as_float(static_cast<std::uint32_t>(d + 127) << 23);
}

__device__ __forceinline__ void meta4_max(uint2 mv, std::uint32_t& max_l, std::uint32_t& max_h) {
    const std::uint32_t e0l = mv.x & 0xffu,         e0h = (mv.x >> 8) & 0xffu;
    const std::uint32_t e1l = (mv.x >> 16) & 0xffu, e1h = (mv.x >> 24) & 0xffu;
    const std::uint32_t e2l = mv.y & 0xffu,         e2h = (mv.y >> 8) & 0xffu;
    const std::uint32_t e3l = (mv.y >> 16) & 0xffu, e3h = (mv.y >> 24) & 0xffu;
    max_l = max(max(e0l, e1l), max(e2l, e3l));
    max_h = max(max(e0h, e1h), max(e2h, e3h));
}

struct HighTFp8Params {
    const std::uint8_t* x_fp8 = nullptr;     // [T, 5120] row-major E4M3
    const float* x_scale = nullptr;          // [T] per-token FP32 scale (amax / 448)
    const std::uint8_t* w13 = nullptr;
    const std::uint8_t* w2 = nullptr;
    __nv_bfloat16* h_bf16 = nullptr;         // [T*K, D] linear sorted-slot order (fallback)
    std::uint8_t* h_fp8 = nullptr;           // [T*K, D] E4M3 sorted-slot order (pre-quantized in W13)
    float* h_scale = nullptr;                // [T*K, 3] FP32 scale per 192-ch (TP4) / 96-ch (TP8) segment
    void* slots = nullptr;                   // [T*K, 5120] float32 or bfloat16
    const std::int32_t* expert_count = nullptr;
    const std::int32_t* expert_offset = nullptr;
    const std::int32_t* sorted_slot = nullptr;
    const std::int32_t* active_experts = nullptr;
    const std::int32_t* num_active = nullptr;
    const float* topk_weight = nullptr;
    int* work_next = nullptr;                // [1] zero-once, self-reset
    int* cta_done = nullptr;                 // [1] zero-once, self-reset
    int rows = 0;
    int top_k = 6;
    int experts = 384;
};

// Cooperative 3-WG SwiGLU + FP8 E4M3 quantization for an 8-row block (TPW=2: 64 ch/WG, 192 ch/CTA).
// Computes exact BF16-rounded SwiGLU values, reduces per-row amax across all WGS consumer warpgroups,
// quantizes to E4M3 with scale = amax/448, and writes coalesced h_fp8 + h_scale[row*3 + tg].
template <int D, int WGS, int BM_U>
__device__ __forceinline__ void store_w13_h_fp8_tpw2_8rows(
    const HighTFp8Params& p,
    __nv_bfloat16* my_epi,
    float (&s_wamax)[WGS][4][8],
    const float* colw,
    const float* xsc,
    const float (&acc0)[BM_U / 2],
    const float (&acc1)[BM_U / 2],
    float ws_lo0,
    float ws_hi0,
    float ws_lo1,
    float ws_hi1,
    int jj,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int off,
    int row_base,
    int n_here,
    int tg,
    int tile_base) {
    const int ch = 8 * warp + (lane >> 2);  // 0..31
    float amax_q[2] = {0.0f, 0.0f};
#pragma unroll
    for (int qq = 0; qq < 2; ++qq) {
        const int lcol = 2 * quad + qq;
        if (lcol < n_here) {
            const int col = row_base + lcol;
            const float xs = xsc[col];
            const float cw_val = colw[col];

            float gv0 = fp4_common::bf16_round(acc0[4 * jj + qq] * (ws_lo0 * xs));
            float uv0 = fp4_common::bf16_round(acc0[4 * jj + 2 + qq] * (ws_hi0 * xs));
            uv0 = fminf(fmaxf(uv0, -kSwigluLimit), kSwigluLimit);
            gv0 = fminf(gv0, kSwigluLimit);
            const float sl0 = __fdividef(gv0, __fadd_rn(1.0f, __expf(-gv0)));
            const __nv_bfloat16 b0 = __float2bfloat16_rn(__fmul_rn(cw_val, __fmul_rn(sl0, uv0)));
            my_epi[lcol * 64 + ch] = b0;

            float gv1 = fp4_common::bf16_round(acc1[4 * jj + qq] * (ws_lo1 * xs));
            float uv1 = fp4_common::bf16_round(acc1[4 * jj + 2 + qq] * (ws_hi1 * xs));
            uv1 = fminf(fmaxf(uv1, -kSwigluLimit), kSwigluLimit);
            gv1 = fminf(gv1, kSwigluLimit);
            const float sl1 = __fdividef(gv1, __fadd_rn(1.0f, __expf(-gv1)));
            const __nv_bfloat16 b1 = __float2bfloat16_rn(__fmul_rn(cw_val, __fmul_rn(sl1, uv1)));
            my_epi[lcol * 64 + 32 + ch] = b1;

            amax_q[qq] = fmaxf(fabsf(__bfloat162float(b0)), fabsf(__bfloat162float(b1)));
        }
    }
#pragma unroll
    for (int qq = 0; qq < 2; ++qq) {
        float a = amax_q[qq];
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
        if (lane < 4) {
            s_wamax[cw][warp][2 * quad + qq] = a;
        }
    }
    named_bar(4, WGS * 128);

    const int total_v16 = n_here * 4;
    const bool keep_h_l2 = (p.rows <= 8192);
    if (t < total_v16) {
        const int lcol = t >> 2;
        const int c16 = t & 3;
        float amax = 0.0f;
#pragma unroll
        for (int wgi = 0; wgi < WGS; ++wgi) {
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                amax = fmaxf(amax, s_wamax[wgi][wi][lcol]);
            }
        }
        const bool fin_pos = isfinite(amax) && (amax > 0.0f);
        const float inv = (fin_pos && amax >= 1.0e-30f) ? (448.0f / amax) : 0.0f;
        uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
        if (fin_pos) {
            const __nv_bfloat16* ep = my_epi + lcol * 64 + c16 * 16;
            const uint4 raw0 = *reinterpret_cast<const uint4*>(ep + 0);
            const uint4 raw1 = *reinterpret_cast<const uint4*>(ep + 8);
            auto cvt4 = [&](std::uint32_t a, std::uint32_t b) __attribute__((always_inline)) -> std::uint32_t {
                const __nv_fp8x2_storage_t c0 = __nv_cvt_float2_to_fp8x2(
                    make_float2(scale_to_fp8_range(__uint_as_float(a << 16), amax, inv),
                                scale_to_fp8_range(__uint_as_float(a & 0xffff0000u), amax, inv)),
                    __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t c1 = __nv_cvt_float2_to_fp8x2(
                    make_float2(scale_to_fp8_range(__uint_as_float(b << 16), amax, inv),
                                scale_to_fp8_range(__uint_as_float(b & 0xffff0000u), amax, inv)),
                    __NV_SATFINITE, __NV_E4M3);
                return static_cast<std::uint32_t>(c0) | (static_cast<std::uint32_t>(c1) << 16);
            };
            out_v.x = cvt4(raw0.x, raw0.y);
            out_v.y = cvt4(raw0.z, raw0.w);
            out_v.z = cvt4(raw1.x, raw1.y);
            out_v.w = cvt4(raw1.z, raw1.w);
        }
        std::uint8_t* dst = p.h_fp8 + static_cast<std::size_t>(off + row_base + lcol) * D + tile_base * 32 + c16 * 16;
        if (keep_h_l2) {
            asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(out_v.x), "r"(out_v.y), "r"(out_v.z), "r"(out_v.w) : "memory");
        } else {
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(out_v.x), "r"(out_v.y), "r"(out_v.z), "r"(out_v.w) : "memory");
        }
        if (cw == 0 && c16 == 0) {
            p.h_scale[static_cast<std::size_t>(off + row_base + lcol) * 3 + tg] =
                fin_pos ? (amax * (1.0f / 448.0f)) : (isfinite(amax) ? 0.0f : amax);
        }
    }
    if (n_here == 8) {
        named_bar(4, WGS * 128);
    }
}

// Cooperative 3-WG SwiGLU + FP8 E4M3 quantization for an 8-row block (TPW=1, TGROUPS=3: 32 ch/WG, 96 ch/CTA).
template <int D, int WGS, int BM_U>
__device__ __forceinline__ void store_w13_h_fp8_tpw1_8rows(
    const HighTFp8Params& p,
    __nv_bfloat16* my_epi,
    float (&s_wamax)[WGS][4][8],
    const float* colw,
    const float* xsc,
    const float (&acc)[BM_U / 2],
    float ws_lo,
    float ws_hi,
    int jj,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int off,
    int row_base,
    int n_here,
    int tg,
    int tile_base) {
    const int ch = 8 * warp + (lane >> 2);  // 0..31
    float amax_q[2] = {0.0f, 0.0f};
#pragma unroll
    for (int qq = 0; qq < 2; ++qq) {
        const int lcol = 2 * quad + qq;
        if (lcol < n_here) {
            const int col = row_base + lcol;
            const float xs = xsc[col];
            float gv = fp4_common::bf16_round(acc[4 * jj + qq] * (ws_lo * xs));
            float uv = fp4_common::bf16_round(acc[4 * jj + 2 + qq] * (ws_hi * xs));
            uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
            gv = fminf(gv, kSwigluLimit);
            const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
            const __nv_bfloat16 b0 = __float2bfloat16_rn(__fmul_rn(colw[col], __fmul_rn(sl, uv)));
            my_epi[lcol * 32 + ch] = b0;
            amax_q[qq] = fabsf(__bfloat162float(b0));
        }
    }
#pragma unroll
    for (int qq = 0; qq < 2; ++qq) {
        float a = amax_q[qq];
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
        if (lane < 4) {
            s_wamax[cw][warp][2 * quad + qq] = a;
        }
    }
    named_bar(4, WGS * 128);

    const int total_v8 = n_here * 4;
    const bool keep_h_l2 = (p.rows <= 8192);
    if (t < total_v8) {
        const int lcol = t >> 2;
        const int c8 = t & 3;
        float amax = 0.0f;
#pragma unroll
        for (int wgi = 0; wgi < WGS; ++wgi) {
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                amax = fmaxf(amax, s_wamax[wgi][wi][lcol]);
            }
        }
        const bool fin_pos = isfinite(amax) && (amax > 0.0f);
        const float inv = (fin_pos && amax >= 1.0e-30f) ? (448.0f / amax) : 0.0f;
        const uint4 raw = *reinterpret_cast<const uint4*>(my_epi + lcol * 32 + c8 * 8);
        std::uint32_t out_w[2];
        if (fin_pos) {
            const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                std::uint32_t w = 0u;
#pragma unroll
                for (int pr = 0; pr < 2; ++pr) {
                    const std::uint32_t wd = words[2 * h + pr];
                    const float2 pair = make_float2(
                        scale_to_fp8_range(__uint_as_float(wd << 16), amax, inv),
                        scale_to_fp8_range(__uint_as_float(wd & 0xffff0000u), amax, inv));
                    const __nv_fp8x2_storage_t codes =
                        __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
                    w |= static_cast<std::uint32_t>(codes) << (16 * pr);
                }
                out_w[h] = w;
            }
        } else {
            out_w[0] = 0u;
            out_w[1] = 0u;
        }
        std::uint8_t* dst = p.h_fp8 + static_cast<std::size_t>(off + row_base + lcol) * D + tile_base * 32 + c8 * 8;
        if (keep_h_l2) {
            asm volatile("st.global.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(out_w[0]), "r"(out_w[1]) : "memory");
        } else {
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(out_w[0]), "r"(out_w[1]) : "memory");
        }
        if (cw == 0 && c8 == 0) {
            p.h_scale[static_cast<std::size_t>(off + row_base + lcol) * 3 + tg] =
                fin_pos ? (amax * (1.0f / 448.0f)) : (isfinite(amax) ? 0.0f : amax);
        }
    }
    named_bar(4, WGS * 128);
}

template <int BM, int BucketUnit = BM, typename SmallInt = int>
__device__ __forceinline__ void build_routing_prefix(
    const HighTFp8Params& p,
    SmallInt* s_act,
    SmallInt* s_cnt,
    int* s_offs,
    SmallInt* s_pre,
    int& out_V,
    int& out_na,
    int tid) {
    if (tid < 32) {
        const int na = *p.num_active;
        for (int i = tid; i < p.experts; i += 32) {
            if (i < na) s_pre[i] = static_cast<SmallInt>(p.active_experts[i]);
            s_cnt[i] = static_cast<SmallInt>(p.expert_count[i]);
            s_offs[i] = p.expert_offset[i];
        }
        __syncwarp();
        // LPT 4-bucket hot-experts-first sort (zero extra SMEM, 100% deterministic):
        // schedules multi-chunk / hot experts first (L2 sharing + zero tail-wave stragglers)
        // and tiny cold experts (<= BucketUnit) last to balance the final wave across SMs.
        constexpr int kT1 = BucketUnit;
        constexpr int kT2 = BucketUnit * 2;
        constexpr int kT3 = BucketUnit * 3;
        int bcnt0 = 0, bcnt1 = 0, bcnt2 = 0;
        for (int i0 = 0; i0 < na; i0 += 32) {
            const int i = i0 + tid;
            const int c = (i < na) ? static_cast<int>(s_cnt[s_pre[i]]) : 0;
            bcnt0 += __popc(__ballot_sync(0xffffffffu, i < na && c > kT3));
            bcnt1 += __popc(__ballot_sync(0xffffffffu, i < na && c > kT2 && c <= kT3));
            bcnt2 += __popc(__ballot_sync(0xffffffffu, i < na && c > kT1 && c <= kT2));
        }
        int boff0 = 0;
        int boff1 = bcnt0;
        int boff2 = bcnt0 + bcnt1;
        int boff3 = bcnt0 + bcnt1 + bcnt2;
        const unsigned lane_lt = (1u << tid) - 1u;
        for (int i0 = 0; i0 < na; i0 += 32) {
            const int i = i0 + tid;
            const int e = (i < na) ? static_cast<int>(s_pre[i]) : 0;
            const int c = (i < na) ? static_cast<int>(s_cnt[e]) : 0;
            const unsigned m0 = __ballot_sync(0xffffffffu, i < na && c > kT3);
            const unsigned m1 = __ballot_sync(0xffffffffu, i < na && c > kT2 && c <= kT3);
            const unsigned m2 = __ballot_sync(0xffffffffu, i < na && c > kT1 && c <= kT2);
            const unsigned m3 = __ballot_sync(0xffffffffu, i < na && c <= kT1);
            if (i < na) {
                int dst;
                if (c > kT3)      dst = boff0 + __popc(m0 & lane_lt);
                else if (c > kT2) dst = boff1 + __popc(m1 & lane_lt);
                else if (c > kT1) dst = boff2 + __popc(m2 & lane_lt);
                else              dst = boff3 + __popc(m3 & lane_lt);
                s_act[dst] = static_cast<SmallInt>(e);
            }
            boff0 += __popc(m0);
            boff1 += __popc(m1);
            boff2 += __popc(m2);
            boff3 += __popc(m3);
        }
        __syncwarp();
        int base = 0;
        for (int i0 = 0; i0 < na; i0 += 32) {
            const int i = i0 + tid;
            int nv = 0;
            if (i < na) {
                const int e = static_cast<int>(s_act[i]);
                const int n = static_cast<int>(s_cnt[e]);
                nv = (n + BM - 1) / BM;
            }
            int incl = nv;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int o = __shfl_up_sync(0xffffffffu, incl, d);
                if (tid >= d) incl += o;
            }
            if (i < na) s_pre[i] = static_cast<SmallInt>(base + incl);
            base += __shfl_sync(0xffffffffu, incl, 31);
        }
        if (tid == 0) {
            out_V = base;
            out_na = na;
        }
    }
}

template <int BM, typename SmallInt = int>
__device__ __forceinline__ void vfind_chunk(
    const SmallInt* s_act,
    const SmallInt* s_cnt,
    const int* s_offs,
    const SmallInt* s_pre,
    int na,
    int v,
    int& out_e,
    int& out_off,
    int& out_n,
    int& out_nv) {
    int lo = 0, hi = na - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (static_cast<int>(s_pre[mid]) > v) hi = mid;
        else lo = mid + 1;
    }
    const int prev = (lo > 0) ? static_cast<int>(s_pre[lo - 1]) : 0;
    const int c = v - prev;
    const int e = static_cast<int>(s_act[lo]);
    const int cnt = static_cast<int>(s_cnt[e]);
    out_e = e;
    out_off = s_offs[e] + c * BM;
    out_n = min(BM, cnt - c * BM);
    out_nv = static_cast<int>(s_pre[lo]) - prev;
}

// ============================================================================
// Kernel 1: High-T B1->FP8 W13 (Zero-`part`, WGS=3, Flat 40-Stage Overlap!)
// ============================================================================
template <int D_, int BM_, int WGS_ = 3, int STAGES_ = 5, int MIN_CTAS_ = 1, int TPW_ = 1, bool FOLDED_ = (BM_ >= 128)>
struct W13Fp8Cfg {
    static constexpr int D = D_;
    static constexpr int BM = BM_;
    static constexpr int WGS = WGS_;
    static constexpr int STAGES = STAGES_;
    static constexpr int kMinCtas = MIN_CTAS_;
    static constexpr int TPW = TPW_;  // 64-row N-tiles per consumer warpgroup (1 or 2)
    static constexpr bool kFoldedB1 = FOLDED_;
    static constexpr int kTilesPerCta = WGS * TPW;
    static constexpr int NA = BM / 2;
    static constexpr int TILES = 2 * D / 64;  // 18 (TP4), 9 (TP8)
    static constexpr int TGROUPS = (TILES + kTilesPerCta - 1) / kTilesPerCta;
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kKStep = 128;        // 4 k32 groups per stage
    static constexpr int kTotalStages = kHidden / kKStep;  // 40
    static constexpr int kXStageBytes = BM * kKStep;
    static constexpr int kWStageBytes = 4096;
    static constexpr int kMetaWinBytes = 1024;
    static constexpr int kProdRegs = (MIN_CTAS_ == 2) ? ((WGS == 3) ? 40 : 32) : 56;
    static constexpr int kConsRegs = (MIN_CTAS_ == 2) ? ((WGS == 2) ? 104 : 72) : ((WGS == 3) ? 152 : 224);
    static_assert(kProdRegs + WGS * kConsRegs <= (MIN_CTAS_ == 2 ? 256 : 512));
    static_assert(BM % 8 == 0 && BM >= 16 && BM <= 160);
    static_assert(TPW == 1 || TPW == 2);
    static_assert(TPW == 1 || (TILES % 2 == 0), "TPW=2 requires even TILES so each WG has either 0 or 2 active tiles");
    static_assert(STAGES <= 5, "m_ring[2] requires STAGES <= 5 so win-2 meta is drained before reuse");
};

template <class C>
struct W13Fp8Smem {
    alignas(16) uint2 b2_lut[C::kFoldedB1 ? 16 : 1];
    alignas(1024) std::uint8_t x_ring[C::STAGES][C::kXStageBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWStageBytes];
    alignas(256) std::uint8_t m_ring[2][C::kTilesPerCta][C::kMetaWinBytes];
    alignas(128) __nv_bfloat16 epi[C::WGS][C::BM * 32 >= 8 * 64 ? C::BM * 32 : 8 * 64];
    alignas(16) float s_wamax[C::WGS][4][8];
    int toks[C::BM];
    float colw[C::BM];
    float xsc[C::BM];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
};

template <class C>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w13_kernel(const __grid_constant__ HighTFp8Params p) {
    constexpr int BM = C::BM, NA = C::NA, WGS = C::WGS, STAGES = C::STAGES, TPW = C::TPW;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int TILES = C::TILES, TGROUPS = C::TGROUPS;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W13Fp8Smem<C>& sm = *reinterpret_cast<W13Fp8Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    if constexpr (C::kFoldedB1) {
        init_b2_lut_smem(sm.b2_lut, tid);
    }
    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 129);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    fp4_common::pdl_wait();

    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix<BM>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * TGROUPS;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int q = lane & 7;
        const int r_loc = warp * 4 + (lane >> 3);
        const int g_loc = q >> 1;
        const int half = q & 1;
        const int r8_loc = r_loc >> 3;
        const int r_in8 = r_loc & 7;
        const int x_dst_lane_off = g_loc * (BM * 32) + r8_loc * 256 + half * 128 + r_in8 * 16;
        const std::uint64_t evict = fp4_common::policy_evict_first();
        const std::uint8_t* x_u8 = p.x_fp8 + q * 16;

        int global_stage = 0;
        for (;;) {
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / TGROUPS;
                    int e, off, n, nv;
                    vfind_chunk<BM>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            __syncthreads();
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int tg = item % TGROUPS;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const bool use_evict = (nv == 1);

            for (int idx = tid; idx < BM; idx += 128) {
                if (idx < n) {
                    const int slot = p.sorted_slot[off + idx];
                    const int tok = slot / p.top_k;
                    sm.toks[idx] = tok;
                    sm.colw[idx] = p.topk_weight[slot];
                    sm.xsc[idx] = C::kFoldedB1 ? p.x_scale[tok] : (p.x_scale[tok] * 64.0f);
                } else {
                    sm.toks[idx] = 0;
                    sm.colw[idx] = 0.0f;
                    sm.xsc[idx] = 0.0f;
                }
            }
            __syncthreads();

            const std::size_t exp_w13_base =
                static_cast<std::size_t>(e) * TILES * kWinCount * kB13BlockBytes;
            const int tile0 = tg * kTilesPerCta;
            const int active_tiles = min(kTilesPerCta, TILES - tile0);

            for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                if (global_stage >= STAGES) {
                    fp4_common::mbar_wait(&sm.empty[s], phase ^ 1);
                }

                const int win = st >> 2;
                const int sub = st & 3;
                const int k_byte_off = st * 128;

                if (tid == 0) {
                    const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWStageBytes);
                    const std::uint32_t m_tx = (sub == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaWinBytes) : 0u;
                    fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                    const int m_slot = win & 1;
#pragma unroll
                    for (int ct = 0; ct < kTilesPerCta; ++ct) {
                        if (ct >= active_tiles) break;
                        const std::size_t blk_off =
                            exp_w13_base + (static_cast<std::size_t>(tile0 + ct) * kWinCount + win) * kB13BlockBytes;
                        const std::uint8_t* w_src = p.w13 + blk_off + sub * C::kWStageBytes;
                        if (use_evict) {
                            fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s], evict);
                        } else {
                            fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s]);
                        }
                        if (sub == 0) {
                            const std::uint8_t* m_src = p.w13 + blk_off + kW1Window * 1024;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s]);
                            }
                        }
                    }
                }

                std::uint8_t* x_dst_base = sm.x_ring[s] + x_dst_lane_off;
                const std::uint8_t* x_src_k = x_u8 + k_byte_off;
                constexpr int kRowGroups16 = (BM + 15) / 16;
#pragma unroll
                for (int ri = 0; ri < kRowGroups16; ++ri) {
                    const int col = ri * 16 + r_loc;
                    if (col < BM) {
                        const bool valid = (col < n);
                        const int tok = sm.toks[col];
                        const std::uint32_t dst = smem_u32(x_dst_base + ri * 512);
                        const std::uint8_t* src = x_src_k + static_cast<std::size_t>(tok) * kHidden;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
                    }
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                             :: "r"(smem_u32(&sm.full[s])) : "memory");
            }
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        __syncthreads();
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    // Consumer Warpgroups (wg = 1..WGS)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    const int bar = 1 + cw;

    int global_stage = 0;
    for (;;) {
        __syncthreads();
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int tg = item % TGROUPS;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];
        const int tile_base = tg * kTilesPerCta + cw * TPW;
        __syncthreads();

        if constexpr (TILES % kTilesPerCta != 0) {
            if (tile_base >= TILES) {
                for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                    const int s = global_stage % STAGES;
                    const int phase = (global_stage / STAGES) & 1;
                    fp4_common::mbar_wait(&sm.full[s], phase);
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
                continue;
            }
        }

        if constexpr (C::kFoldedB1 && TPW == 2) {
            // BM=64/80 TPW=2: Zero-`part`, WGS=3, BN=384 (TGROUPS=3, 0% tail waste!), Path::b1 + SMEM LUT!
            float acc0[NA], acc1[NA];
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                acc0[i] = 0.0f;
                acc1[i] = 0.0f;
            }
            const int ct0 = cw * 2;
            const int ct1 = cw * 2 + 1;
            std::uint32_t a0[4], a1[4];
            std::uint32_t cur_max_l0 = 0u, cur_max_h0 = 0u;
            std::uint32_t cur_max_l1 = 0u, cur_max_h1 = 0u;
            const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);

            auto scan_win_max = [&](int m_slot, int ct, std::uint32_t& out_l, std::uint32_t& out_h) __attribute__((always_inline)) {
                std::uint32_t ml = 0u, mh = 0u;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint2 mv = *reinterpret_cast<const uint2*>(
                        sm.m_ring[m_slot][ct] + w4::meta_index(0, 4 * k, kW1Window, t, 0));
                    std::uint32_t kl, kh;
                    meta4_max(mv, kl, kh);
                    ml = max(ml, kl);
                    mh = max(mh, kh);
                }
                out_l = ml;
                out_h = mh;
            };

            int cur_s = global_stage % STAGES;
            int cur_phase = (global_stage / STAGES) & 1;
            fp4_common::mbar_wait(&sm.full[cur_s], cur_phase);
            fp4_common::fence_proxy_async();
            scan_win_max(0, ct0, cur_max_l0, cur_max_h0);
            scan_win_max(0, ct1, cur_max_l1, cur_max_h1);

            uint2 mv0 = *reinterpret_cast<const uint2*>(sm.m_ring[0][ct0] + w4::meta_index(0, 0, kW1Window, t, 0));
            uint2 mv1 = *reinterpret_cast<const uint2*>(sm.m_ring[0][ct1] + w4::meta_index(0, 0, kW1Window, t, 0));
            uint4 w0a = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][ct0] + t * 16);
            uint4 w0b = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][ct1] + t * 16);
            decode_b1_lut(w0a.x, cur_max_l0 - (mv0.x & 0xffu), lut_bytes, a0[0], a0[2]);
            decode_b1_lut(w0a.y, cur_max_h0 - ((mv0.x >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);

            int prev_s = -1;
            auto run_sub_fold2 = [&]<int Sub>(int win) __attribute__((always_inline)) {
                const int s = cur_s;
                const std::uint8_t* x_base = sm.x_ring[s];

                // Group 0
                const wgm::SharedDescriptor xb0 = bdesc_fp8(x_base + 0 * BM * 32);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a0, xb0, acc0);
                fp4_common::wgmma_commit();
                if constexpr (Sub != 0) {
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[prev_s]);
                }
                decode_b1_lut(w0b.x, cur_max_l1 - (mv1.x & 0xffu), lut_bytes, a1[0], a1[2]);
                decode_b1_lut(w0b.y, cur_max_h1 - ((mv1.x >> 8) & 0xffu), lut_bytes, a1[1], a1[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a1, xb0, acc1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);

                // Group 1
                const wgm::SharedDescriptor xb1 = bdesc_fp8(x_base + 1 * BM * 32);
                decode_b1_lut(w0a.z, cur_max_l0 - ((mv0.x >> 16) & 0xffu), lut_bytes, a0[0], a0[2]);
                decode_b1_lut(w0a.w, cur_max_h0 - ((mv0.x >> 24) & 0xffu), lut_bytes, a0[1], a0[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a0, xb1, acc0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);

                decode_b1_lut(w0b.z, cur_max_l1 - ((mv1.x >> 16) & 0xffu), lut_bytes, a1[0], a1[2]);
                decode_b1_lut(w0b.w, cur_max_h1 - ((mv1.x >> 24) & 0xffu), lut_bytes, a1[1], a1[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a1, xb1, acc1);
                fp4_common::wgmma_commit();
                w0a = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + 2048 + t * 16);
                w0b = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + 2048 + t * 16);
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);

                // Group 2
                const wgm::SharedDescriptor xb2 = bdesc_fp8(x_base + 2 * BM * 32);
                decode_b1_lut(w0a.x, cur_max_l0 - (mv0.y & 0xffu), lut_bytes, a0[0], a0[2]);
                decode_b1_lut(w0a.y, cur_max_h0 - ((mv0.y >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a0, xb2, acc0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);

                decode_b1_lut(w0b.x, cur_max_l1 - (mv1.y & 0xffu), lut_bytes, a1[0], a1[2]);
                decode_b1_lut(w0b.y, cur_max_h1 - ((mv1.y >> 8) & 0xffu), lut_bytes, a1[1], a1[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a1, xb2, acc1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);

                // Group 3
                const wgm::SharedDescriptor xb3 = bdesc_fp8(x_base + 3 * BM * 32);
                decode_b1_lut(w0a.z, cur_max_l0 - ((mv0.y >> 16) & 0xffu), lut_bytes, a0[0], a0[2]);
                decode_b1_lut(w0a.w, cur_max_h0 - ((mv0.y >> 24) & 0xffu), lut_bytes, a0[1], a0[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a0, xb3, acc0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);

                decode_b1_lut(w0b.z, cur_max_l1 - ((mv1.y >> 16) & 0xffu), lut_bytes, a1[0], a1[2]);
                decode_b1_lut(w0b.w, cur_max_h1 - ((mv1.y >> 24) & 0xffu), lut_bytes, a1[1], a1[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a1, xb3, acc1);
                fp4_common::wgmma_commit();

                if constexpr (Sub < 3) {
                    const int next_gs = global_stage + 1;
                    const int next_s = next_gs % STAGES;
                    const int next_phase = (next_gs / STAGES) & 1;
                    fp4_common::mbar_wait(&sm.full[next_s], next_phase);
                    fp4_common::fence_proxy_async();
                    w0a = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct0] + t * 16);
                    w0b = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct1] + t * 16);
                    const int m_slot = win & 1;
                    mv0 = *reinterpret_cast<const uint2*>(sm.m_ring[m_slot][ct0] + w4::meta_index(0, 4 * (Sub + 1), kW1Window, t, 0));
                    mv1 = *reinterpret_cast<const uint2*>(sm.m_ring[m_slot][ct1] + w4::meta_index(0, 4 * (Sub + 1), kW1Window, t, 0));
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                    decode_b1_lut(w0a.x, cur_max_l0 - (mv0.x & 0xffu), lut_bytes, a0[0], a0[2]);
                    decode_b1_lut(w0a.y, cur_max_h0 - ((mv0.x >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);
                    prev_s = s;
                    cur_s = next_s;
                } else {
                    if (win + 1 < kWinCount) {
                        const int next_gs = global_stage + 1;
                        const int next_s = next_gs % STAGES;
                        const int next_phase = (next_gs / STAGES) & 1;
                        fp4_common::mbar_wait(&sm.full[next_s], next_phase);
                        fp4_common::fence_proxy_async();
                        w0a = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct0] + t * 16);
                        w0b = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct1] + t * 16);
                        const int next_m_slot = (win + 1) & 1;
                        std::uint32_t wl0, wh0, wl1, wh1;
                        scan_win_max(next_m_slot, ct0, wl0, wh0);
                        scan_win_max(next_m_slot, ct1, wl1, wh1);
                        mv0 = *reinterpret_cast<const uint2*>(sm.m_ring[next_m_slot][ct0] + w4::meta_index(0, 0, kW1Window, t, 0));
                        mv1 = *reinterpret_cast<const uint2*>(sm.m_ring[next_m_slot][ct1] + w4::meta_index(0, 0, kW1Window, t, 0));
                        fp4_common::wgmma_wait<0>();
                        fp4_common::fence_regs(acc0);
                        fp4_common::fence_regs(acc1);
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            fp4_common::fence_reg(a0[r]);
                            fp4_common::fence_reg(a1[r]);
                        }
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[s]);
                        if (wl0 != cur_max_l0 || wh0 != cur_max_h0) {
                            const float rl = exp2_diff_f32(cur_max_l0, wl0);
                            const float rh = exp2_diff_f32(cur_max_h0, wh0);
#pragma unroll
                            for (int jj = 0; jj < BM / 8; ++jj) {
                                acc0[4 * jj + 0] *= rl;
                                acc0[4 * jj + 1] *= rl;
                                acc0[4 * jj + 2] *= rh;
                                acc0[4 * jj + 3] *= rh;
                            }
                            cur_max_l0 = wl0;
                            cur_max_h0 = wh0;
                        }
                        if (wl1 != cur_max_l1 || wh1 != cur_max_h1) {
                            const float rl = exp2_diff_f32(cur_max_l1, wl1);
                            const float rh = exp2_diff_f32(cur_max_h1, wh1);
#pragma unroll
                            for (int jj = 0; jj < BM / 8; ++jj) {
                                acc1[4 * jj + 0] *= rl;
                                acc1[4 * jj + 1] *= rl;
                                acc1[4 * jj + 2] *= rh;
                                acc1[4 * jj + 3] *= rh;
                            }
                            cur_max_l1 = wl1;
                            cur_max_h1 = wh1;
                        }
                        decode_b1_lut(w0a.x, cur_max_l0 - (mv0.x & 0xffu), lut_bytes, a0[0], a0[2]);
                        decode_b1_lut(w0a.y, cur_max_h0 - ((mv0.x >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);
                        cur_s = next_s;
                    } else {
                        fp4_common::wgmma_wait<0>();
#pragma unroll
                        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[s]);
                    }
                }
                ++global_stage;
            };
            for (int win = 0; win < kWinCount; ++win) {
                run_sub_fold2.template operator()<0>(win);
                run_sub_fold2.template operator()<1>(win);
                run_sub_fold2.template operator()<2>(win);
                run_sub_fold2.template operator()<3>(win);
            }
            if constexpr (TGROUPS == 3) {
                if (p.h_fp8 != nullptr) {
                    fp4_common::fence_regs(acc0);
                    fp4_common::fence_regs(acc1);
                    const float ws_lo0 = folded_wscale(cur_max_l0);
                    const float ws_hi0 = folded_wscale(cur_max_h0);
                    const float ws_lo1 = folded_wscale(cur_max_l1);
                    const float ws_hi1 = folded_wscale(cur_max_h1);
#pragma unroll
                    for (int jj = 0; jj < BM / 8; ++jj) {
                        const int row_base = jj * 8;
                        const int n_here = min(8, n - row_base);
                        if (n_here <= 0) break;
                        store_w13_h_fp8_tpw2_8rows<C::D, WGS, BM>(
                            p, sm.epi[cw], sm.s_wamax, sm.colw, sm.xsc,
                            acc0, acc1, ws_lo0, ws_hi0, ws_lo1, ws_hi1,
                            jj, cw, t, warp, lane, quad, off, row_base, n_here, tg, tile_base);
                    }
                    continue;
                }
            }
            auto store_fold_epi = [&](float (&acc_t)[NA], std::uint32_t ml, std::uint32_t mh, int tile_id) __attribute__((always_inline)) {
                fp4_common::fence_regs(acc_t);
                const float ws_lo = folded_wscale(ml);
                const float ws_hi = folded_wscale(mh);
                const int ch = 8 * warp + (lane >> 2);
                __nv_bfloat16* my_epi = sm.epi[cw];
#pragma unroll
                for (int jj = 0; jj < BM / 8; ++jj) {
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        const int col = 8 * jj + 2 * quad + qq;
                        if (col >= n) continue;
                        const float xs = sm.xsc[col];
                        float gv = fp4_common::bf16_round(acc_t[4 * jj + qq] * (ws_lo * xs));
                        float uv = fp4_common::bf16_round(acc_t[4 * jj + 2 + qq] * (ws_hi * xs));
                        uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                        gv = fminf(gv, kSwigluLimit);
                        const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
                        const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
                        my_epi[col * 32 + ch] = __float2bfloat16_rn(v);
                    }
                }
                named_bar(bar, 128);
                const int total_v4 = n * 4;
                const bool keep_h_l2 = (p.rows <= 4096);
                for (int idx = t; idx < total_v4; idx += 128) {
                    const int col = idx >> 2;
                    const int c4 = idx & 3;
                    const uint4 val = *reinterpret_cast<const uint4*>(my_epi + col * 32 + c4 * 8);
                    __nv_bfloat16* dst = p.h_bf16 + static_cast<std::size_t>(off + col) * C::D + tile_id * 32 + c4 * 8;
                    if (keep_h_l2) {
                        asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    } else {
                        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    }
                }
                named_bar(bar, 128);
            };
            store_fold_epi(acc0, cur_max_l0, cur_max_h0, tile_base);
            store_fold_epi(acc1, cur_max_l1, cur_max_h1, tile_base + 1);
        } else if constexpr (C::kFoldedB1) {
            // BM >= 80: Zero-`part`, WGS=3, Path::b1 + SMEM b2_lut folded WGMMA (zero spills!)
            float acc[NA];
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

            std::uint32_t a0[4], a1[4];
            std::uint32_t cur_max_l = 0u, cur_max_h = 0u;
            const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);

            int cur_s = global_stage % STAGES;
            int cur_phase = (global_stage / STAGES) & 1;
            fp4_common::mbar_wait(&sm.full[cur_s], cur_phase);
            fp4_common::fence_proxy_async();

            uint2 mv_win[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                mv_win[k] = *reinterpret_cast<const uint2*>(
                    sm.m_ring[0][cw] + w4::meta_index(0, 4 * k, kW1Window, t, 0));
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                std::uint32_t kl, kh;
                meta4_max(mv_win[k], kl, kh);
                cur_max_l = max(cur_max_l, kl);
                cur_max_h = max(cur_max_h, kh);
            }
            uint4 wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][cw] + t * 16);
            uint4 wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][cw] + 2048 + t * 16);
            decode_b1_lut(wv0.x, cur_max_l - (mv_win[0].x & 0xffu), lut_bytes, a0[0], a0[2]);
            decode_b1_lut(wv0.y, cur_max_h - ((mv_win[0].x >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);

            int prev_s = -1;
            auto run_sub_fold = [&]<int Sub>(int win) __attribute__((always_inline)) {
                const int s = cur_s;
                const std::uint8_t* x_base = sm.x_ring[s];
                const uint2 mv = mv_win[Sub];

                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(x_base + 0 * BM * 32), acc);
                fp4_common::wgmma_commit();
                if constexpr (Sub != 0) {
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[prev_s]);
                }

                decode_b1_lut(wv0.z, cur_max_l - ((mv.x >> 16) & 0xffu), lut_bytes, a1[0], a1[2]);
                decode_b1_lut(wv0.w, cur_max_h - ((mv.x >> 24) & 0xffu), lut_bytes, a1[1], a1[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a1, bdesc_fp8(x_base + 1 * BM * 32), acc);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);

                decode_b1_lut(wv1.x, cur_max_l - (mv.y & 0xffu), lut_bytes, a0[0], a0[2]);
                decode_b1_lut(wv1.y, cur_max_h - ((mv.y >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(x_base + 2 * BM * 32), acc);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);

                decode_b1_lut(wv1.z, cur_max_l - ((mv.y >> 16) & 0xffu), lut_bytes, a1[0], a1[2]);
                decode_b1_lut(wv1.w, cur_max_h - ((mv.y >> 24) & 0xffu), lut_bytes, a1[1], a1[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a1, bdesc_fp8(x_base + 3 * BM * 32), acc);
                fp4_common::wgmma_commit();

                if constexpr (Sub < 3) {
                    const int next_gs = global_stage + 1;
                    const int next_s = next_gs % STAGES;
                    const int next_phase = (next_gs / STAGES) & 1;
                    fp4_common::mbar_wait(&sm.full[next_s], next_phase);
                    fp4_common::fence_proxy_async();
                    wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + t * 16);
                    wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + 2048 + t * 16);
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                    const uint2 nmv = mv_win[Sub + 1];
                    decode_b1_lut(wv0.x, cur_max_l - (nmv.x & 0xffu), lut_bytes, a0[0], a0[2]);
                    decode_b1_lut(wv0.y, cur_max_h - ((nmv.x >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);
                    prev_s = s;
                    cur_s = next_s;
                } else {
                    if (win + 1 < kWinCount) {
                        const int next_gs = global_stage + 1;
                        const int next_s = next_gs % STAGES;
                        const int next_phase = (next_gs / STAGES) & 1;
                        fp4_common::mbar_wait(&sm.full[next_s], next_phase);
                        fp4_common::fence_proxy_async();
                        wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + t * 16);
                        wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + 2048 + t * 16);
                        const int next_m_slot = (win + 1) & 1;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            mv_win[k] = *reinterpret_cast<const uint2*>(
                                sm.m_ring[next_m_slot][cw] + w4::meta_index(0, 4 * k, kW1Window, t, 0));
                        }
                        std::uint32_t wl = 0u, wh = 0u;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            std::uint32_t kl, kh;
                            meta4_max(mv_win[k], kl, kh);
                            wl = max(wl, kl);
                            wh = max(wh, kh);
                        }
                        fp4_common::wgmma_wait<0>();
                        fp4_common::fence_regs(acc);
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            fp4_common::fence_reg(a0[r]);
                            fp4_common::fence_reg(a1[r]);
                        }
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[s]);
                        if (wl != cur_max_l || wh != cur_max_h) {
                            const float rl = exp2_diff_f32(cur_max_l, wl);
                            const float rh = exp2_diff_f32(cur_max_h, wh);
#pragma unroll
                            for (int jj = 0; jj < BM / 8; ++jj) {
                                acc[4 * jj + 0] *= rl;
                                acc[4 * jj + 1] *= rl;
                                acc[4 * jj + 2] *= rh;
                                acc[4 * jj + 3] *= rh;
                            }
                            cur_max_l = wl;
                            cur_max_h = wh;
                        }
                        decode_b1_lut(wv0.x, cur_max_l - (mv_win[0].x & 0xffu), lut_bytes, a0[0], a0[2]);
                        decode_b1_lut(wv0.y, cur_max_h - ((mv_win[0].x >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);
                        cur_s = next_s;
                    } else {
                        fp4_common::wgmma_wait<0>();
#pragma unroll
                        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[s]);
                    }
                }
                ++global_stage;
            };
            for (int win = 0; win < kWinCount; ++win) {
                run_sub_fold.template operator()<0>(win);
                run_sub_fold.template operator()<1>(win);
                run_sub_fold.template operator()<2>(win);
                run_sub_fold.template operator()<3>(win);
            }
            {
                fp4_common::fence_regs(acc);
                const float ws_lo = folded_wscale(cur_max_l);
                const float ws_hi = folded_wscale(cur_max_h);
                const int ch = 8 * warp + (lane >> 2);
                __nv_bfloat16* my_epi = sm.epi[cw];
#pragma unroll
                for (int jj = 0; jj < BM / 8; ++jj) {
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        const int col = 8 * jj + 2 * quad + qq;
                        if (col >= n) continue;
                        const float xs = sm.xsc[col];
                        float gv = fp4_common::bf16_round(acc[4 * jj + qq] * (ws_lo * xs));
                        float uv = fp4_common::bf16_round(acc[4 * jj + 2 + qq] * (ws_hi * xs));
                        uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                        gv = fminf(gv, kSwigluLimit);
                        const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
                        const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
                        my_epi[col * 32 + ch] = __float2bfloat16_rn(v);
                    }
                }
                named_bar(bar, 128);
                const int total_v4 = n * 4;
                const bool keep_h_l2 = (p.rows <= 4096);
                for (int idx = t; idx < total_v4; idx += 128) {
                    const int col = idx >> 2;
                    const int c4 = idx & 3;
                    const uint4 val = *reinterpret_cast<const uint4*>(my_epi + col * 32 + c4 * 8);
                    __nv_bfloat16* dst = p.h_bf16 + static_cast<std::size_t>(off + col) * C::D + tile_base * 32 + c4 * 8;
                    if (keep_h_l2) {
                        asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    } else {
                        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    }
                }
                named_bar(bar, 128);
            }
        } else if constexpr (TPW == 1) {
            constexpr bool kDoublePart = (BM <= 128);
            constexpr bool kStreamW13 = (BM >= 80);
            float acc[NA];
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

            int cur_s = global_stage % STAGES;
            int cur_phase = (global_stage / STAGES) & 1;
            fp4_common::mbar_wait(&sm.full[cur_s], cur_phase);
            fp4_common::fence_proxy_async();

            uint2 mv = *reinterpret_cast<const uint2*>(
                sm.m_ring[0][cw] + w4::meta_index(0, 0, kW1Window, t, 0));
            uint4 wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][cw] + t * 16);
            uint4 wv1 = kStreamW13
                            ? make_uint4(0u, 0u, 0u, 0u)
                            : *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][cw] + 2048 + t * 16);

            if constexpr (kDoublePart) {
                float part[2][NA];
#pragma unroll
                for (int b = 0; b < 2; ++b)
#pragma unroll
                    for (int i = 0; i < NA; ++i) part[b][i] = 0.0f;
                std::uint32_t a0[4], a1[4];
                decode_b1_pair(wv0.x, wv0.y, a0);

                int prev_s = -1;
                float prev_ws_l = 0.0f, prev_ws_h = 0.0f;

                for (int st = 0;; ++st, ++global_stage) {
                    const int s = cur_s;
                    const std::uint8_t* x_base = sm.x_ring[s];

                    // Group 0 -> part[0] (already decoded in a0)
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM>(a0, bdesc_fp8(x_base + 0 * BM * 32), part[0]);
                    fp4_common::wgmma_commit();
                    // Unconditional wait<1>() + fence_regs(part[1]) + fence_reg(a1): 0-cycle on st==0,
                    // eliminates ptxas C7517 compiler-injected wgmma.wait_group drains!
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(part[1]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                    if (st > 0) {
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[prev_s]);
                        promote_b1<BM>(acc, part[1], prev_ws_l, prev_ws_h);
                    }

                    // Group 1 -> part[1]
                    decode_b1_pair(wv0.z, wv0.w, a1);
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM>(a1, bdesc_fp8(x_base + 1 * BM * 32), part[1]);
                    fp4_common::wgmma_commit();
                    if constexpr (kStreamW13) {
                        wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + 2048 + t * 16);
                    }
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(part[0]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                    promote_b1<BM>(acc, part[0], e8m0_byte_to_f32<0>(mv.x), e8m0_byte_to_f32<1>(mv.x));

                    // Group 2 -> part[0]
                    decode_b1_pair(wv1.x, wv1.y, a0);
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM>(a0, bdesc_fp8(x_base + 2 * BM * 32), part[0]);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(part[1]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                    promote_b1<BM>(acc, part[1], e8m0_byte_to_f32<2>(mv.x), e8m0_byte_to_f32<3>(mv.x));

                    // Group 3 -> part[1]
                    decode_b1_pair(wv1.z, wv1.w, a1);
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM>(a1, bdesc_fp8(x_base + 3 * BM * 32), part[1]);
                    fp4_common::wgmma_commit();

                    const float ws2_l = e8m0_byte_to_f32<0>(mv.y);
                    const float ws2_h = e8m0_byte_to_f32<1>(mv.y);
                    prev_ws_l = e8m0_byte_to_f32<2>(mv.y);
                    prev_ws_h = e8m0_byte_to_f32<3>(mv.y);
                    prev_s = s;

                    if (st + 1 == C::kTotalStages) {
                        fp4_common::wgmma_wait<1>();
                        fp4_common::fence_regs(part[0]);
                        promote_b1<BM>(acc, part[0], ws2_l, ws2_h);
                        fp4_common::wgmma_wait<0>();
                        fp4_common::fence_regs(part[1]);
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            fp4_common::fence_reg(a0[r]);
                            fp4_common::fence_reg(a1[r]);
                        }
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[s]);
                        promote_b1<BM>(acc, part[1], prev_ws_l, prev_ws_h);
                        ++global_stage;
                        break;
                    }
                    const int next_st = st + 1;
                    const int next_gs = global_stage + 1;
                    const int next_s = next_gs % STAGES;
                    const int next_phase = (next_gs / STAGES) & 1;
                    fp4_common::mbar_wait(&sm.full[next_s], next_phase);
                    fp4_common::fence_proxy_async();
                    wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + t * 16);
                    if constexpr (!kStreamW13) {
                        wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + 2048 + t * 16);
                    }
                    mv = *reinterpret_cast<const uint2*>(
                        sm.m_ring[(next_st >> 2) & 1][cw] + w4::meta_index(0, 4 * (next_st & 3), kW1Window, t, 0));
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(part[0]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                    promote_b1<BM>(acc, part[0], ws2_l, ws2_h);
                    decode_b1_pair(wv0.x, wv0.y, a0);
                    cur_s = next_s;
                }
            } else {
                // Single-buffered part[NA] for BM=160 (160 regs <= 224 at WGS=2, zero spills!)
                float part[NA];
#pragma unroll
                for (int i = 0; i < NA; ++i) part[i] = 0.0f;
                std::uint32_t a0[4];

                for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                    const int s = cur_s;
                    const std::uint8_t* x_base = sm.x_ring[s];
                    if (st > 0) {
                        const int phase = (global_stage / STAGES) & 1;
                        fp4_common::mbar_wait(&sm.full[s], phase);
                        fp4_common::fence_proxy_async();
                        mv = *reinterpret_cast<const uint2*>(
                            sm.m_ring[(st >> 2) & 1][cw] + w4::meta_index(0, 4 * (st & 3), kW1Window, t, 0));
                        wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + t * 16);
                    }
                    auto run_g = [&](std::uint32_t wl, std::uint32_t wh, int g_loc, float wsl, float wsh) __attribute__((always_inline)) {
                        decode_b1_pair(wl, wh, a0);
                        fp4_common::wgmma_fence();
                        w4::MmaRs<BM>::e4m3(a0, bdesc_fp8(x_base + g_loc * BM * 32), part, 0);
                        fp4_common::wgmma_commit();
                        fp4_common::wgmma_wait<0>();
                        fp4_common::fence_regs(part);
#pragma unroll
                        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                        promote_b1<BM>(acc, part, wsl, wsh);
                    };
                    run_g(wv0.x, wv0.y, 0, e8m0_byte_to_f32<0>(mv.x), e8m0_byte_to_f32<1>(mv.x));
                    run_g(wv0.z, wv0.w, 1, e8m0_byte_to_f32<2>(mv.x), e8m0_byte_to_f32<3>(mv.x));
                    wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + 2048 + t * 16);
                    run_g(wv1.x, wv1.y, 2, e8m0_byte_to_f32<0>(mv.y), e8m0_byte_to_f32<1>(mv.y));
                    run_g(wv1.z, wv1.w, 3, e8m0_byte_to_f32<2>(mv.y), e8m0_byte_to_f32<3>(mv.y));
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[s]);
                    cur_s = (global_stage + 1) % STAGES;
                }
            }

            {
                if constexpr (TGROUPS == 3) {
                    if (p.h_fp8 != nullptr) {
#pragma unroll
                        for (int jj = 0; jj < BM / 8; ++jj) {
                            const int row_base = jj * 8;
                            const int n_here = min(8, n - row_base);
                            if (n_here <= 0) break;
                            store_w13_h_fp8_tpw1_8rows<C::D, WGS, BM>(
                                p, sm.epi[cw], sm.s_wamax, sm.colw, sm.xsc,
                                acc, 1.0f, 1.0f,
                                jj, cw, t, warp, lane, quad, off, row_base, n_here, tg, tile_base);
                        }
                        continue;
                    }
                }
                const int ch = 8 * warp + (lane >> 2);  // 0..31 linear
                __nv_bfloat16* my_epi = sm.epi[cw];
#pragma unroll
                for (int jj = 0; jj < BM / 8; ++jj) {
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        const int col = 8 * jj + 2 * quad + qq;
                        if (col >= n) continue;
                        const float xs = sm.xsc[col];  // includes B1 64.0f factor
                        float gv = fp4_common::bf16_round(acc[4 * jj + qq] * xs);
                        float uv = fp4_common::bf16_round(acc[4 * jj + 2 + qq] * xs);
                        uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                        gv = fminf(gv, kSwigluLimit);
                        const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
                        const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
                        my_epi[col * 32 + ch] = __float2bfloat16_rn(v);
                    }
                }
                named_bar(bar, 128);
                const int total_v4 = n * 4;
                const bool keep_h_l2 = (p.rows <= 4096);
                for (int idx = t; idx < total_v4; idx += 128) {
                    const int col = idx >> 2;
                    const int c4 = idx & 3;
                    const uint4 val = *reinterpret_cast<const uint4*>(my_epi + col * 32 + c4 * 8);
                    __nv_bfloat16* dst = p.h_bf16 + static_cast<std::size_t>(off + col) * C::D + tile_base * 32 + c4 * 8;
                    if (keep_h_l2) {
                        asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    } else {
                        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    }
                }
                named_bar(bar, 128);
            }
        } else {
            // TPW == 2: 2 x 64-row tiles per consumer WG (BN=256 at 2-CTA/SM, BN=384 at 1-CTA/SM).
            // acc0 and acc1 share part[2][NA] seamlessly (tile 0 -> part[0], tile 1 -> part[1])
            // with 5-op decode_b1 and ZERO window drains across all 40 stages!
            float acc0[NA], acc1[NA];
            float part[2][NA];
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                acc0[i] = 0.0f;
                acc1[i] = 0.0f;
                part[0][i] = 0.0f;
                part[1][i] = 0.0f;
            }
            const int ct0 = cw * 2;
            const int ct1 = cw * 2 + 1;
            std::uint32_t a0[4], a1[4];

            int cur_s = global_stage % STAGES;
            int cur_phase = (global_stage / STAGES) & 1;
            fp4_common::mbar_wait(&sm.full[cur_s], cur_phase);
            fp4_common::fence_proxy_async();
            uint2 mv0 = *reinterpret_cast<const uint2*>(
                sm.m_ring[0][ct0] + w4::meta_index(0, 0, kW1Window, t, 0));
            uint2 mv1 = *reinterpret_cast<const uint2*>(
                sm.m_ring[0][ct1] + w4::meta_index(0, 0, kW1Window, t, 0));
            uint4 w0a = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][ct0] + t * 16);
            uint4 w0b = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][ct1] + t * 16);
            decode_b1_pair(w0a.x, w0a.y, a0);

            int prev_s = -1;
            float prev_ws1_l = 0.0f, prev_ws1_h = 0.0f;

            for (int st = 0;; ++st, ++global_stage) {
                const int s = cur_s;
                const std::uint8_t* x_base = sm.x_ring[s];

                // Group 0: tile 0 -> part[0], tile 1 -> part[1]
                const wgm::SharedDescriptor xb0 = bdesc_fp8(x_base + 0 * BM * 32);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM>(a0, xb0, part[0]);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(part[1]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                if (st > 0) {
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[prev_s]);
                    promote_b1<BM>(acc1, part[1], prev_ws1_l, prev_ws1_h);
                }
                decode_b1_pair(w0b.x, w0b.y, a1);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM>(a1, xb0, part[1]);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(part[0]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM>(acc0, part[0], e8m0_byte_to_f32<0>(mv0.x), e8m0_byte_to_f32<1>(mv0.x));

                // Group 1: tile 0 -> part[0], tile 1 -> part[1]
                const wgm::SharedDescriptor xb1 = bdesc_fp8(x_base + 1 * BM * 32);
                decode_b1_pair(w0a.z, w0a.w, a0);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM>(a0, xb1, part[0]);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(part[1]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                promote_b1<BM>(acc1, part[1], e8m0_byte_to_f32<0>(mv1.x), e8m0_byte_to_f32<1>(mv1.x));

                decode_b1_pair(w0b.z, w0b.w, a1);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM>(a1, xb1, part[1]);
                fp4_common::wgmma_commit();

                // Load Groups 2..3 weights while Group 1 tile 1 runs!
                w0a = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + 2048 + t * 16);
                w0b = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + 2048 + t * 16);
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(part[0]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM>(acc0, part[0], e8m0_byte_to_f32<2>(mv0.x), e8m0_byte_to_f32<3>(mv0.x));

                // Group 2: tile 0 -> part[0], tile 1 -> part[1]
                const wgm::SharedDescriptor xb2 = bdesc_fp8(x_base + 2 * BM * 32);
                decode_b1_pair(w0a.x, w0a.y, a0);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM>(a0, xb2, part[0]);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(part[1]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                promote_b1<BM>(acc1, part[1], e8m0_byte_to_f32<2>(mv1.x), e8m0_byte_to_f32<3>(mv1.x));

                decode_b1_pair(w0b.x, w0b.y, a1);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM>(a1, xb2, part[1]);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(part[0]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM>(acc0, part[0], e8m0_byte_to_f32<0>(mv0.y), e8m0_byte_to_f32<1>(mv0.y));

                // Group 3: tile 0 -> part[0], tile 1 -> part[1]
                const wgm::SharedDescriptor xb3 = bdesc_fp8(x_base + 3 * BM * 32);
                decode_b1_pair(w0a.z, w0a.w, a0);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM>(a0, xb3, part[0]);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(part[1]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                promote_b1<BM>(acc1, part[1], e8m0_byte_to_f32<0>(mv1.y), e8m0_byte_to_f32<1>(mv1.y));

                decode_b1_pair(w0b.z, w0b.w, a1);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM>(a1, xb3, part[1]);
                fp4_common::wgmma_commit();

                const float ws0_3l = e8m0_byte_to_f32<2>(mv0.y);
                const float ws0_3h = e8m0_byte_to_f32<3>(mv0.y);
                prev_ws1_l = e8m0_byte_to_f32<2>(mv1.y);
                prev_ws1_h = e8m0_byte_to_f32<3>(mv1.y);
                prev_s = s;

                if (st + 1 == C::kTotalStages) {
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(part[0]);
                    promote_b1<BM>(acc0, part[0], ws0_3l, ws0_3h);
                    fp4_common::wgmma_wait<0>();
                    fp4_common::fence_regs(part[1]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        fp4_common::fence_reg(a0[r]);
                        fp4_common::fence_reg(a1[r]);
                    }
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[s]);
                    promote_b1<BM>(acc1, part[1], prev_ws1_l, prev_ws1_h);
                    ++global_stage;
                    break;
                }
                const int next_st = st + 1;
                const int next_gs = global_stage + 1;
                const int next_s = next_gs % STAGES;
                const int next_phase = (next_gs / STAGES) & 1;
                fp4_common::mbar_wait(&sm.full[next_s], next_phase);
                fp4_common::fence_proxy_async();
                w0a = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct0] + t * 16);
                w0b = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct1] + t * 16);
                mv0 = *reinterpret_cast<const uint2*>(
                    sm.m_ring[(next_st >> 2) & 1][ct0] + w4::meta_index(0, 4 * (next_st & 3), kW1Window, t, 0));
                mv1 = *reinterpret_cast<const uint2*>(
                    sm.m_ring[(next_st >> 2) & 1][ct1] + w4::meta_index(0, 4 * (next_st & 3), kW1Window, t, 0));
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(part[0]);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM>(acc0, part[0], ws0_3l, ws0_3h);
                decode_b1_pair(w0a.x, w0a.y, a0);
                cur_s = next_s;
            }

            if constexpr (TGROUPS == 3) {
                if (p.h_fp8 != nullptr) {
#pragma unroll
                    for (int jj = 0; jj < BM / 8; ++jj) {
                        const int row_base = jj * 8;
                        const int n_here = min(8, n - row_base);
                        if (n_here <= 0) break;
                        store_w13_h_fp8_tpw2_8rows<C::D, WGS, BM>(
                            p, sm.epi[cw], sm.s_wamax, sm.colw, sm.xsc,
                            acc0, acc1, 1.0f, 1.0f, 1.0f, 1.0f,
                            jj, cw, t, warp, lane, quad, off, row_base, n_here, tg, tile_base);
                    }
                    continue;
                }
            }
            auto store_tile_epi = [&](float (&acc_t)[NA], int tile_id) __attribute__((always_inline)) {
                const int ch = 8 * warp + (lane >> 2);
                __nv_bfloat16* my_epi = sm.epi[cw];
#pragma unroll
                for (int jj = 0; jj < BM / 8; ++jj) {
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        const int col = 8 * jj + 2 * quad + qq;
                        if (col >= n) continue;
                        const float xs = sm.xsc[col];
                        float gv = fp4_common::bf16_round(acc_t[4 * jj + qq] * xs);
                        float uv = fp4_common::bf16_round(acc_t[4 * jj + 2 + qq] * xs);
                        uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                        gv = fminf(gv, kSwigluLimit);
                        const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
                        const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
                        my_epi[col * 32 + ch] = __float2bfloat16_rn(v);
                    }
                }
                named_bar(bar, 128);
                const int total_v4 = n * 4;
                const bool keep_h_l2 = (p.rows <= 4096);
                for (int idx = t; idx < total_v4; idx += 128) {
                    const int col = idx >> 2;
                    const int c4 = idx & 3;
                    const uint4 val = *reinterpret_cast<const uint4*>(my_epi + col * 32 + c4 * 8);
                    __nv_bfloat16* dst = p.h_bf16 + static_cast<std::size_t>(off + col) * C::D + tile_id * 32 + c4 * 8;
                    if (keep_h_l2) {
                        asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    } else {
                        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    }
                }
                named_bar(bar, 128);
            };
            store_tile_epi(acc0, tile_base);
            store_tile_epi(acc1, tile_base + 1);
        }
    }

    __syncthreads();
    __syncthreads();
    fp4_common::pdl_trigger();
}

// ============================================================================
// Kernel 2: High-T B1->FP8 W2 (WGS=3, CHUNK_TILES=40, Zero Inner Wait/Promote!)
// ============================================================================
template <int D_, int BM_, int WGS_ = 3, int CHUNK_TILES_ = 40, int STAGES_ = 3, int MIN_CTAS_ = 1, int TPW_ = 1, bool FOLDED_ = (BM_ >= 80)>
struct W2Fp8Cfg {
    static constexpr int D = D_;
    static constexpr int BM = BM_;
    static constexpr int WGS = WGS_;
    static constexpr int kMinCtas = MIN_CTAS_;
    static constexpr int TPW = TPW_;
    static constexpr bool kFoldedB1 = FOLDED_;
    static constexpr int kTilesPerCta = WGS * TPW;
    static constexpr int G2 = D / 32;            // 18 (TP4), 9 (TP8)
    static constexpr int B2 = w2_block_bytes(G2);
    static constexpr int NA = BM / 2;
    static constexpr int kChunkTiles = CHUNK_TILES_;
    static constexpr int kChunksPerV = (kRowTiles + kChunkTiles - 1) / kChunkTiles;
    static constexpr int kSteps = (kChunkTiles + kTilesPerCta - 1) / kTilesPerCta;
    static constexpr int kSubG = (G2 == 18) ? 6 : 9;
    static constexpr int kSubStages = G2 / kSubG;
    static constexpr int kMetaSlots = (kSubStages == 1) ? STAGES_ : 2;
    static constexpr int kWSubBytes = kSubG * 1024;
    static constexpr int kMetaBytes = ((G2 + 3) / 4) * 256;
    static constexpr int STAGES = STAGES_;
    static constexpr int kHBytes = BM * D;
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kProdRegs = (MIN_CTAS_ == 2) ? ((WGS == 3) ? 40 : 32) : 56;
    static constexpr int kConsRegs = (MIN_CTAS_ == 2) ? ((WGS == 2) ? 104 : 72) : ((WGS == 3) ? 152 : 224);
    static_assert(G2 % kSubG == 0);
    static_assert(BM % 8 == 0 && BM >= 16 && BM <= 160);
    static_assert(TPW == 1 || TPW == 2);
    static_assert(TPW == 1 || (kRowTiles % 2 == 0 && CHUNK_TILES_ % 2 == 0));
    static_assert(kProdRegs + WGS * kConsRegs <= (MIN_CTAS_ == 2 ? 256 : 512));
};

template <class C>
struct W2Fp8Smem {
    alignas(16) uint2 b2_lut[C::kFoldedB1 ? 16 : 1];
    alignas(1024) std::uint8_t h_smem[C::kHBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWSubBytes];
    alignas(256) std::uint8_t m_ring[C::kMetaSlots][C::kTilesPerCta][C::kMetaBytes];
    alignas(128) float hs_smem[3][C::BM];
    alignas(128) std::uint8_t epi[C::WGS][16 * 64 * 4];  // 4KB/WG coalesced 16-col epilogue
    int slots_idx[C::BM];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
};

template <class C, int OutMode = 0>
__device__ __forceinline__ void load_and_quant_h_smem_coop(
    const HighTFp8Params& p,
    W2Fp8Smem<C>& sm,
    int tid,
    int off,
    int n) {
    constexpr int BM = C::BM;
    constexpr int D = C::D;
    constexpr int kChunks8 = D / 8;                // 72 (TP4), 36 (TP8)
    constexpr int kPasses = (kChunks8 + 31) / 32;  // 3 (TP4), 2 (TP8)
    constexpr int kNumWarps = C::kThreads >> 5;    // 16 (WGS=3) or 12 (WGS=2)

    if (tid < BM) {
        if (tid < n) {
            const int sl = p.sorted_slot[off + tid];
            sm.slots_idx[tid] = (OutMode >= 2) ? (sl / p.top_k) : sl;
        } else {
            sm.slots_idx[tid] = 0;
        }
    }

    if constexpr (!C::kFoldedB1) {
        if (p.h_fp8 != nullptr) {
            const int n_sc = BM * 3;
            for (int idx = tid; idx < n_sc; idx += C::kThreads) {
                const int col = idx / 3;
                const int seg = idx - col * 3;
                sm.hs_smem[seg][col] = (col < n)
                    ? (p.h_scale[static_cast<std::size_t>(off + col) * 3 + seg] * 64.0f)
                    : 0.0f;
            }
            constexpr int kChunks16 = D / 16;
            const int total_c16 = BM * kChunks16;
            for (int idx = tid; idx < total_c16; idx += C::kThreads) {
                const int col = idx / kChunks16;
                const int c16 = idx - col * kChunks16;
                const bool valid = (col < n);
                const int g = c16 >> 1;
                const int half = c16 & 1;
                const int dst_off = g * (BM * 32) + (col >> 3) * 256 + half * 128 + (col & 7) * 16;
                const std::uint32_t dst = smem_u32(sm.h_smem + dst_off);
                const std::uint8_t* src = p.h_fp8 + static_cast<std::size_t>(off + (valid ? col : 0)) * D + c16 * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_all;" ::: "memory");
            __syncthreads();
            fp4_common::fence_proxy_async();
            return;
        }
    }

    const int g_warp = tid >> 5;
    const int lane = tid & 31;

    for (int col = g_warp; col < BM; col += kNumWarps) {
        const bool valid = (col < n);
        uint4 raw_v[kPasses];
        float amax = 0.0f;

        if (valid) {
            const __nv_bfloat16* row_ptr = p.h_bf16 + static_cast<std::size_t>(off + col) * D;
#pragma unroll
            for (int ps = 0; ps < kPasses; ++ps) {
                const int c8 = ps * 32 + lane;
                if (c8 < kChunks8) {
                    uint4 raw;
                    if constexpr (C::kChunksPerV == 1) {
                        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    } else {
                        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    }
                    raw_v[ps] = raw;
                    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        amax = fmaxf(amax, fabsf(__uint_as_float(words[i] << 16)));
                        amax = fmaxf(amax, fabsf(__uint_as_float(words[i] & 0xffff0000u)));
                    }
                } else {
                    raw_v[ps] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

        const float scale = (valid && amax > 0.0f)
                                ? (amax * (C::kFoldedB1 ? (1.0f / 448.0f) : (64.0f / 448.0f)))
                                : 0.0f;
        const float inv = (valid && amax > 0.0f) ? (448.0f / amax) : 0.0f;
        if (lane == 0) {
            sm.hs_smem[0][col] = scale;
            sm.hs_smem[1][col] = scale;
            sm.hs_smem[2][col] = scale;
        }

#pragma unroll
        for (int ps = 0; ps < kPasses; ++ps) {
            const int c8 = ps * 32 + lane;
            if (c8 < kChunks8) {
                std::uint32_t out_w[2];
                if (valid && amax > 0.0f) {
                    const std::uint32_t words[4] = {raw_v[ps].x, raw_v[ps].y, raw_v[ps].z, raw_v[ps].w};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        std::uint32_t w = 0u;
#pragma unroll
                        for (int pr = 0; pr < 2; ++pr) {
                            const std::uint32_t wd = words[2 * h + pr];
                            const float2 pair = make_float2(
                                __fmul_rn(__uint_as_float(wd << 16), inv),
                                __fmul_rn(__uint_as_float(wd & 0xffff0000u), inv));
                            const __nv_fp8x2_storage_t codes =
                                __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
                            w |= static_cast<std::uint32_t>(codes) << (16 * pr);
                        }
                        out_w[h] = w;
                    }
                } else {
                    out_w[0] = 0u;
                    out_w[1] = 0u;
                }
                const int kb = c8 * 8;
                const int g = kb >> 5;
                const int half = (kb >> 4) & 1;
                const int rem = kb & 15;
                const int dst_off = g * (BM * 32) + (col >> 3) * 256 + half * 128 + (col & 7) * 16 + rem;
                *reinterpret_cast<uint2*>(sm.h_smem + dst_off) = make_uint2(out_w[0], out_w[1]);
            }
        }
    }
    __syncthreads();
    fp4_common::fence_proxy_async();
}

template <class C, int OutMode>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w2_kernel(const __grid_constant__ HighTFp8Params p) {
    constexpr int BM = C::BM, NA = C::NA, WGS = C::WGS, G2 = C::G2, STAGES = C::STAGES, TPW = C::TPW;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int kSubG = C::kSubG, kSubStages = C::kSubStages;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W2Fp8Smem<C>& sm = *reinterpret_cast<W2Fp8Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    if constexpr (C::kFoldedB1) {
        init_b2_lut_smem(sm.b2_lut, tid);
    }
    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 1);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    fp4_common::pdl_wait();

    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix<BM>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * C::kChunksPerV;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const std::uint64_t evict = fp4_common::policy_evict_first();
        int global_stage = 0;
        for (;;) {
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / C::kChunksPerV;
                    int e, off, n, nv;
                    vfind_chunk<BM>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            __syncthreads();
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int ck = item % C::kChunksPerV;
            const int rt0 = ck * C::kChunkTiles;
            const int rt_end = min(rt0 + C::kChunkTiles, kRowTiles);
            const int steps_here = (rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const bool use_evict = (nv == 1);

            load_and_quant_h_smem_coop<C, OutMode>(p, sm, tid, off, n);

            const std::size_t exp_w2_base = static_cast<std::size_t>(e) * kRowTiles * C::B2;
            if (tid == 0) {
                for (int step = 0; step < steps_here; ++step) {
                    const int step_rt0 = rt0 + step * kTilesPerCta;
                    const int active_tiles = min(kTilesPerCta, rt_end - step_rt0);
#pragma unroll
                    for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                        const int s = global_stage % STAGES;
                        const int phase = (global_stage / STAGES) & 1;
                        if (global_stage >= STAGES) {
                            fp4_common::mbar_wait(&sm.empty[s], phase ^ 1);
                        }
                        const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWSubBytes);
                        const std::uint32_t m_tx = (ss == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaBytes) : 0u;
                        fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                        const int m_slot = (kSubStages == 1) ? s : (step & 1);
#pragma unroll
                        for (int ct = 0; ct < kTilesPerCta; ++ct) {
                            if (ct >= active_tiles) break;
                            const int rt = step_rt0 + ct;
                            const std::size_t blk_off = exp_w2_base + static_cast<std::size_t>(rt) * C::B2;
                            const std::uint8_t* w_src = p.w2 + blk_off + ss * C::kWSubBytes;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s]);
                            }
                            if (ss == 0) {
                                const std::uint8_t* m_src = p.w2 + blk_off + G2 * 1024;
                                if (use_evict) {
                                    fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s], evict);
                                } else {
                                    fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s]);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        __syncthreads();
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    // Consumer Warpgroups (wg = 1..WGS)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    std::uint32_t a0[4], a1[4];
    int global_stage = 0;

    for (;;) {
        __syncthreads();
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int ck = item % C::kChunksPerV;
        const int rt0 = ck * C::kChunkTiles;
        const int rt_end = min(rt0 + C::kChunkTiles, kRowTiles);
        const int steps_here = (rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];

        load_and_quant_h_smem_coop<C, OutMode>(p, sm, tid, off, n);

        auto store_w2_epi = [&](const float (&acc_t)[NA], float ws_lo, float ws_hi, int rt_id) __attribute__((always_inline)) {
            const int bar = 1 + cw;
            const int r0_loc = 16 * warp + (lane >> 2);  // 0..63
            constexpr int kColBlks = (BM + 15) / 16;
            if constexpr (OutMode == 1 || OutMode == 2) {
                auto* dst_base = static_cast<__nv_bfloat16*>(p.slots);
                auto* my_epi = reinterpret_cast<__nv_bfloat16*>(sm.epi[cw]);
                const int st_col0 = t >> 3;  // 0..15
                const int st_c8 = t & 7;
                const bool keep_slots_l2 = (p.rows <= 1024);
                constexpr int kColBlks32 = (BM + 31) / 32;
#pragma unroll
                for (int blk = 0; blk < kColBlks32; ++blk) {
                    const int col0 = blk * 32;
                    if (col0 >= n) break;
                    constexpr int kMaxJ = 4;
#pragma unroll
                    for (int j2 = 0; j2 < kMaxJ; ++j2) {
                        const int jj = blk * 4 + j2;
                        if (jj < BM / 8) {
#pragma unroll
                            for (int qq = 0; qq < 2; ++qq) {
                                const int lcol = j2 * 8 + 2 * quad + qq;
                                if constexpr (C::kFoldedB1) {
                                    const float hs = sm.hs_smem[0][col0 + lcol];
                                    my_epi[lcol * 64 + r0_loc] = __float2bfloat16_rn(acc_t[4 * jj + qq] * (ws_lo * hs));
                                    my_epi[lcol * 64 + r0_loc + 8] = __float2bfloat16_rn(acc_t[4 * jj + 2 + qq] * (ws_hi * hs));
                                } else if (p.h_fp8 != nullptr) {
                                    my_epi[lcol * 64 + r0_loc] = __float2bfloat16_rn(acc_t[4 * jj + qq]);
                                    my_epi[lcol * 64 + r0_loc + 8] = __float2bfloat16_rn(acc_t[4 * jj + 2 + qq]);
                                } else {
                                    const float hs = sm.hs_smem[0][col0 + lcol];
                                    my_epi[lcol * 64 + r0_loc] = __float2bfloat16_rn(acc_t[4 * jj + qq] * hs);
                                    my_epi[lcol * 64 + r0_loc + 8] = __float2bfloat16_rn(acc_t[4 * jj + 2 + qq] * hs);
                                }
                            }
                        }
                    }
                    named_bar(bar, 128);
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int sc = half * 16 + st_col0;
                        if (col0 + sc < n && col0 + sc < BM) {
                            const int slot = sm.slots_idx[col0 + sc];
                            const uint4 val = *reinterpret_cast<const uint4*>(my_epi + sc * 64 + st_c8 * 8);
                            __nv_bfloat16* out = dst_base + static_cast<std::size_t>(slot) * kHidden + rt_id * 64 + st_c8 * 8;
                            if constexpr (OutMode == 2) {
                                asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 0), "r"(val.x) : "memory");
                                asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 2), "r"(val.y) : "memory");
                                asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 4), "r"(val.z) : "memory");
                                asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 6), "r"(val.w) : "memory");
                            } else if (keep_slots_l2) {
                                asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                                             :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                            } else {
                                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                             :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                            }
                        }
                    }
                    named_bar(bar, 128);
                }
            } else {
                auto* dst_base = static_cast<float*>(p.slots);
                auto* my_epi = reinterpret_cast<float*>(sm.epi[cw]);
                const bool keep_slots_l2 = (p.rows <= 320);
#pragma unroll
                for (int blk = 0; blk < kColBlks; ++blk) {
                    const int col0 = blk * 16;
                    if (col0 >= n) break;
#pragma unroll
                    for (int j2 = 0; j2 < 2; ++j2) {
                        const int jj = blk * 2 + j2;
                        if (jj < BM / 8) {
#pragma unroll
                            for (int qq = 0; qq < 2; ++qq) {
                                const int lcol = j2 * 8 + 2 * quad + qq;
                                if constexpr (C::kFoldedB1) {
                                    const float hs = sm.hs_smem[0][col0 + lcol];
                                    my_epi[lcol * 64 + r0_loc] = acc_t[4 * jj + qq] * (ws_lo * hs);
                                    my_epi[lcol * 64 + r0_loc + 8] = acc_t[4 * jj + 2 + qq] * (ws_hi * hs);
                                } else if (p.h_fp8 != nullptr) {
                                    my_epi[lcol * 64 + r0_loc] = acc_t[4 * jj + qq];
                                    my_epi[lcol * 64 + r0_loc + 8] = acc_t[4 * jj + 2 + qq];
                                } else {
                                    const float hs = sm.hs_smem[0][col0 + lcol];
                                    my_epi[lcol * 64 + r0_loc] = acc_t[4 * jj + qq] * hs;
                                    my_epi[lcol * 64 + r0_loc + 8] = acc_t[4 * jj + 2 + qq] * hs;
                                }
                            }
                        }
                    }
                    named_bar(bar, 128);
#pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int idx = pass * 128 + t;
                        const int st_col = idx >> 4;
                        const int st_c4 = idx & 15;
                        if (col0 + st_col < n && col0 + st_col < BM) {
                            const int slot = sm.slots_idx[col0 + st_col];
                            const float4 val = *reinterpret_cast<const float4*>(my_epi + st_col * 64 + st_c4 * 4);
                            float* out = dst_base + static_cast<std::size_t>(slot) * kHidden + rt_id * 64 + st_c4 * 4;
                            if (keep_slots_l2) {
                                asm volatile("st.global.wb.v4.f32 [%0], {%1,%2,%3,%4};"
                                             :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                            } else {
                                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                                             :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                            }
                        }
                    }
                    named_bar(bar, 128);
                }
            }
        };

        for (int step = 0; step < steps_here; ++step) {
            const int rt_base = rt0 + step * kTilesPerCta + cw * TPW;
            const bool active_rt = (rt_base < rt_end);
            if (!active_rt) {
                for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                    const int s = global_stage % STAGES;
                    const int phase = (global_stage / STAGES) & 1;
                    fp4_common::mbar_wait(&sm.full[s], phase);
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
                continue;
            }

            if constexpr (C::kFoldedB1) {
                // BM >= 80: Zero-`part`, WGS=3, Path::b1 + SMEM b2_lut folded WGMMA (zero spills!)
                float acc[NA];
#pragma unroll
                for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

                constexpr int kMetaChunks = (G2 + 3) / 4;
                uint2 mv_all[kMetaChunks] = {};
                std::uint32_t max_l = 0u, max_h = 0u;
                const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);

#pragma unroll
                for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                    const int s = global_stage % STAGES;
                    const int phase = (global_stage / STAGES) & 1;
                    fp4_common::mbar_wait(&sm.full[s], phase);

                    if (ss == 0) {
                        const int m_slot = (kSubStages == 1) ? s : (step & 1);
#pragma unroll
                        for (int mc = 0; mc < kMetaChunks; ++mc) {
                            mv_all[mc] = *reinterpret_cast<const uint2*>(
                                sm.m_ring[m_slot][cw] + w4::meta_index(0, 4 * mc, G2, t, 0));
                        }
#pragma unroll
                        for (int mc = 0; mc < kMetaChunks; ++mc) {
                            std::uint32_t kl, kh;
                            meta4_max(mv_all[mc], kl, kh);
                            max_l = max(max_l, kl);
                            max_h = max(max_h, kh);
                        }
                    }

                    constexpr int kPairs = kSubG / 2;
                    constexpr bool kStreamW = (BM >= 80);
                    uint4 wv[kStreamW ? 1 : kPairs];
                    uint2 wt = make_uint2(0u, 0u);
                    if constexpr (!kStreamW) {
#pragma unroll
                        for (int pi = 0; pi < kPairs; ++pi) {
                            wv[pi] = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16);
                        }
                        if constexpr (kSubG % 2 == 1) {
                            wt = *reinterpret_cast<const uint2*>(sm.w_ring[s][cw] + kPairs * 2048 + t * 8);
                        }
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[s]);
                    }

                    const int g_base = ss * kSubG;
                    auto get_e = [&](int g_global, std::uint32_t& el, std::uint32_t& eh) {
                        const uint2 m = mv_all[g_global >> 2];
                        const std::uint32_t mw = ((g_global & 3) < 2) ? m.x : m.y;
                        const int sh = 16 * (g_global & 1);
                        el = (mw >> sh) & 0xffu;
                        eh = (mw >> (sh + 8)) & 0xffu;
                    };

#pragma unroll
                    for (int pi = 0; pi < kPairs; ++pi) {
                        const uint4 wvp = kStreamW
                                              ? *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16)
                                              : wv[pi];
                        if constexpr (kStreamW && (kSubG % 2 == 0)) {
                            if (pi == kPairs - 1) {
                                fp4_common::fence_proxy_async();
                                fp4_common::mbar_arrive(&sm.empty[s]);
                            }
                        }
                        const int g0 = g_base + 2 * pi;
                        const int g1 = g0 + 1;
                        std::uint32_t e0l, e0h, e1l, e1h;
                        get_e(g0, e0l, e0h);
                        decode_b1_lut(wvp.x, max_l - e0l, lut_bytes, a0[0], a0[2]);
                        decode_b1_lut(wvp.y, max_h - e0h, lut_bytes, a0[1], a0[3]);
                        fp4_common::wgmma_fence();
                        w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(sm.h_smem + g0 * BM * 32), acc);
                        fp4_common::wgmma_commit();
                        if (ss > 0 || pi > 0) {
                            fp4_common::wgmma_wait<1>();
                            post_wait_cfg_split(p.rows);
#pragma unroll
                            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                        }
                        get_e(g1, e1l, e1h);
                        decode_b1_lut(wvp.z, max_l - e1l, lut_bytes, a1[0], a1[2]);
                        decode_b1_lut(wvp.w, max_h - e1h, lut_bytes, a1[1], a1[3]);
                        fp4_common::wgmma_fence();
                        w4::MmaRs<BM>::template e4m3<1>(a1, bdesc_fp8(sm.h_smem + g1 * BM * 32), acc);
                        fp4_common::wgmma_commit();
                        fp4_common::wgmma_wait<1>();
                        post_wait_cfg_split(p.rows);
#pragma unroll
                        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                    }
                    if constexpr (kSubG % 2 == 1) {
                        if constexpr (kStreamW) {
                            wt = *reinterpret_cast<const uint2*>(sm.w_ring[s][cw] + kPairs * 2048 + t * 8);
                            fp4_common::fence_proxy_async();
                            fp4_common::mbar_arrive(&sm.empty[s]);
                        }
                        const int gt = g_base + 2 * kPairs;
                        std::uint32_t etl, eth;
                        get_e(gt, etl, eth);
                        decode_b1_lut(wt.x, max_l - etl, lut_bytes, a0[0], a0[2]);
                        decode_b1_lut(wt.y, max_h - eth, lut_bytes, a0[1], a0[3]);
                        fp4_common::wgmma_fence();
                        w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(sm.h_smem + gt * BM * 32), acc);
                        fp4_common::wgmma_commit();
                    }
                }
                fp4_common::wgmma_wait<0>();
                post_wait_cfg_split(p.rows);
                fp4_common::fence_regs(acc);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    fp4_common::fence_reg(a0[r]);
                    fp4_common::fence_reg(a1[r]);
                }
                store_w2_epi(acc, folded_wscale(max_l), folded_wscale(max_h), rt_base);
            } else if constexpr (TPW == 1) {
                float acc[NA];
                float part[2][NA];
#pragma unroll
                for (int i = 0; i < NA; ++i) {
                    acc[i] = 0.0f;
                    part[0][i] = 0.0f;
                    part[1][i] = 0.0f;
                }
                constexpr int kMetaChunks = (G2 + 3) / 4;
                constexpr bool kUseSmemMeta = (C::kMinCtas == 2 && kSubStages > 1);
                constexpr int kMcReg = kUseSmemMeta ? 1 : kMetaChunks;
                uint2 mv_all[kMcReg] = {};
                float prev_ws_l = 0.0f, prev_ws_h = 0.0f;
                const int m_slot_step = (step & 1);
                constexpr int kSegG = G2 / 3;
                float cur_hs[BM / 4];
                float prev_hs[BM / 4];
                auto load_seg_hs = [&](int seg, float (&dst_hs)[BM / 4]) __attribute__((always_inline)) {
#pragma unroll
                    for (int jj = 0; jj < BM / 8; ++jj) {
                        dst_hs[2 * jj + 0] = sm.hs_smem[seg][8 * jj + 2 * quad + 0];
                        dst_hs[2 * jj + 1] = sm.hs_smem[seg][8 * jj + 2 * quad + 1];
                    }
                };
                load_seg_hs(0, cur_hs);
#pragma unroll
                for (int i = 0; i < BM / 4; ++i) prev_hs[i] = cur_hs[i];

                auto get_w2_scale = [&](int g_global, float& ws_lo, float& ws_hi) __attribute__((always_inline)) {
                    if constexpr (kUseSmemMeta) {
                        const std::uint32_t pair16 = *reinterpret_cast<const std::uint16_t*>(
                            sm.m_ring[m_slot_step][cw] + w4::meta_index(0, g_global, G2, t, 0));
                        ws_lo = e8m0_byte_to_f32<0>(pair16);
                        ws_hi = e8m0_byte_to_f32<1>(pair16);
                    } else {
                        const uint2 m = mv_all[g_global >> 2];
                        const int sub_g = g_global & 3;
                        if (sub_g == 0) {
                            ws_lo = e8m0_byte_to_f32<0>(m.x);
                            ws_hi = e8m0_byte_to_f32<1>(m.x);
                        } else if (sub_g == 1) {
                            ws_lo = e8m0_byte_to_f32<2>(m.x);
                            ws_hi = e8m0_byte_to_f32<3>(m.x);
                        } else if (sub_g == 2) {
                            ws_lo = e8m0_byte_to_f32<0>(m.y);
                            ws_hi = e8m0_byte_to_f32<1>(m.y);
                        } else {
                            ws_lo = e8m0_byte_to_f32<2>(m.y);
                            ws_hi = e8m0_byte_to_f32<3>(m.y);
                        }
                    }
                };
                auto run_w2_g = [&](std::uint32_t wl, std::uint32_t wh, int g_global) __attribute__((always_inline)) {
                    const int cb = g_global & 1;
                    if (g_global > 0 && (g_global % kSegG) == 0) {
                        load_seg_hs(g_global / kSegG, cur_hs);
                    }
                    float wsl, wsh;
                    get_w2_scale(g_global, wsl, wsh);
                    if (cb == 0) {
                        decode_b1_pair(wl, wh, a0);
                        fp4_common::wgmma_fence();
                        wgmma_e4m3_zero<BM>(a0, bdesc_fp8(sm.h_smem + g_global * BM * 32), part[0]);
                        fp4_common::wgmma_commit();
                        fp4_common::wgmma_wait<1>();
                        fp4_common::fence_regs(part[1]);
#pragma unroll
                        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                        if (g_global > 0) {
                            if (p.h_fp8 != nullptr) {
                                promote_b1_hs<BM>(acc, part[1], prev_ws_l, prev_ws_h, prev_hs);
                            } else {
                                promote_b1<BM>(acc, part[1], prev_ws_l, prev_ws_h);
                            }
                        }
                    } else {
                        decode_b1_pair(wl, wh, a1);
                        fp4_common::wgmma_fence();
                        wgmma_e4m3_zero<BM>(a1, bdesc_fp8(sm.h_smem + g_global * BM * 32), part[1]);
                        fp4_common::wgmma_commit();
                        fp4_common::wgmma_wait<1>();
                        fp4_common::fence_regs(part[0]);
#pragma unroll
                        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                        if (p.h_fp8 != nullptr) {
                            promote_b1_hs<BM>(acc, part[0], prev_ws_l, prev_ws_h, prev_hs);
                        } else {
                            promote_b1<BM>(acc, part[0], prev_ws_l, prev_ws_h);
                        }
                    }
                    prev_ws_l = wsl;
                    prev_ws_h = wsh;
#pragma unroll
                    for (int i = 0; i < BM / 4; ++i) prev_hs[i] = cur_hs[i];
                };

#pragma unroll
                for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                    const int s = global_stage % STAGES;
                    const int phase = (global_stage / STAGES) & 1;
                    fp4_common::mbar_wait(&sm.full[s], phase);

                    if constexpr (!kUseSmemMeta) {
                        if (ss == 0) {
                            const int m_slot = (kSubStages == 1) ? s : (step & 1);
#pragma unroll
                            for (int mc = 0; mc < kMetaChunks; ++mc) {
                                mv_all[mc] = *reinterpret_cast<const uint2*>(
                                    sm.m_ring[m_slot][cw] + w4::meta_index(0, 4 * mc, G2, t, 0));
                            }
                        }
                    }
                    constexpr int kPairs = kSubG / 2;
                    uint4 wv[kPairs];
                    uint2 wt = make_uint2(0u, 0u);
#pragma unroll
                    for (int pi = 0; pi < kPairs; ++pi) {
                        wv[pi] = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16);
                    }
                    if constexpr (kSubG % 2 == 1) {
                        wt = *reinterpret_cast<const uint2*>(sm.w_ring[s][cw] + kPairs * 2048 + t * 8);
                    }
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[s]);

                    const int g_base = ss * kSubG;
#pragma unroll
                    for (int pi = 0; pi < kPairs; ++pi) {
                        run_w2_g(wv[pi].x, wv[pi].y, g_base + 2 * pi);
                        run_w2_g(wv[pi].z, wv[pi].w, g_base + 2 * pi + 1);
                    }
                    if constexpr (kSubG % 2 == 1) {
                        run_w2_g(wt.x, wt.y, g_base + 2 * kPairs);
                    }
                }
                fp4_common::wgmma_wait<0>();
                constexpr int kLastB = (G2 - 1) & 1;
                fp4_common::fence_regs(part[kLastB]);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    fp4_common::fence_reg(a0[r]);
                    fp4_common::fence_reg(a1[r]);
                }
                if (p.h_fp8 != nullptr) {
                    promote_b1_hs<BM>(acc, part[kLastB], prev_ws_l, prev_ws_h, prev_hs);
                } else {
                    promote_b1<BM>(acc, part[kLastB], prev_ws_l, prev_ws_h);
                }
                store_w2_epi(acc, 1.0f, 1.0f, rt_base);
            } else {
                // TPW == 2: 2 x 64-row output tiles per consumer WG (BN=256 at 2-CTA, BN=384 at 1-CTA)!
                // acc0 and acc1 alternate on shared part[2][NA] with the exact same h_smem B-descriptor!
                float acc0[NA], acc1[NA];
                float part[2][NA];
#pragma unroll
                for (int i = 0; i < NA; ++i) {
                    acc0[i] = 0.0f;
                    acc1[i] = 0.0f;
                    part[0][i] = 0.0f;
                    part[1][i] = 0.0f;
                }
                const int ct0 = cw * 2;
                const int ct1 = cw * 2 + 1;
                float prev_ws1_l = 0.0f, prev_ws1_h = 0.0f;
                constexpr bool kStreamW2 = (C::kMinCtas == 2) || (BM >= 48);
                constexpr int kSegG = G2 / 3;
                float cur_hs[BM / 4];
                float prev_hs[BM / 4];
                auto load_seg_hs = [&](int seg, float (&dst_hs)[BM / 4]) __attribute__((always_inline)) {
#pragma unroll
                    for (int jj = 0; jj < BM / 8; ++jj) {
                        dst_hs[2 * jj + 0] = sm.hs_smem[seg][8 * jj + 2 * quad + 0];
                        dst_hs[2 * jj + 1] = sm.hs_smem[seg][8 * jj + 2 * quad + 1];
                    }
                };
                load_seg_hs(0, cur_hs);
#pragma unroll
                for (int i = 0; i < BM / 4; ++i) prev_hs[i] = cur_hs[i];

                // For TP8 (kSubStages==1), cache the 3 metadata chunks (6 regs/tile) before early empty release.
                // For TP4 (kSubStages==3), sm.m_ring[step & 1] stays immutable for all 3 sub-stages -> zero mv regs!
                constexpr int kTp8Mc = (kSubStages == 1) ? ((G2 + 3) / 4) : 1;
                uint2 mv0_tp8[kTp8Mc] = {};
                uint2 mv1_tp8[kTp8Mc] = {};

                auto read_scale_tile = [&](int m_slot, int ct, const uint2 (&mv_arr)[kTp8Mc], int g_global, float& ws_lo, float& ws_hi) __attribute__((always_inline)) {
                    if constexpr (kSubStages == 1) {
                        const uint2 m = mv_arr[g_global >> 2];
                        const int sub_g = g_global & 3;
                        if (sub_g == 0) { ws_lo = e8m0_byte_to_f32<0>(m.x); ws_hi = e8m0_byte_to_f32<1>(m.x); }
                        else if (sub_g == 1) { ws_lo = e8m0_byte_to_f32<2>(m.x); ws_hi = e8m0_byte_to_f32<3>(m.x); }
                        else if (sub_g == 2) { ws_lo = e8m0_byte_to_f32<0>(m.y); ws_hi = e8m0_byte_to_f32<1>(m.y); }
                        else { ws_lo = e8m0_byte_to_f32<2>(m.y); ws_hi = e8m0_byte_to_f32<3>(m.y); }
                    } else {
                        const std::uint32_t pair16 = *reinterpret_cast<const std::uint16_t*>(
                            sm.m_ring[m_slot][ct] + w4::meta_index(0, g_global, G2, t, 0));
                        ws_lo = e8m0_byte_to_f32<0>(pair16);
                        ws_hi = e8m0_byte_to_f32<1>(pair16);
                    }
                };

                auto run_w2_g2 = [&](std::uint32_t w0l, std::uint32_t w0h, std::uint32_t w1l, std::uint32_t w1h,
                                     int m_slot, int g_global) __attribute__((always_inline)) {
                    const wgm::SharedDescriptor hb = bdesc_fp8(sm.h_smem + g_global * BM * 32);
                    if (g_global > 0 && (g_global % kSegG) == 0) {
                        load_seg_hs(g_global / kSegG, cur_hs);
                    }
                    float ws0l, ws0h, ws1l, ws1h;
                    read_scale_tile(m_slot, ct0, mv0_tp8, g_global, ws0l, ws0h);
                    read_scale_tile(m_slot, ct1, mv1_tp8, g_global, ws1l, ws1h);

                    // Tile 0 -> part[0]
                    decode_b1_pair(w0l, w0h, a0);
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM>(a0, hb, part[0]);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(part[1]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                    if (g_global > 0) {
                        if (p.h_fp8 != nullptr) {
                            promote_b1_hs<BM>(acc1, part[1], prev_ws1_l, prev_ws1_h, prev_hs);
                        } else {
                            promote_b1<BM>(acc1, part[1], prev_ws1_l, prev_ws1_h);
                        }
                    }
                    // Tile 1 -> part[1] (exact same h_smem B-descriptor!)
                    decode_b1_pair(w1l, w1h, a1);
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM>(a1, hb, part[1]);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(part[0]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                    if (p.h_fp8 != nullptr) {
                        promote_b1_hs<BM>(acc0, part[0], ws0l, ws0h, cur_hs);
                    } else {
                        promote_b1<BM>(acc0, part[0], ws0l, ws0h);
                    }

                    prev_ws1_l = ws1l;
                    prev_ws1_h = ws1h;
#pragma unroll
                    for (int i = 0; i < BM / 4; ++i) prev_hs[i] = cur_hs[i];
                };

#pragma unroll
                for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                    const int s = global_stage % STAGES;
                    const int phase = (global_stage / STAGES) & 1;
                    const int m_slot = (kSubStages == 1) ? s : (step & 1);
                    fp4_common::mbar_wait(&sm.full[s], phase);

                    if constexpr (kSubStages == 1) {
#pragma unroll
                        for (int mc = 0; mc < kTp8Mc; ++mc) {
                            mv0_tp8[mc] = *reinterpret_cast<const uint2*>(
                                sm.m_ring[m_slot][ct0] + w4::meta_index(0, 4 * mc, G2, t, 0));
                            mv1_tp8[mc] = *reinterpret_cast<const uint2*>(
                                sm.m_ring[m_slot][ct1] + w4::meta_index(0, 4 * mc, G2, t, 0));
                        }
                    }

                    constexpr int kPairs = kSubG / 2;
                    uint4 wv0[kStreamW2 ? 1 : kPairs];
                    uint4 wv1[kStreamW2 ? 1 : kPairs];
                    uint2 wt0 = make_uint2(0u, 0u), wt1 = make_uint2(0u, 0u);
                    if constexpr (!kStreamW2) {
#pragma unroll
                        for (int pi = 0; pi < kPairs; ++pi) {
                            wv0[pi] = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + pi * 2048 + t * 16);
                            wv1[pi] = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + pi * 2048 + t * 16);
                        }
                        if constexpr (kSubG % 2 == 1) {
                            wt0 = *reinterpret_cast<const uint2*>(sm.w_ring[s][ct0] + kPairs * 2048 + t * 8);
                            wt1 = *reinterpret_cast<const uint2*>(sm.w_ring[s][ct1] + kPairs * 2048 + t * 8);
                        }
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[s]);
                    }

                    const int g_base = ss * kSubG;
#pragma unroll
                    for (int pi = 0; pi < kPairs; ++pi) {
                        const uint4 wa = kStreamW2
                                             ? *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + pi * 2048 + t * 16)
                                             : wv0[pi];
                        const uint4 wb = kStreamW2
                                             ? *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + pi * 2048 + t * 16)
                                             : wv1[pi];
                        if constexpr (kStreamW2 && (kSubG % 2 == 0)) {
                            if (pi == kPairs - 1) {
                                fp4_common::fence_proxy_async();
                                fp4_common::mbar_arrive(&sm.empty[s]);
                            }
                        }
                        run_w2_g2(wa.x, wa.y, wb.x, wb.y, m_slot, g_base + 2 * pi);
                        run_w2_g2(wa.z, wa.w, wb.z, wb.w, m_slot, g_base + 2 * pi + 1);
                    }
                    if constexpr (kSubG % 2 == 1) {
                        if constexpr (kStreamW2) {
                            wt0 = *reinterpret_cast<const uint2*>(sm.w_ring[s][ct0] + kPairs * 2048 + t * 8);
                            wt1 = *reinterpret_cast<const uint2*>(sm.w_ring[s][ct1] + kPairs * 2048 + t * 8);
                            fp4_common::fence_proxy_async();
                            fp4_common::mbar_arrive(&sm.empty[s]);
                        }
                        run_w2_g2(wt0.x, wt0.y, wt1.x, wt1.y, m_slot, g_base + 2 * kPairs);
                    }
                }
                fp4_common::wgmma_wait<0>();
                fp4_common::fence_regs(part[1]);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    fp4_common::fence_reg(a0[r]);
                    fp4_common::fence_reg(a1[r]);
                }
                if (p.h_fp8 != nullptr) {
                    promote_b1_hs<BM>(acc1, part[1], prev_ws1_l, prev_ws1_h, prev_hs);
                } else {
                    promote_b1<BM>(acc1, part[1], prev_ws1_l, prev_ws1_h);
                }
                store_w2_epi(acc0, 1.0f, 1.0f, rt_base);
                store_w2_epi(acc1, 1.0f, 1.0f, rt_base + 1);
            }
        }
        __syncthreads();
    }

    __syncthreads();
    __syncthreads();
    fp4_common::pdl_trigger();
}

template <class C>
constexpr std::size_t w13_smem_bytes() {
    return sizeof(W13Fp8Smem<C>);
}

template <class C>
constexpr std::size_t w2_smem_bytes() {
    return sizeof(W2Fp8Smem<C>);
}

// ============================================================================
// Hybrid Per-Expert Multi-M-Tile Weight Reuse Kernels (BM_UNIT = 16, GM = 1..4)
// ============================================================================
// Eliminates redundant HBM weight reloads on Zipf-skewed realKV_div routing:
// - Cold experts (1..16 tokens): M=1 -> runs 1x BM=16 WGMMA + 16-row cp.async / h_smem (zero padding waste!)
// - Hot experts (17..64 tokens): M=2/3/4 -> loads & decodes B1->FP8 weights ONCE from HBM per K-block,
//   then reuses the decoded A-registers across M back-to-back m64n16k32 WGMMAs with a fixed 16-float
//   double-buffered partial (p0[8], p1[8]) -> zero spills, 2x-4x less HBM weight traffic!
// - Combined with LPT 4-bucket hot-first scheduling: super-hot experts (>64 tokens) execute their chunks
//   simultaneously across SMs (hitting L2 cache!), while cold experts cleanly balance the final tail wave.

template <int D_, int GM_ = 4, int WGS_ = 3, int STAGES_ = 4, int MIN_CTAS_ = 1, int TPW_ = 2, int BM_UNIT_ = 16>
struct W13MultiMCfg {
    static constexpr int D = D_;
    static constexpr int GM = GM_;
    static constexpr int BM_UNIT = BM_UNIT_;
    static constexpr int BM_MAX = GM * BM_UNIT;
    static constexpr int NA_UNIT = BM_UNIT / 2;
    static constexpr int kLog2Unit = (BM_UNIT == 8) ? 3 : 4;
    static constexpr int kUnitMask = BM_UNIT - 1;
    static constexpr int kXGroupBytes = BM_UNIT * 32;      // 256 (BM_UNIT=8) or 512 (BM_UNIT=16)
    static constexpr int WGS = WGS_;
    static constexpr int STAGES = STAGES_;
    static constexpr int kMinCtas = MIN_CTAS_;
    static constexpr int TPW = TPW_;
    static constexpr int kTilesPerCta = WGS * TPW;
    static constexpr int TILES = 2 * D / 64;  // 18 (TP4), 9 (TP8)
    static constexpr int TGROUPS = (TILES + kTilesPerCta - 1) / kTilesPerCta;
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kKStep = 128;
    static constexpr int kTotalStages = kHidden / kKStep;  // 40
    static constexpr int kXTileBytes = BM_UNIT * kKStep;   // 1024 or 2048 per M-tile
    static constexpr int kXStageBytes = GM * kXTileBytes;
    static constexpr int kWStageBytes = 4096;
    static constexpr int kMetaWinBytes = 1024;
    static constexpr int kProdRegs = (MIN_CTAS_ == 2) ? ((WGS == 3) ? 40 : 32) : 56;
    static constexpr int kConsRegs = (MIN_CTAS_ == 2) ? ((WGS == 2) ? 104 : 72) : ((WGS == 3) ? 152 : 224);
    static_assert(BM_UNIT == 8 || BM_UNIT == 16);
    static_assert(GM >= 2 && GM <= 4);
    static_assert(TPW == 1 || TPW == 2);
    static_assert(TPW == 1 || (TILES % 2 == 0));
    static_assert(STAGES <= 5);
    static_assert(kProdRegs + WGS * kConsRegs <= (MIN_CTAS_ == 2 ? 256 : 512));
};

template <class C>
struct W13MultiMSmem {
    alignas(1024) std::uint8_t x_ring[C::STAGES][C::GM][C::kXTileBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWStageBytes];
    alignas(256) std::uint8_t m_ring[2][C::kTilesPerCta][C::kMetaWinBytes];
    alignas(128) __nv_bfloat16 epi[C::WGS][C::BM_UNIT * 32 >= 8 * 64 ? C::BM_UNIT * 32 : 8 * 64];
    alignas(16) float s_wamax[C::WGS][4][8];
    int toks[C::BM_MAX];
    float colw[C::BM_MAX];
    float xsc[C::BM_MAX];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
};

template <class C, int M>
__device__ __forceinline__ void run_w13_multi_m_tpw2(
    const HighTFp8Params& p,
    W13MultiMSmem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int bar,
    int off,
    int n,
    int tg,
    int tile_base,
    int& global_stage) {
    constexpr int STAGES = C::STAGES;
    constexpr int BM_U = C::BM_UNIT;
    constexpr int NA_U = C::NA_UNIT;
    constexpr int kXG = C::kXGroupBytes;
    float acc0[M][NA_U], acc1[M][NA_U];
    float p0[NA_U], p1[NA_U];
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int i = 0; i < NA_U; ++i) {
            acc0[m][i] = 0.0f;
            acc1[m][i] = 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < NA_U; ++i) {
        p0[i] = 0.0f;
        p1[i] = 0.0f;
    }

    const int ct0 = cw * 2;
    const int ct1 = cw * 2 + 1;
    std::uint32_t a0[4], a1[4];

    int cur_s = global_stage % STAGES;
    int cur_phase = (global_stage / STAGES) & 1;
    mbar_wait_wg(&sm.full[cur_s], cur_phase);
    fp4_common::fence_proxy_async();
    uint2 mv0 = *reinterpret_cast<const uint2*>(
        sm.m_ring[0][ct0] + w4::meta_index(0, 0, kW1Window, t, 0));
    uint2 mv1 = *reinterpret_cast<const uint2*>(
        sm.m_ring[0][ct1] + w4::meta_index(0, 0, kW1Window, t, 0));
    uint4 w0a = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][ct0] + t * 16);
    uint4 w0b = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][ct1] + t * 16);
    decode_b1_pair(w0a.x, w0a.y, a0);

    int prev_s = -1;
    float prev_ws1_l = 0.0f, prev_ws1_h = 0.0f;

    // Issue one k32 group across both tiles and all M M-tiles.
    // Because 2*M is ALWAYS even, every group starts on p0 (slot 0) and ends in-flight on p1 (slot 2*M - 1).
    auto run_group_tpw2 = [&]<int G, bool IsLastGroup>(
        int s,
        int st,
        std::uint32_t w1_l,
        std::uint32_t w1_h,
        float ws0_l,
        float ws0_h,
        float ws1_l,
        float ws1_h,
        bool reload_hi_w) __attribute__((always_inline)) {
        // Tile 0 across m = 0..M-1 (slot = m), reusing decoded a0[4]!
        // m = 0 (slot 0 -> p0, retires p1 = prev tile1[M-1] and fences a1)
        fp4_common::wgmma_fence();
        wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.x_ring[s][0] + G * kXG), p0);
        fp4_common::wgmma_commit();
        fp4_common::wgmma_wait<1>();
        fp4_common::fence_regs(p1);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
        if (st > 0 || G > 0) {
            if constexpr (G == 0) {
                fp4_common::fence_proxy_async();
                fp4_common::mbar_arrive(&sm.empty[prev_s]);
            }
            promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);
        }
        // Remaining M-tiles of Tile 0 (m = 1..M-1)
        if constexpr (M >= 2) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.x_ring[s][1] + G * kXG), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc0[0], p0, ws0_l, ws0_h);
        }
        if constexpr (M >= 3) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.x_ring[s][2] + G * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
            promote_b1<BM_U>(acc0[1], p1, ws0_l, ws0_h);
        }
        if constexpr (M >= 4) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.x_ring[s][3] + G * kXG), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc0[2], p0, ws0_l, ws0_h);
        }

        // Tile 1: decode weight ONCE into a1[4], then sweep m = 0..M-1 (slot = M + m)!
        decode_b1_pair(w1_l, w1_h, a1);
        if constexpr (M == 1) {
            // Slot 1 -> p1, retires p0 = tile0[0]
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][0] + G * kXG), p1);
            fp4_common::wgmma_commit();
            if (reload_hi_w) {
                w0a = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + 2048 + t * 16);
                w0b = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + 2048 + t * 16);
            }
            if constexpr (!IsLastGroup) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM_U>(acc0[0], p0, ws0_l, ws0_h);
            }
        } else if constexpr (M == 2) {
            // Slot 2 -> p0 (retires p1 = tile0[1], fences a0)
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][0] + G * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[1], p1, ws0_l, ws0_h);
            // Slot 3 -> p1 (retires p0 = tile1[0])
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][1] + G * kXG), p1);
            fp4_common::wgmma_commit();
            if (reload_hi_w) {
                w0a = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + 2048 + t * 16);
                w0b = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + 2048 + t * 16);
            }
            if constexpr (!IsLastGroup) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc1[0], p0, ws1_l, ws1_h);
            }
        } else if constexpr (M == 3) {
            // Slot 3 -> p1 (retires p0 = tile0[2], fences a0)
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][0] + G * kXG), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[2], p0, ws0_l, ws0_h);
            // Slot 4 -> p0 (retires p1 = tile1[0])
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][1] + G * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
            promote_b1<BM_U>(acc1[0], p1, ws1_l, ws1_h);
            // Slot 5 -> p1 (retires p0 = tile1[1])
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][2] + G * kXG), p1);
            fp4_common::wgmma_commit();
            if (reload_hi_w) {
                w0a = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + 2048 + t * 16);
                w0b = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + 2048 + t * 16);
            }
            if constexpr (!IsLastGroup) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc1[1], p0, ws1_l, ws1_h);
            }
        } else {
            // M == 4:
            // Slot 4 -> p0 (retires p1 = tile0[3], fences a0)
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][0] + G * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[3], p1, ws0_l, ws0_h);
            // Slot 5 -> p1 (retires p0 = tile1[0])
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][1] + G * kXG), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc1[0], p0, ws1_l, ws1_h);
            // Slot 6 -> p0 (retires p1 = tile1[1])
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][2] + G * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
            promote_b1<BM_U>(acc1[1], p1, ws1_l, ws1_h);
            // Slot 7 -> p1 (retires p0 = tile1[2])
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][3] + G * kXG), p1);
            fp4_common::wgmma_commit();
            if (reload_hi_w) {
                w0a = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + 2048 + t * 16);
                w0b = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + 2048 + t * 16);
            }
            if constexpr (!IsLastGroup) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc1[2], p0, ws1_l, ws1_h);
            }
        }
        prev_ws1_l = ws1_l;
        prev_ws1_h = ws1_h;
    };

    for (int st = 0;; ++st, ++global_stage) {
        const int s = cur_s;
        // Group 0
        run_group_tpw2.template operator()<0, false>(
            s, st, w0b.x, w0b.y,
            e8m0_byte_to_f32<0>(mv0.x), e8m0_byte_to_f32<1>(mv0.x),
            e8m0_byte_to_f32<0>(mv1.x), e8m0_byte_to_f32<1>(mv1.x), false);
        // Group 1
        decode_b1_pair(w0a.z, w0a.w, a0);
        run_group_tpw2.template operator()<1, false>(
            s, st, w0b.z, w0b.w,
            e8m0_byte_to_f32<2>(mv0.x), e8m0_byte_to_f32<3>(mv0.x),
            e8m0_byte_to_f32<2>(mv1.x), e8m0_byte_to_f32<3>(mv1.x), true);
        // Group 2
        decode_b1_pair(w0a.x, w0a.y, a0);
        run_group_tpw2.template operator()<2, false>(
            s, st, w0b.x, w0b.y,
            e8m0_byte_to_f32<0>(mv0.y), e8m0_byte_to_f32<1>(mv0.y),
            e8m0_byte_to_f32<0>(mv1.y), e8m0_byte_to_f32<1>(mv1.y), false);
        // Group 3 (defers final wait<1> across mbar_wait(next_s) + SMEM load!)
        const float ws0_3l = e8m0_byte_to_f32<2>(mv0.y);
        const float ws0_3h = e8m0_byte_to_f32<3>(mv0.y);
        const float ws1_3l = e8m0_byte_to_f32<2>(mv1.y);
        const float ws1_3h = e8m0_byte_to_f32<3>(mv1.y);
        decode_b1_pair(w0a.z, w0a.w, a0);
        run_group_tpw2.template operator()<3, true>(
            s, st, w0b.z, w0b.w, ws0_3l, ws0_3h, ws1_3l, ws1_3h, false);
        prev_s = s;

        auto promote_deferred_p0 = [&]() __attribute__((always_inline)) {
            if constexpr (M == 1) {
                promote_b1<BM_U>(acc0[0], p0, ws0_3l, ws0_3h);
            } else {
                promote_b1<BM_U>(acc1[M - 2], p0, ws1_3l, ws1_3h);
            }
        };

        if (st + 1 == C::kTotalStages) {
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_deferred_p0();
            fp4_common::wgmma_wait<0>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                fp4_common::fence_reg(a0[r]);
                fp4_common::fence_reg(a1[r]);
            }
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[s]);
            promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);
            ++global_stage;
            break;
        }
        const int next_st = st + 1;
        const int next_gs = global_stage + 1;
        const int next_s = next_gs % STAGES;
        const int next_phase = (next_gs / STAGES) & 1;
        mbar_wait_wg(&sm.full[next_s], next_phase);
        fp4_common::fence_proxy_async();
        w0a = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct0] + t * 16);
        w0b = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct1] + t * 16);
        mv0 = *reinterpret_cast<const uint2*>(
            sm.m_ring[(next_st >> 2) & 1][ct0] + w4::meta_index(0, 4 * (next_st & 3), kW1Window, t, 0));
        mv1 = *reinterpret_cast<const uint2*>(
            sm.m_ring[(next_st >> 2) & 1][ct1] + w4::meta_index(0, 4 * (next_st & 3), kW1Window, t, 0));
        fp4_common::wgmma_wait<1>();
        fp4_common::fence_regs(p0);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
        promote_deferred_p0();
        decode_b1_pair(w0a.x, w0a.y, a0);
        cur_s = next_s;
    }

    if constexpr (C::TGROUPS == 3) {
        if (p.h_fp8 != nullptr) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
#pragma unroll
                for (int jj = 0; jj < BM_U / 8; ++jj) {
                    const int row_base = m * BM_U + jj * 8;
                    const int n_here = min(8, n - row_base);
                    if (n_here <= 0) break;
                    store_w13_h_fp8_tpw2_8rows<C::D, C::WGS, BM_U>(
                        p, sm.epi[cw], sm.s_wamax, sm.colw, sm.xsc,
                        acc0[m], acc1[m], 1.0f, 1.0f, 1.0f, 1.0f,
                        jj, cw, t, warp, lane, quad, off, row_base, n_here, tg, tile_base);
                }
            }
            return;
        }
    }
    auto store_tile_epi_m = [&](const float (&acc_m)[NA_U], int tile_id, int m_idx) __attribute__((always_inline)) {
        const int row_base = m_idx * BM_U;
        const int n_here = min(BM_U, n - row_base);
        if (n_here <= 0) return;
        const int ch = 8 * warp + (lane >> 2);
        __nv_bfloat16* my_epi = sm.epi[cw];
#pragma unroll
        for (int jj = 0; jj < BM_U / 8; ++jj) {
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int lcol = 8 * jj + 2 * quad + qq;
                if (lcol >= n_here) continue;
                const int col = row_base + lcol;
                const float xs = sm.xsc[col];
                float gv = fp4_common::bf16_round(acc_m[4 * jj + qq] * xs);
                float uv = fp4_common::bf16_round(acc_m[4 * jj + 2 + qq] * xs);
                uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                gv = fminf(gv, kSwigluLimit);
                const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
                const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
                my_epi[lcol * 32 + ch] = __float2bfloat16_rn(v);
            }
        }
        named_bar(bar, 128);
        const int total_v4 = n_here * 4;
        const bool keep_h_l2 = (p.rows <= 4096);
        for (int idx = t; idx < total_v4; idx += 128) {
            const int lcol = idx >> 2;
            const int c4 = idx & 3;
            const uint4 val = *reinterpret_cast<const uint4*>(my_epi + lcol * 32 + c4 * 8);
            __nv_bfloat16* dst = p.h_bf16 + static_cast<std::size_t>(off + row_base + lcol) * C::D + tile_id * 32 + c4 * 8;
            if (keep_h_l2) {
                asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
            } else {
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
            }
        }
        named_bar(bar, 128);
    };
#pragma unroll
    for (int m = 0; m < M; ++m) {
        store_tile_epi_m(acc0[m], tile_base, m);
        store_tile_epi_m(acc1[m], tile_base + 1, m);
    }
}

template <class C, int M>
__device__ __forceinline__ void run_w13_multi_m_tpw1(
    const HighTFp8Params& p,
    W13MultiMSmem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int bar,
    int off,
    int n,
    int tg,
    int tile_base,
    int& global_stage) {
    constexpr int STAGES = C::STAGES;
    constexpr int BM_U = C::BM_UNIT;
    constexpr int NA_U = C::NA_UNIT;
    constexpr int kXG = C::kXGroupBytes;
    float acc[M][NA_U];
    float p0[NA_U], p1[NA_U];
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int i = 0; i < NA_U; ++i) acc[m][i] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < NA_U; ++i) {
        p0[i] = 0.0f;
        p1[i] = 0.0f;
    }

    std::uint32_t a0[4], a1[4];
    int cur_s = global_stage % STAGES;
    int cur_phase = (global_stage / STAGES) & 1;
    fp4_common::mbar_wait(&sm.full[cur_s], cur_phase);
    fp4_common::fence_proxy_async();
    uint2 mv = *reinterpret_cast<const uint2*>(
        sm.m_ring[0][cw] + w4::meta_index(0, 0, kW1Window, t, 0));
    uint4 wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][cw] + t * 16);
    decode_b1_pair(wv0.x, wv0.y, a0);

    int prev_s = -1;
    float prev_ws_l = 0.0f, prev_ws_h = 0.0f;

    auto run_pair_tpw1 = [&]<int G0, bool IsLastPair>(
        int s,
        int st,
        std::uint32_t w1_l,
        std::uint32_t w1_h,
        float ws0_l,
        float ws0_h,
        float ws1_l,
        float ws1_h) __attribute__((always_inline)) {
        // Even group G0 across m = 0..M-1 (slot = m), reusing a0
        fp4_common::wgmma_fence();
        wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.x_ring[s][0] + G0 * kXG), p0);
        fp4_common::wgmma_commit();
        fp4_common::wgmma_wait<1>();
        fp4_common::fence_regs(p1);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
        if (st > 0 || G0 > 0) {
            if constexpr (G0 == 0) {
                fp4_common::fence_proxy_async();
                fp4_common::mbar_arrive(&sm.empty[prev_s]);
            }
            promote_b1<BM_U>(acc[M - 1], p1, prev_ws_l, prev_ws_h);
        }
        if constexpr (M >= 2) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.x_ring[s][1] + G0 * kXG), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc[0], p0, ws0_l, ws0_h);
        }
        if constexpr (M >= 3) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.x_ring[s][2] + G0 * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
            promote_b1<BM_U>(acc[1], p1, ws0_l, ws0_h);
        }
        if constexpr (M >= 4) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.x_ring[s][3] + G0 * kXG), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc[2], p0, ws0_l, ws0_h);
        }

        // Odd group G0+1 across m = 0..M-1 (slot = M + m), reusing a1
        constexpr int G1 = G0 + 1;
        decode_b1_pair(w1_l, w1_h, a1);
        if constexpr (M == 1) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][0] + G1 * kXG), p1);
            fp4_common::wgmma_commit();
            if constexpr (!IsLastPair) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM_U>(acc[0], p0, ws0_l, ws0_h);
            }
        } else if constexpr (M == 2) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][0] + G1 * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc[1], p1, ws0_l, ws0_h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][1] + G1 * kXG), p1);
            fp4_common::wgmma_commit();
            if constexpr (!IsLastPair) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc[0], p0, ws1_l, ws1_h);
            }
        } else if constexpr (M == 3) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][0] + G1 * kXG), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc[2], p0, ws0_l, ws0_h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][1] + G1 * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
            promote_b1<BM_U>(acc[0], p1, ws1_l, ws1_h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][2] + G1 * kXG), p1);
            fp4_common::wgmma_commit();
            if constexpr (!IsLastPair) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc[1], p0, ws1_l, ws1_h);
            }
        } else {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][0] + G1 * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc[3], p1, ws0_l, ws0_h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][1] + G1 * kXG), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc[0], p0, ws1_l, ws1_h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][2] + G1 * kXG), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
            promote_b1<BM_U>(acc[1], p1, ws1_l, ws1_h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.x_ring[s][3] + G1 * kXG), p1);
            fp4_common::wgmma_commit();
            if constexpr (!IsLastPair) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc[2], p0, ws1_l, ws1_h);
            }
        }
        prev_ws_l = ws1_l;
        prev_ws_h = ws1_h;
    };

    for (int st = 0;; ++st, ++global_stage) {
        const int s = cur_s;
        run_pair_tpw1.template operator()<0, false>(
            s, st, wv0.z, wv0.w,
            e8m0_byte_to_f32<0>(mv.x), e8m0_byte_to_f32<1>(mv.x),
            e8m0_byte_to_f32<2>(mv.x), e8m0_byte_to_f32<3>(mv.x));
        const uint4 wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + 2048 + t * 16);
        const float ws2_l = e8m0_byte_to_f32<0>(mv.y);
        const float ws2_h = e8m0_byte_to_f32<1>(mv.y);
        const float ws3_l = e8m0_byte_to_f32<2>(mv.y);
        const float ws3_h = e8m0_byte_to_f32<3>(mv.y);
        decode_b1_pair(wv1.x, wv1.y, a0);
        run_pair_tpw1.template operator()<2, true>(s, st, wv1.z, wv1.w, ws2_l, ws2_h, ws3_l, ws3_h);
        prev_s = s;

        auto promote_deferred_p0 = [&]() __attribute__((always_inline)) {
            if constexpr (M == 1) {
                promote_b1<BM_U>(acc[0], p0, ws2_l, ws2_h);
            } else {
                promote_b1<BM_U>(acc[M - 2], p0, ws3_l, ws3_h);
            }
        };

        if (st + 1 == C::kTotalStages) {
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_deferred_p0();
            fp4_common::wgmma_wait<0>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                fp4_common::fence_reg(a0[r]);
                fp4_common::fence_reg(a1[r]);
            }
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[s]);
            promote_b1<BM_U>(acc[M - 1], p1, prev_ws_l, prev_ws_h);
            ++global_stage;
            break;
        }
        const int next_st = st + 1;
        const int next_gs = global_stage + 1;
        const int next_s = next_gs % STAGES;
        const int next_phase = (next_gs / STAGES) & 1;
        fp4_common::mbar_wait(&sm.full[next_s], next_phase);
        fp4_common::fence_proxy_async();
        wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + t * 16);
        mv = *reinterpret_cast<const uint2*>(
            sm.m_ring[(next_st >> 2) & 1][cw] + w4::meta_index(0, 4 * (next_st & 3), kW1Window, t, 0));
        fp4_common::wgmma_wait<1>();
        fp4_common::fence_regs(p0);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
        promote_deferred_p0();
        decode_b1_pair(wv0.x, wv0.y, a0);
        cur_s = next_s;
    }

    if constexpr (C::TGROUPS == 3) {
        if (p.h_fp8 != nullptr) {
#pragma unroll
            for (int m_idx = 0; m_idx < M; ++m_idx) {
#pragma unroll
                for (int jj = 0; jj < BM_U / 8; ++jj) {
                    const int row_base = m_idx * BM_U + jj * 8;
                    const int n_here = min(8, n - row_base);
                    if (n_here <= 0) break;
                    store_w13_h_fp8_tpw1_8rows<C::D, C::WGS, BM_U>(
                        p, sm.epi[cw], sm.s_wamax, sm.colw, sm.xsc,
                        acc[m_idx], 1.0f, 1.0f,
                        jj, cw, t, warp, lane, quad, off, row_base, n_here, tg, tile_base);
                }
            }
            return;
        }
    }

    const int ch = 8 * warp + (lane >> 2);
    __nv_bfloat16* my_epi = sm.epi[cw];
    const bool keep_h_l2 = (p.rows <= 4096);
#pragma unroll
    for (int m_idx = 0; m_idx < M; ++m_idx) {
        const int row_base = m_idx * BM_U;
        const int n_here = min(BM_U, n - row_base);
        if (n_here <= 0) continue;
#pragma unroll
        for (int jj = 0; jj < BM_U / 8; ++jj) {
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int lcol = 8 * jj + 2 * quad + qq;
                if (lcol >= n_here) continue;
                const int col = row_base + lcol;
                const float xs = sm.xsc[col];
                float gv = fp4_common::bf16_round(acc[m_idx][4 * jj + qq] * xs);
                float uv = fp4_common::bf16_round(acc[m_idx][4 * jj + 2 + qq] * xs);
                uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                gv = fminf(gv, kSwigluLimit);
                const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
                const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
                my_epi[lcol * 32 + ch] = __float2bfloat16_rn(v);
            }
        }
        named_bar(bar, 128);
        const int total_v4 = n_here * 4;
        for (int idx = t; idx < total_v4; idx += 128) {
            const int lcol = idx >> 2;
            const int c4 = idx & 3;
            const uint4 val = *reinterpret_cast<const uint4*>(my_epi + lcol * 32 + c4 * 8);
            __nv_bfloat16* dst = p.h_bf16 + static_cast<std::size_t>(off + row_base + lcol) * C::D + tile_base * 32 + c4 * 8;
            if (keep_h_l2) {
                asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
            } else {
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
            }
        }
        named_bar(bar, 128);
    }
}

template <class C>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w13_multi_m_kernel(
    const __grid_constant__ HighTFp8Params p) {
    constexpr int GM = C::GM, BM_MAX = C::BM_MAX, WGS = C::WGS, STAGES = C::STAGES, TPW = C::TPW;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int TILES = C::TILES, TGROUPS = C::TGROUPS;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W13MultiMSmem<C>& sm = *reinterpret_cast<W13MultiMSmem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 129);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    fp4_common::pdl_wait();

    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix<BM_MAX, C::BM_UNIT>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * TGROUPS;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int q = lane & 7;
        const int g_loc = q >> 1;                  // 0..3
        const int half = q & 1;                    // 0..1
        const int m_half = (C::BM_UNIT == 8) ? (warp >> 1) : 0;
        const int r_loc = (C::BM_UNIT == 8) ? ((warp & 1) * 4 + (lane >> 3)) : (warp * 4 + (lane >> 3));
        const int r8_loc = r_loc >> 3;
        const int r_in8 = r_loc & 7;
        const int x_dst_lane_off = g_loc * C::kXGroupBytes + r8_loc * 256 + half * 128 + r_in8 * 16;
        const std::uint64_t evict = fp4_common::policy_evict_first();
        const std::uint8_t* x_u8 = p.x_fp8 + q * 16;

        int global_stage = 0;
        for (;;) {
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / TGROUPS;
                    int e, off, n, nv;
                    vfind_chunk<BM_MAX>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            __syncthreads();
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int tg = item % TGROUPS;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const int m_tiles = (n + C::BM_UNIT - 1) >> C::kLog2Unit;
            const int n_pad = m_tiles << C::kLog2Unit;
            const bool use_evict = (nv == 1);

            for (int idx = tid; idx < n_pad; idx += 128) {
                if (idx < n) {
                    const int slot = p.sorted_slot[off + idx];
                    const int tok = slot / p.top_k;
                    sm.toks[idx] = tok;
                    sm.colw[idx] = p.topk_weight[slot];
                    sm.xsc[idx] = p.x_scale[tok] * 64.0f;
                } else {
                    sm.toks[idx] = 0;
                    sm.colw[idx] = 0.0f;
                    sm.xsc[idx] = 0.0f;
                }
            }
            __syncthreads();

            const std::size_t exp_w13_base =
                static_cast<std::size_t>(e) * TILES * kWinCount * kB13BlockBytes;
            const int tile0 = tg * kTilesPerCta;
            const int active_tiles = min(kTilesPerCta, TILES - tile0);

            for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                if (global_stage >= STAGES) {
                    fp4_common::mbar_wait(&sm.empty[s], phase ^ 1);
                }

                const int win = st >> 2;
                const int sub = st & 3;
                const int k_byte_off = st * 128;

                if (tid == 0) {
                    const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWStageBytes);
                    const std::uint32_t m_tx = (sub == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaWinBytes) : 0u;
                    fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                    const int m_slot = win & 1;
#pragma unroll
                    for (int ct = 0; ct < kTilesPerCta; ++ct) {
                        if (ct >= active_tiles) break;
                        const std::size_t blk_off =
                            exp_w13_base + (static_cast<std::size_t>(tile0 + ct) * kWinCount + win) * kB13BlockBytes;
                        const std::uint8_t* w_src = p.w13 + blk_off + sub * C::kWStageBytes;
                        if (use_evict) {
                            fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s], evict);
                        } else {
                            fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s]);
                        }
                        if (sub == 0) {
                            const std::uint8_t* m_src = p.w13 + blk_off + kW1Window * 1024;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s]);
                            }
                        }
                    }
                }

                const std::uint8_t* x_src_k = x_u8 + k_byte_off;
                if constexpr (C::BM_UNIT == 8) {
                    for (int m0 = 0; m0 < m_tiles; m0 += 2) {
                        const int m = m0 + m_half;
                        if (m < m_tiles) {
                            const int col = (m << 3) + r_loc;
                            const bool valid = (col < n);
                            const int tok = sm.toks[col];
                            const std::uint32_t dst = smem_u32(sm.x_ring[s][m] + x_dst_lane_off);
                            const std::uint8_t* src = x_src_k + static_cast<std::size_t>(tok) * kHidden;
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                         :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
                        }
                    }
                } else {
                    for (int m = 0; m < m_tiles; ++m) {
                        const int col = (m << 4) + r_loc;
                        const bool valid = (col < n);
                        const int tok = sm.toks[col];
                        const std::uint32_t dst = smem_u32(sm.x_ring[s][m] + x_dst_lane_off);
                        const std::uint8_t* src = x_src_k + static_cast<std::size_t>(tok) * kHidden;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
                    }
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                             :: "r"(smem_u32(&sm.full[s])) : "memory");
            }
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        __syncthreads();
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    // Consumer Warpgroups (wg = 1..WGS)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    const int bar = 1 + cw;

    int global_stage = 0;
    for (;;) {
        __syncthreads();
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int tg = item % TGROUPS;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];
        const int tile_base = tg * kTilesPerCta + cw * TPW;
        __syncthreads();

        if constexpr (TILES % kTilesPerCta != 0) {
            if (tile_base >= TILES) {
                for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                    const int s = global_stage % STAGES;
                    const int phase = (global_stage / STAGES) & 1;
                    fp4_common::mbar_wait(&sm.full[s], phase);
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
                continue;
            }
        }

        const int m_tiles = (n + C::BM_UNIT - 1) >> C::kLog2Unit;
        if constexpr (TPW == 2) {
            if (m_tiles == 1) {
                run_w13_multi_m_tpw2<C, 1>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
            } else if (m_tiles == 2 || GM == 2) {
                run_w13_multi_m_tpw2<C, 2>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
            } else if constexpr (GM >= 3) {
                if (m_tiles == 3 || GM == 3) {
                    run_w13_multi_m_tpw2<C, 3>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
                } else if constexpr (GM >= 4) {
                    run_w13_multi_m_tpw2<C, 4>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
                }
            }
        } else {
            if (m_tiles == 1) {
                run_w13_multi_m_tpw1<C, 1>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
            } else if (m_tiles == 2 || GM == 2) {
                run_w13_multi_m_tpw1<C, 2>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
            } else if constexpr (GM >= 3) {
                if (m_tiles == 3 || GM == 3) {
                    run_w13_multi_m_tpw1<C, 3>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
                } else if constexpr (GM >= 4) {
                    run_w13_multi_m_tpw1<C, 4>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
                }
            }
        }
    }

    __syncthreads();
    __syncthreads();
    fp4_common::pdl_trigger();
}

// ============================================================================
// Hybrid Per-Expert Multi-M-Tile W2 Kernel (BM_UNIT = 16, GM = 1..4)
// ============================================================================
template <int D_, int GM_ = 4, int WGS_ = 3, int CHUNK_TILES_ = 40, int STAGES_ = 3, int MIN_CTAS_ = 1, int TPW_ = 2, int BM_UNIT_ = 16>
struct W2MultiMCfg {
    static constexpr int D = D_;
    static constexpr int GM = GM_;
    static constexpr int BM_UNIT = BM_UNIT_;
    static constexpr int BM_MAX = GM * BM_UNIT;
    static constexpr int NA_UNIT = BM_UNIT / 2;
    static constexpr int kLog2Unit = (BM_UNIT == 8) ? 3 : 4;
    static constexpr int kUnitMask = BM_UNIT - 1;
    static constexpr int kXGroupBytes = BM_UNIT * 32;  // 256 (BM_UNIT=8) or 512 (BM_UNIT=16)
    static constexpr int WGS = WGS_;
    static constexpr int kMinCtas = MIN_CTAS_;
    static constexpr int TPW = TPW_;
    static constexpr int kTilesPerCta = WGS * TPW;
    static constexpr int G2 = D / 32;  // 18 (TP4), 9 (TP8)
    static constexpr int B2 = w2_block_bytes(G2);
    static constexpr int kChunkTiles = CHUNK_TILES_;
    static constexpr int kChunksPerV = (kRowTiles + kChunkTiles - 1) / kChunkTiles;
    static constexpr int kSubG = (G2 == 18) ? 6 : 9;
    static constexpr int kSubStages = G2 / kSubG;
    static constexpr int kMetaSlots = (kSubStages == 1) ? STAGES_ : 2;
    static constexpr int kWSubBytes = kSubG * 1024;
    static constexpr int kMetaBytes = ((G2 + 3) / 4) * 256;
    static constexpr int STAGES = STAGES_;
    static constexpr int kHMTileBytes = G2 * kXGroupBytes;  // BM_UNIT rows x D bytes
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kProdRegs = (MIN_CTAS_ == 2) ? ((WGS == 3) ? 40 : 32) : 56;
    static constexpr int kConsRegs = (MIN_CTAS_ == 2) ? ((WGS == 2) ? 104 : 72) : ((WGS == 3) ? 152 : 224);
    static_assert(BM_UNIT == 8 || BM_UNIT == 16);
    static_assert(G2 % kSubG == 0);
    static_assert(GM >= 2 && GM <= 4);
    static_assert(TPW == 1 || TPW == 2);
    static_assert(TPW == 1 || (kRowTiles % 2 == 0 && CHUNK_TILES_ % 2 == 0));
    static_assert(kProdRegs + WGS * kConsRegs <= (MIN_CTAS_ == 2 ? 256 : 512));
};

template <class C>
struct W2MultiMSmem {
    alignas(1024) std::uint8_t h_smem[C::GM][C::kHMTileBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWSubBytes];
    alignas(256) std::uint8_t m_ring[C::kMetaSlots][C::kTilesPerCta][C::kMetaBytes];
    alignas(128) float hs_r01[C::BM_MAX];
    alignas(128) float hs_r12[C::BM_MAX];
    alignas(128) float hs_final[C::BM_MAX];
    alignas(128) std::uint8_t hs_mask[C::BM_MAX];
    alignas(128) std::uint8_t epi[C::WGS][C::BM_UNIT * 64 * 4];  // 2KB (BM_UNIT=8) or 4KB (BM_UNIT=16) / WG
    int slots_idx[C::BM_MAX];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
};

template <class C, int OutMode = 0>
__device__ __forceinline__ void load_and_quant_h_multi_m_coop(
    const HighTFp8Params& p,
    W2MultiMSmem<C>& sm,
    int tid,
    int off,
    int n,
    int m_tiles) {
    constexpr int D = C::D;
    constexpr int kChunks8 = D / 8;                // 72 (TP4), 36 (TP8)
    constexpr int kPasses = (kChunks8 + 31) / 32;  // 3 (TP4), 2 (TP8)
    constexpr int kNumWarps = C::kThreads >> 5;
    const int n_pad = m_tiles << C::kLog2Unit;

    if (tid < n_pad) {
        if (tid < n) {
            const int sl = p.sorted_slot[off + tid];
            sm.slots_idx[tid] = (OutMode >= 2) ? (sl / p.top_k) : sl;
        } else {
            sm.slots_idx[tid] = 0;
        }
    }

    if (p.h_fp8 != nullptr) {
        if (tid < n_pad) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            if (tid < n) {
                const std::size_t sb = static_cast<std::size_t>(off + tid) * 3;
                s0 = p.h_scale[sb + 0];
                s1 = p.h_scale[sb + 1];
                s2 = p.h_scale[sb + 2];
            }
            const bool any_nonfin = !isfinite(s0) || !isfinite(s1) || !isfinite(s2);
            const float smax = fmaxf(s0, fmaxf(s1, s2));
            if (any_nonfin) {
                sm.hs_mask[tid] = 0u;
                sm.hs_r01[tid] = 1.0f;
                sm.hs_r12[tid] = 1.0f;
                sm.hs_final[tid] = s0 + s1 + s2;
            } else if (smax > 0.0f) {
                const float thr = smax * 1.0e-6f;
                const float e0 = (s0 >= thr) ? s0 : 0.0f;
                const float e1 = (s1 >= thr) ? s1 : 0.0f;
                const float e2 = (s2 >= thr) ? s2 : 0.0f;
                sm.hs_mask[tid] = static_cast<std::uint8_t>(
                    ((e0 > 0.0f) ? 1u : 0u) | ((e1 > 0.0f) ? 2u : 0u) | ((e2 > 0.0f) ? 4u : 0u));
                float c = e0;
                if (e1 > 0.0f) {
                    sm.hs_r01[tid] = c / e1;
                    c = e1;
                } else {
                    sm.hs_r01[tid] = 1.0f;
                }
                if (e2 > 0.0f) {
                    sm.hs_r12[tid] = c / e2;
                    c = e2;
                } else {
                    sm.hs_r12[tid] = 1.0f;
                }
                sm.hs_final[tid] = c * 64.0f;
            } else {
                sm.hs_mask[tid] = 0u;
                sm.hs_r01[tid] = 1.0f;
                sm.hs_r12[tid] = 1.0f;
                sm.hs_final[tid] = 0.0f;
            }
        }
        __syncthreads();
        constexpr int kChunks16 = D / 16;
        constexpr int kC16PerSeg = kChunks16 / 3;
        const int total_c16 = n_pad * kChunks16;
        for (int idx = tid; idx < total_c16; idx += C::kThreads) {
            const int col = idx / kChunks16;
            const int c16 = idx - col * kChunks16;
            const int seg = c16 / kC16PerSeg;
            const bool valid = ((sm.hs_mask[col] >> seg) & 1u) != 0u;
            const int m_idx = col >> C::kLog2Unit;
            const int lcol = col & C::kUnitMask;
            const int g = c16 >> 1;
            const int half = c16 & 1;
            const int dst_off = g * C::kXGroupBytes + (lcol >> 3) * 256 + half * 128 + (lcol & 7) * 16;
            const std::uint32_t dst = smem_u32(sm.h_smem[m_idx] + dst_off);
            const std::uint8_t* src = p.h_fp8 + static_cast<std::size_t>(off + (valid ? col : 0)) * D + c16 * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        fp4_common::fence_proxy_async();
        return;
    }

    const int g_warp = tid >> 5;
    const int lane = tid & 31;

    for (int col = g_warp; col < n_pad; col += kNumWarps) {
        const bool valid = (col < n);
        uint4 raw_v[kPasses];
        float amax = 0.0f;

        if (valid) {
            const __nv_bfloat16* row_ptr = p.h_bf16 + static_cast<std::size_t>(off + col) * D;
#pragma unroll
            for (int ps = 0; ps < kPasses; ++ps) {
                const int c8 = ps * 32 + lane;
                if (c8 < kChunks8) {
                    uint4 raw;
                    if constexpr (C::kChunksPerV == 1) {
                        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    } else {
                        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    }
                    raw_v[ps] = raw;
                    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        amax = fmaxf(amax, fabsf(__uint_as_float(words[i] << 16)));
                        amax = fmaxf(amax, fabsf(__uint_as_float(words[i] & 0xffff0000u)));
                    }
                } else {
                    raw_v[ps] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

        const float scale = (valid && amax > 0.0f) ? (amax * (64.0f / 448.0f)) : 0.0f;
        const float inv = (valid && amax > 0.0f) ? (448.0f / amax) : 0.0f;
        if (lane == 0) {
            sm.hs_r01[col] = 1.0f;
            sm.hs_r12[col] = 1.0f;
            sm.hs_final[col] = scale;
        }

        const int m_idx = col >> C::kLog2Unit;
        const int lcol = col & C::kUnitMask;
#pragma unroll
        for (int ps = 0; ps < kPasses; ++ps) {
            const int c8 = ps * 32 + lane;
            if (c8 < kChunks8) {
                std::uint32_t out_w[2];
                if (valid && amax > 0.0f) {
                    const std::uint32_t words[4] = {raw_v[ps].x, raw_v[ps].y, raw_v[ps].z, raw_v[ps].w};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        std::uint32_t w = 0u;
#pragma unroll
                        for (int pr = 0; pr < 2; ++pr) {
                            const std::uint32_t wd = words[2 * h + pr];
                            const float2 pair = make_float2(
                                __fmul_rn(__uint_as_float(wd << 16), inv),
                                __fmul_rn(__uint_as_float(wd & 0xffff0000u), inv));
                            const __nv_fp8x2_storage_t codes =
                                __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
                            w |= static_cast<std::uint32_t>(codes) << (16 * pr);
                        }
                        out_w[h] = w;
                    }
                } else {
                    out_w[0] = 0u;
                    out_w[1] = 0u;
                }
                const int kb = c8 * 8;
                const int g = kb >> 5;
                const int half = (kb >> 4) & 1;
                const int rem = kb & 15;
                const int dst_off = g * C::kXGroupBytes + (lcol >> 3) * 256 + half * 128 + (lcol & 7) * 16 + rem;
                *reinterpret_cast<uint2*>(sm.h_smem[m_idx] + dst_off) = make_uint2(out_w[0], out_w[1]);
            }
        }
    }
    __syncthreads();
    fp4_common::fence_proxy_async();
}

template <class C, int OutMode>
__device__ __forceinline__ void store_w2_multi_m_epi(
    const HighTFp8Params& p,
    W2MultiMSmem<C>& sm,
    const float (&acc_m)[C::NA_UNIT],
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int rt_id,
    int m_idx) {
    constexpr int BM_U = C::BM_UNIT;
    const int row_base = m_idx * BM_U;
    if (row_base >= n) return;
    const int bar = 1 + cw;
    const int r0_loc = 16 * warp + (lane >> 2);  // 0..63
    if constexpr (OutMode == 1 || OutMode == 2) {
        auto* dst_base = static_cast<__nv_bfloat16*>(p.slots);
        auto* my_epi = reinterpret_cast<__nv_bfloat16*>(sm.epi[cw]);
        const int st_col = t >> 3;  // 0..15
        const int st_c8 = t & 7;    // 0..7
        const bool keep_slots_l2 = (p.rows <= 1024);
#pragma unroll
        for (int jj = 0; jj < BM_U / 8; ++jj) {
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int lcol = jj * 8 + 2 * quad + qq;
                const float hs = sm.hs_final[row_base + lcol];
                my_epi[lcol * 64 + r0_loc] = __float2bfloat16_rn(acc_m[4 * jj + qq] * hs);
                my_epi[lcol * 64 + r0_loc + 8] = __float2bfloat16_rn(acc_m[4 * jj + 2 + qq] * hs);
            }
        }
        named_bar(bar, 128);
        if (st_col < BM_U && row_base + st_col < n) {
            const int slot = sm.slots_idx[row_base + st_col];
            const uint4 val = *reinterpret_cast<const uint4*>(my_epi + st_col * 64 + st_c8 * 8);
            __nv_bfloat16* out = dst_base + static_cast<std::size_t>(slot) * kHidden + rt_id * 64 + st_c8 * 8;
            if constexpr (OutMode == 2) {
                asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 0), "r"(val.x) : "memory");
                asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 2), "r"(val.y) : "memory");
                asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 4), "r"(val.z) : "memory");
                asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 6), "r"(val.w) : "memory");
            } else if (keep_slots_l2) {
                asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
            } else {
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
            }
        }
        named_bar(bar, 128);
    } else {
        auto* dst_base = static_cast<float*>(p.slots);
        auto* my_epi = reinterpret_cast<float*>(sm.epi[cw]);
        const bool keep_slots_l2 = (p.rows <= 320);
#pragma unroll
        for (int jj = 0; jj < BM_U / 8; ++jj) {
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int lcol = jj * 8 + 2 * quad + qq;
                const float hs = sm.hs_final[row_base + lcol];
                my_epi[lcol * 64 + r0_loc] = acc_m[4 * jj + qq] * hs;
                my_epi[lcol * 64 + r0_loc + 8] = acc_m[4 * jj + 2 + qq] * hs;
            }
        }
        named_bar(bar, 128);
        constexpr int kStorePasses = (BM_U == 8) ? 1 : 2;
#pragma unroll
        for (int pass = 0; pass < kStorePasses; ++pass) {
            const int idx = pass * 128 + t;
            const int st_col = idx >> 4;
            const int st_c4 = idx & 15;
            if (row_base + st_col < n) {
                const int slot = sm.slots_idx[row_base + st_col];
                const float4 val = *reinterpret_cast<const float4*>(my_epi + st_col * 64 + st_c4 * 4);
                float* out = dst_base + static_cast<std::size_t>(slot) * kHidden + rt_id * 64 + st_c4 * 4;
                if (keep_slots_l2) {
                    asm volatile("st.global.wb.v4.f32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                } else {
                    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                }
            }
        }
        named_bar(bar, 128);
    }
}

template <class C, int OutMode, int M>
__device__ __forceinline__ void run_w2_multi_m_step_tpw2(
    const HighTFp8Params& p,
    W2MultiMSmem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int step,
    int rt_base,
    int& global_stage) {
    constexpr int G2 = C::G2, STAGES = C::STAGES, kSubG = C::kSubG, kSubStages = C::kSubStages;
    constexpr int BM_U = C::BM_UNIT;
    constexpr int NA_U = C::NA_UNIT;
    constexpr int kXG = C::kXGroupBytes;
    float acc0[M][NA_U], acc1[M][NA_U];
    float p0[NA_U], p1[NA_U];
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int i = 0; i < NA_U; ++i) {
            acc0[m][i] = 0.0f;
            acc1[m][i] = 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < NA_U; ++i) {
        p0[i] = 0.0f;
        p1[i] = 0.0f;
    }

    const int ct0 = cw * 2;
    const int ct1 = cw * 2 + 1;
    std::uint32_t a0[4], a1[4];
    float prev_ws1_l = 0.0f, prev_ws1_h = 0.0f;
    const bool seg_rescale = (kSubStages == 3) && (p.h_fp8 != nullptr);

    auto read_scale = [&](int m_slot, int ct, int g_global, float& ws_lo, float& ws_hi) __attribute__((always_inline)) {
        const std::uint32_t pair16 = *reinterpret_cast<const std::uint16_t*>(
            sm.m_ring[m_slot][ct] + w4::meta_index(0, g_global, G2, t, 0));
        ws_lo = e8m0_byte_to_f32<0>(pair16);
        ws_hi = e8m0_byte_to_f32<1>(pair16);
    };

    auto run_w2_g2_m = [&](std::uint32_t w0l, std::uint32_t w0h, std::uint32_t w1l, std::uint32_t w1h,
                           int m_slot, int g_global, bool has_prev) __attribute__((always_inline)) {
        const int h_off = g_global * kXG;
        float ws0l, ws0h, ws1l, ws1h;
        read_scale(m_slot, ct0, g_global, ws0l, ws0h);
        read_scale(m_slot, ct1, g_global, ws1l, ws1h);

        // Tile 0: decode ONCE into a0, sweep m = 0..M-1 alternating p0/p1
        decode_b1_pair(w0l, w0h, a0);
        fp4_common::wgmma_fence();
        wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[0] + h_off), p0);
        fp4_common::wgmma_commit();
        fp4_common::wgmma_wait<1>();
        fp4_common::fence_regs(p1);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
        if (has_prev) {
            promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);
        }
        if constexpr (M >= 2) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[1] + h_off), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc0[0], p0, ws0l, ws0h);
        }
        if constexpr (M >= 3) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[2] + h_off), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
            promote_b1<BM_U>(acc0[1], p1, ws0l, ws0h);
        }
        if constexpr (M >= 4) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[3] + h_off), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc0[2], p0, ws0l, ws0h);
        }

        // Tile 1: decode ONCE into a1, sweep m = 0..M-1 (always finishes with p1 in-flight for acc1[M-1])
        decode_b1_pair(w1l, w1h, a1);
        if constexpr (M == 1) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h_off), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[0], p0, ws0l, ws0h);
        } else if constexpr (M == 2) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h_off), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[1], p1, ws0l, ws0h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[1] + h_off), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc1[0], p0, ws1l, ws1h);
        } else if constexpr (M == 3) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h_off), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[2], p0, ws0l, ws0h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[1] + h_off), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
            promote_b1<BM_U>(acc1[0], p1, ws1l, ws1h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[2] + h_off), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc1[1], p0, ws1l, ws1h);
        } else {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h_off), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[3], p1, ws0l, ws0h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[1] + h_off), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc1[0], p0, ws1l, ws1h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[2] + h_off), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
            promote_b1<BM_U>(acc1[1], p1, ws1l, ws1h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[3] + h_off), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc1[2], p0, ws1l, ws1h);
        }
        prev_ws1_l = ws1l;
        prev_ws1_h = ws1h;
    };

#pragma unroll 1
    for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
        const int s = global_stage % STAGES;
        const int phase = (global_stage / STAGES) & 1;
        const int m_slot = (kSubStages == 1) ? s : (step & 1);
        mbar_wait_wg(&sm.full[s], phase);

        constexpr int kPairs = kSubG / 2;
        const int g_base = ss * kSubG;
#pragma unroll
        for (int pi = 0; pi < kPairs; ++pi) {
            const uint4 wa = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + pi * 2048 + t * 16);
            const uint4 wb = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + pi * 2048 + t * 16);
            const int g0 = g_base + 2 * pi;
            const int g1 = g0 + 1;
            if constexpr (kSubG % 2 == 0) {
                if (pi == kPairs - 1) {
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
            }
            run_w2_g2_m(wa.x, wa.y, wb.x, wb.y, m_slot, g0, (pi > 0) || (ss > 0 && !seg_rescale));
            run_w2_g2_m(wa.z, wa.w, wb.z, wb.w, m_slot, g1, true);
        }
        if constexpr (kSubG % 2 == 1) {
            const uint2 wt0 = *reinterpret_cast<const uint2*>(sm.w_ring[s][ct0] + kPairs * 2048 + t * 8);
            const uint2 wt1 = *reinterpret_cast<const uint2*>(sm.w_ring[s][ct1] + kPairs * 2048 + t * 8);
            const int gt = g_base + 2 * kPairs;
            float ws0l, ws0h, ws1l, ws1h;
            read_scale(m_slot, ct0, gt, ws0l, ws0h);
            read_scale(m_slot, ct1, gt, ws1l, ws1h);
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[s]);
            const int h_off = gt * kXG;
            decode_b1_pair(wt0.x, wt0.y, a0);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[0] + h_off), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
            if (gt > 0) {
                promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);
            }
            if constexpr (M >= 2) {
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[1] + h_off), p1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc0[0], p0, ws0l, ws0h);
            }
            if constexpr (M >= 3) {
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[2] + h_off), p0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p1);
                promote_b1<BM_U>(acc0[1], p1, ws0l, ws0h);
            }
            if constexpr (M >= 4) {
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[3] + h_off), p1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc0[2], p0, ws0l, ws0h);
            }
            decode_b1_pair(wt1.x, wt1.y, a1);
            if constexpr (M == 1) {
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h_off), p1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM_U>(acc0[0], p0, ws0l, ws0h);
            } else if constexpr (M == 2) {
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h_off), p0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p1);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM_U>(acc0[1], p1, ws0l, ws0h);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[1] + h_off), p1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc1[0], p0, ws1l, ws1h);
            } else if constexpr (M == 3) {
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h_off), p1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM_U>(acc0[2], p0, ws0l, ws0h);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[1] + h_off), p0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p1);
                promote_b1<BM_U>(acc1[0], p1, ws1l, ws1h);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[2] + h_off), p1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc1[1], p0, ws1l, ws1h);
            } else {
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h_off), p0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p1);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM_U>(acc0[3], p1, ws0l, ws0h);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[1] + h_off), p1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc1[0], p0, ws1l, ws1h);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[2] + h_off), p0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p1);
                promote_b1<BM_U>(acc1[1], p1, ws1l, ws1h);
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[3] + h_off), p1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc1[2], p0, ws1l, ws1h);
            }
            prev_ws1_l = ws1l;
            prev_ws1_h = ws1h;
        }
        if constexpr (kSubStages == 3) {
            if (seg_rescale && ss < 2) {
                fp4_common::wgmma_wait<0>();
                post_wait_cfg_split(p.rows);
                fp4_common::fence_regs(p1);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    fp4_common::fence_reg(a0[r]);
                    fp4_common::fence_reg(a1[r]);
                }
                promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);
                const float* r_ptr = (ss == 0) ? sm.hs_r01 : sm.hs_r12;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const int m_base = m * BM_U;
#pragma unroll
                    for (int jj = 0; jj < BM_U / 8; ++jj) {
                        const float r0 = r_ptr[m_base + 8 * jj + 2 * quad + 0];
                        const float r1 = r_ptr[m_base + 8 * jj + 2 * quad + 1];
                        acc0[m][4 * jj + 0] *= r0;
                        acc0[m][4 * jj + 1] *= r1;
                        acc0[m][4 * jj + 2] *= r0;
                        acc0[m][4 * jj + 3] *= r1;
                        acc1[m][4 * jj + 0] *= r0;
                        acc1[m][4 * jj + 1] *= r1;
                        acc1[m][4 * jj + 2] *= r0;
                        acc1[m][4 * jj + 3] *= r1;
                    }
                }
            }
        }
    }
    fp4_common::wgmma_wait<0>();
    post_wait_cfg_split(p.rows);
    fp4_common::fence_regs(p1);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        fp4_common::fence_reg(a0[r]);
        fp4_common::fence_reg(a1[r]);
    }
    promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);

#pragma unroll
    for (int m = 0; m < M; ++m) {
        store_w2_multi_m_epi<C, OutMode>(p, sm, acc0[m], cw, t, warp, lane, quad, n, rt_base, m);
        store_w2_multi_m_epi<C, OutMode>(p, sm, acc1[m], cw, t, warp, lane, quad, n, rt_base + 1, m);
    }
}

template <class C, int OutMode, int M>
__device__ __forceinline__ void run_w2_multi_m_step_tpw1(
    const HighTFp8Params& p,
    W2MultiMSmem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int step,
    int rt_base,
    int& global_stage) {
    constexpr int G2 = C::G2, STAGES = C::STAGES, kSubG = C::kSubG, kSubStages = C::kSubStages;
    constexpr int BM_U = C::BM_UNIT;
    constexpr int NA_U = C::NA_UNIT;
    constexpr int kXG = C::kXGroupBytes;
    float acc[M][NA_U];
    float prev_p[NA_U];
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int i = 0; i < NA_U; ++i) acc[m][i] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < NA_U; ++i) {
        prev_p[i] = 0.0f;
    }

    std::uint32_t a0[4], a1[4];
    float prev_ws_l = 0.0f, prev_ws_h = 0.0f;

    auto read_scale = [&](int m_slot, int g_global, float& ws_lo, float& ws_hi) __attribute__((always_inline)) {
        const std::uint32_t pair16 = *reinterpret_cast<const std::uint16_t*>(
            sm.m_ring[m_slot][cw] + w4::meta_index(0, g_global, G2, t, 0));
        ws_lo = e8m0_byte_to_f32<0>(pair16);
        ws_hi = e8m0_byte_to_f32<1>(pair16);
    };

    auto run_pair = [&](std::uint32_t w0l, std::uint32_t w0h, std::uint32_t w1l, std::uint32_t w1h,
                        int m_slot, int g0) __attribute__((always_inline)) {
        float ws0l, ws0h, ws1l, ws1h;
        read_scale(m_slot, g0, ws0l, ws0h);
        read_scale(m_slot, g0 + 1, ws1l, ws1h);
        const int h0 = g0 * kXG;
        const int h1 = (g0 + 1) * kXG;

        float g0_p0[NA_U], g0_p1[NA_U], g0_p2[NA_U], g0_p3[NA_U];
        float g1_p0[NA_U], g1_p1[NA_U], g1_p2[NA_U];

        decode_b1_pair(w0l, w0h, a0);
        fp4_common::wgmma_fence();
        wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[0] + h0), g0_p0);
        fp4_common::wgmma_commit();
        fp4_common::wgmma_wait<1>();
        fp4_common::fence_regs(prev_p);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
        if (g0 > 0) {
            promote_b1<BM_U>(acc[M - 1], prev_p, prev_ws_l, prev_ws_h);
        }
        if constexpr (M >= 2) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[1] + h0), g0_p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g0_p0);
            promote_b1<BM_U>(acc[0], g0_p0, ws0l, ws0h);
        }
        if constexpr (M >= 3) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[2] + h0), g0_p2);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g0_p1);
            promote_b1<BM_U>(acc[1], g0_p1, ws0l, ws0h);
        }
        if constexpr (M >= 4) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[3] + h0), g0_p3);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g0_p2);
            promote_b1<BM_U>(acc[2], g0_p2, ws0l, ws0h);
        }

        decode_b1_pair(w1l, w1h, a1);
        if constexpr (M == 1) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h1), prev_p);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g0_p0);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc[0], g0_p0, ws0l, ws0h);
        } else if constexpr (M == 2) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h1), g1_p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g0_p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc[1], g0_p1, ws0l, ws0h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[1] + h1), prev_p);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g1_p0);
            promote_b1<BM_U>(acc[0], g1_p0, ws1l, ws1h);
        } else if constexpr (M == 3) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h1), g1_p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g0_p2);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc[2], g0_p2, ws0l, ws0h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[1] + h1), g1_p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g1_p0);
            promote_b1<BM_U>(acc[0], g1_p0, ws1l, ws1h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[2] + h1), prev_p);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g1_p1);
            promote_b1<BM_U>(acc[1], g1_p1, ws1l, ws1h);
        } else {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[0] + h1), g1_p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g0_p3);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc[3], g0_p3, ws0l, ws0h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[1] + h1), g1_p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g1_p0);
            promote_b1<BM_U>(acc[0], g1_p0, ws1l, ws1h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[2] + h1), g1_p2);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g1_p1);
            promote_b1<BM_U>(acc[1], g1_p1, ws1l, ws1h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(sm.h_smem[3] + h1), prev_p);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(g1_p2);
            promote_b1<BM_U>(acc[2], g1_p2, ws1l, ws1h);
        }
        prev_ws_l = ws1l;
        prev_ws_h = ws1h;
    };

#pragma unroll 1
    for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
        const int s = global_stage % STAGES;
        const int phase = (global_stage / STAGES) & 1;
        const int m_slot = (kSubStages == 1) ? s : (step & 1);
        mbar_wait_wg(&sm.full[s], phase);

        constexpr int kPairs = kSubG / 2;
        const int g_base = ss * kSubG;
#pragma unroll
        for (int pi = 0; pi < kPairs; ++pi) {
            const uint4 wv = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16);
            if constexpr (kSubG % 2 == 0) {
                if (pi == kPairs - 1) {
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
            }
            run_pair(wv.x, wv.y, wv.z, wv.w, m_slot, g_base + 2 * pi);
        }
        if constexpr (kSubG % 2 == 1) {
            const uint2 wt = *reinterpret_cast<const uint2*>(sm.w_ring[s][cw] + kPairs * 2048 + t * 8);
            const int gt = g_base + 2 * kPairs;
            float wsl, wsh;
            read_scale(m_slot, gt, wsl, wsh);
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[s]);
            const int ht = gt * kXG;
            float gt_p0[NA_U], gt_p1[NA_U], gt_p2[NA_U];
            decode_b1_pair(wt.x, wt.y, a0);
            if constexpr (M == 1) {
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[0] + ht), gt_p0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(prev_p);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                promote_b1<BM_U>(acc[0], prev_p, prev_ws_l, prev_ws_h);
                fp4_common::wgmma_wait<0>();
                fp4_common::fence_regs(gt_p0);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM_U>(acc[0], gt_p0, wsl, wsh);
            } else {
                fp4_common::wgmma_fence();
                wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[0] + ht), gt_p0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(prev_p);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                promote_b1<BM_U>(acc[M - 1], prev_p, prev_ws_l, prev_ws_h);
                if constexpr (M == 2) {
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[1] + ht), prev_p);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(gt_p0);
                    promote_b1<BM_U>(acc[0], gt_p0, wsl, wsh);
                } else if constexpr (M == 3) {
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[1] + ht), gt_p1);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(gt_p0);
                    promote_b1<BM_U>(acc[0], gt_p0, wsl, wsh);
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[2] + ht), prev_p);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(gt_p1);
                    promote_b1<BM_U>(acc[1], gt_p1, wsl, wsh);
                } else {
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[1] + ht), gt_p1);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(gt_p0);
                    promote_b1<BM_U>(acc[0], gt_p0, wsl, wsh);
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[2] + ht), gt_p2);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(gt_p1);
                    promote_b1<BM_U>(acc[1], gt_p1, wsl, wsh);
                    fp4_common::wgmma_fence();
                    wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(sm.h_smem[3] + ht), prev_p);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    fp4_common::fence_regs(gt_p2);
                    promote_b1<BM_U>(acc[2], gt_p2, wsl, wsh);
                }
            }
            prev_ws_l = wsl;
            prev_ws_h = wsh;
        }
    }
    if constexpr (!(kSubG % 2 == 1 && M == 1)) {
        fp4_common::wgmma_wait<0>();
        fp4_common::fence_regs(prev_p);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            fp4_common::fence_reg(a0[r]);
            fp4_common::fence_reg(a1[r]);
        }
        promote_b1<BM_U>(acc[M - 1], prev_p, prev_ws_l, prev_ws_h);
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        store_w2_multi_m_epi<C, OutMode>(p, sm, acc[m], cw, t, warp, lane, quad, n, rt_base, m);
    }
}

template <class C, int OutMode>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w2_multi_m_kernel(
    const __grid_constant__ HighTFp8Params p) {
    constexpr int GM = C::GM, BM_MAX = C::BM_MAX, WGS = C::WGS, G2 = C::G2, STAGES = C::STAGES, TPW = C::TPW;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int kSubStages = C::kSubStages;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W2MultiMSmem<C>& sm = *reinterpret_cast<W2MultiMSmem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 1);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    fp4_common::pdl_wait();

    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix<BM_MAX, C::BM_UNIT>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * C::kChunksPerV;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const std::uint64_t evict = fp4_common::policy_evict_first();
        int global_stage = 0;
        for (;;) {
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / C::kChunksPerV;
                    int e, off, n, nv;
                    vfind_chunk<BM_MAX>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            __syncthreads();
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int ck = item % C::kChunksPerV;
            const int rt0 = ck * C::kChunkTiles;
            const int rt_end = min(rt0 + C::kChunkTiles, kRowTiles);
            const int steps_here = (rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const int m_tiles = (n + C::BM_UNIT - 1) >> C::kLog2Unit;
            const bool use_evict = (nv == 1);

            load_and_quant_h_multi_m_coop<C, OutMode>(p, sm, tid, off, n, m_tiles);

            const std::size_t exp_w2_base = static_cast<std::size_t>(e) * kRowTiles * C::B2;
            if (tid == 0) {
                for (int step = 0; step < steps_here; ++step) {
                    const int step_rt0 = rt0 + step * kTilesPerCta;
                    const int active_tiles = min(kTilesPerCta, rt_end - step_rt0);
#pragma unroll
                    for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                        const int s = global_stage % STAGES;
                        const int phase = (global_stage / STAGES) & 1;
                        if (global_stage >= STAGES) {
                            fp4_common::mbar_wait(&sm.empty[s], phase ^ 1);
                        }
                        const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWSubBytes);
                        const std::uint32_t m_tx = (ss == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaBytes) : 0u;
                        fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                        const int m_slot = (kSubStages == 1) ? s : (step & 1);
#pragma unroll
                        for (int ct = 0; ct < kTilesPerCta; ++ct) {
                            if (ct >= active_tiles) break;
                            const int rt = step_rt0 + ct;
                            const std::size_t blk_off = exp_w2_base + static_cast<std::size_t>(rt) * C::B2;
                            const std::uint8_t* w_src = p.w2 + blk_off + ss * C::kWSubBytes;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s]);
                            }
                            if (ss == 0) {
                                const std::uint8_t* m_src = p.w2 + blk_off + G2 * 1024;
                                if (use_evict) {
                                    fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s], evict);
                                } else {
                                    fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s]);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        __syncthreads();
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    // Consumer Warpgroups (wg = 1..WGS)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    int global_stage = 0;

    for (;;) {
        __syncthreads();
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int ck = item % C::kChunksPerV;
        const int rt0 = ck * C::kChunkTiles;
        const int rt_end = min(rt0 + C::kChunkTiles, kRowTiles);
        const int steps_here = (rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];
        const int m_tiles = (n + C::BM_UNIT - 1) >> C::kLog2Unit;

        load_and_quant_h_multi_m_coop<C, OutMode>(p, sm, tid, off, n, m_tiles);

        for (int step = 0; step < steps_here; ++step) {
            const int rt_base = rt0 + step * kTilesPerCta + cw * TPW;
            if (rt_base >= rt_end) {
                for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                    const int s = global_stage % STAGES;
                    const int phase = (global_stage / STAGES) & 1;
                    fp4_common::mbar_wait(&sm.full[s], phase);
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
                continue;
            }
            if constexpr (TPW == 2) {
                if (m_tiles == 1) {
                    run_w2_multi_m_step_tpw2<C, OutMode, 1>(p, sm, cw, t, warp, lane, quad, n, step, rt_base, global_stage);
                } else if (m_tiles == 2 || GM == 2) {
                    run_w2_multi_m_step_tpw2<C, OutMode, 2>(p, sm, cw, t, warp, lane, quad, n, step, rt_base, global_stage);
                } else if constexpr (GM >= 3) {
                    if (m_tiles == 3 || GM == 3) {
                        run_w2_multi_m_step_tpw2<C, OutMode, 3>(p, sm, cw, t, warp, lane, quad, n, step, rt_base, global_stage);
                    } else if constexpr (GM >= 4) {
                        run_w2_multi_m_step_tpw2<C, OutMode, 4>(p, sm, cw, t, warp, lane, quad, n, step, rt_base, global_stage);
                    }
                }
            } else {
                if (m_tiles == 1) {
                    run_w2_multi_m_step_tpw1<C, OutMode, 1>(p, sm, cw, t, warp, lane, quad, n, step, rt_base, global_stage);
                } else if (m_tiles == 2 || GM == 2) {
                    run_w2_multi_m_step_tpw1<C, OutMode, 2>(p, sm, cw, t, warp, lane, quad, n, step, rt_base, global_stage);
                } else if constexpr (GM >= 3) {
                    if (m_tiles == 3 || GM == 3) {
                        run_w2_multi_m_step_tpw1<C, OutMode, 3>(p, sm, cw, t, warp, lane, quad, n, step, rt_base, global_stage);
                    } else if constexpr (GM >= 4) {
                        run_w2_multi_m_step_tpw1<C, OutMode, 4>(p, sm, cw, t, warp, lane, quad, n, step, rt_base, global_stage);
                    }
                }
            }
        }
        __syncthreads();
    }

    __syncthreads();
    __syncthreads();
    fp4_common::pdl_trigger();
}

template <class C>
constexpr std::size_t w13_multi_m_smem_bytes() {
    return sizeof(W13MultiMSmem<C>);
}

template <class C>
constexpr std::size_t w2_multi_m_smem_bytes() {
    return sizeof(W2MultiMSmem<C>);
}

// ============================================================================
// Hybrid M8/16x2 (BM_MAX=32, TPW=2, TGROUPS=3, 2-CTA/SM)
// ============================================================================
// Keeps full M8x4 2-CTA/SM occupancy, TPW=2 (TGROUPS=3), and identical SMEM,
// while halving WGMMA issue count for warm/hot experts (9..32 rows):
// - Cold experts (1..8 rows):  1x m64n8k32  (zero padding waste)
// - Warm experts (9..16 rows): 1x m64n16k32 (2x fewer WGMMAs vs M8x4!)
// - Hot experts (17..32 rows): 2x m64n16k32 (2x fewer WGMMAs vs M8x4!)
// 100% bit-exact vs BM=16 / M8x4; supports OutMode = 0(FP32 slots)/1(BF16 slots)/2(Direct-Reduce BF16x2).

template <int D_, int WGS_ = 3, int STAGES_ = 3, int MIN_CTAS_ = 2, int BM_MAX_ = 32>
struct W13Hybrid32Cfg {
    static constexpr int D = D_;
    static constexpr int BM_MAX = BM_MAX_;
    static constexpr int WGS = WGS_;
    static constexpr int STAGES = STAGES_;
    static constexpr int kMinCtas = MIN_CTAS_;
    static constexpr int TPW = 2;
    static constexpr int kTilesPerCta = WGS * TPW;
    static constexpr int TILES = 2 * D / 64;
    static constexpr int TGROUPS = (TILES + kTilesPerCta - 1) / kTilesPerCta;  // 3 (TP4)
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kKStep = 128;
    static constexpr int kTotalStages = kHidden / kKStep;  // 40
    static constexpr int kXTile8Bytes = 8 * kKStep;        // 1024 B (2 slots = 16-row tile, 4 slots = 32-row tile)
    static constexpr int kWStageBytes = 4096;
    static constexpr int kMetaWinBytes = 1024;
    static constexpr int kProdRegs = (MIN_CTAS_ == 2) ? ((WGS == 3) ? 40 : 32) : 56;
    static constexpr int kConsRegs = (MIN_CTAS_ == 2) ? ((WGS == 2) ? 104 : 72) : ((WGS == 3) ? 152 : 224);
    static_assert(BM_MAX == 32 || BM_MAX == 64);
    static_assert(TILES % 2 == 0);
    static_assert(kProdRegs + WGS * kConsRegs <= (MIN_CTAS_ == 2 ? 256 : 512));
};

template <class C>
struct W13Hybrid32Smem {
    alignas(1024) std::uint8_t x_ring[C::STAGES][(C::BM_MAX / 8) * C::kXTile8Bytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWStageBytes];
    alignas(256) std::uint8_t m_ring[2][C::kTilesPerCta][C::kMetaWinBytes];
    alignas(128) __nv_bfloat16 epi[C::WGS][8 * 64];
    alignas(128) float s_wamax[C::WGS][4][8];
    int toks[C::BM_MAX];
    float colw[C::BM_MAX];
    float xsc[C::BM_MAX];
    std::uint16_t act[kMaxExperts];
    std::uint16_t cnt[kMaxExperts];
    int offs[kMaxExperts];
    std::uint16_t pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
    std::uint64_t task_ready;
    std::uint64_t task_done;
};

template <class C, int BM_U, int M>
__device__ __forceinline__ void run_w13_hybrid32_tpw2(
    const HighTFp8Params& p,
    W13Hybrid32Smem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int bar,
    int off,
    int n,
    int tg,
    int tile_base,
    int& global_stage) {
    constexpr int STAGES = C::STAGES;
    constexpr int NA_U = BM_U / 2;
    constexpr int kXG = BM_U * 32;
    constexpr int kSlotStride = BM_U / 8;  // 1 (BM_U=8) or 2 (BM_U=16)
    float acc0[M][NA_U], acc1[M][NA_U];
    float p0[NA_U], p1[NA_U];
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int i = 0; i < NA_U; ++i) {
            acc0[m][i] = 0.0f;
            acc1[m][i] = 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < NA_U; ++i) {
        p0[i] = 0.0f;
        p1[i] = 0.0f;
    }

    const int ct0 = cw * 2;
    const int ct1 = cw * 2 + 1;
    std::uint32_t a0[4], a1[4] = {};
    int cur_s = global_stage % STAGES;
    int cur_phase = (global_stage / STAGES) & 1;
    mbar_wait_wg(&sm.full[cur_s], cur_phase);
    fp4_common::fence_proxy_async();
    uint2 mv0 = *reinterpret_cast<const uint2*>(
        sm.m_ring[0][ct0] + w4::meta_index(0, 0, kW1Window, t, 0));
    uint2 mv1 = *reinterpret_cast<const uint2*>(
        sm.m_ring[0][ct1] + w4::meta_index(0, 0, kW1Window, t, 0));
    uint4 w0a = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][ct0] + t * 16);
    uint4 w0b = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][ct1] + t * 16);
    decode_b1_pair(w0a.x, w0a.y, a0);

    int prev_s = -1;
    float prev_ws1_l = 0.0f, prev_ws1_h = 0.0f;

    auto run_group_tpw2 = [&]<int G, bool IsLastGroup>(
        int s,
        int st,
        std::uint32_t wb_l,
        std::uint32_t wb_h,
        float ws0_l,
        float ws0_h,
        float ws1_l,
        float ws1_h,
        bool reload_hi_w) __attribute__((always_inline)) {
        const std::uint8_t* x0 = sm.x_ring[s] + G * kXG;
        [[maybe_unused]] const std::uint8_t* x1 = sm.x_ring[s] + kSlotStride * C::kXTile8Bytes + G * kXG;
        // Tile 0 (m = 0..M-1)
        fp4_common::wgmma_fence();
        wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(x0), p0);
        fp4_common::wgmma_commit();
        fp4_common::wgmma_wait<1>();
        fp4_common::fence_regs(p1);
        if (st > 0 || G > 0) {
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
            if constexpr (G == 0) {
                fp4_common::fence_proxy_async();
                fp4_common::mbar_arrive(&sm.empty[prev_s]);
            }
            promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);
        }
        if constexpr (M == 2) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(x1), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc0[0], p0, ws0_l, ws0_h);
        }

        // Tile 1 (m = 0..M-1)
        decode_b1_pair(wb_l, wb_h, a1);
        if constexpr (M == 1) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(x0), p1);
            fp4_common::wgmma_commit();
            if (reload_hi_w) {
                w0a = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + 2048 + t * 16);
                w0b = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + 2048 + t * 16);
            }
            if constexpr (!IsLastGroup) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                promote_b1<BM_U>(acc0[0], p0, ws0_l, ws0_h);
            }
        } else {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(x0), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[1], p1, ws0_l, ws0_h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(x1), p1);
            fp4_common::wgmma_commit();
            if (reload_hi_w) {
                w0a = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + 2048 + t * 16);
                w0b = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + 2048 + t * 16);
            }
            if constexpr (!IsLastGroup) {
                fp4_common::wgmma_wait<1>();
                fp4_common::fence_regs(p0);
                promote_b1<BM_U>(acc1[0], p0, ws1_l, ws1_h);
            }
        }
        prev_ws1_l = ws1_l;
        prev_ws1_h = ws1_h;
    };

    for (int st = 0;; ++st, ++global_stage) {
        const int s = cur_s;
        run_group_tpw2.template operator()<0, false>(
            s, st, w0b.x, w0b.y,
            e8m0_byte_to_f32<0>(mv0.x), e8m0_byte_to_f32<1>(mv0.x),
            e8m0_byte_to_f32<0>(mv1.x), e8m0_byte_to_f32<1>(mv1.x), false);
        decode_b1_pair(w0a.z, w0a.w, a0);
        run_group_tpw2.template operator()<1, false>(
            s, st, w0b.z, w0b.w,
            e8m0_byte_to_f32<2>(mv0.x), e8m0_byte_to_f32<3>(mv0.x),
            e8m0_byte_to_f32<2>(mv1.x), e8m0_byte_to_f32<3>(mv1.x), true);
        decode_b1_pair(w0a.x, w0a.y, a0);
        run_group_tpw2.template operator()<2, false>(
            s, st, w0b.x, w0b.y,
            e8m0_byte_to_f32<0>(mv0.y), e8m0_byte_to_f32<1>(mv0.y),
            e8m0_byte_to_f32<0>(mv1.y), e8m0_byte_to_f32<1>(mv1.y), false);
        const float ws0_3l = e8m0_byte_to_f32<2>(mv0.y);
        const float ws0_3h = e8m0_byte_to_f32<3>(mv0.y);
        const float ws1_3l = e8m0_byte_to_f32<2>(mv1.y);
        const float ws1_3h = e8m0_byte_to_f32<3>(mv1.y);
        decode_b1_pair(w0a.z, w0a.w, a0);
        run_group_tpw2.template operator()<3, true>(
            s, st, w0b.z, w0b.w, ws0_3l, ws0_3h, ws1_3l, ws1_3h, false);
        prev_s = s;

        auto promote_deferred_p0 = [&]() __attribute__((always_inline)) {
            if constexpr (M == 1) {
                promote_b1<BM_U>(acc0[0], p0, ws0_3l, ws0_3h);
            } else {
                promote_b1<BM_U>(acc1[0], p0, ws1_3l, ws1_3h);
            }
        };

        if (st + 1 == C::kTotalStages) {
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_deferred_p0();
            fp4_common::wgmma_wait<0>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                fp4_common::fence_reg(a0[r]);
                fp4_common::fence_reg(a1[r]);
            }
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[s]);
            promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);
            ++global_stage;
            break;
        }
        const int next_st = st + 1;
        const int next_gs = global_stage + 1;
        const int next_s = next_gs % STAGES;
        const int next_phase = (next_gs / STAGES) & 1;
        mbar_wait_wg(&sm.full[next_s], next_phase);
        fp4_common::fence_proxy_async();
        w0a = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct0] + t * 16);
        w0b = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][ct1] + t * 16);
        mv0 = *reinterpret_cast<const uint2*>(
            sm.m_ring[(next_st >> 2) & 1][ct0] + w4::meta_index(0, 4 * (next_st & 3), kW1Window, t, 0));
        mv1 = *reinterpret_cast<const uint2*>(
            sm.m_ring[(next_st >> 2) & 1][ct1] + w4::meta_index(0, 4 * (next_st & 3), kW1Window, t, 0));
        fp4_common::wgmma_wait<1>();
        fp4_common::fence_regs(p0);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
        promote_deferred_p0();
        decode_b1_pair(w0a.x, w0a.y, a0);
        cur_s = next_s;
    }

    if constexpr (C::TGROUPS == 3) {
        if (p.h_fp8 != nullptr) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
#pragma unroll
                for (int jj = 0; jj < BM_U / 8; ++jj) {
                    const int row_base = m * BM_U + jj * 8;
                    const int n_here = min(8, n - row_base);
                    if (n_here <= 0) break;
                    store_w13_h_fp8_tpw2_8rows<C::D, C::WGS, BM_U>(
                        p, sm.epi[cw], sm.s_wamax, sm.colw, sm.xsc,
                        acc0[m], acc1[m], 1.0f, 1.0f, 1.0f, 1.0f,
                        jj, cw, t, warp, lane, quad, off, row_base, n_here, tg, tile_base);
                }
            }
            return;
        }
    }
    auto store_tile_epi_m = [&](const float (&acc_m)[NA_U], int tile_id, int m_idx) __attribute__((always_inline)) {
        const int ch = 8 * warp + (lane >> 2);
        __nv_bfloat16* my_epi = sm.epi[cw];
        const bool keep_h_l2 = (p.rows <= 4096);
#pragma unroll
        for (int jj = 0; jj < BM_U / 8; ++jj) {
            const int row_base = m_idx * BM_U + jj * 8;
            const int n_here = min(8, n - row_base);
            if (n_here <= 0) continue;
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int lcol = 2 * quad + qq;
                if (lcol >= n_here) continue;
                const int col = row_base + lcol;
                const float xs = sm.xsc[col];
                float gv = fp4_common::bf16_round(acc_m[4 * jj + qq] * xs);
                float uv = fp4_common::bf16_round(acc_m[4 * jj + 2 + qq] * xs);
                uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                gv = fminf(gv, kSwigluLimit);
                const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
                const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
                my_epi[lcol * 32 + ch] = __float2bfloat16_rn(v);
            }
            named_bar(bar, 128);
            const int total_v4 = n_here * 4;
            if (t < total_v4) {
                const int lcol = t >> 2;
                const int c4 = t & 3;
                const uint4 val = *reinterpret_cast<const uint4*>(my_epi + lcol * 32 + c4 * 8);
                __nv_bfloat16* dst = p.h_bf16 + static_cast<std::size_t>(off + row_base + lcol) * C::D + tile_id * 32 + c4 * 8;
                if (keep_h_l2) {
                    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                } else {
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                }
            }
            named_bar(bar, 128);
        }
    };
#pragma unroll
    for (int m = 0; m < M; ++m) {
        store_tile_epi_m(acc0[m], tile_base, m);
        store_tile_epi_m(acc1[m], tile_base + 1, m);
    }
}

template <class C>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w13_hybrid32_kernel(
    const __grid_constant__ HighTFp8Params p) {
    constexpr int WGS = C::WGS, STAGES = C::STAGES;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int TILES = C::TILES, TGROUPS = C::TGROUPS;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W13Hybrid32Smem<C>& sm = *reinterpret_cast<W13Hybrid32Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 129);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        fp4_common::mbar_init(&sm.task_ready, 128);
        fp4_common::mbar_init(&sm.task_done, WGS * 128);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < 8) {
        sm.bcast[tid] = 0;
    }
    __syncthreads();
    fp4_common::pdl_wait();
    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix<C::BM_MAX, 8>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * TGROUPS;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int q = lane & 7;
        const int g_loc = q >> 1;
        const int half = q & 1;
        const int r_loc16 = warp * 4 + (lane >> 3);  // 0..15
        const int x_dst_off8 = g_loc * 256 + half * 128 + r_loc16 * 16;
        const int x_dst_off16 = g_loc * 512 + (r_loc16 >> 3) * 256 + half * 128 + (r_loc16 & 7) * 16;
        const int x_dst_off32_lo = g_loc * 1024 + (r_loc16 >> 3) * 256 + half * 128 + (r_loc16 & 7) * 16;
        const int x_dst_off32_hi = x_dst_off32_lo + 512;
        const std::uint64_t evict = fp4_common::policy_evict_first();
        const std::uint8_t* x_u8 = p.x_fp8 + q * 16;

        int global_stage = 0;
        for (int task_iter = 0;; ++task_iter) {
            const std::uint32_t tphase = static_cast<std::uint32_t>(task_iter & 1);
            if (task_iter > 0) {
                mbar_wait_wg(&sm.task_done, tphase ^ 1u);
            }
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / TGROUPS;
                    int e, off, n, nv;
                    vfind_chunk<C::BM_MAX>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            named_bar(WGS + 1, 128);
            const int item = sm.bcast[2];
            if (item >= total_items) {
                fp4_common::mbar_arrive(&sm.task_ready);
                break;
            }

            const int tg = item % TGROUPS;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const bool is_cold8 = (n <= 8);
            const bool is_bm32 = (C::BM_MAX == 64) && (n > 16);
            const int m16 = (n + 15) >> 4;
            const int m32 = (n + 31) >> 5;
            const int n_pad = is_cold8 ? 8 : (is_bm32 ? (m32 << 5) : (m16 << 4));

            if (tid < n_pad) {
                if (tid < n) {
                    const int slot = p.sorted_slot[off + tid];
                    const int tok = slot / p.top_k;
                    sm.toks[tid] = tok;
                    sm.colw[tid] = p.topk_weight[slot];
                    sm.xsc[tid] = p.x_scale[tok] * 64.0f;
                } else {
                    sm.toks[tid] = 0;
                    sm.colw[tid] = 0.0f;
                    sm.xsc[tid] = 0.0f;
                }
            }
            named_bar(WGS + 1, 128);
            fp4_common::mbar_arrive(&sm.task_ready);

            const bool use_evict = (nv == 1);
            const std::size_t exp_w13_base =
                static_cast<std::size_t>(e) * TILES * kWinCount * kB13BlockBytes;
            const int tile0 = tg * kTilesPerCta;
            const int active_tiles = min(kTilesPerCta, TILES - tile0);

            for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                if (global_stage >= STAGES) {
                    mbar_wait_wg(&sm.empty[s], phase ^ 1);
                }

                const int win = st >> 2;
                const int sub = st & 3;
                const int k_byte_off = st * 128;

                if (tid == 0) {
                    const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWStageBytes);
                    const std::uint32_t m_tx = (sub == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaWinBytes) : 0u;
                    fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                    const int m_slot = win & 1;
#pragma unroll
                    for (int ct = 0; ct < kTilesPerCta; ++ct) {
                        if (ct >= active_tiles) break;
                        const std::size_t blk_off =
                            exp_w13_base + (static_cast<std::size_t>(tile0 + ct) * kWinCount + win) * kB13BlockBytes;
                        const std::uint8_t* w_src = p.w13 + blk_off + sub * C::kWStageBytes;
                        if (use_evict) {
                            fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s], evict);
                        } else {
                            fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s]);
                        }
                        if (sub == 0) {
                            const std::uint8_t* m_src = p.w13 + blk_off + kW1Window * 1024;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s]);
                            }
                        }
                    }
                }

                const std::uint8_t* x_src_k = x_u8 + k_byte_off;
                if (is_cold8) {
                    if (r_loc16 < 8) {
                        const bool valid = (r_loc16 < n);
                        const int tok = sm.toks[r_loc16];
                        const std::uint32_t dst = smem_u32(sm.x_ring[s] + x_dst_off8);
                        const std::uint8_t* src = x_src_k + static_cast<std::size_t>(tok) * kHidden;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
                    }
                } else if (is_bm32) {
                    for (int m = 0; m < m32; ++m) {
                        const int col_lo = (m << 5) + r_loc16;
                        const bool valid_lo = (col_lo < n);
                        const int tok_lo = sm.toks[col_lo];
                        const std::uint32_t dst_lo = smem_u32(sm.x_ring[s] + (4 * m) * C::kXTile8Bytes + x_dst_off32_lo);
                        const std::uint8_t* src_lo = x_src_k + static_cast<std::size_t>(tok_lo) * kHidden;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(dst_lo), "l"(src_lo), "r"(valid_lo ? 16 : 0) : "memory");

                        const int col_hi = col_lo + 16;
                        const bool valid_hi = (col_hi < n);
                        const int tok_hi = sm.toks[col_hi];
                        const std::uint32_t dst_hi = smem_u32(sm.x_ring[s] + (4 * m) * C::kXTile8Bytes + x_dst_off32_hi);
                        const std::uint8_t* src_hi = x_src_k + static_cast<std::size_t>(tok_hi) * kHidden;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(dst_hi), "l"(src_hi), "r"(valid_hi ? 16 : 0) : "memory");
                    }
                } else {
                    for (int m = 0; m < m16; ++m) {
                        const int col = (m << 4) + r_loc16;
                        const bool valid = (col < n);
                        const int tok = sm.toks[col];
                        const std::uint32_t dst = smem_u32(sm.x_ring[s] + (2 * m) * C::kXTile8Bytes + x_dst_off16);
                        const std::uint8_t* src = x_src_k + static_cast<std::size_t>(tok) * kHidden;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
                    }
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                             :: "r"(smem_u32(&sm.full[s])) : "memory");
            }
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
        const int cw = wg - 1;
        const int t = tid & 127;
        const int warp = t >> 5;
        const int lane = t & 31;
        const int quad = lane & 3;
        const int bar = 1 + cw;

        int global_stage = 0;
        std::uint32_t tphase = 0u;
        for (;; tphase ^= 1u) {
            mbar_wait_wg(&sm.task_ready, tphase);
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int tg = item % TGROUPS;
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int tile_base = tg * kTilesPerCta + cw * 2;

            if (tile_base >= TILES) {
                for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                    const int s = global_stage % STAGES;
                    const int phase = (global_stage / STAGES) & 1;
                    mbar_wait_wg(&sm.full[s], phase);
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
            } else if (n <= 8) {
                run_w13_hybrid32_tpw2<C, 8, 1>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
            } else if (n <= 16) {
                run_w13_hybrid32_tpw2<C, 16, 1>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
            } else if constexpr (C::BM_MAX == 64) {
                if (n <= 32) {
                    run_w13_hybrid32_tpw2<C, 32, 1>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
                } else {
                    run_w13_hybrid32_tpw2<C, 32, 2>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
                }
            } else {
                run_w13_hybrid32_tpw2<C, 16, 2>(p, sm, cw, t, warp, lane, quad, bar, off, n, tg, tile_base, global_stage);
            }
            fp4_common::mbar_arrive(&sm.task_done);
        }
    }

    __syncthreads();
    const int exit_tid = static_cast<int>(threadIdx.x);
    if (exit_tid == 0) {
        __threadfence();
        sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
    }
    __syncthreads();
    if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && exit_tid == 0) {
        *p.work_next = 0;
        *p.cta_done = 0;
    }
    fp4_common::pdl_trigger();
}

template <int D_, int WGS_ = 2, int CHUNK_TILES_ = 20, int STAGES_ = 3, int MIN_CTAS_ = 2, int BM_MAX_ = 32>
struct W2Hybrid32Cfg {
    static constexpr int D = D_;
    static constexpr int BM_MAX = BM_MAX_;
    static constexpr int WGS = WGS_;
    static constexpr int kMinCtas = MIN_CTAS_;
    static constexpr int TPW = 2;
    static constexpr int kTilesPerCta = WGS * TPW;
    static constexpr int G2 = D / 32;  // 18 (TP4), 9 (TP8)
    static constexpr int B2 = w2_block_bytes(G2);
    static constexpr int kChunkTiles = CHUNK_TILES_;
    static constexpr int kChunksPerV = (kRowTiles + kChunkTiles - 1) / kChunkTiles;
    static constexpr int kSubG = (G2 == 18) ? 6 : 9;
    static constexpr int kSubStages = G2 / kSubG;
    static constexpr int kMetaSlots = (kSubStages == 1) ? STAGES_ : 2;
    static constexpr int kWSubBytes = kSubG * 1024;
    static constexpr int kMetaBytes = ((G2 + 3) / 4) * 256;
    static constexpr int STAGES = STAGES_;
    static constexpr int kHMTile8Bytes = G2 * 8 * 32;  // 4608B TP4 (2 slots = 16-row tile, 4 slots = 32-row tile)
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kProdRegs = (MIN_CTAS_ == 2) ? ((WGS == 3) ? 40 : 32) : 56;
    static constexpr int kConsRegs = (MIN_CTAS_ == 2) ? ((WGS == 2) ? 104 : 72) : ((WGS == 3) ? 152 : 224);
    static_assert(BM_MAX == 32 || BM_MAX == 64);
    static_assert(G2 % kSubG == 0);
    static_assert(kRowTiles % 2 == 0 && CHUNK_TILES_ % 2 == 0);
    static_assert(kProdRegs + WGS * kConsRegs <= (MIN_CTAS_ == 2 ? 256 : 512));
};

template <class C>
struct W2Hybrid32Smem {
    alignas(1024) std::uint8_t h_smem[(C::BM_MAX / 8) * C::kHMTile8Bytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWSubBytes];
    alignas(256) std::uint8_t m_ring[C::kMetaSlots][C::kTilesPerCta][C::kMetaBytes];
    alignas(128) float hs_r01[C::BM_MAX];
    alignas(128) float hs_r12[C::BM_MAX];
    alignas(128) float hs_final[C::BM_MAX];
    alignas(128) std::uint8_t hs_mask[C::BM_MAX];
    alignas(128) std::uint8_t epi[C::WGS][8 * 64 * 4];  // 2KB/WG
    int slots_idx[C::BM_MAX];
    std::uint16_t act[kMaxExperts];
    std::uint16_t cnt[kMaxExperts];
    int offs[kMaxExperts];
    std::uint16_t pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
    std::uint64_t task_ready;
    std::uint64_t h_ready;
    std::uint64_t task_done;
};

template <class C, int OutMode, bool IsProducer>
__device__ __forceinline__ void load_and_quant_h_hybrid32_coop(
    const HighTFp8Params& p,
    W2Hybrid32Smem<C>& sm,
    int tid,
    int off,
    int n) {
    constexpr int D = C::D;
    constexpr int kChunks8 = D / 8;
    constexpr int kPasses = (kChunks8 + 31) / 32;
    constexpr int kNumWarps = C::kThreads >> 5;
    const bool is_cold8 = (n <= 8);
    const bool is_bm32 = (C::BM_MAX == 64) && (n > 16);
    const int n_pad = is_cold8 ? 8 : (is_bm32 ? (((n + 31) >> 5) << 5) : (((n + 15) >> 4) << 4));

    if constexpr (IsProducer) {
        if (tid < n_pad) {
            const int slot = (tid < n) ? p.sorted_slot[off + tid] : 0;
            if constexpr (OutMode >= 2) {
                sm.slots_idx[tid] = slot / p.top_k;
            } else {
                sm.slots_idx[tid] = slot;
            }
        }
    }

    if (p.h_fp8 != nullptr) {
        if constexpr (IsProducer) {
            if (tid < n_pad) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                if (tid < n) {
                    const std::size_t sb = static_cast<std::size_t>(off + tid) * 3;
                    s0 = p.h_scale[sb + 0];
                    s1 = p.h_scale[sb + 1];
                    s2 = p.h_scale[sb + 2];
                }
                const bool any_nonfin = !isfinite(s0) || !isfinite(s1) || !isfinite(s2);
                const float smax = fmaxf(s0, fmaxf(s1, s2));
                if (any_nonfin) {
                    sm.hs_mask[tid] = 0u;
                    sm.hs_r01[tid] = 1.0f;
                    sm.hs_r12[tid] = 1.0f;
                    sm.hs_final[tid] = s0 + s1 + s2;
                } else if (smax > 0.0f) {
                    const float thr = smax * 1.0e-6f;
                    const float e0 = (s0 >= thr) ? s0 : 0.0f;
                    const float e1 = (s1 >= thr) ? s1 : 0.0f;
                    const float e2 = (s2 >= thr) ? s2 : 0.0f;
                    sm.hs_mask[tid] = static_cast<std::uint8_t>(
                        ((e0 > 0.0f) ? 1u : 0u) | ((e1 > 0.0f) ? 2u : 0u) | ((e2 > 0.0f) ? 4u : 0u));
                    float c = e0;
                    if (e1 > 0.0f) {
                        sm.hs_r01[tid] = c / e1;
                        c = e1;
                    } else {
                        sm.hs_r01[tid] = 1.0f;
                    }
                    if (e2 > 0.0f) {
                        sm.hs_r12[tid] = c / e2;
                        c = e2;
                    } else {
                        sm.hs_r12[tid] = 1.0f;
                    }
                    sm.hs_final[tid] = c * 64.0f;
                } else {
                    sm.hs_mask[tid] = 0u;
                    sm.hs_r01[tid] = 1.0f;
                    sm.hs_r12[tid] = 1.0f;
                    sm.hs_final[tid] = 0.0f;
                }
            }
            fp4_common::mbar_arrive(&sm.task_ready);
            named_bar(C::WGS + 1, 128);
        }
        constexpr int kChunks16 = D / 16;
        constexpr int kC16PerSeg = kChunks16 / 3;
        const int total_c16 = n_pad * kChunks16;
        const int xg_bytes = is_cold8 ? 256 : (is_bm32 ? 1024 : 512);
        for (int idx = tid; idx < total_c16; idx += C::kThreads) {
            const int col = idx / kChunks16;
            const int c16 = idx - col * kChunks16;
            const int seg = c16 / kC16PerSeg;
            const bool valid = ((sm.hs_mask[col] >> seg) & 1u) != 0u;
            const int slot_idx = is_cold8 ? 0 : (is_bm32 ? ((col >> 5) << 2) : ((col >> 4) << 1));
            const int lcol = is_cold8 ? col : (is_bm32 ? (col & 31) : (col & 15));
            const int g = c16 >> 1;
            const int half = c16 & 1;
            const int dst_off = g * xg_bytes + (lcol >> 3) * 256 + half * 128 + (lcol & 7) * 16;
            const std::uint32_t dst = smem_u32(sm.h_smem + slot_idx * C::kHMTile8Bytes + dst_off);
            const std::uint8_t* src = p.h_fp8 + static_cast<std::size_t>(off + (valid ? col : 0)) * D + c16 * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                     :: "r"(smem_u32(&sm.h_ready)) : "memory");
        return;
    }

    if constexpr (IsProducer) {
        fp4_common::mbar_arrive(&sm.task_ready);
    }

    const int g_warp = tid >> 5;
    const int lane = tid & 31;

    for (int col = g_warp; col < n_pad; col += kNumWarps) {
        const bool valid = (col < n);
        const __nv_bfloat16* row_ptr = valid ? (p.h_bf16 + static_cast<std::size_t>(off + col) * D) : nullptr;
        float amax = 0.0f;

        if (valid) {
#pragma unroll
            for (int ps = 0; ps < kPasses; ++ps) {
                const int c8 = ps * 32 + lane;
                if (c8 < kChunks8) {
                    uint4 raw;
                    if constexpr (C::kChunksPerV == 1) {
                        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    } else {
                        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    }
                    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        amax = fmaxf(amax, fabsf(__uint_as_float(words[i] << 16)));
                        amax = fmaxf(amax, fabsf(__uint_as_float(words[i] & 0xffff0000u)));
                    }
                }
            }
        }

        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

        const bool fin_pos = valid && isfinite(amax) && (amax > 0.0f);
        const float scale = fin_pos ? (amax * (64.0f / 448.0f)) : ((valid && !isfinite(amax)) ? amax : 0.0f);
        const float inv = (fin_pos && amax >= 1.0e-30f) ? (448.0f / amax) : 0.0f;
        if (lane == 0) {
            sm.hs_r01[col] = 1.0f;
            sm.hs_r12[col] = 1.0f;
            sm.hs_final[col] = scale;
        }

        const int slot_idx = is_cold8 ? 0 : (is_bm32 ? ((col >> 5) << 2) : ((col >> 4) << 1));
        const int lcol = is_cold8 ? col : (is_bm32 ? (col & 31) : (col & 15));
        const int xg_bytes = is_cold8 ? 256 : (is_bm32 ? 1024 : 512);
#pragma unroll
        for (int ps = 0; ps < kPasses; ++ps) {
            const int c8 = ps * 32 + lane;
            if (c8 < kChunks8) {
                std::uint32_t out_w[2];
                if (fin_pos) {
                    uint4 raw;
                    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                 : "l"(row_ptr + c8 * 8) : "memory");
                    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        std::uint32_t w = 0u;
#pragma unroll
                        for (int pr = 0; pr < 2; ++pr) {
                            const std::uint32_t wd = words[2 * h + pr];
                            const float2 pair = make_float2(
                                scale_to_fp8_range(__uint_as_float(wd << 16), amax, inv),
                                scale_to_fp8_range(__uint_as_float(wd & 0xffff0000u), amax, inv));
                            const __nv_fp8x2_storage_t codes =
                                __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
                            w |= static_cast<std::uint32_t>(codes) << (16 * pr);
                        }
                        out_w[h] = w;
                    }
                } else {
                    out_w[0] = 0u;
                    out_w[1] = 0u;
                }
                const int kb = c8 * 8;
                const int g = kb >> 5;
                const int half = (kb >> 4) & 1;
                const int rem = kb & 15;
                const int dst_off = g * xg_bytes + (lcol >> 3) * 256 + half * 128 + (lcol & 7) * 16 + rem;
                *reinterpret_cast<uint2*>(sm.h_smem + slot_idx * C::kHMTile8Bytes + dst_off) = make_uint2(out_w[0], out_w[1]);
            }
        }
    }
    fp4_common::mbar_arrive(&sm.h_ready);
}

template <class C, int OutMode, int BM_U>
__device__ __forceinline__ void store_w2_hybrid32_epi(
    const HighTFp8Params& p,
    W2Hybrid32Smem<C>& sm,
    const float (&acc_m)[BM_U / 2],
    int rt_id,
    int m_idx) {
    int tid_e;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_e));
    const int cw = __shfl_sync(0xffffffffu, tid_e >> 7, 0) - 1;
    const int t = tid_e & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    const int n = sm.bcast[5];
    const int bar = 1 + cw;
    const int r0_loc = 16 * warp + (lane >> 2);
#pragma unroll
    for (int jj = 0; jj < BM_U / 8; ++jj) {
        const int row_base = m_idx * BM_U + jj * 8;
        if (row_base >= n) return;
        if constexpr (OutMode == 1 || OutMode == 2) {
            auto* dst_base = static_cast<__nv_bfloat16*>(p.slots);
            auto* my_epi = reinterpret_cast<__nv_bfloat16*>(sm.epi[cw]);
            const int st_col = t >> 3;
            const int st_c8 = t & 7;
            const bool keep_slots_l2 = (p.rows <= 1024);
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int lcol = 2 * quad + qq;
                const float hs = sm.hs_final[row_base + lcol];
                my_epi[lcol * 64 + r0_loc] = __float2bfloat16_rn(acc_m[4 * jj + qq] * hs);
                my_epi[lcol * 64 + r0_loc + 8] = __float2bfloat16_rn(acc_m[4 * jj + 2 + qq] * hs);
            }
            named_bar(bar, 128);
            if (st_col < 8 && row_base + st_col < n) {
                const int dst_row = sm.slots_idx[row_base + st_col];
                const uint4 val = *reinterpret_cast<const uint4*>(my_epi + st_col * 64 + st_c8 * 8);
                __nv_bfloat16* out = dst_base + static_cast<std::size_t>(dst_row) * kHidden + rt_id * 64 + st_c8 * 8;
                if constexpr (OutMode == 2) {
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 0), "r"(val.x) : "memory");
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 2), "r"(val.y) : "memory");
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 4), "r"(val.z) : "memory");
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 6), "r"(val.w) : "memory");
                } else if (keep_slots_l2) {
                    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                } else {
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                }
            }
            named_bar(bar, 128);
        } else {
            auto* dst_base = static_cast<float*>(p.slots);
            auto* my_epi = reinterpret_cast<float*>(sm.epi[cw]);
            const bool keep_slots_l2 = (p.rows <= 320);
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int lcol = 2 * quad + qq;
                const float hs = sm.hs_final[row_base + lcol];
                my_epi[lcol * 64 + r0_loc] = acc_m[4 * jj + qq] * hs;
                my_epi[lcol * 64 + r0_loc + 8] = acc_m[4 * jj + 2 + qq] * hs;
            }
            named_bar(bar, 128);
            const int st_col = t >> 4;
            const int st_c4 = t & 15;
            if (row_base + st_col < n) {
                const int dst_row = sm.slots_idx[row_base + st_col];
                const float4 val = *reinterpret_cast<const float4*>(my_epi + st_col * 64 + st_c4 * 4);
                float* out = dst_base + static_cast<std::size_t>(dst_row) * kHidden + rt_id * 64 + st_c4 * 4;
                if (keep_slots_l2) {
                    asm volatile("st.global.wb.v4.f32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                } else {
                    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                }
            }
            named_bar(bar, 128);
        }
    }
}

template <class C, int OutMode, int BM_U, int M>
__device__ __forceinline__ void run_w2_hybrid32_step_tpw2(
    const HighTFp8Params& p,
    W2Hybrid32Smem<C>& sm,
    int cw,
    int t,
    int quad,
    int step,
    int rt_base,
    std::uint32_t& stage_state) {
    constexpr int G2 = C::G2, STAGES = C::STAGES, kSubG = C::kSubG, kSubStages = C::kSubStages;
    constexpr int NA_U = BM_U / 2;
    constexpr int kXG = BM_U * 32;
    constexpr int kSlotStride = BM_U / 8;  // 1 (BM_U=8) or 2 (BM_U=16)
    float acc0[M][NA_U], acc1[M][NA_U];
    float p0[NA_U], p1[NA_U];
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int i = 0; i < NA_U; ++i) {
            acc0[m][i] = 0.0f;
            acc1[m][i] = 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < NA_U; ++i) {
        p0[i] = 0.0f;
        p1[i] = 0.0f;
    }

    const int ct0 = cw * 2;
    const int ct1 = cw * 2 + 1;
    std::uint32_t a0[4], a1[4] = {};
    float prev_ws1_l = 0.0f, prev_ws1_h = 0.0f;
    const bool seg_rescale = (kSubStages == 3) && (p.h_fp8 != nullptr);

    auto read_scale = [&](int m_slot, int ct, int g_global, float& ws_lo, float& ws_hi) __attribute__((always_inline)) {
        const std::uint32_t pair16 = *reinterpret_cast<const std::uint16_t*>(
            sm.m_ring[m_slot][ct] + w4::meta_index(0, g_global, G2, t, 0));
        ws_lo = e8m0_byte_to_f32<0>(pair16);
        ws_hi = e8m0_byte_to_f32<1>(pair16);
    };

    auto run_w2_g2 = [&](std::uint32_t w0l, std::uint32_t w0h, std::uint32_t w1l, std::uint32_t w1h,
                         float ws0l, float ws0h, float ws1l, float ws1h, int g_global, bool has_prev) __attribute__((always_inline)) {
        const std::uint8_t* h0 = sm.h_smem + g_global * kXG;
        [[maybe_unused]] const std::uint8_t* h1 = sm.h_smem + kSlotStride * C::kHMTile8Bytes + g_global * kXG;

        decode_b1_pair(w0l, w0h, a0);
        fp4_common::wgmma_fence();
        wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(h0), p0);
        fp4_common::wgmma_commit();
        fp4_common::wgmma_wait<1>();
        fp4_common::fence_regs(p1);
        if (has_prev) {
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
            promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);
        }
        if constexpr (M == 2) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a0, bdesc_fp8(h1), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc0[0], p0, ws0l, ws0h);
        }

        decode_b1_pair(w1l, w1h, a1);
        if constexpr (M == 1) {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(h0), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[0], p0, ws0l, ws0h);
        } else {
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(h0), p0);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p1);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            promote_b1<BM_U>(acc0[1], p1, ws0l, ws0h);
            fp4_common::wgmma_fence();
            wgmma_e4m3_zero<BM_U>(a1, bdesc_fp8(h1), p1);
            fp4_common::wgmma_commit();
            fp4_common::wgmma_wait<1>();
            fp4_common::fence_regs(p0);
            promote_b1<BM_U>(acc1[0], p0, ws1l, ws1h);
        }
        prev_ws1_l = ws1l;
        prev_ws1_h = ws1h;
    };

#pragma unroll 1
    for (int ss = 0; ss < kSubStages; ++ss) {
        int s;
        std::uint32_t phase;
        if constexpr (kSubStages == STAGES) {
            s = ss;
            phase = (stage_state >> 1) & 1u;
        } else {
            s = static_cast<int>(stage_state % static_cast<std::uint32_t>(STAGES));
            phase = (stage_state / static_cast<std::uint32_t>(STAGES)) & 1u;
            ++stage_state;
        }
        const int m_slot = (kSubStages == 1) ? s : (step & 1);
        mbar_wait_wg(&sm.full[s], phase);

        constexpr int kPairs = kSubG / 2;
        const int g_base = ss * kSubG;
#pragma unroll
        for (int pi = 0; pi < kPairs; ++pi) {
            const uint4 wa = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct0] + pi * 2048 + t * 16);
            const uint4 wb = *reinterpret_cast<const uint4*>(sm.w_ring[s][ct1] + pi * 2048 + t * 16);
            const int g0 = g_base + 2 * pi;
            const int g1 = g0 + 1;
            float ws0l_a, ws0h_a, ws1l_a, ws1h_a;
            float ws0l_b, ws0h_b, ws1l_b, ws1h_b;
            read_scale(m_slot, ct0, g0, ws0l_a, ws0h_a);
            read_scale(m_slot, ct1, g0, ws1l_a, ws1h_a);
            read_scale(m_slot, ct0, g1, ws0l_b, ws0h_b);
            read_scale(m_slot, ct1, g1, ws1l_b, ws1h_b);
            if constexpr (kSubG % 2 == 0) {
                if (pi == kPairs - 1) {
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
            }
            run_w2_g2(wa.x, wa.y, wb.x, wb.y, ws0l_a, ws0h_a, ws1l_a, ws1h_a, g0, (pi > 0) || (ss > 0 && !seg_rescale));
            run_w2_g2(wa.z, wa.w, wb.z, wb.w, ws0l_b, ws0h_b, ws1l_b, ws1h_b, g1, true);
        }
        if constexpr (kSubG % 2 == 1) {
            const uint2 wt0 = *reinterpret_cast<const uint2*>(sm.w_ring[s][ct0] + kPairs * 2048 + t * 8);
            const uint2 wt1 = *reinterpret_cast<const uint2*>(sm.w_ring[s][ct1] + kPairs * 2048 + t * 8);
            const int gt = g_base + 2 * kPairs;
            float ws0l, ws0h, ws1l, ws1h;
            read_scale(m_slot, ct0, gt, ws0l, ws0h);
            read_scale(m_slot, ct1, gt, ws1l, ws1h);
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[s]);
            run_w2_g2(wt0.x, wt0.y, wt1.x, wt1.y, ws0l, ws0h, ws1l, ws1h, gt, gt > 0);
        }
        if constexpr (kSubStages == 3) {
            if (seg_rescale && ss < 2) {
                fp4_common::wgmma_wait<0>();
                fp4_common::fence_regs(p1);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    fp4_common::fence_reg(a0[r]);
                    fp4_common::fence_reg(a1[r]);
                }
                promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);
                const float* r_ptr = (ss == 0) ? sm.hs_r01 : sm.hs_r12;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const int m_base = m * BM_U;
#pragma unroll
                    for (int jj = 0; jj < BM_U / 8; ++jj) {
                        const float r0 = r_ptr[m_base + 8 * jj + 2 * quad + 0];
                        const float r1 = r_ptr[m_base + 8 * jj + 2 * quad + 1];
                        acc0[m][4 * jj + 0] *= r0;
                        acc0[m][4 * jj + 1] *= r1;
                        acc0[m][4 * jj + 2] *= r0;
                        acc0[m][4 * jj + 3] *= r1;
                        acc1[m][4 * jj + 0] *= r0;
                        acc1[m][4 * jj + 1] *= r1;
                        acc1[m][4 * jj + 2] *= r0;
                        acc1[m][4 * jj + 3] *= r1;
                    }
                }
            }
        }
    }
    if constexpr (kSubStages == STAGES) {
        stage_state ^= 2u;
    }
    fp4_common::wgmma_wait<0>();
    fp4_common::fence_regs(p1);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        fp4_common::fence_reg(a0[r]);
        fp4_common::fence_reg(a1[r]);
    }
    promote_b1<BM_U>(acc1[M - 1], p1, prev_ws1_l, prev_ws1_h);

#pragma unroll
    for (int m = 0; m < M; ++m) {
        store_w2_hybrid32_epi<C, OutMode, BM_U>(p, sm, acc0[m], rt_base, m);
        store_w2_hybrid32_epi<C, OutMode, BM_U>(p, sm, acc1[m], rt_base + 1, m);
    }
}

template <class C, int OutMode>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w2_hybrid32_kernel(
    const __grid_constant__ HighTFp8Params p) {
    constexpr int WGS = C::WGS, G2 = C::G2, STAGES = C::STAGES;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int kSubStages = C::kSubStages;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W2Hybrid32Smem<C>& sm = *reinterpret_cast<W2Hybrid32Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 1);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        fp4_common::mbar_init(&sm.task_ready, 128);
        fp4_common::mbar_init(&sm.h_ready, C::kThreads);
        fp4_common::mbar_init(&sm.task_done, WGS * 128);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < 8) {
        sm.bcast[tid] = 0;
    }
    __syncthreads();
    fp4_common::pdl_wait();
    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix<C::BM_MAX, 8>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    constexpr bool kExactChunk = (kRowTiles % C::kChunkTiles == 0);
    constexpr bool kExactStep = kExactChunk && (C::kChunkTiles % kTilesPerCta == 0);

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        int ptid;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ptid));
        int global_stage = 0;
        for (int task_iter = 0;; ++task_iter) {
            const std::uint32_t tphase = static_cast<std::uint32_t>(task_iter & 1);
            if (task_iter > 0) {
                mbar_wait_wg(&sm.task_done, tphase ^ 1u);
            }
            if (ptid == 0) {
                const int total_items = sm.bcast[0] * C::kChunksPerV;
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / C::kChunksPerV;
                    int e, off, n, nv;
                    vfind_chunk<C::BM_MAX>(sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[1], v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            named_bar(WGS + 1, 128);
            const int item = sm.bcast[2];
            if (item >= sm.bcast[0] * C::kChunksPerV) {
                fp4_common::mbar_arrive(&sm.task_ready);
                break;
            }

            load_and_quant_h_hybrid32_coop<C, OutMode, true>(p, sm, ptid, sm.bcast[4], sm.bcast[5]);

            if (ptid == 0) {
                const int ck = sm.bcast[2] % C::kChunksPerV;
                const int rt0 = ck * C::kChunkTiles;
                const int rt_end = kExactChunk ? (rt0 + C::kChunkTiles) : min(rt0 + C::kChunkTiles, kRowTiles);
                const int steps_here = kExactChunk
                    ? ((C::kChunkTiles + kTilesPerCta - 1) / kTilesPerCta)
                    : ((rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta);
                const int e = sm.bcast[3];
                const bool use_evict = (sm.bcast[6] == 1);
                const std::uint64_t evict = fp4_common::policy_evict_first();
                const std::size_t exp_w2_base = static_cast<std::size_t>(e) * kRowTiles * C::B2;
                for (int step = 0; step < steps_here; ++step) {
                    const int step_rt0 = rt0 + step * kTilesPerCta;
                    const int active_tiles = kExactStep ? kTilesPerCta : min(kTilesPerCta, rt_end - step_rt0);
                    const int m_slot_step = step & 1;
#pragma unroll
                    for (int ss = 0; ss < kSubStages; ++ss) {
                        int s, phase;
                        bool need_wait;
                        if constexpr (kSubStages == STAGES) {
                            s = ss;
                            phase = global_stage & 1;
                            need_wait = (global_stage > 0);
                        } else {
                            s = global_stage % STAGES;
                            phase = (global_stage / STAGES) & 1;
                            need_wait = (global_stage >= STAGES);
                            ++global_stage;
                        }
                        if (need_wait) {
                            mbar_wait_single(&sm.empty[s], phase ^ 1);
                        }
                        const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWSubBytes);
                        const std::uint32_t m_tx = (ss == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaBytes) : 0u;
                        fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                        const int m_slot = (kSubStages == 1) ? s : m_slot_step;
#pragma unroll
                        for (int ct = 0; ct < kTilesPerCta; ++ct) {
                            if constexpr (!kExactStep) {
                                if (ct >= active_tiles) break;
                            }
                            const int rt = step_rt0 + ct;
                            const std::size_t blk_off = exp_w2_base + static_cast<std::size_t>(rt) * C::B2;
                            const std::uint8_t* w_src = p.w2 + blk_off + ss * C::kWSubBytes;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s]);
                            }
                            if (ss == 0) {
                                const std::uint8_t* m_src = p.w2 + blk_off + G2 * 1024;
                                if (use_evict) {
                                    fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s], evict);
                                } else {
                                    fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s]);
                                }
                            }
                        }
                    }
                    if constexpr (kSubStages == STAGES) {
                        ++global_stage;
                    }
                }
            }
            __syncwarp(0xffffffffu);
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
        // When kSubStages == STAGES, pack task parity (bit 0) and step stage parity (bit 1)
        // into a single uniform register. Otherwise keep separate tphase + global_stage.
        std::uint32_t stage_state = 0u;
        std::uint32_t tphase_sep = 0u;
        for (;;) {
            const std::uint32_t tphase = (kSubStages == STAGES) ? (stage_state & 1u) : tphase_sep;
            mbar_wait_wg(&sm.task_ready, tphase);
            const int item = sm.bcast[2];
            if (item >= sm.bcast[0] * C::kChunksPerV) break;

            int ctid;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ctid));
            load_and_quant_h_hybrid32_coop<C, OutMode, false>(p, sm, ctid, sm.bcast[4], sm.bcast[5]);
            mbar_wait_wg(&sm.h_ready, tphase);
            fp4_common::fence_proxy_async();

            const int ck = sm.bcast[2] % C::kChunksPerV;
            const int rt0 = ck * C::kChunkTiles;
            const int rt_end = kExactChunk ? (rt0 + C::kChunkTiles) : min(rt0 + C::kChunkTiles, kRowTiles);
            const int steps_here = kExactChunk
                ? ((C::kChunkTiles + kTilesPerCta - 1) / kTilesPerCta)
                : ((rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta);
            const int n = sm.bcast[5];
            const int cw = __shfl_sync(0xffffffffu, ctid >> 7, 0) - 1;
            const int t = ctid & 127;
            const int quad = t & 3;

            auto run_all_steps = [&]<int BM_U, int M>() __attribute__((always_inline)) {
                for (int step = 0; step < steps_here; ++step) {
                    const int rt_base = rt0 + step * kTilesPerCta + cw * 2;
                    if constexpr (!kExactStep) {
                        if (rt_base >= rt_end) {
                            for (int ss = 0; ss < kSubStages; ++ss) {
                                int s;
                                std::uint32_t phase;
                                if constexpr (kSubStages == STAGES) {
                                    s = ss;
                                    phase = (stage_state >> 1) & 1u;
                                } else {
                                    s = static_cast<int>(stage_state % static_cast<std::uint32_t>(STAGES));
                                    phase = (stage_state / static_cast<std::uint32_t>(STAGES)) & 1u;
                                    ++stage_state;
                                }
                                mbar_wait_wg(&sm.full[s], phase);
                                fp4_common::mbar_arrive(&sm.empty[s]);
                            }
                            if constexpr (kSubStages == STAGES) {
                                stage_state ^= 2u;
                            }
                            continue;
                        }
                    }
                    run_w2_hybrid32_step_tpw2<C, OutMode, BM_U, M>(p, sm, cw, t, quad, step, rt_base, stage_state);
                }
            };

            if (n <= 8) {
                run_all_steps.template operator()<8, 1>();
            } else if (n <= 16) {
                run_all_steps.template operator()<16, 1>();
            } else if constexpr (C::BM_MAX == 64) {
                if (n <= 32) {
                    run_all_steps.template operator()<32, 1>();
                } else {
                    run_all_steps.template operator()<32, 2>();
                }
            } else {
                run_all_steps.template operator()<16, 2>();
            }
            fp4_common::mbar_arrive(&sm.task_done);
            if constexpr (kSubStages == STAGES) {
                stage_state ^= 1u;
            } else {
                tphase_sep ^= 1u;
            }
        }
    }

    __syncthreads();
    const int exit_tid = static_cast<int>(threadIdx.x);
    if (exit_tid == 0) {
        __threadfence();
        sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
    }
    __syncthreads();
    if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && exit_tid == 0) {
        *p.work_next = 0;
        *p.cta_done = 0;
    }
    fp4_common::pdl_trigger();
}

template <class C>
constexpr std::size_t w13_hybrid32_smem_bytes() {
    return sizeof(W13Hybrid32Smem<C>);
}

template <class C>
constexpr std::size_t w2_hybrid32_smem_bytes() {
    return sizeof(W2Hybrid32Smem<C>);
}

// ============================================================================
// Dynamic-BM Prefill W13 & W2 (BM ∈ {32, 64, 128}, WGS=3, TPW=1, Folded B1)
// ============================================================================
// - W13Dyn128: supports TP4 (D=576, 2x1 CTA Cluster DSMEM x_fp8 multicast ->
//   0.5x x_fp8 HBM traffic + cluster-cooperative 3-segment h_fp8) and TP8
//   (D=288, TGROUPS=3 -> native 3-segment h_fp8), plus 6-bucket descending LPT.
// - W2Dyn128: renorm-free 3-segment h_fp8 via pure cp.async + overflow-safe
//   Horner rescale, dual BM=64 half-tile epilogue/WGMMA overlap (0 extra regs),
//   configurable kChunkTiles (40/42/80), and TP8 (D=288, G2=9, kSubG=3).

__device__ __forceinline__ int dyn128_cluster_rank() {
    int r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

__device__ __forceinline__ std::uint32_t dyn128_mapa_peer_u32(std::uint32_t addr, int peer_rank) {
    std::uint32_t out;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(peer_rank));
    return out;
}

__device__ __forceinline__ void dyn128_st_cluster_s32(std::uint32_t peer_addr, int val) {
    asm volatile("st.shared::cluster.s32 [%0], %1;" :: "r"(peer_addr), "r"(val) : "memory");
}

__device__ __forceinline__ void dyn128_st_cluster_f32(std::uint32_t peer_addr, float val) {
    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(peer_addr), "f"(val) : "memory");
}

__device__ __forceinline__ void dyn128_st_cluster_v4_u32(std::uint32_t peer_addr, uint4 v) {
    asm volatile("st.shared::cluster.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(peer_addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void dyn128_mbar_arrive_cluster(std::uint32_t peer_bar_addr) {
    asm volatile("fence.acq_rel.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(peer_bar_addr) : "memory");
}

__device__ __forceinline__ void dyn128_mbar_wait_cluster(std::uint64_t* bar, std::uint32_t parity) {
    asm volatile(
        "{ .reg .pred p; "
        "MWC%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; "
        "@!p bra MWC%=; }"
        :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void dyn128_bulk_s2cluster(
    std::uint32_t peer_dst_u32,
    std::uint32_t local_src_u32,
    std::uint32_t bytes,
    std::uint32_t peer_bar_u32) {
    asm volatile(
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(peer_dst_u32), "r"(local_src_u32), "r"(bytes), "r"(peer_bar_u32)
        : "memory");
}

__device__ __forceinline__ void dyn128_cluster_sync() {
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// 6-bucket descending LPT routing prefix for Dyn128 (>512, 257..512, 129..256,
// 65..128, 33..64, 1..32). Zero extra SMEM, 100% deterministic: launches hot
// multi-tile Zipf experts first and packs cold <=32 experts into tail waves.
template <int BM, typename SmallInt = int>
__device__ __forceinline__ void build_routing_prefix_lpt6(
    const HighTFp8Params& p,
    SmallInt* s_act,
    SmallInt* s_cnt,
    int* s_offs,
    SmallInt* s_pre,
    int& out_V,
    int& out_na,
    int tid) {
    if (tid < 32) {
        const int na = *p.num_active;
        for (int i = tid; i < p.experts; i += 32) {
            if (i < na) s_pre[i] = static_cast<SmallInt>(p.active_experts[i]);
            s_cnt[i] = static_cast<SmallInt>(p.expert_count[i]);
            s_offs[i] = p.expert_offset[i];
        }
        __syncwarp();

        int bcnt0 = 0, bcnt1 = 0, bcnt2 = 0, bcnt3 = 0, bcnt4 = 0;
        for (int i0 = 0; i0 < na; i0 += 32) {
            const int i = i0 + tid;
            const int c = (i < na) ? static_cast<int>(s_cnt[s_pre[i]]) : 0;
            bcnt0 += __popc(__ballot_sync(0xffffffffu, i < na && c > 512));
            bcnt1 += __popc(__ballot_sync(0xffffffffu, i < na && c > 256 && c <= 512));
            bcnt2 += __popc(__ballot_sync(0xffffffffu, i < na && c > 128 && c <= 256));
            bcnt3 += __popc(__ballot_sync(0xffffffffu, i < na && c > 64 && c <= 128));
            bcnt4 += __popc(__ballot_sync(0xffffffffu, i < na && c > 32 && c <= 64));
        }
        int boff0 = 0;
        int boff1 = bcnt0;
        int boff2 = boff1 + bcnt1;
        int boff3 = boff2 + bcnt2;
        int boff4 = boff3 + bcnt3;
        int boff5 = boff4 + bcnt4;
        const unsigned lane_lt = (1u << tid) - 1u;
        for (int i0 = 0; i0 < na; i0 += 32) {
            const int i = i0 + tid;
            const int e = (i < na) ? static_cast<int>(s_pre[i]) : 0;
            const int c = (i < na) ? static_cast<int>(s_cnt[e]) : 0;
            const unsigned m0 = __ballot_sync(0xffffffffu, i < na && c > 512);
            const unsigned m1 = __ballot_sync(0xffffffffu, i < na && c > 256 && c <= 512);
            const unsigned m2 = __ballot_sync(0xffffffffu, i < na && c > 128 && c <= 256);
            const unsigned m3 = __ballot_sync(0xffffffffu, i < na && c > 64 && c <= 128);
            const unsigned m4 = __ballot_sync(0xffffffffu, i < na && c > 32 && c <= 64);
            const unsigned m5 = __ballot_sync(0xffffffffu, i < na && c <= 32);
            if (i < na) {
                int dst;
                if (c > 512)      dst = boff0 + __popc(m0 & lane_lt);
                else if (c > 256) dst = boff1 + __popc(m1 & lane_lt);
                else if (c > 128) dst = boff2 + __popc(m2 & lane_lt);
                else if (c > 64)  dst = boff3 + __popc(m3 & lane_lt);
                else if (c > 32)  dst = boff4 + __popc(m4 & lane_lt);
                else              dst = boff5 + __popc(m5 & lane_lt);
                s_act[dst] = static_cast<SmallInt>(e);
            }
            boff0 += __popc(m0);
            boff1 += __popc(m1);
            boff2 += __popc(m2);
            boff3 += __popc(m3);
            boff4 += __popc(m4);
            boff5 += __popc(m5);
        }
        __syncwarp();
        int base = 0;
        for (int i0 = 0; i0 < na; i0 += 32) {
            const int i = i0 + tid;
            int nv = 0;
            if (i < na) {
                const int e = static_cast<int>(s_act[i]);
                const int n = static_cast<int>(s_cnt[e]);
                nv = (n + BM - 1) / BM;
            }
            int incl = nv;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int o = __shfl_up_sync(0xffffffffu, incl, d);
                if (tid >= d) incl += o;
            }
            if (i < na) s_pre[i] = static_cast<SmallInt>(base + incl);
            base += __shfl_sync(0xffffffffu, incl, 31);
        }
        if (tid == 0) {
            out_V = base;
            out_na = na;
        }
    }
}

template <int D_, int WGS_ = 3, int STAGES_ = 5, int MIN_CTAS_ = 1, int CLUSTER_X_ = 1>
struct W13Dyn128Cfg {
    static constexpr int D = D_;
    static constexpr int BM_MAX = 128;
    static constexpr int WGS = WGS_;
    static constexpr int STAGES = STAGES_;
    static constexpr int kMinCtas = MIN_CTAS_;
    static constexpr int kClusterX = CLUSTER_X_;
    static constexpr int TPW = 1;
    static constexpr int kTilesPerCta = WGS * TPW;
    static constexpr int TILES = 2 * D / 64;                                  // 18 (TP4), 9 (TP8)
    static constexpr int TGROUPS = (TILES + kTilesPerCta - 1) / kTilesPerCta; // 6 (TP4), 3 (TP8)
    static constexpr int kWorkGroups = TGROUPS / kClusterX;                   // 3 (TP4 C=2 / TP8 C=1), 6 (TP4 C=1)
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kKStep = 128;
    static constexpr int kTotalStages = kHidden / kKStep;  // 40
    static constexpr int kXStageBytes = BM_MAX * kKStep;   // 16384 B
    static constexpr int kWStageBytes = 4096;
    static constexpr int kMetaWinBytes = 1024;
    static constexpr int kProdRegs = 56;
    static constexpr int kConsRegs = 152;
    static_assert((TILES == 18 && TGROUPS == 6 && (kClusterX == 1 || kClusterX == 2)) ||
                  (TILES == 9 && TGROUPS == 3 && kClusterX == 1));
    static_assert(STAGES <= 5, "m_ring[2] requires STAGES <= 5");
    static_assert(kProdRegs + WGS * kConsRegs <= 512);
};

template <class C>
struct W13Dyn128Smem {
    alignas(16) uint2 b2_lut[16];
    alignas(1024) std::uint8_t x_ring[C::STAGES][C::kXStageBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWStageBytes];
    alignas(256) std::uint8_t m_ring[2][C::kTilesPerCta][C::kMetaWinBytes];
    alignas(128) __nv_bfloat16 epi[C::WGS][128 * 32];
    alignas(128) float s_wamax[C::WGS][4][128];
    alignas(16) float s_local_amax[C::kClusterX == 2 ? 128 : 1];
    alignas(16) float s_peer_amax[C::kClusterX == 2 ? 2 : 1][C::kClusterX == 2 ? 128 : 1];
    int toks[128];
    float colw[128];
    float xsc[128];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
    std::uint64_t x_loc[C::kClusterX == 2 ? C::STAGES : 1];
    std::uint64_t amax_ready[C::kClusterX == 2 ? 2 : 1];
};

template <class C, int BM>
__device__ __forceinline__ void run_w13_dyn128_bm(
    const HighTFp8Params& p,
    W13Dyn128Smem<C>& sm,
    int cluster_rank,
    int peer_rank,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int bar,
    int off,
    int n,
    int seg_id,
    int tile_id,
    int& global_stage,
    int& amax_iter) {
    constexpr int STAGES = C::STAGES;
    constexpr int WGS = C::WGS;
    constexpr int NA = BM / 2;
    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

    std::uint32_t a0[4], a1[4];
    std::uint32_t cur_max_l = 0u, cur_max_h = 0u;
    const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);

    auto wait_full = [&](int s, int phase) __attribute__((always_inline)) {
        if constexpr (C::kClusterX == 2) {
            dyn128_mbar_wait_cluster(&sm.full[s], static_cast<std::uint32_t>(phase));
        } else {
            fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
        }
    };
    auto release_empty = [&](int s) __attribute__((always_inline)) {
        fp4_common::fence_proxy_async();
        fp4_common::mbar_arrive(&sm.empty[s]);
        if constexpr (C::kClusterX == 2) {
            named_bar(bar, 128);
            if (t == 0) {
                dyn128_mbar_arrive_cluster(dyn128_mapa_peer_u32(smem_u32(&sm.empty[s]), peer_rank));
            }
        }
    };

    int cur_s = global_stage % STAGES;
    int cur_phase = (global_stage / STAGES) & 1;
    wait_full(cur_s, cur_phase);
    fp4_common::fence_proxy_async();

    uint2 mv_win[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        mv_win[k] = *reinterpret_cast<const uint2*>(
            sm.m_ring[0][cw] + w4::meta_index(0, 4 * k, kW1Window, t, 0));
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        std::uint32_t kl, kh;
        meta4_max(mv_win[k], kl, kh);
        cur_max_l = max(cur_max_l, kl);
        cur_max_h = max(cur_max_h, kh);
    }
    uint4 wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][cw] + t * 16);
    uint4 wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[cur_s][cw] + 2048 + t * 16);
    decode_b1_lut(wv0.x, cur_max_l - (mv_win[0].x & 0xffu), lut_bytes, a0[0], a0[2]);
    decode_b1_lut(wv0.y, cur_max_h - ((mv_win[0].x >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);

    int prev_s = -1;
    auto run_sub_fold = [&]<int Sub>(int win) __attribute__((always_inline)) {
        const int s = cur_s;
        const std::uint8_t* x_base = sm.x_ring[s];
        const uint2 mv = mv_win[Sub];

        fp4_common::wgmma_fence();
        w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(x_base + 0 * BM * 32), acc);
        fp4_common::wgmma_commit();
        if constexpr (Sub != 0) {
            fp4_common::wgmma_wait<1>();
            post_wait_cfg_split(p.rows);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
            release_empty(prev_s);
        }

        decode_b1_lut(wv0.z, cur_max_l - ((mv.x >> 16) & 0xffu), lut_bytes, a1[0], a1[2]);
        decode_b1_lut(wv0.w, cur_max_h - ((mv.x >> 24) & 0xffu), lut_bytes, a1[1], a1[3]);
        fp4_common::wgmma_fence();
        w4::MmaRs<BM>::template e4m3<1>(a1, bdesc_fp8(x_base + 1 * BM * 32), acc);
        fp4_common::wgmma_commit();
        fp4_common::wgmma_wait<1>();
        post_wait_cfg_split(p.rows);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);

        decode_b1_lut(wv1.x, cur_max_l - (mv.y & 0xffu), lut_bytes, a0[0], a0[2]);
        decode_b1_lut(wv1.y, cur_max_h - ((mv.y >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);
        fp4_common::wgmma_fence();
        w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(x_base + 2 * BM * 32), acc);
        fp4_common::wgmma_commit();
        fp4_common::wgmma_wait<1>();
        post_wait_cfg_split(p.rows);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);

        decode_b1_lut(wv1.z, cur_max_l - ((mv.y >> 16) & 0xffu), lut_bytes, a1[0], a1[2]);
        decode_b1_lut(wv1.w, cur_max_h - ((mv.y >> 24) & 0xffu), lut_bytes, a1[1], a1[3]);
        fp4_common::wgmma_fence();
        w4::MmaRs<BM>::template e4m3<1>(a1, bdesc_fp8(x_base + 3 * BM * 32), acc);
        fp4_common::wgmma_commit();

        if constexpr (Sub < 3) {
            const int next_gs = global_stage + 1;
            const int next_s = next_gs % STAGES;
            const int next_phase = (next_gs / STAGES) & 1;
            wait_full(next_s, next_phase);
            fp4_common::fence_proxy_async();
            wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + t * 16);
            wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + 2048 + t * 16);
            fp4_common::wgmma_wait<1>();
            post_wait_cfg_split(p.rows);
#pragma unroll
            for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            const uint2 nmv = mv_win[Sub + 1];
            decode_b1_lut(wv0.x, cur_max_l - (nmv.x & 0xffu), lut_bytes, a0[0], a0[2]);
            decode_b1_lut(wv0.y, cur_max_h - ((nmv.x >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);
            prev_s = s;
            cur_s = next_s;
        } else {
            if (win + 1 < kWinCount) {
                const int next_gs = global_stage + 1;
                const int next_s = next_gs % STAGES;
                const int next_phase = (next_gs / STAGES) & 1;
                wait_full(next_s, next_phase);
                fp4_common::fence_proxy_async();
                wv0 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + t * 16);
                wv1 = *reinterpret_cast<const uint4*>(sm.w_ring[next_s][cw] + 2048 + t * 16);
                const int next_m_slot = (win + 1) & 1;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    mv_win[k] = *reinterpret_cast<const uint2*>(
                        sm.m_ring[next_m_slot][cw] + w4::meta_index(0, 4 * k, kW1Window, t, 0));
                }
                std::uint32_t wl = 0u, wh = 0u;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    std::uint32_t kl, kh;
                    meta4_max(mv_win[k], kl, kh);
                    wl = max(wl, kl);
                    wh = max(wh, kh);
                }
                fp4_common::wgmma_wait<0>();
                post_wait_cfg_split(p.rows);
                fp4_common::fence_regs(acc);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    fp4_common::fence_reg(a0[r]);
                    fp4_common::fence_reg(a1[r]);
                }
                release_empty(s);
                if (wl != cur_max_l || wh != cur_max_h) {
                    const float rl = exp2_diff_f32(cur_max_l, wl);
                    const float rh = exp2_diff_f32(cur_max_h, wh);
#pragma unroll
                    for (int jj = 0; jj < BM / 8; ++jj) {
                        acc[4 * jj + 0] *= rl;
                        acc[4 * jj + 1] *= rl;
                        acc[4 * jj + 2] *= rh;
                        acc[4 * jj + 3] *= rh;
                    }
                    cur_max_l = wl;
                    cur_max_h = wh;
                }
                decode_b1_lut(wv0.x, cur_max_l - (mv_win[0].x & 0xffu), lut_bytes, a0[0], a0[2]);
                decode_b1_lut(wv0.y, cur_max_h - ((mv_win[0].x >> 8) & 0xffu), lut_bytes, a0[1], a0[3]);
                cur_s = next_s;
            } else {
                fp4_common::wgmma_wait<0>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                release_empty(s);
            }
        }
        ++global_stage;
    };

    for (int win = 0; win < kWinCount; ++win) {
        run_sub_fold.template operator()<0>(win);
        run_sub_fold.template operator()<1>(win);
        run_sub_fold.template operator()<2>(win);
        run_sub_fold.template operator()<3>(win);
    }

    fp4_common::fence_regs(acc);
    const float ws_lo = folded_wscale(cur_max_l);
    const float ws_hi = folded_wscale(cur_max_h);
    const int ch = 8 * warp + (lane >> 2);
    __nv_bfloat16* my_epi = sm.epi[cw];

    if constexpr (C::kWorkGroups == 3) {
        if (p.h_fp8 != nullptr) {
#pragma unroll
            for (int jj = 0; jj < BM / 8; ++jj) {
                float amax_q[2] = {0.0f, 0.0f};
#pragma unroll
                for (int qq = 0; qq < 2; ++qq) {
                    const int col = 8 * jj + 2 * quad + qq;
                    if (col < n) {
                        const float xs = sm.xsc[col];
                        float gv = fp4_common::bf16_round(acc[4 * jj + qq] * (ws_lo * xs));
                        float uv = fp4_common::bf16_round(acc[4 * jj + 2 + qq] * (ws_hi * xs));
                        uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
                        gv = fminf(gv, kSwigluLimit);
                        const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
                        const __nv_bfloat16 bv = __float2bfloat16_rn(__fmul_rn(sm.colw[col], __fmul_rn(sl, uv)));
                        my_epi[col * 32 + ch] = bv;
                        amax_q[qq] = fabsf(__bfloat162float(bv));
                    }
                }
#pragma unroll
                for (int qq = 0; qq < 2; ++qq) {
                    float a = amax_q[qq];
                    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
                    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8));
                    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 16));
                    if (lane < 4) {
                        sm.s_wamax[cw][warp][8 * jj + 2 * quad + qq] = a;
                    }
                }
            }
            named_bar(4, WGS * 128);

            const int amax_slot = amax_iter & 1;
            const std::uint32_t amax_phase = static_cast<std::uint32_t>((amax_iter >> 1) & 1);
            if constexpr (C::kClusterX == 2) {
                if (cw == 0) {
                    float loc_a = 0.0f;
                    if (t < n) {
#pragma unroll
                        for (int wgi = 0; wgi < WGS; ++wgi) {
#pragma unroll
                            for (int wi = 0; wi < 4; ++wi) {
                                loc_a = fmaxf(loc_a, sm.s_wamax[wgi][wi][t]);
                            }
                        }
                    }
                    sm.s_local_amax[t] = loc_a;
                    dyn128_st_cluster_f32(
                        dyn128_mapa_peer_u32(smem_u32(&sm.s_peer_amax[amax_slot][t]), peer_rank), loc_a);
                    dyn128_mbar_arrive_cluster(
                        dyn128_mapa_peer_u32(smem_u32(&sm.amax_ready[amax_slot]), peer_rank));
                    dyn128_mbar_wait_cluster(&sm.amax_ready[amax_slot], amax_phase);
                }
                named_bar(4, WGS * 128);
                ++amax_iter;
            }

            const int total_v16 = n * 2;
            const bool keep_h_l2 = (p.rows <= 8192);
            for (int idx = t; idx < total_v16; idx += 128) {
                const int col = idx >> 1;
                const int c16 = idx & 1;
                float amax = 0.0f;
                if constexpr (C::kClusterX == 2) {
                    amax = fmaxf(sm.s_local_amax[col], sm.s_peer_amax[amax_slot][col]);
                } else {
#pragma unroll
                    for (int wgi = 0; wgi < WGS; ++wgi) {
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            amax = fmaxf(amax, sm.s_wamax[wgi][wi][col]);
                        }
                    }
                }
                const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
                if (amax > 0.0f) {
                    const __nv_bfloat16* ep = my_epi + col * 32 + c16 * 16;
                    const uint4 raw0 = *reinterpret_cast<const uint4*>(ep + 0);
                    const uint4 raw1 = *reinterpret_cast<const uint4*>(ep + 8);
                    auto cvt4 = [&](std::uint32_t a, std::uint32_t b) __attribute__((always_inline)) -> std::uint32_t {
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
                    out_v.x = cvt4(raw0.x, raw0.y);
                    out_v.y = cvt4(raw0.z, raw0.w);
                    out_v.z = cvt4(raw1.x, raw1.y);
                    out_v.w = cvt4(raw1.z, raw1.w);
                }
                std::uint8_t* dst = p.h_fp8 + static_cast<std::size_t>(off + col) * C::D + tile_id * 32 + c16 * 16;
                if (keep_h_l2) {
                    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(dst), "r"(out_v.x), "r"(out_v.y), "r"(out_v.z), "r"(out_v.w) : "memory");
                } else {
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(dst), "r"(out_v.x), "r"(out_v.y), "r"(out_v.z), "r"(out_v.w) : "memory");
                }
                if (cluster_rank == 0 && cw == 0 && c16 == 0) {
                    p.h_scale[static_cast<std::size_t>(off + col) * 3 + seg_id] =
                        (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                }
            }
            return;
        }
    }

#pragma unroll
    for (int jj = 0; jj < BM / 8; ++jj) {
#pragma unroll
        for (int qq = 0; qq < 2; ++qq) {
            const int col = 8 * jj + 2 * quad + qq;
            if (col >= n) continue;
            const float xs = sm.xsc[col];
            float gv = fp4_common::bf16_round(acc[4 * jj + qq] * (ws_lo * xs));
            float uv = fp4_common::bf16_round(acc[4 * jj + 2 + qq] * (ws_hi * xs));
            uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
            gv = fminf(gv, kSwigluLimit);
            const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
            const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
            const int swiz_ch = ((ch >> 3) ^ ((col >> 1) & 3)) * 8 + (ch & 7);
            my_epi[col * 32 + swiz_ch] = __float2bfloat16_rn(v);
        }
    }
    named_bar(bar, 128);
    const int total_v4 = n * 4;
    const bool keep_h_l2 = (p.rows <= 4096);
    for (int idx = t; idx < total_v4; idx += 128) {
        const int col = idx >> 2;
        const int c4 = idx & 3;
        const uint4 val = *reinterpret_cast<const uint4*>(my_epi + col * 32 + ((c4 ^ ((col >> 1) & 3)) << 3));
        __nv_bfloat16* dst = p.h_bf16 + static_cast<std::size_t>(off + col) * C::D + tile_id * 32 + c4 * 8;
        if (keep_h_l2) {
            asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
        } else {
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
        }
    }
}

template <class C>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w13_dyn128_kernel(
    const __grid_constant__ HighTFp8Params p) {
    constexpr int WGS = C::WGS, STAGES = C::STAGES;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int TILES = C::TILES, kWorkGroups = C::kWorkGroups;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W13Dyn128Smem<C>& sm = *reinterpret_cast<W13Dyn128Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);
    const int cluster_rank = (C::kClusterX == 2) ? dyn128_cluster_rank() : 0;
    const int peer_rank = (C::kClusterX == 2) ? (cluster_rank ^ 1) : 0;

    init_b2_lut_smem(sm.b2_lut, tid);
    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], (C::kClusterX == 2) ? 2 : 129);
            fp4_common::mbar_init(&sm.empty[s], (C::kClusterX == 2) ? (WGS * 128 + WGS) : (WGS * 128));
            if constexpr (C::kClusterX == 2) {
                fp4_common::mbar_init(&sm.x_loc[s], 128);
            }
        }
        if constexpr (C::kClusterX == 2) {
            fp4_common::mbar_init(&sm.amax_ready[0], 128);
            fp4_common::mbar_init(&sm.amax_ready[1], 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if constexpr (C::kClusterX == 2) {
        dyn128_cluster_sync();
    }
    fp4_common::pdl_wait();
    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix_lpt6<128>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * kWorkGroups;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int q = lane & 7;
        const int g_loc = q >> 1;
        const int half = q & 1;
        const int r_loc = warp * 4 + (lane >> 3);  // 0..15
        const int r8_loc = r_loc >> 3;
        const int r_in8 = r_loc & 7;
        const int x_sub_off = r8_loc * 256 + half * 128 + r_in8 * 16;
        const std::uint64_t evict = fp4_common::policy_evict_first();
        const std::uint8_t* x_u8 = p.x_fp8 + q * 16;
        const std::uint32_t peer_bcast_u32 =
            (C::kClusterX == 2) ? dyn128_mapa_peer_u32(smem_u32(sm.bcast), peer_rank) : 0u;

        int global_stage = 0;
        for (;;) {
            if (cluster_rank == 0 && tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if constexpr (C::kClusterX == 2) {
                    dyn128_st_cluster_s32(peer_bcast_u32 + 2u * sizeof(int), item);
                }
                if (item < total_items) {
                    const int v = item / kWorkGroups;
                    int e, off, n, nv;
                    vfind_chunk<128>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                    if constexpr (C::kClusterX == 2) {
                        dyn128_st_cluster_s32(peer_bcast_u32 + 3u * sizeof(int), e);
                        dyn128_st_cluster_s32(peer_bcast_u32 + 4u * sizeof(int), off);
                        dyn128_st_cluster_s32(peer_bcast_u32 + 5u * sizeof(int), n);
                        dyn128_st_cluster_s32(peer_bcast_u32 + 6u * sizeof(int), nv);
                    }
                }
            }
            if constexpr (C::kClusterX == 2) {
                dyn128_cluster_sync();
            } else {
                named_bar(15, C::kThreads);
            }
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int seg_id = item % kWorkGroups;
            const int tg = seg_id * C::kClusterX + cluster_rank;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const int bm_pad = (n <= 32) ? 32 : ((n <= 64) ? 64 : ((n <= 96) ? 96 : 128));
            const int row_groups16 = bm_pad >> 4;
            const int x_dst_lane_off = g_loc * (bm_pad * 32) + x_sub_off;
            const bool use_evict = (nv == 1);

            if (tid < bm_pad) {
                if (tid < n) {
                    const int slot = p.sorted_slot[off + tid];
                    const int tok = slot / p.top_k;
                    sm.toks[tid] = tok;
                    sm.colw[tid] = p.topk_weight[slot];
                    sm.xsc[tid] = p.x_scale[tok];
                } else {
                    sm.toks[tid] = 0;
                    sm.colw[tid] = 0.0f;
                    sm.xsc[tid] = 0.0f;
                }
            }
            named_bar(15, C::kThreads);

            const std::size_t exp_w13_base =
                static_cast<std::size_t>(e) * TILES * kWinCount * kB13BlockBytes;
            const int tile0 = tg * kTilesPerCta;
            const int active_tiles = min(kTilesPerCta, TILES - tile0);
            const int half_rg = row_groups16 >> 1;
            const int ri_start = cluster_rank * half_rg;
            const std::uint32_t half_bytes = static_cast<std::uint32_t>(bm_pad * 16);
            constexpr int kLag = 2;

            auto forward_dsmem_stage = [&](int gs_lag) __attribute__((always_inline)) {
                const int sl = gs_lag % STAGES;
                const std::uint32_t ph = static_cast<std::uint32_t>((gs_lag / STAGES) & 1);
                fp4_common::mbar_wait(&sm.x_loc[sl], ph);
                fp4_common::fence_proxy_async();
                const std::uint32_t loc_base = smem_u32(sm.x_ring[sl]);
                const std::uint32_t peer_base = dyn128_mapa_peer_u32(loc_base, peer_rank);
                const std::uint32_t peer_bar = dyn128_mapa_peer_u32(smem_u32(&sm.full[sl]), peer_rank);
                const std::uint32_t grp_stride = static_cast<std::uint32_t>(bm_pad * 32);
                const std::uint32_t rank_off = static_cast<std::uint32_t>(cluster_rank) * half_bytes;
#pragma unroll
                for (int gg = 0; gg < 4; ++gg) {
                    const std::uint32_t off_g = static_cast<std::uint32_t>(gg) * grp_stride + rank_off;
                    dyn128_bulk_s2cluster(peer_base + off_g, loc_base + off_g, half_bytes, peer_bar);
                }
                fp4_common::mbar_arrive(&sm.full[sl]);
            };

            for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                if (global_stage >= STAGES) {
                    if constexpr (C::kClusterX == 2) {
                        dyn128_mbar_wait_cluster(&sm.empty[s], static_cast<std::uint32_t>(phase ^ 1));
                    } else {
                        fp4_common::mbar_wait(&sm.empty[s], static_cast<std::uint32_t>(phase ^ 1));
                    }
                }

                const int win = st >> 2;
                const int sub = st & 3;
                const int k_byte_off = st * 128;

                if (tid == 0) {
                    const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWStageBytes);
                    const std::uint32_t m_tx = (sub == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaWinBytes) : 0u;
                    const std::uint32_t x_tx = (C::kClusterX == 2) ? (4u * half_bytes) : 0u;
                    fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx + x_tx);
                    const int m_slot = win & 1;
#pragma unroll
                    for (int ct = 0; ct < kTilesPerCta; ++ct) {
                        if (ct >= active_tiles) break;
                        const std::size_t blk_off =
                            exp_w13_base + (static_cast<std::size_t>(tile0 + ct) * kWinCount + win) * kB13BlockBytes;
                        const std::uint8_t* w_src = p.w13 + blk_off + sub * C::kWStageBytes;
                        if (use_evict) {
                            fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s], evict);
                        } else {
                            fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s]);
                        }
                        if (sub == 0) {
                            const std::uint8_t* m_src = p.w13 + blk_off + kW1Window * 1024;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s]);
                            }
                        }
                    }
                }

                std::uint8_t* x_dst_base = sm.x_ring[s] + x_dst_lane_off;
                const std::uint8_t* x_src_k = x_u8 + k_byte_off;
                if constexpr (C::kClusterX == 2) {
                    // Non-blocking cp.async gathers our half of x_fp8 into local x_ring[s],
                    // while tid==0 asynchronously bulk-copies stage (st - kLag) over DSMEM!
                    for (int k = 0; k < half_rg; ++k) {
                        const int ri = ri_start + k;
                        const int col = ri * 16 + r_loc;
                        const bool valid = (col < n);
                        const int tok = sm.toks[col];
                        const std::uint32_t dst = smem_u32(x_dst_base + ri * 512);
                        const std::uint8_t* src = x_src_k + static_cast<std::size_t>(tok) * kHidden;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                                 :: "r"(smem_u32(&sm.x_loc[s])) : "memory");
                    if (tid == 0 && st >= kLag) {
                        forward_dsmem_stage(global_stage - kLag);
                    }
                } else {
                    for (int ri = 0; ri < row_groups16; ++ri) {
                        const int col = ri * 16 + r_loc;
                        const bool valid = (col < n);
                        const int tok = sm.toks[col];
                        const std::uint32_t dst = smem_u32(x_dst_base + ri * 512);
                        const std::uint8_t* src = x_src_k + static_cast<std::size_t>(tok) * kHidden;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                     :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                                 :: "r"(smem_u32(&sm.full[s])) : "memory");
                }
            }
            if constexpr (C::kClusterX == 2) {
                if (tid == 0) {
                    forward_dsmem_stage(global_stage - 2);
                    forward_dsmem_stage(global_stage - 1);
                }
            }
        }
        if constexpr (C::kClusterX == 2) {
            dyn128_cluster_sync();
        } else {
            named_bar(15, C::kThreads);
        }
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        named_bar(15, C::kThreads);
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    const int bar = 1 + cw;
    int global_stage = 0;
    int amax_iter = 0;

    for (;;) {
        if constexpr (C::kClusterX == 2) {
            dyn128_cluster_sync();
        } else {
            named_bar(15, C::kThreads);
        }
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int seg_id = item % kWorkGroups;
        const int tg = seg_id * C::kClusterX + cluster_rank;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];
        const int tile_id = tg * kTilesPerCta + cw;
        named_bar(15, C::kThreads);

        if (n <= 32) {
            run_w13_dyn128_bm<C, 32>(p, sm, cluster_rank, peer_rank, cw, t, warp, lane, quad, bar, off, n, seg_id, tile_id, global_stage, amax_iter);
        } else if (n <= 64) {
            run_w13_dyn128_bm<C, 64>(p, sm, cluster_rank, peer_rank, cw, t, warp, lane, quad, bar, off, n, seg_id, tile_id, global_stage, amax_iter);
        } else if (n <= 96) {
            run_w13_dyn128_bm<C, 96>(p, sm, cluster_rank, peer_rank, cw, t, warp, lane, quad, bar, off, n, seg_id, tile_id, global_stage, amax_iter);
        } else {
            run_w13_dyn128_bm<C, 128>(p, sm, cluster_rank, peer_rank, cw, t, warp, lane, quad, bar, off, n, seg_id, tile_id, global_stage, amax_iter);
        }
    }

    if constexpr (C::kClusterX == 2) {
        dyn128_cluster_sync();
    } else {
        named_bar(15, C::kThreads);
    }
    named_bar(15, C::kThreads);
    fp4_common::pdl_trigger();
}

template <int D_, int WGS_ = 3, int CHUNK_TILES_ = 40, int STAGES_ = (D_ == 576 ? 6 : 3), int MIN_CTAS_ = 1, bool OVERLAP_EPI_ = true>
struct W2Dyn128Cfg {
    static constexpr int D = D_;
    static constexpr int BM_MAX = 128;
    static constexpr int WGS = WGS_;
    static constexpr int kMinCtas = MIN_CTAS_;
    static constexpr int TPW = 1;
    static constexpr int kTilesPerCta = WGS * TPW;
    static constexpr int G2 = D / 32;  // 18 (TP4) or 9 (TP8)
    static constexpr int B2 = w2_block_bytes(G2);
    static constexpr int kChunkTiles = CHUNK_TILES_;
    static constexpr int kChunksPerV = (kRowTiles + kChunkTiles - 1) / kChunkTiles;
    // B1 packs pairs of k32 groups into 2048B chunks, so kSubG must be even (6 for G2=18)
    // or full G2 (9 for TP8 -> kSubStages=1).
    static constexpr int kSubG = (G2 == 18) ? 6 : 9;
    static constexpr int kSubStages = G2 / kSubG;  // 3 (TP4) or 1 (TP8)
    static constexpr int kMetaSlots = (kSubStages == 1) ? STAGES_ : ((OVERLAP_EPI_ || STAGES_ >= 6) ? 3 : 2);
    static constexpr int kWSubBytes = kSubG * 1024;
    static constexpr int kMetaBytes = ((G2 + 3) / 4) * 256;
    static constexpr int STAGES = STAGES_;
    static constexpr bool kOverlapEpi = OVERLAP_EPI_;
    static constexpr int kHBytes = BM_MAX * D;
    static constexpr int kThreads = 128 * (WGS + 1);
    static constexpr int kProdRegs = 56;
    static constexpr int kConsRegs = 152;
    static_assert(G2 == 18 || G2 == 9);
    static_assert(STAGES >= (kSubStages == 1 ? 2 : (kOverlapEpi ? 6 : 3)));
    static_assert(kProdRegs + WGS * kConsRegs <= 512);
};

template <class C>
struct W2Dyn128Smem {
    alignas(16) uint2 b2_lut[16];
    alignas(1024) std::uint8_t h_smem[C::kHBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWSubBytes];
    alignas(256) std::uint8_t m_ring[C::kMetaSlots][C::kTilesPerCta][C::kMetaBytes];
    alignas(128) float hs_r01[128];
    alignas(128) float hs_r12[128];
    alignas(128) float hs_final[128];
    alignas(16) std::uint8_t hs_keep[128];
    alignas(128) std::uint8_t epi[C::WGS][32 * 64 * 4];  // 8KB/WG (64-col BF16 / 32-col FP32)
    int slots_idx[128];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
};

template <class C, int OutMode>
__device__ __forceinline__ void load_h_dyn128_coop(
    const HighTFp8Params& p,
    W2Dyn128Smem<C>& sm,
    int tid,
    int off,
    int n) {
    constexpr int D = C::D;
    constexpr int kChunks8 = D / 8;
    constexpr int kPasses = (kChunks8 + 31) / 32;
    constexpr int kNumWarps = C::kThreads >> 5;
    const int bm_pad = (n <= 32) ? 32 : ((n <= 64) ? 64 : ((n <= 96) ? 96 : 128));
    const int xg_bytes = bm_pad * 32;

    if (tid < bm_pad) {
        const int slot = (tid < n) ? p.sorted_slot[off + tid] : 0;
        sm.slots_idx[tid] = (OutMode >= 2) ? (slot / p.top_k) : slot;
    }

    if (p.h_fp8 != nullptr) {
        if (tid < bm_pad) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            if (tid < n) {
                const std::size_t sb = static_cast<std::size_t>(off + tid) * 3;
                s0 = p.h_scale[sb + 0];
                s1 = p.h_scale[sb + 1];
                s2 = p.h_scale[sb + 2];
            }
            const bool keep0 = (s0 > 0.0f);
            const float e0 = keep0 ? s0 : 0.0f;
            const bool keep1 = (s1 > 0.0f) && (s1 > e0 * 1e-12f);
            const float e1 = keep1 ? s1 : e0;
            const bool keep2 = (s2 > 0.0f) && (s2 > e1 * 1e-12f);
            const float e2 = keep2 ? s2 : e1;
            sm.hs_r01[tid] = (e1 > 0.0f) ? (e0 / e1) : 1.0f;
            sm.hs_r12[tid] = (e2 > 0.0f) ? (e1 / e2) : 1.0f;
            sm.hs_final[tid] = e2;
            sm.hs_keep[tid] = static_cast<std::uint8_t>((keep0 ? 1u : 0u) | (keep1 ? 2u : 0u) | (keep2 ? 4u : 0u));
        }
        named_bar(15, C::kThreads);

        // Renorm-free 3-segment hardware DMA load directly into WGMMA h_smem layout.
        constexpr int kChunks16 = D / 16;          // 36 (TP4) or 18 (TP8)
        constexpr int kSegChunks16 = kChunks16 / 3; // 12 (TP4) or 6 (TP8)
        const int total_c16 = bm_pad * kChunks16;
        for (int idx = tid; idx < total_c16; idx += C::kThreads) {
            const int col = idx / kChunks16;
            const int c16 = idx - col * kChunks16;
            const int seg = c16 / kSegChunks16;
            const bool valid = (col < n) && ((sm.hs_keep[col] & (1u << seg)) != 0u);
            const int g = c16 >> 1;
            const int half = c16 & 1;
            const int dst_off = g * xg_bytes + (col >> 3) * 256 + half * 128 + (col & 7) * 16;
            const std::uint32_t dst = smem_u32(sm.h_smem + dst_off);
            const std::uint8_t* src = p.h_fp8 + static_cast<std::size_t>(off + (valid ? col : 0)) * D + c16 * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_all;" ::: "memory");
        named_bar(15, C::kThreads);
        fp4_common::fence_proxy_async();
        return;
    }

    const int g_warp = tid >> 5;
    const int lane = tid & 31;
    for (int col = g_warp; col < bm_pad; col += kNumWarps) {
        const bool valid = (col < n);
        uint4 raw_v[kPasses];
        float amax = 0.0f;
        bool has_nonfinite = false;

        if (valid) {
            const __nv_bfloat16* row_ptr = p.h_bf16 + static_cast<std::size_t>(off + col) * D;
#pragma unroll
            for (int ps = 0; ps < kPasses; ++ps) {
                const int c8 = ps * 32 + lane;
                if (c8 < kChunks8) {
                    uint4 raw;
                    if constexpr (C::kChunksPerV == 1) {
                        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    } else {
                        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    }
                    raw_v[ps] = raw;
                    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float v0 = __uint_as_float(words[i] << 16);
                        const float v1 = __uint_as_float(words[i] & 0xffff0000u);
                        has_nonfinite = has_nonfinite || !isfinite(v0) || !isfinite(v1);
                        amax = fmaxf(amax, fabsf(v0));
                        amax = fmaxf(amax, fabsf(v1));
                    }
                } else {
                    raw_v[ps] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        const bool any_nonfinite = (__any_sync(0xffffffffu, has_nonfinite) != 0);

        const bool finite_pos = valid && !any_nonfinite && isfinite(amax) && (amax > 0.0f);
        const float scale = finite_pos ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv = (finite_pos && amax >= 1.0e-30f) ? (448.0f / amax) : 0.0f;
        if (lane == 0) {
            sm.hs_r01[col] = 1.0f;
            sm.hs_r12[col] = 1.0f;
            sm.hs_final[col] = scale;
        }

#pragma unroll
        for (int ps = 0; ps < kPasses; ++ps) {
            const int c8 = ps * 32 + lane;
            if (c8 < kChunks8) {
                std::uint32_t out_w[2];
                if (finite_pos) {
                    const std::uint32_t words[4] = {raw_v[ps].x, raw_v[ps].y, raw_v[ps].z, raw_v[ps].w};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        std::uint32_t w = 0u;
#pragma unroll
                        for (int pr = 0; pr < 2; ++pr) {
                            const std::uint32_t wd = words[2 * h + pr];
                            const float2 pair = make_float2(
                                scale_to_fp8_range(__uint_as_float(wd << 16), amax, inv),
                                scale_to_fp8_range(__uint_as_float(wd & 0xffff0000u), amax, inv));
                            const __nv_fp8x2_storage_t codes =
                                __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
                            w |= static_cast<std::uint32_t>(codes) << (16 * pr);
                        }
                        out_w[h] = w;
                    }
                } else {
                    out_w[0] = 0u;
                    out_w[1] = 0u;
                }
                const int kb = c8 * 8;
                const int g = kb >> 5;
                const int half = (kb >> 4) & 1;
                const int rem = kb & 15;
                const int dst_off = g * xg_bytes + (col >> 3) * 256 + half * 128 + (col & 7) * 16 + rem;
                *reinterpret_cast<uint2*>(sm.h_smem + dst_off) = make_uint2(out_w[0], out_w[1]);
            }
        }
    }
    named_bar(15, C::kThreads);
    fp4_common::fence_proxy_async();
}

// Store a single 32-col slice (jj_base..jj_base+3) of a BM_H accumulator (32 or 64 cols)
// to global slots/output via the per-WG 8KB XOR-swizzled SMEM epilogue buffer.
template <class C, int OutMode, int BM_H>
__device__ __forceinline__ void store_w2_dyn128_epi_blk32(
    const HighTFp8Params& p,
    W2Dyn128Smem<C>& sm,
    const float (&acc_t)[BM_H / 2],
    float ws_lo,
    float ws_hi,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int rt_id,
    int col_base,
    int blk32) {
    const int col0 = col_base + blk32 * 32;
    if (col0 >= n) return;
    const int bar = 1 + cw;
    const int r0_loc = 16 * warp + (lane >> 2);
    const int r0_c8 = r0_loc >> 3;
    const int r0_in8 = r0_loc & 7;
    if constexpr (OutMode == 1 || OutMode == 2) {
        auto* dst_base = static_cast<__nv_bfloat16*>(p.slots);
        auto* my_epi = reinterpret_cast<__nv_bfloat16*>(sm.epi[cw]);
        const int st_col0 = t >> 3;  // 0..15
        const int st_c8 = t & 7;
        const bool keep_slots_l2 = (p.rows <= 1024);
#pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            const int jj = blk32 * 4 + j2;
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int lcol = j2 * 8 + 2 * quad + qq;
                const float hs = sm.hs_final[col0 + lcol];
                const int sw0 = ((r0_c8 ^ (lcol & 7)) << 3) + r0_in8;
                const int sw1 = (((r0_c8 + 1) ^ (lcol & 7)) << 3) + r0_in8;
                my_epi[lcol * 64 + sw0] = __float2bfloat16_rn(acc_t[4 * jj + qq] * (ws_lo * hs));
                my_epi[lcol * 64 + sw1] = __float2bfloat16_rn(acc_t[4 * jj + 2 + qq] * (ws_hi * hs));
            }
        }
        named_bar(bar, 128);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int sc = half * 16 + st_col0;
            if (col0 + sc < n) {
                const int dst_row = sm.slots_idx[col0 + sc];
                const uint4 val = *reinterpret_cast<const uint4*>(my_epi + sc * 64 + ((st_c8 ^ (sc & 7)) << 3));
                __nv_bfloat16* out = dst_base + static_cast<std::size_t>(dst_row) * kHidden + rt_id * 64 + st_c8 * 8;
                if constexpr (OutMode == 2) {
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 0), "r"(val.x) : "memory");
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 2), "r"(val.y) : "memory");
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 4), "r"(val.z) : "memory");
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 6), "r"(val.w) : "memory");
                } else if (keep_slots_l2) {
                    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                } else {
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                }
            }
        }
        named_bar(bar, 128);
    } else {
        auto* dst_base = static_cast<float*>(p.slots);
        auto* my_epi = reinterpret_cast<float*>(sm.epi[cw]);
        const bool keep_slots_l2 = (p.rows <= 320);
#pragma unroll
        for (int sub16 = 0; sub16 < 2; ++sub16) {
            const int c16 = col0 + sub16 * 16;
            if (c16 >= n) break;
#pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                const int jj = blk32 * 4 + sub16 * 2 + j2;
#pragma unroll
                for (int qq = 0; qq < 2; ++qq) {
                    const int lcol = j2 * 8 + 2 * quad + qq;
                    const float hs = sm.hs_final[c16 + lcol];
                    my_epi[lcol * 64 + r0_loc] = acc_t[4 * jj + qq] * (ws_lo * hs);
                    my_epi[lcol * 64 + r0_loc + 8] = acc_t[4 * jj + 2 + qq] * (ws_hi * hs);
                }
            }
            named_bar(bar, 128);
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = pass * 128 + t;
                const int st_col = idx >> 4;
                const int st_c4 = idx & 15;
                if (c16 + st_col < n) {
                    const int dst_row = sm.slots_idx[c16 + st_col];
                    const float4 val = *reinterpret_cast<const float4*>(my_epi + st_col * 64 + st_c4 * 4);
                    float* out = dst_base + static_cast<std::size_t>(dst_row) * kHidden + rt_id * 64 + st_c4 * 4;
                    if (keep_slots_l2) {
                        asm volatile("st.global.wb.v4.f32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                    } else {
                        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                    }
                }
            }
            named_bar(bar, 128);
        }
    }
}

// Store a 64-col slice (or BM=32 full slice) using 8KB XOR-swizzled SMEM staging to halve named_bar count
// and eliminate SMEM bank conflicts on both BF16 stores and uint4 loads.
template <class C, int OutMode, int BM>
__device__ __forceinline__ void store_w2_dyn128_epi_blk64(
    const HighTFp8Params& p,
    W2Dyn128Smem<C>& sm,
    const float (&acc_t)[BM / 2],
    float ws_lo,
    float ws_hi,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int rt_id,
    int blk64) {
    if constexpr (OutMode == 1 || OutMode == 2) {
        const int col0 = blk64 * 64;
        if (col0 >= n) return;
        const int bar = 1 + cw;
        const int r0_loc = 16 * warp + (lane >> 2);
        const int r0_c8 = r0_loc >> 3;
        const int r0_in8 = r0_loc & 7;
        auto* dst_base = static_cast<__nv_bfloat16*>(p.slots);
        auto* my_epi = reinterpret_cast<__nv_bfloat16*>(sm.epi[cw]);
        const int st_col0 = t >> 3;  // 0..15
        const int st_c8 = t & 7;
        const bool keep_slots_l2 = (p.rows <= 1024);
        constexpr int kColsHere = (BM == 32) ? 32 : 64;
        constexpr int kJCount = kColsHere / 8;
        constexpr int kHalves = kColsHere / 16;
#pragma unroll
        for (int j2 = 0; j2 < kJCount; ++j2) {
            const int jj = blk64 * 8 + j2;
            if (jj < BM / 8) {
#pragma unroll
                for (int qq = 0; qq < 2; ++qq) {
                    const int lcol = j2 * 8 + 2 * quad + qq;
                    if (col0 + lcol < BM) {
                        const float hs = sm.hs_final[col0 + lcol];
                        const int sw0 = ((r0_c8 ^ (lcol & 7)) << 3) + r0_in8;
                        const int sw1 = (((r0_c8 + 1) ^ (lcol & 7)) << 3) + r0_in8;
                        my_epi[lcol * 64 + sw0] = __float2bfloat16_rn(acc_t[4 * jj + qq] * (ws_lo * hs));
                        my_epi[lcol * 64 + sw1] = __float2bfloat16_rn(acc_t[4 * jj + 2 + qq] * (ws_hi * hs));
                    }
                }
            }
        }
        named_bar(bar, 128);
#pragma unroll
        for (int half = 0; half < kHalves; ++half) {
            const int sc = half * 16 + st_col0;
            if (col0 + sc < n && col0 + sc < BM) {
                const int dst_row = sm.slots_idx[col0 + sc];
                const uint4 val = *reinterpret_cast<const uint4*>(my_epi + sc * 64 + ((st_c8 ^ (sc & 7)) << 3));
                __nv_bfloat16* out = dst_base + static_cast<std::size_t>(dst_row) * kHidden + rt_id * 64 + st_c8 * 8;
                if constexpr (OutMode == 2) {
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 0), "r"(val.x) : "memory");
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 2), "r"(val.y) : "memory");
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 4), "r"(val.z) : "memory");
                    asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 6), "r"(val.w) : "memory");
                } else if (keep_slots_l2) {
                    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                } else {
                    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                 :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                }
            }
        }
        named_bar(bar, 128);
    } else {
        store_w2_dyn128_epi_blk32<C, OutMode, BM>(
            p, sm, acc_t, ws_lo, ws_hi, cw, t, warp, lane, quad, n, rt_id, 0, blk64 * 2);
        if constexpr (BM > 32) {
            if (blk64 * 2 + 1 < BM / 32) {
                store_w2_dyn128_epi_blk32<C, OutMode, BM>(
                    p, sm, acc_t, ws_lo, ws_hi, cw, t, warp, lane, quad, n, rt_id, 0, blk64 * 2 + 1);
            }
        }
    }
}

// Helper: scan max_l / max_h directly from SMEM m_ring (0 persistent mv_all regs!).
template <int G2>
__device__ __forceinline__ void w2_dyn128_scan_meta_max(
    const std::uint8_t* __restrict__ m_tile,
    int t,
    std::uint32_t& max_l,
    std::uint32_t& max_h) {
    constexpr int kMetaChunks = (G2 + 3) / 4;
    std::uint32_t ml = 0u, mh = 0u;
#pragma unroll
    for (int mc = 0; mc < kMetaChunks; ++mc) {
        const uint2 mv = *reinterpret_cast<const uint2*>(m_tile + w4::meta_index(0, 4 * mc, G2, t, 0));
        std::uint32_t kl, kh;
        meta4_max(mv, kl, kh);
        ml = max(ml, kl);
        mh = max(mh, kh);
    }
    max_l = ml;
    max_h = mh;
}

template <int G2>
__device__ __forceinline__ void w2_dyn128_read_meta_e(
    const std::uint8_t* __restrict__ m_tile,
    int g_global,
    int t,
    std::uint32_t& el,
    std::uint32_t& eh) {
    const std::uint32_t pair16 = *reinterpret_cast<const std::uint16_t*>(
        m_tile + w4::meta_index(0, g_global, G2, t, 0));
    el = pair16 & 0xffu;
    eh = (pair16 >> 8) & 0xffu;
}

template <int BM_H>
__device__ __forceinline__ void w2_dyn128_seg_rescale(
    float (&acc_cur)[BM_H / 2],
    std::uint32_t (&a0)[4],
    std::uint32_t (&a1)[4],
    const float* __restrict__ r_ptr,
    int col_base,
    int quad,
    int rows) {
    fp4_common::wgmma_wait<0>();
    post_wait_cfg_split(rows);
    fp4_common::fence_regs(acc_cur);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        fp4_common::fence_reg(a0[r]);
        fp4_common::fence_reg(a1[r]);
    }
#pragma unroll
    for (int jj = 0; jj < BM_H / 8; ++jj) {
        const float r0 = r_ptr[col_base + 8 * jj + 2 * quad + 0];
        const float r1 = r_ptr[col_base + 8 * jj + 2 * quad + 1];
        acc_cur[4 * jj + 0] *= r0;
        acc_cur[4 * jj + 1] *= r1;
        acc_cur[4 * jj + 2] *= r0;
        acc_cur[4 * jj + 3] *= r1;
    }
}

// Dual BM=64 half-tile epilogue/WGMMA overlap for BM=128 (0 extra acc regs, 0 mv_all regs -> STACK:0!).
// Supports both TP4 (G2=18, kSubStages=3, kSubG=6) and TP8 (G2=9, kSubStages=1, kSubG=9).
template <class C, int OutMode, int HalfPar, bool WaitRest, bool ReleaseEmpty>
__device__ __forceinline__ void w2_dyn128_bm128_run_half(
    const HighTFp8Params& p,
    W2Dyn128Smem<C>& sm,
    float (&acc_cur)[32],
    float (&acc_prev)[32],
    std::uint32_t (&a0)[4],
    std::uint32_t (&a1)[4],
    const std::uint8_t* __restrict__ m_tile,
    std::uint32_t max_l,
    std::uint32_t max_h,
    int s0,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int col_base,
    int h_byte_off,
    bool do_overlap_prev,
    float prev_wl,
    float prev_wh,
    int prev_rt,
    int prev_col_base,
    int& global_stage) {
    constexpr int G2 = C::G2, STAGES = C::STAGES, kSubStages = C::kSubStages;
    constexpr int kXG = 128 * 32;
    const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);
    const bool use_seg_rescale = (p.h_fp8 != nullptr);

#pragma unroll
    for (int i = 0; i < 32; ++i) acc_cur[i] = 0.0f;

    if constexpr (kSubStages == 3) {
        // TP4: G2=18, 3 substages x 6 groups (even kSubG, HalfPar=0 always)
        auto run_ss = [&](int ss, int s) __attribute__((always_inline)) {
            const int g_base = ss * 6;
#pragma unroll
            for (int pi = 0; pi < 3; ++pi) {
                const uint4 wvp = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16);
                if constexpr (ReleaseEmpty) {
                    if (pi == 2) {
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[s]);
                    }
                }
                const int g0 = g_base + 2 * pi;
                const int g1 = g0 + 1;
                std::uint32_t e0l, e0h, e1l, e1h;
                w2_dyn128_read_meta_e<G2>(m_tile, g0, t, e0l, e0h);
                decode_b1_lut(wvp.x, max_l - e0l, lut_bytes, a0[0], a0[2]);
                decode_b1_lut(wvp.y, max_h - e0h, lut_bytes, a0[1], a0[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<64>::template e4m3<1>(a0, bdesc_fp8(sm.h_smem + g0 * kXG + h_byte_off), acc_cur);
                fp4_common::wgmma_commit();

                if (ss == 0 && pi == 0) {
                    if (do_overlap_prev) {
                        fp4_common::wgmma_wait<1>();
                        post_wait_cfg_split(p.rows);
                        fp4_common::fence_regs(acc_prev);
#pragma unroll
                        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                    }
                } else if (pi > 0 || !use_seg_rescale) {
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                }

                w2_dyn128_read_meta_e<G2>(m_tile, g1, t, e1l, e1h);
                decode_b1_lut(wvp.z, max_l - e1l, lut_bytes, a1[0], a1[2]);
                decode_b1_lut(wvp.w, max_h - e1h, lut_bytes, a1[1], a1[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<64>::template e4m3<1>(a1, bdesc_fp8(sm.h_smem + g1 * kXG + h_byte_off), acc_cur);
                fp4_common::wgmma_commit();

                if (do_overlap_prev && pi == 0 && (ss == 0 || ss == 1)) {
                    post_wait_cfg_split(p.rows);
                    store_w2_dyn128_epi_blk32<C, OutMode, 64>(
                        p, sm, acc_prev, prev_wl, prev_wh, cw, t, warp, lane, quad, n, prev_rt, prev_col_base, ss);
                }

                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            }
            if (use_seg_rescale && ss < 2) {
                w2_dyn128_seg_rescale<64>(acc_cur, a0, a1, (ss == 0) ? sm.hs_r01 : sm.hs_r12, col_base, quad, p.rows);
            }
        };

        run_ss(0, s0);
        const int s1 = (s0 + 1) % STAGES;
        if constexpr (WaitRest) {
            fp4_common::mbar_wait(&sm.full[s1], static_cast<std::uint32_t>((global_stage / STAGES) & 1));
            ++global_stage;
        }
        run_ss(1, s1);
        const int s2 = (s0 + 2) % STAGES;
        if constexpr (WaitRest) {
            fp4_common::mbar_wait(&sm.full[s2], static_cast<std::uint32_t>((global_stage / STAGES) & 1));
            ++global_stage;
        }
        run_ss(2, s2);
    } else {
        // TP8: G2=9, kSubStages=1, kSubG=9 (4 uint4 pairs g0..g7 + 1 uint2 tail g8)
        auto& ac0 = (HalfPar == 0) ? a0 : a1;
        auto& ac1 = (HalfPar == 0) ? a1 : a0;
#pragma unroll
        for (int pi = 0; pi < 4; ++pi) {
            const uint4 wvp = *reinterpret_cast<const uint4*>(sm.w_ring[s0][cw] + pi * 2048 + t * 16);
            const int g0 = 2 * pi;
            const int g1 = g0 + 1;
            std::uint32_t e0l, e0h, e1l, e1h;

            w2_dyn128_read_meta_e<G2>(m_tile, g0, t, e0l, e0h);
            decode_b1_lut(wvp.x, max_l - e0l, lut_bytes, ac0[0], ac0[2]);
            decode_b1_lut(wvp.y, max_h - e0h, lut_bytes, ac0[1], ac0[3]);
            fp4_common::wgmma_fence();
            w4::MmaRs<64>::template e4m3<1>(ac0, bdesc_fp8(sm.h_smem + g0 * kXG + h_byte_off), acc_cur);
            fp4_common::wgmma_commit();

            if (pi == 0) {
                if (do_overlap_prev) {
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
                    fp4_common::fence_regs(acc_prev);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(ac1[r]);
                }
            } else if (!(use_seg_rescale && pi == 3)) {
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(ac1[r]);
            }

            if (use_seg_rescale && pi == 1) {
                // End of segment 0 (g0, g1, g2): g2 just issued above!
                w2_dyn128_seg_rescale<64>(acc_cur, a0, a1, sm.hs_r01, col_base, quad, p.rows);
            }

            w2_dyn128_read_meta_e<G2>(m_tile, g1, t, e1l, e1h);
            decode_b1_lut(wvp.z, max_l - e1l, lut_bytes, ac1[0], ac1[2]);
            decode_b1_lut(wvp.w, max_h - e1h, lut_bytes, ac1[1], ac1[3]);
            fp4_common::wgmma_fence();
            w4::MmaRs<64>::template e4m3<1>(ac1, bdesc_fp8(sm.h_smem + g1 * kXG + h_byte_off), acc_cur);
            fp4_common::wgmma_commit();

            if (do_overlap_prev && (pi == 0 || pi == 2)) {
                post_wait_cfg_split(p.rows);
                store_w2_dyn128_epi_blk32<C, OutMode, 64>(
                    p, sm, acc_prev, prev_wl, prev_wh, cw, t, warp, lane, quad, n, prev_rt, prev_col_base, pi >> 1);
            }

            if (use_seg_rescale && pi == 2) {
                // End of segment 1 (g3, g4, g5): g5 just issued above!
                w2_dyn128_seg_rescale<64>(acc_cur, a0, a1, sm.hs_r12, col_base, quad, p.rows);
            } else {
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(ac0[r]);
            }
        }
        // Tail g8 (uint2 at +8192): read g8 metadata before releasing empty[s0]
        // because TP8 kSubStages=1 aliases m_ring[s0] to stage s0.
        const uint2 wt = *reinterpret_cast<const uint2*>(sm.w_ring[s0][cw] + 8192 + t * 8);
        std::uint32_t e8l, e8h;
        w2_dyn128_read_meta_e<G2>(m_tile, 8, t, e8l, e8h);
        if constexpr (ReleaseEmpty) {
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[s0]);
        }
        decode_b1_lut(wt.x, max_l - e8l, lut_bytes, ac0[0], ac0[2]);
        decode_b1_lut(wt.y, max_h - e8h, lut_bytes, ac0[1], ac0[3]);
        fp4_common::wgmma_fence();
        w4::MmaRs<64>::template e4m3<1>(ac0, bdesc_fp8(sm.h_smem + 8 * kXG + h_byte_off), acc_cur);
        fp4_common::wgmma_commit();
        fp4_common::wgmma_wait<1>();
        post_wait_cfg_split(p.rows);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(ac1[r]);
    }
}

template <class C, int OutMode>
__device__ __forceinline__ void run_w2_dyn128_bm128_overlap(
    const HighTFp8Params& p,
    W2Dyn128Smem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int rt0,
    int rt_end,
    int steps_here,
    int& global_stage) {
    constexpr int G2 = C::G2, STAGES = C::STAGES, kSubStages = C::kSubStages;
    constexpr int kTilesPerCta = C::kTilesPerCta;

    float acc0[32], acc1[32];
    std::uint32_t a0[4], a1[4];

    bool has_prev = false;
    int prev_rt = 0;
    float prev_wl = 0.0f, prev_wh = 0.0f;

    auto drain_acc1 = [&]() __attribute__((always_inline)) {
        if (!has_prev) return;
        fp4_common::wgmma_wait<0>();
        post_wait_cfg_split(p.rows);
        fp4_common::fence_regs(acc1);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            fp4_common::fence_reg(a0[r]);
            fp4_common::fence_reg(a1[r]);
        }
        store_w2_dyn128_epi_blk32<C, OutMode, 64>(
            p, sm, acc1, prev_wl, prev_wh, cw, t, warp, lane, quad, n, prev_rt, 64, 0);
        store_w2_dyn128_epi_blk32<C, OutMode, 64>(
            p, sm, acc1, prev_wl, prev_wh, cw, t, warp, lane, quad, n, prev_rt, 64, 1);
        has_prev = false;
    };

    for (int step = 0; step < steps_here; ++step) {
        const int rt_id = rt0 + step * kTilesPerCta + cw;
        if (rt_id >= rt_end) {
            drain_acc1();
            for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
                fp4_common::mbar_arrive(&sm.empty[s]);
            }
            continue;
        }

        const int s0 = global_stage % STAGES;
        const int p0 = (global_stage / STAGES) & 1;
        fp4_common::mbar_wait(&sm.full[s0], static_cast<std::uint32_t>(p0));
        ++global_stage;

        const int m_slot = (kSubStages == 1) ? s0 : (step % 3);
        const std::uint8_t* m_tile = sm.m_ring[m_slot][cw];
        std::uint32_t max_l = 0u, max_h = 0u;
        w2_dyn128_scan_meta_max<G2>(m_tile, t, max_l, max_h);
        const float wl = folded_wscale(max_l);
        const float wh = folded_wscale(max_h);

        // Half-0 (cols 0..63 -> acc0), overlapping prev step's Half-1 (acc1, cols 64..127).
        w2_dyn128_bm128_run_half<C, OutMode, 0, true, false>(
            p, sm, acc0, acc1, a0, a1, m_tile, max_l, max_h, s0,
            cw, t, warp, lane, quad, n, 0, 0, has_prev, prev_wl, prev_wh, prev_rt, 64, global_stage);

        // Half-1 (cols 64..127 -> acc1), reusing w_ring[s0..s2] + releasing empty,
        // overlapping this step's Half-0 (acc0, cols 0..63).
        w2_dyn128_bm128_run_half<C, OutMode, (G2 & 1), false, true>(
            p, sm, acc1, acc0, a0, a1, m_tile, max_l, max_h, s0,
            cw, t, warp, lane, quad, n, 64, 2048, true, wl, wh, rt_id, 0, global_stage);

        has_prev = true;
        prev_rt = rt_id;
        prev_wl = wl;
        prev_wh = wh;
    }
    drain_acc1();
}

template <class C, int OutMode, int BM, bool UseSegH>
__device__ __forceinline__ void run_w2_dyn128_chunk_noovl(
    const HighTFp8Params& p,
    W2Dyn128Smem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int rt0,
    int rt_end,
    int steps_here,
    int& global_stage) {
    constexpr int G2 = C::G2, STAGES = C::STAGES, kSubStages = C::kSubStages;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int NA = BM / 2;
    constexpr int kXG = BM * 32;
    constexpr int kMetaChunks = (G2 + 3) / 4;
    const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);
    std::uint32_t a0[4], a1[4];

    for (int step = 0; step < steps_here; ++step) {
        const int rt_id = rt0 + step * kTilesPerCta + cw;
        if (rt_id >= rt_end) {
            for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
                fp4_common::mbar_arrive(&sm.empty[s]);
            }
            continue;
        }

        float acc[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

        uint2 mv_all[kMetaChunks] = {};
        std::uint32_t max_l = 0u, max_h = 0u;
        auto get_e = [&](int g_global, std::uint32_t& el, std::uint32_t& eh) __attribute__((always_inline)) {
            const uint2 m = mv_all[g_global >> 2];
            const std::uint32_t mw = ((g_global & 3) < 2) ? m.x : m.y;
            const int sh = 16 * (g_global & 1);
            el = (mw >> sh) & 0xffu;
            eh = (mw >> (sh + 8)) & 0xffu;
        };

        if constexpr (kSubStages == 3) {
#pragma unroll
            for (int ss = 0; ss < 3; ++ss, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
                if (ss == 0) {
                    const int m_slot = (C::kMetaSlots == 3) ? (step % 3) : (step & 1);
#pragma unroll
                    for (int mc = 0; mc < kMetaChunks; ++mc) {
                        mv_all[mc] = *reinterpret_cast<const uint2*>(
                            sm.m_ring[m_slot][cw] + w4::meta_index(0, 4 * mc, G2, t, 0));
                    }
#pragma unroll
                    for (int mc = 0; mc < kMetaChunks; ++mc) {
                        std::uint32_t kl, kh;
                        meta4_max(mv_all[mc], kl, kh);
                        max_l = max(max_l, kl);
                        max_h = max(max_h, kh);
                    }
                }
                const int g_base = ss * 6;
#pragma unroll
                for (int pi = 0; pi < 3; ++pi) {
                    const uint4 wvp = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16);
                    if (pi == 2) {
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[s]);
                    }
                    const int g0 = g_base + 2 * pi;
                    const int g1 = g0 + 1;
                    std::uint32_t e0l, e0h, e1l, e1h;
                    get_e(g0, e0l, e0h);
                    decode_b1_lut(wvp.x, max_l - e0l, lut_bytes, a0[0], a0[2]);
                    decode_b1_lut(wvp.y, max_h - e0h, lut_bytes, a0[1], a0[3]);
                    fp4_common::wgmma_fence();
                    w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(sm.h_smem + g0 * kXG), acc);
                    fp4_common::wgmma_commit();
                    if (pi > 0 || (ss > 0 && !UseSegH)) {
                        fp4_common::wgmma_wait<1>();
                        post_wait_cfg_split(p.rows);
#pragma unroll
                        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                    }
                    get_e(g1, e1l, e1h);
                    decode_b1_lut(wvp.z, max_l - e1l, lut_bytes, a1[0], a1[2]);
                    decode_b1_lut(wvp.w, max_h - e1h, lut_bytes, a1[1], a1[3]);
                    fp4_common::wgmma_fence();
                    w4::MmaRs<BM>::template e4m3<1>(a1, bdesc_fp8(sm.h_smem + g1 * kXG), acc);
                    fp4_common::wgmma_commit();
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                }
                if constexpr (UseSegH) {
                    if (ss < 2) {
                        w2_dyn128_seg_rescale<BM>(acc, a0, a1, (ss == 0) ? sm.hs_r01 : sm.hs_r12, 0, quad, p.rows);
                    }
                }
            }
        } else {
            // TP8: G2=9, kSubStages=1 (4 uint4 pairs g0..g7 + 1 uint2 tail g8)
            const int s = global_stage % STAGES;
            const int phase = (global_stage / STAGES) & 1;
            ++global_stage;
            fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
#pragma unroll
            for (int mc = 0; mc < kMetaChunks; ++mc) {
                mv_all[mc] = *reinterpret_cast<const uint2*>(
                    sm.m_ring[s][cw] + w4::meta_index(0, 4 * mc, G2, t, 0));
            }
#pragma unroll
            for (int mc = 0; mc < kMetaChunks; ++mc) {
                std::uint32_t kl, kh;
                meta4_max(mv_all[mc], kl, kh);
                max_l = max(max_l, kl);
                max_h = max(max_h, kh);
            }
#pragma unroll
            for (int pi = 0; pi < 4; ++pi) {
                const uint4 wvp = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16);
                const int g0 = 2 * pi;
                const int g1 = g0 + 1;
                std::uint32_t e0l, e0h, e1l, e1h;
                get_e(g0, e0l, e0h);
                decode_b1_lut(wvp.x, max_l - e0l, lut_bytes, a0[0], a0[2]);
                decode_b1_lut(wvp.y, max_h - e0h, lut_bytes, a0[1], a0[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(sm.h_smem + g0 * kXG), acc);
                fp4_common::wgmma_commit();
                if (pi > 0 && !(UseSegH && pi == 3)) {
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                }
                if constexpr (UseSegH) {
                    if (pi == 1) {
                        w2_dyn128_seg_rescale<BM>(acc, a0, a1, sm.hs_r01, 0, quad, p.rows);
                    }
                }
                get_e(g1, e1l, e1h);
                decode_b1_lut(wvp.z, max_l - e1l, lut_bytes, a1[0], a1[2]);
                decode_b1_lut(wvp.w, max_h - e1h, lut_bytes, a1[1], a1[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a1, bdesc_fp8(sm.h_smem + g1 * kXG), acc);
                fp4_common::wgmma_commit();
                if constexpr (UseSegH) {
                    if (pi == 2) {
                        w2_dyn128_seg_rescale<BM>(acc, a0, a1, sm.hs_r12, 0, quad, p.rows);
                    } else {
                        fp4_common::wgmma_wait<1>();
                        post_wait_cfg_split(p.rows);
#pragma unroll
                        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                    }
                } else {
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                }
            }
            const uint2 wt = *reinterpret_cast<const uint2*>(sm.w_ring[s][cw] + 8192 + t * 8);
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[s]);
            std::uint32_t e8l, e8h;
            get_e(8, e8l, e8h);
            decode_b1_lut(wt.x, max_l - e8l, lut_bytes, a0[0], a0[2]);
            decode_b1_lut(wt.y, max_h - e8h, lut_bytes, a0[1], a0[3]);
            fp4_common::wgmma_fence();
            w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(sm.h_smem + 8 * kXG), acc);
            fp4_common::wgmma_commit();
        }
        fp4_common::wgmma_wait<0>();
        post_wait_cfg_split(p.rows);
        fp4_common::fence_regs(acc);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            fp4_common::fence_reg(a0[r]);
            fp4_common::fence_reg(a1[r]);
        }
        const float wl = folded_wscale(max_l);
        const float wh = folded_wscale(max_h);
        constexpr int kBlks64 = (BM + 63) / 64;
#pragma unroll
        for (int b = 0; b < kBlks64; ++b) {
            store_w2_dyn128_epi_blk64<C, OutMode, BM>(
                p, sm, acc, wl, wh, cw, t, warp, lane, quad, n, rt_id, b);
        }
    }
}

template <class C, int OutMode>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w2_dyn128_kernel(
    const __grid_constant__ HighTFp8Params p) {
    constexpr int WGS = C::WGS, G2 = C::G2, STAGES = C::STAGES;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int kSubStages = C::kSubStages;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W2Dyn128Smem<C>& sm = *reinterpret_cast<W2Dyn128Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    init_b2_lut_smem(sm.b2_lut, tid);
    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 1);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    fp4_common::pdl_wait();
    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix_lpt6<128>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * C::kChunksPerV;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const std::uint64_t evict = fp4_common::policy_evict_first();
        int global_stage = 0;
        for (;;) {
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / C::kChunksPerV;
                    int e, off, n, nv;
                    vfind_chunk<128>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            named_bar(15, C::kThreads);
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int ck = item % C::kChunksPerV;
            const int rt0 = ck * C::kChunkTiles;
            const int rt_end = min(rt0 + C::kChunkTiles, kRowTiles);
            const int steps_here = (rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const bool use_evict = (nv == 1);

            load_h_dyn128_coop<C, OutMode>(p, sm, tid, off, n);

            const std::size_t exp_w2_base = static_cast<std::size_t>(e) * kRowTiles * C::B2;
            if (tid == 0) {
                for (int step = 0; step < steps_here; ++step) {
                    const int step_rt0 = rt0 + step * kTilesPerCta;
                    const int active_tiles = min(kTilesPerCta, rt_end - step_rt0);
#pragma unroll
                    for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                        const int s = global_stage % STAGES;
                        const int phase = (global_stage / STAGES) & 1;
                        if (global_stage >= STAGES) {
                            fp4_common::mbar_wait(&sm.empty[s], static_cast<std::uint32_t>(phase ^ 1));
                        }
                        const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWSubBytes);
                        const std::uint32_t m_tx = (ss == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaBytes) : 0u;
                        fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                        const int m_slot = (kSubStages == 1) ? s : ((C::kMetaSlots == 3) ? (step % 3) : (step & 1));
#pragma unroll
                        for (int ct = 0; ct < kTilesPerCta; ++ct) {
                            if (ct >= active_tiles) break;
                            const int rt = step_rt0 + ct;
                            const std::size_t blk_off = exp_w2_base + static_cast<std::size_t>(rt) * C::B2;
                            const std::uint8_t* w_src = p.w2 + blk_off + ss * C::kWSubBytes;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s]);
                            }
                            if (ss == 0) {
                                const std::uint8_t* m_src = p.w2 + blk_off + G2 * 1024;
                                if (use_evict) {
                                    fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s], evict);
                                } else {
                                    fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s]);
                                }
                            }
                        }
                    }
                }
            }
            named_bar(15, C::kThreads);
        }
        named_bar(15, C::kThreads);
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        named_bar(15, C::kThreads);
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    int global_stage = 0;

    for (;;) {
        named_bar(15, C::kThreads);
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int ck = item % C::kChunksPerV;
        const int rt0 = ck * C::kChunkTiles;
        const int rt_end = min(rt0 + C::kChunkTiles, kRowTiles);
        const int steps_here = (rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];

        load_h_dyn128_coop<C, OutMode>(p, sm, tid, off, n);

        if constexpr (C::kOverlapEpi) {
            if (n > 96) {
                run_w2_dyn128_bm128_overlap<C, OutMode>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
            } else if (p.h_fp8 != nullptr) {
                if (n <= 32) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 32, true>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else if (n <= 64) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 64, true>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 96, true>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                }
            } else {
                if (n <= 32) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 32, false>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else if (n <= 64) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 64, false>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 96, false>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                }
            }
        } else {
            if (p.h_fp8 != nullptr) {
                if (n <= 32) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 32, true>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else if (n <= 64) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 64, true>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else if (n <= 96) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 96, true>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 128, true>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                }
            } else {
                if (n <= 32) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 32, false>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else if (n <= 64) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 64, false>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else if (n <= 96) {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 96, false>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                } else {
                    run_w2_dyn128_chunk_noovl<C, OutMode, 128, false>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
                }
            }
        }
        named_bar(15, C::kThreads);
    }

    named_bar(15, C::kThreads);
    named_bar(15, C::kThreads);
    fp4_common::pdl_trigger();
}

// ============================================================================
// High-Reuse Dual-Half W13 Dyn256 / Dyn192 (WGS=3, TPW=1, BM_MAX in {192, 256})
// ============================================================================
// Reuses each decoded B1 weight tile across two half-tiles (acc0, acc1) of
// BM_HALF in {96, 128} tokens, cutting W13 B1 LUT decodes and weight TMA up to
// 2x at T=16384 while keeping all 3 consumer warpgroups active and pipelining
// one WGMMA in flight during every next-group LUT decode with zero RAW stalls.

template <int D_ = 576, int BM_MAX_ = 256, int STAGES_ = 4, int PROD_REGS_ = 32, int CONS_REGS_ = 160>
struct W13Dyn256Cfg {
    static constexpr int D = D_;
    static constexpr int BM_MAX = BM_MAX_;
    static constexpr int WGS = 3;
    static constexpr int TPW = 1;
    static constexpr int STAGES = STAGES_;
    static constexpr int kMinCtas = 1;
    static constexpr int kTilesPerCta = WGS * TPW;                            // 3
    static constexpr int TILES = 2 * D / 64;                                  // 18 (TP4)
    static constexpr int kWorkGroups = TILES / kTilesPerCta;                  // 6
    static constexpr int kThreads = 128 * (WGS + 1);                          // 512
    static constexpr int kKStep = 128;
    static constexpr int kTotalStages = kHidden / kKStep;                     // 40
    static constexpr int kXStageBytes = BM_MAX * kKStep;                      // 32768 B (256) or 24576 B (192)
    static constexpr int kWStageBytes = 4096;
    static constexpr int kMetaWinBytes = 1024;
    static constexpr int kEpiRows = (BM_MAX == 256) ? 128 : 96;
    static constexpr int kProdRegs = PROD_REGS_;
    static constexpr int kConsRegs = CONS_REGS_;
    static_assert(BM_MAX == 192 || BM_MAX == 256);
    static_assert(TILES == 18 && kWorkGroups == 6);
    static_assert(STAGES <= 5);
    static_assert(kProdRegs + WGS * kConsRegs <= 512);
};

template <class C>
struct W13Dyn256Smem {
    alignas(16) uint2 b2_lut[16];
    alignas(1024) std::uint8_t x_ring[C::STAGES][C::kXStageBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWStageBytes];
    alignas(256) std::uint8_t m_ring[2][C::kTilesPerCta][C::kMetaWinBytes];
    alignas(128) __nv_bfloat16 epi[C::WGS][C::kEpiRows * 32];
    int toks[C::BM_MAX];
    float colw[C::BM_MAX];
    float xsc[C::BM_MAX];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
};

template <class C, int BM, bool SyncAfter = true>
__device__ __forceinline__ void emit_w13_dyn256_half(
    const HighTFp8Params& p,
    W13Dyn256Smem<C>& sm,
    const float (&acc)[BM / 2],
    float ws_lo,
    float ws_hi,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int bar,
    int off,
    int col_base,
    int n,
    int tile_id) {
    const int n_here = min(BM, n - col_base);
    if (n_here <= 0) return;
    const int ch = 8 * warp + (lane >> 2);
    __nv_bfloat16* my_epi = sm.epi[cw];
#pragma unroll
    for (int jj = 0; jj < BM / 8; ++jj) {
#pragma unroll
        for (int qq = 0; qq < 2; ++qq) {
            const int lcol = 8 * jj + 2 * quad + qq;
            if (lcol >= n_here) continue;
            const int col = col_base + lcol;
            const float xs = sm.xsc[col];
            float gv = fp4_common::bf16_round(acc[4 * jj + qq] * (ws_lo * xs));
            float uv = fp4_common::bf16_round(acc[4 * jj + 2 + qq] * (ws_hi * xs));
            uv = fminf(fmaxf(uv, -kSwigluLimit), kSwigluLimit);
            gv = fminf(gv, kSwigluLimit);
            const float sl = __fdividef(gv, __fadd_rn(1.0f, __expf(-gv)));
            const float v = __fmul_rn(sm.colw[col], __fmul_rn(sl, uv));
            const int swiz_ch = ((ch >> 3) ^ ((lcol >> 1) & 3)) * 8 + (ch & 7);
            my_epi[lcol * 32 + swiz_ch] = __float2bfloat16_rn(v);
        }
    }
    named_bar(bar, 128);
    const int total_v4 = n_here * 4;
    const bool keep_h_l2 = (p.rows <= 4096);
    for (int idx = t; idx < total_v4; idx += 128) {
        const int lcol = idx >> 2;
        const int c4 = idx & 3;
        const uint4 val = *reinterpret_cast<const uint4*>(my_epi + lcol * 32 + ((c4 ^ ((lcol >> 1) & 3)) << 3));
        __nv_bfloat16* dst =
            p.h_bf16 + static_cast<std::size_t>(off + col_base + lcol) * C::D + tile_id * 32 + c4 * 8;
        if (keep_h_l2) {
            asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
        } else {
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
        }
    }
    if constexpr (SyncAfter) {
        named_bar(bar, 128);
    }
}

template <class C, int BM>
__device__ __forceinline__ void run_w13_dyn256_single_bm(
    const HighTFp8Params& p,
    W13Dyn256Smem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int bar,
    int off,
    int n,
    int tile_id,
    int& global_stage) {
    constexpr int STAGES = C::STAGES;
    constexpr int NA = BM / 2;
    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

    std::uint32_t a0[4], a1[4];
    std::uint32_t cur_max_l = 0u, cur_max_h = 0u;
    const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);
    int prev_s = -1;

    for (int win = 0; win < kWinCount; ++win) {
        const int m_slot = win & 1;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int s = global_stage % STAGES;
            const int phase = (global_stage / STAGES) & 1;
            fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
            fp4_common::fence_proxy_async();
            if (sub == 0) {
                std::uint32_t wl = 0u, wh = 0u;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint2 mv = *reinterpret_cast<const uint2*>(
                        sm.m_ring[m_slot][cw] + w4::meta_index(0, 4 * k, kW1Window, t, 0));
                    std::uint32_t kl, kh;
                    meta4_max(mv, kl, kh);
                    wl = max(wl, kl);
                    wh = max(wh, kh);
                }
                if (win > 0) {
                    fp4_common::wgmma_wait<0>();
                    post_wait_cfg_split(p.rows);
                    fp4_common::fence_regs(acc);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        fp4_common::fence_reg(a0[r]);
                        fp4_common::fence_reg(a1[r]);
                    }
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[prev_s]);
                    if (wl != cur_max_l || wh != cur_max_h) {
                        const float rl = exp2_diff_f32(cur_max_l, wl);
                        const float rh = exp2_diff_f32(cur_max_h, wh);
#pragma unroll
                        for (int jj = 0; jj < BM / 8; ++jj) {
                            acc[4 * jj + 0] *= rl;
                            acc[4 * jj + 1] *= rl;
                            acc[4 * jj + 2] *= rh;
                            acc[4 * jj + 3] *= rh;
                        }
                    }
                }
                cur_max_l = wl;
                cur_max_h = wh;
            }
            const std::uint8_t* x_base = sm.x_ring[s];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                std::uint32_t (&a_cur)[4] = (g & 1) ? a1 : a0;
                std::uint32_t (&a_oth)[4] = (g & 1) ? a0 : a1;
                const uint2 wp = *reinterpret_cast<const uint2*>(
                    sm.w_ring[s][cw] + (g >> 1) * 2048 + t * 16 + (g & 1) * 8);
                const std::uint32_t pair16 = *reinterpret_cast<const std::uint16_t*>(
                    sm.m_ring[m_slot][cw] + w4::meta_index(0, sub * 4 + g, kW1Window, t, 0));
                decode_b1_lut(wp.x, cur_max_l - (pair16 & 0xffu), lut_bytes, a_cur[0], a_cur[2]);
                decode_b1_lut(wp.y, cur_max_h - ((pair16 >> 8) & 0xffu), lut_bytes, a_cur[1], a_cur[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a_cur, bdesc_fp8(x_base + g * BM * 32), acc);
                fp4_common::wgmma_commit();
                if (g > 0 || sub > 0) {
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a_oth[r]);
                    if (g == 0 && sub > 0) {
                        fp4_common::fence_proxy_async();
                        fp4_common::mbar_arrive(&sm.empty[prev_s]);
                    }
                }
            }
            prev_s = s;
            ++global_stage;
        }
    }

    fp4_common::wgmma_wait<0>();
    post_wait_cfg_split(p.rows);
    fp4_common::fence_regs(acc);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        fp4_common::fence_reg(a0[r]);
        fp4_common::fence_reg(a1[r]);
    }
    fp4_common::fence_proxy_async();
    fp4_common::mbar_arrive(&sm.empty[prev_s]);

    emit_w13_dyn256_half<C, BM, false>(
        p, sm, acc, folded_wscale(cur_max_l), folded_wscale(cur_max_h),
        cw, t, warp, lane, quad, bar, off, 0, n, tile_id);
}

template <class C, int BM_HALF, int Sub, int G>
__device__ __forceinline__ void w13_dyn256_issue_dual(
    const HighTFp8Params& p,
    W13Dyn256Smem<C>& sm,
    int s,
    int prev_s,
    int m_slot,
    int cw,
    int t,
    const std::uint8_t* lut_bytes,
    std::uint32_t (&a_cur)[4],
    std::uint32_t (&a_oth)[4],
    float (&acc0)[BM_HALF / 2],
    float (&acc1)[BM_HALF / 2],
    std::uint32_t ml,
    std::uint32_t mh) {
    constexpr int kGrpBytes = 2 * BM_HALF * 32;
    const std::uint8_t* x_grp = sm.x_ring[s] + G * kGrpBytes;
    const uint2 wp = *reinterpret_cast<const uint2*>(
        sm.w_ring[s][cw] + (G >> 1) * 2048 + t * 16 + (G & 1) * 8);
    const std::uint32_t pair16 = *reinterpret_cast<const std::uint16_t*>(
        sm.m_ring[m_slot][cw] + w4::meta_index(0, Sub * 4 + G, kW1Window, t, 0));
    decode_b1_lut(wp.x, ml - (pair16 & 0xffu), lut_bytes, a_cur[0], a_cur[2]);
    decode_b1_lut(wp.y, mh - ((pair16 >> 8) & 0xffu), lut_bytes, a_cur[1], a_cur[3]);

    fp4_common::wgmma_fence();
    w4::MmaRs<BM_HALF>::template e4m3<1>(a_cur, bdesc_fp8(x_grp), acc0);
    fp4_common::wgmma_commit();
    if constexpr (G > 0 || Sub > 0) {
        fp4_common::wgmma_wait<1>();
        post_wait_cfg_split(p.rows);
#pragma unroll
        for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a_oth[r]);
        if constexpr (G == 0 && Sub > 0) {
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[prev_s]);
        }
    }

    fp4_common::wgmma_fence();
    w4::MmaRs<BM_HALF>::template e4m3<1>(a_cur, bdesc_fp8(x_grp + BM_HALF * 32), acc1);
    fp4_common::wgmma_commit();
    fp4_common::wgmma_wait<1>();
    post_wait_cfg_split(p.rows);
}

template <class C, int BM_HALF, int Sub>
__device__ __forceinline__ void w13_dyn256_run_sub_dual(
    const HighTFp8Params& p,
    W13Dyn256Smem<C>& sm,
    int win,
    int m_slot,
    int cw,
    int t,
    const std::uint8_t* lut_bytes,
    std::uint32_t (&a0)[4],
    std::uint32_t (&a1)[4],
    float (&acc0)[BM_HALF / 2],
    float (&acc1)[BM_HALF / 2],
    std::uint32_t& cur_max_l,
    std::uint32_t& cur_max_h,
    int& prev_s,
    int& global_stage) {
    constexpr int STAGES = C::STAGES;
    const int s = global_stage % STAGES;
    const int phase = (global_stage / STAGES) & 1;
    fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
    fp4_common::fence_proxy_async();

    if constexpr (Sub == 0) {
        std::uint32_t wl = 0u, wh = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 mv = *reinterpret_cast<const uint2*>(
                sm.m_ring[m_slot][cw] + w4::meta_index(0, 4 * k, kW1Window, t, 0));
            std::uint32_t kl, kh;
            meta4_max(mv, kl, kh);
            wl = max(wl, kl);
            wh = max(wh, kh);
        }
        if (win > 0) {
            fp4_common::wgmma_wait<0>();
            post_wait_cfg_split(p.rows);
            fp4_common::fence_regs(acc0);
            fp4_common::fence_regs(acc1);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                fp4_common::fence_reg(a0[r]);
                fp4_common::fence_reg(a1[r]);
            }
            fp4_common::fence_proxy_async();
            fp4_common::mbar_arrive(&sm.empty[prev_s]);
            if (wl != cur_max_l || wh != cur_max_h) {
                const float rl = exp2_diff_f32(cur_max_l, wl);
                const float rh = exp2_diff_f32(cur_max_h, wh);
#pragma unroll
                for (int jj = 0; jj < BM_HALF / 8; ++jj) {
                    acc0[4 * jj + 0] *= rl;
                    acc0[4 * jj + 1] *= rl;
                    acc0[4 * jj + 2] *= rh;
                    acc0[4 * jj + 3] *= rh;
                    acc1[4 * jj + 0] *= rl;
                    acc1[4 * jj + 1] *= rl;
                    acc1[4 * jj + 2] *= rh;
                    acc1[4 * jj + 3] *= rh;
                }
            }
        }
        cur_max_l = wl;
        cur_max_h = wh;
    }

    w13_dyn256_issue_dual<C, BM_HALF, Sub, 0>(p, sm, s, prev_s, m_slot, cw, t, lut_bytes, a0, a1, acc0, acc1, cur_max_l, cur_max_h);
    w13_dyn256_issue_dual<C, BM_HALF, Sub, 1>(p, sm, s, prev_s, m_slot, cw, t, lut_bytes, a1, a0, acc0, acc1, cur_max_l, cur_max_h);
    w13_dyn256_issue_dual<C, BM_HALF, Sub, 2>(p, sm, s, prev_s, m_slot, cw, t, lut_bytes, a0, a1, acc0, acc1, cur_max_l, cur_max_h);
    w13_dyn256_issue_dual<C, BM_HALF, Sub, 3>(p, sm, s, prev_s, m_slot, cw, t, lut_bytes, a1, a0, acc0, acc1, cur_max_l, cur_max_h);

    prev_s = s;
    ++global_stage;
}

template <class C, int BM_HALF>
__device__ __forceinline__ void run_w13_dyn256_dual_bm(
    const HighTFp8Params& p,
    W13Dyn256Smem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int bar,
    int off,
    int n,
    int tile_id,
    int& global_stage) {
    constexpr int NA = BM_HALF / 2;
    float acc0[NA], acc1[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    std::uint32_t a0[4], a1[4];
    std::uint32_t cur_max_l = 0u, cur_max_h = 0u;
    const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);
    int prev_s = -1;

    for (int win = 0; win < kWinCount; ++win) {
        const int m_slot = win & 1;
        w13_dyn256_run_sub_dual<C, BM_HALF, 0>(p, sm, win, m_slot, cw, t, lut_bytes, a0, a1, acc0, acc1, cur_max_l, cur_max_h, prev_s, global_stage);
        w13_dyn256_run_sub_dual<C, BM_HALF, 1>(p, sm, win, m_slot, cw, t, lut_bytes, a0, a1, acc0, acc1, cur_max_l, cur_max_h, prev_s, global_stage);
        w13_dyn256_run_sub_dual<C, BM_HALF, 2>(p, sm, win, m_slot, cw, t, lut_bytes, a0, a1, acc0, acc1, cur_max_l, cur_max_h, prev_s, global_stage);
        w13_dyn256_run_sub_dual<C, BM_HALF, 3>(p, sm, win, m_slot, cw, t, lut_bytes, a0, a1, acc0, acc1, cur_max_l, cur_max_h, prev_s, global_stage);
    }

    fp4_common::wgmma_wait<0>();
    post_wait_cfg_split(p.rows);
    fp4_common::fence_regs(acc0);
    fp4_common::fence_regs(acc1);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        fp4_common::fence_reg(a0[r]);
        fp4_common::fence_reg(a1[r]);
    }
    fp4_common::fence_proxy_async();
    fp4_common::mbar_arrive(&sm.empty[prev_s]);

    const float ws_lo = folded_wscale(cur_max_l);
    const float ws_hi = folded_wscale(cur_max_h);
    emit_w13_dyn256_half<C, BM_HALF, true>(p, sm, acc0, ws_lo, ws_hi, cw, t, warp, lane, quad, bar, off, 0, n, tile_id);
    emit_w13_dyn256_half<C, BM_HALF, false>(p, sm, acc1, ws_lo, ws_hi, cw, t, warp, lane, quad, bar, off, BM_HALF, n, tile_id);
}

template <class C>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w13_dyn256_kernel(
    const __grid_constant__ HighTFp8Params p) {
    constexpr int BM_MAX = C::BM_MAX;
    constexpr int WGS = C::WGS, STAGES = C::STAGES;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int TILES = C::TILES, kWorkGroups = C::kWorkGroups;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W13Dyn256Smem<C>& sm = *reinterpret_cast<W13Dyn256Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    init_b2_lut_smem(sm.b2_lut, tid);
    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 129);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    fp4_common::pdl_wait();
    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix_lpt6<BM_MAX>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * kWorkGroups;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int q = lane & 7;
        const int g_loc = q >> 1;
        const int half = q & 1;
        const int r_loc = warp * 4 + (lane >> 3);
        const int r8_loc = r_loc >> 3;
        const int r_in8 = r_loc & 7;
        const int x_sub_off = r8_loc * 256 + half * 128 + r_in8 * 16;
        const std::uint64_t evict = fp4_common::policy_evict_first();
        const std::uint8_t* x_u8 = p.x_fp8 + q * 16;

        int global_stage = 0;
        for (;;) {
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / kWorkGroups;
                    int e, off, n, nv;
                    vfind_chunk<BM_MAX>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            named_bar(15, C::kThreads);
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int seg_id = item % kWorkGroups;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            int bm_pad;
            if constexpr (BM_MAX == 256) {
                bm_pad = (n <= 32) ? 32 : ((n <= 64) ? 64 : ((n <= 96) ? 96 : ((n <= 128) ? 128 : ((n <= 192) ? 192 : 256))));
            } else {
                bm_pad = (n <= 32) ? 32 : ((n <= 64) ? 64 : ((n <= 96) ? 96 : 192));
            }
            const int row_groups16 = bm_pad >> 4;
            const int x_dst_lane_off = g_loc * (bm_pad * 32) + x_sub_off;
            const bool use_evict = (nv == 1);

            for (int c = tid; c < bm_pad; c += 128) {
                if (c < n) {
                    const int slot = p.sorted_slot[off + c];
                    const int tok = slot / p.top_k;
                    sm.toks[c] = tok;
                    sm.colw[c] = p.topk_weight[slot];
                    sm.xsc[c] = p.x_scale[tok];
                } else {
                    sm.toks[c] = 0;
                    sm.colw[c] = 0.0f;
                    sm.xsc[c] = 0.0f;
                }
            }
            named_bar(15, C::kThreads);

            const std::size_t exp_w13_base =
                static_cast<std::size_t>(e) * TILES * kWinCount * kB13BlockBytes;
            const int tile0 = seg_id * kTilesPerCta;
            const int active_tiles = min(kTilesPerCta, TILES - tile0);

            for (int st = 0; st < C::kTotalStages; ++st, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                if (global_stage >= STAGES) {
                    fp4_common::mbar_wait(&sm.empty[s], static_cast<std::uint32_t>(phase ^ 1));
                }

                const int win = st >> 2;
                const int sub = st & 3;
                const int k_byte_off = st * 128;

                if (tid == 0) {
                    const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWStageBytes);
                    const std::uint32_t m_tx =
                        (sub == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaWinBytes) : 0u;
                    fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                    const int m_slot = win & 1;
#pragma unroll
                    for (int ct = 0; ct < kTilesPerCta; ++ct) {
                        if (ct >= active_tiles) break;
                        const std::size_t blk_off =
                            exp_w13_base + (static_cast<std::size_t>(tile0 + ct) * kWinCount + win) * kB13BlockBytes;
                        const std::uint8_t* w_src = p.w13 + blk_off + sub * C::kWStageBytes;
                        if (use_evict) {
                            fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s], evict);
                        } else {
                            fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWStageBytes, &sm.full[s]);
                        }
                        if (sub == 0) {
                            const std::uint8_t* m_src = p.w13 + blk_off + kW1Window * 1024;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaWinBytes, &sm.full[s]);
                            }
                        }
                    }
                }

                std::uint8_t* x_dst_base = sm.x_ring[s] + x_dst_lane_off;
                const std::uint8_t* x_src_k = x_u8 + k_byte_off;
                for (int ri = 0; ri < row_groups16; ++ri) {
                    const int col = ri * 16 + r_loc;
                    const bool valid = (col < n);
                    const int tok = sm.toks[col];
                    const std::uint32_t dst = smem_u32(x_dst_base + ri * 512);
                    const std::uint8_t* src = x_src_k + static_cast<std::size_t>(tok) * kHidden;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
                             :: "r"(smem_u32(&sm.full[s])) : "memory");
            }
        }
        named_bar(15, C::kThreads);
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        named_bar(15, C::kThreads);
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    const int bar = 1 + cw;
    int global_stage = 0;

    for (;;) {
        named_bar(15, C::kThreads);
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int seg_id = item % kWorkGroups;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];
        const int tile_id = seg_id * kTilesPerCta + cw;
        named_bar(15, C::kThreads);

        if (n <= 32) {
            run_w13_dyn256_single_bm<C, 32>(p, sm, cw, t, warp, lane, quad, bar, off, n, tile_id, global_stage);
        } else if (n <= 64) {
            run_w13_dyn256_single_bm<C, 64>(p, sm, cw, t, warp, lane, quad, bar, off, n, tile_id, global_stage);
        } else if (n <= 96) {
            run_w13_dyn256_single_bm<C, 96>(p, sm, cw, t, warp, lane, quad, bar, off, n, tile_id, global_stage);
        } else if constexpr (BM_MAX == 256) {
            if (n <= 128) {
                run_w13_dyn256_single_bm<C, 128>(p, sm, cw, t, warp, lane, quad, bar, off, n, tile_id, global_stage);
            } else if (n <= 192) {
                run_w13_dyn256_dual_bm<C, 96>(p, sm, cw, t, warp, lane, quad, bar, off, n, tile_id, global_stage);
            } else {
                run_w13_dyn256_dual_bm<C, 128>(p, sm, cw, t, warp, lane, quad, bar, off, n, tile_id, global_stage);
            }
        } else {
            run_w13_dyn256_dual_bm<C, 96>(p, sm, cw, t, warp, lane, quad, bar, off, n, tile_id, global_stage);
        }
    }

    named_bar(15, C::kThreads);
    named_bar(15, C::kThreads);
    fp4_common::pdl_trigger();
}

template <class C>
constexpr std::size_t w13_dyn256_smem_bytes() {
    return sizeof(W13Dyn256Smem<C>);
}

// ============================================================================
// High-Reuse Dual-Half W2 Dyn192 (WGS=3, TPW=1, BM_MAX=192, kSubG=6, STAGES=4)
// ============================================================================
// Reuses each decoded B1 W2 weight tile across two BM=96 half-tiles (acc0[48],
// acc1[48]) with zero spills in 152 regs (40 + 3*152 = 496), 4-stage 6144 B
// TMA pipeline, and full 8 KB/WG 64-col XOR-swizzled epilogue (223 KiB <= 227).

template <int D_ = 576, int CHUNK_TILES_ = 80, int STAGES_ = 4>
struct W2Dyn192Cfg {
    static constexpr int D = D_;
    static constexpr int BM_MAX = 192;
    static constexpr int WGS = 3;
    static constexpr int kMinCtas = 1;
    static constexpr int TPW = 1;
    static constexpr int kTilesPerCta = WGS * TPW;                       // 3
    static constexpr int G2 = D / 32;                                    // 18 (TP4)
    static constexpr int B2 = w2_block_bytes(G2);
    static constexpr int kChunkTiles = CHUNK_TILES_;
    static constexpr int kChunksPerV = (kRowTiles + kChunkTiles - 1) / kChunkTiles;
    static constexpr int kSubG = 6;                                      // 3 pairs = 6144 B
    static constexpr int kSubStages = G2 / kSubG;                        // 3
    static constexpr int kMetaSlots = 3;
    static constexpr int kWSubBytes = kSubG * 1024;                      // 6144 B
    static constexpr int kMetaBytes = ((G2 + 3) / 4) * 256;              // 1280 B
    static constexpr int STAGES = STAGES_;
    static constexpr int kHBytes = BM_MAX * D;                           // 110592 B
    static constexpr int kThreads = 128 * (WGS + 1);                     // 512
    static constexpr int kProdRegs = 40;
    static constexpr int kConsRegs = 152;
    static_assert(G2 == 18);
    static_assert(STAGES == 4);
    static_assert(kProdRegs + WGS * kConsRegs <= 512);
};

template <class C>
struct W2Dyn192Smem {
    alignas(1024) std::uint8_t h_smem[C::kHBytes];
    alignas(1024) std::uint8_t w_ring[C::STAGES][C::kTilesPerCta][C::kWSubBytes];
    alignas(256) std::uint8_t m_ring[C::kMetaSlots][C::kTilesPerCta][C::kMetaBytes];
    alignas(128) std::uint8_t epi[C::WGS][32 * 64 * 4];  // 8KB/WG (64-col BF16 / 32-col FP32)
    alignas(128) float hs_final[C::BM_MAX];
    int slots_idx[C::BM_MAX];
    alignas(16) uint2 b2_lut[16];
    int act[kMaxExperts];
    int cnt[kMaxExperts];
    int offs[kMaxExperts];
    int pre[kMaxExperts];
    int bcast[8];
    std::uint64_t full[C::STAGES];
    std::uint64_t empty[C::STAGES];
};

template <class C, int OutMode>
__device__ __forceinline__ void load_h_dyn192_coop(
    const HighTFp8Params& p,
    W2Dyn192Smem<C>& sm,
    int tid,
    int off,
    int n) {
    constexpr int D = C::D;
    constexpr int kChunks8 = D / 8;
    constexpr int kPasses = (kChunks8 + 31) / 32;
    constexpr int kNumWarps = C::kThreads >> 5;
    const int bm_pad = (n <= 32) ? 32 : ((n <= 64) ? 64 : ((n <= 96) ? 96 : ((n <= 128) ? 128 : 192)));
    const int xg_bytes = bm_pad * 32;

    if (tid < bm_pad) {
        const int slot = (tid < n) ? p.sorted_slot[off + tid] : 0;
        sm.slots_idx[tid] = (OutMode >= 2) ? (slot / p.top_k) : slot;
    }

    const int g_warp = tid >> 5;
    const int lane = tid & 31;
    for (int col = g_warp; col < bm_pad; col += kNumWarps) {
        const bool valid = (col < n);
        uint4 raw_v[kPasses];
        float amax = 0.0f;
        bool has_nonfinite = false;

        if (valid) {
            const __nv_bfloat16* row_ptr = p.h_bf16 + static_cast<std::size_t>(off + col) * D;
#pragma unroll
            for (int ps = 0; ps < kPasses; ++ps) {
                const int c8 = ps * 32 + lane;
                if (c8 < kChunks8) {
                    uint4 raw;
                    if constexpr (C::kChunksPerV == 1) {
                        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    } else {
                        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                                     : "l"(row_ptr + c8 * 8) : "memory");
                    }
                    raw_v[ps] = raw;
                    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float v0 = __uint_as_float(words[i] << 16);
                        const float v1 = __uint_as_float(words[i] & 0xffff0000u);
                        has_nonfinite = has_nonfinite || !isfinite(v0) || !isfinite(v1);
                        amax = fmaxf(amax, fabsf(v0));
                        amax = fmaxf(amax, fabsf(v1));
                    }
                } else {
                    raw_v[ps] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        const bool any_nonfinite = (__any_sync(0xffffffffu, has_nonfinite) != 0);

        const bool finite_pos = valid && !any_nonfinite && isfinite(amax) && (amax > 0.0f);
        const float scale = finite_pos ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv = (finite_pos && amax >= 1.0e-30f) ? (448.0f / amax) : 0.0f;
        if (lane == 0) {
            sm.hs_final[col] = scale;
        }

#pragma unroll
        for (int ps = 0; ps < kPasses; ++ps) {
            const int c8 = ps * 32 + lane;
            if (c8 < kChunks8) {
                std::uint32_t out_w[2];
                if (finite_pos) {
                    const std::uint32_t words[4] = {raw_v[ps].x, raw_v[ps].y, raw_v[ps].z, raw_v[ps].w};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        std::uint32_t w = 0u;
#pragma unroll
                        for (int pr = 0; pr < 2; ++pr) {
                            const std::uint32_t wd = words[2 * h + pr];
                            const float2 pair = make_float2(
                                scale_to_fp8_range(__uint_as_float(wd << 16), amax, inv),
                                scale_to_fp8_range(__uint_as_float(wd & 0xffff0000u), amax, inv));
                            const __nv_fp8x2_storage_t codes =
                                __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
                            w |= static_cast<std::uint32_t>(codes) << (16 * pr);
                        }
                        out_w[h] = w;
                    }
                } else {
                    out_w[0] = 0u;
                    out_w[1] = 0u;
                }
                const int kb = c8 * 8;
                const int g = kb >> 5;
                const int half = (kb >> 4) & 1;
                const int rem = kb & 15;
                const int dst_off = g * xg_bytes + (col >> 3) * 256 + half * 128 + (col & 7) * 16 + rem;
                *reinterpret_cast<uint2*>(sm.h_smem + dst_off) = make_uint2(out_w[0], out_w[1]);
            }
        }
    }
    named_bar(15, C::kThreads);
    fp4_common::fence_proxy_async();
}

template <class C, int OutMode, int BM>
__device__ __forceinline__ void store_w2_dyn192_epi_half(
    const HighTFp8Params& p,
    W2Dyn192Smem<C>& sm,
    const float (&acc_t)[BM / 2],
    float ws_lo,
    float ws_hi,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int col_base,
    int n,
    int rt_id) {
    const int bar = 1 + cw;
    const int r0_loc = 16 * warp + (lane >> 2);
    const int r0_c8 = r0_loc >> 3;
    const int r0_in8 = r0_loc & 7;
    if constexpr (OutMode == 1 || OutMode == 2) {
        auto* dst_base = static_cast<__nv_bfloat16*>(p.slots);
        auto* my_epi = reinterpret_cast<__nv_bfloat16*>(sm.epi[cw]);
        const int st_col0 = t >> 3;
        const int st_c8 = t & 7;
        const bool keep_slots_l2 = (p.rows <= 1024);
        constexpr int kBlks64 = (BM + 63) / 64;
#pragma unroll
        for (int b = 0; b < kBlks64; ++b) {
            const int col0 = col_base + b * 64;
            if (col0 >= n) break;
            constexpr int kColsMax = (BM == 32) ? 32 : 64;
            constexpr int kJCount = kColsMax / 8;
            constexpr int kHalves = kColsMax / 16;
#pragma unroll
            for (int j2 = 0; j2 < kJCount; ++j2) {
                const int jj = b * 8 + j2;
                if (jj < BM / 8) {
#pragma unroll
                    for (int qq = 0; qq < 2; ++qq) {
                        const int lcol = j2 * 8 + 2 * quad + qq;
                        const float hs = sm.hs_final[col0 + lcol];
                        const int sw0 = ((r0_c8 ^ (lcol & 7)) << 3) + r0_in8;
                        const int sw1 = (((r0_c8 + 1) ^ (lcol & 7)) << 3) + r0_in8;
                        my_epi[lcol * 64 + sw0] = __float2bfloat16_rn(acc_t[4 * jj + qq] * (ws_lo * hs));
                        my_epi[lcol * 64 + sw1] = __float2bfloat16_rn(acc_t[4 * jj + 2 + qq] * (ws_hi * hs));
                    }
                }
            }
            named_bar(bar, 128);
#pragma unroll
            for (int half = 0; half < kHalves; ++half) {
                const int sc = half * 16 + st_col0;
                if (b * 64 + sc < BM && col0 + sc < n) {
                    const int dst_row = sm.slots_idx[col0 + sc];
                    const uint4 val = *reinterpret_cast<const uint4*>(my_epi + sc * 64 + ((st_c8 ^ (sc & 7)) << 3));
                    __nv_bfloat16* out =
                        dst_base + static_cast<std::size_t>(dst_row) * kHidden + rt_id * 64 + st_c8 * 8;
                    if constexpr (OutMode == 2) {
                        asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 0), "r"(val.x) : "memory");
                        asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 2), "r"(val.y) : "memory");
                        asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 4), "r"(val.z) : "memory");
                        asm volatile("red.global.gpu.add.noftz.bf16x2 [%0], %1;" :: "l"(out + 6), "r"(val.w) : "memory");
                    } else if (keep_slots_l2) {
                        asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    } else {
                        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(out), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
                    }
                }
            }
            named_bar(bar, 128);
        }
    } else {
        auto* dst_base = static_cast<float*>(p.slots);
        auto* my_epi = reinterpret_cast<float*>(sm.epi[cw]);
        const bool keep_slots_l2 = (p.rows <= 320);
        constexpr int kBlks32 = BM / 32;
#pragma unroll
        for (int b32 = 0; b32 < kBlks32; ++b32) {
            const int c32 = col_base + b32 * 32;
            if (c32 >= n) break;
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
                const int jj = b32 * 4 + j2;
#pragma unroll
                for (int qq = 0; qq < 2; ++qq) {
                    const int lcol = j2 * 8 + 2 * quad + qq;
                    const float hs = sm.hs_final[c32 + lcol];
                    my_epi[lcol * 64 + r0_loc] = acc_t[4 * jj + qq] * (ws_lo * hs);
                    my_epi[lcol * 64 + r0_loc + 8] = acc_t[4 * jj + 2 + qq] * (ws_hi * hs);
                }
            }
            named_bar(bar, 128);
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + t;
                const int st_col = idx >> 4;
                const int st_c4 = idx & 15;
                if (c32 + st_col < n) {
                    const int dst_row = sm.slots_idx[c32 + st_col];
                    const float4 val = *reinterpret_cast<const float4*>(my_epi + st_col * 64 + st_c4 * 4);
                    float* out = dst_base + static_cast<std::size_t>(dst_row) * kHidden + rt_id * 64 + st_c4 * 4;
                    if (keep_slots_l2) {
                        asm volatile("st.global.wb.v4.f32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                    } else {
                        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(out), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
                    }
                }
            }
            named_bar(bar, 128);
        }
    }
}

template <class C, int OutMode, int BM>
__device__ __forceinline__ void run_w2_dyn192_single_bm(
    const HighTFp8Params& p,
    W2Dyn192Smem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int rt0,
    int rt_end,
    int steps_here,
    int& global_stage) {
    constexpr int G2 = C::G2, STAGES = C::STAGES, kSubStages = C::kSubStages;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int NA = BM / 2;
    constexpr int kXG = BM * 32;
    const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);
    std::uint32_t a0[4], a1[4];

    for (int step = 0; step < steps_here; ++step) {
        const int rt_id = rt0 + step * kTilesPerCta + cw;
        if (rt_id >= rt_end) {
            for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
                fp4_common::mbar_arrive(&sm.empty[s]);
            }
            continue;
        }
        float acc[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

        const std::uint8_t* m_tile = sm.m_ring[step % 3][cw];
        std::uint32_t max_l = 0u, max_h = 0u;
#pragma unroll
        for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
            const int s = global_stage % STAGES;
            const int phase = (global_stage / STAGES) & 1;
            fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
            if (ss == 0) {
                w2_dyn128_scan_meta_max<G2>(m_tile, t, max_l, max_h);
            }
            const int g_base = ss * 6;
#pragma unroll
            for (int pi = 0; pi < 3; ++pi) {
                const uint4 wvp = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16);
                if (pi == 2) {
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
                const int g0 = g_base + 2 * pi;
                const int g1 = g0 + 1;
                std::uint32_t e0l, e0h, e1l, e1h;
                w2_dyn128_read_meta_e<G2>(m_tile, g0, t, e0l, e0h);
                decode_b1_lut(wvp.x, max_l - e0l, lut_bytes, a0[0], a0[2]);
                decode_b1_lut(wvp.y, max_h - e0h, lut_bytes, a0[1], a0[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a0, bdesc_fp8(sm.h_smem + g0 * kXG), acc);
                fp4_common::wgmma_commit();
                if (pi > 0 || ss > 0) {
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                }
                w2_dyn128_read_meta_e<G2>(m_tile, g1, t, e1l, e1h);
                decode_b1_lut(wvp.z, max_l - e1l, lut_bytes, a1[0], a1[2]);
                decode_b1_lut(wvp.w, max_h - e1h, lut_bytes, a1[1], a1[3]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM>::template e4m3<1>(a1, bdesc_fp8(sm.h_smem + g1 * kXG), acc);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
            }
        }
        fp4_common::wgmma_wait<0>();
        post_wait_cfg_split(p.rows);
        fp4_common::fence_regs(acc);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            fp4_common::fence_reg(a0[r]);
            fp4_common::fence_reg(a1[r]);
        }
        store_w2_dyn192_epi_half<C, OutMode, BM>(
            p, sm, acc, folded_wscale(max_l), folded_wscale(max_h), cw, t, warp, lane, quad, 0, n, rt_id);
    }
}

template <class C, int OutMode>
__device__ __forceinline__ void run_w2_dyn192_dual96(
    const HighTFp8Params& p,
    W2Dyn192Smem<C>& sm,
    int cw,
    int t,
    int warp,
    int lane,
    int quad,
    int n,
    int rt0,
    int rt_end,
    int steps_here,
    int& global_stage) {
    constexpr int G2 = C::G2, STAGES = C::STAGES, kSubStages = C::kSubStages;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int BM_HALF = 96;
    constexpr int NA = BM_HALF / 2;
    constexpr int kGrpBytes = 2 * BM_HALF * 32;
    const std::uint8_t* lut_bytes = reinterpret_cast<const std::uint8_t*>(sm.b2_lut);
    std::uint32_t a0[4], a1[4];

    for (int step = 0; step < steps_here; ++step) {
        const int rt_id = rt0 + step * kTilesPerCta + cw;
        if (rt_id >= rt_end) {
            for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                const int s = global_stage % STAGES;
                const int phase = (global_stage / STAGES) & 1;
                fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
                fp4_common::mbar_arrive(&sm.empty[s]);
            }
            continue;
        }
        float acc0[NA], acc1[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }

        const std::uint8_t* m_tile = sm.m_ring[step % 3][cw];
        std::uint32_t max_l = 0u, max_h = 0u;
#pragma unroll
        for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
            const int s = global_stage % STAGES;
            const int phase = (global_stage / STAGES) & 1;
            fp4_common::mbar_wait(&sm.full[s], static_cast<std::uint32_t>(phase));
            if (ss == 0) {
                w2_dyn128_scan_meta_max<G2>(m_tile, t, max_l, max_h);
            }
            const int g_base = ss * 6;
#pragma unroll
            for (int pi = 0; pi < 3; ++pi) {
                const uint4 wvp = *reinterpret_cast<const uint4*>(sm.w_ring[s][cw] + pi * 2048 + t * 16);
                if (pi == 2) {
                    fp4_common::fence_proxy_async();
                    fp4_common::mbar_arrive(&sm.empty[s]);
                }
                const int g0 = g_base + 2 * pi;
                const int g1 = g0 + 1;
                std::uint32_t e0l, e0h, e1l, e1h;
                w2_dyn128_read_meta_e<G2>(m_tile, g0, t, e0l, e0h);
                decode_b1_lut(wvp.x, max_l - e0l, lut_bytes, a0[0], a0[2]);
                decode_b1_lut(wvp.y, max_h - e0h, lut_bytes, a0[1], a0[3]);
                const std::uint8_t* hg0 = sm.h_smem + g0 * kGrpBytes;
                fp4_common::wgmma_fence();
                w4::MmaRs<BM_HALF>::template e4m3<1>(a0, bdesc_fp8(hg0), acc0);
                fp4_common::wgmma_commit();
                if (pi > 0 || ss > 0) {
                    fp4_common::wgmma_wait<1>();
                    post_wait_cfg_split(p.rows);
#pragma unroll
                    for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a1[r]);
                }
                fp4_common::wgmma_fence();
                w4::MmaRs<BM_HALF>::template e4m3<1>(a0, bdesc_fp8(hg0 + BM_HALF * 32), acc1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);

                w2_dyn128_read_meta_e<G2>(m_tile, g1, t, e1l, e1h);
                decode_b1_lut(wvp.z, max_l - e1l, lut_bytes, a1[0], a1[2]);
                decode_b1_lut(wvp.w, max_h - e1h, lut_bytes, a1[1], a1[3]);
                const std::uint8_t* hg1 = sm.h_smem + g1 * kGrpBytes;
                fp4_common::wgmma_fence();
                w4::MmaRs<BM_HALF>::template e4m3<1>(a1, bdesc_fp8(hg1), acc0);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
#pragma unroll
                for (int r = 0; r < 4; ++r) fp4_common::fence_reg(a0[r]);
                fp4_common::wgmma_fence();
                w4::MmaRs<BM_HALF>::template e4m3<1>(a1, bdesc_fp8(hg1 + BM_HALF * 32), acc1);
                fp4_common::wgmma_commit();
                fp4_common::wgmma_wait<1>();
                post_wait_cfg_split(p.rows);
            }
        }
        fp4_common::wgmma_wait<0>();
        post_wait_cfg_split(p.rows);
        fp4_common::fence_regs(acc0);
        fp4_common::fence_regs(acc1);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            fp4_common::fence_reg(a0[r]);
            fp4_common::fence_reg(a1[r]);
        }
        const float wl = folded_wscale(max_l);
        const float wh = folded_wscale(max_h);
        store_w2_dyn192_epi_half<C, OutMode, BM_HALF>(p, sm, acc0, wl, wh, cw, t, warp, lane, quad, 0, n, rt_id);
        store_w2_dyn192_epi_half<C, OutMode, BM_HALF>(p, sm, acc1, wl, wh, cw, t, warp, lane, quad, BM_HALF, n, rt_id);
    }
}

template <class C, int OutMode>
__global__ void __launch_bounds__(C::kThreads, C::kMinCtas) experts_fp4_high_t_fp8_w2_dyn192_kernel(
    const __grid_constant__ HighTFp8Params p) {
    constexpr int WGS = C::WGS, G2 = C::G2, STAGES = C::STAGES;
    constexpr int kTilesPerCta = C::kTilesPerCta;
    constexpr int kSubStages = C::kSubStages;

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    W2Dyn192Smem<C>& sm = *reinterpret_cast<W2Dyn192Smem<C>*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int wg = __shfl_sync(0xffffffffu, tid / 128, 0);

    init_b2_lut_smem(sm.b2_lut, tid);
    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            fp4_common::mbar_init(&sm.full[s], 1);
            fp4_common::mbar_init(&sm.empty[s], WGS * 128);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    fp4_common::pdl_wait();
    if (p.rows == 0) {
        fp4_common::pdl_trigger();
        return;
    }

    build_routing_prefix_lpt6<192>(p, sm.act, sm.cnt, sm.offs, sm.pre, sm.bcast[0], sm.bcast[1], tid);
    __syncthreads();
    const int V = sm.bcast[0];
    const int na = sm.bcast[1];
    const int total_items = V * C::kChunksPerV;

    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(C::kProdRegs) : "memory");
        const std::uint64_t evict = fp4_common::policy_evict_first();
        int global_stage = 0;
        for (;;) {
            if (tid == 0) {
                const int item = atomicAdd(p.work_next, 1);
                sm.bcast[2] = item;
                if (item < total_items) {
                    const int v = item / C::kChunksPerV;
                    int e, off, n, nv;
                    vfind_chunk<192>(sm.act, sm.cnt, sm.offs, sm.pre, na, v, e, off, n, nv);
                    sm.bcast[3] = e;
                    sm.bcast[4] = off;
                    sm.bcast[5] = n;
                    sm.bcast[6] = nv;
                }
            }
            named_bar(15, C::kThreads);
            const int item = sm.bcast[2];
            if (item >= total_items) break;

            const int ck = item % C::kChunksPerV;
            const int rt0 = ck * C::kChunkTiles;
            const int rt_end = min(rt0 + C::kChunkTiles, kRowTiles);
            const int steps_here = (rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta;
            const int e = sm.bcast[3];
            const int off = sm.bcast[4];
            const int n = sm.bcast[5];
            const int nv = sm.bcast[6];
            const bool use_evict = (nv == 1);

            load_h_dyn192_coop<C, OutMode>(p, sm, tid, off, n);

            const std::size_t exp_w2_base = static_cast<std::size_t>(e) * kRowTiles * C::B2;
            if (tid == 0) {
                for (int step = 0; step < steps_here; ++step) {
                    const int step_rt0 = rt0 + step * kTilesPerCta;
                    const int active_tiles = min(kTilesPerCta, rt_end - step_rt0);
#pragma unroll
                    for (int ss = 0; ss < kSubStages; ++ss, ++global_stage) {
                        const int s = global_stage % STAGES;
                        const int phase = (global_stage / STAGES) & 1;
                        if (global_stage >= STAGES) {
                            fp4_common::mbar_wait(&sm.empty[s], static_cast<std::uint32_t>(phase ^ 1));
                        }
                        const std::uint32_t w_tx = static_cast<std::uint32_t>(active_tiles * C::kWSubBytes);
                        const std::uint32_t m_tx =
                            (ss == 0) ? static_cast<std::uint32_t>(active_tiles * C::kMetaBytes) : 0u;
                        fp4_common::mbar_arrive_tx(&sm.full[s], w_tx + m_tx);
                        const int m_slot = step % 3;
#pragma unroll
                        for (int ct = 0; ct < kTilesPerCta; ++ct) {
                            if (ct >= active_tiles) break;
                            const int rt = step_rt0 + ct;
                            const std::size_t blk_off = exp_w2_base + static_cast<std::size_t>(rt) * C::B2;
                            const std::uint8_t* w_src = p.w2 + blk_off + ss * C::kWSubBytes;
                            if (use_evict) {
                                fp4_common::bulk_g2s(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s], evict);
                            } else {
                                fp4_common::bulk_g2s_plain(sm.w_ring[s][ct], w_src, C::kWSubBytes, &sm.full[s]);
                            }
                            if (ss == 0) {
                                const std::uint8_t* m_src = p.w2 + blk_off + G2 * 1024;
                                if (use_evict) {
                                    fp4_common::bulk_g2s(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s], evict);
                                } else {
                                    fp4_common::bulk_g2s_plain(sm.m_ring[m_slot][ct], m_src, C::kMetaBytes, &sm.full[s]);
                                }
                            }
                        }
                    }
                }
            }
            named_bar(15, C::kThreads);
        }
        named_bar(15, C::kThreads);
        if (tid == 0) {
            __threadfence();
            sm.bcast[7] = fp4_common::atom_add_acq_rel(p.cta_done, 1);
        }
        named_bar(15, C::kThreads);
        if (sm.bcast[7] == static_cast<int>(gridDim.x) - 1 && tid == 0) {
            *p.work_next = 0;
            *p.cta_done = 0;
        }
        fp4_common::pdl_trigger();
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(C::kConsRegs) : "memory");
    const int cw = wg - 1;
    const int t = tid & 127;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int quad = lane & 3;
    int global_stage = 0;

    for (;;) {
        named_bar(15, C::kThreads);
        const int item = sm.bcast[2];
        if (item >= total_items) break;

        const int ck = item % C::kChunksPerV;
        const int rt0 = ck * C::kChunkTiles;
        const int rt_end = min(rt0 + C::kChunkTiles, kRowTiles);
        const int steps_here = (rt_end - rt0 + kTilesPerCta - 1) / kTilesPerCta;
        const int off = sm.bcast[4];
        const int n = sm.bcast[5];

        load_h_dyn192_coop<C, OutMode>(p, sm, tid, off, n);

        if (n <= 32) {
            run_w2_dyn192_single_bm<C, OutMode, 32>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
        } else if (n <= 64) {
            run_w2_dyn192_single_bm<C, OutMode, 64>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
        } else if (n <= 96) {
            run_w2_dyn192_single_bm<C, OutMode, 96>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
        } else if (n <= 128) {
            run_w2_dyn192_single_bm<C, OutMode, 128>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
        } else {
            run_w2_dyn192_dual96<C, OutMode>(p, sm, cw, t, warp, lane, quad, n, rt0, rt_end, steps_here, global_stage);
        }
        named_bar(15, C::kThreads);
    }

    named_bar(15, C::kThreads);
    named_bar(15, C::kThreads);
    fp4_common::pdl_trigger();
}

template <class C>
constexpr std::size_t w2_dyn192_smem_bytes() {
    return sizeof(W2Dyn192Smem<C>);
}

template <class C>
constexpr std::size_t w13_dyn128_smem_bytes() {
    return sizeof(W13Dyn128Smem<C>);
}

template <class C>
constexpr std::size_t w2_dyn128_smem_bytes() {
    return sizeof(W2Dyn128Smem<C>);
}

}  // namespace deepseek_v41::kernels::sm90a::moe::fp4_high_t_fp8
