#pragma once

// W4A8 device components for the routed-expert GEMMs.
//
// Weights: E2M1 codes, one E8M0 scale per (row, k32 group). Activations: E4M3 with one UE8M0 scale
// per (token, k32 group). Reference semantics: for every k32 group an FP8 x FP8
// dot product is formed and acc += part * sa * sb in FP32.
//
// Decoders turn one packed word (8 codes of one row in one k32 group, layout in w4a8_layout.h) into
// MMA A-fragment registers:
// B1: decode_b1(w) -> {lo, hi}: E4M3 bytes, value = e2m1 * 2^-6. lo -> a0/a1, hi -> a2/a3.
// B2: decode_b2(w, table) -> {lo, hi}: E4M3 bytes, value = e2m1 * 2^(o-6) for the group offset o.
// B3: decode_b3(w, scale2) -> 4 x bf16x2: value = e2m1 * 2^(E-127) exactly. r0, r1 -> first k16 MMA,
// r2, r3 -> second k16 MMA (each as a0/a2 for row_lo, a1/a3 for row_hi).
// B3 activations: act_e4m3_to_bf16(four E4M3 bytes, scale2) -> 2 x bf16x2 (bytes 0,1 -> r0; 2,3 -> r1),
// value = e4m3 * 2^(e-127) exactly.
// Byte i of a decoded FP8 register is fragment slot i (lo) or 4 + i (hi); lane h of decoded BF16
// register p is slot 2p + h. Slot -> k mapping: fp8_slot_k / bf16_slot_k in w4a8_layout.h.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "moe/fp4_experts/w4a8_layout.h"

namespace deepseek_v41::kernels::sm90a::moe::w4a8 {

// ---------------------------------------------------------------------------------------------
// Integer primitives (inline PTX so the SASS keeps the expected op counts).
// ---------------------------------------------------------------------------------------------
template <std::uint32_t Lut>
__device__ __forceinline__ std::uint32_t lop3(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    std::uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(Lut));
    return d;
}

__device__ __forceinline__ std::uint32_t prmt(std::uint32_t a, std::uint32_t b, std::uint32_t sel) {
    std::uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

template <int Shift>
__device__ __forceinline__ std::uint32_t rotl(std::uint32_t x) {
    std::uint32_t d;
    asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "n"(Shift));
    return d;
}

// Shifts kept opaque to the front end so it cannot push the masks through them (which costs B1
// one extra LOP3).
template <int Shift>
__device__ __forceinline__ std::uint32_t shl(std::uint32_t x) {
    std::uint32_t d;
    asm("shl.b32 %0, %1, %2;" : "=r"(d) : "r"(x), "n"(Shift));
    return d;
}

template <int Shift>
__device__ __forceinline__ std::uint32_t shr(std::uint32_t x) {
    std::uint32_t d;
    asm("shr.u32 %0, %1, %2;" : "=r"(d) : "r"(x), "n"(Shift));
    return d;
}

// LUT operands: a = 0xF0, b = 0xCC, c = 0xAA.
inline constexpr std::uint32_t kLutAnd = 0xF0 & 0xCC;                    // a & b
inline constexpr std::uint32_t kLutAndOr = (0xF0 & 0xCC) | 0xAA;         // (a & b) | c
inline constexpr std::uint32_t kLutSelAOrBNotA = (0xAA & 0xF0) | (0x55 & 0xCC & 0x0F);  // c ? a : (b & ~a)

// ---------------------------------------------------------------------------------------------
// B1: 5 integer ops per word (2 LOP3 + 2 shifts + 1 LOP3).
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ uint2 decode_b1(std::uint32_t w) {
    const std::uint32_t lo = w & 0x9C9C9C9Cu;
    const std::uint32_t x = w & 0x63636363u;
    const std::uint32_t hi = lop3<kLutSelAOrBNotA>(shl<2>(x), shr<2>(x), 0xCCCCCCCCu);
    return make_uint2(lo, hi);
}

// ---------------------------------------------------------------------------------------------
// B2: per-(row, group) table {lo, hi} (byte c = E4M3 of code c), 7 ops per word.
// ---------------------------------------------------------------------------------------------
// Table for offset o in [1, 12] (2 IMAD): bytes {0, 8o, 8o+8, 8o+12 | 8o+16, 8o+20, 8o+24, 8o+28}.
__device__ __forceinline__ uint2 b2_table_normal(std::uint32_t o) {
    return make_uint2(o * 0x08080800u + 0x0C080000u, o * 0x08080808u + 0x1C181410u);
}

// Table for any offset o in [-2, 12] from a 15-entry table of b2_table(o) (host fills it, see
// b2_fill_lut), indexed by the metadata byte o + 2. Put the table in shared memory.
__device__ __forceinline__ uint2 b2_table_lut(const uint2* lut, std::uint32_t code) {
    return lut[code];
}

__device__ __forceinline__ uint2 decode_b2(std::uint32_t w, uint2 table) {
    const std::uint32_t sel = w & 0x77777777u;
    const std::uint32_t mlo = prmt(table.x, table.y, sel);
    const std::uint32_t mhi = prmt(table.x, table.y, sel >> 16);
    const std::uint32_t lo = lop3<kLutAndOr>(w, 0x80808080u, mlo);
    const std::uint32_t hi = lop3<kLutAndOr>(w << 4, 0x80808080u, mhi);
    return make_uint2(lo, hi);
}

// ---------------------------------------------------------------------------------------------
// B3: E2M1 * E8M0 -> BF16, 9 integer ops + 4 HMUL2 per word.
// Bit placement gives e2m1 * 2^-126 (BF16 subnormal for 0.5); multiplying by 2^(E-1) is exact.
// ---------------------------------------------------------------------------------------------
struct Bf16x2x4 {
    std::uint32_t r[4];
};

// bf16x2 multiplier for E8M0 byte e (1 <= e <= 254): 2^(e - 1) in both lanes.
__device__ __forceinline__ std::uint32_t b3_weight_scale2(std::uint32_t e) {
    const std::uint32_t h = (e + 126u) << 7;  // biased exponent of 2^(e - 127 + 126)
    return h | (h << 16);
}

__device__ __forceinline__ std::uint32_t mul_bf16x2(std::uint32_t a, std::uint32_t b) {
    std::uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ Bf16x2x4 decode_b3_raw(std::uint32_t w) {
    constexpr std::uint32_t kT = 0x81C081C0u;
    constexpr std::uint32_t kT2 = 0x00400040u;
    constexpr std::uint32_t kT1 = kT & ~kT2;
    Bf16x2x4 out;
    out.r[0] = rotl<18>(w) & kT;
    out.r[1] = rotl<22>(w) & kT;
    out.r[2] = rotl<28>(w) & kT;
    out.r[3] = lop3<kLutAndOr>(w >> 8, kT2, w & kT1);
    return out;
}

__device__ __forceinline__ Bf16x2x4 decode_b3(std::uint32_t w, std::uint32_t scale2) {
    Bf16x2x4 out = decode_b3_raw(w);
#pragma unroll
    for (int i = 0; i < 4; ++i) out.r[i] = mul_bf16x2(out.r[i], scale2);
    return out;
}

// bf16x2 multiplier for an activation UE8M0 byte e: 2^(e - 7) (placement gives e4m3 * 2^-120).
__device__ __forceinline__ std::uint32_t b3_act_scale2(std::uint32_t e) {
    const std::uint32_t h = (e + 120u) << 7;
    return h | (h << 16);
}

// Four E4M3 bytes -> two bf16x2 (bytes 0, 1 -> r.x lanes 0, 1; bytes 2, 3 -> r.y), times 2^(e - 127).
// PRMT sign-extends each byte to 16 bits; << 4 places sign at 15 and exponent/mantissa at 10..4.
__device__ __forceinline__ uint2 act_e4m3_to_bf16(std::uint32_t four, std::uint32_t scale2) {
    const std::uint32_t s01 = prmt(four, 0u, 0x9180u);
    const std::uint32_t s23 = prmt(four, 0u, 0xB3A2u);
    const std::uint32_t r0 = (s01 << 4) & 0x87F087F0u;
    const std::uint32_t r1 = (s23 << 4) & 0x87F087F0u;
    return make_uint2(mul_bf16x2(r0, scale2), mul_bf16x2(r1, scale2));
}

// ---------------------------------------------------------------------------------------------
// Scales and per-k32 promotion.
// ---------------------------------------------------------------------------------------------
// 2^(e - 127) as FP32 bits for an E8M0 / UE8M0 byte; e = 0 gives 2^-127 (subnormal).
__device__ __forceinline__ float e8m0_to_float(std::uint32_t e) {
    return __uint_as_float(e != 0 ? e << 23 : 0x00400000u);
}

// 2^k as FP32 for an unbiased exponent k in [-126, 127].
__device__ __forceinline__ float exp2_int(int k) {
    return __uint_as_float(static_cast<std::uint32_t>(k + 127) << 23);
}

// B1 segment scale sw * sx * 2^6 for E8M0 weight byte ew and UE8M0 activation byte ex (one IADD +
// one shift). Exact while ew + ex - 121 is in [1, 254] (the checkpoint and activations stay inside).
__device__ __forceinline__ float b1_segment_scale(std::uint32_t ew, std::uint32_t ex) {
    return __uint_as_float((ew + ex - 121u) << 23);
}

// B1 split form: weight part 2^(ew - 121) and activation part 2^(ex - 127); their product equals
// b1_segment_scale and is exact in FP32, so acc = fmaf(part * wscale, xscale, acc) rounds once like
// the reference's acc += part * sa * sb.
__device__ __forceinline__ float b1_weight_scale(std::uint32_t ew) {
    return __uint_as_float((ew + 6u) << 23);
}

// B2: decoded weights carry the group offset; the segment multiplier is sx only and the window's
// row scale 2^(rb - 127) (row_scale_index) is applied once per window: acc_total += acc_win * rs.
__device__ __forceinline__ float b2_row_scale(std::uint32_t rb) { return e8m0_to_float(rb); }

// acc[i] += part[i] * scale[i]: one FFMA per accumulator element. part comes from an MMA issued
// with scale-d = 0 for this k32 group.
template <int Count>
__device__ __forceinline__ void promote(float* acc, const float* part, const float* scale) {
#pragma unroll
    for (int i = 0; i < Count; ++i) acc[i] = fmaf(part[i], scale[i], acc[i]);
}

// Accumulator element e of an m64nN fragment sits at row frag_row(t, (e % 4) / 2) and column
// 8 * (e / 4) + 2 * (t % 4) + (e % 2). Column scale index for element e: (e / 4) * 2 + (e % 2).
__device__ __forceinline__ constexpr int acc_col_slot(int e) { return (e / 4) * 2 + (e % 2); }
__device__ __forceinline__ constexpr int acc_row_half(int e) { return (e % 4) / 2; }

// B1 promotion: acc += part * (sw[row] * 2^6) * sx[col]. wscale[2] = b1_weight_scale of row_lo/hi,
// xscale[N/4] = activation scales of the thread's columns (acc_col_slot order).
template <int N>
__device__ __forceinline__ void promote_b1(float* acc, const float* part, const float (&wscale)[2],
                                           const float* xscale) {
#pragma unroll
    for (int e = 0; e < N / 2; ++e) {
        acc[e] = fmaf(part[e] * wscale[acc_row_half(e)], xscale[acc_col_slot(e)], acc[e]);
    }
}

// B2 promotion: acc += part * sx[col].
template <int N>
__device__ __forceinline__ void promote_b2(float* acc, const float* part, const float* xscale) {
#pragma unroll
    for (int e = 0; e < N / 2; ++e) acc[e] = fmaf(part[e], xscale[acc_col_slot(e)], acc[e]);
}

// B2 window fold: total += win * row_scale[row], then win restarts.
template <int N>
__device__ __forceinline__ void fold_b2_window(float* total, const float* win, const float (&row_scale)[2]) {
#pragma unroll
    for (int e = 0; e < N / 2; ++e) total[e] = fmaf(win[e], row_scale[acc_row_half(e)], total[e]);
}

// Byte g (0..3) of an 8-byte metadata load for row half h (meta_index layout: [4 groups][2 rows]).
__device__ __forceinline__ std::uint32_t meta_byte(uint2 meta8, int g, int h) {
    const int idx = g * 2 + h;
    const std::uint32_t word = idx < 4 ? meta8.x : meta8.y;
    return (word >> (8 * (idx & 3))) & 0xFFu;
}

}  // namespace deepseek_v41::kernels::sm90a::moe::w4a8
