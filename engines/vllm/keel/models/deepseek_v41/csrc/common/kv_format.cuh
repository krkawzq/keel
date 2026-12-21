#pragma once

// Device-side planar NVFP4 B1 and MXFP8 SWA KV cache layout,
// quantization, and dequantization primitives for SM90a.

#include "common/macros.h"
#include "common/batch_context.h"

// --------------------------------------------------------------------------
// Planar NVFP4 B1 KV cache codec & row helpers
// --------------------------------------------------------------------------

// Long-range KV record (state::cache::Nvfp4Row512): logical quantization
// semantics and the physical packing that producers and the attention share.
//
// Logical value of channel d: e2m1(code[d]) * e4m3(scale[d / 16]).
// Physical packing (final): the data row is 64 32-bit words; channel d is
// slot d % 8 of word d / 8, and the bits of a slot follow word codec B1 (the
// E4M3-shaped layout the hardware converter reads, see codec::B1). Scale of
// group g is byte g of the scale row. place_code() / extract_code() /
// pack_word() / scale_byte() are the single definition: producers pack
// through them, the attention decodes with codec::decode_b1*, which reads
// the same bits.


#include <cstdint>
#include <cstring>

namespace deepseek_v41::kernels::sm90a::nvfp4_kv {

using Format = state::cache::Nvfp4Row512;
inline constexpr int kChannels = static_cast<int>(Format::kChannels);
inline constexpr int kGroup = static_cast<int>(Format::kScaleGroupSize);
inline constexpr int kGroups = static_cast<int>(Format::kScaleCount);
inline constexpr int kWords = static_cast<int>(Format::kDataBytes / 4);
inline constexpr float kE2m1Max = 6.0f;
// Floor of the group amax, so an all-zero group keeps a nonzero scale.
inline constexpr float kAmaxFloor = 6.0f / 512.0f;

// ---------------------------------------------------------------------------
// Word codecs of the fast decoders.
//
// A word holds eight codes in word slots 0..7. A codec fixes, for every slot,
// the bit of the sign and of the three magnitude bits (m = code bit 0, e0 =
// code bit 1, e1 = code bit 2). place()/extract()/pack() serve producers and
// references; decode() turns a word into four 32-bit registers, register r
// holding slot 2r in its low half and slot 2r + 1 in its high half. The
// decoded value is e2m1 x 2^kExponent, times the scale operand when the
// scaled form is used. Which channels share a word, and which slot each one
// takes, is the physical mapping's choice (all slots of a codec decode at the
// same cost).

namespace codec {

struct SlotBits {
    int sign;
    int e1;
    int e0;
    int m;
};

// Which pipe carries the shifts and merges. alu: SHF/LOP3 only. fma: the
// left shifts and the right-shift merges become IMAD / IMAD.HI on the FMA
// pipe, which the converters and the scale multiply leave idle.
enum class Mix { alu, fma };

template <class Codec>
HOST_DEVICE constexpr std::uint32_t place(std::uint8_t code, int slot) {
    const SlotBits b = Codec::slot_bits(slot);
    return static_cast<std::uint32_t>(code & 1) << b.m | static_cast<std::uint32_t>(code >> 1 & 1) << b.e0 |
           static_cast<std::uint32_t>(code >> 2 & 1) << b.e1 | static_cast<std::uint32_t>(code >> 3 & 1) << b.sign;
}

template <class Codec>
HOST_DEVICE constexpr std::uint8_t extract(std::uint32_t word, int slot) {
    const SlotBits b = Codec::slot_bits(slot);
    return static_cast<std::uint8_t>((word >> b.m & 1) | (word >> b.e0 & 1) << 1 | (word >> b.e1 & 1) << 2 |
                                     (word >> b.sign & 1) << 3);
}

// codes[s] goes to slot s.
template <class Codec>
HOST_DEVICE constexpr std::uint32_t pack(const std::uint8_t* codes) {
    std::uint32_t word = 0;
    for (int s = 0; s < 8; ++s) word |= place<Codec>(codes[s], s);
    return word;
}

// B1: E4M3-shaped codes for cvt.rn.f16x2.e4m3x2, value x 2^-6. Byte-local:
// byte j holds slot j (sign 7, magnitude 4..2, already an E4M3 encoding) and
// slot 4 + j (sign 5, e1 6, e0 1, m 0). Five integer ops per word:
// r0 = w & 0x9c9c9c9c
// r1 = ((w << 2) & 0x8c8c8c8c) | ((w >> 2) & 0x10101010)
// then the four converters read r0.lo, r0.hi, r1.lo, r1.hi.
struct B1 {
    static constexpr int kExponent = -6;
    HOST_DEVICE static constexpr SlotBits slot_bits(int slot) {
        const int j = slot & 3;
        return slot < 4 ? SlotBits{8 * j + 7, 8 * j + 4, 8 * j + 3, 8 * j + 2}
                        : SlotBits{8 * j + 5, 8 * j + 6, 8 * j + 1, 8 * j + 0};
    }
};

// B2: FP16 bit patterns built directly, value x 2^-14 (sign 15, magnitude
// 11..9 of each half). Ten integer ops per word:
// r0 = (w << 9) & 0x8e008e00 r1 = (w << 6) & 0x8e008e00
// r2 = (w & 0x08000800) | ((w << 2) & 0x86008600)
// r3 = (w & 0x84008400) | ((w >> 3) & 0x0a000a00)
struct B2 {
    static constexpr int kExponent = -14;
    HOST_DEVICE static constexpr SlotBits slot_bits(int slot) {
        constexpr SlotBits t[8] = {{6, 2, 1, 0},     {22, 18, 17, 16}, {9, 5, 4, 3},     {25, 21, 20, 19},
                                   {13, 11, 8, 7},   {29, 27, 24, 23}, {15, 14, 10, 12}, {31, 30, 26, 28}};
        return t[slot];
    }
};

// B3: prmt table lookups straight to BF16, value x 1. Slot s < 4 keeps its
// magnitude in nibble s and its sign at bit 8s + 7; slot 4 + k keeps its
// magnitude in nibble 4 + k and its sign at bit 8k + 3. Thirteen integer ops.
struct B3 {
    static constexpr int kExponent = 0;
    HOST_DEVICE static constexpr SlotBits slot_bits(int slot) {
        const int k = slot & 3;
        const int n = 4 * slot;
        return SlotBits{slot < 4 ? 8 * k + 7 : 8 * k + 3, n + 2, n + 1, n};
    }
};

// B4: BF16 bit patterns built directly, value x 2^-126 (sign 15, magnitude
// 8..6 of each half; the 0.5 code is a BF16 subnormal, which HMUL2.BF16
// handles exactly). Nine integer ops per word (rotations):
// r0 = rotr(w, 2) & 0x81c081c0 r1 = rotr(w, 6) & 0x81c081c0
// r2 = (w & 0x80c080c0) | (rotr(w, 8) & 0x01000100)
// r3 = rotr(w, 12) & 0x81c081c0
struct B4 {
    static constexpr int kExponent = -126;
    HOST_DEVICE static constexpr SlotBits slot_bits(int slot) {
        constexpr SlotBits t[8] = {{17, 10, 9, 8}, {1, 26, 25, 24},  {21, 14, 13, 12}, {5, 30, 29, 28},
                                   {15, 16, 7, 6}, {31, 0, 23, 22},  {27, 20, 19, 18}, {11, 4, 3, 2}};
        return t[slot];
    }
};

#ifdef __CUDACC__

__device__ __forceinline__ std::uint32_t rotl(std::uint32_t x, int n) {
    std::uint32_t r;
    asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(x), "r"(n));
    return r;
}

__device__ __forceinline__ std::uint32_t rotr(std::uint32_t x, int n) {
    std::uint32_t r;
    asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(x), "r"(n));
    return r;
}

// a * b + c, low word (IMAD on the FMA pipe).
__device__ __forceinline__ std::uint32_t mad_lo(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    std::uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// high word of a * b, plus c (IMAD.HI): a right shift merged into c.
__device__ __forceinline__ std::uint32_t mad_hi(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    std::uint32_t r;
    asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ std::uint32_t prmt(std::uint32_t a, std::uint32_t b, std::uint32_t selector) {
    std::uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(selector));
    return r;
}

// Two E4M3 (or E5M2) bytes in the low / high half of x to f16x2; F2FP reads
// the high half directly.
__device__ __forceinline__ std::uint32_t cvt_e4m3x2_lo(std::uint32_t x) {
    std::uint32_t r;
    asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l;}" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ std::uint32_t cvt_e4m3x2_hi(std::uint32_t x) {
    std::uint32_t r;
    asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h;}" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ std::uint32_t hmul2(std::uint32_t a, std::uint32_t b) {
    std::uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ std::uint32_t bmul2(std::uint32_t a, std::uint32_t b) {
    std::uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// Broadcast the low or high half of a 16-bit pair; inside a multiply ptxas
// folds these into the .H0_H0 / .H1_H1 operand selectors (no instruction).
__device__ __forceinline__ std::uint32_t low_half2(std::uint32_t x) {
    std::uint32_t r;
    asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {l, l};}" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ std::uint32_t high_half2(std::uint32_t x) {
    std::uint32_t r;
    asm("{.reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {h, h};}" : "=r"(r) : "r"(x));
    return r;
}

template <Mix M = Mix::fma>
__device__ __forceinline__ void decode_b1(std::uint32_t w, std::uint32_t (&out)[4]) {
    const std::uint32_t r0 = w & 0x9c9c9c9cu;
    std::uint32_t r1;
    if constexpr (M == Mix::alu) {
        r1 = (rotl(w, 2) & 0x8c8c8c8cu) | (rotr(w, 2) & 0x10101010u);
    } else {
        r1 = mad_lo(w & 0x23232323u, 4u, mad_hi(w & 0x40404040u, 1u << 30, 0u));
    }
    out[0] = cvt_e4m3x2_lo(r0);
    out[1] = cvt_e4m3x2_hi(r0);
    out[2] = cvt_e4m3x2_lo(r1);
    out[3] = cvt_e4m3x2_hi(r1);
}

// Two words decoded into key-interleaved registers for MN-direction
// fragments: out[s] = (slot s of word a, slot s of word b). The byte
// interleave happens before the converters, one prmt per two registers.
template <Mix M = Mix::fma>
__device__ __forceinline__ void decode_b1_pair(std::uint32_t a, std::uint32_t b, std::uint32_t (&out)[8]) {
    const std::uint32_t a0 = a & 0x9c9c9c9cu, b0 = b & 0x9c9c9c9cu;
    std::uint32_t a1, b1;
    if constexpr (M == Mix::alu) {
        a1 = (rotl(a, 2) & 0x8c8c8c8cu) | (rotr(a, 2) & 0x10101010u);
        b1 = (rotl(b, 2) & 0x8c8c8c8cu) | (rotr(b, 2) & 0x10101010u);
    } else {
        a1 = mad_lo(a & 0x23232323u, 4u, mad_hi(a & 0x40404040u, 1u << 30, 0u));
        b1 = mad_lo(b & 0x23232323u, 4u, mad_hi(b & 0x40404040u, 1u << 30, 0u));
    }
    const std::uint32_t x0 = prmt(a0, b0, 0x5140), x1 = prmt(a0, b0, 0x7362);
    const std::uint32_t x2 = prmt(a1, b1, 0x5140), x3 = prmt(a1, b1, 0x7362);
    out[0] = cvt_e4m3x2_lo(x0);
    out[1] = cvt_e4m3x2_hi(x0);
    out[2] = cvt_e4m3x2_lo(x1);
    out[3] = cvt_e4m3x2_hi(x1);
    out[4] = cvt_e4m3x2_lo(x2);
    out[5] = cvt_e4m3x2_hi(x2);
    out[6] = cvt_e4m3x2_lo(x3);
    out[7] = cvt_e4m3x2_hi(x3);
}

template <Mix M = Mix::fma>
__device__ __forceinline__ void decode_b2(std::uint32_t w, std::uint32_t (&out)[4]) {
    if constexpr (M == Mix::alu) {
        out[0] = rotl(w, 9) & 0x8e008e00u;
        out[1] = rotl(w, 6) & 0x8e008e00u;
        out[2] = (w & 0x08000800u) | (rotl(w, 2) & 0x86008600u);
        out[3] = (w & 0x84008400u) | (rotr(w, 3) & 0x0a000a00u);
    } else {
        out[0] = mad_lo(w & 0x00470047u, 1u << 9, 0u);
        out[1] = mad_lo(w & 0x02380238u, 1u << 6, 0u);
        out[2] = mad_lo(w & 0x21802180u, 1u << 2, w & 0x08000800u);
        out[3] = mad_hi(w & 0x50005000u, 1u << 29, w & 0x84008400u);
    }
}

// B3 tables: BF16 of the eight magnitudes, low bytes and high bytes.
inline constexpr std::uint32_t kB3Low0 = 0xc0800000u, kB3Low1 = 0xc0804000u;
inline constexpr std::uint32_t kB3High0 = 0x3f3f3f00u, kB3High1 = 0x40404040u;

__device__ __forceinline__ void decode_b3(std::uint32_t w, std::uint32_t (&out)[4]) {
    const std::uint32_t sel = w & 0x77777777u;
    const std::uint32_t sel_hi = sel >> 16;
    const std::uint32_t lo0 = prmt(kB3Low0, kB3Low1, sel);
    const std::uint32_t hi0 = prmt(kB3High0, kB3High1, sel) | (w & 0x80808080u);
    const std::uint32_t lo1 = prmt(kB3Low0, kB3Low1, sel_hi);
    const std::uint32_t hi1 = prmt(kB3High0, kB3High1, sel_hi) | ((w << 4) & 0x80808080u);
    out[0] = prmt(lo0, hi0, 0x5140);
    out[1] = prmt(lo0, hi0, 0x7362);
    out[2] = prmt(lo1, hi1, 0x5140);
    out[3] = prmt(lo1, hi1, 0x7362);
}

__device__ __forceinline__ void decode_b4(std::uint32_t w, std::uint32_t (&out)[4]) {
    out[0] = rotr(w, 2) & 0x81c081c0u;
    out[1] = rotr(w, 6) & 0x81c081c0u;
    out[2] = (w & 0x80c080c0u) | (rotr(w, 8) & 0x01000100u);
    out[3] = rotr(w, 12) & 0x81c081c0u;
}

// ---- scales ---------------------------------------------------------------
// Two E4M3 scale bytes (low 16 bits of x) to an exact f16x2.
__device__ __forceinline__ std::uint32_t scale_pair_f16(std::uint32_t x) { return cvt_e4m3x2_lo(x); }

// f16x2 of two positive normal scales to bf16x2 of scale x 2^extra_exponent
// (exact: an E4M3 scale has at most three mantissa bits). Nonzero scales only.
template <int ExtraExponent>
__device__ __forceinline__ std::uint32_t f16x2_scale_to_bf16x2(std::uint32_t h) {
    static_assert(ExtraExponent >= 0 && ExtraExponent <= 119);
    constexpr std::uint32_t bias = static_cast<std::uint32_t>(112 + ExtraExponent) << 7;
    return ((h >> 3) & 0x0fff0fffu) + (bias | bias << 16);
}

// Scaled decodes: registers 0, 1 take scale01 and registers 2, 3 scale23 (each
// an f16x2 / bf16x2; pass the same value for a one-scale word, or
// low_half2 / high_half2 of a scale pair).
// B1: e2m1 x s x 2^-6 with s = f16 E4M3 scale (exact, at least 2^-16).
// B2: e2m1 x s x 2^-14 (exact, the finest step 2^-24 is an FP16 subnormal).
// B3: e2m1 x s with s = bf16 scale (f16x2_scale_to_bf16x2<0>).
// B4: e2m1 x s x 2^-7 with the operand s x 2^119 (f16x2_scale_to_bf16x2<119>).
template <Mix M = Mix::fma>
__device__ __forceinline__ void decode_b1(std::uint32_t w, std::uint32_t scale01, std::uint32_t scale23,
                                          std::uint32_t (&out)[4]) {
    decode_b1<M>(w, out);
    out[0] = hmul2(out[0], scale01);
    out[1] = hmul2(out[1], scale01);
    out[2] = hmul2(out[2], scale23);
    out[3] = hmul2(out[3], scale23);
}

template <Mix M = Mix::fma>
__device__ __forceinline__ void decode_b2(std::uint32_t w, std::uint32_t scale01, std::uint32_t scale23,
                                          std::uint32_t (&out)[4]) {
    decode_b2<M>(w, out);
    out[0] = hmul2(out[0], scale01);
    out[1] = hmul2(out[1], scale01);
    out[2] = hmul2(out[2], scale23);
    out[3] = hmul2(out[3], scale23);
}

__device__ __forceinline__ void decode_b3(std::uint32_t w, std::uint32_t scale01, std::uint32_t scale23,
                                          std::uint32_t (&out)[4]) {
    decode_b3(w, out);
    out[0] = bmul2(out[0], scale01);
    out[1] = bmul2(out[1], scale01);
    out[2] = bmul2(out[2], scale23);
    out[3] = bmul2(out[3], scale23);
}

__device__ __forceinline__ void decode_b4(std::uint32_t w, std::uint32_t scale01, std::uint32_t scale23,
                                          std::uint32_t (&out)[4]) {
    decode_b4(w, out);
    out[0] = bmul2(out[0], scale01);
    out[1] = bmul2(out[1], scale01);
    out[2] = bmul2(out[2], scale23);
    out[3] = bmul2(out[3], scale23);
}

// Pair form for B1 with one scale per word: scale_ab holds the f16 scale of
// word a in its low half and of word b in its high half, matching the halves
// of every out[s].
template <Mix M = Mix::fma>
__device__ __forceinline__ void decode_b1_pair(std::uint32_t a, std::uint32_t b, std::uint32_t scale_ab,
                                               std::uint32_t (&out)[8]) {
    decode_b1_pair<M>(a, b, out);
    #pragma unroll
    for (int s = 0; s < 8; ++s) out[s] = hmul2(out[s], scale_ab);
}

#endif  // __CUDACC__

}  // namespace codec

// ---------------------------------------------------------------------------
// Physical mapping.

using PhysicalCodec = codec::B1;

HOST_DEVICE constexpr int physical_word(int channel) { return channel / 8; }
HOST_DEVICE constexpr int physical_slot(int channel) { return channel % 8; }
HOST_DEVICE constexpr int scale_byte(int group) { return group; }

// code: bit 3 sign, bits 2..0 magnitude index into {0, .5, 1, 1.5, 2, 3, 4, 6}.
HOST_DEVICE constexpr std::uint32_t place_code(std::uint8_t code, int channel) {
    return codec::place<PhysicalCodec>(code, physical_slot(channel));
}

HOST_DEVICE constexpr std::uint8_t extract_code(std::uint32_t word, int channel) {
    return codec::extract<PhysicalCodec>(word, physical_slot(channel));
}

// The word at physical index w, from codes in logical channel order.
HOST_DEVICE inline std::uint32_t pack_word(const std::uint8_t* codes, int w) {
    std::uint32_t word = 0;
    for (int d = 0; d < kChannels; ++d) {
        if (physical_word(d) == w) word |= place_code(codes[d], d);
    }
    return word;
}

// ---------------------------------------------------------------------------
// Logical codec (exact; used by producers' epilogues and by references).

HOST_DEVICE constexpr float e2m1_value(std::uint8_t code) {
    constexpr float kMagnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float m = kMagnitude[code & 7];
    return (code & 8) ? -m : m;
}

HOST_DEVICE inline float e4m3_value(std::uint8_t bits) {
    const int sign = bits >> 7;
    const int exponent = (bits >> 3) & 0xf;
    const int mantissa = bits & 7;
    float v;
    if (exponent == 0) {
        v = static_cast<float>(mantissa) * (1.0f / 512.0f);  // 2^-6 * m / 8
    } else {
        std::uint32_t f = static_cast<std::uint32_t>(exponent - 7 + 127) << 23 |
                          static_cast<std::uint32_t>(mantissa) << 20;
        std::memcpy(&v, &f, sizeof v);
    }
    return sign ? -v : v;
}

// Round-to-nearest-even E4M3 of a nonnegative finite float, saturating at 448.
HOST_DEVICE inline std::uint8_t e4m3_rn_positive(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= 464.0f) return 0x7e;  // 448: at or past the midpoint to the next binade saturates.
    std::uint32_t f;
    std::memcpy(&f, &x, sizeof f);
    int exponent = static_cast<int>(f >> 23) - 127;
    if (exponent < -6) {
        // Subnormal grid: multiples of 2^-9.
        const float scaled = x * 512.0f;  // exact
        float r = static_cast<float>(static_cast<int>(scaled));
        const float frac = scaled - r;
        if (frac > 0.5f || (frac == 0.5f && (static_cast<int>(r) & 1))) r += 1.0f;
        const int m = static_cast<int>(r);
        return static_cast<std::uint8_t>(m == 8 ? (1 << 3) : m);
    }
    const std::uint32_t mantissa = f & 0x7fffff;
    std::uint32_t top = mantissa >> 20;
    const std::uint32_t rest = mantissa & 0xfffff;
    if (rest > 0x80000 || (rest == 0x80000 && (top & 1))) ++top;
    if (top == 8) {
        top = 0;
        ++exponent;
    }
    if (exponent > 8 || (exponent == 8 && top > 6)) return 0x7e;
    return static_cast<std::uint8_t>((exponent + 7) << 3 | top);
}

// Round-to-nearest-even E2M1 code of y already clamped to [-6, 6]. Zero
// magnitudes take the positive sign.
HOST_DEVICE inline std::uint8_t e2m1_rn(float y) {
    const float a = y < 0.0f ? -y : y;
    std::uint8_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return static_cast<std::uint8_t>((y < 0.0f && m != 0) ? (8 | m) : m);
}

// One group of 16 values (the BF16 latent widened to float), as
// fp4_act_quant(x, 16, scale_dtype=float8_e4m3fn) quantizes it.
HOST_DEVICE inline std::uint8_t quantize_group(const float* x, std::uint8_t* codes) {
    float amax = kAmaxFloor;
    for (int i = 0; i < kGroup; ++i) {
        const float a = x[i] < 0.0f ? -x[i] : x[i];
        amax = a > amax ? a : amax;
    }
    const std::uint8_t scale = e4m3_rn_positive(amax / kE2m1Max);
    const float s = e4m3_value(scale);
    for (int i = 0; i < kGroup; ++i) {
        float y = x[i] / s;
        y = y > kE2m1Max ? kE2m1Max : (y < -kE2m1Max ? -kE2m1Max : y);
        codes[i] = e2m1_rn(y);
    }
    return scale;
}

// Packs a full row of 512 values into the physical record.
HOST_DEVICE inline void encode_row(const float* x, std::uint8_t* data, std::uint8_t* scales) {
    std::uint8_t codes[kChannels];
    for (int g = 0; g < kGroups; ++g) scales[scale_byte(g)] = quantize_group(x + g * kGroup, codes + g * kGroup);
    for (int w = 0; w < kWords; ++w) {
        const std::uint32_t word = pack_word(codes, w);
        std::memcpy(data + 4 * w, &word, 4);
    }
}

// Logical value of one channel, read through the physical mapping.
HOST_DEVICE inline float decode_channel(const std::uint8_t* data, const std::uint8_t* scales, int channel) {
    std::uint32_t word;
    std::memcpy(&word, data + 4 * physical_word(channel), 4);
    return e2m1_value(extract_code(word, channel)) * e4m3_value(scales[scale_byte(channel / kGroup)]);
}



}  // namespace deepseek_v41::kernels::sm90a::nvfp4_kv

// --------------------------------------------------------------------------
// Planar MXFP8 SWA KV cache codec & row helpers
// --------------------------------------------------------------------------

// SWA record (state::cache::Mxfp8Row512) fast decoders: channel c is data
// byte c (E4M3), scaled by the UE8M0 byte c / 32 (2^(e8 - 127)).
//
// Register forms. decode_*(word) takes four consecutive channels (one 32-bit
// data word) and returns out[0] = channels (0, 1), out[1] = channels (2, 3),
// low half first. decode_*_pair(a, b) takes the same word of two records and
// returns out[c] = (channel c of a, channel c of b), the MN-direction (V^T)
// fragment shape.
//
// FP16 (A2): cvt.rn.f16x2.e4m3x2 is exact; the product with 2^x is exact in
// FP16 for x in [kF16ExactMin, kF16ExactMax] whatever the E4M3 value (finest
// step 2^-9 * 2^x must stay >= 2^-24, 448 * 2^x <= 65504).
// BF16 (A1): no converter exists on sm_90a; the E4M3 bits shifted into a BF16
// pattern read as value x 2^-120 (E4M3 subnormals become BF16 subnormals,
// which HMUL2.BF16 handles exactly), and the scale operand 2^(x + 120)
// restores value x 2^x exactly for every e8 <= 134.


#include <cmath>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a::mxfp8_swa {

using Format = state::cache::Mxfp8Row512;
inline constexpr int kChannels = static_cast<int>(Format::kChannels);
inline constexpr int kGroup = static_cast<int>(Format::kScaleGroupSize);
inline constexpr int kF16ExactMin = -15;
inline constexpr int kF16ExactMax = 7;
inline constexpr int kBf16Exponent = -120;

HOST_DEVICE inline float scale_value(std::uint8_t e8) { return std::ldexp(1.0f, static_cast<int>(e8) - 127); }

HOST_DEVICE inline float value(std::uint8_t e4m3, std::uint8_t e8) {
    return nvfp4_kv::e4m3_value(e4m3) * scale_value(e8);
}

#ifdef __CUDACC__

using nvfp4_kv::codec::Mix;
using nvfp4_kv::codec::cvt_e4m3x2_hi;
using nvfp4_kv::codec::cvt_e4m3x2_lo;
using nvfp4_kv::codec::mad_lo;
using nvfp4_kv::codec::prmt;
using nvfp4_kv::codec::rotl;

// ---- FP16 -----------------------------------------------------------------

__device__ __forceinline__ void decode_f16(std::uint32_t w, std::uint32_t (&out)[2]) {
    out[0] = cvt_e4m3x2_lo(w);
    out[1] = cvt_e4m3x2_hi(w);
}

__device__ __forceinline__ void decode_f16_pair(std::uint32_t a, std::uint32_t b, std::uint32_t (&out)[4]) {
    const std::uint32_t x0 = prmt(a, b, 0x5140), x1 = prmt(a, b, 0x7362);
    out[0] = cvt_e4m3x2_lo(x0);
    out[1] = cvt_e4m3x2_hi(x0);
    out[2] = cvt_e4m3x2_lo(x1);
    out[3] = cvt_e4m3x2_hi(x1);
}

// FP16 bits of 2^(e8 - 127): normal for e8 >= 113, subnormal down to e8 = 103,
// zero below, infinity above 142.
__device__ __forceinline__ std::uint32_t scale_f16(std::uint32_t e8) {
    if (e8 >= 113u) return e8 >= 143u ? 0x7c00u : (e8 - 112u) << 10;
    return e8 >= 103u ? 1u << (e8 - 103u) : 0u;
}

// Both halves 2^(e8 - 127), normal range (e8 in [113, 142]): one IMAD.
__device__ __forceinline__ std::uint32_t scale_f16x2_normal(std::uint32_t e8) {
    return mad_lo(e8, 0x04000400u, 0u - 112u * 0x04000400u);
}

__device__ __forceinline__ std::uint32_t scale_f16x2(std::uint32_t e8) { return scale_f16(e8) * 0x00010001u; }

__device__ __forceinline__ std::uint32_t scale_f16x2(std::uint32_t e8_lo, std::uint32_t e8_hi) {
    return scale_f16(e8_lo) | scale_f16(e8_hi) << 16;
}

__device__ __forceinline__ void decode_f16(std::uint32_t w, std::uint32_t scale, std::uint32_t (&out)[2]) {
    decode_f16(w, out);
    out[0] = nvfp4_kv::codec::hmul2(out[0], scale);
    out[1] = nvfp4_kv::codec::hmul2(out[1], scale);
}

// ---- BF16 -----------------------------------------------------------------

// prmt places byte i in the low byte of a half and its sign replicated in the
// high byte; << 4 moves exponent and mantissa to BF16 bits 10..4 and keeps a
// sign copy at bit 15; the mask clears the rest.
template <Mix M>
__device__ __forceinline__ std::uint32_t bf16_from_prmt(std::uint32_t y) {
    const std::uint32_t shifted = M == Mix::alu ? rotl(y, 4) : mad_lo(y, 16u, 0u);
    return shifted & 0x87f087f0u;
}

template <Mix M = Mix::alu>
__device__ __forceinline__ void decode_bf16(std::uint32_t w, std::uint32_t (&out)[2]) {
    out[0] = bf16_from_prmt<M>(prmt(w, 0u, 0x9180));
    out[1] = bf16_from_prmt<M>(prmt(w, 0u, 0xb3a2));
}

template <Mix M = Mix::alu>
__device__ __forceinline__ void decode_bf16_pair(std::uint32_t a, std::uint32_t b, std::uint32_t (&out)[4]) {
    out[0] = bf16_from_prmt<M>(prmt(a, b, 0xc480));
    out[1] = bf16_from_prmt<M>(prmt(a, b, 0xd591));
    out[2] = bf16_from_prmt<M>(prmt(a, b, 0xe6a2));
    out[3] = bf16_from_prmt<M>(prmt(a, b, 0xf7b3));
}

// Both halves 2^(e8 - 7): with the 2^-120 of decode_bf16 the product is
// value x 2^(e8 - 127). Valid for e8 <= 134.
__device__ __forceinline__ std::uint32_t scale_bf16x2(std::uint32_t e8) {
    return mad_lo(e8, 0x00800080u, 120u * 0x00800080u);
}

__device__ __forceinline__ std::uint32_t scale_bf16x2(std::uint32_t e8_lo, std::uint32_t e8_hi) {
    return (e8_lo + 120u) << 7 | (e8_hi + 120u) << 23;
}

template <Mix M = Mix::alu>
__device__ __forceinline__ void decode_bf16(std::uint32_t w, std::uint32_t scale, std::uint32_t (&out)[2]) {
    decode_bf16<M>(w, out);
    out[0] = nvfp4_kv::codec::bmul2(out[0], scale);
    out[1] = nvfp4_kv::codec::bmul2(out[1], scale);
}

#endif  // __CUDACC__

}  // namespace deepseek_v41::kernels::sm90a::mxfp8_swa
