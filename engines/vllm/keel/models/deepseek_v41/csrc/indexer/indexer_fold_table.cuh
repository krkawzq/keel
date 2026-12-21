#pragma once

// Shared 14-entry MXFP4 E2M1 -> E4M3FN subnormal-rounded fold table used by both
// Stage-2 WGMMA scoring and strict Page-Envelope construction so page pruning
// bounds match Stage-2 dequantization bit-for-bit.

#include <cstdint>

namespace keel_deepseek_v41::indexer {

__device__ __forceinline__ std::uint32_t fold_prmt_b32(std::uint32_t a, std::uint32_t b, std::uint32_t sel) {
    std::uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// E4M3 lookup table for E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6} * 2^-diff.
// Exact through diff = 8, round-to-nearest-even E4M3FN subnormals through diff = 12,
// and flush-to-zero at diff >= 13 (slot 13 also handles zero-padded scale sg == 0).
struct FoldTable {
    std::uint32_t lo[14];
    std::uint32_t hi[14];
};

__host__ __device__ constexpr FoldTable make_fold_table() {
    FoldTable t{};
    for (int i = 0; i <= 5; ++i) {
        t.lo[i] = 0x3C383000u - static_cast<std::uint32_t>(i) * 0x08080800u;
        t.hi[i] = 0x4C484440u - static_cast<std::uint32_t>(i) * 0x08080808u;
    }
    t.lo[6] = 0x0C080400u;
    t.hi[6] = 0x1C181410u;
    t.lo[7] = 0x06040200u;
    t.hi[7] = 0x14100C08u;
    t.lo[8] = 0x03020100u;
    t.hi[8] = 0x0C080604u;
    t.lo[9] = 0x02010000u;
    t.hi[9] = 0x06040302u;
    t.lo[10] = 0x01000000u;
    t.hi[10] = 0x03020201u;
    t.lo[11] = 0x00000000u;
    t.hi[11] = 0x02010100u;
    t.lo[12] = 0x00000000u;
    t.hi[12] = 0x01000000u;
    t.lo[13] = 0u;
    t.hi[13] = 0u;
    return t;
}

// Converts the low 4 E2M1 nibbles of `nibbles` into 4 packed E4M3 bytes using prmt.
// Bit 3 of each nibble drives prmt sign-replication on 0x80 bytes to reconstruct bit 7.
__device__ __forceinline__ std::uint32_t fold_e4m3(std::uint32_t nibbles, std::uint32_t lut_lo,
                                                   std::uint32_t lut_hi) {
    const std::uint32_t magnitude = fold_prmt_b32(lut_lo, lut_hi, nibbles & 0x7777u);
    const std::uint32_t sign = fold_prmt_b32(0x80808080u, 0x80808080u, nibbles);
    return magnitude | ((sign << 7) & 0x80808080u);
}

}  // namespace keel_deepseek_v41::indexer
