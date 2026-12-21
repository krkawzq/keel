#pragma once

// W4A8 packed-weight layout shared by the device decoders (w4a8.cuh) and the host packer.
// Plain C++17, usable from host and device code.
//
// A packed matrix is a list of 64-row tiles (one wgmma M = 64 per warpgroup) over a K window of
// G k32 groups. Within a tile every thread of the consuming warpgroup owns two rows,
// row_lo = 16 * warp + lane / 4, row_hi = row_lo + 8,
// and for each k32 group one 32-bit word per row holding that row's 8 E2M1 codes for the k
// positions of the thread's MMA fragment (fragment slots, see *_slot_k below). The bit placement
// inside the word depends on the path (B1, B2, B3) and is fixed by the decoder in w4a8.cuh.
//
// Word order inside a tile: k32 groups are taken in pairs ("chunks"); for chunk c every thread
// stores 16 contiguous bytes {g=2c row_lo, g=2c row_hi, g=2c+1 row_lo, g=2c+1 row_hi}, threads in
// order 0..127, so a warpgroup loads a chunk with one coalesced 16-byte access per thread
// (2 KiB). An odd trailing group is stored as 8 bytes per thread {row_lo, row_hi}.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define DEEPSEEK_V41_W4A8_HD __host__ __device__ __forceinline__
#else
#define DEEPSEEK_V41_W4A8_HD inline
#endif

namespace deepseek_v41::kernels::sm90a::moe::w4a8 {

enum class Path : std::uint8_t {
    b1,  // shifted placement: E2M1 -> E4M3 bits (value x 2^-6), FP8 RS-WGMMA, per-k32 promotion by sw*sx
    b2,  // group exponent folded into E4M3 via a per-(row, group) PRMT table, per-k32 promotion by sx
    b3,  // exact BF16: E2M1 x E8M0 -> BF16, BF16 RS-WGMMA over the whole K, no promotion
};

inline constexpr int kTileRows = 64;
inline constexpr int kWarpgroupThreads = 128;
inline constexpr int kGroupK = 32;
inline constexpr int kWordsPerGroupTile = kTileRows * kGroupK / 8;  // 256 words = 1 KiB per (tile, k32)

// Rows owned by thread t (0..127) of the warpgroup inside a 64-row tile; h = 0 (lo) or 1 (hi).
DEEPSEEK_V41_W4A8_HD constexpr int frag_row(int thread, int h) {
    return (thread / 32) * 16 + (thread % 32) / 4 + 8 * h;
}

// FP8 m64nNk32 A fragment (registers a0..a3, 4 E4M3 each): a0 = row_lo k 4q..4q+3, a1 = row_hi same k,
// a2 = row_lo k 16+4q.., a3 = row_hi. q = lane % 4. Word slot s (0..7) of a row -> k offset in the group:
// slots 0..3 -> bytes 0..3 of the "lo" register (a0 / a1), slots 4..7 -> bytes 0..3 of "hi" (a2 / a3).
DEEPSEEK_V41_W4A8_HD constexpr int fp8_slot_k(int slot, int quad) {
    return (slot < 4 ? 0 : 16) + 4 * quad + (slot & 3);
}

// BF16 m64nNk16 A fragment: a0 = row_lo k 2q,2q+1; a1 = row_hi; a2 = row_lo k 8+2q,..; a3 = row_hi.
// A k32 group is two k16 MMAs. Word slot s -> decoded register p = s / 2 (lane s % 2), k offset
// 8p + 2q + (s % 2): registers p = 0, 1 feed MMA k 0..15 (as a0/a2 or a1/a3), p = 2, 3 feed k 16..31.
DEEPSEEK_V41_W4A8_HD constexpr int bf16_slot_k(int slot, int quad) {
    return 8 * (slot >> 1) + 2 * quad + (slot & 1);
}

DEEPSEEK_V41_W4A8_HD constexpr int slot_k(Path path, int slot, int quad) {
    return path == Path::b3 ? bf16_slot_k(slot, quad) : fp8_slot_k(slot, quad);
}

// Word index (uint32 units) of (tile, group g in [0, G), thread, h).
DEEPSEEK_V41_W4A8_HD constexpr std::size_t word_index(int tile, int g, int groups, int thread, int h) {
    const std::size_t base = static_cast<std::size_t>(tile) * groups * kWordsPerGroupTile +
                             static_cast<std::size_t>(g / 2) * 2 * kWordsPerGroupTile;
    const bool single = (g / 2) * 2 + 1 == groups;  // odd trailing group
    return base + (single ? static_cast<std::size_t>(thread) * 2 + h
                          : static_cast<std::size_t>(thread) * 4 + (g & 1) * 2 + h);
}

DEEPSEEK_V41_W4A8_HD constexpr std::size_t tile_words(int groups) {
    return static_cast<std::size_t>(groups) * kWordsPerGroupTile;
}

// Per-(row, group) byte metadata (B1/B3: the E8M0 scale; B2: the table code, or the E8M0 scale in a
// fallback window). Layout per tile: [ceil(G/4)][32 row pairs (warp, lane/4)][4 groups][2 rows], so a
// thread loads 8 bytes = 4 groups x {row_lo, row_hi} with one access (4 lanes share it).
DEEPSEEK_V41_W4A8_HD constexpr int meta_chunks(int groups) { return (groups + 3) / 4; }

DEEPSEEK_V41_W4A8_HD constexpr std::size_t meta_tile_bytes(int groups) {
    return static_cast<std::size_t>(meta_chunks(groups)) * 256;
}

DEEPSEEK_V41_W4A8_HD constexpr std::size_t meta_index(int tile, int g, int groups, int thread, int h) {
    const int pair = (thread / 32) * 8 + (thread % 32) / 4;
    return static_cast<std::size_t>(tile) * meta_tile_bytes(groups) + static_cast<std::size_t>(g / 4) * 256 +
           pair * 8 + (g & 3) * 2 + h;
}

// B2 per-(tile, window) row scale bytes: [tile][window][32 row pairs][2 rows]; value 2^(byte - 127).
DEEPSEEK_V41_W4A8_HD constexpr std::size_t row_scale_index(int tile, int window, int windows, int thread, int h) {
    const int pair = (thread / 32) * 8 + (thread % 32) / 4;
    return (static_cast<std::size_t>(tile) * windows + window) * 64 + pair * 2 + h;
}

// ---------------------------------------------------------------------------------------------
// Bit placement of the 8 codes of a word. For slot s the E2M1 code (sign, e1, e0, m) = bits
// (3, 2, 1, 0) of the nibble is stored at word bit positions {sign, e1, e0, m}.
// ---------------------------------------------------------------------------------------------
struct CodeBits {
    std::uint8_t sign, e1, e0, m;
};

// B1: lo = w & 0x9C9C9C9C; x = w & 0x63636363; hi = lop3(x << 2, x >> 2, 0xCCCCCCCC, c ? a : b & ~a).
// slot j < 4 sits at E4M3 position (7, 4, 3, 2) of byte j; slot 4 + j at bits (5, 6, 1, 0) of byte j.
// B2 (PRMT table): slot i has its magnitude in nibble i (bits 4i, 4i+1, 4i+2 = m, e0, e1);
// slots 0..3 keep their sign at bit 8i + 7, slots 4..7 at bit 8(i - 4) + 3.
// B3 (BF16): output register p lane h has (sign, e1, e0, m) at bits 15, 8, 7, 6 (+16h).
// r0 = rotl(w, 18) & T, r1 = rotl(w, 22) & T, r2 = rotl(w, 28) & T,
// r3 = (w & T1) | ((w >> 8) & T2), T = 0x81C081C0, T2 = 0x00400040, T1 = T & ~T2.
// Source bit = (target - rotation) mod 32; r3 takes m from target + 8, the rest in place.
DEEPSEEK_V41_W4A8_HD constexpr CodeBits code_bits(Path path, int slot) {
    if (path == Path::b1) {
        const int j = slot & 3, base = 8 * j;
        if (slot < 4) return {std::uint8_t(base + 7), std::uint8_t(base + 4), std::uint8_t(base + 3), std::uint8_t(base + 2)};
        return {std::uint8_t(base + 5), std::uint8_t(base + 6), std::uint8_t(base + 1), std::uint8_t(base)};
    }
    if (path == Path::b2) {
        const int sign = slot < 4 ? 8 * slot + 7 : 8 * (slot - 4) + 3;
        return {std::uint8_t(sign), std::uint8_t(4 * slot + 2), std::uint8_t(4 * slot + 1), std::uint8_t(4 * slot)};
    }
    const int p = slot >> 1, lane = 16 * (slot & 1);
    if (p == 3) return {std::uint8_t(lane + 15), std::uint8_t(lane + 8), std::uint8_t(lane + 7), std::uint8_t(lane + 14)};
    const int d = p == 0 ? 18 : (p == 1 ? 22 : 28);
    auto src = [&](int target) { return std::uint8_t((target - d + 64) & 31); };
    return {src(lane + 15), src(lane + 8), src(lane + 7), src(lane + 6)};
}

// Places 8 E2M1 nibbles (slot order) into a word of the given path.
DEEPSEEK_V41_W4A8_HD constexpr std::uint32_t place_word(Path path, const std::uint8_t (&codes)[8]) {
    std::uint32_t w = 0;
    for (int s = 0; s < 8; ++s) {
        const std::uint32_t c = codes[s];
        const CodeBits b = code_bits(path, s);
        w |= ((c >> 3) & 1u) << b.sign;
        w |= ((c >> 2) & 1u) << b.e1;
        w |= ((c >> 1) & 1u) << b.e0;
        w |= (c & 1u) << b.m;
    }
    return w;
}

// Inverse of place_word.
DEEPSEEK_V41_W4A8_HD constexpr std::uint8_t extract_code(Path path, std::uint32_t w, int slot) {
    const CodeBits b = code_bits(path, slot);
    return static_cast<std::uint8_t>(((w >> b.sign) & 1u) << 3 | ((w >> b.e1) & 1u) << 2 |
                                     ((w >> b.e0) & 1u) << 1 | ((w >> b.m) & 1u));
}

// ---------------------------------------------------------------------------------------------
// B2 tables. A group with offset o encodes code c as E4M3(e2m1(c) * 2^(o - 6)); the row (window)
// scale is 2^(Emax - 133) with o = E - Emax + 12, so o = 12 for the largest group. Exact for
// o in [-2, 12] (o < 1 needs E4M3 subnormals); the formula decoder covers o in [1, 12] only.
// The metadata byte stores o + 2 (0..14).
// ---------------------------------------------------------------------------------------------
inline constexpr int kB2MaxOffset = 12;
inline constexpr int kB2MinOffsetNormal = 1;   // span <= 11 (Humming)
inline constexpr int kB2MinOffsetExtended = -2;  // span <= 14
inline constexpr int kB2OffsetBias = 2;

// Exact E4M3 encoding of magnitude code c (0..7) times 2^(o-6); returns 0xFF when not exact.
DEEPSEEK_V41_W4A8_HD constexpr std::uint8_t b2_table_byte(int c, int o) {
    if (c == 0) return 0;
    // e2m1 magnitude = mant4 * 2^(exp2) with mant4 in {1, 2, 3} for halves: value = c_half / 2.
    // Work in units of 2^-9 (smallest E4M3 subnormal): value = half_units * 2^(o - 7) * 2^9 ...
    const int halves[8] = {0, 1, 2, 3, 4, 6, 8, 12};  // e2m1 value * 2
    // value = halves * 2^(o - 7). Normalize to 1.m (3-bit mantissa) * 2^e.
    int h = halves[c];
    int e = o - 7;
    // h in {1,2,3,4,6,8,12}: write h = (8 + mant) * 2^k / 8 style.
    int lead = 0;
    while ((h >> (lead + 1)) != 0) ++lead;  // floor(log2 h)
    const int exp = e + lead;                // value = (h / 2^lead) * 2^exp, h / 2^lead in [1, 2)
    const int mant = ((h << 3) >> lead) - 8;  // 3-bit mantissa (exact: h has <= 2 significant bits)
    const int field = exp + 7;
    if (field >= 1) {
        if (field > 15 || (field == 15 && mant == 7)) return 0xFF;
        return static_cast<std::uint8_t>(field << 3 | mant);
    }
    // Subnormal: value = sub * 2^-9, sub = (8 + mant) * 2^(exp + 6) must be an integer in 1..7.
    const int shift = exp + 6;
    if (shift < -3) return 0xFF;
    const int full = 8 + mant;
    if (shift >= 0) return 0xFF;  // would be normal
    if (full & ((1 << -shift) - 1)) return 0xFF;
    return static_cast<std::uint8_t>(full >> -shift);
}

// The two PRMT table registers for offset o (byte c of {t1, t2} = code c).
struct B2Table {
    std::uint32_t lo, hi;
};

DEEPSEEK_V41_W4A8_HD constexpr B2Table b2_table(int o) {
    B2Table t{0, 0};
    for (int c = 0; c < 4; ++c) t.lo |= static_cast<std::uint32_t>(b2_table_byte(c, o)) << (8 * c);
    for (int c = 4; c < 8; ++c) t.hi |= static_cast<std::uint32_t>(b2_table_byte(c, o)) << (8 * (c - 4));
    return t;
}

}  // namespace deepseek_v41::kernels::sm90a::moe::w4a8
