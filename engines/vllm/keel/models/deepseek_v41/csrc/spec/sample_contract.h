#pragma once

// Numerical contract shared by Decode/Prefill sampling, Verify acceptance, and
// draft Markov kernels.
//
// Selection: every row picks the token of the largest score. Any NaN ranks
// above every number including +inf, and equal scores (including -0 == +0) go
// to the smaller global id. Packed into a 64-bit unsigned key so merging is an
// order-independent unsigned max.

#include "common/macros.h"
#include "common/batch_context.h"

#include <cmath>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a::sample {

inline constexpr int kVocab = model::kVocabSize;               // 129280
inline constexpr int kMarkovRank = model::draft::kMarkovRank;  // 256
inline constexpr int kDraftBlock = model::draft::kBlockSize;   // 5
inline constexpr int kMaxVerifySpec = 7;                       // max speculative proposals in Verify (host suffix up to 7)
inline constexpr int kMaxVerifyWidth = kMaxVerifySpec + 1;     // 8 (anchor + up to 7 proposals)

HOST_DEVICE constexpr int shard_width(int tp) { return kVocab / tp; }
static_assert(kVocab % 2 == 0 && kVocab % 4 == 0 && kVocab % 8 == 0,
              "vocabulary splits evenly for TP2, TP4, and TP8");
static_assert((kVocab / 8) % 4 == 0, "shards are whole float4 vectors");

// ------------------------------------------------------------------ keys

// Order-preserving image of a float score. NaN of either sign maps to the top
// value; -0 maps like +0.
HOST_DEVICE inline std::uint32_t ordered_score(std::uint32_t bits) {
    const bool nan = (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0;
    if (nan) return 0xffffffffu;
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

HOST_DEVICE inline std::uint64_t make_key(std::uint32_t score_bits, std::uint32_t token) {
    return (static_cast<std::uint64_t>(ordered_score(score_bits)) << 32) | static_cast<std::uint32_t>(~token);
}

HOST_DEVICE inline std::uint32_t key_token(std::uint64_t key) { return ~static_cast<std::uint32_t>(key); }

// Below every real candidate (image of negative NaN 0xffffffff, never emitted by ordered_score).
inline constexpr std::uint64_t kEmptyKey = 0;

// Shift threshold for low-temperature / large-magnitude logits: whenever unshifted |score|
// exceeds these bounds (or overflows), kernels subtract the cross-shard finite raw maximum
// before dividing by temperature so full FP32 mantissa precision is preserved.
inline constexpr float kUnshiftedScoreLimit = 256.0f;
inline constexpr float kUnshiftedGumbelLimit = 192.0f;
inline constexpr std::uint32_t kShiftNeededScore = 0xfffffffeu;
inline constexpr std::uint64_t kShiftNeededKey = (static_cast<std::uint64_t>(kShiftNeededScore) << 32);

// Cross-rank payload (HX): ordered score (32b) | inverted id (17b) | use tag (15b).
inline constexpr int kExchangeIdBits = 17;
inline constexpr int kExchangeTagBits = 15;
static_assert(kVocab <= (1 << kExchangeIdBits));

HOST_DEVICE inline std::uint64_t exchange_word(std::uint64_t key, std::uint32_t tag) {
    const std::uint32_t inverted = (static_cast<std::uint32_t>((1u << kExchangeIdBits) - 1u) - key_token(key)) &
                                   ((1u << kExchangeIdBits) - 1u);
    return (key & 0xffffffff00000000ull) | (static_cast<std::uint64_t>(inverted) << kExchangeTagBits) |
           (tag & ((1u << kExchangeTagBits) - 1u));
}

HOST_DEVICE inline std::uint32_t exchange_tag(std::uint64_t word) {
    return static_cast<std::uint32_t>(word) & ((1u << kExchangeTagBits) - 1u);
}

HOST_DEVICE inline std::uint32_t exchange_token(std::uint64_t word) {
    return ((1u << kExchangeIdBits) - 1u) -
           ((static_cast<std::uint32_t>(word) >> kExchangeTagBits) & ((1u << kExchangeIdBits) - 1u));
}

HOST_DEVICE inline std::uint32_t exchange_score(std::uint64_t word) {
    return static_cast<std::uint32_t>(word >> 32);
}

// ------------------------------------------------------------------- RNG
// Philox4x32-10 in counter mode. key = request seed,
// counter = (global vocab id / 4, sampled token position, domain, round).

enum Domain : std::uint32_t {
    kDomainTarget = 0,  // Decode/Prefill sampling, Verify correction and bonus
    kDomainDraft = 1,   // draft Markov rows
    kDomainAccept = 2,  // Verify accept coins: counter c0 = row j, word 0
};

struct Philox4 {
    std::uint32_t v[4];
};

HOST_DEVICE inline void mulhilo32(std::uint32_t a, std::uint32_t b, std::uint32_t& hi, std::uint32_t& lo) {
    const std::uint64_t product = static_cast<std::uint64_t>(a) * b;
    hi = static_cast<std::uint32_t>(product >> 32);
    lo = static_cast<std::uint32_t>(product);
}

HOST_DEVICE inline Philox4 philox4x32_10(std::uint32_t c0, std::uint32_t c1, std::uint32_t c2, std::uint32_t c3,
                                         std::uint64_t seed) {
    std::uint32_t k0 = static_cast<std::uint32_t>(seed);
    std::uint32_t k1 = static_cast<std::uint32_t>(seed >> 32);
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int round = 0; round < 10; ++round) {
        std::uint32_t hi0, lo0, hi1, lo1;
        mulhilo32(0xD2511F53u, c0, hi0, lo0);
        mulhilo32(0xCD9E8D57u, c2, hi1, lo1);
        const std::uint32_t n0 = hi1 ^ c1 ^ k0;
        const std::uint32_t n2 = hi0 ^ c3 ^ k1;
        c0 = n0;
        c1 = lo1;
        c2 = n2;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return Philox4{{c0, c1, c2, c3}};
}

// Exp(1) variate from one 32-bit word, accurate in both tails: stays in [2^-33, 22.9].
HOST_DEVICE inline float exponential_from_word(std::uint32_t word) {
    constexpr float kTwoM32 = 2.3283064365386963e-10f;  // 2^-32
    if (word < 0x80000000u) {
        const float u = (static_cast<float>(word) + 0.5f) * kTwoM32;
        return -logf(u);
    }
    const float v = (static_cast<float>(~word) + 0.5f) * kTwoM32;
    return -log1pf(-v);
}

// Gumbel(0, 1) = -log(Exp(1)).
HOST_DEVICE inline float gumbel_from_word(std::uint32_t word) { return -logf(exponential_from_word(word)); }

// Accept coin in (0, 1): 23 bits at offset +1/2, exact in FP32, at most 1 - 2^-24.
HOST_DEVICE inline float uniform_from_word(std::uint32_t word) {
    constexpr float kTwoM23 = 1.1920928955078125e-07f;  // 2^-23
    return (static_cast<float>(word >> 9) + 0.5f) * kTwoM23;
}

inline constexpr float kMinTemperature = 1e-5f;

}  // namespace deepseek_v41::kernels::sm90a::sample
