// SPDX-License-Identifier: Apache-2.0
// Build on the target CPU with grammar.build_grammar_native().
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

using Atomic = std::atomic_ref<uint64_t>;
static_assert(Atomic::is_always_lock_free &&
              Atomic::required_alignment <= alignof(uint64_t));
static_assert(std::endian::native == std::endian::little && sizeof(size_t) == 8);

extern "C" uint64_t keel_atomic_load_acquire_u64(uint64_t* word) {
    return Atomic(*word).load(std::memory_order_acquire);
}

extern "C" void keel_atomic_store_release_u64(uint64_t* word, uint64_t value) {
    Atomic(*word).store(value, std::memory_order_release);
}

extern "C" bool keel_atomic_claim_u64(uint64_t* word, uint64_t value) noexcept {
    uint64_t empty = 0;
    return Atomic(*word).compare_exchange_strong(empty, value,
                                                std::memory_order_acq_rel);
}

// The producer publishes monotonically increasing sequence numbers.
extern "C" int keel_atomic_wait_u64(uint64_t* word, uint64_t expected,
                                     uint64_t* cancel, uint64_t timeout_ns) noexcept {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto timeout = std::chrono::nanoseconds(
        std::min<uint64_t>(timeout_ns, INT64_MAX));
    unsigned delay = 1;
    for (;;) {
        if (keel_atomic_load_acquire_u64(cancel)) return 1;
        const auto seq = keel_atomic_load_acquire_u64(word);
        if (seq >= expected || Clock::now() - start >= timeout) {
            if (keel_atomic_load_acquire_u64(cancel)) return 1;
            if (seq < expected) return 2;
            return seq == expected ? 0 : 3;
        }
#if defined(__x86_64__)
        for (unsigned i = 0; i < delay; ++i) _mm_pause();
#endif
        if (delay < 64) delay *= 2;
        else if (Clock::now() - start > std::chrono::milliseconds(1)) {
            const timespec pause{0, 10000};
            nanosleep(&pause, nullptr);
        }
    }
}

namespace {
void shard_copy(const uint32_t* src, size_t vocab, size_t begin,
                size_t width, uint32_t* dst) {
    const size_t valid = begin < vocab ? std::min(vocab - begin, width) : 0;
    const size_t words = (valid + 31) / 32;
    const size_t shift = begin % 32;
    if (words && !shift) {
        std::memmove(dst, src + begin / 32, words * 4);
    } else if (words) {
        for (size_t i = 0; i < words; ++i) {
            const size_t pos = begin / 32 + i;
            const uint32_t hi = (pos + 1) * 32 < vocab ? src[pos + 1] : 0;
            dst[i] = (src[pos] >> shift) | (hi << (32 - shift));
        }
    }
    if (valid % 32) dst[words - 1] &= (1u << (valid % 32)) - 1;
    std::fill(dst + words, dst + (width + 31) / 32, 0u);
}

// memcpy permits odd word strides without unaligned loads or type punning.
inline uint64_t load_pair(const uint32_t* src) {
    uint64_t bits;
    std::memcpy(&bits, src, sizeof(bits));
    return bits;
}

int classify(const uint32_t* src, size_t vocab, int cap, int32_t* ids,
             int32_t& singleton) {
    int count = 0;
    int first = -1;
    const int limit = std::max(1, cap);
    auto consume = [&](uint64_t bits, size_t base) {
        const int end = count + __builtin_popcountll(bits);
        if (bits && end <= limit) {
            do {
                const int id = static_cast<int>(base + __builtin_ctzll(bits));
                if (!count) first = id;
                if (cap) ids[count] = id;
                ++count;
                bits &= bits - 1;
            } while (bits);
        }
        count = end;
    };
    size_t i = 0;
    // Once the sparse budget is exhausted the remaining reduction vectorizes.
    for (; i < vocab / 64 && count <= limit; ++i)
        consume(load_pair(src + 2 * i), 64 * i);
    for (; i < vocab / 64; ++i)
        count += __builtin_popcountll(load_pair(src + 2 * i));
    if (vocab % 64) {
        uint64_t tail = src[2 * i];
        if (vocab % 64 > 32) tail |= uint64_t(src[2 * i + 1]) << 32;
        consume(tail & ((uint64_t{1} << (vocab % 64)) - 1), 64 * i);
    }
    singleton = count == 1 ? first : -1;
    return count;
}
}  // namespace

// Rows maps compact input to output. Cached counts and singleton IDs are
// indexed by input row. The caller owns all tensors for the duration of the call.
extern "C" int keel_mask_classify_extract_batch(
    const uint32_t* masks, size_t n, size_t vocab, const int32_t* rows,
    size_t begin, size_t width, uint32_t* dst, uint8_t* active,
    int32_t* counts, int32_t* forced, int cap, int32_t* sparse,
    const int32_t* cached_counts, const int32_t* cached_forced,
    const int32_t* leaders) noexcept {
    if (n == 0) return 0;
    if (!masks || !active || !counts || !forced || !vocab ||
        vocab > INT32_MAX || n > INT32_MAX || width > INT32_MAX ||
        begin > INT32_MAX || (width && !dst) || cap < 0 || (cap && !sparse) ||
        (cached_counts && !cached_forced)) return -1;
    const size_t words = (width + 31) / 32;
    for (size_t i = 0; i < n; ++i) {
        if (rows && rows[i] < 0) return -1;
        const size_t row = rows ? rows[i] : i;
        if (leaders && static_cast<size_t>(leaders[i]) != i) {
            if (static_cast<size_t>(leaders[i]) >= i) return -1;
            const size_t prev = rows ? rows[leaders[i]] : leaders[i];
            if (prev == row) return -1;
            counts[row] = counts[prev];
            active[row] = active[prev];
            forced[row] = forced[prev];
            if (words) std::memcpy(dst + row * words, dst + prev * words, words * 4);
            if (cap) std::memcpy(sparse + row * cap, sparse + prev * cap, cap * 4UL);
            continue;
        }
        const auto src = masks + i * ((vocab + 31) / 32);
        int32_t* ids = cap ? sparse + row * cap : nullptr;
        int32_t token;
        int count;
        if (cached_counts && cached_counts[i] >= 0 &&
            (!cap || cached_counts[i] > cap || cached_counts[i] == 1)) {
            count = cached_counts[i];
            token = cached_forced[i];
            if (cap && count == 1) ids[0] = token;
        } else {
            count = classify(src, vocab, cap, ids, token);
        }
        if (cap) std::fill(ids + (count <= cap ? count : 0), ids + cap, -1);
        counts[row] = count;
        active[row] = count != 0;
        forced[row] = token;
        if (dst) shard_copy(src, vocab, begin, width, dst + row * words);
    }
    return 0;
}

// ============================================================================
extern "C" int keel_self_loop_prefix_len(const uint8_t* bits, int vocab, int eos,
                                           const int32_t* tokens, int n) noexcept {
    int k = 0;
    while (k < n) {
        const int t = tokens[k];
        if (t < 0 || t >= vocab || t == eos || !(bits[t >> 3] & (1u << (t & 7)))) break;
        ++k;
    }
    return k;
}

static void scatter_row(uint32_t* dst, const uint32_t* src, size_t tp,
                        size_t stride, size_t words) noexcept {
    for (size_t r = 0; r < tp; ++r) {
        auto* row = dst + r * stride;
        if (src) std::memcpy(row, src + r * words, words * sizeof(uint32_t));
        else std::memset(row, 0xff, words * sizeof(uint32_t));
    }
}

extern "C" int keel_scatter_tp_shards(uint32_t* dst, const uint32_t* src,
                                       const int32_t* rows, const uint8_t* active,
                                       size_t count, size_t capacity, size_t tp,
                                       size_t stride, size_t words) noexcept {
    if (!dst || (!src && !active) || count > capacity) return -1;
    for (size_t i = 0; i < count; ++i) {
        const size_t row = rows ? static_cast<size_t>(rows[i]) : i;
        if (row >= capacity) return -1;
        if (active && !active[row]) continue;
        scatter_row(dst + row * words, src ? src + i * tp * words : nullptr,
                    tp, stride, words);
    }
    return 0;
}

// Borrowed arrays from a single immutable Plan for the duration of the call.
struct PlanView {
    const uint32_t* masks;
    const int32_t *ids, *offsets, *tokens, *targets, *defaults, *effects, *contexts;
    const int32_t *forced, *opens;
    const uint64_t *m0, *m1, *a0, *clear_bits, *set_bits;
    const int32_t *edge_guards, *g_offsets, *g_words;
    const uint32_t* g_bits;
    const int32_t* g_guards;
    int32_t states, guards, edits, eos, max_opens;

    bool guard(int id, uint64_t stack) const noexcept {
        return id >= 0 && id < guards && !(stack & m0[id]) &&
               (stack & m1[id]) == m1[id] && (!a0[id] || (stack & a0[id]) != a0[id]);
    }
};

// The host cursor can retain all 255 two-bit frames, including continuations
// that exceed the device window. A bitmap edit replaces the whole stack.
struct PlanStack {
    std::array<uint64_t, 8> words;

    unsigned depth() const noexcept {
        for (int i = 7; i >= 0; --i)
            if (words[i]) return i * 32 + (std::bit_width(words[i]) + 1) / 2;
        return 0;
    }

    bool apply(const PlanView& p, uint32_t effect) noexcept {
        if (!effect) return true;
        if ((effect & 0x8000) && p.edge_guards) {
            const uint32_t id = ((effect >> 16) << 15) | (effect & 0x7fff);
            if (id >= static_cast<uint32_t>(p.edits)) return false;
            words = {(words[0] & ~p.clear_bits[id]) | p.set_bits[id]};
            return true;
        }
        const unsigned pop = 2 * (effect & 255);
        const unsigned push = 2 * ((effect >> 8) & 255);
        if (push > 16) return false;
        if (pop) {
            const unsigned shift = pop % 64;
            for (unsigned i = 0; i < words.size(); ++i) {
                const unsigned j = i + pop / 64;
                uint64_t value = j < words.size() ? words[j] >> shift : 0;
                if (shift && j + 1 < words.size()) value |= words[j + 1] << (64 - shift);
                words[i] = value;
            }
        }
        if (push) {
            if (words.back() >> (64 - push)) return false;
            for (int i = 7; i > 0; --i)
                words[i] = (words[i] << push) | (words[i - 1] >> (64 - push));
            words[0] <<= push;
        }
        words[0] |= effect >> 16;
        return true;
    }
};

constexpr int kMaxPlanPreviewTokens = 7;

extern "C" int keel_plan_preview_tail(const PlanView* view, int state,
                                       const PlanStack* initial, const int32_t* draft,
                                       int n, uint32_t* dst, uint8_t* active,
                                       int32_t* forced, size_t tp, size_t stride,
                                       size_t words) noexcept {
    if (!view || !initial || !draft || !dst || !active || !forced ||
        !tp || !words || n < 0 || n > kMaxPlanPreviewTokens) return -1;
    const PlanView& p = *view;
    auto stack = *initial;
    const size_t width = tp * words;
    try {
        std::vector<uint32_t> scratch;
        for (int k = 0; k <= n; ++k) {
            if (state < 0 || state >= p.states) return -1;
            const uint64_t suffix = stack.words[0];
            const size_t row = state + (p.contexts ? suffix & p.contexts[state] : 0);
            if (row >= static_cast<size_t>(p.states)) return -1;
            const int mask_id = p.ids[row];
            const uint32_t* mask = p.masks + width * mask_id;
            int32_t hint = p.forced[mask_id];
            const int lo = p.g_offsets ? p.g_offsets[row] : 0;
            const int hi = p.g_offsets ? p.g_offsets[row + 1] : 0;
            const int depth = p.max_opens > 0 ? static_cast<int>(stack.depth()) : 0;
            const bool bounded = depth && p.max_opens > 255 - depth;
            if (lo != hi || bounded) {
                scratch.assign(mask, mask + width);
                for (int i = lo; i < hi; ++i) {
                    if (static_cast<size_t>(p.g_words[i]) >= width) return -1;
                    if (p.guard(p.g_guards[i], suffix))
                        scratch[p.g_words[i]] |= p.g_bits[i];
                }
                if (bounded) {
                    for (size_t t = 0; t < width * 32; ++t)
                        if (p.opens[t] > 255 - depth)
                            scratch[t >> 5] &= ~(1u << (t & 31));
                }
                mask = scratch.data();
                classify(mask, width * 32, 0, nullptr, hint);
            }
            if (k) {
                scatter_row(dst + (k - 1) * words, mask, tp, stride, words);
                active[k - 1] = 1;
                forced[k - 1] = hint;
            }
            if (k == n) break;
            const int t = draft[k];
            if (t < 0 || static_cast<size_t>(t) >= width * 32 || t == p.eos ||
                !(mask[t >> 5] & (1u << (t & 31)))) break;
            int next = p.defaults[row];
            const int start = p.offsets[row], end = p.offsets[row + 1];
            if (start < end) {
                auto it = std::lower_bound(p.tokens + start, p.tokens + end, t);
                if (it != p.tokens + end && *it == t) {
                    const auto index = it - p.tokens;
                    if (p.edge_guards && p.edge_guards[index] >= 0 &&
                        !p.guard(p.edge_guards[index], suffix)) break;
                    if (p.effects && !stack.apply(p, p.effects[index])) return -1;
                    next = p.targets[index];
                }
            }
            if (next < 0) break;
            state = next;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

// Native SchemaProgram VM (GIL-free C++20 byte-trie walk & incremental cursor)
// ============================================================================
namespace schema_vm {

// Fuse the ban filter with population counting. Keep the shared object
// loadable on CPUs without AVX2 even when the build host supports it.
#if defined(__x86_64__)
__attribute__((target("avx2,popcnt")))
static int filter_words(uint32_t* dst, const uint32_t* allowed, size_t n,
                        int32_t& forced) {
    int count = 0;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const auto v = _mm256_and_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(allowed + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        if (!_mm256_testz_si256(v, v)) {
            count += std::popcount(uint64_t(_mm256_extract_epi64(v, 0))) +
                     std::popcount(uint64_t(_mm256_extract_epi64(v, 1))) +
                     std::popcount(uint64_t(_mm256_extract_epi64(v, 2))) +
                     std::popcount(uint64_t(_mm256_extract_epi64(v, 3)));
        }
    }
    for (; i < n; ++i) count += std::popcount(dst[i] &= allowed[i]);
    forced = -1;
    if (count == 1) {
        i = 0;
        while (!dst[i]) ++i;
        forced = int32_t(i * 32 + std::countr_zero(dst[i]));
    }
    return count;
}
#endif

static constexpr uint32_t kMaxDepth = 255;
static constexpr uint16_t kUnboundedDepth = 0xFFFFu;
static constexpr uint32_t kInvalidId = 0xFFFFFFFFu;
static constexpr uint8_t kMarkByte = 0xFFu;

inline bool is_space(uint8_t b) noexcept {
    return b == ' ' || b == '\n' || b == '\r' || b == '\t';
}

inline bool is_hex(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline uint8_t hex_val(uint8_t b) noexcept {
    if (b >= '0' && b <= '9') return b - '0';
    if (b >= 'a' && b <= 'f') return b - 'a' + 10;
    return b - 'A' + 10;
}

inline bool is_name_bad(uint8_t b) noexcept {
    return b == '"' || b == '<' || b == '>' || b == '\r' || b == '\n' || b == 0;
}

inline uint8_t first_utf8_byte(uint32_t cp) noexcept {
    if (cp < 0x80u) return static_cast<uint8_t>(cp);
    if (cp < 0x800u) return static_cast<uint8_t>(0xC0u | (cp >> 6));
    if (cp < 0x10000u) return static_cast<uint8_t>(0xE0u | (cp >> 12));
    return static_cast<uint8_t>(0xF0u | (cp >> 18));
}

inline size_t encode_utf8(uint32_t cp, uint8_t out[4]) noexcept {
    if (cp < 0x80u) {
        out[0] = static_cast<uint8_t>(cp);
        return 1;
    }
    if (cp < 0x800u) {
        out[0] = static_cast<uint8_t>(0xC0u | (cp >> 6));
        out[1] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp < 0x10000u) {
        out[0] = static_cast<uint8_t>(0xE0u | (cp >> 12));
        out[1] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 3;
    }
    out[0] = static_cast<uint8_t>(0xF0u | (cp >> 18));
    out[1] = static_cast<uint8_t>(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
    return 4;
}

inline uint32_t decode_utf8(const uint8_t* p, size_t n) noexcept {
    if (n == 1) return p[0];
    if (n == 2) return ((uint32_t(p[0]) & 0x1Fu) << 6) | (uint32_t(p[1]) & 0x3Fu);
    if (n == 3) {
        return ((uint32_t(p[0]) & 0x0Fu) << 12) |
               ((uint32_t(p[1]) & 0x3Fu) << 6) | (uint32_t(p[2]) & 0x3Fu);
    }
    return ((uint32_t(p[0]) & 0x07u) << 18) |
           ((uint32_t(p[1]) & 0x3Fu) << 12) |
           ((uint32_t(p[2]) & 0x3Fu) << 6) | (uint32_t(p[3]) & 0x3Fu);
}

struct Utf8Lead {
    uint8_t rem;
    uint8_t low;
    uint8_t high;
};

inline bool utf8_lead(uint8_t b, Utf8Lead& out) noexcept {
    if (b >= 194 && b <= 223) {
        out = {1, 128, 191};
        return true;
    }
    if (b >= 224 && b <= 239) {
        out = {2, static_cast<uint8_t>(b == 224 ? 160 : 128),
               static_cast<uint8_t>(b == 237 ? 159 : 191)};
        return true;
    }
    if (b >= 240 && b <= 244) {
        out = {3, static_cast<uint8_t>(b == 240 ? 144 : 128),
               static_cast<uint8_t>(b == 244 ? 143 : 191)};
        return true;
    }
    return false;
}

inline void hash_combine(uint64_t& h, uint64_t v) noexcept {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdULL;
    v ^= v >> 33;
    v *= 0xc4ceb9fe1a85ec53ULL;
    v ^= v >> 33;
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}

struct TokenPieceRef {
    int32_t token;
    uint32_t off;
    uint32_t len;
};

struct NativeVocab {
    uint32_t vocab_size = 0;
    uint32_t words = 0;
    int32_t eos_id = -1;
    int32_t dsml_id = -1;

    // Flat CSR byte-trie
    uint32_t num_nodes = 0;
    std::vector<uint32_t> edge_offsets;
    std::vector<uint8_t> edge_bytes;
    std::vector<uint32_t> edge_children;
    std::vector<uint32_t> tok_offsets;
    std::vector<int32_t> tok_ids;

    // Nodes reachable after leading whitespace
    std::vector<uint32_t> after_space;

    // Precomputed packed uint32_t[words] bitsets
    std::vector<uint32_t> raw_bits;
    std::vector<uint32_t> name_bits;
    std::vector<uint32_t> string_bits;
    std::vector<uint32_t> whitespace_bits;
    std::vector<uint32_t> text_bits;
    std::vector<uint32_t> allowed_base_bits;
    std::vector<uint8_t> is_default_banned;

    // Decoded token pieces (dsml_id has single 0xFF byte; banned/empty have len 0)
    std::vector<uint32_t> tok_piece_offsets;
    std::vector<uint8_t> tok_piece_bytes;
    // A prefix may be legal without being a self-loop (partial UTF-8 or
    // a pending raw delimiter). Classify complete pieces once per vocabulary.
    std::vector<uint8_t> loop_kinds;

    void classify_loops() {
        loop_kinds.resize(vocab_size);
        for (uint32_t t = 0; t < vocab_size; ++t) {
            const auto lo = tok_piece_offsets[t], hi = tok_piece_offsets[t + 1];
            if (lo >= hi || hi > tok_piece_bytes.size() || is_default_banned[t] ||
                int32_t(t) == eos_id || int32_t(t) == dsml_id) continue;
            const auto* p = tok_piece_bytes.data();
            uint32_t pos = hi - 1;
            while (pos > lo && (p[pos] & 0xc0) == 0x80) --pos;
            Utf8Lead lead;
            if (p[pos] >= 128 && (!utf8_lead(p[pos], lead) ||
                                 pos + lead.rem + 1 != hi)) continue;
            const uint32_t bit = 1u << (t & 31);
            if (string_bits[t >> 5] & bit) loop_kinds[t] |= 1;
            if ((raw_bits[t >> 5] & bit) && p[hi - 1] != '<' &&
                !(hi - lo >= 2 && p[hi - 2] == '<' && p[hi - 1] == '/'))
                loop_kinds[t] |= 2;
        }
    }

    // Candidate lists referencing piece_pool
    std::vector<uint8_t> piece_pool;
    std::array<std::vector<TokenPieceRef>, 256> string_tails;
    std::vector<TokenPieceRef> string_ends;
    std::vector<TokenPieceRef> name_ends;
    std::vector<uint32_t> marker_text;
    std::vector<uint8_t> end_param;
    std::vector<std::vector<TokenPieceRef>> close_entries;

    // Unbounded number bitsets and candidate edges: [integer:0/1][phase:0..8]
    std::array<std::array<std::vector<uint32_t>, 9>, 2> num_bits;
    std::array<std::array<std::vector<TokenPieceRef>, 9>, 2> num_edges;

    inline uint32_t find_child(uint32_t node, uint8_t byte) const noexcept {
        const uint32_t lo = edge_offsets[node];
        const uint32_t hi = edge_offsets[node + 1];
        if (hi - lo <= 12) {
            for (uint32_t i = lo; i < hi; ++i) {
                if (edge_bytes[i] == byte) return edge_children[i];
                if (edge_bytes[i] > byte) return kInvalidId;
            }
            return kInvalidId;
        }
        uint32_t l = lo, r = hi;
        while (l < r) {
            const uint32_t m = l + ((r - l) >> 1);
            const uint8_t b = edge_bytes[m];
            if (b == byte) return edge_children[m];
            if (b < byte) l = m + 1;
            else r = m;
        }
        return kInvalidId;
    }
};

enum NumPhase : uint8_t {
    NP_START = 0,
    NP_NEGATIVE = 1,
    NP_ZERO = 2,
    NP_DIGIT = 3,
    NP_POINT = 4,
    NP_FRACTION = 5,
    NP_EXP = 6,
    NP_SIGN = 7,
    NP_POWER = 8,
};

struct BoundsDef {
    bool has_low = false;
    bool has_high = false;
    __int128 low = 0;
    __int128 high = 0;
};

struct FieldsDef {
    bool is_bytes_dispatch = false;
    uint32_t num_fields = 0;
    uint32_t bitset_words = 0;
    // For JSON/DSML keys: codepoints in str_pool_u32; for dispatch: bytes in bytes_pool
    std::vector<uint32_t> name_off;
    std::vector<uint32_t> name_len;
    std::vector<int32_t> children;      // rule_id or body_id (-1 = None)
    std::vector<uint16_t> child_depths;
    std::vector<uint64_t> required_words;
    std::vector<uint64_t> possible_words;
    int32_t extra_rule_id = -1;
    uint16_t extra_depth = kMaxDepth + 1;
};

struct ArrayDef {
    std::vector<int32_t> prefix_rules;
    std::vector<uint16_t> prefix_depths;
    int32_t item_rule_id = -1;
    uint16_t item_depth = kMaxDepth + 1;
    uint32_t low = 0;
    bool has_high = false;
    uint32_t high = 0;
};

enum EntryKind : uint8_t {
    EK_STRING = 0,
    EK_QUOTED = 1,
    EK_NULL = 2,
    EK_BOOL = 3,
    EK_NUMBER = 4,
    EK_INTEGER = 5,
    EK_OBJECT = 6,
    EK_ARRAY = 7,
    EK_CONST_STR = 8,
    EK_CONST_JSON = 9,
};

struct RuleEntry {
    EntryKind kind;
    int32_t data_id;     // fields_id, array_id, bounds_id (-1=none), str_id, bytes_id
    uint16_t min_depth;
};

struct RuleDef {
    uint16_t depth = kMaxDepth + 1;
    uint16_t threshold = 0;
    std::vector<RuleEntry> entries;
};

// Compact runtime Op (fixed-size POD, no heap pointers)
enum OpTag : uint8_t {
    OP_BYTES = 0,
    OP_WS = 1,
    OP_NEWLINE = 2,
    OP_STRING = 3,
    OP_RAW = 4,
    OP_LITERAL = 5,
    OP_NUM = 6,
    OP_ESCAPE = 7,
    OP_CONT = 8,
    OP_VALUE = 9,
    OP_FIELDS = 10,
    OP_KEY = 11,
    OP_ARRAY = 12,
    OP_CALLS = 13,
    OP_DISPATCH = 14,
    OP_BODY = 15,
    OP_END = 16,
};

struct Op {
    OpTag tag = OP_WS;
    uint8_t flags = 0;     // tag-specific bitflags
    uint16_t u16 = 0;      // depth_cap (OP_FIELDS/OP_KEY), high_surrogate (OP_ESCAPE), phase/len
    uint32_t a = 0;        // primary id / offset
    uint32_t b = 0;        // secondary id / len / count / begin
    uint32_t c = 0;        // cursor end / high_override / dest_id / extra
    uint32_t d = 0;        // cursor depth / small bytes
    uint64_t seen = 0;     // inline 64-bit seen mask (or interned bitset id when num_fields > 64)

    bool operator==(const Op& o) const noexcept {
        return tag == o.tag && flags == o.flags && u16 == o.u16 &&
               a == o.a && b == o.b && c == o.c && d == o.d && seen == o.seen;
    }
    bool operator<(const Op& o) const noexcept {
        if (tag != o.tag) return tag < o.tag;
        if (flags != o.flags) return flags < o.flags;
        if (u16 != o.u16) return u16 < o.u16;
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        if (c != o.c) return c < o.c;
        if (d != o.d) return d < o.d;
        return seen < o.seen;
    }
};

struct OpHash {
    size_t operator()(const Op& op) const noexcept {
        uint64_t h = uint64_t(op.tag) | (uint64_t(op.flags) << 8) |
                     (uint64_t(op.u16) << 16) | (uint64_t(op.a) << 32);
        hash_combine(h, uint64_t(op.b) | (uint64_t(op.c) << 32));
        hash_combine(h, uint64_t(op.d));
        hash_combine(h, op.seen);
        return static_cast<size_t>(h);
    }
};

using Path = std::vector<Op>;
using State = std::vector<Path>;  // sorted, deduplicated

struct PathHash {
    size_t operator()(const Path& p) const noexcept {
        uint64_t h = p.size();
        OpHash oh;
        for (const auto& op : p) hash_combine(h, oh(op));
        return static_cast<size_t>(h);
    }
};

struct StateHash {
    size_t operator()(const State& s) const noexcept {
        uint64_t h = s.size();
        PathHash ph;
        for (const auto& p : s) hash_combine(h, ph(p));
        return static_cast<size_t>(h);
    }
};

struct BitsetVecHash {
    size_t operator()(const std::vector<uint64_t>& v) const noexcept {
        uint64_t h = v.size();
        for (uint64_t w : v) hash_combine(h, w);
        return static_cast<size_t>(h);
    }
};

struct SmallBytes {
    uint8_t len = 0;
    uint8_t data[23] = {};
    bool operator==(const SmallBytes& o) const noexcept {
        return len == o.len && std::memcmp(data, o.data, len) == 0;
    }
};

struct SmallBytesHash {
    size_t operator()(const SmallBytes& s) const noexcept {
        uint64_t h = s.len;
        for (uint8_t i = 0; i < s.len; ++i) hash_combine(h, s.data[i]);
        return static_cast<size_t>(h);
    }
};

struct CachedMask {
    std::vector<uint32_t> words;
    int32_t count = 0;
    int32_t forced = -1;
};

struct SmallOps {
    Op data[8];
    uint8_t n = 0;
    inline void clear() noexcept { n = 0; }
    inline void push_back(const Op& op) noexcept { data[n++] = op; }
    inline const Op* begin() const noexcept { return data; }
    inline const Op* end() const noexcept { return data + n; }
    inline size_t size() const noexcept { return n; }
};

static constexpr uint32_t kLocalBit32 = 0x80000000u;
static constexpr uint64_t kLocalBit64 = 1ULL << 63;

struct WalkFrame {
    std::vector<Path> todo;
    State tails;
    Path next_path;
};

struct EvalScratch {
    bool ephemeral = false;
    std::vector<Op> local_ops;
    std::vector<SmallBytes> local_prefixes;
    std::vector<std::vector<uint64_t>> local_bitsets;
    // Recursive visits keep references to parent paths across frame growth.
    std::deque<WalkFrame> frames;
    std::vector<uint32_t> tmp_raw;
    std::vector<Path> top_todo;
    State top_tails;
    State cur_state;
    State next_state;
    std::vector<Path> consume_todo;

    void reset(bool is_ephemeral) noexcept {
        ephemeral = is_ephemeral;
        local_ops.clear();
        local_prefixes.clear();
        local_bitsets.clear();
        if (local_ops.capacity() > 65536) local_ops.shrink_to_fit();
        if (local_prefixes.capacity() > 65536) local_prefixes.shrink_to_fit();
        if (local_bitsets.capacity() > 4096) local_bitsets.shrink_to_fit();
    }

    WalkFrame& frame(size_t depth) {
        if (depth >= frames.size()) frames.resize(depth + 1);
        return frames[depth];
    }
};

static thread_local EvalScratch tls_scratch;

// Only the admission thread owns this budget. Live cursors may share the
// same program and mask cache without inheriting a replay deadline.
struct AdmissionLimit {};
struct AdmissionBudget {
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline;
    size_t remaining = 0;
    bool active = false;

    void charge(size_t paths = 0) {
        if (!active) return;
        if (paths > 16384 || !remaining ||
            ((--remaining & 1023) == 0 && Clock::now() >= deadline)) {
            throw AdmissionLimit{};
        }
    }
};
static thread_local AdmissionBudget admission;

struct EphemeralScope {
    bool prev;
    size_t ops_mark;
    size_t pref_mark;
    size_t bits_mark;

    explicit EphemeralScope(bool enable) noexcept
        : prev(tls_scratch.ephemeral),
          ops_mark(tls_scratch.local_ops.size()),
          pref_mark(tls_scratch.local_prefixes.size()),
          bits_mark(tls_scratch.local_bitsets.size()) {
        if (!prev && enable) {
            tls_scratch.reset(true);
            ops_mark = 0;
            pref_mark = 0;
            bits_mark = 0;
        } else {
            tls_scratch.ephemeral = enable;
        }
    }

    ~EphemeralScope() noexcept {
        tls_scratch.ephemeral = prev;
        if (!prev) {
            tls_scratch.local_ops.clear();
            tls_scratch.local_prefixes.clear();
            tls_scratch.local_bitsets.clear();
        } else {
            tls_scratch.local_ops.resize(ops_mark);
            tls_scratch.local_prefixes.resize(pref_mark);
            tls_scratch.local_bitsets.resize(bits_mark);
        }
    }
};

struct StateSlot {
    State state;
    uint32_t refcount = 0;
    bool alive = false;
    bool in_lru = false;
};

static inline size_t state_heap_bytes(const State& s) noexcept {
    size_t bytes = s.capacity() * sizeof(Path);
    for (const auto& p : s) {
        bytes += p.capacity() * sizeof(Op);
    }
    return bytes;
}

static inline bool state_has_local_ids(const State& s) noexcept {
    for (const auto& p : s) {
        for (const auto& op : p) {
            if ((op.tag == OP_ESCAPE || op.tag == OP_CONT) && (op.a & kLocalBit32)) return true;
            if (op.tag == OP_NUM && (op.flags & 2u) && (op.b & kLocalBit32)) return true;
            if ((op.tag == OP_FIELDS || op.tag == OP_KEY) && (op.seen & kLocalBit64)) return true;
        }
    }
    return false;
}

struct NativeProgram {
    const NativeVocab* vocab = nullptr;
    std::vector<uint32_t> allowed_bits;
    std::vector<uint8_t> is_reserved;

    // Immutable schema pools
    std::vector<uint8_t> bytes_pool;
    std::vector<uint32_t> str_pool_u32;
    std::vector<uint32_t> str_off;
    std::vector<uint32_t> str_len;
    std::vector<BoundsDef> bounds;
    std::vector<FieldsDef> fields;
    std::vector<ArrayDef> arrays;
    std::vector<std::vector<uint32_t>> bodies;
    std::vector<RuleDef> rules;

    // Pre-interned constant byte slices inside bytes_pool
    Op op_lbrace, op_rbrace, op_lbrack, op_rbrack, op_comma, op_colon, op_quote;
    Op op_true, op_false, op_null, op_bs_u, op_nl;
    Op op_open, op_param, op_end_invoke, op_end_group, op_end_param_nl;
    Op op_raw_tail, op_json_tail;

    // Mutable runtime interning protected by rw_mu (shared readers, exclusive writers)
    mutable std::shared_mutex rw_mu;
    mutable std::vector<Op> interned_ops;
    mutable std::unordered_map<Op, uint32_t, OpHash> op_to_id;
    mutable std::vector<SmallBytes> num_prefixes;
    mutable std::unordered_map<SmallBytes, uint32_t, SmallBytesHash> prefix_to_id;
    mutable std::vector<std::vector<uint64_t>> wide_bitsets;
    mutable std::unordered_map<std::vector<uint64_t>, uint64_t, BitsetVecHash> bitset_to_id;

    size_t base_ops_size = 0;
    size_t base_prefixes_size = 0;
    size_t base_bitsets_size = 0;

    // State table: state_id 0 = terminated (None), 1 = initial (permanently pinned), 2.. = live states
    mutable std::vector<StateSlot> states;
    mutable std::unordered_map<State, uint64_t, StateHash> state_to_id;
    mutable std::vector<uint64_t> free_state_ids;
    mutable size_t live_non_initial_refs = 0;
    mutable size_t states_heap_bytes = 0;
    uint64_t initial_state_id = 0;

    // Immutable hits can outlive eviction. Writers acquire rw_mu before lru_mu.
    static constexpr size_t kMaskCacheCap = 1024;
    using MaskRef = std::shared_ptr<const CachedMask>;
    using LruList = std::list<std::pair<uint64_t, MaskRef>>;
    mutable std::shared_mutex lru_mu;
    mutable LruList lru;
    mutable std::unordered_map<uint64_t, LruList::iterator> lru_map;

    uint32_t append_bytes(const void* data, size_t len) {
        const uint32_t off = static_cast<uint32_t>(bytes_pool.size());
        const auto* p = static_cast<const uint8_t*>(data);
        bytes_pool.insert(bytes_pool.end(), p, p + len);
        return off;
    }

    Op make_bytes_op(const void* data, size_t len) {
        Op op;
        op.tag = OP_BYTES;
        op.a = append_bytes(data, len);
        op.b = static_cast<uint32_t>(len);
        return op;
    }

    uint32_t intern_op(const Op& op) const {
        if (tls_scratch.ephemeral) {
            const uint32_t id = static_cast<uint32_t>(tls_scratch.local_ops.size());
            tls_scratch.local_ops.push_back(op);
            return id | kLocalBit32;
        }
        {
            std::shared_lock<std::shared_mutex> slock(rw_mu);
            auto it = op_to_id.find(op);
            if (it != op_to_id.end()) return it->second;
        }
        std::unique_lock<std::shared_mutex> ulock(rw_mu);
        auto it = op_to_id.find(op);
        if (it != op_to_id.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(interned_ops.size());
        interned_ops.push_back(op);
        op_to_id.emplace(op, id);
        return id;
    }

    Op get_interned_op(uint32_t id) const {
        if (id & kLocalBit32) {
            return tls_scratch.local_ops[id & ~kLocalBit32];
        }
        std::shared_lock<std::shared_mutex> slock(rw_mu);
        return interned_ops[id];
    }

    uint32_t intern_prefix(const SmallBytes& sb) const {
        if (sb.len == 0) return 0;
        if (tls_scratch.ephemeral) {
            const uint32_t id = static_cast<uint32_t>(tls_scratch.local_prefixes.size());
            tls_scratch.local_prefixes.push_back(sb);
            return id | kLocalBit32;
        }
        {
            std::shared_lock<std::shared_mutex> slock(rw_mu);
            auto it = prefix_to_id.find(sb);
            if (it != prefix_to_id.end()) return it->second;
        }
        std::unique_lock<std::shared_mutex> ulock(rw_mu);
        auto it = prefix_to_id.find(sb);
        if (it != prefix_to_id.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(num_prefixes.size());
        num_prefixes.push_back(sb);
        prefix_to_id.emplace(sb, id);
        return id;
    }

    SmallBytes get_prefix(uint32_t id) const {
        if (id == 0) return SmallBytes{};
        if (id & kLocalBit32) {
            return tls_scratch.local_prefixes[id & ~kLocalBit32];
        }
        std::shared_lock<std::shared_mutex> slock(rw_mu);
        return num_prefixes[id];
    }

    uint64_t intern_wide_bitset(const std::vector<uint64_t>& v) const {
        if (tls_scratch.ephemeral) {
            const uint64_t id = static_cast<uint64_t>(tls_scratch.local_bitsets.size());
            tls_scratch.local_bitsets.push_back(v);
            return id | kLocalBit64;
        }
        {
            std::shared_lock<std::shared_mutex> slock(rw_mu);
            auto it = bitset_to_id.find(v);
            if (it != bitset_to_id.end()) return it->second;
        }
        std::unique_lock<std::shared_mutex> ulock(rw_mu);
        auto it = bitset_to_id.find(v);
        if (it != bitset_to_id.end()) return it->second;
        const uint64_t id = static_cast<uint64_t>(wide_bitsets.size());
        wide_bitsets.push_back(v);
        bitset_to_id.emplace(v, id);
        return id;
    }

    std::vector<uint64_t> get_wide_bitset(uint64_t id) const {
        if (id & kLocalBit64) {
            return tls_scratch.local_bitsets[static_cast<size_t>(id & ~kLocalBit64)];
        }
        std::shared_lock<std::shared_mutex> slock(rw_mu);
        return wide_bitsets[static_cast<size_t>(id)];
    }

    void reclaim_slot_locked(uint64_t id) const {
        StateSlot& slot = states[static_cast<size_t>(id)];
        if (!slot.alive || id == initial_state_id || slot.refcount > 0 || slot.in_lru) {
            return;
        }
        state_to_id.erase(slot.state);
        const size_t freed = state_heap_bytes(slot.state);
        states_heap_bytes = (states_heap_bytes >= freed) ? (states_heap_bytes - freed) : 0;
        State().swap(slot.state);
        slot.alive = false;
        free_state_ids.push_back(id);
    }

    void maybe_compact_idle_locked() const {
        // A matcher consuming its first token may already have interned
        // intermediate IDs before it retains the destination state.
        if (live_non_initial_refs != 0 || states[initial_state_id].refcount > 1) return;
        constexpr size_t kOpsCompactThreshold = 2048;
        constexpr size_t kPrefixCompactThreshold = 2048;
        constexpr size_t kBitsetCompactThreshold = 512;
        constexpr size_t kStatesCompactThreshold = 4096;
        const bool need_compact =
            (interned_ops.size() > base_ops_size + kOpsCompactThreshold) ||
            (num_prefixes.size() > base_prefixes_size + kPrefixCompactThreshold) ||
            (wide_bitsets.size() > base_bitsets_size + kBitsetCompactThreshold) ||
            (states.size() > kStatesCompactThreshold);
        if (!need_compact) return;

        {
            std::unique_lock llock(lru_mu);
            lru.clear();
            lru_map.clear();
        }
        for (size_t i = 0; i < states.size(); ++i) {
            states[i].in_lru = false;
        }
        if (initial_state_id > 0 && initial_state_id < states.size()) {
            StateSlot init_slot = std::move(states[static_cast<size_t>(initial_state_id)]);
            states.clear();
            states.emplace_back();  // 0 = terminated sentinel
            states.push_back(std::move(init_slot));
            states.shrink_to_fit();
            state_to_id.clear();
            state_to_id.emplace(states[1].state, 1ULL);
            states_heap_bytes = state_heap_bytes(states[1].state);
            free_state_ids.clear();
            free_state_ids.shrink_to_fit();
        }
        if (interned_ops.size() > base_ops_size) {
            for (size_t i = base_ops_size; i < interned_ops.size(); ++i) {
                op_to_id.erase(interned_ops[i]);
            }
            interned_ops.resize(base_ops_size);
            interned_ops.shrink_to_fit();
        }
        if (num_prefixes.size() > base_prefixes_size) {
            for (size_t i = base_prefixes_size; i < num_prefixes.size(); ++i) {
                prefix_to_id.erase(num_prefixes[i]);
            }
            num_prefixes.resize(base_prefixes_size);
            num_prefixes.shrink_to_fit();
        }
        if (wide_bitsets.size() > base_bitsets_size) {
            for (size_t i = base_bitsets_size; i < wide_bitsets.size(); ++i) {
                bitset_to_id.erase(wide_bitsets[i]);
            }
            wide_bitsets.resize(base_bitsets_size);
            wide_bitsets.shrink_to_fit();
        }
    }

    uint64_t intern_state(State&& s, bool retain) const {
        std::unique_lock<std::shared_mutex> ulock(rw_mu);
        auto it = state_to_id.find(s);
        if (it != state_to_id.end()) {
            const uint64_t id = it->second;
            if (retain) {
                states[static_cast<size_t>(id)].refcount += 1;
                if (id != initial_state_id) ++live_non_initial_refs;
            }
            return id;
        }
        uint64_t id = 0;
        if (!free_state_ids.empty()) {
            id = free_state_ids.back();
            free_state_ids.pop_back();
        } else {
            id = static_cast<uint64_t>(states.size());
            states.emplace_back();
        }
        StateSlot& slot = states[static_cast<size_t>(id)];
        slot.state = std::move(s);
        slot.refcount = retain ? 1u : 0u;
        slot.alive = true;
        slot.in_lru = false;
        states_heap_bytes += state_heap_bytes(slot.state);
        state_to_id.emplace(slot.state, id);
        if (retain && id != initial_state_id && initial_state_id != 0) {
            ++live_non_initial_refs;
        }
        return id;
    }

    void retain_state(uint64_t id) const {
        if (id == 0) return;
        std::unique_lock<std::shared_mutex> ulock(rw_mu);
        if (id >= states.size() || !states[static_cast<size_t>(id)].alive) return;
        states[static_cast<size_t>(id)].refcount += 1;
        if (id != initial_state_id) ++live_non_initial_refs;
    }

    void release_state(uint64_t id) const {
        if (id == 0) return;
        std::unique_lock<std::shared_mutex> ulock(rw_mu);
        if (id >= states.size() || !states[static_cast<size_t>(id)].alive) return;
        StateSlot& slot = states[static_cast<size_t>(id)];
        if (slot.refcount == 0) return;
        slot.refcount -= 1;
        if (id != initial_state_id && live_non_initial_refs > 0) {
            --live_non_initial_refs;
        }
        if (slot.refcount == 0 && !slot.in_lru) {
            reclaim_slot_locked(id);
        }
        maybe_compact_idle_locked();
    }

    bool get_state(uint64_t id, State& out) const {
        if (id == 0) return false;
        std::shared_lock<std::shared_mutex> slock(rw_mu);
        if (id >= states.size() || !states[static_cast<size_t>(id)].alive) return false;
        out = states[static_cast<size_t>(id)].state;
        return true;
    }

    size_t memory_size_bytes() const {
        size_t total = sizeof(NativeProgram);
        total += allowed_bits.capacity() * sizeof(uint32_t);
        total += is_reserved.capacity() * sizeof(uint8_t);
        total += bytes_pool.capacity() * sizeof(uint8_t);
        total += str_pool_u32.capacity() * sizeof(uint32_t);
        total += (str_off.capacity() + str_len.capacity()) * sizeof(uint32_t);
        total += bounds.capacity() * sizeof(BoundsDef);
        total += fields.capacity() * sizeof(FieldsDef);
        for (const auto& f : fields) {
            total += (f.name_off.capacity() + f.name_len.capacity()) * sizeof(uint32_t);
            total += f.children.capacity() * sizeof(int32_t);
            total += f.child_depths.capacity() * sizeof(uint16_t);
            total += (f.required_words.capacity() + f.possible_words.capacity()) * sizeof(uint64_t);
        }
        total += arrays.capacity() * sizeof(ArrayDef);
        for (const auto& a : arrays) {
            total += a.prefix_rules.capacity() * sizeof(int32_t);
            total += a.prefix_depths.capacity() * sizeof(uint16_t);
        }
        total += bodies.capacity() * sizeof(std::vector<uint32_t>);
        for (const auto& b : bodies) total += b.capacity() * sizeof(uint32_t);
        total += rules.capacity() * sizeof(RuleDef);
        for (const auto& r : rules) total += r.entries.capacity() * sizeof(RuleEntry);

        {
            std::shared_lock<std::shared_mutex> slock(rw_mu);
            total += interned_ops.capacity() * sizeof(Op);
            total += op_to_id.size() * (sizeof(Op) + 24) + op_to_id.bucket_count() * sizeof(void*);
            total += num_prefixes.capacity() * sizeof(SmallBytes);
            total += prefix_to_id.size() * (sizeof(SmallBytes) + 24) + prefix_to_id.bucket_count() * sizeof(void*);
            total += wide_bitsets.capacity() * sizeof(std::vector<uint64_t>);
            for (const auto& wb : wide_bitsets) total += wb.capacity() * sizeof(uint64_t);
            total += bitset_to_id.size() * 48 + bitset_to_id.bucket_count() * sizeof(void*);
            total += states.capacity() * sizeof(StateSlot);
            total += states_heap_bytes;
            total += state_to_id.size() * (sizeof(State) + 24) + state_to_id.bucket_count() * sizeof(void*);
            total += free_state_ids.capacity() * sizeof(uint64_t);
        }
        {
            std::shared_lock llock(lru_mu);
            total += lru.size() * (sizeof(CachedMask) + vocab->words * sizeof(uint32_t) + 32);
            total += lru_map.size() * 32 + lru_map.bucket_count() * sizeof(void*);
        }
        return total;
    }

    // ---- Bitset helpers for FieldsDef ----
    inline bool field_is_possible(const FieldsDef& f, uint32_t idx, uint16_t depth_cap) const noexcept {
        if (!((f.possible_words[idx >> 6] >> (idx & 63)) & 1ULL)) return false;
        if (depth_cap != kUnboundedDepth && f.child_depths[idx] >= depth_cap) return false;
        return true;
    }

    inline bool has_effective_extra(const FieldsDef& f, uint16_t depth_cap) const noexcept {
        if (f.extra_rule_id < 0) return false;
        if (depth_cap != kUnboundedDepth && f.extra_depth >= depth_cap) return false;
        return true;
    }

    inline bool field_is_seen(const FieldsDef& f, uint64_t seen, uint32_t idx) const {
        if (f.num_fields <= 64) return ((seen >> idx) & 1ULL) != 0;
        const auto v = get_wide_bitset(seen);
        return ((v[idx >> 6] >> (idx & 63)) & 1ULL) != 0;
    }

    inline uint64_t field_set_seen(const FieldsDef& f, uint64_t seen, uint32_t idx) const {
        if (f.num_fields <= 64) return seen | (1ULL << idx);
        auto v = get_wide_bitset(seen);
        v[idx >> 6] |= (1ULL << (idx & 63));
        return intern_wide_bitset(v);
    }

    inline bool all_required_seen(const FieldsDef& f, uint64_t seen) const {
        if (f.num_fields == 0) return true;
        if (f.num_fields <= 64) return (f.required_words[0] & ~seen) == 0;
        const auto v = get_wide_bitset(seen);
        for (size_t w = 0; w < f.bitset_words; ++w) {
            if ((f.required_words[w] & ~v[w]) != 0) return false;
        }
        return true;
    }

    inline bool any_unseen_possible(const FieldsDef& f, uint64_t seen, uint16_t depth_cap) const {
        if (f.num_fields == 0) return false;
        if (f.num_fields <= 64) {
            uint64_t avail = f.possible_words[0] & ~seen;
            if (!avail) return false;
            if (depth_cap == kUnboundedDepth) return true;
            while (avail) {
                const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(avail));
                if (f.child_depths[idx] < depth_cap) return true;
                avail &= avail - 1;
            }
            return false;
        }
        const auto v = get_wide_bitset(seen);
        for (size_t w = 0; w < f.bitset_words; ++w) {
            uint64_t avail = f.possible_words[w] & ~v[w];
            if (!avail) continue;
            if (depth_cap == kUnboundedDepth) return true;
            while (avail) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(avail));
                if (f.child_depths[w * 64 + bit] < depth_cap) return true;
                avail &= avail - 1;
            }
        }
        return false;
    }

    // Check if any field in [begin, end) is unseen & possible under depth_cap
    inline bool span_is_live(const FieldsDef& f, uint32_t begin, uint32_t end,
                             uint64_t seen, uint16_t depth_cap) const {
        if (begin >= end) return false;
        if (f.num_fields <= 64) {
            const uint32_t count = end - begin;
            const uint64_t mask = (count == 64 ? ~0ULL : ((1ULL << count) - 1ULL)) << begin;
            uint64_t avail = f.possible_words[0] & ~seen & mask;
            if (!avail) return false;
            if (depth_cap == kUnboundedDepth) return true;
            while (avail) {
                const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(avail));
                if (f.child_depths[idx] < depth_cap) return true;
                avail &= avail - 1;
            }
            return false;
        }
        const auto v = get_wide_bitset(seen);
        for (uint32_t i = begin; i < end; ++i) {
            if (((f.possible_words[i >> 6] >> (i & 63)) & 1ULL) &&
                !((v[i >> 6] >> (i & 63)) & 1ULL) &&
                (depth_cap == kUnboundedDepth || f.child_depths[i] < depth_cap)) {
                return true;
            }
        }
        return false;
    }

    // Binary search for a char/byte edge at `depth` in sorted names[begin..end)
    bool find_u32_edge(const FieldsDef& f, uint32_t begin, uint32_t end,
                       uint32_t depth, uint32_t cp,
                       uint32_t& out_begin, uint32_t& out_end) const noexcept {
        // Names shorter than or equal to depth come first in sorted order
        uint32_t lo = begin, hi = end;
        while (lo < hi) {
            const uint32_t m = lo + ((hi - lo) >> 1);
            if (f.name_len[m] <= depth || str_pool_u32[f.name_off[m] + depth] < cp)
                lo = m + 1;
            else
                hi = m;
        }
        if (lo == end || f.name_len[lo] <= depth ||
            str_pool_u32[f.name_off[lo] + depth] != cp) {
            return false;
        }
        out_begin = lo;
        uint32_t rlo = lo, rhi = end;
        while (rlo < rhi) {
            const uint32_t m = rlo + ((rhi - rlo) >> 1);
            if (f.name_len[m] > depth && str_pool_u32[f.name_off[m] + depth] == cp)
                rlo = m + 1;
            else
                rhi = m;
        }
        out_end = rlo;
        return true;
    }

    bool find_byte_edge(const FieldsDef& f, uint32_t begin, uint32_t end,
                        uint32_t depth, uint8_t b,
                        uint32_t& out_begin, uint32_t& out_end) const noexcept {
        uint32_t lo = begin, hi = end;
        while (lo < hi) {
            const uint32_t m = lo + ((hi - lo) >> 1);
            if (f.name_len[m] <= depth || bytes_pool[f.name_off[m] + depth] < b)
                lo = m + 1;
            else
                hi = m;
        }
        if (lo == end || f.name_len[lo] <= depth ||
            bytes_pool[f.name_off[lo] + depth] != b) {
            return false;
        }
        out_begin = lo;
        uint32_t rlo = lo, rhi = end;
        while (rlo < rhi) {
            const uint32_t m = rlo + ((rhi - rlo) >> 1);
            if (f.name_len[m] > depth && bytes_pool[f.name_off[m] + depth] == b)
                rlo = m + 1;
            else
                rhi = m;
        }
        out_end = rlo;
        return true;
    }

    // ---- Integer bounds helpers (exact __int128) ----
    static bool in_bounds(__int128 n, const BoundsDef& bd) noexcept {
        return (!bd.has_low || bd.low <= n) && (!bd.has_high || bd.high >= n);
    }

    static __int128 parse_int128(const uint8_t* p, size_t n) noexcept {
        bool neg = false;
        size_t i = 0;
        if (i < n && p[i] == '-') { neg = true; ++i; }
        unsigned __int128 acc = 0;
        for (; i < n; ++i) acc = acc * 10 + (p[i] - '0');
        return neg ? -static_cast<__int128>(acc) : static_cast<__int128>(acc);
    }

    static bool possible_prefix(const SmallBytes& sb, BoundsDef bd) noexcept {
        const uint8_t* p = sb.data;
        size_t n = sb.len;
        if (n > 0 && p[0] == '-') {
            const bool old_has_low = bd.has_low;
            const __int128 old_low = bd.low;
            bd.has_low = bd.has_high;
            bd.low = bd.has_high ? -bd.high : 0;
            bd.has_high = old_has_low;
            bd.high = old_has_low ? -old_low : 0;
            ++p;
            --n;
        }
        if (n == 0) return !bd.has_high || bd.high >= 0;
        if (n == 1 && p[0] == '0') return in_bounds(0, bd);
        if (!bd.has_high) return true;
        if (bd.high < 0) return false;
        // Count digits in bd.high (non-negative)
        size_t hdigits = 1;
        unsigned __int128 tmp = static_cast<unsigned __int128>(bd.high);
        while (tmp >= 10) { tmp /= 10; ++hdigits; }
        if (n > hdigits) return false;
        unsigned __int128 lower = 0;
        for (size_t i = 0; i < n; ++i) lower = lower * 10 + (p[i] - '0');
        unsigned __int128 upper = lower;
        const unsigned __int128 uhigh = static_cast<unsigned __int128>(bd.high);
        while (lower <= uhigh) {
            if (!bd.has_low || static_cast<__int128>(upper) >= bd.low) return true;
            if (lower > uhigh / 10) break;
            lower *= 10;
            upper = upper * 10 + 9;
        }
        return false;
    }

    bool number_complete(const Op& head) const noexcept {
        const uint8_t phase = head.u16;
        if (phase != NP_ZERO && phase != NP_DIGIT &&
            phase != NP_FRACTION && phase != NP_POWER) {
            return false;
        }
        if (!(head.flags & 2u)) return true;  // no bounds
        const SmallBytes sb = get_prefix(head.b);
        return in_bounds(parse_int128(sb.data, sb.len), bounds[head.a]);
    }

    bool step_digit(const Op& head, uint8_t ch, Op& out) const {
        const bool integer = (head.flags & 1u) != 0;
        const bool has_bounds = (head.flags & 2u) != 0;
        uint8_t phase = static_cast<uint8_t>(head.u16);
        if (ch >= '0' && ch <= '9' && phase != NP_ZERO) {
            if (phase == NP_POINT || phase == NP_FRACTION) phase = NP_FRACTION;
            else if (phase == NP_EXP || phase == NP_SIGN || phase == NP_POWER) phase = NP_POWER;
            else phase = (phase != NP_DIGIT && ch == '0') ? NP_ZERO : NP_DIGIT;
        } else if (phase == NP_START && ch == '-') {
            phase = NP_NEGATIVE;
        } else if (!integer && (phase == NP_ZERO || phase == NP_DIGIT) && ch == '.') {
            phase = NP_POINT;
        } else if (!integer && (phase == NP_ZERO || phase == NP_DIGIT || phase == NP_FRACTION) &&
                   (ch == 'e' || ch == 'E')) {
            phase = NP_EXP;
        } else if (phase == NP_EXP && (ch == '+' || ch == '-')) {
            phase = NP_SIGN;
        } else {
            return false;
        }
        out = head;
        out.u16 = phase;
        if (has_bounds) {
            SmallBytes sb = get_prefix(head.b);
            if (sb.len >= 22) return false;
            sb.data[sb.len++] = ch;
            const BoundsDef& bd = bounds[head.a];
            if (!possible_prefix(sb, bd)) return false;
            if (phase == NP_DIGIT) {
                const __int128 val = parse_int128(sb.data, sb.len);
                const bool drop =
                    (sb.data[0] == '-' && !bd.has_low && (!bd.has_high || val <= bd.high)) ||
                    (sb.data[0] != '-' && !bd.has_high && (!bd.has_low || val >= bd.low));
                if (drop) {
                    out.flags &= ~uint8_t(2u);
                    out.a = 0;
                    out.b = 0;
                    return true;
                }
            }
            out.b = intern_prefix(sb);
        }
        return true;
    }

    // ---- Character / prefix / escape helpers for literal, string, key ----
    bool step_char_single(const Op& head, uint32_t cp, Op& out) const {
        if (head.tag == OP_LITERAL) {
            const uint32_t len = str_len[head.a];
            if (head.b < len && str_pool_u32[str_off[head.a] + head.b] == cp) {
                out = head;
                out.b = head.b + 1;
                return true;
            }
            return false;
        }
        if (head.tag == OP_STRING) {
            out = head;
            return true;
        }
        // OP_KEY
        const FieldsDef& f = fields[head.a];
        const bool has_cursor = (head.flags & 4u) != 0;
        out = head;
        out.flags |= 2u;  // nonempty = true
        if (has_cursor) {
            uint32_t nb = 0, ne = 0;
            if (find_u32_edge(f, head.b, head.c, head.d, cp, nb, ne)) {
                out.b = nb;
                out.c = ne;
                out.d = head.d + 1;
            } else {
                out.flags &= ~uint8_t(4u);
                out.b = out.c = out.d = 0;
            }
        }
        if (!has_effective_extra(f, head.u16)) {
            if (!(out.flags & 4u) || !span_is_live(f, out.b, out.c, out.seen, out.u16)) {
                return false;
            }
        }
        return true;
    }

    bool step_char_dsml(const Op& head, Op& out) const {
        Op cur = head;
        for (uint32_t cp : vocab->marker_text) {
            if (!step_char_single(cur, cp, cur)) return false;
        }
        out = cur;
        return true;
    }

    // Collect remaining allowed next codepoints for literal / closed key
    template <typename Fn>
    void for_each_remaining_cp(const Op& head, Fn&& fn) const {
        if (head.tag == OP_LITERAL) {
            if (head.b < str_len[head.a]) {
                fn(str_pool_u32[str_off[head.a] + head.b]);
            }
            return;
        }
        // OP_KEY with cursor
        if (!(head.flags & 4u)) return;
        const FieldsDef& f = fields[head.a];
        const uint32_t begin = head.b, end = head.c, depth = head.d;
        uint32_t i = begin;
        while (i < end && f.name_len[i] <= depth) ++i;
        while (i < end) {
            const uint32_t cp = str_pool_u32[f.name_off[i] + depth];
            const uint32_t run_start = i;
            ++i;
            while (i < end && f.name_len[i] > depth &&
                   str_pool_u32[f.name_off[i] + depth] == cp) {
                ++i;
            }
            if (span_is_live(f, run_start, i, head.seen, head.u16)) {
                fn(cp);
            }
        }
    }

    bool key_prefix_ok(const Op& head, const uint8_t* pending, size_t plen) const {
        if (head.tag != OP_LITERAL &&
            (head.tag != OP_KEY || has_effective_extra(fields[head.a], head.u16))) {
            return true;
        }
        bool matched = false;
        for_each_remaining_cp(head, [&](uint32_t cp) {
            if (matched) return;
            uint8_t buf[4];
            const size_t n = encode_utf8(cp, buf);
            if (n >= plen && std::memcmp(buf, pending, plen) == 0) matched = true;
        });
        return matched;
    }

    bool escape_prefix_ok(const Op& dest, const uint8_t* digits, size_t dlen,
                          uint16_t high) const {
        if (dest.tag != OP_LITERAL &&
            (dest.tag != OP_KEY || has_effective_extra(fields[dest.a], dest.u16))) {
            return true;
        }
        bool matched = false;
        for_each_remaining_cp(dest, [&](uint32_t cp) {
            if (matched) return;
            uint32_t n = cp;
            if (high != 0) {
                if (n < 65536u || 0xD800u + ((n - 65536u) >> 10) != high) return;
                n = 0xDC00u + ((n - 65536u) & 1023u);
            } else if (n >= 65536u) {
                n = 0xD800u + ((n - 65536u) >> 10);
            }
            static constexpr char kHex[] = "0123456789abcdef";
            char hex4[4] = {
                kHex[(n >> 12) & 0xF], kHex[(n >> 8) & 0xF],
                kHex[(n >> 4) & 0xF], kHex[n & 0xF]};
            bool ok = true;
            for (size_t i = 0; i < dlen; ++i) {
                uint8_t c = digits[i];
                if (c >= 'A' && c <= 'F') c = c - 'A' + 'a';
                if (c != static_cast<uint8_t>(hex4[i])) { ok = false; break; }
            }
            if (ok) matched = true;
        });
        return matched;
    }

    // ---- _key_end, _escape, _advance ----
    bool key_end(const Op& head, SmallOps& out) const {
        const FieldsDef& f = fields[head.a];
        const bool dsml = (head.flags & 1u) != 0;
        const bool nonempty = (head.flags & 2u) != 0;
        const bool has_cursor = (head.flags & 4u) != 0;
        if (dsml && !nonempty) return false;
        uint64_t seen = head.seen;
        int32_t child = -1;
        if (has_cursor && f.name_len[head.b] == head.d) {
            const uint32_t idx = head.b;
            if (!field_is_possible(f, idx, head.u16) || field_is_seen(f, seen, idx)) {
                return false;
            }
            seen = field_set_seen(f, seen, idx);
            child = f.children[idx];
        } else if (has_effective_extra(f, head.u16)) {
            child = f.extra_rule_id;
        }
        if (child < 0) return false;
        if (!dsml) {
            out.push_back(Op{OP_WS});
            out.push_back(op_colon);
            out.push_back(Op{OP_WS});
        }
        {
            Op val;
            val.tag = OP_VALUE;
            val.a = static_cast<uint32_t>(child);
            val.flags = dsml ? 1u : 0u;
            out.push_back(val);
        }
        if (!dsml) out.push_back(Op{OP_WS});
        {
            Op fld;
            fld.tag = OP_FIELDS;
            fld.a = head.a;
            fld.flags = dsml ? 1u : 0u;  // first = false
            fld.u16 = head.u16;
            fld.seen = seen;
            out.push_back(fld);
        }
        return true;
    }

    bool step_escape(const Op& head, uint8_t x, SmallOps& out) const {
        // head.a = dest_op_id, head.flags = dlen (0xFF = None, 0..3 = digits),
        // head.b = packed digits (up to 4 bytes), head.u16 = high_surrogate
        const Op dest = get_interned_op(head.a);
        const uint8_t dlen = head.flags;
        if (dlen == 0xFFu) {
            uint32_t mapped = 0;
            switch (x) {
                case '"': mapped = '"'; break;
                case '\\': mapped = '\\'; break;
                case '/': mapped = '/'; break;
                case 'b': mapped = '\b'; break;
                case 'f': mapped = '\f'; break;
                case 'n': mapped = '\n'; break;
                case 'r': mapped = '\r'; break;
                case 't': mapped = '\t'; break;
                case 'u': {
                    Op nxt = head;
                    nxt.flags = 0;
                    nxt.b = 0;
                    nxt.u16 = 0;
                    out.push_back(nxt);
                    return true;
                }
                default: return false;
            }
            Op nxt;
            if (!step_char_single(dest, mapped, nxt)) return false;
            out.push_back(nxt);
            return true;
        }
        if (!is_hex(x)) return false;
        uint8_t digits[4];
        for (uint8_t i = 0; i < dlen; ++i) {
            digits[i] = static_cast<uint8_t>((head.b >> (8 * i)) & 0xFFu);
        }
        digits[dlen] = x;
        const uint8_t new_len = dlen + 1;
        const uint16_t high = head.u16;
        if (!escape_prefix_ok(dest, digits, new_len, high)) return false;
        if (high != 0 && digits[0] != 'd' && digits[0] != 'D') return false;
        if (new_len == 2) {
            const uint8_t upper = static_cast<uint8_t>((hex_val(digits[0]) << 4) | hex_val(digits[1]));
            const bool in_low = (upper >= 0xDC && upper <= 0xDF);
            if ((high != 0 && !in_low) || (high == 0 && in_low)) return false;
        }
        if (new_len < 4) {
            Op nxt = head;
            nxt.flags = new_len;
            nxt.b = head.b | (uint32_t(x) << (8 * dlen));
            out.push_back(nxt);
            return true;
        }
        uint32_t n = (uint32_t(hex_val(digits[0])) << 12) |
                     (uint32_t(hex_val(digits[1])) << 8) |
                     (uint32_t(hex_val(digits[2])) << 4) |
                     uint32_t(hex_val(digits[3]));
        if (high != 0) {
            n = 0x10000u + ((uint32_t(high) - 0xD800u) << 10) + (n - 0xDC00u);
        } else if (n >= 0xD800u && n <= 0xDBFFu) {
            out.push_back(op_bs_u);
            Op nxt = head;
            nxt.flags = 0;
            nxt.b = 0;
            nxt.u16 = static_cast<uint16_t>(n);
            out.push_back(nxt);
            return true;
        }
        Op nxt;
        if (!step_char_single(dest, n, nxt)) return false;
        out.push_back(nxt);
        return true;
    }

    bool advance_op(const Op& head, uint8_t x, SmallOps& out) const {
        out.clear();
        switch (head.tag) {
            case OP_BYTES: {
                if (bytes_pool[head.a] != x) return false;
                if (head.b > 1) {
                    Op nxt = head;
                    nxt.a += 1;
                    nxt.b -= 1;
                    out.push_back(nxt);
                }
                return true;
            }
            case OP_DISPATCH: {
                const FieldsDef& idx = fields[head.a];
                uint32_t nb = 0, ne = 0;
                if (!find_byte_edge(idx, head.b, head.c, head.d, x, nb, ne)) return false;
                const uint32_t nd = head.d + 1;
                if (idx.name_len[nb] == nd) {
                    out.push_back(Op{OP_NEWLINE});
                    Op body;
                    body.tag = OP_BODY;
                    body.a = static_cast<uint32_t>(idx.children[nb]);
                    out.push_back(body);
                } else {
                    Op nxt = head;
                    nxt.b = nb;
                    nxt.c = ne;
                    nxt.d = nd;
                    out.push_back(nxt);
                }
                return true;
            }
            case OP_WS:
                if (!is_space(x)) return false;
                out.push_back(head);
                return true;
            case OP_NEWLINE:
                return x == '\n';
            case OP_NUM: {
                Op nxt;
                if (!step_digit(head, x, nxt)) return false;
                out.push_back(nxt);
                return true;
            }
            case OP_ESCAPE:
                return step_escape(head, x, out);
            case OP_CONT: {
                // flags = rem(bits 0..1) | plen(bits 2..3);
                // u16 = low(lo8) | (high << 8); a = dest_op_id; b = packed pending bytes
                const uint8_t rem = head.flags & 3u;
                const uint8_t plen = (head.flags >> 2) & 3u;
                const uint8_t low = static_cast<uint8_t>(head.u16 & 0xFFu);
                const uint8_t high = static_cast<uint8_t>((head.u16 >> 8) & 0xFFu);
                if (x < low || x > high) return false;
                uint8_t pending[4];
                for (uint8_t i = 0; i < plen; ++i) {
                    pending[i] = static_cast<uint8_t>((head.b >> (8 * i)) & 0xFFu);
                }
                pending[plen] = x;
                const uint8_t nplen = plen + 1;
                const Op dest = get_interned_op(head.a);
                if (rem > 1) {
                    if (!key_prefix_ok(dest, pending, nplen)) return false;
                    Op nxt = head;
                    nxt.flags = static_cast<uint8_t>((rem - 1) | (nplen << 2));
                    nxt.u16 = static_cast<uint16_t>(128u | (191u << 8));
                    nxt.b = head.b | (uint32_t(x) << (8 * plen));
                    out.push_back(nxt);
                    return true;
                }
                if (dest.tag == OP_RAW) {
                    out.push_back(dest);
                    return true;
                }
                const uint32_t cp = decode_utf8(pending, nplen);
                Op nxt;
                if (!step_char_single(dest, cp, nxt)) return false;
                out.push_back(nxt);
                return true;
            }
            case OP_RAW: {
                const uint32_t k = head.a;
                if (x == vocab->end_param[k]) {
                    if (k + 1 < vocab->end_param.size()) {
                        Op nxt;
                        nxt.tag = OP_RAW;
                        nxt.a = k + 1;
                        out.push_back(nxt);
                    }
                    return true;
                }
                if (x == kMarkByte || x < 128u) {
                    Op nxt;
                    nxt.tag = OP_RAW;
                    nxt.a = (x == vocab->end_param.front()) ? 1u : 0u;
                    out.push_back(nxt);
                    return true;
                }
                Utf8Lead lead;
                if (utf8_lead(x, lead)) {
                    Op raw0;
                    raw0.tag = OP_RAW;
                    raw0.a = 0;
                    Op cont;
                    cont.tag = OP_CONT;
                    cont.flags = static_cast<uint8_t>(lead.rem | (1u << 2));
                    cont.u16 = static_cast<uint16_t>(lead.low | (uint16_t(lead.high) << 8));
                    cont.a = intern_op(raw0);
                    cont.b = x;
                    out.push_back(cont);
                    return true;
                }
                return false;
            }
            case OP_STRING:
            case OP_LITERAL:
            case OP_KEY: {
                const bool dsml = (head.tag == OP_KEY) && ((head.flags & 1u) != 0);
                if (x == '"') {
                    if (head.tag == OP_LITERAL) {
                        return head.b == str_len[head.a];
                    }
                    if (head.tag == OP_STRING) return true;
                    return key_end(head, out);
                }
                if (dsml && (is_name_bad(x) || x == kMarkByte)) return false;
                if (!dsml) {
                    if (x < 32u) return false;
                    if (x == '\\') {
                        if (!escape_prefix_ok(head, nullptr, 0, 0)) return false;
                        Op esc;
                        esc.tag = OP_ESCAPE;
                        esc.flags = 0xFFu;
                        esc.a = intern_op(head);
                        out.push_back(esc);
                        return true;
                    }
                    if (x == kMarkByte) {
                        Op nxt;
                        if (!step_char_dsml(head, nxt)) return false;
                        out.push_back(nxt);
                        return true;
                    }
                }
                if (x < 128u) {
                    Op nxt;
                    if (!step_char_single(head, x, nxt)) return false;
                    out.push_back(nxt);
                    return true;
                }
                Utf8Lead lead;
                if (utf8_lead(x, lead) && key_prefix_ok(head, &x, 1)) {
                    Op cont;
                    cont.tag = OP_CONT;
                    cont.flags = static_cast<uint8_t>(lead.rem | (1u << 2));
                    cont.u16 = static_cast<uint16_t>(lead.low | (uint16_t(lead.high) << 8));
                    cont.a = intern_op(head);
                    cont.b = x;
                    out.push_back(cont);
                    return true;
                }
                return false;
            }
            default:
                return false;
        }
    }

    // ---- _branches & _expand ----
    void push_value_branches(const Op& op, const Path& path, std::vector<Path>& todo) const {
        const RuleDef& rule = rules[op.a];
        const bool dsml = (op.flags & 1u) != 0;
        uint16_t remaining = kUnboundedDepth;
        if (path.size() + rule.threshold > kMaxDepth) {
            uint32_t enclosing = 0;
            for (const auto& p_op : path) {
                if (p_op.tag == OP_ARRAY || (p_op.tag == OP_FIELDS && !(p_op.flags & 1u))) {
                    ++enclosing;
                }
            }
            remaining = static_cast<uint16_t>(enclosing <= kMaxDepth ? (kMaxDepth - enclosing) : 0);
        }
        auto emit = [&](const Op* prefix_ops, size_t prefix_len, bool is_string) {
            Path np;
            np.reserve(prefix_len + 4 + path.size());
            if (!dsml) {
                np.insert(np.end(), prefix_ops, prefix_ops + prefix_len);
            } else if (!is_string) {
                np.push_back(op_json_tail);
                np.push_back(Op{OP_WS});
                np.insert(np.end(), prefix_ops, prefix_ops + prefix_len);
                np.push_back(Op{OP_WS});
                np.push_back(op_end_param_nl);
            } else if (prefix_len > 0 && prefix_ops[0].tag != OP_BYTES) {
                np.push_back(op_raw_tail);
                np.insert(np.end(), prefix_ops, prefix_ops + prefix_len);
                np.push_back(op_nl);
            } else {
                np.push_back(op_raw_tail);
                np.insert(np.end(), prefix_ops, prefix_ops + prefix_len);
                np.push_back(op_end_param_nl);
            }
            np.insert(np.end(), path.begin() + 1, path.end());
            todo.push_back(std::move(np));
        };

        for (const auto& e : rule.entries) {
            if (remaining != kUnboundedDepth && e.min_depth > remaining) continue;
            switch (e.kind) {
                case EK_QUOTED:
                    if (dsml) {
                        Path np;
                        np.reserve(6 + path.size());
                        np.push_back(op_json_tail);
                        np.push_back(Op{OP_WS});
                        np.push_back(op_quote);
                        np.push_back(Op{OP_STRING});
                        np.push_back(Op{OP_WS});
                        np.push_back(op_end_param_nl);
                        np.insert(np.end(), path.begin() + 1, path.end());
                        todo.push_back(std::move(np));
                    }
                    break;
                case EK_CONST_STR: {
                    if (!dsml) {
                        Op lit;
                        lit.tag = OP_LITERAL;
                        lit.a = static_cast<uint32_t>(e.data_id);
                        lit.b = 0;
                        Op seq[2] = {op_quote, lit};
                        emit(seq, 2, true);
                    } else {
                        // In DSML raw string, data_id points to UTF-8 bytes in bytes_pool
                        // We store DSML const string bytes right in bytes_pool? Wait: encode_utf8
                        // Easier: str_pool_u32 -> encode to UTF-8 bytes slice stored in bytes_pool
                        // Actually, const string in DSML uses EK_CONST_JSON? No, let's check:
                        // If data_id encodes bytes_off/bytes_len or we store UTF-8 bytes separately.
                        // We store const_str_bytes_op on a small table in NativeProgram!
                        const uint32_t s_id = static_cast<uint32_t>(e.data_id);
                        if (str_len[s_id] == 0) {
                            emit(nullptr, 0, true);
                        } else {
                            // Lookup pre-encoded UTF-8 Op for s_id
                            const Op& bop = const_str_utf8_ops[s_id];
                            emit(&bop, 1, true);
                        }
                    }
                    break;
                }
                case EK_CONST_JSON: {
                    const Op& bop = const_json_ops[static_cast<size_t>(e.data_id)];
                    emit(&bop, 1, false);
                    break;
                }
                case EK_STRING: {
                    if (dsml) {
                        Op raw0;
                        raw0.tag = OP_RAW;
                        raw0.a = 0;
                        emit(&raw0, 1, true);
                    } else {
                        Op seq[2] = {op_quote, Op{OP_STRING}};
                        emit(seq, 2, true);
                    }
                    break;
                }
                case EK_OBJECT: {
                    Op fld;
                    fld.tag = OP_FIELDS;
                    fld.a = static_cast<uint32_t>(e.data_id);
                    fld.flags = 2u;  // dsml=false, first=true
                    fld.u16 = remaining;
                    fld.seen = 0;
                    Op seq[3] = {op_lbrace, Op{OP_WS}, fld};
                    emit(seq, 3, false);
                    break;
                }
                case EK_ARRAY: {
                    const ArrayDef& arr = arrays[static_cast<size_t>(e.data_id)];
                    uint32_t hi_ov = kInvalidId;
                    if (remaining != kUnboundedDepth) {
                        uint32_t limit = kInvalidId;
                        for (uint32_t i = 0; i < arr.prefix_depths.size(); ++i) {
                            if (arr.prefix_depths[i] >= remaining) { limit = i; break; }
                        }
                        if (limit == kInvalidId && arr.item_depth >= remaining) {
                            limit = static_cast<uint32_t>(arr.prefix_depths.size());
                        }
                        if (limit != kInvalidId && (!arr.has_high || limit < arr.high)) {
                            hi_ov = limit;
                        }
                    }
                    Op aop;
                    aop.tag = OP_ARRAY;
                    aop.a = static_cast<uint32_t>(e.data_id);
                    aop.b = 0;
                    aop.c = hi_ov;
                    Op seq[3] = {op_lbrack, Op{OP_WS}, aop};
                    emit(seq, 3, false);
                    break;
                }
                case EK_NULL:
                    emit(&op_null, 1, false);
                    break;
                case EK_BOOL:
                    emit(&op_true, 1, false);
                    emit(&op_false, 1, false);
                    break;
                case EK_NUMBER:
                case EK_INTEGER: {
                    Op num;
                    num.tag = OP_NUM;
                    const bool is_int = (e.kind == EK_INTEGER);
                    const bool has_bd = (e.data_id >= 0);
                    num.flags = static_cast<uint8_t>((is_int ? 1u : 0u) | (has_bd ? 2u : 0u));
                    num.u16 = NP_START;
                    num.a = has_bd ? static_cast<uint32_t>(e.data_id) : 0u;
                    num.b = 0;
                    emit(&num, 1, false);
                    break;
                }
            }
        }
    }

    std::vector<Op> const_str_utf8_ops;
    std::vector<Op> const_json_ops;

    void expand_paths(std::vector<Path>& todo, State& out) const {
        out.clear();
        while (!todo.empty()) {
            admission.charge(todo.size() + out.size());
            Path path = std::move(todo.back());
            todo.pop_back();
            if (path.empty() || path[0].tag == OP_BYTES) {
                out.push_back(std::move(path));
                continue;
            }
            const Op head = path[0];
            switch (head.tag) {
                case OP_VALUE:
                    push_value_branches(head, path, todo);
                    break;
                case OP_FIELDS: {
                    const FieldsDef& f = fields[head.a];
                    const bool dsml = (head.flags & 1u) != 0;
                    const bool first = (head.flags & 2u) != 0;
                    if (all_required_seen(f, head.seen)) {
                        Path np;
                        np.reserve(path.size());
                        if (!dsml) np.push_back(op_rbrace);
                        np.insert(np.end(), path.begin() + 1, path.end());
                        todo.push_back(std::move(np));
                    }
                    if (has_effective_extra(f, head.u16) ||
                        any_unseen_possible(f, head.seen, head.u16)) {
                        Path np;
                        np.reserve(path.size() + 3);
                        if (dsml) {
                            np.push_back(op_param);
                        } else if (first) {
                            np.push_back(op_quote);
                        } else {
                            np.push_back(op_comma);
                            np.push_back(Op{OP_WS});
                            np.push_back(op_quote);
                        }
                        Op key;
                        key.tag = OP_KEY;
                        key.a = head.a;
                        key.flags = static_cast<uint8_t>((dsml ? 1u : 0u) |
                                                         (f.num_fields > 0 ? 4u : 0u));
                        key.u16 = head.u16;
                        key.b = 0;
                        key.c = f.num_fields;
                        key.d = 0;
                        key.seen = head.seen;
                        np.push_back(key);
                        np.insert(np.end(), path.begin() + 1, path.end());
                        todo.push_back(std::move(np));
                    }
                    break;
                }
                case OP_ARRAY: {
                    const ArrayDef& arr = arrays[head.a];
                    const uint32_t count = head.b;
                    const bool has_high = arr.has_high || head.c != kInvalidId;
                    const uint32_t high = (head.c != kInvalidId)
                                              ? (arr.has_high ? std::min(arr.high, head.c) : head.c)
                                              : arr.high;
                    if (count >= arr.low) {
                        Path np;
                        np.reserve(path.size());
                        np.push_back(op_rbrack);
                        np.insert(np.end(), path.begin() + 1, path.end());
                        todo.push_back(std::move(np));
                    }
                    if (!has_high || count < high) {
                        const int32_t child = (count < arr.prefix_rules.size())
                                                  ? arr.prefix_rules[count]
                                                  : arr.item_rule_id;
                        const uint32_t nxt_count =
                            has_high
                                ? (count + 1)
                                : std::min<uint32_t>(
                                      count + 1,
                                      std::max<uint32_t>(
                                          {static_cast<uint32_t>(arr.prefix_rules.size()),
                                           arr.low, 1u}));
                        Path np;
                        np.reserve(path.size() + 4);
                        if (count > 0) {
                            np.push_back(op_comma);
                            np.push_back(Op{OP_WS});
                        }
                        Op val;
                        val.tag = OP_VALUE;
                        val.a = static_cast<uint32_t>(child);
                        val.flags = 0;
                        np.push_back(val);
                        np.push_back(Op{OP_WS});
                        Op aop = head;
                        aop.b = nxt_count;
                        np.push_back(aop);
                        np.insert(np.end(), path.begin() + 1, path.end());
                        todo.push_back(std::move(np));
                    }
                    break;
                }
                case OP_CALLS: {
                    const FieldsDef& idx = fields[head.a];
                    Path np;
                    np.reserve(path.size() + 3);
                    np.push_back(op_open);
                    Op disp;
                    disp.tag = OP_DISPATCH;
                    disp.a = head.a;
                    disp.b = 0;
                    disp.c = idx.num_fields;
                    disp.d = 0;
                    np.push_back(disp);
                    np.push_back(op_end_invoke);
                    Op end_op;
                    end_op.tag = OP_END;
                    end_op.a = (head.flags & 1u) ? head.a : kInvalidId;
                    end_op.flags = head.flags;
                    np.push_back(end_op);
                    np.insert(np.end(), path.begin() + 1, path.end());
                    todo.push_back(std::move(np));
                    break;
                }
                case OP_BODY: {
                    for (uint32_t fid : bodies[head.a]) {
                        Path np;
                        np.reserve(path.size());
                        Op fld;
                        fld.tag = OP_FIELDS;
                        fld.a = fid;
                        fld.flags = 3u;  // dsml=true, first=true
                        fld.u16 = kUnboundedDepth;
                        np.push_back(fld);
                        np.insert(np.end(), path.begin() + 1, path.end());
                        todo.push_back(std::move(np));
                    }
                    break;
                }
                case OP_END: {
                    {
                        Path np;
                        np.reserve(path.size());
                        np.push_back(op_end_group);
                        np.insert(np.end(), path.begin() + 1, path.end());
                        todo.push_back(std::move(np));
                    }
                    if (head.a != kInvalidId) {
                        Path np;
                        np.reserve(path.size());
                        Op calls;
                        calls.tag = OP_CALLS;
                        calls.a = head.a;
                        calls.flags = head.flags;
                        np.push_back(calls);
                        np.insert(np.end(), path.begin() + 1, path.end());
                        todo.push_back(std::move(np));
                    }
                    break;
                }
                default: {
                    if (head.tag == OP_WS || head.tag == OP_NEWLINE ||
                        (head.tag == OP_NUM && number_complete(head))) {
                        Path rest(path.begin() + 1, path.end());
                        todo.push_back(std::move(rest));
                    }
                    out.push_back(std::move(path));
                    break;
                }
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }

    // ---- _consume ----
    State consume_bytes(const State& state, const uint8_t* piece, size_t len) const {
        State cur = state;
        State next;
        std::vector<Path> todo;
        SmallOps adv;
        for (size_t i = 0; i < len; ++i) {
            const uint8_t x = piece[i];
            todo.clear();
            for (const auto& path : cur) {
                if (!path.empty() && advance_op(path[0], x, adv)) {
                    Path np;
                    np.reserve(adv.size() + path.size() - 1);
                    np.insert(np.end(), adv.begin(), adv.end());
                    np.insert(np.end(), path.begin() + 1, path.end());
                    todo.push_back(std::move(np));
                }
            }
            expand_paths(todo, next);
            cur.swap(next);
            if (cur.empty()) break;
        }
        return cur;
    }

    bool consume_single_path_nonempty(const Path& path, const uint8_t* piece, size_t len) const {
        admission.charge();
        State& cur = tls_scratch.cur_state;
        State& next = tls_scratch.next_state;
        std::vector<Path>& todo = tls_scratch.consume_todo;
        cur.clear();
        cur.push_back(path);
        SmallOps adv;
        for (size_t i = 0; i < len; ++i) {
            const uint8_t x = piece[i];
            todo.clear();
            for (const auto& p : cur) {
                if (!p.empty() && advance_op(p[0], x, adv)) {
                    Path np;
                    np.reserve(adv.size() + p.size() - 1);
                    np.insert(np.end(), adv.begin(), adv.end());
                    np.insert(np.end(), p.begin() + 1, p.end());
                    todo.push_back(std::move(np));
                }
            }
            expand_paths(todo, next);
            cur.swap(next);
            if (cur.empty()) return false;
        }
        return !cur.empty();
    }

    // ---- _first & _walk ----
    // Fill a 256-bit byte mask of candidate first bytes (returns false if ALL children of node)
    bool first_byte_mask(const Op& head, uint64_t mask[4]) const {
        mask[0] = mask[1] = mask[2] = mask[3] = 0;
        auto set_b = [&](uint8_t b) { mask[b >> 6] |= (1ULL << (b & 63)); };
        switch (head.tag) {
            case OP_BYTES:
                set_b(bytes_pool[head.a]);
                return true;
            case OP_DISPATCH: {
                const FieldsDef& idx = fields[head.a];
                uint32_t i = head.b;
                while (i < head.c && idx.name_len[i] <= head.d) ++i;
                while (i < head.c) {
                    const uint8_t b = bytes_pool[idx.name_off[i] + head.d];
                    set_b(b);
                    ++i;
                    while (i < head.c && idx.name_len[i] > head.d &&
                           bytes_pool[idx.name_off[i] + head.d] == b) {
                        ++i;
                    }
                }
                return true;
            }
            case OP_WS:
                set_b(' '); set_b('\n'); set_b('\r'); set_b('\t');
                return true;
            case OP_NEWLINE:
                set_b('\n');
                return true;
            case OP_NUM: {
                static constexpr uint8_t kNumChars[15] = {
                    '0','1','2','3','4','5','6','7','8','9','+','-','.','e','E'};
                Op tmp;
                for (uint8_t c : kNumChars) {
                    if (step_digit(head, c, tmp)) set_b(c);
                }
                return true;
            }
            case OP_ESCAPE: {
                if (head.flags == 0xFFu) {
                    static constexpr uint8_t kEsc[9] = {'"','\\','/','b','f','n','r','t','u'};
                    for (uint8_t c : kEsc) set_b(c);
                } else {
                    static constexpr uint8_t kHex[22] = {
                        '0','1','2','3','4','5','6','7','8','9',
                        'a','b','c','d','e','f','A','B','C','D','E','F'};
                    for (uint8_t c : kHex) set_b(c);
                }
                return true;
            }
            case OP_LITERAL:
                set_b('"');
                set_b('\\');
                for_each_remaining_cp(head, [&](uint32_t cp) { set_b(first_utf8_byte(cp)); });
                return true;
            case OP_KEY:
                if (!has_effective_extra(fields[head.a], head.u16)) {
                    set_b('"');
                    set_b('\\');
                    for_each_remaining_cp(head, [&](uint32_t cp) { set_b(first_utf8_byte(cp)); });
                    return true;
                }
                return false;
            default:
                return false;
        }
    }

    inline void mark_node_tokens(uint32_t node, uint32_t* valid) const noexcept {
        const uint32_t lo = vocab->tok_offsets[node];
        const uint32_t hi = vocab->tok_offsets[node + 1];
        for (uint32_t i = lo; i < hi; ++i) {
            const uint32_t tid = static_cast<uint32_t>(vocab->tok_ids[i]);
            valid[tid >> 5] |= (1u << (tid & 31));
        }
    }

    void walk_trie(uint32_t node, const Path& path, uint32_t* valid, size_t depth = 0) const {
        admission.charge();
        if (path.empty()) return;
        const Op& head = path[0];
        SmallOps adv;

        auto visit_edge = [&](uint8_t x, uint32_t child) {
            if (x == kMarkByte) return;
            const size_t ops_mark = tls_scratch.local_ops.size();
            const size_t pref_mark = tls_scratch.local_prefixes.size();
            const size_t bits_mark = tls_scratch.local_bitsets.size();
            if (!advance_op(head, x, adv)) {
                tls_scratch.local_ops.resize(ops_mark);
                tls_scratch.local_prefixes.resize(pref_mark);
                tls_scratch.local_bitsets.resize(bits_mark);
                return;
            }
            mark_node_tokens(child, valid);
            if (vocab->edge_offsets[child] != vocab->edge_offsets[child + 1]) {
                WalkFrame& fr = tls_scratch.frame(depth);
                Path& next_path = fr.next_path;
                next_path.clear();
                next_path.reserve(adv.size() + path.size() - 1);
                next_path.insert(next_path.end(), adv.begin(), adv.end());
                next_path.insert(next_path.end(), path.begin() + 1, path.end());
                if (!next_path.empty()) {
                    const OpTag nt = next_path[0].tag;
                    if (nt == OP_BYTES || nt == OP_STRING || nt == OP_RAW ||
                        nt == OP_LITERAL || nt == OP_KEY || nt == OP_ESCAPE ||
                        nt == OP_CONT || nt == OP_DISPATCH) {
                        walk_trie(child, next_path, valid, depth + 1);
                    } else {
                        fr.todo.clear();
                        fr.todo.push_back(next_path);
                        expand_paths(fr.todo, fr.tails);
                        for (const Path& tail : fr.tails) {
                            walk_trie(child, tail, valid, depth + 1);
                        }
                    }
                }
            }
            tls_scratch.local_ops.resize(ops_mark);
            tls_scratch.local_prefixes.resize(pref_mark);
            tls_scratch.local_bitsets.resize(bits_mark);
        };

        // Fast path for single byte literal
        if (head.tag == OP_BYTES) {
            const uint8_t b = bytes_pool[head.a];
            if (b != kMarkByte) {
                const uint32_t child = vocab->find_child(node, b);
                if (child != kInvalidId) visit_edge(b, child);
            }
            return;
        }
        uint64_t mask[4];
        const bool restricted = first_byte_mask(head, mask);
        const uint32_t elo = vocab->edge_offsets[node];
        const uint32_t ehi = vocab->edge_offsets[node + 1];
        if (!restricted) {
            for (uint32_t i = elo; i < ehi; ++i) {
                visit_edge(vocab->edge_bytes[i], vocab->edge_children[i]);
            }
            return;
        }
        // Choose smaller iteration: node edges vs set bits in mask
        const uint32_t pop = static_cast<uint32_t>(
            __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
            __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]));
        if (pop < (ehi - elo)) {
            for (int w = 0; w < 4; ++w) {
                uint64_t m = mask[w];
                while (m) {
                    const uint8_t b = static_cast<uint8_t>(w * 64 + __builtin_ctzll(m));
                    m &= m - 1;
                    if (b == kMarkByte) continue;
                    const uint32_t child = vocab->find_child(node, b);
                    if (child != kInvalidId) visit_edge(b, child);
                }
            }
        } else {
            for (uint32_t i = elo; i < ehi; ++i) {
                const uint8_t b = vocab->edge_bytes[i];
                if ((mask[b >> 6] >> (b & 63)) & 1ULL) {
                    visit_edge(b, vocab->edge_children[i]);
                }
            }
        }
    }

    inline void or_bits(uint32_t* dst, const std::vector<uint32_t>& src) const noexcept {
        const size_t w = vocab->words;
        const uint32_t* s = src.data();
        for (size_t i = 0; i < w; ++i) dst[i] |= s[i];
    }

    // A token can extend beyond a literal into the next operation. Delegate
    // that boundary to the full VM unless the trie has no continuation.
    bool literal_row(const Path& path, std::vector<uint32_t>& valid,
                     int32_t& count, int32_t& forced) const {
        const Op& head = path.front();
        uint32_t node = 0;
        count = 0;
        forced = -1;
        auto emit = [&](uint32_t t) {
            if (t >= vocab->vocab_size || vocab->is_default_banned[t] || is_reserved[t])
                return;
            const uint32_t bit = 1u << (t & 31);
            if (!(allowed_bits[t >> 5] & bit)) return;
            if (++count == 1) {
                forced = static_cast<int32_t>(t);
            } else {
                if (count == 2) {
                    valid.assign(vocab->words, 0u);
                    valid[forced >> 5] |= 1u << (forced & 31);
                    forced = -1;
                }
                valid[t >> 5] |= bit;
            }
        };
        for (uint32_t i = 0; i < head.b; ++i) {
            const uint8_t byte = bytes_pool[head.a + i];
            if (byte == kMarkByte) {
                if (!i) emit(vocab->dsml_id);
                break;
            }
            node = vocab->find_child(node, byte);
            if (node == kInvalidId) break;
            if (i + 1 == head.b && path.size() > 1 &&
                vocab->edge_offsets[node] != vocab->edge_offsets[node + 1]) {
                return false;
            }
            for (auto j = vocab->tok_offsets[node]; j < vocab->tok_offsets[node + 1]; ++j)
                emit(vocab->tok_ids[j]);
        }
        // Consumers require a dense allow mask even when the hint is suppressed.
        if (count <= 1) {
            valid.assign(vocab->words, 0u);
            if (count) valid[forced >> 5] = 1u << (forced & 31);
        }
        return true;
    }

    void compute_row(const State& state, std::vector<uint32_t>& valid,
                     int32_t& out_count, int32_t& out_forced) const {
        EphemeralScope ephem(true);
        if (state.size() == 1 && !state[0].empty() && state[0][0].tag == OP_BYTES &&
            literal_row(state[0], valid, out_count, out_forced)) return;
        const size_t W = vocab->words;
        valid.assign(W, 0u);
        uint32_t* vptr = valid.data();
        std::vector<uint32_t>& tmp_raw = tls_scratch.tmp_raw;
        std::vector<Path>& todo = tls_scratch.top_todo;
        State& tails = tls_scratch.top_tails;
        SmallOps close_ops;

        for (const auto& path : state) {
            if (path.empty()) {
                if (vocab->eos_id >= 0 && static_cast<uint32_t>(vocab->eos_id) < vocab->vocab_size) {
                    vptr[vocab->eos_id >> 5] |= (1u << (vocab->eos_id & 31));
                }
                continue;
            }
            const Op& head = path[0];
            if (head.tag == OP_WS) {
                or_bits(vptr, vocab->whitespace_bits);
                todo.clear();
                todo.emplace_back(path.begin() + 1, path.end());
                expand_paths(todo, tails);
                for (const auto& tail : tails) {
                    if (!tail.empty() && tail[0].tag != OP_WS) {
                        for (uint32_t node : vocab->after_space) {
                            walk_trie(node, tail, vptr);
                        }
                    }
                }
                continue;
            }
            if (head.tag == OP_RAW) {
                if (head.a < 3u) {
                    or_bits(vptr, vocab->raw_bits);
                    continue;
                }
                tmp_raw = vocab->raw_bits;
                for (const auto& ref : vocab->close_entries[head.a]) {
                    const bool ok = consume_single_path_nonempty(
                        path, vocab->piece_pool.data() + ref.off, ref.len);
                    const uint32_t t = static_cast<uint32_t>(ref.token);
                    if (ok) tmp_raw[t >> 5] |= (1u << (t & 31));
                    else tmp_raw[t >> 5] &= ~(1u << (t & 31));
                }
                or_bits(vptr, tmp_raw);
                continue;
            }
            if (head.tag == OP_NUM && !(head.flags & 2u)) {
                const uint32_t is_int = head.flags & 1u;
                const uint32_t phase = head.u16;
                or_bits(vptr, vocab->num_bits[is_int][phase]);
                for (const auto& ref : vocab->num_edges[is_int][phase]) {
                    const uint32_t t = static_cast<uint32_t>(ref.token);
                    if (!((vptr[t >> 5] >> (t & 31)) & 1u) &&
                        consume_single_path_nonempty(
                            path, vocab->piece_pool.data() + ref.off, ref.len)) {
                        vptr[t >> 5] |= (1u << (t & 31));
                    }
                }
                continue;
            }
            if (head.tag == OP_STRING ||
                (head.tag == OP_KEY && !(head.flags & 1u) &&
                 has_effective_extra(fields[head.a], head.u16) && !(head.flags & 4u))) {
                or_bits(vptr, vocab->text_bits);
                close_ops.clear();
                bool ok = true;
                if (head.tag == OP_KEY) ok = key_end(head, close_ops);
                if (ok) {
                    Path combined;
                    combined.reserve(close_ops.size() + path.size() - 1);
                    combined.insert(combined.end(), close_ops.begin(), close_ops.end());
                    combined.insert(combined.end(), path.begin() + 1, path.end());
                    todo.clear();
                    todo.push_back(std::move(combined));
                    expand_paths(todo, tails);
                    for (const auto& tail : tails) {
                        if (tail.empty()) continue;
                        uint64_t mask[4];
                        const bool restricted = first_byte_mask(tail[0], mask);
                        auto check_bucket = [&](uint8_t b) {
                            for (const auto& ref : vocab->string_tails[b]) {
                                const uint32_t t = static_cast<uint32_t>(ref.token);
                                if (!((vptr[t >> 5] >> (t & 31)) & 1u) &&
                                    consume_single_path_nonempty(
                                        tail, vocab->piece_pool.data() + ref.off, ref.len)) {
                                    vptr[t >> 5] |= (1u << (t & 31));
                                }
                            }
                        };
                        if (!restricted) {
                            for (int b = 0; b < 256; ++b) {
                                if (!vocab->string_tails[b].empty()) check_bucket(static_cast<uint8_t>(b));
                            }
                        } else {
                            for (int w = 0; w < 4; ++w) {
                                uint64_t m = mask[w];
                                while (m) {
                                    const uint8_t b = static_cast<uint8_t>(w * 64 + __builtin_ctzll(m));
                                    m &= m - 1;
                                    if (!vocab->string_tails[b].empty()) check_bucket(b);
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if (head.tag == OP_KEY && has_effective_extra(fields[head.a], head.u16)) {
                const bool dsml = (head.flags & 1u) != 0;
                const auto& base = dsml ? vocab->name_bits : vocab->string_bits;
                const auto& cands = dsml ? vocab->name_ends : vocab->string_ends;
                or_bits(vptr, base);
                for (const auto& ref : cands) {
                    const uint32_t t = static_cast<uint32_t>(ref.token);
                    if (!((vptr[t >> 5] >> (t & 31)) & 1u) &&
                        consume_single_path_nonempty(
                            path, vocab->piece_pool.data() + ref.off, ref.len)) {
                        vptr[t >> 5] |= (1u << (t & 31));
                    }
                }
                continue;
            }
            walk_trie(0, path, vptr);
        }

        if (vocab->dsml_id >= 0 && static_cast<uint32_t>(vocab->dsml_id) < vocab->vocab_size) {
            const State dsml_next = consume_bytes(state, &kMarkByte, 1);
            const uint32_t t = static_cast<uint32_t>(vocab->dsml_id);
            if (!dsml_next.empty()) vptr[t >> 5] |= (1u << (t & 31));
            else vptr[t >> 5] &= ~(1u << (t & 31));
        }

        const uint32_t* allow = allowed_bits.data();
#if defined(__x86_64__)
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) {
            out_count = filter_words(vptr, allow, W, out_forced);
            return;
        }
#endif
        for (size_t i = 0; i < W; ++i) vptr[i] &= allow[i];
        out_count = classify(vptr, vocab->vocab_size, 0, nullptr, out_forced);
    }

    MaskRef cached_mask(uint64_t id) const {
        std::shared_lock lock(lru_mu);
        auto it = lru_map.find(id);
        return it == lru_map.end() ? nullptr : it->second->second;
    }

    int fill_mask_cached(uint64_t state_id, uint32_t* out_mask,
                         int32_t& out_count, int32_t& out_forced) const {
        if (state_id == 0) return -1;
        if (auto hit = cached_mask(state_id)) {
            std::memcpy(out_mask, hit->words.data(), hit->words.size() * sizeof(uint32_t));
            out_count = hit->count;
            out_forced = hit->forced;
            return 0;
        }
        State state;
        if (!get_state(state_id, state)) return -1;
        CachedMask cm;
        compute_row(state, cm.words, cm.count, cm.forced);
        std::memcpy(out_mask, cm.words.data(), cm.words.size() * sizeof(uint32_t));
        out_count = cm.count;
        out_forced = cm.forced;
        {
            std::unique_lock<std::shared_mutex> ulock(rw_mu);
            if (state_id < states.size() && states[state_id].alive &&
                states[state_id].state == state) {
                uint64_t evicted_id = 0;
                {
                    std::unique_lock llock(lru_mu);
                    auto it = lru_map.find(state_id);
                    if (it == lru_map.end()) {
                        lru.emplace_front(state_id, std::make_shared<const CachedMask>(std::move(cm)));
                        try {
                            lru_map.emplace(state_id, lru.begin());
                        } catch (...) {
                            lru.pop_front();
                            throw;
                        }
                        states[static_cast<size_t>(state_id)].in_lru = true;
                        if (lru.size() > kMaskCacheCap) {
                            evicted_id = lru.back().first;
                            lru_map.erase(evicted_id);
                            lru.pop_back();
                        }
                    }
                }
                if (evicted_id != 0 && evicted_id < states.size()) {
                    states[static_cast<size_t>(evicted_id)].in_lru = false;
                    reclaim_slot_locked(evicted_id);
                }
            }
        }
        return 0;
    }

    int64_t accept_token(uint64_t state_id, int32_t token) const {
        if (state_id == 0 || token < 0 || static_cast<uint32_t>(token) >= vocab->vocab_size) {
            return -1;
        }
        if (vocab->is_default_banned[token] || is_reserved[token]) return -1;
        State state;
        {
            std::shared_lock lock(rw_mu);
            if (state_id >= states.size() || !states[state_id].alive) return -1;
            const auto& src = states[state_id].state;
            if (!admission.active && (vocab->loop_kinds[token] & loop_kind(src))) {
                // The caller holds its input reference until accept returns.
                lock.unlock();
                retain_state(state_id);
                return static_cast<int64_t>(state_id);
            }
            state = src;
        }
        if (token == vocab->eos_id) {
            for (const auto& p : state) {
                if (p.empty()) return 0;  // terminated
            }
            return -1;
        }
        const uint32_t poff = vocab->tok_piece_offsets[token];
        const uint32_t plen = vocab->tok_piece_offsets[token + 1] - poff;
        if (plen == 0) return -1;
        const uint8_t* pbytes = vocab->tok_piece_bytes.data() + poff;
        if (token != vocab->dsml_id) {
            if (std::memchr(pbytes, kMarkByte, plen) != nullptr) return -1;
        }
        EphemeralScope perm(false);
        State nxt = consume_bytes(state, pbytes, plen);
        if (nxt.empty()) return -1;
        // Trailing whitespace collapse: {(), (_WS,)} -> {()}
        if (nxt.size() == 2 && nxt[0].empty() && nxt[1].size() == 1 && nxt[1][0].tag == OP_WS) {
            nxt.pop_back();
        }
        return static_cast<int64_t>(intern_state(std::move(nxt), /*retain=*/true));
    }

    // Step an ephemeral state in-place without interning into global state tables.
    // Returns: 1 = accepted non-terminal, 0 = accepted EOS (terminated), -1 = rejected.
    // When `unchanged != nullptr`, sets `*unchanged = true` iff the resulting state
    // equals the prior state (e.g., staying inside an OP_STRING / OP_RAW self-loop).
    int step_state_ephemeral(State& state, int32_t token, bool* unchanged = nullptr) const {
        if (unchanged) *unchanged = false;
        if (token < 0 || static_cast<uint32_t>(token) >= vocab->vocab_size) return -1;
        if (vocab->is_default_banned[token] || is_reserved[token]) return -1;
        if (!admission.active && (vocab->loop_kinds[token] & loop_kind(state))) {
            if (unchanged) *unchanged = true;
            return 1;
        }
        if (token == vocab->eos_id) {
            for (const auto& p : state) {
                if (p.empty()) return 0;
            }
            return -1;
        }
        const uint32_t poff = vocab->tok_piece_offsets[token];
        const uint32_t plen = vocab->tok_piece_offsets[token + 1] - poff;
        if (plen == 0) return -1;
        const uint8_t* pbytes = vocab->tok_piece_bytes.data() + poff;
        if (token != vocab->dsml_id) {
            if (std::memchr(pbytes, kMarkByte, plen) != nullptr) return -1;
        }
        State nxt = consume_bytes(state, pbytes, plen);
        if (nxt.empty()) return -1;
        if (nxt.size() == 2 && nxt[0].empty() && nxt[1].size() == 1 && nxt[1][0].tag == OP_WS) {
            nxt.pop_back();
        }
        if (unchanged && nxt == state) {
            *unchanged = true;
            return 1;
        }
        state = std::move(nxt);
        return 1;
    }

    int self_loop_kind(uint64_t state_id) const {
        if (state_id == 0) return 0;
        std::shared_lock lock(rw_mu);
        if (state_id >= states.size() || !states[state_id].alive) return 0;
        return loop_kind(states[state_id].state);
    }

    static int loop_kind(const State& state) noexcept {
        if (state.size() != 1 || state[0].empty()) return 0;
        const Op& head = state[0][0];
        if (head.tag == OP_STRING) return 1;
        if (head.tag == OP_RAW && head.a == 0) return 2;
        return 0;
    }
};

// Binary deserialization helpers for C API construction
struct BinReader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;

    template <typename T>
    T read() noexcept {
        if (static_cast<size_t>(end - p) < sizeof(T)) { ok = false; return T{}; }
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    const uint8_t* read_bytes(size_t n) noexcept {
        if (static_cast<size_t>(end - p) < n) { ok = false; return nullptr; }
        const uint8_t* out = p;
        p += n;
        return out;
    }
};

}  // namespace schema_vm

extern "C" void* keel_schema_vocab_create_v2(const uint8_t* blob, size_t blob_len) noexcept {
    if (!blob || blob_len < 16) return nullptr;
    try {
        schema_vm::BinReader r{blob, blob + blob_len};
        auto v = std::make_unique<schema_vm::NativeVocab>();
        v->vocab_size = r.read<uint32_t>();
        v->words = (v->vocab_size + 31u) / 32u;
        v->eos_id = r.read<int32_t>();
        v->dsml_id = r.read<int32_t>();
        v->num_nodes = r.read<uint32_t>();
        const uint32_t num_edges = r.read<uint32_t>();
        const uint32_t num_tok_entries = r.read<uint32_t>();
        const uint32_t num_after_space = r.read<uint32_t>();

        auto read_u32_vec = [&](std::vector<uint32_t>& dst, size_t n) {
            dst.resize(n);
            const uint8_t* src = r.read_bytes(n * 4);
            if (src && n) std::memcpy(dst.data(), src, n * 4);
        };
        auto read_i32_vec = [&](std::vector<int32_t>& dst, size_t n) {
            dst.resize(n);
            const uint8_t* src = r.read_bytes(n * 4);
            if (src && n) std::memcpy(dst.data(), src, n * 4);
        };
        auto read_u8_vec = [&](std::vector<uint8_t>& dst, size_t n) {
            dst.resize(n);
            const uint8_t* src = r.read_bytes(n);
            if (src && n) std::memcpy(dst.data(), src, n);
        };

        const auto marker_len = r.read<uint32_t>();
        const auto end_len = r.read<uint32_t>();
        if (!marker_len || end_len < 2 || marker_len > blob_len / 4 || end_len > blob_len)
            return nullptr;
        read_u32_vec(v->marker_text, marker_len);
        read_u8_vec(v->end_param, end_len);
        if (!r.ok) return nullptr;
        v->close_entries.resize(end_len);
        read_u32_vec(v->edge_offsets, v->num_nodes + 1);
        read_u8_vec(v->edge_bytes, num_edges);
        read_u32_vec(v->edge_children, num_edges);
        read_u32_vec(v->tok_offsets, v->num_nodes + 1);
        read_i32_vec(v->tok_ids, num_tok_entries);
        read_u32_vec(v->after_space, num_after_space);

        read_u32_vec(v->raw_bits, v->words);
        read_u32_vec(v->name_bits, v->words);
        read_u32_vec(v->string_bits, v->words);
        read_u32_vec(v->whitespace_bits, v->words);
        read_u32_vec(v->text_bits, v->words);
        read_u32_vec(v->allowed_base_bits, v->words);
        read_u8_vec(v->is_default_banned, v->vocab_size);

        read_u32_vec(v->tok_piece_offsets, v->vocab_size + 1);
        const uint32_t tok_bytes_len = r.read<uint32_t>();
        read_u8_vec(v->tok_piece_bytes, tok_bytes_len);

        const uint32_t piece_pool_len = r.read<uint32_t>();
        read_u8_vec(v->piece_pool, piece_pool_len);

        auto read_refs = [&](std::vector<schema_vm::TokenPieceRef>& dst) {
            const uint32_t n = r.read<uint32_t>();
            dst.resize(n);
            const uint8_t* src = r.read_bytes(n * sizeof(schema_vm::TokenPieceRef));
            if (src && n) std::memcpy(dst.data(), src, n * sizeof(schema_vm::TokenPieceRef));
        };

        for (int b = 0; b < 256; ++b) read_refs(v->string_tails[b]);
        read_refs(v->string_ends);
        read_refs(v->name_ends);
        for (auto& entries : v->close_entries) read_refs(entries);

        for (int is_int = 0; is_int < 2; ++is_int) {
            for (int ph = 0; ph < 9; ++ph) {
                const uint8_t present = r.read<uint8_t>();
                if (present) {
                    read_u32_vec(v->num_bits[is_int][ph], v->words);
                    read_refs(v->num_edges[is_int][ph]);
                }
            }
        }

        if (!r.ok || r.p != r.end) {
            return nullptr;
        }
        v->classify_loops();
        return v.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void keel_schema_vocab_destroy(void* ptr) noexcept {
    delete static_cast<schema_vm::NativeVocab*>(ptr);
}

extern "C" void* keel_schema_program_create(const void* vocab_ptr,
                                            const uint8_t* blob,
                                            size_t blob_len) noexcept {
    if (!vocab_ptr || !blob || blob_len < 16) return nullptr;
    try {
        const auto* v = static_cast<const schema_vm::NativeVocab*>(vocab_ptr);
        schema_vm::BinReader r{blob, blob + blob_len};
        auto p = std::make_unique<schema_vm::NativeProgram>();
        p->vocab = v;
        p->allowed_bits = v->allowed_base_bits;
        p->is_reserved.assign(v->vocab_size, 0u);

        const uint32_t num_reserved = r.read<uint32_t>();
        for (uint32_t i = 0; i < num_reserved; ++i) {
            const int32_t tid = r.read<int32_t>();
            if (tid >= 0 && static_cast<uint32_t>(tid) < v->vocab_size) {
                p->is_reserved[tid] = 1u;
                p->allowed_bits[tid >> 5] &= ~(1u << (tid & 31));
            }
        }

        // Initialize standard byte literal ops in bytes_pool
        p->op_lbrace = p->make_bytes_op("{", 1);
        p->op_rbrace = p->make_bytes_op("}", 1);
        p->op_lbrack = p->make_bytes_op("[", 1);
        p->op_rbrack = p->make_bytes_op("]", 1);
        p->op_comma = p->make_bytes_op(",", 1);
        p->op_colon = p->make_bytes_op(":", 1);
        p->op_quote = p->make_bytes_op("\"", 1);
        p->op_true = p->make_bytes_op("true", 4);
        p->op_false = p->make_bytes_op("false", 5);
        p->op_null = p->make_bytes_op("null", 4);
        p->op_bs_u = p->make_bytes_op("\\u", 2);
        p->op_nl = p->make_bytes_op("\n", 1);
        // The adapter supplies the envelope literals in program order.
        for (auto* op : {&p->op_open, &p->op_param, &p->op_end_invoke, &p->op_end_group,
                         &p->op_end_param_nl, &p->op_raw_tail, &p->op_json_tail}) {
            const uint32_t n = r.read<uint32_t>();
            const auto* bytes = r.read_bytes(n);
            if (!n || !bytes) return nullptr;
            *op = p->make_bytes_op(bytes, n);
        }

        // Prefix 0 = empty prefix; state 0 = terminated sentinel
        p->num_prefixes.emplace_back();
        p->states.emplace_back();

        // Strings (u32 codepoints + pre-encoded UTF-8 byte ops for DSML const strings)
        const uint32_t num_strings = r.read<uint32_t>();
        p->str_off.resize(num_strings);
        p->str_len.resize(num_strings);
        p->const_str_utf8_ops.resize(num_strings);
        for (uint32_t i = 0; i < num_strings; ++i) {
            const uint32_t n = r.read<uint32_t>();
            p->str_off[i] = static_cast<uint32_t>(p->str_pool_u32.size());
            p->str_len[i] = n;
            const uint8_t* src = r.read_bytes(n * 4);
            if (!src) return nullptr;
            p->str_pool_u32.resize(p->str_off[i] + n);
            if (n) std::memcpy(p->str_pool_u32.data() + p->str_off[i], src, n * 4);
            // Also encode UTF-8 into bytes_pool
            std::vector<uint8_t> u8;
            u8.reserve(n * 2);
            for (uint32_t j = 0; j < n; ++j) {
                uint8_t buf[4];
                const size_t k = schema_vm::encode_utf8(p->str_pool_u32[p->str_off[i] + j], buf);
                u8.insert(u8.end(), buf, buf + k);
            }
            p->const_str_utf8_ops[i] = p->make_bytes_op(u8.data(), u8.size());
        }

        // Const JSON byte slices
        const uint32_t num_const_json = r.read<uint32_t>();
        p->const_json_ops.resize(num_const_json);
        for (uint32_t i = 0; i < num_const_json; ++i) {
            const uint32_t n = r.read<uint32_t>();
            const uint8_t* src = r.read_bytes(n);
            if (!src) return nullptr;
            p->const_json_ops[i] = p->make_bytes_op(src, n);
        }

        // Bounds
        const uint32_t num_bounds = r.read<uint32_t>();
        p->bounds.resize(num_bounds);
        for (uint32_t i = 0; i < num_bounds; ++i) {
            auto& bd = p->bounds[i];
            const uint8_t flags = r.read<uint8_t>();
            bd.has_low = (flags & 1u) != 0;
            bd.has_high = (flags & 2u) != 0;
            const uint64_t low_lo = r.read<uint64_t>();
            const int64_t low_hi = r.read<int64_t>();
            const uint64_t high_lo = r.read<uint64_t>();
            const int64_t high_hi = r.read<int64_t>();
            bd.low = (static_cast<__int128>(low_hi) << 64) | static_cast<__int128>(low_lo);
            bd.high = (static_cast<__int128>(high_hi) << 64) | static_cast<__int128>(high_lo);
        }

        // FieldsDefs (both JSON/DSML _Fields and tool dispatch _Fields)
        const uint32_t num_fields = r.read<uint32_t>();
        p->fields.resize(num_fields);
        for (uint32_t i = 0; i < num_fields; ++i) {
            auto& f = p->fields[i];
            f.is_bytes_dispatch = r.read<uint8_t>() != 0;
            f.num_fields = r.read<uint32_t>();
            f.bitset_words = (f.num_fields + 63u) / 64u;
            f.extra_rule_id = r.read<int32_t>();
            f.extra_depth = r.read<uint16_t>();
            f.name_off.resize(f.num_fields);
            f.name_len.resize(f.num_fields);
            f.children.resize(f.num_fields);
            f.child_depths.resize(f.num_fields);
            for (uint32_t j = 0; j < f.num_fields; ++j) {
                const uint32_t nlen = r.read<uint32_t>();
                if (f.is_bytes_dispatch) {
                    const uint8_t* src = r.read_bytes(nlen);
                    if (!src) return nullptr;
                    f.name_off[j] = p->append_bytes(src, nlen);
                    f.name_len[j] = nlen;
                } else {
                    const uint8_t* src = r.read_bytes(nlen * 4);
                    if (!src) return nullptr;
                    f.name_off[j] = static_cast<uint32_t>(p->str_pool_u32.size());
                    f.name_len[j] = nlen;
                    p->str_pool_u32.resize(f.name_off[j] + nlen);
                    if (nlen) std::memcpy(p->str_pool_u32.data() + f.name_off[j], src, nlen * 4);
                }
                f.children[j] = r.read<int32_t>();
                f.child_depths[j] = r.read<uint16_t>();
            }
            f.required_words.resize(f.bitset_words);
            f.possible_words.resize(f.bitset_words);
            if (f.bitset_words) {
                const uint8_t* rq = r.read_bytes(f.bitset_words * 8);
                const uint8_t* ps = r.read_bytes(f.bitset_words * 8);
                if (!rq || !ps) return nullptr;
                std::memcpy(f.required_words.data(), rq, f.bitset_words * 8);
                std::memcpy(f.possible_words.data(), ps, f.bitset_words * 8);
            }
            if (f.num_fields > 64) {
                // Ensure zero bitset of this width is interned if needed (not necessary; we intern lazily)
            }
        }

        // ArrayDefs
        const uint32_t num_arrays = r.read<uint32_t>();
        p->arrays.resize(num_arrays);
        for (uint32_t i = 0; i < num_arrays; ++i) {
            auto& a = p->arrays[i];
            const uint32_t plen = r.read<uint32_t>();
            a.prefix_rules.resize(plen);
            a.prefix_depths.resize(plen);
            for (uint32_t j = 0; j < plen; ++j) {
                a.prefix_rules[j] = r.read<int32_t>();
                a.prefix_depths[j] = r.read<uint16_t>();
            }
            a.item_rule_id = r.read<int32_t>();
            a.item_depth = r.read<uint16_t>();
            a.low = r.read<uint32_t>();
            a.has_high = r.read<uint8_t>() != 0;
            a.high = r.read<uint32_t>();
        }

        // BodyDefs
        const uint32_t num_bodies = r.read<uint32_t>();
        p->bodies.resize(num_bodies);
        for (uint32_t i = 0; i < num_bodies; ++i) {
            const uint32_t n = r.read<uint32_t>();
            p->bodies[i].resize(n);
            for (uint32_t j = 0; j < n; ++j) p->bodies[i][j] = r.read<uint32_t>();
        }

        // RuleDefs
        const uint32_t num_rules = r.read<uint32_t>();
        p->rules.resize(num_rules);
        for (uint32_t i = 0; i < num_rules; ++i) {
            auto& rule = p->rules[i];
            rule.depth = r.read<uint16_t>();
            rule.threshold = r.read<uint16_t>();
            const uint32_t ne = r.read<uint32_t>();
            rule.entries.resize(ne);
            for (uint32_t j = 0; j < ne; ++j) {
                rule.entries[j].kind = static_cast<schema_vm::EntryKind>(r.read<uint8_t>());
                rule.entries[j].data_id = r.read<int32_t>();
                rule.entries[j].min_depth = r.read<uint16_t>();
            }
        }

        // Initial path ops
        const uint32_t init_len = r.read<uint32_t>();
        schema_vm::Path init_path;
        init_path.reserve(init_len);
        for (uint32_t i = 0; i < init_len; ++i) {
            const uint8_t kind = r.read<uint8_t>();
            if (kind == 0) {
                // bytes literal
                const uint32_t blen = r.read<uint32_t>();
                const uint8_t* src = r.read_bytes(blen);
                if (!src) return nullptr;
                init_path.push_back(p->make_bytes_op(src, blen));
            } else if (kind == 1) {
                init_path.push_back(schema_vm::Op{schema_vm::OP_WS});
            } else if (kind == 2) {
                schema_vm::Op val;
                val.tag = schema_vm::OP_VALUE;
                val.a = r.read<uint32_t>();
                val.flags = r.read<uint8_t>();
                init_path.push_back(val);
            } else if (kind == 3) {
                schema_vm::Op calls;
                calls.tag = schema_vm::OP_CALLS;
                calls.a = r.read<uint32_t>();
                calls.flags = r.read<uint8_t>();
                init_path.push_back(calls);
            } else {
                return nullptr;
            }
        }

        if (!r.ok || r.p != r.end) {
            return nullptr;
        }

        // Make sure fields with >64 props have an all-zero wide_bitset at id 0
        // (so OP_FIELDS with seen=0 works cleanly for >64 fields too!)
        size_t max_wide_words = 0;
        for (const auto& f : p->fields) {
            if (f.num_fields > 64) max_wide_words = std::max<size_t>(max_wide_words, f.bitset_words);
        }
        if (max_wide_words > 0) {
            p->intern_wide_bitset(std::vector<uint64_t>(max_wide_words, 0ULL));
        }

        std::vector<schema_vm::Path> todo = {std::move(init_path)};
        schema_vm::State initial;
        p->expand_paths(todo, initial);
        p->initial_state_id = p->intern_state(std::move(initial), /*retain=*/true);
        p->base_ops_size = p->interned_ops.size();
        p->base_prefixes_size = p->num_prefixes.size();
        p->base_bitsets_size = p->wide_bitsets.size();
        return p.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void keel_schema_program_destroy(void* ptr) noexcept {
    delete static_cast<schema_vm::NativeProgram*>(ptr);
}

extern "C" uint64_t keel_schema_initial_state(const void* prog_ptr) noexcept {
    if (!prog_ptr) return 0;
    return static_cast<const schema_vm::NativeProgram*>(prog_ptr)->initial_state_id;
}

extern "C" void keel_schema_admission_budget(uint64_t timeout_ns) noexcept {
    auto& budget = schema_vm::admission;
    budget.active = timeout_ns != 0;
    budget.remaining = 1u << 22;
    budget.deadline = schema_vm::AdmissionBudget::Clock::now() +
                      std::chrono::nanoseconds(timeout_ns);
}

extern "C" int64_t keel_schema_accept_token(const void* prog_ptr,
                                            uint64_t state_id,
                                            int32_t token) noexcept {
    if (!prog_ptr) return -1;
    try {
        return static_cast<const schema_vm::NativeProgram*>(prog_ptr)->accept_token(state_id, token);
    } catch (const schema_vm::AdmissionLimit&) {
        return -2;
    } catch (...) {
        return -1;
    }
}

extern "C" int keel_schema_fill_mask(const void* prog_ptr,
                                     uint64_t state_id,
                                     uint32_t* out_mask,
                                     int32_t* out_count,
                                     int32_t* out_forced) noexcept {
    if (!prog_ptr || !out_mask || !out_count || !out_forced) return -1;
    try {
        return static_cast<const schema_vm::NativeProgram*>(prog_ptr)->fill_mask_cached(
            state_id, out_mask, *out_count, *out_forced);
    } catch (const schema_vm::AdmissionLimit&) {
        return -2;
    } catch (...) {
        return -1;
    }
}

extern "C" int keel_schema_self_loop_kind(const void* prog_ptr,
                                          uint64_t state_id) noexcept {
    if (!prog_ptr) return 0;
    try {
        return static_cast<const schema_vm::NativeProgram*>(prog_ptr)->self_loop_kind(state_id);
    } catch (...) {
        return 0;
    }
}

extern "C" size_t keel_schema_program_memory_bytes(const void* prog_ptr) noexcept {
    if (!prog_ptr) return 0;
    try {
        return static_cast<const schema_vm::NativeProgram*>(prog_ptr)->memory_size_bytes();
    } catch (...) {
        return 0;
    }
}

extern "C" void keel_schema_state_retain(const void* prog_ptr, uint64_t state_id) noexcept {
    if (!prog_ptr || state_id == 0) return;
    try {
        static_cast<const schema_vm::NativeProgram*>(prog_ptr)->retain_state(state_id);
    } catch (...) {
    }
}

extern "C" void keel_schema_state_release(const void* prog_ptr, uint64_t state_id) noexcept {
    if (!prog_ptr || state_id == 0) return;
    try {
        static_cast<const schema_vm::NativeProgram*>(prog_ptr)->release_state(state_id);
    } catch (...) {
    }
}

// Compute up to n_drafts speculative tail rows in one GIL-free call.
// Steps an ephemeral local State without interning speculative states into global tables.
// Writes sharded bitmasks into out_masks[k * shard_words], out_active[k], out_forced[k].
// Returns number of accepted draft steps (>= 0) or -1 on error.
extern "C" int keel_schema_preview_tail(const void* prog_ptr,
                                        uint64_t state_id,
                                        const int32_t* draft_tokens,
                                        int32_t n_drafts,
                                        size_t vocab_begin,
                                        size_t local_w,
                                        uint32_t* out_masks,
                                        uint8_t* out_active,
                                        int32_t* out_forced) noexcept {
    if (!prog_ptr || n_drafts < 0 || (n_drafts > 0 && (!draft_tokens || !out_masks || !out_active || !out_forced))) {
        return -1;
    }
    try {
        const auto* p = static_cast<const schema_vm::NativeProgram*>(prog_ptr);
        if (n_drafts == 0) return 0;
        const size_t shard_words = (local_w + 31) / 32;
        // Stay on the immutable mask for an entire lexical draft. A mixed
        // draft still needs the full cursor for the first boundary crossing.
        if (!schema_vm::admission.active) {
            const auto loop = p->self_loop_kind(state_id);
            int32_t n = 0;
            while (loop && n < n_drafts) {
                const auto t = static_cast<uint32_t>(draft_tokens[n]);
                if (t >= p->vocab->vocab_size || p->is_reserved[t] ||
                    !(p->vocab->loop_kinds[t] & loop)) break;
                ++n;
            }
            if (n == n_drafts) {
                if (auto hit = p->cached_mask(state_id)) {
                    shard_copy(hit->words.data(), p->vocab->vocab_size,
                               vocab_begin, local_w, out_masks);
                    for (int32_t i = 1; i < n; ++i)
                        std::memcpy(out_masks + i * shard_words, out_masks,
                                    shard_words * sizeof(uint32_t));
                    std::fill_n(out_active, n, 1u);
                    std::fill_n(out_forced, n, hit->forced);
                    return n;
                }
            }
        }
        schema_vm::State cur;
        if (!p->get_state(state_id, cur)) return -1;
        std::vector<uint32_t> full_mask;
        schema_vm::EphemeralScope ephem(true);
        int done = 0;
        for (int32_t k = 0; k < n_drafts; ++k) {
            bool unchanged = false;
            const int rc = p->step_state_ephemeral(cur, draft_tokens[k], &unchanged);
            if (rc < 0) break;
            if (rc == 0) {
                // Terminated after EOS; remaining drafts are unconstrained
                done = k + 1;
                break;
            }
            auto* dst = out_masks + static_cast<size_t>(k) * shard_words;
            if (unchanged && k > 0) {
                std::memcpy(dst, dst - shard_words, shard_words * sizeof(uint32_t));
                out_active[k] = 1u;
                out_forced[k] = out_forced[k - 1];
                done = k + 1;
                continue;
            }
            int32_t count = 0;
            int32_t forced = -1;
            schema_vm::NativeProgram::MaskRef hit;
            if (unchanged) {
                hit = p->cached_mask(state_id);
            } else if (!schema_vm::state_has_local_ids(cur)) {
                std::shared_lock lock(p->rw_mu);
                auto it = p->state_to_id.find(cur);
                if (it != p->state_to_id.end()) hit = p->cached_mask(it->second);
            }
            if (hit) forced = hit->forced;
            else p->compute_row(cur, full_mask, count, forced);
            shard_copy(hit ? hit->words.data() : full_mask.data(), p->vocab->vocab_size,
                       vocab_begin, local_w, dst);
            out_active[k] = 1u;
            out_forced[k] = forced;
            done = k + 1;
        }
        return done;
    } catch (...) {
        return -1;
    }
}

// The adapter owns the byte graph. Only token-boundary states become CSR
// rows. The numeric column order is shared with _link_native in Python.
namespace plan_link {
struct Trie {
    const int *edges, *bytes, *offsets, *ids, *pieces;
    const uint8_t* data;
    const uint8_t* excluded;
    int size, eos, marker;
};

struct Node {
    int begin, end, fixed, fallback;
    uint64_t zero, wait, required;
    const int* exceptions;
    int count, eos;
};
struct Edge {
    int byte, dest;
    uint64_t clear, require, set;
};
static_assert(sizeof(Node) == 56 && sizeof(Edge) == 32);

struct Edit {
    uint64_t zero = 0, one = 0, clear = 0, set = 0;

    bool step(const Edge& e, uint64_t known) {
        // Live objects have disjoint slices. A cleared bit belongs to a
        // freshly entered scope, even across multiple siblings in one BPE.
        if (e.set & (set | (one & ~clear))) return false;
        const auto need = e.require & ~set;
        if (need & (known | zero | clear)) return false;
        zero |= e.set & ~(known | clear);
        one |= need;
        clear |= e.clear;
        set = (set & ~e.clear) | e.set;
        return true;
    }
};

struct Transition {
    int token, target, guard, effect;
};
struct Column {
    const void* data;
    size_t count;
};
struct Hash {
    template <class T> size_t operator()(const T& v) const noexcept {
        uint64_t h = v.size();
        for (auto x : v) schema_vm::hash_combine(h, x);
        return h;
    }
};

struct Limit {};
struct Link {
    const Trie& trie;
    const Node* nodes;
    const Edge* edges;
    int first, words;
    bool response;
    std::vector<int> ids, queue, mask_ids, defaults, offsets, tokens, targets, effects;
    std::vector<int> edge_guards, g_offsets, g_words, g_guards;
    std::vector<uint32_t> masks, g_bits;
    std::vector<uint64_t> m0, m1, a0, clear, set;
    std::vector<Transition> row;
    std::unordered_map<std::array<uint64_t, 3>, int, Hash> guards;
    std::unordered_map<std::array<uint64_t, 2>, int, Hash> edits;
    std::unordered_map<std::vector<int>, int, Hash> mask_index;
    int work = 0;
    uint64_t known = 0;
    size_t visits = 0;

    Link(const Trie& t, const Node* n, const Edge* e, int count, int start)
        : trie(t), nodes(n), edges(e), first(start), words((t.size + 31) / 32),
          response(!start), ids(count, -1) {}

    int intern(int n) {
        if (nodes[n].fixed >= 0) return nodes[n].fixed;
        if (ids[n] < 0) {
            ids[n] = first + static_cast<int>(queue.size());
            queue.push_back(n);
        }
        return ids[n];
    }

    void emit(int t, int dest, Edit edit) {
        const Node& target = nodes[dest];
        const auto need = target.required & ~edit.set;
        if (need & (edit.zero | known | edit.clear)) return;
        edit.one |= need;
        uint64_t any = 0;
        if (target.wait) {
            const auto avail = target.wait & ~edit.set;
            if (!(avail & (edit.zero | known | edit.clear))) {
                any = avail & ~edit.one;
                if (!any) return;
            }
        }
        int guard = -1, effect = 0;
        if (edit.zero | edit.one | any) {
            auto [it, fresh] = guards.try_emplace(
                std::array{edit.zero, edit.one, any}, guards.size());
            guard = it->second;
            if (fresh) {
                m0.push_back(edit.zero);
                m1.push_back(edit.one);
                a0.push_back(any);
            }
        }
        if (edit.clear | edit.set) {
            auto [it, fresh] = edits.try_emplace(
                std::array{edit.clear, edit.set}, edits.size());
            const int i = it->second;
            effect = ((i >> 15) << 16) | 0x8000 | (i & 0x7fff);
            if (fresh) {
                clear.push_back(edit.clear);
                set.push_back(edit.set);
            }
        }
        row.push_back({t, intern(dest), guard, effect});
    }

    const Edge* find(int n, int b) const {
        const auto* end = edges + nodes[n].end;
        auto* e = std::lower_bound(edges + nodes[n].begin, end, b,
                                  [](const Edge& x, int y) { return x.byte < y; });
        return e != end && e->byte == b ? e : nullptr;
    }

    void walk(int n, int arc, Edit edit, int depth = 0) {
        if (++visits > (1u << 24) || depth > 512) throw Limit{};
        const int lo = trie.edges[arc], hi = trie.edges[arc + 1];
        if (lo == hi) return;
        auto descend = [&](const Edge& e, int i) {
            auto next = edit;
            if (!next.step(e, known)) return;
            const int child = i + 1;
            for (int j = trie.offsets[child]; j < trie.offsets[child + 1]; ++j) {
                const int t = trie.ids[j];
                if (!trie.excluded[t]) emit(t, e.dest, next);
            }
            walk(e.dest, child, next, depth + 1);
        };
        if (hi - lo < nodes[n].end - nodes[n].begin) {
            for (int i = lo; i < hi; ++i)
                if (auto* e = find(n, trie.bytes[i])) descend(*e, i);
        } else {
            for (int k = nodes[n].begin; k < nodes[n].end; ++k) {
                const Edge& e = edges[k];
                const auto* pos = std::lower_bound(trie.bytes + lo, trie.bytes + hi, e.byte);
                if (pos != trie.bytes + hi && *pos == e.byte)
                    descend(e, static_cast<int>(pos - trie.bytes));
            }
        }
    }

    void exception(int n, int t, int fallback) {
        const auto before = row.size();
        if (t != trie.eos && !trie.excluded[t] && trie.pieces[t] < trie.pieces[t + 1]) {
            int cur = n;
            Edit edit;
            for (int j = trie.pieces[t]; j < trie.pieces[t + 1]; ++j) {
                const auto* e = find(cur, trie.data[j]);
                if (!e || !edit.step(*e, known)) {
                    cur = -1;
                    break;
                }
                cur = e->dest;
            }
            if (cur >= 0) emit(t, cur, edit);
        }
        if (before == row.size()) row.push_back({t, -1, -1, 0});
        else if (row.back().target == fallback && row.back().guard < 0 &&
                 !row.back().effect) row.pop_back();
    }

    void pack(int fallback, bool eos) {
        std::sort(row.begin(), row.end(), [](auto& a, auto& b) {
            return a.token < b.token;
        });
        // The sparse set (or its complement for lexical rows) is a canonical
        // mask key without a vocabulary-sized hash for every literal prefix.
        std::vector<int> key;
        if (fallback >= 0) key.push_back(-1);
        if (eos && !trie.excluded[trie.eos]) key.push_back(trie.eos);
        for (auto [t, dst, g, eff] : row) {
            if ((g < 0 && dst >= 0) != (fallback >= 0)) key.push_back(t);
            tokens.push_back(t);
            targets.push_back(dst);
            effects.push_back(eff);
            edge_guards.push_back(g);
            if (g < 0) continue;
            const int w = t >> 5;
            size_t i = g_words.size();
            const auto begin = g_offsets.empty() ? 0u : size_t(g_offsets.back());
            while (i > begin && g_words[i - 1] == w && g_guards[i - 1] >= g) --i;
            if (i == g_words.size() || g_guards[i] != g) {
                g_words.insert(g_words.begin() + i, w);
                g_guards.insert(g_guards.begin() + i, g);
                g_bits.insert(g_bits.begin() + i, 0);
            }
            g_bits[i] |= 1u << (t & 31);
        }
        auto [it, fresh] = mask_index.try_emplace(std::move(key), mask_index.size());
        if (fresh) {
            if (response && mask_index.size() > 768) throw Limit{};
            const size_t start = masks.size();
            masks.resize(start + words, fallback >= 0 ? ~0u : 0u);
            if (trie.size % 32) masks.back() &= (1u << (trie.size % 32)) - 1;
            for (int t : it->first)
                if (t >= 0) masks[start + (t >> 5)] ^= 1u << (t & 31);
        }
        mask_ids.push_back(it->second);
        offsets.push_back(tokens.size());
        defaults.push_back(fallback);
        g_offsets.push_back(g_words.size());
        work += 1 + (response ? 0 : row.size() / 64);
        const size_t bytes = masks.size() * 4 + tokens.size() * 16 +
            g_words.size() * 12 + guards.size() * 24 + edits.size() * 16 +
            mask_ids.size() * 20;
        if (work > 65536 || (!response && queue.size() > 32768))
            throw schema_vm::AdmissionLimit{};
        if (bytes > (64u << 20) || tokens.size() > (1u << 21)) throw Limit{};
    }

    void run() {
        intern(0);
        for (size_t i = 0; i < queue.size(); ++i) {
            const int n = queue[i];
            const auto& node = nodes[n];
            row.clear();
            known = node.zero;
            int fallback = -1;
            if (node.fallback >= 0) {
                fallback = intern(node.fallback);
                for (int j = 0; j < node.count; ++j)
                    exception(n, node.exceptions[j], fallback);
            } else if (node.eos != 2) {
                walk(n, 0, {});
                const int t = trie.marker;
                if (!response && t >= 0 && t < trie.size && !trie.excluded[t]) {
                    if (const auto* e = find(n, 255)) {
                        Edit edit;
                        if (edit.step(*e, known)) emit(t, e->dest, edit);
                    }
                }
            }
            if (!response && row.empty() && fallback < 0) throw Limit{};
            pack(fallback, node.eos != 0);
        }
    }
};
}  // namespace plan_link

extern "C" void* keel_link_plan(const plan_link::Trie* trie,
                                const plan_link::Node* nodes,
                                const plan_link::Edge* edges, int count, int first,
                                plan_link::Column* columns, int* work) noexcept {
    using namespace plan_link;
    std::unique_ptr<Link> p;
    try {
        p = std::make_unique<Link>(*trie, nodes, edges, count, first);
        p->run();
        auto add = [&](const auto& v) { *columns++ = {v.data(), v.size()}; };
        add(p->masks); add(p->mask_ids); add(p->offsets); add(p->tokens);
        add(p->targets); add(p->defaults); add(p->effects);
        add(p->m0); add(p->m1); add(p->a0); add(p->clear); add(p->set);
        add(p->edge_guards); add(p->g_offsets); add(p->g_words);
        add(p->g_bits); add(p->g_guards);
        *work = p->work;
        return p.release();
    } catch (const Limit&) {
        *work = p->work;
    } catch (const schema_vm::AdmissionLimit&) {
        *work = 65537;
    } catch (...) {
        *work = -1;
    }
    return nullptr;
}

extern "C" void keel_link_free(void* ptr) noexcept {
    delete static_cast<plan_link::Link*>(ptr);
}
