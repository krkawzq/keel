#pragma once

// Pure C++20 host/device descriptors for DeepSeek V4.1 model geometry,
// KV cache page/ring layouts, and Decode/Prefill/MTP/Verify batch contexts.

#include "common/macros.h"

// --------------------------------------------------------------------------
// Model architecture constants
// --------------------------------------------------------------------------

#include <array>
#include <cstddef>

namespace deepseek_v41::model {

inline constexpr int kHiddenSize = 5120;
inline constexpr int kVocabSize = 129280;
inline constexpr int kMaxPositions = 1048576;
inline constexpr int kTargetLayers = 40;
inline constexpr double kRmsNormEps = 1e-20;

namespace token {
inline constexpr int kBos = 0;
inline constexpr int kEos = 1;
inline constexpr int kPad = 2;
inline constexpr int kImage = 129264;
}

namespace attention {
inline constexpr int kQueryHeads = 64;
inline constexpr int kKvHeads = 1;
inline constexpr int kHeadDim = 512;
inline constexpr int kRopeDim = 64;
inline constexpr int kNopeDim = kHeadDim - kRopeDim;
inline constexpr int kQueryRank = 1280;
inline constexpr int kOutputRank = 1024;
inline constexpr int kOutputGroups = 8;
inline constexpr int kSlidingWindow = 128;
inline constexpr double kRopeTheta = 10000;
inline constexpr double kCompressedRopeTheta = 160000;
inline constexpr double kYarnFactor = 16;
inline constexpr int kYarnOriginalPositions = 65536;
inline constexpr double kYarnBetaFast = 32;
inline constexpr double kYarnBetaSlow = 1;
}

namespace indexer {
inline constexpr int kHeads = 32;
inline constexpr int kHeadDim = 128;
inline constexpr int kTopK = 512;
inline constexpr int kCandidateBlocks = 2048;
inline constexpr int kCandidateBlockSize = 8;
}

namespace moe {
inline constexpr int kIntermediateSize = 2304;
inline constexpr int kRoutedExperts = 384;
inline constexpr int kSharedExperts = 1;
inline constexpr int kTopK = 6;
inline constexpr double kRoutedScaling = 1.5;
inline constexpr double kSwigluLimit = 10.0;
inline constexpr bool kNormalizeTopK = true;
}

namespace mhc {
inline constexpr int kStreams = 4;
inline constexpr int kMixCoefficients = (kStreams + 2) * kStreams;
inline constexpr int kSinkhornIterations = 20;
inline constexpr double kEps = 1e-6;
}

namespace engram {
inline constexpr int kHeadDim = 256;
inline constexpr int kHeads = 8;
inline constexpr int kMaxNgramSize = 4;
inline constexpr int kVocabSize = 16000000;
inline constexpr int kCompressedVocabSize = 99092;
inline constexpr int kPadToken = token::kPad;
}

namespace draft {
inline constexpr int kLayers = 3;
inline constexpr int kBlockSize = 5;
inline constexpr int kNoiseToken = 128799;
inline constexpr int kMarkovRank = 256;
inline constexpr int kRoutedExperts = 128;
inline constexpr int kTopK = 3;
inline constexpr std::array<int, kLayers> kCaptureLayers{37, 38, 39};
}

namespace vision {
inline constexpr int kLayers = 32;
inline constexpr int kHiddenSize = 1024;
inline constexpr int kAttentionHeads = 16;
inline constexpr int kIntermediateSize = 2816;
inline constexpr int kChannels = 3;
inline constexpr int kPatchSize = 14;
inline constexpr int kDownsampleRatio = 3;
inline constexpr int kMaxImageTokens = 1024;
inline constexpr int kMinPixels = 295936;
inline constexpr double kRopeTheta = 10000;
inline constexpr double kRmsNormEps = 1e-6;

struct ImageGrid {
    std::size_t rows;
    std::size_t cols;
};

// Edge patches occupy a whole aligner group.
constexpr ImageGrid output_grid(ImageGrid patches) {
    return {
        patches.rows / kDownsampleRatio + (patches.rows % kDownsampleRatio != 0),
        patches.cols / kDownsampleRatio + (patches.cols % kDownsampleRatio != 0),
    };
}

constexpr std::size_t prompt_positions(ImageGrid grid) {
    return grid.rows * (grid.cols + 1) + 2;
}
}

namespace quantization {
inline constexpr int kDenseWeightBlock = 32;
inline constexpr int kExpertWeightGroup = 32;
}

}  // namespace deepseek_v41::model

// --------------------------------------------------------------------------
// Layer schedule & compression plan
// --------------------------------------------------------------------------

#include <array>

namespace deepseek_v41::model {

inline constexpr int kLayerCount = kTargetLayers + draft::kLayers;
inline constexpr int kNoSource = -1;
inline constexpr std::array kLongKvSourceLayers{2, 8, 14, 20};
inline constexpr std::array kTopKSourceLayers{2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr int kPrefillCutLayer = kLongKvSourceLayers.back();
inline constexpr int kCandidateSourceLayer = kPrefillCutLayer;

enum class Compression { none = 0, c1 = 1, c2 = 2 };

struct LayerPlan {
    int layer;
    Compression compression;
    int long_kv_source;
    int index_k_source;    // Present where this layer calculates top-k.
    int topk_source;
    int candidate_source;  // Present on the publisher and candidate rerank layers.
    int engram_rows;
    bool captures_draft_input;

    constexpr bool is_draft() const { return layer >= kTargetLayers; }
    constexpr bool produces_long_kv() const { return long_kv_source == layer; }
    constexpr bool produces_index_k() const { return index_k_source == layer; }
    constexpr bool produces_topk() const { return topk_source == layer; }
    constexpr bool produces_candidates() const { return candidate_source == layer; }

    // Only complete compression groups can be visible to a query.
    constexpr int visible_compressed_rows(int visible_tokens) const {
        return compression == Compression::none ? 0 : visible_tokens / static_cast<int>(compression);
    }
};

// The target uses IDs 0–39, followed by three independent draft SWA layers.
inline constexpr auto kLayerPlan = [] {
    std::array<LayerPlan, kLayerCount> layers{};
    int kv_source = kNoSource;
    int topk_source = kNoSource;
    for (int id = 0; id < kLayerCount; ++id) {
        for (int source : kLongKvSourceLayers) {
            if (source == id) kv_source = id;
        }
        for (int source : kTopKSourceLayers) {
            if (source == id) topk_source = id;
        }

        auto compression = Compression::none;
        if (id >= kLongKvSourceLayers.front() && id < kTargetLayers) {
            compression = id < kPrefillCutLayer ? Compression::c2 : Compression::c1;
        }
        const bool uses_long_kv = compression != Compression::none;
        const bool runs_indexer = topk_source == id;
        int engram_rows = 0;
        if (id == 1) engram_rows = 384006168;
        if (id == 14) engram_rows = 384016682;

        bool captures_draft_input = false;
        for (int capture : draft::kCaptureLayers) {
            captures_draft_input |= capture == id;
        }
        layers[id] = {
            id, compression, uses_long_kv ? kv_source : kNoSource,
            runs_indexer ? kv_source : kNoSource,
            uses_long_kv ? topk_source : kNoSource,
            runs_indexer && id >= kCandidateSourceLayer ? kCandidateSourceLayer : kNoSource,
            engram_rows, captures_draft_input,
        };
    }
    return layers;
}();

static_assert(kLayerPlan[19].long_kv_source == 14 && kLayerPlan[19].visible_compressed_rows(5) == 2);
static_assert(kLayerPlan[kPrefillCutLayer].produces_candidates());
static_assert(kLayerPlan[24].index_k_source == kPrefillCutLayer && kLayerPlan[24].produces_topk());
static_assert(kLayerPlan[kTargetLayers].long_kv_source == kNoSource);

}  // namespace deepseek_v41::model

// --------------------------------------------------------------------------
// KV cache row formats
// --------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>

namespace deepseek_v41::state::cache {

template <class Byte>
struct BasicCacheRowView {
    Byte* data;
    Byte* scales;
};

using CacheRowView = BasicCacheRowView<std::uint8_t>;

// E4M3 NoPE with one E8M0 scale per 64 values, followed by BF16 RoPE. The
// long-range latent pages use it.
struct Fp8NopeBf16Rope512 {
    static constexpr std::size_t kNopeBytes = model::attention::kNopeDim;     // E4M3
    static constexpr std::size_t kRopeOffset = kNopeBytes;
    static constexpr std::size_t kRopeBytes = model::attention::kRopeDim * 2;  // BF16
    static constexpr std::size_t kDataBytes = kNopeBytes + kRopeBytes;
    static constexpr std::size_t kScaleGroupSize = 64;
    static constexpr std::size_t kScaleCount = kNopeBytes / kScaleGroupSize;
    static constexpr std::size_t kScaleBytes = kScaleCount + 1;              // E8M0 and padding
    static constexpr std::size_t kSlotBytes = kDataBytes + kScaleBytes;
    static constexpr std::size_t kPageStrideMultiple = kDataBytes;
};

// V4.1 SWA record: all 512 post-RoPE values as E4M3 with one UE8M0 scale per
// 32 (amax floor 1e-4, smallest power of two at or above amax / 448), as the
// reference model quantizes its window KV. Data rows precede scale rows.
struct Mxfp8Row512 {
    static constexpr std::size_t kChannels = model::attention::kHeadDim;
    static constexpr std::size_t kDataBytes = kChannels;  // E4M3
    static constexpr std::size_t kScaleGroupSize = 32;
    static constexpr std::size_t kScaleCount = kChannels / kScaleGroupSize;
    static constexpr std::size_t kScaleBytes = kScaleCount;  // UE8M0
    static constexpr std::size_t kSlotBytes = kDataBytes + kScaleBytes;
    static constexpr std::size_t kPageStrideMultiple = kDataBytes;
};

// V4.1 long-range latent: 512 post-RoPE values as E2M1 with one E4M3 scale
// per 16 (amax floor 6 * 2^-9, scale = E4M3_rn(amax / 6)), as the reference
// model quantizes its compressed KV. The decoded value is exactly
// E2M1 x E4M3. Data row: 64 32-bit words, channel d in slot d % 8 of word
// d / 8 with the bits of word codec B1 (sign and magnitude laid out as E4M3
// codes for cvt.f16x2.e4m3x2); scale row: the E4M3 scale of group g at byte
// g. kernels/sm90a/attention/nvfp4_kv.cuh holds the single definition shared
// by the compressors and the attention. Data rows precede scale rows.
struct Nvfp4Row512 {
    static constexpr std::size_t kChannels = model::attention::kHeadDim;
    static constexpr std::size_t kDataBytes = kChannels / 2;  // E2M1
    static constexpr std::size_t kScaleGroupSize = 16;
    static constexpr std::size_t kScaleCount = kChannels / kScaleGroupSize;
    static constexpr std::size_t kScaleBytes = kScaleCount;  // E4M3
    static constexpr std::size_t kSlotBytes = kDataBytes + kScaleBytes;
    static constexpr std::size_t kPageStrideMultiple = kDataBytes;
};

// Even channels occupy the low nibble. Each group of 32 has an E8M0 scale.
struct Mxfp4Row128 {
    static constexpr std::size_t kChannels = model::indexer::kHeadDim;
    static constexpr std::size_t kScaleGroupSize = 32;
    static constexpr std::size_t kDataBytes = kChannels / 2;
    static constexpr std::size_t kScaleBytes = kChannels / kScaleGroupSize;
    static constexpr std::size_t kSlotBytes = kDataBytes + kScaleBytes;
    static constexpr std::size_t kPageStrideMultiple = 128;
};

static_assert(Fp8NopeBf16Rope512::kNopeBytes % Fp8NopeBf16Rope512::kScaleGroupSize == 0);
static_assert(Fp8NopeBf16Rope512::kDataBytes == 576 && Fp8NopeBf16Rope512::kSlotBytes == 584);
static_assert(Mxfp8Row512::kSlotBytes == 528 && Mxfp8Row512::kScaleCount == 16);
static_assert(Nvfp4Row512::kSlotBytes == 288 && Nvfp4Row512::kScaleCount == 32);
static_assert(Mxfp4Row128::kChannels % Mxfp4Row128::kScaleGroupSize == 0);
static_assert(Mxfp4Row128::kDataBytes == 64 && Mxfp4Row128::kScaleBytes == 4);

}  // namespace deepseek_v41::state::cache

// --------------------------------------------------------------------------
// Paged KV cache layout
// --------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>

namespace deepseek_v41::state::cache {

struct CacheRowSlot {
    std::uint32_t page_id;
    std::uint32_t row;
};

template <class Format>
struct CachePageLayout {
    std::uint32_t rows = 0;

    HOST_DEVICE constexpr std::size_t payload_bytes() const {
        return rows * Format::kSlotBytes;
    }

    HOST_DEVICE constexpr std::size_t page_stride_bytes() const {
        constexpr auto alignment = Format::kPageStrideMultiple;
        return (payload_bytes() + alignment - 1) / alignment * alignment;
    }
};

// Extent and stride of a single cache region, as seen by its consumers.
template <class Format>
struct CacheRegionView {
    std::uint8_t* base = nullptr;
    std::size_t page_stride_bytes = 0;
    std::uint32_t rows_per_page = 0;
};

}  // namespace deepseek_v41::state::cache

// --------------------------------------------------------------------------
// Prefix cache slot descriptors
// --------------------------------------------------------------------------

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace deepseek_v41::state::cache {

// Identifies one original token in a physical prefix page, across all regions.
struct PrefixCacheSlot {
    std::uint32_t page_id;
    std::uint32_t token_offset;
};

struct PrefixCacheSourceLayout {
    int layer = model::kNoSource;
    std::uint32_t compression_ratio = 1;
    std::uint32_t rows_per_page = 0;
    std::size_t latent_offset = 0;
    std::size_t index_k_offset = 0;

    constexpr CacheRowSlot row_slot(PrefixCacheSlot slot) const {
        return {slot.page_id, slot.token_offset / compression_ratio};
    }

    // C2's two tokens map to the same row, which completes on the second token.
    constexpr bool completes_row(PrefixCacheSlot slot) const {
        return slot.token_offset % compression_ratio == compression_ratio - 1;
    }

    constexpr CacheRegionView<Nvfp4Row512> latent(std::uint8_t* arena_base) const {
        const auto stride = CachePageLayout<Nvfp4Row512>{rows_per_page}.page_stride_bytes();
        return {arena_base + latent_offset, stride, rows_per_page};
    }

    constexpr CacheRegionView<Mxfp4Row128> index_k(std::uint8_t* arena_base) const {
        const auto stride = CachePageLayout<Mxfp4Row128>{rows_per_page}.page_stride_bytes();
        return {arena_base + index_k_offset, stride, rows_per_page};
    }
};

struct PrefixCacheLayout {
    // The device allocation must have at least this base alignment.
    static constexpr std::size_t kRegionAlignment = 128;

    std::uint32_t page_count = 0;
    std::uint32_t tokens_per_page = 0;
    std::array<PrefixCacheSourceLayout, model::kLongKvSourceLayers.size()> sources{};
    std::size_t size_bytes = 0;
};

constexpr std::optional<PrefixCacheLayout> make_prefix_cache_layout(
    std::uint32_t page_count, std::uint32_t tokens_per_page) {
    // Align logical page boundaries to complete C2 groups.
    if (page_count == 0 || tokens_per_page == 0 || tokens_per_page % 2 != 0 ||
        tokens_per_page > model::kMaxPositions) {
        return std::nullopt;
    }

    // Four sources occupy at most 2.5 rows per token in each record format.
    // The model's token bound and the 32-bit page count fit in 64-bit bytes.
    static_assert(sizeof(std::size_t) >= 8);
    PrefixCacheLayout layout{page_count, tokens_per_page};
    auto place_region = [&layout](std::size_t page_stride) {
        constexpr auto alignment = PrefixCacheLayout::kRegionAlignment;
        const auto offset = (layout.size_bytes + alignment - 1) / alignment * alignment;
        layout.size_bytes = offset + page_stride * layout.page_count;
        return offset;
    };
    for (std::size_t i = 0; i < layout.sources.size(); ++i) {
        const int layer = model::kLongKvSourceLayers[i];
        const auto ratio = static_cast<std::uint32_t>(model::kLayerPlan[layer].compression);
        const auto rows = tokens_per_page / ratio;
        layout.sources[i] = {
            layer, ratio, rows,
            place_region(CachePageLayout<Nvfp4Row512>{rows}.page_stride_bytes()),
            place_region(CachePageLayout<Mxfp4Row128>{rows}.page_stride_bytes()),
        };
    }
    return layout;
}

}  // namespace deepseek_v41::state::cache

// --------------------------------------------------------------------------
// Sliding-window attention ring state
// --------------------------------------------------------------------------

namespace deepseek_v41::state {

// Initialized history for one request and one layer, in absolute positions.
// The runtime supplies the range for the current step in its metadata.
struct SwaHistoryRange {
    std::uint32_t valid_begin = 0;
    std::uint32_t valid_end = 0;

    constexpr bool valid() const {
        return valid_begin <= valid_end && valid_end - valid_begin <= model::attention::kSlidingWindow;
    }

    HOST_DEVICE constexpr bool empty() const { return valid_begin == valid_end; }

    HOST_DEVICE constexpr bool contains(std::uint32_t position) const {
        return valid_begin <= position && position < valid_end;
    }
};

struct SwaSlotSpan {
    std::uint32_t first_slot = 0;
    std::uint32_t count = 0;
};

struct SwaSlotSpans {
    SwaSlotSpan first;
    SwaSlotSpan second;
};

// The runtime assigns a ring to each active state and layer it needs.
struct SwaRingLayout {
    std::uint32_t capacity = model::attention::kSlidingWindow;

    constexpr bool valid() const {
        return capacity >= model::attention::kSlidingWindow;
    }

    constexpr std::size_t size_bytes() const {
        using Format = cache::Mxfp8Row512;
        constexpr auto alignment = Format::kDataBytes;
        const auto payload = capacity * Format::kSlotBytes;
        return (payload + alignment - 1) / alignment * alignment;
    }

    HOST_DEVICE constexpr std::uint32_t slot_for_position(std::uint32_t position) const {
        return position % capacity;
    }

    // The supplied history is valid and at most one ring long. The two spans
    // are in logical order, so the inner loop can advance without taking modulo.
    HOST_DEVICE constexpr SwaSlotSpans slot_spans(SwaHistoryRange history) const {
        if (history.empty()) {
            return {};
        }
        const auto start = slot_for_position(history.valid_begin);
        const auto count = history.valid_end - history.valid_begin;
        const auto until_wrap = capacity - start;
        const auto first_count = count < until_wrap ? count : until_wrap;
        return {{start, first_count}, {0, count - first_count}};
    }
};

struct SwaRingView {
    std::uint8_t* base = nullptr;
    SwaRingLayout layout;
};

}  // namespace deepseek_v41::state

// --------------------------------------------------------------------------
// Planar cache block & ring address views
// --------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a {

// A page or ring stores its data and scale rows in separate planes.
template <class Format, class Byte = std::uint8_t>
struct CacheBlockView {
    Byte* data = nullptr;
    Byte* scales = nullptr;

    HOST_DEVICE constexpr state::cache::BasicCacheRowView<Byte> row(std::uint32_t slot) const {
        return {data + slot * Format::kDataBytes, scales + slot * Format::kScaleBytes};
    }
};

template <class Format>
struct PagedCacheView {
    std::uint8_t* base = nullptr;
    std::size_t page_stride_bytes = 0;
    std::size_t scale_plane_offset = 0;
    std::uint32_t num_pages = 0xffffffffu;

    HOST_DEVICE constexpr CacheBlockView<Format> page(std::uint32_t page_id) const {
        auto* data = base + page_id * page_stride_bytes;
        return {data, data + scale_plane_offset};
    }

    HOST_DEVICE constexpr state::cache::CacheRowView row(state::cache::CacheRowSlot slot) const {
        return page(slot.page_id).row(slot.row);
    }
};

// The Host supplies the already-selected region and resolves the scale offset.
template <class Format>
constexpr PagedCacheView<Format> make_paged_cache_view(state::cache::CacheRegionView<Format> region) {
    return {region.base, region.page_stride_bytes, region.rows_per_page * Format::kDataBytes, 0xffffffffu};
}

template <class Byte>
struct BasicSwaCacheView {
    CacheBlockView<state::cache::Mxfp8Row512, Byte> block;
    state::SwaRingLayout layout;

    // slot is the physical ring slot. The caller uses layout to map positions.
    HOST_DEVICE constexpr state::cache::BasicCacheRowView<Byte> row(std::uint32_t slot) const {
        return block.row(slot);
    }
};

using SwaCacheView = BasicSwaCacheView<std::uint8_t>;
using ConstSwaCacheView = BasicSwaCacheView<const std::uint8_t>;

constexpr SwaCacheView make_swa_cache_view(state::SwaRingView ring) {
    using Format = state::cache::Mxfp8Row512;
    const auto offset = ring.layout.capacity * Format::kDataBytes;
    auto* scales = ring.base ? ring.base + offset : nullptr;
    return {{ring.base, scales}, ring.layout};
}

}  // namespace deepseek_v41::kernels::sm90a

// --------------------------------------------------------------------------
// Batch query spans & sampling RNG state
// --------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>

namespace deepseek_v41::context {

// Pointers in execution descriptors address device memory.
using TokenId = std::int32_t;
using Bf16Bits = std::uint16_t;

template <class T>
struct RowView {
    T* data = nullptr;
    std::size_t row_stride = 0;  // In elements of T.

    HOST_DEVICE constexpr T* row(std::uint32_t index) const {
        return data + index * row_stride;
    }
};

struct QuerySpan {
    std::uint32_t row_begin = 0;
    std::uint32_t row_count = 0;
    std::uint32_t first_position = 0;
};

struct QueryTile {
    std::uint32_t request_index;
    std::uint32_t first_row;
    std::uint32_t row_count;
};

struct EngramHistory {
    TokenId previous[model::engram::kMaxNgramSize - 1]{};  // Oldest to newest.
    std::uint32_t count = 0;
};

struct SamplingRng {
    std::uint64_t seed;
    std::uint64_t counter;
};

struct OutputRow {
    std::uint32_t request_index;
    std::uint32_t row;
};

inline constexpr auto kTextRow = std::numeric_limits<std::uint32_t>::max();
inline constexpr TokenId kNoSampledToken = -1;

// offset names a field with the same type in every compatible descriptor.
template <class T>
HOST_DEVICE inline const T& context_field(const void* descriptor, std::size_t offset) {
    const auto* bytes = static_cast<const unsigned char*>(descriptor);
    return *reinterpret_cast<const T*>(bytes + offset);
}

}  // namespace deepseek_v41::context

// --------------------------------------------------------------------------
// Prefix KV read/write views
// --------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace deepseek_v41::context {

struct RequestPrefixView {
    const std::uint32_t* page_ids = nullptr;  // Physical IDs in logical page order.
    std::uint32_t page_count = 0;            // May include pages reserved for this step.
    std::uint32_t committed_tokens = 0;      // Original tokens, at step entry.
};

struct PrefixPageTableView {
    const RequestPrefixView* requests = nullptr;  // Indexed by batch request index.
    std::uint32_t tokens_per_page = 0;

    // The caller applies query visibility before using a cache row. Each
    // partition uses the same physical page ID even when its row count differs.
    template <model::Compression Compression>
    HOST_DEVICE constexpr state::cache::CacheRowSlot row_slot(
        std::uint32_t request, std::uint32_t compressed_position) const {
        static_assert(Compression == model::Compression::c1 || Compression == model::Compression::c2);
        constexpr auto ratio = static_cast<std::uint32_t>(Compression);
        const auto rows_per_page = tokens_per_page / ratio;
        const auto logical_page = compressed_position / rows_per_page;
        return {requests[request].page_ids[logical_page], compressed_position % rows_per_page};
    }
};

using LatentPageView = kernels::sm90a::PagedCacheView<state::cache::Nvfp4Row512>;
using IndexKPageView = kernels::sm90a::PagedCacheView<state::cache::Mxfp4Row128>;
inline constexpr auto kPrefixSourceCount = model::kLongKvSourceLayers.size();

struct PrefixCacheBinding {
    PrefixPageTableView pages;
    // In model::kLongKvSourceLayers order. Nodes bind their source on the host.
    LatentPageView latent[kPrefixSourceCount]{};
    IndexKPageView index_k[kPrefixSourceCount]{};
};

// layout comes from state::cache::make_prefix_cache_layout. The request array
// is supplied by each batch and may be bound after the arena.
inline std::optional<PrefixCacheBinding> bind_prefix_cache(
    const state::cache::PrefixCacheLayout& layout, std::uint8_t* device_arena,
    std::size_t arena_bytes, const RequestPrefixView* device_requests) {
    if (device_arena == nullptr || layout.size_bytes == 0 || layout.size_bytes > arena_bytes ||
        reinterpret_cast<std::uintptr_t>(device_arena) % layout.kRegionAlignment != 0) {
        return std::nullopt;
    }

    PrefixCacheBinding context{};
    context.pages = {device_requests, layout.tokens_per_page};
    for (std::size_t i = 0; i < layout.sources.size(); ++i) {
        const auto& source = layout.sources[i];
        context.latent[i] = kernels::sm90a::make_paged_cache_view(source.latent(device_arena));
        context.index_k[i] = kernels::sm90a::make_paged_cache_view(source.index_k(device_arena));
    }
    return context;
}

template <class Context>
constexpr void set_prefix_cache(Context& destination, const PrefixCacheBinding& binding) {
    destination.prefix_pages = binding.pages;
    for (std::size_t i = 0; i < kPrefixSourceCount; ++i) {
        destination.latent_pages[i] = binding.latent[i];
        destination.index_k_pages[i] = binding.index_k[i];
    }
}

// A write slot with this page ID preserves an existing cached row.
inline constexpr auto kSkipPrefixWrite = std::numeric_limits<std::uint32_t>::max();

inline constexpr auto kC2SourceCount = [] {
    std::size_t count = 0;
    for (int layer : model::kLongKvSourceLayers) {
        if (model::kLayerPlan[layer].compression == model::Compression::c2) ++count;
    }
    return count;
}();

inline constexpr auto kEmptyPendingPosition = std::numeric_limits<std::uint32_t>::max();

struct C2PendingReadView {
    const float* latent = nullptr;
    const float* gate = nullptr;
    const std::uint32_t* position = nullptr;
};

struct C2PendingWriteView {
    float* latent = nullptr;  // [model::attention::kHeadDim].
    float* gate = nullptr;    // [model::attention::kHeadDim].
    std::uint32_t* position = nullptr;  // Absolute first position or kEmptyPendingPosition.
};

}  // namespace deepseek_v41::context

// --------------------------------------------------------------------------
// Sliding-window attention read/write views
// --------------------------------------------------------------------------

#include <optional>

namespace deepseek_v41::context {

inline constexpr int kEarlySwaLayerCount = model::kPrefillCutLayer;
inline constexpr int kLateSwaLayerCount = model::kTargetLayers - model::kPrefillCutLayer;

struct SwaReadView {
    kernels::sm90a::ConstSwaCacheView ring;
    state::SwaHistoryRange history;
};

struct SwaWriteView {
    kernels::sm90a::SwaCacheView ring;
};

constexpr std::optional<SwaReadView> bind_swa_read(state::SwaRingView ring,
                                                 state::SwaHistoryRange history) {
    if (!history.valid() || (ring.base == nullptr ? !history.empty() : !ring.layout.valid())) {
        return std::nullopt;
    }
    const auto view = kernels::sm90a::make_swa_cache_view(ring);
    return SwaReadView{{{view.block.data, view.block.scales}, view.layout}, history};
}

// The backend orders writes against reads when both views share the ring.
constexpr std::optional<SwaWriteView> bind_swa_write(state::SwaRingView ring) {
    if (ring.base == nullptr || !ring.layout.valid()) {
        return std::nullopt;
    }
    return SwaWriteView{kernels::sm90a::make_swa_cache_view(ring)};
}

}  // namespace deepseek_v41::context

// --------------------------------------------------------------------------
// Execution contexts (Prefill, Decode, MTP, Verify)
// --------------------------------------------------------------------------

namespace deepseek_v41::context {

// Indexer weights_proj outputs, BF16 [rows, 32], one view per index source
// layer (model::kTopKSourceLayers). K5 of the layer writes it and the
// layer's Indexer reads it. Prefill keeps the sources before the cut with the
// early rows and the others with the late rows.
inline constexpr int kIndexSourceCount = static_cast<int>(model::kTopKSourceLayers.size());
inline constexpr int kEarlyIndexSourceCount = [] {
    int count = 0;
    for (int layer : model::kTopKSourceLayers) count += layer < model::kPrefillCutLayer;
    return count;
}();
inline constexpr int kLateIndexSourceCount = kIndexSourceCount - kEarlyIndexSourceCount;

// Position of a layer in model::kTopKSourceLayers, or -1.
constexpr int index_source_slot(int layer) {
    for (int slot = 0; slot < kIndexSourceCount; ++slot) {
        if (model::kTopKSourceLayers[slot] == layer) return slot;
    }
    return -1;
}

// Draft statistics of one MTP row over this rank's vocabulary shard, with
// s = shard logit / draft temperature: max s, sum exp(s - max), and s of the
// sampled draft token (-inf when it lies in another shard). Verify merges
// them across ranks without reading q_logits for the accepted rows.
struct DraftQStats {
    float max;
    float sum_exp;
    float selected;
};

// A graph ending at the cut layer uses this descriptor.
struct PrefillThroughEarlyContext {
    std::uint32_t request_count = 0;
    std::uint32_t early_row_count = 0;
    const QuerySpan* early_query_spans = nullptr;
    const std::uint32_t* early_row_requests = nullptr;  // Request per early row. Null maps row r to request r.
    const TokenId* token_ids = nullptr;
    const EngramHistory* engram_history = nullptr;
    RowView<const Bf16Bits> vision_embeddings;
    const std::uint32_t* row_to_embedding = nullptr;  // kTextRow marks a text row.

    PrefixPageTableView prefix_pages;
    LatentPageView latent_pages[kPrefixSourceCount]{};
    IndexKPageView index_k_pages[kPrefixSourceCount]{};
    const state::cache::PrefixCacheSlot* prefix_write_slots = nullptr;
    // Per slot, the host binds pending[pending_cur] for input and
    // pending[1 - pending_cur] for output. The views must not alias.
    const C2PendingReadView* c2_pending_in[kC2SourceCount]{};
    const C2PendingWriteView* c2_pending_out[kC2SourceCount]{};

    const SwaReadView* early_swa_in[kEarlySwaLayerCount]{};
    const SwaWriteView* early_swa_out[kEarlySwaLayerCount]{};
    const QueryTile* early_query_tiles = nullptr;
    std::uint32_t early_query_tile_count = 0;
    RowView<std::uint32_t> early_topk_positions;
    std::uint32_t* early_topk_counts = nullptr;

    RowView<Bf16Bits> boundary_residual;
    RowView<float> boundary_pre;
    RowView<Bf16Bits> boundary_attention_input;  // Optional prepared input to the cut layer.
    RowView<Bf16Bits> early_index_weights[kEarlyIndexSourceCount]{};  // Slot index_source_slot(layer).
};

// The early fields retain the same offsets as PrefillThroughEarlyContext.
struct PrefillThroughLateContext {
    std::uint32_t request_count = 0;
    std::uint32_t early_row_count = 0;
    const QuerySpan* early_query_spans = nullptr;
    const std::uint32_t* early_row_requests = nullptr;  // Request per early row. Null maps row r to request r.
    const TokenId* token_ids = nullptr;
    const EngramHistory* engram_history = nullptr;
    RowView<const Bf16Bits> vision_embeddings;
    const std::uint32_t* row_to_embedding = nullptr;  // kTextRow marks a text row.

    PrefixPageTableView prefix_pages;
    LatentPageView latent_pages[kPrefixSourceCount]{};
    IndexKPageView index_k_pages[kPrefixSourceCount]{};
    const state::cache::PrefixCacheSlot* prefix_write_slots = nullptr;
    // Per slot, the host binds pending[pending_cur] for input and
    // pending[1 - pending_cur] for output. The views must not alias.
    const C2PendingReadView* c2_pending_in[kC2SourceCount]{};
    const C2PendingWriteView* c2_pending_out[kC2SourceCount]{};

    const SwaReadView* early_swa_in[kEarlySwaLayerCount]{};
    const SwaWriteView* early_swa_out[kEarlySwaLayerCount]{};
    const QueryTile* early_query_tiles = nullptr;
    std::uint32_t early_query_tile_count = 0;
    RowView<std::uint32_t> early_topk_positions;
    std::uint32_t* early_topk_counts = nullptr;

    RowView<Bf16Bits> boundary_residual;
    RowView<float> boundary_pre;
    RowView<Bf16Bits> boundary_attention_input;  // Optional prepared input to the cut layer.
    RowView<Bf16Bits> early_index_weights[kEarlyIndexSourceCount]{};  // Slot index_source_slot(layer).

    std::uint32_t late_row_count = 0;
    std::uint32_t late_query_tile_count = 0;
    const QuerySpan* late_query_spans = nullptr;
    const std::uint32_t* late_row_requests = nullptr;  // Request per late row. Null maps row r to request r.
    const QueryTile* late_query_tiles = nullptr;
    const std::uint32_t* late_source_rows = nullptr;  // Early row per late row. Null for identity.
    const SwaReadView* late_swa_in[kLateSwaLayerCount]{};
    const SwaWriteView* late_swa_out[kLateSwaLayerCount]{};

    RowView<std::uint32_t> late_topk_positions;
    std::uint32_t* late_topk_counts = nullptr;
    RowView<std::uint32_t> candidate_blocks;
    std::uint32_t* candidate_counts = nullptr;

    const float* temperatures = nullptr;
    SamplingRng* rng = nullptr;
    const OutputRow* output_rows = nullptr;
    std::uint32_t output_row_count = 0;
    RowView<float> logits;
    TokenId* next_tokens = nullptr;
    // The runtime binds the BF16 [cap, 15360] view from dspark_mean() on the
    // step's Prefill ExchangeContext, constructed with ExchangeOptions.
    // DSpark writes the full chunk of global [L37 | L38 | L39] rows, 5120
    // elements per layer, valid until that context's next DSpark launch.
    RowView<Bf16Bits> draft_hidden;
    // Slot index_source_slot(layer) - kEarlyIndexSourceCount.
    RowView<Bf16Bits> late_index_weights[kLateIndexSourceCount]{};
};

// Early and late nodes consume their fields at the same offsets.
struct PrefillThroughDraftSeedContext {
    std::uint32_t request_count = 0;
    std::uint32_t early_row_count = 0;
    const QuerySpan* early_query_spans = nullptr;
    const std::uint32_t* early_row_requests = nullptr;  // Request per early row. Null maps row r to request r.
    const TokenId* token_ids = nullptr;
    const EngramHistory* engram_history = nullptr;
    RowView<const Bf16Bits> vision_embeddings;
    const std::uint32_t* row_to_embedding = nullptr;  // kTextRow marks a text row.

    PrefixPageTableView prefix_pages;
    LatentPageView latent_pages[kPrefixSourceCount]{};
    IndexKPageView index_k_pages[kPrefixSourceCount]{};
    const state::cache::PrefixCacheSlot* prefix_write_slots = nullptr;
    // Per slot, the host binds pending[pending_cur] for input and
    // pending[1 - pending_cur] for output. The views must not alias.
    const C2PendingReadView* c2_pending_in[kC2SourceCount]{};
    const C2PendingWriteView* c2_pending_out[kC2SourceCount]{};

    const SwaReadView* early_swa_in[kEarlySwaLayerCount]{};
    const SwaWriteView* early_swa_out[kEarlySwaLayerCount]{};
    const QueryTile* early_query_tiles = nullptr;
    std::uint32_t early_query_tile_count = 0;
    RowView<std::uint32_t> early_topk_positions;
    std::uint32_t* early_topk_counts = nullptr;

    RowView<Bf16Bits> boundary_residual;
    RowView<float> boundary_pre;
    RowView<Bf16Bits> boundary_attention_input;  // Optional prepared input to the cut layer.
    RowView<Bf16Bits> early_index_weights[kEarlyIndexSourceCount]{};  // Slot index_source_slot(layer).

    std::uint32_t late_row_count = 0;
    std::uint32_t late_query_tile_count = 0;
    const QuerySpan* late_query_spans = nullptr;
    const std::uint32_t* late_row_requests = nullptr;  // Request per late row. Null maps row r to request r.
    const QueryTile* late_query_tiles = nullptr;
    const std::uint32_t* late_source_rows = nullptr;  // Early row per late row. Null for identity.
    const SwaReadView* late_swa_in[kLateSwaLayerCount]{};
    const SwaWriteView* late_swa_out[kLateSwaLayerCount]{};

    RowView<std::uint32_t> late_topk_positions;
    std::uint32_t* late_topk_counts = nullptr;
    RowView<std::uint32_t> candidate_blocks;
    std::uint32_t* candidate_counts = nullptr;

    const float* temperatures = nullptr;
    SamplingRng* rng = nullptr;
    const OutputRow* output_rows = nullptr;
    std::uint32_t output_row_count = 0;
    RowView<float> logits;
    TokenId* next_tokens = nullptr;
    // The runtime binds dspark_mean() on the late stage's Prefill ExchangeContext,
    // constructed with ExchangeOptions. The BF16 [cap, 15360] view holds the full
    // chunk of global [L37 | L38 | L39] rows (5120 elements per layer), valid
    // until the next DSpark launch on that context.
    RowView<Bf16Bits> draft_hidden;
    // Slot index_source_slot(layer) - kEarlyIndexSourceCount.
    RowView<Bf16Bits> late_index_weights[kLateIndexSourceCount]{};

    std::uint32_t seed_row_count = 0;
    const QuerySpan* seed_query_spans = nullptr;
    const std::uint32_t* seed_row_requests = nullptr;  // Request per seed row. Null maps row r to request r.
    const std::uint32_t* seed_source_rows = nullptr;  // Late row per seed row. Null for identity.
    const SwaWriteView* draft_swa_out[model::draft::kLayers]{};
};

struct DecodeContext {
    std::uint32_t request_count = 0;
    std::uint32_t row_count = 0;
    const QuerySpan* query_spans = nullptr;
    const std::uint32_t* row_requests = nullptr;  // Request per row. Null maps row r to request r.
    const TokenId* input_tokens = nullptr;  // One token or anchor per request.
    const float* temperatures = nullptr;
    SamplingRng* rng = nullptr;

    const EngramHistory* engram_history = nullptr;
    PrefixPageTableView prefix_pages;
    LatentPageView latent_pages[kPrefixSourceCount]{};
    IndexKPageView index_k_pages[kPrefixSourceCount]{};
    const state::cache::PrefixCacheSlot* prefix_write_slots = nullptr;
    // Per slot, the host binds pending[pending_cur] for input and
    // pending[1 - pending_cur] for output. The views must not alias.
    const C2PendingReadView* c2_pending_in[kC2SourceCount]{};
    const C2PendingWriteView* c2_pending_out[kC2SourceCount]{};

    const SwaReadView* early_swa_in[kEarlySwaLayerCount]{};
    const SwaWriteView* early_swa_out[kEarlySwaLayerCount]{};
    const SwaReadView* late_swa_in[kLateSwaLayerCount]{};
    const SwaWriteView* late_swa_out[kLateSwaLayerCount]{};

    RowView<std::uint32_t> topk_positions;
    std::uint32_t* topk_counts = nullptr;
    RowView<std::uint32_t> candidate_blocks;
    std::uint32_t* candidate_counts = nullptr;
    RowView<Bf16Bits> index_weights[kIndexSourceCount]{};  // Slot index_source_slot(layer).
    TokenId* next_tokens = nullptr;
};

struct MtpContext {
    std::uint32_t request_count = 0;
    std::uint32_t row_count = 0;
    const QuerySpan* query_spans = nullptr;
    const std::uint32_t* row_requests = nullptr;  // Request per row. Null maps row r to request r.
    const TokenId* input_tokens = nullptr;  // One token or anchor per request.
    const float* temperatures = nullptr;
    SamplingRng* rng = nullptr;

    const SwaReadView* draft_swa_in[model::draft::kLayers]{};
    // Writes the draft block KV before its attention. The target ring reserves
    // the block beyond the committed history, or it is a provisional region.
    const SwaWriteView* draft_swa_out[model::draft::kLayers]{};
    RowView<TokenId> draft_tokens;
    std::uint32_t* draft_counts = nullptr;
    // Row b * model::draft::kBlockSize + i holds draft step i of request b.
    // Both stay with the request's slot until its Verify. q_logits are this
    // rank's shard logits before temperature; a null data pointer means
    // Verify recomputes the rejected row's shard instead.
    RowView<float> q_logits;
    DraftQStats* q_stats = nullptr;
};

struct VerifyContext {
    std::uint32_t request_count = 0;
    std::uint32_t row_count = 0;
    const QuerySpan* query_spans = nullptr;
    // Request per row. Required: Verify rows outnumber requests.
    const std::uint32_t* row_requests = nullptr;
    const TokenId* input_tokens = nullptr;  // One token or anchor per request.
    const float* temperatures = nullptr;
    // counter is the Verify round of the request; it advances once per
    // Verify and travels with the P/D handoff.
    SamplingRng* rng = nullptr;

    const EngramHistory* engram_history = nullptr;
    PrefixPageTableView prefix_pages;
    LatentPageView latent_pages[kPrefixSourceCount]{};
    IndexKPageView index_k_pages[kPrefixSourceCount]{};
    const state::cache::PrefixCacheSlot* prefix_write_slots = nullptr;
    // Per slot, the host binds pending[pending_cur] for input and
    // pending[1 - pending_cur] for output. The views must not alias.
    const C2PendingReadView* c2_pending_in[kC2SourceCount]{};
    const C2PendingWriteView* c2_pending_out[kC2SourceCount]{};

    const SwaReadView* early_swa_in[kEarlySwaLayerCount]{};
    const SwaWriteView* early_swa_out[kEarlySwaLayerCount]{};
    const SwaReadView* late_swa_in[kLateSwaLayerCount]{};
    const SwaWriteView* late_swa_out[kLateSwaLayerCount]{};

    RowView<std::uint32_t> topk_positions;
    std::uint32_t* topk_counts = nullptr;
    RowView<std::uint32_t> candidate_blocks;
    std::uint32_t* candidate_counts = nullptr;
    RowView<Bf16Bits> index_weights[kIndexSourceCount]{};  // Slot index_source_slot(layer).

    RowView<const TokenId> draft_tokens;
    const std::uint32_t* draft_counts = nullptr;
    RowView<const float> q_logits;  // MtpContext::q_logits of the same slot.
    const DraftQStats* q_stats = nullptr;
    // Per-query provisional pending checkpoints stay alive through commit.
    const C2PendingWriteView* c2_pending_after_query[kC2SourceCount]{};
    // The runtime binds the BF16 [cap, 15360] view from dspark_mean() on the
    // step's Verify ExchangeContext, constructed with ExchangeOptions.
    // DSpark writes all T = 5B global [L37 | L38 | L39] rows, 5120 elements
    // per layer, valid until that context's next DSpark launch.
    RowView<Bf16Bits> draft_hidden;
    const SwaWriteView* draft_swa_out[model::draft::kLayers]{};
    std::uint32_t* accepted_counts = nullptr;  // Excludes the anchor.
    TokenId* sampled_tokens = nullptr;        // Correction or bonus token, or kNoSampledToken.
};

}  // namespace deepseek_v41::context
