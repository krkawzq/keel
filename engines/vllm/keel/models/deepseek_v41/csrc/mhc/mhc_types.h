#pragma once

// Core layouts, constants, and descriptors for Keel DeepSeek V4.1 SM90a mHC
// junction and fused Engram operators.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace keel_deepseek_v41::mhc {

inline constexpr int kHidden = 5120;
inline constexpr int kStreams = 4;
inline constexpr int kMix = (2 + kStreams) * kStreams;  // 24
inline constexpr int kFlat = kHidden * kStreams;        // 20480
inline constexpr int kEngramKv = (kStreams + 1) * kHidden;  // 25600

// Warp geometry for coalesced direct reads of checkpoint hc_fn [24, 20480]:
// each lane handles 4 consecutive dimensions (1 float4 = 16 B from hc_fn,
// 1 uint2 = 8 B from BF16 residual), so one warp covers 128 dims (512 B
// contiguous per hc_fn row) and 40 warps cover the full 5120 hidden dim.
inline constexpr int kLaneDims = 4;
inline constexpr int kWarpDims = 32 * kLaneDims;        // 128
inline constexpr int kWarpSlices = kHidden / kWarpDims; // 40

// 128-bit (uint4) BF16 chunk geometry: 8 dims per lane (16 B BF16 / 32 B FP32),
// 256 dims per warp, 20 slices across the 5120 hidden dim (divisors <= 16: 1, 2, 4, 5, 10).
inline constexpr int kChunkDims = 8;
inline constexpr int kChunkWarpDims = 32 * kChunkDims;          // 256
inline constexpr int kChunkSlices = kHidden / kChunkWarpDims;   // 20

inline constexpr int kMaxTp = 8;
inline constexpr int kFlagStride = 32;  // 128-byte cache line per writer

using Bf16Bits = std::uint16_t;

enum class CommKind : std::int64_t {
    kOneshot = 0,
    kExchange = 1,
};

enum class CommMode : std::int64_t {
    kAuto = 0,
    kOneshot = 1,
    kExchangeTwoStep = 2,
    kExchangeLamport = 3,
    kExchangePull = 4,
    kExchangeNvls = 5,
};

struct MhcHyperParams {
    float rms_norm_eps = 1e-20f;
    float hc_eps = 1e-6f;
    float hc_post_alpha = 2.0f;
    int hc_sinkhorn_iters = 20;
    float norm_eps = 1e-20f;
    float engram_clamp = 1e-6f;
};

// Symmetric cross-device pointers for one rank's TP reduction contexts.
struct PartialSource {
    const void* local = nullptr;
    void* partial[kMaxTp]{};
    std::size_t parity_stride = 0;
    const void* multicast = nullptr;
    void* unicast = nullptr;
    void* multicast_ag = nullptr;
    void* unicast_ag = nullptr;
    void* rs_inbox[kMaxTp]{};
    std::size_t rs_slot_stride = 0;
    std::size_t rs_parity_stride = 0;
    void* lamport_inbox[kMaxTp]{};
    std::size_t lamport_slot_stride = 0;
    std::size_t lamport_parity_stride = 0;
    void* ag_buf[kMaxTp]{};
    std::size_t ag_parity_stride = 0;
    std::uint32_t* rank_flags[kMaxTp]{};
    std::uint32_t* cta_flags[kMaxTp]{};
    std::uint32_t* epoch = nullptr;
    std::uint32_t* ticket = nullptr;
    unsigned char* arena[kMaxTp]{};
    int rank = 0;
    int tp = 1;
    std::uint32_t capacity = 0;
    std::uint32_t lamport_capacity = 0;
    int fixed_row_blocks = 16;
};

__host__ __device__ constexpr std::uint32_t shard_begin(std::uint32_t rows, int rank, int tp) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(rows) * static_cast<std::uint32_t>(rank) /
                                      static_cast<std::uint32_t>(tp));
}

__host__ __device__ constexpr std::uint32_t shard_capacity(std::uint32_t capacity, int tp) {
    return (capacity + static_cast<std::uint32_t>(tp) - 1u) / static_cast<std::uint32_t>(tp);
}

struct MhcExpandParams {
    std::uint32_t rows = 0;
    const Bf16Bits* x = nullptr;          // [T, 5120] (ignored if ag_base != nullptr)
    const unsigned char* ag_base = nullptr;  // Device-parity BF16 reduced input base (Exchange mode)
    std::size_t ag_parity_stride = 0;
    const std::uint32_t* ag_epoch = nullptr;
    const float* hc_fn = nullptr;         // [24, 5120] if broadcast_fn else [24, 20480]
    bool broadcast_fn = true;
    const float* hc_scale = nullptr;      // [3]
    const float* hc_base = nullptr;       // [24]
    const void* norm_weight = nullptr;    // [5120], Bf16Bits or float
    Bf16Bits* residual_out = nullptr;     // [T, 4, 5120]
    float* post_mix_out = nullptr;        // [T, 4]
    float* res_mix_out = nullptr;         // [T, 4, 4]
    Bf16Bits* normed_out = nullptr;       // [T, 5120]
    float* next_pre_mix_out = nullptr;    // [T, 4]
    std::uint8_t* fp8_out = nullptr;      // Optional [T, 5120] E4M3 FP8 normed output (1x128)
    std::uint32_t* fp8_scale_out = nullptr;  // Optional [40, fp8_t_aligned] FP32 scale bits
    std::uint32_t fp8_t_aligned = 0;      // align_up(T, 128)
    std::uint8_t* fp8_tok_out = nullptr;  // Optional [T, 5120] E4M3 per-token FP8 normed output (for MoE High-T)
    float* fp8_tok_scale_out = nullptr;   // Optional [T] FP32 per-token amax/448 scale
    bool skip_bf16_normed = false;        // When fp8_out != nullptr, skip redundant BF16 normed_out store
    bool skip_mixes = false;
    PartialSource partials{};
    MhcHyperParams hp{};
};

struct MhcCombineParams {
    const float* slots_fp32 = nullptr;       // [T * K, 5120] FP32 (used when !slots_is_bf16)
    const Bf16Bits* slots_bf16 = nullptr;    // [T * K, 5120] BF16 (used when slots_is_bf16)
    const std::int32_t* topk_ids = nullptr;  // [T, K] int32 (negative => skip slot)
    const void* shared_out = nullptr;        // [T, 5120] BF16 or FP32, optional
    int top_k = 0;                           // 6 or 3 (0 => disabled)
    bool shared_is_f32 = false;
    bool slots_is_bf16 = false;
};

struct MhcMixesParams {
    std::uint32_t rows = 0;
    const Bf16Bits* act = nullptr;        // [T, 5120] if broadcast_fn else [T, 20480]
    std::size_t act_row_stride = 0;       // Row stride in Bf16 elements (0 => default KDim)
    const float* hc_fn = nullptr;         // [24, 5120] if broadcast_fn else [24, 20480] (FP32)
    const std::uint16_t* hc_fn_f16 = nullptr;  // Optional FP16 [24, KDim] (half HBM traffic)
    const Bf16Bits* hc_fn_bf16_split = nullptr;  // Optional bit-exact pre-split [2, 24, KDim] BF16 (hi, lo)
    bool broadcast_fn = false;
    bool low_contention = false;          // True on side mixes_stream: cap CTAs to avoid starving main_stream
    const float* hc_scale = nullptr;      // [3]
    const float* hc_base = nullptr;       // [24]
    float* post_mix_out = nullptr;        // [T, 4]
    float* res_mix_out = nullptr;         // [T, 4, 4]
    float* next_pre_mix_out = nullptr;    // [T, 4]
    MhcHyperParams hp{};
};

struct MhcPostPreParams {
    std::uint32_t rows = 0;
    const void* x = nullptr;              // [T, 5120] Bf16Bits or float (ignored if ag_base != nullptr)
    const unsigned char* ag_base = nullptr;  // Device-parity BF16 reduced input base (Exchange mode)
    std::size_t ag_parity_stride = 0;
    const std::uint32_t* ag_epoch = nullptr;

    const Bf16Bits* residual_in = nullptr;  // [T, 4, 5120]
    const float* post_mix_in = nullptr;     // [T, 4]
    const float* res_mix_in = nullptr;      // [T, 4, 4]
    const float* pre_mix_in = nullptr;      // [T, 4] or nullptr (selects stream 0)
    const float* hc_fn = nullptr;           // [24, 20480] FP32
    const float* hc_scale = nullptr;        // [3] FP32
    const float* hc_base = nullptr;         // [24] FP32
    const void* norm_weight = nullptr;      // [5120], Bf16Bits or float

    const Bf16Bits* engram_kv = nullptr;       // [T, 25600] BF16
    const Bf16Bits* engram_q_weight = nullptr; // [4, 5120] BF16
    const Bf16Bits* engram_k_weight = nullptr; // [4, 5120] BF16
    const float* engram_weight = nullptr;      // [4, 5120] FP32 pre-multiplied q*k (optional)
    const std::uint8_t* engram_mask = nullptr; // [T] uint8/bool, optional

    Bf16Bits* residual_out = nullptr;     // [T, 4, 5120]
    float* post_mix_out = nullptr;        // [T, 4]
    float* res_mix_out = nullptr;         // [T, 4, 4]
    Bf16Bits* normed_out = nullptr;       // [T, 5120]
    float* next_pre_mix_out = nullptr;    // [T, 4]
    Bf16Bits* aux_out = nullptr;          // [T, 5120] with row stride aux_row_stride, optional
    std::size_t aux_row_stride = kHidden;
    std::uint8_t* fp8_out = nullptr;      // Optional [T, 5120] E4M3 FP8 normed output (1x128)
    std::uint32_t* fp8_scale_out = nullptr;  // Optional [40, fp8_t_aligned] FP32 scale bits
    std::uint32_t fp8_t_aligned = 0;      // align_up(T, 128)
    std::uint8_t* fp8_tok_out = nullptr;  // Optional [T, 5120] E4M3 per-token FP8 normed output (for MoE High-T)
    float* fp8_tok_scale_out = nullptr;   // Optional [T] FP32 per-token amax/448 scale
    bool skip_bf16_normed = false;        // When fp8_out != nullptr, skip redundant BF16 normed_out store
    bool skip_mixes = false;
    bool norm_only = false;
    Bf16Bits* reduced_y_out = nullptr;               // Optional [T_late, 5120] BF16 reduced-y output
    const std::int32_t* reduced_y_row_map = nullptr; // Optional [T] int32 map (row -> dst_row or <0)
    std::uint32_t reduced_y_begin = 0;               // Contiguous slice [begin, end) when row_map == nullptr
    std::uint32_t reduced_y_end = 0;

    PartialSource partials{};
    MhcCombineParams combine{};
    MhcHyperParams hp{};
};

struct MhcFinalCollapseParams {
    std::uint32_t rows = 0;
    const void* x = nullptr;                  // [T, 5120] Bf16Bits or float (ignored if ag_base != nullptr)
    const unsigned char* ag_base = nullptr;   // Device-parity BF16 reduced input base (Exchange mode)
    std::size_t ag_parity_stride = 0;
    const std::uint32_t* ag_epoch = nullptr;
    const Bf16Bits* residual_in = nullptr;    // [T, 4, 5120]
    const float* post_mix_in = nullptr;       // [T, 4]
    const float* res_mix_in = nullptr;        // [T, 4, 4]
    const float* pre_mix_in = nullptr;        // [T, 4]
    Bf16Bits* collapsed_out = nullptr;        // [T, 5120]
    Bf16Bits* aux_out = nullptr;              // [T, 5120] with row stride aux_row_stride, optional
    std::size_t aux_row_stride = kHidden;
    PartialSource partials{};
    MhcCombineParams combine{};
};

}  // namespace keel_deepseek_v41::mhc
