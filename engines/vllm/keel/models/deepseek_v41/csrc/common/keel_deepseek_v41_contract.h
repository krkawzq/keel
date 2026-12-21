#pragma once

// Shared C++/CUDA contract for the Keel DeepSeek V4.1 SM90a custom op extension.
// All sub-modules (MLA, KV write/commit, Spec/HX) register into the single
// `keel_deepseek_v41` PyTorch operator library through this header.

#include <cstdint>

namespace torch {
class Library;
}

namespace keel_deepseek_v41 {

// Fixed DeepSeek-V4.1-Flash model constants.
inline constexpr int kHiddenSize = 5120;
inline constexpr int kQueryHeads = 64;
inline constexpr int kHeadDim = 512;
inline constexpr int kRopeDim = 64;
inline constexpr int kNopeDim = 448;
inline constexpr int kQLoraRank = 1280;
inline constexpr int kOLoraRank = 1024;
inline constexpr int kOGroups = 8;
inline constexpr int kSlidingWindow = 128;
inline constexpr int kTopK = 512;
inline constexpr int kIndexHeads = 32;
inline constexpr int kIndexHeadDim = 128;
inline constexpr int kCandidateBlockSize = 8;
inline constexpr int kCandidateTopkBlocks = 2048;
inline constexpr int kHcMult = 4;
inline constexpr int kMainExperts = 384;
inline constexpr int kMainTopK = 6;
inline constexpr int kDraftExperts = 128;
inline constexpr int kDraftTopK = 3;
inline constexpr int kMoeIntermediate = 2304;
inline constexpr int kDraftBlockSize = 5;
inline constexpr int kVocabSize = 129280;
inline constexpr int kMarkovRank = 256;
inline constexpr int kDsparkNoiseTokenId = 128799;

// Physical cache record sizes (planar data-then-scale inside every ring/page).
inline constexpr int kSwaDataBytes = 512;
inline constexpr int kSwaScaleBytes = 16;
inline constexpr int kSwaRowBytes = 528;
inline constexpr int kSwaRingAlign = 512;

// Thread-local Stage-1 Two-Batch Overlap (TBO) SM partitioning overrides (0 = disabled).
int get_tbo_reserve_sms();
void set_tbo_reserve_sms(int reserve_sms);
int get_tbo_comm_ctas();
void set_tbo_comm_ctas(int comm_ctas);

inline constexpr int kNvfp4DataBytes = 256;
inline constexpr int kNvfp4ScaleBytes = 32;
inline constexpr int kNvfp4RowBytes = 288;
inline constexpr int kNvfp4PageAlign = 256;

inline constexpr std::uint32_t kEmptyPendingPosition = 0xffffffffu;
inline constexpr std::uint32_t kSkipPrefixWrite = 0xffffffffu;

// Sparse MLA mode enum (matches Python ops.py constants).
enum class MlaMode : int {
    kDecode = 0,
    kVerify = 1,
    kMtp = 2,
    kPrefill = 3,
};

// Long-range KV compression type.
enum class LongKvKind : int {
    kNone = 0,
    kC1 = 1,
    kC2 = 2,
};

// Output form for sparse MLA epilogue.
// kBf16Raw applies inverse RoPE in-register and writes BF16 directly without
// FP8 quantization/dequantization round-trip (feeds Humming W8A16 wo_a directly).
enum class MlaCtxForm : int {
    kBf16Raw = 0,
    kFp8 = 1,
    kBf16Grid = 2,
};

// Sub-module registration hooks invoked from bindings/module.cpp.
void register_mla_ops(torch::Library& m);
void register_kv_ops(torch::Library& m);
void register_spec_ops(torch::Library& m);
void register_mhc_ops(torch::Library& m);
void register_indexer_ops(torch::Library& m);
void register_moe_ops(torch::Library& m);
void register_attn_proj_ops(torch::Library& m);
void register_lm_head_ops(torch::Library& m);

}  // namespace keel_deepseek_v41
