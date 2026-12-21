#pragma once

// Sparse MLA core: SWA window plus long-range top-k over one shared 512-wide
// latent, sink in the denominator, inverse RoPE on the last 64 values and the
// act_quant ctx handed to wo_a. See sparse_mla_instances.h for the compiled families.

#include "common/batch_context.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace deepseek_v41::kernels::sm90a {

inline constexpr int kSparseMlaHeadDim = model::attention::kHeadDim;
inline constexpr int kSparseMlaRopeDim = model::attention::kRopeDim;
inline constexpr int kSparseMlaWindow = model::attention::kSlidingWindow;
inline constexpr int kSparseMlaTopK = model::indexer::kTopK;
inline constexpr int kSparseMlaMtpRows = model::draft::kBlockSize;
// The most keys one query row can see: a full window and the whole draft
// block (MTP), or a full window and a full top-k (compressed layers).
inline constexpr int kSparseMlaMaxSwaKeys = kSparseMlaWindow + kSparseMlaMtpRows;
inline constexpr int kSparseMlaMaxKeys = kSparseMlaWindow + kSparseMlaTopK;
inline constexpr std::uint32_t kSparseMlaMaxRows = 16640;  // 16384 + 256 padded headroom
inline constexpr int kSparseMlaCtxGroup = 32;  // act_quant group of the ctx.

constexpr int sparse_mla_heads(int tp) { return model::attention::kQueryHeads / tp; }

enum class SparseMlaMode : std::uint8_t {
    decode,   // One row per request: window history plus the row itself.
    verify,   // M+1 rows per request, causal inside the block.
    mtp,      // Draft block rows: draft history window plus the whole block.
    prefill,  // Chunk rows, each with its own causal window.
};

// Long-range source of the layer. The compression only changes which page
// partition the top-k positions address.
enum class SparseMlaLongKv : std::uint8_t { none, c1, c2 };

constexpr SparseMlaLongKv sparse_mla_long_kv(model::Compression compression) {
    return compression == model::Compression::c1   ? SparseMlaLongKv::c1
           : compression == model::Compression::c2 ? SparseMlaLongKv::c2
                                                   : SparseMlaLongKv::none;
}

inline bool valid_sparse_mla_page_params(std::uint32_t tokens_per_page, std::uint32_t compress_ratio) {
    if (compress_ratio != 1u && compress_ratio != 2u) return false;
    if (tokens_per_page == 0u || (tokens_per_page % compress_ratio) != 0u) return false;
    const std::uint32_t rpp = tokens_per_page / compress_ratio;
    return rpp > 0u && (rpp & (rpp - 1u)) == 0u;
}

// Rows and keys of one attention call. Row r belongs to request
// row_requests[r] (r when null) at position first_position + r - row_begin
// of that request's span.
//
// SWA keys: positions below the span's first_position come from swa_history
// (the ring at step entry, restricted to its valid range), positions at or
// past it from swa_current (this step's rows, written at slot(position)
// before the attention). Decode, Verify and Prefill rows see the window
// [p - 127, p]; MTP rows see the 128 positions before the block and every
// row of the block. Long-range keys: topk_positions[r][0..topk_counts[r]),
// logical compressed positions of the request, already visible to the row.
struct SparseMlaInputs {
    SparseMlaMode mode = SparseMlaMode::decode;
    std::uint32_t row_count = 0;
    std::uint32_t request_count = 0;
    const context::QuerySpan* query_spans = nullptr;
    const std::uint32_t* row_requests = nullptr;
    // Prefill row tiles: rows of one request sharing a CTA. Kernels that pack
    // rows read them; others ignore them.
    const context::QueryTile* query_tiles = nullptr;
    std::uint32_t query_tile_count = 0;

    context::RowView<const context::Bf16Bits> q;  // BF16 [rows, heads * 512] after RoPE.
    const float* sink = nullptr;                  // [heads], this rank's heads.

    const context::SwaReadView* swa_history = nullptr;   // Per request.
    const context::SwaWriteView* swa_current = nullptr;  // Per request.

    SparseMlaLongKv long_kv = SparseMlaLongKv::none;
    context::PrefixPageTableView pages;
    context::LatentPageView latent;
    context::RowView<const std::uint32_t> topk_positions;
    const std::uint32_t* topk_counts = nullptr;

    context::RowView<const float> rope;  // The layer's table: [position, cos(32) then sin(32)].

    // C8 scalars written before the Graph is submitted. The host counts
    // above are fallbacks, except that request_count is the request bound
    // when device_requests is supplied.
    const std::uint32_t* device_rows = nullptr;
    const std::uint32_t* device_requests = nullptr;
};

// ctx as wo_a consumes it (interface): E4M3 row-major
// [row_capacity][heads * 512] in head order; UE8M0 scale of row r, column k
// at ((k / 128) * scale_rows + r) * 4 + (k / 32) % 4, scale_rows =
// round_up(row_capacity, 128). Values are the act_quant of the BF16 output
// after inverse RoPE. ctx_bf16, when bound, receives the dequantized values
// as BF16 [rows, heads * 512] (exact: E4M3 times a power of two).
struct SparseMlaOutputs {
    std::uint8_t* ctx = nullptr;
    std::uint8_t* ctx_scales = nullptr;
    std::uint32_t scale_rows = 0;
    context::RowView<context::Bf16Bits> ctx_bf16;
    // E4 (reduce = deferred): split k's unnormalized output and per-head
    // (m, l), m in log2 units of the scaled scores, for the consumer to merge:
    // partial_o[(k * partial_rows + row) * heads * 512 + head * 512 + d],
    // partial_ml[(k * partial_rows + row) * heads + head].
    float* partial_o = nullptr;
    float2* partial_ml = nullptr;
    std::uint32_t partial_rows = 0;
    // Direct BF16 epilogue: write inverse-RoPE'd BF16 directly to ctx_bf16
    // without FP8 quantization/dequantization; ctx and ctx_scales may be null.
    bool bf16_raw = false;
    // Fused 1x128 FP32-scale FP8 epilogue (for WO_A ACT_BLK128):
    // When true (with bf16_raw == true), writes K128 E4M3 codes to ctx [rows, H*512]
    // and K128 FP32 scales (stored as uint32_t) to ctx_scales [H*512/128, scale_rows].
    // If ctx_bf16.data != nullptr, also writes inverse-RoPE'd BF16 to ctx_bf16;
    // if ctx_bf16.data == nullptr, skips the BF16 write completely (pure CTX_FP8_BLK128).
    bool fp8_blk128 = false;
};

// Test hook: kernels instantiated with the debug flag write each row's
// pre-softmax logits (q . k / sqrt(512), FP32) at [row][head][key] in the
// canonical key order: SWA keys by ascending position, then the top-k list.
struct SparseMlaDebug {
    float* logits = nullptr;  // [rows, heads, kSparseMlaMaxKeys].
};

// ---------------------------------------------------------------------------
// Binding from the execution descriptors. The host selects the layer; these
// gather the fields of one attention call.

struct SparseMlaLayerBinding {
    int layer = 0;  // Target layer 0-39, or kTargetLayers + i for draft layer i.
    int long_kv_slot = -1;  // Index of the layer's source in model::kLongKvSourceLayers.
    SparseMlaLongKv long_kv = SparseMlaLongKv::none;
};

constexpr SparseMlaLayerBinding sparse_mla_layer(int layer) {
    const auto& plan = model::kLayerPlan[layer];
    int slot = -1;
    for (std::size_t i = 0; i < model::kLongKvSourceLayers.size(); ++i) {
        if (model::kLongKvSourceLayers[i] == plan.long_kv_source) slot = static_cast<int>(i);
    }
    return {layer, slot, sparse_mla_long_kv(plan.compression)};
}

// Stable device addresses from the segment's C8 descriptor. A caller with
// no device descriptor can bind the fixed host counts instead.
struct SparseMlaCounts {
    const std::uint32_t* rows = nullptr;
    const std::uint32_t* requests = nullptr;
};

namespace sparse_mla_detail {
template <class Context>
constexpr void bind_long(SparseMlaInputs& in, const Context& c, SparseMlaLayerBinding layer,
                         context::RowView<std::uint32_t> topk, const std::uint32_t* counts) {
    in.long_kv = layer.long_kv;
    if (layer.long_kv == SparseMlaLongKv::none) return;
    in.pages = c.prefix_pages;
    in.latent = c.latent_pages[layer.long_kv_slot];
    in.topk_positions = {topk.data, topk.row_stride};
    in.topk_counts = counts;
}
}  // namespace sparse_mla_detail

// Decode and Verify: the layer reads early_swa_in / late_swa_in for history
// and the matching *_swa_out ring for this step's rows.
template <class Context>
constexpr SparseMlaInputs bind_sparse_mla_target(const Context& c, SparseMlaMode mode, int layer,
                                                 context::RowView<const context::Bf16Bits> q, const float* sink,
                                                 context::RowView<const float> rope, SparseMlaCounts counts = {}) {
    const auto binding = sparse_mla_layer(layer);
    SparseMlaInputs in{};
    in.mode = mode;
    in.row_count = c.row_count;
    in.request_count = c.request_count;
    in.query_spans = c.query_spans;
    in.row_requests = c.row_requests;
    in.q = q;
    in.sink = sink;
    in.rope = rope;
    in.device_rows = counts.rows;
    in.device_requests = counts.requests;
    if (layer < model::kPrefillCutLayer) {
        in.swa_history = c.early_swa_in[layer];
        in.swa_current = c.early_swa_out[layer];
    } else {
        in.swa_history = c.late_swa_in[layer - model::kPrefillCutLayer];
        in.swa_current = c.late_swa_out[layer - model::kPrefillCutLayer];
    }
    sparse_mla_detail::bind_long(in, c, binding, c.topk_positions, c.topk_counts);
    return in;
}

// MTP draft layer i: draft history ring and the draft block written before
// the attention.
inline SparseMlaInputs bind_sparse_mla_mtp(const context::MtpContext& c, int draft_layer,
                                           context::RowView<const context::Bf16Bits> q, const float* sink,
                                           context::RowView<const float> rope, SparseMlaCounts counts = {}) {
    SparseMlaInputs in{};
    in.mode = SparseMlaMode::mtp;
    in.row_count = c.row_count;
    in.request_count = c.request_count;
    in.query_spans = c.query_spans;
    in.row_requests = c.row_requests;
    in.q = q;
    in.sink = sink;
    in.rope = rope;
    in.device_rows = counts.rows;
    in.device_requests = counts.requests;
    in.swa_history = c.draft_swa_in[draft_layer];
    in.swa_current = c.draft_swa_out[draft_layer];
    return in;
}

// Prefill: layers below the cut run on the early rows, the rest on the late
// rows (PrefillThroughLateContext or PrefillThroughDraftSeedContext).
template <class Context>
constexpr SparseMlaInputs bind_sparse_mla_prefill(const Context& c, int layer,
                                                  context::RowView<const context::Bf16Bits> q, const float* sink,
                                                  context::RowView<const float> rope, SparseMlaCounts counts = {}) {
    const auto binding = sparse_mla_layer(layer);
    SparseMlaInputs in{};
    in.mode = SparseMlaMode::prefill;
    in.request_count = c.request_count;
    in.q = q;
    in.sink = sink;
    in.rope = rope;
    in.device_rows = counts.rows;
    in.device_requests = counts.requests;
    if (layer < model::kPrefillCutLayer) {
        in.row_count = c.early_row_count;
        in.query_spans = c.early_query_spans;
        in.row_requests = c.early_row_requests;
        in.query_tiles = c.early_query_tiles;
        in.query_tile_count = c.early_query_tile_count;
        in.swa_history = c.early_swa_in[layer];
        in.swa_current = c.early_swa_out[layer];
        sparse_mla_detail::bind_long(in, c, binding, c.early_topk_positions, c.early_topk_counts);
    } else {
        if constexpr (requires { c.late_row_count; }) {
            in.row_count = c.late_row_count;
            in.query_spans = c.late_query_spans;
            in.row_requests = c.late_row_requests;
            in.query_tiles = c.late_query_tiles;
            in.query_tile_count = c.late_query_tile_count;
            in.swa_history = c.late_swa_in[layer - model::kPrefillCutLayer];
            in.swa_current = c.late_swa_out[layer - model::kPrefillCutLayer];
            sparse_mla_detail::bind_long(in, c, binding, c.late_topk_positions, c.late_topk_counts);
        }
    }
    return in;
}

// ---------------------------------------------------------------------------
// Kernel selection. Every field is fixed per instance; the dispatch table maps
// (mode, TP, rows, layer type) to a plan.

enum class SparseMlaFamily : std::uint8_t {
    swap_rd,     // C1: keys as WGMMA M, K and V decoded from raw records straight into A fragments.
    swap_s16,    // C1: keys as WGMMA M, records decoded once into a 16-bit smem tile.
    warp_mma,    // C2: mma.sync m16n8k16, heads as M.
    rows_s16,    // C3 / prefill: rows x heads as M = 64, 16-bit smem tile, two consumer warpgroups.
    fmla,        // FlashMLA h64 persistent split-KV with native cache and ctx.
    fmla_rows,   // Prefill: FlashMLA phase1 main loop with rows x heads as M = 64, persistent.
    swap_mr,     // SWA Verify/MTP: one request per CTA, with rows x heads as N.
    prefill_bm64,  // Prefill BM=64 SM90a WGMMA with pre-pass ascending union & physical-slot resolution.
};

enum class SparseMlaDomain : std::uint8_t {
    bf16,       // A1
    fp16,       // A2
    fp8_qk,     // A3: QK^T in E4M3, PV in FP16.
};

// How the key splits of one row group are merged.
enum class SparseMlaReduce : std::uint8_t {
    none,       // One CTA owns all keys of its rows.
    cluster,    // E1: cluster DSM, fixed rank order.
    chain,      // E2: fixed-order serial pass through the workspace.
    last_cta,   // E3: the last CTA to arrive merges.
    deferred,   // E4: partials handed to the wo_a prologue.
    fan_in,     // E2 variant: the last split waits for the others' flags (one lane each) and merges.
    cluster_push,  // E1 variant: every CTA pushes its slices into the owners' shared memory (bulk DSM copies).
};

// How records are gathered into shared memory (F).
enum class SparseMlaGather : std::uint8_t {
    bulk,      // One 1D bulk copy per record plane (cp.async.bulk + transaction count).
    cp_async,  // 16-byte cp.async pieces from the whole producer warpgroup.
};

// Bit placement of the eight E2M1 codes in a long-range data word (B); the
// final physical packing of Nvfp4Row512 is one of these (nvfp4_kv.cuh).
enum class SparseMlaCodec : std::uint8_t {
    b1,  // E4M3-shaped codes for the hardware converter (FP16 domain).
    b2,  // FP16 bit patterns built directly (FP16 domain).
    b3,  // prmt lookup to BF16 (BF16 domain).
    b4,  // BF16 bit patterns built directly (BF16 domain).
};

enum class SparseMlaCtxForm : std::uint8_t { fp8, bf16, both, bf16_raw };
enum class SparseMlaPreWaitReads : std::uint8_t { weights_only, upstream_n2 };
enum class SparseMlaStream : std::uint8_t { main };

struct SparseMlaPlan {
    SparseMlaFamily family = SparseMlaFamily::swap_rd;
    SparseMlaDomain domain = SparseMlaDomain::fp16;
    SparseMlaReduce reduce = SparseMlaReduce::none;
    int tp = 4;
    int rows_per_cta = 1;     // Query rows packed into one CTA (D1).
    int splits = 1;           // Key splits per row group (E).
    int stages = 4;           // Raw record stages (F).
    int tile_groups = 1;      // Consumer warpgroup groups taking alternate key tiles (Wk).
    int dim_split = 1;        // Warpgroups splitting the 512 dims inside a group (Wd).
    SparseMlaCodec codec = SparseMlaCodec::b1;
    int decoders = 2;         // Decoder warpgroups (swap_s16).
    SparseMlaGather gather = SparseMlaGather::bulk;
    bool pdl = true;
    bool swa_last = false;    // SWA tiles on the last splits, long tiles evenly with the remainder on the first.
    int head_groups = 1;      // E0: heads divided over CTAs that each read every key (TP4: 2 x 8).
    bool fused_tail = false;  // Single-split rows take the all-thread epilogue as well.
    bool persistent = false;  // Resident grid with a row queue (sparse_mla_reduce.cuh).
    SparseMlaCtxForm ctx_form = SparseMlaCtxForm::fp8;
    SparseMlaPreWaitReads pre_wait_reads = SparseMlaPreWaitReads::weights_only;
    SparseMlaStream stream = SparseMlaStream::main;
    bool debug = false;

    bool operator==(const SparseMlaPlan&) const = default;
};

// Identity of compiled code only. Runtime splits and PDL launch attributes
// belong to the Plan, even when they reuse the same compiled kernel.
struct SparseMlaInstanceId {
    SparseMlaFamily family;
    SparseMlaDomain domain;
    SparseMlaCodec codec;
    SparseMlaGather gather;
    SparseMlaReduce reduce;
    int tp;
    int rows_per_cta;
    int tile_groups;
    int dim_split;
    int decoders;
    int head_groups;
    bool swa_last;
    bool fused_tail;
    bool persistent;
    SparseMlaCtxForm ctx_form;
    bool debug;
    int stages = 0;

    bool operator==(const SparseMlaInstanceId&) const = default;
};
SparseMlaInstanceId sparse_mla_instance_id(const SparseMlaPlan& plan);

class SparseMlaArgs {
public:
    SparseMlaArgs(const SparseMlaArgs&) = default;
    SparseMlaArgs& operator=(const SparseMlaArgs&) = default;

private:
    SparseMlaArgs() = default;

    SparseMlaPlan plan_;
    SparseMlaInputs inputs_;
    SparseMlaOutputs outputs_;
    std::uint8_t* workspace_ = nullptr;
    std::uint32_t cap_ = 0;
    float* debug_logits_ = nullptr;

    const void* kernel_ = nullptr;
    dim3 grid_;
    dim3 block_;
    std::size_t dynamic_smem_ = 0;
    std::uint32_t cluster_ = 0;

    friend std::optional<SparseMlaArgs> bind_sparse_mla(const SparseMlaPlan&, std::uint32_t,
        const SparseMlaInputs&, const SparseMlaOutputs&, void*, std::size_t, const SparseMlaDebug*);
    friend cudaError_t prepare_sparse_mla(SparseMlaArgs&, cudaStream_t);
    friend cudaError_t launch_sparse_mla(const SparseMlaArgs&, cudaStream_t, bool);
};

// The cap is the captured row capacity. Set the device scalar addresses
// before binding and keep them stable across replay. In device-count mode
// the live rows and requests must fit their respective bounds.
std::optional<SparseMlaArgs> bind_sparse_mla(const SparseMlaPlan& plan, std::uint32_t cap,
                                           const SparseMlaInputs& inputs, const SparseMlaOutputs& outputs,
                                           void* workspace, std::size_t workspace_bytes,
                                           const SparseMlaDebug* debug = nullptr);
cudaError_t prepare_sparse_mla(SparseMlaArgs& args, cudaStream_t stream);
cudaError_t launch_sparse_mla(const SparseMlaArgs& args, cudaStream_t stream, bool pdl);

// Fixed-count interface for standalone and experimental callers.

// Workspace for partial results (E2-E4); depends on the plan and the largest
// row count the call can carry, never on context length.
std::size_t sparse_mla_workspace_bytes(const SparseMlaPlan& plan, std::uint32_t max_rows);

// Leading arrival-flag bytes in workspace that must be zeroed before launch
// (non-zero for E3 last_cta / E2 split reductions).
std::size_t sparse_mla_flag_bytes(const SparseMlaPlan& plan, std::uint32_t max_rows);

// Cached prepared kernel launch configuration for CUDA Graph-safe replay.
struct SparseMlaTailClusterPlan {
    const void* kernel = nullptr;
    dim3 block{};
    std::size_t dynamic_smem = 0;
    std::uint32_t splits = 0;
    std::uint32_t head_groups = 1;
    std::uint32_t max_clusters = 0;
};

struct SparseMlaPreparedPlan {
    static constexpr int kMaxTailClusterPlans = 8;

    SparseMlaPlan plan;
    const void* kernel = nullptr;
    dim3 grid{};
    dim3 block{};
    std::size_t dynamic_smem = 0;
    std::uint32_t cluster = 0;
    std::size_t workspace_bytes = 0;
    std::size_t flag_bytes = 0;
    std::uint32_t tail_sms = 0;
    int num_tail_plans = 0;
    SparseMlaTailClusterPlan tail_plans[kMaxTailClusterPlans]{};
};

cudaError_t prepare_sparse_mla_template(const SparseMlaPlan& plan, std::uint32_t cap,
                                        std::uint32_t request_count, cudaStream_t stream,
                                        SparseMlaPreparedPlan& out);

cudaError_t launch_sparse_mla_prepared(const SparseMlaPreparedPlan& prepared, std::uint32_t cap,
                                       const SparseMlaInputs& inputs, const SparseMlaOutputs& outputs,
                                       void* workspace, cudaStream_t stream, bool pdl);

cudaError_t launch_sparse_mla(const SparseMlaPlan& plan, const SparseMlaInputs& inputs,
                              const SparseMlaOutputs& outputs, void* workspace, std::size_t workspace_bytes,
                              cudaStream_t stream, const SparseMlaDebug* debug = nullptr);

// True when the plan has a compiled instance.
bool sparse_mla_supported(const SparseMlaPlan& plan, SparseMlaMode mode, SparseMlaLongKv long_kv);

// Fixed-count callers can provide the observed number of half-full rows.
struct SparseMlaShape {
    SparseMlaMode mode = SparseMlaMode::decode;
    SparseMlaLongKv long_kv = SparseMlaLongKv::none;
    int tp = 4;
    std::uint32_t rows = 0;
    std::uint32_t long_rows = 0;  // Zero uses the conservative all-rows bound.
};
SparseMlaPlan select_sparse_mla_plan(const SparseMlaShape& shape);
using SparseMlaClusterCapacities = std::array<std::uint32_t, 11>;
SparseMlaPlan select_sparse_mla_plan(const SparseMlaShape& shape,
                                     const SparseMlaClusterCapacities& capacities);

// Dispatch key at the upper bounds of the row and visible-context buckets.
struct SparseMlaKey {
    SparseMlaMode mode = SparseMlaMode::decode;
    SparseMlaLongKv long_kv = SparseMlaLongKv::none;
    int tp = 4;
    std::uint32_t rows = 0;
    std::uint32_t max_visible = 1u << 20;  // Original tokens, including the current query.
    SparseMlaCtxForm ctx_form = SparseMlaCtxForm::fp8;
    std::uint32_t rows_per_req = 0;        // 0 = default (5 for Verify/MTP); 2..5 for DSpark-1..4.
};

// Set the device before selecting. Cluster capability is sampled once per
// device; failed cluster queries disable that size for subsequent selections.
bool sparse_mla_cluster_capacities_cached(int device);
std::optional<SparseMlaPlan> select_sparse_mla_cap_plan(const SparseMlaKey& shape);

// Sorted interval starts (including 1 for a valid key). Split count affects
// the launch geometry even when adjacent plans share a compiled kernel.
std::vector<std::uint32_t> sparse_mla_row_breakpoints(const SparseMlaKey& key_without_rows);
std::vector<std::uint32_t> sparse_mla_context_breakpoints(const SparseMlaKey& key_without_context);

}  // namespace deepseek_v41::kernels::sm90a
