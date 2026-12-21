#pragma once

// Data contract shared by every MoE kernel family (router, routed experts,
// shared expert, combine, MoE-side junction). Families own their packed
// weight layouts; the canonical forms below are what packers read and what
// the naive references consume.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace deepseek_v41::kernels::sm90a::moe {

inline constexpr int kHidden = 5120;
inline constexpr int kIntermediate = 2304;
inline constexpr int kGroup = 32;                         // FP8 activation and E8M0 weight group along K.
inline constexpr int kHiddenGroups = kHidden / kGroup;    // 160
inline constexpr int kInterGroups = kIntermediate / kGroup;  // 72
inline constexpr float kSwigluLimit = 10.0f;
inline constexpr float kRouteScale = 1.5f;
inline constexpr float kNormEps = 1e-20f;

// Main layers: 384 experts, top-6. Draft (mtp.*) layers: 128 experts, top-3.
enum class LayerKind : std::uint8_t { main, draft };

template <LayerKind Kind>
struct LayerShape;
template <>
struct LayerShape<LayerKind::main> {
    static constexpr int experts = 384;
    static constexpr int top_k = 6;
};
template <>
struct LayerShape<LayerKind::draft> {
    static constexpr int experts = 128;
    static constexpr int top_k = 3;
};

// Parallel modes. TP is 4 or 8 only.
// expert_tp: every rank holds every expert's intermediate slice [rank*I_r, (rank+1)*I_r), I_r = 2304/TP.
// expert_ep: every rank holds experts_per_rank whole experts (static placement, see ExpertPlacement).
// hybrid: EP groups of ep ranks, each expert split over tp_inner = TP/ep ranks.
enum class ParallelMode : std::uint8_t { expert_tp, expert_ep, hybrid };

// Static placement for EP / hybrid (no routing statistics, no EPLB: user decision).
enum class ExpertPlacement : std::uint8_t { contiguous, round_robin };

struct ParallelConfig {
    ParallelMode mode = ParallelMode::expert_tp;
    ExpertPlacement placement = ExpertPlacement::contiguous;
    int tp = 4;    // ranks in the MoE group (4 or 8)
    int rank = 0;  // 0..tp-1
    int ep = 1;    // expert-parallel groups: 1 for expert_tp, tp for expert_ep, 2 or 4 for hybrid
};

// Activations handed over by the A2F junction (MoE-side instance). Row-major, rows >= live rows undefined.
struct MoeInput {
    const std::uint8_t* x_fp8 = nullptr;    // E4M3 [capacity, 5120]
    const std::uint8_t* x_scale = nullptr;  // UE8M0 [capacity, 160], scale = 2^(v-127), group g covers [32g, 32g+32)
    const __nv_bfloat16* x_bf16 = nullptr;  // BF16 [capacity, 5120], normalized x (gate input)
    // Optional large-T form ("BF16 on the E4M3 grid"): BF16 [capacity, 5120] equal to the exact dequantization
    // of x_fp8 * 2^(x_scale-127), bitwise consistent with the FP8 form. Lets the exact BF16 (B3) path skip the
    // activation dequantization; the producer writes about 5 KiB/row more (accounted separately). nullptr = absent.
    const __nv_bfloat16* x_grid_bf16 = nullptr;
    const std::uint8_t* image_mask = nullptr;  // [capacity], nonzero selects bias_vl; nullptr = all text rows
    // Live rows T of this step: a device scalar, T <= capacity, written by the host before the graph is submitted
    // and by no kernel of the step, so kernels may read it before griddepcontrol.wait. Outputs are
    // defined for rows [0, T) only. Launch shapes depend on capacity and the selected instance only.
    const std::uint32_t* row_count = nullptr;
    // Host copy of T, read only by variants whose `device_rows` is false (they need T == capacity under a graph).
    int rows = 0;
    int capacity = 0;                       // graph row capacity (the bucket's upper bound)
};

// Canonical (checkpoint) forms. Packers read these; families store their own layouts.
// Routed expert e, matrix w1/w3: E2M1 [2304, 5120] as bytes [2304, 2560], low nibble = even k;
// E8M0 [2304, 160]. w2: bytes [5120, 1152], E8M0 [5120, 72].
// Shared expert: E4M3 w1/w3 [2304, 5120] with E8M0 [72, 160] (32x32 blocks); w2 [5120, 2304] with [160, 72].
// Gate: BF16 [E, 5120]; bias, bias_vl: FP32 [E].
struct GateWeights {
    const __nv_bfloat16* weight = nullptr;
    const float* bias = nullptr;
    const float* bias_vl = nullptr;
};

// Router output. Global expert ids; EP filtering is done by the expert kernels.
// topk_idx/topk_weight: k order is descending (score + bias); exact ties pick the lower expert id;
// a NaN score + bias ranks above every number (torch.topk order).
// weight = s[idx] / (sum_k s[idx_k] + 1e-20) * 1.5 in FP32 from the unbiased score s.
// expert_offset: exclusive prefix of expert_count, expert_offset[E] = rows * top_k.
// sorted_slot: slot = row * top_k + k, grouped by expert id ascending, row ascending inside an expert
// (deterministic counting sort, no atomics on the order).
// active_experts[0, *num_active): experts with count > 0, ascending.
// Families may append derived tables (tile lists, per-rank lists) in RoutingExtra; they must be
// produced deterministically by the router or by a prologue of the consumer.
struct MoeRouting {
    std::int32_t* topk_idx = nullptr;       // [capacity, top_k]
    float* topk_weight = nullptr;           // [capacity, top_k]
    std::int32_t* expert_count = nullptr;   // [E]
    std::int32_t* expert_offset = nullptr;  // [E + 1]
    std::int32_t* sorted_slot = nullptr;    // [capacity * top_k]
    std::int32_t* active_experts = nullptr; // [E]
    std::int32_t* num_active = nullptr;     // [1]
    float* scores = nullptr;                // optional FP32 [capacity, E] unbiased s, diagnostics only
};

// MoE output for one rank: FP32 [capacity, 5120] partial = routed contributions of this rank plus this
// rank's TP slice of the shared expert. Summation order per row is fixed and schedule independent
// (no float atomics). Canonical order: routed contributions in ascending expert id starting from 0.0f,
// then the shared slice. A family that uses another fixed order documents it; the junction sums the
// partials over ranks 0..TP-1 in rank order.
// Separate shared path: a Stage::shared variant writes this rank's shared slice into MoeOutput.partial;
// a combine variant tagged ".shared" then sums the routed contributions in canonical order and adds the
// slice already in partial as the last term, which is bitwise the canonical order.
struct MoeOutput {
    float* partial = nullptr;  // [capacity, 5120], row stride 5120
};

// Intermediate h for two-kernel w2 variants: FP8 E4M3 rows in sorted_slot order, [rows*top_k, I_r] with
// UE8M0 [rows*top_k, I_r/32]. h already carries the routing weight (model.py multiplies before w2).
struct ExpertIntermediate {
    std::uint8_t* h_fp8 = nullptr;
    std::uint8_t* h_scale = nullptr;
    int width = 0;  // I_r (576 for TP4, 288 for TP8, 2304 for whole-expert EP)
};


// Per-slot partials for the separate combine: FP32 [capacity * top_k, 5120] in slot order
// (slot = row * top_k + j). Slots whose expert is not owned by this rank (EP) are left untouched and
// are skipped by the combine through ParallelConfig.
struct SlotPartials {
    float* rows = nullptr;
};

// Canonical layer weights on the device (checkpoint forms, see above). Routed experts are indexed
// [expert]; a rank-local packer slices them by ParallelConfig.
struct CanonicalLayer {
    LayerKind kind = LayerKind::main;
    int experts = 384;
    const std::uint8_t* const* w1 = nullptr;  // [experts] -> bytes [2304, 2560]
    const std::uint8_t* const* w1_scale = nullptr;  // [experts] -> E8M0 [2304, 160]
    const std::uint8_t* const* w3 = nullptr;
    const std::uint8_t* const* w3_scale = nullptr;
    const std::uint8_t* const* w2 = nullptr;        // [experts] -> bytes [5120, 1152]
    const std::uint8_t* const* w2_scale = nullptr;  // [experts] -> E8M0 [5120, 72]
    const std::uint8_t* shared_w1 = nullptr;        // E4M3 [2304, 5120]
    const std::uint8_t* shared_w1_scale = nullptr;  // E8M0 [72, 160]
    const std::uint8_t* shared_w3 = nullptr;
    const std::uint8_t* shared_w3_scale = nullptr;
    const std::uint8_t* shared_w2 = nullptr;        // E4M3 [5120, 2304]
    const std::uint8_t* shared_w2_scale = nullptr;  // E8M0 [160, 72]
    GateWeights gate;
};

// Stage variants. Every kernel family registers its instances here (moe_variants keeps the list);
// the bench bridge composes a pipeline router -> [shared] -> experts -> combine from stage names,
// chaining launches with PDL. A variant that covers several stages ("experts+combine", "moe") says so in
// `stage`; the composer skips the stages it covers.
enum class Stage : std::uint8_t { router, shared, experts, combine, experts_combine, moe, moe_junction };

struct MoeLaunch {
    MoeInput in;
    MoeRouting routing;
    MoeOutput out;
    SlotPartials slots;
    ExpertIntermediate h;
    ParallelConfig parallel;
    LayerKind kind = LayerKind::main;
    const void* packed = nullptr;  // the variant's own packed weights (from pack)
    void* workspace = nullptr;     // the variant's own workspace (workspace_bytes), zeroed once after
                                   // allocation; variants that keep counters there restore them to zero
    bool pdl = true;               // launched as a programmatic dependent of the previous kernel
    // Device-side parity for out.partial (same contract as the output projection's y_epoch).
    // When partial_epoch is set, out.partial is half 0 of a two-half exchange buffer and every
    // producer that writes it reads `parity = (*partial_epoch + 1) & 1` after its own
    // griddepcontrol.wait and writes out.partial + parity * partial_parity_elems. Only the
    // consuming junction advances the epoch; producers never write it. Producers writing the
    // same partial (shared expert and a `.shared` combine) must see the same epoch value, which
    // holds as long as no other junction launch on that exchange context sits between them.
    // A null partial_epoch means out.partial is used as given.
    const std::uint32_t* partial_epoch = nullptr;
    std::size_t partial_parity_elems = 0;
    // Variant-internal instance chosen at select time from the capacity (MoeVariant::select_sub); launch picks its
    // kernels from it and never from the row count.
    std::uint16_t sub = 0;
    // Optional fused combine (+ shared_out) directly inside fp4_moe / fp4_low_lat Phase 2 tail.
    const void* shared_out = nullptr;
    void* combined_out = nullptr;
    int combine_flags = 0;  // bit 0: has_shared, bit 1: shared_is_fp32, bit 2: out_is_fp32
    // Optional SM reservation for co-scheduled side-stream kernels (e.g., SharedMLP after Router).
    // When > 0 and sms - reserve_sms >= 16, fp4_moe / fp4_low_lat launches with (sms - reserve_sms) CTAs.
    int reserve_sms = 0;
};

// Workspace declaration of one selected instance.
struct WorkspaceRequest {
    const char* name = nullptr;
    std::size_t bytes = 0;        // at the bucket's capacity
    std::size_t alignment = 256;
    enum class Init : std::uint8_t { none, zero_once, zero_each_launch } init = Init::zero_once;
    enum class Sharing : std::uint8_t { exclusive, serial, scratch } sharing = Sharing::exclusive;
    // serial blocks are shared only between requests with the same key (the instance identity): the counter and
    // data regions of different instances overlap, so a block keeps its counters zero only for one instance.
    std::uint64_t share_key = 0;
    // Minimum prefix to clear before first use or reuse after incompatible writes. Zero keeps the
    // whole-block requirement for a request whose initialization is not Init::none.
    std::size_t zero_prefix_bytes = 0;
};

// PDL declaration of an instance.
enum class PreWaitReads : std::uint8_t {
    weights_only,  // weights, constants and C8 descriptors (row_count included)
    upstream_n2,   // also products of the producer two or more launches back
};
struct PdlDecl {
    bool pdl = true;  // the first kernel may be launched as a programmatic dependent
    PreWaitReads pre_wait_reads = PreWaitReads::weights_only;
};

#ifdef __CUDACC__
// Resolves the half of out.partial a producer writes; call after griddepcontrol.wait.
__device__ __forceinline__ float* moe_partial_for_write(float* partial, const std::uint32_t* epoch,
                                                        std::size_t parity_elems) {
    if (epoch == nullptr) {
        return partial;
    }
    const std::uint32_t parity = (*epoch + 1u) & 1u;
    return partial + parity * parity_elems;
}
#endif

// Routed-expert weight version: one inference instance
// holds one version, and every routed-experts dispatch must pick a kernel that reads it. b1 is the W4A8 word
// layout of pack_routed_v2 (major version: covers Prefill and Decode); dqb is the dq-B (Humming W4A16) layout of
// the Prefill family.
enum class RoutedWeights : std::uint8_t { b1, dqb };

// Registration value for a variant that does not read routed-expert weights (router, shared, combine) and the
// default of an unlabelled routed-experts variant, which validation rejects.
inline constexpr RoutedWeights kRoutedWeightsNone = static_cast<RoutedWeights>(0xff);

// Byte layout of the routed-expert weights a variant's pack writes for a ParallelConfig. Two variants with the same
// id read the same packed bytes, so one loaded weight object serves both; every routed-experts variant a version's
// dispatch selects must carry that version's id (pack_layout_of), which is what lets one instance hold one copy.
// Ids of layouts that belong to no version only keep the variant out of every dispatch.
using PackLayout = std::uint32_t;
inline constexpr PackLayout kPackLayoutNone = 0;  // variants that read no routed-expert weights
// B1: the product of pack_routed_v2(b1, W1 = 16, W2 = hb) -- gate/up rows interleaved by
// 8, w13 cut into blocks of W1 = 16 k32 groups, w2 one block over the rank's hb groups. Written by fp4::pack
// (fp4_moe, fp4_low_lat, fp4_moedyn) and the prefill b1 pack instances with the same windows (W1 = 16, W2 = HB).
inline constexpr PackLayout kPackLayoutB1 = 0x42310001u;
// dq-B: Humming W4A16 layout of the Prefill family: N64 permutation, in-word nibble reorder,
// separate scale plane.
inline constexpr PackLayout kPackLayoutDqB = 0x484d4231u;

constexpr PackLayout pack_layout_of(RoutedWeights weights) {
    return weights == RoutedWeights::b1 ? kPackLayoutB1 : weights == RoutedWeights::dqb ? kPackLayoutDqB : kPackLayoutNone;
}

struct MoeVariant {
    const char* name;  // "<family>.<detail>", e.g. "decode.b1.chain.n8"
    Stage stage;
    LayerKind kind;
    ParallelMode mode;
    int tp;  // 4 or 8; 0 = any
    // Packs the rank-local weights this variant reads from the canonical layer; returns cudaError_t.
    int (*pack)(const CanonicalLayer& layer, const ParallelConfig& parallel, void** packed, std::size_t* bytes,
                cudaStream_t stream);
    void (*release)(void* packed);
    std::size_t (*workspace_bytes)(int capacity, const ParallelConfig& parallel);
    int (*launch)(const MoeLaunch& launch, cudaStream_t stream);
    // Weight version the variant reads; every variant whose stage reads routed experts (experts,
    // experts_combine, moe) must set b1 or dqb.
    RoutedWeights routed_weights = kRoutedWeightsNone;
    // Layout id of the bytes the variant's pack writes (see PackLayout); routed-experts variants must set it.
    PackLayout pack_layout = kPackLayoutNone;
    // A variant with internal intervals (router table, prefill images, shared.dg auto)
    // maps the capacity to a sub instance; equal sub values run the same kernels. nullptr: one instance, sub 0.
    std::uint16_t (*select_sub)(std::uint32_t capacity, const ParallelConfig& parallel) = nullptr;
    // One-time per (device, instance) work outside capture on the rank's own device: function attributes, library
    // plans, driver entry points. nullptr: nothing to prepare. Returns cudaError_t.
    int (*prepare)(const MoeLaunch& launch, cudaStream_t stream) = nullptr;
    // Workspace declaration at a capacity for a sub instance; nullptr: derived from workspace_bytes as exclusive.
    WorkspaceRequest (*workspace_request)(std::uint32_t capacity, const ParallelConfig& parallel,
                                          std::uint16_t sub) = nullptr;
    PdlDecl (*pdl_decl)(std::uint16_t sub) = nullptr;  // nullptr: {pdl, weights_only}
    // True when launch reads T from MoeInput::row_count and is correct for every T in [0, capacity].
    bool device_rows = false;
    // Pure host capacity constraint for entry's selected variant. nullptr leaves capacity to the dispatch table.
    bool (*supports_capacity)(std::uint32_t capacity, const ParallelConfig& parallel) = nullptr;
};

// All registered variants.
const MoeVariant* moe_variants(int* count);

}  // namespace deepseek_v41::kernels::sm90a::moe
