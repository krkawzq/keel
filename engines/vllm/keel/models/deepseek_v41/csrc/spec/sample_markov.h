#pragma once

#include "sample.h"

namespace deepseek_v41::kernels::sm90a::sample {

inline constexpr std::uint32_t kMarkovMaxRequests = 512;
inline constexpr unsigned kMarkovExchangeEntries = 16;

// Field indices for each row of `constraint_requests` (int64_t[capacity, 12]).
// Matches the ABI of `keel_constraint_rollout` (`KeelConstraintRequestField`).
enum MarkovConstraintReqField : int {
    kMarkovConstraintReqMasksPtr = 0,          // const int32_t* [M, global_mask_words]; 0 => inactive/fallback
    kMarkovConstraintReqMaskIdsPtr = 1,        // const int32_t* [S]
    kMarkovConstraintReqOffsetsPtr = 2,        // const int32_t* [S + 1]
    kMarkovConstraintReqTokensPtr = 3,         // const int32_t* [E] sorted ascending per row
    kMarkovConstraintReqTargetsPtr = 4,        // const int32_t* [E] next base state (-1 = invalid)
    kMarkovConstraintReqDefaultsPtr = 5,       // const int32_t* [S] fallback base state (-1 = invalid)
    kMarkovConstraintReqEffectsPtr = 6,        // const int32_t* [E] nullable stack effect
    kMarkovConstraintReqContextsPtr = 7,       // const int32_t* [S] nullable context bitmask
    kMarkovConstraintReqInitialState = 8,      // int64 holding int32 current base state
    kMarkovConstraintReqInitialStack = 9,      // int64 holding low 64 bits of stack (2b/frame or 64-bit seen bitmap)
    kMarkovConstraintReqTotalStates = 10,      // int64 total states S
    kMarkovConstraintReqGlobalMaskWords = 11,  // int64: low 31b = ceil(V / 32), high 32b = optional bitmap ext int32 offset from masks_ptr
    kMarkovConstraintReqStride = 12,
};

constexpr std::uint32_t markov_exchange_rows(std::uint32_t capacity) {
    return capacity * kMarkovExchangeEntries;
}

struct MarkovGeometry {
    int tp = 0;
    unsigned cluster_ctas = 0;
    unsigned clusters = 0;
    bool temperature = false;

    bool operator==(const MarkovGeometry&) const = default;
};

struct MarkovPlan {
    MarkovGeometry geometry;
    int device = -1;
    int active_clusters = 0;
};

struct MarkovExchangeView {
    HeadExchangeView hx;
    MarkovGeometry geometry;
};

cudaError_t bind_markov_exchange(const MarkovPlan& plan, const HeadExchangeView& hx,
                                 const MarkovGeometry* rank_geometries, std::size_t rank_count,
                                 MarkovExchangeView* out);

struct MarkovParams {
    LogitsShard base;                              // [request_capacity * 5, W], row b * 5 + step.
    const std::uint16_t* w1 = nullptr;             // BF16 [kVocab, 256], full replica.
    const std::uint16_t* w2 = nullptr;             // BF16 [W, 256], contiguous shard.
    const std::uint32_t* request_count = nullptr;  // Device scalar in [0, request_capacity].
    std::uint32_t request_capacity = 0;
    const TokenId* anchors = nullptr;              // [request_capacity], global token ids.
    RowView<TokenId> draft_tokens;                 // [request_capacity, 5].
    MarkovExchangeView exchange;

    const float* temperatures = nullptr;
    const float* draft_temperatures = nullptr;
    const std::int32_t* top_k = nullptr;             // optional [request_capacity]; <=0 or >=kVocab -> disabled
    const float* top_p = nullptr;                    // optional [request_capacity]; <=0 or >=1 -> disabled
    const float* min_p = nullptr;                    // optional [request_capacity]; <=0 or >=1 -> disabled
    const SamplingRng* rng = nullptr;
    const std::uint64_t* rng_seeds = nullptr;
    const std::uint64_t* rng_counters = nullptr;
    const std::uint32_t* anchor_positions = nullptr;
    float* q_stats = nullptr;        // [request_capacity, 5, 3], random requests only.
    float* q_logits = nullptr;       // [request_capacity, 5, W] unscaled shard logits, random requests only.
    bool write_q_logits = false;
    std::size_t q_logits_stride = 0; // Floats between steps. Zero denotes W.
    std::uint32_t q_logits_slab_capacity = 0; // Number of request slots in q_logits (0 => request_capacity).
    void* q_workspace = nullptr;
    std::size_t q_workspace_bytes = 0;
    bool skip_last_proposal = false;
    int active_steps = 0;            // 0 => default (4 if !Temp && skip_last_proposal else 5); else [1, 5].
    int base_req_stride_rows = 0;    // Rows per request in `base` (0 => 5). Supports packed [B * active_steps, W].

    // Optional Draft-side dynamic 4-token control ban [request_capacity, 4] int32 (-1 padded).
    const std::int32_t* dynamic_banned_tokens = nullptr;
    // Optional Draft-side deterministic forced tokens [request_capacity, 5] int32 (-1 = sample normally, >=0 = force).
    const TokenId* forced_draft_tokens = nullptr;

    // Optional Step-0 (or multi-step) Grammar Bitmask projection (1=allow, 0=mask).
    // Layout: [step0_grammar_capacity * grammar_bitmask_steps, step0_bitmask_stride] uint32 words.
    // Row index for request `req` at draft step `step < grammar_bitmask_steps`:
    //   row = req * grammar_bitmask_steps + step  (default grammar_bitmask_steps = 1 => step 0 only, row = req).
    // Applies exact projected distribution q_G(v) = q(v) * 1_{v in G} / sum_{u in G} q(u) to
    // sampling, q_stats, and q_logits (-inf on masked tokens) across TP=1/2/4/8.
    const std::uint32_t* step0_grammar_bitmask = nullptr;
    std::uint32_t step0_bitmask_stride = 0;               // uint32 words per row.
    bool step0_bitmask_is_sharded = true;                 // true: bit col in [0, W); false: bit (vocab_begin + col).
    const std::uint8_t* step0_grammar_active = nullptr;   // optional [step0_grammar_capacity * grammar_bitmask_steps], 1=active, 0=inactive.
    std::uint32_t step0_grammar_capacity = 0;             // Request capacity of grammar arrays (0 => request_capacity).
    std::uint32_t grammar_bitmask_steps = 1;              // Leading draft steps covered (1..kDraftBlock, default 1).

    // Optional per-request GPU-native constraint Plan descriptors [request_capacity, 12] int64.
    // Row layout follows MarkovConstraintReqField (identical to keel_constraint_rollout):
    // masks_ptr == 0 leaves the request unconstrained (or falls back to step0_grammar_bitmask);
    // non-null masks_ptr activates multi-step Plan masking and CSR+stack advancement across all
    // draft steps, leaving later steps unmasked once a transition enters -1 (terminal/rejected).
    const std::int64_t* constraint_requests = nullptr;
    // Optional per-request device singleton hint table pointers [request_capacity] int64.
    // Each non-zero entry points to an immutable int32[M] array (indexed by Plan mask_id)
    // giving the unique forced global token or -1; 0 disables hints for that request.
    const std::int64_t* constraint_forced = nullptr;

    // Optional Zero-Bubble Pinned Draft Publish (inside Draft CUDA Graph):
    TokenId* pinned_draft_out = nullptr;               // [request_capacity, 5] or [ring_slots, ring_max_reqs, 5] UVA-mapped pinned host buffer.
    std::uint64_t* pinned_draft_ready_seq = nullptr;   // UVA-mapped pinned host u64 (or [ring_slots, stride]) signaled with st.release.sys.global.u64.
    const std::uint64_t* draft_step_seq_dev = nullptr; // Device/pinned scalar u64 holding step_seq to publish on completion.
    // Optional Ring-Indexed Publish fields (when pinned_draft_ring_slots > 1 and pinned_draft_ring_slot_idx_dev != nullptr):
    const std::uint32_t* pinned_draft_ring_slot_idx_dev = nullptr; // Device/pinned scalar u32; slot = (*ptr) % ring_slots.
    std::uint32_t pinned_draft_ring_slots = 1;                     // Number of ring slots (1 => direct non-ring mode).
    std::uint32_t pinned_draft_ring_max_reqs = 0;                  // Requests per ring slot in pinned_draft_out (0 => request_capacity).
    std::size_t pinned_draft_ready_seq_slot_stride = 1;            // u64 stride between ring slots in pinned_draft_ready_seq.
};

cudaError_t prepare_markov(int tp, MarkovPlan* plan);
cudaError_t prepare_markov(int tp, MarkovPlan* plan, bool temperature);

cudaError_t markov_greedy(const MarkovPlan& plan, const MarkovParams& p, bool pdl, cudaStream_t stream);

std::size_t markov_q_workspace_bytes(std::uint32_t capacity);
cudaError_t markov_sample(const MarkovPlan& plan, const MarkovParams& p, bool pdl, cudaStream_t stream);

std::size_t markov_local_workspace_bytes(std::uint32_t capacity);
MarkovExchangeView bind_markov_local_workspace(const MarkovPlan& plan, void* workspace, std::uint32_t capacity);

cudaError_t markov_greedy_local(const MarkovPlan& plan, const MarkovParams& p, bool pdl, cudaStream_t stream);
cudaError_t markov_sample_local(const MarkovPlan& plan, const MarkovParams& p, bool pdl, cudaStream_t stream);

// Standalone 1-block PDL-chained pinned draft publish kernel (< 2 us, CUDA-Graph capturable).
// Copies [request_count, width] from `draft_tokens` to `pinned_draft_out` (when non-null), issues
// a system-scope fence, and signals `*pinned_draft_ready_seq = *draft_step_seq_dev` via
// `st.release.sys.global.u64`. Chains PDL entry (`griddepcontrol.wait`) and exit
// (`griddepcontrol.launch_dependents`) for downstream kernels such as `scatter_mtp_workspace_state`.
cudaError_t publish_draft_ready(const TokenId* draft_tokens, const std::uint32_t* request_count,
                                std::uint32_t request_capacity, int width, TokenId* pinned_draft_out,
                                std::uint64_t* pinned_draft_ready_seq, const std::uint64_t* draft_step_seq_dev,
                                bool pdl, cudaStream_t stream);

// Standalone 1-block PDL-chained ring-indexed pinned draft publish kernel for static CUDA Graphs.
// Resolves `slot = (*ring_slot_idx_dev) % num_slots` on device (no re-capture or pointer updates across
// ping-pong ring slots), copies [request_count, width] from `draft_tokens` to
// `pinned_draft_ring[slot]` (`[num_slots, ring_max_reqs, width]`, 0 => request_capacity), issues
// `__threadfence_system()`, and signals `pinned_ready_seq_ring[slot * ready_seq_slot_stride] = *draft_step_seq_dev`
// via `st.release.sys.global.u64`. Chains PDL entry (`griddepcontrol.wait`) and exit
// (`griddepcontrol.launch_dependents`) for downstream kernels such as `scatter_mtp_workspace_state`.
cudaError_t publish_draft_ready_ring(const TokenId* draft_tokens, const std::uint32_t* request_count,
                                     std::uint32_t request_capacity, int width,
                                     TokenId* pinned_draft_ring, std::uint32_t ring_max_reqs,
                                     std::uint64_t* pinned_ready_seq_ring, std::size_t ready_seq_slot_stride,
                                     const std::uint32_t* ring_slot_idx_dev, std::uint32_t num_slots,
                                     const std::uint64_t* draft_step_seq_dev,
                                     bool pdl, cudaStream_t stream);

}  // namespace deepseek_v41::kernels::sm90a::sample
