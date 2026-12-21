# Request-Level Hybrid Speculative Decoding & Depth-2 Pipelining

Most serving frameworks treat speculative decoding as a uniform batch-level
knob: every request in a wave uses the same static draft width $K$, runs a
GPU draft step serially before verification, and drops back to $K = 0$ whenever
batches mix constrained, short-tail, or high-repetition requests.

Keel implements speculative decoding across four coordinated layers—per-request
CPU suffix proposals, GPU neural MTP/Markov drafting, systematic Depth-2
pipelining with a fused fast tier, and closed-loop width/confidence
control—keeping pipeline bubbles under **5%** and approaching the Hopper
memory-bandwidth roofline on coding and agentic workloads.

## 1. Request-level CPU suffix + neural hybrid drafting

Code editing, tool outputs, and multi-turn agent trajectories contain long
verbatim repetitions from the prompt and recent output. Running GPU neural
drafting on those spans wastes compute and caps acceptance at the draft head's
accuracy, while naive host string matching stalls the scheduler reactor on
long prompts.

Keel's [`SuffixDrafter`](../../crates/keel-engine/src/sched.rs) solves this
per request inside the step replica (see
[Speculative decoding: CPU suffix proposals](../concepts/speculative-decoding.md#cpu-suffix-proposals)):

- **Constant-time bounded indexing**: Indexes the last 65,536 tokens
  (`WINDOW = 65536`; `16K` head + `48K` tail for prompts exceeding `64K`) in a
  direct-mapped power-of-two hash table with bounded backward chain walks.
  Tries exact suffixes from length 8 down to the active threshold, verifies
  token IDs, and selects the most recent match with $K$ known successors.
- **Off-reactor async build + tenant-isolated shared ring**: Prompts with
  `>= 2,048` tokens build their suffix tables asynchronously off the reactor
  thread with cooperative cancellation (capped at 32 queued builds and 8
  completed indices per replica). Each replica also maintains a `cache_scope`-
  isolated 128K shared suffix ring across requests of the same physical tenant
  (disabled automatically when no tenant is set).
- **Batch-aware hybrid dispatch**:
  - **All-hit fast path (`min_match >= 5`)**: When every active member matches
    a suffix of length `>= 5`, the replica skips GPU `SpecDraft` completely and
    submits `SpecVerify` directly with host tokens (`vendor.keel.host_verify`).
  - **Mixed-batch & Depth-2 upgrade (`min_match >= 6`)**: In mixed batches—or
    when upgrading an eligible member on a Depth-2 `SpecVerify` right after the
    prior Verify commits—host proposals require `min_match >= 6` so suffix
    precision strictly beats neural Draft, while missing members run neural
    Draft and rejoin in one `SpecVerify` wave.
  - **Independent `max_host_verify_width` negotiation & contiguous full-acceptance gating**:
    Engines can negotiate `max_host_verify_width` independently of the neural
    draft block size ([`crates/keel-engine/src/session.rs`](../../crates/keel-engine/src/session.rs),
    [`engines/vllm/keel/models/deepseek_v41/contract.py`](../../engines/vllm/keel/models/deepseek_v41/contract.py))—for
    DeepSeek-V4.1, widening suffix verification past neural
    `DRAFT_BLOCK_SIZE = 5` up to `MAX_VERIFY_SPEC_TOKENS = 7` proposals
    (`MAX_VERIFY_WIDTH = 8`). On fully staged host-only batches,
    [`widen_suffix_verify`](../../crates/keel-engine/src/replica/suffix.rs)
    expands `spec_width` only when every member already has mapped page-table
    capacity, non-strict graph capture allows it, and
    [`SuffixGate::can_widen`](../../crates/keel-engine/src/replica/suffix_gate.rs)
    confirms a contiguous run of full-block suffix acceptances (`record_copy`
    with zero intervening partial acceptance or non-copy output until
    `copied >= width`), paired with Beta-posterior suffix-vs-neural gating so
    widening fires only on genuine verbatim copy spans.
  - **Strict compatibility**: Host grammar cursors outside self-loops keep
    their device draft and prepared masks; strict CUDA Graph capture keeps
    mixed Draft batches intact.

## 2. Systematic Depth-2 pipelining & single-graph `FusedSpec` (`<5%` bubble)

In a naive split loop (`Draft(t) → D2H → Host sched → Verify(t) → D2H → Host sched → Draft(t+1)`),
Python dispatch, IPC round-trips, and inter-graph launch gaps easily burn
15–30% of step time at low latency.

Keel eliminates host-wait bubbles systematically across both batch regimes:

```text
Small batch (B = 1..8, vendor.keel.fused_spec_fast):
  GPU: [ FusedSpec(t): Draft + Verify (1 CUDA Graph) ] [ FusedSpec(t+1) (DEPENDENT_POS) ]
  CPU:   └── prepare & enqueue FusedSpec(t+1) ───────┘   └── process Verify(t) results ─┘

General batch (B > 8, vendor.keel.spec_depth2_draft):
  GPU: [ Verify(t) ] [ Draft(t+1) (on-device cursor) ] [ Verify(t+1) ] [ Draft(t+2) ]
  CPU:   └─ enqueue Draft(t+1) ─┘ └─ suffix upgrade + enqueue Verify(t+1) ─┘
```

- **Zero-sync `Verify(t) → Draft(t+1)` overlap (`vendor.keel.spec_depth2_draft`)**:
  While `Verify(t)` executes, the replica chains `Draft(t+1)` with
  `DEPENDENT_POS` (`ChainResultKind::LastSampled`). The engine resolves the
  post-Verify cursor directly on device from `workspace.swa_draft_valid_end`
  without waiting for a host readback; terminal or faulted Verify members
  cleanly turn their overlapped Draft into `SKIPPED`.
- **Fast-tier single-step `FusedSpec` (`vendor.keel.fused_spec_fast`)**: For
  `B ∈ {1, 2, 4, 8}`, Draft and Verify are precaptured into a **single CUDA
  Graph** (`ExecMode::Decode` with `spec_width > 0`). Draft outputs
  (`draft_tokens`, `draft_q_stats`, `_draft_q_logits_slab`) stay on device and
  feed Verify directly—halving IPC round-trips and TP SWMR broadcasts,
  removing the separate Draft D2H readback, and extending the Depth-2 overlap
  window (`FusedSpec(t) → FusedSpec(t+1)`) across the full Draft + Verify cycle.
- **Zero phantom KV reservation**: As soon as step `t` commits while step
  `t+1` is still in flight, `seq.upper` tightens immediately to
  `seq.committed + remaining_in_flight_rows`, so long Depth-2 chains never
  leak reserved KV pages.
- **Per-member budget truncation (`vendor.keel.spec_budget_truncation`)**:
  Members near `max_new_tokens` stay inside mixed speculative waves instead of
  forcing batch splits; Verify stops at the first terminal condition and the
  host clamps published tokens and pages cleanly.

## 3. Heuristic width control & GPU confidence-driven ragged Verify

Even within one workload, optimal draft width depends on batch size, context
length, and per-token predictability. Keel combines host-side heuristic
adaptation with device-side ragged compaction:

- **Host-side survival-EMA controller (`DefaultPolicy::dynamic_spec_width`)**:
  - Tracks per-position acceptance survival EMAs (`pos_survival_ema: [f32; 5]`,
    $\alpha = 0.125$) over unconstrained Verify members, together with Verify
    cycle-time EMA and batch context length (scaled up to 1M tokens).
  - Adding position $k$ must satisfy a marginal-gain criterion
    $S_{k-1} / (1 + \sum_{j < k-1} S_j) \ge \text{marginal cycle cost ratio}$;
    otherwise the controller downshifts (`4 → 3 → 2`) with **3-step
    hysteresis** to prevent oscillation.
  - **Small-batch `K = 5` promotion**: Automatically expands from 4 to 5
    proposals for buckets up to `promotion_max_members` (12 by default for
    DeepSeek-V4.1, intersected with the longest contiguous captured Draft and
    Verify bucket prefix) once fifth-position survival clears the calibrated
    cost threshold for 3 consecutive observations.
- **GPU confidence-driven ragged Verify (`vendor.keel.adaptive_verify_vw`)**:
  - During `SpecDraft`, the engine evaluates per-request, per-position
    acceptance probabilities
    $p_{b,j} = \sigma(\text{confidence\_head}([h_{b,j}, \text{markov\_w1}[\text{prev\_tok}]]))$.
  - Before `SpecVerify`, a single-CTA prefix-closed survival-mass allocator
    (`compute_adaptive_verify_plan`) with deterministic `(S_{b,j}, -b, -j)`
    tie-breaking across all TP ranks selects ragged per-request draft lengths
    $k_b \in [0, K]$ and compacts the wave into an **already-precaptured
    narrower Verify CUDA Graph**—with zero extra graphs and zero host
    synchronization.
  - The host scheduler receives counterfactual survival masses
    (`vendor.deepseek_v41.confidence_mass`) on `StepDone.ext` and selects
    `target_vw ∈ {3, 4, K_draft + 1}` maximizing $(1 + M(\text{vw})/B) / T_{\text{model}}(B, \text{vw}, L)$
    without charging truncated positions as rejections.
- **Router-level speculative cliff awareness**:
  In [`keel-qos`](../components/qos.md#decode-placement-costs), Decode
  placement explicitly models the throughput loss of crossing an adaptive
  width boundary plus physical bucket padding:
  $$\text{loss\_us} = \left\lceil \text{decode\_step\_us} \cdot \frac{\max(K(1) - K(B), 0)}{K(B) + 1} \right\rceil + (\text{physical\_members} - B) \cdot \text{decode\_member\_us}$$
  paired with bidirectional 32K context-regime isolation (`regime_mismatch`) so
  one long or extra request does not drag a high-$K$ fast batch down a tier.

## Related code & documentation

- [Speculative decoding](../concepts/speculative-decoding.md)
- [DeepSeek-V4.1 Hopper Engine](../engines/deepseek-v41-engine.md)
- [QoS decode placement costs](../components/qos.md#decode-placement-costs)
- [`crates/keel-engine/src/sched.rs`](../../crates/keel-engine/src/sched.rs) · [`crates/keel-engine/src/replica/suffix.rs`](../../crates/keel-engine/src/replica/suffix.rs) · [`crates/keel-engine/src/replica/suffix_gate.rs`](../../crates/keel-engine/src/replica/suffix_gate.rs) · [`engines/vllm/keel/models/deepseek_v41/adaptive_verify.py`](../../engines/vllm/keel/models/deepseek_v41/adaptive_verify.py) · [`engines/vllm/keel/models/deepseek_v41/spec_verify.py`](../../engines/vllm/keel/models/deepseek_v41/spec_verify.py)
