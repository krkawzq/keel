# DeepSeek-V4.1 Hopper Engine

The DeepSeek-V4.1 engine (`engines/vllm/keel/models/deepseek_v41/`, installed
into vLLM as `vllm/keel/models/deepseek_v41/` via `engines/vllm/apply.sh`)
implements Keel's step-level execution contract for Hopper (`sm_90a`) GPUs. Its
native C++20/CUDA operator library (`_C.so`) registers custom ops under
`torch.ops.keel_deepseek_v41.*`.

See the [vLLM engine integration guide](../../engines/vllm/README.md) for build
commands and the
[SM90a native extension README](../../engines/vllm/keel/models/deepseek_v41/csrc/README.md)
for module layout, CMake flags, and Programmatic Dependent Launch (PDL)
guidelines.

## Advertised capabilities and extensions

During capability negotiation (`engines/vllm/keel/models/deepseek_v41/contract.py`),
the engine advertises zero-payload Step capability markers alongside model
extensions. Boolean environment toggles accept `0`/`false`/`no`/`off` to disable.

### Step capability markers

| Marker | Env toggle & default | Conditions & behavior |
| --- | --- | --- |
| `vendor.keel.spec_budget_truncation` | Always advertised | Split Draft and Verify accept provisional rows past a member's output budget while enforcing context, protected prefix, and writable page limits for all `K + 1` rows; Verify stops at the first terminal condition. |
| `vendor.keel.prefill_depth2` | `KEEL_DEEPSEEK_V41_PREFILL_DEPTH2` (default `0`) | Enables asynchronous depth-2 Prefill across disjoint slots and consecutive chunks of the same slot after a non-sampling chunk. Slot lifecycle ops touching a pending member force retirement; rejected successors return receipts in ticket order without borrowing the predecessor's DMA event. |
| `vendor.keel.spec_depth2_draft` | `KEEL_DEEPSEEK_V41_SPEC_DEPTH2_DRAFT` (default `1`) | Advertised when draft layers are enabled. Enables zero-sync `Verify(t) -> Draft(t+1)` CUDA Graph overlap with on-device cursor resolution from `workspace.swa_draft_valid_end` and clean discard (`SKIPPED`) on terminal or faulted Verify. |
| `vendor.keel.fused_spec_fast` | `KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST` (default `1`) | Advertised when draft layers and CUDA Graphs (or `--dry-run`) are enabled, and either Engram is inactive or `KEEL_DEEPSEEK_V41_FUSED_SPEC_ENGRAM=1` (opt-in, default `0`) is ready. Precaptures single-graph `FusedSpec` (`Draft + Verify` in one CUDA Graph) for fast-tier buckets `B in {1, 2, 4, 8}` across reachable speculative widths (`K in {4, 5}`) and context regimes. Accepts `ExecMode::DECODE` steps with `spec_width > 0`, passes Draft outputs to Verify on device (`workspace.draft_tokens`, `draft_q_stats`, `_draft_q_logits_slab`), and supports depth-2 `FusedSpec(t) -> FusedSpec(t+1)` overlap via `GATHER_FLAG_DEPENDENT_POS`. Falls back to sequential Draft + Verify for logprobs, active constraints, or custom penalties. |
| `vendor.keel.host_verify` | `KEEL_DEEPSEEK_V41_HOST_VERIFY` (default `1`) | Advertised when draft layers are enabled. Accepts host-supplied `InputSource::Tokens` (`anchor + K` proposals) in `SPEC_VERIFY`, including mixed batches with GPU-drafted members and deterministic `draft_temperature = 0` verification for suffix drafting. Host-supplied Verify spans support up to `KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS` proposals (default `5`, opt-in up to `7` / `verify_width <= 8`), while neural DSpark drafts remain at `DRAFT_BLOCK_SIZE = 5`. The Step execution offer negotiates `max_host_verify_width` independently of `speculation.split_draft_verify.max_width` when wider (omitted when equal); TP ranks default locally to their split width, intersect each limit independently by minimum, and omit `max_host_verify_width` when the minima coincide. Only unchained Verify steps with explicit anchor and proposals use the host limit, and mixed batches require an explicit `verify_width` matching at least one host member and covering every member including the anchor. Widening past `5` scales `private_reserve()`, the C2 compressor ring, shared grammar mask ring, filtered Verify preprocessing/sampling (`sample_filtered.cu` up to `kMaxVerifyWidth = 8`), mixed Record272 gather bounds (`max_qlen` separated from `max_draft_cols`), and low-batch (`B <= 8`) Verify CUDA Graphs while skipping shadow MLA above 6 rows per request. |
| `vendor.keel.adaptive_verify_vw` | `KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY` (default `auto`) | Advertised together with optional result record `vendor.deepseek_v41.confidence_mass` when `cfg.enable_confidence_head` is true and `draft.confidence_head` is ready (loaded weights in `auto` mode, or forced with `1`). Enables GPU-side confidence-driven ragged Verify width selection. |
| `vendor.keel.prefill_late_tail_128` | `prefill_late_prune_tail=128` (default `140`) | Advertises 128-row Late pruning tail instead of the default 140 rows and switches prefix/handoff compatibility fingerprints. |

In addition, **filtered-support draft sampling** (`KEEL_DEEPSEEK_V41_DRAFT_FILTERED_SUPPORT`, default `1`) passes per-request `top_k`, `top_p`, and `min_p` filters into `markov_draft_step` for stochastic requests (both standalone `SpecDraft` and `FusedSpec`). Active filtered requests align draft support via exact `min_p` cutoffs (retaining the true maximum logit token) and a TP-reduced 64-bin log-delta histogram, masking pruned logits to `-inf` in `q_logits` and recomputing matching `q_stats` so downstream `verify_accept_filtered_step` stays aligned with the filtered target distribution within the float32/SFU discretization precision of the shared Gumbel sampler; unfiltered batches bypass the filter pass with zero extra kernels or TP exchanges.

### Model-specific extensions

The engine also registers:

* **Generation**: `vendor.deepseek_v41.reasoning` (thinking start/end tokens and
  budget), plus `std.constraint`, `std.constraint_compile`, and
  `std.constraint_prepare` when the grammar manager is active (advertising
  `json_object`, `json_schema`, `vendor.deepseek_v41.tools.v1`, and optionally
  `compiled_v1`, `regex`, `grammar`, `structural_tag`).
* **Member & Restore**: `vendor.deepseek_v41.prefill` (`late_from` / `seed_from`
  boundaries), `vendor.deepseek_v41.engram_lookback`, and
  `vendor.deepseek_v41.frontier_restore` (96-byte frontier contract).
* **Step & Aux**: `vendor.deepseek_v41.engram` (pipelined-safe staged Engram
  payload), `vendor.deepseek_v41.engram_async_worker` /
  `vendor.deepseek_v41.engram_async_decode` (async Record272 lookup),
  `vendor.deepseek_v41.media` + `std.artifact_span` (vision encode/evict when
  `--enable-vision` is active), `vendor.deepseek_v41.workspace_stats` (control),
  and elastic controls when `KEEL_DEEPSEEK_V41_ELASTIC_PD=1`.

## Native SM90a subsystems

The native extension (`engines/vllm/keel/models/deepseek_v41/csrc/`) provides
custom Hopper kernels across eight subsystems:

| Subsystem | Directory | Scope |
| --- | --- | --- |
| Attention projections | `csrc/attn_proj/` | Fused FP8/MXFP8 dense projections (`K5`/DualNorm, `WQB` + RoPE, `WO`). |
| Sparse MLA | `csrc/mla/` | Native SM90a Sparse MLA (`RowsS16`, `SwapS16`, `SwapMR`, `SwapRD`, `PrefillWgmmaBm64` with register-resident rescaling, non-blocking WG1 barrier handoff, and `prefill_ctas * 2 >= eff_sms` auto-dispatch), TP8 4-way SWA splits (`kSwaTp8`), batched views, FP8 shadow KV, and top-k packing. |
| Lightning Indexer | `csrc/indexer/` | MXFP4 quantization, Full-Scan MR5 / Prefill G32 (overlapping full-scan Q projection on the main stream with KV compression and MXFP4 K cache writes on the auxiliary stream), C1 rescore, TP channels, and optional page-envelope acceleration (`KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE`). |
| Native FP4 MoE | `csrc/moe/` | Router, combine, SharedMLP, and native NVFP4 B1 routed experts across low-latency (`T <= 8`), MXFP8 block (`G8`), and high-T (`B1->FP8` / `BF16` WGMMA) paths, including TP4 dual half-tile `W13Dyn256` (dynamic ladder `{32, 64, 96, 128, 192, 256}`) / `W2Dyn192` (`T >= 6144`, dual `BM=96` half-tiles) and overflow-/non-finite-safe `W2Dyn128`. |
| mHC NVLink exchange | `csrc/mhc/` | Multi-head hyper-connection local mixes (with `tk64_s3` split-K dispatch covering `(4096, 6144]` and `(8192, 13312]` rows), NVLink TP reductions (Oneshot Lamport, Two-Step Exchange, and NVLS multicast) with bounded spin-wait fault pages, and zero-SM Copy Engine P2P DMA `all_gather` (`p2p_dma_allgather.cu`) for async Vision and Engram side-stream collectives. |
| KV cache ops | `csrc/kv_ops/` | Planar NVFP4 B1 and MXFP8 SWA insert, commit, step-state gather, fused B=1 Verify staging (`pack_verify_b1_and_copy`), and frontier/host-pack kernels. |
| Engram | `csrc/engram/` | Pinned host/device Record272 lookup (including fused single-request `engram_record272_submit_b1_async`), dequantization, and WKV kernels. |
| LM head & Speculation | `csrc/lm_head/`, `csrc/spec/` | Streaming FP32 LM head, DSpark edge fusion, Markov draft step, GPU constraint rollout, confidence-driven adaptive Verify planning, and single-RTT sharded sampling/top-k logprobs. |

### SM90a execution tuning settings

Apply identical settings on every TP rank before warmup and CUDA Graph capture.
Modifying environment variables after startup does not alter already captured
graphs.

| Variable | Default | Effect |
| --- | --- | --- |
| `KEEL_DEEPSEEK_V41_MOE_BF16_SLOTS` | `1` | Uses BF16 routed expert slots for uncombined FP4 batches of at least 160 rows; both mHC junction and final collapse accumulate valid slots in FP32. Set `0` for FP32 slots. |
| `KEEL_DEEPSEEK_V41_ROUTER_FP8` | `0` | Allows mHC to omit the BF16 input when both the uncombined router and routed experts consume prequantized data. Combined and direct-reduce paths retain the BF16 input; G8 experts still require BF16 input for block quantization. |
| `KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE` | `0` | Opts into BF16 atomic accumulation for TP4 fused BF16 output (seeded with shared expert output or zero). Accumulation order may vary across runs. |
| `KEEL_DEEPSEEK_V41_MOE_G8_MAX_T` | `191` (TP4) / `256` (TP8) | Row cutoff between MXFP8 block (`G8`) experts and high-T FP8 experts (valid range `15..320`; TP8 keeps the low-latency path through at least 191 rows). Set before process startup. |
| `KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM` | Auto | Exact canonical string whitelist (`0`, `16`, `24`, `32`, `40`, `48`, `64`, `80`, `82`, `84`, `128`, `160`, `164`, `824`, `864`) overriding high-T FP4 MoE tile selection (`0` forces Mid-T; non-canonical values fall back to auto). On TP4 main layers at `T >= 6144` without explicit `128` override or 3-segment `h_fp8`, auto dispatch selects dual-half `W13Dyn256` + `W2Dyn192`. |
| `KEEL_DEEPSEEK_V41_TP4_PREFER_NVLS` | `0` | TP4 automatic mHC exchange prefers P2P by default; set `1` to allow automatic NVLS multicast selection on eligible shapes. Slot combine supports Auto (`0`), Oneshot (`1`), TwoStep (`2`), and NVLS (`5`). |
| `KEEL_DEEPSEEK_V41_NVLS_ALLOW_UNORDERED` | `1` | Set `0` to require a rank-ordered probe for NVLS; automatic mode falls back to P2P and explicit NVLS fails if ordering is not established. |
| `KEEL_DEEPSEEK_V41_P2P_DMA` | `1` | Enables zero-SM Copy Engine P2P DMA `all_gather` channels for async Vision DDP (`KEEL_DEEPSEEK_V41_VISION_P2P_DMA_CHUNK_MB`, default `4` MiB) and Engram TP-sharded KV (`KEEL_DEEPSEEK_V41_ENGRAM_P2P_DMA`, default `1`; `KEEL_DEEPSEEK_V41_ENGRAM_P2P_DMA_CHUNK_MB`, default `8` MiB) so side-stream collectives overlap freely without contending with main-stream mHC P2P. Falls back to ordered NCCL when unavailable or during graph capture. |

In Stage-1 two-batch overlap (`KEEL_DEEPSEEK_V41_PREFILL_TBO`), the
communication stream consumes expert slots directly from shared scratch. The
compute stream waits on each half's combine event before any subsequent FFN,
attention, or cut-layer KV write reuses those bytes; stream recording alone
protects allocation lifetime but does not order writes to live storage. High-T
MoE buffer preparation and consumer launches validate 16-byte `prequant_x_fp8`
and 4-byte `prequant_x_scale` alignment and track CUDA Graph capture writes
across activation buffers and scratch byte intervals so eager execution never
reuses storage overwritten by graph replay or overlapping scratch views.

### Single-request (`B = 1`) Verify fast path

For single-request Decode/Verify serving (including control-gate and uniform
banned-token chat workloads):

* Native `pack_verify_b1_and_copy` (`csrc/kv_ops/step_state_ops.cu`) and
  `engram_record272_submit_b1_async` (`csrc/engram/record272_lookup.cpp`) fuse
  per-step metadata staging, host-to-device copies, and async Record272 lookup
  submission with RAII post-DMA rollback guards and exact slab layout checks.
* Verify dispatch caching, sampling control fast paths (`sampling.py`), and
  unconstrained TP schedule consensus hashing bypass per-step Python packing
  for steady-state `B = 1` steps.
* Graph-bound static greedy banned-token bitmasks reside in the `decode_static`
  VMM pool so they offload and reload cleanly across elastic role transitions,
  while global banned-bitmask caches stay CPU-only.

### Confidence-driven adaptive Verify

With `KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY` (`auto` by default, `1` to
force on synthetic heads, `0` to disable):

* `SpecDraft` evaluates per-step acceptance probabilities
  `p_{b,j} = sigmoid(confidence_head([h_{b,j}, markov_w1[prev_tok]]))` into
  `workspace.draft_confidence_probs`.
* `SpecVerify` runs a single-CTA prefix-closed survival-mass allocator
  (`compute_adaptive_verify_plan`) with deterministic `(S_{b,j}, -b, -j)`
  tie-breaking across all TP ranks, compacting `B` requests with ragged draft
  counts `k_b in [0, K]` into an already-precaptured narrower Verify CUDA Graph
  with zero extra graphs and zero host synchronization. Non-ragged small-batch
  Verify graphs ineligible for adaptive verification skip launching
  `compute_adaptive_verify_plan_kernel`, record `has_adaptive_plan` on their
  static graph buffers, and include adaptive-verify policy plus
  `verify_plan_signature` in TP schedule consensus checks.
* Bypasses cleanly when host-supplied tokens (`InputSource::Tokens`), active
  constraints, or legacy synchronous Engram refs are present; async Record272
  Engram maps compacted rows through device `engram_src_row_map`.
* Tuning variables: `KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_BUDGET_RATIO` (default
  `0.65`), `KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B` (default `32` in `auto`
  mode, `1` in forced `1` mode), `KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_K`
  (default `3`), `KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_SURVIVAL` (default
  `0.0`), and `KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_WIDTH` (optional explicit
  target Verify width).

## CUDA Graph buckets, Stage 2 graphs, and fallback policy

### Decode and speculative bucket ladder

* **Ladder**: `KEEL_DEEPSEEK_V41_GRAPH_LADDER` defaults to `dense` (step 1 for
  `1..8`, step 2 for `10..48`, step 4 for `52..128`, step 8 for `136..256`,
  step 16 for `272..512`, scaling by `octave_lo // 32` above 512). Set
  `compact` for the 28-bucket ladder or `KEEL_DEEPSEEK_V41_GRAPH_BUCKETS` for an
  explicit list.
* **Adaptive draft width tiers**: `KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS`
  defaults to `96:4,384:3,512:2` (negotiated tiers take precedence). Verify
  reserves one anchor row plus `K` proposal rows per request (e.g., 96 members
  at `K=4` require 480 rows of a 2,048-token budget; a width-5 Draft requires 6
  Verify rows).
* **Small-batch `K=5` promotion**: `KEEL_DEEPSEEK_V41_FAST_K5_MAX_BUCKET`
  defaults to `12` (matching `promotion_max_members=12` in the scheduling offer)
  and covers live batches up to that bound, including any padded bucket
  straddling it. Keep this override aligned with the scheduler.
* **Context regimes and sentinel rows**: Buckets up to
  `KEEL_DEEPSEEK_V41_PRECAPTURE_REGIME0_MAX_BUCKET` (default `32`) capture all
  configured context regimes; larger buckets capture the longest available
  regime so shorter batches promote upward into it. Decode and Verify gathers
  include a sentinel request; if the slot-indexed Indexer table cannot cover the
  sentinel row, that bucket uses the request-indexed table while smaller buckets
  retain zero-copy indexing. Sampling tags (such as `fbmask` and `topk16`)
  distinguish warmup variants without altering row counts.
* **Filtered speculative verification**: Uses one CUDA Graph for both uniform
  and mixed token deny lists. Mixed batches clear the shared head mask and rely
  on per-request controls and the fixed-address sparse mask to exclude forbidden
  tokens per row.

### Stage 2 Prefill CUDA Graphs

`Stage2PrefillCudaGraphRunner` (`engines/vllm/keel/models/deepseek_v41/stage2_graph.py`)
captures the Late trunk layers and DraftSeed suffix into a fixed-address static
slab:

* `KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH` defaults to `1` independently of
  `--enable-cuda-graph`.
* `KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T` limits the padded Stage-2 token
  bucket to `512` rows by default (maximum `4096`). `STAGE2_T_BUCKETS` includes
  exact 140-multiple buckets (`140`, `280`, `420`, `560`, `700`, `840`, `980`,
  `1120`, `1260`, `1400`, `1540`, `1680`, `1820`, `1960`, `2240`) alongside
  power-of-two/aligned steps up to `4096`.
* `KEEL_DEEPSEEK_V41_PREFILL_TRUNK_CUDA_GRAPH_MAX_T` decouples the whole-trunk
  Prefill graph ceiling (defaulting to
  `min(512, KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T)`) so raising Stage-2
  coverage does not enlarge whole-trunk capture slabs; slab capacity planning
  unifies both limits.
* `KEEL_DEEPSEEK_V41_STAGE2_PRECAPTURE_MAX_T` caps startup Stage-2 precapture
  (defaulting to `KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T`). Both startup
  precapture and runtime lazy Stage-2 capture enforce a TP-agreed 4 GiB free
  VRAM headroom check (`STAGE2_CAPTURE_MIN_FREE_BYTES`, and 10 GiB for
  whole-trunk Prefill graph admission), falling back to eager when headroom is
  insufficient.
* Captures rectangular batches of up to 64 requests (`STAGE2_MAX_B`) with at
  most 140 Late rows each on TP4/TP8. For VLM Prefill batches, the engine
  computes CPU interval intersection between media spans and Stage-2 Late row
  ranges (resolving `contig_slice` before Stage-1 TBO branching) so Early-only
  VLM batches pass `late_image_mask=None` without GPU sync and remain eligible
  for Stage-2 graphs, while Late-overlapping batches slice or gather safely and
  run Stage-2 eagerly. Segmented staging, Late Engram work, distinct draft seed
  slices, and batches exceeding `max_t` also use eager execution.
* Maintains separate MLA and Indexer page tables per context regime. TP8 graphs
  preserve C1 Indexer FP32 score capacity through 262,144 rows.
* Strict mode (`KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG=1`) disables this lazy
  Prefill graph path.

### Strict fallback policy, reload resilience, and diagnostics

Leave `KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG` unset or `0` for serving. Set it
to `1` in isolated tests that must reject runtime graph capture and unexpected
eager Decode/Verify fallbacks.

* Each eligible Verify fallback increments a counter; the worker logs mode,
  batch size, reason, and count for the first eight occurrences and at powers of
  two.
* Decode and SpecVerify graphs maintain separate MLA (`page_table`) and Indexer
  (`page_table_idx`) physical page tables via `gather_step_workspace_state`
  (using `GATHER_FLAG_READONLY_KV` during read-only precapture so `index_k` is
  never written). Inspect `verify_mla_index_mismatch`, `verify_page_capacity`,
  and `verify_page_table_reallocated` guards before modifying bucket ladders.
* When an overlapped Draft is in flight, eager Verify synchronizes on Draft
  completion before consuming its tokens under both normal and strict policies.
* On lazy graph reload (see
  [Elastic P/D role residency](vllm-cache-and-handoff.md#role-transitions)),
  pre-launch `cudaErrorMemoryAllocation` triggers TP-agreed cold executable LRU
  eviction and a single retry; if still out of memory, `GraphReloadOomError`
  triggers a unanimous pre-mutation eager fallback across TP ranks.
* TP capture agreement is decoupled from VMM availability; warmup and capture
  failures drain both capture and auxiliary CUDA streams before snapshot
  restore or slab reset, and structured request-free JSON diagnostics
  (`engines/vllm/keel/runtime/diagnostics.py`; see
  [Structured failure diagnostics](vllm-runtime.md#structured-failure-diagnostics))
  record graph context and preserve primary exceptions even if secondary
  cleanup fails.
* Async Record272 lookup jobs require TP confirmation across all pending Verify
  and FusedSpec return paths, and FusedSpec finishes graph reload before
  starting the CPU Engram handoff timer.

### Pointer stability and graph lifecycle

* During `prepare()`, `warmup_prefill_kernels()` runs **before**
  `precapture_engine_cuda_graphs()` so shared scratch (`workspace.shared_scratch`),
  batched MLA views (`shared_curr=True`, `req_cap = bucket_reqs + 1`), Indexer
  TP channels, and FP4 MoE/Router/SharedMLP buffers reach their high-water mark
  before any CUDA Graph bakes raw device pointers.
* Any post-capture growth of persistent C++ or Python scratch buffers retires
  old allocations rather than freeing them immediately, and capture-time guards
  prevent graph-pool tensors from leaking into reusable caches.
* Unbinding or rebinding `mla_latent` or `index_k` VMM pools invalidates Decode,
  Verify, and Stage 2 graphs before releasing retired scratch references.
  Binding an mHC communication handle also clears Stage 2 graphs.
* When async Record272 Verify graphs are precaptured, a Verify step with
  `step.lookup is None` (zero-token Engram reference) resets
  `target_seq = 0, num_active = 0` and replays the precaptured graph with zero
  fallbacks.
* When the native gather op exposes causal limits, Verify updates them alongside
  page tables; negative positions and padded rows contribute zero. Draft and
  trunk captures retain their MLA view storage across workspace growth.

## Related documentation

* [DeepSeek-V4.1 Structured Decoding](deepseek-v41-constraints.md)
* [vLLM Cache Arenas, Handoff, and Elastic Residency](vllm-cache-and-handoff.md)
* [vLLM Worker Runtime](vllm-runtime.md)
* [Speculative Decoding](../concepts/speculative-decoding.md)
* [Engine Extensions](../protocols/engine-extensions.md)
* [vLLM Engine Integration README](../../engines/vllm/README.md)
* [SM90a Native Extension README](../../engines/vllm/keel/models/deepseek_v41/csrc/README.md)
