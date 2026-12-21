# DeepSeek-V4.1 Structured Decoding

The DeepSeek-V4.1 engine (`engines/vllm/keel/models/deepseek_v41/` and
`engines/vllm/keel/runtime/`, installed into vLLM as `vllm/keel/` via
`engines/vllm/apply.sh`) accepts JSON object, JSON schema, native DSML tool
plans (`std.constraint` format `6`, capability `vendor.deepseek_v41.tools.v1`),
and—when XGrammar compilation and serialization APIs are installed—regex,
grammar, and structural tag constraints.

All participants must negotiate the same schema digest (see
[Engine extensions: Constraint](../protocols/engine-extensions.md#constraint)
and [Constraints component](../components/constraints.md)). For format `6`, the
Rust frontend validates the supported schema subset and supplies effective
model-visible tool names, strict declarations, parallel-call flags, and
prefilled state in a UTF-8 JSON payload. Immediate, reasoning-bound
(`AfterReasoning`), and `Triggered` activation share the same control gate and
trigger metadata as the Rust stream parser: only a native control token ID
triggers a tool generation plan; ordinary BPE text markers leave the cursor
pending.

## Compilation and lifetime

During model loading, the worker builds the ByteLevel vocabulary and warms the
JSON and DSML lexical tables. Compiled programs are keyed by exact
`(primary format, primary payload, fallback format, fallback payload)`:

* If the primary compiler rejects a schema with a validation error, the worker
  compiles the declared fallback. A missing or invalid fallback fails admission.
* Resource failures (complexity, memory, or wall-time limits) always reject the
  request even when a fallback is declared.
* The engine never negotiates an unconstrained fallback for strict requests.
  Invalid committed tokens fail before updating sampling history. Length limits
  or client cancellation can truncate a valid prefix, so partial calls must
  never be dispatched.

### Pooled preprocessing workers (`KCP1`)

Preprocessing compiler lanes run as serial CPU-only processes under the host
supervisor using the exact same tokenizer, adapter build, native grammar
runtime, and XGrammar version as the serving engines, without loading model
weights:

```sh
python -m vllm.keel.models.deepseek_v41.precompile --model "$MODEL" --ready
```

Protocol and isolation rules (`engines/vllm/keel/models/deepseek_v41/precompile.py`
and `engines/vllm/keel/runtime/constraint_pool.py`):

* With `--ready`, the worker writes the 4-byte `KCP1` banner after lexical and
  XGrammar warmup.
* Each request is a little-endian `u32` byte length followed by one encoded
  `std.constraint` payload. Each reply has the same `u32` length prefix and an
  opaque MessagePack compiled program of at most 128 MiB (`MAX_STATE`).
* A zero-length reply indicates an invalid declaration or deterministic
  complexity limit. Internal runtime errors, deadlines, or framing errors retire
  the lane; the supervisor reaps failed or stalled process groups and starts a
  replacement lane.
* After warmup, the lane caps its address space (`RLIMIT_AS`) at its current
  mappings plus `cache_limit_bytes + 768 MiB`, clamped by any inherited limit.
  Native XGrammar compilation executes inside this disposable process under a
  3-second alarm and `+512 MiB` address cap.

An engine with an initialized grammar manager and `msgspec` MessagePack support
advertises `compiled_v1`. The node delivers precompiled programs through
`std.constraint_compile` metadata:

1. Two little-endian `u32` fields specify `replay_count` (`<= 16`) and
   `locator_bytes`, followed by `replay_count` little-endian `u32` replay
   tokens, the locator, and the raw `std.constraint` declaration. A zero-length
   locator requests local compilation.
2. A nonempty locator contains `KCP1`, the 32-byte SHA-256 of the complete
   program, and a 1–107 byte ASCII Linux abstract socket name without NUL bytes.
   Each rank connects to the local broker, sends the 32-byte digest, and reads a
   `u32` length and program body. An unavailable program, digest mismatch,
   identity mismatch, or expired deadline fails admission; pooled requests never
   fall back to local compilation.
3. The versioned MessagePack payload carries the same identity and binary tables
   as a migration program. The manager verifies declaration, vocabulary, build,
   and codec before installation. At most two concurrent broker installs run per
   manager; installs and local compilations share pending-work limits, and a
   matching live lease skips redundant fetches.
4. In shared-mask TP mode, follower ranks install primary device plans while the
   owner (rank 0) binds host or fallback matchers. The admission receipt waits
   for all ranks, and slot acquisition verifies plan agreement before mapping.

### Migrating a compiled program

Standard elastic slot moves attach one immutable compiled program to the TP
group's checkpoint (`engines/vllm/keel/runtime/grammar_codec.py`). The program
binds the primary/fallback compile key, fallback choice, tokenizer bytes,
control and banned IDs, adapter, compiler build, and codec version. The
destination verifies every identity and the payload digest before reconstructing
matchers, replaying the committed token journal, and validating the cursor and
next mask. An incompatible program fails the move without invoking a compiler.

Per-backend serialized program limits (in addition to the 128 MiB checkpoint
envelope budget):

| Backend | Representation | Limit |
| --- | --- | --- |
| Device `Plan` | Contiguous little-endian transition, mask, and bitmap tables (`constraint_device.py`; uploads reclaim idle cached plan tables and call `torch.cuda.empty_cache()` on `OutOfMemoryError` under tight elastic-KV headroom). Receiver validates dimensions, indices, and row order and derives local preview metadata. | 80 MiB decoded tables; 80 MiB expanded loop masks |
| Host `SchemaProgram` | Linked graph of typed rules and fields (including recursive references and DSML dispatch). Reconstructed against local vocabulary; native handles remain process-local. | 8 MiB |
| XGrammar | Compiled JSON representation with matching package version and tokenizer metadata. | 64 MiB compiled; 64 MiB serialized |

Programs travel strictly in memory inside the checkpoint; no temporary files or
pickled objects are exchanged between nodes.

### Admission, compiler, and cache limits

Schema validation (`engines/vllm/keel/runtime/compile_budget.py`) enforces hard
ceilings before backend linking:

* **Document structure**: at most 1,024 tools (matching the container width cap;
  Keel defaults to 512 and allows runtime tuning up to 1,024 under
  `generation.schema_limits`), 16,384 JSON values on constrained schemas, 1,024
  members per container, 64 root-to-leaf schema levels, 96 reference/union
  nesting depth, and 65,536 compiler work units (each group of up to 64
  candidate constant pairs in a `oneOf` disjointness check costs 1 unit).
* **Value grammar semantics**: rejects empty-consuming cycles through
  alternatives or references; object/array recursion must admit a finite
  completion; numeric literals require canonical spellings; JSON strings accept
  equivalent Unicode escapes; nested JSON containers allow depth up to 255 per
  response or parameter.
* **Wall-time budget**: `KEEL_GRAMMAR_COMPILE_TIMEOUT_MS` defaults to `10000`
  ms (clamped to `1..20000` ms) and covers queueing, compilation, replay
  warming, and TP acknowledgements. Expiry returns `FAILED` with
  `FAULT_CODE_INVALID_ARGUMENT`, and late completions cannot alter the receipt.

Backend-specific compilation isolation and limits:

* **DSML tool linker (`tool_compiler.py`)**: enforces an additional 2,500 ms
  ceiling (including queue wait). Owner and Plan-only followers dispatch cache
  misses over a private socket to a persistent CPU-only helper process that
  retains vocabulary and lexical tables across calls. Each helper caps
  additional virtual memory at 768 MiB and frame transfers at 80 MiB. Timeouts
  or broken exchanges close the socket and reap the helper before the next miss
  starts a replacement; managers sharing a vocabulary can retire only their own
  helper generation, and shutdown lets the last in-flight exchange reap a
  retiring helper.
* **Device `Plan` linking budgets**: at most 32,768 additional linker states and
  512 numeric states. Closed scalar tools and closed JSON response objects
  compile into device plans for up to 64 fields along any root-to-leaf path
  using a per-request 64-bit seen-field bitmap with guarded-edge overlays.
  Adapter-compiled responses and embedded JSON support homogeneous arrays with a
  finite upper bound up to 64 items (the shared runtime JSON compiler retains a
  16-position expansion limit), within 2,097,152 explicit edges and 768 distinct
  masks. Equivalent tool parameter layouts share linked subgraphs across
  declaration orders within a vocabulary and invocation mode. Open-object key
  overlays exceeding 16,384 candidate token visits automatically select the host
  cursor (with followers reaching the same decision without building a host
  program). Non-strict tools constrain call structure and names only;
  applications must validate argument names and values before execution.
* **Host `SchemaProgram` native VM (`_grammar_native.cpp`)**: executes trie
  traversal, state advance, bitmask extraction, speculative tail preview
  (`keel_schema_preview_tail`), and device `Plan` tail preview
  (`keel_plan_preview_tail`, supporting up to `kMaxPlanPreviewTokens = 7` draft
  tokens with automatic fallback to Python preview beyond 7 tokens or when the
  plan stack exceeds 512 bits) in C++20 via `ctypes.CDLL` with the GIL released
  (falling back to an identical Python reference if unavailable; build ahead of
  startup with `build_grammar_native()` from `vllm.keel.runtime.grammar`).
  Native program descriptions are capped at 8 MiB. Admission replay enforces a
  thread-local budget of 16,384 active paths and 4,194,304 (`1 << 22`)
  expansion/traversal operations.
* **Local XGrammar compilation (`xgrammar_worker.py`)**: runs each cache miss in
  an isolated CPU subprocess bounded by the remaining admission deadline, a
  3-second native compile/serialize alarm, `+512 MiB` virtual memory, and 64 MiB
  compiled/serialized size caps. Only explicit parser rejections permit fallback;
  startup, resource, or transfer errors reject the request.

Caching and admission leases (`engines/vllm/keel/runtime/grammar.py`):

* `KEEL_CONSTRAINT_CACHE_LIMIT_BYTES` defaults to 512 MiB per worker with up to
  128 cached programs (`0` disables completed-program caching). Concurrent
  compilations of identical payloads coalesce. Pending owner compilations and
  pending replay warmups each have a separate cap of `2 * capacity` (256 by
  default). Warm continuations enter a dedicated mask worker pool only after
  compilation completes.
* Successful admissions receive a 120-second lease independent of LRU cache
  eviction, capped at 1,024 distinct lease keys and `KEEL_GRAMMAR_LEASE_BYTES`
  (default 4 GiB) per manager. A matching activation renews the deadline, and
  already bound cursors retain their program after lease expiry. Rebinding an
  active cursor is rejected.
* Diagnostic logs emit fixed `reason` labels (`lease_expired`, `lease_missing`,
  `lease_keys_full`, `lease_bytes_full`, `manager_closed`,
  `manager_unavailable`, `owner_missing`, `duplicate_binding`,
  `program_conflict`, `compile_full`, `replay_full`, `install_full`,
  `replica_full`, `digest_mismatch`, `program_incompatible`, `tp_disagreement`,
  `deadline`, `compile_limit`, `internal`) and never log exception text, schema
  payloads, or grammars.

## Asynchronous compilation and mask preparation

When `std.constraint_compile` and `std.constraint_prepare` are negotiated with
`limits.max_aux_tasks > 0`, CPU grammar work runs off the `StepSubmit` critical
path via `AuxSubmit` (see
[Engine extensions: Asynchronous constraints](../protocols/engine-extensions.md#asynchronous-constraints)):

* **Cold compilation (`std.constraint_compile`)**: runs during `Phase::Loading`
  (or during P-to-D handoff reservation with an empty replay prefix). In shared
  TP mode, rank 0 compiles the full program and warms host masks while followers
  probe only for replicated device plans over dedicated compiler connections.
  In synchronous broadcast mode, rank 0 publishes the auxiliary result through
  `SharedGrammarArena` and waits for acknowledgements before reusing the header.
  On `AuxItemStatus::Ok`, `AuxItemResult.flags` sets bit `0` (`1`) for a host
  cursor and bit `1` (`2`, `FLAG_IN_SELF_LOOP`) when the cursor is already inside
  an O(1) self-loop.
* **Acquisition agreement**: with async compilation negotiated, `AcquireOp`
  binds only leased programs. All TP ranks vote on availability and replicated
  `Plan` digests before installing any constrained slot; a lease miss, binding
  error, or digest mismatch fails that slot on every rank before mapping writes,
  allowing healthy peers in the same step to proceed.
* **Steady-state mask preparation (`std.constraint_prepare`)**: after a
  host-cursor slot commits a token, the replica clears `constraint_in_self_loop`,
  marks the slot `constraint_pending`, and submits `std.constraint_prepare`
  (`<IIQ: slot, slot_gen, committed_pos>`) to compute the next anchor mask on a
  background thread pool. `AuxItemResult.flags` bit `1` (`FLAG_IN_SELF_LOOP = 2`)
  reports whether the prepared host-cursor state is inside an `OP_STRING` /
  `OP_RAW` self-loop. While inside a self-loop, `keel_schema_preview_tail`
  reuses the cached anchor shard in O(1) for draft tokens staying in the loop
  and falls back cleanly to exact state advance on delimiter exit, enabling the
  slot to join peer `SpecDraft`/`SpecVerify` waves at `K > 0` (without chaining
  depth-2 Draft). Outside a self-loop, the slot runs dedicated `K = 0` Decode
  turns.
* **Shared arena liveness**: run matching arena implementations on every rank
  within one local PID namespace. A single peer wait or deferred mask
  publication that makes no progress for 120 seconds (`TP_STALL_TIMEOUT_S`)
  aborts the arena generation even if the peer process remains alive; liveness
  probes never reset this deadline. During engine shutdown, if device
  retirement (`retire()`) fails, the engine issues a host-only `arena.abort()`
  so peer ranks unblock without unregistering or unmapping CUDA-registered
  shared memory while launches may still be active.

## Decoding, speculation, and shared-mask TP execution

### Device plans and GPU rollout

A device `Plan` combines token-level CSR transitions, a default edge for dense
loops, shared full-vocabulary bitmasks, optional stack edits, and an optional
seen-field bitmap guard/effect extension:

* Each request holds a 64-bit device register encoding either 32 two-bit nesting
  frames (for depth-stack plans) or a 64-bit seen-field bitmap. Depth-stack
  device preview applies when `(max_pops_per_piece * draft_width + 4)` frames
  fit in 64 bits; host preview handles deeper cases.
* Only a globally unique allowed token on an unguarded state can be emitted as a
  forced proposal. Singleton hints are validated against static bans and the
  control gate before publication and disabled when they could conflict with a
  request ban.
* A gate transition or trigger boundary ends the committed window; rejected
  tails never advance the committed cursor. An empty global mask at a reached
  row yields internal token sentinel `-1` and member fault code `10` at
  completion without publishing tokens or scores; all TP ranks still participate
  in sharded sampling reductions.
* Device table pointers remain local to process, device, and stream. Stable
  descriptors bind active programs and stack suffixes per row; mixed batches
  clear inactive and vacated padding descriptors.
* Markov (`SpecDraft`) reads plan rows during proposal selection. `SpecVerify`
  runs an independent rollout from the committed cursor on an auxiliary CUDA
  stream alongside the target trunk and joins before the LM head consumes the
  masks (row `0` predicts from the committed prefix; row `i` predicts after `i`
  proposals).
* For pure device `Plan` batches (no host cursor, control gate, pending
  trigger/thinking gate, or fallback, and sufficient 64-bit depth margin across
  `K_verify + 1 + K_draft` steps), `Verify(t)` advances per-slot `(state, stack)`
  on device inside the Verify CUDA Graph via `keel_constraint_advance_verify`
  into `workspace.constraint_plan_state` / `constraint_plan_stack`. An
  immediately overlapped `Draft(t+1)` (`vendor.keel.spec_depth2_draft`) patches
  its `DevicePlanBatch` rows on GPU via `keel_constraint_gather_draft_state`
  before `markov_draft_step` with zero host synchronization. Terminal or
  truncated Verify waves invalidate the overlapped Draft into `SKIPPED` cleanly
  without mutating the host cursor.

### `VerifyMaskRing` and `SharedVerifyGrammarArena`

For host-cursor previews outside finite device tables, `VerifyMaskRing`
(`engines/vllm/keel/models/deepseek_v41/verify_mask_ring.py`) stages masks into
a 4-slot pinned ring (`RING_SLOTS = 4`):

* On TP > 1 CUDA sessions (enabled by default; controlled by
  `KEEL_DEEPSEEK_V41_SHARED_GRAMMAR_ARENA=1`), `SharedVerifyGrammarArena`
  promotes `VerifyMaskRing` to a 4-slot single-writer POSIX shared-memory arena
  registered with `cudaHostRegister` (`Portable | Mapped`). Native device
  `Plan` preview (`SharedVerifyGrammarArena.preview_plan`,
  `_NATIVE_PLAN_PREVIEW_MAX_TOKENS = 7`) handles up to 7 draft tokens before
  falling back to Python preview.
* For wide host-suffix verification (`MAX_VERIFY_SPEC_TOKENS = 7` /
  `MAX_VERIFY_WIDTH = 8`), `VerifyMaskRing` keeps a separate 7-column local
  host-suffix draft preview buffer (`_local_host_drafts`) without altering the
  fixed 5-column neural MTP draft ring layout (`pinned_draft_in`), validating
  that host-suffix Verify blocks supply `1..MAX_VERIFY_WIDTH` tokens per
  request.
* Rank 0 computes full-vocabulary anchor and tail masks once and scatters
  per-rank slices; follower ranks attach zero-copy views and wait on atomic
  sequence words without executing host grammar traversal.
* Synchronous Verify and overlapped Draft share one publication sequence. Only
  an acknowledgement matching the current slot occupant releases a lane. The
  owner initializes all shards to all-ones masks and, after local DMA and
  follower acknowledgements, clears only rows marked active by the prior
  occupant before publishing new active anchors.
* Equivalent active cursors with identical drafts share mask previews. Inside
  unambiguous string or raw parameters, complete UTF-8 tokens that cannot cross
  a delimiter reuse the current mask and rollback point while preserving
  per-request gate checks and commits.
* Verify-to-Draft overlap with a pending trigger requires the complete proposal
  at the same slot generation and cursor. Adaptive Verify with device-only
  drafts may bypass a pending trigger only when the remaining trigger exceeds
  the draft window and no independent bound token can activate it.

## Sampling metadata and verification

* **Penalties**: The penalty workspace tracks row ownership and stages
  incremental token-count updates through ping-pong pinned buffers with packed
  per-request scalars. Requests staying in the same row send absolute counts
  only for newly committed tokens; permutations and restored slots rebuild their
  rows, and unchanged prompt membership is reused.
* **Logprobs and shared Verify trunk**: Decode and Verify group requests by
  requested logprob count. Startup captures a shared Verify trunk with sharded
  logits for penalties and scores. Post-graph sampling operates on live rows,
  separating raw scores from in-place penalties only when an in-place penalty or
  sparse ban mutates logits. For `0 <= top_k <= 128`, a single-RTT SM90a kernel
  computes global log-sum-exp, chosen-token log-probability, and top-k
  candidates directly across TP shards (resolving emitted Verify rows from
  on-device `accepted_counts` and `next_tokens` before the single D2H sync),
  breaking equal-score ties in ascending global token ID order.
* **Markov alignment and geometry**: Markov proposal-logit output must be
  contiguous with a 16-byte aligned start (enforced even on offset views), and
  preparation validates CTA tile counts against resident grammar buffers before
  launch.

To verify changes, rebuild `_C.so` (see
[csrc/README.md](../../engines/vllm/keel/models/deepseek_v41/csrc/README.md))
and run `pytest tests/keel/constraints/` in the patched vLLM checkout (from
`engines/vllm/tests/constraints/`). Host tests cover JSON plans, schemas, DSML
tool layouts, async compilation, and shared arenas; Hopper GPU tests cover
device rollout, Verify/Markov parity, cross-rank TP execution, and CUDA Graph
replay.

## Related documentation

* [DeepSeek-V4.1 Hopper Engine](deepseek-v41-engine.md)
* [vLLM Cache Arenas, Handoff, and Elastic Residency](vllm-cache-and-handoff.md)
* [vLLM Worker Runtime](vllm-runtime.md)
* [Engine Extensions](../protocols/engine-extensions.md)
* [Constraints Component](../components/constraints.md)
