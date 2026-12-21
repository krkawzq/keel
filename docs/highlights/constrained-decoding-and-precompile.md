# Constrained Decoding, Precompile Pool & Mathematical Pruning

In standard serving frameworks, structured output (JSON Schema, tool calling,
XGrammar) is a major source of tail-latency collapse:

- Grammar compilation runs inside the GPU worker loop, stalling all TP ranks
  for tens to hundreds of milliseconds on cold schemas.
- Host-side bitmask generation serializes CPU traversal on every decode step,
  disabling speculative decoding or breaking CUDA Graph overlap.
- Replicating mask computation across all TP8 ranks burns 8× CPU for identical
  work.

Keel solves constrained decoding across the full stack—from off-GPU precompile
workers and ahead-of-time mathematical schema pruning to GPU-native CUDA Graph
rollout and zero-copy TP shared mask arenas (see
[Constrained decoding](../components/constraints.md) and
[DeepSeek-V4.1 Structured Decoding](../engines/deepseek-v41-constraints.md)).

## 1. Off-GPU `KCP1` precompile pool with Fabric bulk distribution

Preprocessing workers run a supervised pool of **CPU-only** compiler helper
processes (`CUDA` hidden) sharing the exact tokenizer, adapter build, native
grammar runtime, and XGrammar version as the serving engines without loading
model weights:

- **Strict resource & fault isolation**: Each helper speaks a binary length-
  prefixed `KCP1` stream over stdout, caps its address space via `RLIMIT_AS`
  (plus a 3-second native XGrammar compile/serialize alarm and `+512 MiB` cap),
  and enforces a 128 MiB per-program limit. Deadlines or crashes reap the
  child process group cleanly without disturbing serving workers or ordinary
  traffic.
- **Shared CPU permit budgeting & request coalescing**: Compiler helpers
  acquire `ExternalPermit`s from the node's [`keel-multithread`](../components/thread-pool.md#shared-compute-permits)
  pool so grammar bursts cannot starve tokenization or SSE streaming.
  Concurrent requests carrying the same encoded declaration coalesce onto one
  compilation, and a weak index lets late arrivals reuse staged programs before
  publication.
- **Zero control-plane bloat**: The Router forwards only a compact opaque
  locator (`KCP1` + 32-byte SHA-256 + guarded Fabric export). Destination nodes
  pull bulk bytes directly over Fabric into a local verified broker (256 MiB
  cache, 4 broker threads per replica) and serve engine ranks over a Linux
  abstract Unix socket—never routing megabytes through the Router or touching
  a shared filesystem.

## 2. Ahead-of-time mathematical pruning & finite device `Plan` compilation

Before touching a general pushdown automaton (XGrammar), Keel statically
analyzes and prunes schemas into compact finite representations
([`compile_budget.py`](../../engines/vllm/keel/runtime/compile_budget.py),
[`tool_compiler.py`](../../engines/vllm/keel/models/deepseek_v41/tool_compiler.py),
[`schema_plan.py`](../../engines/vllm/keel/runtime/schema_plan.py)):

- **Static structural & algebraic pruning**:
  - Enforces hard upfront complexity budgets (up to 1,024 tools with a 512
    default under runtime `generation.schema_limits`, 16,384 JSON values on
    constrained schemas, 64 root-to-leaf schema depth, 65,536 compiler work
    units including `oneOf` disjointness checks).
  - Mathematically rejects empty-consuming cycles through alternatives or
    references and proves finite completion for recursive objects/arrays before
    linking.
  - Deduplicates equivalent tool parameter layouts into **shared linked
    subgraphs across declaration orders** within a vocabulary and invocation
    mode.
- **Closed JSON & DSML → compact GPU CSR `Plan`**:
  - Closed scalar tools, closed JSON response objects (up to 64 fields along
    any root-to-leaf path), and bounded homogeneous arrays (up to 64 items)
    compile directly into contiguous CSR transition tables (`offsets`, sorted
    `tokens`, `targets`, dense `defaults`), shared vocabulary bitmasks, and a
    64-bit per-request state register encoding either a **64-bit seen-field
    bitmap** (with guarded-edge overlays) or **32 two-bit nesting frames**.
  - **Global singleton forced-token bypass**: For unguarded states with a
    globally unique allowed token, the compiler precomputes a per-mask
    `forced_tables` hint (`mask_forced[mask_id]`). At runtime,
    [`keel_constraint_rollout`](../../engines/vllm/keel/models/deepseek_v41/csrc/spec/constraint_rollout.h)
    propagates forced tokens and reduces an exact live-row `any_unforced` flag
    so deterministic JSON/DSML structural tokens bypass unnecessary sampling
    work.
  - Open-object key overlays exceeding 16,384 candidate token visits
    deterministically fall back to the host cursor, with all TP followers
    reaching the same decision without building a host program.

## 3. Three-tier execution runtime & zero-sync Depth-2 constrained speculation

Depending on schema complexity, Keel runs each request on the fastest valid
tier—even inside the same mixed batch:

| Tier | Representation | Speculative & CUDA Graph behavior |
| --- | --- | --- |
| **Tier 1: GPU Device `Plan`** | CSR transition table + 64-bit bitmap/depth stack (`constraint_rollout.cu`) | Runs on an auxiliary CUDA stream parallel to the Verify trunk; **inside the Verify CUDA Graph**, `keel_constraint_advance_verify` advances `(state, stack)` on device and `keel_constraint_gather_draft_state` patches the overlapped `Draft(t+1)` directly—**zero host sync, full Depth-2 constrained speculation**. |
| **Tier 2: C++20 Native Host VM** | `_grammar_native.cpp` (`ctypes.CDLL`, GIL released) + async `std.constraint_prepare` | Computes anchor masks off the step critical path; inside `OP_STRING` / `OP_RAW` self-loops (`FLAG_IN_SELF_LOOP`), `keel_schema_preview_tail` reuses the cached anchor shard in **O(1)** so constrained slots still join `K > 0` SpecDraft/SpecVerify waves! |
| **Tier 3: XGrammar Fallback** | Isolated CPU subprocess compiler + `SharedVerifyGrammarArena` | Rank 0 computes full-vocab anchor and tail masks once into a 4-slot `cudaHostRegister` (`Portable \| Mapped`) POSIX shared-memory ring; follower TP ranks read their local shards zero-copy via atomic sequence words without running host grammar traversal. |

Additionally, equivalent active cursors with identical draft tokens share mask
previews, and strict control-token gates ensure only native model control
tokens—never ordinary BPE text—can activate a DSML tool plan.

## 4. Zero-recompile program migration across elastic moves

When a constrained Decode request moves to another node during an elastic P/D
transition, [`grammar_codec.py`](../../engines/vllm/keel/runtime/grammar_codec.py)
attaches the immutable compiled program (up to 80 MiB device `Plan`, 8 MiB
host `SchemaProgram`, or 64 MiB XGrammar payload) directly inside the in-memory
`CheckpointManifest`. The destination verifies declaration, vocabulary,
adapter, compiler build, and SHA-256 digest, reconstructs the matcher, and
replays committed tokens to validate the exact cursor and next mask—never
invoking a compiler on the failover path and never exchanging temporary files
or pickle objects.

## Related code & documentation

- [Constrained decoding component](../components/constraints.md)
- [DeepSeek-V4.1 Structured Decoding](../engines/deepseek-v41-constraints.md)
- [`crates/keel-constraints/src/`](../../crates/keel-constraints/src/) · [`engines/vllm/keel/runtime/_grammar_native.cpp`](../../engines/vllm/keel/runtime/_grammar_native.cpp) · [`engines/vllm/keel/models/deepseek_v41/csrc/spec/constraint_rollout.h`](../../engines/vllm/keel/models/deepseek_v41/csrc/spec/constraint_rollout.h)
