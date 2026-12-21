# Preprocessing Pool, Safe-Boundary Tokenization & Portable Request State

In most LLM servers, HTTP parsing, prompt rendering, tokenization, image
decoding, grammar compilation, and SSE output formatting all compete for CPU
cycles inside the GPU engine process—and every piece of per-request state is
trapped in process-local objects that vanish if a request moves across nodes.

Keel separates **stateless/CPU-heavy request preparation** into a dedicated
preprocessing pool, introduces **statically verified non-prefix chunked
tokenization**, and models all **in-flight request resources** as portable,
digest-verified state that moves cleanly across Decode nodes.

## 1. Dedicated preprocessing resource pool (`keel-preprocess`)

Before a request ever reaches the cluster Router or consumes a GPU slot,
the Gateway routes it to a preprocessing worker
([Request lifecycle](../architecture/request-lifecycle.md)):

- **Full CPU offload off GPU nodes**: Request normalization (OpenAI Chat
  Completions, OpenAI Responses, Anthropic Messages), multimodal media
  planning, chat template rendering, chunked tokenization, chained physical
  and logical page-key hashing, and `KCP1` constraint precompilation all run
  on dedicated CPU workers backed by `keel-multithread`.
- **Lazy multimodal pixel fetch**: Queued jobs carry compact compressed
  media references rather than decoded tensors; the selected Prefill node
  fetches decoded pixels from the preprocessing worker only on a GPU vision
  embedding cache miss.
- **Unified CPU budget**: Tokenization, media decoding, and external
  constraint compiler subprocesses share one local compute ceiling via
  `keel-multithread` permits, preventing CPU oversubscription.

## 2. Safe-boundary chunked tokenization & distributed `SharedChunkStore`

Tokenizing 64K–256K prompts (large tool definitions, repository context,
multi-turn logs) consumes substantial CPU even when 95% of the prompt matches
prior traffic. Naive substring caching is unsafe because BPE merges can cross
arbitrary cut points and silently corrupt token IDs.

[`keel-tokenize`](../concepts/tokenization.md) turns prompt tokenization into
a **mathematically verified, non-prefix block cache**:

- **Load-time `tokenizer.json` safety audit (`profile.rs`)**:
  - Inspects the tokenizer pipeline for boundary-breaking operations (BPE
    dropout, added tokens that strip surrounding whitespace, unsafe regex
    stages). Ineligible tokenizers fall back safely to a single volatile chunk.
  - Supports adapter-certified split regexes (`Tokenizer::from_json_with_splits`)
    that are proven to reset after digit runs and line breaks followed by
    non-spaces, verified at load time against the full pipeline.
- **Three-tier chunk policy (`Shared` / `Session` / `Volatile`)**:
  - Groups adjacent cacheable ranges (`>= 1 KiB`), splits closed ranges over
    256 KiB near 64 KiB safe boundaries, and seals stable 64 KiB `Session`
    chunks from open conversation tails while leaving only the live suffix
    `Volatile`—so appending turns reuses all sealed chunk keys.
  - **Non-prefix reuse**: Because every chunk is hashed independently of
    preceding prompt bytes, a **shared tool definition or document block hits
    the token cache even when requests have completely different system
    prompts**.
- **Media-invariant chunk identity (`chunk.rs`)**:
  - Each chunk key is a 128-bit BLAKE3 digest over the tokenizer fingerprint,
    exact text and length, relative literal ranges, and relative media slot
    positions—deliberately omitting tenant, billing salt, chunk class, and
    **image content digest**. Swapping an image inside the same template still
    reuses the cached non-image token IDs and expands the new image token count
    during assembly.
- **Parallel encoding + guarded-RDMA `SharedChunkStore`**:
  - Independent ~8 KiB encoding units run in parallel across `keel-multithread`
    with an `Inflight` registry coalescing concurrent misses.
  - Workers maintain a local 256 MiB arena plus a background-synced mirror of
    the Router's chunk directory, fetching remote chunks directly from the
    advertised peer over guarded RDMA (`Loc::guarded_span` with arena epoch &
    generation validation) with a 50 ms budget and silent fallback to local
    encoding if a peer is slow or TCP-only.

## 3. Portable request resource abstraction across nodes

When an unfinished request transitions between replicas—via Prefill→Decode
handoff, host-staged offload, or live mid-generation elastic migration—Keel
treats all per-request execution and output state as a **portable, versioned
resource bundle** rather than node-local state:

- **Logical job vs. physical attempt separation**: `ReqId`, original tier,
  end-to-end deadline, billing transaction, immutable prompt/media references,
  and output specification stay invariant across the request's entire life.
  Physical `AttemptId`, `owner_epoch`, `LeaseId`, and `SlotRef` generations
  rebind cleanly on each destination.
- **Complete cross-node state transfer (`CheckpointManifest` + `OutputCheckpoint`)**:

  | Resource domain | Carried portable state | Integrity & ownership |
  | --- | --- | --- |
  | **Execution cut** | Committed `(P, g, C, R)`, pending next sample, `rng_algo` & exact `rng_state`, `original_budget`, SWA/C2/Engram lookback, `late_from`/`seed_from` anchors | Validated against `CutReceipt` and exact TP envelope (`KEELTP01` per-rank SHA-256 digests). |
  | **Constrained decoding** | Immutable compiled program (`Plan` / `SchemaProgram` / XGrammar), matcher history, activation gate, next mask | Digest & tokenizer/codec match verified before import; zero recompilation. |
  | **Streamer & detokenizer** | `ByteLevel` pending incomplete UTF-8 bytes (up to 3 bytes), stop-string suffix buffer, reasoning mode, incremental/atomic tool-call parser, **published rollback snapshot + withheld unvalidated suffix**, held logprobs, retry count | Canonical digest & byte/depth caps (32 MiB checkpoint, 8 MiB parser payload); lazy shared vocabulary digest for O(1) identity checks. |
  | **Protocol encoder & writer** | OpenAI Chat / Anthropic Messages / OpenAI Responses open blocks, response & tool IDs, creation timestamp, `EncodedChunk.seq`, and unacknowledged frames `(A, last_seq]` | `SEAL_WRITER` / `ATTACH_WRITER` fences the old writer at `A` and resumes delivery seamlessly at `A + 1`. |

- **Explicit `Movability` contract**: Every `ReplicaComponent` declares
  `Stateless`, `Rebuildable`, `Portable`, or `Immovable` alongside its
  `RoleBinding` lifetime. Any unknown stateful participant blocks live
  migration upfront rather than silently dropping state.
- **Three-surface unified streaming & local retry**: The same portable output
  pipeline drives OpenAI Chat Completions, Anthropic Messages, and OpenAI
  Responses—with tier-aware flushing (`fast` 3 tok / 8 ms, `standard` 4 tok /
  15 ms, first token immediate), `Compat` in-place recovery, and **parser-driven
  silent rollback (`Retry(new_epoch, cut_pos)`)** that regenerates an invalid
  atomic tool call from its rollback snapshot without ever retracting bytes
  already sent to the client.

## Related code & documentation

- [Tokenization](../concepts/tokenization.md) · [Streaming output](../concepts/streaming.md) · [Request lifecycle](../architecture/request-lifecycle.md)
- [Elastic Prefill and Decode: Portable state & Continuous output](../design/elastic-prefill-decode.md#portable-state)
- [`crates/keel-tokenize/src/`](../../crates/keel-tokenize/src/) · [`crates/keel-stream/src/`](../../crates/keel-stream/src/) · [`crates/keel-response/src/handover.rs`](../../crates/keel-response/src/handover.rs)
