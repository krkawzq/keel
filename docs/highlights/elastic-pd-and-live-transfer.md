# Sub-Second Elastic P/D Role Switching & Live Request Transfer

Disaggregated Prefill/Decode (P/D) clusters face sharp diurnal and workload
shifts between prompt-heavy and decode-heavy traffic. In conventional stacks,
rebalancing P/D ratios forces an unacceptable trade-off:

- **Process restart** costs tens of seconds to minutes (weight reload + CUDA
  Graph recapture) and destroys resident KV cache.
- **Draining long generations in place** stalls rebalancing for minutes while
  an incumbent long output finishes.
- **Keeping both P and D CUDA Graphs + workspaces permanently resident in HBM**
  wastes tens of gigabytes of KV capacity.

Keel resolves all three by decoupling **scheduling ownership**, **in-process
profile activation**, and **CUDA VMM physical residency**, enabling sub-second
P↔D role switches with live in-flight request transfer across nodes (see
[Elastic Prefill and Decode](../design/elastic-prefill-decode.md) and
[vLLM Cache Arenas & Elastic Residency](../engines/vllm-cache-and-handoff.md)).

## 1. CUDA VMM for CUDA Graph & role workspace residency (zero graph redundancy)

Keel ships a minimal 305-line patch to vLLM's
[`csrc/cumem_allocator.cpp`](../../engines/vllm/patches/0001-cumem-allocator-elastic-vmm.patch)
driven by [`RoleVmmManager`](../../engines/vllm/keel/runtime/vmm_offload.py)
so a single live engine process can hold both Prefill and Decode execution
profiles while paying the HBM cost of **only one active role at a time**:

1. **Deferred capture at startup**: During `prepare()`, the engine captures the
   inactive role's CUDA Graph family with deferred instantiation (building
   `cudaGraph_t` without instantiating driver executables), offloads its VMM
   memory pools to pinned host backups, and calls `cudaDeviceGraphMemTrim`. It
   then captures the active role family. The KV memory offer budgets only
   $\max(\text{Prefill peak}, \text{Decode peak})$ instead of their sum.
2. **Exact-VA in-place role switch (`std.profile_activation`)**:
   - Releases outgoing CUDA Graph executables and unmaps outgoing VMM physical
     pages.
   - Remaps incoming VMM pools at their **exact previously captured virtual
     addresses** so every baked device pointer inside captured graphs remains
     valid.
   - Overlaps asynchronous static-buffer restore on the copy stream behind a
     single completion fence, and lazily instantiates individual CUDA Graph
     executables on first replay (`KEEL_LAZY_GRAPH_RELOAD=1`) with CPU Gloo TP
     agreement—avoiding a bulk upload stall on transition.
3. **Resilient reload fallback, TP headroom gating & capture cleanup voting**:
   - **TP-consistent LRU eviction & eager fallback (`ensure_replay_ready`)**:
     If lazy `cudaGraphInstantiate` or `cudaGraphUpload` hits pre-launch
     `cudaErrorMemoryAllocation` (code 2), `RoleVmmManager` votes across TP
     ranks over CPU Gloo (`_RELOAD_VOTE_READY` / `_RELOAD_VOTE_RETRYABLE_OOM` /
     `_RELOAD_VOTE_FATAL`), verifies identical LRU candidate identity and order
     across ranks via 62-bit Blake2b digests, evicts only retired cold
     `cudaGraphExec_t` handles whose completion events are proven finished on
     every rank (`_evict_cold_execs`, without a device-wide synchronize), and
     retries once. If memory remains exhausted, all ranks uniformly raise
     `GraphReloadOomError` and fall back cleanly to eager execution before
     mutating step state.
   - **TP-agreed 4 GiB VRAM headroom gating**: Before runtime graph capture,
     [`stage2_graph.py`](../../engines/vllm/keel/models/deepseek_v41/stage2_graph.py)
     runs a Gloo `MIN` vote (`_has_capture_vram_headroom`) requiring at least
     **4 GiB** free VRAM (`STAGE2_CAPTURE_MIN_FREE_BYTES`) for Stage-2 buckets
     (and 10 GiB for whole-trunk Prefill buckets) so no rank diverges onto a
     different collective path under tight memory.
   - **TP capture cleanup voting (`tp_phase`)**: Warmup and capture run inside
     `RoleVmmManager.tp_phase`, which votes `1 / 0 / -1` over CPU Gloo after
     any exception so a failed stream drain or unrecoverable capture state
     (`CaptureCleanupError`, vote `-1`) escalates synchronously across every TP
     rank rather than leaving peers wedged in a collective or executing eager
     kernels on a dirty stream.
4. **Architectural extensibility**: Because every graph pool is backed by
   tag-scoped CUDA VMM allocations with pinned host images, the same mechanism
   naturally extends to **on-demand per-graph host paging** (loading individual
   graph pools from host RAM only when a bucket is activated at runtime). Today
   Keel applies VMM offload at the role-family granularity plus lazy executable
   instantiation, achieving zero cross-role graph memory redundancy without
   per-step remap overhead.

## 2. Segmented GPU KV extents without invalidating CUDA Graphs

Resizing a replica's KV cache normally forces reallocating the KV tensor at a
new base address, invalidating every captured CUDA Graph and RDMA registration.
Keel uses **segmented CUDA VMM KV bindings**:

- Reserves the full `backing_extent` virtual address range up front while
  mapping base and extension physical allocations independently (`base_len`,
  `ext_len`) so tensor views keep stable addresses throughout.
- Before shrinking, [`Directory::exclude_extent`](../components/pages.md#fixed-page-extents)
  closes the suffix slot range under a monotonic `mapping_gen` and
  `evacuate_extent` drains live pages to persistent storage.
- [`Fabric::register_device_segmented`](../components/transport.md#register-and-share-memory)
  registers base and extension RDMA extents separately and splits coalesced
  copies at `segment_breaks`.
- `std.kv_extent_unmap` / `std.kv_extent_map` physically frees or adds HBM
  pages per rank without touching profile readiness or captured CUDA Graphs.

## 3. Live in-flight request transfer (partial Prefill and mid-stream Decode)

Instead of waiting for long incumbent responses to finish before flipping a
donor GPU's role, the Router executes a linearized movement transaction
(`router.elastic.command` / `.receipt` v2, keyed by `MoveKey` and `owner_epoch`):

```text
Active(source, e) → Freezing → Frozen(source, e)
  ├─ Hot target available: Direct GPU-to-GPU import → Committed(target, e+1) → Active
  └─ Target busy:          Host Park (e+1) → ResumeRef queue → Import → Committed(target, e+2) → Active
                           (source GPU is immediately free to switch P↔D role)
```

- **Bounded single-slot freeze**: Marks only the selected sequences freezing
  without aborting sibling requests in the same batch; settles in-flight
  tickets (including Depth-2 chains), parser claims, grammar tasks, and device
  writes at an exact committed cut $(P, g, C, R)$ with zero duplicate sampling
  or billing.
- **256 MiB pre-warmed standby host arena**: Every eligible `NodeMaster`
  pre-warms one unpublished 256 MiB host mapping so host-parked cuts encode
  directly into registered transport memory without allocation latency. Parked
  checkpoints live in `NodeMaster` and outlive the source replica's role switch.
- **Continuation priority without starvation**: Queued continuations enter a
  compact `ResumeRef` lane, preempt never-dispatched work within their own tier
  ordered by inherited deadline and arrival time, and receive first-step
  priority after import so resumed streams recover promptly without granting
  permanent unfair share.
- **Early-binding & vision recall**: Uncommitted early P→D bindings and queued
  Vision preparations are cleanly recalled and retargeted without creating GPU
  checkpoints at all.

## 4. Seamless cross-node HTTP/SSE writer handover

Moving a live streaming generation to another Decode node requires moving its
HTTP producer without dropping the client socket, duplicating tokens, or
forging new IDs (see [Streaming: Moving an output writer](../concepts/streaming.md#moving-an-output-writer)):

1. The source finishes any active parser claim and sends `SEAL_WRITER` on the
   same ordered `keel-link` session as its transmitted frames.
2. The Gateway closes acceptance for the old writer at contiguous sequence `A`
   (covering all durably accepted/buffered bytes) and returns `WriterSealed(A)`.
3. The source exports [`OutputCheckpoint`](../../crates/keel-response/src/handover.rs)
   (detokenizer partial UTF-8 bytes, stop matcher, tool parser + retry
   snapshot, `ResponseEncoder` state, and replayable frames `(A, last_seq]`).
4. After inactive target import succeeds, the Router commits the new owner
   epoch, sends `WRITER_GRANT` to the Gateway, and activates the target, which
   opens `ATTACH_WRITER` starting at `A + 1`. Duplicates `<= A` are ignored,
   stale writers are fenced, and client cancellation stays armed across every
   transition phase.

## 5. Complementary P/D transfer optimizations: Striped Push & Micro-Coalescing

On the steady-state P→D path, Keel also hides transfer latency and prevents
batch fragmentation:

- **Dynamic early binding + Striped Push**: For prompts `>= 64K` tokens, the
  lead window widens automatically so each sealed 16K chunk streams over RDMA
  while Prefill continues. For replicated KV (`keel.node.striped_push.v1`),
  Prefill rank `i % N` writes full page `i` to Decode rank `i % N`—cutting
  cross-node RDMA traffic to **$1/N$**—in 256-page waves (`PRE_TRANSFER_WAVE_DONE`),
  allowing Decode to run local NVLink fanout asynchronously before
  `HANDOFF_COMMIT` arrives.
- **Bounded Decode micro-coalescing**: An in-flight coalescing barrier plus a
  non-sliding `500 µs` idle window (triggered only when 1–15 members are ready
  and imminent `HandoffCommit`s are landing within `50 ms`, excluding still-running
  `PrepareDecode` reservations) prevents staggered P→D arrivals from shattering
  Decode into low-efficiency micro-batches.

## Related code & documentation

- [Elastic Prefill and Decode design](../design/elastic-prefill-decode.md)
- [vLLM Cache Arenas, Handoff & Elastic Residency](../engines/vllm-cache-and-handoff.md)
- [Disaggregated serving](../architecture/disaggregated-serving.md)
- [`engines/vllm/keel/runtime/vmm_offload.py`](../../engines/vllm/keel/runtime/vmm_offload.py) · [`crates/keel-router/src/router/movement.rs`](../../crates/keel-router/src/router/movement.rs) · [`crates/keel-gateway/src/ingress/writer.rs`](../../crates/keel-gateway/src/ingress/writer.rs)
