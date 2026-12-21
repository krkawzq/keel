# vLLM Cache Arenas, Handoff, and Elastic Residency

This page describes how the vLLM engine runtime (`engines/vllm/keel/`,
installed into vLLM as `vllm/keel/` via `engines/vllm/apply.sh`) attaches
Keel-managed KV backing memory, maintains slot page mappings, executes
GPU-backed P/D handoffs and reusable frontier restores, exports tensor-parallel
slot checkpoints, and manages CUDA VMM pools for elastic Prefill/Decode (P/D)
role transitions.

For cluster-wide cache ownership and tiering, see
[KV cache architecture](../architecture/kv-cache.md) and
[Elastic Prefill and Decode](../design/elastic-prefill-decode.md).

## Ownership, attestation, and failure fencing

The Keel master owns KV allocation, publication, and eviction. Each engine rank
attaches the granted backing once and consumes physical addresses from the IPC
command ring.

* Every completion header reports write counts, including for batches with zero
  writes.
* All TP ranks must advertise identical cache schemas and report identical write
  receipts.
* Over the SWMR shared-memory TP transport, rank 0 supplies the full encoded
  reply and follower ranks attest to identical bytes via SHA-256 digests. If a
  remote rank 0 exceeds the shared reply buffer, the coordinator consumes its
  full Unix socket reply before checking peers. The UDS-only path compares full
  serialized replies.
* If rank 0 fails during weight loading, preparation, a step, or an auxiliary
  batch, the coordinator closes all TP channels before propagating the error
  (peers may be blocked in collectives). The failed group cannot accept further
  commands, and the owning node must fence the group before reusing its memory.

## Addressing: fixed slots vs. byte arenas

An engine's `Offer` lists `kv_kinds` in kind ID order. Each kind's `schema`
declares storage mode, alignment, payload bounds, and reuse support:

* **Fixed storage**: addresses are physical slot indices and payload sizes are
  zero.
* **Byte arenas**: addresses are byte offsets relative to the attached region
  with positive sizes. When `arena_bytes` is present, descriptor count and
  physical byte capacity are tracked independently.

`MapPages` with byte-arena spans installs one or more logical page entries. The
engine may write to a fresh entry up to its capacity and must treat any entry
with a positive valid length as immutable. For fixed page tables, replay honors
each member's `protected_prefix_end`, including across transitions from shared
read-only pages into private writable pages. Only newly finalized pages emit
write receipts; a partial tail remains private and requires its own writable
copy on fork.

`Save` and `Restore` transfer model state at an exact committed cursor. Variable
saves report actual written byte counts in completion receipts, including for
operation-only batches. The engine validates offsets, sizes, and cursor
compatibility before mutating any destination slot. Python and C codecs share
the canonical wire schema in
[core_v1.json](../../crates/keel-engine-protocol/schema/core_v1.json) and
[keel_engine_ipc.h](../../crates/keel-engine-protocol/include/keel_engine_ipc.h).

## Slot page mappings

Prefill and Decode store each slot's mapped page intervals as immutable
`_PageRun` segments recording the region ID, access rights, and ordered physical
targets (`engines/vllm/keel/runtime/slot_table.py`):

* Overwriting an interval preserves both neighboring fragments and any unmapped
  gaps.
* Restoring a slot copies run lists while sharing immutable target tuples. A
  stale-mapping cut (`drop_stale_mappings`) clips the last retained run at
  `max(cursor, protected_prefix_end)` rounded up to a whole page.
* A failed `Restore` never mutates live mappings.
* Permission checks cover both fixed page runs and byte-arena spans. Flat device
  page tables continue to expose physical slot IDs directly.
* An operation batch taking at least 100 ms logs the ticket, operation count,
  and wall time in microseconds (including any queued work flushed during the
  batch).

## CUDA VMM and sealed host memfd backing

The DeepSeek-V4.1 CUDA backend advertises both `cuda_vmm_fd` and
`shared_host_memfd` handle kinds:

* Long-range `mla_latent` and `index_k` pools reside in device VMM memory.
* The `swa_state` exchange pool uses `packing = "swa_c2_host_v1"`, backed by a
  sealed host memfd registered with `cudaHostRegisterMapped` on the rank's GPU.
  Snapshot kernels operate directly on its device alias while the host view
  validates snapshot headers and pending C2 positions after transfer completion.
* An unavailable mapping fails binding. Unbinding waits for outstanding device
  accesses before unregistering. Preparation receipts account for both device
  and host-mapped memory, and the rank-0 VRAM ledger tracks them separately.
* Device unmapping, address release, legacy IPC close, and pinned host
  unregistration all check CUDA driver return codes. A detach or unbind failure
  after validation terminates the session with a memory fault and indeterminate
  mutation status because some ranks may already have released their views.

Workspace memory management invariants:

* The vision embedding budget covers retained image embeddings (default 5 GiB
  via `max_vision_cache_bytes`), with additional scratch reserved during ViT and
  aligner encoding.
* For batches larger than the widest precaptured graph bucket, large eager
  workspaces and packed rotary tables are temporary so the allocator can reclaim
  them once the last stream operation finishes. Captured graph buffers remain at
  fixed addresses.
* Each active slot owns its own pair of layer-bound arrays (8 bytes per layer
  per slot), allowing snapshot pack/unpack operations for distinct slots (even
  concurrent readers of the same immutable snapshot) to run on separate streams.
  Callers serialize operations on the same slot and retain the source until the
  last read finishes.
* Slot reset validates all targets and seed counts before mutating any slot.
  Asynchronous copies of page tables, counts, and Engram lookback values stage
  immutable slices of the host mirror so later commands cannot overwrite bytes
  still in flight.

## Packed Prefill SWA storage and Late tail

During Prefill, every query row stays live until sparse attention consumes it,
while only the final 128 rows per request commit to persistent sliding-window
history. On Hopper (`sm_90a`) with native batched MLA views, rectangular staging
that would exceed twice the aligned per-request storage splits into consecutive
runs of similar lengths:

* Each run preserves planar data and scale layouts and indexes absolute
  positions modulo its own capacity, with separate insert and commit launches
  per run.
* Shared current MLA views alias the same reusable slab while attention receives
  one packed query matrix.
* Fused K5 insertion requires a single stride and stays active only on eligible
  rectangular batches. CUDA Graph capture and backends without native batched
  views keep rectangular storage.

The default Late pruning tail is `140` tokens (`DEFAULT_PREFILL_LATE_TAIL_TOKENS`).
Setting `prefill_late_prune_tail = 128` advertises the zero-payload Step marker
`vendor.keel.prefill_late_tail_128` and derives distinct prefix and handoff
compatibility fingerprints (`-tail128`). Configure identical tail settings on
both Prefill and Decode roles and validate numerical accuracy before enabling.

## GPU-backed P/D handoff and reusable frontier snapshots

### GPU-backed P/D handoff

Before installing a restored slot from a GPU-backed snapshot, the engine
validates the snapshot header at the requested cut:

* Offsets untouched by any `SaveOp` earlier in the same operation batch can
  batch-prefetch header validation. Offsets written in the same batch validate
  in operation order after waiting for the local save event.
* The host waits for header validation while SWA unpacking and lookback copies
  execute asynchronously. Partial host lookback updates or reads synchronize on
  the corresponding slot event.
* Restore resets draft confidence probabilities to `1.0` and invalidates any
  prior speculative proposal. A failed GPU completion wait wakes the coordinator
  and propagates the error to the session owner.

### Reusable frontier snapshots

Opt into reusable fixed SWA frontier snapshots by setting
`KEEL_DEEPSEEK_V41_REUSABLE_FRONTIER=1` (or `reusable_frontier=True` in
`--config-json`). Both draft-enabled and draft-disabled DeepSeek-V4.1 engines
advertise the 96-byte required restore extension
`vendor.deepseek_v41.frontier_restore` (`engines/vllm/keel/models/deepseek_v41/frontier_wire.py`):

* Prefix and handoff fingerprints and the numerical configuration share the
  `b1-planar-v1` layout identifier. The handoff fingerprint encodes the SWA
  format (`swa:<handoff>`), and the truncation policy participates in both
  fingerprints whether reuse is enabled or not.
* Continuations require all prefix pages plus any partial tail. Same-request
  handoffs accept short or empty SWA intervals at the exact snapshot cursor.
* For cross-request frontier restores, the node supplies clipped per-group
  bounds (`early`, `late`, `draft`) plus `late_from`, `pending_c2_mask`, and
  `selected_groups_mask`. The engine validates every bound against the restore
  cursor, protected extent, prompt length (`cursor < prompt_len`), and sliding
  window before mutating the slot.
* On CUDA, the 128-row frontier restore path intersects group intervals on
  device without a synchronous host header read. Empty history or intervals
  ending before the requested cut restore zero rows.
* An odd restore cursor requires the exact `pending_c2_mask` covering all C2
  compressor layers for both handoffs and cross-request restores.
* Fresh requests start with their own RNG stream and no sampled predecessor.
  Retries and handoffs install the pending token from the outer `RestoreOp` into
  both slot state and device workspace.
* When a mixed batch requires Late-layer or Draft pruning, Decode and Prefill
  execute as separate substeps reading from the original Engram staging buffer
  via source row indices and returning results in original member order.

## Vision artifacts

`vendor.deepseek_v41.media` encoding (`engines/vllm/keel/models/deepseek_v41/vision.py`)
runs on a dedicated Vision CUDA stream (`_vision_stream`) via two-phase
`start_prepare_batch` / `finish_prepare_batch` tracked by `EngineCoordinator`:

* Explicit auxiliary dependencies and same-key in-flight media tasks drain
  before dependent steps or artifact reuse across both async and sync paths.
  Engines with synchronous ordered auxiliary execution complete each encode or
  eviction before subsequent steps from the same ring read.
* Encode publishes the image batch atomically and pins embeddings until explicit
  eviction. Configure identical vision cache budgets in the Rust reservation
  manager and the Python encoder. Pending reservations (`_pending_reserved_bytes`,
  `_pending_media_ids`, `_pending_hit_refs`) are shared across all Vision cache
  write and LRU eviction APIs, and pending handle retirement is gated by both a
  monotonic `clear()` generation and per-entry cache versions so evicted or
  recached entries never lose their `ready_evt` or get mis-pinned.
* All TP ranks agree when any rank holds a residual `ready_evt` on all-cache-hit
  batches (and deterministically return pending on all ranks for async
  multi-rank hits when no verified CPU group exists). Local
  `encode_media_batch()` and `prefetch_media_batch()` stay collective-free when
  DDP and VMM are disabled; TP distributed queries and collectives run under
  `_tp_protocol_guard()` with 3-state (valid / mismatch / probe-error) CPU
  group negotiation over `gpu_pg` without caching transient probe errors.
  When Vision DDP runs on `_vision_stream`, it prefers the zero-SM Copy Engine
  P2P DMA `all_gather` channel (`p2p_dma_allgather.cu`, `cuStreamWaitValue32`,
  enabled by `KEEL_DEEPSEEK_V41_P2P_DMA=1`) so async Vision collectives never
  contend or deadlock with main-stream mHC P2P collectives; when P2P DMA is
  unavailable or during CUDA Graph capture, it falls back to NCCL with
  bidirectional CUDA stream waits bracketing `all_gather` against the main text
  stream. `evict_media()` preserves cache-byte accounting on sync errors, and
  `abort_prepare_batch_local()` performs collective-free cleanup on teardown.
* With `KEEL_VISION_PRECISION=fp8` (default `bf16`), the direct projection path
  automatically falls back to BF16 below 16 local ViT patch rows and below 32
  local aligner rows (counted per TP rank after image distribution).

## Tensor-parallel slot checkpoints and elastic moves

Standard elastic slot moves (`std.slot_freeze`, `std.slot_import_inactive`,
`std.slot_activate`, `vendor.keel.elastic_cut`; see
[ELASTIC.md](../../crates/keel-engine-protocol/ELASTIC.md)) require fixed
mapped pages (`KIND_MLA_LATENT` and `KIND_INDEX_K`), matching source and target
identities, equal TP width, no pipeline partitioning, and negotiated
`exact_resume`.

### Checkpoint envelope and continuation state

* Each rank verifies slot generation, owner epoch, and cursor progress, and
  freezes the slot only after its own step, handoff, and mask-ring producers
  have retired. Import waits for the target journal to retire before installing
  mappings.
* The TP coordinator verifies agreement on logical cursor, pending sample, RNG
  cursor, policy, and model header while allowing distinct plane bytes per rank.
* The binary TP envelope starts with the 8-byte tag `KEELTP01` and a
  little-endian `u32` rank count, followed by `(length: u32, sha256: [u8; 32])`
  per rank in order and then each rank's private segment. The complete envelope
  is capped at 128 MiB (`MAX_STATE`).
* During freeze, the coordinator hashes the rank table and immutable rank
  replies in export order without materializing a combined copy until export.
  Shared media embeddings and compiled constraint programs travel once, with
  peers validating geometry and digest. On import, the coordinator sends each
  destination rank only its own segment plus required shared attachments.
* When `msgspec` is installed, large canonical ASCII state planes, media
  arrays, and compiled program tables use `msgspec.json` while policy fields and
  non-ASCII or floating-point values use Python's canonical JSON encoder,
  producing identical digests and byte budgets.

### DeepSeek-V4.1 elastic continuation

With `KEEL_DEEPSEEK_V41_ELASTIC_PD=1`:

* The node transfers MLA and Index K pages for every rank, including any partial
  last page and protected prompt pages beyond the consumed cursor. If both
  consumed and protected extents are zero, the target may pass empty fixed-page
  lists after validating region identity and permissions, letting the first
  prompt step map pages normally.
* Each rank's continuation checkpoint records live SWA intervals, pending C2
  rows at odd cursors, Engram lookback, the committed RNG draw cursor, and any
  pending sample. Metadata reads (SWA bounds, C2 positions, Engram lookback)
  complete in one transfer and serialize only validated live rows; the
  destination decodes into a writable buffer for upload.
* If a cached frontier resumes before Late layers begin, the validated
  `late_from` / `seed_from` boundary travels with the slot. Empty Late and Draft
  intervals may anchor at that future boundary without exporting uninitialized
  rows. Receivers reject mismatched anchors or nonempty intervals extending past
  the committed cursor.
* An incompatible layout, missing page coverage, or unverified draft blocks the
  move. Target activation requires unanimous rank agreement; a failed check or
  apply rolls back all ranks, and an indeterminate commit closes the TP group.
* For constrained slots, elastic workers owning host matchers warm XGrammar
  tokenizer metadata at load time (caching up to two ordered vocabulary/EOS
  combinations per process). Freeze uses the slot's producer fence and discards
  late mask publications on generation change without blocking unrelated mask
  preparation. See [Migrating a compiled program](deepseek-v41-constraints.md#migrating-a-compiled-program).

## Elastic P/D role residency and segmented GPU KV

Setting `KEEL_DEEPSEEK_V41_ELASTIC_PD=1` advertises `std.profile_activation`
role transitions between Prefill (`produce`) and Decode (`consume`). On CUDA
ranks with vLLM's patched `cumem_allocator`, `RoleVmmManager`
(`engines/vllm/keel/runtime/vmm_offload.py`) manages role-specific VMM pools
automatically unless `KEEL_DEEPSEEK_V41_VMM_OFFLOAD=0` disables physical
offload (CPU runs and unpatched installs remain metadata-only).

### Sizing and startup capture

Select both execution mode families and full row/member limits in the plan. A
single `produce` or `consume` role sets initial residency; for multi-role plans,
configure `elastic_initial_role` in `--config-json` or
`KEEL_DEEPSEEK_V41_ELASTIC_INITIAL_ROLE` (defaulting to the first P/D role). A
`generate`-only plan stays dual-resident and budgets memory for both families.

When VMM offload is enabled, these `--config-json` options size workspaces
before advertising KV capacity:

| Setting | Default |
| --- | --- |
| `prefill_max_rows` | `max(16384, max_batch_tokens)` |
| `decode_max_rows` | `min(2048, max_batch_tokens)` |
| `prefill_max_members`, `decode_max_members` | `max_seqs` |
| `elastic_symmetric_vision` | Auto-detected from checkpoint vision config; override via `KEEL_DEEPSEEK_V41_ELASTIC_SYMMETRIC_VISION` or JSON. Explicit `--enable-vision` always enables vision. |

During `prepare()` for a single resident P/D role:

1. The engine captures the inactive graph family with deferred instantiation
   (creating `cudaGraph_t` without instantiating driver executables), offloads
   its VMM pools to pinned host backups, and trims driver graph memory
   (`cudaDeviceGraphMemTrim`).
2. It then captures the active family.
3. The memory offer uses the larger of the two single-role peaks, while the
   PyTorch allocator fraction accounts for virtual address reservations held by
   sleeping pools.

### Role transitions

Before switching roles, drain all step tickets and release active slots and
media artifacts:

* `prepare_profile` validates the target profile without moving memory.
* `reconfigure_profile` fences outgoing components once inside the idle
  transition, releases outgoing graph executables and physical pages, remaps
  incoming pools at their captured virtual addresses, restores static buffers,
  and uploads executables. With `KEEL_LAZY_GRAPH_RELOAD=1` (default), incoming
  mappings overlap async static restores on the copy stream behind one
  completion fence, and individual graph executables instantiate lazily on first
  replay with Gloo TP agreement. Graph-bound static greedy banned-token
  bitmasks live inside the `decode_static` VMM pool so they offload and reload
  with the Decode role while global banned-bitmask caches stay CPU-only.
* **CUDA Graph reload resilience and TP-safe LRU eviction**:
  `RoleVmmManager.ensure_replay_ready()` coordinates lazy executable
  instantiation and upload across TP ranks with 3-state Gloo voting (`READY`,
  `RETRYABLE_OOM` for `cudaErrorMemoryAllocation` on `cudaGraphInstantiate` /
  `cudaGraphUpload`, or `FATAL`), rolling back partial reloads across all ranks
  on any failure. On pre-launch retryable OOM, ranks verify identical LRU
  candidate counts and deterministic key-order digests over Gloo before
  evicting up to 8 cold retired `cudaGraphExec_t` executables whose per-graph
  GPU replay completion event (`record_replay_event` / `is_replay_complete`) is
  proven finished on every rank (without a device-wide synchronize, excluding
  active/paired graphs), then retry reload once. If memory remains exhausted,
  all ranks raise `GraphReloadOomError` unanimously so callers fall back to
  eager execution before mutating step state.
* **Capture cleanup voting and VRAM headroom**: TP capture agreement
  (`tp_phase`) is decoupled from VMM availability; warmup and capture failures
  drain capture and auxiliary CUDA streams before resetting slabs or restoring
  snapshots, escalating unrecoverable stream cleanup failures as
  `CaptureCleanupError` while preserving primary exceptions and recording
  secondary cleanup failures in structured diagnostics. Stage-2 Prefill startup
  precapture and lazy runtime capture enforce a TP-agreed 4 GiB free VRAM
  headroom check (`STAGE2_CAPTURE_MIN_FREE_BYTES`; 10 GiB for whole-trunk
  Prefill graphs).
* Graph coverage checks visit every reachable bucket once and reject uncovered
  request counts. A failed apply rolls back on all TP ranks; an uncertain unmap
  or failed rollback invalidates the session.
* Rank 0 logs resident, sleeping, and host backup bytes per VMM tag. Host RAM
  must accommodate static buffers and immutable vision weights. The vision
  embedding budget reserves 4 GiB headroom (5 GiB with lazy graph reload) using
  the minimum free memory across ranks.
* Leave `NCCL_GRAPH_REGISTER` unset or `0` on TP workers so graph registration
  cannot pin remappable VMM pages. TP ranks use the CPU Gloo process group to
  agree on capture outcomes, reload votes, LRU evictions, and vision
  reservations.

### Segmented GPU KV bindings

A segmented CUDA VMM KV binding reserves the complete `backing_extent` virtual
address range up front while mapping base and extension allocations separately:

* For `N` planes, supply `N` base FDs in plane order, followed by `N` extension
  FDs only when `segmented.ext_initially_mapped` is true. Each FD exports an
  allocation of exactly `base_len` or `ext_len` bytes mapped at handle offset
  zero. `base_alloc_len` and `ext_alloc_len` are sums across planes; tensor
  views span `total_slots` throughout.
* Before shrinking, drain step tickets and release any slots referencing pages
  in the suffix (`>= base_slots`).
* Issue `std.kv_extent_unmap` or `std.kv_extent_map` per region and rank with
  `region_id`, `region_gen`, `rank`, and `mapping_gen`. `std.kv_extent_map` maps
  one plane per call (`plane_index`, `ext_len` as `ext_alloc_len`, one extension
  FD; single-plane regions default to index `0`). Pages in the expanded range
  stay inaccessible until `ext_mapped=true` is reported for every region and
  rank. One `std.kv_extent_unmap` without FDs releases all mapped extensions,
  including partial expansions. Profile readiness and captured graph addresses
  remain unchanged across extent transitions.

## CPU validation with the dummy engine

The `dummy` model implementation accepts `--config-json` flags `variable_pages`,
`variable_frontier`, `reusable_frontier`, `state_only`, and `arena_bytes`:

* Its host arena uses 8-byte alignment. Each page stores an 8-byte rolling hash
  per token (`slot_bytes >= 8 * page_tokens`), and each snapshot stores the
  cursor and hash in 16 bytes. A `state_only` engine advertises a single
  independent request state kind.
* Exercise TP write agreement, forks, and wire codecs with
  `tests/keel/runtime/test_coordinator.py` and `tests/keel/ipc/test_codec.py`,
  and request-state isolation on a synthetic CPU DeepSeek configuration with
  `tests/keel/models/deepseek_v41/test_assembly.py` (installed from
  `engines/vllm/tests/`).

## Related documentation

* [vLLM Worker Runtime](vllm-runtime.md)
* [DeepSeek-V4.1 Hopper Engine](deepseek-v41-engine.md)
* [DeepSeek-V4.1 Structured Decoding](deepseek-v41-constraints.md)
* [KV Cache Architecture](../architecture/kv-cache.md)
* [Elastic Prefill and Decode](../design/elastic-prefill-decode.md)
* [Elastic Controls Specification](../../crates/keel-engine-protocol/ELASTIC.md)
