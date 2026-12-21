# Unified Prefix Tree, Multi-Tier LRU Chain & Resource Attachment

Conventional LLM caches treat KV reuse as a flat map from token hashes to
fixed GPU blocks. That breaks down as soon as you introduce:

- **Hybrid model state** (full-page attention KV alongside sliding-window SWA
  history, sparse indexer tables, compressor residuals, or partial-page tails),
- **Multi-tier storage** (GPU workspaces spilling to node-local DRAM, shared
  host DRAM, and L3 storage without deadlock or write amplification), or
- **Multiple cache semantics** (physical GPU residency vs. tenant-scoped
  accounting and billing history).

Keel addresses all three through one core abstraction in
[`keel-pages`](../../crates/keel-pages/src/lib.rs): a **compressed
prefix/request tree** that mounts heterogeneous physical resources and typed
metadata columns onto the same tree topology and recency orders.

## 1. The core abstraction: mounting heterogeneous resources on one tree

Keel separates **prefix topology** from **attached resources**:

- **Physical directory (`Directory`)**: Compresses page runs into tree segments
  and mounts up to **64 distinct `KindId` components** onto the same prefix
  tree, each with explicit coverage and storage semantics:
  - `EveryPage` (e.g., `mla_latent`, `index_k`): required across the full
    prefix chain; supports both fixed slots and aligned variable-byte arenas.
  - `Boundary`: optional periodic state anchored at specific page ends.
  - `Request`: private per-request state (SWA sliding window, C2 compressor
    residuals, Engram lookback, partial-page tail) that can graduate into a
    reusable checkpoint or frontier group.
- **Generic scoped prefix tree (`topology::PrefixTree<S, C>`)**: Reuses the
  same compressed tree topology with caller-defined scopes `S`, shared aligned
  32-key storage blocks across scopes, dual recency links (per-scope LRU and
  global LRU), and pluggable `MetaAttachment` columns (`Inline<V>` for `Copy`
  values or `MetaColumn<T>` for owned values) without needing physical regions
  or leases.

Every resource—whether a GPU KV page, a byte-arena SWA snapshot, a host
frontier cut, or a logical billing timestamp—inherits exact prefix-closed
splitting, merging, pinning, and bounded reclamation from one data structure.

## 2. Multi-tier acyclic LRU eviction chain & unified KV pool

[`ClusterCache`](../../crates/keel-router/src/cache.rs) maintains one
`Directory` per cache domain and links physical pools into an acyclic eviction
chain rebuilt automatically when nodes join or fail:

```text
Replica GPU Workspace ──▶ Node-local HostPool ──▶ Shared HostPool ──▶ L3 Storage ──▶ Evict leaf
         ▲                         │                     │                │
         └─────────────── demand loads (shared fills & striped pulls) ────┘
```

Key engineering properties that eliminate common multi-tier pitfalls:

- **Bounded LRU-K frequency protection**: During
  [`reclaim`](../../crates/keel-pages/src/directory/evict.rs), cold tail
  segments (`hits == 0`) evict immediately. Reused shared prefixes scan up to
  8 predecessors to find a colder one-off victim and decay their hit credit on
  each rescue, preventing both one-shot scans from thrashing hot system prompts
  and stale historical prefixes from pinning capacity forever.
- **Internal node parking & terminal deadlock breaking**: Evicting an ancestor
  segment parks it rather than severing live descendants. If all terminal-pool
  members become pinned or parked under heavy pressure, reclaim detects the
  deadlock and unregisters an independent, unpinned, reader-free source leaf
  (`pressure_pages_removed`) to restore forward progress.
- **Zero-timer logical idle expiration ([`EvictionPolicy`](../design/kv-eviction-policy.md))**:
  Each physical prefix node stores a single `u64` monotonic timestamp (no timer
  wheels, expiry queues, or background scans). Under pressure, reclaim checks
  idle age before reserving downstream capacity and discards expired unpinned
  leaves in place (`TryDiscard`), eliminating useless DRAM/L3 write-back traffic
  for stale conversations.
- **Unified fixed-slot and byte-arena allocator**:
  - Fixed-slot batches (`>= 16` slots) prefer contiguous fresh runs and sort
    recycled slots in ascending physical order so CUDA/RDMA transfers coalesce
    into minimal contiguous extents.
  - Byte arenas track descriptor quotas and aligned byte ranges independently
    with best-fit allocation, immediate coalescing, and trailing alignment
    reclamation on `commit_span`.
- **Single-canonical-copy replication & shared fills**:
  - Kinds declaring `replicated: true` keep all TP ranks on GPU workspaces but
    materialize only **one canonical copy** (rank 0) in Host, Frontier, and L3
    pools, fanning out across destination TP ranks on load.
  - Concurrent requests needing the same `(PageKey, KindId, workspace)` share
    one in-flight `fill` ticket; `retain_hot_prefix` preserves up to 8 reused
    leading pages as zero-copy read-only workspace backups.
- **Write-back backpressure**: Reclaim shares a per-pool in-flight window
  (`max_inflight_reclaim_moves_per_pool`) with exponential cooldown backoff on
  failed copies, while `keel-transport` caps `Background` transfers at 75% of
  admission limits (`background_percent`) so eviction never starves demand loads.

## 3. Request-level cache management & frontier state for SWA / MSA / Hybrid models

Models with sliding-window attention (SWA), sparse MLA/MSA, or recurrent/hybrid
layers cannot resume from an arbitrary prefix page using only `EveryPage` KV
blocks. Keel models these non-uniform states explicitly on the request tree
(see [KV cache: Restore policy & Host Frontier Groups](../architecture/kv-cache.md#restore-policy)):

- **Model-neutral `ReplayAdapter` + `RestorePolicy`**:
  - Adapters declare up to **32 heterogeneous state groups** (e.g., `early`,
    `late`, `draft`), each with its own history window, alignment, optional
    `restart_tail` (delayed start boundary), and `residual_mask` completeness
    proof (e.g., pending C2 compressor rows at odd cursors).
  - The planner computes the exact legal restore cursor, enforces
    `protected_prefix_end` so replay rows inside cached pages never overwrite
    shared read-only slots, and prevents invalid cross-layout reuse by folding
    the replay contract into the compatibility fingerprint.
- **Host Frontier Groups (`FrontierDirectory`)**:
  - Prompt frontiers (at $P$) and confirmed terminal output frontiers (at $F$,
    captured after output validation and write receipts settle) live exclusively
    in dedicated host arenas (`HostLocal → HostPool`), leaving GPU HBM free for
    active generation—and working even when regular host KV page slots are zero.
  - Frontiers are indexed at full-page anchors intersecting the widest history
    window (up to 4 anchors plus up to 256 rolling token/media witnesses).
    Evicting the last copy of a required full-page anchor cascade-invalidates
    dependent frontiers automatically.
  - Branching inside a partial page uses `FrontierPrivateTail` and
    `SealedPageClone` to copy only the shared valid rows into a private
    writable destination page, gated by `min_frontier_branch_tokens` (default
    512) so short shared chat headers never trigger cross-node transfers.
  - Retention uses frequency-weighted credits (`1/16` for an unused output cut,
    `1/4` on first reuse, `1/2` on repeated reuse), and on CUDA the 128-row
    frontier restore intersects group intervals directly on device with zero
    host header synchronization.

## 4. Instance of the abstraction: decoupling physical KV from billing history

Because `topology::PrefixTree<S, C>` is decoupled from physical storage, Keel
uses the **exact same tree + dual-LRU abstraction** to separate physical KV
residency from logical cache accounting and billing
([`keel-accounting`](../components/accounting.md),
[`keel-billing`](../concepts/prefix-caching.md#physical-isolation-and-logical-accounting)):

- **Why this matters**: In conventional stacks, reporting raw physical GPU hits
  as `cached_tokens` makes billing unpredictable—scaling out, load-balancing a
  returning tenant to a cold replica, or transient GPU pressure causes sudden
  billing spikes even though the user sent the same prefix.
- **How the abstraction solves it**: `HistoryStore` instantiates
  `PrefixTree<Partition, Inline<u64>>` per billing domain with its own
  retention policy and atomic SHA-256 snapshot persistence across maintenance
  restarts. At dispatch, policy composes three independent facts—physical lease
  hit $P$, cluster-best planned hit $B$, and tenant history hit $H$—into
  `physical`, `history`, `physical_and_history`, or `best_and_history`, without
  ever coupling billing identity to physical KV eviction or placement.

## Related code & documentation

- [Page directory](../components/pages.md) · [KV cache architecture](../architecture/kv-cache.md) · [KV eviction policy](../design/kv-eviction-policy.md)
- [Prefix caching & logical accounting](../concepts/prefix-caching.md) · [Logical prefix history](../components/accounting.md)
- [`crates/keel-pages/src/directory/`](../../crates/keel-pages/src/directory/) · [`crates/keel-pages/src/topology/`](../../crates/keel-pages/src/topology/) · [`crates/keel-router/src/cache/`](../../crates/keel-router/src/cache/)
