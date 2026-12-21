# Low-Jitter Rust Runtime, Physical DMA Fencing & Deterministic Verification

Systems infrastructure often looks ordinary in an architecture diagram—an
event loop, a thread pool, an RPC library, a transport layer, a failure
handler, and a simulator. Under sustained multi-node serving load, however,
those layers determine whether p99 inter-token latency stays flat and whether
a single crashed worker or stalled RDMA rail corrupts cluster memory.

Keel builds its control and data planes on purpose-built Rust crates designed
specifically for **bounded tail jitter**, **zero-corruption DMA safety**, and
**deterministic CPU verification**.

## 1. Anti-jitter runtime & scheduling foundation

- **Explicit-core event loops ([`keel-runtime`](../components/runtime.md))**:
  - Dedicated epoll loops with explicit CPU affinity (`ExclusiveCore` reserves
    SMT sibling hyperthreads away from hot control loops) and adaptive
    bounded idle spin (default 50 µs cap).
  - **Sharded 1 µs timer wheel**: Eight 64-slot levels redistribute crowded
    buckets in bounded slices across rounds so massive deadline expirations
    never stall I/O or task dispatch.
  - **Anti-blocking & bounded recycle discipline**: `assert_may_block` panics
    in debug builds and records call-site violations in release builds; remote
    task-block recycling is capped per size class per round (at most 3,328
    blocks) so bursty completions never spike loop latency; normal tasks are
    guaranteed a turn after at most 32 high-priority dispatches.
- **Unified CPU permit pool ([`keel-multithread`](../components/thread-pool.md))**:
  - Tokenization (`preprocess`), media decoding (`media`), SSE output parsing
    (`stream`), and **external compiler subprocesses** (`ExternalPermit`) share
    one local compute ceiling.
  - On Decode nodes, `stream` gets **weight 4 and 1 reserved worker** when
    `N > 1`, ensuring a burst of 128K prompt tokenizations or XGrammar compiles
    never starves live SSE token delivery.
  - Supports `GroupOrder::Service { stretch }` (fairness with advance batch
    service estimation) and cooperative `keel_multithread::blocking` permit
    yielding around unavoidable waits.
- **Anti-jitter control messaging ([`keel-link`](../components/link.md))**:
  - Zero-copy in-process typed delivery and uniform UDS/TCP framing with
    separate `Urgent` and `Normal` wire queues and item-credit stream flow
    control.
  - **Backpressure-safe heartbeat peeking**: When buffered receive pressure
    pauses application reads, per-connection timers still peek and drain up to
    8 leading Ping/Pong frames so temporary consumer backpressure is never
    misdiagnosed as a dead node.
- **Anti-jitter RDMA & CUDA data plane ([`keel-transport`](../components/transport.md))**:
  - **Adaptive THP & parallel population**: Bounds `MADV_HUGEPAGE` to free
    order-9+ buddy memory when kernel `transparent_hugepage/defrag` is
    synchronous, populates pages in parallel (`MADV_POPULATE_WRITE`), and
    pipelines RDMA registration with CUDA pinning to minimize kernel
    `mm->mmap_lock` stalls.
  - **Multi-rail RDMA resilience**: Transactional parallel registration across
    NIC ports, up to 64 work requests per doorbell, and **25 ms slow-rail
    detour** (routing new chunks to responsive sibling rails without waiting
    for the full 10 s CQ stall timeout).
  - **Compute-friendly GPU copies**: Smartly switches between
    `cuMemcpyBatchAsync` (when coalesced extents `<= 8` or `<= 16` above
    `128 KiB` average) and custom scatter/gather kernels, and caps background
    CUDA copy kernels at **`CudaConfig::max_ctas = 20`** so background KV
    transfers cannot preempt active compute SMs.

## 2. Physical DMA fencing & 3-tier single-replica self-healing

A classic distributed serving hazard is treating a **logical cancellation or
RPC timeout** as permission to recycle physical GPU/host KV slots. With
one-sided RDMA and async CUDA DMA, an in-flight write from a stalled peer can
silently corrupt the next request allocated into that slot.

Keel enforces strict memory-safety invariants in
[Fault tolerance](../architecture/fault-tolerance.md):

- **Timeouts never authorize memory reuse**: Once a remote transfer or write
  is exposed on the wire, physical slots stay reserved until an explicit
  matching receipt, QP destruction fence, or trusted `TransportFenceProvider`
  confirmation arrives. Uncertain DMA completions **quarantine** the affected
  region (`Region::is_quarantined`, sticky `Fabric::dma_unconfirmed()`). With
  `exit_on_kv_loss`, a fenced agent exits immediately without blocking on rail
  teardown so the OS atomically reaps RDMA QPs and GPU contexts.
- **Three-tier single-replica self-healing** (preserving sibling replicas,
  Host KV, Host Frontier arenas, and L3 storage on the same machine):
  - **Tier 1 — Hot Reattach (`preserve_kv_v1`)**: When `KvPool::safe_to_rebind`
    confirms zero quarantined regions or unconfirmed DMA, fences the crashed
    engine process group, waits up to 5 s for `KvMover` quiescence, respawns
    the engine into the **retained GPU KV workspace**, increments
    `replica_epoch`, and performs an explicit `REPLICA_REATTACHED` handshake.
  - **Tier 2 — Isolated Cold Rebuild**: If GPU memory is quarantined or Tier 1
    exhausts retries, cancels only that replica's workspace loads, verifies
    every CUDA/RDMA release probe (`released_probe()`), emits partial
    `REPLICA_REGIONS_INVALIDATED`, and rebuilds fresh GPU regions without
    touching sibling replicas or host tiers.
  - **Tier 3 — Circuit Breaker, Hardware Fault Isolation & Split-Brain Guard**:
    Sliding-window circuit breaker (`3 failures / 600 s`) plus instant terminal
    quarantine on hardware fault signatures (`CUDA_ERROR_ECC_UNCORRECTABLE`,
    `Xid`, `NVLink`, `CUDA_ERROR_NO_DEVICE`). `ClusterState::apply_heartbeat`
    rejects bare heartbeats claiming a newer `replica_epoch` until
    `REPLICA_REATTACHED` commits it, preventing split-brain routing.
- **Poison-pill guard (`replica_crash_poison_guard`)**: Tracks per-request
  `replica_crash_retries` (default 1). Pre-token requests transparently fail
  over onto a healthy replica after one crash, but if the **same request**
  crashes a second replica it is aborted immediately—preventing a single
  pathological input from domino-crashing the entire fleet.

## 3. Deterministic QoS simulation & live Router fault replay (`keel-sim`)

Rather than maintaining a toy simulator that drifts from production scheduling,
[`keel-sim`](../components/simulation.md) runs the **exact production crates**
purely on CPU:

- **Shared QoS kernel**: `Scenario::run` executes the exact production
  `keel-qos` rolling cost model (0.5-power fluid sharing, piecewise
  `prefill_steps` slope, online EMA calibration), bidirectional 32K context
  regime isolation, and alternating-path bipartite Decode matcher
  (`match_claims`, which shifts short requests so long-context requests can
  claim scarce fitting slots) in virtual microseconds.
- **Live Router state-machine replay (`replay::run`)**: Drives a real
  `keel-router` instance with synthetic completions while injecting
  pre-dispatch cancellations, Prefill node loss, and tight KV page pools—
  verifying that every physical lease, pin, and cancellation fence drains back
  to zero before code ever runs on a GPU cluster.
- **Single-source cross-language IPC contract**: One canonical schema
  ([`core_v1.json`](../../crates/keel-engine-protocol/schema/core_v1.json))
  generates Rust constants, the C11 ABI header, and Python constants for both
  the zero-patch SDK (`python/`) and the vLLM overlay (`engines/vllm/`),
  enforced in CI and verified via SHA-256 handshake before any FD exchange.

## Related code & documentation

- [Runtime](../components/runtime.md) · [Thread pool](../components/thread-pool.md) · [Link](../components/link.md) · [Transport](../components/transport.md)
- [Fault tolerance](../architecture/fault-tolerance.md) · [QoS policy composition](../components/qos.md) · [Offline simulation & replay](../components/simulation.md)
- [`crates/keel-runtime/src/`](../../crates/keel-runtime/src/) · [`crates/keel-multithread/src/`](../../crates/keel-multithread/src/) · [`crates/keel-transport/src/`](../../crates/keel-transport/src/) · [`crates/keel-sim/src/`](../../crates/keel-sim/src/)
