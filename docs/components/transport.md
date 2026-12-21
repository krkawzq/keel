# Transport

`keel-transport` moves byte streams between registered host memory, device
memory and files. A [Fabric](../../crates/keel-transport/src/fabric.rs)
owns the registrations, backend workers and completion queues. The caller
defines the byte geometry and when the contents can be reused. The fabric
selects a route and pipelines the work. The engine uses the adapter’s
[packing descriptors](../development/adding-a-model.md#describe-physical-kv-packing)
to generate region extents for partial KV pages.

## Describe a transfer

A `Region` identifies a local registration or a slice of it. A
[`Loc`](../../crates/keel-transport/src/loc.rs) describes a window into the
logical byte stream of one region. It can concatenate contiguous spans,
explicit extents and strided pages. For page number `i`, a piece reads
`len` bytes at `base + i * stride`. A list preserves its supplied order.
A range generates consecutive page numbers.

For example, this batch fills the first 8 KiB of a host region and then
copies two 4 KiB pages in reverse order.

```rust
use keel_transport::{Batch, Fabric, FabricConfig, HostOpts, Loc, Op, Transfer};

fn copy_pages() -> keel_transport::Result<()> {
    let fabric = Fabric::new(FabricConfig::default())?;
    let src = fabric.alloc_host(8192, HostOpts::default())?;
    let dst = fabric.alloc_host(8192, HostOpts::default())?;
    let mut batch = Batch::default();
    let fill = batch.push(Op::moves(vec![
        Transfer::fill(7, Loc::span(&src, 0, 8192)),
    ]));
    let copy = Transfer::new(
        Loc::pages(&src, 0, 4096, 4096, vec![1, 0]),
        Loc::span(&dst, 0, 8192),
    );
    batch.push(Op::moves(vec![copy]).after(&[fill]));
    let done = fabric.submit(batch, Default::default()).wait();
    assert!(done.is_ok(), "{:?}", done.failed);
    Ok(())
}
```

A transfer needs at least one destination. Each destination must have the
same logical length as the source. `Transfer::inline` accepts up to 1 MiB.
`Transfer::fanout` delivers the same stream to several destinations.
The planner checks range bounds and rejects overlapping ends it can
identify within one transfer. Avoid aliasing through independent
registrations and order conflicting transfers explicitly.

Within one process, CPU copy and fill workers coordinate access to shared
virtual addresses, including loopback peers. Locks cover individual pieces
of a transfer. Concurrent operations still have unspecified order and a
reader can observe a mix of completed pieces. Use explicit dependencies for
a consistent snapshot. The locks cannot coordinate separate mappings of a
memfd, independent processes, direct pointer access or DMA.

## Register and share memory

- **Host.** Use `alloc_host` or `alloc_host_batch` for fabric-owned memory.
  Keel applies `MADV_DONTFORK` to private anonymous mappings before pinning
  so that launching or replacing a helper cannot copy the pinned pages.
  Allocation fails if the kernel rejects this advice. A forked child must
  not access these addresses, including in pre-exec callbacks. Keel leaves
  the fork policy of shared memfds and caller-owned memory unchanged.
  Large host allocations apply adaptive Transparent Huge Pages (bounding
  `MADV_HUGEPAGE` to free order-9+ buddy memory when `transparent_hugepage/defrag`
  is synchronous). Unbound mappings use the smallest remaining NUMA-node
  budget because first touch can concentrate pages on a single node.
  Bound mappings draw only on the selected node. Large batches populate pages in parallel (`MADV_POPULATE_WRITE`), and
  pipeline RDMA registration with CUDA host pinning to limit
  `mm->mmap_lock` contention. When CUDA pinning substitutes for `mlock`,
  failed registration falls back to chunked locking. A failed batch releases
  registrations before unmapping their backing memory. When importing a shareable host
  allocation on the same machine, pass the file descriptor from `share_host`
  to `import_host`.

  Batches of at least 64 MiB check for an active CUDA context after the
  first region's page population. This lets workspace binding open the
  context concurrently. With unlimited memlock and at least 1 GiB of
  locked memory outside the THP advice budget, an active CUDA registration
  path replaces explicit locking. `transport.host_batch` reports the decision,
  total elapsed time and cumulative population, lock, multi-rail registration
  and CUDA registration times. The last three can overlap with other work.
- **Device.** Register a live allocation on its owning GPU. For local
  interprocess sharing, use `share_device` and `import_device` with a
  compatible CUDA IPC mapping. Keel sets close-on-exec on exported VMM
  descriptors before returning them to the caller.
- **External allocations.** The unsafe `register_host` and `register_device`
  calls require the caller to keep the underlying memory valid. An `Owner`
  can retain that allocation. `Batch::hold` keeps additional resources,
  such as a page reservation, alive through completion.
- **Files.** `open_file` opens a read-write file region and can extend a short
  file. By default (`FileOpts::direct = true`) it opens with `O_DIRECT` and
  requires a power-of-two alignment from 512 bytes through the staging chunk
  size (`StagingConfig::chunk_bytes`, 8 MiB by default); `FileOpts::align`
  defaults to 4 KiB when `direct` is true. Setting `FileOpts::direct = false`
  opens a buffered file with alignment down to 1 byte (default 1 byte). File transfers use `io_uring` when
  available and synchronous I/O otherwise. Both paths split large ranges
  into aligned requests of at most 1 GiB so each completion fits a signed
  32-bit byte count. Buffered transfers request
  writeback after writes and advise eviction of the covering page range
  after reads. These hints do not guarantee eviction or durability.
  With `FileOpts::ephemeral` and `create` enabled, the parent directory must
  support Linux `O_TMPFILE`. The basename serves only as a diagnostic label.
  The anonymous inode uses mode 0600 and cannot be linked into the namespace.
  Direct and buffered I/O use the same file lifetime. A file release probe
  tracks the backing across region views and transfers without pinning it.
  Files must fit signed 64-bit offsets. Preallocation errors propagate,
  including quota and space exhaustion. Filesystems without `fallocate`
  support use sparse extension and can run out of space during writes.

`Fabric::register_device_segmented` accepts absolute mapped ranges within
a single VA reservation. The caller must split descriptors at every CUDA
allocation boundary. CUDA validates each mapped endpoint. RDMA registers
base and extension lists separately and exports partial metadata for all
active segments. The expanded view retains the base registration. These views share a
quarantine flag because they cover the same physical memory. They retain
independent IDs and release receipts. A quarantined base cannot be expanded. Before
unmapping a tail, fence transfers and verify the expanded registration's
release probe. Each publication has a fresh view ID. Revocation and
key replacement preserve other regions on the same peer.

Each NIC has a protection domain. Keel registers each mapped allocation
on all active ports in parallel. Registration is transactional across ports.
Successful registrations roll back if any port fails.

`RegionDesc.segment_breaks` lists sorted byte offsets from the view start.
RDMA splits coalesced pieces at the union of local and remote boundaries.
Offsets describe registration boundaries. The allocator must also keep
unmapped slots out of transfer plans.

For peer access, the owner exports a `RegionDesc`. The requester connects
to a `Peer` (using `Fabric::connect` or `Fabric::connect_timeout` for an
explicit dial/handshake bound) and calls `Fabric::import` with that peer and
descriptor. Concurrent dials to the same `PeerAddr` share one single-flight
handshake. Region IDs start at a randomized process-specific offset so
that reusing an address after restart does not restart the same ID sequence.
The timeout covers dialing and the hello reply. Use `Fabric::import_timeout`
to cap resolution by the remaining caller budget. `Fabric::control_timeout`
bounds each request. A resolve that times out after transmission gives the
connection one control timeout to demonstrate progress. A valid matching
or newer resolve reply clears suspicion without reviving an expired import.
Further misses cannot extend the grace period. Both peers
attach a logical rail map during hello. A bounded per-connection worker
handles incoming queue setup and the preparation of outgoing RDMA
`RemoteCopy` descriptors. This keeps native setup off the control reader
and the submitting thread. Cancellation, deadline expiry and disconnect
can withdraw an unsent copy under the same lock the writer uses to start it.
Withdrawal sends neither the copy nor a cancellation frame. Once the writer
exposes a remote request, require a valid terminal receipt or quarantine
its buffers. This applies even if both ends belong to the executing peer.
Cancellation after exposure starts one bounded drain interval. A reply for a closed connection or an invalid failure index
cannot attest retirement. Keep the exported registration alive while a peer can
use it. The fabric checks the descriptor's owner against the peer name.

The [managed launcher](node.md#managed-sessions-and-maintenance) uses
`NodeAgent::with_assignment_transport` to release its dedicated fabric
between assignments. Peers must reconnect and import fresh descriptors
because a virtual address can be reused with different RDMA keys.
An embedded agent sharing a fabric leaves peers connected. An embedder
using `with_dedicated_transport` alone disconnects peers while keeping
its listeners and registration backends.

For a Unix peer, `export_local` lets the owner execute a `RemoteCopy` against
its own device memory without exporting a device address over the network.
The requesting process supplies shareable host staging memory for its end
of the transfer. The peer maps that memory for the duration of the batch.

For a recyclable host arena, `export_guarded` exposes a fresh registration
as a read-only source for `RemoteCopy`. Use `Loc::guarded_span` with the
arena epoch and generation. The owner's guard atomically validates and pins
the requested byte range. Returning `None` indicates a stale span
(`StaleRead`). The pin lasts until access ends. Plain exports of the same
registration or its slices are incompatible with guarded access.

### Observing local release

`Region::released_probe()` returns a non-owning check shared by all slices.
A positive result means that the transport has dropped its local mapping
and owner references after successful deregistration. A failed RDMA
deregistration retires the rail with `transport.rail_retired`, retains the
backing for the process lifetime and leaves the probe false. The same
retention rule covers rollback of partially registered allocations.
For a device registration owned directly by a Keel `DeviceBuffer` or
`IpcMapping`, the probe also waits for the last CUDA owner. All cached
imports of a mapping share its release receipt. The driver must confirm
device free, legacy IPC close or both VMM unmap and address release.
A failed unmap leaves the address reserved. A CUDA teardown error keeps
the probe false across retries and emits `transport.cuda_release_failed`
when checked. Other caller-owned memory needs its own release proof.
Keep separate proof of remote I/O completion for lease and page reuse.

## Order work and bound admission

| [Operation](../../crates/keel-transport/src/batch.rs) | Execution rule |
| --- | --- |
| `Move` | The submitting fabric copies locally or issues one-sided reads or writes. When the source and any destination are remote memory, the submitting fabric relays each chunk through a staging slot and retains it until every fanout write completes. |
| `RemoteCopy` | The named peer executes the transfers. Each needs an endpoint on that peer. Use this for a remote file or guarded source. |
| `Notify` | Completes after the peer queues the payload. `notify_after_all` adds dependencies on every earlier operation. |

`Op::after` names earlier operation indices. `SubmitOpts::after` names tickets
from the same fabric. A failed prerequisite skips dependent work. Independent
operations may overlap and may succeed when a sibling fails.

[FabricLimits](../../crates/keel-transport/src/admission.rs) accounts for
a batch's full logical cost before dispatch, including a separate byte charge
for each fan-out destination. It also bounds concurrent chunks, peer control
queues, connections and notifications. `background_percent` caps the share
of batches, destinations and bytes that `Background` batches may hold
together, so write-back cannot exhaust the budget of demand loads. It
applies to a peer's `RemoteCopy` at the priority the sender chose. The
default of 100 shares everything. Node fabrics cap background work at 75%
of each limit, rounded down with a minimum of one unit. `Normal` and
`Expedited` work may use the entire remaining budget. The share governs
admission only. Queue limits and bandwidth scheduling remain independent.
See [admission rejection metrics](../reference/metrics.md#physical-pools-cache_pools).
`submit` returns a ticket even on
admission failure. `try_submit` returns admission errors directly. A rejected
`try_submit` produces no completion or wakeup. Both APIs can still report
transfer validation errors on an accepted ticket.

## Route and pipeline

The [planner](../../crates/keel-transport/src/xfer.rs) splits streams into
chunks. A chunk can read the source separately for each destination, read
once into staging, or relay through one destination GPU. Staging slots stay
occupied until every dependent copy finishes. Failure before fan-out affects
the entire transfer. Failure on a final independent path affects that
destination.

| Path | Execution |
| --- | --- |
| Host to host | CPU copy workers grouped by NUMA node. |
| Host to file | Direct I/O for suitable aligned memory, otherwise a staging buffer. |
| GPU to GPU | Direct access on one GPU or across accessible peers, otherwise host staging. |
| GPU to host | Direct copies for registered pinned memory after coalescing contiguous physical extents when the coalesced count is at most 8 ranges (regardless of extent length) or, for 9 through 16 ranges, when the average extent meets `direct_min_extent` (default `128 KiB`; `pinned_direct_min_extent`, default `0`, inherits `direct_min_extent` unless explicitly lowered), within the 16-copy engine cap. Unregistered, multi-layer (>16 extents), scattered multi-page, or >8-range sub-threshold host memory uses host staging and scatter/gather kernels. Set `KEEL_CUDA_DISABLE_MEMCPY_BATCH=1` to force individual `cuMemcpyAsync` calls instead of `cuMemcpyBatchAsync`. |
| Network to host or registered GPU | One-sided transfers striped across available rails. A registered device uses its own mapping in either direction. Optional unregistered local devices use host staging. |

A remote device used directly by `Move` requires a network peer and a
GPUDirect registration. Use `Fabric::register_device_rdma` to require it
at registration time. Ordinary `register_device` permits local staging if
network registration fails. A local CUDA IPC handle and a network registration
serve different scopes. Use `probe_imported_vram` when checking whether a
device mapping can also be registered for network access.

### Network connections and recovery

[keel-rdma](../../crates/keel-rdma/src/lib.rs) provides one-sided reads
and writes via reliable connected (RC) queue pairs. Each direction on
each rail of a control connection has its own QP and completion queue.
The transport control protocol uses version 2. Peers exchange rail names,
link layers and GPU locality during hello. A resolve or sender descriptor
carries a sorted list of address, length and remote key tuples per rail.
The first transfer exchanges QP addresses through an asynchronous
`OpenRail` / `RailReady` request with a five-second timeout. The initiator
matches the port name first, then a compatible port by index.

A rail worker owns posting and completion polling. It retains the local
registration through the step gate, including any staging slot. It batches
up to 64 work requests per doorbell with 512 outstanding per queue.
Each signaled completion must match the next expected token and opcode.
The last read in a chain fences prior reads. A subsequent write chain
fences the outstanding read before its first write. Each queued job is
bound to its QP generation. Before posting another window, the worker
checks for revocation and cancellation. It discards unposted work and
waits for the submitted prefix's own completion or a QP destruction fence. Ten seconds without CQ progress triggers the same failure path as a
post or completion error. A failure can leave a prefix in the destination.
Only the caller can decide whether a transfer may be retried.

One chunk drives a new peer queue until the first successful transfer.
With multiple in-flight slots, a warm peer leaves at least one slot for
other peers. The worker selects the oldest runnable peer head at each
priority. After 25 ms without progress, new submissions prefer a responsive
sibling rail with a successful transfer. Already assigned chunks stay on
their original generation.

A failure retires the affected queue generation. The next eligible request
may probe a new QP after a randomized delay of 2.5 to 5 seconds. Consecutive
failures double the window up to 20 to 40 seconds. A successful transfer
resets the delay. Inspect `failures` and `retry_after_ms` on
`transport.rail_failed` and look for `transport.rail_repair` after recovery.

If a write may have reached the provider and its completion is lost, the
ticket reports unconfirmed DMA and the control connection closes. This
covers other outstanding writes on that generation. Local QP destruction
allows local release while the remote lease still requires a fence.
If QP destruction cannot confirm local DMA retirement,
the rail stops accepting work and the affected memory remains quarantined.
The connection closes before a peer can receive a misleading copy
acknowledgement. `Ticket::dma_unconfirmed()` preserves this condition
independently of error classification, including on staged paths. Guard
pins for affected work remain held. A failed native fence sets the sticky
`Fabric::dma_unconfirmed()` and `net.dma_unconfirmed` signals, rejects
new submissions and prevents the KV mover from reporting reusable slots.
Remote reuse still requires the higher-level lease and I/O fence.

The default [staging configuration](../../crates/keel-transport/src/config.rs)
uses 8 MiB chunks, 512 MiB per host NUMA node and 64 MiB per GPU. Chunk
size must be a power of two from 64 KiB to 64 MiB. At fixed memory capacity,
larger chunks reduce the number of concurrent staged transfers.
`CudaConfig::max_ctas` defaults to `20` (configurable; `0` uses one block per
SM) to bound SM preemption of concurrent compute kernels during background
scatter, gather and NVLink fanout.

Resources prioritize `Expedited`, then `Normal`, then `Background`. Only
background work uses the [bandwidth limiters](../../crates/keel-transport/src/qos.rs).
Rates apply per NUMA copy group, block device, GPU direction or network rail
in bytes per second. A large step can spend more than its current allowance
and delay the next one. This policy cannot preempt work already in flight.
[Chunked streaming prefix restores](engine.md#chunked-streaming-prefix-restore)
submit large cold prefix loads in bounded `Normal` waves (demoted to
`Background` while Decode is active) so `Expedited` short gathers and P/D
handoffs preempt bulk restores and `QosConfig` limiters can cap cold restore
bandwidth.

## CUDA ordering

The default crate features include `cuda` and `rdma`. The fabric enables the
CUDA configuration by default and leaves RDMA and incoming control listeners
disabled. The CUDA driver loads dynamically. Native RDMA links to system libibverbs. Inspect `Fabric::capabilities` on
the target host before relying on a particular path.

[keel-cuda](../../crates/keel-cuda/src/lib.rs) uses device primary contexts,
streams and events. Its [build script](../../crates/keel-cuda/build.rs) can
embed paged scatter and gather kernels as PTX and cubins. Without `nvcc`, or
with `KEEL_CUDA_NO_KERNELS` set, a build can succeed without these images.
Check kernel availability separately from driver discovery.

`DeviceBuffer::write` waits for the default stream before returning. A
pageable host write can otherwise return after staging, ahead of GPU
visibility to the NIC. Asynchronous producers retain stream dependencies.

1. To order a transfer after a producer, pass `GpuWait::Stream` or
   `GpuWait::Event` in `SubmitOpts::gpu_after`. An operation can override
   this wait. Submission snapshots the stream position or event record.
2. For a consumer stream, `try_enqueue_wait` returns false while GPU work
   remains to be enqueued. Once ready, it inserts stream waits or returns
   immediately for finished work. `enqueue_wait` can block the caller.
3. Check the ticket's completion before publishing results. The
   `Enqueued` state only describes GPU ordering. A staged path can still
   have host work pending. GPUDirect work counts as enqueued only after
   the network request finishes.

## Completion and failure

A [ticket](../../crates/keel-transport/src/completion.rs) supports `try_get`,
`wait`, `wait_timeout` and `wait_async`. Event loops can use a dedicated
`Notifier` or watch `completion_fd` and call `drain_completions`. Retrieving
a result through the ticket removes it from the pending completion queue.
The ticket retains the result. Peer notifications use a separate queue.

The shared completion descriptor signals the transition to a nonempty queue.
Drain the queue on a wakeup. Dedicated notifiers still signal each ticket.
A [custom KV operation](../architecture/kv-cache.md#planning-and-executing-copies)
can share this wakeup path. Its completion handle calls `Notifier::signal`
after publishing its result. Clear the notifier before polling the tickets
so a concurrent completion can re-arm it.
Async waiters run after publication releases the batch from drain accounting.
When a transport worker releases the final fabric handle, a separate thread
drains outstanding work so the worker can keep making progress.

`Completion.status` is `Ok`, `Partial`, `Failed`, `Cancelled` or `TimedOut`.
Inspect `failed` by operation, transfer and optional destination index.
Successful writes survive a partial failure. A cache migration must wait for
all required writes before changing [page ownership](pages.md).

A local wait timeout leaves the ticket live. Cancellation and submission
deadlines stop work that has yet to start. Waiting for a staging slot respects
both cancellation and deadlines at every priority, including when an
unrelated transfer holds the last slot. In-flight access must drain.
If a peer acknowledgement is lost after a remote copy starts, the fabric
can quarantine an exposed registration and all its slices. Check
`Region::is_quarantined`, replace the affected memory and keep the original
backing protected until peer access has ceased.

## Diagnose a slow transfer

Start with [fabric metrics](../../crates/keel-transport/src/metrics.rs).
Use differences between snapshots for cumulative counters.

| Signal | Interpretation |
| --- | --- |
| `admission.rejected` and `inflight.*` | Compare the reserved logical cost with the configured limits. |
| `path.<path>.<priority>.queue_seconds` | Time spent waiting before individual hops start. A single logical transfer can contribute many hops. |
| `qos.<class>.<resource>.wait_seconds` | Time spent waiting for background bandwidth allowance. |
| `resource.<path>.<resource>.utilization` | Fraction of the fabric's lifetime with at least one step active on that resource. |

`path_estimates()` reports aggregate bandwidth while large steps are active
and the running time of small steps. End-to-end latency also includes queue
time, dependencies and the other hops in the route. Check
`ThreadConfig.cpus` and `Capabilities::unavailable` for NUMA placement
fallbacks before attributing a slowdown to the device.

See the [dependency tests](../../crates/keel-transport/tests/deps.rs),
[guarded access tests](../../crates/keel-transport/tests/guarded.rs) and
[network tests](../../crates/keel-transport/tests/net.rs) for examples.
Loopback exercises control and completion behavior. Validating direct GPU
and network paths requires the corresponding devices and drivers.

## Serving telemetry

The [process sampler](runtime.md#process-telemetry) exports fabric totals
without resource names or path strings. Inspect
`keel_transport_inflight_batches`, `keel_transport_inflight_destinations`,
`keel_transport_inflight_bytes` and `keel_transport_admission_rejected_total`
for submission pressure. Throughput counters such as
`keel_transport_net_read_bytes_total`, `keel_transport_file_write_bytes_total`
and `keel_transport_cuda_h2d_bytes_total` measure physical work. Staged
copies can contribute to multiple counters.

A `transport.batch_failed` record contains the process-local ticket, fabric,
outcome, failure count and first failed operation, transfer and error class.
Cancelled batches use debug level. Callers that optionally fetch remote host
memory (such as the shared tokenization chunk cache) inspect
`Peer::has_data_path()` before issuing remote copies so TCP control-only peers
without negotiated RDMA rails fall back locally instead of emitting repeated
`unsupported` batch failures. A `transport.rail_retired` error reports
an RDMA release failure. Check `keel_transport_quarantined_slots_total` and
`keel_transport_quarantined_regions_total` for subsequent capacity loss.

The page directory reports `kv.ticket_failed` when a load or migration
cannot commit. Its directory-local ticket belongs to a separate namespace
from the transport ticket. `ownership_changed` indicates that even a
successful copy could not publish all targets. `copy_not_confirmed`
includes failed or abandoned transfers. `kv.region_lost` reports affected
copies, removed pages and broken leases after directory repair.
