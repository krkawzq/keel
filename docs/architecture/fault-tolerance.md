# Fault tolerance

Keel tracks the logical request separately from each attempt to execute it. A client can disconnect
while a node is still writing to another replica's memory. The router can return scheduling capacity at
cancellation, but it must keep the affected memory reserved until the corresponding users have stopped.

## Cancellation and memory reuse

A queued request can release queue space, soft pins, and pending image preparation immediately. A
running request can leave a cancellation fence. A fence records which execution or transfer
acknowledgments are outstanding.

| Operation at cancellation | When resources become reusable |
| --- | --- |
| Single replica | The execution ends or the node is fenced. |
| Prefill pushes into decode | The producer's acknowledgment releases the source. The destination needs both the producer to stop writing and the decoder to stop using it. |
| Decode pulls from prefill or host staging | Pull completion releases the source. Decoder termination releases the destination and also settles any remaining source obligation. |
| Prefill offloads to host | The matching offload completion or loss of the node releases the lease and staging grant. |

A failed shared load can wake dependent requests before physical release. The transfer ticket continues
to protect both ends. The [allocation and fence code](../../crates/keel-router/src/router/resources.rs)
implements these rules.

A cancelled replica waiting on a shared prefix keeps the dependency until completion or
the [load deadline](../components/engine.md#opening-a-session). The deadline can end a wait
for a notification. It cannot authorize reuse while a local prefix copy, handoff transfer or
engine operation is still running. A failed load follows the same rule for terminal failure
reports. If cancellation races with a prefill handoff save, the replica waits for the save
ticket and releases the slot once, without publishing a successful handoff.

For example, suppose the decoder acknowledges cancellation first during a push. The router records that
the decoder is done. Returning its pages to the free list immediately could allow a late write from
prefill to corrupt a new request. The router waits for the producer too.

## Node loss and retry boundaries

A Link disconnect, heartbeat deadline, unexpected workload exit, superseded
instance or transport quarantine can trigger retirement. The default
heartbeat timeout is 30 seconds. A replacement joins with a fresh node ID
and fresh region and replica IDs. A late heartbeat cannot reverse a loss.

[Batch retirement](../../crates/keel-router/src/router/retirement.rs)
withdraws all failed instances from placement before making any retry decision.
The router invalidates their KV regions and chunk inventories, drops the
replica and preprocessing registrations, notifies surviving nodes to discard
imports, and repairs eviction chains. A shared pool keeps the surviving
contributors. The router resolves a request spanning several lost participants
once. Repeated reports for the same dead node have no further effect.

If a managed Prefill admission reports a missing mapping or import
failure, the router discards its record of delivered region descriptors for
that node. An eligible pre-binding retry after `region_import_failed` or
`replica_busy` uses only the destination's resident prefix and recomputes
the suffix. The retry count and the boundary for replaying a request
remain unchanged.

Commands that never left the router can release their reservations immediately.
For a Link endpoint, delivery starts when Link accepts the send. An embedded
router accepts delivery at `take_actions`. After delivery, a timeout cannot
establish that the last network access has completed. The router retains
unresolved migration targets, remote load sources, checkpoint readers and
handoff grants. Even after a bound decoder cancels, its destination bytes
may still be receiving a push.

If a cancelled local-write transfer fails to settle within the cancellation
fence window (`3 * rpc_timeout`, default 90 seconds), if an outbound-only
transfer fails to settle within its wider watchdog (`6 * rpc_timeout`, default
180 seconds), or if the transport quarantines a local KV registration because
completion is uncertain, the node stops admitting work and suppresses ordinary
completion reports. Outbound-only pushes that only read local KV registrations
get the wider watchdog so transient remote stalls do not immediately fence the
sender, while a permanently wedged transport still triggers recovery instead of
draining the node indefinitely. On a fence, the node sends `KV_ACCESS_LOST` to
enter the same node-loss path. The report does not prove DMA has stopped. The
affected workload cannot reregister its quarantined backing. Standalone
controllers must retire quarantined regions before returning reservations to the
allocator. Use `KvMover::poll_local` for moves owned by a local cache.

The managed agent holds a fenced workload for explicit shutdown by default.
With [supervised process replacement](../reference/configuration.md#managed-node)
(`exit_on_kv_loss`), it abandons the quarantined transport without blocking on
rail shutdown — including when local `SIGTERM` arrives concurrently, unless a
router `SHUTDOWN_NODE` signal has already been latched — and ends the agent
after reporting the fence so the OS reaps RDMA QPs and GPU contexts atomically. This path never
acknowledges an ordinary workload stop or requests a fresh assignment in the
same process. The supervisor must wait for the old worker and its engine
children to exit.

### Tracking physical retirement

Inspect `unfenced_operations` in node status and `GET /admin/v1/retired-nodes`
for the retirement report. The report records instance identity, reason,
withdrawn resources, lost physical copies, removed logical pages and request
outcomes. `pending_io` counts unresolved transport obligations. It includes
migration and load tickets, checkpoint and push leases, and retained pull
sources. The report survives removal of the membership entry. The router
keeps a rolling window of 256 completed reports plus unresolved retirements.

A control session that survives retirement can still deliver physical
receipts. A terminal migration or load receipt settles its ticket as failed.
A terminal report for the exact executor, request and lease also closes
that attempt's load when dispatch ends without a separate `KV_LOADED`.
It cannot close a retry's load. A fenced `FRONTIER_WRITTEN` releases its
destination even when the executor disappears before the corresponding
seal arrives. The router discards unpublished captures from retired
executors. A matching late `FRONTIER_READ_DONE` releases the host and fork
pins independently of outstanding writes.
A push receipt must match the producer, request and both leases. If an
unbound `PREFILL_DONE` crosses the bind in flight, it has no decoder lease.
Only a unique push matching the retired producer, request and prefill lease
can settle. A `FrontierProducer::Done` report still needs a separate
`Drained` receipt for the checkpoint reader. The decoder must release
its own use before the destination can be reused. A pull receipt must
match the decoder, request and transfer ID to release its source. A
decoder retired before delivery of `START_DECODE` never acquired this read,
so the router releases the source even if cancellation already started.
Checkpoint readers remain independent. A terminal decoder report can settle
the reader while the producer still holds the destination. These receipts
cannot publish data or replay an execution. A matching `WORKLOAD_STOPPED`
after `StopTimeout` sets
`late_stop_ack` on the retirement report. That acknowledgment alone cannot
clear a transport hold.

To certify all remaining accesses, a trusted embedder can use
[`Router::poll_transport_fence`](../../crates/keel-router/src/router/io_fence.rs)
with a nonblocking `TransportFenceProvider`. The provider must establish that
all registrations for the specified workload have been revoked or all accesses
have drained. A controller that already has independent proof can pass the
exact `FenceTarget` from `Router::fence_target` to `confirm_io_stopped`.
The target binds the master epoch, node ID, incarnation and assignment
generation. A stale confirmation cannot free another workload's reservations.
Pending, unsupported and failed checks retain the holds. Independent local
readers must also finish before the allocator can reuse a slot.

A surviving node can therefore stay in `WaitingForIo` with zero active
requests, even for a discard drain. Check the retired executors' pending
transfers and leases. With no surviving control session and no independent
transport proof, elapsed time alone cannot clear a remote access.

The [page directory](../components/pages.md#failure-and-reconstruction)
can reuse a failed region's descriptor block while other regions serve
requests. Reusing directory metadata grants no right to reuse quarantined
backing memory.

### Request recovery

[Recovery decisions](../../crates/keel-router/src/router/failure.rs) depend on where the job was when
the failure occurred.

| Failure | Router behavior |
| --- | --- |
| Vision placement lost while queued | Retire the placement and retry if the input data remains reachable and policy permits it. |
| Prefill node lost during prefill or while waiting for decode | Attempt to enqueue the job again if eligible. A bound decoder must establish that generation never started before a new dispatch. |
| Remote load source lost | A hybrid command awaiting delivery or an unbound prefill may be replanned within its retry budget. |
| Bound decoder lost while the producer is running | Cancel the producer and fail the job. |
| Generation node or outstanding pull source lost | Fail the job and protect any surviving decoder until its transfers stop. |

A transparent prefill retry needs budget, a compatible prefill replica with enough workspace and
required vision support, and queue space. The router computes a fresh prefix hit and carries
accumulated queue wait forward. The default `RouterConfig` allows one such retry. An old decoder
awaiting cancellation can prevent redispatch even after the job reenters the queue.

When the producer fails after decoder binding, an undelivered
`PREPARE_DECODE` can be rolled back locally. A decoder that accepted
the preparation must report `PREPARATION_CANCELLED` to establish that
generation never started. A normal `FINISH_LEASE` closes a generation that
may have published output. An ordinary error, loss of the retiring decoder,
or simultaneous loss of producer and decoder precludes transparent replay.
See the [router policy interfaces](../components/router.md) for the decision
boundary.

If a decoder becomes unavailable between preparation and runtime admission,
the [handoff receipt rules](../protocols/control-plane.md) permit a bounded
prefill retry once both participants have relinquished that attempt. The
prefill retry budget and accumulated queue wait still apply.

Applications should handle a terminal error after output begins. Keel does not migrate a partially
delivered response to a fresh decoder for transparent replay.

## Engine recovery within a node

On a supervised control read failure, the loss reason includes the child
PID, exit status when available, pending step and auxiliary counts and the
oldest pending step ticket. A pending exit means the coordinator had not
yet exited when the socket failed.

Whole-node loss (peer disconnect, heartbeat timeout, or host-pool transport quarantine) retires the
entire node via `mark_node_down` and expects a replacement node process with a fresh `incarnation`.
When the host node itself remains healthy and only a single engine replica crashes, stalls, or suffers GPU
context/DMA corruption, [`NodeMaster`](../../crates/keel-node/src/master/recovery.rs) runs a
three-tier self-healing state machine while preserving sibling healthy replicas, Host KV, Host
Frontier arenas, and L3 storage pools.

Each replica carries a monotonic `replica_epoch` (starting at `0`) and an explicit
`ReplicaHealthState` (`Online { epoch }`, `Recovering { epoch, mode, attempt, reason }`, or
`Quarantined { epoch, reason, failures_in_window, hardware_fault }`) reported in heartbeats and
`GET /admin/v1/cluster`.

```mermaid
stateDiagram-v2
    Online --> Recovering_Hot: Crash / stall (safe_to_rebind)
    Recovering_Hot --> Reattaching: Hot reattach ready (epoch++)
    Recovering_Hot --> Recovering_Cold: Unsafe to rebind or hot attempts exhausted
    Online --> Recovering_Cold: Quarantined GPU workspace
    Recovering_Cold --> Reattaching: Old GPU regions retired & rebuilt (epoch++)
    Reattaching --> Online: worker confirms installed epoch
    Recovering_Hot --> Quarantined: Hardware fault or circuit breaker tripped
    Recovering_Cold --> Quarantined: Hardware fault, breaker tripped, or retries exhausted
    Quarantined --> Recovering_Cold: Admin POST /admin/v1/replicas/{id}/recover
```

- **Tier 1 — Hot Reattach (`preserve_kv_v1`)**: When the old engine allows reattachment and
  `KvPool::safe_to_rebind` confirms no quarantined regions or unconfirmed DMA,
  [replica recovery](../../crates/keel-engine/src/replica/recovery.rs) fences the old process group,
  waits for local transport quiescence (retrying `Layouts::fence` for up to 5 s while in-flight
  `KvMover` transfers release their topology references before falling back to cold rebuild),
  spawns a replacement engine into the retained GPU workspace (default 3 attempts, 250 ms to 5 s
  backoff), increments `replica_epoch`, and completes an explicit `REPLICA_REATTACHED`
  (`mode = HotReattach`) handshake with the router before routing resumes.
  A structured engine rejection with `retryable=false` during session opening
  ends the hot retry loop immediately. For elastic KV, the node compares the
  fully expanded allocation on each device with the headroom left after
  reserving the engine's preparation peak at initial bind. If a mapped
  extension uses that reserve, crash recovery fences the engine and proceeds
  to cold rebuild without spawning a hot replacement. Shrinking in place
  would invalidate published slots. A base-only workspace or an expansion
  that fits remains eligible for hot recovery.
  Graceful role-switch restarts (`--restart`)
  wait for pending `KvMover` transfers, decode builds, and non-draining state before
  starting, relying on the router's 250 ms retry loop rather than failing early.
  For a `--restart` role switch, a failed manual role switch leaves the replica
  quarantined and an incompatible `SET_REPLICA_ROLE` ACK is rejected and
  cleared on the router instead of retrying indefinitely. A negotiated in-place
  profile activation instead keeps the pending transition and admissions fenced
  until a matching receipt arrives or a health fence takes over. Check the
  target's private memory requirement
  against available memory with the old workspace retained. Use cold recovery
  to restore the original role when the target does not fit.
  While a replica is unhealthy, recovering (`HotReattach` or `ColdRebuild`), or quarantined,
  `ClusterState::can_transfer` excludes its GPU workspace regions from KV load-source and
  transfer planning for surviving sibling and remote replicas while preserving its directory entries
  for `HotReattach`; the workspace becomes eligible as a copy source again after the worker installs the reply
  and reports `Online` for that epoch. Host KV, Host Frontier, and L3 storage pools on the same
  node remain transferable throughout single-replica recovery.
- **Tier 2 — Fallback Cold Rebuild (`ColdRebuild`)**: When `safe_to_rebind` is false (for example,
  a quarantined GPU region after `CUDA_ERROR_ILLEGAL_ADDRESS` or unconfirmed DMA) or Tier 1 is
  exhausted and a `ReplicaColdRebuilder` is configured, `NodeMaster` closes admission and cancels
  loads and moves that use the workspace. A worker fences the old engine process group. The node
  waits for outstanding loads and moves to settle, then withdraws only the replica's published
  layout IDs. Cache-local IDs can overlap unrelated registrations.
  The worker releases the rank bindings and private-memory reservation before sampling memory
  for a fresh bind. Every registration must confirm [release](../components/transport.md).
  Outstanding handles, failed deregistration or an unconfirmed CUDA backing release
  block allocation, including on later retries.
  An unconfirmed process fence also blocks retirement. After release, the node sends
  `REPLICA_REGIONS_INVALIDATED` and the router sends a partial `REGION_FAILED` to surviving peers.
  The worker uses the cold rebuild retry budget (default 2 attempts with exponential backoff).
  The empty workspace pool belongs to the recovering replica until its own
  workload leaves. Removing another node in the same cache domain preserves
  that pool. The router records rejected handshakes as `router.replica_reattach_rejected`.
  On success, `REPLICA_REATTACHED` assigns fresh global IDs. The node confirms installation
  through an Online heartbeat before placement resumes. A concurrent full registration
  cancels the old RPC, including a pending retry, and publishes the rebuilt replica from its
  staging layouts. A hot replacement keeps its installed client and layouts for the full
  registration. Admission stays closed until the new registration succeeds.
  A failed bind leaves the replica
  quarantined. It can satisfy a drain barrier once its old registrations have been released
  and its pending work has settled. If a circuit breaker or rejected reattachment leaves a
  quarantined replica holding its original workspace, a full drain barrier runs the same
  retirement checks without starting a replacement. Compute-only pauses keep the backing.
- **Tier 3 — Circuit Breaker, Hardware Faults, and Operator Recovery**: Each managed replica owns a
  sliding-window circuit breaker (default `max_failures = 3` within `600s`, tunable via
  `RecoveryPolicy` and `NodeTuning`). Unrecoverable hardware fault signatures
  (`CUDA_ERROR_ECC_UNCORRECTABLE`, `CUDA_ERROR_NO_DEVICE`, `CUDA_ERROR_DEVICES_UNAVAILABLE`, `Xid`,
  `NVLink`, `illegal instruction`) bypass remaining retries and enter terminal
  `Quarantined { hardware_fault: true }`. An optional `quarantine_cooldown` allows one automatic
  probe retry for non-hardware faults (reset once recovery succeeds). Operators can reset the circuit breaker and trigger recovery
  via `POST /admin/v1/replicas/{id}/recover` (see the
  [Admin API reference](../reference/admin-api.md#replica-operations)). A repeat command
  during a cold rebuild, reattachment handshake, role restart, in-flight hot recovery,
  or pending quarantine/engine fence leaves that operation in progress. Quarantining a
  replica with a live engine client fences its process group asynchronously off the node
  reactor loop so sibling replicas continue serving without stalling.
- **Split-brain guard**: In `ClusterState::apply_heartbeat`, a bare heartbeat claiming
  `healthy = true` with a newer `replica_epoch` than the router's committed epoch cannot re-enable
  routing. The router commits the epoch through `REPLICA_REATTACHED`, then waits for
  a healthy `Online` heartbeat with that exact epoch before dispatching work or
  using the GPU workspace. A delayed unhealthy report from an older epoch cannot
  cancel requests on the replacement. A repeated RPC returns the same IDs without
  resetting live accounting.

An engine death notice reports execution loss. The node withholds terminal
lease receipts while the supervised process group or a workspace transfer is
unconfirmed. If the recovery worker exits without proving the process fence,
the replica remains quarantined and cannot return its outstanding leases.
When a breaker trips during the initial process fence, the node cancels
the pending launch and publishes quarantine immediately. The recovery worker
finishes fencing the old process group off the node loop. Sibling replicas
can keep processing completions while that proof is outstanding.

### Single-replica request failover, poison-pill guard, and cascade cancellation

When a single replica transitions `healthy: true -> false` (via heartbeat or
`REPLICA_REGIONS_INVALIDATED`):

- Pre-token requests (`Vision`, `Prefill`, `BoundPrefill` before decoder activation, `QueuedHandoff`
  on prefill GPU, and `CacheLoad`) are transparently retried onto healthy sibling replicas.
  Transient managed admission rejections (such as a fenced/unmapped source region in
  `Layouts::plan`, a quarantined GPU workspace, or temporarily exhausted engine sequence slots)
  map to retryable `replica_busy` / `replica_unavailable` instead of client HTTP 400
  `invalid_request`, and `Router::on_prefill_done` re-queues pre-binding prefills cleanly.
  A [failed destination import](../protocols/control-plane.md#execution-messages)
  consumes the same bounded prefill retry budget and preserves the time already
  spent waiting. The next prefill uses local prefix sources.
- **Poison-pill guard**: The router tracks per-request `replica_crash_retries` bounded by
  `RouterConfig::max_replica_crash_retries` (default `1`). If a request that already survived a
  replica crash triggers a crash on a second replica, it is immediately aborted with
  `replica_crash_poison_guard` so a single pathological input cannot domino-crash the fleet.
- **Cross-node cascade cancellation**: Any remote `BoundPrefill` decode lease or peer `Generation`
  transfer pulling from the failed replica or its invalidated regions is cancelled immediately
  (`CANCEL_ON_NODE`), freeing peer Decode slots and transfer lanes without stalling.
- Streaming `Generation` requests whose Decode replica died still fail fast with
  `replica_quarantined` and abort any pending optional frontier writes.

## Draining a healthy node

Cordoning excludes new placements. A pause keeps the workload registered
and allows a later resume. A graceful stop waits for outstanding requests,
the selected cache and chunk transfers, and local quiescence. The agent
confirms the stopped assignment. If the agent disappears first, retirement
takes over. A forced stop can interrupt client streams. Unresolved physical
accesses remain protected even when the operator elects to force the stop.

[Control-plane tests](../../crates/keel-router/tests/control_plane.rs) cover node lifecycle operations.
[Router tests](../../crates/keel-router/tests/router.rs) exercise cancellation and failure at transfer
boundaries.
