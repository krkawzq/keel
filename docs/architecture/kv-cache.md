# KV cache architecture

Keel separates the right to reuse a key-value (KV) page from the location
of its bytes. The router decides which cached pages a request can use and
reserves the slots. Nodes own the memory and file registrations. Replicas
install page tables and issue steps to their local engines.

## Ownership

| Layer | Responsibility |
| --- | --- |
| [ClusterCache](../../crates/keel-router/src/cache.rs) | Maintains one page directory per cache domain and translates local directory IDs to cluster IDs. Tracks leases, pins, loads and migration tickets. |
| [NodeMaster](../../crates/keel-node/src/master.rs) | Registers workspaces and persistent pools, imports peer regions and drives the node's transfer executor. |
| [Replica](../../crates/keel-engine/src/replica/mod.rs) | Applies the admission grant, waits for owned and shared loads, manages sequence slots and reports newly complete pages. |
| Engine | Reads and writes the assigned physical slots. Executes page table, snapshot and restore operations over [local IPC](../protocols/engine-ipc.md). |

A standalone replica can instead use [LocalCache](../../crates/keel-engine/src/cache/local.rs)
through `CacheControl`. With external admission, the router allocates the
lease and the replica uses its grant. The two paths share page identity and
the directory's ownership rules.

## Cache state during master handoff

At a stable owner boundary, the [cache adapter](../../crates/keel-router/src/cache/migration.rs)
exports the global allocator positions, pool and region mappings, retained
layout contracts, checkpoint sessions, frontier grants and in-flight work.
The versioned image contains ordered router metadata followed by one
length-delimited live directory per domain. Directory order and gaps left by
retired regions matter. A ticket can still hold a retired native slot while
a replacement region is already serving requests.

Pass the same monotonic reference to every exporter and the corresponding
target instant to every importer. Install the matching eviction factory on
the target first. Import stages the directories, rebuilds reverse indices,
checks grant ownership and move barriers, and replaces the cache only after
the complete image passes validation. A partially acknowledged move keeps
its remaining sub-tickets and the outcome of the earlier acknowledgments.
A shared load keeps its original ticket until a matching receipt arrives.

For cumulative transfer, call `migration_start_delta` in the same owner turn
as the base export at S. Keep the domain order, layout, policy and mappings
fixed. Each `migration_delta` carries the current router metadata and one
length-delimited [directory delta](../components/pages.md) per domain.
Reading a delta preserves the dirty sets. All deltas use the same origin
and describe changes since S. Call `migration_stop_delta` when the attempt
ends, including on abort.

Import the complete base into an isolated shadow before the final pause.
Apply the final cumulative delta once with `migration_apply_delta` using
the same target reference as the base. The adapter checks the fixed layout,
updates the shadow's existing native directories, rebuilds the router
indices and runs the grant and layout checks used for full import. A failed
apply can leave a partially consumed shadow. Discard it in full and never
apply a delta to a serving cache.

The [handoff host](../protocols/master-migration.md) owns the consistency
cut, image authentication, size limits, policy compatibility and reconciliation
with worker registrations and outstanding I/O. The cache codec never moves
KV bytes or authorizes a worker to use the new master.

## Regions and tiers

Each region holds one component kind. The directory reserves fixed slots or
aligned byte ranges in preallocated storage. Per-region limits account for
both descriptor count and physical bytes. See [arena allocation](../components/pages.md#arena-allocation). Each workspace
serves a replica. A persistent pool can outlive a request and can contain
regions from several nodes. Here *persistent* describes retention between
requests. Recovery after process loss requires a separate inventory and
valid backing data.

While a [closed fixed extent](../components/pages.md#fixed-page-extents)
still holds slots, the directory checks prefix pages for excluded copies.
An excluded copy can hide a page in any region, so the directory tracks
resident paths but withholds them from callers during the drain.
Once every closed range is empty, the directory exposes the remaining
resident paths and resumes normal prefix search, even if a workspace
keeps its extension closed. An empty range stays
unavailable to the allocator and blocks directory restore until it reopens
or the region fails.

The diagram shows one possible eviction chain. Solid arrows follow reclaim.
Dashed arrows show demand loads into the selected workspace.

```mermaid
flowchart LR
    W["Replica workspace"] --> L["Node-local host pool"]
    L --> H["Shared host pool"]
    H --> S["Storage tier"]
    S --> E["Evict leaf"]
    L -.-> W
    H -.-> W
    S -.-> W
```

[Registration](../../crates/keel-router/src/router/membership.rs) links a workspace to
the node's `HostLocal` pool when available. Otherwise it can go directly to a
deeper healthy pool in the same domain. `HostPool` and ordered storage tiers
are optional. A terminal pool can evict eligible leaves directly. The
router can rebuild the chain when a pool leaves the cluster.

## Storage and restore contracts

Registration compiles the [cache schema](../protocols/capability-negotiation.md#cache-schema).
The content fingerprint determines which page keys can match. A request
checkpoint also needs the same state encoding and an authorized scope.
The router checks the directed transfer path separately for each component.
A compatible page alone cannot establish that a decoder can import the
producer's generation state. The router retains the domain's format and
layout contracts after its last serving replica leaves because persistent
tiers may still contain that replica's pages.

The default page table addresses every rank with the same slot number.
An engine can instead declare ordered rank groups for fixed pages. With
two groups and six logical slots, each participating rank allocates three
physical rows. The allocator's slot selects the group and row. The prompt
page number remains available separately for models that stripe data by
logical position. Both the engine and the transfer planner must implement
the declared mapping.

A byte-backed table supplies an offset, capacity and valid length per entry.
A zero valid length designates private writable storage. The directory
reserves the maximum object size before a new write. All ranks must agree
on the payload length before publication. The owner may return aligned
trailing space only when the engine can no longer write to it. A partial
prompt page retains its whole reservation. The directory ties each
writable address to a descriptor generation carried by the control plane.
The replica correlates engine receipts with the submitted operation.

## Planning and executing copies

Each [logical copy](../../crates/keel-engine/src/transfer.rs) identifies its
component kind, source and destination allocations and a logical position.
A full page carries its zero-based page index, a partial tail also carries
its valid token count, and request state carries its committed token position.
Those positions survive eviction, migration, P/D handoff and physical slot reuse.

A managed adapter can combine local ranks and physically remote shards
with `RegionCatalog::bind_member_region`. At registration the coordinator
forwards only descriptors bound as members. The router checks the assigned
node, incarnation, workload generation and rank before publishing the
logical region. A consumer imports all participating owners atomically.
A peer loss invalidates the whole mapping. Cached imports cannot grant
authority to forward descriptors. Each physical owner must keep the
backing alive until its readers and outstanding transfers retire.

The node's [RegionCatalog](../../crates/keel-engine/src/catalog.rs) imports
peer registrations and their rank geometry and sharding declarations.
[`Layouts::plan`](../../crates/keel-engine/src/transfer.rs) groups copies
by kind and directed region pair. It captures a `TopologyRegistry` snapshot,
releases registry locks, and checks that the destination grants are disjoint.
Removal or replacement of a mapping invalidates the snapshot. An in-flight
ticket retains its mappings until all accesses finish.

`Layouts::probe` resolves the directed route between live registrations
using the same `ShardingRef::path_to` contract as placement. A successful
probe still requires a valid grant. `Layouts::plan` checks the actual slots
and logical anchors against the snapshot. Neither call submits work.
For a shared sharded layout, `DirectCopyPlanner` checks matching rank identities.
Fixed slots also require equal part counts and lengths. For each part,
slot `i` occupies `len` bytes at `base + i * stride`. Each rank's byte stream
contains part zero of all selected slots in order, then part one and so on.
Packed host slots and layer-major device memory can have different strides.
When a fixed `EveryPage` kind declares `replicated: true` in its
[cache schema](../protocols/capability-negotiation.md#cache-schema), GPU
workspaces retain all TP ranks while Host persistent, staging, frontier, and
L3 storage pools materialize only one canonical copy (lowest rank ordinal,
usually rank 0). With the same replicated layout and different rank sets,
`Layouts::plan` reads the lowest source rank and fills every destination
via `Transfer::fanout`. This covers GPU to host, host to GPU and GPU to GPU
with different TP widths, including `PlanarTailFormat` partial-page tails.
Layouts with matching rank sets can use direct copies or striping.

For a remote pull with matching ranks and at least N whole pages, the
destination assigns distinct source pages in first-use order to ranks by
ordinal modulo N. When several destinations need the same source page,
they read the same local primary copy during fan-out. Duplicate destination
slots are rejected before submission.
Each rank reads its stripe from the corresponding peer rank. A dependent
local operation fans each stripe out to the other ranks. For TP4 this moves
one copy across the network and three locally. Physical rail selection
belongs to the transport. The node requires peer access between all local
GPUs. Host-to-host loopback also supports this plan. The transfer ticket
covers both operations. An unsuccessful read skips the broadcast and
a partial or cancelled batch cannot publish the destination.

Small pulls, planar partial tails, sharded kinds and pulls without peer
access keep their direct rank paths.

#### Striped push

For [early binding](disaggregated-serving.md#early-binding) across nodes
with more than 256 prompt pages, the router grants striping per fixed,
replicated EveryPage kind when P and D both advertise
`keel.node.striped_push.v1` and D is receipt-aware (registered with an
engine `Registration` receipt).
The kind must have the same direct layout, compatible rank data, no rank
groups and matching rank IDs on at least two ranks. Equal TP widths other
than four can also stripe. Single-node, single-rank and incompatible pairs
keep ordinary transfer planning. The grant excludes the prefix already
matched by D. Incremental grants advance only the transfer watermark.
Ordinary pushes, partial tails and request state retain their direct paths.

P writes full logical page `i` from rank ordinal `i % N` to the corresponding
rank on D. Rank ordinals follow sorted rank IDs, independent of physical
slot numbers and grant boundaries. After P fences all writes and D receives
the commit, D fans each page out to the other local ranks before activation.
The fabric selects the local path, including GPU peer copies where available
and host staging when necessary. On TP4, replicated full pages consume one
quarter of the direct cross-node payload. The reduction excludes private
state, partial pages, protocol traffic and any separate cache loads.

See the [mock P/D flow](../../crates/keel-node/tests/node_e2e.rs) for a
16,383-page loopback check and the [planner tests](../../crates/keel-engine/tests/transfer.rs)
for fragmented slots and non-aligned grants.

#### Other transfers

Byte spans use their explicit offsets and committed lengths. An unsealed
tail with no committed byte length must have fully initialized storage and
equal source and destination capacities for a whole-reservation copy.

For distinct layouts, both ends must declare the same directed route and
planner name. A deployment installs its planners through
`Deployment::register_transfers` before publishing a workspace. A local
caller uses `Layouts::register_planner`. The
[contiguous shard planner](../../crates/keel-engine/src/transfer/sharding.rs)
accepts a model-declared ordered byte stream of fixed shards and splits
the stream at the target rank boundaries. The router requires equal logical
widths per participating rank group for this planner. It excludes byte
arenas and replicated layouts. A conversion between replicated and sharded
layouts requires a named model planner. Each model must establish that its
representations are numerically compatible.

A sliced planner addresses the padding-free logical stream of each rank.
`TransferPlanner::rank_payload` defines each rank's valid payload separately
from the emitted slices. By default every participant owns its whole slot.
A model may select an inactive rank only outside explicit rank groups and
replicated layouts. For a plain fixed tail, `TailPrefix(n)` sets the number
of valid bytes on that rank. Replicated ranks must agree. Multi-plane tails
require a whole rank mapping with compatible plane packing or a custom
transform. The [interleaved scatter and gather test](../../crates/keel-engine/tests/transfer.rs)
shows how a model can redistribute four identical copies over eight ranks
and preserve the unused suffix of a partial page in either direction.

Each logical copy needs at least one destination. Each source read must
fit the declared payload. Every required destination byte must be written
exactly once. The [slice planner](../../crates/keel-engine/src/transfer/remap.rs)
batches the resulting extents by source and destination rank pair. Direct
I/O requires aligned physical extents, including for remote files.

Before submission, `TransferPlan::estimate` reports source and destination
traffic, remote reads and writes, scratch bytes, transform compute time
and operation count. Fanout counts one source and all destinations.
Scratch requirements are additive because independent operations can
overlap. The estimate is unknown if any custom operation omits its cost.
`payload_bytes` counts Fabric sources only. Neither value measures actual
network packets, retries or wall-clock latency.

`TransferExecutor` submits direct and sliced copies as a Fabric batch.
Remote files use `RemoteCopy` on the file-owning peer. Other transfers use
move operations. An identical source and destination requires no transfer.
For a custom backend, the planner supplies a `CustomTransferOp` that owns
its intermediate buffers and honors the supplied priority. Its completion
handle must report exactly once, after the final access, including after
partial submission or cancellation. A request to cancel cannot release
memory. A panic during custom submission stops further submissions and
requests cancellation while retaining pending tickets. Dropping a completion
handle without reporting a terminal result quarantines its batch, wakes
the owner and withholds completion until the workload is fenced. A ticket
succeeds only after all Fabric and custom operations succeed and the
original mappings remain active.

## Admission and publication

1. The router looks up the [prompt prefix](../concepts/prefix-caching.md)
   and admits the request into a compatible workspace. It reserves space for
   missing components, new pages, private state and any snapshot plan.
2. A replica receives page tables, loads to execute and tickets for loads
   shared with other requests. Demand loads up to the chunked-restore threshold
   use expedited priority; larger owned prefix loads stream in ascending
   logical-page waves planned by `Layouts::plan_chunked` under bounded
   concurrency and `Normal` / `Background` QoS priorities (see
   [chunked streaming prefix restore](../components/engine.md#chunked-streaming-prefix-restore)).
   The router forwards shared load results to waiting replicas.
   An early Decode reservation can be cancelled when Prefill finishes.
   The router closes its own in-flight prefix loads to new joiners. A
   competing admission that needs the same fill waits for publication or
   invalidation. It can then reuse the confirmed copy or request a new
   transfer. Cancellation keeps the original physical grants fenced.
3. Once the required state is ready, the replica can resume at the selected
   boundary or replay a suffix. A full page becomes visible to other queries
   when the directory seals it.
4. When a policy requests a `Boundary` snapshot, the replica waits for the
   associated `Save` before publishing the page. It processes pending
   seals in prefix order so later completions cannot create a hole.
   A matching boundary can supply `Restore` at the restore position.

`EveryPage` data is required across the chain. Optional `Boundary` data
belongs to a particular page end. `Handoff` state travels with a live
request. In particular, a backend that advertises sliding-window state as
`Handoff` cannot use that declaration alone to restore an arbitrary prefix.

## Restore policy

Install a [ReplayAdapter](../../crates/keel-engine/src/lib.rs) with
`Replica::set_replay_adapter` before publication. A peer that only needs
ordinary prefix truncation can use `ReplayRequirements::default()` directly.
Without a declaration the replica needs an exact boundary snapshot or replays
from zero. Support for cache replay alone does not imply support for an
arbitrary partial restart.

The replica evaluates `requirements` on attachment and replacement. The
resulting [capabilities](../../crates/keel-engine-protocol/src/scheduling.rs)
carry the same typed description to the router, local cache and node.
[RestorePolicy::from_caps](../../crates/keel-scheduling/src/kv.rs)
derives page size and state-only operation from the negotiated storage.
Both the frontier layout and the workspace checkpoint identity include the replay contract. A different
window, group order, alignment or residual mask cannot reuse that snapshot.
When two groups have identical numerical rules but different meanings, the
adapter must change its cache fingerprint when reordering them.

Keep the group order and the residual source bits
stable across the snapshot decoder, placement, local admission, execution and
the engine codec. The planner only sees valid intervals and verified source
bits. Model names, layer numbers, packing strings and wire layouts belong in
the adapter.

Each state group declares a history window and an optional restart tail.
For a prompt of length `P` and restore cursor `C`, the first execution row is
`C` when the tail is zero, or `max(C, P - restart_tail)` otherwise, with
saturating subtraction. The tail must cover the window when enabled. A
delayed group starts with an empty interval anchored at that row. Other
groups restore contiguous history ending at `C`. Use `RestorePlan::anchor(i)`
for each prefill chunk so that the first row cannot drift during execution.
A bit in `selected_groups_mask` means that group has nonempty restored history.
A policy accepts up to 32 groups. The first four fit inline, and an empty
list needs no allocation.

The planner reserves the last prompt row for logits. It checks media cuts
and rounds down to a multiple of `alignment` until the cut is legal.
An unaligned cut is possible only at the exact source position, when the
snapshot decoder certifies completeness and proves all bits in a nonzero
`residual_mask`. A clipped branch cannot borrow that proof. On a miss,
`replay_tokens` sets the minimum suffix replay and a paged cache replays
enough rows to warm every uncovered window. A same-request handoff keeps
the producer cut, including genuine short or empty intervals, and rejects a
missing residual proof instead of moving the cut. When a local handoff
copies private full pages beyond the canonical prefix, the outer restore
operation and the adapter payload protect every installed full page.
Only canonical pages count toward the sealed prefix.

When extending this contract, call `RestorePolicy::validate` before
registration. Report actual saved intervals and residual evidence for
partial snapshots. Only a backend guaranteeing complete state at the cut
can use `full_state`. Cover non-binary alignment, heterogeneous windows,
missing evidence, media boundaries and position-preserving handoff in the
[planner tests](../../crates/keel-scheduling/tests/frontier_restore_planner.rs).
Keep model-specific wire assertions with the adapter.

## Reusing request state

Keel supports two request-state reuse paths:

1. **Host Frontier Groups (preferred for paged models)**:
   - Both [ClusterCache](../../crates/keel-router/src/cache/checkpoint.rs) and
     [LocalCache](../../crates/keel-engine/src/cache/local.rs) manage a
     `FrontierDirectory` per cache domain. Retained Frontier Groups live
     exclusively in dedicated host arenas (`HostLocal → HostPool → eviction`);
     persistent GPU frontier retention and `Storage` frontier routes are
     rejected, and host-only frontier caches work cleanly even when regular host
     KV page slots are `0`.
   - Prompt frontiers (at `P`) and terminal output frontiers (at confirmed
     consumed `F`, captured before slot release once output validation and
     in-flight writes complete) are indexed at full-page anchors intersecting
     the widest history window, up to four anchors including the root case
     (`R == 0`), accompanied by rolling
     token/media witnesses (`MAX_FRONTIER_WITNESSES = 256`). Each media
     witness covers the span boundaries and digest. A tail longer than the
     witness budget skips the optional capture.
   - A terminal output reservation pins the source and holds a transfer lane.
     When the host arena belongs to a different node, Decode imports the
     destination descriptors from the reservation before planning the copy.
     A failed import aborts only this optional capture and returns its lane
     and source reference without publishing a group.
   - Publication joins with confirmed physical `SEAL_RANGE` progress and checks
     write receipts, reserved point, epoch, group, and slot generation before
     making a group searchable. Deleting or evicting the last copy of a required
     full-page anchor cascade-invalidates dependent frontier groups. Tier moves
     require destination capacity ≥ source, fence both sides before reuse, and
     invalidate draining readers cleanly while preserving physical pins until
     unpin.
   - When a publication fills a HostLocal arena, its oldest idle group
     can move into free HostPool capacity. At most one such spill per
     source arena runs concurrently. A single ticket covers the state
     and valid tail parts. Readers retain the old location until the
     destination commits. A failed move keeps a healthy source usable.
     New writes can use free pooled slots directly during a spill.
     Reclaim compares the oldest eligible entry across both writable tiers
     after free capacity runs out. Node affinity guides free placement only.
     A move preserves the retention score. In units of subsequent accesses,
     an unused output cut receives a credit of 1/16 of the current idle
     population. A read or duplicate publication gives either cut a credit
     of 1/4, rising to 1/2 on repeated reuse. Credits are bounded and do
     not accumulate across touches. Active pins and DMA fences still win.
   - Lookup first checks the exact cut, then checks candidates in the
     bucket for the incarnation at `R` or the authorized root. A partial
     tail copies only the common data and scale rows, including across
     imported mappings (`FrontierPrivateTail`). `SealedPageClone` holds the
     physical sources through completion even if evacuation changes the page
     owner; the destination is a fresh private writable page. If a clone is
     unreachable the planner can still use available group history at the
     protected prefix. Host frontier and partial-page branch reuse honors the
     independent `min_frontier_branch_tokens` threshold (default `512` tokens
     in router configuration; `0` disables) so short prefixes (such as shared
     2-token chat headers at `R == 0`) do not trigger cross-node frontier
     transfers. For a paged model with page size `B`, prompt length `P` and
     protected token count `R`, the highest possible cursor is
     `min(P - 1, R + B - 1)`. The planner skips candidate enumeration if
     this is below threshold. State-only snapshots use the prompt bound
     alone. A [shortened physical path](../components/router.md#prefix-selection)
     disables host frontier restore and capture for that prefill.
   - Queued and directly granted host saves share a bounded optional
     lane (`OptionalFrontier`) and use background transfers. Mandatory P/D
     copies (`MandatoryPd`) retain expedited priority. An optional read that
     fails or times out must finish writing before the replica can discard the
     partial state and resume cleanly from the surviving prefix (`K = R`),
     refreshing prefill boundaries and never reporting a projected hit as an
     executed hit. See the [control protocol](../protocols/control-plane.md#execution-messages).
2. **Legacy workspace checkpoints (when no host frontier pools are configured)**:
   - A model opts into snapshot reuse per request component. The router and
     local cache probe up to 32 retained positions in descending order within
     the request scope and representation. They check the full prefix key,
     exact tail tokens and media digest. The last prompt token must still run
     to obtain logits for a new request. A checkpoint cannot split an image.
     For paged caches the position must lie at the protected end or in
     its next partial page. Catalog reads restore the exact saved position.
     An aligned checkpoint can still supply private state when prefix-only
     replay would begin at the same row. Without a usable checkpoint or an
     explicit partial restart contract, placement budgets for replay from zero.
     Sampling penalties requiring the whole predecessor history use replay.
   - Checkpoint storage is evictable as a group in the owning workspace; when
     host frontier pools are configured, idle GPU workspace checkpoints are
     disabled (`retained_checkpoints == 0`). See
     [request checkpoints](../components/pages.md#request-checkpoints).

## Reclaim under load

The [page directory](../components/pages.md) can reclaim synchronously or
return moves. For each directory ticket the router groups copies by source
node. Each source pushes its portion with a separate sub-ticket. The
node-wide [KvMover](../../crates/keel-engine/src/mover.rs) executes these
copies in the background. The router's migration barrier calls
`Directory::finish` once all portions have reported. Success requires every
portion to succeed. A lost executor cannot publish a successful move.
[Transport fencing](fault-tolerance.md#node-loss-and-retry-boundaries)
protects destinations that the failed peer could still be writing.

When the destination is full, `drive_reclaim_chain` follows the blocked pool
downstream with a depth bound and cycle check. Immediate progress lets the
router retry upstream. Pending moves can instead register a waiter keyed by
the blocking pool. Completion wakes the deferred work. A reserved target
does not count as a completed copy.

### Write-back pressure

Periodic maintenance, admission and downstream retries share a window for
each source pool. The router reserves component copies against
[`max_inflight_reclaim_moves_per_pool`](../reference/configuration.md#model-and-routing).
Outstanding native tickets also count against the plan's node scan limit.
A long prefix may span several passes. Each reservation lasts until every
source has reported its part of the ticket or the router has fenced it.
A downstream pool with transfers in progress can wake an upstream waiter
even if the latest pass had no room to issue another transfer.

An unconfirmed reclaim copy leaves work eligible for retry. The router
waits for the outstanding copies to drain and for a cooldown before retrying.
The first cooldown is twice the maintenance interval (base at least 10 ms).
Each failed retry doubles the delay up to five seconds and halves the
window down to at least one copy, for up to eight reductions. Multiple
failures in the same drain count once. Successful retry tickets halve the
number of reductions. Changing a pool's downstream target clears its
cooldown. Administrative migrations and successful copies that lose
ownership do not trigger this backoff. See the
[reclaim metrics](../reference/metrics.md#physical-pools-cache_pools).

## Explicit prefix migration

A [migration plan](../../crates/keel-router/src/migration/plan.rs) selects a
source node. Optional `source_replica`, `source_pool`, `source_region`,
`max_tier` and `skip_shared_storage` filters intersect. The default includes
local regions through `HostPool`. Shared storage is skipped. A preview
uses the same domain, layout, health and target filters as execution.
`target_node` restricts placement to that node even when several nodes
contribute to `target_pool`. The destination must be a persistent pool on
a different, active node. Automatic placement prefers the same tier and
then eligible host or storage tiers. An embedder can install
`Router::with_cache_migration_policy` to choose among validated candidates.

| Mode | Behavior |
| --- | --- |
| `copy` | Keep the primary and publish a persistent backup after successful transfer. A backup is readable and independently evictable. When the owner fails the directory can promote a surviving copy. |
| `move` | Move eligible cached components in one pass. Existing readers retain their source addresses until release. New writes can still enter the region. |
| `evacuate` | Block new allocations in selected regions and revisit them after active requests finish. An independent evacuation restores write eligibility at completion or cancellation. A node drain keeps its cordon and verifies every selected region before detaching. |

The directory retains one primary per page and kind. Backups share the
logical lifetime of the prefix and consume the destination's quota. Normal
snapshot export includes owners only. Request execution, handoff state and
private checkpoint grants have separate retirement rules. A migration
cannot resume an in-progress generation on another replica.

Preview reports occupied descriptors, estimated source payload, available
destination descriptors and deficits. It makes no reservations. Active
writers, existing backups, arena fragmentation, deduplication and concurrent
allocations can change actual demand. Missing geometry yields an unknown
byte estimate. Execution checks availability again when reserving each slot.

The [scheduler](../../crates/keel-router/src/migration.rs) limits concurrent
batches with `max_in_flight_batches` and batch size with
`max_slots_per_batch`. `max_batch_bytes` and `max_in_flight_bytes` limit
source payload bytes per batch and across outstanding migration tickets.
Fixed descriptors use declared rank part lengths. Variable descriptors
use committed length per rank. The scheduler rejects byte limits when
source geometry is unknown. `bandwidth_bytes_per_sec` paces issuance
with a burst of at most one second of traffic or one complete slot,
whichever is larger. Each source operation has its own budget. These
counters exclude protocol overhead, demand loads and independent reclaim.

Cancellation stops scheduling. Outstanding tickets keep their references
and settle on completion or fencing. Check `in_flight_batches` and
`blocked_reason` alongside `active`. A transport success contributes to
`bytes_completed` only if the directory accepts the ticket's destinations.
See the [administration API](../reference/admin-api.md) for commands.

## Handoff staging

When decode is saturated, the policy may request that the prefill node
offload the partial tail and private handoff state to a host staging grant.
These slots are outside the eviction chain. The node submits handoff offloads
at `Priority::Expedited` as mandatory direct transfers, ahead of background
eviction and frontier save work.

On success the router attempts to pin the sealed prefix, updates the source
references and releases the prefill lease. On failure it returns the grant
and keeps the workspace source. Decode admission checks that the required
prefix remains available. During a pull, [PullSource](../../crates/keel-router/src/router/resources.rs)
holds the source lease or staging grant. Cancellation must still fence the
reader before the router can reuse that storage.

See [disaggregated serving](disaggregated-serving.md) for early binding and
direct transfers. The [router tests](../../crates/keel-router/tests/kv_tiering.rs)
exercise cascading reclaim and staged handoff with loopback fabrics. The
[replica tests](../../crates/keel-engine/tests/kv_tiering.rs) cover ordered
snapshots, pressure and cross-layout copies.

## Workload retirement and remote shards

A peer binding belongs to a node incarnation and an assignment generation.
Retiring a workload closes its connection and rejects imports through that
generation, even if a descriptor arrives for the first time after retirement.
The same daemon may restart with a fresh generation. The receiver connects
to its new Fabric. A delayed departure cannot retire the newer connection.
A single-replica cold rebuild invalidates only its listed regions.

A full pause includes logical regions registered by other coordinators that
contain shards on the paused member. It blocks new copies and waits for
existing readers and transfers. The dependencies view reports the same
regions. Compute-only pause still permits cache access. Striped pushes need
all physical ranks at each coordinator. A mixed placement uses the ordinary
planner. Transfers between two remote memory registrations relay through
bounded staging on the submitting Fabric. File operations still require
execution by the file owner.
