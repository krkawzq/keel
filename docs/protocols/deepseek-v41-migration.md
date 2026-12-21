# DeepSeek V4.1 master state, profile 2

The [model contract](../../crates/keel-models/src/deepseek_v41/migration.rs)
selects `keel.deepseek_v41.master`, version **2**, on [envelope v1](master-migration.md).
The [model adapter](../../crates/keel-models/src/deepseek_v41/migration/host.rs)
encodes owner images, replays updates into a passive shadow and verifies the
seal. The serving host must also validate participants, install the restored
components and complete the authority protocol.

## Model binding

The [deployment](../../crates/keel-models/src/deepseek_v41/deployment.rs)
owns model behavior. A release can replace internal implementations while
retaining this protocol only if the serialized state and its meaning are
unchanged. Both sides must derive every field from the actual deployment
and compare it exactly. Reject missing evidence. A locally supplied
placeholder digest never proves compatibility.

| Binding field | Inputs to compare |
| --- | --- |
| `model_id`, `checkpoint`, `tokenizer` | Serving ID, immutable checkpoint content identity, model options, tokenizer assets, special tokens, chat template, generation controls and output vocabulary. |
| `cache_layout` | Ordered registered cache domains, physical namespace, page sizes, coverage, rank order, sharding, slot geometries, packings, transfer planners, capability receipts and mapping contract. |
| `frontier_restore` | Model [frontier descriptor digest](../../crates/keel-models/src/deepseek_v41/wire.rs). Include all other negotiated replay extensions and policy constants in cache layout. |
| `job_codec` | Sampling, request envelope, constraint/grammar, tools, output initialization, policy metadata, media and vision schemas, SSE extension semantics and assigned model/preprocessor extras. |
| `billing` | Deployment namespace, logical block size, history domains, key derivation, usage continuation and reported-credit rules. |
| `worker_control` | Active Link method and payload versions, feature set, registration, capability receipts, execution groups, gateway return and planned session transition contracts. Check each live participant. |
| `policies`, `row_schemas` | Bound routing, QoS, eviction, recovery, usage and hook adapter identities and state versions. Include every row key and payload codec, field order, variant, unit, default and invariant. |

Use SHA-256 of each model-defined canonical input manifest. The frontier
digest uses its existing string form. For structured manifests use ordered
postcard records, sort named entries by UTF-8 bytes, keep semantically
ordered vectors in their original order and never hash Rust memory or map
iteration order. Release paths, node-local credentials and ephemeral listener
addresses belong to the host. A missing codec or unproven negotiated
extension blocks transfer, even if the two peers report equal versions.

The [binding builder](../../crates/keel-models/src/deepseek_v41/migration/binding.rs)
hashes the checkpoint configuration, safetensors index when present and all
top-level safetensors files by name and content. Both peers need immutable
assets. Plan for a full sequential read before capture. The synthetic model
uses the same config and tokenizer bytes as the mock launcher. Flattened
settings enter the postcard manifest as JSON bytes with recursively sorted
object keys. Listener overrides and billing snapshot file paths are local.
The static binding covers configured layouts and adapter versions. Compare
the live registration and mapping evidence separately at the participant
barrier. Matching offers alone do not establish active worker compatibility.

## Where the state comes from

The [master launcher](../../crates/keel-serving/src/serving/master.rs)
builds the Link runtime, router, hooks, gateway workers, admin and UI,
optional embedded preprocessing, telemetry and shutdown handlers.
[Live settings](../../crates/keel-serving/src/serving/live.rs) own a
separate revision, current, previous and startup images, admission and
worker updates. The router mailbox can execute a configuration closure
before the normal [runtime drive](../../crates/keel-router/src/runtime.rs).
Gate those writes and wait for outstanding fanout before S.

Capture at the enclosing owner boundary, including
[Router and RouterEndpoint](../../crates/keel-router/src/router.rs),
incoming RPC replies, timer decisions, chunk ticks, policy sampling,
reclaims, send outcomes and local rollbacks. A raw Link recording misses
local mutations. The administration snapshot is a projection. Neither
is a valid input to recovery.

## Authoritative inventory and restore order

The table numbers are stable profile IDs. The Rust manifest gives the
complete prerequisite list. Restore in table order, allocate identities
first and resolve cyclic references before making the base visible.
An empty carried section still closes explicitly. Fixed tables 1–3
cannot change during a transfer. Tables 4–19 accept incremental batches.
Field lists describe logical ownership. Duplicate derived indices must
agree with their owners or be rebuilt.

| ID and table | Primary key scope | Authoritative state and ordered changes |
| --- | --- | --- |
| 1 configuration | deployment and revision | Startup, effective and previous settings, generation, aliases, admission, group rules, model-specific inputs, policy and assigner configuration, tuning revision, overrides and confirmed stamps. Preserve reset and rollback semantics. Reapply local listener overrides separately. |
| 2 membership | node incarnation, assignment and replica | [Cluster](../../crates/keel-router/src/cluster.rs) inventory, device ownership, roles, tiers, registration receipts, execution-group epoch and complete member order, standby set, preprocessing capabilities, cache ownership and lifecycle baseline. No new identity during capture. |
| 3 layouts | domain, pool, region and mapping generation | [ClusterCache](../../crates/keel-router/src/cache.rs) global/native mappings, pool classes, quotas, tier links, physical allocation geometry, extent bounds, closed ranges, arena schemas, peer export identities and staging layouts. Confirm live descriptors with their owning worker. |
| 4 allocators | allocator namespace and owner | High-water marks for node/replica, groups, regions, pools, jobs, operations, chunks, vision, lease, ticket and transfer IDs. Carry reusable index generations and retired ranges. Never derive a safe next ID from live objects alone. |
| 5 participants | logical endpoint, incarnation and gateway instance | [Node session](../../crates/keel-router/src/router/session.rs) registration replies and identity, [gateway](../../crates/keel-router/src/router/gateways.rs) seed, issued and live request blocks, renewal results, lane identities, liveness, accepted and reported positions. Rebind addresses at activation. |
| 6 directory | domain, page incarnation, region and slot | [Page directory](../../crates/keel-pages/src/directory/mod.rs) page key, predecessor, depth, segment boundaries, copy ownership, backups, component coverage, pool membership and eviction order, variable payload spans, free sets, withheld slots and pin counts. Log seal, split, replace, evict, transfer, retire and reuse outcomes. |
| 7 grants | lease, pin, fill and ticket generation | [Leases](../../crates/keel-pages/src/directory/lease.rs), tables, private and boundary slots, implicit readers, source holds, fill holders and joinability, shared tickets, writer conflicts, publishing heads, loading and staging grants. Preserve both global and native identities. |
| 8 frontiers | domain, scope, group, slot generation, read/write grant | Checkpoint sessions, catalog anchors, fork pins, source proofs, frontier intervals and membership, reservation and commit status, pending captures, seal ranges and optional loads. Preserve the [model replay rules](../../crates/keel-models/src/deepseek_v41/replay.rs), including C2 evidence, SWA tail, protected end and Engram lookback. |
| 9 io_fences | executor incarnation, transfer or ticket, source lease | [I/O ownership](../../crates/keel-router/src/router/io_fence.rs) for pushes, pulls, loads, moves, captures, restores, failed-region quarantine, late receipts, held leases, sub-ticket barriers and outstanding retirement evidence. Only a matching receipt or actual provider fence can release memory. |
| 10 jobs | request, attempt and immutable blob reference | Preserve [PreprocessedJob](../../crates/keel-router/src/ids.rs) including trace, tier, priority, tenant, billing, token IDs, page and usage keys, media references, sampling, stream options, ingress, exact envelope, engine extra, output_init and policy_meta. Keep retry inputs while referenced. |
| 11 queues | queue, tier, FIFO sequence and request | [Prefill, Decode and resume queues](../../crates/keel-router/src/queue.rs), ages, wait reasons, remaining budgets, pins, quota charges, projected work, provisional placement, handoff location and offload staging. Carry waiters, deadlines and fairness progress. |
| 12 execution | request, attempt and owning lease | [Prefill, Generation, Cancelling](../../crates/keel-router/src/router/request.rs), allocation charges, pending leads, early bindings, push progress, first token/logprob, handoff tail and private state slots, activation, finish, retiring D, extension, release and retry counts. Preserve old and replacement identities simultaneously. |
| 13 media | request, vision attempt and worker blob | Placement, reserved pixels/bytes, VisionLedger, prepared embeddings and drop obligations. Preserve worker incarnation, digest, dimensions and exact token spans. Pin the worker stash through its last consumer. |
| 14 resources | replica, role generation, group and node | Home, base and effective assignment, locks, limits, tier slots, role history, permits, active and reserved sequences, KV debt, staging availability, load and group usage, prefill progress, preprocessing dispatch estimates and heartbeat ages. Verify against actual allocations. |
| 15 scheduling | model, domain, tier and physical pool | [Weighted service](../../crates/keel-qos/src/scheduling/queue.rs) ledger, bound service, worker contributions, cursor, group debt and loans, estimated costs, planner sustain/cooldown clocks, balancer pressure, resource policy decisions, reclaim backoff, prefixes and pending retry deadlines. Never rerun past policy decisions. |
| 16 accounting | request, attempt, namespace, partition and chain tip | [Accounting](../../crates/keel-router/src/router/accounting.rs), dispatch facts, observed/committed credit, publication depth, continuation, group totals, [billing](../../crates/keel-billing/src/lib.rs) domains, history contents and eviction order, [pending chains](../../crates/keel-accounting/src/session.rs), users, retained budget and prior values. Preserve stage, observe, commit, finish, trim and expiry order. |
| 17 chunks | chunk epoch, worker identity, chunk and revision | [Chunk service](../../crates/keel-router/src/chunk_service.rs) owners, locations, budget, retention order, inventory positions, worker acknowledgments, pending detach/expiry, dirty revisions and spill results. A rescan may rebuild hints only after preserving protected holders and rejecting stale locations. |
| 18 effects | participant, lane and operation sequence | [Outbox](../../crates/keel-router/src/router/outbox.rs), unsent and blocked actions, command payloads, intended generations, receipt status, per-target ordering, retry identity, RPC deduplication, cancel, media cleanup and usage obligations. Include actions still held by the router. |
| 19 management | original master epoch, operation key and event sequence | [Operation records](../../crates/keel-router/src/router/lifecycle/mod.rs), deduplication results, retained terminal records, scheduled liveness checks, stable loan ownership, hook delivery IDs, completed side effects and monitor resume positions. Keep old IDs scoped to their original epoch. Start a new event stream with an explicit predecessor cursor. |

### State outside the data stream

| ID and mode | Disposition and release condition |
| --- | --- |
| 20 transitions · Drain | Before S, finish or reversibly abort topology changes, replica recovery, role changes, unsettled loans, extent remaps, explicit KV evacuation, elastic freeze/import/park/resume, worker tuning fanout, chunk drains and non-idempotent external hooks. Inhibit new transitions through commit. Stable loans retain their owner, base and clocks in 14–15 and 19. Ordinary KV reclaim, loads and P/D handoff remain live. |
| 21 native_execution · Drain | Stop admitting unsupported private and leased native work. Require zero live [native permits and connector transfers](../../crates/keel-router/src/router/fleet.rs). Keep a retired identity floor or keep the native route disabled through fresh registration. Reject a required native route without this support. |
| 22 control_sessions · Rebind | Connect new authenticated endpoints before sealing. Rebind old logical names and request blocks to new sessions. Confirm fabric identity and fresh descriptor visibility before use. Never copy Link handles, DMA keys as proof of authority, socket FDs, thread handles or reply objects. |
| 23 indices_and_timers · Rebuild | Derive hash tables, reverse maps, region hints, slot scan caches, projections, scratch space, policy instances and timers from authoritative state. Keep FIFO order, service debt and deadline age. Invalidate endpoint-local worker caches and region announcements. |
| 24 gateway_streams · Local | A's HTTP socket, SSE writer, response mux, backpressure, admission permits and active preprocessing calls stay on A. Gate pre-submit work at F, wait for accepted submission replies and settle or explicitly bridge remaining RPCs. Keep cancellation routed to B by request block. Enforce combined admission budgets during drain. |
| 25 worker_memory · Local | Surviving workers retain weights, GPU/host/file KV bytes, model execution, RNG, CUDA graphs, parser, grammar, Engram, media stash, chunk bytes and ongoing transfers. A departing colocated worker and its exports must have drained before S. Rehome or drain any required blob on a retiring process. |
| 26 diagnostics · Local | Leave tracing, recent samples, process telemetry, diagnostic history buffers and log writers with their producer. Flush independently. Give B new sink and listener handles. Retain the old epoch as the provenance of old events. This excludes authoritative billing and management deduplication. |

## Rows and incremental replay

A [Row](../../crates/keel-models/src/deepseek_v41/migration.rs) contains
a stable Table variant, nonempty canonical key bytes, nonzero object
revision and either a complete nonempty image or a tombstone. Table
variants have zero-based postcard tags, while manifest IDs start at one.
The model owns each table's subrecord codecs. The `row_schemas` manifest
must specify the full field list, widths and bounds for each subrecord.
No unversioned serialization of router internals is permitted.

* A key encodes the subrecord kind and its scoped logical identity, including
  generation where IDs recycle. Distinct tenants, storage domains and
  attempts never alias. Large immutable tokens or blobs may be referenced
  by content ID and length only after verified installation.
* Emit rows in ascending key-byte order within each base section. No
  duplicate keys, tombstones or omitted mandatory singletons. A base
  revision may exceed one. Resolve back references after all sections close.
* Each batch describes the committed post-state of all affected keys. Use
  at most one change per key, including deletes. Retain a revision floor
  for deleted keys through the attempt. A new identity starts at one,
  an existing key advances by exactly one per changed batch. Reject a
  delete without an owner and any gap, wraparound or reuse without a new
  identity. Validate *after* staging all edits, including references to
  other tables. Intermediate state is invisible.
* At a common position compare the logical image using a fixed binary
  tree per carried table. Bucket by the first 16 bits of SHA-256(key)
  interpreted big-endian. A leaf is SHA-256 of the postcard tuple
  `(0u8, rows: Vec<Row>)` in canonical key order, excluding tombstones.
  Empty buckets share one leaf value. A parent is SHA-256 of
  `(1u8, left: [u8;32], right: [u8;32])`. Combine adjacent buckets
  in ascending order for 16 levels. The state root is SHA-256 of
  `(2u8, offer, transfer, through: u64, roots: Vec<[u8;32]>)` in
  carried section order. Bind the validated lane cut separately to
  the commit. Compute the base off-thread and update dirty paths as
  batches arrive. Do not rescan the entire directory at F.
* The framework checks frame order, profile, mode and row envelopes.
  The model's shadow implementation must validate actual payloads, key
  revisions, graph relationships, state root and exact participant set.
  Call `validate_changes` against the unmodified image for batch revision
  checks. The model shadow still owns transaction isolation and publication.
  The host must reject any owner it cannot restore.

### Component records on the wire

The inventory above describes logical ownership. A component can encode
several related tables in one versioned image. This keeps an allocation
and the grants it owns together. All 19 sections close in order, including
those whose records travel with another component.

| Key prefix | Component | Carrier table | Contents |
| --- | --- | --- | --- |
| 0 | `config` | 1 | Fixed settings and revision state |
| 1 | `usage_base` | 1 | Fixed logical accounting history at S |
| 2 | `cache_base` | 1 | Frozen native directories and base mappings at S |
| 3 | `topology` | 5 | Membership, assignments, participant identities, sessions and layout references |
| 4 | `cache` | 6 | Cumulative directory edits, current allocators, leases, grants and frontiers |
| 5 | `work` | 12 | Requests, queues, fences, allocations, media, resource counters and accounting |
| 6 | `resource_policy` | 14 | Resource policy state |
| 7 | `policy` | 15 | Scheduling state |
| 8 | `role_policy` | 15 | Role balance state |
| 9 | `usage_policy` | 16 | Billing session and bounded history edits relative to S |
| 10 | `chunks` | 17 | Chunk directory and retention state |
| 11 | `effects` | 18 | Ordered effect obligations |
| 12 | `ops` | 19 | Management, loans, transitions and fleet state |

Each component requires one length record even when its policy is absent.
The key concatenates the prefix byte and a big-endian u32 index. Index
zero stores the byte length as a big-endian u64. Subsequent indices hold
consecutive 64 KiB blocks with a possibly shorter last block. Shrinkage
requires explicit deletes. Reusing a block index advances its revision
past the deletion. The source compares the supplied component bytes at
each update and hashes only dirty buckets and ancestors. An unchanged
update consumes no position. A change to fixed configuration aborts
capture. The receiving adapter assembles each section into contiguous
buffers as it arrives and patches changed live blocks after validating each
batch. The adapter shrinks oversized live buffers before growing other
owners. A component retains at most one block or twice its final size
in its contiguous buffer, excluding allocator overhead and the separate
revision store. Immutable payloads can leave the revision store after their section
closes because they cannot participate in a live batch. The original
section root remains part of the final seal. The serving handshake requires
the `http-forward/v1` and `authority-ofd/v1` bindings and a successor HTTP address when gateways
are enabled. Older serving hosts cannot negotiate this handoff.
Hosts must also bar membership and layout changes even though
the containing components have mutable fields.

The host exchanges postcard `Packet<Row>` values. Tag 0 wraps a complete
`Frame<Row>`. Tag 1 carries `(Transfer, position: u64, part: u32, last: bool,
changes: Vec<Row>)` when a batch exceeds 1,022 rows. Fragment indices start
at zero. Each nonfinal fragment contains exactly 1,022 rows. The receiver
retains one contiguous transaction and advances only on final application.
Packets are limited to 64 MiB minus 1 KiB, component bytes to 16 GiB in
aggregate and seals to 65,536 lanes. Provision additional memory for
staging, retained revisions, tree nodes and reconstructing the final image.
An export failure invalidates the encoder for that attempt.

The model checks component membership, order, lengths, block continuity,
revisions and the root over the typed offer. The generic hello carries the
same binding as postcard bytes. The host provides an independently
reconciled seal to `finish`, which compares the entire lane vector in order.
Component importers must then decode the data, validate references against
the other restored owners and reject incompatible active state before
publishing the passive router. The model layer treats component contents
as opaque and cannot establish semantic correctness from a digest.

### Required cross-table transitions

| Trigger | Atomic result or ordering constraint |
| --- | --- |
| Gateway submits a job | Establish block ownership and immutable inputs before queue visibility. Account for staged usage and pins in the same transaction. A retry of the same submission returns its original result. |
| Prefill placement | Dequeue, reserve sequence and KV, acquire lease and publish command intent together. Record acceptance or rollback separately. Commit usage only at the original acceptance boundary. |
| Early Decode reservation | Bind the producer lease, D allocation, selected destination, transfer grants and command identity together. Preserve non-joinable fills. A superseding Prefill completion retires the old reservation before pull dispatch. An accepted preparation requires its cancellation acknowledgment. |
| Page seal or frontier publication | Record parent incarnation, full-page components, readers and depth before visibility. Join frontier writes with confirmed seal progress. Never infer a readable component from a requested copy. |
| Transfer resolves | Validate executor, incarnation, job, lease, ticket, mapping and recipient. Publish or invalidate the fill, settle readers, wake dependants and update counters together. Respect independent producer and decoder receipts in either arrival order. |
| Cancellation, retry or terminal | Change attempt ownership and enqueue cleanup atomically. Preserve retiring allocations and pending I/O after logical completion. Finish billing and release each ownership edge once. |
| Clock or maintenance | Replicate the actual expiry, eviction choice, slot change, cooldown or retry decision. Do not invoke B's time-dependent policy during replay. |
| Fixed-state change, worker failure or quarantine | Before commitment, invalidate the attempt and let A run recovery. After commitment, only B runs recovery. Never delay physical safety decisions to keep migration alive. |

### Examples at the final cut

1. A dispatched a prefix load. The source remains pinned, the command
   is accepted and no completion has arrived at F. B imports tables
   6–9 and 18. The worker reports success after activation. B verifies
   the inherited ticket, publishes the copy and releases the source once.
   A duplicate is already covered by the lane position.
2. A queued PrepareDecode, then the producer completed before delivery.
   Tables 7, 9, 11, 12, 14 and 18 describe a local rollback and a runnable
   pull. B must schedule it even without a new external wakeup. If acceptance
   is uncertain the allocation stays retiring.
3. A started streaming and committed cache credit. B takes over the lease
   while A keeps writing SSE. A client disconnect travels through the
   rebound gateway lane. B consumes the cancel and terminal receipt once.
   Replaying the old dispatch never bills or launches it again.

## Activation checks

Validate all live IDs against allocator generations, all region and reader
references against worker inventories, aggregate reservations against
leases and charges, and queue or execution ownership against request attempts.
Reconcile all participant lanes including old gateway instances. Compare
the preflight drain blockers again. The pending lead FIFO boundary depends
on the old endpoint's receive count. Resolve already received inputs at
the barrier and rebuild any residual lead against explicit report cuts.
A new endpoint's raw mailbox depth cannot stand in for the old ordinal.

The model's [job codec](../../crates/keel-models/src/deepseek_v41/serving_codec.rs)
illustrates why the profile belongs here. Preserve the actual negotiated
kind set. The full domain has MLA latent and index K on every page and
SWA state at handoff. The shorter domain cannot imply an SWA slot. Do not
retokenize prompts, rerender tools, reconstruct sampling from defaults or
recompute history keys under a new namespace. Verify each required
extension and the original output initialization before declaring B ready.

Keep a fence's issuing master epoch with each inherited obligation.
The existing [fence target](../../crates/keel-router/src/router/io_fence.rs)
includes that epoch, node ID, incarnation and assignment generation.
Changing the epoch in a pending proof would make it a different target.
Translate logical participant identities to new Link sessions, and keep the
original request, execution-group and fence identities for work already
accepted. A fresh gateway must not reset the issuer seed for inherited
request blocks. A new job must use the installed tokenizer and namespace
policy, while an existing job keeps its resolved page keys and tenant.
