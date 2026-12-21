# Page directory

`keel-pages` tracks the contents of the key-value (KV) cache. A
[`Directory`](../../crates/keel-pages/src/directory/mod.rs) answers prefix queries,
allocates slots and maintains ownership while copies are in flight. Its caller
chooses placement policy, translates slots into addresses and executes transfers.
See [KV cache architecture](../architecture/kv-cache.md) for the distributed path.

## Storage model

Page width must be positive for placement. With a zero width, `chain`
clears the output and produces no keys. The router skips that domain.
`ResumeInput::key(position)` returns `Option<CheckpointKey>`. Skip
publication or reuse on `None`, which indicates missing full-page keys,
an invalid width or a position outside the prompt. A restore also requires
`ResumeInput::valid` so that the final prompt token executes.

| Object | Scope and invariant |
| --- | --- |
| `PageKey` | Identifies a full page together with its entire prefix. The hash table indexes the low 64 bits and compares all 128 bits. |
| `KindId` | Identifies one component of the cached state. A directory supports up to 64 kinds. |
| `RegionId` | Names a fixed number of descriptors of one kind. A descriptor names either a fixed slot or one byte allocation. A `SlotId` combines a region and a slot index. |
| `PoolId` | Groups quotas across regions. Several pools can share a region if their quotas fit. Every pool must provide every `EveryPage` kind. |
| `LeaseId` | Holds a request's page tables, cached path, private slots and references to pending loads. |
| `PinId` | Keeps a cached path resident without allocating page tables for execution. |
| `Ticket` | Reserves resources until the caller reports the outcome of a load, migration or evacuation. |

A registered page has one owner for each `EveryPage` kind. Each optional
`Boundary` kind has at most one owner. A `Request` component starts
private to its lease. A complete [checkpoint](#request-checkpoints) can
take ownership of its data and private tail before lease release. A successful promotion can change the owner while another lease or
transfer still reads the old slot. These readers retain the old bytes until
the last reference leaves. Capacity planning must include such temporary
copies and pending destinations.

The [compressed topology](../../crates/keel-pages/src/topology/prefix.rs) stores
parents, branch edges and start depths. The directory payload holds the
physical page range, pins and lease stops. Each (segment, pool) pair has a
[member record](../../crates/keel-pages/src/directory/membership.rs). Active
and parked lists link the member IDs directly. Pinning removes a record
from its list without destroying its membership. On merge the surviving
segment inherits the parent’s position in shared pools.

## Arena allocation

A fixed region uses an intrusive free list and a fresh-slot cursor. Batch
allocations of at least 16 fixed slots prefer a contiguous run from the fresh
tail when available, and sort recycled batches in ascending physical slot order
so transport transfers coalesce contiguous page extents.
Call `Directory::configure_arena(region, bytes, align, max_object_bytes)`
after creating a region and before assigning any pool quota to use
[contiguous byte storage](../../crates/keel-pages/src/pool.rs). Backing
storage must already exist at the requested alignment on every rank.
All regions of a component kind agree on storage class and payload limit.
The offsets are relative to the corresponding backing on each rank.

A byte arena has two independent limits. The slot count bounds live
descriptors. The registered byte length bounds their aligned ranges. A
pool sharing a region receives the same proportion of the aligned byte
budget as its share of descriptors, rounded down to whole alignment units.
`pool_kind_quota` counts descriptors. `writable_capacity` counts maximum-size
writes when empty. `available` also accounts for current fragmentation.
`can_fit` checks one known payload including contiguous space and quota.
`arena_stats` reports per-region occupancy and the largest physical hole.
`byte_quota` reports the pool's reserved bytes including outgoing moves.
The allocator stores free ranges in offset and size order for best-fit
allocation and immediate coalescing. Neither index touches the payload.

A new write receives an exclusive `span(slot)` with a capacity and zero
valid bytes. After every rank has stopped writing, call
`commit_span(lease, slot, generation, len)` once with the generation from
the original grant and the agreed positive payload length. A descriptor
can be reused within the same lease. Reopening a private state also
advances its generation. A restored inventory receives fresh local grants. Only then can a page be sealed. Commitment releases whole trailing
alignment units and reduces the exposed capacity to the valid length.
Never reuse a page table's provisional capacity to write into a sealed
page. A fenced private state can be reopened under its exclusive lease
with `reopen_span`, which retains only the committed capacity. Resolve its
new address view before resubmission.

Fills, migrations and evacuation reserve the source's valid length.
Admission reserves full-size writes first and places smaller fills in
descending size order before publishing any fill or ticket. Failed
reservation unwinds the batch. A descriptor remains charged until its
last physical reader or transfer has finished. See the
[arena tests](../../crates/keel-pages/tests/arena.rs) for byte-pressure,
reuse and failure cases.

## Scoped prefix index

[`topology::PrefixTree<S, C>`](../../crates/keel-pages/src/index.rs) uses its
own instance of the compressed topology with caller-defined scopes and
[metadata columns](../../crates/keel-pages/src/topology/meta.rs). It
needs no region, workspace, lease or physical page. Each scope keeps
separate branches. Aligned blocks of 32 chained keys can share storage
across scopes. Only the keys are shared. A record owns a range ending at a
point within a segment and has links in the scope LRU and the global LRU.

The column type `C` implements `MetaAttachment`. Use `Inline<V>` to keep a
small `Copy` value directly in a record. `PrefixIndex<S, V>` names this
specialization. Use `MetaColumn<T>` for independently owned values, or
combine both as `(Inline<u64>, MetaColumn<String>)`. The
[usage example](../../crates/keel-pages/src/topology/mod.rs) attaches a
timestamp and a label to one range. Each column shares the record's
lifetime and both recency orders.

- `lookup` returns the number of leading pages accepted by a predicate.
  `visit` also supplies each matching half-open range and value.
  `visit_records` exposes the storage handle. A side column's `RecordId`
  follows a surviving range through a split or merge. After overwrite or
  eviction, `get` returns `None` even when another record reuses the row.
- `assign` replaces the values on a supplied path, cloning the input for
  each additional range. `assign_with` constructs a value per range,
  deepest first, and supports values without `Clone`. Shorter updates leave
  deeper records and their recency intact. `observe` reads before assigning.
  Overwrite and eviction drop each retired side value immediately.
- `oldest` returns the global tail's scope and value. `oldest_in` reads
  one scope's tail. Neither operation updates recency.
- `trim_bounded` applies page and record limits within one scope.
  `sweep_bounded` also accepts a global byte limit. Both expire stale
  records before charging other removals to capacity pressure. With
  monotone values, the oldest survivor determines whether more work is
  needed. Zero budget probes pressure without removing records.
- `IndexReclaim` reports expired and capacity-evicted pages and records
  separately. If `more` is true, schedule another pass. The budget counts
  whole runs, with at most one additional tail probe. Removing a long run
  can release multiple key blocks. Ancestors stay ahead of descendants.
  `trim` runs to completion and `sweep` bounds global evictions by count.

For timestamp values, write with a monotonic clock. A write of 100 pages
at time 1 followed by 20 pages at time 2 leaves pages 20 through 99 at
time 1. Filtering for values at least 2 returns 20 pages. Reads do not
refresh values. See [model accounting](../concepts/prefix-caching.md#physical-isolation-and-logical-accounting).

### Index memory and pressure

Three constant-time readings serve different purposes.

| Reading | What it counts |
| --- | --- |
| `size()` | Live records and logical pages, counting the same keys once for each scope that covers them |
| `active_bytes()` | Live records, nodes, occupied hash entries and branch storage, references to key blocks and the backing buffers of those blocks counted once across all scopes |
| `memory()` | Allocated heap capacity including spare slab entries, hash tables, spilled children, key blocks, references and free lists |

Use `active_bytes()` for eviction decisions. Slabs and tables keep spare
capacity for reuse, so `memory()` can stay high after a successful trim.
For an empty index the active charge is zero. Both byte counts include
metadata rows and exclude allocator overhead, transient work buffers and
external payload storage such as the bytes behind a `String` handle.
Measure process RSS separately when sizing a deployment. The
[pressure tests](../../crates/keel-pages/tests/index.rs) exercise
overlapping expiration and capacity limits, scope isolation and reuse.

### Scoped snapshots

[`write_snapshot` and `read_snapshot`](../../crates/keel-pages/src/index/snapshot.rs)
stream records over `std::io` with caller-supplied codecs for the scope and
value. Use `|_, _| true` for all records or select by scope and value.
An excluded span also removes its descendants. A partial run never exports
hidden keys from the shared block. A full aligned block of 32 keys is
written once per stream and can be referenced by subsequent records.
The final chained key identifies the entire block, independent of its
in-memory slot. References must point to an earlier complete block. The
file contains the selected ranges, keys and encoded metadata. Restore
assigns new column identities, so a previously issued `RecordId` cannot
access the restored values.

The global order runs from newest to oldest. Each record references an
earlier predecessor or the scope root. A continuation shares the previous
segment. Restore reconstructs segment lists and both recency orders directly,
including ties. It returns a new index and rejects forward references,
cross-scope edges, ambiguous branches, truncation and excess page or record
counts. `read_snapshot_bounded` also checks an active byte limit after
each key block and record. It stops at the first overage without consuming
the remaining stream. The caller owns the integrity check and storage publication. See
[round-trip tests](../../crates/keel-pages/tests/index_snapshot.rs) and the
[maintenance procedure](../operations/administration.md#restart-with-prefix-history).

## Lookup and pinning

The directory compresses runs of pages into tree segments. Node zero is a
virtual root with no storage. A branch can occur only at a page boundary.
A lease pins the path from its stopping node to the root, excluding the root.
When a new branch splits a segment, the directory redistributes the leases
that stop in it. A lease ending before the fork does not pin the new suffix.

`query(keys, need)` requires keys in prefix order. Because every registered page
has all its predecessors, the directory first probes the last key. A miss
requires at most logarithmically many further probes to find the deepest
registered page when no extent exclusions are active; while an extent is
excluded, the directory falls back to a linear scan over the prefix keys. With required boundary kinds, the directory then walks
backward until one page has all of them. In the worst case that walk scans
the entire hit. The result distinguishes `deepest` from `usable`.

`Directory::read_view()` borrows the lookup tables for concurrent queries.
Keep that borrow within one read phase. The owner can cache physical results
against `mutation_epoch()` for the same directory instance and inputs.
Publication, removal, copy movement, extent visibility changes and image
installation invalidate the revision. A lease or pin that changes only
reference counts can leave the revision unchanged. Check frontier access,
free space and transfer routes separately. Linux uses best-effort transparent
huge page advice for whole system pages within large metadata slabs.

A query leaves the directory unchanged. A scheduler that needs to protect a
queued hit can call `pin_prefix` and later `unpin_prefix`. Admission still
checks the chosen depth and the actual workspace capacity.

## Lease lifecycle

Serialize directory mutations on one thread or under a lock. Keep the
following sequence together through source selection, then let transport run
outside the critical section.

1. Call [`admit`](../../crates/keel-pages/src/directory/lease.rs) with the
   chosen prefix depth, required boundary kinds, workspace, number of new
   pages and private slot counts. Include space for the uncached prompt,
   partial tail and initial decoding allowance in `new_pages`.
2. Read the lease's page tables, boundary slots and loads. For each new load
   select a readable source of the correct kind from `locate`. The ticket
   protects the candidate slots present at admission. A later query may also
   list slots outside that reservation. If `has_alternate_sources()` is true,
   the router uses `bind_load_sources` before dispatch to keep only the
   selected physical sources pinned. A frozen backup cannot delay a drain
   solely because it appeared in the candidate list.
3. Submit copies only for loads owned by this lease's ticket. Wait for all
   referenced tickets before consuming the destination bytes. Check
   `load_failed()` and `broken()` when resuming.
4. Use `grow` to extend the tables and `alloc_private` for additional private
   state. After a full page and any associated snapshots are complete,
   `seal` registers the next page in order. A duplicate key follows the
   existing path. A mismatched predecessor returns `ChainMismatch`.
5. Call `release` once physical users have finished. It frees unsealed and
   private slots, drops load holds, unpins the path and returns usage. Even
   a broken lease needs release.

An `Exhausted` admission creates no lease or fill hold. Synchronous reclaim may already have made progress. Recheck
capacity before retrying.

### Request checkpoints

A [request tree](../../crates/keel-pages/src/catalog.rs) represents branches
at committed token positions. An active leaf advances in place. Freezing
a leaf makes it a potential parent for multiple children. Eviction can
remove a checkpoint's payload while its branches remain live. Structural
nodes with fewer than two remaining children collapse. Generational node
IDs are valid only within one directory.

To publish a reusable state group, fence all writes and transfers, then call
[`checkpoint`](../../crates/keel-pages/src/directory/checkpoint.rs) immediately
before releasing the producer lease. The caller supplies the complete set
of saved private components required by the restore format. Each
`Coverage::Request` kind must be present exactly once. The directory
rejects a request component as a page boundary or an inventory entry. A successful
publication takes ownership of these slots and, for a dependent group, each
partially filled page at the cursor. A duplicate publication keeps the
existing checkpoint. Release the producing lease in either case. Ordinary
handoff snapshots with request-specific generation state remain private.

For example, a checkpoint at position 390 with 128 tokens per page depends
on three complete pages and a six-token tail. To fork, select candidate
positions with `checkpoint_positions` and verify the authorized scope, format,
position, prefix key and tail digest with `find_checkpoint`. Exact matching
includes media digests. The caller checks that this position is a legal
restore point for the engine. Each child can share the three read-only
pages and needs a separate writable copy of the partial page and state.
A self-contained group can resume without those page dependencies.

- `read_checkpoint` returns protected source addresses and a single-use read
  handle. A dependent group pins its prefix while the read is active.
  Always call `finish_checkpoint_read` after the final physical access, even
  on cancellation. An invalidated read reports `Broken` and releases the hold.
- `steal_checkpoint` consumes an unshared leaf in the same workspace, handing
  its slots to an exclusive writer. It requires direct binding support from
  the engine. Active readers, child branches and a variable tail already
  shrunk to its committed length prevent this transfer. Such a tail can
  still be copied into a new reservation.
- Pool and scope limits can trim idle groups. Under pressure, reclamation
  drops the least recently used eligible group of the requested kind before
  scanning page segments. Request-only pressure stops when no idle group
  remains because prefix eviction cannot free a request slot. A prefix can move between tiers while its checkpoint
  is idle. Unregistering a required page invalidates its dependents. Independent
  checkpoints survive. On region failure, other members of an invalidated
  group stay reserved until all readers finish.

Physical snapshots exclude request checkpoints and require all reads to
finish. See [checkpoint tests](../../crates/keel-pages/tests/checkpoint.rs)
for failure, split, cancellation and capacity scenarios.

### Shared fills and completion

Two requests that need the same `(PageKey, KindId, workspace)` and
the same payload length for byte-backed data can share a
single [fill](../../crates/keel-pages/src/directory/fill.rs). One lease may
wait on a shared ticket for a page and own a separate ticket for a boundary
snapshot. Releasing the first lease does not cancel another holder's load.

When a producer cancels, call `invalidate_load(ticket)` before notifying
its waiters. This removes the failed fills from lookup so a later request
can allocate a fresh destination. The old ticket still protects the
original sources and destinations. Even a late success cannot publish
the cancelled fill.

Call [`finish(ticket, ok)`](../../crates/keel-pages/src/directory/ticket.rs)
once after the copies have stopped. The directory checks each reservation
against the current page and slot state. A failed migration returns the
destination and preserves a valid source. A failed fill keeps its destination
reserved until its last holder leaves. A late, duplicate or unknown ticket
returns `UnknownTicket`. The generation in the ticket prevents a stale
completion from acting on a reused table entry. Controllers that notify
shared waiters use `finish_checked` to distinguish a successful copy
from a fill that actually became readable.

### Read-only workspace copies

The router scores workspace locality by counting consecutive pages with
all `EveryPage` kinds in the candidate's own regions. A certified resident
path can establish the start of that count. For a set of candidates in
one cache domain, the router can share a single scan of the remaining
pages. Each candidate joins the scan where its certificate ends and drops
out at its first missing kind. The public slice API checks the certified
keys directly because callers can supply keys without a hash chain.

At split prefill release, `retain_hot_prefix` can preserve an already
verified reader after ownership has moved to another workspace. Only
reused full pages among the first eight qualify. The mechanism reuses
existing slots and the original page incarnation. There is no additional
copy job, independent branch or change to the physical key. Failed and
incomplete loads, broken or conflicted leases, draining regions and
variable-sized components do not qualify.

Each workspace keeps a recency list per fixed-size component, capped at
the smaller of 128 slots and one sixty-fourth of its writable slot quota.
Retention pauses below one sixteenth free. A new workspace backup requires
fewer than two existing backups of that component on the page. Pressure
can drop idle copies even when another workspace pins the logical prefix.
A reader or in-flight transfer keeps its physical slot until its fence.
Losing the primary can promote a surviving copy. Eviction of the logical
page retires all its copies through the same segment tree.

## Reclaim and evacuation

A workspace stores pages used during execution. A persistent pool retains
pages between uses. A pool's optional `next` must be persistent and the chain
must be acyclic. The [default placement policy](../../crates/keel-pages/src/placement.rs)
prefers the source region, then an eligible region in the source's locality
group, then the eligible region with the most free space, breaking ties by
the lowest region ID. `Directory::set_region_locality` assigns the group. The
router tags workspace and persistent regions at registration. If a host
lacks a local destination or its local quota is full, the largest eligible
remote region may receive writes from multiple hosts. Cluster reclamation
and evacuation filter unreachable destinations before placement.
During a [finish drain](../architecture/node-management.md),
`Directory::grow_finishing` can extend an existing lease in a read-only
workspace. Each requested component must fit a single eligible region.
The ordinary allocation and growth paths still reject cordoned regions.

`Directory::reclaim_bounded` limits reserved component copies within a
scan. A partially scheduled node keeps its remaining owners eligible for
subsequent passes. See [write-back pressure](../architecture/kv-cache.md#write-back-pressure). A blocked variable move
requests room for one payload of its actual size downstream.

[`reclaim`](../../crates/keel-pages/src/directory/evict.rs) scans a pool's
least recently used segments with bounded LRU-K frequency protection: cold tail
segments (`hits == 0`) are evicted immediately, while reused shared prefixes
scan up to 8 predecessors for a colder one-off victim and decay their hit
credit on each rescue so abandoned prefixes age out cleanly. It stops at
`max_nodes`, when the target fits, or when pending transfers or a downstream
pool require attention.
Use `reclaim_for` to target a known payload. `target_free` counts objects of
that size. Only `ReclaimProgress::Ready` confirms immediate availability.
A blocked result identifies the downstream pool, actual component kind and
payload size when applicable. Retry after progress and check the result
again before allocating. Each `Move` carries its absolute zero-based page
index and component kind independently of copy order.

- Within a shared region, a quota change can move ownership without moving
  bytes. A downstream pool can discard unsupported boundary state.
- Cross-region moves reserve destinations and return slot pairs grouped by
  ticket. Only `freed` counts immediately available slots. A `blocked` pool
  needs downstream reclaim before the caller retries.
- At the end of the chain, reclaim unregisters leaves. It parks internal
  nodes until they can be removed without breaking a descendant's prefix.

Busy hot backups count toward the source scan budget. Downstream victim
scans, pool lookahead and ancestor checks share a limit of 1024 per pass.
These limits count candidates. Inspecting a compressed segment can still
require visiting every page and copy in it. Blocked scans resume across
calls without changing the segment LRU order.

When every downstream tier is full, parked ancestors or pinned residents
in the terminal pool can prevent progress. A queued prefix may need the
very workspace slots that would let it release its pins. If all terminal
members are off both LRU lists, reclaim checks for occupied writable quota
and waits for inbound tickets to settle before treating the pool as pinned.
Reclaim can then unregister an independent source leaf that frees the
requested component. The leaf must be unpinned, with no lease stops,
moving copies or physical readers in any tier. `pressure_pages_removed` counts these pages within
`pages_removed`.

For nonterminal prefix segments, an optional [eviction policy](../design/kv-eviction-policy.md)
can request early discard before downstream allocation. Both synchronous
and bounded reclaim enforce the same ownership and reader checks.

For planned removal, check `region_in_use` after excluding new reads and
writes. It accounts for fill and move tickets, checkpoint readers (including
invalidated checkpoints), physical fork pins, and host frontier fences.
Outstanding frontier grants retain their directory until the corresponding
receipts settle, even if all pools have left. Use `pin_page_for_fork_where` to grant
only the selected sealed-page sources. A cordon on any component of a host
frontier pool blocks writes to that pool until every component is writable.
A frontier read holds its original slot through completion, even after a
tier move. Restore accounting and read completion check both that slot and
the logical group generation. This lets a retired group reject late reads
without scanning the reader table on each eviction.
Check active execution leases separately before tearing down a workspace.

For evacuation, mark a region draining and call `evacuate_region` with
a cursor and scan and move budgets. The caller can require persistent backup
before dropping a duplicate. A completed pass can still report pinned,
moving or unsupported slots. Check those counters and all outstanding
tickets before retiring the backing memory.

### Fixed page extents

Use `Directory::exclusion_generation` to check all proposed ranges before
closing the first kind of a multi-kind workspace. It returns the generation
that exclusion would produce and leaves the directory unchanged. Keep
exclusive ownership through the subsequent calls to `exclude_extent`.

`Directory::exclude_extent` closes a half-open slot range on a fixed
region with a single pool share. One exclusion may be active per region.
The returned mapping generation identifies this drain. Fresh and recycled
slots outside the range remain usable. A prefix crossing an excluded copy
is conservatively shortened for new admissions and prefix pins. Fork
grants skip excluded copies and new readers cannot join a pending fill
whose destination is closed. Existing readers retain their grants. Drive `evacuate_extent` with the generation, a bounded scan and a persistent
destination. Settle each copy ticket before treating its source as free.

Wait for `extent_drained`, retire old transport registrations and graph
references and obtain positive peer fences before `include_extent`.
Reopening advances the generation again. The engine's `KvPool` helper
also checks local mover quiescence and quarantine. The caller must coordinate
the directory and engine views and supply the external fence. The range
operations change allocation eligibility only. They do not unmap device
memory or credit released HBM.

## Failure and reconstruction

[`fail_region`](../../crates/keel-pages/src/directory/fail.rs) removes the
failed slots. Losing the last copy of a required component unregisters the
page and its descendants. Leases using the failed region or a removed path
become broken. Loss of optional boundary state can shorten the usable hit
while preserving the page chain.

Failure clears the resident prefix and unlinks the region from each pool's
allocation order. Surviving regions keep their relative order. Adding a
failed region to a pool returns `UnknownRegion`. An unknown pool reports
zero occupancy, availability and eviction counters. Bounded reclaim returns
`Impossible` for an unknown pool or kind without starting any transfers.

The router uses `Directory::add_region_recycling` to register a replacement
under a fresh region ID. It can reuse an equally sized failed region's
descriptor block once all references to that region have drained. These
include broken leases awaiting release, shared fills, transfer tickets,
fork and checkpoint readers, and frontier fences or quarantine. Activity
in unrelated regions does not block reuse. Old slot IDs stop resolving
when the block changes hands. If no block qualifies, registration appends
a new block subject to the directory's slot limit.

### Online master migration

With the `serde` feature, use
[`Directory::migration_export`](../../crates/keel-pages/src/directory/migration.rs)
at a stable owner boundary. Pass the same monotonic reference used by
the enclosing [master migration](../protocols/master-migration.md).
The image includes live and broken leases, private tables, pins, shared
fills, tickets and their physical holds, checkpoints and frontier grants.
It preserves page incarnations, allocator generations, free lists, pool
ordering, mapping generations, excluded extents and byte spans. KV bytes
and physical access rights stay with the workers.

Construct a fresh target with the same ordered coverage and configured
placement and eviction policies. Call `migration_import(bytes, reference)`
with the target instant corresponding to the source reference. The codec
rebuilds lookup tables, tree edges, reverse quota mappings, catalog and
frontier indexes. It validates the candidate before replacing target state.
Read grants keep their original identities. New checkpoint readers start
above the imported issuance floor. Arena-local allocation tokens stay
local. A pool that lost all its regions can still own a retired identity.
Use `migration_pool_class`, `lease`, `migration_has_pin` and
`migration_has_ticket` to reconcile router bindings before activation.

For large directories, `migration_export_to(reference, writer)` and
`migration_import_from(reader, byte_length, reference)` stream the same
image through 64 KiB buffers. The payload is a versioned postcard image
with a BLAKE3 checksum. The host must authenticate and bound each part
before decoding, discard partial writes and keep the source immutable
during serialization. Each export traverses the directory. The enclosing
owner coordinates incremental changes, worker inventory checks and the
authority barrier. Import alone grants no permission to schedule work
or release outstanding I/O.

The private `KLPAGES` version 4 codec starts with independent 512-page
blocks. Each run has a complete first page and both incarnations. A
successor needs only its 128-bit key if all other fields follow the
expected physical and generation order. An exception starts a new run.
This keeps the bulk of the page slab stable during appends. Changes to
earlier variable-length records can still shift subsequent byte offsets.

After the directory header the codec writes each live region's touched
prefix in physical address order. Each block describes up to 4,096 slots
as runs of exact descriptors with constant, ascending or descending first
words. The payload retains recycled links in their allocator order, closed
holes, ownership bits and reader counts. The receiver reconstructs chunk
mappings, alignment padding, failed ranges and never-issued suffixes from
validated geometry. An untouched suffix may use demand-zero storage until
allocation. Budget for the full dense address range and its eventual
resident memory even for a tiny image. Both peers require the same format.
The page row stores four inline copy IDs followed by a spill reference.
Bind the inline width with `Directory::migration_copy_width()` when negotiating
a transfer. Two-copy images and deltas are incompatible and are rejected
before decoding. The mutation revision stays local to each instance.

#### Cumulative directory updates

A `DirectoryCopy` is bound to its originating capture. Stopping the
journal invalidates all outstanding copies, even when a later capture has
the same geometry. Discard a cancelled copy and start from a new one.
Both the sliced copy and final repair omit child lookup tables, including
wide root fan-outs. The receiver rebuilds them from the segment rows.

During the same owner turn as the base cut S, call
[`migration_start_delta()`](../../crates/keel-pages/src/directory/migration/delta.rs).
Export with `migration_delta(reference)` using the original reference at S.
Each export includes all writes since S, including releases and index reuse.
Intermediate exports leave tracking active. Stop it with
`migration_stop_delta()` on abort or after the final handoff. Changing
a region mapping, capacity, pool layout or ownership configuration requires
a new attempt.

The private `KLPDIFF` version 2 payload contains ordered indexed rows for
pages with incarnation columns, segments, memberships, spill records and
slot descriptors. The source records modified indices and appended ranges.
A mutable borrow of an entire slab marks every row. The remaining metadata,
including variable byte arenas, active grants, catalog and frontiers, travels
in full. Budget for this metadata, the accumulated writes, and any growth
of slabs and lookup tables. The checksum detects corruption. The host binds
the exact base, transfer, payload and cut to the authenticated session.

Before freezing the source, import S into an isolated shadow. Apply the
final cumulative update once with `migration_apply_delta(bytes, reference)`
using the target's S reference. The receiver updates affected page keys
and segment edges, rebuilds grant indexes and checks quotas, free list
links and references on both sides of changed records. It mutates the
shadow in place. Discard the entire shadow on any failure. To compare
multiple cumulative exports, apply each to a separate copy of S.

#### Directory scale test

The ignored CPU stress test uses ten persistent pools and twenty workspaces
with two EveryPage kinds. It seals 512-page chains and simulates successful
transfer receipts to spill excess pages. It drops the source after export
and checks sampled physical owners after import. The timings exclude GPU
data, network traffic and router state. Scale only on a host provisioned
for the source, image, target and temporary validation memory.

```sh
KEEL_BENCH_SLOTS=3000000 KEEL_BENCH_STORAGE=1500000 KEEL_BENCH_PAGES=1000000 \
  cargo test --release -p keel-pages --no-default-features --features serde \
  --test migration_scale -- --ignored --nocapture directory_round_trip
```

To measure how many 64 KiB image blocks change after one page append,
replace `directory_round_trip` with `append_one_page`. This test keeps
both images in memory and uses `KEEL_BENCH_PAGES` only.

### Physical snapshots

Stop admissions, release all leases and pins, and finish all tickets before
calling [`Directory::snapshot`](../../crates/keel-pages/src/directory/snapshot.rs).
It returns `SnapshotError::Busy` while any of these operations remain live,
including broken handles awaiting release. Keep the backing storage stable
until metadata and bytes have both been saved.

```rust
let entries: Vec<_> = source.snapshot(|pool| pool == retained_pool)?.collect();
// The caller verifies the backing data and remaps any changed slot IDs.
let report = destination.restore(&entries)?;
```

The predicate selects persistent pools. Use `|_| true` for all persistent
pools. The iterator emits one `Restored` per selected owner, in parent-first
order, and can stream directly to an inventory writer. The `serde` feature
enables serialization of `Restored`. Each page needs
all required kinds in the selected pools. A gap omits that page and all
its descendants. Missing optional boundary state only affects the
corresponding boundary lookup.

The inventory contains metadata only. Each byte-backed entry includes
its span. Restore checks alignment, bounds, overlap and quota, reserves
the exact range and creates a fresh allocation identity. Remap the span
along with the descriptor if the physical location changed. A slot ID is valid for physical
reuse only after its contents, geometry and cache domain have been
verified. Discard entries for lost bytes. For a cold physical start, leave
the directory empty and use the [independent prefix index](#scoped-prefix-index)
for historical coverage.

Each `stamp` is a relative LRU rank within one pool. Active members rank
ahead of parked members. Restore rebuilds active lists, drops stale
memberships, and uses the newest rank when filtering collapses segments.
Live handles and parking state do not persist.

[`restore`](../../crates/keel-pages/src/directory/restore.rs) accepts an
inventory of existing persistent slots in a configured, empty directory.
The first accepted report fixes the slot, component and predecessor. Only
complete chains reaching a root survive. Inspect rejected reports and
orphaned pages separately. The caller must supply trustworthy slot contents
and persistent storage metadata.

For diagnostics, use `check_invariants`, `pool_stats` and `slot_state`. The
[model tests](../../crates/keel-pages/tests/model.rs) and
[two-phase tests](../../crates/keel-pages/tests/two_phase.rs) exercise
interleaved leases, eviction, failure and out-of-order completion. See
[prefix caching](../concepts/prefix-caching.md) for page identity and accounting.
