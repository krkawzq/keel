# KV eviction policy for chained pools

When pressure selects an idle prefix segment, the directory can free it
before reserving space or issuing a copy downstream. The policy is optional.
The [configuration reference](../reference/configuration.md#model-and-routing)
covers the managed router setting. The [metrics reference](../reference/metrics.md#physical-pools-cache_pools)
defines the counters.

Suppose a lease ends at minute 0 and the idle limit is 30 minutes. Reclaim
at minutes 5 and 20 moves the segment through two pools. At minute 35
reclaim can discard an eligible leaf even if the next pool is full. A lease
ending at minute 28 would give an idle time of 7 minutes and allow another
move.

This is a retention decision under pressure. There is no timer, expiry
queue, lookup filter or inventory scan. An idle entry can remain readable
indefinitely without reclaim. Even under pressure the time until inspection
depends on the pool, pins and movement between tiers.

## Ownership and extension

| Owner | Decision |
| --- | --- |
| Router [`CachePolicy::plan_reclaim`](../../crates/keel-router/src/policy.rs) | Which pools need background work and how much space to request |
| [Directory membership](../../crates/keel-pages/src/directory/membership.rs) and [LRU links](../../crates/keel-pages/src/topology/lru.rs) | Which physical pool member is eligible next |
| [`EvictionPolicy`](../../crates/keel-pages/src/eviction.rs) | Whether to try discarding that segment before a downstream move |
| [Directory reclaim](../../crates/keel-pages/src/directory/evict.rs) | Validate ownership, maintain the prefix tree, reclaim slots and issue tickets |
| [`Placement`](../../crates/keel-pages/src/placement.rs) | Choose a reachable destination region when allocation is needed |

Implement `keel_pages::EvictionPolicy::decide` to return `FollowChain` or
`TryDiscard`. The candidate supplies directory-local source and destination
pool IDs, logical page count, leaf status and elapsed idle time. A single
segment can contain several component kinds and span several pools. The
kind triggering the scan alone cannot describe which copies would disappear.

The view takes constant time to construct. The callback runs on the
directory owner thread or under the local cache lock. Keep it bounded,
nonblocking, allocation-free and safe to repeat on retries. Neither action
can veto reclaim, change the destination pool or override a pin.

- `Directory::set_eviction_policy` accepts an optional boxed rule independently
  of placement. Pass `None` to disable early discard. The managed router
  represents this state as `"disabled"` and rejects a numeric zero.
  For a positive duration `IdleExpiration` requests discard at or above the limit.
- [`LocalCache::with_eviction_policy`](../../crates/keel-engine/src/cache/local.rs)
  installs a rule before sharing a standalone cache.
- Set `RouterConfig::eviction` to `EvictionFactory::idle(limit)` or
  `Some(EvictionFactory::new(...))` for a custom factory. Its closure receives
  a cache domain and returns a separate boxed policy for each directory.
  [`ClusterCache`](../../crates/keel-router/src/cache.rs) applies the factory
  to existing domains, new domains and replacements after the final region
  and physical grants retire. Clone the current router config when tuning
  unrelated limits to preserve a custom factory.

## Logical idle time

Each [physical prefix node](../../crates/keel-pages/src/directory/mod.rs)
stores one `u64` monotonic time offset shared by all pool memberships.
This field occupies space even when the rule is disabled. Pages, slots
and membership records carry no timestamps.

An admitted, unbroken lease counts as demand through its release, including
early cancellation. The [release path](../../crates/keel-pages/src/directory/lease.rs)
uses one clock sample for the existing deepest-first unpin walk. It
refreshes each registered segment before a pending merge, including
ancestors still pinned by another lease. Newly sealed pages stay protected
through release. A partial hit can refresh a whole compressed segment.

| Event | Timestamp rule |
| --- | --- |
| Lookup, queue or fork pin, failed admission, rollback, broken lease | Preserve the previous tick |
| Fill completion, promotion, backup, relabel, migration, retry, park or unpark | Preserve the tick even when physical LRU order changes |
| Split | Both inherited pieces retain the old tick. The new branch is protected by its publishing lease |
| Merge or extension | Merge takes the newer tick. An extension is refreshed on lease release |
| Failure truncation or slab reuse | Keep the surviving prefix's tick and reset new nodes |
| Inventory restore | Use one import-time tick for restored segments. [Snapshot stamps](../../crates/keel-pages/src/directory/snapshot.rs) encode relative pool order only |

One outer reclaim pass shares a sample with nested synchronous work.
Disabled directories skip sampling on release and reclaim. Enabling
records a directory-wide start tick. Idle time runs from the later of
the segment tick and that start tick. Changing a positive threshold
preserves history. Re-enabling after disable gives existing entries a
new observation period without walking them.

## Reclaim and safety

Both `reclaim_bounded` and allocation-time `sync_reclaim_for` use the
same preparation step for nonterminal prefix members. The terminal pool,
hot workspace backup list, request checkpoints and frontier groups retain
their own rules. Explicit evacuation and replication retain their requested
semantics. Ordinary pressure reclaim they trigger at a destination still
uses the policy.

1. Charge a candidate to the scan limit. Promote healthy backups using the
   existing ownership rules. Consult the policy before `make_room_below`,
   placement or ticket allocation.
2. On `TryDiscard`, if no stationary source owner remains, clean up the
   source backups and stale membership. Preserve pending transfers.
3. For a remaining owner, permit early deletion only for an unpinned leaf
   whose copies are stationary, exclusively in this pool and free of
   physical readers. Check every page and kind in the segment.
4. On success, `delete_leaf` invalidates dependent checkpoint and frontier
   anchors, retires page incarnations and repairs the parent. No downstream
   reservation, waiter or move is needed.
5. Otherwise use ordinary reclaim. Synchronous allocation can relabel or
   park partial work. Bounded reclaim can copy or report a blocked pool.
   Downstream reclamation can merge a parent into a child without changing
   the child's ID. When a policy is active, removing pages below or changing
   the tail returns to selection under the remaining scan budget.

For example, a four-page leaf might have pages 3 and 4 in another pool,
page 2 in flight and page 1 at the source. Deleting that leaf would
unregister all four pages. Ordinary reclaim handles the stationary owner
and leaves page 2 to its original ticket.

The safety check visits at most the selected segment's pages and copies.
Deletion also updates memberships and dependent anchors. A single long
leaf can take significant CPU time. Node and move limits do not bound the
page count in one leaf. The existing [write-back window and cooldown](../architecture/kv-cache.md#write-back-pressure)
still govern router passes. Discard uses scan budget and zero copy budget.
Only the change in usable capacity counts toward `freed`.
