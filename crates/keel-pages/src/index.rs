//! Scoped, prefix-closed ranges of caller-defined values. A scope owns a
//! compressed tree. Its records have independent local and global LRU links.
//! Only the caller interprets values (for example, as timestamps).
mod keys;
#[cfg(feature = "serde")]
mod precopy;
mod snapshot;
use hashbrown::HashMap;
#[cfg(feature = "serde")]
pub use precopy::{FrozenPrefix, PrefixCopy};
use std::collections::hash_map::RandomState;
use std::hash::Hash;

use crate::PageKey;
use crate::lru::{Chain, Links, NONE};
use crate::prefix::{ROOT, Segments};
use crate::topology::{Inline, MetaAttachment};

#[derive(Default, Clone)]
struct Segment {
    keys: keys::Run,
    // Shallowest first. Refreshes consume the head and eviction consumes
    // the tail, without shifting IDs on a deeply fragmented segment.
    spans: Chain,
}

#[derive(Clone, Copy)]
struct PrefixPoint {
    node: u32,
    depth: u32,
}

#[derive(Clone, Copy)]
struct Record<S, V> {
    end: PrefixPoint,
    scope: S,
    value: V,
    global: Links,
    local: Links,
    segment: Links,
}

struct Scope {
    root: u32,
    lru: Chain,
    pages: u64,
}

/// Number of live runs and chained keys in an index or one scope.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexSize {
    pub records: u32,
    pub pages: u64,
}

/// A maintenance pass counts expired ranges separately from pressure
/// evictions. A range matching both conditions counts as expired.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexReclaim {
    pub expired: IndexSize,
    pub evicted: IndexSize,
    /// At least one more record was eligible when the budget ran out.
    pub more: bool,
}

impl IndexReclaim {
    pub fn removed(self) -> IndexSize {
        IndexSize {
            records: self.expired.records + self.evicted.records,
            pages: self.expired.pages + self.evicted.pages,
        }
    }
}

/// Scoped prefix ranges with small values stored inline in the record.
pub type PrefixIndex<S, V> = PrefixTree<S, Inline<V>>;

/// An in-memory radix index for values attached to contiguous prefixes.
/// Scopes are isolated even when they use identical keys. Keys must be
/// ordered, chained hashes, as for [crate::Directory::query].
pub struct PrefixTree<S, C: MetaAttachment> {
    #[cfg(feature = "serde")]
    capture: Option<std::sync::Arc<()>>,
    tree: Segments<Segment>,
    columns: C,
    store: keys::Store,
    scopes: HashMap<S, Scope, RandomState>,
    records: crate::Slab<Record<S, C::Handle>>,
    free: u32,
    global: Chain,
    pages: u64,
    branch_live: usize,
    branch_allocated: usize,
}

impl<S, C: MetaAttachment> Default for PrefixTree<S, C> {
    fn default() -> Self {
        Self {
            #[cfg(feature = "serde")]
            capture: None,
            tree: Segments::new(Segment::default()),
            columns: C::default(),
            store: keys::Store::default(),
            scopes: HashMap::with_hasher(RandomState::new()),
            records: Default::default(),
            free: NONE,
            global: Chain::EMPTY,
            pages: 0,
            branch_live: 0,
            branch_allocated: 0,
        }
    }
}

// The shallowest range is written last, so the common single-range
// assignment can move its payload directly into place.
fn distribute<T: Clone>(value: T) -> impl FnMut(std::ops::Range<u32>) -> T {
    let mut value = Some(value);
    move |range| {
        if range.start == 0 {
            value.take().expect("one first range")
        } else {
            value.as_ref().expect("deeper range").clone()
        }
    }
}

impl<S: Copy + Eq + Hash, C: MetaAttachment + 'static> PrefixTree<S, C> {
    fn value(&self, handle: C::Handle) -> C::View<'_> {
        self.columns.read(handle).expect("live metadata record")
    }

    /// Read the side tables without being able to invalidate tree records.
    pub fn columns(&self) -> &C {
        &self.columns
    }

    pub fn size(&self) -> IndexSize {
        IndexSize {
            records: self.global.len,
            pages: self.pages,
        }
    }
    pub fn scope_size(&self, scope: S) -> IndexSize {
        self.scopes
            .get(&scope)
            .map_or(IndexSize::default(), |s| IndexSize {
                records: s.lru.len,
                pages: s.pages,
            })
    }
    pub fn scopes(&self) -> impl Iterator<Item = S> + '_ {
        self.scopes.keys().copied()
    }

    pub fn scope_count(&self) -> usize {
        self.scopes.len()
    }

    /// Heap bytes reserved by this index, including spare slab and hash
    /// capacity. Excludes allocator overhead and externally owned payloads.
    pub fn memory(&self) -> usize {
        self.records.capacity() * size_of::<Record<S, C::Handle>>()
            + self.tree.entries.capacity() * size_of::<crate::prefix::Node<Segment>>()
            + self.scopes.allocation_size()
            + self.branch_allocated
            + self.store.memory()
            + self.columns.memory()
    }

    /// O(1) pressure charge for live entries. Keys shared across scopes
    /// count once. Excludes the virtual root, free lists and unused capacity
    /// in slabs and hash tables, so a previously large index can cool down.
    pub fn active_bytes(&self) -> usize {
        self.metadata_charge() + self.store.active_bytes()
    }

    fn metadata_charge(&self) -> usize {
        self.global.len as usize * size_of::<Record<S, C::Handle>>()
            + self.tree.count as usize * size_of::<crate::prefix::Node<Segment>>()
            + self.scopes.len() * (size_of::<(S, Scope)>() + 1)
            + self.branch_live
            + self.columns.active_bytes()
    }

    /// Global tail without touching the LRU.
    pub fn oldest(&self) -> Option<(S, C::View<'_>)> {
        self.records
            .get(self.global.tail as usize)
            .map(|r| (r.scope, self.value(r.value)))
    }

    /// Tail within a single scope without touching either LRU.
    pub fn oldest_in(&self, scope: S) -> Option<C::View<'_>> {
        let tail = self.scopes.get(&scope)?.lru.tail;
        self.records.get(tail as usize).map(|r| self.value(r.value))
    }

    fn edit_children(&mut self, node: u32, change: impl FnOnce(&mut crate::prefix::Children)) {
        let children = &mut self.tree[node as usize].children;
        let (live, reserved) = children.heap_bytes();
        change(children);
        let (after, capacity) = children.heap_bytes();
        self.branch_live = self.branch_live - live + after;
        self.branch_allocated = self.branch_allocated - reserved + capacity;
    }

    fn free_node(&mut self, node: u32) {
        let (live, reserved) = self.tree[node as usize].children.heap_bytes();
        self.branch_live -= live;
        self.branch_allocated -= reserved;
        self.tree.free(node);
    }

    /// Read the longest contiguous prefix satisfying a predicate, without
    /// changing either recency order.
    pub fn lookup(
        &self,
        scope: S,
        keys: &[PageKey],
        mut accept: impl FnMut(C::View<'_>) -> bool,
    ) -> u32 {
        self.visit(scope, keys, |_, value| accept(value))
    }

    /// Visit each matching run in shallow-to-deep order. The callback
    /// receives a half-open page range and returns whether to continue.
    /// Returns the number of accepted pages.
    pub fn visit(
        &self,
        scope: S,
        keys: &[PageKey],
        mut accept: impl FnMut(std::ops::Range<u32>, C::View<'_>) -> bool,
    ) -> u32 {
        self.visit_records(scope, keys, |range, _, view| accept(range, view))
    }

    /// Visit each range with its storage handle. For a MetaColumn the
    /// RecordId follows a surviving suffix through tree splits and merges.
    /// Overwrites and evictions invalidate the affected assignment IDs.
    pub fn visit_records(
        &self,
        scope: S,
        keys: &[PageKey],
        mut accept: impl FnMut(std::ops::Range<u32>, C::Handle, C::View<'_>) -> bool,
    ) -> u32 {
        let Some(s) = self.scopes.get(&scope) else {
            return 0;
        };
        let mut node = s.root;
        let mut depth = 0;
        while depth < keys.len() {
            let Some(child) = self.tree[node as usize].children.get(keys[depth]) else {
                break;
            };
            node = child;
            let seg = &self.tree[child as usize];
            let matched = seg.keys.common(&self.store, &keys[depth..]);
            let end = depth + matched;
            let mut id = seg.spans.head;
            while id != NONE {
                let r = &self.records[id as usize];
                let next = (r.end.depth as usize).min(end);
                if !accept(depth as u32..next as u32, r.value, self.value(r.value)) {
                    return depth as u32;
                }
                id = r.segment.next;
                depth = next;
                if depth == end {
                    break;
                }
            }
            if matched < seg.keys.len() {
                break;
            }
        }
        depth as u32
    }

    /// Observe the prior coverage and then assign the whole prefix. The
    /// observation cannot see any part of its own update.
    pub fn observe(
        &mut self,
        scope: S,
        keys: &[PageKey],
        value: C::Value,
        accept: impl FnMut(C::View<'_>) -> bool,
    ) -> u32
    where
        C::Value: Clone,
    {
        self.update(scope, keys, distribute(value), Some(accept))
    }

    /// Overwrite the requested range only. Untouched suffixes keep both
    /// their value and their positions on the eviction lists. Each additional
    /// range needs a clone. Use [Self::assign_with] to construct values in place.
    pub fn assign(&mut self, scope: S, keys: &[PageKey], value: C::Value)
    where
        C::Value: Clone,
    {
        self.assign_with(scope, keys, distribute(value));
    }

    /// Construct the value for each newly written range, deepest first.
    /// The producer can allocate an independent resource per range or
    /// clone a shared reference. Existing suffix values are never cloned.
    pub fn assign_with(
        &mut self,
        scope: S,
        keys: &[PageKey],
        make: impl FnMut(std::ops::Range<u32>) -> C::Value,
    ) {
        self.update(scope, keys, make, None::<fn(C::View<'_>) -> bool>);
    }

    fn update(
        &mut self,
        scope: S,
        keys: &[PageKey],
        mut make: impl FnMut(std::ops::Range<u32>) -> C::Value,
        mut accept: Option<impl FnMut(C::View<'_>) -> bool>,
    ) -> u32 {
        if keys.is_empty() {
            return 0;
        }
        let mut hit = 0;
        let depth = u32::try_from(keys.len()).expect("prefix exceeds u32 depth");
        let root = self
            .scopes
            .entry(scope)
            .or_insert_with(|| Scope {
                root: self.tree.alloc(ROOT, 0, Segment::default()),
                lru: Chain::EMPTY,
                pages: 0,
            })
            .root;
        let mut node = root;
        let mut start = 0;
        while start < keys.len() {
            let Some(child) = self.tree[node as usize].children.get(keys[start]) else {
                let suffix = &keys[start..];
                if node != root && self.tree[node as usize].children.len() == 0 {
                    self.tree[node as usize].keys.extend(&mut self.store, keys);
                } else {
                    let leaf = self.tree.alloc(
                        node,
                        start as u32,
                        Segment {
                            keys: keys::Run::new(&mut self.store, keys, start),
                            ..Default::default()
                        },
                    );
                    self.edit_children(node, |c| c.insert(suffix[0], leaf));
                    node = leaf;
                }
                self.pages += suffix.len() as u64;
                self.scopes.get_mut(&scope).unwrap().pages += suffix.len() as u64;
                break;
            };
            let seg = &self.tree[child as usize];
            let len = seg.keys.common(&self.store, &keys[start..]);
            let end = start + len;
            // Consume prior ranges during descent. Only the terminal
            // segment can split, after its observation has completed.
            if let Some(predicate) = &mut accept {
                let mut id = seg.spans.head;
                while id != NONE {
                    let r = &self.records[id as usize];
                    if !predicate(self.value(r.value)) {
                        accept = None;
                        break;
                    }
                    hit = r.end.depth.min(end as u32);
                    if hit == end as u32 {
                        break;
                    }
                    id = r.segment.next;
                }
            }
            node = child;
            if end == keys.len() {
                break;
            }
            if len < seg.keys.len() {
                let parent = seg.parent;
                let first = seg.keys.at(&self.store, 0);
                let suffix = seg.keys.at(&self.store, len);
                let upper = Segment {
                    keys: self.tree[child as usize].keys.split(&mut self.store, end),
                    ..Default::default()
                };
                node = self.tree.alloc(parent, start as u32, upper);
                self.tree.split(child, node, end as u32, first, suffix);
                self.discard_through(child, end as u32);
            }
            start = end;
        }
        // Deepest first, so that ancestors always precede their descendants.
        let mut end = depth;
        while node != root {
            let value = make(self.tree[node as usize].start..end);
            let id = self.tree[node as usize].spans.head;
            if id != NONE && self.records[id as usize].end.depth == end {
                // Repeated frontiers keep their segment link and slab entry.
                assert!(self.columns.detach(self.records[id as usize].value));
                self.records[id as usize].value = self.columns.attach(value);
                self.global
                    .promote(&mut self.records, id, |r| &mut r.global);
                self.scopes
                    .get_mut(&scope)
                    .unwrap()
                    .lru
                    .promote(&mut self.records, id, |r| &mut r.local);
            } else {
                self.discard_through(node, end);
                self.insert_record(scope, PrefixPoint { node, depth: end }, value, true);
            }
            let n = &self.tree[node as usize];
            end = n.start;
            node = n.parent;
        }
        hit
    }

    fn discard_through(&mut self, node: u32, depth: u32) {
        loop {
            let id = self.tree[node as usize].spans.head;
            if id == NONE {
                break;
            }
            if self.records[id as usize].end.depth > depth {
                break;
            }
            self.unlink(id);
        }
    }

    fn insert_record(&mut self, scope: S, end: PrefixPoint, value: C::Value, front: bool) {
        let record = Record {
            end,
            scope,
            value: self.columns.attach(value),
            global: Links::EMPTY,
            local: Links::EMPTY,
            segment: Links::EMPTY,
        };
        let id = if self.free == NONE {
            let id = self.records.len() as u32;
            assert_ne!(id, NONE);
            self.records.push(record);
            id
        } else {
            let id = self.free;
            self.free = self.records[id as usize].global.next;
            self.records[id as usize] = record;
            id
        };
        self.global
            .insert(&mut self.records, id, front, |r| &mut r.global);
        self.scopes
            .get_mut(&scope)
            .unwrap()
            .lru
            .insert(&mut self.records, id, front, |r| &mut r.local);
        self.tree[end.node as usize]
            .spans
            .insert(&mut self.records, id, front, |r| &mut r.segment);
    }

    fn unlink(&mut self, id: u32) {
        let scope = self.records[id as usize].scope;
        let node = self.records[id as usize].end.node;
        self.tree[node as usize]
            .spans
            .remove(&mut self.records, id, |r| &mut r.segment);
        self.global.remove(&mut self.records, id, |r| &mut r.global);
        self.scopes
            .get_mut(&scope)
            .unwrap()
            .lru
            .remove(&mut self.records, id, |r| &mut r.local);
        assert!(self.columns.detach(self.records[id as usize].value));
        self.records[id as usize].global.next = self.free;
        self.free = id;
    }

    /// Remove whole runs from a scope's oldest end until it meets
    /// both limits and the oldest remaining range passes the predicate.
    pub fn trim(
        &mut self,
        scope: S,
        limits: IndexSize,
        keep: impl FnMut(C::View<'_>) -> bool,
    ) -> IndexSize {
        self.trim_bounded(scope, limits, u32::MAX, keep).removed()
    }

    /// Enforce a scope's limits without scanning other scopes. Removes at
    /// most `budget` records and probes one further tail to report `more`.
    pub fn trim_bounded(
        &mut self,
        scope: S,
        limits: IndexSize,
        budget: u32,
        keep: impl FnMut(C::View<'_>) -> bool,
    ) -> IndexReclaim {
        self.reclaim(Some(scope), limits, usize::MAX, budget, keep)
    }

    /// Bounded global maintenance. Expiration predicates should be monotone
    /// in recency order. Lookup predicates do not require that property.
    pub fn sweep(
        &mut self,
        limits: IndexSize,
        budget: u32,
        keep: impl FnMut(C::View<'_>) -> bool,
    ) -> IndexSize {
        self.sweep_bounded(limits, usize::MAX, budget, keep)
            .removed()
    }

    /// Limit scoped page counts, runs and [Self::active_bytes]. At most
    /// `budget` whole runs are evicted. Zero is a read-only pressure probe.
    /// Use `usize::MAX` for no byte limit.
    pub fn sweep_bounded(
        &mut self,
        limits: IndexSize,
        max_bytes: usize,
        budget: u32,
        keep: impl FnMut(C::View<'_>) -> bool,
    ) -> IndexReclaim {
        self.reclaim(None, limits, max_bytes, budget, keep)
    }

    fn reclaim(
        &mut self,
        scope: Option<S>,
        limits: IndexSize,
        max_bytes: usize,
        mut budget: u32,
        mut keep: impl FnMut(C::View<'_>) -> bool,
    ) -> IndexReclaim {
        let mut report = IndexReclaim::default();
        loop {
            let (list, pages) = match scope {
                None => (self.global, self.pages),
                Some(key) => {
                    let Some(s) = self.scopes.get(&key) else {
                        break;
                    };
                    (s.lru, s.pages)
                }
            };
            let id = list.tail;
            if id == NONE {
                break;
            }
            let expired = !keep(self.value(self.records[id as usize].value));
            if !expired
                && list.len <= limits.records
                && pages <= limits.pages
                && (max_bytes == usize::MAX || self.active_bytes() <= max_bytes)
            {
                break;
            }
            if budget == 0 {
                report.more = true;
                break;
            }
            let counters = if expired {
                &mut report.expired
            } else {
                &mut report.evicted
            };
            let before = self.pages;
            self.evict(id);
            counters.pages += before - self.pages;
            counters.records += 1;
            budget -= 1;
        }
        report
    }

    fn evict(&mut self, id: u32) {
        let record = &self.records[id as usize];
        let scope = record.scope;
        let PrefixPoint { node, depth } = record.end;
        self.unlink(id);
        let n = &mut self.tree[node as usize];
        debug_assert_eq!(n.children.len(), 0);
        let first = n.keys.at(&self.store, 0);
        let end = if n.spans.tail == NONE {
            n.start
        } else {
            self.records[n.spans.tail as usize].end.depth
        };
        n.keys.truncate(&mut self.store, end as usize);
        let removed = u64::from(depth - end);
        self.pages -= removed;
        let s = self.scopes.get_mut(&scope).unwrap();
        s.pages -= removed;
        if end > n.start {
            return;
        }
        let parent = n.parent;
        n.data = Segment::default();
        let root = s.root;
        let empty = s.pages == 0;
        self.edit_children(parent, |c| c.remove(first));
        self.free_node(node);
        if empty {
            self.free_node(root);
            self.scopes.remove(&scope);
        } else if parent != root && self.tree[parent as usize].children.len() == 1 {
            let child = self.tree[parent as usize].children.first().unwrap();
            let mut upper = std::mem::take(&mut self.tree[parent as usize].data);
            self.tree
                .bypass(parent, child, upper.keys.at(&self.store, 0));
            let lower = &mut self.tree[child as usize];
            upper
                .keys
                .join(&mut self.store, std::mem::take(&mut lower.keys));
            lower.keys = upper.keys;
            while upper.spans.tail != NONE {
                let id = upper.spans.tail;
                upper
                    .spans
                    .remove(&mut self.records, id, |r| &mut r.segment);
                self.records[id as usize].end.node = child;
                lower
                    .spans
                    .insert(&mut self.records, id, true, |r| &mut r.segment);
            }
            self.free_node(parent);
        }
    }
}
