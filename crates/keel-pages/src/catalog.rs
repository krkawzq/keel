//! Request branches and immutable, content-addressed checkpoints.
//!
//! A node describes committed model input, excluding sampled output and draft
//! tokens that have not entered the cache. Its generation travels with any
//! reference kept past a directory mutation. A compact branch point can survive
//! eviction of its payload as long as it still connects multiple descendants.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use smallvec::SmallVec;

use crate::{Error, KindId, PageKey, PinId, PoolId, RegionId, Result, SlotId};

/// Tenant authorization and cache semantics are independent of physical page sharing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CheckpointKey {
    /// Authorized request namespace.
    pub scope: u128,
    /// Model, schema, required components and restore semantics.
    pub format: u128,
    /// Exclusive end of the committed input.
    pub position: u64,
    /// Last full page, including the entire preceding chain.
    pub prefix: Option<PageKey>,
    /// Partial input and media digest, absent at a full page boundary.
    pub tail: Option<PageKey>,
}

impl CheckpointKey {
    /// The caller supplies full page keys and a media digest computed under
    /// the same model and page geometry as the request.
    pub fn new(
        scope: u128,
        format: u128,
        position: u64,
        prefix: Option<PageKey>,
        tail_tokens: &[u32],
        tail_media: Option<&[u8; 16]>,
    ) -> Self {
        let tail = (!tail_tokens.is_empty()).then(|| {
            prefix
                .unwrap_or(PageKey(scope))
                .next(tail_tokens, tail_media)
        });
        Self {
            scope,
            format,
            position,
            prefix,
            tail,
        }
    }

    fn follows(self, other: Self) -> bool {
        self.scope == other.scope
            && self.format == other.format
            && (self.position > other.position || self == other)
    }
}

/// Directory-local generational request node identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReqNodeId {
    index: u32,
    generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Lifecycle {
    /// A single writer may advance the committed position.
    Active,
    /// Immutable, suitable for branching.
    Retained,
    /// A structural fork whose own snapshot has expired.
    Branch,
}

/// A live request or retained branch. Edges are maintained by [RequestTree].
#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReqNode {
    parent: Option<ReqNodeId>,
    /// Reverse edge for constant-time removal from a wide fork.
    ordinal: u32,
    children: SmallVec<[ReqNodeId; 2]>,
    key: CheckpointKey,
    lifecycle: Lifecycle,
}

impl ReqNode {
    pub fn key(&self) -> CheckpointKey {
        self.key
    }
    pub fn parent(&self) -> Option<ReqNodeId> {
        self.parent
    }
    pub fn children(&self) -> &[ReqNodeId] {
        &self.children
    }
    pub fn lifecycle(&self) -> Lifecycle {
        self.lifecycle
    }
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Row {
    generation: u32,
    node: Option<ReqNode>,
}

/// A forest with implicit roots per scope. Only active leaves advance. A
/// removed row is reused with a fresh generation or permanently retired.
#[derive(Debug, Default)]
pub struct RequestTree {
    rows: Vec<Row>,
    free: Vec<u32>,
    live: usize,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "RequestTree")]
struct RequestImage {
    rows: Vec<Row>,
    free: Vec<u32>,
    live: usize,
}

impl RequestTree {
    pub fn len(&self) -> usize {
        self.live
    }
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    pub fn get(&self, id: ReqNodeId) -> Option<&ReqNode> {
        let row = self.rows.get(id.index as usize)?;
        (row.generation == id.generation).then_some(())?;
        row.node.as_ref()
    }

    fn node_mut(&mut self, id: ReqNodeId) -> Result<&mut ReqNode> {
        self.rows
            .get_mut(id.index as usize)
            .filter(|r| r.generation == id.generation)
            .and_then(|r| r.node.as_mut())
            .ok_or(Error::NotCached)
    }

    /// Fork from a retained parent in the same namespace, or create a root.
    /// The caller verifies the parent input against the descendant token stream.
    pub fn spawn(&mut self, parent: Option<ReqNodeId>, key: CheckpointKey) -> Result<ReqNodeId> {
        let ordinal = if let Some(id) = parent {
            let node = self.get(id).ok_or(Error::NotCached)?;
            if node.lifecycle != Lifecycle::Retained || !key.follows(node.key) {
                return Err(Error::ChainMismatch);
            }
            u32::try_from(node.children.len()).map_err(|_| Error::NoEntry)?
        } else {
            0
        };
        let index = if let Some(index) = self.free.pop() {
            index
        } else {
            let index = u32::try_from(self.rows.len()).map_err(|_| Error::NoEntry)?;
            self.rows.push(Row::default());
            index
        };
        let row = &mut self.rows[index as usize];
        row.generation += 1;
        row.node = Some(ReqNode {
            parent,
            ordinal,
            children: SmallVec::new(),
            key,
            lifecycle: Lifecycle::Active,
        });
        let id = ReqNodeId {
            index,
            generation: row.generation,
        };
        if let Some(p) = parent {
            self.node_mut(p)
                .expect("validated parent")
                .children
                .push(id);
        }
        self.live += 1;
        Ok(id)
    }

    /// Commit forward progress without growing the tree.
    pub fn advance(&mut self, id: ReqNodeId, key: CheckpointKey) -> Result<()> {
        let node = self.node_mut(id)?;
        if node.lifecycle != Lifecycle::Active || !key.follows(node.key) {
            return Err(Error::ChainMismatch);
        }
        node.key = key;
        Ok(())
    }

    /// Close the writer before allowing dependent children.
    pub fn checkpoint(&mut self, id: ReqNodeId) -> Result<()> {
        let node = self.node_mut(id)?;
        if node.lifecycle != Lifecycle::Active {
            return Err(Error::NotPrivate);
        }
        node.lifecycle = Lifecycle::Retained;
        Ok(())
    }

    /// Discard a node's own state. Compress newly empty and unary branch
    /// points so metadata is bounded by the number of live payloads.
    pub fn prune(&mut self, id: ReqNodeId) -> Result<()> {
        let node = self.node_mut(id)?;
        if node.lifecycle == Lifecycle::Branch {
            return Err(Error::NotCached);
        }
        node.lifecycle = Lifecycle::Branch;
        let mut cursor = Some(id);
        while let Some(id) = cursor {
            let node = self.get(id).expect("live ancestor");
            if node.lifecycle != Lifecycle::Branch || node.children.len() > 1 {
                break;
            }
            let parent = node.parent;
            let ordinal = node.ordinal;
            let child = node.children.first().copied();
            if let Some(p) = parent {
                let edges = &mut self.node_mut(p).expect("live parent").children;
                let index = ordinal as usize;
                debug_assert_eq!(edges[index], id);
                if let Some(c) = child {
                    edges[index] = c;
                } else {
                    edges.swap_remove(index);
                    if let Some(&moved) = edges.get(index) {
                        self.node_mut(moved).expect("live sibling").ordinal = ordinal;
                    }
                }
            }
            if let Some(c) = child {
                let node = self.node_mut(c).expect("live child");
                node.parent = parent;
                node.ordinal = ordinal;
            }
            self.rows[id.index as usize].node = None;
            if id.generation < u32::MAX {
                self.free.push(id.index);
            }
            self.live -= 1;
            cursor = parent;
        }
        Ok(())
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        let mut seen = HashSet::new();
        let mut roots = Vec::new();
        let mut free = self.free.iter().copied().collect::<HashSet<_>>();
        if free.len() != self.free.len() {
            return Err("duplicate free request row".into());
        }
        let mut occupied = 0;
        for (index, row) in self.rows.iter().enumerate() {
            if row.generation == 0
                || free.remove(&(index as u32)) != (row.node.is_none() && row.generation < u32::MAX)
            {
                return Err(format!("invalid request row {index}"));
            }
            occupied += usize::from(row.node.is_some());
            if let Some(node) = &row.node
                && node.parent.is_none()
            {
                roots.push(ReqNodeId {
                    index: index as u32,
                    generation: row.generation,
                });
            }
        }
        while let Some(id) = roots.pop() {
            let node = self.get(id).ok_or("missing request node")?;
            if !seen.insert(id)
                || (node.lifecycle == Lifecycle::Active && !node.children.is_empty())
                || (node.lifecycle == Lifecycle::Branch && node.children.len() < 2)
            {
                return Err(format!("invalid request branch {id:?}"));
            }
            for (ordinal, &child) in node.children.iter().enumerate() {
                let item = self.get(child).ok_or("missing request child")?;
                if item.parent != Some(id)
                    || item.ordinal as usize != ordinal
                    || !item.key.follows(node.key)
                {
                    return Err(format!("inconsistent request edge {id:?} -> {child:?}"));
                }
                roots.push(child);
            }
        }
        if !free.is_empty() || occupied != self.live || seen.len() != self.live {
            return Err("unreachable request node".into());
        }
        Ok(())
    }
}

/// Physical addresses remain readable until the associated [CheckpointRead]
/// is acknowledged. A writer needs its own independent copy.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Checkpoint {
    pub id: ReqNodeId,
    pub key: CheckpointKey,
    pub pool: PoolId,
    pub states: Vec<(KindId, SlotId)>,
    pub tail: Vec<(KindId, SlotId)>,
}

impl Checkpoint {
    pub(crate) fn slots(&self) -> impl Iterator<Item = (KindId, SlotId)> + '_ {
        self.states.iter().chain(&self.tail).copied()
    }
}

/// Single-use fence for one reader of an immutable checkpoint.
#[must_use = "finish the read after all physical accesses have stopped"]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CheckpointRead(pub(crate) u64);

#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Entry {
    pub view: Checkpoint,
    pub independent: bool,
    pub readers: usize,
    pub valid: bool,
    age: u64,
}

impl Entry {
    pub fn anchor(&self) -> Option<PageKey> {
        self.view.key.prefix.filter(|_| !self.independent)
    }
}

type Order = (u64, ReqNodeId);

/// Only eligible nodes occur in these queues. Each kind has its own order
/// so a one-slot reclaim never needs to search an unrelated set of objects.
#[derive(Debug, Default, PartialEq, Eq)]
struct Recency {
    count: usize,
    eligible: BTreeSet<Order>,
    kinds: HashMap<KindId, BTreeSet<Order>>,
    scopes: HashMap<u128, BTreeSet<Order>>,
    scoped_count: HashMap<u128, usize>,
}

impl Recency {
    fn link(&mut self, e: &Entry) {
        let order = (e.age, e.view.id);
        self.eligible.insert(order);
        self.scopes
            .entry(e.view.key.scope)
            .or_default()
            .insert(order);
        for (kind, _) in e.view.slots() {
            self.kinds.entry(kind).or_default().insert(order);
        }
    }

    fn unlink(&mut self, e: &Entry) {
        let order = (e.age, e.view.id);
        self.eligible.remove(&order);
        let scope = e.view.key.scope;
        let queue = self.scopes.get_mut(&scope).expect("scope queue");
        queue.remove(&order);
        if queue.is_empty() {
            self.scopes.remove(&scope);
        }
        for (kind, _) in e.view.slots() {
            let queue = self.kinds.get_mut(&kind).expect("kind queue");
            queue.remove(&order);
            if queue.is_empty() {
                self.kinds.remove(&kind);
            }
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Indexes {
    keys: HashMap<CheckpointKey, ReqNodeId>,
    anchors: HashMap<PageKey, BTreeSet<ReqNodeId>>,
    regions: HashMap<RegionId, BTreeSet<ReqNodeId>>,
    positions: HashMap<(u128, u128), BTreeMap<u64, usize>>,
    lru: HashMap<PoolId, Recency>,
}

impl Indexes {
    fn insert(&mut self, e: &Entry) {
        let c = &e.view;
        self.keys.insert(c.key, c.id);
        if let Some(key) = e.anchor() {
            self.anchors.entry(key).or_default().insert(c.id);
        }
        for (_, slot) in c.slots() {
            self.regions.entry(slot.region()).or_default().insert(c.id);
        }
        *self
            .positions
            .entry((c.key.scope, c.key.format))
            .or_default()
            .entry(c.key.position)
            .or_default() += 1;
        let lru = self.lru.entry(c.pool).or_default();
        lru.count += 1;
        *lru.scoped_count.entry(c.key.scope).or_default() += 1;
        if e.readers == 0 {
            lru.link(e);
        }
    }

    fn remove(&mut self, e: &Entry) {
        let c = &e.view;
        self.keys.remove(&c.key);
        if let Some(key) = e.anchor() {
            let nodes = self.anchors.get_mut(&key).expect("anchor");
            nodes.remove(&c.id);
            if nodes.is_empty() {
                self.anchors.remove(&key);
            }
        }
        for (_, slot) in c.slots() {
            let region = slot.region();
            let nodes = self.regions.get_mut(&region).expect("checkpoint region");
            nodes.remove(&c.id);
            if nodes.is_empty() {
                self.regions.remove(&region);
            }
        }
        let domain = (c.key.scope, c.key.format);
        let positions = self.positions.get_mut(&domain).expect("position index");
        let count = positions.get_mut(&c.key.position).expect("position");
        *count -= 1;
        if *count == 0 {
            positions.remove(&c.key.position);
        }
        if positions.is_empty() {
            self.positions.remove(&domain);
        }
        let lru = self.lru.get_mut(&c.pool).expect("checkpoint pool");
        if e.readers == 0 {
            lru.unlink(e);
        }
        let count = lru.scoped_count.get_mut(&c.key.scope).expect("scope");
        *count -= 1;
        if *count == 0 {
            lru.scoped_count.remove(&c.key.scope);
        }
        lru.count -= 1;
        if lru.count == 0 {
            self.lru.remove(&c.pool);
        }
    }
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Catalog {
    #[cfg_attr(feature = "serde", serde(with = "RequestImage"))]
    pub tree: RequestTree,
    #[cfg_attr(
        feature = "serde",
        serde(with = "crate::directory::migration::ordered")
    )]
    pub entries: HashMap<ReqNodeId, Entry>,
    #[cfg_attr(feature = "serde", serde(skip))]
    indexes: Indexes,
    #[cfg_attr(
        feature = "serde",
        serde(with = "crate::directory::migration::ordered")
    )]
    reads: HashMap<CheckpointRead, (ReqNodeId, Option<PinId>)>,
    sequence: u64,
    next_read: u64,
}

static NEXT_READ: AtomicU64 = AtomicU64::new(0);

impl Catalog {
    #[cfg(feature = "serde")]
    pub(crate) fn restore_indexes(&mut self) -> Result<(), String> {
        if self.reads.keys().any(|r| r.0 >= self.next_read) {
            return Err("checkpoint read exceeds allocator floor".into());
        }
        for entry in self.entries.values() {
            if entry.age > self.sequence {
                return Err("checkpoint age exceeds sequence".into());
            }
            if entry.valid {
                self.indexes.insert(entry);
            }
        }
        Ok(())
    }

    #[cfg(feature = "serde")]
    pub(crate) fn install_read_floor(&self) {
        NEXT_READ.fetch_max(self.next_read, Ordering::Relaxed);
    }

    #[cfg(feature = "serde")]
    pub(crate) fn fresh(&self) -> bool {
        self.tree.rows.is_empty() && self.next_read == 0 && self.sequence == 0
    }

    pub fn find(&self, key: CheckpointKey) -> Option<ReqNodeId> {
        self.indexes.keys.get(&key).copied()
    }

    pub fn positions(&self, scope: u128, format: u128, max: u64) -> impl Iterator<Item = u64> + '_ {
        self.indexes
            .positions
            .get(&(scope, format))
            .into_iter()
            .flat_map(move |positions| positions.range(..=max).rev().map(|(&position, _)| position))
    }

    pub fn first_anchored(&self, key: PageKey) -> Option<ReqNodeId> {
        self.indexes.anchors.get(&key)?.iter().next().copied()
    }

    pub fn in_region(&self, region: RegionId) -> impl Iterator<Item = ReqNodeId> + '_ {
        self.indexes
            .regions
            .get(&region)
            .into_iter()
            .flatten()
            .copied()
    }

    pub fn eligible(&self, pool: PoolId) -> u32 {
        self.indexes
            .lru
            .get(&pool)
            .map_or(0, |lru| lru.eligible.len() as u32)
    }

    pub fn pins(&self) -> impl Iterator<Item = (PinId, PageKey, bool)> + '_ {
        self.reads.values().filter_map(|&(id, pin)| {
            let e = self.entries.get(&id)?;
            Some((pin?, e.anchor()?, e.valid))
        })
    }

    pub fn count(&self, pool: PoolId, scope: Option<u128>) -> usize {
        let Some(lru) = self.indexes.lru.get(&pool) else {
            return 0;
        };
        scope.map_or(lru.count, |s| {
            lru.scoped_count.get(&s).copied().unwrap_or(0)
        })
    }

    pub fn oldest(
        &self,
        pool: PoolId,
        kind: Option<KindId>,
        scope: Option<u128>,
    ) -> Option<ReqNodeId> {
        let lru = self.indexes.lru.get(&pool)?;
        let queue = if let Some(kind) = kind {
            lru.kinds.get(&kind)?
        } else if let Some(scope) = scope {
            lru.scopes.get(&scope)?
        } else {
            &lru.eligible
        };
        queue.first().map(|&(_, id)| id)
    }

    pub fn publish(&mut self, view: Checkpoint, independent: bool) {
        let id = view.id;
        let entry = Entry {
            view,
            independent,
            readers: 0,
            valid: true,
            age: self.next(),
        };
        self.indexes.insert(&entry);
        self.entries.insert(id, entry);
    }

    fn next(&mut self) -> u64 {
        self.sequence = self
            .sequence
            .checked_add(1)
            .expect("checkpoint id exhausted");
        self.sequence
    }

    pub fn begin_read(&mut self, id: ReqNodeId, pin: Option<PinId>) -> CheckpointRead {
        let read = CheckpointRead(
            NEXT_READ
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .expect("checkpoint reader id exhausted"),
        );
        let e = self.entries.get_mut(&id).expect("live checkpoint");
        if e.readers == 0 {
            self.indexes
                .lru
                .get_mut(&e.view.pool)
                .expect("checkpoint pool")
                .unlink(e);
        }
        e.readers += 1;
        self.next_read = read.0 + 1;
        self.reads.insert(read, (id, pin));
        read
    }

    pub fn end_read(&mut self, read: CheckpointRead) -> Result<(ReqNodeId, Option<PinId>, bool)> {
        let (id, pin) = self.reads.remove(&read).ok_or(Error::UnknownTicket)?;
        let age = self.next();
        let e = self.entries.get_mut(&id).expect("registered read");
        e.readers -= 1;
        if e.valid && e.readers == 0 {
            e.age = age;
            self.indexes
                .lru
                .get_mut(&e.view.pool)
                .expect("checkpoint pool")
                .link(e);
        }
        Ok((id, pin, e.valid))
    }

    pub fn has_readers(&self) -> bool {
        !self.reads.is_empty()
    }

    /// Invalidating an anchor removes the checkpoint from lookup, but a
    /// reader can still be accessing a surviving component of the group.
    pub fn reading_region(&self, region: RegionId) -> bool {
        self.reads.values().any(|(id, _)| {
            self.entries[id]
                .view
                .slots()
                .any(|(_, slot)| slot.region() == region)
        })
    }

    pub fn retire(&mut self, id: ReqNodeId) -> Option<Checkpoint> {
        let e = self.entries.get_mut(&id)?;
        if e.valid {
            self.indexes.remove(e);
            e.valid = false;
        }
        if e.readers != 0 {
            return None;
        }
        self.tree.prune(id).expect("retained checkpoint");
        self.entries.remove(&id).map(|e| e.view)
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        self.tree.check_invariants()?;
        let mut indexes = Indexes::default();
        let mut readers = HashMap::new();
        let mut pins = HashSet::new();
        for &(id, pin) in self.reads.values() {
            let e = self.entries.get(&id).ok_or("orphan checkpoint read")?;
            if e.anchor().is_some() != pin.is_some() || pin.is_some_and(|p| !pins.insert(p)) {
                return Err("missing or repeated checkpoint pin".into());
            }
            *readers.entry(id).or_insert(0usize) += 1;
        }
        for (&id, e) in &self.entries {
            let node = self.tree.get(id).ok_or("orphan checkpoint")?;
            if e.view.id != id
                || e.view.key != node.key
                || node.lifecycle != Lifecycle::Retained
                || e.readers != readers.get(&id).copied().unwrap_or(0)
                || (!e.valid && e.readers == 0)
            {
                return Err(format!("invalid checkpoint {id:?}"));
            }
            if e.valid {
                indexes.insert(e);
            }
        }
        let retained = self
            .tree
            .rows
            .iter()
            .filter_map(|r| r.node.as_ref())
            .filter(|node| node.lifecycle == Lifecycle::Retained)
            .count();
        if retained != self.entries.len()
            || indexes.keys.len() != self.entries.values().filter(|e| e.valid).count()
        {
            return Err("orphan request node or duplicate checkpoint key".into());
        }
        if indexes != self.indexes {
            return Err("checkpoint indexes disagree".into());
        }
        Ok(())
    }
}
