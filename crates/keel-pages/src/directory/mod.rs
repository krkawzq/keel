//! The directory: page table, slot table, prefix tree, pools and their LRU
//! chains, leases and tickets, all owned by one `&mut self` state machine.
//!
//! Internal ids are `u32` slab indices with [`NONE`] as the null value. Node 0
//! is the virtual root: it holds no pages, is never pinned, never sits on an
//! LRU chain and never merges.

mod arena;
mod check;
mod checkpoint;
mod evict;
mod extent;
mod fail;
mod fill;
mod lease;
mod membership;
#[cfg(feature = "serde")]
pub(crate) mod migration;
mod restore;
mod snapshot;
#[cfg(test)]
mod tests;
mod ticket;

use std::ops::{Add, AddAssign, Range};

use crate::lru::{Chain, Links, NONE};
use crate::pool::{
    FixedSlotArena, VarByteArena,
    object::{
        BORROWED, CHUNK, CHUNK_SHIFT, DEAD, FILL, FREE, HOLDS, MOVING, NO_POOL, ObjectTable,
        RETIRED, STATE_SHIFT, Slot, SlotChunk, SlotEntry, advise_hugepage,
    },
};
use crate::prefix::{Children, ROOT, Segments};
use membership::{Member, MemberState};

use hashbrown::HashTable;
use smallvec::SmallVec;

use crate::{
    Candidate, Coverage, DefaultPlacement, KindId, KindSet, LeaseId, PageKey, Placement, PoolId,
    RegionId, Result, SlotId, Ticket,
};

pub use arena::ByteQuota;
pub use evict::{Evacuate, Evacuated, MigrationOptions, Move, Reclaim, ReclaimProgress, Reclaimed};
pub use fail::Failed;
pub use lease::{Admit, LeaseView, Load, SealProgress, SealReject};
pub use restore::{RestoreError, RestoreReport, Restored};
pub use snapshot::SnapshotError;

/// Physical operations attributable to a lease above its accounted prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PhysicalUsage {
    /// Cached pages used at admission.
    pub hit: u32,
    /// Pages sealed.
    pub sealed: u32,
    /// Sealed pages newly registered in the directory.
    pub created: u32,
}

impl AddAssign for PhysicalUsage {
    fn add_assign(&mut self, rhs: Self) {
        self.hit += rhs.hit;
        self.sealed += rhs.sealed;
        self.created += rhs.created;
    }
}

impl Add for PhysicalUsage {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self {
        self += rhs;
        self
    }
}

pub type Usage = PhysicalUsage;

pub(crate) const NO_SLOT: SlotId = SlotId::new(RegionId(NONE), NONE);
const END: u32 = 1 << 31;
/// Whether a pool caches pages for running requests or keeps them for reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PoolClass {
    /// Slots that engines compute in, such as one replica's GPU memory. A page
    /// leaving a workspace keeps no copy there.
    Workspace,
    /// Slots that keep pages between requests: host memory, local or shared
    /// storage.
    Persistent,
}

/// Configuration of one eviction pool.
#[derive(Debug, Clone, Copy)]
pub struct PoolSpec<'a> {
    /// Workspace or persistent.
    pub class: PoolClass,
    /// Slots this pool may hold in each region. A region may be shared by
    /// several pools as long as their quotas fit its capacity.
    pub quotas: &'a [(RegionId, u32)],
    /// Where nodes evicted from this pool go; `None` makes eviction from this
    /// pool unregister pages.
    pub next: Option<PoolId>,
}

/// A pool or region configuration that cannot be accepted.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// An invalid arena size, alignment or change of storage class.
    #[error("invalid or incompatible byte arena for region {0:?}")]
    InvalidArena(RegionId),
    /// The region does not exist.
    #[error("unknown region {0:?}")]
    UnknownRegion(RegionId),
    /// The kind does not exist.
    #[error("unknown kind {0:?}")]
    UnknownKind(KindId),
    /// The next pool does not exist.
    #[error("unknown next pool {0:?}")]
    UnknownPool(PoolId),
    /// A region appears twice in one pool.
    #[error("region {0:?} listed twice")]
    DuplicateRegion(RegionId),
    /// The quotas on a region add up to more than its slots.
    #[error("quotas on region {0:?} exceed its capacity")]
    OverCommitted(RegionId),
    /// The pool has no region of an `EveryPage` kind, so it cannot hold a page.
    #[error("pool has no region of kind {0:?}, which every page needs")]
    MissingKind(KindId),
    /// The target of an eviction or migration must be a persistent pool.
    #[error("the destination must be a persistent pool")]
    WorkspaceChain,
    /// Linking a pool to this downstream pool would form an eviction cycle.
    #[error("pool eviction chain would form a cycle")]
    Cycle,
    /// More kinds than a [`KindSet`] can hold.
    #[error("at most 64 kinds are supported")]
    TooManyKinds,
    /// The region would exceed the global slot number space.
    #[error("too many slots, including region alignment")]
    TooManySlots,
    /// The pool would exceed the number of pool IDs representable in a slot.
    #[error("too many pools")]
    TooManyPools,
}

/// Prefix hit for a list of keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Hit {
    /// Pages from the start that are registered.
    pub deepest: u32,
    /// Pages usable when the last one must also carry every requested
    /// `Boundary` kind; at most `deepest`.
    pub usable: u32,
}

/// Replicas of consecutive pages, filled by [`Directory::locate`]. Reuse one
/// value across calls to avoid allocating.
#[derive(Debug, Default, Clone)]
pub struct Locations {
    offsets: Vec<u32>,
    slots: Vec<SlotId>,
    pages: Vec<u32>,
}

impl Locations {
    /// An empty buffer.
    pub fn new() -> Locations {
        Locations::default()
    }

    /// Number of pages located.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Whether no page was located.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every readable slot of the `i`-th located page, all kinds together.
    pub fn page(&self, i: usize) -> &[SlotId] {
        &self.slots[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    /// Empties the buffer, keeping its capacity.
    pub fn clear(&mut self) {
        self.offsets.clear();
        self.slots.clear();
        self.pages.clear();
    }
}

/// What a slot currently holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    /// Unallocated; the old contents may still be there but belong to nobody.
    Free,
    /// Reserved by a lease or transfer. An unregistered page stays reserved
    /// until readers finish, even when it no longer appears in a lookup.
    Writing {
        /// Pool whose quota the slot counts against.
        pool: PoolId,
    },
    /// A complete copy of a page's component.
    Holds {
        /// The page.
        page: PageKey,
        /// Pool whose quota the slot counts against.
        pool: PoolId,
        /// Whether a migration is copying it elsewhere.
        moving: bool,
    },
    /// The region has failed.
    Dead,
}

/// One registered page, as listed by [`Directory::pages`].
#[derive(Debug, Clone, Copy)]
pub struct PageView<'a> {
    /// The page's key.
    pub key: PageKey,
    /// The previous page's key; `None` for a first page.
    pub prev: Option<PageKey>,
    /// Number of pages up to and including this one.
    pub depth: u32,
    /// Every complete copy of every component.
    pub slots: ReplicaSlots<'a>,
}

/// Complete replicas of a page, in unspecified order.
#[derive(Debug, Clone, Copy)]
pub struct ReplicaSlots<'a> {
    dir: &'a Directory,
    inline: &'a [u32],
    spill: &'a [u32],
}

impl Iterator for ReplicaSlots<'_> {
    type Item = SlotId;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some((&s, tail)) = self.inline.split_first() {
            self.inline = tail;
            Some(self.dir.slot_id(s))
        } else {
            let (&s, tail) = self.spill.split_first()?;
            self.spill = tail;
            Some(self.dir.slot_id(s))
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.inline.len() + self.spill.len();
        (len, Some(len))
    }
}

impl ExactSizeIterator for ReplicaSlots<'_> {}

/// Occupancy of one pool, summed over its live regions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Slots the pool may hold.
    pub quota: u32,
    /// Slots allocated to the pool: written, being written or moving out.
    pub used: u32,
    /// Slots that migrations are copying out of the pool.
    pub evacuating: u32,
    /// Eligible checkpoints and unpinned nodes on the pool's two chains.
    pub nodes: u32,
    /// Nodes skipped by synchronous reclaim (or by all reclaim in a last pool).
    pub parked: u32,
}

/// A batched operation for [`Directory::apply`].
#[derive(Debug, Clone, Copy)]
pub enum Event<'a> {
    /// [`Directory::seal`].
    Seal {
        /// The lease.
        lease: LeaseId,
        /// The page just completed.
        key: PageKey,
        /// Private `Boundary` slots that become components of the page.
        extra: &'a [SlotId],
    },
    /// [`Directory::finish`].
    Finish {
        /// The ticket.
        ticket: Ticket,
        /// Whether every transfer of the ticket succeeded.
        ok: bool,
    },
    /// [`Directory::release`].
    Release {
        /// The lease.
        lease: LeaseId,
    },
}

pub(crate) const INLINE_COPIES: usize = 4;

#[derive(Debug, Clone)]
#[repr(C)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Page {
    key_lo: u64,
    key_hi: u64,
    /// Previous page, or [`NONE`] for a first page; the free-list link when
    /// the entry is unused.
    prev: u32,
    /// Next page in this segment, or [`END`] tagged with the owning node.
    link: u32,
    /// 1 for a first page; 0 marks an unused entry.
    depth: u32,
    copies: [u32; INLINE_COPIES],
    more: u32,
}

impl Page {
    fn key(&self) -> PageKey {
        PageKey((u128::from(self.key_hi) << 64) | u128::from(self.key_lo))
    }

    fn next(&self) -> u32 {
        if self.link < END { self.link } else { NONE }
    }

    fn end_of(&self) -> u32 {
        if self.link > END {
            self.link & !END
        } else {
            NONE
        }
    }

    fn set_next(&mut self, page: u32) {
        debug_assert!(page < END);
        self.link = page;
    }

    fn set_end(&mut self, node: u32) {
        debug_assert!(node != ROOT && node < END);
        self.link = END | node;
    }

    fn inline_copies(&self) -> &[u32] {
        let mut len = 0;
        while len < INLINE_COPIES && self.copies[len] != NONE {
            len += 1;
        }
        &self.copies[..len]
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Spill {
    Copies(SmallVec<[u32; 4]>),
    Free(u32),
}

impl Spill {
    fn copies(&self) -> &SmallVec<[u32; 4]> {
        match self {
            Self::Copies(copies) => copies,
            Self::Free(_) => unreachable!("page references a free replica spill"),
        }
    }

    fn copies_mut(&mut self) -> &mut SmallVec<[u32; 4]> {
        match self {
            Self::Copies(copies) => copies,
            Self::Free(_) => unreachable!("page references a free replica spill"),
        }
    }
}

type Node = crate::prefix::Node<PhysicalNode>;
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct PhysicalNode {
    /// Logical demand is shared across physical memberships.
    last_used: u64,
    /// Bounded reuse counter incremented on cache hits for LRU-K eviction protection.
    hits: u16,
    /// First page of the segment; [`NONE`] for the root.
    first: u32,
    /// Last page of the segment; [`NONE`] for the root.
    end: u32,
    /// Live leases and prefix pins whose path runs through this node.
    pins: u32,
    /// Head of the leases whose path ends in this segment.
    stop: u32,
    /// Head of the prefix pins whose path ends in this segment.
    pin_stop: u32,
    /// Has one child but cannot merge into it while a lease stops here.
    pending: bool,
    /// Pools this node may have slots in. Stale entries are allowed and
    /// dropped when eviction finds nothing. Unpinned members sit on one of
    /// the pool's chains.
    members: SmallVec<[u32; 2]>,
}

const _: () = {
    assert!(std::mem::size_of::<SlotEntry>() == 12);
    assert!(std::mem::size_of::<Page>() == 48);
};

/// Immutable, `Send + Sync` read-only view of a [`Directory`]'s lookup structures.
///
/// Enables lock-free parallel prefix and replica queries across worker threads
/// during read-only scheduling phases while preserving single-writer mutation.
#[derive(Clone, Copy)]
pub struct ReadView<'a> {
    draining_extents: usize,
    boundary_mask: u64,
    pages: &'a [Page],
    table: &'a HashTable<u32>,
    spill: &'a [Spill],
    nodes: &'a Segments<PhysicalNode>,
    regions: &'a [Region],
    objects: &'a ObjectTable,
}

const _: () = {
    const fn assert_sync<T: Send + Sync>() {}
    assert_sync::<ReadView<'static>>();
};

impl<'a> ReadView<'a> {
    #[inline]
    fn lookup(&self, key: PageKey) -> Option<u32> {
        let pages = self.pages;
        self.table
            .find(key.hash64(), |&id| pages[id as usize].key() == key)
            .copied()
    }

    #[inline]
    fn extra_copies(&self, more: u32) -> &'a [u32] {
        if more == NONE {
            &[]
        } else {
            self.spill[more as usize].copies().as_slice()
        }
    }

    #[inline]
    fn chunk_of(&self, s: u32) -> SlotChunk {
        self.objects.chunks[(s >> CHUNK_SHIFT) as usize]
    }

    #[inline]
    fn region_of(&self, s: u32) -> u32 {
        self.chunk_of(s).region
    }

    #[inline]
    fn kind_of(&self, s: u32) -> KindId {
        self.chunk_of(s).kind
    }

    #[inline]
    fn excluded(&self, s: u32) -> bool {
        let r = &self.regions[self.region_of(s) as usize];
        r.failed || r.closed.contains(&(s - r.base))
    }

    fn has_excluded_copy(&self, p: u32) -> bool {
        let page = &self.pages[p as usize];
        page.inline_copies().iter().any(|&s| self.excluded(s))
            || (page.more != NONE
                && self
                    .extra_copies(page.more)
                    .iter()
                    .any(|&s| self.excluded(s)))
    }

    fn page_kinds(&self, p: u32) -> u64 {
        let page = &self.pages[p as usize];
        let mut m = 0u64;
        for &s in page.inline_copies() {
            m |= 1u64 << self.kind_of(s).0;
        }
        if page.more != NONE {
            for &s in self.extra_copies(page.more) {
                m |= 1u64 << self.kind_of(s).0;
            }
        }
        m
    }

    #[inline]
    fn step_next_page(&self, p: u32, next_key: PageKey, chained: bool) -> Option<u32> {
        let page = &self.pages[p as usize];
        let next = page.next();
        if next != NONE {
            if self.pages[next as usize].key() == next_key {
                return Some(next);
            }
            return self.lookup(next_key);
        }
        let node = page.end_of();
        if chained
            && node != NONE
            && let Some(child) = self.nodes[node as usize].children.get(next_key)
        {
            return Some(self.nodes[child as usize].first);
        }
        // The segment is an accelerator. A discontinuity or repeated
        // key still has the same semantics as a standalone replicas lookup.
        self.lookup(next_key)
    }

    pub fn resident_path(&self, id: RegionId) -> &'a [PageKey] {
        if self.draining_extents != 0 {
            return &[];
        }
        self.regions
            .get(id.0 as usize)
            .filter(|r| !r.failed)
            .map_or(&[], |r| &r.resident_path)
    }

    pub fn resident_chain_prefix(&self, id: RegionId, keys: &[PageKey]) -> usize {
        let path = self.resident_path(id);
        let mut lo = 0;
        let mut hi = keys.len().min(path.len());
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if keys[mid - 1] == path[mid - 1] {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    pub fn query(&self, keys: &[PageKey], need: KindSet) -> Hit {
        let (deepest, mut p) = self.deepest(keys);
        let want = need.bits() & self.boundary_mask;
        if want == 0 || deepest == 0 {
            return Hit {
                deepest,
                usable: deepest,
            };
        }
        while p != NONE && self.page_kinds(p) & want != want {
            p = self.pages[p as usize].prev;
        }
        let usable = if p == NONE {
            0
        } else {
            self.pages[p as usize].depth
        };
        Hit { deepest, usable }
    }

    fn deepest(&self, keys: &[PageKey]) -> (u32, u32) {
        if self.draining_extents != 0 {
            let mut last = NONE;
            for (i, &key) in keys.iter().enumerate() {
                let Some(p) = self.lookup(key) else {
                    return (i as u32, last);
                };
                if self.pages[p as usize].prev != last || self.has_excluded_copy(p) {
                    return (i as u32, last);
                }
                last = p;
            }
            return (keys.len() as u32, last);
        }
        let Some((&last, prefix)) = keys.split_last() else {
            return (0, NONE);
        };
        if let Some(p) = self.lookup(last) {
            return (keys.len() as u32, p);
        }
        let (mut lo, mut hi) = (0usize, prefix.len());
        let mut page = NONE;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if let Some(p) = self.lookup(prefix[mid - 1]) {
                lo = mid;
                page = p;
            } else {
                hi = mid - 1;
            }
        }
        (lo as u32, page)
    }

    /// Evaluates contiguous local prefix lengths across candidates in one forward
    /// segment walk, avoiding per-page hash table probes and `SlotId` construction.
    ///
    /// - `region_masks`: indexed by native `RegionId.0`; bit `row * width + i`
    ///   associates a region with candidate `i` and `EveryPage` kind `row`.
    /// - `starts`: `(certified_depth, candidate_bit)` sorted in descending order
    ///   of `certified_depth`.
    /// - `out`: initialized to `keys.len() as u32` per candidate.
    #[allow(clippy::too_many_arguments)]
    pub fn prefix_region_matches(
        &self,
        keys: &[PageKey],
        chained: bool,
        region_masks: &[u128],
        width: usize,
        kinds: usize,
        starts: &mut Vec<(usize, u128)>,
        out: &mut [u32],
    ) {
        let mut active: u128 = 0;
        let mut cur: Option<(usize, u32)> = None;
        while let Some((start, bit)) = starts.pop() {
            active |= bit;
            while let Some(&(next_start, next_bit)) = starts.last() {
                if next_start == start {
                    active |= next_bit;
                    starts.pop();
                } else {
                    break;
                }
            }
            let end = starts.last().map_or(keys.len(), |&(depth, _)| depth);
            if start >= end {
                continue;
            }
            for (idx, &key) in keys.iter().enumerate().take(end).skip(start) {
                let page_id = match cur {
                    Some((prev_idx, prev_p)) if prev_idx + 1 == idx => {
                        self.step_next_page(prev_p, key, chained)
                    }
                    _ => self.lookup(key),
                };
                let valid =
                    page_id.filter(|&p| self.draining_extents == 0 || !self.has_excluded_copy(p));
                let mut hits: u128 = 0;
                if let Some(p) = valid {
                    cur = Some((idx, p));
                    let page = &self.pages[p as usize];
                    for &s in page.inline_copies() {
                        hits |= region_masks
                            .get(self.region_of(s) as usize)
                            .copied()
                            .unwrap_or(0);
                    }
                    if page.more != NONE {
                        for &s in self.extra_copies(page.more) {
                            hits |= region_masks
                                .get(self.region_of(s) as usize)
                                .copied()
                                .unwrap_or(0);
                        }
                    }
                } else {
                    cur = None;
                }
                let mut present = active & hits;
                for row in 1..kinds {
                    present &= hits >> (row * width);
                }
                let mut missing = active ^ present;
                while missing != 0 {
                    out[missing.trailing_zeros() as usize] = idx as u32;
                    missing &= missing - 1;
                }
                active = present;
                if active == 0 {
                    break;
                }
            }
        }
    }

    /// Visits native region IDs holding any complete copy of `key`.
    pub fn visit_page_regions(&self, key: PageKey, mut visit: impl FnMut(RegionId)) -> bool {
        let Some(p) = self
            .lookup(key)
            .filter(|&p| self.draining_extents == 0 || !self.has_excluded_copy(p))
        else {
            return false;
        };
        let page = &self.pages[p as usize];
        for &s in page.inline_copies() {
            visit(RegionId(self.region_of(s)));
        }
        if page.more != NONE {
            for &s in self.extra_copies(page.more) {
                visit(RegionId(self.region_of(s)));
            }
        }
        true
    }
}

#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Region {
    /// One proven resident path. A fork or a removal can shorten this hint;
    /// absence from it says nothing about other copies in the directory.
    resident_path: Vec<PageKey>,
    kind: KindId,
    base: u32,
    len: u32,
    slots: FixedSlotArena,
    closed: Range<u32>,
    withheld: u32,
    mapping_generation: u64,
    #[cfg_attr(feature = "serde", serde(with = "crate::pool::arena_image"))]
    arena: Option<Box<VarByteArena>>,
    failed: bool,
    draining: bool,
    evacuating: bool,
    /// Locality group, such as the owning host, or `NONE` when unknown.
    locality: u32,
    /// `(pool, index into the pool's quotas)` for each pool sharing the region.
    #[cfg_attr(feature = "serde", serde(skip))]
    shares: SmallVec<[(u32, u32); 2]>,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Quota {
    region: u32,
    quota: u32,
    used: u32,
    evac: u32,
    byte_limit: u64,
    bytes: u64,
    evac_bytes: u64,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Pool {
    eviction: crate::EvictionStats,
    class: PoolClass,
    next: u32,
    quotas: Vec<Quota>,
    chain: Chain,
    parked: Chain,
    /// Next member to try after backpressure, independent of recency.
    reclaim_cursor: u32,
    /// Inbound tickets reserve capacity before publishing an LRU member.
    incoming_tickets: u32,
    /// A single owner-only hit can use its page table as the reader record.
    /// One per pool bounds conflict detection to one table probe.
    inline_reader: Option<u32>,
    /// Verified workspace backups by component, oldest first. The segment
    /// LRU still owns the page and controls its lifetime.
    #[cfg_attr(feature = "serde", serde(with = "migration::ordered"))]
    hot: std::collections::HashMap<KindId, std::collections::VecDeque<u32>>,
    /// A queue offset, never a physical slot retained across mutations.
    #[cfg_attr(feature = "serde", serde(with = "migration::ordered"))]
    hot_cursor: std::collections::HashMap<KindId, usize>,
}

impl Pool {
    fn list_mut(&mut self, state: MemberState) -> &mut Chain {
        match state {
            MemberState::Chain => &mut self.chain,
            MemberState::Parked => &mut self.parked,
            MemberState::Off => unreachable!("unlinked members have no chain"),
        }
    }
}

/// The cache directory. See the crate documentation and
/// `docs/components/pages.md` for the model; every method runs in time bounded by
/// the work it reports, never by the size of the cache.
pub struct Directory {
    #[cfg(feature = "serde")]
    capture: Option<std::sync::Arc<migration::Base>>,
    /// Closed ranges that still contain allocated slots. Only these can
    /// hide a page or pending fill from otherwise prefix-closed lookups.
    draining_extents: usize,
    /// Monotonic counter incremented whenever page membership, copy placement,
    /// or extent visibility changes. Used by callers to validate cached prefix queries.
    mutation_epoch: u64,
    catalog: crate::catalog::Catalog,
    frontiers: crate::frontier::FrontierDirectory,
    kinds: Vec<Coverage>,
    /// `EveryPage` kinds in id order; lease page tables follow this order.
    every: Vec<KindId>,
    /// Position of each kind in `every`, or `u16::MAX`.
    ordinal: Vec<u16>,
    every_mask: u64,
    span_mask: u64,
    boundary_mask: u64,
    request_mask: u64,

    pages: crate::Slab<Page>,
    // Diagnostic only. A collision discards evidence, never grants a hit.
    evicted_heads: Box<[Option<PageKey>]>,
    /// Monotonic incarnation per page slot id (`0` for unused/deleted pages).
    page_incarnations: crate::Slab<u64>,
    /// Recorded parent incarnation at page creation (`0` for root children or unused).
    page_parent_incarnations: crate::Slab<u64>,
    /// Next non-zero incarnation to assign to a newly registered physical page.
    next_incarnation: u64,
    free_page: u32,
    page_count: u32,
    table: HashTable<u32>,
    spill: crate::Slab<Spill>,
    free_spill: u32,

    members: crate::Slab<Member>,
    free_member: u32,
    nodes: Segments<PhysicalNode>,

    regions: Vec<Region>,
    objects: ObjectTable,
    /// Explicit persistent replicas and bounded, read-only workspace copies.
    backups: std::collections::HashSet<u32>,
    pools: Vec<Pool>,

    leases: Vec<lease::Lease>,
    free_lease: Vec<u32>,
    pins: Vec<lease::PinRec>,
    free_pin: Vec<u32>,
    tickets: Vec<ticket::TicketRec>,
    free_ticket: Vec<u32>,
    fills: Vec<fill::FillEntry>,
    free_fill: u32,
    loading: HashTable<u32>,
    load_plan: Vec<lease::PlannedLoad>,

    eviction: Option<Box<dyn crate::EvictionPolicy>>,
    clock_origin: std::time::Instant,
    enabled_at: u64,
    #[cfg(test)]
    test_tick: Option<u64>,
    placement: Option<Box<dyn Placement>>,
    candidates: Vec<Candidate>,
    scratch_pages: Vec<u32>,
}

// Exhausted generations remain in the free count for quiescence but are
// never reissued. A fresh slab index prevents ABA after u32::MAX uses.
fn issue_index<T: Default>(
    entries: &mut Vec<T>,
    free: &mut Vec<u32>,
    generation: impl Fn(&T) -> u32,
) -> u32 {
    if let Some(&index) = free.last()
        && generation(&entries[index as usize]) != u32::MAX
    {
        free.pop();
        return index;
    }
    let index = u32::try_from(entries.len()).expect("handle index exhausted");
    assert_ne!(index, NONE, "handle index exhausted");
    entries.push(T::default());
    index
}

fn recycle_index(free: &mut Vec<u32>, index: u32, generation: u32) {
    if generation == u32::MAX {
        free.insert(0, index);
    } else {
        free.push(index);
    }
}

impl std::fmt::Debug for Directory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Directory")
            .field("kinds", &self.kinds)
            .field("pages", &self.page_count)
            .field("nodes", &self.nodes.count)
            .field("regions", &self.regions.len())
            .field("pools", &self.pools.len())
            .finish_non_exhaustive()
    }
}

impl Directory {
    /// A directory for pages made of `kinds`, indexed by [`KindId`], using
    /// [`DefaultPlacement`].
    pub fn new(kinds: &[Coverage]) -> Directory {
        Self::configured(kinds, None)
    }

    /// A directory with a caller-provided placement function.
    ///
    /// # Panics
    /// If there are more than 64 kinds.
    pub fn with_placement(kinds: &[Coverage], placement: Box<dyn Placement>) -> Directory {
        Self::configured(kinds, Some(placement))
    }

    fn configured(kinds: &[Coverage], placement: Option<Box<dyn Placement>>) -> Directory {
        assert!(kinds.len() <= 64, "{}", ConfigError::TooManyKinds);
        let mut every = Vec::new();
        let mut ordinal = vec![u16::MAX; kinds.len()];
        let mut request_mask = 0u64;
        let (mut every_mask, mut boundary_mask) = (0u64, 0u64);
        for (i, c) in kinds.iter().enumerate() {
            match c {
                Coverage::EveryPage => {
                    ordinal[i] = every.len() as u16;
                    every.push(KindId(i as u16));
                    every_mask |= 1 << i;
                }
                Coverage::Boundary => boundary_mask |= 1 << i,
                Coverage::Request => request_mask |= 1 << i,
            }
        }
        let root = PhysicalNode {
            first: NONE,
            end: NONE,
            last_used: 0,
            hits: 0,
            pins: 0,
            stop: NONE,
            pin_stop: NONE,
            pending: false,
            members: SmallVec::new(),
        };
        Directory {
            #[cfg(feature = "serde")]
            capture: None,
            draining_extents: 0,
            mutation_epoch: 1,
            catalog: crate::catalog::Catalog::default(),
            frontiers: crate::frontier::FrontierDirectory::new(),
            kinds: kinds.to_vec(),
            every,
            ordinal,
            every_mask,
            span_mask: 0,
            boundary_mask,
            request_mask,
            pages: Default::default(),
            evicted_heads: Box::default(),
            page_incarnations: Default::default(),
            page_parent_incarnations: Default::default(),
            next_incarnation: 1,
            free_page: NONE,
            page_count: 0,
            table: HashTable::new(),
            spill: Default::default(),
            free_spill: NONE,
            members: Default::default(),
            free_member: NONE,
            nodes: Segments::new(root),
            regions: Vec::new(),
            objects: ObjectTable::default(),
            backups: Default::default(),
            pools: Vec::new(),
            leases: Vec::new(),
            free_lease: Vec::new(),
            pins: Vec::new(),
            free_pin: Vec::new(),
            tickets: Vec::new(),
            free_ticket: Vec::new(),
            fills: Vec::new(),
            free_fill: NONE,
            loading: HashTable::new(),
            load_plan: Vec::new(),
            eviction: None,
            clock_origin: std::time::Instant::now(),
            enabled_at: 0,
            #[cfg(test)]
            test_tick: None,
            placement,
            candidates: Vec::new(),
            scratch_pages: Vec::new(),
        }
    }

    /// Adds a region of `slots` slots holding components of `kind`. Where the
    /// region is and how a slot index maps to bytes is the caller's business.
    pub fn add_region(&mut self, kind: KindId, slots: u32) -> Result<RegionId, ConfigError> {
        self.register_region(kind, slots, false)
    }

    /// Register replacement capacity using a fresh region ID. An equally sized
    /// failed region can donate its descriptor block once its own references
    /// drain. Old SlotIds for that region then resolve to None. The caller
    /// manages physical backing and transport fences independently.
    pub fn add_region_recycling(
        &mut self,
        kind: KindId,
        slots: u32,
    ) -> Result<RegionId, ConfigError> {
        self.register_region(kind, slots, true)
    }

    fn register_region(
        &mut self,
        kind: KindId,
        slots: u32,
        recycle: bool,
    ) -> Result<RegionId, ConfigError> {
        if usize::from(kind.0) >= self.kinds.len() {
            return Err(ConfigError::UnknownKind(kind));
        }
        let id = u32::try_from(self.regions.len()).map_err(|_| ConfigError::TooManySlots)?;
        let base = if recycle
            && slots != 0
            && let Some(i) = self.regions.iter().enumerate().rposition(|(i, r)| {
                r.failed && r.len == slots && self.region_quiescent(RegionId(i as u32))
            }) {
            // The empty range prevents old SlotIds from resolving into reused storage.
            let dead = &mut self.regions[i];
            let base = dead.base;
            dead.resident_path = Vec::new();
            dead.len = 0;
            dead.slots = FixedSlotArena::new();
            let end = base + slots;
            // Each region owns its final partial chunk, including the padding.
            debug_assert_eq!(base % CHUNK, 0);
            debug_assert!(
                self.objects.entries[base as usize..end as usize]
                    .iter()
                    .all(|&e| e == SlotEntry::DEAD)
            );
            self.objects.entries[base as usize..end as usize].fill(SlotEntry::FREE);
            self.objects.chunks[(base >> CHUNK_SHIFT) as usize..end.div_ceil(CHUNK) as usize]
                .fill(SlotChunk { region: id, kind });
            base
        } else {
            self.objects
                .add_region(id, kind, slots)
                .ok_or(ConfigError::TooManySlots)?
        };
        self.regions.push(Region {
            resident_path: Vec::new(),
            kind,
            base,
            len: slots,
            slots: FixedSlotArena::new(),
            closed: 0..0,
            withheld: 0,
            mapping_generation: 1,
            arena: None,
            failed: false,
            draining: false,
            evacuating: false,
            locality: NONE,
            shares: SmallVec::new(),
        });
        self.bump_mutation();
        Ok(RegionId(id))
    }

    /// Adds a pool. Its `next` pool must already exist, so chains have no
    /// cycles.
    pub fn add_pool(&mut self, spec: &PoolSpec<'_>) -> Result<PoolId, ConfigError> {
        if self.pools.len() >= NO_POOL as usize {
            return Err(ConfigError::TooManyPools);
        }
        let next = match spec.next {
            Some(n) => {
                let pool = self
                    .pools
                    .get(n.0 as usize)
                    .ok_or(ConfigError::UnknownPool(n))?;
                if pool.class != PoolClass::Persistent {
                    return Err(ConfigError::WorkspaceChain);
                }
                n.0
            }
            None => NONE,
        };
        let mut kinds = 0u64;
        for (i, &(r, quota)) in spec.quotas.iter().enumerate() {
            let region = self
                .regions
                .get(r.0 as usize)
                .ok_or(ConfigError::UnknownRegion(r))?;
            if region.failed {
                return Err(ConfigError::UnknownRegion(r));
            }
            self.check_storage(r)?;
            if !region.closed.is_empty() {
                return Err(ConfigError::OverCommitted(r));
            }
            if spec.quotas[..i].iter().any(|&(o, _)| o == r) {
                return Err(ConfigError::DuplicateRegion(r));
            }
            let committed: u64 = region
                .shares
                .iter()
                .map(|&(p, q)| u64::from(self.pools[p as usize].quotas[q as usize].quota))
                .sum();
            if committed + u64::from(quota) > u64::from(region.len) {
                return Err(ConfigError::OverCommitted(r));
            }
            kinds |= 1 << region.kind.0;
        }
        if let Some(&k) = self.every.iter().find(|k| kinds & (1 << k.0) == 0) {
            return Err(ConfigError::MissingKind(k));
        }
        let id = self.pools.len() as u32;
        for (i, &(r, _)) in spec.quotas.iter().enumerate() {
            self.regions[r.0 as usize].shares.push((id, i as u32));
        }
        self.pools.push(Pool {
            eviction: Default::default(),
            class: spec.class,
            next,
            quotas: spec
                .quotas
                .iter()
                .map(|&(r, quota)| self.new_quota(r, quota))
                .collect(),
            chain: Chain::EMPTY,
            parked: Chain::EMPTY,
            reclaim_cursor: NONE,
            incoming_tickets: 0,
            inline_reader: None,
            hot: Default::default(),
            hot_cursor: Default::default(),
        });
        self.bump_mutation();
        Ok(PoolId(id))
    }

    /// Appends a live region to an existing pool with the given slot quota.
    ///
    /// Enables dynamic expansion of shared persistent pools (e.g. `HostPool` or `Storage`)
    /// when new or replacement nodes join the cluster.
    pub fn add_pool_region(
        &mut self,
        pool: PoolId,
        region: RegionId,
        quota: u32,
    ) -> Result<(), ConfigError> {
        let p = pool.0 as usize;
        if p >= self.pools.len() {
            return Err(ConfigError::UnknownPool(pool));
        }
        let r = region.0 as usize;
        let reg = self
            .regions
            .get(r)
            .ok_or(ConfigError::UnknownRegion(region))?;
        if reg.failed {
            return Err(ConfigError::UnknownRegion(region));
        }
        self.check_storage(region)?;
        if !reg.closed.is_empty() {
            return Err(ConfigError::OverCommitted(region));
        }
        if self.pools[p].quotas.iter().any(|q| q.region == region.0) {
            return Err(ConfigError::DuplicateRegion(region));
        }
        let committed: u64 = reg
            .shares
            .iter()
            .map(|&(pid, qidx)| u64::from(self.pools[pid as usize].quotas[qidx as usize].quota))
            .sum();
        if committed + u64::from(quota) > u64::from(reg.len) {
            return Err(ConfigError::OverCommitted(region));
        }
        let qidx = self.pools[p].quotas.len() as u32;
        let additional = self.new_quota(region, quota);
        self.pools[p].quotas.push(additional);
        let shares = &mut self.regions[r].shares;
        let at = shares.partition_point(|&(p, _)| p < pool.0);
        shares.insert(at, (pool.0, qidx));
        self.bump_mutation();
        Ok(())
    }

    /// Tags a region with a locality group, such as its host. During eviction
    /// [`Candidate::local`] marks destinations that share the source's group,
    /// and [`DefaultPlacement`] keeps copies inside the group when it can.
    /// `None` clears the tag.
    pub fn set_region_locality(
        &mut self,
        region: RegionId,
        group: Option<u32>,
    ) -> Result<(), ConfigError> {
        let reg = self
            .regions
            .get_mut(region.0 as usize)
            .ok_or(ConfigError::UnknownRegion(region))?;
        reg.locality = group.filter(|&g| g != NONE).unwrap_or(NONE);
        Ok(())
    }

    /// Marks or clears `draining` on a region. Draining regions remain readable for existing
    /// cached copies, but are excluded from all new allocations, fills, and eviction targets.
    pub fn set_region_draining(
        &mut self,
        region: RegionId,
        draining: bool,
    ) -> Result<(), ConfigError> {
        let reg = self
            .regions
            .get_mut(region.0 as usize)
            .ok_or(ConfigError::UnknownRegion(region))?;
        reg.draining = draining;
        reg.evacuating = draining;
        self.refresh_frontier_cordon(region);
        if draining {
            self.drain_checkpoint_region(region);
        }
        Ok(())
    }

    /// Block allocation without discarding idle checkpoints. A live reader
    /// that returns during maintenance must leave its checkpoint reusable.
    pub fn set_region_read_only(&mut self, region: RegionId) -> Result<(), ConfigError> {
        let reg = self
            .regions
            .get_mut(region.0 as usize)
            .ok_or(ConfigError::UnknownRegion(region))?;
        reg.draining = true;
        reg.evacuating = false;
        self.refresh_frontier_cordon(region);
        Ok(())
    }

    fn refresh_frontier_cordon(&mut self, region: RegionId) {
        self.frontiers.refresh_region_cordon(region, |id| {
            self.regions
                .get(id.0 as usize)
                .is_some_and(|r| r.draining || r.failed)
        });
    }

    fn evacuating(&self, region: RegionId) -> bool {
        self.regions
            .get(region.0 as usize)
            .is_some_and(|r| r.evacuating)
    }

    /// Whether `region` is currently cordoned from new writes.
    pub fn is_region_draining(&self, region: RegionId) -> bool {
        self.regions
            .get(region.0 as usize)
            .is_some_and(|r| r.draining)
    }

    /// Dynamically updates the downstream eviction target of `pool`.
    ///
    /// Target `Some(next)` must be a valid `Persistent` pool and must not form a cycle
    /// along the eviction chain. Any nodes previously parked on `pool` are re-linked
    /// onto its active chain when transitioning between leaf and non-leaf status so
    /// chain ordering invariants remain intact.
    pub fn set_pool_next(&mut self, pool: PoolId, next: Option<PoolId>) -> Result<(), ConfigError> {
        let p = pool.0 as usize;
        if p >= self.pools.len() {
            return Err(ConfigError::UnknownPool(pool));
        }
        let new_next = match next {
            Some(n) => {
                let target = self
                    .pools
                    .get(n.0 as usize)
                    .ok_or(ConfigError::UnknownPool(n))?;
                if target.class != PoolClass::Persistent {
                    return Err(ConfigError::WorkspaceChain);
                }
                let mut cur = n.0;
                while cur != NONE {
                    if cur == pool.0 {
                        return Err(ConfigError::Cycle);
                    }
                    cur = self.pools[cur as usize].next;
                }
                n.0
            }
            None => NONE,
        };
        let old_next = self.pools[p].next;
        if old_next == new_next {
            return Ok(());
        }
        self.pools[p].next = new_next;
        self.pools[p].reclaim_cursor = NONE;
        if old_next == NONE && new_next != NONE {
            // Parked nodes in a leaf pool were inner nodes whose descendants may sit
            // on the active chain; touching them restores ancestor-before-descendant order.
            while self.pools[p].parked.head != NONE {
                self.touch_member(self.pools[p].parked.head);
            }
        } else if old_next != NONE && new_next == NONE {
            // A leaf pool may not hold parked leaves; append parked nodes to the active tail
            // preserving their combined relative order.
            while self.pools[p].parked.head != NONE {
                let id = self.pools[p].parked.head;
                self.relink_member(id, MemberState::Chain, false);
            }
        }
        Ok(())
    }

    /// Returns the downstream eviction target of `pool`, if any.
    pub fn pool_next(&self, pool: PoolId) -> Option<PoolId> {
        let next = self.pools.get(pool.0 as usize)?.next;
        (next != NONE).then_some(PoolId(next))
    }

    /// The configured kinds.
    pub fn kinds(&self) -> &[Coverage] {
        &self.kinds
    }

    /// The kind of a region's slots.
    pub fn region_kind(&self, region: RegionId) -> Option<KindId> {
        self.regions.get(region.0 as usize).map(|r| r.kind)
    }

    /// Registered pages.
    pub fn page_count(&self) -> usize {
        self.page_count as usize
    }

    /// Tree nodes, not counting the root.
    pub fn node_count(&self) -> usize {
        self.nodes.count as usize
    }

    /// Allocated bytes in the page slab and index, node slab, global slot
    /// and chunk tables, replica spill storage and membership records. Node
    /// child and member allocations, leases and tickets are excluded.
    pub fn memory(&self) -> usize {
        use std::mem::size_of;
        self.pages.capacity() * size_of::<Page>()
            + self.table.allocation_size()
            + self.members.capacity() * size_of::<Member>()
            + self.nodes.entries.capacity() * size_of::<Node>()
            + self.objects.entries.capacity() * size_of::<SlotEntry>()
            + self.objects.chunks.capacity() * size_of::<SlotChunk>()
            + self.spill.capacity() * size_of::<Spill>()
            + self
                .spill
                .iter()
                .map(|s| match s {
                    Spill::Copies(c) if c.spilled() => c.capacity() * size_of::<u32>(),
                    _ => 0,
                })
                .sum::<usize>()
    }

    /// Descriptor occupancy for an individual region in a pooled tier.
    pub fn region_occupancy(&self, region: RegionId, pool: PoolId) -> Option<(u32, u32)> {
        let r = self.regions.get(region.0 as usize)?;
        let (_, idx) = r.shares.iter().find(|(p, _)| *p == pool.0)?;
        let q = &self.pools[pool.0 as usize].quotas[*idx as usize];
        (!r.failed).then_some((
            q.used,
            q.quota.min(r.len.saturating_sub(r.withheld)) - q.used,
        ))
    }

    /// Occupancy of a pool.
    pub fn pool_stats(&self, pool: PoolId) -> PoolStats {
        let Some(p) = self.pools.get(pool.0 as usize) else {
            return PoolStats::default();
        };
        let mut s = PoolStats {
            nodes: (p.chain.len + p.parked.len).saturating_add(self.catalog.eligible(pool)),
            parked: p.parked.len,
            ..PoolStats::default()
        };
        for q in &p.quotas {
            if !self.regions[q.region as usize].failed {
                s.quota += q.quota;
                s.used += q.used;
                s.evacuating += q.evac;
            }
        }
        s
    }

    /// New writes of `kind` the pool can allocate at their maximum size now.
    pub fn available(&self, pool: PoolId, kind: KindId) -> u32 {
        self.pools
            .get(pool.0 as usize)
            .map_or(0, |_| self.avail(pool.0, kind))
    }

    /// Descriptor quota of `kind` summed over the pool's writable regions.
    pub fn pool_kind_quota(&self, pool: PoolId, kind: KindId) -> u32 {
        self.pools
            .get(pool.0 as usize)
            .map_or(0, |_| self.live_quota(pool.0, kind))
    }

    /// The state of one slot, or `None` if it does not exist.
    pub fn slot_state(&self, slot: SlotId) -> Option<SlotState> {
        let e = self.entry(self.slot_num(slot)?);
        Some(match e.state() {
            Slot::Free => SlotState::Free,
            Slot::Lease(_) | Slot::Ticket(_) | Slot::Fill(_) | Slot::Retired => {
                SlotState::Writing {
                    pool: PoolId(e.pool()),
                }
            }
            Slot::Holds { page, moving } => SlotState::Holds {
                page: self.pages[page as usize].key(),
                pool: PoolId(e.pool()),
                moving,
            },
            Slot::Dead => SlotState::Dead,
        })
    }

    /// Every registered page, in no particular order.
    pub fn pages(&self) -> impl Iterator<Item = PageView<'_>> + '_ {
        self.pages.iter().filter(|p| p.depth > 0).map(|p| PageView {
            key: p.key(),
            prev: (p.prev != NONE).then(|| self.pages[p.prev as usize].key()),
            depth: p.depth,
            slots: self.replica_slots(p),
        })
    }

    /// Primary owner of a registered kind. Active readers and persistent
    /// backup copies also appear in [`Self::replicas`].
    pub fn owner(&self, key: PageKey, kind: KindId) -> Option<SlotId> {
        let page = self.lookup(key)?;
        self.copies(page)
            .find(|&s| self.kind_of(s) == kind && self.entry(s).is_owner() && !self.excluded(s))
            .map(|s| self.slot_id(s))
    }

    /// Monotonic counter incremented whenever page or replica visibility changes.
    pub fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch
    }

    #[inline]
    pub(super) fn bump_mutation(&mut self) {
        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
    }

    /// Immutable `Send + Sync` read view for lock-free parallel prefix queries.
    pub fn read_view(&self) -> ReadView<'_> {
        ReadView {
            draining_extents: self.draining_extents,
            boundary_mask: self.boundary_mask,
            pages: &self.pages,
            table: &self.table,
            spill: &self.spill,
            nodes: &self.nodes,
            regions: &self.regions,
            objects: &self.objects,
        }
    }

    #[cfg(feature = "serde")]
    pub(crate) fn advise_hugepages(&self) {
        advise_hugepage(&self.objects.entries);
        advise_hugepage(&self.pages);
        advise_hugepage(&self.page_incarnations);
        advise_hugepage(&self.page_parent_incarnations);
    }

    /// One fully resident path for this region. Other resident branches
    /// and isolated copies can still be found through `replicas`.
    /// While draining, an excluded copy in any region may hide a page.
    /// Keep tracking the physical path, but require per-page checks until
    /// all closed ranges are empty.
    pub fn resident_path(&self, id: RegionId) -> &[PageKey] {
        self.read_view().resident_path(id)
    }

    /// Lower bound for a chain of page hashes, with the same key contract
    /// as `query`. Only the certified path is prefix closed inside a region.
    pub fn resident_chain_prefix(&self, id: RegionId, keys: &[PageKey]) -> usize {
        self.read_view().resident_chain_prefix(id, keys)
    }

    /// The replicas of `key`, if registered.
    pub fn replicas(&self, key: PageKey) -> Option<ReplicaSlots<'_>> {
        self.lookup(key)
            .filter(|&p| self.draining_extents == 0 || !self.copies(p).any(|s| self.excluded(s)))
            .map(|p| self.replica_slots(&self.pages[p as usize]))
    }

    /// How much of `keys` is cached.
    ///
    /// Binary search over the keys, relying on prefix closure: if `keys[i]` is
    /// registered so is every key before it. Then, if `need` holds `Boundary`
    /// kinds, walks back to the deepest page carrying all of them. `EveryPage`
    /// kinds in `need` are always present.
    pub fn query(&self, keys: &[PageKey], need: KindSet) -> Hit {
        self.read_view().query(keys, need)
    }

    /// Fills `out` with the replicas of the pages `keys[range]`, in order.
    /// Stops early at the first page that is not registered; returns the number
    /// of pages located.
    ///
    /// The caller copies the slots out under its lock and maps them to
    /// transport locations outside it. Replicas of pages that a live lease has
    /// pinned stay readable until the lease ends.
    pub fn locate(&self, keys: &[PageKey], range: Range<u32>, out: &mut Locations) -> u32 {
        out.clear();
        let end = range.end.min(keys.len() as u32);
        let (end, mut p) = self.deepest(&keys[..end as usize]);
        if range.start >= end {
            out.offsets.push(0);
            return 0;
        }
        let count = (end - range.start) as usize;
        out.pages.reserve(count);
        while out.pages.len() < count {
            let remaining = count - out.pages.len();
            let mut next = p;
            // Visit consecutive slab entries without a dependent address
            // calculation until a prev link leaves the run.
            for (offset, page) in self.pages[..=p as usize]
                .iter()
                .rev()
                .take(remaining)
                .enumerate()
            {
                out.pages.push(p - offset as u32);
                next = page.prev;
                if next != p.wrapping_sub(offset as u32 + 1) {
                    break;
                }
            }
            p = next;
        }
        out.offsets.reserve(count + 1);
        out.slots.reserve(count);
        out.offsets.push(0);
        for &p in out.pages.iter().rev() {
            let page = &self.pages[p as usize];
            if page.copies[0] != NONE && page.copies[1] == NONE {
                out.slots.push(self.slot_id(page.copies[0]));
            } else {
                out.slots.extend(self.copies(p).map(|s| self.slot_id(s)));
            }
            out.offsets.push(out.slots.len() as u32);
        }
        end - range.start
    }

    /// Applies a batch of events in order, appending one result per event.
    pub fn apply(&mut self, events: &[Event<'_>], out: &mut Vec<Result<()>>) {
        out.reserve(events.len());
        for e in events {
            out.push(match *e {
                Event::Seal { lease, key, extra } => self.seal(lease, key, extra),
                Event::Finish { ticket, ok } => self.finish(ticket, ok),
                Event::Release { lease } => self.release(lease).map(|_| ()),
            });
        }
    }

    // ---- pages ----

    fn deepest(&self, keys: &[PageKey]) -> (u32, u32) {
        self.read_view().deepest(keys)
    }

    fn lookup(&self, key: PageKey) -> Option<u32> {
        let pages = &self.pages;
        self.table
            .find(key.hash64(), |&id| pages[id as usize].key() == key)
            .copied()
    }

    fn extra_copies(&self, more: u32) -> &[u32] {
        if more == NONE {
            &[]
        } else {
            self.spill[more as usize].copies().as_slice()
        }
    }

    fn copies(&self, p: u32) -> impl Iterator<Item = u32> + '_ {
        let page = &self.pages[p as usize];
        page.inline_copies()
            .iter()
            .chain(self.extra_copies(page.more))
            .copied()
    }

    fn replica_slots<'a>(&'a self, page: &'a Page) -> ReplicaSlots<'a> {
        ReplicaSlots {
            dir: self,
            inline: page.inline_copies(),
            spill: self.extra_copies(page.more),
        }
    }

    fn new_spill(&mut self, s: u32) -> u32 {
        let copies = Spill::Copies(SmallVec::from_slice(&[s]));
        if self.free_spill == NONE {
            let id = self.spill.len() as u32;
            self.spill.push(copies);
            id
        } else {
            let id = self.free_spill;
            let Spill::Free(next) = std::mem::replace(&mut self.spill[id as usize], copies) else {
                unreachable!("replica spill free list references live copies");
            };
            self.free_spill = next;
            id
        }
    }

    fn take_spill(&mut self, id: u32) -> SmallVec<[u32; 4]> {
        let record = std::mem::replace(&mut self.spill[id as usize], Spill::Free(self.free_spill));
        let Spill::Copies(copies) = record else {
            unreachable!("page references a free replica spill");
        };
        self.free_spill = id;
        copies
    }

    /// Monotonic logical incarnation of a currently registered page, or `None`
    /// if the page is absent. Rebuilding an evicted page always assigns a new
    /// incarnation.
    pub fn page_incarnation(&self, key: PageKey) -> Option<u64> {
        let p = self.lookup(key)?;
        let inc = self.page_incarnations.get(p as usize).copied().unwrap_or(0);
        (inc != 0).then_some(inc)
    }

    /// Recorded parent incarnation used when `key` was first published.
    pub fn page_parent_incarnation(&self, key: PageKey) -> Option<u64> {
        let p = self.lookup(key)?;
        Some(self.page_parent_incarnations[p as usize])
    }

    /// 1-based depth (number of full pages in chain) of a registered page.
    pub fn page_depth(&self, key: PageKey) -> Option<u32> {
        let p = self.lookup(key)?;
        Some(self.pages[p as usize].depth)
    }

    /// Predecessor key of a registered page, or `Some(None)` at depth 1.
    pub fn page_parent(&self, key: PageKey) -> Option<Option<PageKey>> {
        let p = self.lookup(key)?;
        let prev = self.pages[p as usize].prev;
        if prev == NONE {
            Some(None)
        } else {
            Some(Some(self.pages[prev as usize].key()))
        }
    }

    /// Whether a last-pool eviction removed a segment beginning with this
    /// key. Evidence expires on republication or replacement of its bucket.
    pub fn evicted_head(&self, key: PageKey) -> bool {
        self.evicted_heads.get(Self::eviction_bucket(key)) == Some(&Some(key))
    }

    const EVICTION_BUCKETS: usize = 4096;

    fn eviction_bucket(key: PageKey) -> usize {
        key.hash64() as usize % Self::EVICTION_BUCKETS
    }

    /// A registered prefix has a longer live path, possibly inside the
    /// same compressed segment.
    pub fn has_continuation(&self, key: PageKey) -> bool {
        self.lookup(key).is_some_and(|id| {
            let page = &self.pages[id as usize];
            page.next() != NONE
                || (page.end_of() != NONE && self.nodes[page.end_of() as usize].children.len() > 0)
        })
    }

    fn new_page(&mut self, key: PageKey, prev: u32, depth: u32) -> u32 {
        if self.evicted_head(key) {
            self.evicted_heads[Self::eviction_bucket(key)] = None;
        }
        let page = Page {
            key_lo: key.0 as u64,
            key_hi: (key.0 >> 64) as u64,
            prev,
            link: END,
            depth,
            copies: [NONE; INLINE_COPIES],
            more: NONE,
        };
        let inc = self.next_incarnation;
        self.next_incarnation = self
            .next_incarnation
            .checked_add(1)
            .expect("page incarnation counter exhausted");
        let parent_inc = if prev == NONE {
            0
        } else {
            self.page_incarnations[prev as usize]
        };
        let id = if self.free_page != NONE {
            let id = self.free_page;
            self.free_page = self.pages[id as usize].prev;
            self.pages[id as usize] = page;
            self.page_incarnations[id as usize] = inc;
            self.page_parent_incarnations[id as usize] = parent_inc;
            id
        } else {
            assert!(self.pages.len() < END as usize, "too many page IDs");
            let prev_cap = self.pages.capacity();
            self.pages.push(page);
            self.page_incarnations.push(inc);
            self.page_parent_incarnations.push(parent_inc);
            if self.pages.capacity() != prev_cap {
                advise_hugepage(&self.pages);
                advise_hugepage(&self.page_incarnations);
                advise_hugepage(&self.page_parent_incarnations);
            }
            (self.pages.len() - 1) as u32
        };
        let pages = &self.pages;
        self.table
            .insert_unique(key.hash64(), id, |&i| pages[i as usize].key_lo);
        self.page_count += 1;
        self.bump_mutation();
        id
    }

    /// Unregisters a page and frees every copy it has.
    fn delete_page(&mut self, p: u32) {
        let key = self.pages[p as usize].key();
        if self.request_mask != 0 {
            self.invalidate_checkpoint_anchor(key);
        }
        self.frontiers.invalidate_anchor(key);
        self.page_incarnations[p as usize] = 0;
        let page = &mut self.pages[p as usize];
        let copies = std::mem::replace(&mut page.copies, [NONE; INLINE_COPIES]);
        let more = std::mem::replace(&mut page.more, NONE);
        for s in copies {
            if s != NONE {
                self.forget_resident(p, s);
                self.release_slot(s);
            }
        }
        if more != NONE {
            for s in self.take_spill(more) {
                self.forget_resident(p, s);
                self.release_slot(s);
            }
        }
        if let Ok(e) = self.table.find_entry(key.hash64(), |&i| i == p) {
            e.remove();
        }
        let page = &mut self.pages[p as usize];
        page.depth = 0;
        page.link = END;
        page.prev = self.free_page;
        self.page_incarnations[p as usize] = 0;
        self.page_parent_incarnations[p as usize] = 0;
        self.free_page = p;
        self.page_count -= 1;
        self.bump_mutation();
    }

    fn page_live(&self, p: u32, key: PageKey) -> bool {
        self.pages
            .get(p as usize)
            .is_some_and(|pg| pg.depth > 0 && pg.key() == key)
    }

    /// Kinds with at least one complete copy on the page, as a bit set.
    fn page_kinds(&self, p: u32) -> u64 {
        self.read_view().page_kinds(p)
    }

    /// Publish an immutable component. Each kind has exactly one cache owner.
    /// Readers of the former owner keep their physical slot until their own
    /// fence, independently of logical prefix pins on this segment.
    fn attach(&mut self, p: u32, s: u32) {
        let kind = self.kind_of(s);
        let owner = self
            .copies(p)
            .find(|&old| self.kind_of(old) == kind && self.entry(old).is_owner());
        if let Some(old) = owner {
            self.retire_owner(p, old);
        }
        self.publish_copy(p, s, false);
    }

    fn remember_resident(&mut self, p: u32, s: u32) {
        let region = self.region_of(s) as usize;
        let page = &self.pages[p as usize];
        let i = (page.depth - 1) as usize;
        let path = &mut self.regions[region].resident_path;
        if path.get(i) != Some(&page.key())
            && (i == 0 || path.get(i - 1) == Some(&self.pages[page.prev as usize].key()))
        {
            path.truncate(i);
            path.push(page.key());
        }
    }

    fn publish_copy(&mut self, p: u32, s: u32, backup: bool) {
        self.bump_mutation();
        self.remember_resident(p, s);
        self.entry_mut(s).set_state(Slot::Holds {
            page: p,
            moving: false,
        });
        if backup {
            self.backups.insert(s);
            self.entry_mut(s).a |= BORROWED;
        }
        let page = &mut self.pages[p as usize];
        if let Some(slot) = page.copies.iter_mut().find(|c| **c == NONE) {
            *slot = s;
        } else if page.more == NONE {
            self.pages[p as usize].more = self.new_spill(s);
        } else {
            self.spill[page.more as usize].copies_mut().push(s);
        }
    }

    fn forget_backup(&mut self, s: u32) -> bool {
        if !self.backups.remove(&s) {
            return false;
        }
        let pool = self.entry(s).pool();
        let kind = self.kind_of(s);
        if let Some(slots) = self.pools[pool as usize].hot.get_mut(&kind) {
            slots.retain(|&slot| slot != s);
        }
        true
    }

    fn retire_owner(&mut self, page: u32, s: u32) {
        self.protect_inline_reader(page, s);
        self.entry_mut(s).a |= BORROWED;
        if self.entry(s).b == 0 {
            self.drop_copy(page, s);
        }
    }

    fn adopt_reader(&mut self, page: u32, owner: u32, reader: u32) {
        debug_assert!(self.entry(owner).is_owner());
        debug_assert!(!self.entry(reader).is_owner());
        debug_assert_eq!(self.kind_of(owner), self.kind_of(reader));
        self.retire_owner(page, owner);
        self.forget_backup(reader);
        self.entry_mut(reader).a &= !BORROWED;
    }

    fn forget_resident(&mut self, p: u32, s: u32) {
        let region = self.region_of(s) as usize;
        let page = &self.pages[p as usize];
        let i = (page.depth - 1) as usize;
        let path = &mut self.regions[region].resident_path;
        if path.get(i) == Some(&page.key()) {
            path.truncate(i);
        }
    }

    /// Returns the new owner pool if a surviving reader was elected.
    fn detach(&mut self, p: u32, s: u32) -> Option<u32> {
        self.bump_mutation();
        self.forget_resident(p, s);
        self.forget_backup(s);
        let mut elected = None;
        if self.entry(s).is_owner() {
            // The owner can disappear on a region failure. Elect a surviving
            // reader before its last reference goes away.
            let kind = self.kind_of(s);
            let survivor = self
                .copies(p)
                .filter(|&other| other != s && self.kind_of(other) == kind)
                .min();
            if let Some(other) = survivor {
                self.forget_backup(other);
                self.entry_mut(other).a &= !BORROWED;
                elected = Some(self.entry(other).pool());
            }
        }
        let page = &mut self.pages[p as usize];
        let inline = page.copies.iter().position(|&copy| copy == s);
        let more = page.more;
        if more == NONE {
            if let Some(i) = inline {
                let len = page.inline_copies().len();
                let last = len - 1;
                page.copies[i] = page.copies[last];
                page.copies[last] = NONE;
            }
            return elected;
        }
        let spill = self.spill[more as usize].copies_mut();
        if let Some(i) = inline {
            page.copies[i] = spill.pop().expect("nonempty spill");
        } else if let Some(i) = spill.iter().position(|&copy| copy == s) {
            spill.swap_remove(i);
        }
        if spill.is_empty() {
            page.more = NONE;
            self.take_spill(more);
        }
        elected
    }

    fn ensure_resident(&mut self, node: u32, pool: u32) {
        if self.member(node, pool).is_none() {
            let id = self.add_member(node, pool);
            if self.nodes[node as usize].pins == 0 {
                self.touch_member(id);
            }
        }
    }

    /// Retire a reader whose physical references have all completed.
    fn drop_copy(&mut self, p: u32, s: u32) {
        debug_assert!(!self.entry(s).is_owner());
        self.detach(p, s);
        self.release_slot(s);
    }

    // ---- slots ----

    fn slot_num(&self, s: SlotId) -> Option<u32> {
        let r = self.regions.get(s.region().0 as usize)?;
        (s.index() < r.len).then(|| r.base + s.index())
    }

    fn slot_id(&self, s: u32) -> SlotId {
        let region = self.region_of(s);
        self.slot_id_in(s, region)
    }

    fn slot_id_in(&self, s: u32, region: u32) -> SlotId {
        SlotId::new(RegionId(region), s - self.regions[region as usize].base)
    }

    fn entry(&self, s: u32) -> &SlotEntry {
        &self.objects.entries[s as usize]
    }

    fn entry_mut(&mut self, s: u32) -> &mut SlotEntry {
        &mut self.objects.entries[s as usize]
    }

    fn region_of(&self, s: u32) -> u32 {
        self.chunk_of(s).region
    }

    fn kind_of(&self, s: u32) -> KindId {
        self.chunk_of(s).kind
    }

    fn chunk_of(&self, s: u32) -> SlotChunk {
        self.objects.chunks[(s >> CHUNK_SHIFT) as usize]
    }

    #[inline]
    fn quota_mut(&mut self, pool: u32, region: u32) -> &mut Quota {
        let shares = &self.regions[region as usize].shares;
        let q = match shares.as_slice() {
            &[(p, q)] if p == pool => q,
            _ => shares
                .iter()
                .find_map(|&(p, q)| (p == pool).then_some(q))
                .expect("slot counted against a pool without quota on its region"),
        };
        &mut self.pools[pool as usize].quotas[q as usize]
    }

    fn avail(&self, pool: u32, kind: KindId) -> u32 {
        self.available_for(pool, kind, None, false)
    }

    /// Whether the pool has a live, writable (non-draining) region of `kind`.
    fn has_region_of(&self, pool: u32, kind: KindId) -> bool {
        self.pools[pool as usize].quotas.iter().any(|q| {
            let r = &self.regions[q.region as usize];
            r.kind == kind && !r.failed && !r.draining
        })
    }

    /// The pool's quota of `kind` over live writable regions: no reclaim can make more
    /// than this available.
    fn live_quota(&self, pool: u32, kind: KindId) -> u32 {
        self.pools[pool as usize]
            .quotas
            .iter()
            .filter_map(|q| {
                let r = &self.regions[q.region as usize];
                (r.kind == kind && !r.failed && !r.draining)
                    .then(|| q.quota.min(r.len - (r.closed.end - r.closed.start)))
            })
            .sum()
    }

    /// Asks the placement function for a writable region of `kind` in `pool`. Answers
    /// outside the candidates fall back to the default choice.
    fn choose(&mut self, pool: u32, kind: KindId, near: Option<RegionId>) -> Option<u32> {
        self.choose_excluding(pool, kind, near, None, None)
    }

    fn choose_excluding(
        &mut self,
        pool: u32,
        kind: KindId,
        near: Option<RegionId>,
        exclude: Option<u32>,
        len: Option<u64>,
    ) -> Option<u32> {
        self.choose_reachable(pool, kind, near, exclude, len, &|_, _| true)
    }

    fn choose_reachable(
        &mut self,
        pool: u32,
        kind: KindId,
        near: Option<RegionId>,
        exclude: Option<u32>,
        len: Option<u64>,
        reachable: &dyn Fn(RegionId, RegionId) -> bool,
    ) -> Option<u32> {
        let allowed = |r| near.is_none_or(|src| src.0 == r || reachable(src, RegionId(r)));
        let quotas = &self.pools[pool as usize].quotas;
        if self.placement.is_none()
            && let [q] = quotas.as_slice()
        {
            let r = &self.regions[q.region as usize];
            return (r.kind == kind
                && !r.failed
                && !r.draining
                && exclude != Some(q.region)
                && q.fits(r, len, near)
                && allowed(q.region))
            .then_some(q.region);
        }
        self.candidates.clear();
        let near_locality = near
            .and_then(|src| self.regions.get(src.0 as usize))
            .map_or(NONE, |r| r.locality);
        for q in quotas {
            let r = &self.regions[q.region as usize];
            if r.kind == kind
                && !r.failed
                && !r.draining
                && exclude != Some(q.region)
                && q.fits(r, len, near)
                && allowed(q.region)
            {
                self.candidates.push(Candidate {
                    region: RegionId(q.region),
                    available: q.quota.min(r.len.saturating_sub(r.withheld)) - q.used,
                    local: near_locality != NONE && r.locality == near_locality,
                });
            }
        }
        if self.candidates.is_empty() {
            return None;
        }
        let picked = self
            .placement
            .as_mut()
            .and_then(|placement| placement.place(PoolId(pool), kind, near, &self.candidates))
            .filter(|r| self.candidates.iter().any(|c| c.region == *r))
            .or_else(|| DefaultPlacement.place(PoolId(pool), kind, near, &self.candidates));
        picked.map(|r| r.0)
    }

    /// Takes a free slot of `region` for `pool`. The caller has checked the
    /// pool's quota there, which also guarantees a free slot.
    fn take(&mut self, pool: u32, region: u32, owner: Slot) -> u32 {
        self.take_sized(pool, region, owner, None)
    }

    #[inline]
    fn take_sized(&mut self, pool: u32, region: u32, owner: Slot, len: Option<u64>) -> u32 {
        let r = &mut self.regions[region as usize];
        let s = r
            .slots
            .take(r.base, r.len, |s| self.objects.entries[s as usize].a);
        if let Some(arena) = &mut r.arena {
            let capacity = len.unwrap_or_else(|| arena.max_object_bytes());
            let id = arena
                .reserve(s - r.base, capacity)
                .expect("arena reservation preflight");
            if let Some(len) = len {
                arena.commit(id, len).expect("copy length preflight");
            }
            let bytes = arena.charge(capacity).expect("valid capacity");
            self.quota_mut(pool, region).bytes += bytes;
        }
        self.objects.entries[s as usize] = SlotEntry::new(owner, pool);
        self.quota_mut(pool, region).used += 1;
        s
    }

    #[inline]
    fn alloc(&mut self, pool: u32, kind: KindId, owner: Slot) -> Option<u32> {
        let region = self.choose(pool, kind, None)?;
        Some(self.take(pool, region, owner))
    }

    /// Allocates `count` fixed slots of `kind` in `pool`, preferring contiguous
    /// physical runs when `count` meets [`crate::pool::CONTIGUOUS_RUN_MIN`].
    fn alloc_batch(
        &mut self,
        pool: u32,
        kind: KindId,
        owner: Slot,
        count: u32,
        out: &mut Vec<SlotId>,
    ) {
        if count == 0 {
            return;
        }
        if count >= crate::pool::CONTIGUOUS_RUN_MIN
            && self.placement.is_none()
            && !self.is_variable(kind)
        {
            let region = self.pools[pool as usize].quotas.iter().find_map(|q| {
                let r = &self.regions[q.region as usize];
                (r.kind == kind
                    && !r.failed
                    && !r.draining
                    && q.available_for(r, None, false) >= count)
                    .then_some(q.region)
            });
            if let Some(region) = region {
                let mut raw = Vec::with_capacity(count as usize);
                {
                    let r = &mut self.regions[region as usize];
                    let entries = &self.objects.entries;
                    r.slots
                        .take_batch(r.base, r.len, count, |s| entries[s as usize].a, &mut raw);
                }
                let entry = SlotEntry::new(owner, pool);
                let base = self.regions[region as usize].base;
                for &s in &raw {
                    self.objects.entries[s as usize] = entry;
                    out.push(SlotId::new(RegionId(region), s - base));
                }
                self.quota_mut(pool, region).used += count;
                return;
            }
        }
        for _ in 0..count {
            let s = self.alloc(pool, kind, owner).expect("room checked");
            out.push(self.slot_id(s));
        }
    }

    /// Returns an allocated slot to its region's free list. The caller has
    /// already removed it from any page.
    fn release_slot(&mut self, s: u32) {
        let e = *self.entry(s);
        let tag = e.tag();
        if tag == FREE || tag == DEAD {
            return;
        }
        if e.a & BORROWED != 0 && matches!(tag, HOLDS | MOVING) {
            self.forget_backup(s);
        }
        let region = self.region_of(s);
        let bytes = if self.span_mask != 0 {
            self.charge(s, region)
        } else {
            0
        };
        let quota = self.quota_mut(e.pool(), region);
        if tag == MOVING {
            quota.evac_bytes -= bytes;
            quota.evac -= 1;
        }
        if matches!(tag, HOLDS | MOVING) && e.b != 0 {
            self.objects.entries[s as usize] = SlotEntry {
                b: e.b,
                ..SlotEntry::new(Slot::Retired, e.pool())
            };
            return;
        }
        quota.used -= 1;
        quota.bytes -= bytes;
        let r = &mut self.regions[region as usize];
        if let Some(arena) = &mut r.arena {
            let id = arena
                .allocation(s - r.base)
                .expect("allocated slot has storage");
            assert!(arena.release(id));
        }
        if r.closed.contains(&(s - r.base)) {
            self.objects.entries[s as usize] = SlotEntry::FREE;
            r.withheld += 1;
            if !r.extent_in_use() {
                self.draining_extents -= 1;
                self.bump_mutation();
            }
            return;
        }
        self.objects.entries[s as usize] = SlotEntry {
            a: r.slots.release(s),
            ..SlotEntry::FREE
        };
    }

    // For a readable slot, b counts physical readers. A moving source owns
    // a reader itself, so even loss of the logical page cannot recycle its
    // address before the sole move ticket has completed.
    fn retain_reader(&mut self, s: u32) {
        let entry = self.entry_mut(s);
        if matches!(entry.tag(), HOLDS | MOVING) {
            entry.b = entry.b.checked_add(1).expect("too many slot readers");
        }
    }

    fn release_reader(&mut self, s: u32) {
        let e = self.entry_mut(s);
        match e.tag() {
            DEAD | FILL => return,
            HOLDS | MOVING | RETIRED => {}
            _ => unreachable!("reader of an unreserved slot"),
        }
        e.b -= 1;
        if e.b == 0 {
            if e.tag() == RETIRED {
                self.release_slot(s);
            } else if e.a & BORROWED != 0 {
                let page = e.a & !BORROWED;
                if !self.backups.contains(&s) {
                    self.drop_copy(page, s);
                }
            }
        }
    }

    #[inline]
    fn set_evac(&mut self, s: u32, region: u32) {
        self.retain_reader(s);
        let e = self.entry_mut(s);
        debug_assert_eq!(e.tag(), HOLDS);
        let pool = e.pool();
        e.meta = (MOVING << STATE_SHIFT) | pool;
        let bytes = if self.span_mask != 0 {
            self.charge(s, region)
        } else {
            0
        };
        let q = self.quota_mut(pool, region);
        q.evac += 1;
        q.evac_bytes += bytes;
    }

    #[inline]
    fn clear_evac(&mut self, s: u32) {
        let e = self.entry_mut(s);
        debug_assert_eq!(e.tag(), MOVING);
        let pool = e.pool();
        e.meta = (HOLDS << STATE_SHIFT) | pool;
        let region = self.region_of(s);
        let bytes = if self.span_mask != 0 {
            self.charge(s, region)
        } else {
            0
        };
        let q = self.quota_mut(pool, region);
        q.evac -= 1;
        q.evac_bytes -= bytes;
    }

    /// Moves a slot's quota from one pool to another without touching data.
    fn relabel(&mut self, s: u32, to: u32) {
        let from = self.entry(s).pool();
        let region = self.region_of(s);
        let bytes = if self.span_mask != 0 {
            self.charge(s, region)
        } else {
            0
        };
        let q = self.quota_mut(from, region);
        q.used -= 1;
        q.bytes -= bytes;
        let q = self.quota_mut(to, region);
        q.used += 1;
        q.bytes += bytes;
        self.entry_mut(s).set_pool(to);
    }

    // ---- tree ----

    fn end_depth(&self, n: u32) -> u32 {
        let end = self.nodes[n as usize].end;
        if end == NONE {
            0
        } else {
            self.pages[end as usize].depth
        }
    }

    fn first_key(&self, n: u32) -> PageKey {
        self.pages[self.nodes[n as usize].first as usize].key()
    }

    fn new_node(&mut self, parent: u32, first: u32, end: u32, start: u32) -> u32 {
        let node = PhysicalNode {
            first,
            end,
            last_used: 0,
            hits: 0,
            pins: 0,
            stop: NONE,
            pin_stop: NONE,
            pending: false,
            members: SmallVec::new(),
        };
        self.nodes.alloc(parent, start, node)
    }

    fn free_node(&mut self, n: u32) {
        let node = &mut self.nodes[n as usize];
        debug_assert_eq!(node.stop, NONE);
        debug_assert_eq!(node.pin_stop, NONE);
        debug_assert!(node.members.is_empty());
        self.nodes.free(n);
    }

    /// The node whose segment contains the page: follow `next` to the end.
    fn node_of_page(&self, mut p: u32) -> u32 {
        loop {
            let pg = &self.pages[p as usize];
            if pg.link > END {
                return pg.link & !END;
            }
            p = pg.link;
        }
    }

    /// The node whose segment contains depth `m` along `keys`, or the root for
    /// 0. The pages must be registered.
    fn descend(&self, keys: &[PageKey], m: u32) -> u32 {
        let mut n = ROOT;
        while self.end_depth(n) < m {
            let d = self.end_depth(n);
            n = self.nodes[n as usize]
                .children
                .get(keys[d as usize])
                .expect("registered prefix has a path");
        }
        n
    }

    /// Maximum bounded reuse count for LRU-K prefix eviction protection.
    const MAX_REF_HITS: u16 = 8;

    fn pin_chain(&mut self, mut n: u32) {
        while n != ROOT {
            self.pin(n);
            n = self.nodes[n as usize].parent;
        }
    }

    fn record_hit_chain(&mut self, mut n: u32) {
        while n != ROOT {
            let hits = &mut self.nodes[n as usize].hits;
            *hits = hits.saturating_add(1).min(Self::MAX_REF_HITS);
            n = self.nodes[n as usize].parent;
        }
    }

    /// Unpins from `n` up to the root, deepest first, merging nodes that were
    /// waiting for their pins to drop.
    fn unpin_chain(&mut self, mut n: u32, demand: Option<u64>) {
        while n != ROOT {
            let parent = self.nodes[n as usize].parent;
            if let Some(tick) = demand {
                self.nodes[n as usize].last_used = tick;
            }
            self.unpin(n);
            self.try_merge(n);
            n = parent;
        }
    }
}
