//! Leases: admission, sealing, growth and release.

use smallvec::SmallVec;

use super::fill::{FillKey, FillState};
use super::ticket::TicketKind;
use super::{Directory, NO_SLOT, NONE, PoolClass, ROOT, Slot, Usage};
use crate::{
    Coverage, Error, KindId, KindSet, LeaseId, PageKey, PinId, PoolId, RegionId, Result, SlotId,
    Ticket,
};

/// A request to admit a lease; see [`Directory::admit`].
#[derive(Debug, Clone, Copy)]
pub struct Admit<'a> {
    /// Keys of the prompt's full pages. Only the first `use_pages` are read.
    pub keys: &'a [PageKey],
    /// Cached pages to use, at most [`Hit::usable`](super::Hit::usable) for
    /// the same `need`.
    pub use_pages: u32,
    /// `Boundary` kinds the last used page must provide.
    pub need: KindSet,
    /// The workspace pool the request runs in.
    pub workspace: PoolId,
    /// Page-table entries to allocate after the cached ones: the rest of the
    /// prompt, the partial tail page and room for decoding.
    pub new_pages: u32,
    /// Private slots per kind, outside the tree, such as a sliding-window ring.
    pub private: &'a [(KindId, u32)],
    /// Depths already counted by earlier leases of this request.
    /// Only deeper pages contribute to [`Usage`].
    pub accounted: u32,
}

/// A component the lease needs copied into its workspace before it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Load {
    /// Logical page index (0-based) within the lease.
    pub page: u32,
    /// The component's kind.
    pub kind: KindId,
    /// The workspace slot to fill. Pick a source among the page's replicas
    /// from [`Directory::locate`].
    pub dst: SlotId,
    /// The ticket filling `dst`, which may belong to another lease.
    pub ticket: Ticket,
}

pub(super) struct PlannedLoad {
    key: FillKey,
    page: u32,
    page_id: u32,
    column: u32,
    fill: u32,
    reserved: u32,
}

/// Rejection reason when a physical seal range cannot advance the canonical chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealReject {
    /// Lease is unknown or its generation does not match.
    UnknownLease,
    /// Lease is broken (region failed or invalidated).
    Broken,
    /// Batch starts beyond the lease's current sealed depth (gap).
    Gap,
    /// Predecessor key or incarnation does not match the lease's path at `start_depth`.
    PredecessorMismatch,
    /// An already-sealed page in `[start_depth..cur_depth)` has a different key than reported.
    ReplayConflict,
    /// Lease has no page-table slot for the page being sealed.
    NoEntry,
    /// A newly computed page collided with an existing canonical page from another writer.
    CanonicalConflict,
    /// Key is registered under a different parent page, or parent incarnation changed.
    ChainMismatch,
    /// Boundary slot or span payload is invalid.
    InvalidSlot,
}

/// Contiguous physical sealing progress on a lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealProgress {
    /// Highest contiguous sealed depth on the lease (in full pages).
    pub depth: u32,
    /// Physical key at `depth`, or `None` when `depth == 0`.
    pub key: Option<PageKey>,
    /// Canonical incarnation at `depth`, or `0` when `depth == 0`.
    pub incarnation: u64,
    /// First rejected 0-based page index and reason, if any.
    pub rejected_at: Option<(u32, SealReject)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SealMode {
    /// First-writer canonical policy for newly computed pages: keep the first
    /// published version and reject independent duplicate writers without attaching bytes.
    FirstWriter,
    /// Verified copy (e.g. P/D copy or legacy dedup): attach to an existing page
    /// and inherit its incarnation.
    VerifiedCopy,
    /// Verified copy requiring exact source incarnation match.
    VerifiedCopyAt(u64),
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Lease {
    pub(super) generation: u32,
    pub(super) live: bool,
    pub(super) broken: bool,
    /// True once an independent duplicate conflict prevented advancing past `depth`.
    /// The lease remains live to finish privately, but cannot publish dependent pages.
    pub(super) conflicted: bool,
    pub(super) workspace: u32,
    /// Deepest node of the lease's path; every node from here to the root
    /// counts this lease in its pins.
    pub(super) node: u32,
    pub(super) stop_prev: u32,
    pub(super) stop_next: u32,
    /// Pages on the path so far.
    pub(super) depth: u32,
    /// Cached entries precede this index and never belong to the lease.
    pub(super) admitted: u32,
    /// Page at `depth`, or [`NONE`] at depth 0.
    pub(super) cur: u32,
    /// Canonical incarnation of `cur`, or `0` at depth 0.
    pub(super) cur_incarnation: u64,
    /// One page table per `EveryPage` kind, in kind order.
    pub(super) tables: Vec<Vec<SlotId>>,
    pub(super) boundary: SmallVec<[(KindId, SlotId); 1]>,
    pub(super) private: Vec<SlotId>,
    /// Boundary components written by this lease that remain readable until release.
    pub(super) sealed_boundary: Vec<u32>,
    pub(super) loads: Vec<Load>,
    pub(super) fills: Vec<u32>,
    pub(super) ticket: Option<Ticket>,
    pub(super) usage: Usage,
    pub(super) accounted: u32,
}

impl Lease {
    /// Includes inline readers and shared fill destinations, which occupy
    /// the same table or boundary position as a local hit.
    pub(super) fn uses_region(&self, region: RegionId) -> bool {
        self.tables
            .iter()
            .flatten()
            .chain(&self.private)
            .chain(self.boundary.iter().map(|(_, s)| s))
            .any(|s| s.region() == region)
    }
}

/// A read-only view of a live lease.
#[derive(Debug, Clone, Copy)]
pub struct LeaseView<'a> {
    dir: &'a Directory,
    lease: &'a Lease,
}

impl<'a> LeaseView<'a> {
    /// The page table of an `EveryPage` kind: one workspace slot per logical
    /// page, in order. The engine reads it as its page table.
    pub fn table(&self, kind: KindId) -> Option<&'a [SlotId]> {
        let o = *self.dir.ordinal.get(usize::from(kind.0))?;
        self.lease.tables.get(usize::from(o)).map(|t| &t[..])
    }

    /// Workspace slots holding the `Boundary` components of the last cached
    /// page that the admission asked for.
    pub fn boundary(&self) -> &'a [(KindId, SlotId)] {
        &self.lease.boundary
    }

    /// Private slots, outside the tree.
    pub fn private(&self) -> &'a [SlotId] {
        &self.lease.private
    }

    /// Components to wait for before running, in page order. Only entries
    /// with this lease's own ticket require it to initiate a transfer.
    pub fn loads(&self) -> &'a [Load] {
        &self.lease.loads
    }

    /// This lease's transfer ticket, or `None` if it started no transfers.
    /// Wait for other tickets via [`Self::loads`]. The ticket stays listed after it finishes; finishing
    /// it again returns [`Error::UnknownTicket`].
    pub fn ticket(&self) -> Option<Ticket> {
        self.lease.ticket
    }

    /// Whether this lease owns a live load with redundant candidate holds.
    pub fn has_alternate_sources(&self) -> bool {
        self.ticket()
            .and_then(|ticket| self.dir.ticket_idx(ticket).ok())
            .is_some_and(|idx| {
                let rec = &self.dir.tickets[idx as usize];
                rec.sources.len() > rec.fills.len()
            })
    }

    /// Whether any shared or private load for this lease failed.
    pub fn load_failed(&self) -> bool {
        self.lease
            .fills
            .iter()
            .any(|&id| self.dir.fill(id).state == FillState::Failed)
    }

    /// Physical page counts above the request’s accounted depth.
    pub fn usage(&self) -> Usage {
        self.lease.usage
    }

    /// Pages on the lease's path: cached plus sealed.
    pub fn depth(&self) -> u32 {
        self.lease.depth
    }

    /// The workspace pool.
    pub fn workspace(&self) -> PoolId {
        PoolId(self.lease.workspace)
    }

    /// Whether a region failure cut the lease's path or took its slots; a
    /// broken lease can only be released.
    pub fn broken(&self) -> bool {
        self.lease.broken
    }

    /// Physical key at `depth()`, or `None` when `depth() == 0`.
    pub fn cur_key(&self) -> Option<PageKey> {
        (self.lease.cur != NONE).then(|| self.dir.pages[self.lease.cur as usize].key())
    }

    /// Canonical incarnation of the page at `depth()`, or `0` when `depth() == 0`.
    pub fn cur_incarnation(&self) -> u64 {
        self.lease.cur_incarnation
    }

    /// Whether this lease hit a canonical first-writer conflict and may only finish privately.
    pub fn conflicted(&self) -> bool {
        self.lease.conflicted
    }
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct PinRec {
    // A fork exposes physical copies that evacuation can move even while
    // the logical path is pinned. Retain them until the consumer fences.
    pub(super) fork_readers: Box<[u32]>,
    pub(super) generation: u32,
    pub(super) live: bool,
    pub(super) broken: bool,
    /// Deepest node of the pinned prefix; every node from here to the root
    /// counts this pin in its `pins`.
    pub(super) node: u32,
    pub(super) depth: u32,
    pub(super) stop_prev: u32,
    pub(super) stop_next: u32,
}

fn pin_id(idx: u32, generation: u32) -> PinId {
    PinId((u64::from(generation) << 32) | u64::from(idx))
}

fn lease_id(idx: u32, generation: u32) -> LeaseId {
    LeaseId((u64::from(generation) << 32) | u64::from(idx))
}

impl Directory {
    /// Maximum page count for opportunistic workspace head reuse.
    pub const HOT_PREFIX_PAGES: usize = 8;

    fn link_stop(&mut self, li: u32, n: u32) {
        let head = std::mem::replace(&mut self.nodes[n as usize].stop, li);
        let l = &mut self.leases[li as usize];
        l.node = n;
        l.stop_prev = NONE;
        l.stop_next = head;
        if head != NONE {
            self.leases[head as usize].stop_prev = li;
        }
    }

    fn unlink_stop(&mut self, li: u32) {
        let l = &mut self.leases[li as usize];
        let prev = std::mem::replace(&mut l.stop_prev, NONE);
        let next = std::mem::replace(&mut l.stop_next, NONE);
        if prev == NONE {
            self.nodes[l.node as usize].stop = next;
        } else {
            self.leases[prev as usize].stop_next = next;
        }
        if next != NONE {
            self.leases[next as usize].stop_prev = prev;
        }
    }

    fn link_pin_stop(&mut self, pi: u32, n: u32) {
        let head = std::mem::replace(&mut self.nodes[n as usize].pin_stop, pi);
        let p = &mut self.pins[pi as usize];
        p.node = n;
        p.stop_prev = NONE;
        p.stop_next = head;
        if head != NONE {
            self.pins[head as usize].stop_prev = pi;
        }
    }

    fn unlink_pin_stop(&mut self, pi: u32) {
        let p = &mut self.pins[pi as usize];
        let prev = std::mem::replace(&mut p.stop_prev, NONE);
        let next = std::mem::replace(&mut p.stop_next, NONE);
        if prev == NONE {
            self.nodes[p.node as usize].pin_stop = next;
        } else {
            self.pins[prev as usize].stop_next = next;
        }
        if next != NONE {
            self.pins[next as usize].stop_prev = prev;
        }
    }

    fn new_pin(&mut self) -> u32 {
        super::issue_index(&mut self.pins, &mut self.free_pin, |record| {
            record.generation
        })
    }

    pub(super) fn pin_idx(&self, id: PinId) -> Result<u32> {
        let idx = id.0 as u32;
        match self.pins.get(idx as usize) {
            Some(p) if p.live && p.generation == (id.0 >> 32) as u32 => Ok(idx),
            _ => Err(Error::UnknownPin),
        }
    }

    /// Pins a cached prefix of `depth` pages against eviction without allocating workspace slots.
    pub fn pin_prefix(&mut self, keys: &[PageKey], depth: u32) -> Result<PinId> {
        if depth == 0
            || depth as usize > keys.len()
            || (self.draining_extents != 0 && self.deepest(&keys[..depth as usize]).0 != depth)
        {
            return Err(Error::NotCached);
        }
        let page = self
            .lookup(keys[depth as usize - 1])
            .ok_or(Error::NotCached)?;
        if self.pages[page as usize].depth != depth {
            return Err(Error::NotCached);
        }
        Ok(self.pin_page(page, depth))
    }

    /// Pins a single sealed full page (and its prefix chain) for cloning its
    /// common prefix rows during a partial-page branch fork (`SealedPageClone`).
    ///
    /// Verifies that `key` is currently live with `expected_incarnation` (when
    /// nonzero) and returns `(pin, copies)` without inserting `key` into any
    /// request's page table.
    pub fn pin_page_for_fork(
        &mut self,
        key: PageKey,
        expected_incarnation: u64,
    ) -> Result<(PinId, Vec<(KindId, SlotId)>)> {
        self.pin_page_for_fork_where(key, expected_incarnation, |_, _| true)
    }

    /// Restrict the physical fork grant to the slots selected for reading.
    /// The prefix pin protects the logical path independently of those slots.
    pub fn pin_page_for_fork_where(
        &mut self,
        key: PageKey,
        expected_incarnation: u64,
        mut select: impl FnMut(KindId, SlotId) -> bool,
    ) -> Result<(PinId, Vec<(KindId, SlotId)>)> {
        let page = self.lookup(key).ok_or(Error::NotCached)?;
        let actual_inc = self
            .page_incarnations
            .get(page as usize)
            .copied()
            .unwrap_or(0);
        if expected_incarnation != 0 && actual_inc != expected_incarnation {
            return Err(Error::NotCached);
        }
        let readers: Box<[u32]> = self
            .copies(page)
            .filter(|&s| !self.excluded(s) && select(self.kind_of(s), self.slot_id(s)))
            .collect();
        if readers.is_empty() {
            return Err(Error::NotCached);
        }
        let depth = self.pages[page as usize].depth;
        let pin = self.pin_page(page, depth);
        let mut copies = Vec::with_capacity(readers.len());
        for &slot in &readers {
            self.retain_reader(slot);
            copies.push((self.kind_of(slot), self.slot_id(slot)));
        }
        self.pins[pin.0 as u32 as usize].fork_readers = readers;
        Ok((pin, copies))
    }

    /// Lists current physical `(KindId, SlotId)` copies of a live sealed page
    /// without pinning it (for read-only reachability / cost checks).
    pub fn page_copies(
        &self,
        key: PageKey,
        expected_incarnation: u64,
    ) -> Option<Vec<(KindId, SlotId)>> {
        let page = self.lookup(key)?;
        let actual_inc = self
            .page_incarnations
            .get(page as usize)
            .copied()
            .unwrap_or(0);
        if expected_incarnation != 0 && actual_inc != expected_incarnation {
            return None;
        }
        let copies: Vec<(KindId, SlotId)> = self
            .copies(page)
            .filter(|&s| !self.excluded(s))
            .map(|s| (self.kind_of(s), self.slot_id(s)))
            .collect();
        (!copies.is_empty()).then_some(copies)
    }

    pub(super) fn pin_page(&mut self, page: u32, depth: u32) -> PinId {
        let node = self.node_of_page(page);
        self.pin_chain(node);
        let pi = self.new_pin();
        let generation = {
            let p = &mut self.pins[pi as usize];
            p.generation += 1;
            p.live = true;
            p.broken = false;
            p.depth = depth;
            p.generation
        };
        self.link_pin_stop(pi, node);
        pin_id(pi, generation)
    }

    /// Releases a prefix pin created by [`Self::pin_prefix`], letting its nodes return to LRU
    /// chains and merge if no other pins or leases hold them.
    pub fn unpin_prefix(&mut self, pin: PinId) -> Result<()> {
        let pi = self.pin_idx(pin)?;
        for slot in std::mem::take(&mut self.pins[pi as usize].fork_readers) {
            self.release_reader(slot);
        }
        if !self.pins[pi as usize].broken {
            self.unlink_pin_stop(pi);
            let node = self.pins[pi as usize].node;
            self.unpin_chain(node, None);
        }
        let p = &mut self.pins[pi as usize];
        p.live = false;
        p.broken = false;
        p.node = ROOT;
        p.depth = 0;
        super::recycle_index(&mut self.free_pin, pi, p.generation);
        Ok(())
    }

    /// Detaches a prefix pin from the tree after a region failure cut its path.
    pub(super) fn break_pin(&mut self, pi: u32) {
        if self.pins[pi as usize].broken {
            return;
        }
        self.unlink_pin_stop(pi);
        let p = &mut self.pins[pi as usize];
        p.broken = true;
        let node = std::mem::replace(&mut p.node, ROOT);
        self.unpin_chain(node, None);
    }

    pub(super) fn lease_idx(&self, id: LeaseId) -> Result<u32> {
        let idx = id.0 as u32;
        match self.leases.get(idx as usize) {
            Some(l) if l.live && l.generation == (id.0 >> 32) as u32 => Ok(idx),
            _ => Err(Error::UnknownLease),
        }
    }

    /// A live lease.
    pub fn lease(&self, id: LeaseId) -> Option<LeaseView<'_>> {
        let idx = self.lease_idx(id).ok()?;
        Some(LeaseView {
            dir: self,
            lease: &self.leases[idx as usize],
        })
    }

    fn check_kind(&self, kind: KindId) -> Result<()> {
        if usize::from(kind.0) < self.kinds.len() {
            Ok(())
        } else {
            Err(Error::UnknownKind(kind))
        }
    }

    /// A copy of the page's `kind` already in the workspace pool.
    fn workspace_copy(&self, p: u32, kind: KindId, w: u32) -> Option<SlotId> {
        let page = &self.pages[p as usize];
        let matching_slot = |s| {
            let chunk = self.chunk_of(s);
            (chunk.kind == kind && self.entry(s).pool() == w)
                .then(|| self.slot_id_in(s, chunk.region))
        };
        for s in page.copies {
            if s == NONE {
                return None;
            }
            if let Some(slot) = matching_slot(s) {
                return Some(slot);
            }
        }
        self.extra_copies(page.more)
            .iter()
            .copied()
            .find_map(matching_slot)
    }

    /// Copies the deepest run whose first replicas all belong to an
    /// exclusive workspace region. Within each slab run, the next address
    /// can be computed without waiting for the current page's prev link.
    fn copy_workspace_tail(
        &self,
        mut p: u32,
        table: &mut [SlotId],
        region: u32,
    ) -> (u32, usize, bool) {
        // All bits stay set exactly when every second copy is NONE.
        // Shared slots need explicit readers, but can still use the linear scan.
        let mut unique = NONE;
        let r = &self.regions[region as usize];
        let mut remaining = table.len();
        while remaining != 0 {
            let mut next = p;
            let mut copied = 0;
            let pages = self.pages[..=p as usize].iter().rev();
            for (page, dest) in pages.zip(table[..remaining].iter_mut().rev()) {
                let index = page.copies[0].wrapping_sub(r.base);
                if index >= r.len {
                    return (next, remaining - copied, unique == NONE);
                }
                unique &= page.copies[1];
                *dest = SlotId::new(RegionId(region), index);
                copied += 1;
                next = page.prev;
                if next != p.wrapping_sub(copied as u32) {
                    break;
                }
            }
            remaining -= copied;
            p = next;
        }
        (p, remaining, unique == NONE)
    }

    /// Makes sure the workspace can allocate `counts[k]` slots of each kind,
    /// reclaiming synchronously where it cannot.
    fn ensure_room(&mut self, w: u32, counts: &[u32]) -> Result<()> {
        for (k, &n) in counts.iter().enumerate() {
            let kind = KindId(k as u16);
            if n > 0 && self.avail(w, kind) < n {
                // `sync_reclaim` does nothing when the live quota cannot hold `n`.
                self.sync_reclaim(w, kind, n);
                let available = self.avail(w, kind);
                if available < n {
                    return Err(Error::Exhausted {
                        pool: PoolId(w),
                        kind,
                        requested: n,
                        available,
                    });
                }
            }
        }
        Ok(())
    }

    fn new_lease(&mut self) -> u32 {
        super::issue_index(&mut self.leases, &mut self.free_lease, |record| {
            record.generation
        })
    }

    /// True if this workspace can join existing tickets for the entire
    /// prefix without initiating a transfer. Rechecked by admission.
    pub fn prefix_loading(&self, workspace: PoolId, keys: &[PageKey]) -> bool {
        !keys.is_empty()
            && !self.loading.is_empty()
            && (self.draining_extents == 0 || self.deepest(keys).0 as usize == keys.len())
            && keys.iter().all(|&key| {
                self.lookup(key).is_some_and(|p| {
                    self.every.iter().all(|&kind| {
                        self.workspace_copy(p, kind, workspace.0).is_some() || {
                            let fill = self.plan_load(p, 0, kind, workspace.0, 0).fill;
                            fill != NONE && self.can_join_fill(fill)
                        }
                    })
                })
            })
    }

    fn can_join_fill(&self, id: u32) -> bool {
        let fill = self.fill(id);
        self.tickets[fill.ticket as usize].joinable && !self.excluded(fill.dst)
    }

    fn plan_load(&self, p: u32, page: u32, kind: KindId, pool: u32, column: usize) -> PlannedLoad {
        let key = FillKey {
            page: self.pages[p as usize].key(),
            kind,
            pool,
            payload: if self.is_variable(kind) {
                self.copies(p)
                    .find(|&s| self.kind_of(s) == kind)
                    .and_then(|s| self.copy_len(s))
                    .unwrap_or(0)
            } else {
                0
            },
        };
        let fill = self.find_loading(key).unwrap_or(NONE);
        PlannedLoad {
            key,
            page,
            page_id: p,
            column: column as u32,
            fill,
            reserved: NONE,
        }
    }

    /// New pages and private slots reserve the maximum before smaller fills
    /// take space. Reserve transfer destinations in descending payload order,
    /// publishing no fill or lease until every hole and quota check succeeds.
    fn reserve_span_loads(&mut self, w: u32, li: u32, plan: &mut [PlannedLoad]) -> Result<()> {
        let mut sizes = Vec::new();
        for (idx, load) in plan.iter().enumerate() {
            if load.fill == NONE && self.is_variable(load.key.kind) {
                let len = load.key.payload;
                if len == 0 {
                    return Err(Error::NotCached);
                }
                sizes.push((std::cmp::Reverse(len), idx));
            }
        }
        sizes.sort_unstable();
        for (std::cmp::Reverse(len), idx) in sizes {
            let load = &mut plan[idx];
            let kind = load.key.kind;
            if !self.can_fit(PoolId(w), kind, len) {
                self.sync_reclaim_for(w, kind, 1, Some(len));
            }
            let region = self
                .choose_excluding(w, kind, None, None, Some(len))
                .ok_or(Error::Exhausted {
                    pool: PoolId(w),
                    kind,
                    requested: 1,
                    available: 0,
                })?;
            load.reserved = self.take_sized(w, region, Slot::Lease(li), Some(len));
        }
        Ok(())
    }

    fn allocate_writes(
        &mut self,
        lease: &mut Lease,
        li: u32,
        range: std::ops::Range<u32>,
        private: &[(KindId, u32)],
    ) {
        let w = lease.workspace;
        // The common single-region grant needs one quota update, regardless
        // of the number of pages. The admission preflight guaranteed room.
        if self.span_mask == 0
            && self.placement.is_none()
            && private.is_empty()
            && let [table] = lease.tables.as_mut_slice()
            && let [q] = self.pools[w as usize].quotas.as_mut_slice()
        {
            let r = &mut self.regions[q.region as usize];
            let count = range.end - range.start;
            debug_assert!(q.quota - q.used >= count);
            let entries = &mut self.objects.entries;
            let owner = super::SlotEntry::new(Slot::Lease(li), w);
            q.used += count;
            table.reserve(count as usize);
            if count >= crate::pool::CONTIGUOUS_RUN_MIN {
                let mut raw = Vec::with_capacity(count as usize);
                r.slots
                    .take_batch(r.base, r.len, count, |s| entries[s as usize].a, &mut raw);
                for s in raw {
                    entries[s as usize] = owner;
                    table.push(SlotId::new(RegionId(q.region), s - r.base));
                }
            } else {
                for _ in range {
                    let s = r.slots.take(r.base, r.len, |s| entries[s as usize].a);
                    entries[s as usize] = owner;
                    table.push(SlotId::new(RegionId(q.region), s - r.base));
                }
            }
            return;
        }
        let count = range.end - range.start;
        for o in 0..self.every.len() {
            let k = self.every[o];
            let table = &mut lease.tables[o];
            if table.len() == range.start as usize {
                self.alloc_batch(w, k, Slot::Lease(li), count, table);
            } else {
                let mut batch = Vec::with_capacity(count as usize);
                self.alloc_batch(w, k, Slot::Lease(li), count, &mut batch);
                table.resize(range.end as usize, NO_SLOT);
                for (offset, slot) in batch.into_iter().enumerate() {
                    table[range.start as usize + offset] = slot;
                }
            }
        }
        lease.private.clear();
        for &(k, n) in private {
            for _ in 0..n {
                let s = self.alloc(w, k, Slot::Lease(li)).expect("room checked");
                lease.private.push(self.slot_id(s));
            }
        }
    }

    /// Admits a request: pins its cached path, reuses copies already in the
    /// workspace and in-flight loads, and allocates slots for new loads, new
    /// pages and private state. On [`Error::Exhausted`] nothing is allocated
    /// or registered as a load holder. Synchronous reclaim may still have run.
    /// A required fill closed to new joiners yields [`Error::NotCached`]
    /// until it completes or is invalidated.
    pub fn admit(&mut self, req: &Admit<'_>) -> Result<LeaseId> {
        let w = req.workspace.0;
        if self
            .pools
            .get(w as usize)
            .is_none_or(|p| p.class != PoolClass::Workspace)
        {
            return Err(Error::InvalidWorkspace(req.workspace));
        }
        for &(k, _) in req.private {
            self.check_kind(k)?;
        }
        if let Some(k) = req.need.iter().find(|k| self.check_kind(*k).is_err()) {
            return Err(Error::UnknownKind(k));
        }
        let m = req.use_pages;
        if m as usize > req.keys.len()
            || (self.draining_extents != 0 && self.deepest(&req.keys[..m as usize]).0 != m)
        {
            return Err(Error::NotCached);
        }
        let want = req.need.bits() & self.boundary_mask;
        let cur = if m == 0 {
            NONE
        } else {
            self.lookup(req.keys[m as usize - 1])
                .ok_or(Error::NotCached)?
        };
        if cur != NONE
            && (self.pages[cur as usize].depth != m || self.page_kinds(cur) & want != want)
        {
            return Err(Error::NotCached);
        }
        let total = m.checked_add(req.new_pages).ok_or(Error::Exhausted {
            pool: req.workspace,
            kind: KindId(0),
            requested: u32::MAX,
            available: 0,
        })?;
        let node = self.descend(req.keys, m);
        self.pin_chain(node);

        let mut plan = std::mem::take(&mut self.load_plan);
        plan.clear();
        let mut counts = [0u32; 64];
        let li = self.new_lease();
        let mut lease = std::mem::take(&mut self.leases[li as usize]);
        lease.tables.resize_with(self.every.len(), Vec::new);
        // Every cached column is overwritten by the local scan or marked
        // as a pending load. Keep initialized storage across lease reuse.
        for t in &mut lease.tables {
            t.resize(m as usize, NO_SLOT);
        }
        let mut inline = m != 0 && self.pools[w as usize].inline_reader.is_none();
        let mut hot_hits = 0u64;
        let mut p = cur;
        let mut d = m as usize;
        if let [kind] = self.every.as_slice()
            && let [quota] = self.pools[w as usize].quotas.as_slice()
        {
            let region = &self.regions[quota.region as usize];
            if region.kind == *kind && region.shares.len() == 1 {
                let unique;
                (p, d, unique) = self.copy_workspace_tail(p, &mut lease.tables[0], quota.region);
                inline &= unique;
                if !unique && d < Self::HOT_PREFIX_PAGES && !self.backups.is_empty() {
                    for &slot in lease.tables[0].iter().take(Self::HOT_PREFIX_PAGES).skip(d) {
                        hot_hits += u64::from(self.backups.contains(&self.slot_num(slot).unwrap()));
                    }
                }
            }
        }
        while p != NONE {
            d -= 1;
            for (o, &k) in self.every.iter().enumerate() {
                if let Some(s) = self.workspace_copy(p, k, w) {
                    lease.tables[o][d] = s;
                    if inline || d < Self::HOT_PREFIX_PAGES {
                        let slot = self.slot_num(s).expect("registered workspace copy");
                        if !self.entry(slot).is_owner() {
                            inline = false;
                            hot_hits += u64::from(self.backups.contains(&slot));
                        }
                    }
                } else {
                    lease.tables[o][d] = NO_SLOT;
                    let load = self.plan_load(p, d as u32, k, w, o);
                    counts[usize::from(k.0)] += u32::from(load.fill == NONE);
                    plan.push(load);
                }
            }
            p = self.pages[p as usize].prev;
        }
        let boundary_start = plan.len();
        lease.boundary.clear();
        if cur != NONE {
            for k in KindSet::from_bits(want).iter() {
                let column = lease.boundary.len();
                let s = self.workspace_copy(cur, k, w);
                if s.is_none() {
                    let load = self.plan_load(cur, m - 1, k, w, column);
                    counts[usize::from(k.0)] += u32::from(load.fill == NONE);
                    plan.push(load);
                }
                lease.boundary.push((k, s.unwrap_or(NO_SLOT)));
            }
        }
        let starts_loads = counts.iter().any(|&n| n > 0);
        let mut has_span_loads = false;
        if starts_loads && self.span_mask != 0 {
            for kind in KindSet::from_bits(self.span_mask).iter() {
                let count = &mut counts[usize::from(kind.0)];
                has_span_loads |= *count > 0;
                *count = 0;
            }
        }
        for &k in &self.every {
            counts[usize::from(k.0)] += req.new_pages;
        }
        for &(k, n) in req.private {
            let count = &mut counts[usize::from(k.0)];
            *count = count.saturating_add(n);
        }

        lease.workspace = w;
        let reservations = if !self.loading.is_empty()
            && plan
                .iter()
                .any(|l| l.fill != NONE && !self.can_join_fill(l.fill))
        {
            Err(Error::NotCached)
        } else {
            self.ensure_room(w, &counts[..self.kinds.len()])
        }
        .and_then(|()| {
            if has_span_loads {
                self.allocate_writes(&mut lease, li, m..total, req.private);
                if let Err(err) = self.reserve_span_loads(w, li, &mut plan) {
                    for load in &plan {
                        if load.reserved != NONE {
                            self.release_slot(load.reserved);
                        }
                    }
                    for slot in lease
                        .tables
                        .iter()
                        .flat_map(|t| &t[m as usize..])
                        .chain(&lease.private)
                    {
                        self.release_slot(self.slot_num(*slot).expect("reserved slot"));
                    }
                    lease.private.clear();
                    if let Error::Exhausted { pool, kind, .. } = err {
                        // The first reservation may have consumed the last
                        // hole. Request actual progress after rolling back.
                        let available = self.avail(w, kind);
                        return Err(Error::Exhausted {
                            pool,
                            kind,
                            requested: available.saturating_add(1),
                            available,
                        });
                    }
                    return Err(err);
                }
            }
            Ok(())
        });
        if let Err(e) = reservations {
            self.load_plan = plan;
            self.leases[li as usize] = lease;
            super::recycle_index(
                &mut self.free_lease,
                li,
                self.leases[li as usize].generation,
            );
            self.unpin_chain(node, None);
            return Err(e);
        }

        if node != ROOT {
            let hit_node = if cur == self.nodes[node as usize].end {
                node
            } else {
                self.nodes[node as usize].parent
            };
            if hit_node != ROOT {
                self.record_hit_chain(hit_node);
            }
        }

        if hot_hits > 0 && keel_observability::enabled() {
            keel_observability::count("kv_workspace_backup_hits_total", hot_hits);
        }
        // A local hit already pins its path. Keep the reader implicit until
        // another operation actually wants to retire one of its slots.
        if inline && boundary_start == 0 {
            self.pools[w as usize].inline_reader = Some(li);
        } else {
            for &slot in lease.tables.iter().flatten() {
                if slot != NO_SLOT {
                    self.retain_reader(self.slot_num(slot).expect("workspace slot"));
                }
            }
        }
        for &(_, slot) in &lease.boundary {
            if slot != NO_SLOT {
                self.retain_reader(self.slot_num(slot).expect("boundary slot"));
            }
        }
        let ticket = starts_loads.then(|| self.new_ticket(TicketKind::Load, NONE, w));
        lease.ticket = ticket.map(|t| self.ticket_id(t));
        let mut new_boundary = 0;
        for PlannedLoad {
            key,
            page,
            page_id,
            column,
            fill,
            reserved,
        } in plan.drain(..)
        {
            let new = fill == NONE;
            let id = if new {
                self.new_fill(
                    key,
                    page_id,
                    ticket.expect("new loads have a ticket"),
                    reserved,
                )
            } else {
                fill
            };
            self.hold_fill(id);
            let record = self.fill(id);
            let dst = self.slot_id(record.dst);
            if self.kinds[usize::from(key.kind.0)] == Coverage::Boundary {
                lease.boundary[column as usize].1 = dst;
                new_boundary += usize::from(new);
            } else {
                lease.tables[column as usize][page as usize] = dst;
            }
            lease.loads.push(Load {
                page,
                kind: key.kind,
                dst,
                ticket: self.ticket_id(record.ticket),
            });
            lease.fills.push(id);
        }
        if let Some(t) = ticket {
            // Finish walks the pinned path from its deepest page upwards.
            self.tickets[t as usize].fills.rotate_right(new_boundary);
        }
        let boundary_loads = lease.loads.len() - boundary_start;
        if boundary_loads != 0 {
            let first_shallower =
                lease.loads[..boundary_start].partition_point(|l| l.page == m - 1);
            lease.loads[first_shallower..].rotate_right(boundary_loads);
            lease.fills[first_shallower..].rotate_right(boundary_loads);
        }
        lease.loads.reverse();
        lease.fills.reverse();
        if !has_span_loads {
            self.allocate_writes(&mut lease, li, m..total, req.private);
        }
        self.load_plan = plan;

        lease.generation += 1;
        lease.live = true;
        lease.broken = false;
        lease.conflicted = false;
        lease.depth = m;
        lease.admitted = m;
        lease.cur = cur;
        lease.cur_incarnation = if cur == NONE {
            0
        } else {
            self.page_incarnations[cur as usize]
        };
        lease.accounted = req.accounted;
        lease.usage = Usage {
            hit: m.saturating_sub(req.accounted),
            ..Usage::default()
        };
        let id = lease_id(li, lease.generation);
        self.leases[li as usize] = lease;
        self.link_stop(li, node);
        Ok(id)
    }

    /// Appends `pages` page-table entries for decoding.
    pub fn grow(&mut self, lease: LeaseId, pages: u32) -> Result<()> {
        let li = self.lease_idx(lease)?;
        let l = &self.leases[li as usize];
        if l.broken {
            return Err(Error::Broken);
        }
        let w = l.workspace;
        let mut counts = [0u32; 64];
        for &k in &self.every {
            counts[usize::from(k.0)] = pages;
        }
        self.ensure_room(w, &counts[..self.kinds.len()])?;
        for o in 0..self.every.len() {
            let mut batch = Vec::with_capacity(pages as usize);
            self.alloc_batch(w, self.every[o], Slot::Lease(li), pages, &mut batch);
            self.leases[li as usize].tables[o].extend(batch);
        }
        Ok(())
    }

    /// Extend a live lease while its owner finishes a planned drain.
    /// Consume only free workspace slots under a read-only cordon. Each
    /// component must fit in one region, including byte arena headroom.
    /// No new lease, fill, eviction or checkpoint can use this exception.
    pub fn grow_finishing(&mut self, lease: LeaseId, pages: u32) -> Result<()> {
        let li = self.lease_idx(lease)?;
        let l = &self.leases[li as usize];
        if l.broken {
            return Err(Error::Broken);
        }
        let w = l.workspace;
        let pool = &self.pools[w as usize];
        let mut destinations = SmallVec::<[u32; 4]>::new();
        for &kind in &self.every {
            let (available, region) = pool
                .quotas
                .iter()
                .filter_map(|q| {
                    let r = &self.regions[q.region as usize];
                    (pool.class == PoolClass::Workspace
                        && r.kind == kind
                        && r.draining
                        && !r.evacuating
                        && !r.failed)
                        .then(|| (q.available_for(r, None, false), q.region))
                })
                .max()
                .unwrap_or_default();
            if available < pages {
                return Err(Error::Exhausted {
                    pool: PoolId(w),
                    kind,
                    requested: pages,
                    available,
                });
            }
            destinations.push(region);
        }
        for (column, &region) in destinations.iter().enumerate() {
            for _ in 0..pages {
                let s = self.take(w, region, Slot::Lease(li));
                let slot = self.slot_id_in(s, region);
                self.leases[li as usize].tables[column].push(slot);
            }
        }
        Ok(())
    }

    /// Allocates `n` more private slots of `kind`.
    pub fn alloc_private(&mut self, lease: LeaseId, kind: KindId, n: u32) -> Result<()> {
        let li = self.lease_idx(lease)?;
        self.check_kind(kind)?;
        let l = &self.leases[li as usize];
        if l.broken {
            return Err(Error::Broken);
        }
        let w = l.workspace;
        let mut counts = [0u32; 64];
        counts[usize::from(kind.0)] = n;
        self.ensure_room(w, &counts[..self.kinds.len()])?;
        for _ in 0..n {
            let s = self.alloc(w, kind, Slot::Lease(li)).expect("room checked");
            let slot = self.slot_id(s);
            self.leases[li as usize].private.push(slot);
        }
        Ok(())
    }

    /// Records that the lease's next page is complete: its page-table slots
    /// become copies of the page `key`, and the `extra` private slots become
    /// its `Boundary` components.
    ///
    /// If `key` is already registered, the slots become additional verified copies
    /// inheriting the page's incarnation; otherwise the tree grows by extending a
    /// leaf, adding a leaf, or splitting a node and redistributing its stopping leases.
    pub fn seal(&mut self, lease: LeaseId, key: PageKey, extra: &[SlotId]) -> Result<()> {
        self.seal_inner(lease, key, extra, SealMode::VerifiedCopy)
            .map(|_| ())
    }

    /// Records a newly computed page using the canonical first-writer policy.
    ///
    /// For independent duplicate writers producing an already-registered `key`,
    /// the first published version is kept, unverified slots are NOT attached as
    /// additional replicas, and the losing lease is marked conflicted so it may
    /// finish privately without publishing dependent pages past the conflict.
    pub fn seal_canonical(
        &mut self,
        lease: LeaseId,
        key: PageKey,
        extra: &[SlotId],
    ) -> Result<u64> {
        self.seal_inner(lease, key, extra, SealMode::FirstWriter)
    }

    /// Registers a verified physical copy (such as a P/D pushed page) inheriting
    /// `source_incarnation` from its canonical source page.
    pub fn seal_verified_copy(
        &mut self,
        lease: LeaseId,
        key: PageKey,
        source_incarnation: u64,
        extra: &[SlotId],
    ) -> Result<u64> {
        self.seal_inner(
            lease,
            key,
            extra,
            SealMode::VerifiedCopyAt(source_incarnation),
        )
    }

    /// Marks a lease conflicted so it may finish privately without publishing
    /// further dependent pages (for example, when its P handoff source was conflicted).
    pub fn mark_lease_conflicted(&mut self, lease: LeaseId) -> Result<()> {
        let li = self.lease_idx(lease)?;
        self.leases[li as usize].conflicted = true;
        Ok(())
    }

    /// Walk the lease's pinned path from its deepest page towards the root.
    /// A broken lease no longer owns a path.
    pub fn lease_path_rev(
        &self,
        lease: LeaseId,
    ) -> Option<impl Iterator<Item = (PageKey, u64)> + '_> {
        let l = &self.leases[self.lease_idx(lease).ok()? as usize];
        if l.broken {
            return None;
        }
        let mut p = l.cur;
        Some(std::iter::from_fn(move || {
            if p == NONE {
                return None;
            }
            let page = &self.pages[p as usize];
            let incarnation = self.page_incarnations[p as usize];
            p = page.prev;
            Some((page.key(), incarnation))
        }))
    }

    /// Returns `(key, incarnation)` at 1-based `depth` along the sealed path.
    pub fn lease_key_at(&self, lease: LeaseId, depth: u32) -> Option<(PageKey, u64)> {
        let skip = self.lease(lease)?.depth().checked_sub(depth)?;
        self.lease_path_rev(lease)?.nth(skip as usize)
    }

    /// Current contiguous sealing progress of a live lease.
    pub fn lease_seal_progress(&self, lease: LeaseId) -> Option<SealProgress> {
        let view = self.lease(lease)?;
        Some(SealProgress {
            depth: view.depth(),
            key: view.cur_key(),
            incarnation: view.cur_incarnation(),
            rejected_at: None,
        })
    }

    /// Applies a bounded, idempotent physical seal range starting at 0-based `start_depth`.
    ///
    /// Duplicate identical batches overlapping `[0..cur_depth)` are verified and skipped
    /// idempotently. Gaps, predecessor/incarnation mismatches, replay conflicts, and
    /// canonical first-writer conflicts stop immediately without exposing a hole.
    pub fn seal_range(
        &mut self,
        lease: LeaseId,
        start_depth: u32,
        predecessor: Option<PageKey>,
        predecessor_incarnation: Option<u64>,
        pages: &[(PageKey, &[SlotId])],
        canonical: bool,
    ) -> SealProgress {
        let li = match self.lease_idx(lease) {
            Ok(li) => li,
            Err(_) => {
                return SealProgress {
                    depth: 0,
                    key: None,
                    incarnation: 0,
                    rejected_at: Some((start_depth, SealReject::UnknownLease)),
                };
            }
        };
        let snapshot = |dir: &Directory, li: u32, rejected_at| {
            let l = &dir.leases[li as usize];
            SealProgress {
                depth: l.depth,
                key: (l.cur != NONE).then(|| dir.pages[l.cur as usize].key()),
                incarnation: l.cur_incarnation,
                rejected_at,
            }
        };
        if self.leases[li as usize].broken {
            return snapshot(self, li, Some((start_depth, SealReject::Broken)));
        }
        let cur_depth = self.leases[li as usize].depth;
        if start_depth > cur_depth {
            return snapshot(self, li, Some((start_depth, SealReject::Gap)));
        }
        if start_depth == 0 {
            if predecessor.is_some() || predecessor_incarnation.is_some_and(|inc| inc != 0) {
                return snapshot(self, li, Some((0, SealReject::PredecessorMismatch)));
            }
        } else {
            let Some((expected_key, expected_inc)) = self.lease_key_at(lease, start_depth) else {
                return snapshot(
                    self,
                    li,
                    Some((start_depth, SealReject::PredecessorMismatch)),
                );
            };
            if predecessor != Some(expected_key)
                || predecessor_incarnation.is_some_and(|inc| inc != expected_inc)
            {
                return snapshot(
                    self,
                    li,
                    Some((start_depth, SealReject::PredecessorMismatch)),
                );
            }
        }

        // Match a replay with one reverse walk and report the earliest mismatch.
        let overlap = (cur_depth - start_depth).min(pages.len() as u32);
        if overlap != 0 {
            let mut path = self
                .lease_path_rev(lease)
                .expect("live path")
                .skip((cur_depth - start_depth - overlap) as usize);
            let mut conflict = None;
            for offset in (0..overlap).rev() {
                if path.next().map(|(key, _)| key) != Some(pages[offset as usize].0) {
                    conflict = Some(start_depth + offset);
                }
            }
            if let Some(index) = conflict {
                return snapshot(self, li, Some((index, SealReject::ReplayConflict)));
            }
        }

        let mode = if canonical {
            SealMode::FirstWriter
        } else {
            SealMode::VerifiedCopy
        };
        for (offset, &(key, extra)) in pages.iter().enumerate().skip(overlap as usize) {
            let page_idx = start_depth + offset as u32;
            if let Err(err) = self.seal_inner(lease, key, extra, mode) {
                let reject = match err {
                    Error::UnknownLease => SealReject::UnknownLease,
                    Error::Broken => SealReject::Broken,
                    Error::NoEntry => SealReject::NoEntry,
                    Error::CanonicalConflict => SealReject::CanonicalConflict,
                    Error::ChainMismatch => SealReject::ChainMismatch,
                    Error::NotPrivate | Error::InvalidSpan(_) => SealReject::InvalidSlot,
                    _ => SealReject::Broken,
                };
                return snapshot(self, li, Some((page_idx, reject)));
            }
        }
        snapshot(self, li, None)
    }

    fn seal_inner(
        &mut self,
        lease: LeaseId,
        key: PageKey,
        extra: &[SlotId],
        mode: SealMode,
    ) -> Result<u64> {
        let li = self.lease_idx(lease)?;
        let l = &self.leases[li as usize];
        if l.broken {
            return Err(Error::Broken);
        }
        if l.conflicted {
            return Err(Error::CanonicalConflict);
        }
        if l.tables.is_empty() {
            return Err(Error::NoEntry);
        }
        let h = l.depth;
        let sealed_here = h > l.admitted;
        let w = l.workspace;
        let cur = l.cur;
        let cur_inc = l.cur_incarnation;
        if cur != NONE && self.page_incarnations[cur as usize] != cur_inc {
            return Err(Error::ChainMismatch);
        }
        let mut table_slots = [0; 64];
        let table_slots = &mut table_slots[..l.tables.len()];
        for (out, table) in table_slots.iter_mut().zip(&l.tables) {
            let slot = *table.get(h as usize).ok_or(Error::NoEntry)?;
            let slot = self.slot_num(slot).ok_or(Error::NoEntry)?;
            if !self.entry(slot).owned_by_lease(li) {
                return Err(Error::NoEntry);
            }
            *out = slot;
        }
        let mut extra_slots = SmallVec::<[u32; 4]>::new();
        for &slot in extra {
            let s = self.slot_num(slot).ok_or(Error::NotPrivate)?;
            let ok = l.private.contains(&slot)
                && !extra_slots.contains(&s)
                && self.entry(s).owned_by_lease(li)
                && self.kinds[usize::from(self.kind_of(s).0)] == Coverage::Boundary;
            if !ok {
                return Err(Error::NotPrivate);
            }
            if let Some(len) = self.copy_len(s)
                && extra_slots.iter().any(|&other| {
                    self.kind_of(other) == self.kind_of(s) && self.copy_len(other) != Some(len)
                })
            {
                return Err(Error::InvalidSpan(slot));
            }
            extra_slots.push(s);
        }

        let n = l.node;
        let inside_segment = cur != self.nodes[n as usize].end;

        let found = self.lookup(key);
        if self.span_mask != 0 {
            for &s in table_slots.iter().chain(&extra_slots) {
                if self.copy_len(s) == Some(0)
                    || found.is_some_and(|pg| !self.compatible_payload(pg, s))
                {
                    return Err(Error::InvalidSpan(self.slot_id(s)));
                }
            }
        }
        let created = found.is_none();
        let (page, target) = match found {
            Some(e) => {
                if self.pages[e as usize].prev != cur {
                    return Err(Error::ChainMismatch);
                }
                match mode {
                    SealMode::FirstWriter => {
                        // Independent duplicate writer: keep the first published version,
                        // do NOT attach unverified bytes, and disallow publishing past conflict.
                        self.leases[li as usize].conflicted = true;
                        return Err(Error::CanonicalConflict);
                    }
                    SealMode::VerifiedCopyAt(expected_inc) => {
                        if self.page_incarnations[e as usize] != expected_inc {
                            return Err(Error::ChainMismatch);
                        }
                    }
                    SealMode::VerifiedCopy => {}
                }
                let target = if inside_segment {
                    n
                } else {
                    let c = self.nodes[n as usize]
                        .children
                        .get(key)
                        .expect("a registered next page starts a child");
                    self.pin(c);
                    c
                };
                (e, target)
            }
            None => {
                if let SealMode::VerifiedCopyAt(_) = mode {
                    return Err(Error::ChainMismatch);
                }
                let e = self.new_page(key, cur, h + 1);
                let target = if inside_segment {
                    self.split(n, cur, e, key)
                } else if n != ROOT && self.nodes[n as usize].children.len() == 0 {
                    self.pages[cur as usize].set_next(e);
                    self.pages[e as usize].set_end(n);
                    self.nodes[n as usize].end = e;
                    n
                } else {
                    let leaf = self.new_node(n, e, e, h);
                    self.pages[e as usize].set_end(leaf);
                    let parent = &mut self.nodes[n as usize];
                    parent.children.insert(key, leaf);
                    parent.pending = false;
                    self.pin(leaf);
                    leaf
                };
                (e, target)
            }
        };

        let inc = self.page_incarnations[page as usize];
        for &s in &*table_slots {
            self.attach(page, s);
            self.retain_reader(s);
        }
        for (&slot, s) in extra.iter().zip(extra_slots) {
            self.attach(page, s);
            self.retain_reader(s);
            self.leases[li as usize].sealed_boundary.push(s);
            let private = &mut self.leases[li as usize].private;
            let i = private.iter().position(|&x| x == slot).expect("checked");
            private.swap_remove(i);
        }
        // Once this lease has sealed a page, its pin keeps the membership
        // alive while subsequent pages remain in the same segment.
        if !sealed_here || target != n {
            self.ensure_member(target, w);
        }
        let previous = self.leases[li as usize].node;
        if previous != target {
            self.unlink_stop(li);
            self.link_stop(li, target);
            self.try_merge(previous);
        }
        let l = &mut self.leases[li as usize];
        l.cur = page;
        l.cur_incarnation = inc;
        l.depth = h + 1;
        if l.depth > l.accounted {
            l.usage.sealed += 1;
            l.usage.created += u32::from(created);
        }
        Ok(inc)
    }

    /// Splits `n` after page `cur` (strictly inside its segment): a new node
    /// takes the upper half, `n` keeps the lower half under it, and a new leaf
    /// for page `e` joins as its second child. Returns the leaf.
    fn split(&mut self, n: u32, cur: u32, e: u32, key: PageKey) -> u32 {
        let h = self.pages[cur as usize].depth;
        let next = self.pages[cur as usize].next();
        let upper_key = self.first_key(n);
        let (parent, first, start, pins) = {
            let node = &self.nodes[n as usize];
            (node.parent, node.first, node.start, node.pins)
        };
        let m = self.new_node(parent, first, cur, start);
        self.nodes[m as usize].pins = pins;
        self.nodes[m as usize].last_used = self.nodes[n as usize].last_used;
        self.nodes[m as usize].hits = self.nodes[n as usize]
            .hits
            .saturating_add(1)
            .min(Self::MAX_REF_HITS);
        for i in 0..self.nodes[n as usize].members.len() {
            let id = self.nodes[n as usize].members[i];
            self.add_member(m, self.members[id as usize].pool);
        }
        self.pages[cur as usize].set_end(m);
        self.nodes[n as usize].first = next;
        self.nodes
            .split(n, m, h, upper_key, self.pages[next as usize].key());

        let mut li = self.nodes[n as usize].stop;
        while li != NONE {
            let l = &self.leases[li as usize];
            let next = l.stop_next;
            if l.depth <= h {
                self.unlink_stop(li);
                self.link_stop(li, m);
                self.unpin(n);
            }
            li = next;
        }
        let mut pi = self.nodes[n as usize].pin_stop;
        while pi != NONE {
            let p = &self.pins[pi as usize];
            let next = p.stop_next;
            if p.depth <= h {
                self.unlink_pin_stop(pi);
                self.link_pin_stop(pi, m);
                self.unpin(n);
            }
            pi = next;
        }

        let leaf = self.new_node(m, e, e, h);
        self.pages[e as usize].set_end(leaf);
        self.nodes[m as usize].children.insert(key, leaf);
        self.pin(leaf);
        self.try_merge(n);
        leaf
    }

    pub(super) fn protect_inline_reader(&mut self, page: u32, s: u32) {
        let w = self.entry(s).pool();
        let Some(li) = self.pools[w as usize].inline_reader else {
            return;
        };
        let l = &self.leases[li as usize];
        let depth = self.pages[page as usize].depth;
        if depth > l.admitted {
            return;
        }
        let ordinal = self.ordinal[self.kind_of(s).0 as usize] as usize;
        if let Some(table) = l.tables.get(ordinal)
            && table[depth as usize - 1] == self.slot_id(s)
        {
            self.materialize_reader(li);
        }
    }

    /// A transfer of ownership or loss of the logical pin requires physical
    /// references to survive until this lease's own fence.
    fn materialize_reader(&mut self, li: u32) {
        let l = &self.leases[li as usize];
        let reader = &mut self.pools[l.workspace as usize].inline_reader;
        if *reader != Some(li) {
            return;
        }
        *reader = None;
        let depth = l.admitted as usize;
        for i in 0..l.tables.len() {
            for j in 0..depth {
                let slot = self.leases[li as usize].tables[i][j];
                self.retain_reader(self.slot_num(slot).expect("workspace slot"));
            }
        }
    }

    /// At the prefill fence, retain existing readers of a reused head when
    /// ownership moved to Decode. Never admit newly computed or pending bytes.
    /// This performs no allocation of KV slots and starts no transfer.
    pub fn retain_hot_prefix(&mut self, lease: LeaseId) -> Result<u32> {
        const COPIES: usize = 2;
        let li = self.lease_idx(lease)? as usize;
        let l = &self.leases[li];
        if l.broken
            || l.conflicted
            || l.admitted == 0
            || l.fills
                .iter()
                .any(|&id| self.fill(id).state != FillState::Done)
        {
            return Ok(0);
        }
        let w = l.workspace;
        let head = (l.admitted as usize).min(Self::HOT_PREFIX_PAGES);
        let mut retained = 0;
        for i in 0..self.every.len() {
            let kind = self.every[i];
            let quota = self.pool_kind_quota(PoolId(w), kind);
            // Only fixed-size workspace components are bounded by slot count.
            let limit = (quota / 64).min(128) as usize;
            if self.is_variable(kind) || limit == 0 || self.avail(w, kind) < quota / 16 {
                continue;
            }
            for j in (0..head.min(limit)).rev() {
                let slot = self.leases[li].tables[i][j];
                let s = self.slot_num(slot).expect("workspace slot");
                let e = self.entry(s);
                let Slot::Holds {
                    page,
                    moving: false,
                } = e.state()
                else {
                    continue;
                };
                if e.is_owner() || e.pool() != w || self.regions[slot.region().0 as usize].draining
                {
                    continue;
                }
                if !self.backups.contains(&s)
                    && self
                        .copies(page)
                        .filter(|&b| self.kind_of(b) == kind && self.backups.contains(&b))
                        .count()
                        >= COPIES
                {
                    continue;
                }
                // A live lease holds the reader across a change of owner.
                // Removing its LRU credit never releases the reader itself.
                let slots = self.pools[w as usize].hot.entry(kind).or_default();
                slots.retain(|&b| b != s);
                slots.push_back(s);
                if self.backups.insert(s) {
                    retained += 1;
                    // The lease pins every ancestor. Its membership can
                    // be found by descending at most HOT_PREFIX_PAGES branching points.
                    let mut node = ROOT;
                    while self.end_depth(node) <= j as u32 {
                        let first = self.end_depth(node) as usize;
                        let at = self.leases[li].tables[i][first];
                        let Some(super::SlotState::Holds { page: key, .. }) = self.slot_state(at)
                        else {
                            unreachable!("validated lease prefix")
                        };
                        node = self.nodes[node as usize]
                            .children
                            .get(key)
                            .expect("sealed path");
                    }
                    self.ensure_resident(node, w);
                }
                while self.pools[w as usize].hot[&kind].len() > limit {
                    let Some(&victim) = self.pools[w as usize].hot[&kind]
                        .iter()
                        .find(|&&b| self.entry(b).stationary_copy())
                    else {
                        break;
                    };
                    let Slot::Holds { page, .. } = self.entry(victim).state() else {
                        unreachable!("hot copy is registered")
                    };
                    self.discard_backup(page, victim);
                }
            }
        }
        Ok(retained)
    }

    /// Transfer cache ownership to the readable workspace entries of this
    /// lease. Useful after a handoff to a decoder that already had some of
    /// the prefix locally while a prefill load was still in flight. Pending
    /// fills will take ownership when they complete.
    pub fn retain_workspace(&mut self, lease: LeaseId) -> Result<()> {
        let li = self.lease_idx(lease)? as usize;
        let l = &self.leases[li];
        if l.broken {
            return Err(Error::Broken);
        }
        let depth = l.depth as usize;
        let (workspace, end) = (l.workspace, l.node);
        if self.pools[workspace as usize].inline_reader == Some(li as u32)
            && depth == l.admitted as usize
        {
            return Ok(());
        }
        for i in 0..l.tables.len() {
            let mut node = end;
            for j in (0..depth).rev() {
                let slot = self.leases[li].tables[i][j];
                let s = self.slot_num(slot).expect("workspace slot");
                if let super::Slot::Holds { page, .. } = self.entry(s).state()
                    && !self.entry(s).is_owner()
                {
                    let kind = self.kind_of(s);
                    let owner = self
                        .copies(page)
                        .find(|&other| self.kind_of(other) == kind && self.entry(other).is_owner())
                        .expect("readable component has an owner");
                    self.adopt_reader(page, owner, s);
                    while j < self.nodes[node as usize].start as usize {
                        node = self.nodes[node as usize].parent;
                    }
                    self.ensure_resident(node, workspace);
                }
            }
        }
        Ok(())
    }

    /// Releases private slots of `kind` (or all private slots when `kind` is `None`)
    /// currently held by `lease`, without releasing the lease's page tables or pins.
    ///
    /// Idempotent: calling again or releasing the lease later safely ignores already-freed slots.
    pub fn release_private(&mut self, lease: LeaseId, kind: Option<KindId>) -> Result<usize> {
        let li = self.lease_idx(lease)?;
        let old = std::mem::take(&mut self.leases[li as usize].private);
        let mut released = SmallVec::<[SlotId; 4]>::new();
        let mut kept = Vec::new();
        for slot in old {
            let matches = match kind {
                Some(k) => self.regions[slot.region().0 as usize].kind == k,
                None => true,
            };
            if matches {
                released.push(slot);
            } else {
                kept.push(slot);
            }
        }
        self.leases[li as usize].private = kept;
        let mut count = 0usize;
        for slot in released {
            let s = self.regions[slot.region().0 as usize].base + slot.index();
            if self.entry(s).owned_by_lease(li) {
                self.release_slot(s);
                count += 1;
            }
        }
        Ok(count)
    }

    /// Ends a lease: frees the slots it still owns (unsealed entries, the
    /// partial tail, private slots), unpins its path and lets its nodes return
    /// to their pools' LRU chains. Drops this lease's holds on shared loads.
    /// Returns its accumulated usage, including for a broken lease.
    pub fn release(&mut self, lease: LeaseId) -> Result<Usage> {
        let li = self.lease_idx(lease)?;
        if !self.leases[li as usize].broken {
            self.unlink_stop(li);
        }
        let mut l = std::mem::take(&mut self.leases[li as usize]);
        let release_owned = |d: &mut Directory, slot: SlotId| {
            let s = d.regions[slot.region().0 as usize].base + slot.index();
            if d.entry(s).owned_by_lease(li) {
                d.release_slot(s);
            }
        };
        let reader = &mut self.pools[l.workspace as usize].inline_reader;
        let first_counted = if *reader == Some(li) {
            *reader = None;
            l.admitted as usize
        } else {
            0
        };
        for table in &l.tables {
            for &slot in &table[first_counted..l.depth as usize] {
                let s = self.slot_num(slot).expect("registered slot");
                self.release_reader(s);
            }
            for &slot in &table[l.depth as usize..] {
                release_owned(self, slot);
            }
        }
        for &(_, slot) in &l.boundary {
            self.release_reader(self.slot_num(slot).expect("boundary slot"));
        }
        for slot in l.sealed_boundary.drain(..) {
            self.release_reader(slot);
        }
        for id in l.fills.drain(..) {
            self.release_fill(id);
        }
        for &slot in &l.private {
            release_owned(self, slot);
        }
        if !l.broken {
            self.unpin_chain(l.node, self.eviction_tick());
        }
        l.live = false;
        l.private.clear();
        l.loads.clear();
        l.boundary.clear();
        let usage = l.usage;
        self.leases[li as usize] = l;
        super::recycle_index(
            &mut self.free_lease,
            li,
            self.leases[li as usize].generation,
        );
        Ok(usage)
    }

    /// Stop further publication without freeing any outstanding physical grant.
    pub fn invalidate_lease(&mut self, lease: LeaseId) -> Result<()> {
        let li = self.lease_idx(lease)?;
        self.break_lease(li);
        Ok(())
    }

    /// Detaches a lease from the tree after a failure: unpins its path and
    /// refuses further seals. Its slots are freed when it is released.
    pub(super) fn break_lease(&mut self, li: u32) {
        if self.leases[li as usize].broken {
            return;
        }
        self.materialize_reader(li);
        self.unlink_stop(li);
        let l = &mut self.leases[li as usize];
        l.broken = true;
        let node = std::mem::replace(&mut l.node, ROOT);
        l.cur = NONE;
        l.cur_incarnation = 0;
        self.unpin_chain(node, None);
    }
}
