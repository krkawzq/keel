//! Eviction along pool chains, unregistering, and merging.

use smallvec::SmallVec;

use super::ticket::TicketKind;
use super::{ConfigError, Directory, MemberState, NONE, PoolClass, ROOT, Slot};
use crate::{
    Coverage, EvictionAction, EvictionCandidate, EvictionPolicy, EvictionStats, KindId, PoolId,
    RegionId, SlotId, Ticket,
};

/// Shared scan limit for synchronous work within one reclaim pass.
const SYNC_SCAN: u32 = 1024;
/// Bounded tail scan window for LRU-K / frequency-protected prefix eviction.
const LRU_K_SCAN_WINDOW: usize = 8;

/// A request to evict from the tail of a pool; see [`Directory::reclaim`].
#[derive(Debug, Clone, Copy)]
pub struct Reclaim {
    /// The pool to evict from.
    pub pool: PoolId,
    /// The kind whose free space is the target.
    pub kind: KindId,
    /// Target count of writable objects. Pending copies can suspend the
    /// scan but do not count as immediately usable space.
    pub target_free: u32,
    /// Maximum source candidates, independent of the bounded downstream scan.
    pub max_nodes: u32,
}

/// A bounded region-evacuation request; see [`Directory::evacuate_region`].
#[derive(Debug, Clone, Copy)]
pub struct Evacuate {
    /// Physical region to drain of cached copies.
    pub region: RegionId,
    /// Persistent destination pool receiving copies without a healthy backup elsewhere.
    pub dst_pool: PoolId,
    /// Slot offset within `region` where this incremental scan resumes.
    pub cursor: u32,
    /// Maximum number of slot indices scanned in this call.
    pub max_scan: u32,
    /// Maximum number of physical slot copies scheduled in this call.
    pub max_moves: u32,
    /// When `true`, only a healthy copy in a `Persistent` pool qualifies for zero-copy dedup;
    /// when `false`, any non-draining copy (including another replica's workspace) qualifies.
    pub require_persistent_backup: bool,
}

/// Optional constraints applied before reserving any target slots.
#[derive(Debug, Clone, Copy)]
pub struct MigrationOptions {
    /// Keep the primary owner and create an independently evictable backup.
    pub copy: bool,
    /// Restrict zero-copy deduplication to the selected pool.
    pub strict_target: bool,
    /// If specified, skip descriptors charged to other source pools.
    pub source_pool: Option<PoolId>,
    /// Fixed payload for one descriptor, summed across ranks.
    pub slot_bytes: u64,
    /// Number of ranks storing a variable-length payload.
    pub ranks: u64,
    pub max_bytes: u64,
    pub max_tickets: u32,
}

impl Default for MigrationOptions {
    fn default() -> Self {
        Self {
            copy: false,
            strict_target: false,
            source_pool: None,
            slot_bytes: 0,
            ranks: 1,
            max_bytes: u64::MAX,
            max_tickets: u32::MAX,
        }
    }
}

/// Outcome of one incremental [`Directory::evacuate_region`] pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Evacuated {
    /// Physical payload reserved for transfer in this scan.
    pub scheduled_bytes: u64,
    /// Size of the next transfer when it exceeded the remaining budget.
    pub waiting_bytes: Option<u64>,
    /// Requested copies already present at an eligible destination.
    pub already_present: u32,
    /// Next slot offset to pass on the following call.
    pub next_cursor: u32,
    /// `true` once the scan reached the end of the region's allocated range without blocking.
    pub done_pass: bool,
    /// Unpinned copies dropped immediately because another healthy non-draining copy existed.
    pub dropped_dedup: u32,
    /// Physical moves scheduled and appended to `out`.
    pub moves: u32,
    /// Tickets created for the scheduled moves.
    pub tickets: u32,
    /// Active lease/fill slots or pinned copies that cannot be freed yet.
    pub skipped_pinned: u32,
    /// Slots already participating in an in-flight migration ticket.
    pub skipped_evacuating: u32,
    /// `Boundary` copies skipped because `dst_pool` carries no writable region of that kind.
    pub skipped_unsupported: u32,
    /// Destination pool that ran out of writable capacity before the batch completed.
    pub blocked: Option<PoolId>,
    /// The component that could not be placed downstream.
    pub blocked_kind: Option<KindId>,
    /// Required payload size for a blocked byte-backed destination.
    pub blocked_bytes: Option<u64>,
}
/// Progress toward the requested watermark. Only Ready permits allocation
/// without further progress, and only until the next directory mutation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReclaimProgress {
    Ready,
    Pending,
    Blocked,
    Yield,
    #[default]
    NoCandidate,
    Impossible,
}

/// What a [`Directory::reclaim`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reclaimed {
    pub progress: ReclaimProgress,
    /// Source LRU victims inspected (including blocked and busy victims),
    /// plus checkpoints and hot backups inspected.
    pub nodes: u32,
    /// Additional candidates and pool links inspected below the source pool.
    pub downstream_nodes: u32,
    /// Tickets created, one per node with copies to move.
    pub tickets: u32,
    /// Moves appended to the output.
    pub moves: u32,
    /// Additional complete objects that fit immediately at the requested size.
    pub freed: u32,
    /// Logical pages unregistered across all tiers, including pressure relief.
    pub pages_removed: u32,
    /// Subset of pages_removed discarded upstream of a saturated terminal pool.
    pub pressure_pages_removed: u32,
    /// The next pool had no room even after a synchronous reclaim there;
    /// reclaim it first, then retry.
    pub blocked: Option<PoolId>,
    /// The component that could not be placed downstream.
    pub blocked_kind: Option<KindId>,
    /// Required payload size for a blocked byte-backed destination.
    pub blocked_bytes: Option<u64>,
}

/// One copy to perform: read `src`, write `dst`, then
/// [`finish`](Directory::finish) the ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move {
    /// Absolute zero-based page, independent of migration scan order.
    pub page: u32,
    pub kind: KindId,
    /// The ticket covering this move.
    pub ticket: Ticket,
    /// Slot to read.
    pub src: SlotId,
    /// Slot to write.
    pub dst: SlotId,
}

enum Outcome {
    Done,
    Partial,
    Blocked(u32, KindId, Option<u64>),
}

impl Directory {
    /// Enable pressure-driven retention decisions. Replacing a rule while
    /// enabled preserves elapsed idle time. Enabling starts a new observation
    /// period for all preexisting segments without walking the tree.
    pub fn set_eviction_policy(&mut self, policy: Option<Box<dyn EvictionPolicy>>) {
        let starting = self.eviction.is_none() && policy.is_some();
        self.eviction = policy;
        if starting {
            self.enabled_at = self.eviction_tick().expect("policy installed");
        }
    }

    /// Includes direct allocation and synchronous work on behalf of other pools.
    pub fn eviction_stats(&self, pool: PoolId) -> EvictionStats {
        self.pools
            .get(pool.0 as usize)
            .map_or(EvictionStats::default(), |p| p.eviction)
    }

    pub(super) fn eviction_tick(&self) -> Option<u64> {
        self.eviction.as_ref()?;
        #[cfg(test)]
        if let Some(t) = self.test_tick {
            return Some(t);
        }
        Some(self.clock_origin.elapsed().as_nanos().min(u64::MAX as u128) as u64)
    }

    /// A true result retires this pool member. A false result leaves the
    /// remaining owners eligible for normal synchronous or bounded reclaim.
    fn prepare_reclaim(&mut self, x: u32, p: u32, now: Option<u64>, st: &mut Reclaimed) -> bool {
        self.promote_backups(x, p);
        let (Some(now), Some(policy)) = (now, &self.eviction) else {
            return false;
        };
        let node = &self.nodes[x as usize];
        debug_assert_eq!(node.pins, 0);
        let candidate = EvictionCandidate {
            pool: PoolId(p),
            next_pool: PoolId(self.pools[p as usize].next),
            pages: self.end_depth(x) - node.start,
            is_leaf: node.children.len() == 0,
            idle: std::time::Duration::from_nanos(
                now.saturating_sub(node.last_used.max(self.enabled_at)),
            ),
        };
        let stats = &mut self.pools[p as usize].eviction;
        stats.policy_evaluations += 1;
        if policy.decide(&candidate) == EvictionAction::FollowChain {
            return false;
        }
        stats.discard_requests += 1;

        // A logical delete reaches every tier. A partially moved segment
        // must finish through its normal tickets, even when its tail is cold.
        let mut has_owner = false;
        let mut safe = candidate.is_leaf;
        let mut pg = node.end;
        'segment: while pg != NONE && self.pages[pg as usize].depth > node.start {
            for s in self.copies(pg) {
                let e = self.entry(s);
                let local = e.pool() == p && e.stationary_copy();
                has_owner |= local && e.is_owner();
                safe &= local && e.b == 0;
                if has_owner && !safe {
                    break 'segment;
                }
            }
            pg = self.pages[pg as usize].prev;
        }
        if has_owner && !safe {
            self.pools[p as usize].eviction.discard_fallbacks += 1;
            return false;
        }
        if has_owner {
            let removed = self.delete_leaf(x);
            st.pages_removed += removed;
            let stats = &mut self.pools[p as usize].eviction;
            stats.discard_leaves += 1;
            stats.discard_pages += u64::from(removed);
        } else {
            self.evict_backups(x, p);
            self.remove_member(x, p);
            self.pools[p as usize].eviction.discard_redundant += 1;
        }
        true
    }

    /// Evicts nodes from the tail of a pool until enough of a kind is free or
    /// on its way to being free.
    ///
    /// Moves within one region only relabel the slot. Other
    /// copies get a target slot in the next pool and appear in `out` as
    /// [`Move`]s, one ticket per node. From a pool without a next pool, leaves
    /// are unregistered and inner nodes are parked until they become leaves.
    /// When every downstream tier is full and parked ancestors or pinned
    /// residents prevent progress, reclaim may unregister an idle source leaf.
    /// Blocked scans resume across calls without changing the LRU order.
    pub fn reclaim(&mut self, req: &Reclaim, out: &mut Vec<Move>) -> Reclaimed {
        self.reclaim_reachable(req, None, out, &|_, _| true)
    }

    /// Reclaim for copies with a known payload length. The target counts
    /// complete objects of that size in non-draining destinations.
    pub fn reclaim_for(&mut self, req: &Reclaim, len: u64, out: &mut Vec<Move>) -> Reclaimed {
        self.reclaim_reachable(req, Some(len), out, &|_, _| true)
    }

    /// Only consider destinations reachable from the actual source.
    pub fn reclaim_reachable(
        &mut self,
        req: &Reclaim,
        len: Option<u64>,
        out: &mut Vec<Move>,
        reachable: &dyn Fn(RegionId, RegionId) -> bool,
    ) -> Reclaimed {
        self.reclaim_bounded(req, len, u32::MAX, out, reachable)
    }

    /// Reserve at most `max_moves` component copies across this scan, even
    /// when one compressed prefix node is larger than the entire budget.
    /// The unscheduled suffix of work stays eligible for a subsequent scan.
    /// Source scans obey `max_nodes`. All synchronous downstream work shares
    /// a separate limit of 1024 candidates. Only `Ready` confirms the target.
    pub fn reclaim_bounded(
        &mut self,
        req: &Reclaim,
        len: Option<u64>,
        max_moves: u32,
        out: &mut Vec<Move>,
        reachable: &dyn Fn(RegionId, RegionId) -> bool,
    ) -> Reclaimed {
        let p = req.pool.0;
        let kind = req.kind;
        let mut st = Reclaimed::default();
        if p as usize >= self.pools.len() || kind.0 as usize >= self.kinds.len() {
            st.progress = ReclaimProgress::Impossible;
            return st;
        }
        let before = self.available_for(p, kind, len, false);
        let variable = self.is_variable(kind);
        if variable && self.capacity_for(p, kind, len) < req.target_free {
            st.progress = ReclaimProgress::Impossible;
            return st;
        }
        // Idle workspace copies are dispensable even when another lease
        // pins the same logical path on a different GPU.
        let mut busy = false;
        if req.max_nodes > 0 && self.pools[p as usize].hot.contains_key(&kind) {
            let mut next = self.pools[p as usize].hot_cursor.remove(&kind).unwrap_or(0);
            // Give the ordinary LRU a turn after a full sweep of busy backups.
            if next >= self.pools[p as usize].hot[&kind].len() && self.reclaim_tail(p).1 == NONE {
                next = 0;
            }
            while st.nodes < req.max_nodes
                && self.available_for(p, kind, len, true) < req.target_free
            {
                let Some(&s) = self.pools[p as usize].hot[&kind].get(next) else {
                    break;
                };
                st.nodes += 1;
                if self.entry(s).b == 0
                    && let Slot::Holds {
                        page,
                        moving: false,
                    } = self.entry(s).state()
                {
                    self.discard_backup(page, s);
                } else {
                    busy = true;
                    next += 1;
                }
            }
            if next != 0 && st.nodes == req.max_nodes {
                self.pools[p as usize].hot_cursor.insert(kind, next);
            }
        }
        let last = self.pools[p as usize].next == NONE;
        let now = self.eviction_tick();
        let mut skipped = 0;
        while st.nodes < req.max_nodes && self.available_for(p, kind, len, true) < req.target_free {
            if self.request_mask != 0 && self.evict_checkpoint(p, kind) {
                st.nodes += 1;
                continue;
            }
            // Prefix eviction cannot release a request-only component.
            if self.kinds.get(usize::from(kind.0)) == Some(&Coverage::Request) {
                break;
            }
            // In-flight extents do not make a contiguous hole. Wait for a
            // fence rather than scheduling the entire pool on one miss.
            if variable && self.pending_bytes(p, kind) > 0 {
                break;
            }
            let (raw_tail, x) = self.reclaim_tail(p);
            if x == NONE {
                break;
            }
            st.nodes += 1;
            if self.reclaim_busy(x, p, last) {
                busy = true;
                if self.defer_victim(x, p, &mut skipped) || skipped >= SYNC_SCAN {
                    break;
                }
                continue;
            }
            if last {
                self.evict_last(x, p, &mut st);
                self.decay_rescued_tail(raw_tail, x);
                continue;
            }
            if self.prepare_reclaim(x, p, now, &mut st) {
                self.decay_rescued_tail(raw_tail, x);
                continue;
            }
            if self.available_for(p, kind, len, true) >= req.target_free {
                break;
            }
            let removed =
                self.make_room_below(x, p, max_moves - st.moves, now, &mut st.downstream_nodes);
            st.pages_removed += removed;
            // A merge can keep the child's ID while changing its contents.
            if removed != 0 || self.reclaim_tail(p).1 != x {
                continue;
            }
            if let Outcome::Blocked(q, blocked_kind, bytes) =
                self.evict_node(x, p, Some(max_moves), out, &mut st, reachable)
            {
                if self.available_for(p, kind, len, true) >= req.target_free {
                    break;
                }
                if self.idle_leaf(x, Some((p, kind)))
                    && self.chain_saturated(x, q, blocked_kind, bytes, &mut st)
                {
                    let removed = self.delete_leaf(x);
                    st.pages_removed += removed;
                    st.pressure_pages_removed += removed;
                    self.decay_rescued_tail(raw_tail, x);
                    continue;
                }
                st.blocked = Some(PoolId(q));
                st.blocked_kind = Some(blocked_kind);
                st.blocked_bytes = bytes;
                // A full sweep without lookahead would keep giving the
                // downstream budget to the same prefix on every call.
                if st.downstream_nodes >= SYNC_SCAN && st.nodes > 1 {
                    let id = self.member(x, p).expect("blocked pool member");
                    self.pools[p as usize].reclaim_cursor = id;
                    break;
                }
                if self.defer_victim(x, p, &mut skipped) || skipped >= SYNC_SCAN {
                    break;
                }
                continue;
            }
            self.decay_rescued_tail(raw_tail, x);
            if st.moves >= max_moves {
                break;
            }
        }
        let available = self.available_for(p, kind, len, false);
        st.freed = available.saturating_sub(before);
        let promised = self.available_for(p, kind, len, true);
        if promised >= req.target_free {
            st.blocked = None;
            st.blocked_kind = None;
            st.blocked_bytes = None;
        }
        st.progress = if available >= req.target_free {
            ReclaimProgress::Ready
        } else if st.blocked.is_some() {
            ReclaimProgress::Blocked
        } else if busy || variable && self.pending_bytes(p, kind) > 0 || promised > available {
            ReclaimProgress::Pending
        } else if self.capacity_for(p, kind, len) < req.target_free {
            ReclaimProgress::Impossible
        } else if (st.nodes >= req.max_nodes || st.moves >= max_moves)
            && (self.catalog.oldest(req.pool, Some(kind), None).is_some()
                || (self.kinds.get(usize::from(kind.0)) != Some(&Coverage::Request)
                    && self.reclaim_tail(p).1 != NONE))
        {
            ReclaimProgress::Yield
        } else {
            ReclaimProgress::NoCandidate
        };
        if st.pages_removed != 0 && keel_observability::enabled() {
            keel_observability::count("kv_reclaim_pages_removed_total", st.pages_removed as u64);
        }
        st
    }

    /// Incrementally evacuates cached copies residing in `req.region` into `req.dst_pool`.
    ///
    /// Scans at most `req.max_scan` slots starting at `req.cursor` and schedules at most
    /// `req.max_moves` physical copies into non-draining regions of `req.dst_pool`:
    /// - Unpinned copies already backed up on another non-draining region are dropped immediately
    ///   without transferring bytes.
    /// - Physical readers keep their source reserved across migration until
    ///   the corresponding leases and transfers finish.
    /// - Live `Lease`/`Fill` slots and pinned covered copies are counted in `skipped_pinned`.
    pub fn evacuate_region(
        &mut self,
        req: &Evacuate,
        out: &mut Vec<Move>,
    ) -> Result<Evacuated, ConfigError> {
        self.evacuate_reachable(req, out, &|_, _| true)
    }

    /// Filter destinations before placement, without issuing speculative tickets.
    pub fn evacuate_reachable(
        &mut self,
        req: &Evacuate,
        out: &mut Vec<Move>,
        reachable: &dyn Fn(RegionId, RegionId) -> bool,
    ) -> Result<Evacuated, ConfigError> {
        self.migrate_reachable(req, &MigrationOptions::default(), out, reachable)
    }

    /// Apply precise occupancy, byte and target constraints to a prefix migration.
    pub fn migrate_reachable(
        &mut self,
        req: &Evacuate,
        options: &MigrationOptions,
        out: &mut Vec<Move>,
        reachable: &dyn Fn(RegionId, RegionId) -> bool,
    ) -> Result<Evacuated, ConfigError> {
        let r = req.region.0 as usize;
        let Some(reg) = self.regions.get(r) else {
            return Err(ConfigError::UnknownRegion(req.region));
        };
        let dst_p = req.dst_pool.0 as usize;
        let Some(dst_pool) = self.pools.get(dst_p) else {
            return Err(ConfigError::UnknownPool(req.dst_pool));
        };
        if dst_pool.class != PoolClass::Persistent {
            return Err(ConfigError::WorkspaceChain);
        }
        let kind = reg.kind;
        let base = reg.base;
        let fresh = reg.slots.fresh;
        if reg.failed || fresh == 0 {
            return Ok(Evacuated {
                next_cursor: fresh,
                done_pass: true,
                ..Evacuated::default()
            });
        }

        let mut st = Evacuated::default();
        let mut idx = req.cursor.min(fresh);
        let mut scanned = 0u32;
        let mut tickets_by_src_pool: SmallVec<[(u32, u32); 2]> = SmallVec::new();
        let require_persistent = req.require_persistent_backup;

        while idx < fresh && scanned < req.max_scan && st.moves < req.max_moves {
            let s = base + idx;
            let e = *self.entry(s);
            if options.source_pool.is_some_and(|p| p.0 != e.pool()) {
                idx += 1;
                scanned += 1;
                continue;
            }
            match e.state() {
                Slot::Free | Slot::Dead => {
                    idx += 1;
                    scanned += 1;
                }
                Slot::Lease(_) | Slot::Fill(_) | Slot::Retired => {
                    st.skipped_pinned += 1;
                    idx += 1;
                    scanned += 1;
                }
                Slot::Ticket(_) => {
                    st.skipped_evacuating += 1;
                    idx += 1;
                    scanned += 1;
                }
                Slot::Holds { page, moving } => {
                    if !e.is_owner() && !self.backups.contains(&s) {
                        st.skipped_pinned += 1;
                        idx += 1;
                        scanned += 1;
                        continue;
                    }
                    if moving {
                        st.skipped_evacuating += 1;
                        idx += 1;
                        scanned += 1;
                        continue;
                    }
                    let src_pool = e.pool();
                    let existing = self.copies(page).find(|&other| {
                        let entry = self.entry(other);
                        other != s
                            && self.kind_of(other) == kind
                            && entry.stationary_copy()
                            && self.region_of(other) != req.region.0
                            && (!(options.strict_target || options.copy)
                                || entry.pool() == req.dst_pool.0)
                            && reachable(req.region, RegionId(self.region_of(other)))
                            && !self.excluded(other)
                            && !self.regions[self.region_of(other) as usize].draining
                            && (!require_persistent
                                || self.pools[entry.pool() as usize].class == PoolClass::Persistent)
                    });
                    if let Some(dst) = existing {
                        let node = self.node_of_page(page);
                        if options.copy {
                            if !self.entry(dst).is_owner() {
                                self.backups.insert(dst);
                            }
                            st.already_present += 1;
                        } else {
                            if e.is_owner() {
                                self.adopt_reader(page, s, dst);
                            } else {
                                self.discard_backup(page, s);
                            }
                            if self.entry(s).tag() == super::FREE {
                                st.dropped_dedup += 1;
                            } else {
                                st.skipped_pinned += 1;
                            }
                        }
                        self.place_member(node, self.entry(dst).pool());
                        idx += 1;
                        scanned += 1;
                        continue;
                    }
                    let len = self.copy_len(s);
                    let bytes = len.map_or(options.slot_bytes, |n| n.saturating_mul(options.ranks));
                    if bytes > options.max_bytes.saturating_sub(st.scheduled_bytes) {
                        st.waiting_bytes = Some(bytes);
                        break;
                    }
                    if !self.has_region_of(req.dst_pool.0, kind) {
                        if self.kinds[usize::from(kind.0)] == Coverage::Boundary {
                            st.skipped_unsupported += 1;
                            idx += 1;
                            scanned += 1;
                            continue;
                        }
                        st.blocked = Some(req.dst_pool);
                        st.blocked_kind = Some(kind);
                        st.blocked_bytes = len;
                        break;
                    }
                    // Reclaim can unregister this very segment, including sources of
                    // earlier moves in the batch. Let the caller reclaim and resume.
                    let Some(dst_r) = self.choose_reachable(
                        req.dst_pool.0,
                        kind,
                        Some(req.region),
                        Some(req.region.0),
                        len,
                        reachable,
                    ) else {
                        st.blocked = Some(req.dst_pool);
                        st.blocked_kind = Some(kind);
                        st.blocked_bytes = len;
                        break;
                    };
                    let ticket = match tickets_by_src_pool.iter().find(|&&(p, _)| p == src_pool) {
                        Some(&(_, t)) => t,
                        None => {
                            if st.tickets >= options.max_tickets {
                                break;
                            }
                            let mode = if options.copy {
                                TicketKind::Replicate
                            } else {
                                TicketKind::Evacuate
                            };
                            let t = self.new_ticket(mode, src_pool, req.dst_pool.0);
                            tickets_by_src_pool.push((src_pool, t));
                            st.tickets += 1;
                            t
                        }
                    };
                    let dst = self.take_sized(req.dst_pool.0, dst_r, Slot::Ticket(ticket), len);
                    self.set_evac(s, req.region.0);
                    self.push_item(ticket, page, s, dst);
                    out.push(Move {
                        page: self.pages[page as usize].depth - 1,
                        kind,
                        ticket: self.ticket_id(ticket),
                        src: self.slot_id_in(s, req.region.0),
                        dst: self.slot_id_in(dst, dst_r),
                    });
                    st.scheduled_bytes += bytes;
                    st.moves += 1;
                    idx += 1;
                    scanned += 1;
                }
            }
        }

        st.next_cursor = idx;
        st.done_pass = idx >= fresh && st.blocked.is_none();
        Ok(st)
    }

    pub(super) fn discard_backup(&mut self, page: u32, s: u32) {
        if self.forget_backup(s) && self.entry(s).b == 0 {
            self.drop_copy(page, s);
        }
    }

    /// Cold backups can leave a tier without touching the primary or
    /// revoking readers whose transfer was planned before this eviction.
    fn evict_backups(&mut self, x: u32, pool: u32) {
        if self.backups.is_empty() {
            return;
        }
        let (start, mut pg) = (self.nodes[x as usize].start, self.nodes[x as usize].end);
        while pg != NONE && self.pages[pg as usize].depth > start {
            let copies: SmallVec<[u32; 4]> = self
                .copies(pg)
                .filter(|&s| {
                    let e = self.entry(s);
                    e.pool() == pool && e.stationary_copy() && self.backups.contains(&s)
                })
                .collect();
            for s in copies {
                self.discard_backup(pg, s);
            }
            pg = self.pages[pg as usize].prev;
        }
    }

    /// Promote surviving backups before reserving downstream space. This
    /// avoids reclaiming the backup in order to transfer its owner over it.
    fn promote_backups(&mut self, x: u32, pool: u32) {
        if self.backups.is_empty() {
            return;
        }
        let (start, mut pg) = (self.nodes[x as usize].start, self.nodes[x as usize].end);
        while pg != NONE && self.pages[pg as usize].depth > start {
            let owners: SmallVec<[u32; 4]> = self
                .copies(pg)
                .filter(|&s| {
                    let e = self.entry(s);
                    e.pool() == pool && e.stationary_copy() && e.is_owner()
                })
                .collect();
            for s in owners {
                let target = self.copies(pg).find(|&b| {
                    let entry = self.entry(b);
                    entry.pool() != pool
                        && entry.stationary_copy()
                        && self.kind_of(b) == self.kind_of(s)
                        && self.backups.contains(&b)
                        && !self.excluded(b)
                        && !self.regions[self.region_of(b) as usize].draining
                });
                if let Some(b) = target {
                    self.adopt_reader(pg, s, b);
                    self.place_member(x, self.entry(b).pool());
                }
            }
            pg = self.pages[pg as usize].prev;
        }
    }

    fn pending_bytes(&self, p: u32, kind: KindId) -> u64 {
        self.pools[p as usize]
            .quotas
            .iter()
            .filter(|q| self.regions[q.region as usize].kind == kind)
            .fold(0u64, |sum, q| sum.saturating_add(q.evac_bytes))
    }

    /// Return the tail eligible for LRU-K aging and the actual victim.
    fn reclaim_tail(&self, p: u32) -> (u32, u32) {
        let pool = &self.pools[p as usize];
        if pool.reclaim_cursor != NONE {
            return (NONE, self.member_node(pool.reclaim_cursor));
        }
        if pool.next != NONE && pool.parked.tail != NONE {
            return (NONE, self.member_node(pool.parked.tail));
        }
        (self.member_node(pool.chain.tail), self.chain_victim(p))
    }

    /// Walk parked then active members, oldest first. Moving a blocked member
    /// to the head could put it ahead of an ancestor. Stop after one sweep.
    fn defer_victim(&mut self, x: u32, p: u32, skipped: &mut u32) -> bool {
        let id = self.member(x, p).expect("blocked pool member");
        let m = self.members[id as usize];
        let pool = &mut self.pools[p as usize];
        let parked = pool.next != NONE && pool.parked.tail != NONE;
        pool.reclaim_cursor = if m.links.prev != NONE {
            m.links.prev
        } else if m.state == MemberState::Parked && pool.chain.tail != NONE {
            pool.chain.tail
        } else if parked {
            pool.parked.tail
        } else {
            pool.chain.tail
        };
        *skipped += 1;
        let candidates = pool.chain.len + if parked { pool.parked.len } else { 0 };
        *skipped >= candidates
    }

    /// Pins include implicit lease readers. Load sources retain an explicit
    /// reader even after release, and every unfinished move marks its source.
    /// Private writes and ticket destinations are never published copies.
    fn idle_leaf(&self, x: u32, target: Option<(u32, KindId)>) -> bool {
        let node = &self.nodes[x as usize];
        if !node.live
            || x == ROOT
            || node.children.len() != 0
            || node.pins != 0
            || node.stop != NONE
            || node.pin_stop != NONE
        {
            return false;
        }
        let mut helps = target.is_none();
        let mut pg = node.end;
        while pg != NONE && self.pages[pg as usize].depth > node.start {
            for s in self.copies(pg) {
                let e = self.entry(s);
                if !e.stationary_copy() || e.b != 0 {
                    return false;
                }
                if let Some((p, kind)) = target
                    && e.pool() == p
                    && e.is_owner()
                    && self.kind_of(s) == kind
                    && !self.excluded(s)
                    && !self.regions[self.region_of(s) as usize].draining
                {
                    helps = true;
                }
            }
            pg = self.pages[pg as usize].prev;
        }
        helps
    }

    fn reclaim_busy(&self, x: u32, p: u32, last: bool) -> bool {
        let node = &self.nodes[x as usize];
        if last && node.children.len() == 0 {
            return !self.idle_leaf(x, None);
        }
        // Independent components can still migrate during a partial move.
        let mut pg = node.end;
        while pg != NONE && self.pages[pg as usize].depth > node.start {
            if self.copies(pg).any(|s| {
                let e = self.entry(s);
                e.pool() == p && e.stationary_copy() && e.b != 0
            }) {
                return true;
            }
            pg = self.pages[pg as usize].prev;
        }
        false
    }

    /// A route failure, missing tier or pending write-back is not evidence
    /// of capacity pressure. Leave any terminal leaf to normal reclaim.
    fn chain_saturated(
        &mut self,
        leaf: u32,
        mut q: u32,
        kind: KindId,
        len: Option<u64>,
        st: &mut Reclaimed,
    ) -> bool {
        // Every blocked source shares the same downstream lookahead budget.
        loop {
            if st.downstream_nodes >= SYNC_SCAN {
                return false;
            }
            st.downstream_nodes += 1;
            if self.capacity_for(q, kind, len) == 0
                || self.available_for(q, kind, len, true) != 0
                || self.pending_bytes(q, kind) != 0
                || self.has_idle_checkpoint(PoolId(q), kind)
            {
                return false;
            }
            let next = self.pools[q as usize].next;
            if next == NONE {
                break;
            }
            q = next;
        }
        // A distant terminal tier may not yet have had a reclaim pass.
        let mut skipped = 0;
        while self.pools[q as usize].chain.tail != NONE {
            if st.downstream_nodes >= SYNC_SCAN {
                return false;
            }
            st.downstream_nodes += 1;
            let (_, x) = self.reclaim_tail(q);
            if self.reclaim_busy(x, q, true) {
                if self.defer_victim(x, q, &mut skipped) {
                    break;
                }
                continue;
            }
            if self.nodes[x as usize].children.len() == 0 {
                return false;
            }
            self.evict_last(x, q, st);
            if self.available_for(q, kind, len, true) != 0 {
                return false;
            }
        }
        let terminal = &self.pools[q as usize];
        if terminal.parked.tail != NONE {
            return true;
        }
        // Queued hits can pin every terminal member while waiting for
        // workspace on an unrelated branch. Inbound reservations also
        // consume quota off-list, so wait for those tickets to settle.
        if terminal.chain.tail == NONE
            && terminal.incoming_tickets == 0
            && terminal.quotas.iter().any(|quota| {
                let region = &self.regions[quota.region as usize];
                region.kind == kind && !region.failed && !region.draining && quota.used > quota.evac
            })
        {
            return true;
        }
        // A pin on another branch takes a shared ancestor off both lists.
        let mut parent = self.nodes[leaf as usize].parent;
        while parent != ROOT && st.downstream_nodes < SYNC_SCAN {
            st.downstream_nodes += 1;
            if self.member(parent, q).is_some() && self.has_slots_in(parent, q) {
                return true;
            }
            parent = self.nodes[parent as usize].parent;
        }
        false
    }

    /// Selects an eviction victim from the tail of `pool.chain` with bounded
    /// LRU-K frequency protection: cold tail nodes (`hits == 0`) are evicted
    /// immediately in strict LRU order, while hot shared prefixes (`hits > 0`)
    /// scan up to [`LRU_K_SCAN_WINDOW`] predecessors for a colder one-off
    /// candidate without disturbing chain invariants.
    fn chain_victim(&self, p: u32) -> u32 {
        let pool = &self.pools[p as usize];
        let tail_id = pool.chain.tail;
        if tail_id == NONE {
            return NONE;
        }
        let tail_node = self.members[tail_id as usize].node;
        let tail_hits = self.nodes[tail_node as usize].hits;
        if tail_hits == 0 {
            return tail_node;
        }
        // On a volatile workspace that spills downstream, an interior node at
        // the tail already has its local children demoted; let it follow them
        // so persisted branches remain anchored to their root.
        if pool.class == PoolClass::Workspace
            && pool.next != NONE
            && self.nodes[tail_node as usize].children.len() > 0
        {
            return tail_node;
        }
        let mut best_node = tail_node;
        let mut best_hits = tail_hits;
        let mut cur = self.members[tail_id as usize].links.prev;
        for _ in 0..LRU_K_SCAN_WINDOW {
            if cur == NONE {
                break;
            }
            let m = self.members[cur as usize];
            let cand = m.node;
            cur = m.links.prev;
            // Only bypass the tail for a leaf so an ancestor is never parked or
            // evicted ahead of a descendant still on the active chain.
            if self.nodes[cand as usize].children.len() > 0 {
                continue;
            }
            let h = self.nodes[cand as usize].hits;
            if h < best_hits {
                best_node = cand;
                best_hits = h;
                if best_hits == 0 {
                    break;
                }
            }
        }
        best_node
    }

    /// Applies second-chance aging when a hot tail node is rescued in favor of a
    /// colder predecessor so abandoned prefixes eventually age out cleanly.
    fn decay_rescued_tail(&mut self, raw_tail: u32, victim: u32) {
        if raw_tail != NONE && raw_tail != victim && self.nodes[raw_tail as usize].live {
            let hits = &mut self.nodes[raw_tail as usize].hits;
            *hits = hits.saturating_sub(1);
        }
    }

    /// Frees room of `kind` in a pool using only steps that take effect at
    /// once: dropping unsupported boundary states, relabeling within a region,
    /// and unregistering leaves of a last pool. Best effort, bounded scan.
    /// Returns the number of pages unregistered.
    pub(super) fn sync_reclaim(&mut self, p: u32, kind: KindId, need: u32) -> u32 {
        self.sync_reclaim_for(p, kind, need, None)
    }

    pub(super) fn sync_reclaim_for(
        &mut self,
        p: u32,
        kind: KindId,
        need: u32,
        len: Option<u64>,
    ) -> u32 {
        let mut scanned = 0;
        self.sync_reclaim_at(p, kind, need, len, self.eviction_tick(), &mut scanned)
    }

    fn sync_reclaim_at(
        &mut self,
        p: u32,
        kind: KindId,
        need: u32,
        len: Option<u64>,
        now: Option<u64>,
        scanned: &mut u32,
    ) -> u32 {
        let mut st = Reclaimed::default();
        if self.capacity_for(p, kind, len) < need {
            return 0;
        }
        let last = self.pools[p as usize].next == NONE;
        let mut none = Vec::new();
        let mut skipped = 0;
        while *scanned < SYNC_SCAN {
            if self.available_for(p, kind, len, false) >= need {
                break;
            }
            if self.request_mask != 0 && self.evict_checkpoint(p, kind) {
                *scanned += 1;
                continue;
            }
            if self.kinds.get(usize::from(kind.0)) == Some(&Coverage::Request) {
                break;
            }
            let (raw_tail, x) = if last {
                self.reclaim_tail(p)
            } else {
                (
                    self.member_node(self.pools[p as usize].chain.tail),
                    self.chain_victim(p),
                )
            };
            if x == NONE {
                break;
            }
            *scanned += 1;
            if self.reclaim_busy(x, p, last) {
                if !last {
                    self.park(x, p);
                } else if self.defer_victim(x, p, &mut skipped) {
                    break;
                }
            } else if last {
                self.evict_last(x, p, &mut st);
                self.decay_rescued_tail(raw_tail, x);
            } else if self.prepare_reclaim(x, p, now, &mut st) {
                self.decay_rescued_tail(raw_tail, x);
                continue;
            } else if matches!(
                self.evict_node(x, p, None, &mut none, &mut st, &|_, _| true),
                Outcome::Partial
            ) {
                self.park(x, p);
            } else {
                self.decay_rescued_tail(raw_tail, x);
            }
        }
        debug_assert!(none.is_empty());
        st.pages_removed
    }

    fn park(&mut self, n: u32, pool: u32) {
        let id = self.member(n, pool).expect("reclaiming a pool member");
        self.relink_member(id, MemberState::Parked, true);
    }

    pub(super) fn unpark_leaf(&mut self, n: u32) {
        if self.nodes[n as usize].children.len() != 0 {
            return;
        }
        let mut unparked = false;
        for i in 0..self.nodes[n as usize].members.len() {
            let id = self.nodes[n as usize].members[i];
            let m = self.members[id as usize];
            if m.state == MemberState::Parked && self.pools[m.pool as usize].next == NONE {
                self.relink_member(id, MemberState::Chain, false);
                unparked = true;
            }
        }
        if unparked {
            self.nodes[n as usize].hits = 0;
        }
    }

    /// Before moving node `x` out of `p`, makes sure the next pool has room
    /// for its copies, as far as synchronous reclaim there allows. Kinds the
    /// next pool has no live region for are dropped on the way, not moved.
    /// Returns the number of pages unregistered there.
    fn make_room_below(
        &mut self,
        x: u32,
        p: u32,
        budget: u32,
        now: Option<u64>,
        scanned: &mut u32,
    ) -> u32 {
        if budget == 0 || *scanned >= SYNC_SCAN {
            return 0;
        }
        let q = self.pools[p as usize].next;
        if self.kinds.len() == 1 {
            // If all stationary source copies fit below, this segment fits too.
            let occupied: u32 = self.pools[p as usize]
                .quotas
                .iter()
                .map(|quota| quota.used - quota.evac)
                .sum();
            if self.avail(q, KindId(0)) >= occupied {
                return 0;
            }
        }
        let mut counts = [0u32; 64];
        let mut object_sizes = [0u64; 64];
        let (start, mut pg) = (self.nodes[x as usize].start, self.nodes[x as usize].end);
        while pg != NONE && self.pages[pg as usize].depth > start {
            for s in self.copies(pg) {
                let e = self.entry(s);
                if e.pool() == p && e.stationary_copy() && e.is_owner() {
                    let k = usize::from(self.kind_of(s).0);
                    counts[k] += 1;
                    if let Some(len) = self.copy_len(s) {
                        object_sizes[k] = object_sizes[k].max(len);
                    }
                }
            }
            pg = self.pages[pg as usize].prev;
        }
        let mut removed = 0;
        for (k, &n) in counts[..self.kinds.len()].iter().enumerate() {
            let kind = KindId(k as u16);
            let n = n.min(budget);
            if n == 0 || !self.has_region_of(q, kind) {
                continue;
            }
            if object_sizes[k] > 0 {
                if !self.can_fit(PoolId(q), kind, object_sizes[k]) {
                    removed +=
                        self.sync_reclaim_at(q, kind, 1, Some(object_sizes[k]), now, scanned);
                }
            } else if self.avail(q, kind) < n {
                removed += self.sync_reclaim_at(
                    q,
                    kind,
                    n.min(self.live_quota(q, kind)),
                    None,
                    now,
                    scanned,
                );
            }
        }
        removed
    }

    /// Whether node `x` has a copy, not moving out, in pool `p`.
    fn has_slots_in(&self, x: u32, p: u32) -> bool {
        let (start, mut pg) = (self.nodes[x as usize].start, self.nodes[x as usize].end);
        while pg != NONE && self.pages[pg as usize].depth > start {
            let found = self.copies(pg).any(|s| {
                let e = self.entry(s);
                e.pool() == p && e.stationary_copy() && e.is_owner()
            });
            if found {
                return true;
            }
            pg = self.pages[pg as usize].prev;
        }
        false
    }

    /// A last pool can only unregister leaves. Park an inner node until its
    /// remaining branches are gone.
    fn evict_last(&mut self, x: u32, p: u32, st: &mut Reclaimed) {
        self.promote_backups(x, p);
        self.evict_backups(x, p);
        if !self.has_slots_in(x, p) {
            self.remove_member(x, p);
        } else if self.nodes[x as usize].children.len() == 0 {
            st.pages_removed += self.delete_leaf(x);
        } else {
            self.park(x, p);
        }
    }

    /// Evicts the copies node `x` has in pool `p` towards `next(p)`, page by
    /// page. Without a copy budget only steps that complete at once are taken and the
    /// rest is left in place.
    fn evict_node(
        &mut self,
        x: u32,
        p: u32,
        max_moves: Option<u32>,
        out: &mut Vec<Move>,
        st: &mut Reclaimed,
        reachable: &dyn Fn(RegionId, RegionId) -> bool,
    ) -> Outcome {
        let q = self.pools[p as usize].next;
        let sync = max_moves.is_none();
        self.evict_backups(x, p);
        let mut chain = std::mem::take(&mut self.scratch_pages);
        chain.clear();
        let (start, mut pg) = (self.nodes[x as usize].start, self.nodes[x as usize].end);
        while pg != NONE && self.pages[pg as usize].depth > start {
            chain.push(pg);
            pg = self.pages[pg as usize].prev;
        }

        let mut ticket = NONE;
        let mut remaining = 0u32;
        let mut relabeled = false;
        let mut blocked = None;
        'pages: for &pg in &chain {
            let comps: SmallVec<[u32; 4]> = self
                .copies(pg)
                .filter(|&s| {
                    let e = self.entry(s);
                    e.pool() == p && e.stationary_copy() && e.is_owner()
                })
                .collect();
            for &s in &comps {
                // Avoid cascading into a full destination once the scan has
                // exhausted its budget. Keep remaining owners on the LRU.
                if Some(st.moves) == max_moves {
                    remaining += 1;
                    break 'pages;
                }
                let chunk = self.chunk_of(s);
                let k = chunk.kind;
                let len = self.copy_len(s);
                let region = chunk.region;
                let destination = self.choose_reachable(
                    q,
                    k,
                    Some(crate::RegionId(region)),
                    None,
                    len,
                    reachable,
                );
                if destination.is_none() && !self.has_region_of(q, k) {
                    if self.kinds[usize::from(k.0)] == Coverage::Boundary {
                        if let Some(pool) = self.detach(pg, s) {
                            self.ensure_resident(x, pool);
                        }
                        self.release_slot(s);
                        continue;
                    }
                    // Every region of an `EveryPage` kind below has failed:
                    // the page cannot go down until the caller reconfigures.
                    remaining += 1;
                    if !sync {
                        blocked = Some((k, len));
                        break 'pages;
                    }
                    continue;
                }
                match destination {
                    None if sync => remaining += 1,
                    None => {
                        blocked = Some((k, len));
                        remaining += 1;
                        break 'pages;
                    }
                    Some(r) if r == region => {
                        self.relabel(s, q);
                        relabeled = true;
                    }
                    Some(_) if sync => remaining += 1,
                    Some(r) => {
                        if ticket == NONE {
                            ticket = self.new_ticket(TicketKind::Reclaim, p, q);
                            st.tickets += 1;
                        }
                        let dst = self.take_sized(q, r, Slot::Ticket(ticket), len);
                        self.set_evac(s, region);
                        self.push_item(ticket, pg, s, dst);
                        out.push(Move {
                            page: self.pages[pg as usize].depth - 1,
                            kind: k,
                            ticket: self.ticket_id(ticket),
                            src: self.slot_id_in(s, region),
                            dst: self.slot_id_in(dst, r),
                        });
                        st.moves += 1;
                    }
                }
            }
        }
        self.scratch_pages = chain;

        if remaining == 0 {
            self.remove_member(x, p);
        }
        if relabeled {
            self.place_member(x, q);
        }
        match blocked {
            Some((kind, len)) => Outcome::Blocked(q, kind, len),
            None if remaining > 0 => Outcome::Partial,
            None => Outcome::Done,
        }
    }

    /// Unregisters an unpinned leaf: its pages, all their copies and the node.
    /// Returns the number of pages removed.
    pub(super) fn delete_leaf(&mut self, x: u32) -> u32 {
        debug_assert_eq!(self.nodes[x as usize].pins, 0);
        debug_assert_eq!(self.nodes[x as usize].children.len(), 0);
        let parent = self.nodes[x as usize].parent;
        let key = self.first_key(x);
        if self.evicted_heads.is_empty() {
            self.evicted_heads = vec![None; Self::EVICTION_BUCKETS].into_boxed_slice();
        }
        self.evicted_heads[Self::eviction_bucket(key)] = Some(key);
        let removed = self.delete_segment(x);
        self.nodes[parent as usize].children.remove(key);
        self.free_node(x);
        self.after_child_removed(parent);
        removed
    }

    /// Deletes the pages of a node's segment and takes it off every chain.
    pub(super) fn delete_segment(&mut self, x: u32) -> u32 {
        let (start, mut pg) = (self.nodes[x as usize].start, self.nodes[x as usize].end);
        let mut removed = 0;
        while pg != NONE && self.pages[pg as usize].depth > start {
            let prev = self.pages[pg as usize].prev;
            self.delete_page(pg);
            removed += 1;
            pg = prev;
        }
        while let Some(id) = self.nodes[x as usize].members.pop() {
            self.free_membership(id);
        }
        removed
    }

    /// Restores the no-redundant-node invariant at `p` after it lost a child:
    /// a node left with one child merges into it, or waits if a lease stops at
    /// it.
    pub(super) fn after_child_removed(&mut self, p: u32) {
        if p == ROOT {
            return;
        }
        match self.nodes[p as usize].children.len() {
            0 => {
                self.nodes[p as usize].pending = false;
                self.unpark_leaf(p);
            }
            1 => {
                let c = self.nodes[p as usize].children.first().expect("one child");
                if self.nodes[p as usize].pins == self.nodes[c as usize].pins {
                    self.merge(p, c);
                } else {
                    self.nodes[p as usize].pending = true;
                }
            }
            _ => {}
        }
    }

    /// Merges a waiting node into its only child once no lease stops at it.
    pub(super) fn try_merge(&mut self, n: u32) {
        let node = &self.nodes[n as usize];
        if n == ROOT || !node.live || !node.pending || node.children.len() != 1 {
            return;
        }
        let c = node.children.first().expect("one child");
        if node.pins == self.nodes[c as usize].pins {
            self.merge(n, c);
        }
    }

    /// Merges `p` into its only child `c`. `c` keeps its id, so its children
    /// are untouched; it takes over `p`'s segment start, parent link and
    /// position on every chain where `p` was (`p` is the more recent one).
    fn merge(&mut self, p: u32, c: u32) {
        debug_assert_eq!(self.nodes[p as usize].pins, self.nodes[c as usize].pins);
        debug_assert_eq!(self.nodes[p as usize].stop, NONE);
        debug_assert_eq!(self.nodes[p as usize].pin_stop, NONE);
        let pend = self.nodes[p as usize].end;
        let cfirst = self.nodes[c as usize].first;
        self.pages[pend as usize].set_next(cfirst);
        let pkey = self.first_key(p);
        self.nodes[c as usize].first = self.nodes[p as usize].first;
        self.nodes[c as usize].last_used = self.nodes[c as usize]
            .last_used
            .max(self.nodes[p as usize].last_used);
        self.nodes[c as usize].hits = self.nodes[c as usize].hits.max(self.nodes[p as usize].hits);
        self.nodes.bypass(p, c, pkey);
        self.merge_members(p, c);
        self.free_node(p);
        self.unpark_leaf(c);
    }
}
