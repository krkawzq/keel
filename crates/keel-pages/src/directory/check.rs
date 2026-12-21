//! Full consistency check, for tests and debugging.

use std::collections::{HashMap, HashSet};

use super::fill::{FillEntry, FillState};
use super::ticket::TicketKind;
use super::{
    CHUNK, CHUNK_SHIFT, Directory, MemberState, NO_POOL, NO_SLOT, NONE, ROOT, Slot, SlotChunk,
    SlotEntry, Spill,
};

macro_rules! ensure {
    ($cond:expr, $($fmt:tt)*) => {
        if !$cond {
            return Err(format!($($fmt)*));
        }
    };
}

impl Directory {
    /// Checks the directory and the cross references between its tables.
    /// This debug pass sorts region descriptors and scans the entire state.
    pub fn check_invariants(&self) -> Result<(), String> {
        self.check_directory(false)
    }

    /// The image reader has just synthesized every fresh suffix from zeros.
    /// Slot references, arena records and free lists still require validation.
    #[cfg(feature = "serde")]
    pub(super) fn check_rebuilt_slots(&self) -> Result<(), String> {
        self.check_directory(true)
    }

    fn check_directory(&self, rebuilt: bool) -> Result<(), String> {
        self.check_pages(rebuilt)?;
        self.check_slots(rebuilt)?;
        self.check_tree()?;
        self.check_leases()?;
        self.check_fills()?;
        self.check_readers()?;
        self.check_chains()?;
        Ok(())
    }

    fn check_pages(&self, rebuilt: bool) -> Result<(), String> {
        ensure!(
            self.page_incarnations.len() == self.pages.len()
                && self.page_parent_incarnations.len() == self.pages.len(),
            "page incarnation table length mismatch"
        );
        let mut live = 0;
        let mut backups = 0;
        let mut seen_spill = vec![false; self.spill.len()];
        for (id, pg) in self.pages.iter().enumerate() {
            if pg.depth == 0 {
                ensure!(
                    pg.copies == [NONE; super::INLINE_COPIES] && pg.more == NONE,
                    "free page {id} has copies"
                );
                ensure!(
                    self.page_incarnations[id] == 0 && self.page_parent_incarnations[id] == 0,
                    "free page {id} retains nonzero incarnation"
                );
                continue;
            }
            live += 1;
            let id = id as u32;
            ensure!(
                self.page_incarnations[id as usize] != 0,
                "live page {id} has zero incarnation"
            );
            ensure!(
                rebuilt || self.lookup(pg.key()) == Some(id),
                "page {id} not found by its key"
            );
            if pg.prev == NONE {
                ensure!(pg.depth == 1, "first page {id} at depth {}", pg.depth);
                ensure!(
                    self.page_parent_incarnations[id as usize] == 0,
                    "first page {id} has nonzero parent incarnation"
                );
            } else {
                let prev = &self.pages[pg.prev as usize];
                ensure!(prev.depth > 0, "page {id}: prefix not registered");
                ensure!(prev.depth + 1 == pg.depth, "page {id}: depth gap");
                ensure!(
                    self.page_parent_incarnations[id as usize]
                        == self.page_incarnations[pg.prev as usize],
                    "page {id}: parent incarnation mismatch"
                );
            }
            ensure!(
                pg.copies.windows(2).all(|w| w[0] != NONE || w[1] == NONE),
                "page {id}: inline copies have a hole"
            );
            if pg.more != NONE {
                let i = pg.more as usize;
                ensure!(
                    pg.copies[super::INLINE_COPIES - 1] != NONE
                        && matches!(self.spill.get(i), Some(Spill::Copies(c)) if !c.is_empty()),
                    "page {id}: invalid replica spill {i}"
                );
                ensure!(!seen_spill[i], "replica spill {i} has multiple owners");
                seen_spill[i] = true;
            }
            backups += self.check_page_copies(id)?;
        }
        ensure!(backups == self.backups.len(), "orphaned backup slots");
        ensure!(
            live == self.page_count,
            "page count {} vs {live}",
            self.page_count
        );
        ensure!(
            self.table.len() == live as usize,
            "page table has {} entries for {live} pages",
            self.table.len()
        );
        self.check_residency()?;
        let mut free = self.free_spill;
        while free != NONE {
            let i = free as usize;
            let Some(Spill::Free(next)) = self.spill.get(i) else {
                return Err(format!("invalid replica spill free-list link {i}"));
            };
            ensure!(!seen_spill[i], "replica spill free list repeats {i}");
            seen_spill[i] = true;
            free = *next;
        }
        ensure!(
            seen_spill.into_iter().all(|seen| seen),
            "orphan replica spill"
        );
        Ok(())
    }

    pub(super) fn check_residency(&self) -> Result<(), String> {
        for (pool, p) in self.pools.iter().enumerate() {
            for (&kind, slots) in &p.hot {
                let mut seen = HashSet::new();
                for &s in slots {
                    ensure!(
                        seen.insert(s)
                            && self.backups.contains(&s)
                            && self.entry(s).pool() as usize == pool
                            && self.kind_of(s) == kind,
                        "stale workspace backup {s}"
                    );
                }
            }
        }
        for (id, region) in self.regions.iter().enumerate() {
            let mut prev = NONE;
            for &key in &region.resident_path {
                let p = self.lookup(key).ok_or("stale resident path key")?;
                ensure!(
                    self.pages[p as usize].prev == prev
                        && self.copies(p).any(|s| self.region_of(s) as usize == id),
                    "invalid resident path in region {id}"
                );
                prev = p;
            }
        }
        Ok(())
    }

    pub(super) fn check_page_copies(&self, id: u32) -> Result<usize, String> {
        let mut backups = 0;
        let mut seen = HashSet::new();
        let mut owners = 0u64;
        let mut kinds = 0u64;
        for s in self.copies(id) {
            let e = self.entry(s);
            ensure!(
                self.compatible_payload(id, s),
                "page {id}: conflicting span payloads"
            );
            let bit = 1u64 << self.kind_of(s).0;
            kinds |= bit;
            if e.is_owner() {
                ensure!(owners & bit == 0, "page {id}: duplicate owner for slot {s}");
                owners |= bit;
            } else if self.backups.contains(&s) {
                backups += 1;
                ensure!(
                    self.pools[e.pool() as usize].class == super::PoolClass::Persistent
                        || self.pools[e.pool() as usize]
                            .hot
                            .get(&self.kind_of(s))
                            .is_some_and(|slots| slots.contains(&s)),
                    "backup {s} is outside its retention index"
                );
            } else {
                ensure!(e.b > 0, "page {id}: unreferenced non-owner {s}");
            }
            // A duplicate owner would already repeat its kind. The
            // common case needs no heap allocation for the copy set.
            if !e.is_owner() {
                ensure!(seen.insert(s), "page {id} lists {s:?} twice");
            }
            let state = self.checked_entry(s).map(|e| e.state());
            ensure!(
                matches!(state, Some(Slot::Holds { page, .. }) if page == id),
                "page {id} lists slot {s}, which is {state:?}"
            );
        }
        ensure!(
            kinds == owners && owners & self.every_mask == self.every_mask,
            "page {id} is missing an EveryPage kind"
        );
        Ok(backups)
    }

    pub(super) fn checked_entry(&self, s: u32) -> Option<&SlotEntry> {
        let chunk = self.objects.chunks.get((s >> CHUNK_SHIFT) as usize)?;
        let r = self.regions.get(chunk.region as usize)?;
        (r.base..r.base + r.len).contains(&s).then(|| self.entry(s))
    }

    fn check_slots(&self, rebuilt: bool) -> Result<(), String> {
        let mut used: HashMap<(u32, u32), (u32, u32, u64, u64)> = HashMap::new();
        let mut end = 0u32;
        let mut draining_extents = 0usize;
        // Replacement regions can occupy descriptor blocks in any ID order.
        let mut physical: Vec<_> = self.regions.iter().enumerate().collect();
        physical.sort_unstable_by_key(|(_, region)| region.base);
        for (r, region) in physical {
            let base = region.base;
            ensure!(
                region.slots.fresh <= region.len,
                "region {r}: fresh cursor outside region"
            );
            let limit = base + region.len;
            if region.len > 0 {
                ensure!(
                    base == end.next_multiple_of(CHUNK),
                    "region {r}: invalid slot base"
                );
                ensure!(
                    limit as usize <= self.objects.entries.len(),
                    "region {r}: missing slots"
                );
                ensure!(
                    self.objects.entries[end as usize..base as usize]
                        .iter()
                        .all(|&e| e == SlotEntry::DEAD),
                    "region {r}: alignment padding is not dead"
                );
                let chunks = (base >> CHUNK_SHIFT)..limit.div_ceil(CHUNK);
                for c in chunks {
                    let expected = SlotChunk {
                        region: r as u32,
                        kind: region.kind,
                    };
                    ensure!(
                        self.objects.chunks.get(c as usize) == Some(&expected),
                        "region {r}: chunk {c} has wrong region or kind"
                    );
                }
                end = limit;
            }
            if region.failed {
                ensure!(
                    region.slots.free_head == NONE && region.slots.fresh == region.len,
                    "region {r}: failed but can still allocate slots"
                );
            }
            if let Some(arena) = &region.arena {
                arena.check_invariants()?;
                ensure!(
                    self.is_variable(region.kind),
                    "region {r}: byte-backed fixed kind"
                );
            }
            let fresh = base + region.slots.fresh;
            let mut free = 0;
            let mut withheld = 0;
            let inspected = if rebuilt && region.arena.is_none() {
                fresh
            } else {
                limit
            };
            for s in base..inspected {
                let e = self.entry(s);
                if region.failed {
                    ensure!(*e == SlotEntry::DEAD, "slot {s} in failed region is {e:?}");
                    continue;
                }
                if let Some(arena) = &region.arena {
                    let span = arena.at(s - base);
                    ensure!(
                        span.is_some() == (e.tag() != super::FREE),
                        "slot {s} has inconsistent allocation"
                    );
                    if let Some(span) = span {
                        ensure!(
                            span.len != 0 || matches!(e.state(), Slot::Lease(_) | Slot::Retired),
                            "slot {s}: unpublished data"
                        );
                    }
                }
                if s >= fresh {
                    ensure!(
                        matches!(*e, SlotEntry::FREE | SlotEntry::UNTOUCHED),
                        "fresh slot {s} is {e:?}"
                    );
                    continue;
                }
                let state = e.state();
                match state {
                    Slot::Free => {
                        ensure!(e.pool() == NO_POOL, "free slot {s} still belongs to a pool");
                        if region.closed.contains(&(s - base)) {
                            withheld += 1;
                        } else {
                            free += 1;
                        }
                        continue;
                    }
                    _ => self.check_occupied(s, e)?,
                }
                let c = used.entry((e.pool(), r as u32)).or_default();
                c.0 += 1;
                let bytes = self.charge(s, r as u32);
                c.2 += bytes;
                if matches!(state, Slot::Holds { moving: true, .. }) {
                    c.1 += 1;
                    c.3 += bytes;
                }
            }
            ensure!(
                region.withheld == withheld,
                "region {r}: withheld slot count mismatch"
            );
            draining_extents += usize::from(region.extent_in_use());
            let mut s = region.slots.free_head;
            let mut listed = 0;
            while s != NONE {
                ensure!(listed < free, "region {r}: free list repeats");
                ensure!(
                    (base..fresh).contains(&s),
                    "region {r}: free list reaches invalid slot {s}"
                );
                let e = self.entry(s);
                ensure!(
                    e.state() == Slot::Free && !region.closed.contains(&(s - base)),
                    "region {r}: slot {s} on free list is not free"
                );
                s = e.a;
                listed += 1;
            }
            ensure!(
                listed == free,
                "region {r}: {free} released slots but {listed} on free list"
            );
        }
        ensure!(
            self.draining_extents == draining_extents,
            "draining extent count mismatch"
        );
        ensure!(
            end as usize == self.objects.entries.len(),
            "unexpected trailing slots"
        );
        ensure!(
            end.div_ceil(CHUNK) as usize == self.objects.chunks.len(),
            "unexpected trailing slot chunks"
        );
        for (p, pool) in self.pools.iter().enumerate() {
            for q in &pool.quotas {
                let (u, e, b, eb) = used.remove(&(p as u32, q.region)).unwrap_or_default();
                ensure!(
                    q.used == u && q.evac == e,
                    "pool {p} region {}: counted used {}/{} moving, actual {u}/{e}",
                    q.region,
                    q.used,
                    q.evac
                );
                ensure!(q.used <= q.quota, "pool {p} over quota");
                ensure!(
                    q.bytes == b && q.evac_bytes == eb && b <= q.byte_limit,
                    "pool {p}: invalid byte quota or charge"
                );
            }
        }
        ensure!(
            used.is_empty(),
            "some slots counted against nonexistent quotas"
        );
        self.check_ticket_slots()
    }

    pub(super) fn check_occupied(&self, s: u32, e: &SlotEntry) -> Result<(), String> {
        match e.state() {
            Slot::Free => return Err("unexpected free slot".into()),
            Slot::Dead => return Err(format!("slot {s} dead in a live region")),
            Slot::Lease(li) => {
                let l = &self.leases[li as usize];
                ensure!(l.live, "{s:?} owned by a dead lease");
                let slot = self.slot_id(s);
                let listed = l.tables.iter().flatten().any(|&x| x == slot)
                    || l.private.contains(&slot)
                    || l.boundary.iter().any(|&(_, x)| x == slot);
                ensure!(listed, "{s:?} owned by lease {li} but not listed there");
            }
            Slot::Ticket(t) => {
                let rec = &self.tickets[t as usize];
                ensure!(rec.live, "{s:?} owned by a finished ticket");
                ensure!(
                    rec.items.iter().any(|it| it.dst == s),
                    "{s:?} owned by ticket {t} but not its target"
                );
            }
            Slot::Fill(id) => {
                ensure!(
                    matches!(self.fills.get(id as usize), Some(FillEntry::Live(f))
                                if f.dst == s && f.key.pool == e.pool() && f.state != FillState::Done),
                    "slot {s}: fill {id} does not own it"
                );
            }
            Slot::Retired => {
                ensure!(e.b > 0, "retired slot {s} has no readers");
            }
            Slot::Holds { page, moving } => {
                let pg = &self.pages[page as usize];
                ensure!(
                    pg.depth > 0 && self.copies(page).any(|copy| copy == s),
                    "{s:?} holds page {page}, which does not list it"
                );
                if moving {
                    ensure!(e.b > 0, "moving slot {s} has no readers");
                }
            }
        }
        Ok(())
    }

    pub(super) fn check_ticket_slots(&self) -> Result<(), String> {
        let mut incoming = vec![0u32; self.pools.len()];
        for (t, rec) in self.tickets.iter().enumerate() {
            if !rec.live {
                continue;
            }
            incoming[rec.to as usize] += 1;
            for it in &rec.items {
                let st = self.checked_entry(it.dst).map(|e| e.state());
                ensure!(
                    st == Some(Slot::Ticket(t as u32)) || st == Some(Slot::Dead),
                    "ticket {t} target {} is {st:?}",
                    it.dst
                );
            }
        }
        for (p, pool) in self.pools.iter().enumerate() {
            ensure!(
                incoming[p] == pool.incoming_tickets,
                "pool {p}: incoming ticket count mismatch"
            );
        }
        Ok(())
    }

    fn check_readers(&self) -> Result<(), String> {
        // The address space includes entire storage pools. Charge only
        // pages containing readers, even when the allocator has billions of slots.
        const WIDTH: usize = 1024;
        let len = self.objects.entries.len();
        let mut readers = vec![None::<Box<[u32; WIDTH]>>; len.div_ceil(WIDTH)];
        let moving = self.count_readers(|s| {
            let s = s as usize;
            ensure!(s < len, "reader outside the slot table");
            let block = readers[s / WIDTH].get_or_insert_with(|| Box::new([0; WIDTH]));
            block[s % WIDTH] = block[s % WIDTH]
                .checked_add(1)
                .ok_or("reader count overflow")?;
            Ok(())
        })?;

        for r in &self.regions {
            for s in r.base as usize..(r.base + r.slots.fresh) as usize {
                let entry = self.objects.entries[s];
                let count = readers[s / WIDTH]
                    .as_ref()
                    .map_or(0, |block| block[s % WIDTH]);
                match entry.tag() {
                    super::DEAD | super::FILL => continue,
                    super::HOLDS | super::MOVING | super::RETIRED => {
                        ensure!(
                            entry.b == count,
                            "slot {s} has {} readers, expected {count}",
                            entry.b
                        );
                        if entry.tag() == super::MOVING {
                            ensure!(moving.contains(&(s as u32)), "slot {s} has no move ticket");
                        }
                    }
                    _ => ensure!(count == 0, "reader references reused slot {s}"),
                }
            }
        }
        Ok(())
    }

    pub(super) fn count_readers(
        &self,
        mut count: impl FnMut(u32) -> Result<(), String>,
    ) -> Result<HashSet<u32>, String> {
        self.check_checkpoints(&mut count)?;
        // Checkpoints require Retired slots. Other holders must also never
        // reference a fresh or reused slot, even outside the scanned prefixes.
        let mut retain = |s: u32| -> Result<(), String> {
            let entry = self.checked_entry(s).ok_or("reader outside a region")?;
            ensure!(
                matches!(
                    entry.tag(),
                    super::DEAD | super::FILL | super::HOLDS | super::MOVING | super::RETIRED
                ),
                "reader references reused slot {s}"
            );
            count(s)
        };
        for pin in &self.pins {
            ensure!(
                pin.live || pin.fork_readers.is_empty(),
                "retired fork still holds readers"
            );
            for &s in &pin.fork_readers {
                retain(s)?;
            }
        }
        for (w, pool) in self.pools.iter().enumerate() {
            if let Some(li) = pool.inline_reader {
                let l = &self.leases[li as usize];
                ensure!(
                    l.live && !l.broken && l.workspace as usize == w && l.admitted > 0,
                    "pool {w} has invalid inline reader {li}"
                );
                for &slot in l.tables.iter().flat_map(|t| &t[..l.admitted as usize]) {
                    ensure!(
                        self.entry(self.slot_num(slot).unwrap()).is_owner(),
                        "inline reader {li} has a retired slot"
                    );
                }
            }
        }
        for (li, l) in self.leases.iter().enumerate().filter(|(_, l)| l.live) {
            let first = if self.pools[l.workspace as usize].inline_reader == Some(li as u32) {
                l.admitted as usize
            } else {
                0
            };
            for &slot in l
                .tables
                .iter()
                .flat_map(|t| &t[first..l.depth as usize])
                .chain(l.boundary.iter().map(|(_, s)| s))
            {
                retain(self.slot_num(slot).ok_or("lease reader outside region")?)?;
            }
            for &s in &l.sealed_boundary {
                retain(s)?;
            }
        }
        let mut moving = HashSet::new();
        for t in self.tickets.iter().filter(|t| t.live) {
            for &s in &t.sources {
                retain(s)?;
            }
            for item in &t.items {
                ensure!(moving.insert(item.src), "two moves of slot {}", item.src);
                retain(item.src)?;
                ensure!(
                    matches!(
                        self.entry(item.src).tag(),
                        super::MOVING | super::RETIRED | super::DEAD
                    ),
                    "move source {} recycled",
                    item.src
                );
            }
        }
        Ok(moving)
    }

    pub(super) fn check_fills(&self) -> Result<(), String> {
        let mut holders = vec![0; self.fills.len()];
        for (li, l) in self.leases.iter().enumerate().filter(|(_, l)| l.live) {
            ensure!(
                l.fills.len() == l.loads.len(),
                "lease {li}: load and fill counts differ"
            );
            let mut seen = HashSet::new();
            for (&id, load) in l.fills.iter().zip(&l.loads) {
                let i = id as usize;
                let Some(FillEntry::Live(f)) = self.fills.get(i) else {
                    return Err(format!("lease {li}: invalid fill {id}"));
                };
                ensure!(seen.insert(id), "lease {li}: repeated fill {id}");
                holders[i] += 1;
                ensure!(
                    f.key.kind == load.kind
                        && f.key.pool == l.workspace
                        && Some(f.dst) == self.slot_num(load.dst)
                        && load.page < l.admitted,
                    "lease {li}: load does not match fill {id}"
                );
                if f.ticket != NONE {
                    ensure!(
                        load.ticket == self.ticket_id(f.ticket),
                        "lease {li}: wrong ticket for fill {id}"
                    );
                }
                let k = usize::from(load.kind.0);
                let dst = if self.ordinal[k] == u16::MAX {
                    l.boundary
                        .iter()
                        .find(|(kind, _)| *kind == load.kind)
                        .map(|(_, s)| *s)
                } else {
                    l.tables[usize::from(self.ordinal[k])]
                        .get(load.page as usize)
                        .copied()
                };
                ensure!(
                    dst == Some(load.dst),
                    "lease {li}: fill {id} target is absent from the page table"
                );
                if !l.broken && f.state == FillState::Done {
                    let e = self.entry(f.dst);
                    ensure!(
                        matches!(e.state(), Slot::Holds { page, .. }
                        if self.pages[page as usize].key() == f.key.page && e.pool() == f.key.pool),
                        "lease {li}: successful fill {id} has no readable copy"
                    );
                }
            }
        }
        let mut tickets = vec![NONE; self.fills.len()];
        for (t, rec) in self.tickets.iter().enumerate().filter(|(_, rec)| rec.live) {
            ensure!(
                (rec.kind == TicketKind::Load) != rec.fills.is_empty(),
                "ticket {t}: invalid load entries"
            );
            for item in &rec.fills {
                let id = item.id;
                let i = id as usize;
                let Some(FillEntry::Live(f)) = self.fills.get(i) else {
                    return Err(format!("ticket {t}: invalid fill {id}"));
                };
                ensure!(
                    tickets[i] == NONE
                        && f.key.pool == rec.to
                        && (item.page as usize) < self.pages.len(),
                    "ticket {t}: invalid ownership of fill {id}"
                );
                tickets[i] = t as u32;
            }
        }
        let mut loading = 0;
        let mut checked = vec![false; self.fills.len()];
        for (i, entry) in self.fills.iter().enumerate() {
            let FillEntry::Live(f) = entry else {
                continue;
            };
            checked[i] = true;
            ensure!(
                f.holders == holders[i] && f.ticket == tickets[i],
                "fill {i}: wrong holders or ticket"
            );
            ensure!(f.holders > 0 || f.ticket != NONE, "fill {i}: no references");
            let dst = self
                .checked_entry(f.dst)
                .ok_or_else(|| format!("fill {i}: invalid slot"))?;
            ensure!(
                f.key.kind == self.kind_of(f.dst),
                "fill {i}: wrong slot kind"
            );
            match f.state {
                FillState::Loading => {
                    loading += 1;
                    ensure!(
                        f.ticket != NONE
                            && dst.state() == Slot::Fill(i as u32)
                            && self.find_loading(f.key) == Some(i as u32),
                        "fill {i}: invalid loading state"
                    );
                }
                FillState::Failed => {
                    ensure!(
                        dst.state() == Slot::Dead || dst.state() == Slot::Fill(i as u32),
                        "failed fill {i}: target returned before its holders released"
                    );
                    ensure!(
                        self.find_loading(f.key) != Some(i as u32),
                        "failed fill {i}: still available to new waiters"
                    );
                }
                FillState::Done => {
                    ensure!(f.ticket == NONE, "finished fill {i} still has a ticket")
                }
            }
        }
        ensure!(
            loading == self.loading.len(),
            "loading index has extra fill entries"
        );
        let mut free = self.free_fill;
        while free != NONE {
            let i = free as usize;
            let Some(FillEntry::Free(next)) = self.fills.get(i) else {
                return Err(format!("invalid free fill link {i}"));
            };
            ensure!(!checked[i], "fill free list repeats {i}");
            checked[i] = true;
            free = *next;
        }
        ensure!(checked.into_iter().all(|seen| seen), "orphan fill record");
        Ok(())
    }

    fn check_tree(&self) -> Result<(), String> {
        let mut covered = 0u32;
        let mut count = 0u32;
        let mut stack = vec![ROOT];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n as usize];
            ensure!(node.live, "node {n} reachable but free");
            let end_depth = self.end_depth(n);
            for (key, c) in node.children.entries() {
                let child = &self.nodes[c as usize];
                ensure!(child.live && child.parent == n, "node {c}: wrong parent");
                ensure!(self.first_key(c) == key, "node {c}: child key mismatch");
                ensure!(
                    child.start == end_depth,
                    "node {c}: start {} vs {end_depth}",
                    child.start
                );
                ensure!(
                    self.pages[child.first as usize].prev == node.end,
                    "node {c}: first page does not follow the parent"
                );
                ensure!(
                    n == ROOT || child.pins <= node.pins,
                    "node {c}: more pins than its parent"
                );
                stack.push(c);
            }
            if n == ROOT {
                continue;
            }
            count += 1;
            match node.children.len() {
                0 => ensure!(!node.pending, "leaf {n} marked pending"),
                1 => {
                    let c = node.children.first().expect("one child");
                    ensure!(
                        node.pending && node.pins > self.nodes[c as usize].pins,
                        "node {n} has one child and may merge"
                    );
                }
                _ => ensure!(!node.pending, "fork {n} marked pending"),
            }
            // Walk the segment from its end.
            let end = &self.pages[node.end as usize];
            ensure!(end.end_of() == n, "node {n}: end page not marked");
            let mut pg = node.end;
            let mut len = 0;
            loop {
                let page = &self.pages[pg as usize];
                ensure!(
                    page.depth > node.start,
                    "node {n}: segment overruns its start"
                );
                len += 1;
                if pg == node.first {
                    ensure!(page.depth == node.start + 1, "node {n}: first page depth");
                    break;
                }
                let prev = page.prev;
                ensure!(prev != NONE, "node {n}: segment ends before its first page");
                let pp = &self.pages[prev as usize];
                ensure!(pp.next() == pg, "node {n}: next link broken at page {prev}");
                pg = prev;
            }
            covered += len;
        }
        ensure!(
            count == self.nodes.count,
            "node count {} vs {count}",
            self.nodes.count
        );
        ensure!(
            covered == self.page_count,
            "segments cover {covered} of {} pages",
            self.page_count
        );
        Ok(())
    }

    fn check_leases(&self) -> Result<(), String> {
        self.check_lease_nodes(0..self.nodes.len())
    }

    pub(super) fn check_lease_nodes(
        &self,
        nodes: impl Iterator<Item = usize> + Clone,
    ) -> Result<(), String> {
        let mut pins: HashMap<u32, u32> = HashMap::new();
        let mut stops = vec![false; self.leases.len()];
        let mut pin_stops = vec![false; self.pins.len()];
        for n in nodes.clone() {
            let node = &self.nodes[n];
            if !node.live {
                continue;
            }
            let mut li = node.stop;
            let mut prev = NONE;
            while li != NONE {
                let i = li as usize;
                let l = self
                    .leases
                    .get(i)
                    .ok_or_else(|| format!("node {n}: unknown lease {li}"))?;
                ensure!(!stops[i], "lease {li} appears twice in stop chains");
                ensure!(
                    l.live && !l.broken && l.node == n as u32,
                    "node {n}: invalid stopping lease {li}"
                );
                ensure!(l.stop_prev == prev, "lease {li}: broken stop back-link");
                stops[i] = true;
                prev = li;
                li = l.stop_next;
            }
            let mut pi = node.pin_stop;
            let mut prev_pin = NONE;
            while pi != NONE {
                let i = pi as usize;
                let p = self
                    .pins
                    .get(i)
                    .ok_or_else(|| format!("node {n}: unknown pin {pi}"))?;
                ensure!(!pin_stops[i], "pin {pi} appears twice in pin_stop chains");
                ensure!(
                    p.live && !p.broken && p.node == n as u32,
                    "node {n}: invalid stopping pin {pi}"
                );
                ensure!(
                    p.stop_prev == prev_pin,
                    "pin {pi}: broken pin_stop back-link"
                );
                pin_stops[i] = true;
                prev_pin = pi;
                pi = p.stop_next;
            }
        }
        for (li, l) in self.leases.iter().enumerate() {
            if !l.live {
                continue;
            }
            for t in &l.tables {
                ensure!(
                    !t.contains(&NO_SLOT),
                    "lease {li}: unfilled page-table entry"
                );
            }
            if l.broken {
                ensure!(
                    l.stop_prev == NONE && l.stop_next == NONE,
                    "broken lease {li}: stop links retained"
                );
                continue;
            }
            ensure!(stops[li], "lease {li}: missing from stop chain");
            ensure!(self.nodes[l.node as usize].live, "lease {li}: node freed");
            if l.depth == 0 {
                ensure!(
                    l.cur == NONE && l.node == ROOT,
                    "lease {li}: invalid root stop"
                );
            } else {
                let cur = &self.pages[l.cur as usize];
                ensure!(
                    self.nodes[l.node as usize].start < l.depth
                        && l.depth <= self.end_depth(l.node),
                    "lease {li}: depth outside recorded node"
                );
                ensure!(
                    cur.depth == l.depth && self.node_of_page(l.cur) == l.node,
                    "lease {li}: invalid current page"
                );
            }
            let mut n = l.node;
            while n != ROOT {
                *pins.entry(n).or_default() += 1;
                let parent = self.nodes[n as usize].parent;
                ensure!(
                    self.nodes[parent as usize].start < self.nodes[n as usize].start
                        || parent == ROOT,
                    "invalid pin ancestor"
                );
                n = parent;
            }
        }
        for (pi, p) in self.pins.iter().enumerate() {
            if !p.live {
                continue;
            }
            if p.broken {
                ensure!(
                    p.stop_prev == NONE && p.stop_next == NONE,
                    "broken pin {pi}: pin_stop links retained"
                );
                continue;
            }
            ensure!(pin_stops[pi], "pin {pi}: missing from pin_stop chain");
            ensure!(
                p.node != ROOT && self.nodes[p.node as usize].live,
                "pin {pi}: node freed or root"
            );
            ensure!(
                self.nodes[p.node as usize].start < p.depth && p.depth <= self.end_depth(p.node),
                "pin {pi}: depth outside recorded node"
            );
            let mut n = p.node;
            while n != ROOT {
                *pins.entry(n).or_default() += 1;
                let parent = self.nodes[n as usize].parent;
                ensure!(
                    self.nodes[parent as usize].start < self.nodes[n as usize].start
                        || parent == ROOT,
                    "invalid pin ancestor"
                );
                n = parent;
            }
        }
        for n in nodes {
            let node = &self.nodes[n];
            if !node.live || n as u32 == ROOT {
                continue;
            }
            let want = pins.get(&(n as u32)).copied().unwrap_or(0);
            ensure!(
                node.pins == want,
                "node {n}: {} pins, {want} leases+pins",
                node.pins
            );
        }
        Ok(())
    }

    fn check_chains(&self) -> Result<(), String> {
        let mut accounted = vec![false; self.members.len()];
        let mut free = self.free_member;
        while free != NONE {
            let m = &self.members[free as usize];
            ensure!(
                m.node == NONE && !accounted[free as usize],
                "invalid free member {free}"
            );
            accounted[free as usize] = true;
            free = m.links.next;
        }
        let mut pos: HashMap<(u32, u32), u32> = HashMap::new();
        for (p, pool) in self.pools.iter().enumerate() {
            let p = p as u32;
            if pool.reclaim_cursor != NONE {
                let m = &self.members[pool.reclaim_cursor as usize];
                ensure!(
                    m.pool == p
                        && m.node != NONE
                        && (m.state == MemberState::Chain
                            || (pool.next != NONE && m.state == MemberState::Parked)),
                    "pool {p}: invalid reclaim cursor"
                );
            }
            for (list, state, offset) in [
                (pool.chain, MemberState::Chain, 0),
                (pool.parked, MemberState::Parked, pool.chain.len),
            ] {
                let mut id = list.head;
                let mut prev = NONE;
                let mut i = 0;
                while id != NONE {
                    let m = &self.members[id as usize];
                    let n = m.node;
                    let node = self
                        .nodes
                        .get(n as usize)
                        .filter(|node| node.live && n != ROOT)
                        .ok_or_else(|| format!("pool {p}: invalid node {n} on {state:?}"))?;
                    ensure!(
                        m.pool == p && node.members.contains(&id),
                        "pool {p}: wrong membership {id}"
                    );
                    ensure!(m.state == state, "pool {p}: node {n} on the wrong chain");
                    ensure!(m.links.prev == prev, "pool {p}: back link of node {n}");
                    ensure!(
                        pos.insert((p, n), offset + i).is_none(),
                        "pool {p}: node {n} twice"
                    );
                    prev = id;
                    id = m.links.next;
                    i += 1;
                    ensure!(
                        i <= list.len,
                        "pool {p}: {state:?} chain longer than {}",
                        list.len
                    );
                }
                ensure!(list.tail == prev, "pool {p}: {state:?} tail");
                ensure!(
                    i == list.len,
                    "pool {p}: {state:?} length {} vs {i}",
                    list.len
                );
            }
        }
        for (n, node) in self.nodes.iter().enumerate() {
            let n = n as u32;
            if !node.live || n == ROOT {
                continue;
            }
            let mut pools = HashSet::new();
            for &id in &node.members {
                let m = &self.members[id as usize];
                ensure!(
                    m.node == n && !accounted[id as usize],
                    "invalid or duplicate member {id}"
                );
                accounted[id as usize] = true;
                ensure!(pools.insert(m.pool), "node {n}: pool {} twice", m.pool);
                ensure!(
                    (m.state != MemberState::Off) == (node.pins == 0),
                    "node {n}: linked in pool {} with {} pins",
                    m.pool,
                    node.pins
                );
                if m.state != MemberState::Off {
                    let Some(&position) = pos.get(&(m.pool, n)) else {
                        return Err(format!("node {n}: linked but not on chain"));
                    };
                    let pool = &self.pools[m.pool as usize];
                    if pool.next == NONE && m.state == MemberState::Parked {
                        ensure!(
                            node.children.len() > 0,
                            "last pool {}: parked leaf {n}",
                            m.pool
                        );
                        continue;
                    }
                    // A last pool orders only its active chain; other pools
                    // order both chains together, with parked nodes older.
                    let limit = if pool.next == NONE {
                        pool.chain.len
                    } else {
                        u32::MAX
                    };
                    let mut a = node.parent;
                    while a != ROOT {
                        if let Some(&pa) = pos.get(&(m.pool, a))
                            && pa < limit
                        {
                            ensure!(
                                pa < position,
                                "pool {}: ancestor {a} behind node {n}",
                                m.pool
                            );
                        }
                        a = self.nodes[a as usize].parent;
                    }
                }
            }
            // Every stationary cache owner needs a pool membership.
            let mut pg = node.end;
            while pg != NONE && self.pages[pg as usize].depth > node.start {
                for s in self.copies(pg) {
                    let e = self.entry(s);
                    if (e.is_owner() || self.backups.contains(&s)) && e.stationary_copy() {
                        ensure!(
                            self.member(n, e.pool()).is_some(),
                            "node {n}: copy {s:?} in pool {} without membership",
                            e.pool()
                        );
                    }
                }
                pg = self.pages[pg as usize].prev;
            }
        }
        ensure!(
            accounted.into_iter().all(|found| found),
            "unreachable pool member"
        );
        Ok(())
    }
}
