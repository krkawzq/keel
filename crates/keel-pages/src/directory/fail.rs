//! Repair after a region is lost.

use std::collections::{HashMap, HashSet};

use super::{Directory, NONE, ROOT, Slot, SlotEntry};
use crate::{PageKey, RegionId};

/// What a [`Directory::fail_region`] removed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Failed {
    /// Copies of pages that were in the region.
    pub copies_lost: u32,
    /// Pages unregistered: those that lost the last copy of an `EveryPage`
    /// kind, and every page after them.
    pub pages_removed: u32,
    /// Leases that can no longer seal.
    pub leases_broken: u32,
}

impl Directory {
    /// Failure detaches all page copies, backups and pool charges and marks
    /// the entire range dead. Completion paths can still dereference it.
    /// Broken leases retain their grants until release, and even a healthy
    /// lease can retain a raw reader of an optional boundary it sealed.
    pub(super) fn region_quiescent(&self, region: RegionId) -> bool {
        !self.region_in_use(region)
            && !self.leases.iter().any(|l| {
                l.live
                    && (l.uses_region(region)
                        || l.sealed_boundary
                            .iter()
                            .any(|&s| self.region_of(s) == region.0))
            })
    }

    /// Marks a region as lost and detaches its copies. Its descriptors stay
    /// dead while outstanding leases, tickets or readers can access them.
    /// Pages left without an `EveryPage` kind are unregistered along with
    /// their descendants. Leases using the region or a removed path break.
    /// Costs time proportional to the region, the removed part and live leases.
    pub fn fail_region(&mut self, region: RegionId) -> Failed {
        let mut out = Failed::default();
        let r = region.0;
        if self.regions.get(r as usize).is_none_or(|reg| reg.failed) {
            return out;
        }
        self.invalidate_checkpoint_region(region);
        self.bump_mutation();
        let reg = &mut self.regions[r as usize];
        if !reg.closed.is_empty() {
            if reg.extent_in_use() {
                self.draining_extents -= 1;
            }
            reg.closed = 0..0;
            reg.withheld = 0;
        }
        reg.failed = true;
        reg.resident_path = Vec::new();
        reg.slots.free_head = NONE;
        reg.slots.fresh = reg.len;

        reg.arena = None;
        for &(pool, q) in &reg.shares {
            let q = &mut self.pools[pool as usize].quotas[q as usize];
            q.bytes = 0;
            q.evac_bytes = 0;
        }
        let mut hit_pages = Vec::new();
        let mut inherited = HashMap::new();
        for s in reg.base..reg.base + reg.len {
            let e = *self.entry(s);
            match e.state() {
                Slot::Free | Slot::Dead => {}
                Slot::Lease(_) | Slot::Ticket(_) | Slot::Retired => {
                    self.quota_mut(e.pool(), r).used -= 1;
                }
                Slot::Fill(id) => {
                    self.invalidate_fill(id);
                    self.quota_mut(e.pool(), r).used -= 1;
                }
                Slot::Holds { page, moving } => {
                    let quota = self.quota_mut(e.pool(), r);
                    if moving {
                        quota.evac -= 1;
                    }
                    quota.used -= 1;
                    if let Some(pool) = self.detach(page, s) {
                        inherited.insert(page, pool);
                    }
                    hit_pages.push(page);
                    out.copies_lost += 1;
                }
            }
            *self.entry_mut(s) = SlotEntry::DEAD;
        }

        // Tickets and leases retain slot IDs, never quota offsets. Once all
        // slots are dead, unlink the quota so allocation scans only live
        // regions. Preserve placement order and repair reverse offsets.
        for (pool, index) in std::mem::take(&mut self.regions[r as usize].shares) {
            let quotas = &mut self.pools[pool as usize].quotas;
            let removed = quotas.remove(index as usize);
            debug_assert_eq!((removed.region, removed.used, removed.evac), (r, 0, 0));
            for (i, q) in quotas.iter().enumerate().skip(index as usize) {
                let shares = &mut self.regions[q.region as usize].shares;
                let (_, offset) = shares
                    .iter_mut()
                    .find(|(p, _)| *p == pool)
                    .expect("each pool quota has a reverse region share");
                *offset = i as u32;
            }
        }

        // A pool may have left the eviction chain while it contained
        // only DMA readers. Walk each affected segment at most once.
        for &page in &hit_pages {
            if !inherited.contains_key(&page) {
                continue;
            }
            let node = self.node_of_page(page);
            let mut pg = self.nodes[node as usize].first;
            while pg != NONE {
                if let Some(pool) = inherited.remove(&pg) {
                    self.ensure_resident(node, pool);
                }
                pg = self.pages[pg as usize].next();
            }
        }

        // Pages that lost an `EveryPage` kind, shallowest first.
        let mut lost: Vec<(u32, u32, PageKey)> = hit_pages
            .into_iter()
            .filter(|&p| self.page_kinds(p) & self.every_mask != self.every_mask)
            .map(|p| {
                (
                    self.pages[p as usize].depth,
                    p,
                    self.pages[p as usize].key(),
                )
            })
            .collect();
        lost.sort_unstable();
        lost.dedup();

        // Shallowest cut depth per node, to find leases running through a cut.
        let mut cut: HashMap<u32, u32> = HashMap::new();
        if self.leases.len() != self.free_lease.len() || self.pins.len() != self.free_pin.len() {
            // Each lost page removes the rest of its segment. Walk that suffix
            // only once, starting at its shallowest loss.
            let mut pending: HashSet<_> = lost.iter().map(|&(_, p, _)| p).collect();
            for &(depth, p, _) in &lost {
                if !pending.remove(&p) {
                    continue;
                }
                let mut page = &self.pages[p as usize];
                while page.next() != NONE {
                    pending.remove(&page.next());
                    page = &self.pages[page.next() as usize];
                }
                cut.insert(page.end_of(), depth);
            }
        }
        // Decide every lease and prefix pin before breaking any: breaking merges nodes.
        let mut broken = Vec::new();
        for li in 0..self.leases.len() as u32 {
            let l = &self.leases[li as usize];
            if !l.live || l.broken {
                continue;
            }
            let uses_region = l.uses_region(region);
            let mut through_cut = false;
            let mut n = l.node;
            while !uses_region && n != ROOT {
                if cut.get(&n).is_some_and(|&d| d <= l.depth) {
                    through_cut = true;
                    break;
                }
                n = self.nodes[n as usize].parent;
            }
            if uses_region || through_cut {
                broken.push(li);
            }
        }
        let mut broken_pins = Vec::new();
        for pi in 0..self.pins.len() as u32 {
            let p = &self.pins[pi as usize];
            if !p.live || p.broken {
                continue;
            }
            let mut through_cut = false;
            let mut n = p.node;
            while n != ROOT {
                if cut.get(&n).is_some_and(|&d| d <= p.depth) {
                    through_cut = true;
                    break;
                }
                n = self.nodes[n as usize].parent;
            }
            if through_cut {
                broken_pins.push(pi);
            }
        }
        for li in broken {
            self.break_lease(li);
            out.leases_broken += 1;
        }
        for pi in broken_pins {
            self.break_pin(pi);
        }

        for (_, p, key) in lost {
            if !self.page_live(p, key) {
                continue;
            }
            let n = self.node_of_page(p);
            if self.nodes[n as usize].first == p {
                let parent = self.nodes[n as usize].parent;
                let first = self.first_key(n);
                out.pages_removed += self.delete_subtree(n);
                self.nodes[parent as usize].children.remove(first);
                self.after_child_removed(parent);
            } else {
                out.pages_removed += self.truncate(n, p);
            }
        }
        if keel_observability::enabled() {
            keel_observability::count("kv_region_failures_total", 1);
            keel_observability::count("kv_lost_copies_total", out.copies_lost as u64);
            keel_observability::count("kv_broken_leases_total", out.leases_broken as u64);
            let event = keel_observability::Event::new("pages", "kv.region_lost")
                .num("region", region.0 as u64)
                .num("copies_lost", out.copies_lost as u64)
                .num("pages_removed", out.pages_removed as u64)
                .num("leases_broken", out.leases_broken as u64);
            if out.leases_broken > 0 || out.pages_removed > 0 {
                event.warn().emit();
            } else {
                event.emit();
            }
        }
        out
    }

    /// Deletes a node, its pages and all its descendants. The caller unlinks
    /// it from its parent.
    fn delete_subtree(&mut self, n: u32) -> u32 {
        let mut removed = 0;
        let mut stack = vec![n];
        while let Some(x) = stack.pop() {
            debug_assert_eq!(self.nodes[x as usize].pins, 0);
            stack.extend(self.nodes[x as usize].children.nodes());
            removed += self.delete_segment(x);
            self.free_node(x);
        }
        removed
    }

    /// Cuts node `n` just before page `p`: `p` and the rest of the segment go,
    /// with every descendant, and `n` becomes a leaf.
    fn truncate(&mut self, n: u32, p: u32) -> u32 {
        let mut removed = 0;
        for c in self.nodes[n as usize].children.nodes() {
            removed += self.delete_subtree(c);
        }
        self.nodes[n as usize].children = super::Children::new();
        self.nodes[n as usize].pending = false;
        let new_end = self.pages[p as usize].prev;
        let mut pg = self.nodes[n as usize].end;
        while pg != new_end {
            let prev = self.pages[pg as usize].prev;
            self.delete_page(pg);
            removed += 1;
            pg = prev;
        }
        self.nodes[n as usize].end = new_end;
        self.pages[new_end as usize].set_end(n);
        self.unpark_leaf(n);
        removed
    }
}
