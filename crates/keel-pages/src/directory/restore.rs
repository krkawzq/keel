//! Rebuilds a quiescent directory from reports of persisted replicas.

use std::cmp::Reverse;

use hashbrown::HashTable;

use super::{Directory, FREE, MemberState, NONE, PoolClass, ROOT};
use crate::{KindId, PageKey, PoolId, SlotId};

/// One persisted component reported by the owner of a physical slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Restored {
    /// Where the component already resides.
    pub slot: SlotId,
    /// Verified immutable byte range for a variable component.
    pub span: Option<crate::pool::Span>,
    /// Key of its page.
    pub key: PageKey,
    /// Key of the preceding page, or None at the start of a prefix.
    pub prev: Option<PageKey>,
    /// Component kind, which must agree with the region.
    pub kind: KindId,
    /// Persistent pool to charge. With None, choose the first eligible pool
    /// with quota left in this region.
    pub pool: Option<PoolId>,
    /// Optional last-use timestamp. Larger values are more recent.
    pub stamp: Option<u64>,
}

/// Outcome of a [Directory::restore] call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RestoreReport {
    /// Registered pages.
    pub pages: u32,
    /// Registered replicas of those pages.
    pub copies: u32,
    /// Reports rejected during validation, saturated at u32::MAX.
    pub rejected: u32,
    /// Pages whose accepted reports could not form a complete prefix.
    pub orphaned_pages: u32,
    /// Accepted replicas of those orphaned pages, returned to free space.
    pub orphaned_copies: u32,
}

/// A directory that cannot accept a restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RestoreError {
    /// Restore requires a directory with no pages or live allocations.
    #[error("directory must be empty to restore")]
    NotEmpty,
}

struct ReportedPage {
    first_report: usize,
    kinds: u64,
    copies: u32,
    child: u32,
    sibling: u32,
}

struct ReportedCopy {
    slot: u32,
    pool: u32,
    quota: u32,
    next: u32,
    stamp: u64,
}

struct Reports<'a> {
    entries: &'a [Restored],
    by_key: HashTable<u32>,
    pages: Vec<ReportedPage>,
    copies: Vec<ReportedCopy>,
}

impl Reports<'_> {
    fn lookup(&self, key: PageKey) -> Option<u32> {
        self.by_key
            .find(key.hash64(), |&id| {
                self.entries[self.pages[id as usize].first_report].key == key
            })
            .copied()
    }

    /// Build adjacency only for pages with all required kinds. Starting at the
    /// roots will visit exactly the complete prefixes, excluding cycles.
    fn roots(&mut self, every: u64) -> u32 {
        let mut root = NONE;
        for i in 0..self.pages.len() {
            let pg = &self.pages[i];
            if pg.kinds & every != every {
                continue;
            }
            let head = match self.entries[pg.first_report].prev {
                None => &mut root,
                Some(key) => {
                    let Some(p) = self.lookup(key) else {
                        continue;
                    };
                    &mut self.pages[p as usize].child
                }
            };
            let sibling = std::mem::replace(head, i as u32);
            self.pages[i].sibling = sibling;
        }
        root
    }
}

#[derive(Default, Clone)]
struct RegionRestore {
    /// First share that might still have persistent quota. Reservations only
    /// grow during validation, so each ineligible share can be skipped once.
    first_share: usize,
    restored_end: u32,
}

struct Age {
    pool: u32,
    node: u32,
    preorder: u32,
    stamp: u64,
}

enum Visit {
    Segment { first: u32, parent: u32 },
    End(u32),
}

impl Directory {
    /// Restores reported persistent replicas into an already configured directory.
    ///
    /// Validation runs in input order. A slot, a page/kind pair and a key's predecessor are
    /// committed by their first accepted report. A report must match a live
    /// region and kind, and fit a persistent pool's quota there. If no pool is
    /// specified, the eligible pool with the lowest ID is used.
    ///
    /// A page survives only if its entire predecessor chain reaches a root and
    /// each page on that chain has all configured EveryPage kinds. Orphaned
    /// reports free their reservations after validation. Each pool starts with
    /// its most recent segments first, with ancestors ahead of descendants.
    ///
    /// Returns [RestoreError::NotEmpty] without changes if any page, lease, pin,
    /// ticket or allocated slot is still live, or any extent is closed.
    pub fn restore(&mut self, entries: &[Restored]) -> Result<RestoreReport, RestoreError> {
        if self.regions.iter().any(|r| !r.closed.is_empty())
            || self.page_count != 0
            || !self.quiescent()
            || self
                .pools
                .iter()
                .flat_map(|p| &p.quotas)
                .any(|q| q.used != 0)
        {
            return Err(RestoreError::NotEmpty);
        }

        let mut report = RestoreReport::default();
        let mut regions = vec![RegionRestore::default(); self.regions.len()];
        let mut reports = Reports {
            entries,
            by_key: HashTable::new(),
            pages: Vec::new(),
            copies: Vec::new(),
        };
        for i in 0..entries.len() {
            if !self.accept_report(i, &mut reports, &mut regions) {
                report.rejected = report.rejected.saturating_add(1);
            }
        }

        let roots = reports.roots(self.every_mask);
        reports.by_key = HashTable::new();
        self.restore_tree(&reports, roots, &mut regions);
        report.pages = self.page_count;
        report.orphaned_pages = reports.pages.len() as u32 - report.pages;
        for copy in reports.copies {
            if self.entry(copy.slot).tag() == FREE {
                self.entry_mut(copy.slot).b = NONE;
                self.release_bytes(copy.slot, copy.pool, self.region_of(copy.slot));
                self.pools[copy.pool as usize].quotas[copy.quota as usize].used -= 1;
                report.orphaned_copies += 1;
            } else {
                report.copies += 1;
            }
        }

        for (r, restored) in self.regions.iter_mut().zip(regions) {
            if restored.restored_end == 0 {
                continue;
            }
            // Link holes in ascending physical order before resuming the fresh
            // cursor. Both allocation paths must skip every restored replica.
            r.slots.fresh = r.slots.fresh.max(restored.restored_end);
            r.slots.free_head = NONE;
            for s in (r.base..r.base + r.slots.fresh).rev() {
                let e = &mut self.objects.entries[s as usize];
                if e.tag() == FREE {
                    *e = super::SlotEntry {
                        a: r.slots.free_head,
                        ..super::SlotEntry::FREE
                    };
                    r.slots.free_head = s;
                }
            }
        }
        Ok(report)
    }

    fn accept_report(
        &mut self,
        i: usize,
        reports: &mut Reports<'_>,
        regions: &mut [RegionRestore],
    ) -> bool {
        let e = &reports.entries[i];
        let Some(slot) = self.slot_num(e.slot) else {
            return false;
        };
        let region_id = e.slot.region().0 as usize;
        let region = &self.regions[region_id];
        if region.failed
            || region.kind != e.kind
            || self.kinds[e.kind.0 as usize] == crate::Coverage::Request
            || self.entry(slot).b != NONE
        {
            return false;
        }
        let charge = match (&region.arena, e.span) {
            (None, None) => 0,
            (Some(arena), Some(span)) => {
                let Some(bytes) = arena.charge(span.capacity) else {
                    return false;
                };
                bytes
            }
            _ => return false,
        };
        let Some((pool, quota)) = self.restore_share(
            region_id,
            e.pool,
            &mut regions[region_id].first_share,
            charge,
        ) else {
            return false;
        };
        let existing = reports.lookup(e.key);
        if let Some(id) = existing
            && (reports.entries[reports.pages[id as usize].first_report].prev != e.prev
                || reports.pages[id as usize].kinds & (1 << e.kind.0) != 0)
        {
            return false;
        }
        if let Some(span) = e.span {
            let arena = self.regions[region_id]
                .arena
                .as_mut()
                .expect("validated arena");
            if arena.restore(e.slot.index(), span).is_none() {
                return false;
            }
            self.pools[pool as usize].quotas[quota as usize].bytes += charge;
        }
        let id = if let Some(id) = existing {
            id
        } else {
            let id = reports.pages.len() as u32;
            reports.pages.push(ReportedPage {
                first_report: i,
                kinds: 0,
                copies: NONE,
                child: NONE,
                sibling: NONE,
            });
            let pages = &reports.pages;
            let entries = reports.entries;
            reports.by_key.insert_unique(e.key.hash64(), id, |&id| {
                entries[pages[id as usize].first_report].key.hash64()
            });
            id
        };
        self.pools[pool as usize].quotas[quota as usize].used += 1;
        // This word is unused on free slots. Mark a claimed slot without
        // disturbing its link in the existing free list.
        self.entry_mut(slot).b = 0;
        let pg = &mut reports.pages[id as usize];
        pg.kinds |= 1 << e.kind.0;
        let next = std::mem::replace(&mut pg.copies, reports.copies.len() as u32);
        reports.copies.push(ReportedCopy {
            slot,
            pool,
            quota,
            next,
            stamp: e.stamp.unwrap_or(0),
        });
        true
    }

    fn restore_share(
        &self,
        region: usize,
        pool: Option<PoolId>,
        first_share: &mut usize,
        charge: u64,
    ) -> Option<(u32, u32)> {
        let shares = &self.regions[region].shares;
        let eligible = |(p, q): (u32, u32)| {
            let p = &self.pools[p as usize];
            let q = &p.quotas[q as usize];
            p.class == PoolClass::Persistent && q.used < q.quota && q.byte_limit - q.bytes >= charge
        };
        if let Some(pool) = pool {
            let i = shares.binary_search_by_key(&pool.0, |&(p, _)| p).ok()?;
            return eligible(shares[i]).then_some(shares[i]);
        }
        if charge > 0 {
            // A smaller subsequent report may still fit in an earlier share.
            return shares.iter().copied().find(|&s| eligible(s));
        }
        while let Some(&share) = shares.get(*first_share) {
            if eligible(share) {
                return Some(share);
            }
            *first_share += 1;
        }
        None
    }

    fn restore_tree(&mut self, reports: &Reports<'_>, roots: u32, regions: &mut [RegionRestore]) {
        if roots == NONE {
            return;
        }
        let restored_at = self.eviction_tick().unwrap_or_default();
        let mut stack = vec![Visit::Segment {
            first: roots,
            parent: ROOT,
        }];
        let mut subtree_end = Vec::new();
        let mut ages = Vec::new();
        let mut segment_ages = Vec::new();
        while let Some(visit) = stack.pop() {
            let (first, parent) = match visit {
                Visit::End(order) => {
                    subtree_end[order as usize] = subtree_end.len() as u32;
                    continue;
                }
                Visit::Segment { first, parent } => (first, parent),
            };
            let sibling = reports.pages[first as usize].sibling;
            if sibling != NONE {
                stack.push(Visit::Segment {
                    first: sibling,
                    parent,
                });
            }
            let (first_page, end, child) =
                self.restore_segment(reports, first, parent, regions, &mut segment_ages);
            let n = self.new_node(parent, first_page, end, self.end_depth(parent));
            self.nodes[n as usize].last_used = restored_at;
            let key = self.first_key(n);
            self.nodes[parent as usize].children.insert(key, n);
            self.pages[end as usize].set_end(n);
            let preorder = subtree_end.len() as u32;
            subtree_end.push(0);
            stack.push(Visit::End(preorder));
            if child != NONE {
                stack.push(Visit::Segment {
                    first: child,
                    parent: n,
                });
            }

            segment_ages.sort_unstable_by_key(|&(pool, _)| pool);
            for group in segment_ages.chunk_by(|a, b| a.0 == b.0) {
                ages.push(Age {
                    pool: group[0].0,
                    node: n,
                    preorder,
                    stamp: group.iter().map(|&(_, stamp)| stamp).max().unwrap(),
                });
            }
            segment_ages.clear();
        }
        self.restore_chains(&mut ages, &subtree_end);
    }

    fn restore_segment(
        &mut self,
        reports: &Reports<'_>,
        mut page: u32,
        parent: u32,
        regions: &mut [RegionRestore],
        ages: &mut Vec<(u32, u64)>,
    ) -> (u32, u32, u32) {
        let mut prev = self.nodes[parent as usize].end;
        let mut depth = self.end_depth(parent);
        let mut first = NONE;
        loop {
            let pg = &reports.pages[page as usize];
            let key = reports.entries[pg.first_report].key;
            depth += 1;
            let p = self.new_page(key, prev, depth);
            if first == NONE {
                first = p;
            } else {
                self.pages[prev as usize].set_next(p);
            }
            let mut copy = pg.copies;
            while copy != NONE {
                let c = &reports.copies[copy as usize];
                let slot = c.slot;
                let region = self.region_of(slot) as usize;
                let end = slot - self.regions[region].base + 1;
                regions[region].restored_end = regions[region].restored_end.max(end);
                self.entry_mut(slot).set_pool(c.pool);
                self.attach(p, slot);
                ages.push((c.pool, c.stamp));
                copy = c.next;
            }
            if pg.child == NONE || reports.pages[pg.child as usize].sibling != NONE {
                return (first, p, pg.child);
            }
            prev = p;
            page = pg.child;
        }
    }

    fn restore_chains(&mut self, ages: &mut [Age], subtree_end: &[u32]) {
        ages.sort_unstable_by_key(|a| (a.pool, a.preorder));
        let mut descendants: Vec<usize> = Vec::new();
        for pool in ages.chunk_by_mut(|a, b| a.pool == b.pool) {
            // In reverse preorder a stack entry already includes its subtree's
            // maximum. Intervals span intermediate nodes without membership.
            for i in (0..pool.len()).rev() {
                let end = subtree_end[pool[i].preorder as usize];
                while let Some(&j) = descendants.last() {
                    if pool[j].preorder >= end {
                        break;
                    }
                    pool[i].stamp = pool[i].stamp.max(pool[j].stamp);
                    descendants.pop();
                }
                descendants.push(i);
            }
            descendants.clear();
        }

        ages.sort_unstable_by_key(|a| {
            (
                a.pool,
                Reverse(a.stamp),
                self.nodes[a.node as usize].start,
                self.first_key(a.node),
            )
        });
        for pool in ages.chunk_by(|a, b| a.pool == b.pool) {
            let p = pool[0].pool;
            for a in pool {
                let id = self.add_member(a.node, p);
                self.link_member(id, MemberState::Chain, false);
            }
        }
    }
}

#[cfg(test)]
mod tests;
