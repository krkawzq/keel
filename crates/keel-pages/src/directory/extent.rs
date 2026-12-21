//! Fixed page extents share the region's physical reader counts and tickets.
//! Rebuilding the free list is confined to explicit mapping changes.
use super::*;

impl Region {
    /// Closed slots stay off the free list, so after the last release no
    /// allocation can enter this range until it is fenced and reopened.
    pub(super) fn extent_in_use(&self) -> bool {
        self.withheld != self.closed.end - self.closed.start
    }
}

impl Directory {
    pub fn mapping_generation(&self, region: RegionId) -> Option<u64> {
        self.regions
            .get(region.0 as usize)
            .filter(|r| !r.failed)
            .map(|r| r.mapping_generation)
    }

    pub fn extent_closed(&self, slot: SlotId) -> bool {
        self.regions
            .get(slot.region().0 as usize)
            .is_none_or(|r| r.failed || r.closed.contains(&slot.index()))
    }

    pub(super) fn excluded(&self, s: u32) -> bool {
        self.draining_extents != 0 && self.extent_closed(self.slot_id(s))
    }

    /// Preflight all kinds of a workspace before changing any mapping.
    pub fn exclusion_generation(&self, region: RegionId, range: Range<u32>) -> Option<u64> {
        let r = self.regions.get(region.0 as usize)?;
        if r.failed
            || r.arena.is_some()
            || r.shares.len() != 1
            || range.is_empty()
            || range.end > r.len
        {
            return None;
        }
        if !r.closed.is_empty() {
            return (r.closed == range).then_some(r.mapping_generation);
        }
        r.mapping_generation.checked_add(1)
    }

    /// One fixed, exclusively budgeted extent per region may drain at once.
    /// Cached data is evacuated by the normal placement and retention policy.
    pub fn exclude_extent(&mut self, region: RegionId, range: Range<u32>) -> Option<u64> {
        let generation = self.exclusion_generation(region, range.clone())?;
        let r = self.regions.get_mut(region.0 as usize)?;
        if !r.closed.is_empty() {
            return Some(generation);
        }
        r.mapping_generation = generation;
        r.closed = range;
        self.rebuild_extent(region);
        if self.regions[region.0 as usize].extent_in_use() {
            self.draining_extents += 1;
        }
        self.bump_mutation();
        self.mapping_generation(region)
    }

    /// Move only copies covered by this exclusion. The directory retains all
    /// source readers until the caller settles the returned transfer tickets.
    pub fn evacuate_extent(
        &mut self,
        generation: u64,
        mut req: Evacuate,
        out: &mut Vec<Move>,
    ) -> Option<Evacuated> {
        let r = self.regions.get(req.region.0 as usize)?;
        if r.failed || r.closed.is_empty() || r.mapping_generation != generation {
            return None;
        }
        let end = r.closed.end;
        req.cursor = req.cursor.clamp(r.closed.start, end);
        req.max_scan = req.max_scan.min(end - req.cursor);
        let mut result = self.evacuate_region(&req, out).ok()?;
        result.done_pass = result.next_cursor >= end;
        Some(result)
    }

    /// Reclaim a closed range without a downstream pool. Preserve unrelated
    /// branches and the valid part of a compressed prefix. Physical readers
    /// retain retired slots until their last ticket settles.
    pub fn discard_extent(
        &mut self,
        region: RegionId,
        generation: u64,
        cursor: u32,
        max_scan: u32,
        max_nodes: u32,
    ) -> Option<u32> {
        let r = self.regions.get(region.0 as usize)?;
        if r.failed || r.closed.is_empty() || r.mapping_generation != generation {
            return None;
        }
        let base = r.base;
        let range = r.closed.clone();
        let mut idx = cursor.clamp(range.start, range.end);
        let end = idx.saturating_add(max_scan).min(range.end);
        let mut budget = max_nodes;
        while idx < end && budget > 0 {
            let s = base + idx;
            idx += 1;
            let e = *self.entry(s);
            let Slot::Holds {
                page,
                moving: false,
            } = e.state()
            else {
                continue;
            };
            if self.pools[e.pool() as usize].next != NONE {
                return None;
            }
            if !e.is_owner() {
                self.discard_backup(page, s);
                continue;
            }
            budget -= 1;
            let node = self.node_of_page(page);
            let survivor = self.copies(page).find(|&other| {
                other != s
                    && self.kind_of(other) == self.kind_of(s)
                    && self.entry(other).stationary_copy()
                    && !self.excluded(other)
                    && !self.regions[self.region_of(other) as usize].draining
            });
            if let Some(other) = survivor {
                self.adopt_reader(page, s, other);
                self.place_member(node, self.entry(other).pool());
                continue;
            }
            if self.nodes[node as usize].pins != 0 {
                continue;
            }
            // Removing a child may merge its parent. Re-resolve the owner
            // from the physical slot after each such tree edit.
            let mut leaf = node;
            while let Some(child) = self.nodes[leaf as usize].children.first() {
                leaf = child;
            }
            if leaf != node {
                self.delete_leaf(leaf);
                idx -= 1;
            } else if page == self.nodes[node as usize].first {
                self.delete_leaf(node);
            } else {
                let keep = self.pages[page as usize].prev;
                let mut tail = self.nodes[node as usize].end;
                self.nodes[node as usize].end = keep;
                self.pages[keep as usize].set_end(node);
                while tail != keep {
                    let prev = self.pages[tail as usize].prev;
                    self.delete_page(tail);
                    tail = prev;
                }
            }
        }
        Some(if idx == range.end { 0 } else { idx })
    }

    pub fn extent_drained(&self, region: RegionId, generation: u64) -> bool {
        self.regions.get(region.0 as usize).is_some_and(|r| {
            !r.failed
                && r.mapping_generation == generation
                && !r.closed.is_empty()
                && !r.extent_in_use()
        })
    }

    /// Call only after the registration owner fences all old peer descriptors.
    pub fn include_extent(
        &mut self,
        region: RegionId,
        generation: u64,
        fenced: bool,
    ) -> Option<u64> {
        if !fenced || !self.extent_drained(region, generation) {
            return None;
        }
        let r = &mut self.regions[region.0 as usize];
        r.mapping_generation = generation.checked_add(1)?;
        r.closed = 0..0;
        self.rebuild_extent(region);
        self.bump_mutation();
        self.mapping_generation(region)
    }

    fn rebuild_extent(&mut self, region: RegionId) {
        let r = &mut self.regions[region.0 as usize];
        r.slots.free_head = NONE;
        r.slots.fresh = r.len;
        r.withheld = 0;
        for index in (0..r.len).rev() {
            let s = r.base + index;
            let entry = &mut self.objects.entries[s as usize];
            if entry.tag() != FREE {
                continue;
            }
            if r.closed.contains(&index) {
                r.withheld += 1;
                *entry = SlotEntry::FREE;
            } else {
                *entry = SlotEntry {
                    a: r.slots.release(s),
                    ..SlotEntry::FREE
                };
            }
        }
    }
}
