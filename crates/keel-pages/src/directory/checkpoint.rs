//! Atomic transfer of fenced, private writes into the request catalog.

use super::fill::FillState;
use super::{Directory, RETIRED, Slot, SlotEntry};
use crate::catalog::{Checkpoint, CheckpointKey, CheckpointRead, ReqNodeId, RequestTree};
use crate::frontier::{
    CommitOutcome, ExactCutKey, FrontierAnchor, FrontierCandidate, FrontierCommit,
    FrontierDirectory, FrontierError, FrontierGroupId, FrontierLookupQuery, FrontierMoveGrant,
    FrontierMoveId, FrontierNodeId, FrontierPoolId, FrontierPoolSpec, FrontierReadGrant,
    FrontierReadPin, FrontierRecord, FrontierReservation, FrontierRouteTier, FrontierSlotAlloc,
    ReserveFrontierOutcome, ReserveFrontierReq,
};
use crate::{Coverage, Error, KindId, KindSet, LeaseId, PageKey, PoolId, RegionId, Result, SlotId};

impl Directory {
    /// The request topology is read-only outside catalog transactions.
    pub fn requests(&self) -> &RequestTree {
        &self.catalog.tree
    }

    /// Publish an immutable group at the producer's final committed position.
    ///
    /// Call after all writers and transfers using the source have completed,
    /// immediately before releasing the lease. The caller verifies that every
    /// required component in the format was saved for the same position and
    /// that `keys` contains exactly the corresponding complete pages.
    ///
    /// A dependent group owns one private tail per EveryPage kind when there
    /// is a partial page. An independent group is self-contained. For duplicate
    /// content the existing checkpoint wins and the producer keeps its slots.
    pub fn checkpoint(
        &mut self,
        lease: LeaseId,
        key: CheckpointKey,
        keys: &[PageKey],
        states: &[SlotId],
        independent: bool,
        parent: Option<ReqNodeId>,
    ) -> Result<ReqNodeId> {
        let li = self.lease_idx(lease)?;
        let source = &self.leases[li as usize];
        if source.broken
            || source
                .fills
                .iter()
                .any(|&f| self.fill(f).state != FillState::Done)
        {
            return Err(Error::Broken);
        }
        if key.prefix != keys.last().copied()
            || key.position < keys.len() as u64
            || (!independent
                && (source.depth as usize != keys.len()
                    || key
                        .prefix
                        .is_some_and(|key| self.lookup(key) != Some(source.cur))))
        {
            return Err(Error::ChainMismatch);
        }
        if let Some(parent) = parent {
            let ancestor = self
                .catalog
                .entries
                .get(&parent)
                .filter(|e| e.valid)
                .ok_or(Error::NotCached)?;
            if ancestor.view.key.scope != key.scope
                || ancestor.view.key.format != key.format
                || ancestor.view.key.position > key.position
            {
                return Err(Error::ChainMismatch);
            }
            if let Some(anchor) = ancestor.anchor() {
                let page = self.lookup(anchor).ok_or(Error::NotCached)?;
                let depth = self.pages[page as usize].depth;
                if keys.get(depth as usize - 1) != Some(&anchor) {
                    return Err(Error::ChainMismatch);
                }
            }
        }

        let pool = PoolId(source.workspace);
        if states.is_empty() || states.len() > self.kinds.len() {
            return Err(Error::NotPrivate);
        }
        let owned_kind = |slot: SlotId| {
            let s = self.slot_num(slot).ok_or(Error::NotPrivate)?;
            if !self.entry(s).owned_by_lease(li)
                || self.is_region_draining(slot.region())
                || self.extent_closed(slot)
            {
                return Err(Error::NotPrivate);
            }
            Ok(self.kind_of(s))
        };
        let mut seen = KindSet::new();
        let mut state_parts = Vec::with_capacity(states.len());
        for &slot in states {
            let kind = owned_kind(slot)?;
            if self.span(slot).is_some_and(|s| s.len == 0)
                || !source.private.contains(&slot)
                || seen.contains(kind)
                || self.kinds[kind.0 as usize] != Coverage::Request
            {
                return Err(Error::NotPrivate);
            }
            seen.insert(kind);
            state_parts.push((kind, slot));
        }
        if seen.bits() != self.request_mask {
            return Err(Error::NotPrivate);
        }
        state_parts.sort_unstable_by_key(|&(kind, _)| kind);
        let mut tail = Vec::new();
        if !independent && key.tail.is_some() {
            for (&kind, table) in self.every.iter().zip(&source.tables) {
                let slot = *table.get(keys.len()).ok_or(Error::NoEntry)?;
                if owned_kind(slot)? != kind {
                    return Err(Error::NotPrivate);
                }
                tail.push((kind, slot));
            }
        }
        if let Some(id) = self.catalog.find(key) {
            let e = &self.catalog.entries[&id];
            if e.independent != independent
                || !e
                    .view
                    .states
                    .iter()
                    .map(|x| x.0)
                    .eq(state_parts.iter().map(|x| x.0))
            {
                return Err(Error::ChainMismatch);
            }
            return Ok(id);
        }

        // Only the directory can transfer the last private writer. A single
        // grouped reference covers the catalog and all outstanding readers.
        let id = self.catalog.tree.spawn(parent, key)?;
        self.catalog.tree.checkpoint(id).expect("new request node");
        let view = Checkpoint {
            id,
            key,
            pool,
            states: state_parts,
            tail,
        };
        let source = &mut self.leases[li as usize];
        source.private.retain(|slot| !states.contains(slot));
        if !view.tail.is_empty() {
            for table in &mut source.tables {
                table.swap_remove(keys.len());
            }
        }
        for (_, slot) in view.slots() {
            let s = self.slot_num(slot).expect("validated private slot");
            *self.entry_mut(s) = SlotEntry {
                b: 1,
                ..SlotEntry::new(Slot::Retired, pool.0)
            };
        }
        self.catalog.publish(view, independent);
        Ok(id)
    }

    /// Candidate positions in descending order. A position is only a hint.
    /// Verify the request contents with [Self::find_checkpoint] before use.
    pub fn checkpoint_positions(
        &self,
        scope: u128,
        format: u128,
        max_position: u64,
    ) -> impl Iterator<Item = u64> + '_ {
        self.catalog.positions(scope, format, max_position)
    }

    /// A side-effect-free exact lookup under the caller's authorized scope and format.
    pub fn find_checkpoint(&self, key: CheckpointKey) -> Option<ReqNodeId> {
        self.catalog.find(key).filter(|id| {
            !self.catalog.entries[id]
                .view
                .slots()
                .any(|(_, slot)| self.is_region_draining(slot.region()) || self.extent_closed(slot))
        })
    }

    /// Inspect a candidate for route planning. A physical read still requires
    /// [Self::read_checkpoint] after admission has pinned the selected prefix.
    pub fn peek_checkpoint(&self, key: CheckpointKey) -> Option<&Checkpoint> {
        let id = self.find_checkpoint(key)?;
        Some(&self.catalog.entries.get(&id)?.view)
    }

    /// Acquire a source for a fork. The destination lease must have fresh
    /// writable slots for each state and tail. Submit copies only after
    /// admission succeeds, then acknowledge this read after the final fence.
    pub fn read_checkpoint(
        &mut self,
        id: ReqNodeId,
        key: CheckpointKey,
    ) -> Result<(CheckpointRead, Checkpoint)> {
        if self.find_checkpoint(key) != Some(id) {
            return Err(Error::NotCached);
        }
        let entry = &self.catalog.entries[&id];
        let pin = if let Some(key) = entry.anchor() {
            let page = self.lookup(key).ok_or(Error::NotCached)?;
            Some(self.pin_page(page, self.pages[page as usize].depth))
        } else {
            None
        };
        let read = self.catalog.begin_read(id, pin);
        Ok((read, self.catalog.entries[&id].view.clone()))
    }

    /// Consume a read once physical access has stopped, including on a failed
    /// admission or cancellation. A request loses its restore point when the
    /// source region or a required prefix is lost during a read.
    pub fn finish_checkpoint_read(&mut self, read: CheckpointRead) -> Result<()> {
        let (id, pin, valid) = self.catalog.end_read(read)?;
        if let Some(pin) = pin {
            self.unpin_prefix(pin)?;
        }
        if valid {
            let e = &self.catalog.entries[&id];
            if e.readers == 0
                && e.view
                    .slots()
                    .any(|(_, slot)| self.evacuating(slot.region()))
            {
                self.discard_checkpoint(id);
            }
            return Ok(());
        }
        self.discard_checkpoint(id);
        Err(Error::Broken)
    }

    /// Consume an unshared leaf without copying. The destination lease must
    /// already own the matching prefix in this workspace, with no writable
    /// suffix when a tail is inherited. Append additional pages with [Self::grow].
    /// Use only for an engine able to bind the inherited state directly.
    pub fn steal_checkpoint(
        &mut self,
        id: ReqNodeId,
        key: CheckpointKey,
        dest: LeaseId,
    ) -> Result<Checkpoint> {
        if self.find_checkpoint(key) != Some(id) {
            return Err(Error::NotCached);
        }
        let li = self.lease_idx(dest)?;
        let lease = &self.leases[li as usize];
        if lease.broken
            || lease
                .fills
                .iter()
                .any(|&f| self.fill(f).state != FillState::Done)
        {
            return Err(Error::Broken);
        }
        let e = &self.catalog.entries[&id];
        if e.readers != 0
            || !self
                .catalog
                .tree
                .get(id)
                .expect("checkpoint")
                .children()
                .is_empty()
            || e.view.pool.0 != lease.workspace
            || e.view
                .tail
                .iter()
                .any(|&(_, slot)| self.span(slot).is_some_and(|s| s.len != 0))
            || lease.private.iter().any(|slot| {
                e.view
                    .states
                    .iter()
                    .any(|&(k, _)| self.region_kind(slot.region()) == Some(k))
            })
            || (!e.view.tail.is_empty()
                && lease.tables.iter().any(|t| t.len() != lease.depth as usize))
        {
            return Err(Error::NotPrivate);
        }
        if !e.independent
            && key
                .prefix
                .and_then(|k| self.lookup(k))
                .unwrap_or(super::NONE)
                != lease.cur
        {
            return Err(Error::ChainMismatch);
        }
        let view = self.catalog.retire(id).expect("unshared checkpoint");
        for (_, slot) in view.slots() {
            let s = self.slot_num(slot).expect("retained checkpoint slot");
            self.entry_mut(s).set_state(Slot::Lease(li));
        }
        let lease = &mut self.leases[li as usize];
        lease
            .private
            .extend(view.states.iter().map(|&(_, slot)| slot));
        for (table, &(_, slot)) in lease.tables.iter_mut().zip(&view.tail) {
            table.push(slot);
        }
        Ok(view)
    }

    fn discard_checkpoint(&mut self, id: ReqNodeId) {
        if let Some(view) = self.catalog.retire(id) {
            for (_, slot) in view.slots() {
                let s = self.slot_num(slot).expect("retained checkpoint slot");
                self.release_reader(s);
            }
        }
    }

    pub(super) fn invalidate_checkpoint_region(&mut self, region: RegionId) {
        for id in self.catalog.in_region(region).collect::<Vec<_>>() {
            self.discard_checkpoint(id);
        }
        self.frontiers.invalidate_region(region, true);
    }

    pub(super) fn drain_checkpoint_region(&mut self, region: RegionId) {
        let idle = self
            .catalog
            .in_region(region)
            .filter(|id| self.catalog.entries[id].readers == 0)
            .collect::<Vec<_>>();
        for id in idle {
            self.discard_checkpoint(id);
        }
    }

    pub(super) fn invalidate_checkpoint_anchor(&mut self, key: PageKey) {
        while let Some(id) = self.catalog.first_anchored(key) {
            self.discard_checkpoint(id);
        }
    }

    pub(super) fn evict_checkpoint(&mut self, pool: u32, kind: KindId) -> bool {
        let Some(id) = self.catalog.oldest(PoolId(pool), Some(kind), None) else {
            return false;
        };
        self.discard_checkpoint(id);
        true
    }

    /// An idle group is eligible for synchronous admission-time eviction.
    pub fn has_idle_checkpoint(&self, pool: PoolId, kind: KindId) -> bool {
        self.catalog.oldest(pool, Some(kind), None).is_some()
    }

    pub fn checkpoint_count(&self, pool: PoolId) -> usize {
        self.catalog.count(pool, None)
    }

    /// Trim one pool, skipping checkpoints in use. Returns the number evicted.
    pub fn trim_checkpoints(&mut self, pool: PoolId, keep: usize) -> usize {
        self.trim_checkpoint_scope(pool, None, keep)
    }

    /// Apply a request-count limit within one namespace or the whole pool.
    pub fn trim_checkpoint_scope(
        &mut self,
        pool: PoolId,
        scope: Option<u128>,
        keep: usize,
    ) -> usize {
        let mut removed = 0;
        while self.catalog.count(pool, scope) > keep {
            let Some(id) = self.catalog.oldest(pool, None, scope) else {
                break;
            };
            self.discard_checkpoint(id);
            removed += 1;
        }
        removed
    }

    /// Evict idle checkpoints across all pools. Active readers keep their sources.
    pub fn clear_checkpoints(&mut self) -> usize {
        (0..self.pools.len())
            .map(|p| self.trim_checkpoints(PoolId(p as u32), 0))
            .sum()
    }

    pub(super) fn check_checkpoints(
        &self,
        mut retain: impl FnMut(u32) -> Result<(), String>,
    ) -> Result<(), String> {
        self.catalog.check_invariants()?;
        for (id, key, valid) in self.catalog.pins() {
            let pin = self
                .pins
                .get(id.0 as u32 as usize)
                .ok_or("unknown checkpoint pin")?;
            if !pin.live || pin.generation != (id.0 >> 32) as u32 || (pin.broken && valid) {
                return Err("invalid checkpoint pin".into());
            }
            if !pin.broken {
                let p = self.lookup(key).ok_or("checkpoint pin lost its anchor")?;
                if self.node_of_page(p) != pin.node || self.pages[p as usize].depth != pin.depth {
                    return Err("checkpoint pin covers a different prefix".into());
                }
            }
        }
        for e in self.catalog.entries.values() {
            let expected_tail = if e.independent || e.view.key.tail.is_none() {
                &[][..]
            } else {
                self.every.as_slice()
            };
            if e.view.states.is_empty()
                || e.view.states.len() != self.request_mask.count_ones() as usize
                || e.view
                    .states
                    .iter()
                    .any(|(k, _)| self.kinds.get(k.0 as usize) != Some(&Coverage::Request))
                || !e
                    .view
                    .tail
                    .iter()
                    .map(|x| x.0)
                    .eq(expected_tail.iter().copied())
            {
                return Err("incomplete checkpoint group".into());
            }
            if e.valid && e.anchor().is_some_and(|k| self.lookup(k).is_none()) {
                return Err("checkpoint anchor missing".into());
            }
            let mut kinds = KindSet::new();
            for (kind, slot) in e.view.slots() {
                let s = self.slot_num(slot).ok_or("invalid checkpoint slot")?;
                let entry = self.entry(s);
                if self.kind_of(s) != kind || kinds.contains(kind) {
                    return Err("checkpoint kind mismatch".into());
                }
                kinds.insert(kind);
                if !e.valid && entry.state() == Slot::Dead {
                    continue;
                }
                if entry.tag() != RETIRED
                    || entry.pool() != e.view.pool.0
                    || entry.b != 1
                    || (e.valid && e.readers == 0 && self.evacuating(slot.region()))
                {
                    return Err("unprotected checkpoint slot".into());
                }
                retain(s)?;
            }
        }
        self.frontiers.check_invariants()?;
        for record in self.frontiers.searchable_records() {
            for &anchor in &record.indexed_anchors {
                if let FrontierAnchor::Page { key, incarnation } = anchor
                    && self.page_incarnation(key) != Some(incarnation)
                {
                    return Err(format!(
                        "frontier {:?} depends on missing or rebuilt anchor {:?}",
                        record.id, anchor
                    ));
                }
            }
        }
        Ok(())
    }

    // ---- Workspace-independent Frontier Group API ----

    /// Check the producer path before resolving placeholder incarnations.
    /// A globally live key on another branch is insufficient proof.
    pub fn frontier_matches_lease(
        &self,
        lease: LeaseId,
        commit: &FrontierCommit,
        required_depth: u32,
    ) -> bool {
        let Some(view) = self.lease(lease) else {
            return false;
        };
        if view.broken() || view.conflicted() || commit.page_tokens == 0 {
            return false;
        }
        let depth = commit.position / u64::from(commit.page_tokens);
        if depth != u64::from(required_depth) || required_depth > view.depth() {
            return false;
        }
        match commit.primary_anchor {
            FrontierAnchor::Root { .. } if depth == 0 => {}
            FrontierAnchor::Page { key, incarnation }
                if depth > 0
                    && self
                        .lease_key_at(lease, required_depth)
                        .is_some_and(|(k, inc)| {
                            k == key && (incarnation == 0 || incarnation == inc)
                        }) => {}
            _ => return false,
        }
        commit.indexed_anchors.iter().all(|anchor| match *anchor {
            FrontierAnchor::Root { .. } => true,
            FrontierAnchor::Page { key, incarnation } => self.lookup(key).is_some_and(|page| {
                let d = self.pages[page as usize].depth;
                d <= required_depth
                    && self.lease_key_at(lease, d).is_some_and(|(k, inc)| {
                        k == key && (incarnation == 0 || incarnation == inc)
                    })
            }),
        })
    }

    /// Read-only access to the host Frontier Group directory.
    pub fn frontiers(&self) -> &FrontierDirectory {
        &self.frontiers
    }

    /// Mutable access to the host Frontier Group directory.
    pub fn frontiers_mut(&mut self) -> &mut FrontierDirectory {
        &mut self.frontiers
    }

    /// Register a dedicated `HostLocal` or `HostPool` frontier arena pool.
    /// Explicitly rejects `GpuWorkspace` and `Storage` tiers.
    pub fn register_frontier_pool(
        &mut self,
        spec: FrontierPoolSpec,
    ) -> std::result::Result<FrontierPoolId, FrontierError> {
        let component = spec.region_ids.first().copied();
        let pool = self.frontiers.register_host_pool(spec)?;
        if let Some(region) = component {
            self.refresh_frontier_cordon(region);
        }
        Ok(pool)
    }

    /// Reserve a generation-tagged host Frontier Group slot (`ReserveFrontier`).
    pub fn reserve_frontier(
        &mut self,
        req: ReserveFrontierReq,
    ) -> std::result::Result<ReserveFrontierOutcome, FrontierError> {
        self.frontiers.reserve_frontier(req)
    }

    /// Transition a frontier reservation from `Reserved` to `Writing`.
    pub fn mark_frontier_writing(
        &mut self,
        reservation: FrontierReservation,
    ) -> std::result::Result<(), FrontierError> {
        self.frontiers.mark_writing(reservation)
    }

    /// Commit a written Frontier Group (`FrontierWritten`), verifying live
    /// page anchors and their exact directory incarnations before making the
    /// group `Ready` and searchable.
    pub fn commit_frontier(
        &mut self,
        reservation: FrontierReservation,
        commit: FrontierCommit,
    ) -> std::result::Result<CommitOutcome, FrontierError> {
        let pages = &self.pages;
        let table = &self.table;
        let incarnations = &self.page_incarnations;
        let anchor_live = |key: PageKey, expected_inc: u64| -> bool {
            let Some(&p) = table.find(key.hash64(), |&id| pages[id as usize].key() == key) else {
                return false;
            };
            incarnations.get(p as usize).copied() == Some(expected_inc)
        };
        self.frontiers
            .commit_frontier(reservation, commit, anchor_live)
    }

    /// Abort an in-flight frontier reservation or write.
    pub fn abort_frontier_write(
        &mut self,
        reservation: FrontierReservation,
        writer_fenced: bool,
    ) -> std::result::Result<(), FrontierError> {
        self.frontiers
            .abort_frontier_write(reservation, writer_fenced)
    }

    /// Complete the writer fence for a previously aborted or invalidated write.
    pub fn finish_frontier_writer_fence(
        &mut self,
        reservation: FrontierReservation,
    ) -> std::result::Result<(), FrontierError> {
        self.frontiers.finish_writer_fence(reservation)
    }

    /// Pin a `Ready` or `Moving` frontier group for fork reads without pinning
    /// GPU residency when idle.
    pub fn pin_frontier_read(
        &mut self,
        group: FrontierGroupId,
    ) -> std::result::Result<(FrontierReadPin, FrontierReadGrant), FrontierError> {
        self.frontiers.pin_frontier_read(group)
    }

    /// Release a frontier read pin after all physical reads have fenced.
    pub fn unpin_frontier_read(
        &mut self,
        pin: FrontierReadPin,
    ) -> std::result::Result<bool, FrontierError> {
        self.frontiers.unpin_frontier_read(pin)
    }

    /// Start an atomic `HostLocal <-> HostPool` promotion/demotion move.
    pub fn begin_frontier_move(
        &mut self,
        group: FrontierGroupId,
        dst_tier: FrontierRouteTier,
        preferred_dst_node: Option<FrontierNodeId>,
    ) -> std::result::Result<FrontierMoveGrant, FrontierError> {
        self.frontiers
            .begin_move(group, dst_tier, preferred_dst_node)
    }

    /// Atomically swap a moving frontier group to its destination slot.
    pub fn commit_frontier_move(
        &mut self,
        move_id: FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> std::result::Result<(), FrontierError> {
        self.frontiers
            .commit_move(move_id, src_read_fenced, dst_write_fenced)
    }

    /// Abort a moving frontier group, preserving its healthy source and
    /// retiring the destination.
    pub fn abort_frontier_move(
        &mut self,
        move_id: FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> std::result::Result<(), FrontierError> {
        self.frontiers
            .abort_move(move_id, src_read_fenced, dst_write_fenced)
    }

    /// Complete delayed fences for an already-aborted move.
    pub fn finish_frontier_move_fences(
        &mut self,
        move_id: FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> std::result::Result<(), FrontierError> {
        self.frontiers
            .finish_move_fences(move_id, src_read_fenced, dst_write_fenced)
    }

    /// Invalidate all frontier groups anchored on `key`.
    pub fn invalidate_frontier_anchor(&mut self, key: PageKey) -> usize {
        self.frontiers.invalidate_anchor(key)
    }

    /// Invalidate all frontier pools hosted on `node`.
    pub fn invalidate_frontier_node(
        &mut self,
        node: FrontierNodeId,
        quarantine_until_fenced: bool,
    ) -> usize {
        self.frontiers
            .invalidate_node(node, quarantine_until_fenced)
    }

    /// Invalidate one frontier group, optionally quarantining its host slot.
    pub fn invalidate_frontier_group(
        &mut self,
        group: FrontierGroupId,
        quarantine_slot: bool,
    ) -> std::result::Result<(), FrontierError> {
        self.frontiers.invalidate_group(group, quarantine_slot)
    }

    /// Release quarantine on a host frontier slot after external fence check.
    pub fn release_quarantined_frontier_slot(
        &mut self,
        alloc: FrontierSlotAlloc,
    ) -> std::result::Result<(), FrontierError> {
        self.frontiers.release_quarantined_slot(alloc)
    }

    /// Exact cut lookup in the host frontier directory.
    pub fn find_frontier_exact(&self, key: ExactCutKey) -> Option<&FrontierRecord> {
        self.frontiers.find_exact(key)
    }

    /// Bounded candidate lookup with exact cut lookup first.
    pub fn find_frontier_candidates(
        &self,
        query: &FrontierLookupQuery<'_>,
    ) -> Vec<FrontierCandidate> {
        self.frontiers.find_candidates(query)
    }

    /// Reject persistent storage inventory export for Frontier Groups.
    pub fn export_frontier_inventory(&mut self) -> std::result::Result<(), FrontierError> {
        self.frontiers.export_inventory()
    }
}
