use super::*;
use keel_link::{Error, ReplyBody};
use keel_tokenize::{ChunkMutation as LocalMutation, PeerInfo};

pub(super) fn publish(
    key: ChunkKey,
    slot: SlotRef,
    expected: Option<ChunkLocation>,
    source_drain_epoch: u64,
) -> ChunkMutation {
    ChunkMutation::Publish {
        key,
        offset: slot.offset,
        len: slot.len,
        generation: slot.generation,
        expected,
        source_drain_epoch,
    }
}

impl ChunkController {
    pub(super) fn inventory(&mut self) {
        self.store.begin_inventory();
        self.phase = Phase::Inventory { after: None };
        self.set_ready(false);
    }

    pub(super) fn location(&self, holder: &Holder) -> Option<ChunkLocation> {
        let worker = *self.names.get(&holder.proc)?;
        (worker.arena_epoch == holder.arena_epoch).then_some(ChunkLocation {
            worker,
            generation: holder.generation,
            offset: holder.offset,
            len: holder.len,
        })
    }

    fn holder(&self, location: ChunkLocation) -> Option<Holder> {
        let peer = self.peers.get(&location.worker)?;
        Some(Holder {
            proc: peer.peer.proc_name.clone(),
            arena_epoch: location.worker.arena_epoch,
            generation: location.generation,
            offset: location.offset,
            len: location.len,
        })
    }

    pub(super) fn prepare(&mut self) -> ChunkSyncRequest {
        let mut request = ChunkSyncRequest {
            identity: self.identity,
            applied_revision: self.applied,
            report_seq: self.ack + 1,
            drain_epoch: self.drain_epoch,
            capacity: self.capacity(),
            stats: self.stats(),
            ..Default::default()
        };
        if self.phase == Phase::Live {
            let batch = self.store.drain_report_batch(self.sync.entries() / 2);
            if batch.overflow {
                self.inventory();
            } else {
                request
                    .mutations
                    .extend(batch.mutations.into_iter().map(|change| match change {
                        LocalMutation::Publish(key, slot) => publish(key, slot, None, 0),
                        LocalMutation::Evict(key, slot) => ChunkMutation::Evict {
                            key,
                            generation: slot.generation,
                        },
                    }));
                for key in batch.touch {
                    if let Some(location) = self.store.holder(&key).and_then(|h| self.location(&h))
                    {
                        request.touches.push((key, location));
                    }
                }
                for (key, holder) in batch.miss {
                    if let Some(location) = self.location(&holder) {
                        request.stale.push((key, location));
                    }
                }
                // A retransmission must protect exactly the same physical slots.
                let count = self.promotions.len().min(self.sync.entries() / 2);
                for (change, hold) in self.promotions.drain(..count) {
                    self.frozen_holds.push(hold);
                    request.mutations.push(change);
                }
                request.drain_ready = self.mode == ChunkMode::Draining && !batch.has_more;
                return request;
            }
        }
        if let Phase::Inventory { after } = self.phase {
            let page = self.store.inventory_page(after, self.sync.entries());
            request.inventory = match (after.is_none(), page.len() < self.sync.entries()) {
                (true, true) => Inventory::Complete,
                (true, false) => Inventory::Begin,
                (false, true) => Inventory::End,
                (false, false) => Inventory::Continue,
            };
            request.mutations = page
                .into_iter()
                .map(|(key, slot)| publish(key, slot, None, 0))
                .collect();
        }
        request
    }

    fn set_mode(&mut self, mode: ChunkMode, epoch: u64) -> bool {
        let changed =
            mode == ChunkMode::Draining && (mode != self.mode || epoch != self.drain_epoch);
        self.store.set_writable(mode == ChunkMode::Active);
        if self.mode != mode && mode != ChunkMode::Active {
            for spill in self.store.drain_spills() {
                self.store.finish_spill(
                    &spill.target_proc,
                    spill.target_epoch,
                    spill.reserved_bytes,
                );
            }
            self.spills.release_waiting(&self.store);
        }
        self.mode = mode;
        self.drain_epoch = epoch;
        changed
    }

    fn snapshot(&mut self) {
        self.set_ready(false);
        self.phase = Phase::Snapshot {
            base: None,
            after: None,
        };
        self.counters.snapshot_count += 1;
        self.frozen = None;
        self.frozen_holds.clear();
        self.promotions.clear();
    }

    fn proceed(&mut self, ep: &Endpoint, action: SyncAction) -> bool {
        match action {
            SyncAction::Continue => return true,
            SyncAction::ReRegister => self.reset(ep, Phase::Register),
            SyncAction::Resnapshot => self.snapshot(),
            SyncAction::Fenced => self.reset(ep, Phase::Fenced),
        }
        self.next_sync = Instant::now() + RETRY;
        false
    }

    fn update_peer(&mut self, info: ChunkWorkerInfo) {
        let w = info.identity;
        let name = &info.peer.proc_name;
        if let Some(old) = self.names.insert(name.clone(), w)
            && old != w
        {
            self.peers.remove(&old);
            self.spills.forget(old);
            self.store.remove_peer(name);
        }
        if w != self.identity {
            if self.peers.get(&w).is_none_or(|prev| {
                prev.peer.arena_desc != info.peer.arena_desc
                    || prev.peer.fabric_addr != info.peer.fabric_addr
            }) {
                self.store.apply_peers(&[PeerInfo {
                    proc: name.clone(),
                    fabric_addr: info.peer.fabric_addr.clone(),
                    arena: info.peer.arena_desc.clone(),
                    arena_epoch: w.arena_epoch,
                }]);
            }
            spill::update_capacity(&self.store, &info);
        }
        self.peers.insert(w, info);
    }

    fn apply_changes(&mut self, changes: Vec<ChunkChange>) {
        // Coalesce only within runs of upserts. A remove must see the preceding version.
        let mut adds = Vec::new();
        for change in changes {
            if !matches!(change, ChunkChange::Upsert(..)) && !adds.is_empty() {
                self.store
                    .apply_delta(false, std::mem::take(&mut adds), &[]);
            }
            match change {
                ChunkChange::Peer(info) => self.update_peer(info),
                ChunkChange::RemovePeer(identity) => {
                    if let Some(old) = self.peers.remove(&identity) {
                        self.names.remove(&old.peer.proc_name);
                        self.spills.forget(identity);
                        self.store.remove_peer(&old.peer.proc_name);
                    }
                }
                ChunkChange::Upsert(key, location) => {
                    if let Some(holder) = self.holder(location) {
                        adds.push((key, holder));
                    }
                }
                ChunkChange::Remove(key, old) => {
                    if self.store.holder(&key).is_some_and(|h| {
                        h.generation == old.generation && h.arena_epoch == old.worker.arena_epoch
                    }) {
                        self.store.apply_delta(false, Vec::new(), &[key]);
                    }
                }
            }
        }
        if !adds.is_empty() {
            self.store.apply_delta(false, adds, &[]);
        }
    }

    pub(super) fn apply_reply(&mut self, ep: &Endpoint, body: ReplyBody) -> Result<(), Error> {
        let now = Instant::now();
        self.next_sync = now;
        match self.phase {
            Phase::Register => {
                let reply = body.take(&CHUNK_REGISTER)?;
                if self.proceed(ep, reply.action) {
                    self.identity = reply.identity;
                    self.ack = reply.ack_report_seq;
                    self.set_mode(reply.mode, reply.drain_epoch);
                    self.snapshot();
                }
            }
            Phase::Snapshot { base, after } => {
                let page = body.take(&CHUNK_SNAPSHOT)?;
                if !self.proceed(ep, page.action) {
                    return Ok(());
                }
                if base.is_some_and(|r| r != page.base_revision)
                    || page.next.is_some_and(|k| Some(k) <= after)
                {
                    self.snapshot();
                    return Ok(());
                }
                if base.is_none() {
                    self.peers.clear();
                    self.names.clear();
                    self.store.replace_peers(&[]);
                }
                for worker in page.peers {
                    self.update_peer(worker);
                }
                let adds = page
                    .entries
                    .into_iter()
                    .filter_map(|(k, l)| Some((k, self.holder(l)?)))
                    .collect();
                self.store.apply_delta(base.is_none(), adds, &[]);
                if page.next.is_some() {
                    self.phase = Phase::Snapshot {
                        base: Some(page.base_revision),
                        after: page.next,
                    };
                } else {
                    self.applied = page.base_revision;
                    self.inventory();
                }
            }
            Phase::Inventory { .. } | Phase::Live => {
                let reply = body.take(&CHUNK_SYNC)?;
                if reply.router_epoch != self.identity.router_epoch {
                    self.reset(ep, Phase::Register);
                    return Ok(());
                }
                let batch = self.frozen.as_ref().ok_or(Error::Codec)?;
                if reply.ack_report_seq == batch.report_seq {
                    self.ack = reply.ack_report_seq;
                } else if reply.action == SyncAction::Continue {
                    self.reset(ep, Phase::Register);
                    return Ok(());
                }
                if !self.proceed(ep, reply.action) {
                    return Ok(());
                }
                let batch = self.frozen.take().unwrap();
                self.frozen_holds.clear();
                if reply.from_revision != self.applied
                    || reply.to_revision.checked_sub(self.applied)
                        != Some(reply.changes.len() as u64)
                {
                    self.snapshot();
                    return Ok(());
                }
                self.apply_changes(reply.changes);
                self.applied = reply.to_revision;
                if self.set_mode(reply.mode, reply.drain_epoch) {
                    self.inventory();
                    return Ok(());
                }
                match batch.inventory {
                    Inventory::Begin | Inventory::Continue => {
                        let Some(ChunkMutation::Publish { key, .. }) = batch.mutations.last()
                        else {
                            self.inventory();
                            return Ok(());
                        };
                        self.phase = Phase::Inventory { after: Some(*key) };
                    }
                    Inventory::End | Inventory::Complete => self.phase = Phase::Live,
                    Inventory::Live => {
                        if !reply.has_more && self.applied >= self.notified {
                            self.set_ready(true);
                            self.next_sync = now
                                + if self.mode == ChunkMode::Draining {
                                    self.sync.publish()
                                } else {
                                    self.sync.heartbeat()
                                };
                            if self.mode == ChunkMode::Draining && batch.drain_ready {
                                self.migrate(ep, reply.migrate, now);
                            }
                        }
                    }
                }
            }
            Phase::Fenced => {}
        }
        Ok(())
    }
}
