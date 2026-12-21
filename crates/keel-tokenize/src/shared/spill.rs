//! Outbound capacity reservations include queued and in-flight spills.
use super::*;

#[derive(Default)]
struct Target {
    epoch: u64,
    available: u64,
    reserved: u64,
    slots: Option<([u32; 6], u32)>,
}

#[derive(Default)]
pub(super) struct Spills {
    targets: HashMap<String, Target>,
    queue: VecDeque<ChunkSpill>,
    pub(super) reserved: u64,
    pub(super) enqueued: u64,
    pub(super) dropped: u64,
}

impl Spills {
    pub(super) fn remove_peer(&mut self, proc: &str) {
        if let Some(old) = self.targets.remove(proc) {
            self.reserved -= old.reserved;
            self.queue.retain(|s| s.target_proc != proc);
        }
    }
}

impl SharedChunkStore {
    pub fn capacity(&self) -> CapacityReport {
        let mut c = self.arena.capacity();
        c.spill_reserved_bytes = self.spills.lock().reserved;
        c.accepting_spill &= self.remote_enabled.load(Ordering::Acquire);
        c
    }
    pub fn update_peer_free_bytes(&self, updates: &[(String, u64)]) {
        let peers = self.peers.read();
        let mut spills = self.spills.lock();
        for (name, free) in updates {
            if let Some(p) = peers.get(name) {
                let target = spills.targets.entry(name.clone()).or_default();
                target.epoch = p.info.arena_epoch;
                target.available = *free;
            }
        }
    }
    pub fn update_peer_capacity(&self, proc: &str, epoch: u64, capacity: CapacityReport) {
        let peers = self.peers.read();
        if peers.get(proc).is_none_or(|p| p.info.arena_epoch != epoch) {
            return;
        }
        let mut spills = self.spills.lock();
        let target = spills.targets.entry(proc.into()).or_default();
        target.epoch = epoch;
        target.available = if capacity.accepting_spill {
            capacity.available_bytes
        } else {
            0
        };
        target.slots = Some((capacity.free_slots, capacity.free_slabs));
    }
    pub fn drain_spills(&self) -> Vec<ChunkSpill> {
        self.drain_spill_batch(usize::MAX)
    }
    pub fn drain_spill_batch(&self, max_items: usize) -> Vec<ChunkSpill> {
        let mut spills = self.spills.lock();
        let n = spills.queue.len().min(max_items);
        spills.queue.drain(..n).collect()
    }
    pub fn finish_spill(&self, proc: &str, arena_epoch: u64, reserved_bytes: u64) {
        let mut spills = self.spills.lock();
        if let Some(target) = spills.targets.get_mut(proc)
            && target.epoch == arena_epoch
        {
            let released = reserved_bytes.min(target.reserved);
            target.reserved -= released;
            spills.reserved -= released;
        }
    }
    pub fn accept_spill(&self, key: ChunkKey, entry: &ChunkEntry) -> bool {
        if !self.remote_enabled.load(Ordering::Acquire) || self.remote.mirror.get(&key).is_some() {
            return false;
        }
        self.arena
            .store(key, entry, true)
            .is_some_and(|(_, new)| new)
    }
    pub fn accept_migration_held(
        &self,
        key: ChunkKey,
        entry: &ChunkEntry,
    ) -> Option<(SlotRef, crate::MigrationHold)> {
        self.arena.store_held(key, entry)
    }
    pub fn accept_migration(&self, key: ChunkKey, entry: &ChunkEntry) -> Option<SlotRef> {
        self.arena.store(key, entry, true).map(|(slot, _)| slot)
    }
    pub(super) fn try_enqueue_spill(&self, key: ChunkKey, entry: &ChunkEntry) -> bool {
        if !self.remote_enabled.load(Ordering::Acquire) {
            return false;
        }
        let Some(len) = entry_total_bytes(entry) else {
            return false;
        };
        let Some(class) = SLOT_CLASSES.iter().position(|&n| n >= len) else {
            return false;
        };
        let needed = SLOT_CLASSES[class] as u64;
        let mut spills = self.spills.lock();
        if spills.queue.len() >= SPILL_QUEUE_CAP
            || self
                .tuning
                .read()
                .2
                .max_spill_bytes
                .saturating_sub(spills.reserved)
                < needed
        {
            spills.dropped += 1;
            return false;
        }
        let Some((name, peer)) = spills
            .targets
            .iter_mut()
            .filter(|(_, t)| {
                t.available.saturating_sub(t.reserved) >= needed
                    && t.slots
                        .is_none_or(|(slots, slabs)| slabs != 0 || slots[class] != 0)
            })
            .max_by_key(|(_, t)| t.available.saturating_sub(t.reserved))
        else {
            return false;
        };
        peer.reserved += needed;
        let spill = ChunkSpill {
            target_proc: name.clone(),
            target_epoch: peer.epoch,
            key,
            entry: entry.clone(),
            reserved_bytes: needed,
        };
        spills.queue.push_back(spill);
        spills.reserved += needed;
        spills.enqueued += 1;
        true
    }
}
