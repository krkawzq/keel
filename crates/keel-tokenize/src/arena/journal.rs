//! Changes and remote read admissions are linearized by the same lock as slot reuse.
use std::collections::{BTreeSet, VecDeque};
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::Arc;
use std::time::Instant;

use super::{ArenaStore, ChunkKey, SLOT_CLASSES, SlotRef, State};
use keel_transport::{Fabric, Owner, RegionDesc, Result};
use parking_lot::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkMutation {
    Publish(ChunkKey, SlotRef),
    Evict(ChunkKey, SlotRef),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapacityReport {
    pub total_bytes: u64,
    pub live_bytes: u64,
    pub quarantined_bytes: u64,
    pub available_bytes: u64,
    pub free_slots: [u32; 6],
    pub free_slabs: u32,
    pub spill_reserved_bytes: u64,
    pub accepting_spill: bool,
}

#[derive(Default)]
pub(super) struct Journal {
    keys: BTreeSet<ChunkKey>,
    mutations: VecDeque<ChunkMutation>,
    max_items: usize,
    overflow: bool,
    overflows: u64,
}

impl Journal {
    pub(super) fn record(&mut self, mutation: ChunkMutation) {
        match mutation {
            ChunkMutation::Publish(k, _) => self.keys.insert(k),
            ChunkMutation::Evict(k, _) => self.keys.remove(&k),
        };
        if self.overflow {
            return;
        }
        if self.mutations.len() >= self.max_items {
            self.overflow = true;
            self.overflows += 1;
            return;
        }
        self.mutations.push_back(mutation);
    }
}

/// Prevents a newly received location from being evicted while its handover
/// is awaiting the directory's conditional publish acknowledgement.
#[derive(Clone)]
pub struct MigrationHold(Arc<Reservation>);

impl std::fmt::Debug for MigrationHold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MigrationHold")
            .field("key", &self.0.key)
            .finish()
    }
}
struct Reservation {
    state: Arc<Mutex<State>>,
    key: ChunkKey,
}
impl Drop for Reservation {
    fn drop(&mut self) {
        let mut st = self.state.lock();
        let r = st.index.get_mut(&self.key).expect("held migration replica");
        r.holds -= 1;
        if r.holds != 0 {
            return;
        }
        let r = *r;
        let class = &mut st.classes[r.class];
        class.pinned -= 1;
        class.lru.insert((r.last_access, self.key));
        st.global_lru.insert((r.last_access, self.key));
        st.slabs[r.slab as usize].as_mut().unwrap().pinned -= 1;
    }
}

struct ReadGuard {
    state: Arc<Mutex<State>>,
    id: (u32, u32),
}

impl Drop for ReadGuard {
    fn drop(&mut self) {
        let mut st = self.state.lock();
        let count = st.readers.get_mut(&self.id).expect("admitted read");
        *count -= 1;
        if *count != 0 {
            return;
        }
        st.readers.remove(&self.id);
        let (slab, slot) = self.id;
        // A slot stays allocated while pinned, even when its key has been removed.
        if st.slabs[slab as usize].as_ref().unwrap().slot_keys[slot as usize].is_none() {
            st.quarantine.push_back((Instant::now(), slab, slot));
        }
    }
}

fn admit_read(
    state: Arc<Mutex<State>>,
    slab_bytes: usize,
    offset: u64,
    len: u64,
    generation: u64,
) -> Option<Owner> {
    let offset = usize::try_from(offset).ok()?;
    let slab_id = offset / slab_bytes;
    let mut st = state.lock();
    let slab = st.slabs.get(slab_id)?.as_ref()?;
    let size = SLOT_CLASSES[slab.class];
    let inner = offset % slab_bytes;
    if !inner.is_multiple_of(size) {
        return None;
    }
    let slot = inner / size;
    let key = slab.slot_keys.get(slot)?.as_ref()?;
    let resident = st.index.get(key)?;
    if generation != resident.generation || len != u64::from(resident.len) {
        return None;
    }
    let id = (slab_id as u32, slot as u32);
    *st.readers.entry(id).or_default() += 1;
    drop(st);
    Some(Arc::new(ReadGuard { state, id }))
}

impl ArenaStore {
    pub(crate) fn export(
        &self,
        fabric: &Fabric,
        epoch: u64,
        max_bytes: usize,
    ) -> Result<RegionDesc> {
        self.state.lock().journal = Some(Journal::default());
        self.set_journal_limit(max_bytes);
        let weak = Arc::downgrade(&self.state);
        let slab_bytes = self.slab_bytes;
        fabric.export_guarded(self.region(), move |off, len, asked, generation| {
            if asked != epoch {
                return None;
            }
            admit_read(weak.upgrade()?, slab_bytes, off, len, generation)
        })
    }
    pub(crate) fn store_held(
        &self,
        key: ChunkKey,
        entry: &crate::ChunkEntry,
    ) -> Option<(SlotRef, MigrationHold)> {
        let mut st = self.state.lock();
        let (slot, _) = self.store_locked(&mut st, key, entry, true)?;
        let r = st.index.get_mut(&key).unwrap();
        r.holds += 1;
        if r.holds == 1 {
            let r = *r;
            let class = &mut st.classes[r.class];
            class.pinned += 1;
            class.lru.remove(&(r.last_access, key));
            st.global_lru.remove(&(r.last_access, key));
            st.slabs[r.slab as usize].as_mut().unwrap().pinned += 1;
        }
        Some((
            slot,
            MigrationHold(Arc::new(Reservation {
                key,
                state: self.state.clone(),
            })),
        ))
    }
    pub(crate) fn set_writable(&self, enabled: bool) {
        self.state.lock().writable = enabled;
    }
    pub(crate) fn writable(&self) -> bool {
        self.state.lock().writable
    }
    pub(crate) fn set_journal_limit(&self, bytes: usize) {
        let mut st = self.state.lock();
        let journal = st.journal.as_mut().unwrap();
        let limit = bytes / size_of::<ChunkMutation>();
        journal.max_items = limit;
        if journal.mutations.len() > limit {
            journal.mutations.clear();
            journal.overflow = true;
            journal.overflows += 1;
        }
    }
    pub(crate) fn evict_if_current(&self, key: ChunkKey, generation: u64) -> bool {
        let mut st = self.state.lock();
        st.index
            .get(&key)
            .is_some_and(|r| r.generation == generation)
            && self.evict_key(&mut st, key, false)
    }
    pub(crate) fn drain_batch(&self, limit: usize) -> (Vec<ChunkMutation>, bool, bool) {
        let mut st = self.state.lock();
        let journal = st.journal.as_mut().unwrap();
        let take = limit.min(journal.mutations.len());
        (
            journal.mutations.drain(..take).collect(),
            journal.overflow,
            !journal.mutations.is_empty(),
        )
    }
    pub(crate) fn journal_stats(&self) -> (usize, u64, bool) {
        let st = self.state.lock();
        let journal = st.journal.as_ref().unwrap();
        (journal.mutations.len(), journal.overflows, journal.overflow)
    }
    pub(crate) fn begin_inventory(&self) {
        let mut st = self.state.lock();
        let journal = st.journal.as_mut().unwrap();
        journal.mutations.clear();
        journal.overflow = false;
    }
    pub(crate) fn inventory_page(
        &self,
        after: Option<ChunkKey>,
        limit: usize,
    ) -> Vec<(ChunkKey, SlotRef)> {
        let st = self.state.lock();
        let journal = st.journal.as_ref().unwrap();
        journal
            .keys
            .range((after.map_or(Unbounded, Excluded), Unbounded))
            .take(limit)
            .map(|k| (*k, self.slot_ref(&st.index[k])))
            .collect()
    }
    pub(crate) fn capacity(&self) -> CapacityReport {
        let mut st = self.state.lock();
        self.reclaim_expired(&mut st, Instant::now());
        CapacityReport {
            total_bytes: self.capacity_bytes,
            live_bytes: st.live_slot_bytes,
            quarantined_bytes: st.quarantined_slot_bytes,
            available_bytes: self.free_bytes_locked(&st),
            free_slots: std::array::from_fn(|i| {
                let c = &st.classes[i];
                u32::try_from(c.total_slots - c.lru.len() - c.pinned - c.quarantined)
                    .unwrap_or(u32::MAX)
            }),
            free_slabs: st.free_slabs.len() as u32,
            spill_reserved_bytes: 0,
            accepting_spill: st.writable
                && self.utilization_ratio_locked(&st) < self.high_watermark,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChunkClass, ChunkEntry};
    use keel_transport::FabricConfig;
    use std::time::Duration;
    #[test]
    fn guarded_reads_outlive_eviction_and_reject_stale_or_partial_slots() {
        let fabric = Fabric::new(FabricConfig::default()).unwrap();
        let arena = ArenaStore::new(&fabric, 4096, Duration::ZERO).unwrap();
        let entry = ChunkEntry {
            ids: vec![1, 2, 3].into(),
            media: Arc::from([]),
            class: ChunkClass::Shared,
            bytes: 3,
        };
        let k = [8; 16];
        let first = arena.put_entry(k, &entry).unwrap();
        let read = |off, len, g| admit_read(arena.state.clone(), arena.slab_bytes, off, len, g);
        let len = first.len as u64;
        let one = read(0, len, first.generation).unwrap();
        let two = read(0, len, first.generation).unwrap();
        assert!(read(1, len, first.generation).is_none());
        assert!(read(0, len - 1, first.generation).is_none());
        assert!(arena.remove(&k));
        assert!(read(0, len, first.generation).is_none());
        drop(one);
        assert!(arena.put_entry(k, &entry).is_none());
        drop(two);
        let second = arena.put_entry(k, &entry).unwrap();
        assert_ne!(first.generation, second.generation);
        assert!(read(0, len, first.generation).is_none());
        assert!(read(0, len, second.generation).is_some());
    }
}
