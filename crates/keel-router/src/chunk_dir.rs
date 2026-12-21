//! Single-writer chunk location index. The worker's physical slot generation,
//! the sequence of the last publication and the LRU clock are independent.
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::Bound::{Excluded, Unbounded};

pub use crate::chunk_wire::{ChunkKey, ChunkLocation, WorkerIdentity};

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Entry {
    loc: ChunkLocation,
    touched: u64,
    report: u64,
}

#[derive(Default, Debug)]
struct Owner {
    bytes: u64,
    // The first entries are the ones omitted by an inventory scan.
    keys: BTreeSet<(u64, ChunkKey)>,
}

#[derive(Default, Debug)]
pub struct ChunkDirectory {
    budget: u64,
    used: u64,
    count: usize,
    clock: u64,
    entries: BTreeMap<ChunkKey, Entry>,
    owners: HashMap<WorkerIdentity, Owner>,
    order: BTreeSet<(u64, ChunkKey)>,
    retired: VecDeque<(WorkerIdentity, Owner)>,
}

impl ChunkDirectory {
    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub fn budget_bytes(&self) -> u64 {
        self.budget
    }
    pub fn used_bytes(&self) -> u64 {
        self.used
    }

    pub fn location(&self, key: &ChunkKey) -> Option<ChunkLocation> {
        let loc = self.entries.get(key)?.loc;
        self.owners.contains_key(&loc.worker).then_some(loc)
    }
    pub(crate) fn register(&mut self, id: WorkerIdentity, budget: u64) {
        self.owners.insert(id, Owner::default());
        self.budget += budget;
    }
    pub(crate) fn held(&self, id: WorkerIdentity) -> usize {
        self.owners.get(&id).map_or(0, |o| o.keys.len())
    }
    pub(crate) fn detach(&mut self, id: WorkerIdentity, budget: u64) {
        if let Some(owner) = self.owners.remove(&id) {
            self.budget -= budget;
            self.count -= owner.keys.len();
            self.used -= owner.bytes;
            if !owner.keys.is_empty() {
                self.retired.push_back((id, owner));
            }
        }
    }

    /// Retire an entire worker logically at once, then unlink its physical
    /// index nodes in bounded batches. A new owner may already reuse a key.
    pub(crate) fn collect(&mut self, limit: usize) -> bool {
        for _ in 0..limit {
            let Some((id, owner)) = self.retired.front_mut() else {
                return false;
            };
            if let Some((_, key)) = owner.keys.pop_first() {
                if let std::collections::btree_map::Entry::Occupied(e) = self.entries.entry(key)
                    && e.get().loc.worker == *id
                {
                    self.order.remove(&(e.remove().touched, key));
                }
            } else {
                self.retired.pop_front();
            }
        }
        !self.retired.is_empty()
    }

    pub(crate) fn insert(
        &mut self,
        key: ChunkKey,
        loc: ChunkLocation,
        report: u64,
        budget: u64,
    ) -> bool {
        let old = self.location(&key);
        let Some(owner) = self.owners.get(&loc.worker) else {
            return false;
        };
        let prev = old
            .filter(|v| v.worker == loc.worker)
            .map_or(0, |v| u64::from(v.len));
        if owner.bytes - prev > budget.saturating_sub(u64::from(loc.len))
            || u64::from(loc.len) > budget
        {
            return false;
        }
        self.remove(key);
        self.clock += 1;
        self.order.insert((self.clock, key));
        self.entries.insert(
            key,
            Entry {
                loc,
                touched: self.clock,
                report,
            },
        );
        // Removing a key never detaches its owner.
        let owner = self.owners.get_mut(&loc.worker).expect("validated owner");
        owner.keys.insert((report, key));
        owner.bytes += u64::from(loc.len);
        self.used += u64::from(loc.len);
        self.count += 1;
        true
    }

    pub(crate) fn touch(&mut self, key: ChunkKey, loc: ChunkLocation) {
        if let Some(e) = self.entries.get_mut(&key)
            && e.loc == loc
        {
            self.order.remove(&(e.touched, key));
            self.clock += 1;
            e.touched = self.clock;
            self.order.insert((e.touched, key));
        }
    }

    pub(crate) fn remove(&mut self, key: ChunkKey) -> Option<ChunkLocation> {
        let e = self.entries.remove(&key)?;
        self.order.remove(&(e.touched, key));
        let owner = self.owners.get_mut(&e.loc.worker)?;
        owner.keys.remove(&(e.report, key));
        owner.bytes -= u64::from(e.loc.len);
        self.used -= u64::from(e.loc.len);
        self.count -= 1;
        Some(e.loc)
    }

    pub(crate) fn omitted(&self, id: WorkerIdentity, before: u64) -> Option<ChunkKey> {
        let (seq, key) = self.owners.get(&id)?.keys.first()?;
        (*seq < before).then_some(*key)
    }

    pub(crate) fn candidates(
        &self,
        id: WorkerIdentity,
        after: &mut Option<(u64, ChunkKey)>,
    ) -> Vec<(ChunkKey, ChunkLocation)> {
        let Some(owner) = self.owners.get(&id) else {
            return Vec::new();
        };
        let keys = &owner.keys;
        let start = after.map_or(Unbounded, Excluded);
        let mut result = Vec::new();
        for &(seq, key) in keys
            .range((start, Unbounded))
            .chain(keys.iter())
            .take(keys.len().min(64))
        {
            if let Some(entry) = self.entries.get(&key)
                && entry.loc.worker == id
                && entry.report == seq
            {
                result.push((key, entry.loc));
            }
            *after = Some((seq, key));
        }
        result
    }

    /// A stable key cursor plus replay from the initial revision handles
    /// concurrent upserts on either side of the cursor, including deletions.
    pub(crate) fn page(
        &self,
        after: Option<ChunkKey>,
        limit: usize,
    ) -> (Vec<(ChunkKey, ChunkLocation)>, Option<ChunkKey>) {
        let mut iter = self
            .entries
            .range((after.map_or(Unbounded, Excluded), Unbounded));
        let mut out = Vec::new();
        let mut last = None;
        for (&k, e) in iter.by_ref().take(limit) {
            if self.owners.contains_key(&e.loc.worker) {
                out.push((k, e.loc));
            }
            last = Some(k);
        }
        (out, iter.next().and(last))
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct DirectoryImage {
    clock: u64,
    entries: Vec<(ChunkKey, Entry)>,
    retired: Vec<(WorkerIdentity, Vec<(u64, ChunkKey)>)>,
}

impl ChunkDirectory {
    pub(crate) fn migration_image(&self) -> DirectoryImage {
        DirectoryImage {
            clock: self.clock,
            entries: self.entries.iter().map(|(&k, &v)| (k, v)).collect(),
            retired: self
                .retired
                .iter()
                .map(|(id, owner)| (*id, owner.keys.iter().copied().collect()))
                .collect(),
        }
    }

    /// Rebuild the LRU and report indices from the same published locations.
    /// Detached owners can still have cleanup work for a key since republished.
    pub(crate) fn migration_restore(
        image: DirectoryImage,
        live: &HashMap<WorkerIdentity, (u64, u64)>,
        epoch: u64,
        next_id: u64,
        collect: bool,
    ) -> Result<Self, String> {
        if image.clock == u64::MAX || (!collect && !image.retired.is_empty()) {
            return Err("invalid chunk directory clock or cleanup state".into());
        }
        let mut directory = Self {
            clock: image.clock,
            ..Self::default()
        };
        let mut ids = BTreeSet::new();
        for (&id, &(budget, _)) in live {
            ids.insert(id.worker_id);
            directory
                .budget
                .checked_add(budget)
                .ok_or("chunk budget overflow")?;
            directory.register(id, budget);
        }
        let mut detached = HashMap::new();
        for (id, keys) in image.retired {
            if id.router_epoch != epoch
                || id.worker_id == 0
                || id.worker_id >= next_id
                || id.arena_epoch == 0
                || !ids.insert(id.worker_id)
                || keys.first().is_some_and(|(seq, _)| *seq == 0)
                || keys.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Err("invalid detached chunk owner".into());
            }
            detached.insert(id, directory.retired.len());
            directory.retired.push_back((
                id,
                Owner {
                    bytes: 0,
                    keys: keys.into_iter().collect(),
                },
            ));
        }
        for (key, entry) in image.entries {
            let Entry {
                loc,
                touched,
                report,
            } = entry;
            if directory
                .entries
                .last_key_value()
                .is_some_and(|(prev, _)| *prev >= key)
                || report == 0
                || touched == 0
                || touched > image.clock
                || loc.len == 0
                || loc.generation == 0
            {
                return Err("invalid chunk directory entry".into());
            }
            let end = loc
                .offset
                .checked_add(u64::from(loc.len))
                .ok_or("chunk offset overflow")?;
            if let Some(&(budget, ack)) = live.get(&loc.worker) {
                let owner = directory.owners.get_mut(&loc.worker).unwrap();
                if report > ack || end > budget || owner.bytes > budget - u64::from(loc.len) {
                    return Err("chunk location exceeds inventory or capacity".into());
                }
                owner.keys.insert((report, key));
                owner.bytes += u64::from(loc.len);
                directory.used += u64::from(loc.len);
                directory.count += 1;
            } else if !detached
                .get(&loc.worker)
                .is_some_and(|index| directory.retired[*index].1.keys.contains(&(report, key)))
            {
                return Err("unowned chunk location".into());
            }
            directory.order.insert((touched, key));
            directory.entries.insert(key, entry);
        }
        Ok(directory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(worker_id: u64) -> WorkerIdentity {
        WorkerIdentity {
            worker_id,
            arena_epoch: worker_id + 1000,
            router_epoch: 1,
        }
    }
    fn location(worker_id: u64, generation: u64) -> ChunkLocation {
        ChunkLocation {
            worker: identity(worker_id),
            offset: generation * 1024,
            len: 128,
            generation,
        }
    }

    #[test]
    fn detached_worker_cannot_publish_or_resume_an_inventory_scan() {
        let mut d = ChunkDirectory::default();
        d.register(identity(1), 256);
        assert!(d.insert([1; 16], location(1, 1), 1, 256));
        d.detach(identity(1), 256);
        assert!(!d.insert([2; 16], location(1, 2), 2, 256));
        assert!(d.candidates(identity(1), &mut None).is_empty());
        assert_eq!(d.used_bytes(), 0);
    }

    #[test]
    fn touch_updates_lru_without_changing_physical_identity() {
        let mut d = ChunkDirectory::default();
        d.register(identity(1), 256);
        let a = location(1, 1);
        let b = location(1, 2);
        assert!(d.insert([1; 16], a, 1, 256));
        assert!(d.insert([2; 16], b, 1, 256));
        d.touch([1; 16], a);
        d.touch([2; 16], location(1, 3));
        assert_eq!(d.order.first().unwrap().1, [2; 16]);
        assert_eq!(d.location(&[1; 16]), Some(a));
        assert!(!d.insert([3; 16], location(1, 3), 2, 256));
        assert_eq!(d.used_bytes(), d.budget_bytes());
    }

    #[test]
    fn bounded_cleanup_never_unlinks_a_republished_key() {
        let mut d = ChunkDirectory::default();
        for id in 1..=2 {
            d.register(identity(id), 1 << 20);
        }
        for x in 1..=4096u64 {
            d.insert((x as u128).to_be_bytes(), location(1, x), 1, 1 << 20);
        }
        d.detach(identity(1), 1 << 20);
        assert!(d.collect(128));
        assert!(d.is_empty());
        assert_eq!(d.used_bytes(), 0);
        let k = 4096u128.to_be_bytes();
        assert!(d.insert(k, location(2, 1), 1, 1 << 20));
        while d.collect(128) {}
        assert_eq!(d.len(), 1);
        assert_eq!(d.order.len(), 1);
        assert_eq!(d.location(&k), Some(location(2, 1)));
    }
}
