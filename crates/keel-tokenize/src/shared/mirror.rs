//! Peer removal is proportional to that peer's inventory. Control updates
//! serialize with each other; readers don't wait for the entire cleanup pass.
use super::*;
use std::collections::HashSet;

#[derive(Default)]
struct Index {
    locations: HashMap<ChunkKey, Arc<Holder>>,
    by_owner: HashMap<String, HashSet<ChunkKey>>,
}
impl Index {
    fn unlink(&mut self, key: &ChunkKey) {
        if let Some(old) = self.locations.remove(key)
            && let Some(keys) = self.by_owner.get_mut(&old.proc)
        {
            keys.remove(key);
            if keys.is_empty() {
                self.by_owner.remove(&old.proc);
            }
        }
    }
    fn put(&mut self, key: ChunkKey, holder: Holder) {
        self.unlink(&key);
        if let Some(keys) = self.by_owner.get_mut(&holder.proc) {
            keys.insert(key);
        } else {
            self.by_owner
                .insert(holder.proc.clone(), HashSet::from([key]));
        }
        self.locations.insert(key, Arc::new(holder));
    }
}

#[derive(Default)]
pub(super) struct Mirror {
    index: RwLock<Index>,
    updates: Mutex<()>,
}
impl Mirror {
    pub(super) fn get(&self, k: &ChunkKey) -> Option<Arc<Holder>> {
        self.index.read().locations.get(k).cloned()
    }
    pub(super) fn len(&self) -> usize {
        self.index.read().locations.len()
    }
    pub(super) fn forget(&self, k: &ChunkKey, h: &Arc<Holder>) -> bool {
        let mut index = self.index.write();
        if index
            .locations
            .get(k)
            .is_some_and(|cur| Arc::ptr_eq(cur, h))
        {
            index.unlink(k);
            true
        } else {
            false
        }
    }
    pub(super) fn apply(
        &self,
        snapshot: bool,
        adds: Vec<(ChunkKey, Holder)>,
        removes: &[ChunkKey],
    ) {
        let _serial = self.updates.lock();
        if snapshot {
            let old = std::mem::take(&mut *self.index.write());
            drop(old);
        }
        let mut adds = adds.into_iter();
        while adds.len() > 0 {
            let mut index = self.index.write();
            for (k, h) in adds.by_ref().take(256) {
                index.put(k, h);
            }
        }
        for page in removes.chunks(256) {
            let mut index = self.index.write();
            for key in page {
                index.unlink(key);
            }
        }
    }
    pub(super) fn remove_peer(&self, proc: &str) {
        let _serial = self.updates.lock();
        let Some(keys) = self.index.write().by_owner.remove(proc) else {
            return;
        };
        let mut keys = keys.into_iter();
        while keys.len() > 0 {
            let mut index = self.index.write();
            for k in keys.by_ref().take(256) {
                index.locations.remove(&k);
            }
            if index.locations.is_empty() {
                index.locations = HashMap::new();
            }
        }
    }
}
