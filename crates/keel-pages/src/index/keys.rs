//! Intern aligned runs of chained keys. Splitting a segment shares its
//! boundary block. Extending that block never changes a visible key.
use crate::PageKey;
use hashbrown::HashTable;

const WIDTH: usize = 32;

#[derive(Default, Clone)]
pub(super) struct Block {
    keys: Vec<PageKey>,
    refs: u32,
    // A divergent branch can share the first key. Its last key identifies
    // the exact chain without a scan over siblings.
    exact: bool,
}

impl Block {
    fn tag(&self) -> (PageKey, u8) {
        if self.exact {
            (*self.keys.last().unwrap(), self.keys.len() as u8)
        } else {
            (self.keys[0], 0)
        }
    }
}

fn hash((key, suffix_len): (PageKey, u8)) -> u64 {
    key.hash64() ^ u64::from(suffix_len).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

#[derive(Default)]
pub(super) struct Store {
    pub(super) blocks: crate::Slab<Block>,
    free: Vec<u32>,
    // Each key already lives in its block. Index only the block ID.
    index: HashTable<u32>,
    key_bytes: usize,
    run_bytes: usize,
    references: usize,
}

impl Store {
    #[cfg(feature = "serde")]
    pub(super) fn rebuild_snapshot_index(&mut self) {
        // Only divergent blocks consult the first-key table during export.
        if self.blocks.iter().any(|b| b.exact && b.refs > 0) {
            for (id, block) in self.blocks.iter().enumerate() {
                if block.refs > 0 && !block.exact {
                    self.index
                        .insert_unique(hash(block.tag()), id as u32, |&i| {
                            hash(self.blocks[i as usize].tag())
                        });
                }
            }
        }
    }

    pub(super) fn block_slots(&self) -> usize {
        self.blocks.len()
    }

    // A divergent block can outlive the first branch. If that first-key
    // slot now contains the same path, both must emit the same ordinal.
    fn aligned_id(&self, id: u32) -> u32 {
        let block = &self.blocks[id as usize];
        if block.exact
            && let Some(primary) = self.find((block.keys[0], 0))
            && self.blocks[primary as usize].keys.get(WIDTH - 1) == Some(&block.keys[WIDTH - 1])
        {
            return primary;
        }
        id
    }

    fn find(&self, tag: (PageKey, u8)) -> Option<u32> {
        self.index
            .find(hash(tag), |&id| self.blocks[id as usize].tag() == tag)
            .copied()
    }

    fn acquire(&mut self, keys: &[PageKey]) -> u32 {
        let mut tag = (keys[0], 0);
        self.references += 1;
        if let Some(id) = self.find(tag) {
            let block = &mut self.blocks[id as usize];
            let common = block.keys.len().min(keys.len());
            if block.keys[common - 1] == keys[common - 1] {
                if common < keys.len() {
                    let old = block.keys.capacity();
                    block.keys.extend_from_slice(&keys[common..]);
                    self.key_bytes += (block.keys.capacity() - old) * size_of::<PageKey>();
                }
                block.refs += 1;
                return id;
            }
            tag = (*keys.last().unwrap(), keys.len() as u8);
            if let Some(id) = self.find(tag) {
                self.blocks[id as usize].refs += 1;
                return id;
            }
        }
        let id = self.free.pop().unwrap_or_else(|| {
            let id = u32::try_from(self.blocks.len()).expect("key block index overflow");
            self.blocks.push(Block::default());
            id
        });
        let data = keys.to_vec();
        self.key_bytes += data.capacity() * size_of::<PageKey>();
        self.blocks[id as usize] = Block {
            keys: data,
            refs: 1,
            exact: tag.1 != 0,
        };
        self.index
            .insert_unique(hash(tag), id, |&i| hash(self.blocks[i as usize].tag()));
        id
    }

    fn release(&mut self, id: u32) {
        let b = &mut self.blocks[id as usize];
        b.refs -= 1;
        self.references -= 1;
        if b.refs == 0 {
            self.index
                .find_entry(hash(b.tag()), |&i| i == id)
                .expect("block in index")
                .remove();
            self.key_bytes -= b.keys.capacity() * size_of::<PageKey>();
            b.keys = Vec::new();
            self.free.push(id);
        }
    }

    pub fn memory(&self) -> usize {
        self.blocks.capacity() * size_of::<Block>()
            + self.free.capacity() * size_of::<u32>()
            + self.index.allocation_size()
            + self.key_bytes
            + self.run_bytes
    }

    pub fn active_bytes(&self) -> usize {
        self.index.len() * (size_of::<Block>() + size_of::<u32>() + 1)
            + self.key_bytes
            + self.references * size_of::<u32>()
    }
}

/// All positions are absolute, zero-based and the end is exclusive.
#[derive(Default, Clone)]
pub(super) struct Run {
    blocks: Vec<u32>,
    start: usize,
    end: usize,
}

impl Run {
    pub fn new(store: &mut Store, keys: &[PageKey], start: usize) -> Self {
        let mut run = Self {
            start,
            end: start,
            ..Default::default()
        };
        run.extend(store, keys);
        run
    }
    pub fn len(&self) -> usize {
        self.end - self.start
    }
    pub fn memory(&self) -> usize {
        self.blocks.capacity() * size_of::<u32>()
    }
    pub fn at(&self, store: &Store, i: usize) -> PageKey {
        let pos = self.start + i;
        debug_assert!(pos < self.end);
        let id = self.blocks[pos / WIDTH - self.start / WIDTH];
        store.blocks[id as usize].keys[pos % WIDTH]
    }
    pub fn extend(&mut self, store: &mut Store, keys: &[PageKey]) {
        let old = self.memory();
        let start = self.end / WIDTH;
        if !self.blocks.is_empty() && !self.end.is_multiple_of(WIDTH) {
            store.release(self.blocks.pop().unwrap());
        }
        self.blocks.extend(
            keys[start * WIDTH..]
                .chunks(WIDTH)
                .map(|chunk| store.acquire(chunk)),
        );
        self.end = keys.len();
        store.run_bytes = store.run_bytes - old + self.memory();
    }
    /// Append a contiguous suffix during restore. Aligned key blocks can
    /// overlap a branch point. Copy only the inherited part of that block.
    pub(super) fn read_suffix(
        &mut self,
        store: &mut Store,
        parent: Option<&Self>,
        mut count: usize,
        input: &mut impl std::io::Read,
        key_budget: usize,
        dictionary: &mut Vec<u32>,
    ) -> std::io::Result<()> {
        let old = self.memory();
        let mut keys = [PageKey(0); WIDTH];
        let mut offset = 0;
        if let Some(parent) = parent {
            self.start = parent.end;
            self.end = parent.end;
            offset = self.start % WIDTH;
            if offset != 0 {
                let block = *parent.blocks.last().unwrap();
                keys[..offset].copy_from_slice(&store.blocks[block as usize].keys[..offset]);
            }
        } else if !self.end.is_multiple_of(WIDTH) {
            offset = self.end % WIDTH;
            let id = self.blocks.pop().unwrap();
            keys[..offset].copy_from_slice(&store.blocks[id as usize].keys[..offset]);
            store.release(id);
        }

        while count != 0 {
            let n = count.min(WIDTH - offset);
            // Only complete aligned blocks enter the dictionary. Their
            // defining span stays live for the entire restore.
            let mut reference = 0;
            if n == WIDTH {
                let mut raw = [0; 4];
                input.read_exact(&mut raw)?;
                reference = u32::from_le_bytes(raw);
            }
            let id = if reference != 0 {
                let id = *dictionary.get(reference as usize - 1).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "invalid snapshot block reference",
                    )
                })?;
                let refs = &mut store.blocks[id as usize].refs;
                *refs = refs.checked_add(1).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "too many block references",
                    )
                })?;
                store.references += 1;
                id
            } else {
                let mut bytes = [0; WIDTH * 16];
                input.read_exact(&mut bytes[..n * 16])?;
                for (key, raw) in keys[offset..]
                    .iter_mut()
                    .zip(bytes[..n * 16].chunks_exact(16))
                {
                    *key = PageKey(u128::from_le_bytes(raw.try_into().unwrap()));
                }
                let id = store.acquire(&keys[..offset + n]);
                if n == WIDTH {
                    dictionary.push(id);
                }
                id
            };
            self.blocks.push(id);
            if store.active_bytes() > key_budget {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "prefix snapshot exceeds byte limit",
                ));
            }
            self.end += n;
            count -= n;
            offset = 0;
        }
        store.run_bytes = store.run_bytes - old + self.memory();
        Ok(())
    }

    pub(super) fn write_range(
        &self,
        store: &Store,
        offset: usize,
        count: usize,
        out: &mut impl std::io::Write,
        dictionary: &mut super::snapshot::Dictionary,
    ) -> std::io::Result<()> {
        let mut pos = self.start + offset;
        let end = pos + count;
        while pos < end {
            let id = self.blocks[pos / WIDTH - self.start / WIDTH];
            let keys = &store.blocks[id as usize].keys;
            let n = (end - pos).min(WIDTH - pos % WIDTH);
            if n == WIDTH {
                let ordinal = dictionary.intern(store.aligned_id(id));
                out.write_all(&ordinal.to_le_bytes())?;
                if ordinal != 0 {
                    pos += n;
                    continue;
                }
            }
            let mut bytes = [0; WIDTH * 16];
            for (key, raw) in keys[pos % WIDTH..]
                .iter()
                .zip(bytes[..n * 16].chunks_exact_mut(16))
            {
                raw.copy_from_slice(&key.0.to_le_bytes());
            }
            out.write_all(&bytes[..n * 16])?;
            pos += n;
        }
        Ok(())
    }

    pub fn split(&mut self, store: &mut Store, at: usize) -> Self {
        let old = self.memory();
        let count = at / WIDTH - self.start / WIDTH;
        let mut upper = Self {
            start: self.start,
            end: at,
            blocks: self.blocks.drain(..count).collect(),
        };
        if !at.is_multiple_of(WIDTH) {
            let id = self.blocks[0];
            store.blocks[id as usize].refs += 1;
            store.references += 1;
            upper.blocks.push(id);
        }
        self.start = at;
        self.release_excess();
        store.run_bytes = store.run_bytes - old + self.memory() + upper.memory();
        upper
    }
    pub fn join(&mut self, store: &mut Store, mut lower: Self) {
        let old = self.memory() + lower.memory();
        debug_assert_eq!(self.end, lower.start);
        if !self.end.is_multiple_of(WIDTH) {
            store.release(self.blocks.pop().unwrap());
        }
        self.blocks.append(&mut lower.blocks);
        self.end = lower.end;
        store.run_bytes = store.run_bytes - old + self.memory();
    }
    pub fn truncate(&mut self, store: &mut Store, end: usize) {
        let old = self.memory();
        let keep = if end == self.start {
            0
        } else {
            end.div_ceil(WIDTH) - self.start / WIDTH
        };
        for id in self.blocks.drain(keep..) {
            store.release(id);
        }
        self.end = end;
        self.release_excess();
        store.run_bytes = store.run_bytes - old + self.memory();
    }

    fn release_excess(&mut self) {
        if self.blocks.is_empty() {
            self.blocks = Vec::new();
        } else if self.blocks.capacity() > 32 && self.blocks.len() < self.blocks.capacity() / 4 {
            self.blocks.shrink_to_fit();
        }
    }
    pub fn common(&self, store: &Store, other: &[PageKey]) -> usize {
        let mut hi = self.len().min(other.len());
        if self.at(store, hi - 1) == other[hi - 1] {
            return hi;
        }
        let mut lo = 1;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.at(store, mid) == other[mid] {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IndexSize, PrefixIndex};

    fn check(index: &PrefixIndex<u32, u32>) {
        let store = &index.store;
        let mut counts = vec![0u32; store.blocks.len()];
        let mut bytes = 0;
        let mut branches = (0, 0);
        for node in index.tree.iter() {
            bytes += node.keys.memory();
            for &id in &node.keys.blocks {
                counts[id as usize] += 1;
            }
            let (active, alloc) = node.children.heap_bytes();
            branches.0 += active;
            branches.1 += alloc;
        }
        assert_eq!(branches, (index.branch_live, index.branch_allocated));
        assert_eq!(bytes, store.run_bytes);
        assert_eq!(
            store.references,
            counts.iter().map(|n| *n as usize).sum::<usize>()
        );
        assert_eq!(store.index.len(), store.blocks.len() - store.free.len());
        assert_eq!(
            store.key_bytes,
            store
                .blocks
                .iter()
                .map(|b| b.keys.capacity() * size_of::<PageKey>())
                .sum::<usize>()
        );
        for (id, b) in store.blocks.iter().enumerate() {
            assert_eq!(b.refs, counts[id]);
            if b.refs > 0 {
                assert_eq!(store.find(b.tag()), Some(id as u32));
            }
        }
        assert!(index.active_bytes() <= index.memory());
    }

    #[test]
    fn equal_full_blocks_keep_one_wire_ordinal_after_slot_reuse() {
        let mut tree = PrefixIndex::<u8, u8>::default();
        let mut keys: Vec<_> = (0..WIDTH as u128).map(PageKey).collect();
        tree.assign(1, &keys, 1);
        keys[WIDTH - 1] = PageKey(888);
        tree.assign(2, &keys, 2);
        tree.trim(1, IndexSize::default(), |_| true);
        tree.assign(3, &keys, 3);
        let mut bytes = Vec::new();
        tree.write_snapshot(
            &mut bytes,
            |_, _| true,
            |v, s, _| {
                v.push(s);
                Ok(())
            },
        )
        .unwrap();
        let restored =
            PrefixIndex::<u8, u8>::read_snapshot(&mut bytes.as_slice(), tree.size(), |r| {
                use std::io::Read;
                let mut b = [0];
                r.read_exact(&mut b)?;
                Ok((b[0], b[0]))
            })
            .unwrap();
        let mut check = Vec::new();
        restored
            .write_snapshot(
                &mut check,
                |_, _| true,
                |v, s, _| {
                    v.push(s);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(bytes, check);
    }

    #[test]
    fn incremental_memory_follows_branching_truncation_merge_and_restore() {
        let mut index = PrefixIndex::default();
        let mut path = Vec::new();
        for i in 0..300u32 {
            path.clear();
            let mut key = PageKey(1);
            for depth in 0..300 {
                key = key.next(
                    &[if depth == 15 || depth == 100 {
                        i % 23
                    } else if depth == 11 {
                        i % 3
                    } else {
                        1
                    }],
                    None,
                );
                path.push(key);
            }
            index.assign(i % 4, &path, i);
            index.assign(i % 4, &path[..(i % 299 + 1) as usize], i);
            if i % 2 == 0 {
                index.sweep(IndexSize::default(), 1, |_| true);
            }
            check(&index);
        }
        let mut data = Vec::new();
        index
            .write_snapshot(
                &mut data,
                |_, _| true,
                |v, s, t| {
                    v.extend_from_slice(&s.to_le_bytes());
                    v.extend_from_slice(&t.to_le_bytes());
                    Ok(())
                },
            )
            .unwrap();
        let mut restored = PrefixIndex::read_snapshot(&mut data.as_slice(), index.size(), |r| {
            use std::io::Read;
            let mut a = [0; 4];
            let mut b = [0; 4];
            r.read_exact(&mut a)?;
            r.read_exact(&mut b)?;
            Ok((u32::from_le_bytes(a), u32::from_le_bytes(b)))
        })
        .unwrap();
        check(&restored);
        while restored.size().records > 0 {
            restored.sweep(IndexSize::default(), 1, |_| true);
            check(&restored);
        }
        assert_eq!(restored.active_bytes(), 0);
    }
}
