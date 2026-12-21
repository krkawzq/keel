//! Compressed topology shared by the physical directory and value indexes.
//! Keys belong to the payload owner. An edge is labelled by its first
//! chained key, so the tree never needs a second copy of a physical page.
use crate::{PageKey, lru::NONE};
use hashbrown::HashTable;
use smallvec::SmallVec;

pub(crate) const ROOT: u32 = 0;

/// Children of a node by the key of their first page. Most nodes have two;
/// wide fan-outs move to a table.
#[derive(Debug, Clone)]
pub(crate) enum Children {
    Few(SmallVec<[(PageKey, u32); 2]>),
    Many(HashTable<(PageKey, u32)>),
}

const FEW_CHILDREN: usize = 8;

impl Children {
    pub(crate) fn new() -> Children {
        Children::Few(SmallVec::new())
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Children::Few(v) => v.len(),
            Children::Many(t) => t.len(),
        }
    }

    /// Occupied and allocated bytes beyond the inline child array.
    pub(crate) fn heap_bytes(&self) -> (usize, usize) {
        let item = size_of::<(PageKey, u32)>();
        match self {
            Children::Few(v) if v.spilled() => (v.len() * item, v.capacity() * item),
            Children::Few(_) => (0, 0),
            Children::Many(t) => (t.len() * (item + 1), t.allocation_size()),
        }
    }

    pub(crate) fn get(&self, key: PageKey) -> Option<u32> {
        match self {
            Children::Few(v) => v.iter().find(|(k, _)| *k == key).map(|&(_, n)| n),
            Children::Many(t) => t.find(key.hash64(), |(k, _)| *k == key).map(|&(_, n)| n),
        }
    }

    pub(crate) fn insert(&mut self, key: PageKey, node: u32) {
        match self {
            Children::Few(v) if v.len() < FEW_CHILDREN => v.push((key, node)),
            Children::Few(v) => {
                let mut t = HashTable::with_capacity(v.len() * 2);
                for &(k, n) in v.iter() {
                    t.insert_unique(k.hash64(), (k, n), |(k, _)| k.hash64());
                }
                t.insert_unique(key.hash64(), (key, node), |(k, _)| k.hash64());
                *self = Children::Many(t);
            }
            Children::Many(t) => {
                t.insert_unique(key.hash64(), (key, node), |(k, _)| k.hash64());
            }
        }
    }

    pub(crate) fn remove(&mut self, key: PageKey) {
        match self {
            Children::Few(v) => {
                if let Some(i) = v.iter().position(|(k, _)| *k == key) {
                    v.swap_remove(i);
                }
            }
            Children::Many(t) => {
                if let Ok(e) = t.find_entry(key.hash64(), |(k, _)| *k == key) {
                    e.remove();
                }
            }
        }
    }

    pub(crate) fn replace(&mut self, key: PageKey, node: u32) {
        match self {
            Children::Few(v) => {
                if let Some(e) = v.iter_mut().find(|(k, _)| *k == key) {
                    e.1 = node;
                }
            }
            Children::Many(t) => {
                if let Some(e) = t.find_mut(key.hash64(), |(k, _)| *k == key) {
                    e.1 = node;
                }
            }
        }
    }

    pub(crate) fn first(&self) -> Option<u32> {
        match self {
            Children::Few(v) => v.first().map(|&(_, n)| n),
            Children::Many(t) => t.iter().next().map(|&(_, n)| n),
        }
    }

    pub(crate) fn nodes(&self) -> SmallVec<[u32; 8]> {
        match self {
            Children::Few(v) => v.iter().map(|&(_, n)| n).collect(),
            Children::Many(t) => t.iter().map(|&(_, n)| n).collect(),
        }
    }

    pub(crate) fn entries(&self) -> Vec<(PageKey, u32)> {
        match self {
            Children::Few(v) => v.to_vec(),
            Children::Many(t) => t.iter().copied().collect(),
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Node<T> {
    pub parent: u32,
    pub start: u32,
    #[cfg_attr(feature = "serde", serde(skip, default = "Children::new"))]
    pub children: Children,
    pub live: bool,
    pub data: T,
}

impl<T> std::ops::Deref for Node<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.data
    }
}
impl<T> std::ops::DerefMut for Node<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.data
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Segments<T> {
    pub entries: crate::Slab<Node<T>>,
    pub(crate) free: u32,
    pub count: u32,
}

impl<T> std::ops::Deref for Segments<T> {
    type Target = crate::Slab<Node<T>>;
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}
impl<T> std::ops::DerefMut for Segments<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.entries
    }
}
impl<T> Segments<T> {
    pub fn new(root: T) -> Self {
        let mut tree = Self {
            entries: Default::default(),
            free: NONE,
            count: 0,
        };
        tree.alloc(NONE, 0, root);
        tree.count = 0;
        tree
    }

    pub fn alloc(&mut self, parent: u32, start: u32, data: T) -> u32 {
        let node = Node {
            parent,
            start,
            data,
            children: Children::new(),
            live: true,
        };
        self.count += 1;
        if self.free != NONE {
            let id = self.free;
            self.free = self[id as usize].parent;
            self[id as usize] = node;
            id
        } else {
            assert!(self.len() < 1 << 31, "too many node IDs");
            self.entries.push(node);
            (self.len() - 1) as u32
        }
    }

    pub fn free(&mut self, n: u32) {
        debug_assert!(n != ROOT && self[n as usize].live);
        self[n as usize].live = false;
        self[n as usize].children = Children::new();
        self[n as usize].parent = self.free;
        self.free = n;
        self.count -= 1;
    }

    /// Interpose a branch without invalidating handles to the suffix.
    pub fn split(&mut self, lower: u32, upper: u32, depth: u32, first: PageKey, suffix: PageKey) {
        let parent = self[lower as usize].parent;
        self[parent as usize].children.replace(first, upper);
        self[lower as usize].parent = upper;
        self[lower as usize].start = depth;
        self[upper as usize].children.insert(suffix, lower);
    }

    pub fn bypass(&mut self, parent: u32, child: u32, first: PageKey) {
        debug_assert_eq!(self[parent as usize].children.len(), 1);
        let g = self[parent as usize].parent;
        self[child as usize].start = self[parent as usize].start;
        self[child as usize].parent = g;
        self[g as usize].children.replace(first, child);
    }
}
