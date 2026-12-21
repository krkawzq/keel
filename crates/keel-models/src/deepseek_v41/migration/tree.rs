//! One sparse fixed-depth tree per carried section. Tombstones are retained
//! in the revision store but never enter a leaf.
use super::{Binding, Row, host::Key};
use keel_migrate::{Offer, Transfer};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

pub(super) type Hash = [u8; 32];

pub(super) fn hash<T: Serialize>(value: T) -> Hash {
    // All call sites use fixed postcard schemas and an infallible hash sink.
    postcard::to_io(&value, Sha256::new())
        .expect("postcard hash input")
        .finalize()
        .into()
}

const LEAVES: u32 = 1 << 16;
static EMPTY: LazyLock<[Hash; 17]> = LazyLock::new(|| {
    let mut empty = [[0; 32]; 17];
    empty[0] = hash((0u8, Vec::<Row>::new()));
    for i in 1..=16 {
        empty[i] = hash((1u8, empty[i - 1], empty[i - 1]));
    }
    empty
});

#[derive(Default)]
pub(super) struct Tree {
    buckets: BTreeMap<(u16, u32), BTreeSet<Key>>,
    // One-based heap indices. Children of n are 2n and 2n+1.
    nodes: BTreeMap<(u16, u32), Hash>,
}

impl Tree {
    fn read(&self, table: u16, node: u32, level: usize) -> Hash {
        self.nodes
            .get(&(table, node))
            .copied()
            .unwrap_or(EMPTY[level])
    }

    pub(super) fn update(&mut self, rows: &BTreeMap<Key, Row>, changed: impl Iterator<Item = Key>) {
        let mut dirty = BTreeSet::new();
        for key in changed {
            let row = &rows[&key];
            let h = Sha256::digest(key);
            let id = (
                row.table.id(),
                LEAVES + u32::from(u16::from_be_bytes([h[0], h[1]])),
            );
            let bucket = self.buckets.entry(id).or_default();
            if row.image.is_some() {
                bucket.insert(key);
            } else {
                bucket.remove(&key);
            }
            dirty.insert(id);
        }
        for level in 0..=16 {
            let mut parents = BTreeSet::new();
            for id @ (table, node) in dirty {
                let digest = if level == 0 {
                    let bucket = &self.buckets[&id];
                    hash((0u8, bucket.iter().map(|k| &rows[k]).collect::<Vec<_>>()))
                } else {
                    hash((
                        1u8,
                        self.read(table, node * 2, level - 1),
                        self.read(table, node * 2 + 1, level - 1),
                    ))
                };
                self.nodes.insert(id, digest);
                parents.insert((table, node / 2));
            }
            dirty = parents;
        }
    }

    pub(super) fn root(&self, offer: &Offer<Binding>, transfer: Transfer, through: u64) -> Hash {
        let roots = (1..=super::Table::Management.id())
            .map(|t| self.read(t, 1, 16))
            .collect::<Vec<_>>();
        hash((2u8, offer, transfer, through, roots))
    }
}
