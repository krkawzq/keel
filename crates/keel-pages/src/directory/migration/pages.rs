//! Page keys dominate sequential segments. A block carries a complete row
//! whenever slab indices, owners or generations depart from a linear run.
//! Each block stands alone, so appending pages preserves preceding blocks.
use super::*;
use serde::{
    Deserializer, Serializer,
    de::{DeserializeSeed, Error, SeqAccess, Visitor},
    ser::SerializeSeq,
};
use std::fmt;

const BLOCK: usize = 512;
pub(super) const SCRATCH: usize = 64 * 1024;

pub(super) struct Blocks<'a>(pub(super) &'a Directory);
#[derive(Default)]
pub(super) struct Rows {
    pages: Vec<Page>,
    incarnations: Vec<u64>,
    parents: Vec<u64>,
}

impl Rows {
    pub(super) fn install(self, dir: &mut Directory) {
        dir.pages = self.pages.into();
        dir.page_incarnations = self.incarnations.into();
        dir.page_parent_incarnations = self.parents.into();
    }
}

fn successor(last: &Page, id: u32, key: PageKey) -> Option<Page> {
    Some(Page {
        key_lo: key.0 as u64,
        key_hi: (key.0 >> 64) as u64,
        prev: id.checked_sub(1)?,
        link: id.checked_add(1)?,
        depth: last.depth.checked_add(1)?,
        copies: last.copies.map(|slot| slot.saturating_add(1)),
        more: NONE,
    })
}

impl Blocks<'_> {
    fn follows(&self, id: usize) -> bool {
        let dir = self.0;
        let p = &dir.pages[id];
        let last = dir.page_incarnations[id - 1];
        let Some(expected) = successor(&dir.pages[id - 1], id as u32, p.key()) else {
            return false;
        };
        p.prev == expected.prev
            && p.link == expected.link
            && p.depth == expected.depth
            && p.copies == expected.copies
            && p.more == expected.more
            && dir.page_parent_incarnations[id] == last
            && Some(dir.page_incarnations[id]) == last.checked_add(1)
    }
}

struct Bytes<'a>(&'a [u8]);
impl Serialize for Bytes<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(self.0)
    }
}

impl Serialize for Blocks<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let dir = self.0;
        let n = dir.pages.len();
        if n > END as usize
            || n != dir.page_incarnations.len()
            || n != dir.page_parent_incarnations.len()
        {
            return Err(serde::ser::Error::custom("invalid page slab lengths"));
        }
        let mut blocks = s.serialize_seq(Some(n.div_ceil(BLOCK)))?;
        let mut bytes = Vec::with_capacity(SCRATCH);
        for base in (0..n).step_by(BLOCK) {
            bytes.clear();
            let end = n.min(base + BLOCK);
            let mut first = base;
            while first < end {
                let mut stop = first + 1;
                while stop < end && self.follows(stop) {
                    stop += 1;
                }
                let row = (
                    (stop - first) as u16,
                    &dir.pages[first],
                    dir.page_incarnations[first],
                    dir.page_parent_incarnations[first],
                );
                postcard::to_io(&row, &mut bytes).map_err(serde::ser::Error::custom)?;
                for page in &dir.pages[first + 1..stop] {
                    bytes.extend_from_slice(&page.key().0.to_le_bytes());
                }
                first = stop;
            }
            if bytes.len() > SCRATCH {
                return Err(serde::ser::Error::custom("oversized page block"));
            }
            blocks.serialize_element(&Bytes(&bytes))?;
        }
        blocks.end()
    }
}

impl<'de> Deserialize<'de> for Rows {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_seq(Self::default())
    }
}

impl<'de> Visitor<'de> for Rows {
    type Value = Self;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("page blocks")
    }
    fn visit_seq<A: SeqAccess<'de>>(mut self, mut seq: A) -> Result<Self, A::Error> {
        let n = seq
            .size_hint()
            .filter(|&len| len <= END as usize / BLOCK)
            .ok_or_else(|| A::Error::custom("invalid page block count"))?;
        self.pages
            .try_reserve_exact(n * BLOCK + (n * BLOCK / 32).min(1 << 20))
            .map_err(A::Error::custom)?;
        self.incarnations
            .try_reserve_exact(n * BLOCK + (n * BLOCK / 32).min(1 << 20))
            .map_err(A::Error::custom)?;
        self.parents
            .try_reserve_exact(n * BLOCK + (n * BLOCK / 32).min(1 << 20))
            .map_err(A::Error::custom)?;
        for i in 0..n {
            seq.next_element_seed(&mut self)?
                .ok_or_else(|| A::Error::custom("missing page block"))?;
            if i + 1 < n && self.pages.len() != (i + 1) * BLOCK {
                return Err(A::Error::custom("short interior page block"));
            }
        }
        Ok(self)
    }
}

impl<'de> DeserializeSeed<'de> for &mut Rows {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        // A temporary byte buffer lets postcard reuse the same streaming
        // scratch space for every block, irrespective of directory size.
        d.deserialize_byte_buf(self)
    }
}

impl<'de> Visitor<'de> for &mut Rows {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("page runs")
    }
    fn visit_bytes<E: Error>(self, mut data: &[u8]) -> Result<(), E> {
        if data.is_empty() || data.len() > SCRATCH {
            return Err(E::custom("invalid page block length"));
        }
        let limit = self.pages.len() + BLOCK;
        while !data.is_empty() {
            let ((len, first, inc, parent), tail) =
                postcard::take_from_bytes::<(u16, Page, u64, u64)>(data).map_err(E::custom)?;
            if len == 0 || len as usize > limit - self.pages.len() {
                return Err(E::custom("invalid page run"));
            }
            self.pages.push(first);
            self.incarnations.push(inc);
            self.parents.push(parent);
            data = tail;
            for i in 1..len {
                let (key, tail) = data
                    .split_first_chunk::<16>()
                    .ok_or_else(|| E::custom("truncated page keys"))?;
                data = tail;
                let key = PageKey(u128::from_le_bytes(*key));
                let page = successor(self.pages.last().unwrap(), self.pages.len() as u32, key)
                    .ok_or_else(|| E::custom("invalid page step"))?;
                let generation = inc
                    .checked_add(u64::from(i))
                    .ok_or_else(|| E::custom("page generation overflow"))?;
                self.pages.push(page);
                self.incarnations.push(generation);
                self.parents.push(generation - 1);
            }
        }
        Ok(())
    }
}
