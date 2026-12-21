//! Records in global MRU order form a topological ordering. An earlier
//! record identifies the parent prefix, and a bit distinguishes a second
//! span on the same segment from a branch. Local lists are projections of
//! the global list, even for equal values.
use std::io::{self, Read, Write};

use super::*;

/// Aligned blocks first appear in MRU order. A slot is only a local
/// lookup key. The wire ordinal never depends on the allocator's choice.
pub(super) struct Dictionary {
    ordinals: Vec<u32>,
    next: u32,
}

impl Dictionary {
    pub(super) fn intern(&mut self, id: u32) -> u32 {
        let ordinal = &mut self.ordinals[id as usize];
        let prev = *ordinal;
        if prev == 0 {
            self.next += 1;
            *ordinal = self.next;
        }
        prev
    }
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn word(input: &mut impl Read) -> io::Result<u32> {
    let mut raw = [0; 4];
    input.read_exact(&mut raw)?;
    Ok(u32::from_le_bytes(raw))
}

impl<S: Copy + Eq + Hash, C: MetaAttachment + 'static> PrefixTree<S, C> {
    /// Stream a prefix-closed selection in recency order. Dropping a range
    /// drops all its descendants. Only keys in included ranges are emitted.
    /// The caller encodes each (scope, value) and owns storage and integrity.
    /// The output ends with a zero-length run.
    pub fn write_snapshot<W: Write>(
        &self,
        out: &mut W,
        mut keep: impl FnMut(S, C::View<'_>) -> bool,
        mut encode: impl FnMut(&mut W, S, C::View<'_>) -> io::Result<()>,
    ) -> io::Result<IndexSize> {
        let mut ordinals = vec![0u32; self.records.len()];
        let mut dictionary = Dictionary {
            ordinals: vec![0; self.store.block_slots()],
            next: 0,
        };
        let mut size = IndexSize::default();
        let mut id = self.global.head;
        while id != NONE {
            let r = &self.records[id as usize];
            let node = &self.tree[r.end.node as usize];
            let continuation = r.segment.prev != NONE;
            let parent = if continuation {
                r.segment.prev
            } else {
                self.tree[node.parent as usize].spans.tail
            };
            let predecessor = if parent == NONE {
                0
            } else {
                ordinals[parent as usize]
            };
            if parent == NONE || predecessor != 0 {
                let value = self.value(r.value);
                if !keep(r.scope, value) {
                    id = r.global.next;
                    continue;
                }
                let start = if parent == NONE {
                    0
                } else {
                    self.records[parent as usize].end.depth
                };
                let count = r.end.depth - start;
                out.write_all(&count.to_le_bytes())?;
                out.write_all(&predecessor.to_le_bytes())?;
                out.write_all(&[u8::from(continuation)])?;
                encode(out, r.scope, value)?;
                node.keys.write_range(
                    &self.store,
                    (start - node.start) as usize,
                    count as usize,
                    out,
                    &mut dictionary,
                )?;
                size.records += 1;
                size.pages += u64::from(count);
                ordinals[id as usize] = size.records;
            }
            id = r.global.next;
        }
        out.write_all(&0u32.to_le_bytes())?;
        Ok(size)
    }

    /// Build an independent index. A failure never modifies the live index.
    /// Limits bound decoded state, including repeated keys across scopes.
    /// The caller validates the payload codec and any enclosing trailer.
    pub fn read_snapshot<R: Read>(
        input: &mut R,
        limits: IndexSize,
        decode: impl FnMut(&mut R) -> io::Result<(S, C::Value)>,
    ) -> io::Result<Self> {
        Self::read_snapshot_bounded(input, limits, usize::MAX, decode)
    }

    /// Restore with an additional [Self::active_bytes] cap. Check the
    /// charge after each aligned key block and each metadata insertion
    /// so even a single long run cannot bypass the limit.
    pub fn read_snapshot_bounded<R: Read>(
        input: &mut R,
        limits: IndexSize,
        max_bytes: usize,
        mut decode: impl FnMut(&mut R) -> io::Result<(S, C::Value)>,
    ) -> io::Result<Self> {
        let mut result = Self::default();
        let mut dictionary = Vec::new();
        loop {
            let count = word(input)?;
            if count == 0 {
                return Ok(result);
            }
            if result.global.len >= limits.records
                || result
                    .pages
                    .checked_add(u64::from(count))
                    .is_none_or(|n| n > limits.pages)
                || result.tree.len() + 2 >= 1 << 31
            {
                return Err(invalid("prefix snapshot exceeds capacity"));
            }
            let predecessor = word(input)?;
            let mut kind = [0];
            input.read_exact(&mut kind)?;
            if predecessor > result.global.len || kind[0] > 1 || (predecessor == 0 && kind[0] != 0)
            {
                return Err(invalid("invalid prefix predecessor"));
            }
            let (scope, value) = decode(input)?;
            let (parent, start) = if predecessor == 0 {
                let s = result.scopes.entry(scope).or_insert_with(|| Scope {
                    root: result.tree.alloc(ROOT, 0, Segment::default()),
                    lru: Chain::EMPTY,
                    pages: 0,
                });
                (s.root, 0)
            } else {
                let id = predecessor - 1;
                let p = &result.records[id as usize];
                if p.scope != scope || result.tree[p.end.node as usize].spans.tail != id {
                    return Err(invalid("inconsistent prefix ancestry"));
                }
                (p.end.node, p.end.depth)
            };
            let depth = start
                .checked_add(count)
                .ok_or_else(|| invalid("prefix depth overflow"))?;
            let key_budget = max_bytes
                .checked_sub(result.metadata_charge())
                .ok_or_else(|| invalid("prefix snapshot exceeds byte limit"))?;
            let node = if kind[0] == 1 {
                let n = &mut result.tree[parent as usize];
                if n.children.len() != 0 {
                    return Err(invalid("cannot extend an internal segment"));
                }
                n.keys.read_suffix(
                    &mut result.store,
                    None,
                    count as usize,
                    input,
                    key_budget,
                    &mut dictionary,
                )?;
                parent
            } else {
                let mut seg = Segment::default();
                let p = &result.tree[parent as usize];
                seg.keys.read_suffix(
                    &mut result.store,
                    Some(&p.keys),
                    count as usize,
                    input,
                    key_budget,
                    &mut dictionary,
                )?;
                let first = seg.keys.at(&result.store, 0);
                if p.children.get(first).is_some() {
                    return Err(invalid("duplicate prefix edge"));
                }
                let node = result.tree.alloc(parent, start, seg);
                result.edit_children(parent, |c| c.insert(first, node));
                node
            };
            result.pages += u64::from(count);
            result.scopes.get_mut(&scope).unwrap().pages += u64::from(count);
            result.insert_record(scope, PrefixPoint { node, depth }, value, false);
            if result.active_bytes() > max_bytes {
                return Err(invalid("prefix snapshot exceeds byte limit"));
            }
        }
    }
}
