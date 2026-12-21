//! Host-side allocation metadata. The owner supplies already registered backing
//! storage and serializes operations. No allocator metadata lives in the payload.

pub(crate) mod object;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

/// A byte address relative to a rank's region. A write reservation has zero
/// valid bytes. Once committed only the first `len` bytes may be copied.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Span {
    /// Per-descriptor write identity. Zero denotes a non-directory staging range.
    pub generation: u64,
    pub offset: u64,
    pub capacity: u64,
    pub len: u64,
}

/// An arena-local capability. Neither the descriptor nor the byte address alone
/// is sufficient to free an allocation after descriptor reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocation {
    arena: u64,
    index: u32,
    generation: u64,
}

/// Occupancy in bytes, including alignment padding in the reserved total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ArenaStats {
    pub capacity_bytes: u64,
    pub reserved_bytes: u64,
    pub valid_bytes: u64,
    pub largest_free: u64,
    pub free_bytes: u64,
    pub allocations: u32,
}

/// Intrusive descriptor allocator. A released entry stores the link itself,
/// so a fixed region requires no auxiliary per-slot memory.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FixedSlotArena {
    pub(crate) fresh: u32,
    pub(crate) free_head: u32,
}

/// Minimum batch size before [`FixedSlotArena`] prefers contiguous physical runs.
pub(crate) const CONTIGUOUS_RUN_MIN: u32 = 16;

impl FixedSlotArena {
    pub(crate) fn new() -> Self {
        Self {
            fresh: 0,
            free_head: u32::MAX,
        }
    }

    pub(crate) fn take(&mut self, base: u32, len: u32, next: impl FnOnce(u32) -> u32) -> u32 {
        if self.free_head != u32::MAX {
            let slot = self.free_head;
            self.free_head = next(slot);
            slot
        } else {
            assert!(self.fresh < len, "no free descriptor");
            let slot = base + self.fresh;
            self.fresh += 1;
            slot
        }
    }

    /// Allocates `count` descriptors into `out`, preferring a contiguous run from
    /// the untouched `fresh` tail when available and sorting recycled batches into
    /// ascending physical order so downstream transport coalescing merges runs.
    pub(crate) fn take_batch(
        &mut self,
        base: u32,
        len: u32,
        count: u32,
        mut next: impl FnMut(u32) -> u32,
        out: &mut Vec<u32>,
    ) {
        if count >= CONTIGUOUS_RUN_MIN && len.saturating_sub(self.fresh) >= count {
            let start = base + self.fresh;
            self.fresh += count;
            out.reserve(count as usize);
            out.extend(start..start + count);
            return;
        }
        let before = out.len();
        out.reserve(count as usize);
        for _ in 0..count {
            out.push(self.take(base, len, &mut next));
        }
        if count >= CONTIGUOUS_RUN_MIN {
            out[before..].sort_unstable();
        }
    }

    pub(crate) fn release(&mut self, slot: u32) -> u32 {
        std::mem::replace(&mut self.free_head, slot)
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Record {
    span: Span,
}

/// Best-fit allocator for contiguous variable-size objects. All offsets are
/// multiples of one region alignment. Adjacent holes coalesce immediately.
/// Descriptors are indexed by the same fixed allocator as page tables.
#[derive(Debug)]
pub struct VarByteArena {
    identity: u64,
    by_offset: BTreeMap<u64, u64>,
    by_size: BTreeSet<(u64, u64)>,
    records: Vec<Record>,
    slots: u32,
    align: u64,
    max_object_bytes: u64,
    max_charge: u64,
    /// Number of full-size reservations that fit across all holes.
    full: u64,
    stats: ArenaStats,
}

// Only a directory image can rebind an arena to previously verified backing.
// Keep the raw descriptor format off the public allocator API.
#[cfg(feature = "serde")]
pub(crate) mod arena_image {
    use super::*;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(remote = "VarByteArena")]
    struct Image {
        #[serde(skip)]
        identity: u64,
        by_offset: BTreeMap<u64, u64>,
        by_size: BTreeSet<(u64, u64)>,
        records: Vec<Record>,
        slots: u32,
        align: u64,
        max_object_bytes: u64,
        max_charge: u64,
        full: u64,
        stats: ArenaStats,
    }

    #[derive(Serialize)]
    struct Export<'a>(#[serde(with = "Image")] &'a VarByteArena);

    #[derive(Deserialize)]
    struct Import(#[serde(with = "Image")] VarByteArena);

    pub(crate) fn serialize<S: Serializer>(
        arena: &Option<Box<VarByteArena>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        arena.as_deref().map(Export).serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Box<VarByteArena>>, D::Error> {
        Ok(Option::<Import>::deserialize(deserializer)?.map(|arena| Box::new(arena.0)))
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

impl VarByteArena {
    #[cfg(feature = "serde")]
    pub(crate) fn restore_identity(&mut self, slots: u32) -> Result<(), String> {
        if self.slots != slots
            || self.records.len() > slots as usize
            || !self.align.is_power_of_two()
            || self.max_charge == 0
            || self.max_object_bytes.checked_next_multiple_of(self.align) != Some(self.max_charge)
        {
            return Err("invalid byte arena geometry".into());
        }
        self.identity = NEXT_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| "arena identity space exhausted")?;
        Ok(())
    }

    /// The backing base must be aligned by the caller. A partial alignment
    /// unit at the end is excluded from the usable capacity.
    pub fn new(slots: u32, bytes: u64, align: u64, max_object_bytes: u64) -> Option<Self> {
        if !align.is_power_of_two() || max_object_bytes == 0 {
            return None;
        }
        let capacity_bytes = bytes & !(align - 1);
        let max_charge = max_object_bytes.checked_next_multiple_of(align)?;
        if (slots == 0) != (bytes == 0) || (slots > 0 && capacity_bytes < max_charge) {
            return None;
        }
        // Allocation tokens from another region or a lost backing cannot
        // identify a new object, even if its descriptor and generation match.
        let identity = NEXT_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .ok()?;
        let mut arena = Self {
            identity,
            by_offset: BTreeMap::new(),
            by_size: BTreeSet::new(),
            records: Vec::new(),
            slots,
            align,
            max_object_bytes,
            max_charge,
            full: 0,
            stats: ArenaStats {
                capacity_bytes,
                free_bytes: capacity_bytes,
                ..ArenaStats::default()
            },
        };
        arena.add_hole(0, capacity_bytes);
        Some(arena)
    }

    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            largest_free: self.by_size.last().map_or(0, |p| p.0),
            ..self.stats
        }
    }

    pub fn max_object_bytes(&self) -> u64 {
        self.max_object_bytes
    }

    pub fn alignment(&self) -> u64 {
        self.align
    }

    /// Physical charge for a particular payload or write reservation.
    pub fn charge(&self, bytes: u64) -> Option<u64> {
        (bytes != 0 && bytes <= self.max_object_bytes).then(|| bytes.next_multiple_of(self.align))
    }

    pub fn can_fit(&self, bytes: u64) -> bool {
        self.stats.allocations < self.slots
            && self
                .charge(bytes)
                .is_some_and(|size| self.by_size.last().is_some_and(|h| h.0 >= size))
    }

    /// Full-size admission is constant time. Exact-size probes may examine
    /// several holes, but stop as soon as the requested count fits.
    pub(crate) fn available(&self, charge: u64, limit: u32) -> u32 {
        if charge == self.max_charge {
            return self.full.min(u64::from(limit)) as u32;
        }
        let mut count = 0u64;
        for &(size, _) in self.by_size.iter().rev() {
            if size < charge {
                break;
            }
            count += size / charge;
            if count >= u64::from(limit) {
                return limit;
            }
        }
        count as u32
    }

    fn add_hole(&mut self, start: u64, bytes: u64) {
        if bytes != 0 {
            self.by_offset.insert(start, bytes);
            self.by_size.insert((bytes, start));
            self.full += bytes / self.max_charge;
        }
    }

    fn remove_hole(&mut self, start: u64, bytes: u64) {
        self.by_offset.remove(&start);
        self.by_size.remove(&(bytes, start));
        self.full -= bytes / self.max_charge;
    }

    fn give_back(&mut self, mut start: u64, mut bytes: u64) {
        if bytes == 0 {
            return;
        }
        self.stats.reserved_bytes -= bytes;
        self.stats.free_bytes += bytes;
        if let Some((&p, &n)) = self.by_offset.range(..start).next_back()
            && p + n == start
        {
            self.remove_hole(p, n);
            start = p;
            bytes += n;
        }
        if let Some(&n) = self.by_offset.get(&(start + bytes)) {
            self.remove_hole(start + bytes, n);
            bytes += n;
        }
        self.add_hole(start, bytes);
    }

    /// Reserves space for the indicated free descriptor. The returned identity
    /// is valid only in this arena and up to its first successful release.
    pub fn reserve(&mut self, index: u32, capacity: u64) -> Option<Allocation> {
        let bytes = self.charge(capacity)?;
        let &(_, offset) = self.by_size.range((bytes, 0)..).next()?;
        self.reserve_at(
            index,
            Span {
                generation: 0,
                offset,
                capacity,
                len: 0,
            },
        )
    }

    /// Reserves an exact range from a verified inventory. Reject overlaps and
    /// partially committed objects before changing either free-space index.
    pub(crate) fn restore(&mut self, index: u32, span: Span) -> Option<Allocation> {
        if span.len == 0 || span.capacity != span.len {
            return None;
        }
        self.reserve_at(index, span)
    }

    fn reserve_at(&mut self, index: u32, span: Span) -> Option<Allocation> {
        let start = span.offset;
        if index >= self.slots || !start.is_multiple_of(self.align) {
            return None;
        }
        let bytes = self.charge(span.capacity)?;
        let end = start.checked_add(bytes)?;
        let (&hole, &size) = self.by_offset.range(..=start).next_back()?;
        if end > hole + size {
            return None;
        }
        let i = index as usize;
        if self.records.len() <= i {
            self.records.resize(i + 1, Record::default());
        }
        let rec = &mut self.records[i];
        if rec.span.capacity != 0 {
            return None;
        }
        let generation = rec.span.generation.checked_add(1)?;
        rec.span = Span { generation, ..span };
        self.remove_hole(hole, size);
        self.add_hole(hole, start - hole);
        self.add_hole(end, hole + size - end);
        self.stats.reserved_bytes += bytes;
        self.stats.free_bytes -= bytes;
        self.stats.valid_bytes += span.len;
        self.stats.allocations += 1;
        Some(Allocation {
            arena: self.identity,
            index,
            generation,
        })
    }

    pub(crate) fn allocation(&self, index: u32) -> Option<Allocation> {
        let rec = self.records.get(index as usize)?;
        (rec.span.capacity != 0).then_some(Allocation {
            arena: self.identity,
            index,
            generation: rec.span.generation,
        })
    }

    pub fn span(&self, id: Allocation) -> Option<Span> {
        let rec = self.records.get(id.index as usize)?;
        (id.arena == self.identity
            && rec.span.generation == id.generation
            && rec.span.capacity != 0)
            .then_some(rec.span)
    }

    pub(crate) fn at(&self, index: u32) -> Option<Span> {
        self.span(self.allocation(index)?)
    }

    /// Publish the length after the writer has stopped. Excess aligned space
    /// becomes reusable immediately. Reject stale and duplicate commits.
    pub fn commit(&mut self, id: Allocation, len: u64) -> Option<Span> {
        let old = self.span(id)?;
        if old.len != 0 || len > old.capacity {
            return None;
        }
        let charge = self.charge(len)?;
        let excess = self.charge(old.capacity)? - charge;
        let span = Span {
            generation: id.generation,
            offset: old.offset,
            capacity: len,
            len,
        };
        self.records[id.index as usize].span = span;
        self.stats.valid_bytes += len;
        self.give_back(old.offset + charge, excess);
        Some(span)
    }

    /// Revoke an immutable state after exclusive takeover. All outstanding
    /// readers must already be fenced. The writer inherits the committed
    /// capacity and a fresh generation, never adjacent allocations.
    pub(crate) fn reopen(&mut self, id: Allocation) -> Option<Allocation> {
        let old = self.span(id)?;
        if old.len == 0 {
            return None;
        }
        let rec = &mut self.records[id.index as usize];
        rec.span.generation = rec.span.generation.checked_add(1)?;
        rec.span.len = 0;
        self.stats.valid_bytes -= old.len;
        Some(Allocation {
            arena: self.identity,
            index: id.index,
            generation: rec.span.generation,
        })
    }

    pub fn release(&mut self, id: Allocation) -> bool {
        let Some(span) = self.span(id) else {
            return false;
        };
        self.records[id.index as usize].span = Span {
            generation: id.generation,
            ..Span::default()
        };
        self.stats.valid_bytes -= span.len;
        self.stats.allocations -= 1;
        self.give_back(
            span.offset,
            self.charge(span.capacity).expect("live reservation"),
        );
        true
    }

    /// Cross-check descriptor ranges, occupancy and both free-space indexes.
    pub fn check_invariants(&self) -> Result<(), String> {
        if self.by_offset.len() != self.by_size.len() {
            return Err("free interval index sizes disagree".into());
        }
        let mut intervals = Vec::new();
        let mut full = 0;
        let mut free = 0;
        let mut prev_end = None;
        for (&offset, &len) in &self.by_offset {
            if len == 0 || prev_end == Some(offset) || !self.by_size.contains(&(len, offset)) {
                return Err(format!("invalid hole at {offset}"));
            }
            intervals.push((offset, len));
            full += len / self.max_charge;
            free += len;
            prev_end = Some(offset + len);
        }
        let mut valid = 0;
        let mut live = 0;
        for rec in &self.records {
            let span = rec.span;
            if span.capacity == 0 {
                continue;
            }
            if rec.span.generation == 0 || (span.len != 0 && span.len != span.capacity) {
                return Err("invalid allocation record".into());
            }
            intervals.push((
                span.offset,
                self.charge(span.capacity).ok_or("invalid capacity")?,
            ));
            valid += span.len;
            live += 1;
        }
        intervals.sort_unstable();
        let mut end = 0u64;
        for (offset, bytes) in intervals {
            if offset != end || !bytes.is_multiple_of(self.align) {
                return Err(format!(
                    "misaligned, missing or overlapping extent at {offset}"
                ));
            }
            end = end.checked_add(bytes).ok_or("extent overflow")?;
        }
        if end != self.stats.capacity_bytes
            || full != self.full
            || free != self.stats.free_bytes
            || end - free != self.stats.reserved_bytes
            || valid != self.stats.valid_bytes
            || live != self.stats.allocations
        {
            return Err("arena occupancy mismatch".into());
        }
        Ok(())
    }
}
