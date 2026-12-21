//! Column storage and the handles embedded in a topology record.
use super::lru::NONE;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

/// Storage policy for one logical value per live record. Trees call
/// [Self::attach] once for each new range, and [Self::detach] when that
/// assignment is replaced or evicted. Dropping the column drops its values.
///
/// Implementations must keep handles stable across unrelated edits and
/// support infallible reads of live handles. The two byte counters measure
/// additional storage beyond the handle, which the tree already counts.
/// Compose columns with tuples to keep independent storage policies.
pub trait MetaAttachment: Default {
    /// Owned input supplied by the writer.
    type Value;
    /// Stored inside the record.
    type Handle: Copy;
    /// A cheap read-only projection, e.g. a timestamp or a borrowed string.
    type View<'a>: Copy
    where
        Self: 'a;
    fn attach(&mut self, value: Self::Value) -> Self::Handle;
    /// A stale handle never resolves to another assignment.
    fn read(&self, handle: Self::Handle) -> Option<Self::View<'_>>;
    /// Return false when a handle is stale and leave the column intact.
    fn detach(&mut self, handle: Self::Handle) -> bool;
    fn active_bytes(&self) -> usize;
    fn memory(&self) -> usize;
}

/// Inline a small value in the record itself. No separate column allocation
/// or handle lookup is needed for timestamp and counter workloads.
pub struct Inline<T>(PhantomData<T>);

impl<T> Default for Inline<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: Copy> MetaAttachment for Inline<T> {
    type Value = T;
    type Handle = T;
    type View<'a>
        = T
    where
        Self: 'a;

    fn attach(&mut self, value: T) -> T {
        value
    }
    fn read(&self, handle: T) -> Option<T> {
        Some(handle)
    }
    fn detach(&mut self, _: T) -> bool {
        true
    }
    fn active_bytes(&self) -> usize {
        0
    }
    fn memory(&self) -> usize {
        0
    }
}

impl<A: MetaAttachment, B: MetaAttachment> MetaAttachment for (A, B) {
    type Value = (A::Value, B::Value);
    type Handle = (A::Handle, B::Handle);
    type View<'a>
        = (A::View<'a>, B::View<'a>)
    where
        Self: 'a;

    fn attach(&mut self, (a, b): Self::Value) -> Self::Handle {
        (self.0.attach(a), self.1.attach(b))
    }
    fn read(&self, (a, b): Self::Handle) -> Option<Self::View<'_>> {
        Some((self.0.read(a)?, self.1.read(b)?))
    }
    fn detach(&mut self, (a, b): Self::Handle) -> bool {
        if self.read((a, b)).is_none() {
            return false;
        }
        self.0.detach(a) && self.1.detach(b)
    }
    fn active_bytes(&self) -> usize {
        self.0.active_bytes() + self.1.active_bytes()
    }
    fn memory(&self) -> usize {
        self.0.memory() + self.1.memory()
    }
}

/// A process-local metadata reference. A restored or independent column
/// has a distinct identity even when it contains the same logical records.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct RecordId {
    column: u64,
    row: u32,
    generation: u32,
}

enum Row<T> {
    Live { generation: u32, value: T },
    Free { generation: u32, next: u32 },
}

/// A typed side table for host-owned values. Move a [RecordId] with the
/// topology record on a split or merge. Removing the record releases its
/// value immediately, including any resources owned by its destructor.
///
/// Use [Self::get] for references that may have expired. Operations are
/// O(1) amortized and never depend on physical pool admission or eviction.
pub struct MetaColumn<T> {
    id: u64,
    rows: Vec<Row<T>>,
    free: u32,
    len: usize,
}

impl<T> Default for MetaColumn<T> {
    fn default() -> Self {
        static NEXT_COLUMN: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT_COLUMN
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .expect("metadata column identities exhausted"),
            rows: Vec::new(),
            free: NONE,
            len: 0,
        }
    }
}

impl<T> MetaColumn<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn insert(&mut self, value: T) -> RecordId {
        let (row, generation) = if self.free == NONE {
            assert!(self.rows.len() < NONE as usize, "metadata rows exhausted");
            let row = self.rows.len() as u32;
            self.rows.push(Row::Live {
                generation: 1,
                value,
            });
            (row, 1)
        } else {
            let row = self.free;
            let Row::Free { generation, next } = self.rows[row as usize] else {
                unreachable!("free list contains a live row");
            };
            self.free = next;
            self.rows[row as usize] = Row::Live { generation, value };
            (row, generation)
        };
        self.len += 1;
        RecordId {
            column: self.id,
            row,
            generation,
        }
    }

    pub fn get(&self, id: RecordId) -> Option<&T> {
        match self.rows.get(id.row as usize)? {
            Row::Live { generation, value }
                if id.column == self.id && id.generation == *generation =>
            {
                Some(value)
            }
            _ => None,
        }
    }

    pub fn get_mut(&mut self, id: RecordId) -> Option<&mut T> {
        match self.rows.get_mut(id.row as usize)? {
            Row::Live { generation, value }
                if id.column == self.id && id.generation == *generation =>
            {
                Some(value)
            }
            _ => None,
        }
    }

    pub fn remove(&mut self, id: RecordId) -> Option<T> {
        self.get(id)?;
        let free = Row::Free {
            generation: id.generation.saturating_add(1),
            next: self.free,
        };
        let Row::Live { value, .. } = std::mem::replace(&mut self.rows[id.row as usize], free)
        else {
            unreachable!("checked live row");
        };
        // Retire an exhausted slot so no stale handle can become live again.
        if id.generation != u32::MAX {
            self.free = id.row;
        }
        self.len -= 1;
        Some(value)
    }
}

impl<T> MetaAttachment for MetaColumn<T> {
    type Value = T;
    type Handle = RecordId;
    type View<'a>
        = &'a T
    where
        Self: 'a;

    fn attach(&mut self, value: T) -> RecordId {
        self.insert(value)
    }
    fn read(&self, id: RecordId) -> Option<&T> {
        self.get(id)
    }
    fn detach(&mut self, id: RecordId) -> bool {
        self.remove(id).is_some()
    }
    fn active_bytes(&self) -> usize {
        self.len * size_of::<Row<T>>()
    }
    fn memory(&self) -> usize {
        self.rows.capacity() * size_of::<Row<T>>()
    }
}
