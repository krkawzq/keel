//! Append-only storage with optional cumulative write tracking. Deletions
//! recycle indices in place. Keep all mutation behind indexed access.
use std::{
    collections::HashSet,
    ops::{Deref, DerefMut, Index, IndexMut, Range},
};

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub(crate) struct Slab<T> {
    rows: Vec<T>,
    #[serde(skip)]
    dirty: Option<Box<Dirty>>,
}

#[derive(Debug)]
struct Dirty {
    base: usize,
    changed: HashSet<u32>,
    all: bool,
}

impl<T> Default for Slab<T> {
    fn default() -> Self {
        Vec::new().into()
    }
}

impl<T> From<Vec<T>> for Slab<T> {
    fn from(rows: Vec<T>) -> Self {
        Self { rows, dirty: None }
    }
}

impl<T> Slab<T> {
    pub(crate) fn start(&mut self) {
        self.dirty = Some(Box::new(Dirty {
            base: self.len(),
            changed: HashSet::new(),
            all: false,
        }));
    }

    pub(crate) fn stop(&mut self) {
        self.dirty = None;
    }

    pub(crate) fn changes(&self) -> Result<Vec<u32>, String> {
        let dirty = self.dirty.as_ref().ok_or("inactive directory capture")?;
        let end = u32::try_from(self.len()).map_err(|_| "oversized slab")?;
        if self.len() < dirty.base {
            return Err("slab shrank during capture".into());
        }
        if dirty.all {
            return Ok((0..end).collect());
        }
        let mut indices: Vec<_> = dirty.changed.iter().copied().collect();
        indices.sort_unstable();
        indices.extend(dirty.base as u32..end);
        Ok(indices)
    }

    pub(crate) fn push(&mut self, row: T) {
        self.rows.push(row);
    }

    pub(crate) fn resize(&mut self, len: usize, value: T)
    where
        T: Clone,
    {
        if len < self.len() {
            self.mark_all();
        }
        self.rows.resize(len, value);
    }

    pub(crate) fn capacity(&self) -> usize {
        self.rows.capacity()
    }

    pub(crate) fn touch(&mut self, index: usize) {
        if let Some(dirty) = &mut self.dirty
            && index < dirty.base
            && !dirty.all
        {
            dirty.changed.insert(index as u32);
        }
    }

    fn mark_all(&mut self) {
        if let Some(dirty) = &mut self.dirty {
            dirty.all = true;
        }
    }

    pub(crate) fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        (index < self.len()).then(|| &mut self[index])
    }
}

impl<T> Deref for Slab<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.rows
    }
}

impl<T> DerefMut for Slab<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.mark_all();
        &mut self.rows
    }
}

impl<T, I: std::slice::SliceIndex<[T]>> Index<I> for Slab<T> {
    type Output = I::Output;
    fn index(&self, index: I) -> &Self::Output {
        &self.rows[index]
    }
}

impl<T> IndexMut<usize> for Slab<T> {
    fn index_mut(&mut self, index: usize) -> &mut T {
        self.touch(index);
        &mut self.rows[index]
    }
}

impl<T> IndexMut<Range<usize>> for Slab<T> {
    fn index_mut(&mut self, range: Range<usize>) -> &mut [T] {
        self.mark_all();
        &mut self.rows[range]
    }
}
