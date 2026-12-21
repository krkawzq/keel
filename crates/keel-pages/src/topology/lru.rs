//! Intrusive lists over record indices. The owner decides when a record
//! is eligible and which link field to use for each independent ordering.

pub(crate) const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Links {
    pub prev: u32,
    pub next: u32,
}

impl Links {
    pub const EMPTY: Self = Self {
        prev: NONE,
        next: NONE,
    };
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Chain {
    pub head: u32,
    pub tail: u32,
    pub len: u32,
}

impl Chain {
    pub const EMPTY: Self = Self {
        head: NONE,
        tail: NONE,
        len: 0,
    };

    pub fn insert<T>(
        &mut self,
        records: &mut (impl std::ops::IndexMut<usize, Output = T> + ?Sized),
        id: u32,
        front: bool,
        link: impl Fn(&mut T) -> &mut Links,
    ) {
        let (prev, next) = if front {
            (NONE, self.head)
        } else {
            (self.tail, NONE)
        };
        if prev == NONE {
            self.head = id;
        } else {
            link(&mut records[prev as usize]).next = id;
        }
        if next == NONE {
            self.tail = id;
        } else {
            link(&mut records[next as usize]).prev = id;
        }
        *link(&mut records[id as usize]) = Links { prev, next };
        self.len += 1;
    }

    pub fn promote<T>(
        &mut self,
        records: &mut (impl std::ops::IndexMut<usize, Output = T> + ?Sized),
        id: u32,
        link: impl Fn(&mut T) -> &mut Links,
    ) {
        if self.head != id {
            self.remove(records, id, &link);
            self.insert(records, id, true, link);
        }
    }

    pub fn remove<T>(
        &mut self,
        records: &mut (impl std::ops::IndexMut<usize, Output = T> + ?Sized),
        id: u32,
        link: impl Fn(&mut T) -> &mut Links,
    ) {
        let Links { prev, next } = std::mem::replace(link(&mut records[id as usize]), Links::EMPTY);
        if prev == NONE {
            debug_assert_eq!(self.head, id);
            self.head = next;
        } else {
            link(&mut records[prev as usize]).next = next;
        }
        if next == NONE {
            debug_assert_eq!(self.tail, id);
            self.tail = prev;
        } else {
            link(&mut records[next as usize]).prev = prev;
        }
        self.len -= 1;
    }
}

impl Default for Chain {
    fn default() -> Self {
        Self::EMPTY
    }
}
