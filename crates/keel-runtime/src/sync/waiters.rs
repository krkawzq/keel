use parking_lot::Mutex;
use std::borrow::Borrow;
use std::task::Waker;

type Link = Option<usize>;

struct Node<T> {
    value: T,
    prev: Link,
    next: Link,
    queued: bool,
}

enum Slot<T> {
    Live(Node<T>),
    Free(Link),
}

/// A FIFO linked by slab indices so dropping a future can unlink it directly.
pub(super) struct Waiters<T> {
    slots: Vec<Slot<T>>,
    free: Link,
    head: Link,
    tail: Link,
}

impl<T> Waiters<T> {
    pub(super) const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: None,
            head: None,
            tail: None,
        }
    }

    pub(super) fn front(&self) -> Link {
        self.head
    }

    pub(super) fn push(&mut self, value: T) -> usize {
        let node = Slot::Live(Node {
            value,
            prev: self.tail,
            next: None,
            queued: true,
        });
        let id = if let Some(id) = self.free {
            let Slot::Free(next) = std::mem::replace(&mut self.slots[id], node) else {
                unreachable!();
            };
            self.free = next;
            id
        } else {
            self.slots.push(node);
            self.slots.len() - 1
        };
        if let Some(tail) = self.tail {
            self.node(tail).next = Some(id);
        } else {
            self.head = Some(id);
        }
        self.tail = Some(id);
        id
    }

    pub(super) fn get_mut(&mut self, id: usize) -> &mut T {
        &mut self.node(id).value
    }

    /// Keeps the result available to the future after removing it from the FIFO.
    pub(super) fn unlink(&mut self, id: usize) {
        let node = self.node(id);
        if !node.queued {
            return;
        }
        node.queued = false;
        let (prev, next) = (node.prev, node.next);
        if let Some(prev) = prev {
            self.node(prev).next = next;
        } else {
            self.head = next;
        }
        if let Some(next) = next {
            self.node(next).prev = prev;
        } else {
            self.tail = prev;
        }
    }

    pub(super) fn remove(&mut self, id: usize) -> T {
        self.unlink(id);
        let Slot::Live(node) = std::mem::replace(&mut self.slots[id], Slot::Free(self.free)) else {
            unreachable!();
        };
        self.free = Some(id);
        node.value
    }

    fn node(&mut self, id: usize) -> &mut Node<T> {
        let Slot::Live(node) = &mut self.slots[id] else {
            unreachable!();
        };
        node
    }
}

pub(super) fn wake(waker: Option<Waker>) {
    if let Some(waker) = waker {
        waker.wake();
    }
}

pub(super) fn wake_all(wakers: Vec<Waker>) {
    for waker in wakers {
        waker.wake();
    }
}

pub(super) struct WakerUpdate<'a, W> {
    current: &'a Waker,
    replacement: Option<W>,
    previous: Option<W>,
}

impl<W: Borrow<Waker>> WakerUpdate<'_, W> {
    /// Returns None when a replacement must be cloned before retrying.
    pub(super) fn register(&mut self, slot: &mut Option<W>) -> Option<()> {
        if slot
            .as_ref()
            .is_some_and(|old| old.borrow().will_wake(self.current))
        {
            return Some(());
        }
        self.previous = slot.replace(self.replacement.take()?);
        Some(())
    }
}

/// The waker's clone and drop can run user code. Retry the state check after
/// cloning so readiness and registration stay atomic under the same lock.
pub(super) fn with_waker<S, T, W: Borrow<Waker> + From<Waker>>(
    state: &Mutex<S>,
    current: &Waker,
    mut operation: impl FnMut(&mut S, &mut WakerUpdate<'_, W>) -> Option<T>,
) -> T {
    let mut update = WakerUpdate {
        current,
        replacement: None,
        previous: None,
    };
    loop {
        let outcome = operation(&mut state.lock(), &mut update);
        if let Some(result) = outcome {
            return result;
        }
        update.replacement = Some(current.clone().into());
    }
}
