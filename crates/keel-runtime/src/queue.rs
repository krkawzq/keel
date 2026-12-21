use std::cell::Cell;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering::SeqCst};

pub(crate) struct Link(Cell<*mut Link>);

impl Link {
    pub(crate) const fn new() -> Self {
        Self(Cell::new(ptr::null_mut()))
    }
}

pub(crate) struct Stack(AtomicPtr<Link>);

impl Stack {
    pub(crate) const fn new() -> Self {
        Self(AtomicPtr::new(ptr::null_mut()))
    }

    /// The caller transfers exclusive access to the link until it takes it out again.
    pub(crate) unsafe fn push(&self, node: *mut Link) {
        let mut head = self.0.load(SeqCst);
        loop {
            // SAFETY: the producer owns this node until publication.
            unsafe { (*node).0.set(head) };
            match self.0.compare_exchange_weak(head, node, SeqCst, SeqCst) {
                Ok(_) => return,
                Err(actual) => head = actual,
            }
        }
    }

    pub(crate) fn take(&self) -> *mut Link {
        self.0.swap(ptr::null_mut(), SeqCst)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.load(SeqCst).is_null()
    }
}

/// The caller owns the chain and reads each link before releasing the node.
pub(crate) unsafe fn next(node: *mut Link) -> *mut Link {
    unsafe { (*node).0.get() }
}

/// A detached stack is reversed in bounded chunks. Nothing can be
/// delivered until we reach the oldest node. Newer batches stay on the
/// producer stack until both phases finish.
#[derive(Default)]
pub(crate) struct Batch {
    pending: *mut Link,
    ready: *mut Link,
}

impl Batch {
    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_null() && self.ready.is_null()
    }

    pub(crate) fn take(&mut self, stack: &Stack) {
        debug_assert!(self.is_empty());
        self.pending = stack.take();
    }

    pub(crate) fn reverse(&mut self, limit: usize) -> bool {
        for _ in 0..limit {
            if self.pending.is_null() {
                return true;
            }
            // SAFETY: both disjoint chains were detached exclusively from the stack.
            unsafe {
                let next = next(self.pending);
                (*self.pending).0.set(self.ready);
                self.ready = self.pending;
                self.pending = next;
            }
        }
        self.pending.is_null()
    }

    pub(crate) fn pop(&mut self) -> Option<*mut Link> {
        debug_assert!(self.pending.is_null());
        if self.ready.is_null() {
            return None;
        }
        let node = self.ready;
        // SAFETY: the node still belongs to this chain until it is returned.
        self.ready = unsafe { next(node) };
        Some(node)
    }
}

pub(crate) struct Fifo {
    head: *mut Link,
    tail: *mut Link,
}

impl Fifo {
    pub(crate) const fn new() -> Self {
        Self {
            head: ptr::null_mut(),
            tail: ptr::null_mut(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.head.is_null()
    }

    pub(crate) unsafe fn push(&mut self, node: *mut Link) {
        // SAFETY: both the new link and the previous tail are exclusively owned.
        unsafe {
            (*node).0.set(ptr::null_mut());
            if self.tail.is_null() {
                self.head = node;
            } else {
                (*self.tail).0.set(node);
            }
        }
        self.tail = node;
    }

    pub(crate) fn pop(&mut self) -> Option<*mut Link> {
        if self.head.is_null() {
            return None;
        }
        let node = self.head;
        // SAFETY: the queue owns its head.
        self.head = unsafe { next(node) };
        if self.head.is_null() {
            self.tail = ptr::null_mut();
        }
        Some(node)
    }
}
