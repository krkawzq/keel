//! First-in first-out queues with three priority classes.

use std::collections::VecDeque;

use crate::batch::Priority;

pub(crate) struct PrioQueue<T> {
    classes: [VecDeque<T>; 3],
}

impl<T> Default for PrioQueue<T> {
    fn default() -> Self {
        PrioQueue {
            classes: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
        }
    }
}

impl<T> PrioQueue<T> {
    pub fn push(&mut self, prio: Priority, item: T) {
        self.classes[prio.index()].push_back(item);
    }

    /// Oldest item of the most urgent nonempty class.
    pub fn pop(&mut self) -> Option<T> {
        self.classes.iter_mut().find_map(VecDeque::pop_front)
    }

    /// Oldest item of class `class`.
    pub fn front_mut(&mut self, class: usize) -> Option<&mut T> {
        self.classes[class].front_mut()
    }

    /// Like [`pop`](Self::pop), restricted to class `class`.
    pub fn pop_class(&mut self, class: usize) -> Option<T> {
        self.classes[class].pop_front()
    }

    pub fn is_empty(&self) -> bool {
        self.classes.iter().all(VecDeque::is_empty)
    }

    /// Keeps the items `keep` accepts, in order; moves the others to `out`.
    pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool, out: &mut Vec<T>) {
        for class in &mut self.classes {
            for _ in 0..class.len() {
                let item = class.pop_front().expect("initial queue length");
                if keep(&item) {
                    class.push_back(item)
                } else {
                    out.push(item)
                }
            }
        }
    }
}
