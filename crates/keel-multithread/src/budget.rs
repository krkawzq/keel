use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use parking_lot::Mutex;

use crate::task::wake;

/// A shared, asynchronous byte budget. Pending positive requests are served in FIFO order.
#[derive(Clone)]
pub struct Budget(Arc<Inner>);

struct Inner {
    capacity: usize,
    state: Mutex<State>,
}

struct State {
    available: usize,
    next: u64,
    waiting: VecDeque<Waiter>,
}

struct Waiter {
    id: u64,
    bytes: usize,
    waker: Option<Waker>,
}

impl State {
    fn next_waker(&mut self) -> Option<Waker> {
        self.waiting
            .front_mut()
            .filter(|waiter| waiter.bytes <= self.available)
            .and_then(|head| head.waker.take())
    }
}

impl Budget {
    pub fn new(capacity: usize) -> Self {
        Self(Arc::new(Inner {
            capacity,
            state: Mutex::new(State {
                available: capacity,
                next: 0,
                waiting: VecDeque::new(),
            }),
        }))
    }

    pub fn capacity(&self) -> usize {
        self.0.capacity
    }

    pub fn available(&self) -> usize {
        self.0.state.lock().available
    }

    /// Reserve immediately without parking a worker or bypassing queued waiters.
    /// A request larger than the budget can never be satisfied.
    pub fn try_acquire(&self, bytes: usize) -> Result<Option<BudgetPermit>, BudgetError> {
        if bytes > self.capacity() {
            return Err(BudgetError {
                requested: bytes,
                capacity: self.capacity(),
            });
        }
        let mut state = self.0.state.lock();
        if bytes > state.available || (bytes != 0 && !state.waiting.is_empty()) {
            return Ok(None);
        }
        state.available -= bytes;
        Ok(Some(BudgetPermit {
            budget: self.0.clone(),
            bytes,
        }))
    }

    /// Waits for a permit owning this many bytes. Dropping the future loses its place in line.
    pub fn acquire(
        &self,
        bytes: usize,
    ) -> impl Future<Output = Result<BudgetPermit, BudgetError>> + use<> {
        Acquire {
            budget: self.0.clone(),
            bytes,
            id: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BudgetError {
    pub requested: usize,
    pub capacity: usize,
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "requested {} bytes from a {}-byte budget",
            self.requested, self.capacity
        )
    }
}

impl std::error::Error for BudgetError {}

/// Returns its reserved capacity on drop.
#[must_use = "the budget is held only while the permit is alive"]
pub struct BudgetPermit {
    budget: Arc<Inner>,
    bytes: usize,
}

impl BudgetPermit {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl fmt::Debug for BudgetPermit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BudgetPermit")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Drop for BudgetPermit {
    fn drop(&mut self) {
        let next = {
            let mut state = self.budget.state.lock();
            state.available += self.bytes;
            state.next_waker()
        };
        if let Some(waker) = next {
            wake(waker);
        }
    }
}

struct Acquire {
    budget: Arc<Inner>,
    bytes: usize,
    id: Option<u64>,
}

impl Future for Acquire {
    type Output = Result<BudgetPermit, BudgetError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let acquire = self.get_mut();
        let capacity = acquire.budget.capacity;
        let bytes = acquire.bytes;
        if bytes > capacity {
            return Poll::Ready(Err(BudgetError {
                requested: bytes,
                capacity,
            }));
        }
        let waker = cx.waker().clone();
        let mut state = acquire.budget.state.lock();
        let first = state.waiting.front().map(|waiter| waiter.id);
        if bytes == 0 || (first == acquire.id && state.available >= bytes) {
            let waiter = acquire.id.take().and_then(|_| state.waiting.pop_front());
            state.available -= bytes;
            let next = state.next_waker();
            drop(state);
            if let Some(waker) = next {
                wake(waker);
            }
            let permit = BudgetPermit {
                budget: acquire.budget.clone(),
                bytes,
            };
            drop(waiter);
            return Poll::Ready(Ok(permit));
        }

        if let Some(id) = acquire.id {
            let waiter = state
                .waiting
                .iter_mut()
                .find(|waiter| waiter.id == id)
                .unwrap();
            let old = waiter.waker.replace(waker);
            drop(state);
            drop(old);
        } else {
            let id = state.next;
            state.next += 1;
            state.waiting.push_back(Waiter {
                id,
                bytes,
                waker: Some(waker),
            });
            acquire.id = Some(id);
        }
        Poll::Pending
    }
}

impl Drop for Acquire {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            let (waiter, next) = {
                let mut state = self.budget.state.lock();
                let index = state
                    .waiting
                    .iter()
                    .position(|waiter| waiter.id == id)
                    .unwrap();
                let waiter = state.waiting.remove(index);
                (waiter, state.next_waker())
            };
            if let Some(waker) = next {
                wake(waker);
            }
            drop(waiter);
        }
    }
}
