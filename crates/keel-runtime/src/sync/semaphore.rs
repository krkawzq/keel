use super::waiters::{Waiters, wake, wake_all, with_waker};
use parking_lot::Mutex;
use std::error::Error;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

/// A counting semaphore that serves waiting requests in FIFO order.
pub struct Semaphore {
    state: Mutex<State>,
}

struct State {
    available: usize,
    total: usize,
    closed: bool,
    waiters: Waiters<Request>,
}

struct Request {
    count: usize,
    waker: Option<Waker>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AcquireError;

impl fmt::Display for AcquireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("semaphore closed")
    }
}

impl Error for AcquireError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TryAcquireError {
    Closed,
    NoPermits,
}

impl fmt::Display for TryAcquireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed => AcquireError.fmt(f),
            Self::NoPermits => f.write_str("not enough semaphore permits available"),
        }
    }
}

impl Error for TryAcquireError {}

/// Returns its permits to the semaphore when dropped.
#[must_use]
pub struct Permit<'a> {
    semaphore: &'a Semaphore,
    count: usize,
}

/// Returns its permits to the semaphore when dropped and owns a reference to it.
#[must_use]
pub struct OwnedPermit {
    semaphore: Arc<Semaphore>,
    count: usize,
}

impl Semaphore {
    pub const fn new(permits: usize) -> Self {
        Self {
            state: Mutex::new(State {
                available: permits,
                total: permits,
                closed: false,
                waiters: Waiters::new(),
            }),
        }
    }

    pub async fn acquire(&self, n: usize) -> Result<Permit<'_>, AcquireError> {
        Acquire {
            semaphore: self,
            count: n,
            waiter: None,
        }
        .await
    }

    pub async fn acquire_owned(self: Arc<Self>, n: usize) -> Result<OwnedPermit, AcquireError> {
        let mut permit = Acquire {
            semaphore: &self,
            count: n,
            waiter: None,
        }
        .await?;
        let count = std::mem::take(&mut permit.count);
        drop(permit);
        Ok(OwnedPermit {
            semaphore: self,
            count,
        })
    }

    pub fn try_acquire(&self, n: usize) -> Result<Permit<'_>, TryAcquireError> {
        let mut state = self.state.lock();
        if state.closed {
            return Err(TryAcquireError::Closed);
        }
        if state.available < n || state.waiters.front().is_some() {
            return Err(TryAcquireError::NoPermits);
        }
        state.available -= n;
        Ok(Permit {
            semaphore: self,
            count: n,
        })
    }

    /// Adds permits to the total, panicking if it would overflow.
    pub fn add_permits(&self, n: usize) {
        let waker = {
            let mut state = self.state.lock();
            state.total = state
                .total
                .checked_add(n)
                .expect("semaphore permits overflow");
            state.available += n;
            state.wake_waiter()
        };
        wake(waker);
    }

    pub fn available(&self) -> usize {
        self.state.lock().available
    }

    pub fn close(&self) {
        let wakes = {
            let mut state = self.state.lock();
            state.closed = true;
            let mut wakes = Vec::new();
            while let Some(id) = state.waiters.front() {
                state.waiters.unlink(id);
                wakes.extend(state.waiters.get_mut(id).waker.take());
            }
            wakes
        };
        wake_all(wakes);
    }

    fn release(&self, n: usize) {
        if n == 0 {
            return;
        }
        let waker = {
            let mut state = self.state.lock();
            state.available += n;
            state.wake_waiter()
        };
        wake(waker);
    }
}

impl State {
    fn wake_waiter(&mut self) -> Option<Waker> {
        let id = self.waiters.front()?;
        let waiter = self.waiters.get_mut(id);
        if self.available >= waiter.count {
            waiter.waker.take()
        } else {
            None
        }
    }
}

impl Permit<'_> {
    /// Permanently removes these permits from the semaphore.
    pub fn forget(mut self) {
        self.semaphore.state.lock().total -= std::mem::take(&mut self.count);
    }
}

impl OwnedPermit {
    /// Permanently removes these permits from the semaphore.
    pub fn forget(mut self) {
        self.semaphore.state.lock().total -= std::mem::take(&mut self.count);
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.semaphore.release(self.count);
    }
}

impl Drop for OwnedPermit {
    fn drop(&mut self) {
        self.semaphore.release(self.count);
    }
}

impl fmt::Debug for Permit<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Permit")
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for OwnedPermit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedPermit")
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

struct Acquire<'a> {
    semaphore: &'a Semaphore,
    count: usize,
    waiter: Option<usize>,
}

impl<'a> Future for Acquire<'a> {
    type Output = Result<Permit<'a>, AcquireError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let (result, previous, next) =
            with_waker(&this.semaphore.state, cx.waker(), |state, update| {
                if state.closed {
                    let previous = this
                        .waiter
                        .take()
                        .and_then(|id| state.waiters.remove(id).waker);
                    return Some((Poll::Ready(Err(AcquireError)), previous, None));
                }
                if state.available >= this.count && state.waiters.front() == this.waiter {
                    let previous = this
                        .waiter
                        .take()
                        .and_then(|id| state.waiters.remove(id).waker);
                    state.available -= this.count;
                    let permit = Permit {
                        semaphore: this.semaphore,
                        count: this.count,
                    };
                    Some((Poll::Ready(Ok(permit)), previous, state.wake_waiter()))
                } else {
                    if let Some(id) = this.waiter {
                        update.register(&mut state.waiters.get_mut(id).waker)?;
                    } else {
                        let mut waker = None;
                        update.register(&mut waker)?;
                        this.waiter = Some(state.waiters.push(Request {
                            count: this.count,
                            waker,
                        }));
                    }
                    Some((Poll::Pending, None, None))
                }
            });
        wake(next);
        drop(previous);
        result
    }
}

impl Drop for Acquire<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.waiter {
            let (previous, next) = {
                let mut state = self.semaphore.state.lock();
                let previous = state.waiters.remove(id).waker;
                (previous, state.wake_waiter())
            };
            wake(next);
            drop(previous);
        }
    }
}
