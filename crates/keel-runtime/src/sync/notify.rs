use super::waiters::{Waiters, wake, wake_all, with_waker};
use parking_lot::Mutex;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

/// A notification with one stored permit when no waiter is registered.
pub struct Notify {
    state: Mutex<State>,
}

struct State {
    permit: bool,
    broadcast: u64,
    waiters: Waiters<Waiter>,
}

struct Waiter {
    waker: Option<Waker>,
    notified_one: bool,
}

#[must_use = "futures do nothing unless polled"]
pub struct Notified<'a> {
    notify: &'a Notify,
    broadcast: u64,
    waiter: Option<usize>,
    done: bool,
}

impl Notify {
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(State {
                permit: false,
                broadcast: 0,
                waiters: Waiters::new(),
            }),
        }
    }

    pub fn notified(&self) -> Notified<'_> {
        Notified {
            notify: self,
            broadcast: self.state.lock().broadcast,
            waiter: None,
            done: false,
        }
    }

    /// Notifies one polled waiter or stores a single permit for a later poll.
    pub fn notify_one(&self) {
        let waker = self.state.lock().notify_one();
        wake(waker);
    }

    /// Notifies all already-created futures, including those not yet polled.
    pub fn notify_waiters(&self) {
        wake_all(self.take_waiters());
    }

    /// Lifecycle completion is also called from cancellation and cleanup paths.
    /// One misbehaving raw waker must not prevent the other observers from waking.
    pub(crate) fn notify_waiters_isolated(&self) {
        for waker in self.take_waiters() {
            let _ = crate::task::caught(|| waker.wake());
        }
    }

    fn take_waiters(&self) -> Vec<Waker> {
        let mut state = self.state.lock();
        // New futures snapshot this counter at creation, so an unpolled
        // future observes a broadcast without occupying a queue slot.
        state.broadcast = state.broadcast.wrapping_add(1);
        let mut wakes = Vec::new();
        while let Some(id) = state.waiters.front() {
            state.waiters.unlink(id);
            wakes.extend(state.waiters.get_mut(id).waker.take());
        }
        wakes
    }
}

impl Default for Notify {
    fn default() -> Self {
        Self::new()
    }
}

impl State {
    fn notify_one(&mut self) -> Option<Waker> {
        if let Some(id) = self.waiters.front() {
            self.waiters.unlink(id);
            let waiter = self.waiters.get_mut(id);
            waiter.notified_one = true;
            waiter.waker.take()
        } else {
            self.permit = true;
            None
        }
    }
}

impl Future for Notified<'_> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(());
        }
        let (result, previous) = with_waker(&this.notify.state, cx.waker(), |state, update| {
            if let Some(id) = this.waiter {
                let broadcast = state.broadcast != this.broadcast;
                let waiter = state.waiters.get_mut(id);
                if broadcast || waiter.notified_one {
                    this.waiter = None;
                    return Some((Poll::Ready(()), state.waiters.remove(id).waker));
                }
                update.register(&mut waiter.waker)?;
            } else {
                if state.broadcast != this.broadcast {
                    return Some((Poll::Ready(()), None));
                }
                if std::mem::take(&mut state.permit) {
                    return Some((Poll::Ready(()), None));
                }
                let mut waker = None;
                update.register(&mut waker)?;
                this.waiter = Some(state.waiters.push(Waiter {
                    waker,
                    notified_one: false,
                }));
            }
            Some((Poll::Pending, None))
        });
        this.done = result.is_ready();
        drop(previous);
        result
    }
}

impl Drop for Notified<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.waiter {
            let (previous, next) = {
                let mut state = self.notify.state.lock();
                let waiter = state.waiters.remove(id);
                let next = if waiter.notified_one {
                    state.notify_one()
                } else {
                    None
                };
                (waiter.waker, next)
            };
            wake(next);
            drop(previous);
        }
    }
}
