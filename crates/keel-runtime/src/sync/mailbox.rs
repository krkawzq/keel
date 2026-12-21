//! A single owner's command queue with coalesced wakeups.

use super::waiters::{wake, with_waker};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Waker};

struct Shared<T> {
    state: Mutex<State<T>>,
    notified: AtomicBool,
}

struct State<T> {
    messages: VecDeque<T>,
    closed: bool,
    postboxes: usize,
    owner: Option<Arc<Waker>>,
    receiver: Option<Waker>,
}

pub struct Mailbox<T> {
    shared: Arc<Shared<T>>,
}

pub struct Postbox<T> {
    shared: Arc<Shared<T>>,
}

pub fn mailbox<T>() -> (Mailbox<T>, Postbox<T>) {
    let shared = Arc::new(Shared {
        state: Mutex::new(State {
            messages: VecDeque::new(),
            closed: false,
            postboxes: 1,
            owner: None,
            receiver: None,
        }),
        notified: AtomicBool::new(false),
    });
    (
        Mailbox {
            shared: shared.clone(),
        },
        Postbox { shared },
    )
}

impl<T> Clone for Postbox<T> {
    fn clone(&self) -> Self {
        self.shared.state.lock().postboxes += 1;
        Self {
            shared: self.shared.clone(),
        }
    }
}

impl<T> Drop for Postbox<T> {
    fn drop(&mut self) {
        let waker = {
            let mut state = self.shared.state.lock();
            state.postboxes -= 1;
            if state.postboxes == 0 {
                state.receiver.take()
            } else {
                None
            }
        };
        wake(waker);
    }
}

impl<T> Postbox<T> {
    pub fn post(&self, message: T) -> Result<(), T> {
        let (owner, receiver) = {
            let mut state = self.shared.state.lock();
            if state.closed {
                return Err(message);
            }
            state.messages.push_back(message);
            if self.shared.notified.swap(true, Ordering::Relaxed) {
                return Ok(());
            }
            (state.owner.clone(), state.receiver.take())
        };
        if let Some(owner) = owner
            && !receiver
                .as_ref()
                .is_some_and(|receiver| owner.will_wake(receiver))
        {
            owner.wake_by_ref();
        }
        wake(receiver);
        Ok(())
    }
}

impl<T> Mailbox<T> {
    /// Installs the owner's persistent waker and signals a backlog on install.
    pub fn set_waker(&self, waker: &Waker) {
        let owner = with_waker(&self.shared.state, waker, |state, update| {
            if state
                .owner
                .as_ref()
                .is_some_and(|owner| owner.will_wake(waker))
            {
                return Some(None);
            }
            update.register(&mut state.owner)?;
            let ready = !state.messages.is_empty();
            if ready {
                self.shared.notified.store(true, Ordering::Relaxed);
            }
            Some(ready.then(|| state.owner.as_ref().unwrap().clone()))
        });
        if let Some(owner) = owner {
            owner.wake_by_ref();
        }
    }

    /// Takes the current batch and runs the handler outside the queue lock.
    pub fn drain(&mut self, mut f: impl FnMut(T)) -> usize {
        let messages = {
            let mut state = self.shared.state.lock();
            self.shared.notified.store(false, Ordering::Relaxed);
            std::mem::take(&mut state.messages)
        };
        let count = messages.len();
        for message in messages {
            f(message);
        }
        count
    }

    pub fn try_recv(&mut self) -> Option<T> {
        let mut state = self.shared.state.lock();
        self.shared.notified.store(false, Ordering::Relaxed);
        state.messages.pop_front()
    }

    /// Receives the next message or returns None after all postboxes are gone.
    pub fn recv(&mut self) -> impl Future<Output = Option<T>> + '_ {
        Recv {
            mailbox: self,
            pending: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.shared.state.lock().messages.is_empty()
    }
}

impl<T> Drop for Mailbox<T> {
    fn drop(&mut self) {
        let (messages, owner, receiver) = {
            let mut state = self.shared.state.lock();
            state.closed = true;
            (
                std::mem::take(&mut state.messages),
                state.owner.take(),
                state.receiver.take(),
            )
        };
        drop((messages, owner, receiver));
    }
}

struct Recv<'a, T> {
    mailbox: &'a mut Mailbox<T>,
    pending: bool,
}

impl<T> Future for Recv<'_, T> {
    type Output = Option<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let shared = &this.mailbox.shared;
        let result = with_waker(&shared.state, cx.waker(), |state, update| {
            shared.notified.store(false, Ordering::Relaxed);
            if let Some(message) = state.messages.pop_front() {
                Some(Poll::Ready(Some(message)))
            } else if state.postboxes == 0 {
                Some(Poll::Ready(None))
            } else {
                update.register(&mut state.receiver)?;
                Some(Poll::Pending)
            }
        });
        this.pending = result.is_pending();
        result
    }
}

impl<T> Drop for Recv<'_, T> {
    fn drop(&mut self) {
        if self.pending {
            let waker = self.mailbox.shared.state.lock().receiver.take();
            drop(waker);
        }
    }
}
