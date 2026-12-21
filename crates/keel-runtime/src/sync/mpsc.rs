//! Multiple-producer, single-consumer channels.

use super::waiters::{Waiters, wake, wake_all, with_waker};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

struct State<T> {
    messages: VecDeque<T>,
    capacity: Option<usize>,
    closed: bool,
    producers: usize,
    receiver: Option<Waker>,
    writable: Option<Waker>,
    senders: Waiters<Option<Waker>>,
}

struct Producer<T> {
    state: Arc<Mutex<State<T>>>,
}

pub struct Sender<T>(Producer<T>);
pub struct UnboundedSender<T>(Producer<T>);

pub struct Receiver<T> {
    state: Arc<Mutex<State<T>>>,
}

pub struct UnboundedReceiver<T>(Receiver<T>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SendError<T>(pub T);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrySendError<T> {
    Full(T),
    Closed(T),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TryRecvError {
    Empty,
    Disconnected,
}

impl<T> fmt::Display for SendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("mpsc channel closed")
    }
}

impl<T: fmt::Debug> Error for SendError<T> {}

impl<T> fmt::Display for TrySendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(_) => f.write_str("mpsc channel is full"),
            Self::Closed(_) => f.write_str("mpsc channel closed"),
        }
    }
}

impl<T: fmt::Debug> Error for TrySendError<T> {}

impl fmt::Display for TryRecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("mpsc channel is empty"),
            Self::Disconnected => f.write_str("mpsc channel disconnected"),
        }
    }
}

impl Error for TryRecvError {}

pub fn bounded<T>(capacity: usize) -> (Sender<T>, Receiver<T>) {
    assert!(capacity > 0, "mpsc channel capacity must be positive");
    let (producer, receiver) = channel(Some(capacity));
    (Sender(producer), receiver)
}

pub fn unbounded<T>() -> (UnboundedSender<T>, UnboundedReceiver<T>) {
    let (producer, receiver) = channel(None);
    (UnboundedSender(producer), UnboundedReceiver(receiver))
}

fn channel<T>(capacity: Option<usize>) -> (Producer<T>, Receiver<T>) {
    let state = Arc::new(Mutex::new(State {
        messages: VecDeque::new(),
        capacity,
        closed: false,
        producers: 1,
        receiver: None,
        writable: None,
        senders: Waiters::new(),
    }));
    (
        Producer {
            state: state.clone(),
        },
        Receiver { state },
    )
}

impl<T> State<T> {
    fn full(&self) -> bool {
        self.capacity
            .is_some_and(|capacity| self.messages.len() == capacity)
    }

    fn pop(&mut self) -> Result<T, TryRecvError> {
        if let Some(value) = self.messages.pop_front() {
            Ok(value)
        } else if self.closed || self.producers == 0 {
            Err(TryRecvError::Disconnected)
        } else {
            Err(TryRecvError::Empty)
        }
    }

    fn wake_sender(&mut self) -> Option<Waker> {
        let Some(id) = self.senders.front() else {
            return self.writable.take();
        };
        if self.closed || self.full() {
            return None;
        }
        self.senders.get_mut(id).take()
    }

    fn close(&mut self) -> Vec<Waker> {
        self.closed = true;
        let mut wakes = Vec::new();
        while let Some(id) = self.senders.front() {
            self.senders.unlink(id);
            wakes.extend(self.senders.get_mut(id).take());
        }
        wakes.extend(self.receiver.take());
        wakes.extend(self.writable.take());
        wakes
    }
}

impl<T> Clone for Producer<T> {
    fn clone(&self) -> Self {
        self.state.lock().producers += 1;
        Self {
            state: self.state.clone(),
        }
    }
}

impl<T> Drop for Producer<T> {
    fn drop(&mut self) {
        let waker = {
            let mut state = self.state.lock();
            state.producers -= 1;
            if state.producers == 0 {
                state.receiver.take()
            } else {
                None
            }
        };
        wake(waker);
    }
}

impl<T> Producer<T> {
    fn enqueue(&self, value: T) -> Result<Option<Waker>, TrySendError<T>> {
        let waker = {
            let mut state = self.state.lock();
            if state.closed {
                return Err(TrySendError::Closed(value));
            }
            if state.full() || state.senders.front().is_some() {
                return Err(TrySendError::Full(value));
            }
            state.messages.push_back(value);
            state.receiver.take()
        };
        Ok(waker)
    }

    fn try_send(&self, value: T) -> Result<(), TrySendError<T>> {
        wake(self.enqueue(value)?);
        Ok(())
    }
}

/// Enqueue under an outer lock without running the receiver's executor
/// under that lock. Declare this batch before taking the lock so its
/// destructor wakes receivers after unlocking, including on early returns.
#[derive(Default)]
pub struct DeferredWakes {
    first: Option<Waker>,
    rest: Vec<Waker>,
}

impl DeferredWakes {
    pub fn try_send<T>(&mut self, sender: &Sender<T>, value: T) -> Result<(), TrySendError<T>> {
        if let Some(waker) = sender.0.enqueue(value)? {
            if self.first.is_none() {
                self.first = Some(waker);
            } else {
                self.rest.push(waker);
            }
        }
        Ok(())
    }
}

impl Drop for DeferredWakes {
    fn drop(&mut self) {
        for waker in self.first.take().into_iter().chain(self.rest.drain(..)) {
            let _ = crate::task::caught(|| waker.wake());
        }
    }
}

impl<T> Clone for Sender<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Clone for UnboundedSender<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Sender<T> {
    pub fn send(&self, value: T) -> SendFuture<'_, T> {
        SendFuture {
            state: &self.0.state,
            value: Some(value),
            waiter: None,
        }
    }

    /// Register a single observer of try_send readiness, shared by sender clones.
    /// Returns true if a retry can already make progress (including disconnection).
    /// The observer does not reserve a slot or bypass queued send futures. Only
    /// the latest observer is retained, until capacity returns or the receiver closes.
    pub fn watch_writable(&self, waker: &Waker) -> bool {
        with_waker(&self.0.state, waker, |state, update| {
            if state.closed || (!state.full() && state.senders.front().is_none()) {
                return Some(true);
            }
            update.register(&mut state.writable)?;
            Some(false)
        })
    }

    pub fn try_send(&self, value: T) -> Result<(), TrySendError<T>> {
        self.0.try_send(value)
    }
}

impl<T> UnboundedSender<T> {
    pub fn send(&self, value: T) -> Result<(), SendError<T>> {
        self.0.try_send(value).map_err(|error| match error {
            TrySendError::Closed(value) => SendError(value),
            TrySendError::Full(_) => unreachable!("unbounded mpsc channel"),
        })
    }
}

#[must_use = "futures do nothing unless polled"]
pub struct SendFuture<'a, T> {
    state: &'a Mutex<State<T>>,
    value: Option<T>,
    waiter: Option<usize>,
}

// The stored message is moved by value and is never exposed through a Pin.
impl<T> Unpin for SendFuture<'_, T> {}

impl<T> Future for SendFuture<'_, T> {
    type Output = Result<(), SendError<T>>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        assert!(this.value.is_some(), "send future polled after completion");
        let (result, previous, receiver, sender) =
            with_waker(this.state, cx.waker(), |state, update| {
                if state.closed {
                    let previous = this.waiter.take().and_then(|id| state.senders.remove(id));
                    let value = this.value.take().unwrap();
                    return Some((Poll::Ready(Err(SendError(value))), previous, None, None));
                }
                if !state.full() && state.senders.front() == this.waiter {
                    let previous = this.waiter.take().and_then(|id| state.senders.remove(id));
                    state.messages.push_back(this.value.take().unwrap());
                    return Some((
                        Poll::Ready(Ok(())),
                        previous,
                        state.receiver.take(),
                        state.wake_sender(),
                    ));
                }

                if let Some(id) = this.waiter {
                    update.register(state.senders.get_mut(id))?;
                } else {
                    let mut waker = None;
                    update.register(&mut waker)?;
                    this.waiter = Some(state.senders.push(waker));
                }
                Some((Poll::Pending, None, None, None))
            });
        wake(receiver);
        wake(sender);
        drop(previous);
        result
    }
}

impl<T> Drop for SendFuture<'_, T> {
    fn drop(&mut self) {
        if let Some(id) = self.waiter {
            let (previous, waker) = {
                let mut state = self.state.lock();
                let previous = state.senders.remove(id);
                (previous, state.wake_sender())
            };
            wake(waker);
            drop(previous);
        }
    }
}

impl<T> Receiver<T> {
    pub fn recv(&mut self) -> impl Future<Output = Option<T>> + '_ {
        Recv {
            receiver: self,
            pending: false,
        }
    }

    pub fn try_recv(&mut self) -> Result<T, TryRecvError> {
        let (result, sender) = {
            let mut state = self.state.lock();
            let result = state.pop();
            let sender = result.is_ok().then(|| state.wake_sender()).flatten();
            (result, sender)
        };
        wake(sender);
        result
    }

    pub fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<Option<T>> {
        let (result, sender) =
            with_waker(&self.state, cx.waker(), |state, update| match state.pop() {
                Ok(value) => Some((Poll::Ready(Some(value)), state.wake_sender())),
                Err(TryRecvError::Disconnected) => Some((Poll::Ready(None), None)),
                Err(TryRecvError::Empty) => {
                    update.register(&mut state.receiver)?;
                    Some((Poll::Pending, None))
                }
            });
        wake(sender);
        result
    }

    /// Rejects new sends and preserves messages that were already queued.
    pub fn close(&mut self) {
        let wakes = self.state.lock().close();
        wake_all(wakes);
    }
}

impl<T> Drop for Receiver<T> {
    fn drop(&mut self) {
        let (messages, wakes) = {
            let mut state = self.state.lock();
            (std::mem::take(&mut state.messages), state.close())
        };
        wake_all(wakes);
        drop(messages);
    }
}

impl<T> UnboundedReceiver<T> {
    pub fn recv(&mut self) -> impl Future<Output = Option<T>> + '_ {
        self.0.recv()
    }

    pub fn try_recv(&mut self) -> Result<T, TryRecvError> {
        self.0.try_recv()
    }

    pub fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<Option<T>> {
        self.0.poll_recv(cx)
    }

    pub fn close(&mut self) {
        self.0.close();
    }
}

struct Recv<'a, T> {
    receiver: &'a mut Receiver<T>,
    pending: bool,
}

impl<T> Future for Recv<'_, T> {
    type Output = Option<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let result = this.receiver.poll_recv(cx);
        this.pending = result.is_pending();
        result
    }
}

impl<T> Drop for Recv<'_, T> {
    fn drop(&mut self) {
        if self.pending {
            let waker = self.receiver.state.lock().receiver.take();
            drop(waker);
        }
    }
}
