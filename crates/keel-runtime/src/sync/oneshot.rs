//! A channel for exactly one value.

use super::waiters::{wake, with_waker};
use parking_lot::Mutex;
use std::error::Error;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

struct State<T> {
    value: Option<T>,
    sender_open: bool,
    receiver_open: bool,
    receiver: Option<Waker>,
}

pub struct Sender<T> {
    state: Arc<Mutex<State<T>>>,
}

pub struct Receiver<T> {
    state: Arc<Mutex<State<T>>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecvError;

impl fmt::Display for RecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("oneshot channel closed")
    }
}

impl Error for RecvError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TryRecvError {
    Empty,
    Closed,
}

impl fmt::Display for TryRecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("oneshot channel is empty"),
            Self::Closed => RecvError.fmt(f),
        }
    }
}

impl Error for TryRecvError {}

pub fn channel<T>() -> (Sender<T>, Receiver<T>) {
    let state = Arc::new(Mutex::new(State {
        value: None,
        sender_open: true,
        receiver_open: true,
        receiver: None,
    }));
    (
        Sender {
            state: state.clone(),
        },
        Receiver { state },
    )
}

impl<T> Sender<T> {
    pub fn send(self, value: T) -> Result<(), T> {
        let waker = {
            let mut state = self.state.lock();
            if !state.receiver_open {
                return Err(value);
            }
            state.value = Some(value);
            state.sender_open = false;
            state.receiver.take()
        };
        wake(waker);
        Ok(())
    }

    pub fn is_closed(&self) -> bool {
        !self.state.lock().receiver_open
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        let waker = {
            let mut state = self.state.lock();
            state.sender_open = false;
            state.receiver.take()
        };
        wake(waker);
    }
}

impl<T> State<T> {
    fn receive(&mut self) -> Result<T, TryRecvError> {
        if let Some(value) = self.value.take() {
            Ok(value)
        } else if self.sender_open && self.receiver_open {
            Err(TryRecvError::Empty)
        } else {
            Err(TryRecvError::Closed)
        }
    }
}

impl<T> Receiver<T> {
    pub fn try_recv(&mut self) -> Result<T, TryRecvError> {
        self.state.lock().receive()
    }

    /// Prevents a later send and leaves a value already sent available.
    pub fn close(&mut self) {
        let waker = {
            let mut state = self.state.lock();
            state.receiver_open = false;
            state.receiver.take()
        };
        wake(waker);
    }
}

impl<T> Future for Receiver<T> {
    type Output = Result<T, RecvError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        with_waker(&self.state, cx.waker(), |state, update| {
            let poll = match state.receive() {
                Ok(value) => Poll::Ready(Ok(value)),
                Err(TryRecvError::Closed) => Poll::Ready(Err(RecvError)),
                Err(TryRecvError::Empty) => {
                    update.register(&mut state.receiver)?;
                    Poll::Pending
                }
            };
            Some(poll)
        })
    }
}

impl<T> Drop for Receiver<T> {
    fn drop(&mut self) {
        let (value, waker) = {
            let mut state = self.state.lock();
            state.receiver_open = false;
            (state.value.take(), state.receiver.take())
        };
        drop((value, waker));
    }
}
