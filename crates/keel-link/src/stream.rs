use std::marker::PhantomData;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use crate::buf::{Body, Encoded};
use crate::conn::Output;
use crate::frame::{ErrorCode, Header};
use crate::incoming::{DecodeContext, take_value};
use crate::link::{Core, Prepared, Route};
use crate::{Addr, Error, Flush, Link, MethodId, StreamId, StreamKind, Value};

#[derive(Debug)]
pub(crate) struct TxFlow {
    pub route: Route,
    pub header: Header,
    pub id: StreamId,
    pub flush: Flush,
    pub terminal: AtomicU8,
    pub output: Option<Weak<Output>>,
    pub credit: AtomicU32,
    pub send: Mutex<()>,
}

impl TxFlow {
    pub(crate) fn close(&self, reason: &Error) {
        self.terminal.store(
            if matches!(reason, Error::PeerLost) {
                2
            } else {
                1
            },
            Relaxed,
        );
        self.credit.store(0, Release);
    }

    pub(crate) fn error(&self) -> Error {
        if self.terminal.load(Relaxed) == 2 {
            Error::PeerLost
        } else {
            Error::Closed
        }
    }
}

#[derive(Debug)]
pub(crate) struct RxFlow {
    pub route: Route,
    pub header: Header,
    pub id: StreamId,
    pub discard: AtomicBool,
}

#[derive(Debug)]
pub struct StreamTx<T: Value> {
    link: Link,
    flow: Option<Arc<TxFlow>>,
    types: PhantomData<fn(T)>,
}

impl<T: Value> StreamTx<T> {
    pub(crate) fn new(link: Link, flow: Arc<TxFlow>) -> Self {
        Self {
            link,
            flow: Some(flow),
            types: PhantomData,
        }
    }

    pub fn id(&self) -> StreamId {
        self.flow.as_ref().unwrap().id
    }

    pub fn send(&mut self, value: T) -> Result<(), Error> {
        let flow = self.flow.as_ref().unwrap();
        self.link.check_credit(flow)?;
        let mut body = self.link.prepare(flow.route.addr, value, 0)?;
        self.link.send_item(flow, &mut body)
    }

    /// Returns the unsent value on temporary backpressure, or None on success.
    /// Exhausted credit arms Writable. A full socket queue requires a later retry.
    pub fn try_send(&mut self, value: T) -> Result<Option<T>, Error> {
        let flow = self.flow.as_ref().unwrap();
        match self.link.check_credit(flow) {
            Ok(()) => {}
            Err(Error::Full) => return Ok(Some(value)),
            Err(err) => return Err(err),
        }
        if flow.route.session.is_none() {
            // Local delivery has no wire queue and can transfer ownership directly.
            let mut body = self.link.prepare(flow.route.addr, value, 0)?;
            self.link.send_item(flow, &mut body)?;
            return Ok(None);
        }
        let limits = self.link.0.config.limits;
        let mut max = limits.max_body.min(u32::MAX as usize);
        if flow.header.prio == crate::Prio::Normal {
            max = max.min(
                limits
                    .send_high_water
                    .checked_sub(crate::frame::HEADER_LEN)
                    .ok_or(Error::TooLarge)?,
            );
        }
        let mut body = Prepared::Wire(Encoded::new(&value, max)?);
        match self.link.send_item(flow, &mut body) {
            Ok(()) => Ok(None),
            Err(Error::Full) => Ok(Some(value)),
            Err(err) => Err(err),
        }
    }

    /// Peer closure is terminal even if the opener has no item to send yet.
    pub fn is_closed(&self) -> bool {
        self.flow.as_ref().unwrap().terminal.load(Acquire) != 0
    }

    pub fn credit(&self) -> u32 {
        self.flow.as_ref().unwrap().credit.load(Acquire)
    }

    pub fn end(mut self) -> Result<(), Error> {
        let flow = self.flow.take().unwrap();
        self.link.end_stream(&flow, None)
    }
}

impl<T: Value> Drop for StreamTx<T> {
    fn drop(&mut self) {
        if let Some(flow) = self.flow.take() {
            let _ = self.link.end_stream(&flow, Some(ErrorCode::Aborted));
        }
    }
}

#[derive(Debug)]
pub struct StreamRx {
    pub(crate) flow: Arc<RxFlow>,
    pub(crate) link: Weak<Core>,
    pub(crate) ctx: DecodeContext,
    pub(crate) head: Option<Body>,
}

impl StreamRx {
    pub fn id(&self) -> StreamId {
        self.flow.id
    }
    pub fn from(&self) -> Addr {
        self.flow.route.addr
    }
    /// Session that opened this stream. Local streams have no remote session.
    pub fn source_session(&self) -> Option<crate::SessionId> {
        self.flow.route.session
    }
    pub fn kind(&self) -> MethodId {
        self.flow.header.method
    }

    pub fn take_head<H: Value, T: Value>(&mut self, kind: &StreamKind<H, T>) -> Result<H, Error> {
        if self.kind() != kind.id() {
            return Err(Error::Codec);
        }
        take_value(self.head.take().ok_or(Error::Codec)?, &mut self.ctx)
    }
}

impl Drop for StreamRx {
    fn drop(&mut self) {
        self.flow.discard.store(true, Relaxed);
        if let Some(link) = self.link.upgrade() {
            Link(link).close_rx(&self.flow);
        }
    }
}

#[derive(Debug)]
pub struct Item {
    pub(crate) flow: Arc<RxFlow>,
    pub(crate) body: Body,
    pub(crate) ctx: DecodeContext,
}

impl Item {
    /// Stream numbers may recur after reconnect. The receive flow binds the
    /// original session and endpoint even after a peer has been replaced.
    pub fn belongs_to(&self, receiver: &StreamRx) -> bool {
        Arc::ptr_eq(&self.flow, &receiver.flow)
    }

    /// Select the negotiated item codec before consuming the body.
    pub fn kind(&self) -> MethodId {
        self.flow.header.method
    }

    pub fn take<H: Value, T: Value>(mut self, kind: &StreamKind<H, T>) -> Result<T, Error> {
        if self.flow.header.method != kind.id() {
            return Err(Error::Codec);
        }
        take_value(self.body, &mut self.ctx)
    }
}
