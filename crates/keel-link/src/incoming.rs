use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Weak};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::buf::{Body, decode};
use crate::frame::{ErrorCode, Header, Kind};
use crate::link::{Core, Session};
use crate::stream::{Item, StreamRx};
use crate::{
    Addr, CallId, DownReason, EpId, Error, Incarnation, Link, Message, Method, MethodId, Peer,
    Prio, RejectReason, RequestId, SessionId, StreamId, Value,
};

#[derive(Debug)]
pub enum Incoming {
    Message(Envelope),
    Request(Request),
    Reply {
        call: CallId,
        result: Result<ReplyBody, Error>,
    },
    Cancel(RequestId),
    StreamOpen(StreamRx),
    StreamItem {
        stream: StreamId,
        item: Item,
    },
    StreamEnd {
        stream: StreamId,
        result: Result<(), Error>,
    },
    Writable(StreamId),
    /// A backpressured message queue can accept a retry or the session closed.
    /// Multiple [`crate::Endpoint::send_notify`] attempts may share a notification.
    SendReady {
        peer: Peer,
        prio: Prio,
    },
    Peer(PeerEvent),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeerEvent {
    Up {
        peer: Peer,
        session: SessionId,
        incarnation: Incarnation,
        services: Vec<(String, u64)>,
    },
    Down {
        peer: Peer,
        session: SessionId,
        reason: DownReason,
    },
    Announce {
        peer: Peer,
        session: SessionId,
        name: String,
        epoch: u64,
    },
    GaveUp {
        peer: Peer,
        reason: crate::DialError,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct DecodeContext {
    pub link: Weak<Core>,
    pub ep: EpId,
    pub epoch: u64,
}

thread_local! {
    static DECODE_CONTEXT: RefCell<Option<DecodeContext>> = const { RefCell::new(None) };
}

struct RestoreContext<'a> {
    previous: Option<DecodeContext>,
    owner: &'a mut DecodeContext,
}

impl Drop for RestoreContext<'_> {
    fn drop(&mut self) {
        let active = DECODE_CONTEXT.with(|ctx| ctx.replace(self.previous.take()));
        self.owner.link = active.unwrap().link;
    }
}

pub(crate) fn take_value<T: Value>(body: Body, ctx: &mut DecodeContext) -> Result<T, Error> {
    match body {
        Body::Direct(value) => value
            .downcast::<T>()
            .map(|value| *value)
            .map_err(|_| Error::Codec),
        Body::Encoded(buf) => {
            // Transfer the weak handle until deserialization returns. A
            // nested responder clones it only if it needs to outlive decoding.
            let active = DecodeContext {
                link: std::mem::take(&mut ctx.link),
                ep: ctx.ep,
                epoch: ctx.epoch,
            };
            let _restore = RestoreContext {
                previous: DECODE_CONTEXT.with(|slot| slot.replace(Some(active))),
                owner: ctx,
            };
            decode(buf.bytes())
        }
    }
}

#[derive(Debug)]
pub struct Envelope {
    pub(crate) session: Option<(SessionId, Incarnation)>,
    pub(crate) from: Addr,
    pub(crate) method: MethodId,
    pub(crate) epoch: u64,
    pub(crate) ctx: DecodeContext,
    pub(crate) body: Body,
}

impl Envelope {
    /// Identity captured at receipt, even when the peer reconnects before
    /// the application drains its mailbox. Local messages have no session.
    pub fn source_session(&self) -> Option<(SessionId, Incarnation)> {
        self.session
    }

    pub fn from(&self) -> Addr {
        self.from
    }
    pub fn method(&self) -> MethodId {
        self.method
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn take<T: Value>(mut self, method: &Message<T>) -> Result<T, Error> {
        if self.method != method.id() {
            return Err(Error::Codec);
        }
        take_value(self.body, &mut self.ctx)
    }
}

#[derive(Debug)]
pub struct Request {
    pub(crate) epoch: u64,
    pub(crate) body: Body,
    pub(crate) reply: ReplyHandle,
}

impl Request {
    pub(crate) fn local_priority(&self) -> Option<Prio> {
        (self.reply.id.peer == Peer::LOCAL).then_some(self.reply.token.prio)
    }

    /// True if the local caller has gone away, cancelled, or reached its deadline.
    /// This is a snapshot. Remote calls carry no local deadline and return false.
    pub fn is_expired(&self) -> bool {
        self.reply.is_expired()
    }

    /// The remote session that delivered this request. A queued call cannot
    /// inherit a replacement connection. Local and detached calls return None.
    pub fn source_session(&self) -> Option<(SessionId, Incarnation)> {
        self.reply.token.source.session().map(|s| s.identity())
    }

    pub fn id(&self) -> RequestId {
        self.reply.id
    }
    pub fn from(&self) -> Addr {
        Addr {
            peer: self.reply.id.peer,
            ep: self.reply.token.ep,
        }
    }
    pub fn method(&self) -> MethodId {
        self.reply.token.method
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn take<Q: Value, R: Value>(
        mut self,
        method: &Method<Q, R>,
    ) -> Result<(Q, Responder<R>), Error> {
        let value = if self.method() == method.id() {
            take_value(self.body, &mut self.reply.ctx)
        } else {
            Err(Error::Codec)
        };
        match value {
            Ok(value) => Ok((
                value,
                Responder {
                    reply: self.reply,
                    types: PhantomData,
                },
            )),
            Err(err) => {
                let _ = self.reply.fail(ErrorCode::Codec);
                Err(err)
            }
        }
    }

    pub fn reject(mut self, reason: RejectReason) {
        let _ = self.reply.fail(ErrorCode::Rejected(reason));
    }
}

#[derive(Debug)]
pub struct Responder<R: Value> {
    reply: ReplyHandle,
    types: PhantomData<fn(R)>,
}

impl<R: Value> Responder<R> {
    /// Recheck local cancellation or deadline expiry after deferred work.
    /// This is a snapshot, with the same scope as [`Request::is_expired`].
    pub fn is_expired(&self) -> bool {
        self.reply.is_expired()
    }

    pub fn reply(self, value: R) -> Result<(), Error> {
        self.reply_with_priority(value, Prio::Urgent)
    }

    /// Send a bulk payload on the normal queue. On queue saturation the caller
    /// receives a compact Full error. Use only for side-effect-free operations.
    pub fn reply_bulk(self, value: R) -> Result<(), Error> {
        self.reply_with_priority(value, Prio::Normal)
    }

    fn reply_with_priority(mut self, value: R, prio: Prio) -> Result<(), Error> {
        self.reply.delegated.store(true, Relaxed);
        let link = self.reply.link()?;
        let route = link.reply_route(self.reply.id.peer, &self.reply.token)?;
        let mut body = match link.prepare(route.addr, value, 0) {
            Ok(body) => body,
            Err(err) => {
                let code = match err {
                    Error::TooLarge => ErrorCode::TooLarge,
                    _ => ErrorCode::Codec,
                };
                let _ = self.reply.fail(code);
                return Err(err);
            }
        };
        let mut header = self.reply.header(Kind::Reply);
        header.prio = prio;
        link.send_reply(route, header, &mut body)
    }

    pub fn reject(mut self, reason: RejectReason) -> Result<(), Error> {
        self.reply.fail(ErrorCode::Rejected(reason))
    }

    pub fn request(&self) -> RequestId {
        self.reply.id
    }
}

impl<R: Value> Serialize for Responder<R> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let result = self.reply.token.serialize(serializer)?;
        self.reply.delegated.store(true, Relaxed);
        Ok(result)
    }
}

impl<'de, R: Value> Deserialize<'de> for Responder<R> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let ctx = DECODE_CONTEXT
            .with(|slot| slot.borrow().clone())
            .ok_or_else(|| de::Error::custom("Responder needs a keel-link decoder"))?;
        let token = ReplyToken::deserialize(deserializer)?;
        let link = Link(
            ctx.link
                .upgrade()
                .ok_or_else(|| de::Error::custom("Responder needs a live Link"))?,
        );
        let peer = link
            .try_peer(token.source.name())
            .ok_or_else(|| de::Error::custom("responder exceeds peer limit"))?;
        Ok(Self {
            reply: ReplyHandle::new(ctx, token, peer),
            types: PhantomData,
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ReplyToken {
    #[serde(rename = "name", with = "process_name")]
    pub source: ReplyPeer,
    pub incarnation: Incarnation,
    pub ep: EpId,
    pub call: CallId,
    pub method: MethodId,
    pub prio: Prio,
}

#[derive(Debug, Clone)]
pub(crate) enum ReplyPeer {
    Name(Arc<str>),
    Session(Arc<ReplySession>),
}

impl ReplyPeer {
    fn name(&self) -> &str {
        match self {
            Self::Name(name) => name,
            Self::Session(session) => &session.name,
        }
    }

    pub(crate) fn session(&self) -> Option<Arc<Session>> {
        match self {
            Self::Name(_) => None,
            Self::Session(session) => session.route.upgrade(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct ReplySession {
    pub name: Arc<str>,
    pub route: Weak<Session>,
}

#[derive(Debug)]
pub(crate) struct ReplyHandle {
    ctx: DecodeContext,
    token: ReplyToken,
    id: RequestId,
    delegated: AtomicBool,
}

impl ReplyHandle {
    pub(crate) fn new(ctx: DecodeContext, token: ReplyToken, peer: Peer) -> Self {
        let id = RequestId {
            peer,
            id: token.call.0,
        };
        Self {
            ctx,
            token,
            id,
            delegated: AtomicBool::new(false),
        }
    }

    fn link(&self) -> Result<Link, Error> {
        self.ctx.link.upgrade().map(Link).ok_or(Error::Closed)
    }

    fn is_expired(&self) -> bool {
        self.id.peer == Peer::LOCAL
            && !self.link().is_ok_and(|link| {
                self.token.incarnation == link.incarnation()
                    && link.local_call_pending(self.token.call)
            })
    }

    fn header(&self, kind: Kind) -> Header {
        Header {
            src: self.ctx.ep,
            dst: self.token.ep,
            method: self.token.method,
            corr: self.token.call.0,
            epoch: self.ctx.epoch,
            prio: self.token.prio,
            ..Header::new(kind)
        }
    }

    fn fail(&mut self, err: ErrorCode) -> Result<(), Error> {
        self.delegated.store(true, Relaxed);
        let link = self.link()?;
        let route = link.reply_route(self.id.peer, &self.token)?;
        link.reject_reply(route, self.header(Kind::ReplyErr), err)
    }
}

impl Drop for ReplyHandle {
    fn drop(&mut self) {
        if !self.delegated.load(Relaxed) {
            let _ = self.fail(ErrorCode::Rejected(RejectReason::Dropped));
        }
    }
}

#[derive(Debug)]
pub struct ReplyBody {
    pub(crate) method: MethodId,
    pub(crate) body: Body,
    pub(crate) ctx: DecodeContext,
}

impl ReplyBody {
    pub fn method(&self) -> MethodId {
        self.method
    }

    pub fn take<Q: Value, R: Value>(mut self, method: &Method<Q, R>) -> Result<R, Error> {
        if self.method != method.id() {
            return Err(Error::Codec);
        }
        take_value(self.body, &mut self.ctx)
    }
}

mod process_name {
    use super::ReplyPeer;
    use serde::{Deserialize, Deserializer, Serializer};
    use std::sync::Arc;

    pub(super) fn serialize<S: Serializer>(
        source: &ReplyPeer,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(source.name())
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<ReplyPeer, D::Error> {
        String::deserialize(deserializer).map(|name| ReplyPeer::Name(Arc::from(name)))
    }
}
