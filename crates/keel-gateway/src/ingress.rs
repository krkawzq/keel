//! Gateway `keel-link` ingress demultiplexer and `keel-router` bridge.
//!
//! Shares a single `keel-link::Endpoint` driven by one `keel-runtime::Source`
//! ([`ResponseMuxSource`]) to handle:
//! - Direct `RESPONSE_STREAM` delivery from Decode Node Masters (streaming SSE or buffered JSON),
//! - `JOB_FAILED` notifications from `keel-router` when a request fails before Decode starts, and
//! - Typed `keel-router` RPCs and control messages (`LOCATE_PREPROCESS`, `SUBMIT_JOB`,
//!   `CANCEL_JOB`, and `DROP_MEDIA`) via [`RouterBridge`].

pub(crate) mod handoff;
pub use handoff::GatewayHandoff;
mod writer;
pub use writer::{ATTACH_WRITER, SEAL_WRITER, WRITER_ATTACHED};
use writer::{StreamKey, Streams};

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::io;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::task::{Wake, Waker};
use std::time::{Duration, Instant};

use keel_link::{
    Addr, CallId, CallOpts, DialSpec, Endpoint, EpId, Flush, Incoming, Link, LinkAddr, Message,
    Method, Peer, PeerEvent, Prio, ProcName, ReplyBody, Retry, SendOpts, SessionId, StreamId,
    StreamRx, Target, Value, Watch,
};
use keel_observability as obs;
use keel_protocol::{ApiError, Surface};
use keel_response::{CONTENT_TYPE_JSON, encode_error_json, encode_error_sse};
use keel_router::wire::{
    CANCEL_JOB, CLUSTER_INFO, CancelJobMsg, ClusterInfoReply, ClusterInfoReq, DROP_MEDIA,
    DropMediaMsg, JOB_FAILED, LOCATE_PREPROCESS, LOCATE_PREPROCESS_AWAY, LocatePreprocessReply,
    LocatePreprocessReq, RESPONSE_STREAM, SUBMIT_JOB, SubmitJobReply,
};
use keel_router::{EncodedChunk, IngressReturn, PreprocessedJob, ReqId};
use keel_runtime::sync::{mpsc, oneshot};
use keel_runtime::{Cx, FdKey, Flow, Interest, Registrar, Source};
use parking_lot::Mutex;

use crate::endpoints::link_error_to_api;
use crate::http::RequestContext;
use crate::http::{BoxFuture, GatewayResponse};
use crate::lifecycle::{CancelGuard, CancelSink, CancelStage};
use crate::preprocess::{PreprocessLocator, WorkerTarget};

const CANCEL_BACKLOG_LIMIT: usize = 65_536;
const DEFAULT_STREAM_CHANNEL_CAPACITY: usize = 256;
const DEFAULT_MAX_OVERFLOW_CHUNKS: usize = 512;
const DEFAULT_MAX_OVERFLOW_BYTES: usize = 16 << 20;
const DEFAULT_MAX_BUFFERED_RESPONSE_BYTES: usize = 64 << 20;
const DEFAULT_WORKER_CACHE_TTL: Duration = Duration::from_secs(5);
const DIAL_RETRY_INITIAL: Duration = Duration::from_millis(50);
const DIAL_RETRY_MAX: Duration = Duration::from_secs(2);

enum ResolvedResponse {
    Immediate {
        cancel_upstream: bool,
        status: u16,
        content_type: String,
        body: Vec<u8>,
    },
    Stream {
        status: u16,
        content_type: String,
        chunks: mpsc::Receiver<EncodedChunk>,
    },
}

struct PendingRequest {
    source_check: Option<CallId>,
    context: RequestContext,
    surface: Surface,
    router_peer: Option<Peer>,
    router_session: Option<SessionId>,
    tx: oneshot::Sender<ResolvedResponse>,
}

enum ActiveStream {
    Streaming {
        accepted: u64,
        context: RequestContext,
        req_id: ReqId,
        decode_session: Option<SessionId>,
        surface: Surface,
        rx: Option<StreamRx>,
        tx: mpsc::Sender<EncodedChunk>,
        overflow: VecDeque<EncodedChunk>,
        overflow_bytes: usize,
        observer: Option<Waker>,
        ended: bool,
        saw_final: bool,
    },
    Buffered {
        context: RequestContext,
        req_id: ReqId,
        decode_session: Option<SessionId>,
        surface: Surface,
        status: u16,
        content_type: String,
        body: Vec<u8>,
        tx: Option<oneshot::Sender<ResolvedResponse>>,
        saw_final: bool,
        rx: Option<StreamRx>,
    },
}

impl ActiveStream {
    fn req_id(&self) -> ReqId {
        match self {
            Self::Streaming { req_id, .. } | Self::Buffered { req_id, .. } => *req_id,
        }
    }

    fn saw_final(&self) -> bool {
        match self {
            Self::Streaming { saw_final, .. } | Self::Buffered { saw_final, .. } => *saw_final,
        }
    }

    fn context(&self) -> &RequestContext {
        match self {
            Self::Streaming { context, .. } | Self::Buffered { context, .. } => context,
        }
    }

    fn decode_session(&self) -> Option<SessionId> {
        match self {
            Self::Streaming { decode_session, .. } | Self::Buffered { decode_session, .. } => {
                *decode_session
            }
        }
    }
}

/// A stream with pending chunks is either queued here or watching its
/// bounded channel for capacity. Stale IDs from unregister are skipped.
#[derive(Default)]
struct OverflowQueue {
    ready: VecDeque<StreamKey>,
    queued: HashSet<StreamKey>,
}

impl OverflowQueue {
    fn push(&mut self, id: StreamKey) -> bool {
        if !self.queued.insert(id) {
            return false;
        }
        self.ready.push_back(id);
        self.ready.len() == 1
    }

    fn pop(&mut self) -> Option<StreamKey> {
        let id = self.ready.pop_front()?;
        self.queued.remove(&id);
        Some(id)
    }
}

struct Writable {
    id: StreamKey,
    queue: Arc<Mutex<OverflowQueue>>,
    owner: Waker,
}

impl Wake for Writable {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        // The queue lock never spans a stream lookup or a user callback.
        let notify = self.queue.lock().push(self.id);
        if notify {
            self.owner.wake_by_ref();
        }
    }
}

type PeerUpWaiter = oneshot::Sender<Result<(), String>>;

#[derive(Default)]
struct Cancellations {
    queues: HashMap<Peer, VecDeque<PendingCancel>>,
    order: VecDeque<Peer>,
}

impl Cancellations {
    fn push(&mut self, cancel: PendingCancel) {
        let peer = cancel.to.peer;
        let queue = self.queues.entry(peer).or_default();
        if queue.is_empty() {
            self.order.push_back(peer);
        }
        queue.push_back(cancel);
    }

    fn overloaded(&self, peer: Peer) -> bool {
        self.queues
            .get(&peer)
            .is_some_and(|q| q.len() >= CANCEL_BACKLOG_LIMIT)
    }

    fn flush(
        &mut self,
        mut send: impl FnMut(&PendingCancel) -> bool,
        mut exhausted: impl FnMut() -> bool,
    ) -> bool {
        // Rotate even when only one send fits in a poll slice. A full
        // pass without progress parks until SendReady or disconnect.
        let mut blocked = 0;
        while blocked < self.order.len() {
            let peer = self.order.pop_front().unwrap();
            let queue = self.queues.get_mut(&peer).unwrap();
            if !send(queue.front().unwrap()) {
                self.order.push_back(peer);
                blocked += 1;
                continue;
            }
            blocked = 0;
            queue.pop_front();
            if queue.is_empty() {
                self.queues.remove(&peer);
            } else {
                self.order.push_back(peer);
            }
            if exhausted() {
                return !self.order.is_empty();
            }
        }
        false
    }
}

struct PendingCancel {
    to: Addr,
    session: keel_link::SessionId,
    id: ReqId,
}

/// Cover the interval between removing a request from the response mux
/// and publishing its cancellation to the ordered control lane.
struct Cancelling<'a>(&'a AtomicUsize);

impl Drop for Cancelling<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct MuxInner {
    link: Link,
    /// Lock ordering: always acquire `endpoint` before `rpc_calls` / `sync_calls` when starting
    /// an RPC so replies cannot be polled before the call waiter is registered.
    endpoint: Mutex<Endpoint>,
    ep_id: EpId,
    self_link_addr: Mutex<Option<String>>,
    stream_channel_capacity: usize,
    max_overflow_chunks: AtomicUsize,
    max_overflow_bytes: AtomicUsize,
    max_buffered_response_bytes: AtomicUsize,
    gate: Mutex<handoff::Gate>,
    writer_router: Mutex<Option<Addr>>,
    source_checks: Mutex<writer::SourceChecks>,
    router_peers: Mutex<HashSet<Peer>>,
    cancellations: Mutex<Cancellations>,
    cancelling: AtomicUsize,
    dialed_addrs: Mutex<HashMap<ProcName, String>>,
    next_waiter_token: AtomicU64,
    peer_up_waiters: Mutex<HashMap<Peer, HashMap<u64, PeerUpWaiter>>>,
    pending: Mutex<HashMap<ReqId, PendingRequest>>,
    streams: Mutex<Streams>,
    movable: std::sync::atomic::AtomicBool,
    overflow: Arc<Mutex<OverflowQueue>>,
    rpc_calls: Mutex<HashMap<CallId, oneshot::Sender<Result<ReplyBody, keel_link::Error>>>>,
    sync_calls: Mutex<HashMap<CallId, std_mpsc::Sender<Result<ReplyBody, keel_link::Error>>>>,
}

impl MuxInner {
    fn begin_cancel(&self) -> Cancelling<'_> {
        self.cancelling.fetch_add(1, Ordering::AcqRel);
        Cancelling(&self.cancelling)
    }

    fn poll_endpoint_and_dispatch(
        &self,
        deferred: &mut Option<(StreamId, EncodedChunk)>,
        mut cx: Option<&mut Cx<'_>>,
    ) -> (usize, bool) {
        let mut processed = 0;
        let mut ready = false;
        loop {
            if let Some((id, chunk)) = deferred.take() {
                self.handle_chunk(id, chunk, deferred);
            } else {
                let ev = self.endpoint.lock().poll();
                let Some(ev) = ev else {
                    break;
                };
                processed += 1;
                self.handle_incoming(ev, deferred);
            }
            if let Some(cx) = cx.as_deref_mut() {
                cx.consume(1);
                if cx.should_yield() {
                    ready = true;
                    break;
                }
            }
        }
        ready |= self.flush_cancellations(cx.as_deref_mut());
        // Even sustained incoming traffic must leave blocked receivers a turn.
        ready |= self.flush_streaming_overflow(cx.as_deref_mut());
        if self.movable.load(Ordering::Acquire) {
            ready |= self.expire_writers(cx);
        }
        (processed, ready)
    }

    fn send_cancel(
        &self,
        to: Addr,
        session: Option<SessionId>,
        id: ReqId,
    ) -> Result<&'static str, &'static str> {
        // Share the submit FIFO so a cancel cannot pass the job it targets.
        let mut pending = self.cancellations.lock();
        let target = match session {
            Some(session) if pending.queues.contains_key(&to.peer) => {
                pending.push(PendingCancel { to, session, id });
                return Ok("queued");
            }
            Some(id) => Target::Session(to, id),
            None if to.peer == Peer::LOCAL => Target::Addr(to),
            None => return Err("no_session"),
        };
        let result = self.endpoint.lock().send_notify(
            target,
            &CANCEL_JOB,
            CancelJobMsg { req_id: id },
            SendOpts::default(),
        );
        if matches!(result, Err(keel_link::Error::Full))
            && let Some(session) = session
        {
            pending.push(PendingCancel { to, session, id });
            Ok("queued")
        } else if result.is_ok() {
            Ok("accepted")
        } else {
            Err("send_failed")
        }
    }

    fn flush_cancellations(&self, mut cx: Option<&mut Cx<'_>>) -> bool {
        let mut pending = self.cancellations.lock();
        if pending.order.is_empty() {
            return false;
        }
        let ep = self.endpoint.lock();
        let mut failed = 0;
        let mut sent = 0;
        let ready = pending.flush(
            |cancel| {
                match ep.send_notify(
                    Target::Session(cancel.to, cancel.session),
                    &CANCEL_JOB,
                    CancelJobMsg { req_id: cancel.id },
                    SendOpts::default(),
                ) {
                    Err(keel_link::Error::Full) => return false,
                    Err(_) => failed += 1,
                    Ok(_) => sent += 1,
                }
                true
            },
            || {
                cx.as_deref_mut().is_some_and(|cx| {
                    cx.consume(1);
                    cx.should_yield()
                })
            },
        );
        drop(ep);
        drop(pending);
        if failed > 0 {
            obs::count("gateway_cancel_retry_failed_total", failed);
        }
        if sent > 0 {
            obs::count("gateway_cancel_retry_sent_total", sent);
        }
        ready
    }

    fn handle_incoming(&self, ev: Incoming, deferred: &mut Option<(StreamId, EncodedChunk)>) {
        match ev {
            Incoming::Cancel(id) => self.cancel_source_request(id),
            Incoming::Request(request) if request.method() == writer::SEAL_PENDING_WRITER.id() => {
                self.check_pending_writer(request);
            }
            Incoming::Request(request) if request.method() == SEAL_WRITER.id() => {
                if request.is_expired() {
                    return;
                }
                let source = (request.from(), request.source_session().map(|s| s.0));
                if let Ok((seal, reply)) = request.take(&SEAL_WRITER) {
                    // Dropping the old receiver sends StreamClose. Queue the
                    // receipt first so a close cannot overtake the fence.
                    match self.seal_writer(seal, source) {
                        Ok((ack, detached)) => {
                            let _ = reply.reply(Ok(ack));
                            drop(detached);
                        }
                        Err(error) => {
                            let _ = reply.reply(Err(error));
                        }
                    }
                }
            }
            Incoming::StreamOpen(rx) if rx.kind() == ATTACH_WRITER.id() => self.attach_writer(rx),
            Incoming::StreamOpen(rx) => self.handle_stream_open(rx),
            Incoming::StreamItem { stream, ref item }
                if !self.streams.lock().accepts_item(stream, item) => {}
            Incoming::StreamItem { stream, item } if item.kind() == ATTACH_WRITER.id() => {
                match item.take(&ATTACH_WRITER) {
                    Ok(frame) => self.handle_resume_frame(stream, frame, deferred),
                    Err(e) => self.handle_stream_end(stream, Err(e)),
                }
            }
            Incoming::StreamItem { stream, item } => match item.take(&RESPONSE_STREAM) {
                Ok(chunk) => self.handle_chunk(stream, chunk, deferred),
                Err(_) => {
                    let mut streams = self.streams.lock();
                    let key = streams.key(stream);
                    if matches!(key, StreamKey::Logical(_)) {
                        drop(streams);
                        self.handle_stream_end(stream, Err(keel_link::Error::Codec));
                    } else {
                        let removed = streams.remove_active(&key);
                        drop(streams);
                        if let Some(entry) = removed {
                            entry.context().mux_error("invalid_response_chunk");
                        }
                    }
                }
            },
            Incoming::StreamEnd { stream, result } => self.handle_stream_end(stream, result),
            Incoming::Message(env) => self.handle_message(env),
            Incoming::Reply { call, result } => self.handle_reply(call, result),
            Incoming::Peer(peer_ev) => self.handle_peer_event(peer_ev),
            _ => {}
        }
    }

    fn handle_peer_event(&self, ev: PeerEvent) {
        match ev {
            PeerEvent::Up { peer, .. } => {
                let waiters = self
                    .peer_up_waiters
                    .lock()
                    .remove(&peer)
                    .unwrap_or_default();
                for (_, tx) in waiters {
                    let _ = tx.send(Ok(()));
                }
            }
            PeerEvent::GaveUp { peer, reason } => {
                if let Some(name) = self.link.peer_name(peer) {
                    self.dialed_addrs.lock().remove(&name);
                }
                let waiters = self
                    .peer_up_waiters
                    .lock()
                    .remove(&peer)
                    .unwrap_or_default();
                let msg = format!("peer dial gave up: {reason:?}");
                for (_, tx) in waiters {
                    let _ = tx.send(Err(msg.clone()));
                }
            }
            PeerEvent::Down {
                peer,
                reason,
                session,
            } => {
                // Keep `dialed_addrs` across transient disconnects so `keel-link`'s own backoff
                // reconnect is not disrupted; only `GaveUp` or an address change triggers redial.
                let is_router = self.router_peers.lock().contains(&peer);
                let failed_pending: Vec<PendingRequest> = {
                    let mut pending = self.pending.lock();
                    let ids: Vec<ReqId> = pending
                        .iter()
                        .filter(|(_, p)| {
                            (p.router_peer == Some(peer)
                                && p.router_session.is_none_or(|id| id == session))
                                || (is_router && p.router_peer.is_none())
                        })
                        .map(|(&id, _)| id)
                        .collect();
                    if !ids.is_empty() {
                        let mut streams = self.streams.lock();
                        for &req in &ids {
                            streams.forget(req);
                        }
                    }
                    ids.into_iter()
                        .filter_map(|id| pending.remove(&id))
                        .collect()
                };
                if !failed_pending.is_empty() {
                    let api_err = ApiError::upstream(
                        "router_disconnected",
                        format!("router peer disconnected: {reason:?}"),
                    );
                    for req in failed_pending {
                        req.context.api_error("response_transport", &api_err);
                        let (status, body) = encode_error_json(req.surface, &api_err);
                        let _ = req.tx.send(ResolvedResponse::Immediate {
                            cancel_upstream: false,
                            status,
                            content_type: CONTENT_TYPE_JSON.into(),
                            body,
                        });
                    }
                }

                // Abort any active streams originating from the disconnected Decode peer.
                if self.movable.load(Ordering::Acquire) {
                    let ids = self.streams.lock().disconnected(peer, session);
                    for id in ids {
                        self.handle_stream_end(id, Err(keel_link::Error::PeerLost));
                    }
                }
                let mut finished_streams: Vec<ActiveStream> = Vec::new();
                let mut immediate_deliveries: Vec<(
                    oneshot::Sender<ResolvedResponse>,
                    ResolvedResponse,
                )> = Vec::new();
                {
                    let mut wakes = mpsc::DeferredWakes::default();
                    let mut streams = self.streams.lock();
                    let target_ids: Vec<StreamKey> = streams
                        .active
                        .iter()
                        .filter(|(_, s)| {
                            s.receiver().is_some_and(|rx| rx.id().peer == peer)
                                && s.decode_session() == Some(session)
                        })
                        .map(|(&id, _)| id)
                        .collect();
                    let decode_err = ApiError::upstream(
                        "decode_disconnected",
                        format!("decode peer disconnected: {reason:?}"),
                    );
                    for stream_id in target_ids {
                        let mut remove = false;
                        if let Some(entry) = streams.active.get_mut(&stream_id) {
                            if !entry.saw_final() {
                                entry.context().api_error("response_transport", &decode_err);
                            }
                            match entry {
                                ActiveStream::Streaming {
                                    surface,
                                    rx,
                                    tx,
                                    overflow,
                                    overflow_bytes,
                                    ended,
                                    saw_final,
                                    ..
                                } => {
                                    if !*saw_final {
                                        *saw_final = true;
                                        let err_chunk = EncodedChunk {
                                            output_tokens: Some(0),
                                            generated_tokens: 0,
                                            failed: true,
                                            seq: u64::MAX,
                                            payload: encode_error_sse(*surface, &decode_err),
                                            is_final: true,
                                        };
                                        self.queue_failure(
                                            stream_id,
                                            &mut wakes,
                                            tx,
                                            overflow,
                                            overflow_bytes,
                                            err_chunk,
                                        );
                                    }
                                    *ended = true;
                                    let _ = rx.take();
                                    if overflow.is_empty() {
                                        remove = true;
                                    }
                                }
                                ActiveStream::Buffered {
                                    surface,
                                    tx,
                                    saw_final,
                                    ..
                                } => {
                                    if !*saw_final && let Some(sender) = tx.take() {
                                        let (status, body) =
                                            encode_error_json(*surface, &decode_err);
                                        immediate_deliveries.push((
                                            sender,
                                            ResolvedResponse::Immediate {
                                                cancel_upstream: true,
                                                status,
                                                content_type: CONTENT_TYPE_JSON.into(),
                                                body,
                                            },
                                        ));
                                    }
                                    remove = true;
                                }
                            }
                        }
                        if remove && let Some(s) = streams.remove_active(&stream_id) {
                            finished_streams.push(s);
                        }
                    }
                }
                for (sender, resp) in immediate_deliveries {
                    let _ = sender.send(resp);
                }
                drop(finished_streams);
            }
            PeerEvent::Announce { .. } => {}
        }
    }

    fn handle_stream_open(&self, mut rx: StreamRx) {
        if rx.kind() != RESPONSE_STREAM.id() {
            return;
        }
        let Ok(head) = rx.take_head(&RESPONSE_STREAM) else {
            return;
        };
        self.open_response(rx, head, false);
    }

    fn open_response(&self, rx: StreamRx, head: keel_router::ResponseHead, resumed: bool) {
        // Publish the stream before waking the handler, which can cancel it synchronously.
        let mut requests = self.pending.lock();
        let std::collections::hash_map::Entry::Occupied(request) = requests.entry(head.req_id)
        else {
            // Request was already cancelled or never registered; dropping `rx` closes the stream.
            return;
        };
        let mut streams = self.streams.lock();
        let Some(stream_id) = streams.open_key(&rx, &head, resumed) else {
            return;
        };
        let pending = request.remove();
        if pending.tx.is_closed() {
            streams.forget(head.req_id);
            return;
        }

        if let Some(facts) = pending.context.facts() {
            let _ = facts.response_head.set(Instant::now());
        }
        let decode_session = rx.source_session();
        if head.is_stream {
            let (chunk_tx, chunk_rx) = mpsc::bounded(self.stream_channel_capacity);
            let resolved = ResolvedResponse::Stream {
                status: head.status_code,
                content_type: head.content_type,
                chunks: chunk_rx,
            };
            let replaced = streams.insert_active(
                stream_id,
                ActiveStream::Streaming {
                    accepted: 0,
                    context: pending.context,
                    req_id: head.req_id,
                    decode_session,
                    surface: pending.surface,
                    rx: Some(rx),
                    tx: chunk_tx,
                    overflow: VecDeque::new(),
                    overflow_bytes: 0,
                    observer: None,
                    ended: false,
                    saw_final: false,
                },
            );
            drop(streams);
            drop(requests);
            drop(replaced);
            if pending.tx.send(resolved).is_err() {
                let mut streams = self.streams.lock();
                streams.forget(head.req_id);
                let removed = streams.remove_active(&stream_id);
                drop(streams);
                drop(removed);
            }
        } else {
            let replaced = streams.insert_active(
                stream_id,
                ActiveStream::Buffered {
                    context: pending.context,
                    req_id: head.req_id,
                    decode_session,
                    surface: pending.surface,
                    status: head.status_code,
                    content_type: head.content_type,
                    body: Vec::new(),
                    tx: Some(pending.tx),
                    saw_final: false,
                    rx: Some(rx),
                },
            );
            drop(streams);
            drop(requests);
            drop(replaced);
        }
    }

    fn handle_chunk(
        &self,
        physical: StreamId,
        chunk: EncodedChunk,
        deferred: &mut Option<(StreamId, EncodedChunk)>,
    ) {
        let mut finished_stream: Option<ActiveStream> = None;
        let mut cancel = None;
        let mut immediate_delivery: Option<(oneshot::Sender<ResolvedResponse>, ResolvedResponse)> =
            None;

        {
            let mut wakes = mpsc::DeferredWakes::default();
            let mut streams = self.streams.lock();
            let seq = chunk.seq;
            let terminal = chunk.is_final;
            // Ordinary responses need just the physical lookup, including
            // while other responses are moving on this endpoint.
            let key = StreamKey::Physical(physical);
            let (stream_id, digest, entry) = if let Some(entry) = streams.active.get_mut(&key) {
                (key, None, entry)
            } else {
                let key = streams.key(physical);
                let StreamKey::Logical(req) = key else { return };
                let digest = match streams.check(req, physical, &chunk) {
                    Ok(Some(digest)) => digest,
                    // Expiry is delivered by the owner after this poll slice.
                    Ok(None) | Err(keel_response::handover::WriterError::Cancelled) => return,
                    Err(_) => {
                        drop(streams);
                        self.handle_stream_end(physical, Err(keel_link::Error::Codec));
                        return;
                    }
                };
                let Some(entry) = streams.active.get_mut(&key) else {
                    return;
                };
                (key, Some(digest), entry)
            };
            match entry {
                ActiveStream::Streaming {
                    accepted,
                    context,
                    rx,
                    tx,
                    overflow,
                    overflow_bytes,
                    ended,
                    saw_final,
                    ..
                } => {
                    if *ended {
                        return;
                    }
                    let is_final = chunk.is_final;
                    // Make room for at most one incoming item. The fair queue
                    // owns further progress so a burst cannot monopolize the loop.
                    let mut closed = false;
                    let mut advanced = false;
                    if let Some(front) = overflow.pop_front() {
                        let len = front.payload.len();
                        match wakes.try_send(tx, front) {
                            Ok(()) => {
                                *overflow_bytes = overflow_bytes.saturating_sub(len);
                                advanced = true;
                            }
                            Err(mpsc::TrySendError::Full(front)) => overflow.push_front(front),
                            Err(mpsc::TrySendError::Closed(_)) => closed = true,
                        }
                    }
                    let pending = if closed {
                        None
                    } else if overflow.is_empty() {
                        match wakes.try_send(tx, chunk) {
                            Ok(()) => None,
                            Err(mpsc::TrySendError::Full(c)) => Some(c),
                            Err(mpsc::TrySendError::Closed(_)) => {
                                closed = true;
                                None
                            }
                        }
                    } else {
                        Some(chunk)
                    };
                    if let Some(c) = pending {
                        if let Some(facts) = context.facts() {
                            facts.overflow.get_or_init(Instant::now);
                        }
                        let bytes = overflow_bytes.saturating_add(c.payload.len());
                        if overflow.len() >= self.max_overflow_chunks.load(Ordering::Relaxed)
                            || bytes > self.max_overflow_bytes.load(Ordering::Relaxed)
                        {
                            if advanced && !overflow.is_empty() {
                                // A larger frame may require several smaller chunks to move.
                                // Keep the current input until capacity is known to be exhausted.
                                *deferred = Some((physical, c));
                                return;
                            }
                            context.mux_error("response_overflow");
                            closed = true;
                        } else {
                            if overflow.is_empty() {
                                self.overflow.lock().push(stream_id);
                            }
                            *overflow_bytes = bytes;
                            overflow.push_back(c);
                        }
                    }
                    *accepted = seq;
                    if closed {
                        // Drop the upstream receiver and abort the slow HTTP consumer.
                        finished_stream = streams.remove_active(&stream_id);
                    } else if is_final {
                        *saw_final = true;
                        *ended = true;
                        let _ = rx.take();
                        if overflow.is_empty() {
                            finished_stream = streams.remove_active(&stream_id);
                        }
                    }
                }
                ActiveStream::Buffered {
                    context,
                    surface,
                    body,
                    tx,
                    status,
                    content_type,
                    saw_final,
                    ..
                } => {
                    if tx.as_ref().is_none_or(oneshot::Sender::is_closed) {
                        finished_stream = streams.remove_active(&stream_id);
                    } else {
                        let max_bytes = self.max_buffered_response_bytes.load(Ordering::Relaxed);
                        if body.len().saturating_add(chunk.payload.len()) > max_bytes {
                            context.mux_error("response_too_large");
                            if let Some(sender) = tx.take() {
                                let api_err = ApiError::upstream(
                                    "response_too_large",
                                    format!(
                                        "upstream buffered response exceeded limit of {max_bytes} bytes"
                                    ),
                                );
                                let (err_status, err_body) = encode_error_json(*surface, &api_err);
                                immediate_delivery = Some((
                                    sender,
                                    ResolvedResponse::Immediate {
                                        cancel_upstream: matches!(
                                            stream_id,
                                            StreamKey::Physical(_)
                                        ),
                                        status: err_status,
                                        content_type: CONTENT_TYPE_JSON.into(),
                                        body: err_body,
                                    },
                                ));
                            }
                            finished_stream = streams.remove_active(&stream_id);
                        } else {
                            body.extend_from_slice(&chunk.payload);
                            if chunk.is_final {
                                *saw_final = true;
                                let status = *status;
                                let content_type = std::mem::take(content_type);
                                let body = std::mem::take(body);
                                if let Some(sender) = tx.take() {
                                    immediate_delivery = Some((
                                        sender,
                                        ResolvedResponse::Immediate {
                                            cancel_upstream: false,
                                            status,
                                            content_type,
                                            body,
                                        },
                                    ));
                                }
                                finished_stream = streams.remove_active(&stream_id);
                            }
                        }
                    }
                }
            }
            if let (StreamKey::Logical(req), Some(digest)) = (stream_id, digest) {
                if finished_stream.as_ref().is_some_and(|s| !s.saw_final()) {
                    if immediate_delivery.is_some() {
                        cancel = streams.router(req).map(|to| (to, req, self.begin_cancel()));
                    }
                    streams.forget(req);
                } else {
                    streams.accept(req, seq, digest, terminal);
                }
            }
        }

        if let Some((to, req, _guard)) = cancel {
            self.cancel_job(to, req);
        }
        if let Some((sender, resp)) = immediate_delivery {
            let _ = sender.send(resp);
        }
        drop(finished_stream);
    }

    // An error must follow every accepted frame. If it cannot fit, drain
    // the prefix and let HTTP report truncation without a final frame.
    fn queue_failure(
        &self,
        id: StreamKey,
        wakes: &mut mpsc::DeferredWakes,
        tx: &mpsc::Sender<EncodedChunk>,
        overflow: &mut VecDeque<EncodedChunk>,
        overflow_bytes: &mut usize,
        error: EncodedChunk,
    ) {
        let error = if overflow.is_empty() {
            match wakes.try_send(tx, error) {
                Err(mpsc::TrySendError::Full(c)) => c,
                _ => return,
            }
        } else {
            error
        };
        let bytes = overflow_bytes.saturating_add(error.payload.len());
        if overflow.len() < self.max_overflow_chunks.load(Ordering::Relaxed)
            && bytes <= self.max_overflow_bytes.load(Ordering::Relaxed)
        {
            if overflow.is_empty() {
                self.overflow.lock().push(id);
            }
            *overflow_bytes = bytes;
            overflow.push_back(error);
        }
    }

    fn handle_stream_end(&self, stream_id: StreamId, result: Result<(), keel_link::Error>) {
        let mut finished_stream: Option<ActiveStream> = None;
        let mut immediate_delivery: Option<(oneshot::Sender<ResolvedResponse>, ResolvedResponse)> =
            None;

        {
            let mut wakes = mpsc::DeferredWakes::default();
            let mut streams = self.streams.lock();
            let stream_id = streams.key(stream_id);
            if let StreamKey::Logical(req) = stream_id {
                let router = streams.router(req);
                let _guard = self.begin_cancel();
                drop(streams);
                let error = match result {
                    Err(e) => {
                        ApiError::upstream("upstream_stream_error", format!("writer failed: {e}"))
                    }
                    Ok(()) => ApiError::upstream(
                        "upstream_stream_truncated",
                        "writer closed before final",
                    ),
                };
                self.fail_request(keel_router::wire::JobFailedMsg { req_id: req, error });
                if let Some(router) = router {
                    self.cancel_job(router, req);
                }
                return;
            }
            let Some(entry) = streams.active.get_mut(&stream_id) else {
                return;
            };
            if !entry.saw_final() {
                entry.context().mux_error(if result.is_err() {
                    "upstream_stream_error"
                } else {
                    "upstream_stream_truncated"
                });
            }
            match entry {
                ActiveStream::Streaming {
                    surface,
                    rx,
                    tx,
                    overflow,
                    overflow_bytes,
                    ended,
                    saw_final,
                    ..
                } => {
                    if !*saw_final {
                        *saw_final = true;
                        let api_err = match &result {
                            Err(err) => ApiError::upstream(
                                "upstream_stream_error",
                                format!("decode response stream aborted: {err}"),
                            ),
                            Ok(()) => ApiError::upstream(
                                "upstream_stream_truncated",
                                "decode response stream closed before completion",
                            ),
                        };
                        let err_chunk = EncodedChunk {
                            output_tokens: Some(0),
                            generated_tokens: 0,
                            failed: true,
                            seq: u64::MAX,
                            payload: encode_error_sse(*surface, &api_err),
                            is_final: true,
                        };
                        self.queue_failure(
                            stream_id,
                            &mut wakes,
                            tx,
                            overflow,
                            overflow_bytes,
                            err_chunk,
                        );
                    }
                    *ended = true;
                    let _ = rx.take();
                    if overflow.is_empty() {
                        finished_stream = streams.remove_active(&stream_id);
                    }
                }
                ActiveStream::Buffered {
                    surface,
                    status,
                    content_type,
                    body,
                    tx,
                    saw_final,
                    ..
                } => {
                    if let Some(sender) = tx.take() {
                        let resp = match result {
                            Ok(()) if *saw_final => ResolvedResponse::Immediate {
                                cancel_upstream: false,
                                status: *status,
                                content_type: std::mem::take(content_type),
                                body: std::mem::take(body),
                            },
                            Ok(()) => {
                                let api_err = ApiError::upstream(
                                    "upstream_stream_truncated",
                                    "decode response stream closed before final chunk",
                                );
                                let (err_status, err_body) = encode_error_json(*surface, &api_err);
                                ResolvedResponse::Immediate {
                                    cancel_upstream: true,
                                    status: err_status,
                                    content_type: CONTENT_TYPE_JSON.into(),
                                    body: err_body,
                                }
                            }
                            Err(err) => {
                                let api_err = ApiError::upstream(
                                    "upstream_stream_error",
                                    format!("decode response stream ended with error: {err}"),
                                );
                                let (err_status, err_body) = encode_error_json(*surface, &api_err);
                                ResolvedResponse::Immediate {
                                    cancel_upstream: true,
                                    status: err_status,
                                    content_type: CONTENT_TYPE_JSON.into(),
                                    body: err_body,
                                }
                            }
                        };
                        immediate_delivery = Some((sender, resp));
                    }
                    finished_stream = streams.remove_active(&stream_id);
                }
            }
        }

        if let Some((sender, resp)) = immediate_delivery {
            let _ = sender.send(resp);
        }
        drop(finished_stream);
    }

    fn flush_streaming_overflow(&self, mut cx: Option<&mut Cx<'_>>) -> bool {
        // Synchronous callers have no Waker. Revisit each stream once per poll.
        let turns = if cx.is_some() {
            usize::MAX
        } else {
            self.overflow.lock().ready.len()
        };
        for _ in 0..turns {
            let Some(id) = self.overflow.lock().pop() else {
                return false;
            };
            self.flush_one(id, cx.as_deref());
            if let Some(cx) = cx.as_deref_mut() {
                cx.consume(1);
                if cx.should_yield() {
                    return !self.overflow.lock().ready.is_empty();
                }
            }
        }
        false
    }

    fn flush_one(&self, id: StreamKey, cx: Option<&Cx<'_>>) {
        let mut wakes = mpsc::DeferredWakes::default();
        let mut streams = self.streams.lock();
        let Some(ActiveStream::Streaming {
            tx,
            overflow,
            overflow_bytes,
            observer,
            ended,
            ..
        }) = streams.active.get_mut(&id)
        else {
            return;
        };
        let mut closed = false;
        while let Some(front) = overflow.pop_front() {
            let len = front.payload.len();
            match wakes.try_send(tx, front) {
                Ok(()) => {
                    *overflow_bytes = overflow_bytes.saturating_sub(len);
                    if cx.is_some() {
                        break;
                    }
                }
                Err(mpsc::TrySendError::Full(front)) => {
                    overflow.push_front(front);
                    break;
                }
                Err(mpsc::TrySendError::Closed(_)) => {
                    closed = true;
                    break;
                }
            }
        }
        if closed || (*ended && overflow.is_empty()) {
            let removed = streams.remove_active(&id);
            if closed && let StreamKey::Logical(req) = id {
                streams.forget(req);
            }
            drop(streams);
            drop(removed);
        } else if !overflow.is_empty() {
            // Check and register under the channel lock. A concurrent read
            // either returns capacity here or wakes this specific stream.
            let ready = cx.is_none_or(|cx| {
                let observer = observer.get_or_insert_with(|| {
                    Waker::from(Arc::new(Writable {
                        id,
                        queue: self.overflow.clone(),
                        owner: cx.waker(),
                    }))
                });
                tx.watch_writable(observer)
            });
            if ready {
                self.overflow.lock().push(id);
            }
        }
    }

    fn handle_message(&self, env: keel_link::Envelope) {
        if env.method() == keel_router::wire::WRITER_GRANT.id() {
            let from = env.from();
            let router = *self.writer_router.lock();
            if Some(from) == router
                && self.gate.lock().accepts_grant(from, env.source_session())
                && (from.peer == Peer::LOCAL
                    || (env.source_session().is_some()
                        && env.source_session() == self.link.session(from.peer)))
                && let Ok(grant) = env.take(&keel_router::wire::WRITER_GRANT)
            {
                self.grant_writer(grant);
            }
            return;
        }
        if env.method() != JOB_FAILED.id() {
            return;
        }
        let Ok(msg) = env.take(&JOB_FAILED) else {
            return;
        };
        self.fail_request(msg);
    }

    fn fail_request(&self, msg: keel_router::wire::JobFailedMsg) {
        let pending = {
            let mut requests = self.pending.lock();
            let mut streams = self.streams.lock();
            if streams.terminal(msg.req_id) {
                return;
            }
            streams.forget(msg.req_id);
            requests.remove(&msg.req_id)
        };
        if let Some(pending) = pending {
            if let Some(call) = pending.source_check {
                self.cancel_source_check(call);
            }
            pending.context.api_error("execution", &msg.error);
            let (status, body) = encode_error_json(pending.surface, &msg.error);
            let _ = pending.tx.send(ResolvedResponse::Immediate {
                cancel_upstream: false,
                status,
                content_type: CONTENT_TYPE_JSON.into(),
                body,
            });
            return;
        }

        let mut finished_stream: Option<ActiveStream> = None;
        let mut immediate_delivery: Option<(oneshot::Sender<ResolvedResponse>, ResolvedResponse)> =
            None;

        {
            let mut wakes = mpsc::DeferredWakes::default();
            let mut streams = self.streams.lock();
            if let Some(stream_id) = streams.for_request(msg.req_id)
                && let Some(entry) = streams.active.get_mut(&stream_id)
            {
                if !entry.saw_final() {
                    entry.context().api_error("execution", &msg.error);
                }
                match entry {
                    ActiveStream::Streaming {
                        surface,
                        rx,
                        tx,
                        overflow,
                        overflow_bytes,
                        ended,
                        saw_final,
                        ..
                    } => {
                        if !*saw_final {
                            *saw_final = true;
                            let err_chunk = EncodedChunk {
                                output_tokens: Some(0),
                                generated_tokens: 0,
                                failed: true,
                                seq: u64::MAX,
                                payload: encode_error_sse(*surface, &msg.error),
                                is_final: true,
                            };
                            self.queue_failure(
                                stream_id,
                                &mut wakes,
                                tx,
                                overflow,
                                overflow_bytes,
                                err_chunk,
                            );
                        }
                        *ended = true;
                        let _ = rx.take();
                        if overflow.is_empty() {
                            finished_stream = streams.remove_active(&stream_id);
                        }
                    }
                    ActiveStream::Buffered { surface, tx, .. } => {
                        if let Some(sender) = tx.take() {
                            let (status, body) = encode_error_json(*surface, &msg.error);
                            immediate_delivery = Some((
                                sender,
                                ResolvedResponse::Immediate {
                                    cancel_upstream: false,
                                    status,
                                    content_type: CONTENT_TYPE_JSON.into(),
                                    body,
                                },
                            ));
                        }
                        finished_stream = streams.remove_active(&stream_id);
                    }
                }
            }
        }

        if let Some((sender, resp)) = immediate_delivery {
            let _ = sender.send(resp);
        }
        drop(finished_stream);
    }

    fn handle_reply(&self, call: CallId, result: Result<ReplyBody, keel_link::Error>) {
        let rpc_tx = self.rpc_calls.lock().remove(&call);
        if let Some(tx) = rpc_tx {
            let _ = tx.send(result);
            return;
        }
        let sync_tx = self.sync_calls.lock().remove(&call);
        if let Some(tx) = sync_tx {
            let _ = tx.send(result);
            return;
        }
        let _gate = self.gate.lock();
        let check = self.source_checks.lock().remove(&call);
        if let Some(check) = check {
            self.finish_source_check(call, check, result);
        }
    }

    fn start_async_call<Q: Value, R: Value>(
        &self,
        to: Target<'_>,
        method: &Method<Q, R>,
        req: Q,
        opts: CallOpts,
    ) -> Result<
        (
            CallId,
            oneshot::Receiver<Result<ReplyBody, keel_link::Error>>,
        ),
        keel_link::Error,
    > {
        let (tx, rx) = oneshot::channel();
        let ep = self.endpoint.lock();
        let call_id = ep.call(to, method, req, opts)?;
        self.rpc_calls.lock().insert(call_id, tx);
        Ok((call_id, rx))
    }

    fn start_sync_call<Q: Value, R: Value>(
        &self,
        to: Addr,
        method: &Method<Q, R>,
        req: Q,
        opts: CallOpts,
    ) -> Result<
        (
            CallId,
            std_mpsc::Receiver<Result<ReplyBody, keel_link::Error>>,
        ),
        keel_link::Error,
    > {
        let (tx, rx) = std_mpsc::channel();
        let ep = self.endpoint.lock();
        let call_id = ep.call(to, method, req, opts)?;
        self.sync_calls.lock().insert(call_id, tx);
        Ok((call_id, rx))
    }

    fn cancel_call(&self, call_id: CallId) {
        let removed = self.rpc_calls.lock().remove(&call_id);
        drop(removed);
        self.sync_calls.lock().remove(&call_id);
        self.endpoint.lock().cancel(call_id);
    }
}

/// Thread-safe, cloneable handle for registering inbound response streams and `JOB_FAILED`
/// notifications on a Gateway's `keel-link::Endpoint`.
#[derive(Clone)]
pub struct ResponseStreamMux {
    inner: Arc<MuxInner>,
}

impl ResponseStreamMux {
    /// Creates a new response demultiplexer and its `keel-runtime::Source` driver over `endpoint`.
    pub fn new(link: Link, endpoint: Endpoint) -> (Self, ResponseMuxSource) {
        Self::with_channel_capacity(link, endpoint, DEFAULT_STREAM_CHANNEL_CAPACITY)
    }

    /// Creates a new response demultiplexer with a custom per-stream bounded chunk channel size.
    pub fn with_channel_capacity(
        link: Link,
        endpoint: Endpoint,
        stream_channel_capacity: usize,
    ) -> (Self, ResponseMuxSource) {
        assert!(
            stream_channel_capacity > 0,
            "stream_channel_capacity must be positive"
        );
        // Watch all peers so Router or Decode peer disconnects immediately wake pending
        // waiters and abort active response streams.
        endpoint.watch(Watch::All);
        let ep_id = endpoint.id();
        let self_link_addr = link.local_addr().map(|a| a.to_string());
        let inner = Arc::new(MuxInner {
            link,
            endpoint: Mutex::new(endpoint),
            ep_id,
            self_link_addr: Mutex::new(self_link_addr),
            stream_channel_capacity,
            max_overflow_chunks: AtomicUsize::new(DEFAULT_MAX_OVERFLOW_CHUNKS),
            max_overflow_bytes: AtomicUsize::new(DEFAULT_MAX_OVERFLOW_BYTES),
            max_buffered_response_bytes: AtomicUsize::new(DEFAULT_MAX_BUFFERED_RESPONSE_BYTES),
            gate: Mutex::default(),
            writer_router: Mutex::new(None),
            source_checks: Mutex::default(),
            router_peers: Mutex::new(HashSet::new()),
            cancellations: Mutex::default(),
            cancelling: AtomicUsize::new(0),
            dialed_addrs: Mutex::new(HashMap::new()),
            next_waiter_token: AtomicU64::new(1),
            peer_up_waiters: Mutex::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
            streams: Mutex::default(),
            movable: Default::default(),
            overflow: Arc::default(),
            rpc_calls: Mutex::new(HashMap::new()),
            sync_calls: Mutex::new(HashMap::new()),
        });
        let mux = Self {
            inner: inner.clone(),
        };
        let source = ResponseMuxSource {
            inner,
            deferred: None,
            fd_key: None,
        };
        (mux, source)
    }

    /// Configures the `keel-link` dial address advertised in [`IngressReturn::link_addr`].
    pub fn with_link_addr(self, addr: impl Into<String>) -> Self {
        self.set_link_addr(Some(addr.into()));
        self
    }

    /// Updates the `keel-link` dial address advertised in [`IngressReturn::link_addr`].
    pub fn set_link_addr(&self, addr: Option<String>) {
        *self.inner.self_link_addr.lock() = addr;
    }

    /// Returns the configured Gateway `keel-link` dial address, if any.
    pub fn link_addr(&self) -> Option<String> {
        self.inner.self_link_addr.lock().clone()
    }

    /// Overrides the per-stream backpressure overflow cap (chunk count and total payload bytes).
    pub fn with_overflow_limits(self, max_chunks: usize, max_bytes: usize) -> Self {
        self.inner
            .max_overflow_chunks
            .store(max_chunks.max(1), Ordering::Relaxed);
        self.inner
            .max_overflow_bytes
            .store(max_bytes.max(1), Ordering::Relaxed);
        self
    }

    /// Overrides the maximum byte length accumulated for a buffered (non-streaming) response.
    pub fn with_max_buffered_response_bytes(self, max_bytes: usize) -> Self {
        self.inner
            .max_buffered_response_bytes
            .store(max_bytes.max(1), Ordering::Relaxed);
        self
    }

    /// Registers a remote Router peer whose disconnect immediately fails all pending waiters
    /// bound to it (or registered without an explicit router peer).
    pub fn register_router_peer(&self, peer: Peer) {
        if peer != Peer::LOCAL {
            self.inner.router_peers.lock().insert(peer);
        }
    }

    pub fn link(&self) -> &Link {
        &self.inner.link
    }

    /// Returns the Gateway return address passed in `PreprocessedJob.ingress` so Decode Node
    /// Masters stream `RESPONSE_STREAM` (and Router sends `JOB_FAILED`) back to this endpoint.
    pub fn ingress_return(&self) -> IngressReturn {
        IngressReturn {
            proc_name: self.inner.link.name().to_string(),
            ep_id: self.inner.ep_id.0,
            link_addr: self.inner.self_link_addr.lock().clone(),
        }
    }

    /// Initiates an on-demand `keel-link` dial to `(proc_name, link_addr)` if the peer is remote
    /// and not yet connected or already being dialed at the same address.
    pub fn dial_if_needed(
        &self,
        proc_name: &str,
        link_addr: &str,
    ) -> Result<Peer, keel_link::Error> {
        if proc_name == self.inner.link.name() {
            return Ok(Peer::LOCAL);
        }
        let peer = self.inner.link.peer(proc_name);
        if self.inner.link.session(peer).is_some() {
            return Ok(peer);
        }
        let parsed: LinkAddr = link_addr.parse()?;
        let mut dialed = self.inner.dialed_addrs.lock();
        if dialed
            .get(proc_name)
            .is_some_and(|existing| existing == link_addr)
        {
            return Ok(peer);
        }
        self.inner.link.dial(DialSpec {
            name: proc_name.to_owned(),
            addr: parsed,
            retry: Retry::Backoff {
                initial: DIAL_RETRY_INITIAL,
                max: DIAL_RETRY_MAX,
                attempts: None,
            },
        })?;
        dialed.insert(proc_name.to_owned(), link_addr.to_owned());
        Ok(peer)
    }

    /// Ensures a direct `keel-link` session exists to `(proc_name, link_addr)`, dialing on demand
    /// and awaiting handshake completion up to `timeout`.
    pub async fn ensure_peer_connected(
        &self,
        proc_name: &str,
        link_addr: &str,
        timeout: Duration,
    ) -> Result<Peer, ApiError> {
        if proc_name == self.inner.link.name() {
            return Ok(Peer::LOCAL);
        }
        let peer = self.inner.link.peer(proc_name);
        if self.inner.link.session(peer).is_some() {
            return Ok(peer);
        }

        let deadline = keel_runtime::now() + timeout;
        let mut attempts = 0u8;
        loop {
            let token = self.inner.next_waiter_token.fetch_add(1, Ordering::Relaxed);
            let (tx, rx) = oneshot::channel();
            self.inner
                .peer_up_waiters
                .lock()
                .entry(peer)
                .or_default()
                .insert(token, tx);
            let waiter_guard = PeerUpWaiterGuard {
                inner: self.inner.clone(),
                peer,
                token,
                armed: true,
            };

            if let Err(err) = self.dial_if_needed(proc_name, link_addr) {
                return Err(link_error_to_api("dial_peer", err));
            }
            if self.inner.link.session(peer).is_some() {
                return Ok(peer);
            }

            match keel_runtime::timeout_at(deadline, rx).await {
                Ok(Ok(Ok(()))) => {
                    waiter_guard.disarm();
                    return Ok(peer);
                }
                Ok(Ok(Err(reason))) => {
                    waiter_guard.disarm();
                    attempts += 1;
                    if attempts >= 2 || keel_runtime::now() >= deadline {
                        return Err(ApiError::unavailable(
                            "peer_dial_failed",
                            format!(
                                "failed to connect to peer '{proc_name}' at {link_addr}: {reason}"
                            ),
                        ));
                    }
                }
                Ok(Err(_)) | Err(_) => {
                    if self.inner.link.session(peer).is_some() {
                        return Ok(peer);
                    }
                    return Err(ApiError::timeout(
                        "peer_dial_timeout",
                        format!("timed out connecting to peer '{proc_name}' at {link_addr}"),
                    ));
                }
            }
        }
    }

    /// Registers a pending request before `SUBMIT_JOB` is issued.
    pub fn register(&self, req_id: ReqId, surface: Surface, stream: bool) -> ResponseWaiter {
        self.register_with_router(req_id, surface, stream, None)
    }

    /// Registers a pending request associated with a specific Router peer.
    pub fn register_with_router(
        &self,
        req_id: ReqId,
        surface: Surface,
        stream: bool,
        router_peer: Option<Peer>,
    ) -> ResponseWaiter {
        self.register_observed(
            req_id,
            surface,
            stream,
            router_peer,
            RequestContext::detached(),
        )
    }

    pub(crate) fn register_observed(
        &self,
        req_id: ReqId,
        surface: Surface,
        stream: bool,
        router_peer: Option<Peer>,
        context: RequestContext,
    ) -> ResponseWaiter {
        let (tx, rx) = oneshot::channel();
        let replaced = self.inner.pending.lock().insert(
            req_id,
            PendingRequest {
                source_check: None,
                context,
                surface,
                router_peer,
                router_session: router_peer
                    .and_then(|peer| self.inner.link.session(peer).map(|s| s.0)),
                tx,
            },
        );
        drop(replaced);
        ResponseWaiter {
            req_id,
            surface,
            expect_stream: stream,
            mux: self.clone(),
            rx: Some(rx),
        }
    }

    /// Cancels and removes `req_id` from both pending waiters and any active response stream,
    /// immediately closing the upstream `keel-link::StreamRx` if one is open.
    pub fn unregister(&self, req_id: ReqId) {
        let mut requests = self.inner.pending.lock();
        if let Some(pending) = requests.remove(&req_id) {
            if self.inner.movable.load(Ordering::Acquire) {
                self.inner.streams.lock().forget(req_id);
            }
            drop(requests);
            if let Some(call) = pending.source_check {
                self.inner.cancel_source_check(call);
            }
            drop(pending);
            return;
        }
        drop(requests);
        let removed = {
            let mut streams = self.inner.streams.lock();
            streams.forget(req_id);
            streams
                .for_request(req_id)
                .and_then(|id| streams.remove_active(&id))
        };
        drop(removed);
    }

    /// Issues an async typed RPC over the shared `keel-link::Endpoint`, cancelling the in-flight
    /// call automatically if the returned future is dropped before completion.
    pub fn call<Q: Value, R: Value>(
        &self,
        to: Addr,
        method: &Method<Q, R>,
        req: Q,
        opts: CallOpts,
    ) -> impl Future<Output = Result<R, keel_link::Error>> + '_ {
        self.call_target(Target::Addr(to), method, req, opts)
    }

    fn call_target<Q: Value, R: Value>(
        &self,
        to: Target<'static>,
        method: &Method<Q, R>,
        req: Q,
        opts: CallOpts,
    ) -> impl Future<Output = Result<R, keel_link::Error>> + '_ {
        let method = *method;
        let started = self
            .inner
            .start_async_call(to, &method, req, opts)
            .map(|(id, rx)| {
                (
                    CallCleanupGuard {
                        inner: self.inner.clone(),
                        call_id: Some(id),
                    },
                    rx,
                )
            });
        async move {
            let (guard, rx) = started?;
            let reply = rx.await.map_err(|_| keel_link::Error::Closed)??;
            guard.disarm();
            reply.take(&method)
        }
    }

    /// Sends a typed one-way message over the shared `keel-link::Endpoint`.
    pub fn send<T: Value>(
        &self,
        to: Addr,
        msg: &Message<T>,
        value: T,
        opts: SendOpts,
    ) -> Result<(), keel_link::Error> {
        self.inner.endpoint.lock().send(to, msg, value, opts)
    }

    /// Explicitly cancels an in-flight RPC by `CallId` on the shared `Endpoint`.
    pub fn cancel_call(&self, call_id: CallId) {
        self.inner.cancel_call(call_id);
    }

    pub fn pending_count(&self) -> usize {
        self.inner.pending.lock().len()
    }

    pub fn active_stream_count(&self) -> usize {
        self.inner.streams.lock().active.len()
    }

    pub fn peer_up_waiter_count(&self) -> usize {
        self.inner
            .peer_up_waiters
            .lock()
            .values()
            .map(HashMap::len)
            .sum()
    }
}

struct PeerUpWaiterGuard {
    inner: Arc<MuxInner>,
    peer: Peer,
    token: u64,
    armed: bool,
}

impl PeerUpWaiterGuard {
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for PeerUpWaiterGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut waiters = self.inner.peer_up_waiters.lock();
            if let Some(list) = waiters.get_mut(&self.peer) {
                let sender = list.remove(&self.token);
                if list.is_empty() {
                    waiters.remove(&self.peer);
                }
                drop(waiters);
                drop(sender);
            }
        }
    }
}

struct CallCleanupGuard {
    inner: Arc<MuxInner>,
    call_id: Option<CallId>,
}

impl CallCleanupGuard {
    fn disarm(mut self) {
        self.call_id = None;
    }
}

impl Drop for CallCleanupGuard {
    fn drop(&mut self) {
        if let Some(call_id) = self.call_id.take() {
            self.inner.cancel_call(call_id);
        }
    }
}

/// Pending response handle returned by [`ResponseStreamMux::register`].
pub struct ResponseWaiter {
    req_id: ReqId,
    surface: Surface,
    expect_stream: bool,
    mux: ResponseStreamMux,
    rx: Option<oneshot::Receiver<ResolvedResponse>>,
}

impl ResponseWaiter {
    pub fn req_id(&self) -> ReqId {
        self.req_id
    }

    pub fn expect_stream(&self) -> bool {
        self.expect_stream
    }

    /// Waits for either a direct Decode `RESPONSE_STREAM` (streaming or buffered) or a Router
    /// `JOB_FAILED` notification, returning the HTTP [`GatewayResponse`].
    ///
    /// - For streaming responses, `cancel_guard` is transferred into `GatewayResponse::Stream`
    ///   so client disconnect mid-stream cancels the upstream job immediately.
    /// - Completed JSON and `JOB_FAILED` disarm the guard. Local buffering or
    ///   transport failures still need to cancel an unfinished job.
    pub async fn wait(mut self, cancel_guard: CancelGuard) -> GatewayResponse {
        let Some(rx) = self.rx.as_mut() else {
            cancel_guard.disarm();
            let err = ApiError::internal("internal_error", "response waiter already consumed");
            let (status, body) = encode_error_json(self.surface, &err);
            return GatewayResponse::Immediate {
                status,
                content_type: CONTENT_TYPE_JSON.into(),
                body,
            };
        };

        let response = rx.await;
        self.rx = None;
        match response {
            Ok(ResolvedResponse::Stream {
                status,
                content_type,
                chunks,
            }) => GatewayResponse::Stream {
                status,
                content_type,
                chunks,
                cancel_guard,
            },
            Ok(ResolvedResponse::Immediate {
                cancel_upstream,
                status,
                content_type,
                body,
            }) => {
                if !cancel_upstream {
                    cancel_guard.disarm();
                }
                GatewayResponse::Immediate {
                    status,
                    content_type,
                    body,
                }
            }
            Err(_) => {
                let err = ApiError::unavailable(
                    "response_closed",
                    "upstream response channel closed before completion",
                );
                let (status, body) = encode_error_json(self.surface, &err);
                GatewayResponse::Immediate {
                    status,
                    content_type: CONTENT_TYPE_JSON.into(),
                    body,
                }
            }
        }
    }

    /// Alias for [`ResponseWaiter::wait`].
    pub async fn into_response(self, cancel_guard: CancelGuard) -> GatewayResponse {
        self.wait(cancel_guard).await
    }
}

impl Drop for ResponseWaiter {
    fn drop(&mut self) {
        // A stream may open while SUBMIT_JOB is still awaiting its reply.
        if self.rx.is_some() {
            self.mux.unregister(self.req_id);
        }
    }
}

/// `keel-runtime::Source` driving a Gateway's shared `keel-link::Endpoint` for
/// [`ResponseStreamMux`] and [`RouterBridge`].
pub struct ResponseMuxSource {
    inner: Arc<MuxInner>,
    // Resume the in-progress frame before consuming the next endpoint event.
    deferred: Option<(StreamId, EncodedChunk)>,
    fd_key: Option<FdKey>,
}

impl ResponseMuxSource {
    /// Returns a cloneable [`ResponseStreamMux`] handle attached to this source.
    pub fn mux(&self) -> ResponseStreamMux {
        ResponseStreamMux {
            inner: self.inner.clone(),
        }
    }

    /// Non-blocking poll draining all currently queued `keel-link` events on the endpoint.
    /// Useful for synchronous test loops as well as `keel-runtime::Source::drive`.
    pub fn poll(&mut self) -> usize {
        self.inner
            .poll_endpoint_and_dispatch(&mut self.deferred, None)
            .0
    }
}

impl Source for ResponseMuxSource {
    fn name(&self) -> &str {
        "keel-gateway-ingress"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        let fd = self.inner.endpoint.lock().wait_fd().as_raw_fd();
        let key = reg.register(fd, Interest::READABLE)?;
        self.fd_key = Some(key);
        self.inner.streams.lock().waker = Some(reg.waker());
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let (_, ready) = self
            .inner
            .poll_endpoint_and_dispatch(&mut self.deferred, Some(cx));
        if ready { Flow::Again } else { Flow::Idle }
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        self.inner.streams.lock().waker.take();
        if let Some(key) = self.fd_key.take() {
            let _ = reg.deregister(key);
        }
    }
}

impl From<LocatePreprocessReply> for WorkerTarget {
    fn from(reply: LocatePreprocessReply) -> Self {
        Self {
            proc_name: reply.worker_proc,
            ep_name: reply.worker_ep,
        }
    }
}

struct CachedWorker {
    target: WorkerTarget,
    worker_link_addr: Option<String>,
    cached_at: Instant,
}

struct BridgeState {
    key_hints: Mutex<keel_router::KeyHints>,
    cached_workers: Mutex<HashMap<Option<String>, CachedWorker>>,
    refreshing_models: Mutex<HashSet<Option<String>>>,
    preprocess_calls: Mutex<HashMap<ReqId, CallId>>,
}

struct RefreshGuard {
    state: Arc<BridgeState>,
    key: Option<String>,
}

impl Drop for RefreshGuard {
    fn drop(&mut self) {
        self.state.refreshing_models.lock().remove(&self.key);
    }
}

/// Cloneable async client for communicating with `keel-router` over the shared
/// [`ResponseStreamMux`] `keel-link::Endpoint`.
#[derive(Clone)]
pub struct RouterBridge {
    mux: ResponseStreamMux,
    router_addr: Addr,
    default_timeout: Duration,
    worker_cache_ttl: Duration,
    live_timeouts: Option<crate::handler::LiveTimeouts>,
    state: Arc<BridgeState>,
}

impl RouterBridge {
    /// Creates a `RouterBridge` targeting an explicit `keel-link::Addr` and sharing `mux`'s
    /// underlying `keel-link::Endpoint` and [`ResponseMuxSource`].
    pub fn new(mux: ResponseStreamMux, router_addr: Addr, default_timeout: Duration) -> Self {
        mux.register_router_peer(router_addr.peer);
        *mux.inner.writer_router.lock() = Some(router_addr);
        Self {
            mux,
            router_addr,
            default_timeout,
            worker_cache_ttl: DEFAULT_WORKER_CACHE_TTL,
            live_timeouts: None,
            state: Arc::new(BridgeState {
                key_hints: Mutex::default(),
                cached_workers: Mutex::new(HashMap::new()),
                refreshing_models: Mutex::new(HashSet::new()),
                preprocess_calls: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub fn with_live_timeouts(mut self, timeouts: crate::handler::LiveTimeouts) -> Self {
        self.live_timeouts = Some(timeouts);
        self
    }
    pub(crate) fn live_timeouts(&self) -> Option<crate::handler::LiveTimeouts> {
        self.live_timeouts.clone()
    }
    fn timeout(&self) -> Duration {
        self.live_timeouts
            .as_ref()
            .map_or(self.default_timeout, |t| {
                Duration::from_millis(t.read().router_ms.into())
            })
    }
    fn cache_ttl(&self) -> Duration {
        self.live_timeouts
            .as_ref()
            .map_or(self.worker_cache_ttl, |t| {
                Duration::from_millis(t.read().worker_cache_ms.into())
            })
    }

    /// Configures the Gateway's advertised `keel-link` dial address on the shared mux.
    pub fn with_link_addr(self, addr: impl Into<String>) -> Self {
        self.mux.set_link_addr(Some(addr.into()));
        self
    }

    /// Overrides the TTL for cached preprocess worker targets (`Duration::ZERO` disables caching).
    pub fn with_worker_cache_ttl(mut self, ttl: Duration) -> Self {
        self.worker_cache_ttl = ttl;
        self
    }

    /// Creates a `RouterBridge` by resolving `(router_proc, router_ep)` against `mux.link()`.
    pub fn to_proc(
        mux: ResponseStreamMux,
        router_proc: impl AsRef<str>,
        router_ep: impl AsRef<str>,
        default_timeout: Duration,
    ) -> Self {
        let router_addr = resolve_addr(mux.link(), router_proc.as_ref(), router_ep.as_ref());
        Self::new(mux, router_addr, default_timeout)
    }

    pub fn mux(&self) -> &ResponseStreamMux {
        &self.mux
    }

    pub fn router_addr(&self) -> Addr {
        self.mux
            .inner
            .writer_router
            .lock()
            .unwrap_or(self.router_addr)
    }

    pub fn ingress_return(&self) -> IngressReturn {
        self.mux.ingress_return()
    }

    pub(crate) async fn claim_gateway(
        &self,
        claim: keel_router::wire::GatewayClaim,
    ) -> Result<u64, ApiError> {
        // The caller holds admission through block renewal and job submission.
        self.mux
            .call(
                self.router_addr,
                &keel_router::wire::CLAIM_GATEWAY,
                claim,
                CallOpts {
                    deadline: Some(Instant::now() + self.timeout()),
                    ..CallOpts::default()
                },
            )
            .await
            .map_err(|e| link_error_to_api("gateway_registration", e))?
    }

    /// Hints from the latest readiness sample may be missing or stale.
    pub(crate) fn key_hints(&self) -> keel_router::KeyHints {
        self.state.key_hints.lock().clone()
    }

    /// Queries `keel-router` for cluster health counts and active `cache_domains` via `CLUSTER_INFO`.
    pub async fn cluster_info(&self) -> Result<ClusterInfoReply, ApiError> {
        let _permit = self.begin_preparation()?;
        let info = self
            .mux
            .call(
                self.router_addr,
                &CLUSTER_INFO,
                ClusterInfoReq {},
                CallOpts {
                    deadline: Some(Instant::now() + self.timeout()),
                    ..CallOpts::default()
                },
            )
            .await
            .map_err(|e| link_error_to_api("cluster_info", e))?;
        self.state.key_hints.lock().clone_from(&info.key_hints);
        Ok(info)
    }

    /// Ensures the Gateway's `keel-link` has an active session to `proc_name`, dialing `link_addr`
    /// on demand when provided.
    pub async fn ensure_worker_connected(
        &self,
        proc_name: &str,
        link_addr: Option<&str>,
    ) -> Result<Peer, ApiError> {
        if proc_name == self.mux.link().name() {
            return Ok(Peer::LOCAL);
        }
        let peer = self.mux.link().peer(proc_name);
        if self.mux.link().session(peer).is_some() {
            return Ok(peer);
        }
        let Some(addr) = link_addr.filter(|s| !s.is_empty()) else {
            return Ok(peer);
        };
        self.mux
            .ensure_peer_connected(proc_name, addr, self.timeout())
            .await
    }

    /// Returns the cached `worker_link_addr` for `model_hint`, if present and unexpired.
    pub fn cached_worker_link_addr(&self, model_hint: Option<&str>) -> Option<String> {
        self.cached_worker(model_hint).and_then(|(_, addr)| addr)
    }

    /// Queries `keel-router` for a Host `PreprocessWorker` via `LOCATE_PREPROCESS`, dialing
    /// `worker_link_addr` on demand when the selected remote worker is not yet connected.
    pub fn locate_preprocess(
        &self,
        req: LocatePreprocessReq,
    ) -> BoxFuture<'_, Result<LocatePreprocessReply, ApiError>> {
        Box::pin(async move {
            let _permit = self.begin_preparation()?;
            self.locate_preprocess_away(req, None).await
        })
    }

    pub(crate) fn locate_preprocess_away(
        &self,
        req: LocatePreprocessReq,
        avoid: Option<ProcName>,
    ) -> BoxFuture<'_, Result<LocatePreprocessReply, ApiError>> {
        let model_key = req.model_id.clone();
        Box::pin(async move {
            let opts = CallOpts {
                deadline: Some(Instant::now() + self.timeout()),
                ..CallOpts::default()
            };
            let reply = if let Some(worker) = avoid {
                match self
                    .mux
                    .call(
                        self.router_addr,
                        &LOCATE_PREPROCESS_AWAY,
                        (req.clone(), worker),
                        opts,
                    )
                    .await
                {
                    // Older peers can still pick a worker within the original deadline.
                    Err(keel_link::Error::Rejected(keel_link::RejectReason::UnknownMethod)) => {
                        self.mux
                            .call(self.router_addr, &LOCATE_PREPROCESS, req, opts)
                            .await
                    }
                    result => result,
                }
            } else {
                self.mux
                    .call(self.router_addr, &LOCATE_PREPROCESS, req, opts)
                    .await
            }
            .map_err(|e| link_error_to_api("locate_preprocess", e))?;
            self.cache_worker(
                model_key,
                WorkerTarget::from(reply.clone()),
                reply.worker_link_addr.clone(),
            );
            if let Some(ref addr) = reply.worker_link_addr
                && !addr.is_empty()
                && reply.worker_proc != self.mux.link().name()
            {
                let _ = self
                    .mux
                    .ensure_peer_connected(&reply.worker_proc, addr, self.timeout())
                    .await?;
            }
            Ok(reply)
        })
    }

    /// Convenience async wrapper around [`RouterBridge::locate_preprocess`] returning a
    /// [`WorkerTarget`]. Uses the unexpired local worker cache when available and awaits
    /// peer connection asynchronously without blocking the event loop.
    pub fn locate_worker(
        &self,
        model_hint: Option<&str>,
        body_bytes: u64,
        has_media_hint: bool,
        affinity_key: Option<u64>,
    ) -> BoxFuture<'_, Result<WorkerTarget, ApiError>> {
        let model_key = model_hint.map(ToOwned::to_owned);
        Box::pin(async move {
            if let Some((cached, link_addr)) = self.cached_worker(model_key.as_deref()) {
                if let Some(addr) = link_addr.as_deref().filter(|s| !s.is_empty())
                    && cached.proc_name != self.mux.link().name()
                {
                    let _ = self
                        .mux
                        .ensure_peer_connected(&cached.proc_name, addr, self.timeout())
                        .await?;
                }
                return Ok(cached);
            }
            let req = LocatePreprocessReq {
                tier: Default::default(),
                model_id: model_key,
                body_bytes,
                has_media_hint,
                affinity_key,
                gateway_proc: self.mux.link().name().to_string(),
            };
            self.locate_preprocess(req).await.map(WorkerTarget::from)
        })
    }

    /// Submits a preprocessed job to `keel-router` via `SUBMIT_JOB`.
    pub async fn submit_job(&self, job: PreprocessedJob) -> Result<SubmitJobReply, ApiError> {
        let _permit = self.begin_preparation()?;
        self.submit_prepared(job).await
    }

    /// The generation pipeline already holds admission through the submit reply.
    pub(crate) async fn submit_prepared(
        &self,
        job: PreprocessedJob,
    ) -> Result<SubmitJobReply, ApiError> {
        // Backpressure new work instead of discarding a cancellation for
        // a request that the router may already be executing.
        if self
            .mux
            .inner
            .cancellations
            .lock()
            .overloaded(self.router_addr.peer)
        {
            return Ok(SubmitJobReply {
                req_id: job.req_id,
                accepted: false,
                queue_depth: 0,
                reject_error: Some(ApiError::overloaded(
                    "router_cancel_backlog",
                    "router cancellation queue is full",
                )),
            });
        }
        let session = self
            .mux
            .inner
            .pending
            .lock()
            .get(&job.req_id)
            .filter(|p| p.router_peer == Some(self.router_addr.peer))
            .and_then(|p| p.router_session);
        let target = session.map_or(Target::Addr(self.router_addr), |id| {
            Target::Session(self.router_addr, id)
        });
        self.mux
            .call_target(
                target,
                &SUBMIT_JOB,
                job,
                CallOpts {
                    deadline: Some(Instant::now() + self.timeout()),
                    ..CallOpts::default()
                },
            )
            .await
            .map_err(|e| link_error_to_api("submit_job", e))
    }

    /// Immediately unregisters `req_id` from [`ResponseStreamMux`] (aborting any open response
    /// stream) and sends a `CANCEL_JOB` message to `keel-router`.
    pub fn cancel_job(&self, req_id: ReqId) {
        let _guard = self.mux.inner.begin_cancel();
        self.mux.unregister(req_id);
        let call_id = self.state.preprocess_calls.lock().remove(&req_id);
        if let Some(call_id) = call_id {
            self.mux.cancel_call(call_id);
        }
        let delivery = self.mux.inner.cancel_job(self.router_addr, req_id);
        let event = obs::Event::new("gateway", "gateway.cancel")
            .req(req_id.0)
            .label("stage", "cancellation")
            .label("delivery", delivery);
        if matches!(delivery, "no_session" | "send_failed") {
            event.warn().emit();
        } else {
            event.emit();
        }
    }

    /// Sends an urgent `DROP_MEDIA` message directly to a `PreprocessWorker` to reclaim staged
    /// compressed media blobs (for example when a request is cancelled right after preprocessing).
    pub fn drop_media(
        &self,
        worker_proc: &str,
        worker_ep: &str,
        req_id: ReqId,
        blob_ids: Vec<u64>,
    ) -> Result<(), keel_link::Error> {
        let addr = resolve_addr(self.mux.link(), worker_proc, worker_ep);
        self.mux.send(
            addr,
            &DROP_MEDIA,
            DropMediaMsg { req_id, blob_ids },
            SendOpts {
                prio: Prio::Urgent,
                flush: Flush::Now,
            },
        )
    }

    /// Associates an in-flight preprocessing RPC `call_id` with `req_id` so cancellation during
    /// [`CancelStage::Preprocessing`] automatically cancels that call.
    pub fn track_preprocess_call(&self, req_id: ReqId, call_id: CallId) {
        self.state.preprocess_calls.lock().insert(req_id, call_id);
    }

    /// Clears a tracked preprocessing RPC once Phase-A preprocessing finishes.
    pub fn untrack_preprocess_call(&self, req_id: ReqId) {
        self.state.preprocess_calls.lock().remove(&req_id);
    }

    /// Invalidates cached preprocess worker entries so subsequent lookups re-query `keel-router`.
    /// Passing `Some(model)` clears only that model's slot; passing `None` clears the entire cache.
    pub fn invalidate_cached_worker(&self, model_hint: Option<&str>) {
        let mut cache = self.state.cached_workers.lock();
        match model_hint {
            Some(model) => {
                cache.remove(&Some(model.to_string()));
            }
            None => {
                cache.clear();
            }
        }
    }

    fn cache_worker(
        &self,
        model_key: Option<String>,
        target: WorkerTarget,
        worker_link_addr: Option<String>,
    ) {
        if self.cache_ttl().is_zero() {
            return;
        }
        let mut cache = self.state.cached_workers.lock();
        cache.insert(
            model_key,
            CachedWorker {
                target,
                worker_link_addr,
                cached_at: Instant::now(),
            },
        );
    }

    fn cached_worker(&self, model_hint: Option<&str>) -> Option<(WorkerTarget, Option<String>)> {
        if self.cache_ttl().is_zero() {
            return None;
        }
        let now = Instant::now();
        let key = model_hint.map(ToOwned::to_owned);
        let cache = self.state.cached_workers.lock();
        if let Some(entry) = cache.get(&key)
            && now.saturating_duration_since(entry.cached_at) < self.cache_ttl()
        {
            return Some((entry.target.clone(), entry.worker_link_addr.clone()));
        }
        None
    }

    fn stale_cached_worker(
        &self,
        model_hint: Option<&str>,
    ) -> Option<(WorkerTarget, Option<String>)> {
        if self.cache_ttl().is_zero() {
            return None;
        }
        let key = model_hint.map(ToOwned::to_owned);
        let cache = self.state.cached_workers.lock();
        cache
            .get(&key)
            .map(|entry| (entry.target.clone(), entry.worker_link_addr.clone()))
    }

    fn dial_nonblocking(&self, proc_name: &str, link_addr: Option<&str>) {
        let Some(addr) = link_addr.filter(|s| !s.is_empty()) else {
            return;
        };
        if proc_name == self.mux.link().name() {
            return;
        }
        let _ = self.mux.dial_if_needed(proc_name, addr);
    }

    fn spawn_background_refresh(&self, model_key: Option<String>, req: LocatePreprocessReq) {
        if self.cache_ttl().is_zero() {
            return;
        }
        if !self
            .state
            .refreshing_models
            .lock()
            .insert(model_key.clone())
        {
            return;
        }
        let bridge = self.clone();
        drop(keel_runtime::spawn_local(async move {
            let _guard = RefreshGuard {
                state: bridge.state.clone(),
                key: model_key,
            };
            let _ = bridge.locate_preprocess(req).await;
        }));
    }

    fn dial_cached_or_located(&self, proc_name: &str, link_addr: Option<&str>, deadline: Instant) {
        let Some(addr) = link_addr.filter(|s| !s.is_empty()) else {
            return;
        };
        if proc_name == self.mux.link().name() {
            return;
        }
        let Ok(peer) = self.mux.dial_if_needed(proc_name, addr) else {
            return;
        };
        // Never spin-wait on the single-threaded reactor; async callers use `ensure_peer_connected`.
        if keel_runtime::on_loop() {
            return;
        }
        while self.mux.link().session(peer).is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

impl PreprocessLocator for RouterBridge {
    fn select_worker(
        &self,
        model_hint: Option<&str>,
        body_bytes: u64,
        has_media_hint: bool,
        affinity_key: Option<u64>,
    ) -> Option<WorkerTarget> {
        let _permit = self.begin_preparation().ok()?;
        let model_key = model_hint.map(ToOwned::to_owned);
        let req = LocatePreprocessReq {
            tier: Default::default(),
            model_id: model_key.clone(),
            body_bytes,
            has_media_hint,
            affinity_key,
            gateway_proc: self.mux.link().name().to_string(),
        };

        if keel_runtime::on_loop() {
            if let Some((cached, link_addr)) = self.cached_worker(model_hint) {
                self.dial_nonblocking(&cached.proc_name, link_addr.as_deref());
                return Some(cached);
            }
            if let Some((stale, link_addr)) = self.stale_cached_worker(model_hint) {
                self.spawn_background_refresh(model_key, req);
                self.dial_nonblocking(&stale.proc_name, link_addr.as_deref());
                return Some(stale);
            }
            self.spawn_background_refresh(model_key, req);
            return None;
        }

        if let Some((cached, link_addr)) = self.cached_worker(model_hint) {
            self.dial_cached_or_located(
                &cached.proc_name,
                link_addr.as_deref(),
                Instant::now() + self.timeout(),
            );
            return Some(cached);
        }

        let deadline = Instant::now() + self.timeout();
        let (call_id, rx) = self
            .mux
            .inner
            .start_sync_call(
                self.router_addr,
                &LOCATE_PREPROCESS,
                req,
                CallOpts {
                    deadline: Some(deadline),
                    ..CallOpts::default()
                },
            )
            .ok()?;

        match rx.recv_timeout(self.timeout()) {
            Ok(Ok(body)) => {
                let reply = body.take(&LOCATE_PREPROCESS).ok()?;
                let link_addr = reply.worker_link_addr.clone();
                let target = WorkerTarget::from(reply);
                self.cache_worker(model_key, target.clone(), link_addr.clone());
                self.dial_cached_or_located(&target.proc_name, link_addr.as_deref(), deadline);
                Some(target)
            }
            Ok(Err(_)) | Err(std_mpsc::RecvTimeoutError::Disconnected) => None,
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                self.mux.cancel_call(call_id);
                None
            }
        }
    }

    fn invalidate_worker(&self, model_hint: Option<&str>, _failed: &WorkerTarget) {
        self.invalidate_cached_worker(model_hint);
    }
}

impl CancelSink for RouterBridge {
    fn on_cancel(&self, req_id: ReqId, stage: CancelStage) {
        match stage {
            CancelStage::Preprocessing => {
                self.mux.unregister(req_id);
                if let Some(call_id) = self.state.preprocess_calls.lock().remove(&req_id) {
                    self.mux.cancel_call(call_id);
                }
            }
            CancelStage::Submitted => {
                self.cancel_job(req_id);
            }
        }
    }
}

fn resolve_addr(link: &Link, proc_name: &str, ep_name: &str) -> Addr {
    let peer = if proc_name == link.name() {
        Peer::LOCAL
    } else {
        link.peer(proc_name)
    };
    Addr {
        peer,
        ep: EpId::of(ep_name),
    }
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;

    #[test]
    fn dropping_peer_waiters_only_retires_their_own_dials() {
        let link = Link::new(Default::default()).unwrap();
        let ep = link.endpoint("gateway", Default::default()).unwrap();
        let peer = link.peer("worker");
        let (mux, _source) = ResponseStreamMux::new(link, ep);
        let rt = keel_runtime::Runtime::builder()
            .add_loop(keel_runtime::LoopConfig::current("dial-burst"))
            .build()
            .unwrap();
        rt.block_on(keel_runtime::LoopId(0), async {
            // Hold the Link driver until all callers share the same dial.
            let mut cx = std::task::Context::from_waker(Waker::noop());
            let mut pending = Vec::new();
            for _ in 0..1024 {
                let mut call = Box::pin(mux.ensure_peer_connected(
                    "worker",
                    "tcp:127.0.0.1:1",
                    Duration::from_secs(60),
                ));
                assert!(call.as_mut().poll(&mut cx).is_pending());
                pending.push(call);
            }
            pending.truncate(2);
            assert_eq!(mux.peer_up_waiter_count(), 2);
            mux.inner.handle_peer_event(PeerEvent::Up {
                peer,
                session: SessionId(1),
                incarnation: keel_link::Incarnation(1),
                services: Vec::new(),
            });
            for call in pending {
                assert_eq!(call.await.unwrap(), peer);
            }
            assert_eq!(mux.peer_up_waiter_count(), 0);
        })
        .unwrap();
        rt.shutdown();
    }

    #[test]
    fn mixed_disconnects_and_job_failures_leave_unrelated_streams_live() {
        let link = Link::new(Default::default()).unwrap();
        let ep = link.endpoint("gateway", Default::default()).unwrap();
        let decode = link.endpoint("decode", Default::default()).unwrap();
        let addr = ep.addr();
        let (mux, mut source) = ResponseStreamMux::with_channel_capacity(link, ep, 1);
        let mut requests = Vec::new();
        for i in 0..4096 {
            let req_id = ReqId(i);
            let is_stream = i % 2 == 0;
            let waiter = mux.register(req_id, Surface::Chat, is_stream);
            let tx = decode
                .open_stream(
                    addr,
                    &RESPONSE_STREAM,
                    keel_router::ResponseHead {
                        req_id,
                        status_code: 200,
                        is_stream,
                        content_type: "application/json".into(),
                    },
                    Default::default(),
                )
                .unwrap();
            requests.push((req_id, waiter, tx));
        }
        source.poll();
        assert_eq!(mux.active_stream_count(), requests.len());
        for (id, _, _) in &requests[1..] {
            if id.0 % 4 < 2 {
                mux.unregister(*id);
            } else {
                mux.inner.fail_request(keel_router::wire::JobFailedMsg {
                    req_id: *id,
                    error: ApiError::upstream("failed", "decode stopped"),
                });
            }
        }
        assert_eq!(mux.active_stream_count(), 1);
        let (_, waiter, tx) = &mut requests[0];
        tx.send(EncodedChunk {
            seq: 1,
            payload: vec![7],
            is_final: true,
            failed: false,
            generated_tokens: 0,
            output_tokens: None,
        })
        .unwrap();
        source.poll();
        let ResolvedResponse::Stream { mut chunks, .. } =
            waiter.rx.as_mut().unwrap().try_recv().unwrap()
        else {
            panic!("expected SSE")
        };
        assert_eq!(chunks.try_recv().unwrap().payload, [7]);
        assert_eq!(mux.active_stream_count(), 0);
    }

    #[test]
    fn full_sse_overflow_keeps_the_accepted_prefix_on_failure() {
        let link = Link::new(keel_link::LinkConfig {
            name: "sse-prefix".into(),
            ..Default::default()
        })
        .unwrap();
        let ep = link.endpoint("gateway", Default::default()).unwrap();
        let decode = link.endpoint("decode", Default::default()).unwrap();
        let addr = ep.addr();
        let (mux, mut source) = ResponseStreamMux::with_channel_capacity(link, ep, 1);
        let mux = mux.with_overflow_limits(1, 8);
        let req_id = ReqId(40);
        let mut waiter = mux.register(req_id, Surface::Chat, true);
        let mut tx = decode
            .open_stream(
                addr,
                &RESPONSE_STREAM,
                keel_router::ResponseHead {
                    req_id,
                    status_code: 200,
                    is_stream: true,
                    content_type: "text/event-stream".into(),
                },
                Default::default(),
            )
            .unwrap();
        for seq in 1..=2 {
            tx.send(EncodedChunk {
                seq,
                payload: vec![seq as u8],
                is_final: false,
                failed: false,
                generated_tokens: 0,
                output_tokens: None,
            })
            .unwrap();
        }
        source.poll();
        mux.inner.fail_request(keel_router::wire::JobFailedMsg {
            req_id,
            error: ApiError::upstream("failed", "decode stopped"),
        });
        let ResolvedResponse::Stream { mut chunks, .. } =
            waiter.rx.as_mut().unwrap().try_recv().unwrap()
        else {
            panic!("expected SSE")
        };
        for seq in 1..=2 {
            let chunk = chunks.try_recv().unwrap();
            assert_eq!(chunk.payload, [seq]);
            assert!(!chunk.is_final);
            source.poll();
        }
        assert_eq!(mux.active_stream_count(), 0);
    }

    #[test]
    fn cancellation_pressure_rotates_peers_and_retains_inflight_cancels() {
        let mut pending = Cancellations::default();
        let cancel = |peer, id| PendingCancel {
            to: Addr {
                peer: Peer(peer),
                ep: EpId(1),
            },
            session: SessionId(peer),
            id: ReqId(id),
        };
        for id in 0..=CANCEL_BACKLOG_LIMIT {
            pending.push(cancel(1, id as u64));
        }
        pending.push(cancel(2, 42));
        assert!(pending.overloaded(Peer(1)));
        assert!(!pending.overloaded(Peer(2)));
        assert!(!pending.flush(|_| false, || true));
        for (peer, id) in [(1, 0), (2, 42), (1, 1)] {
            assert!(pending.flush(
                |c| {
                    assert_eq!((c.to.peer, c.id), (Peer(peer), ReqId(id)));
                    true
                },
                || true,
            ));
        }
        assert!(!pending.overloaded(Peer(1)));
        assert_eq!(pending.queues[&Peer(1)].len(), CANCEL_BACKLOG_LIMIT - 1);
    }
}
