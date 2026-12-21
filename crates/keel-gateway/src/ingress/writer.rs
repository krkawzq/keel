//! Opt-in writer ownership. The owner loop serializes the Link marker,
//! deferred items and physical opens. HTTP queues are keyed independently
//! of the current producer, including while an overflow observer is asleep.

use super::*;
use keel_response::ResponseFrame;
use keel_response::handover::{
    self, AttachWriter, SealWriter, WriterAttached, WriterError, WriterSealed,
};
use keel_router::ResponseHead;

pub(crate) const SEAL_PENDING_WRITER: keel_link::Method<
    (keel_router::wire::MoveKey, u64),
    Result<WriterSealed, WriterError>,
> = keel_link::Method::new("gateway.elastic.seal_pending_writer", 1);
pub const SEAL_WRITER: Method<SealWriter, Result<WriterSealed, WriterError>> =
    Method::new(handover::SEAL_METHOD, handover::VERSION);
pub const ATTACH_WRITER: keel_link::StreamKind<AttachWriter, ResponseFrame> =
    keel_link::StreamKind::new(handover::ATTACH_STREAM, handover::VERSION);
pub const WRITER_ATTACHED: Message<WriterAttached> =
    Message::new(handover::ATTACHED_MESSAGE, handover::VERSION);

type SourceIdentity = (Addr, Option<SessionId>);
const RECEIPT_TTL: Duration = Duration::from_secs(60);
const MAX_RECEIPTS: usize = 4096;
const MAX_ALLOWANCE: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StreamKey {
    Physical(StreamId),
    Logical(ReqId),
}

impl std::hash::Hash for StreamKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Keep the two-word StreamId hash on the ordinary delivery path.
        match self {
            Self::Physical(id) => std::hash::Hash::hash(id, state),
            Self::Logical(req) => std::hash::Hash::hash(req, state),
        }
    }
}

struct Writer {
    owner_epoch: u64,
    source: SourceIdentity,
    physical: Option<StreamId>,
    pre_head: Option<StreamRx>,
    head: Option<ResponseHead>,
    sealed_at: Option<u64>,
    move_sequence: Option<u64>,
    pending_delivery: bool,
    authorized: Option<(u64, SourceIdentity)>,
    last_accepted_seq: u64,
    hashes: Vec<[u8; 32]>,
    terminal: bool,
    timeout: Duration,
    deadline: Instant,
    alarm: Instant,
    paused: Option<(Instant, Duration)>,
    remaining: Duration,
    router: Option<Addr>,
}

impl Writer {
    // Buffered generation may legitimately produce no frames for longer
    // than a streaming idle interval. Only the sealed handoff is timed.
    fn awaiting_first_frame(&self) -> bool {
        self.pending_delivery && self.pre_head.is_some()
    }

    fn clear_pause(&mut self, now: Instant) {
        if let Some((start, allowance)) = self.paused.take() {
            let unused = allowance.saturating_sub(now.saturating_duration_since(start));
            self.deadline -= unused;
            self.remaining += unused;
        }
    }

    fn check_attach(&self, bind: AttachWriter, source: SourceIdentity) -> Result<(), WriterError> {
        if self.terminal {
            return Err(WriterError::Terminal);
        }
        if self.sealed_at.is_none()
            || self.physical.is_some()
            || bind.new_owner_epoch <= self.owner_epoch
            || self.authorized != Some((bind.new_owner_epoch, source))
        {
            return Err(WriterError::Fenced);
        }
        if bind.expected_sealed_seq != self.last_accepted_seq
            || self.last_accepted_seq.checked_add(1) != Some(bind.next_seq)
        {
            return Err(WriterError::Gap);
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Streams {
    pub(super) active: HashMap<StreamKey, ActiveStream>,
    by_request: HashMap<ReqId, StreamKey>,
    physical: HashMap<StreamId, ReqId>,
    writers: HashMap<ReqId, Writer>,
    receipts: std::collections::BTreeSet<(Instant, ReqId)>,
    // A lower bound suffices. Moving a deadline later costs no index update.
    alarms: std::collections::BTreeSet<(Instant, ReqId)>,
    pub(super) waker: Option<Waker>,
}

impl ActiveStream {
    pub(super) fn receiver(&self) -> Option<&StreamRx> {
        match self {
            Self::Streaming { rx, .. } | Self::Buffered { rx, .. } => rx.as_ref(),
        }
    }

    fn replace_receiver(&mut self, next: Option<StreamRx>) -> Option<StreamRx> {
        match self {
            Self::Streaming {
                rx, decode_session, ..
            }
            | Self::Buffered {
                rx, decode_session, ..
            } => {
                *decode_session = next.as_ref().and_then(StreamRx::source_session);
                std::mem::replace(rx, next)
            }
        }
    }
}

impl Streams {
    // Keep cancellation and job failure independent of the number of live
    // responses. The same lock covers promotion to a movable writer.
    pub(super) fn for_request(&self, req: ReqId) -> Option<StreamKey> {
        self.by_request.get(&req).copied()
    }

    pub(super) fn insert_active(
        &mut self,
        key: StreamKey,
        stream: ActiveStream,
    ) -> Option<ActiveStream> {
        let previous = self.by_request.insert(stream.req_id(), key);
        debug_assert!(previous.is_none());
        self.active.insert(key, stream)
    }

    pub(super) fn remove_active(&mut self, key: &StreamKey) -> Option<ActiveStream> {
        let stream = self.active.remove(key)?;
        let previous = self.by_request.remove(&stream.req_id());
        debug_assert_eq!(previous, Some(*key));
        Some(stream)
    }

    fn arm(&mut self, req: ReqId) {
        let w = self.writers.get_mut(&req).unwrap();
        if w.deadline < w.alarm {
            self.alarms.remove(&(w.alarm, req));
            w.alarm = w.deadline;
            self.alarms.insert((w.alarm, req));
        }
    }

    pub(super) fn terminal(&self, req: ReqId) -> bool {
        self.writers.get(&req).is_some_and(|w| w.terminal)
    }

    pub(super) fn router(&self, req: ReqId) -> Option<Addr> {
        self.writers.get(&req)?.router
    }

    pub(super) fn disconnected(&self, peer: Peer, session: SessionId) -> Vec<StreamId> {
        self.writers
            .values()
            .filter_map(|w| {
                let (addr, bound) = w.source;
                w.physical
                    .filter(|_| addr.peer == peer && bound == Some(session))
            })
            .collect()
    }

    pub(super) fn key(&self, id: StreamId) -> StreamKey {
        if !self.physical.is_empty()
            && let Some(&req) = self.physical.get(&id)
        {
            return StreamKey::Logical(req);
        }
        StreamKey::Physical(id)
    }

    pub(super) fn forget(&mut self, req: ReqId) {
        if let Some(w) = self.writers.remove(&req) {
            self.alarms.remove(&(w.alarm, req));
            if let Some(id) = w.physical {
                self.physical.remove(&id);
            }
            if w.terminal {
                self.receipts.remove(&(w.deadline, req));
            }
        }
    }

    pub(super) fn accepts_item(&self, id: StreamId, item: &keel_link::Item) -> bool {
        let key = self.key(id);
        let rx = self
            .active
            .get(&key)
            .and_then(ActiveStream::receiver)
            .or_else(|| {
                self.physical
                    .get(&id)
                    .and_then(|req| self.writers.get(req))?
                    .pre_head
                    .as_ref()
            });
        rx.is_some_and(|rx| rx.id() == id && item.belongs_to(rx))
    }

    pub(super) fn open_key(
        &mut self,
        rx: &StreamRx,
        head: &ResponseHead,
        resumed: bool,
    ) -> Option<StreamKey> {
        if self.by_request.contains_key(&head.req_id)
            || self.active.contains_key(&StreamKey::Physical(rx.id()))
            || (!resumed && self.physical.contains_key(&rx.id()))
        {
            return None;
        }
        let Some(w) = self.writers.get_mut(&head.req_id) else {
            return (!resumed).then_some(StreamKey::Physical(rx.id()));
        };
        if w.terminal
            || w.sealed_at.is_some()
            || w.head.is_some()
            || Instant::now() >= w.deadline
            || w.source != (rx.from(), rx.source_session())
            || (resumed && w.physical != Some(rx.id()))
            || (!resumed && w.physical.is_some())
        {
            return None;
        }
        w.head = Some(head.clone());
        w.physical = Some(rx.id());
        self.physical.insert(rx.id(), head.req_id);
        Some(StreamKey::Logical(head.req_id))
    }

    pub(super) fn check(
        &self,
        req: ReqId,
        physical: StreamId,
        chunk: &EncodedChunk,
    ) -> Result<Option<[u8; 32]>, WriterError> {
        let w = self.writers.get(&req).ok_or(WriterError::Cancelled)?;
        if w.physical != Some(physical) || w.sealed_at.is_some() || w.terminal {
            return Err(WriterError::Fenced);
        }
        if Instant::now() >= w.deadline {
            return Err(WriterError::Cancelled);
        }
        if chunk.seq == 0 || chunk.seq > w.last_accepted_seq.saturating_add(1) {
            return Err(WriterError::Gap);
        }
        let hash = handover::frame_digest(
            chunk.seq,
            &chunk.payload,
            chunk.is_final,
            chunk.output_tokens,
            chunk.generated_tokens,
            chunk.failed,
        );
        if chunk.seq <= w.last_accepted_seq {
            let offset = w.last_accepted_seq - chunk.seq;
            return if w.hashes.iter().rev().nth(offset as usize) == Some(&hash) {
                Ok(None)
            } else {
                Err(WriterError::Conflict)
            };
        }
        if w.hashes.len() >= handover::MAX_OUTPUT_BYTES / 32 {
            return Err(WriterError::Busy);
        }
        Ok(Some(hash))
    }

    pub(super) fn accept(&mut self, req: ReqId, seq: u64, digest: [u8; 32], terminal: bool) {
        let w = self.writers.get_mut(&req).unwrap();
        let now = Instant::now();
        w.clear_pause(now);
        w.last_accepted_seq = seq;
        w.terminal = terminal;
        if terminal {
            w.deadline = now + RECEIPT_TTL;
            w.hashes = Vec::new();
            w.head = None;
            if let Some(id) = w.physical.take() {
                self.physical.remove(&id);
            }
        } else {
            w.hashes.push(digest);
            w.deadline = now.checked_add(w.timeout).unwrap_or(now);
        }
        let deadline = w.deadline;
        if deadline < w.alarm {
            self.arm(req);
        }
        if terminal {
            self.receipts.insert((deadline, req));
            if self.receipts.len() > MAX_RECEIPTS
                && let Some((_, oldest)) = self.receipts.pop_first()
            {
                self.forget(oldest);
            }
        }
    }
}

impl ResponseStreamMux {
    /// Trusted Router hook, called after register and before the first open.
    /// Bind an exact endpoint and Link session. Ordinary registrations need
    /// neither a writer ledger nor a progress timer.
    pub fn enable_movable(
        &self,
        req: ReqId,
        owner_epoch: u64,
        source: Addr,
        timeout: Duration,
        router: Option<Addr>,
    ) -> Result<(), WriterError> {
        let identity = self.writer_identity(source)?;
        let deadline = Instant::now()
            .checked_add(timeout)
            .filter(|_| !timeout.is_zero())
            .ok_or(WriterError::Busy)?;
        let wake = {
            let pending = self.inner.pending.lock();
            if pending.get(&req).is_none_or(|r| r.tx.is_closed()) {
                return Err(WriterError::Cancelled);
            }
            let mut streams = self.inner.streams.lock();
            if streams.writers.contains_key(&req) {
                return Err(WriterError::Busy);
            }
            streams.writers.insert(
                req,
                Writer {
                    owner_epoch,
                    source: identity,
                    physical: None,
                    pre_head: None,
                    head: None,
                    sealed_at: None,
                    move_sequence: None,
                    pending_delivery: false,
                    authorized: None,
                    last_accepted_seq: 0,
                    hashes: Vec::new(),
                    terminal: false,
                    timeout,
                    deadline,
                    alarm: deadline,
                    paused: None,
                    remaining: MAX_ALLOWANCE,
                    router,
                },
            );
            streams.alarms.insert((deadline, req));
            self.inner.movable.store(true, Ordering::Release);
            streams.waker.clone()
        };
        if let Some(w) = wake {
            w.wake()
        }
        Ok(())
    }

    fn writer_identity(&self, addr: Addr) -> Result<SourceIdentity, WriterError> {
        let session = if addr.peer == Peer::LOCAL {
            None
        } else {
            Some(
                self.inner
                    .link
                    .session(addr.peer)
                    .ok_or(WriterError::Fenced)?
                    .0,
            )
        };
        Ok((addr, session))
    }

    /// Only a trusted owner commit may install the next grant. The stream
    /// header alone never authorizes its sender.
    pub fn authorize_writer(
        &self,
        req: ReqId,
        epoch: u64,
        source: Addr,
    ) -> Result<(), WriterError> {
        let identity = self.writer_identity(source)?;
        let mut streams = self.inner.streams.lock();
        let w = streams
            .writers
            .get_mut(&req)
            .ok_or(WriterError::Cancelled)?;
        if w.terminal {
            return Err(WriterError::Terminal);
        }
        if Instant::now() >= w.deadline {
            return Err(WriterError::Cancelled);
        }
        if w.sealed_at.is_none()
            || epoch <= w.owner_epoch
            || w.authorized.is_some_and(|grant| grant != (epoch, identity))
        {
            return Err(WriterError::Fenced);
        }
        w.authorized = Some((epoch, identity));
        Ok(())
    }

    /// Apply only to Router-confirmed work. The allowance is cumulative
    /// across moves and never alters the HTTP delivery or client deadlines.
    pub fn mark_writer_paused(&self, req: ReqId, allowance: Duration) -> Result<(), WriterError> {
        let mut streams = self.inner.streams.lock();
        let w = streams
            .writers
            .get_mut(&req)
            .ok_or(WriterError::Cancelled)?;
        let now = Instant::now();
        if w.terminal
            || w.paused.is_some()
            || now >= w.deadline
            || allowance.is_zero()
            || allowance > w.remaining
        {
            return Err(WriterError::Busy);
        }
        w.deadline = w.deadline.checked_add(allowance).ok_or(WriterError::Busy)?;
        w.remaining -= allowance;
        w.paused = Some((now, allowance));
        Ok(())
    }

    pub fn clear_writer_paused(&self, req: ReqId) {
        let mut streams = self.inner.streams.lock();
        if let Some(w) = streams.writers.get_mut(&req) {
            w.clear_pause(Instant::now());
            streams.arm(req);
        }
        let wake = streams.waker.clone();
        drop(streams);
        if let Some(w) = wake {
            w.wake()
        }
    }
}

#[derive(Default)]
pub(super) struct SourceChecks {
    calls: HashMap<CallId, SourceCheck>,
    requests: HashMap<keel_link::RequestId, CallId>,
}

impl SourceChecks {
    pub(super) fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    fn insert(&mut self, call: CallId, check: SourceCheck) {
        self.requests.insert(check.reply.request(), call);
        self.calls.insert(call, check);
    }

    pub(super) fn remove(&mut self, call: &CallId) -> Option<SourceCheck> {
        let check = self.calls.remove(call)?;
        // A reconnected caller may reuse its correlation number. A late
        // receipt cannot remove the replacement's cancellation route.
        let key = check.reply.request();
        if self.requests.get(&key) == Some(call) {
            self.requests.remove(&key);
        }
        Some(check)
    }
}

pub(super) struct SourceCheck {
    source: SourceIdentity,
    router: Addr,
    key: keel_router::wire::MoveKey,
    encoded: u64,
    reply: keel_link::Responder<Result<WriterSealed, WriterError>>,
}

impl MuxInner {
    // An unopened HTTP response has no physical flow to identify its writer.
    // Ask the Router for the live freeze attempt using the observed Link
    // identity. No provisional HTTP head or data is published during the check.
    pub(super) fn check_pending_writer(&self, request: keel_link::Request) {
        if request.is_expired() {
            return;
        }
        let from = request.from();
        let session = request.source_session();
        let Ok(((key, encoded), reply)) = request.take(&SEAL_PENDING_WRITER) else {
            return;
        };
        let gate = self.gate.lock();
        if !gate.writer_allowed() {
            let _ = reply.reply(Err(WriterError::Busy));
            return;
        }
        let check = || {
            let router = (*self.writer_router.lock()).ok_or(WriterError::Fenced)?;
            let incarnation = if from.peer == Peer::LOCAL {
                self.link.incarnation()
            } else {
                session
                    .filter(|&s| Some(s) == self.link.session(from.peer))
                    .ok_or(WriterError::Fenced)?
                    .1
            };
            let name = self.link.peer_name(from.peer).ok_or(WriterError::Fenced)?;
            let mut pending = self.pending.lock();
            let p = pending
                .get_mut(&key.req)
                .filter(|p| !p.tx.is_closed())
                .ok_or(WriterError::Cancelled)?;
            if p.router_peer != Some(router.peer) || key.owner_epoch == 0 {
                return Err(WriterError::Fenced);
            }
            if p.source_check.is_some() {
                return Err(WriterError::Busy);
            }
            let target = match p.router_session {
                Some(id) => Target::Session(router, id),
                None if router.peer == Peer::LOCAL => Target::Addr(router),
                None => return Err(WriterError::Fenced),
            };
            let call = self
                .endpoint
                .lock()
                .call(
                    target,
                    &keel_router::wire::CHECK_WRITER_SOURCE,
                    (key, name, from.ep.0, incarnation.0),
                    CallOpts {
                        deadline: Some(Instant::now() + MAX_ALLOWANCE),
                        ..Default::default()
                    },
                )
                .map_err(|_| WriterError::Busy)?;
            p.source_check = Some(call);
            // Keep cancellation serialized with publication to both indexes.
            Ok((call, router, pending))
        };
        match check() {
            Ok((call, router, _pending)) => {
                self.source_checks.lock().insert(
                    call,
                    SourceCheck {
                        key,
                        router,
                        source: (from, session.map(|s| s.0)),
                        encoded,
                        reply,
                    },
                );
            }
            Err(e) => {
                let _ = reply.reply(Err(e));
            }
        }
    }

    pub(super) fn cancel_source_request(&self, id: keel_link::RequestId) {
        let call = self.source_checks.lock().requests.get(&id).copied();
        if let Some(call) = call {
            self.cancel_source_check(call);
        }
    }

    pub(super) fn cancel_source_check(&self, call: CallId) {
        let _gate = self.gate.lock();
        let Some(check) = self.source_checks.lock().remove(&call) else {
            return;
        };
        if let Some(p) = self.pending.lock().get_mut(&check.key.req)
            && p.source_check == Some(call)
        {
            p.source_check = None;
        }
        self.endpoint.lock().cancel(call);
        let _ = check.reply.reply(Err(WriterError::Cancelled));
    }

    pub(super) fn finish_source_check(
        &self,
        call: CallId,
        check: SourceCheck,
        result: Result<ReplyBody, keel_link::Error>,
    ) {
        let SourceCheck {
            source,
            router,
            key,
            encoded,
            reply,
        } = check;
        let accepted = result
            .and_then(|r| r.take(&keel_router::wire::CHECK_WRITER_SOURCE))
            .unwrap_or(false);
        let seal = || {
            let mut pending = self.pending.lock();
            let p = pending
                .get_mut(&key.req)
                .filter(|p| !p.tx.is_closed() && p.source_check == Some(call))
                .ok_or(WriterError::Cancelled)?;
            p.source_check = None;
            if reply.is_expired() {
                return Err(WriterError::Cancelled);
            }
            let live = |(addr, id): SourceIdentity| {
                addr.peer == Peer::LOCAL
                    || (id.is_some() && self.link.session(addr.peer).map(|s| s.0) == id)
            };
            if !accepted
                || !live(source)
                || !live((router, p.router_session))
                || *self.writer_router.lock() != Some(router)
            {
                return Err(WriterError::Fenced);
            }
            let mut streams = self.streams.lock();
            if streams.writers.contains_key(&key.req) || streams.for_request(key.req).is_some() {
                return Err(WriterError::Conflict);
            }
            let now = Instant::now();
            let deadline = now + MAX_ALLOWANCE + RECEIPT_TTL;
            streams.writers.insert(
                key.req,
                Writer {
                    owner_epoch: key.owner_epoch,
                    source,
                    physical: None,
                    pre_head: None,
                    head: None,
                    sealed_at: Some(encoded),
                    move_sequence: Some(key.sequence),
                    pending_delivery: true,
                    authorized: None,
                    last_accepted_seq: 0,
                    hashes: Vec::new(),
                    terminal: false,
                    timeout: RECEIPT_TTL,
                    deadline,
                    alarm: deadline,
                    paused: Some((now, MAX_ALLOWANCE)),
                    remaining: Duration::ZERO,
                    router: Some(router),
                },
            );
            streams.alarms.insert((deadline, key.req));
            self.movable.store(true, Ordering::Release);
            Ok(WriterSealed {
                req_id: key.req.0,
                owner_epoch: key.owner_epoch,
                accepted_seq: 0,
                terminal_accepted: false,
            })
        };
        let receipt = seal();
        let _ = reply.reply(receipt);
    }

    pub(super) fn grant_writer(&self, grant: keel_router::wire::WriterGrant) {
        let peer = if grant.proc_name == self.link.name() {
            Peer::LOCAL
        } else {
            self.link.peer(&grant.proc_name)
        };
        let identity = (
            Addr {
                peer,
                ep: EpId(grant.ep),
            },
            self.link.session(peer).map(|s| s.0),
        );
        if peer != Peer::LOCAL && identity.1.is_none() {
            return;
        }
        let mut streams = self.streams.lock();
        let Some(w) = streams.writers.get_mut(&grant.key.req) else {
            return;
        };
        if !w.terminal
            && w.sealed_at.is_some()
            && w.move_sequence.is_none_or(|seq| seq == grant.key.sequence)
            && matches!(
                grant.key.owner_epoch.checked_sub(w.owner_epoch),
                Some(1 | 2)
            )
            && w.last_accepted_seq == grant.accepted_seq
            && w.authorized.is_none()
        {
            w.authorized = Some((grant.key.owner_epoch, identity));
        }
    }

    pub(super) fn seal_writer(
        &self,
        seal: SealWriter,
        source: SourceIdentity,
    ) -> Result<(WriterSealed, Option<StreamRx>), WriterError> {
        let req = ReqId(seal.req_id);
        let router = *self.writer_router.lock();
        let mut streams = self.streams.lock();
        // Promote only on a cut, after all ordered items from this sender.
        // The HTTP receiver stays installed throughout the physical gap.
        if !streams.writers.contains_key(&req)
            && seal.owner_epoch != 0
            && let Some(router) = router
        {
            let (physical, accepted) = streams
                .for_request(req)
                .and_then(|key| {
                    let StreamKey::Physical(id) = key else {
                        return None;
                    };
                    let stream = streams.active.get(&key)?;
                    let ActiveStream::Streaming {
                        accepted,
                        rx: Some(rx),
                        req_id,
                        ended: false,
                        ..
                    } = stream
                    else {
                        return None;
                    };
                    (*req_id == req && (rx.from(), rx.source_session()) == source)
                        .then_some((id, *accepted))
                })
                .ok_or(WriterError::Cancelled)?;
            if accepted > seal.last_encoded_seq {
                return Err(WriterError::Gap);
            }
            let mut entry = streams
                .remove_active(&StreamKey::Physical(physical))
                .unwrap();
            if let ActiveStream::Streaming {
                overflow, observer, ..
            } = &mut entry
                && !overflow.is_empty()
            {
                *observer = None;
                self.overflow.lock().push(StreamKey::Logical(req));
            }
            streams.insert_active(StreamKey::Logical(req), entry);
            let now = Instant::now();
            let deadline = now + MAX_ALLOWANCE + RECEIPT_TTL;
            streams.writers.insert(
                req,
                Writer {
                    owner_epoch: seal.owner_epoch,
                    source,
                    physical: Some(physical),
                    pre_head: None,
                    head: Some(ResponseHead {
                        req_id: req,
                        status_code: 200,
                        content_type: "text/event-stream".into(),
                        is_stream: true,
                    }),
                    sealed_at: None,
                    move_sequence: None,
                    pending_delivery: false,
                    authorized: None,
                    last_accepted_seq: accepted,
                    hashes: Vec::new(),
                    terminal: false,
                    timeout: RECEIPT_TTL,
                    deadline,
                    alarm: deadline,
                    paused: Some((now, MAX_ALLOWANCE)),
                    remaining: Duration::ZERO,
                    router: Some(router),
                },
            );
            streams.alarms.insert((deadline, req));
            self.movable.store(true, Ordering::Release);
        }
        let w = streams
            .writers
            .get_mut(&req)
            .ok_or(WriterError::Cancelled)?;
        if !w.awaiting_first_frame() && Instant::now() >= w.deadline {
            return Err(WriterError::Cancelled);
        }
        if source != w.source
            || seal.owner_epoch != w.owner_epoch
            || w.sealed_at.is_some_and(|seq| seq != seal.last_encoded_seq)
        {
            return Err(WriterError::Fenced);
        }
        if seal.last_encoded_seq < w.last_accepted_seq {
            return Err(WriterError::Gap);
        }
        let ack = WriterSealed {
            req_id: req.0,
            owner_epoch: w.owner_epoch,
            accepted_seq: w.last_accepted_seq,
            terminal_accepted: w.terminal,
        };
        if w.awaiting_first_frame() {
            w.deadline = Instant::now() + w.timeout;
        }
        w.sealed_at = Some(seal.last_encoded_seq);
        let detached = if let Some(id) = w.physical.take() {
            let pre_head = w.pre_head.take();
            streams.physical.remove(&id);
            let old = streams
                .active
                .get_mut(&StreamKey::Logical(req))
                .and_then(|s| s.replace_receiver(None));
            old.or(pre_head)
        } else {
            None
        };
        Ok((ack, detached))
    }

    pub(super) fn attach_writer(&self, mut rx: StreamRx) {
        let Ok(binding) = rx.take_head(&ATTACH_WRITER) else {
            return;
        };
        let req = ReqId(binding.req_id);
        let id = rx.id();
        let source = (rx.from(), rx.source_session());
        let target = source
            .1
            .map_or(Target::Addr(source.0), |s| Target::Session(source.0, s));
        let mut streams = self.streams.lock();
        let accepted = !streams.physical.contains_key(&id)
            && !streams.active.contains_key(&StreamKey::Physical(id))
            && streams.writers.get(&req).is_some_and(|w| {
                w.check_attach(binding, source).is_ok()
                    && w.deadline > Instant::now()
                    && (w.head.is_none() || streams.active.contains_key(&StreamKey::Logical(req)))
            });
        let reply = WriterAttached {
            binding,
            stream_id: id.id,
            accepted,
        };
        // The owner loop cannot dispatch items until this transition is complete.
        // On ACK backpressure leave the grant sealed so the opener can retry.
        if self
            .endpoint
            .lock()
            .send_notify(target, &WRITER_ATTACHED, reply, SendOpts::default())
            .is_err()
            || !accepted
        {
            return;
        }
        let w = streams.writers.get_mut(&req).unwrap();
        w.owner_epoch = binding.new_owner_epoch;
        w.source = source;
        w.physical = Some(id);
        w.authorized = None;
        w.sealed_at = None;
        w.move_sequence = None;
        w.clear_pause(Instant::now());
        if w.head.is_none() {
            w.pre_head = Some(rx);
        } else {
            streams
                .active
                .get_mut(&StreamKey::Logical(req))
                .unwrap()
                .replace_receiver(Some(rx));
        }
        streams.physical.insert(id, req);
        streams.arm(req);
    }

    pub(super) fn handle_resume_frame(
        &self,
        id: StreamId,
        frame: ResponseFrame,
        deferred: &mut Option<(StreamId, EncodedChunk)>,
    ) {
        let first = {
            let mut streams = self.streams.lock();
            let Some(&req) = streams.physical.get(&id) else {
                return;
            };
            let Some(w) = streams.writers.get_mut(&req) else {
                return;
            };
            let head = frame.head.map(|h| ResponseHead {
                req_id: req,
                status_code: h.status,
                content_type: h.content_type.into(),
                is_stream: h.is_stream,
            });
            if frame.seq == 0
                || (frame.seq == 1) != head.is_some()
                || (w.head.is_none() && (frame.seq != 1 || head.is_none()))
                || (head.is_some() && w.head.is_some() && head != w.head)
            {
                drop(streams);
                self.handle_stream_end(id, Err(keel_link::Error::Codec));
                return;
            }
            if w.awaiting_first_frame() {
                w.deadline = Instant::now() + w.timeout;
            }
            w.pre_head.take().zip(head)
        };
        if let Some((rx, head)) = first {
            self.open_response(rx, head, true);
        }
        self.handle_chunk(
            id,
            EncodedChunk {
                seq: frame.seq,
                payload: frame.payload,
                is_final: frame.is_final,
                output_tokens: frame.output_tokens,
                generated_tokens: frame.generated_tokens,
                failed: frame.failed,
            },
            deferred,
        );
    }

    pub(super) fn expire_writers(&self, mut cx: Option<&mut Cx<'_>>) -> bool {
        let now = Instant::now();
        let mut expired = Vec::new();
        let mut streams = self.streams.lock();
        // An active stream only advances its deadline. Revisit its original
        // alarm once, with no index churn per token or scan of other streams.
        while let Some(&(alarm, req)) = streams.alarms.first() {
            if alarm > now {
                break;
            }
            let w = streams.writers.get_mut(&req).unwrap();
            if w.deadline <= now && w.awaiting_first_frame() {
                w.deadline = now + w.timeout;
            }
            if w.deadline <= now {
                if !w.terminal {
                    expired.push((req, w.router, self.begin_cancel()));
                }
                streams.forget(req);
            } else {
                w.alarm = w.deadline;
                let next = w.alarm;
                streams.alarms.pop_first();
                streams.alarms.insert((next, req));
            }
            if let Some(cx) = cx.as_deref_mut() {
                cx.consume(1);
                if cx.should_yield() {
                    break;
                }
            }
        }
        let next = streams.alarms.first().map(|&(at, _)| at);
        if streams.writers.is_empty() {
            self.movable.store(false, Ordering::Release);
        }
        drop(streams);
        if let Some(cx) = cx {
            if let Some(at) = next {
                cx.set_deadline(at)
            } else {
                cx.clear_deadline()
            }
        }
        for (req, router, _guard) in expired {
            self.fail_request(keel_router::wire::JobFailedMsg {
                req_id: req,
                error: ApiError::upstream("writer_timeout", "response producer timed out"),
            });
            if let Some(router) = router {
                self.cancel_job(router, req);
            }
        }
        next.is_some_and(|at| at <= now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_link::{LinkConfig, StreamOpts};
    use keel_response::{CONTENT_TYPE_SSE, ResponseHeadMeta};

    const REQ: ReqId = ReqId(51);

    fn fixture(
        stream: bool,
    ) -> (
        ResponseStreamMux,
        ResponseMuxSource,
        ResponseWaiter,
        Addr,
        Endpoint,
        Endpoint,
    ) {
        let link = Link::new(LinkConfig {
            name: "ingress-test".into(),
            force_encode: true,
            ..Default::default()
        })
        .unwrap();
        let gw = link.endpoint("gateway", Default::default()).unwrap();
        let addr = gw.addr();
        let old = link.endpoint("first", Default::default()).unwrap();
        let new = link.endpoint("second", Default::default()).unwrap();
        let (mux, source) = ResponseStreamMux::with_channel_capacity(link, gw, 1);
        let waiter = mux.register(REQ, Surface::Chat, stream);
        mux.enable_movable(REQ, 1, old.addr(), Duration::from_secs(60), None)
            .unwrap();
        (mux, source, waiter, addr, old, new)
    }

    fn head(stream: bool) -> ResponseHead {
        ResponseHead {
            req_id: REQ,
            status_code: 200,
            is_stream: stream,
            content_type: if stream {
                CONTENT_TYPE_SSE
            } else {
                CONTENT_TYPE_JSON
            }
            .into(),
        }
    }

    fn chunk(seq: u64, payload: &[u8], is_final: bool) -> EncodedChunk {
        EncodedChunk {
            seq,
            payload: payload.to_vec(),
            is_final,
            output_tokens: Some(1),
            generated_tokens: seq as u32,
            failed: false,
        }
    }

    fn frame(seq: u64, payload: &[u8], is_final: bool, stream: bool) -> ResponseFrame {
        ResponseFrame {
            head: (seq == 1).then_some(ResponseHeadMeta {
                status: 200,
                is_stream: stream,
                content_type: if stream {
                    CONTENT_TYPE_SSE
                } else {
                    CONTENT_TYPE_JSON
                },
            }),
            seq,
            payload: payload.to_vec(),
            is_final,
            output_tokens: Some(1),
            generated_tokens: seq as u32,
            failed: false,
        }
    }

    fn binding(a: u64) -> AttachWriter {
        AttachWriter {
            req_id: REQ.0,
            new_owner_epoch: 2,
            expected_sealed_seq: a,
            next_seq: a + 1,
        }
    }

    fn seal(
        old: &mut Endpoint,
        addr: Addr,
        source: &mut ResponseMuxSource,
        last: u64,
    ) -> WriterSealed {
        let request = SealWriter {
            req_id: REQ.0,
            owner_epoch: 1,
            last_encoded_seq: last,
        };
        let call_id = old
            .call(addr, &SEAL_WRITER, request, CallOpts::default())
            .unwrap();
        source.poll();
        while let Some(ev) = old.poll() {
            if let Incoming::Reply { call, result } = ev {
                assert_eq!(call_id, call);
                return result.unwrap().take(&SEAL_WRITER).unwrap().unwrap();
            }
        }
        panic!("missing seal receipt")
    }

    fn attach(
        new: &mut Endpoint,
        addr: Addr,
        source: &mut ResponseMuxSource,
        b: AttachWriter,
        allowed: bool,
    ) -> keel_link::StreamTx<ResponseFrame> {
        let tx = new
            .open_stream(addr, &ATTACH_WRITER, b, StreamOpts::default())
            .unwrap();
        source.poll();
        while let Some(ev) = new.poll() {
            if let Incoming::Message(env) = ev {
                let ack = env.take(&WRITER_ATTACHED).unwrap();
                assert_eq!(ack.binding, b);
                assert_eq!(ack.stream_id, tx.id().id);
                assert_eq!(ack.accepted, allowed);
                return tx;
            }
        }
        panic!("missing attach receipt")
    }

    #[test]
    fn pending_seal_checks_router_authority_cancellation_and_attempt_before_attach() {
        use keel_router::wire::{CHECK_WRITER_SOURCE, MoveKey, WRITER_GRANT, WriterGrant};
        use keel_router::{IncarnationId, LeaseId, NodeId, ReplicaId};
        let key = MoveKey {
            req: REQ,
            sequence: 72,
            owner_epoch: 1,
            lease: LeaseId(8),
            replica: ReplicaId(5),
            replica_epoch: 3,
            generation: 2,
            node: NodeId(4),
            incarnation: IncarnationId(19),
        };
        let link = Link::new(LinkConfig {
            name: "pending-cut".into(),
            force_encode: true,
            ..Default::default()
        })
        .unwrap();
        let gw = link.endpoint("gateway", Default::default()).unwrap();
        let addr = gw.addr();
        let mut old = link.endpoint("origin", Default::default()).unwrap();
        let mut new = link.endpoint("replacement", Default::default()).unwrap();
        let mut router = link.endpoint("router", Default::default()).unwrap();
        let (mux, mut source) = ResponseStreamMux::new(link.clone(), gw);
        let _bridge = RouterBridge::new(mux.clone(), router.addr(), Duration::from_secs(5));
        let mut waiter = mux.register_with_router(REQ, Surface::Chat, false, Some(Peer::LOCAL));
        for scenario in ["cancelled", "withdrawn", "queued", "denied", "confirmed"] {
            let call = old
                .call(addr, &SEAL_PENDING_WRITER, (key, 0), CallOpts::default())
                .unwrap();
            source.poll();
            assert!(old.poll().is_none());
            let Some(Incoming::Request(query)) = router.poll() else {
                panic!("missing authority check")
            };
            let (observed, reply) = query.take(&CHECK_WRITER_SOURCE).unwrap();
            assert_eq!(
                observed,
                (
                    key,
                    link.name().to_owned(),
                    old.addr().ep.0,
                    link.incarnation().0
                )
            );
            if scenario == "queued" {
                reply.reply(true).unwrap();
                old.cancel(call);
                source.poll();
                assert!(!mux.inner.streams.lock().writers.contains_key(&REQ));
                assert!(matches!(old.poll(), Some(Incoming::Reply {
                    call: id, result: Err(keel_link::Error::Cancelled)
                }) if id == call));
                continue;
            }
            if scenario == "cancelled" {
                old.cancel(call);
                source.poll();
            }
            if scenario == "withdrawn" {
                drop(waiter);
                waiter = mux.register_with_router(REQ, Surface::Chat, false, Some(Peer::LOCAL));
            }
            if matches!(scenario, "withdrawn" | "cancelled") {
                assert!(
                    matches!(router.poll(), Some(Incoming::Cancel(id)) if id == reply.request())
                );
                reply.reply(true).unwrap();
                source.poll();
                assert!(!mux.inner.streams.lock().writers.contains_key(&REQ));
                assert!(mux.inner.pending.lock()[&REQ].source_check.is_none());
                let Some(Incoming::Reply {
                    call: received,
                    result,
                }) = old.poll()
                else {
                    panic!("missing cancellation");
                };
                assert_eq!(received, call);
                if scenario == "cancelled" {
                    assert!(matches!(result, Err(keel_link::Error::Cancelled)));
                } else {
                    assert_eq!(
                        result.unwrap().take(&SEAL_PENDING_WRITER).unwrap(),
                        Err(WriterError::Cancelled)
                    );
                }
                continue;
            }
            reply.reply(scenario != "denied").unwrap();
            source.poll();
            let Some(Incoming::Reply {
                call: received,
                result,
            }) = old.poll()
            else {
                panic!("missing receipt")
            };
            assert_eq!(received, call);
            let receipt = result.unwrap().take(&SEAL_PENDING_WRITER).unwrap();
            match scenario {
                "denied" => assert_eq!(receipt, Err(WriterError::Fenced)),
                _ => assert_eq!(receipt.unwrap().accepted_seq, 0),
            }
            assert_eq!(mux.pending_count(), 1);
            assert_eq!(mux.active_stream_count(), 0);
        }

        for (sequence, allowed) in [(71, false), (72, true)] {
            router
                .send(
                    addr,
                    &WRITER_GRANT,
                    WriterGrant {
                        key: MoveKey {
                            sequence,
                            owner_epoch: 2,
                            ..key
                        },
                        proc_name: link.name().into(),
                        ep: new.addr().ep.0,
                        accepted_seq: 0,
                    },
                    SendOpts::default(),
                )
                .unwrap();
            let mut tx = attach(&mut new, addr, &mut source, binding(0), allowed);
            if allowed {
                {
                    let mut streams = mux.inner.streams.lock();
                    let now = Instant::now();
                    streams.writers.get_mut(&REQ).unwrap().deadline = now;
                    streams.arm(REQ);
                }
                source.poll();
                assert_eq!(mux.pending_count(), 1);
                tx.send(frame(1, b"{}", true, false)).unwrap();
                source.poll();
            }
        }
        let ResolvedResponse::Immediate { body, .. } =
            waiter.rx.as_mut().unwrap().try_recv().unwrap()
        else {
            panic!("expected buffered response");
        };
        assert_eq!(body, b"{}");
        assert_eq!(mux.active_stream_count(), 0);
        assert_eq!(mux.pending_count(), 0);
    }

    #[test]
    fn foreign_flow_cannot_supply_frames_for_a_bound_stream() {
        let (mux, mut source, _waiter, addr, old, new) = fixture(true);
        let tx = old
            .open_stream(addr, &RESPONSE_STREAM, head(true), Default::default())
            .unwrap();
        source.poll();
        let mut foreign = new
            .open_stream(addr, &RESPONSE_STREAM, head(true), Default::default())
            .unwrap();
        foreign.send(chunk(1, b"foreign", true)).unwrap();
        mux.inner.link.poll();
        let mut endpoint = mux.inner.endpoint.lock();
        let Some(Incoming::StreamOpen(_rx)) = endpoint.poll() else {
            panic!()
        };
        let Some(Incoming::StreamItem { item, .. }) = endpoint.poll() else {
            panic!()
        };
        let streams = mux.inner.streams.lock();
        assert!(!streams.accepts_item(tx.id(), &item));
        assert_eq!(streams.writers[&REQ].last_accepted_seq, 0);
    }

    #[test]
    fn link_cut_before_head_after_head_and_behind_queued_chunks() {
        for stream in [true, false] {
            for cut in [None, Some(0), Some(2)] {
                let (mux, mut source, mut waiter, addr, mut old, mut new) = fixture(stream);
                let first = cut.map(|count| {
                    let mut tx = old
                        .open_stream(addr, &RESPONSE_STREAM, head(stream), Default::default())
                        .unwrap();
                    for i in 1..=count {
                        tx.send(chunk(i, &[i as u8], false)).unwrap();
                    }
                    tx
                });
                let a = cut.unwrap_or(0);
                let receipt = seal(&mut old, addr, &mut source, 3);
                assert_eq!(receipt.accepted_seq, a);
                assert!(!receipt.terminal_accepted);
                assert_eq!(mux.pending_count(), usize::from(cut.is_none()));
                if let Some(tx) = first {
                    mux.inner
                        .handle_chunk(tx.id(), chunk(a + 1, b"stale", true), &mut None);
                    mux.inner
                        .handle_stream_end(tx.id(), Err(keel_link::Error::Closed));
                    drop(tx);
                }
                assert_eq!(
                    mux.authorize_writer(REQ, 1, new.addr()),
                    Err(WriterError::Fenced)
                );
                mux.authorize_writer(REQ, 2, new.addr()).unwrap();
                drop(attach(&mut new, addr, &mut source, binding(a + 1), false));
                let mut second = attach(&mut new, addr, &mut source, binding(a), true);
                drop(attach(&mut new, addr, &mut source, binding(a), false));
                if a != 0 {
                    second.send(frame(a, &[a as u8], false, stream)).unwrap();
                }
                for i in a + 1..=3 {
                    second.send(frame(i, &[i as u8], i == 3, stream)).unwrap();
                }
                source.poll();
                let response = waiter.rx.as_mut().unwrap().try_recv().unwrap();
                match response {
                    ResolvedResponse::Stream { mut chunks, .. } => {
                        assert!(stream);
                        for seq in 1..=3 {
                            let c = chunks.try_recv().unwrap();
                            assert_eq!(c.seq, seq);
                            assert_eq!(c.payload, [seq as u8]);
                            assert_eq!(c.is_final, seq == 3);
                            source.poll();
                        }
                        assert!(chunks.try_recv().is_err());
                    }
                    ResolvedResponse::Immediate { body, .. } => {
                        assert!(!stream);
                        assert_eq!(body, [1, 2, 3]);
                    }
                }
                let (done, _) = mux
                    .inner
                    .seal_writer(
                        SealWriter {
                            req_id: REQ.0,
                            owner_epoch: 2,
                            last_encoded_seq: 3,
                        },
                        (new.addr(), None),
                    )
                    .unwrap();
                assert!(done.terminal_accepted);
                assert_eq!(
                    mux.authorize_writer(REQ, 3, old.addr()),
                    Err(WriterError::Terminal)
                );
                assert_eq!(mux.active_stream_count(), 0);
            }
        }
    }

    #[test]
    fn abandoned_local_seal_preserves_the_current_response_flow() {
        let (_, mut source, mut waiter, addr, old, _) = fixture(false);
        let mut tx = old
            .open_stream(addr, &RESPONSE_STREAM, head(false), Default::default())
            .unwrap();
        tx.send(chunk(1, b"a", false)).unwrap();
        let request = SealWriter {
            req_id: REQ.0,
            owner_epoch: 1,
            last_encoded_seq: 1,
        };
        let call = old
            .call(addr, &SEAL_WRITER, request, Default::default())
            .unwrap();
        old.cancel(call);
        tx.send(chunk(2, b"b", true)).unwrap();
        source.poll();
        let ResolvedResponse::Immediate { body, .. } =
            waiter.rx.as_mut().unwrap().try_recv().unwrap()
        else {
            panic!("buffered")
        };
        assert_eq!(body, b"ab");
    }

    #[test]
    fn close_and_seal_are_ordered_by_the_owner_loop() {
        for close_first in [true, false] {
            let (mux, mut source, mut waiter, addr, mut old, mut new) = fixture(false);
            let mut tx = old
                .open_stream(addr, &RESPONSE_STREAM, head(false), Default::default())
                .unwrap();
            tx.send(chunk(1, b"a", false)).unwrap();
            let request = SealWriter {
                req_id: REQ.0,
                owner_epoch: 1,
                last_encoded_seq: 1,
            };
            if close_first {
                tx.end().unwrap();
                old.call(addr, &SEAL_WRITER, request, Default::default())
                    .unwrap();
            } else {
                old.call(addr, &SEAL_WRITER, request, Default::default())
                    .unwrap();
                tx.end().unwrap();
            }
            source.poll();
            let Some(Incoming::Reply { result, .. }) = old.poll() else {
                panic!("seal")
            };
            let receipt = result.unwrap().take(&SEAL_WRITER).unwrap();
            if close_first {
                assert_eq!(receipt, Err(WriterError::Cancelled));
                assert_eq!(mux.active_stream_count(), 0);
            } else {
                assert_eq!(receipt.unwrap().accepted_seq, 1);
                mux.authorize_writer(REQ, 2, new.addr()).unwrap();
                let mut replacement = attach(&mut new, addr, &mut source, binding(1), true);
                replacement.send(frame(2, b"b", true, false)).unwrap();
                source.poll();
            }
            let ResolvedResponse::Immediate { status, body, .. } =
                waiter.rx.as_mut().unwrap().try_recv().unwrap()
            else {
                panic!("buffered")
            };
            if close_first {
                assert!(status >= 400);
            } else {
                assert_eq!(body, b"ab");
            }
        }
    }

    #[test]
    fn expired_writer_cannot_revive_with_a_late_final_frame() {
        let (mux, mut source, mut waiter, addr, old, _) = fixture(false);
        let mut tx = old
            .open_stream(addr, &RESPONSE_STREAM, head(false), Default::default())
            .unwrap();
        source.poll();
        {
            let mut streams = mux.inner.streams.lock();
            let now = Instant::now();
            streams.writers.get_mut(&REQ).unwrap().deadline = now;
            streams.arm(REQ);
        }
        tx.send(chunk(1, b"late", true)).unwrap();
        source.poll();
        let ResolvedResponse::Immediate { status, body, .. } =
            waiter.rx.as_mut().unwrap().try_recv().unwrap()
        else {
            panic!("buffered")
        };
        assert!(status >= 400);
        assert_ne!(body, b"late");
        assert!(mux.inner.streams.lock().writers.is_empty());
    }

    #[test]
    fn late_failure_preserves_receipt_and_a_full_queue_preserves_accepted_bytes() {
        for terminal in [true, false] {
            let (mux, mut source, mut waiter, addr, mut old, _) = fixture(true);
            let mux = mux.with_overflow_limits(1, 8);
            let mut tx = old
                .open_stream(addr, &RESPONSE_STREAM, head(true), Default::default())
                .unwrap();
            tx.send(chunk(1, b"first", false)).unwrap();
            tx.send(chunk(2, b"second", terminal)).unwrap();
            source.poll();
            mux.inner.fail_request(keel_router::wire::JobFailedMsg {
                req_id: REQ,
                error: ApiError::upstream("failed", "router error"),
            });
            if terminal {
                assert!(seal(&mut old, addr, &mut source, 2).terminal_accepted);
            }
            let ResolvedResponse::Stream { mut chunks, .. } =
                waiter.rx.as_mut().unwrap().try_recv().unwrap()
            else {
                panic!("SSE")
            };
            assert_eq!(chunks.try_recv().unwrap().payload, b"first");
            source.poll();
            assert_eq!(chunks.try_recv().unwrap(), chunk(2, b"second", terminal));
            assert_eq!(mux.active_stream_count(), 0);
        }
    }

    #[test]
    fn gap_and_conflicting_duplicate_cannot_publish_a_second_body() {
        for (seq, expected) in [(1, WriterError::Conflict), (3, WriterError::Gap)] {
            let (mux, mut source, mut waiter, addr, old, _) = fixture(true);
            let mut tx = old
                .open_stream(addr, &RESPONSE_STREAM, head(true), Default::default())
                .unwrap();
            tx.send(chunk(1, b"prefix", false)).unwrap();
            source.poll();
            let invalid = chunk(seq, b"invalid", true);
            assert_eq!(
                mux.inner.streams.lock().check(REQ, tx.id(), &invalid),
                Err(expected)
            );
            tx.send(invalid).unwrap();
            source.poll();
            let ResolvedResponse::Stream { mut chunks, .. } =
                waiter.rx.as_mut().unwrap().try_recv().unwrap()
            else {
                panic!("expected SSE")
            };
            assert_eq!(chunks.try_recv().unwrap().payload, b"prefix");
            source.poll();
            let error = chunks.try_recv().unwrap();
            assert!(error.failed && error.is_final);
            assert_ne!(error.payload, b"invalid");
        }
    }

    #[test]
    fn slow_reader_cannot_reset_quotas_by_replacing_producer() {
        let (mux, mut source, _waiter, addr, mut old, mut new) = fixture(true);
        let mux = mux.with_overflow_limits(1, 16);
        let mut tx = old
            .open_stream(addr, &RESPONSE_STREAM, head(true), Default::default())
            .unwrap();
        tx.send(chunk(1, b"first", false)).unwrap();
        tx.send(chunk(2, b"queued", false)).unwrap();
        assert_eq!(seal(&mut old, addr, &mut source, 2).accepted_seq, 2);
        mux.authorize_writer(REQ, 2, new.addr()).unwrap();
        let mut next = attach(&mut new, addr, &mut source, binding(2), true);
        next.send(frame(3, b"overflow", false, true)).unwrap();
        source.poll();
        assert_eq!(mux.active_stream_count(), 0);
        assert_eq!(
            mux.authorize_writer(REQ, 3, old.addr()),
            Err(WriterError::Cancelled)
        );
    }

    #[test]
    fn cancelled_pre_head_rejects_an_inflight_seal_and_late_attach() {
        let (mux, mut source, waiter, addr, mut old, mut new) = fixture(true);
        let msg = SealWriter {
            req_id: REQ.0,
            owner_epoch: 1,
            last_encoded_seq: 0,
        };
        old.call(addr, &SEAL_WRITER, msg, Default::default())
            .unwrap();
        drop(waiter);
        source.poll();
        let Some(Incoming::Reply { result, .. }) = old.poll() else {
            panic!("missing reply")
        };
        assert_eq!(
            result.unwrap().take(&SEAL_WRITER).unwrap(),
            Err(WriterError::Cancelled)
        );
        assert_eq!(mux.pending_count(), 0);
        drop(attach(&mut new, addr, &mut source, binding(0), false));
    }

    #[test]
    fn disconnect_and_timeout_fence_a_parked_job() {
        for cancel in [false, true] {
            let (mux, mut source, _waiter, addr, mut old, new) = fixture(true);
            let _tx = old
                .open_stream(addr, &RESPONSE_STREAM, head(true), Default::default())
                .unwrap();
            seal(&mut old, addr, &mut source, 0);
            mux.mark_writer_paused(REQ, MAX_ALLOWANCE).unwrap();
            assert!(mux.mark_writer_paused(REQ, Duration::from_secs(1)).is_err());
            mux.clear_writer_paused(REQ);
            assert!(
                mux.mark_writer_paused(REQ, MAX_ALLOWANCE + Duration::from_secs(1))
                    .is_err()
            );
            if cancel {
                let guard = CancelGuard::new(
                    REQ,
                    Arc::new(RouterBridge::new(
                        mux.clone(),
                        old.addr(),
                        Duration::from_secs(1),
                    )),
                );
                guard.mark_submitted();
                drop(guard);
                let mut cancels = 0;
                while let Some(event) = old.poll() {
                    if let Incoming::Message(env) = event {
                        assert_eq!(env.take(&CANCEL_JOB).unwrap().req_id, REQ);
                        cancels += 1;
                    }
                }
                assert_eq!(cancels, 1);
            } else {
                let mut streams = mux.inner.streams.lock();
                streams.writers.get_mut(&REQ).unwrap().deadline = Instant::now();
                streams.arm(REQ);
                drop(streams);
                source.poll();
            }
            assert_eq!(
                mux.authorize_writer(REQ, 2, new.addr()),
                Err(WriterError::Cancelled)
            );
            assert_eq!(mux.active_stream_count(), 0);
        }
    }

    #[test]
    fn staggered_deadlines_and_cancelled_writers_preserve_live_neighbors() {
        let link = Link::new(LinkConfig::default()).unwrap();
        let gw = link.endpoint("gateway", Default::default()).unwrap();
        let owner = link.endpoint("origin", Default::default()).unwrap();
        let (mux, mut source) = ResponseStreamMux::new(link, gw);
        let n = 4096;
        let mut waiters: Vec<_> = (0..n)
            .map(|i| {
                let id = ReqId(i);
                let waiter = mux.register(id, Surface::Chat, true);
                mux.enable_movable(id, 1, owner.addr(), Duration::from_secs(180), None)
                    .unwrap();
                Some(waiter)
            })
            .collect();
        for (i, waiter) in waiters.iter_mut().enumerate() {
            if i % 4 == 0 {
                drop(waiter.take());
            } else {
                let id = ReqId(i as u64);
                {
                    let mut streams = mux.inner.streams.lock();
                    let now = Instant::now();
                    streams.writers.get_mut(&id).unwrap().deadline = now;
                    streams.arm(id);
                }
                source.poll();
                let response = waiter.as_mut().unwrap().rx.as_mut().unwrap().try_recv();
                assert!(matches!(response, Ok(ResolvedResponse::Immediate { .. })));
            }
            assert_eq!(mux.pending_count(), n as usize - i - 1);
        }
        let streams = mux.inner.streams.lock();
        assert!(streams.writers.is_empty() && streams.alarms.is_empty());
    }
}
