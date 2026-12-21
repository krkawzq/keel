use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{self, IoSlice};
use std::sync::{Arc, Weak};
use std::time::Duration;

use parking_lot::Mutex;

use crate::buf::{Buf, Buffers, Encoded, LARGE_BODY, Pooled, QueuedBytes, decode};
use crate::endpoint::EndpointState;
use crate::frame::{
    ACCEPT, ANNOUNCE, Announce, BYE, ErrorCode, HEADER_LEN, HELLO, Header, Hello, Kind, REJECT,
    RejectCode,
};
use crate::incoming::ReplySession;
use crate::wire::{Socket, Wire};
use crate::{DownReason, EpId, Error, Incarnation, Limits, Peer, Prio, SessionId, SessionStats};

const READ_CHUNK: usize = 4 * 1024;
const INLINE_WRITE: usize = 256;
const WRITE_BATCH: usize = 32;

#[derive(Debug, Clone, Copy)]
pub(crate) enum Phase {
    Connecting(Peer),
    AwaitAccept(Peer),
    AwaitHello,
    Rejecting,
    Active {
        peer: Peer,
        session: SessionId,
        incarnation: Incarnation,
    },
}

impl Phase {
    fn accepts(self, header: Header) -> bool {
        match self {
            Self::AwaitHello => header.kind == Kind::Ctrl && header.method == HELLO,
            Self::AwaitAccept(_) => {
                header.kind == Kind::Ctrl && matches!(header.method, ACCEPT | REJECT)
            }
            Self::Active { .. } => {
                header.kind != Kind::Ctrl || matches!(header.method, ANNOUNCE | BYE)
            }
            Self::Connecting(_) | Self::Rejecting => false,
        }
    }
}

pub(crate) enum Payload {
    Data(Buf),
    Open(u32, Buf),
    Error(Result<Option<ErrorCode>, Error>),
    Hello(Hello),
    Reject(RejectCode),
    Announce(Announce),
    Credit(u32),
    Empty,
    Invalid,
}

pub(crate) struct Output {
    pub key: u64,
    pub socket: Socket,
    pub write: Mutex<Writer>,
}

/// Only the network driver owns assembly reservations. A partial body
/// must be able to finish without waiting for the application to consume it.
#[derive(Default)]
pub(crate) struct Assembly {
    pub limit: usize,
    pub reserved: usize,
    pub waiting: VecDeque<(u64, usize)>,
}

struct PendingBody {
    storage: Pooled,
    reservation: usize,
}

impl Assembly {
    pub(crate) fn ready(&self) -> Option<u64> {
        let &(key, len) = self.waiting.front()?;
        (len <= self.limit - self.reserved).then_some(key)
    }
}

pub(crate) struct Conn {
    pub output: Arc<Output>,
    pub phase: Phase,
    pub reply_session: Option<Arc<ReplySession>>,
    pub created: u64,
    pub timer_at: u64,
    pub last_rx: u64,
    last_frame_len: usize,
    pub last_ping: u64,
    read: Vec<u8>,
    read_start: usize,
    pending_header: Option<Header>,
    pending_body: Option<PendingBody>,
    pub waiting: bool,
    recv_frames: u64,
    recv_bytes: u64,
    last_rtt: Option<u64>,
    min_rtt: Option<u64>,
    clock_offset_ns: Option<i64>,
}

impl Conn {
    pub(crate) fn new(key: u64, socket: Socket, phase: Phase, now: u64) -> Self {
        Self {
            output: Arc::new(Output {
                key,
                socket,
                write: Mutex::new(Writer {
                    last_tx: now,
                    ..Writer::default()
                }),
            }),
            phase,
            reply_session: None,
            created: now,
            timer_at: 0,
            last_rx: now,
            last_frame_len: 0,
            last_ping: now,
            read: Vec::new(),
            read_start: 0,
            pending_header: None,
            pending_body: None,
            waiting: false,
            recv_frames: 0,
            recv_bytes: 0,
            last_rtt: None,
            min_rtt: None,
            clock_offset_ns: None,
        }
    }

    pub(crate) fn start_body(&mut self, pool: &Arc<Buffers>, assembly: &mut Assembly) {
        let len = self.pending_header.unwrap().len;
        let ceiling = (assembly.limit - assembly.reserved).min(len.saturating_mul(2));
        let mut body = pool.take(len, ceiling);
        body.bytes
            .extend_from_slice(&self.read[self.read_start + HEADER_LEN..]);
        self.read.clear();
        self.read_start = 0;
        let reservation = len.max(body.bytes.capacity());
        assembly.reserved += reservation;
        self.pending_body = Some(PendingBody {
            storage: body,
            reservation,
        });
        self.waiting = false;
    }

    pub(crate) fn cancel_body(&self, assembly: &mut Assembly) {
        if self.waiting {
            assembly.waiting.retain(|&(key, _)| key != self.output.key);
        } else if let Some(body) = &self.pending_body {
            assembly.reserved -= body.reservation;
        }
    }

    pub(crate) fn recv(
        &mut self,
        max_body: usize,
        pool: &Arc<Buffers>,
        assembly: &mut Assembly,
        drained: &mut bool,
        drain_to_eof: bool,
        now: u64,
    ) -> Result<Option<(Header, Payload)>, DownReason> {
        loop {
            if let Some(body) = &mut self.pending_body {
                let header = self.pending_header.ok_or(DownReason::Protocol)?;
                if !*drained {
                    let before = body.storage.bytes.len();
                    read_body(
                        &self.output.socket,
                        &mut body.storage.bytes,
                        header.len,
                        &mut self.read,
                        drained,
                        drain_to_eof,
                    )?;
                    if body.storage.bytes.len() > before {
                        self.last_rx = now;
                    }
                }
                if body.storage.bytes.len() != header.len {
                    return Ok(None);
                }
                let PendingBody {
                    storage: body,
                    reservation,
                } = self.pending_body.take().ok_or(DownReason::Protocol)?;
                assembly.reserved -= reservation;
                let payload = match header.kind {
                    Kind::StreamOpen => {
                        let credit = u32::from_le_bytes(
                            *body.bytes.first_chunk().ok_or(DownReason::Protocol)?,
                        );
                        Payload::Open(credit, body.finish(4))
                    }
                    Kind::Send | Kind::Call | Kind::Reply | Kind::StreamItem => {
                        Payload::Data(body.finish(0))
                    }
                    _ => payload(header, &body.bytes, pool),
                };
                self.record_recv(header, now);
                return Ok(Some((header, payload)));
            }

            let bytes = &self.read[self.read_start..];
            let header = match self.pending_header {
                Some(header) => Some(header),
                None if bytes.len() >= HEADER_LEN => {
                    let head = bytes.first_chunk().ok_or(DownReason::Protocol)?;
                    // Reject impossible frames before buffering their bodies.
                    Some(
                        Header::decode(head, max_body)
                            .filter(|&header| self.phase.accepts(header))
                            .ok_or(DownReason::Protocol)?,
                    )
                }
                None => None,
            };
            if let Some(header) = header {
                let end = HEADER_LEN + header.len;
                if bytes.len() >= end {
                    let payload = payload(header, &bytes[HEADER_LEN..end], pool);
                    self.consume_frame(header, now);
                    return Ok(Some((header, payload)));
                }
                self.pending_header = Some(header);
                if header.len >= LARGE_BODY {
                    if !assembly.waiting.is_empty()
                        || header.len > assembly.limit - assembly.reserved
                    {
                        assembly.waiting.push_back((self.output.key, header.len));
                        self.waiting = true;
                        return Ok(None);
                    }
                    self.start_body(pool, assembly);
                    continue;
                }
            }
            if *drained {
                return Ok(None);
            }
            // Compact only when reclaiming the prefix saves a capacity increase.
            let chunk = READ_CHUNK;
            if self.read_start != 0 && self.read.capacity() - self.read.len() < chunk {
                self.read.copy_within(self.read_start.., 0);
                self.read.truncate(self.read.len() - self.read_start);
                self.read_start = 0;
            }
            let n = match self.read_chunk(chunk) {
                Ok(n) => n,
                Err(err) => {
                    return if err.kind() == io::ErrorKind::WouldBlock {
                        Ok(None)
                    } else {
                        Err(DownReason::Io(errno(&err)))
                    };
                }
            };
            // A level-triggered registration reports any later arrivals.
            *drained = n < chunk && !drain_to_eof;
            if n == 0 {
                return Err(if self.read.is_empty() {
                    DownReason::Closed
                } else {
                    DownReason::Protocol
                });
            }
            self.last_rx = now;
        }
    }

    /// Delivery pressure disables socket reads on all peers. At timer ticks
    /// inspect only the next header, keeping application data in wire order.
    pub(crate) fn recv_heartbeat(
        &mut self,
        max_body: usize,
        now: u64,
    ) -> Result<Option<Header>, DownReason> {
        if self.pending_header.is_some() {
            return Ok(None);
        }
        let unread = self.read.len() - self.read_start;
        if unread < HEADER_LEN {
            let needed = HEADER_LEN - unread;
            match self.read_chunk(needed) {
                Ok(0) if unread == 0 => return Err(DownReason::Closed),
                Ok(0) => return Err(DownReason::Protocol),
                Ok(n) => {
                    self.last_rx = now;
                    if n < needed {
                        return Ok(None);
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                Err(err) => return Err(DownReason::Io(errno(&err))),
            }
        }
        let head = self.read[self.read_start..]
            .first_chunk()
            .ok_or(DownReason::Protocol)?;
        let header = Header::decode(head, max_body).ok_or(DownReason::Protocol)?;
        if !matches!(header.kind, Kind::Ping | Kind::Pong) {
            return Ok(None);
        }
        self.consume_frame(header, now);
        Ok(Some(header))
    }

    #[inline]
    pub(crate) fn probe_read(&mut self) -> Result<bool, DownReason> {
        debug_assert!(self.can_probe());
        let spare = &mut self.read.spare_capacity_mut()[..READ_CHUNK];
        match self.output.socket.read_raw(spare) {
            Ok(0) => Err(DownReason::Closed),
            Ok(n) => {
                // SAFETY: the probe starts with an empty buffer and the
                // successful read initialized exactly n bytes in it.
                unsafe { self.read.set_len(n) };
                Ok(true)
            }
            Err(libc::EAGAIN) => Ok(false),
            Err(err) => Err(DownReason::Io(err)),
        }
    }

    pub(crate) fn can_probe(&self) -> bool {
        self.last_frame_len < READ_CHUNK
            && self.read.capacity() >= READ_CHUNK
            && self.read_buffer_empty()
    }

    #[inline]
    fn read_chunk(&mut self, chunk: usize) -> io::Result<usize> {
        let present = self.read.len();
        self.read.reserve(chunk);
        let n = self
            .output
            .socket
            .read(&mut self.read.spare_capacity_mut()[..chunk])?;
        // SAFETY: a successful read initializes exactly n bytes.
        unsafe { self.read.set_len(present + n) };
        Ok(n)
    }

    fn consume_frame(&mut self, header: Header, now: u64) {
        self.read_start += HEADER_LEN + header.len;
        if self.read_start == self.read.len() {
            self.read.clear();
            self.read_start = 0;
        }
        self.record_recv(header, now);
    }

    pub(crate) fn pending_rx_bytes(&self) -> usize {
        self.read.len() - self.read_start
            + self
                .pending_body
                .as_ref()
                .map_or(0, |b| b.storage.bytes.len() + HEADER_LEN)
    }

    fn record_recv(&mut self, header: Header, now: u64) {
        self.pending_header = None;
        self.last_rx = now;
        self.last_frame_len = HEADER_LEN + header.len;
        self.recv_frames += 1;
        self.recv_bytes += (HEADER_LEN + header.len) as u64;
    }

    pub(crate) fn read_buffer_empty(&self) -> bool {
        self.read.is_empty() && self.pending_body.is_none()
    }

    pub(crate) fn clock_offset(&self) -> Option<i64> {
        self.clock_offset_ns
    }

    pub(crate) fn pong(&mut self, header: Header) {
        if header.corr < self.created || header.corr > self.last_ping {
            return;
        }
        let rtt = self.last_rx.saturating_sub(header.corr);
        self.last_rtt = Some(rtt);
        if self.min_rtt.is_none_or(|min| rtt < min) {
            self.min_rtt = Some(rtt);
            let midpoint = header.corr.saturating_add(rtt / 2);
            let offset = midpoint as i128 - header.send_ts as i128;
            self.clock_offset_ns = Some(offset.clamp(i64::MIN as i128, i64::MAX as i128) as i64);
        }
    }

    pub(crate) fn queue_sample(&self) -> Option<(usize, usize, Option<u64>)> {
        let writer = self.output.write.try_lock()?;
        Some((writer.normal.queued, writer.urgent.queued, self.last_rtt))
    }

    pub(crate) fn stats(&self, name: String) -> Option<SessionStats> {
        let Phase::Active {
            peer,
            session,
            incarnation,
        } = self.phase
        else {
            return None;
        };
        let writer = self.output.write.lock();
        Some(SessionStats {
            peer,
            name,
            session,
            incarnation,
            last_rtt: self.last_rtt.map(Duration::from_nanos),
            min_rtt: self.min_rtt.map(Duration::from_nanos),
            clock_offset_ns: self.clock_offset_ns,
            sent_frames: writer.frames,
            recv_frames: self.recv_frames,
            sent_bytes: writer.bytes,
            recv_bytes: self.recv_bytes,
            normal_queued: writer.normal.queued,
            urgent_queued: writer.urgent.queued,
            writev_calls: writer.writev_calls,
        })
    }
}

fn read_body(
    socket: &impl Wire,
    body: &mut Vec<u8>,
    len: usize,
    tail: &mut Vec<u8>,
    drained: &mut bool,
    drain_to_eof: bool,
) -> Result<(), DownReason> {
    let mut present = body.len();
    loop {
        let remaining = len - present;
        // Keep geometric growth within the reservation, including the last read.
        if body.capacity() - present < remaining.min(16 * 1024) {
            let target = len.min(
                body.capacity()
                    .saturating_mul(2)
                    .max(present + remaining.min(16 * 1024)),
            );
            body.reserve_exact(target - present);
        }
        let chunk = remaining.min(body.capacity() - present);
        let spare = &mut body.spare_capacity_mut()[..chunk];
        let (result, capacity) = if chunk == remaining {
            tail.reserve(READ_CHUNK);
            (
                socket.readv(spare, &mut tail.spare_capacity_mut()[..READ_CHUNK]),
                chunk + READ_CHUNK,
            )
        } else {
            (socket.read(spare), chunk)
        };
        let n = match result {
            Ok(0) => return Err(DownReason::Protocol),
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(()),
            Err(err) => return Err(DownReason::Io(errno(&err))),
        };
        present += n.min(chunk);
        // SAFETY: the socket initialized the first n bytes across the destinations.
        unsafe {
            body.set_len(present);
            if n > chunk {
                tail.set_len(n - chunk);
            }
        }
        *drained = n < capacity && !drain_to_eof;
        if present == len || *drained {
            return Ok(());
        }
    }
}

fn payload(header: Header, bytes: &[u8], pool: &std::sync::Arc<Buffers>) -> Payload {
    match header.kind {
        Kind::Send | Kind::Call | Kind::Reply | Kind::StreamItem => Payload::Data(pool.copy(bytes)),
        Kind::StreamOpen => {
            let Some((credit, data)) = bytes.split_first_chunk() else {
                return Payload::Invalid;
            };
            Payload::Open(u32::from_le_bytes(*credit), pool.copy(data))
        }
        Kind::ReplyErr | Kind::StreamClose => Payload::Error(decode(bytes).map(Some)),
        Kind::StreamEnd => Payload::Error(if bytes.is_empty() {
            Ok(None)
        } else {
            decode(bytes).map(Some)
        }),
        Kind::Credit => match bytes.try_into() {
            Ok(value) => Payload::Credit(u32::from_le_bytes(value)),
            Err(_) => Payload::Invalid,
        },
        Kind::Cancel | Kind::Ping | Kind::Pong => Payload::Empty,
        Kind::Ctrl => match header.method {
            HELLO | ACCEPT => decode(bytes).map_or(Payload::Invalid, Payload::Hello),
            REJECT => decode(bytes).map_or(Payload::Invalid, Payload::Reject),
            ANNOUNCE => decode(bytes).map_or(Payload::Invalid, Payload::Announce),
            BYE => Payload::Empty,
            _ => Payload::Invalid,
        },
    }
}

pub(crate) fn errno(err: &io::Error) -> i32 {
    err.raw_os_error().unwrap_or(libc::EIO)
}

pub(crate) enum OutBody<'a> {
    Borrowed(&'a [u8]),
    Encoded(&'a mut Encoded),
}

impl OutBody<'_> {
    pub(crate) fn len(&self) -> usize {
        self.bytes().len()
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Encoded(body) => body.bytes(),
        }
    }

    fn can_move(&self, prefix: &[u8]) -> bool {
        matches!(self, Self::Encoded(_)) && prefix.len() <= 4 && self.bytes().len() >= LARGE_BODY
    }
}

struct OwnedFrame {
    head: [u8; HEADER_LEN + 4],
    head_len: usize,
    body: QueuedBytes,
    offset: usize,
}

impl OwnedFrame {
    fn new(header: Header, prefix: &[u8], body: &mut Encoded, offset: usize) -> Self {
        let mut head = [0; HEADER_LEN + 4];
        let head_len = HEADER_LEN + prefix.len();
        head[..HEADER_LEN].copy_from_slice(&header.encode());
        head[HEADER_LEN..head_len].copy_from_slice(prefix);
        Self {
            head,
            head_len,
            body: body.take_for_queue(),
            offset,
        }
    }

    fn write(&self, socket: &impl Wire) -> io::Result<usize> {
        if self.offset >= self.head_len {
            socket.writev(&[IoSlice::new(
                &self.body.bytes()[self.offset - self.head_len..],
            )])
        } else {
            socket.writev(&[
                IoSlice::new(&self.head[self.offset..self.head_len]),
                IoSlice::new(self.body.bytes()),
            ])
        }
    }
}

#[derive(Default)]
struct SendQueue {
    waiters: Option<Box<SendWaiters>>,
    bytes: Vec<u8>,
    start: usize,
    frames: VecDeque<usize>,
    // Owned frames are anchored to positions in the copied byte stream.
    // The distance to the next boundary is bounded by pending().len(),
    // including across counter wrap and compaction of the backing Vec.
    copied_sent: usize,
    owned: VecDeque<(usize, OwnedFrame)>,
    queued: usize,
}

impl SendQueue {
    fn pending(&self) -> &[u8] {
        &self.bytes[self.start..]
    }

    fn push(&mut self, header: Header, prefix: &[u8], body: &[u8]) {
        let len = HEADER_LEN + header.len;
        self.reserve_tail(len);
        self.bytes.extend_from_slice(&header.encode());
        self.bytes.extend_from_slice(prefix);
        self.bytes.extend_from_slice(body);
        self.frames.push_back(len);
        self.queued += len;
    }

    fn push_suffix(&mut self, bytes: &[u8]) {
        debug_assert!(self.frames.is_empty());
        self.bytes.extend_from_slice(bytes);
        self.frames.push_back(bytes.len());
        self.queued = bytes.len();
    }

    fn push_owned(&mut self, header: Header, prefix: &[u8], body: &mut Encoded, offset: usize) {
        let index = self.copied_sent.wrapping_add(self.pending().len());
        let remaining = HEADER_LEN + header.len - offset;
        self.owned
            .push_back((index, OwnedFrame::new(header, prefix, body, offset)));
        self.frames.push_back(remaining);
        self.queued += remaining;
    }

    fn write_front(&self, socket: &impl Wire, one_frame: bool) -> io::Result<usize> {
        if let Some((index, frame)) = self.owned.front() {
            let copied = index.wrapping_sub(self.copied_sent);
            if copied == 0 {
                return frame.write(socket);
            }
            let len = if one_frame { self.frames[0] } else { copied };
            socket.writev(&[IoSlice::new(&self.pending()[..len])])
        } else if one_frame {
            socket.writev(&[IoSlice::new(&self.pending()[..self.frames[0]])])
        } else {
            socket.writev(&[IoSlice::new(self.pending())])
        }
    }

    fn reserve_tail(&mut self, len: usize) {
        if self.start != 0 && self.bytes.capacity() - self.bytes.len() < len {
            self.bytes.copy_within(self.start.., 0);
            self.bytes.truncate(self.bytes.len() - self.start);
            self.start = 0;
        }
    }

    fn consume(&mut self, n: usize) -> (u64, bool) {
        if n == 0 {
            return (0, false);
        }
        self.queued -= n;
        if let Some((index, frame)) = self.owned.front_mut()
            && *index == self.copied_sent
        {
            self.frames[0] -= n;
            if self.frames[0] != 0 {
                frame.offset += n;
                return (0, true);
            }
            self.frames.pop_front();
            self.owned.pop_front();
            return (1, false);
        }
        self.start += n;
        self.copied_sent = self.copied_sent.wrapping_add(n);
        let mut left = n;
        let mut complete = 0;
        while left > 0 {
            let frame = self.frames.front_mut().unwrap();
            if *frame > left {
                *frame -= left;
                return (complete, true);
            }
            left -= *frame;
            complete += 1;
            self.frames.pop_front();
        }
        if self.start == self.bytes.len() {
            self.bytes.clear();
            self.start = 0;
        }
        (complete, false)
    }
}

struct SendWaiter {
    endpoint: Weak<EndpointState>,
    peer: Peer,
    max_queued: usize,
}

#[derive(Default)]
struct SendWaiters {
    by_sender: BTreeMap<EpId, SendWaiter>,
    thresholds: BTreeSet<(usize, EpId)>,
    sweep_after: Option<EpId>,
}

impl SendWaiters {
    fn arm(&mut self, endpoint: &Arc<EndpointState>, peer: Peer, max_queued: usize) {
        let id = endpoint.id;
        if let Some(old) = self.by_sender.get(&id) {
            // A retry can reduce the required room. Reusing an endpoint name
            // must never carry over a threshold from its predecessor.
            if old.endpoint.as_ptr() == Arc::as_ptr(endpoint) && old.max_queued >= max_queued {
                return;
            }
            self.thresholds.remove(&(old.max_queued, id));
        }
        self.by_sender.insert(
            id,
            SendWaiter {
                endpoint: Arc::downgrade(endpoint),
                peer,
                max_queued,
            },
        );
        self.thresholds.insert((max_queued, id));

        // A blocked socket might never drain. Visit more entries than one
        // registration can add, keeping cleanup bounded under endpoint churn.
        for _ in 0..2 {
            use std::ops::Bound::{Excluded, Unbounded};
            let start = self.sweep_after.map_or(Unbounded, Excluded);
            let Some((&id, waiter)) = self.by_sender.range((start, Unbounded)).next() else {
                self.sweep_after = None;
                break;
            };
            self.sweep_after = Some(id);
            if waiter.endpoint.strong_count() == 0 {
                self.thresholds.remove(&(waiter.max_queued, id));
                self.by_sender.remove(&id);
            }
        }
    }

    fn notify(&mut self, queued: usize, prio: Prio) {
        while let Some(&(threshold, id)) = self.thresholds.last() {
            if queued > threshold {
                break;
            }
            self.thresholds.pop_last();
            let waiter = self.by_sender.remove(&id).unwrap();
            if let Some(ep) = waiter.endpoint.upgrade() {
                ep.push(crate::Incoming::SendReady {
                    peer: waiter.peer,
                    prio,
                });
            }
        }
    }
}

// Contending senders poll the mutex while its owner mutates queue cursors.
// Keep those stores off the cache line holding the mutex word.
#[repr(align(64))]
#[derive(Default)]
pub(crate) struct Writer {
    pub interest: Option<u32>,
    pub always_out: bool,
    pub allow_in: bool,
    pub closed: bool,
    normal: SendQueue,
    urgent: SendQueue,
    partial: Option<Prio>,
    pub last_tx: u64,
    pub scheduled: bool,
    pub failure: Option<DownReason>,
    pub rejected_kind: Option<Kind>,
    frames: u64,
    bytes: u64,
    writev_calls: u64,
}

impl Writer {
    #[cold]
    pub(crate) fn wait_for_room(
        &mut self,
        endpoint: &Arc<EndpointState>,
        peer: Peer,
        prio: Prio,
        frame: usize,
        limits: Limits,
    ) -> Result<(), Error> {
        let max_queued = match prio {
            Prio::Normal => limits
                .send_high_water
                .checked_sub(frame)
                .ok_or(Error::TooLarge)?,
            // An empty urgent queue accepts one oversize frame.
            Prio::Urgent => limits.urgent_limit.saturating_sub(frame),
        };
        self.queue(prio)
            .waiters
            .get_or_insert_with(Default::default)
            .arm(endpoint, peer, max_queued);
        Ok(())
    }

    pub(crate) fn notify_senders(&mut self) {
        let failed = self.closed || self.failure.is_some();
        for (queue, prio) in [
            (&mut self.normal, Prio::Normal),
            (&mut self.urgent, Prio::Urgent),
        ] {
            if let Some(waiters) = queue.waiters.as_mut() {
                waiters.notify(if failed { 0 } else { queue.queued }, prio);
            }
        }
    }

    pub(crate) fn queued_bytes(&self) -> (usize, usize) {
        (self.normal.queued, self.urgent.queued)
    }

    pub(crate) fn pending(&self) -> bool {
        !self.normal.frames.is_empty() || !self.urgent.frames.is_empty()
    }

    pub(crate) fn enqueue(
        &mut self,
        mut header: Header,
        prefix: &[u8],
        body: OutBody<'_>,
        limits: Limits,
    ) -> Result<(), Error> {
        header.len = prefix.len() + body.bytes().len();
        let prio = self.admit(header, limits)?;
        let queue = self.queue(prio);
        if body.can_move(prefix)
            && let OutBody::Encoded(body) = body
        {
            queue.push_owned(header, prefix, body, 0);
        } else {
            queue.push(header, prefix, body.bytes());
        }
        Ok(())
    }

    pub(crate) fn send(
        &mut self,
        socket: &impl Wire,
        mut header: Header,
        prefix: &[u8],
        body: OutBody<'_>,
        limits: Limits,
    ) -> Result<(), Error> {
        let len = prefix.len() + body.len();
        let total = HEADER_LEN + len;
        if !self.pending() && self.partial.is_none() && total <= INLINE_WRITE {
            header.len = len;
            let prio = self.admit(header, limits)?;
            return self.send_inline(socket, header, prefix, body.bytes(), total, prio);
        }
        if !body.can_move(prefix) || self.pending() || self.partial.is_some() {
            self.enqueue(header, prefix, body, limits)?;
            return self.flush(socket, header.send_ts).map_err(Into::into);
        }
        let OutBody::Encoded(body) = body else {
            unreachable!("direct writes require ownership of the encoded body")
        };
        header.len = prefix.len() + body.bytes().len();
        let prio = self.admit(header, limits)?;
        let head = header.encode();
        let mut slices = [
            IoSlice::new(&head),
            IoSlice::new(prefix),
            IoSlice::new(body.bytes()),
        ];
        let mut slices = &mut slices[..];
        let frame = HEADER_LEN + header.len;
        let mut written = 0;
        for _ in 0..WRITE_BATCH {
            self.writev_calls += 1;
            match socket.writev(slices) {
                Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero).into()),
                Ok(n) => {
                    self.bytes += n as u64;
                    written += n;
                    self.last_tx = header.send_ts;
                    if written == frame {
                        self.frames += 1;
                        return Ok(());
                    }
                    IoSlice::advance_slices(&mut slices, n);
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => return Err(err.into()),
            }
        }
        // Both backpressure and budget exhaustion resume from the exact
        // wire offset. A partially written frame retains priority until done.
        self.queue(prio).push_owned(header, prefix, body, written);
        if written != 0 {
            self.partial = Some(prio);
        }
        Ok(())
    }

    fn send_inline(
        &mut self,
        socket: &impl Wire,
        header: Header,
        prefix: &[u8],
        body: &[u8],
        total: usize,
        prio: Prio,
    ) -> Result<(), Error> {
        let mut bytes = [0; INLINE_WRITE];
        let body_start = HEADER_LEN + prefix.len();
        bytes[..HEADER_LEN].copy_from_slice(&header.encode());
        bytes[HEADER_LEN..body_start].copy_from_slice(prefix);
        bytes[body_start..total].copy_from_slice(body);
        self.writev_calls += 1;
        let written = match socket.writev(&[IoSlice::new(&bytes[..total])]) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero).into()),
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => 0,
            Err(e) => return Err(e.into()),
        };
        // An unsent probe must not displace a later, mandatory reply or credit.
        if written == 0 && matches!(header.kind, Kind::Ping | Kind::Pong) {
            return Err(Error::Full);
        }
        self.bytes += written as u64;
        if written != 0 {
            self.last_tx = header.send_ts;
        }
        if written == total {
            self.frames += 1;
        } else {
            self.queue(prio).push_suffix(&bytes[written..total]);
            self.partial = (written != 0).then_some(prio);
        }
        Ok(())
    }

    pub(crate) fn admit(&self, header: Header, limits: Limits) -> Result<Prio, Error> {
        if header.len > limits.max_body || header.len > u32::MAX as usize {
            return Err(Error::TooLarge);
        }
        let urgent = match header.kind {
            Kind::Ctrl
            | Kind::ReplyErr
            | Kind::Ping
            | Kind::Pong
            | Kind::StreamClose
            | Kind::Credit => true,
            _ => header.prio == Prio::Urgent,
        };
        let frame = HEADER_LEN + header.len;
        if urgent {
            let pending = self.urgent.queued;
            if pending != 0 && pending.saturating_add(frame) > limits.urgent_limit {
                return Err(Error::Full);
            }
            Ok(Prio::Urgent)
        } else {
            if !matches!(header.kind, Kind::StreamEnd | Kind::Cancel)
                && self.normal.queued.saturating_add(frame) > limits.send_high_water
            {
                return Err(Error::Full);
            }
            Ok(Prio::Normal)
        }
    }

    fn queue(&mut self, prio: Prio) -> &mut SendQueue {
        match prio {
            Prio::Normal => &mut self.normal,
            Prio::Urgent => &mut self.urgent,
        }
    }

    pub(crate) fn flush(&mut self, socket: &impl Wire, now: u64) -> io::Result<()> {
        self.flush_batch(socket, now, WRITE_BATCH)
    }

    /// Keeping queued frames arms level-triggered OUT for the next pass.
    pub(crate) fn flush_batch(
        &mut self,
        socket: &impl Wire,
        now: u64,
        mut writes: usize,
    ) -> io::Result<()> {
        while self.pending() && writes > 0 {
            writes -= 1;
            if !self.normal.owned.is_empty() || !self.urgent.owned.is_empty() {
                if !self.flush_owned(socket, now)? {
                    return Ok(());
                }
                continue;
            }
            self.writev_calls += 1;
            let normal = self.normal.pending();
            let urgent = self.urgent.pending();
            let split = if self.partial == Some(Prio::Normal) {
                self.normal.frames[0]
            } else {
                0
            };
            let result = if urgent.is_empty() {
                socket.writev(&[IoSlice::new(normal)])
            } else if normal.is_empty() {
                socket.writev(&[IoSlice::new(urgent)])
            } else {
                let (first, last) = normal.split_at(split);
                socket.writev(&[
                    IoSlice::new(first),
                    IoSlice::new(urgent),
                    IoSlice::new(last),
                ])
            };
            let n = match result {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(()),
                Err(e) => return Err(e),
            };
            self.bytes += n as u64;
            let n_urgent = n.saturating_sub(split).min(urgent.len());
            let n_normal = n - n_urgent;
            let (urgent_frames, partial_urgent) = self.urgent.consume(n_urgent);
            let (normal_frames, partial_normal) = self.normal.consume(n_normal);
            let frames = urgent_frames + normal_frames;
            self.frames += frames;
            self.last_tx = now;
            self.partial = if n < split || partial_normal {
                Some(Prio::Normal)
            } else if partial_urgent {
                Some(Prio::Urgent)
            } else {
                None
            };
        }
        Ok(())
    }

    fn flush_owned(&mut self, socket: &impl Wire, now: u64) -> io::Result<bool> {
        let prio = self.partial.unwrap_or(if self.urgent.queued != 0 {
            Prio::Urgent
        } else {
            Prio::Normal
        });
        let one_frame = self.partial == Some(Prio::Normal) && self.urgent.queued != 0;
        self.writev_calls += 1;
        let queue = self.queue(prio);
        let n = match queue.write_front(socket, one_frame) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
            Err(e) => return Err(e),
        };
        let (frames, partial) = queue.consume(n);
        self.bytes += n as u64;
        self.frames += frames;
        self.partial = partial.then_some(prio);
        self.last_tx = now;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::io::Write;
    use std::mem::MaybeUninit;
    use std::os::fd::RawFd;

    #[derive(Default)]
    struct ShortWriter {
        limit: Cell<usize>,
        per_call: Cell<Option<usize>>,
        output: RefCell<Vec<u8>>,
    }

    impl Wire for ShortWriter {
        fn as_raw_fd(&self) -> RawFd {
            unreachable!()
        }
        fn read(&self, _dst: &mut [MaybeUninit<u8>]) -> io::Result<usize> {
            unreachable!()
        }
        fn readv(
            &self,
            _body: &mut [MaybeUninit<u8>],
            _tail: &mut [MaybeUninit<u8>],
        ) -> io::Result<usize> {
            unreachable!()
        }
        fn shutdown(&self) {
            unreachable!()
        }
        fn connect_error(&self) -> io::Result<()> {
            unreachable!()
        }

        fn writev(&self, slices: &[IoSlice<'_>]) -> io::Result<usize> {
            let cap = self
                .limit
                .get()
                .min(self.per_call.get().unwrap_or(usize::MAX));
            let mut remaining = cap;
            if remaining == 0 {
                return Err(io::ErrorKind::WouldBlock.into());
            }
            let mut output = self.output.borrow_mut();
            for slice in slices {
                let n = remaining.min(slice.len());
                output.extend_from_slice(&slice[..n]);
                remaining -= n;
            }
            let written = cap - remaining;
            self.limit.set(self.limit.get() - written);
            Ok(written)
        }
    }

    #[test]
    fn send_waiters_coalesce_by_live_sender_and_wake_at_each_threshold() {
        let link = crate::Link::new(crate::LinkConfig::default()).unwrap();
        let mut waiters = SendWaiters::default();
        let peer = Peer(1);
        let old = link.endpoint("sender", Default::default()).unwrap();
        waiters.arm(&old.shared, peer, 80);
        drop(old);
        let mut sender = link.endpoint("sender", Default::default()).unwrap();
        let mut other = link.endpoint("other", Default::default()).unwrap();
        for threshold in [10, 20, 5] {
            waiters.arm(&sender.shared, peer, threshold);
        }
        waiters.arm(&other.shared, peer, 40);
        waiters.notify(40, Prio::Normal);
        assert!(sender.poll().is_none());
        assert!(matches!(
            other.poll(),
            Some(crate::Incoming::SendReady { .. })
        ));
        waiters.notify(21, Prio::Normal);
        assert!(sender.poll().is_none());
        waiters.notify(20, Prio::Normal);
        assert!(matches!(
            sender.poll(),
            Some(crate::Incoming::SendReady { .. })
        ));
        waiters.notify(0, Prio::Normal);
        assert!(sender.poll().is_none());
        assert!(other.poll().is_none());
    }

    #[test]
    fn stalled_socket_prunes_departed_senders_during_churn() {
        let link = crate::Link::new(crate::LinkConfig::default()).unwrap();
        let mut waiters = SendWaiters::default();
        let mut survivor = link.endpoint("persistent", Default::default()).unwrap();
        waiters.arm(&survivor.shared, Peer(1), 0);
        for i in 0..1024 {
            let ep = link
                .endpoint(&format!("sender-{i}"), Default::default())
                .unwrap();
            waiters.arm(&ep.shared, Peer(1), 0);
        }
        assert!(waiters.by_sender.len() < 16);
        assert_eq!(waiters.by_sender.len(), waiters.thresholds.len());
        waiters.notify(0, Prio::Normal);
        assert!(matches!(
            survivor.poll(),
            Some(crate::Incoming::SendReady { .. })
        ));
        assert!(survivor.poll().is_none());
    }

    #[test]
    fn heartbeat_only_occupies_queue_space_after_a_partial_write() {
        for kind in [Kind::Ping, Kind::Pong] {
            let socket = ShortWriter::default();
            let mut writer = Writer::default();
            let limits = Limits {
                urgent_limit: HEADER_LEN,
                ..Limits::default()
            };
            let probe = Header::new(kind);
            let send = |w: &mut Writer| w.send(&socket, probe, &[], OutBody::Borrowed(&[]), limits);
            assert!(matches!(send(&mut writer), Err(Error::Full)));
            assert!(!writer.pending());
            assert!(writer.admit(Header::new(Kind::Reply), limits).is_ok());

            socket.limit.set(1);
            send(&mut writer).unwrap();
            assert_eq!(writer.urgent.queued, HEADER_LEN - 1);
            socket.limit.set(HEADER_LEN);
            writer.flush(&socket, 1).unwrap();
            assert_eq!(socket.output.borrow().as_slice(), &probe.encode());
            assert!(!writer.pending());
        }
    }

    #[test]
    fn immediate_send_resumes_short_owned_and_queued_writes_on_frame_boundaries() {
        let socket = ShortWriter::default();
        socket.limit.set(usize::MAX);
        socket.per_call.set(Some(1));
        let mut writer = Writer::default();
        let normal = Header {
            prio: Prio::Normal,
            len: LARGE_BODY,
            ..Header::new(Kind::Send)
        };
        let urgent = Header {
            prio: Prio::Urgent,
            len: 1,
            ..Header::new(Kind::Send)
        };
        let mut encoded = Encoded::from_bytes(vec![42; LARGE_BODY]);
        writer
            .send(
                &socket,
                normal,
                &[],
                OutBody::Encoded(&mut encoded),
                Limits::default(),
            )
            .unwrap();
        assert_eq!(writer.writev_calls, WRITE_BATCH as u64);
        assert_eq!(writer.partial, Some(Prio::Normal));
        assert_eq!(writer.normal.queued, HEADER_LEN + LARGE_BODY - WRITE_BATCH);
        assert!(encoded.bytes().is_empty());
        writer
            .send(
                &socket,
                urgent,
                &[],
                OutBody::Borrowed(&[9]),
                Limits::default(),
            )
            .unwrap();
        assert_eq!(writer.writev_calls, (2 * WRITE_BATCH) as u64);
        assert_eq!(writer.partial, Some(Prio::Normal));
        assert_eq!(writer.urgent.queued, HEADER_LEN + 1);

        socket.per_call.set(None);
        writer.flush(&socket, 2).unwrap();
        assert!(!writer.pending());
        let mut expected = normal.encode().to_vec();
        expected.extend_from_slice(&[42; LARGE_BODY]);
        expected.extend_from_slice(&urgent.encode());
        expected.push(9);
        assert_eq!(*socket.output.borrow(), expected);
        assert_eq!(writer.frames, 2);
    }

    #[test]
    fn bounded_flush_preserves_owned_frames_across_turns() {
        let mut writer = Writer::default();
        let socket = ShortWriter::default();
        socket.limit.set(usize::MAX);
        let header = Header {
            prio: Prio::Normal,
            len: LARGE_BODY,
            ..Header::new(Kind::Send)
        };
        for byte in 0..3 {
            let mut body = Encoded::from_bytes(vec![byte; LARGE_BODY]);
            writer
                .enqueue(header, &[], OutBody::Encoded(&mut body), Limits::default())
                .unwrap();
        }
        for completed in 1..=3 {
            writer.flush_batch(&socket, 1, 1).unwrap();
            assert_eq!(writer.frames, completed);
            assert_eq!(writer.pending(), completed < 3);
        }
        for (index, frame) in socket
            .output
            .borrow()
            .chunks_exact(HEADER_LEN + LARGE_BODY)
            .enumerate()
        {
            assert!(frame[HEADER_LEN..].iter().all(|&byte| byte == index as u8));
        }
    }

    #[test]
    fn urgent_overtakes_only_at_frame_boundary() {
        let socket = ShortWriter::default();
        let mut writer = Writer::default();
        let enqueue = |writer: &mut Writer, prio, value| {
            let header = Header {
                prio,
                corr: 0,
                ..Header::new(Kind::Send)
            };
            writer
                .enqueue(header, &[], OutBody::Borrowed(&[value]), Limits::default())
                .unwrap();
        };
        enqueue(&mut writer, Prio::Normal, 1);
        enqueue(&mut writer, Prio::Normal, 2);
        socket.limit.set(10);
        writer.flush(&socket, 1).unwrap();
        assert_eq!(writer.partial, Some(Prio::Normal));

        enqueue(&mut writer, Prio::Urgent, 3);
        socket.limit.set(usize::MAX);
        writer.flush(&socket, 1).unwrap();
        let output = socket.output.borrow();
        let mut values = Vec::new();
        for frame in output.chunks_exact(HEADER_LEN + 1) {
            let header = Header::decode(frame[..HEADER_LEN].try_into().unwrap(), 1).unwrap();
            assert_eq!(header.len, 1);
            values.push(frame[HEADER_LEN]);
        }
        assert_eq!(values, [1, 3, 2]);
        assert!(!writer.pending());
        assert_eq!(writer.frames, 3);
    }

    #[test]
    fn short_inline_write_keeps_frame_and_priority_order() {
        for (first_write, expected) in [(0, [3, 1, 2]), (10, [1, 3, 2])] {
            let socket = ShortWriter::default();
            let mut writer = Writer::default();
            socket.limit.set(first_write);
            for (prio, body) in [(Prio::Normal, 1), (Prio::Normal, 2), (Prio::Urgent, 3)] {
                let header = Header {
                    prio,
                    ..Header::new(Kind::Send)
                };
                writer
                    .send(
                        &socket,
                        header,
                        &[],
                        OutBody::Borrowed(&[body]),
                        Limits::default(),
                    )
                    .unwrap();
            }
            assert_eq!(socket.output.borrow().len(), first_write);
            socket.limit.set(usize::MAX);
            writer.flush(&socket, 1).unwrap();
            let output = socket.output.borrow();
            assert_eq!(output.len(), (HEADER_LEN + 1) * expected.len());
            for (frame, body) in output.chunks_exact(HEADER_LEN + 1).zip(expected) {
                let header = Header::decode(frame[..HEADER_LEN].try_into().unwrap(), 1).unwrap();
                assert_eq!(header.len, 1);
                assert_eq!(frame[HEADER_LEN], body);
            }
            assert!(!writer.pending());
            assert!(writer.partial.is_none());
            assert_eq!(writer.frames, expected.len() as u64);
        }
    }

    #[test]
    fn vectored_send_moves_the_encoding_and_keeps_the_write_offset() {
        let limits = Limits::default();
        let prefix = [9, 8, 7, 6];
        let body = [1; LARGE_BODY];
        let header = Header {
            kind: Kind::StreamOpen,
            prio: Prio::Normal,
            len: prefix.len() + body.len(),
            send_ts: 1,
            ..Header::new(Kind::Send)
        };
        let urgent = Header {
            len: 1,
            ..Header::new(Kind::Send)
        };
        let normal = Header {
            prio: Prio::Normal,
            ..urgent
        };
        for written in [0, 10, HEADER_LEN + 2, HEADER_LEN + prefix.len() + 17] {
            let socket = ShortWriter::default();
            socket.limit.set(written);
            let mut writer = Writer::default();
            let mut encoded = Encoded::from_bytes(body.to_vec());
            let data = encoded.bytes().as_ptr();
            writer
                .send(
                    &socket,
                    header,
                    &prefix,
                    OutBody::Encoded(&mut encoded),
                    limits,
                )
                .unwrap();
            assert_eq!(writer.normal.queued, HEADER_LEN + header.len - written);
            assert!(writer.normal.bytes.is_empty());
            assert!(encoded.bytes().is_empty());
            assert_eq!(writer.normal.owned[0].1.body.bytes().as_ptr(), data);
            assert_eq!(writer.partial, (written != 0).then_some(Prio::Normal));
            assert_eq!(writer.frames, 0);
            writer
                .enqueue(normal, &[], OutBody::Borrowed(&[2]), limits)
                .unwrap();
            writer
                .enqueue(urgent, &[], OutBody::Borrowed(&[3]), limits)
                .unwrap();
            socket.limit.set(usize::MAX);
            writer.flush(&socket, 2).unwrap();
            let mut first = header.encode().to_vec();
            first.extend_from_slice(&prefix);
            first.extend_from_slice(&body);
            let mut expedited = urgent.encode().to_vec();
            expedited.push(3);
            let last = [&normal.encode()[..], &[2]].concat();
            let expected = if written == 0 {
                [expedited, first, last]
            } else {
                [first, expedited, last]
            }
            .concat();
            assert_eq!(*socket.output.borrow(), expected);
            assert_eq!(writer.frames, 3);
            assert_eq!(writer.bytes, expected.len() as u64);
            assert_eq!(writer.last_tx, 2);
            assert!(!writer.pending());
        }
    }

    #[test]
    fn copied_and_owned_frames_keep_priority_and_queue_limits() {
        let socket = ShortWriter::default();
        let mut writer = Writer::default();
        let limits = Limits {
            send_high_water: LARGE_BODY + 3 * HEADER_LEN + 2,
            ..Limits::default()
        };
        let small = Header {
            prio: Prio::Normal,
            len: 1,
            ..Header::new(Kind::Send)
        };
        let big = Header {
            len: LARGE_BODY,
            ..small
        };
        let urgent = Header {
            prio: Prio::Urgent,
            ..small
        };
        let mut body = Encoded::from_bytes(vec![4; LARGE_BODY]);
        for byte in [1, 2] {
            writer
                .enqueue(small, &[], OutBody::Borrowed(&[byte]), limits)
                .unwrap();
        }
        writer
            .enqueue(big, &[], OutBody::Encoded(&mut body), limits)
            .unwrap();
        assert_eq!(writer.normal.queued, limits.send_high_water);
        socket.limit.set(10);
        writer.flush(&socket, 1).unwrap();
        assert_eq!(writer.normal.queued, limits.send_high_water - 10);
        assert!(matches!(
            writer.enqueue(small, &[], OutBody::Borrowed(&[5]), limits),
            Err(Error::Full)
        ));
        writer
            .enqueue(urgent, &[], OutBody::Borrowed(&[3]), limits)
            .unwrap();
        socket.limit.set(usize::MAX);
        writer.flush(&socket, 2).unwrap();
        assert_eq!(writer.frames, 4);
        assert_eq!(writer.normal.queued, 0);
        assert_eq!(writer.urgent.queued, 0);
        let bytes = socket.output.borrow();
        let (small_frames, owned) = bytes.split_at(3 * (HEADER_LEN + 1));
        let sequence: Vec<_> = small_frames
            .chunks_exact(HEADER_LEN + 1)
            .map(|f| f[HEADER_LEN])
            .collect();
        assert_eq!(sequence, [1, 3, 2]);
        assert_eq!(&owned[..HEADER_LEN], &big.encode());
        assert_eq!(&owned[HEADER_LEN..], &[4; LARGE_BODY]);
    }

    #[test]
    fn mixed_frames_survive_compaction_and_short_writes() {
        let socket = ShortWriter::default();
        let mut writer = Writer::default();
        writer.normal.copied_sent = usize::MAX - 30;
        let mut expected = Vec::new();
        for (i, len) in [1, 53, LARGE_BODY, LARGE_BODY + 17, 2048, 2, LARGE_BODY, 3]
            .into_iter()
            .enumerate()
        {
            let header = Header {
                prio: Prio::Normal,
                len,
                ..Header::new(Kind::Send)
            };
            let mut body = Encoded::from_bytes(vec![i as u8; len]);
            expected.extend_from_slice(&header.encode());
            expected.extend_from_slice(body.bytes());
            writer
                .enqueue(header, &[], OutBody::Encoded(&mut body), Limits::default())
                .unwrap();
            if i == 3 {
                socket.limit.set(HEADER_LEN + 8);
                writer.flush(&socket, 1).unwrap();
                assert!(writer.normal.start > 0);
            }
        }
        while writer.pending() {
            socket.limit.set(37);
            writer.flush(&socket, 2).unwrap();
            assert_eq!(
                writer.normal.queued + socket.output.borrow().len(),
                expected.len()
            );
        }
        assert_eq!(writer.frames, 8);
        assert_eq!(*socket.output.borrow(), expected);
    }

    #[test]
    fn urgent_limit_admits_one_frame_into_an_empty_queue() {
        let socket = ShortWriter::default();
        let mut writer = Writer::default();
        let limits = Limits {
            urgent_limit: HEADER_LEN + 1,
            max_body: LARGE_BODY,
            ..Limits::default()
        };
        let reply = Header::new(Kind::Reply);
        let body = [2; LARGE_BODY];
        let mut encoded = Encoded::from_bytes(body.to_vec());
        writer
            .send(&socket, reply, &[], OutBody::Encoded(&mut encoded), limits)
            .unwrap();
        assert_eq!(writer.urgent.queued, HEADER_LEN + body.len());
        assert!(matches!(
            writer.enqueue(reply, &[], OutBody::Borrowed(&[1]), limits),
            Err(Error::Full)
        ));
        socket.limit.set(usize::MAX);
        writer.flush(&socket, 1).unwrap();
        assert!(matches!(
            writer.enqueue(reply, &[1], OutBody::Borrowed(&body), limits),
            Err(Error::TooLarge)
        ));
        writer
            .enqueue(reply, &[], OutBody::Borrowed(&body), limits)
            .unwrap();
    }

    #[test]
    fn stream_frames_require_a_complete_credit_word() {
        let wake = Arc::new(crate::sys::CounterFd::event().unwrap());
        let pool = Arc::new(Buffers::new(1 << 20, wake));
        for kind in [Kind::StreamOpen, Kind::Credit] {
            for len in 0..4 {
                let header = Header {
                    len,
                    ..Header::new(kind)
                };
                assert!(Header::decode(&header.encode(), 4).is_none());
                assert!(matches!(
                    payload(header, &[0; 4][..len], &pool),
                    Payload::Invalid
                ));
            }
        }
    }

    #[test]
    fn direct_body_handles_short_reads_and_preserves_the_next_frame() {
        let (socket, mut peer) = Socket::pair().unwrap();
        let wake = Arc::new(crate::sys::CounterFd::event().unwrap());
        let pool = Arc::new(Buffers::new(1 << 20, wake));
        let mut assembly = Assembly {
            limit: 1 << 20,
            ..Assembly::default()
        };
        let mut conn = Conn::new(
            1,
            socket,
            Phase::Active {
                peer: Peer(1),
                session: SessionId(1),
                incarnation: Incarnation(1),
            },
            0,
        );
        let header = Header {
            len: LARGE_BODY + 4,
            ..Header::new(Kind::StreamOpen)
        };
        let next = Header {
            len: 1,
            ..Header::new(Kind::Send)
        };
        let data: Vec<u8> = (0..LARGE_BODY).map(|n| (n % 251) as u8).collect();
        let first = [&header.encode()[..], &123u32.to_le_bytes(), &data].concat();
        // Warm a fitting slot so short reads exercise the pooled readv destination.
        drop(pool.copy(&first[HEADER_LEN..]));
        for chunk in first[..7000].chunks(733) {
            peer.write_all(chunk).unwrap();
            assert!(
                conn.recv(16384, &pool, &mut assembly, &mut false, false, 1)
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(
            conn.pending_body.as_ref().unwrap().storage.bytes.len(),
            7000 - HEADER_LEN
        );
        assert_eq!(pool.bytes.load(std::sync::atomic::Ordering::Relaxed), 0);
        peer.write_all(&[&first[7000..], &next.encode(), &[47]].concat())
            .unwrap();
        let mut drained = false;
        let (got, Payload::Open(credit, body)) = conn
            .recv(16384, &pool, &mut assembly, &mut drained, false, 2)
            .unwrap()
            .unwrap()
        else {
            panic!("expected a stream open frame");
        };
        assert_eq!(got, header);
        assert_eq!(credit, 123);
        assert_eq!(body.bytes(), data);
        assert!(drained);
        let (got, Payload::Data(body)) = conn
            .recv(16384, &pool, &mut assembly, &mut drained, false, 2)
            .unwrap()
            .unwrap()
        else {
            panic!("expected the trailing frame");
        };
        assert_eq!(got, next);
        assert_eq!(body.bytes(), [47]);
        assert!(conn.read_buffer_empty());
        assert_eq!(conn.recv_frames, 2);
        assert_eq!(conn.recv_bytes, (first.len() + HEADER_LEN + 1) as u64);
    }
}
