//! Thread-safe bridge between `keel-multithread` output encoding workers and
//! [`crate::NodeMaster`]'s single-threaded `keel-link` stream poll loop.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::task::Waker;
use std::time::{Duration, Instant};

use keel_engine::Output;
use keel_link::StreamTx;
use keel_protocol::ApiError;
use keel_render::{CheckpointError, FinishReason};
pub use keel_response::handover;
use keel_response::handover::{
    AttachWriter, OutputCheckpoint, SealWriter, WriterAttached, WriterError, WriterSealed,
};
use keel_response::{ResponseEncoder, ResponseFrame, ResponseTarget};
use keel_router::{EncodedChunk, IngressReturn, ReplicaId, ReqId};
use keel_stream::{
    ChunkSink, PreparedStream, RequestId, StreamEvent, StreamInit, StreamSlot, StreamTable,
};
use parking_lot::Mutex;

const INGEST_LIMIT: usize = 512;
const STREAM_LIMIT: usize = 128;
const QUEUE_SHARDS: usize = 16;
pub(crate) const FRAME_LIMIT: usize = 8;

/// Membership prevents repeat producers from jumping ahead of queued streams.
/// Track a sweep separately so a queue of blocked writers can go to sleep.
#[derive(Default)]
pub(crate) struct DirtyStreams {
    pub(crate) order: VecDeque<ReqId>,
    queued: HashSet<ReqId>,
    remaining: usize,
}

impl DirtyStreams {
    fn push(&mut self, id: ReqId) {
        if self.queued.insert(id) {
            self.order.push_back(id);
        }
    }

    fn mark(&mut self, id: ReqId) {
        self.push(id);
        self.rearm();
    }

    pub fn rearm(&mut self) {
        self.remaining = self.order.len();
    }

    pub fn turn(&mut self) -> impl Iterator<Item = ReqId> + use<> {
        if self.remaining == 0 {
            self.remaining = self.order.len();
        }
        let count = self.remaining.min(STREAM_LIMIT);
        self.remaining -= count;
        let mut ids = [ReqId(0); STREAM_LIMIT];
        for id in &mut ids[..count] {
            *id = self.order.pop_front().unwrap();
            self.queued.remove(id);
        }
        ids.into_iter().take(count)
    }

    pub fn requeue(&mut self, id: ReqId, exhausted: bool) {
        self.push(id);
        if exhausted {
            self.rearm();
        }
    }

    pub fn more(&self) -> bool {
        self.remaining != 0
    }
}

type QueuedFrame = (ReqId, u64, ResponseFrame);

/// Sharded lock-light queue collecting encoded [`ResponseFrame`]s from `keel-multithread`
/// workers (`EncodingChunkSink`) so `NodeMaster` can flush them over `keel-link::StreamTx`
/// on its control loop while preserving per-request FIFO ordering and flow-control credit.
pub struct ChunkQueue {
    shards: [Mutex<VecDeque<QueuedFrame>>; QUEUE_SHARDS],
    waker: Mutex<Option<Arc<Waker>>>,
    pending: AtomicUsize,
    drain_cursor: AtomicUsize,
    next_generation: AtomicU64,
}

impl Default for ChunkQueue {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(VecDeque::new())),
            waker: Mutex::new(None),
            pending: AtomicUsize::new(0),
            drain_cursor: AtomicUsize::new(0),
            next_generation: AtomicU64::new(0),
        }
    }
}

impl ChunkQueue {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn shard_index(req: ReqId) -> usize {
        (req.0 as usize) & (QUEUE_SHARDS - 1)
    }

    /// Installs or clears the loop waker notified whenever a worker enqueues a frame.
    pub fn set_waker(&self, waker: Option<Waker>) {
        let waker = waker.map(Arc::new);
        let previous = {
            let mut slot = self.waker.lock();
            std::mem::replace(&mut *slot, waker.clone())
        };
        drop(previous);
        if self.pending.load(Ordering::Acquire) > 0
            && let Some(w) = waker
        {
            w.wake_by_ref();
        }
    }

    /// Enqueues a single encoded frame and wakes the owning loop.
    pub fn push(&self, req: ReqId, frame: ResponseFrame) {
        if let Some(w) = self.enqueue(req, 0, std::iter::once(frame)) {
            w.wake_by_ref();
        }
    }

    fn enqueue(
        &self,
        req: ReqId,
        generation: u64,
        frames: impl ExactSizeIterator<Item = ResponseFrame>,
    ) -> Option<Arc<Waker>> {
        let count = frames.len();
        if count == 0 {
            return None;
        }
        let first = {
            let mut shard = self.shards[Self::shard_index(req)].lock();
            shard.extend(frames.map(|frame| (req, generation, frame)));
            // Account before unlocking so a concurrent sweep can never take
            // uncounted frames. The counter itself owns the wake transition.
            self.pending.fetch_add(count, Ordering::AcqRel) == 0
        };
        if first {
            self.waker.lock().clone()
        } else {
            None
        }
    }

    fn finish_drain_accounting(&self, taken: usize) {
        if taken == 0 {
            return;
        }
        // NodeMaster checks is_empty after each sweep and repolls any backlog.
        self.pending.fetch_sub(taken, Ordering::AcqRel);
    }

    /// Drains all currently queued `(ReqId, ResponseFrame)` items in per-request FIFO order.
    pub fn drain(&self) -> Vec<(ReqId, ResponseFrame)> {
        if self.pending.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut taken = 0usize;
        for shard in &self.shards {
            let batch = {
                let mut guard = shard.lock();
                if guard.is_empty() {
                    continue;
                }
                std::mem::take(&mut *guard)
            };
            taken += batch.len();
            out.extend(batch.into_iter().map(|(req, _, frame)| (req, frame)));
        }
        self.finish_drain_accounting(taken);
        out
    }

    pub(crate) fn drain_into(
        &self,
        streams: &mut HashMap<ReqId, OutboundStream>,
        dirty: &mut DirtyStreams,
    ) {
        if self.pending.load(Ordering::Acquire) == 0 {
            return;
        }
        let start = self.drain_cursor.fetch_add(1, Ordering::Relaxed) & (QUEUE_SHARDS - 1);
        let mut budget = INGEST_LIMIT;
        let mut taken = 0usize;
        for offset in 0..QUEUE_SHARDS {
            if budget == 0 {
                break;
            }
            let idx = (start + offset) & (QUEUE_SHARDS - 1);
            let batch = {
                let mut guard = self.shards[idx].lock();
                if guard.is_empty() {
                    continue;
                }
                if guard.len() <= budget {
                    std::mem::take(&mut *guard)
                } else {
                    guard.drain(..budget).collect()
                }
            };
            let count = batch.len();
            budget -= count;
            taken += count;
            for (req, generation, frame) in batch {
                if let Some(stream) = streams.get_mut(&req)
                    && !stream.closed
                    && stream.encoder.generation == generation
                {
                    stream.push_frame(frame);
                    dirty.mark(req);
                }
            }
        }
        self.finish_drain_accounting(taken);
    }

    pub fn is_empty(&self) -> bool {
        self.pending.load(Ordering::Acquire) == 0
    }
}

/// `keel_stream::ChunkSink` implementation that encodes `StreamEvent`s via
/// `keel_response::ResponseEncoder` inside the Decode Node Master and pushes resulting
/// [`ResponseFrame`]s into [`ChunkQueue`].
///
/// Also exposes [`EncodingChunkSink::fail`] so `NodeMaster` can inject out-of-band engine
/// or replica failures (`Notice::Failed` / `Notice::Dead`) into the exact same protocol
/// state machine without duplicating error frames.
pub struct EncodingChunkSink {
    generation: u64,
    encoder: Mutex<ResponseEncoder>,
    queue: Arc<ChunkQueue>,
}

impl EncodingChunkSink {
    pub fn new(target: ResponseTarget, queue: Arc<ChunkQueue>) -> Self {
        Self {
            // Identity starts before asynchronous parser setup. Zero is reserved for public push().
            generation: queue
                .next_generation
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_add(1),
            encoder: Mutex::new(ResponseEncoder::new(target)),
            queue,
        }
    }

    /// Emits a protocol-compliant terminal error frame if the encoder has not already finished.
    pub fn fail(&self, req: ReqId, err: &ApiError) {
        self.publish(req, |encoder| encoder.fail(err).into_iter());
    }

    fn publish<I>(&self, req: ReqId, encode: impl FnOnce(&mut ResponseEncoder) -> I)
    where
        I: ExactSizeIterator<Item = ResponseFrame>,
    {
        // Serialize queue insertion with sequence assignment. Wake outside both
        // locks because the consumer can synchronously report a terminal error.
        let wake = {
            let mut encoder = self.encoder.lock();
            self.queue
                .enqueue(req, self.generation, encode(&mut encoder))
        };
        if let Some(waker) = wake {
            waker.wake_by_ref();
        }
    }
}

impl ChunkSink for EncodingChunkSink {
    fn send(&self, req: RequestId, events: Vec<StreamEvent>) {
        self.send_counted(req, events, &[]);
    }

    fn send_counted(&self, req: RequestId, events: Vec<StreamEvent>, counts: &[Option<u32>]) {
        self.send_progress(req, events, counts, &[]);
    }

    fn send_progress(
        &self,
        req: RequestId,
        events: Vec<StreamEvent>,
        counts: &[Option<u32>],
        generated: &[u32],
    ) {
        self.publish(ReqId(req), |encoder| {
            encoder
                .push_progress(&events, counts, generated)
                .into_iter()
        });
    }
}

/// The Gateway verifies the source with the Router before acknowledging a pending response.
pub(crate) const SEAL_PENDING_WRITER: keel_link::Method<
    (keel_router::wire::MoveKey, u64),
    Result<WriterSealed, WriterError>,
> = keel_link::Method::new("gateway.elastic.seal_pending_writer", 1);
/// Send on the same normal-priority Link session as the transmitted prefix.
pub const SEAL_WRITER: keel_link::Method<SealWriter, Result<WriterSealed, WriterError>> =
    keel_link::Method::new(handover::SEAL_METHOD, handover::VERSION);
pub const ATTACH_WRITER: keel_link::StreamKind<AttachWriter, ResponseFrame> =
    keel_link::StreamKind::new(handover::ATTACH_STREAM, handover::VERSION);
pub const WRITER_ATTACHED: keel_link::Message<WriterAttached> =
    keel_link::Message::new(handover::ATTACHED_MESSAGE, handover::VERSION);

/// Retain the old StreamTx until the receipt arrives. Losing the session
/// leaves the writer fenced and never produces a replay grant.
pub struct PendingSeal {
    request: SealWriter,
    transmitted: u64,
    provisional: OutputCheckpoint,
    // An attached writer may be removed from the owner map as soon as it
    // stops flushing. Keep its transport alive until the seal is resolved.
    transport: Option<StreamTx<ResponseFrame>>,
}

impl PendingSeal {
    pub fn request(&self) -> SealWriter {
        self.request
    }

    pub fn seal_and_export(self, ack: WriterSealed) -> Result<OutputCheckpoint, CheckpointError> {
        if ack.accepted_seq > self.transmitted {
            return Err(CheckpointError::Invalid);
        }
        self.provisional.confirm(ack)
    }
}

impl EncodingChunkSink {
    /// Call on the queue's sole consumer after stopping engine production.
    /// retained contains a contiguous tail of sent copies (optional), then
    /// every unsent frame already drained by the owner. The queue contributes
    /// the rest. A failed preflight leaves the source runnable.
    pub fn begin_seal(
        self: &Arc<Self>,
        streams: &mut StreamTable,
        owner_epoch: u64,
        factory: [u8; 32],
        transmitted: u64,
        retained: &mut VecDeque<ResponseFrame>,
    ) -> Result<PendingSeal, CheckpointError> {
        let mut encoder = self.encoder.try_lock().ok_or(CheckpointError::Busy)?;
        let live = &*encoder;
        if live.is_finished() {
            return Err(CheckpointError::Terminal);
        }
        let req_id = live.request_id();
        let last_encoded_seq = live.last_encoded_seq();
        if transmitted > last_encoded_seq {
            return Err(CheckpointError::Invalid);
        }
        let req = ReqId(req_id);
        let sink: Arc<dyn ChunkSink> = self.clone();
        let provisional = streams.suspend(req_id, &sink, |stream| {
            // The model owner must apply a published rewind before agreeing
            // on a generation cut. Suspension itself never spends a retry.
            if stream.has_pending_retry() {
                return Err(CheckpointError::Busy);
            }
            let shard = &self.queue.shards[ChunkQueue::shard_index(req)];
            let belongs =
                |(id, generation, _): &QueuedFrame| *id == req && *generation == self.generation;
            let mut remaining = handover::MAX_OUTPUT_BYTES;
            let mut copy = |frame: &ResponseFrame| {
                let cost = frame
                    .payload
                    .len()
                    .saturating_add(std::mem::size_of::<ResponseFrame>());
                remaining = remaining
                    .checked_sub(cost)
                    .ok_or(CheckpointError::TooLarge)?;
                Ok::<_, CheckpointError>(frame.clone())
            };
            let mut replay = retained
                .iter()
                .map(&mut copy)
                .collect::<Result<Vec<_>, _>>()?;
            {
                let queue = shard.lock();
                for f in queue.iter().filter(|f| belongs(f)) {
                    replay.push(copy(&f.2)?);
                }
            }
            let floor = last_encoded_seq
                .checked_sub(replay.len() as u64)
                .filter(|&n| n <= transmitted)
                .ok_or(CheckpointError::Invalid)?;
            let sealed = WriterSealed {
                req_id,
                owner_epoch,
                accepted_seq: floor,
                terminal_accepted: false,
            };
            let saved = OutputCheckpoint::capture(factory, sealed, stream, live, replay)?;
            let mut queue = shard.lock();
            let before = queue.len();
            queue.retain(|f| !belongs(f));
            self.queue.finish_drain_accounting(before - queue.len());
            Ok(saved)
        })?;
        encoder.retire();
        retained.clear();
        Ok(PendingSeal {
            request: SealWriter {
                req_id,
                owner_epoch,
                last_encoded_seq,
            },
            transmitted,
            provisional,
            transport: None,
        })
    }
}

/// Validate before opening ATTACH_WRITER. A prepared stream has no worker
/// or queue publication until the owner receives the matching physical ACK.
pub struct PreparedWriter {
    binding: AttachWriter,
    stream: PreparedStream,
    encoder: ResponseEncoder,
    replay: Vec<ResponseFrame>,
}

impl PreparedWriter {
    /// Use the original factory input for both the identity check and
    /// validator construction. The checkpoint never carries executable tables.
    pub(crate) fn from_cut(
        saved: OutputCheckpoint,
        factory: &dyn crate::StreamOutputFactory,
        model: &str,
        init: &[u8],
        epoch: u64,
        generated: u32,
        accepted: u64,
    ) -> Result<Self, CheckpointError> {
        let saved = saved.restore(handover::factory_digest(model, init))?;
        if saved.stream.positions().2 != generated as usize || saved.sealed.accepted_seq != accepted
        {
            return Err(CheckpointError::Invalid);
        }
        let stream = factory
            .build_stream_for_delivery(
                model,
                init,
                saved.stream.stop_patterns().to_vec(),
                saved.stream.retries_enabled(),
                saved.encoder.is_stream(),
            )
            .map_err(|_| CheckpointError::Incompatible)?;
        Self::prepare(saved, stream, epoch)
    }

    pub fn from_factory(
        saved: OutputCheckpoint,
        factory: &dyn crate::StreamOutputFactory,
        model: &str,
        output_init: &[u8],
        stop: Vec<String>,
        new_owner_epoch: u64,
    ) -> Result<Self, CheckpointError> {
        if output_init.len() > handover::MAX_OUTPUT_BYTES {
            return Err(CheckpointError::TooLarge);
        }
        let saved = saved.restore(handover::factory_digest(model, output_init))?;
        let init = factory
            .build_stream_for_delivery(
                model,
                output_init,
                stop,
                saved.stream.retries_enabled(),
                saved.encoder.is_stream(),
            )
            .map_err(|_| CheckpointError::Incompatible)?;
        Self::prepare(saved, init, new_owner_epoch)
    }

    /// Low-level path for embedders that have already verified the factory
    /// and rebuilt its exact parser, including any compiled validators.
    pub fn restore(
        saved: OutputCheckpoint,
        factory: [u8; 32],
        init: StreamInit,
        new_owner_epoch: u64,
    ) -> Result<Self, CheckpointError> {
        Self::prepare(saved.restore(factory)?, init, new_owner_epoch)
    }

    fn prepare(
        saved: handover::RestoredOutput,
        init: StreamInit,
        new_owner_epoch: u64,
    ) -> Result<Self, CheckpointError> {
        if new_owner_epoch <= saved.sealed.owner_epoch {
            return Err(CheckpointError::Fenced);
        }
        let binding = AttachWriter {
            req_id: saved.sealed.req_id,
            new_owner_epoch,
            expected_sealed_seq: saved.sealed.accepted_seq,
            next_seq: saved
                .sealed
                .accepted_seq
                .checked_add(1)
                .ok_or(CheckpointError::Invalid)?,
        };
        Ok(Self {
            binding,
            stream: saved.stream.prepare(init)?,
            encoder: saved.encoder,
            replay: saved.replay,
        })
    }

    pub fn binding(&self) -> AttachWriter {
        self.binding
    }

    /// Verify the ACK's session at the endpoint before handing it to the owner.
    /// Replay enters the same FIFO as new output, before scheduling the parser.
    pub fn restore_and_attach(
        self,
        ack: WriterAttached,
        tx: &StreamTx<ResponseFrame>,
        streams: &mut StreamTable,
        queue: Arc<ChunkQueue>,
    ) -> Result<(Arc<StreamSlot>, Arc<EncodingChunkSink>), CheckpointError> {
        if !ack.accepted || ack.binding != self.binding || ack.stream_id != tx.id().id {
            return Err(CheckpointError::Fenced);
        }
        let req = self.binding.req_id;
        if streams.get(req).is_some() {
            return Err(CheckpointError::Busy);
        }
        let sink = Arc::new(EncodingChunkSink {
            generation: queue
                .next_generation
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_add(1),
            encoder: Mutex::new(self.encoder),
            queue,
        });
        let wake = sink
            .queue
            .enqueue(ReqId(req), sink.generation, self.replay.into_iter());
        let slot = streams.install(self.stream, sink.clone())?;
        if let Some(waker) = wake {
            waker.wake_by_ref();
        }
        Ok((slot, sink))
    }
}

// Share the loop notification without mixing replacement frames into the
// ordinary drain, which discards frames from unknown generations.
struct AttachedWake(Arc<ChunkQueue>);

impl std::task::Wake for AttachedWake {
    fn wake(self: Arc<Self>) {
        let waker = self.0.waker.lock().clone();
        if let Some(waker) = waker {
            waker.wake_by_ref();
        }
    }
}

/// Owner-loop delivery for ATTACH_WRITER. The caller is the sole consumer
/// of this writer's generation. The same FIFO carries replay and fresh frames.
pub struct AttachedWriter {
    pub slot: Arc<StreamSlot>,
    pub sink: Arc<EncodingChunkSink>,
    tx: Option<StreamTx<ResponseFrame>>,
    binding: AttachWriter,
    sent: u64,
    pending: VecDeque<ResponseFrame>,
    pending_bytes: usize,
    closed: bool,
}

impl AttachedWriter {
    pub fn attach(
        prepared: PreparedWriter,
        ack: WriterAttached,
        tx: StreamTx<ResponseFrame>,
        streams: &mut StreamTable,
        queue: Arc<ChunkQueue>,
    ) -> Result<Self, CheckpointError> {
        let binding = prepared.binding();
        let private = Arc::new(ChunkQueue::new());
        private.set_waker(Some(Waker::from(Arc::new(AttachedWake(queue)))));
        let (slot, sink) = prepared.restore_and_attach(ack, &tx, streams, private)?;
        Ok(Self {
            slot,
            sink,
            tx: Some(tx),
            binding,
            sent: binding.expected_sealed_seq,
            pending: VecDeque::new(),
            pending_bytes: 0,
            closed: false,
        })
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Poll on a loop wake, on Writable, and while this returns true. A full
    /// socket queue with remaining credit does not arm a credit notification.
    pub fn needs_poll(&self) -> bool {
        !self.closed
            && (!self.sink.queue.is_empty()
                || (!self.pending.is_empty() && self.tx.as_ref().is_some_and(|tx| tx.credit() > 0)))
    }

    /// Drive again after a full turn or a Link writable notification.
    /// Credit exhaustion retains the exact frame at the front.
    pub fn flush(
        &mut self,
        max_frames: usize,
        max_bytes: usize,
    ) -> Result<usize, keel_link::Error> {
        if self.closed {
            return Err(keel_link::Error::Closed);
        }
        let result = self.flush_ready(max_frames, max_bytes);
        if result.is_err() {
            self.closed = true;
            self.tx.take();
            self.sink.encoder.lock().retire();
            self.slot.abort();
            self.pending.clear();
            self.pending_bytes = 0;
        }
        result
    }

    fn flush_ready(
        &mut self,
        max_frames: usize,
        max_bytes: usize,
    ) -> Result<usize, keel_link::Error> {
        // A buffered response may not publish another frame until generation ends.
        if self.tx.as_ref().is_none_or(|tx| tx.is_closed()) {
            return Err(keel_link::Error::Closed);
        }
        let queue = &self.sink.queue;
        let req = ReqId(self.binding.req_id);
        if !queue.is_empty() {
            let mut shard = queue.shards[ChunkQueue::shard_index(req)].lock();
            let before = shard.len();
            for _ in 0..before {
                let (id, generation, frame) = shard.pop_front().unwrap();
                if id == req && generation == self.sink.generation {
                    self.pending_bytes = self.pending_bytes.saturating_add(frame.payload.len());
                    self.pending.push_back(frame);
                } else {
                    shard.push_back((id, generation, frame));
                }
            }
            queue.finish_drain_accounting(before - shard.len());
        }
        let mut count = 0;
        while count < FRAME_LIMIT
            && let Some(frame) = self.pending.pop_front()
        {
            if self.sent.checked_add(1) != Some(frame.seq) {
                return Err(keel_link::Error::Codec);
            }
            let len = frame.payload.len();
            let terminal = frame.is_final;
            if let Some(blocked) = self.tx.as_mut().unwrap().try_send(frame)? {
                self.pending.push_front(blocked);
                break;
            }
            self.pending_bytes -= len;
            self.sent += 1;
            count += 1;
            if terminal {
                self.closed = true;
                match self.tx.take().unwrap().end() {
                    Ok(()) | Err(keel_link::Error::Closed) => {}
                    Err(err) => return Err(err),
                }
                break;
            }
        }
        if self.pending.len() > max_frames || self.pending_bytes > max_bytes {
            return Err(keel_link::Error::TooLarge);
        }
        Ok(count)
    }

    pub fn begin_seal(
        &mut self,
        streams: &mut StreamTable,
        factory: [u8; 32],
    ) -> Result<PendingSeal, CheckpointError> {
        if self.closed {
            return Err(CheckpointError::Fenced);
        }
        let mut seal = self.sink.begin_seal(
            streams,
            self.binding.new_owner_epoch,
            factory,
            self.sent,
            &mut self.pending,
        )?;
        seal.transport = self.tx.take();
        self.closed = true;
        self.pending_bytes = 0;
        Ok(seal)
    }
}

/// Sink used for `prefill_only` requests, which emit their first token via `Notice::Handoff`
/// rather than streaming response chunks.
#[derive(Default)]
pub(crate) struct NoopOutput;

impl Output for NoopOutput {
    fn append(&self, _epoch: u32, _tokens: &[u32]) -> bool {
        true
    }

    fn finish(&self, _epoch: u32, _reason: FinishReason) -> bool {
        true
    }
}

/// A blocked interval starts when Link refuses a complete item. Retries
/// on successive polls belong to that same interval.
#[derive(Default)]
pub(crate) struct Delivery {
    blocked: Option<Instant>,
    reported: Option<Instant>,
    blocked_for: Duration,
    peak_bytes: usize,
    peak_frames: usize,
    sent_bytes: u64,
    pub(crate) sent_frames: u64,
}

impl Delivery {
    fn update(&mut self, now: Instant, pending: bool) {
        if pending {
            self.blocked.get_or_insert(now);
        } else if let Some(start) = self.blocked.take() {
            self.blocked_for += now.saturating_duration_since(start);
        }
    }
}

/// Per-request outbound `RESPONSE_STREAM` state managed by `NodeMaster`.
pub(crate) struct OutboundStream {
    pub factory: Option<(String, Vec<u8>)>,
    pub delivery: Delivery,
    pub req_id: ReqId,
    pub replica_id: ReplicaId,
    pub ingress: IngressReturn,
    pub encoder: Arc<EncodingChunkSink>,
    pub tx: Option<StreamTx<EncodedChunk>>,
    pub pending_frames: VecDeque<ResponseFrame>,
    pub pending_bytes: usize,
    pub open_deadline: Option<Instant>,
    pub closed: bool,
}

impl OutboundStream {
    pub fn note_delivery(&mut self, now: Instant, error: Option<&'static str>) {
        self.delivery
            .update(now, !self.pending_frames.is_empty() && error.is_none());
        if !keel_observability::enabled() {
            return;
        }
        if error.is_none() && !self.closed {
            if self.pending_frames.is_empty() && self.delivery.reported.is_none() {
                return;
            }
            if !self.pending_frames.is_empty()
                && self.delivery.reported.is_some_and(|last| {
                    now.saturating_duration_since(last) < Duration::from_secs(2)
                })
            {
                return;
            }
            self.delivery.reported = (!self.pending_frames.is_empty()).then_some(now);
        }
        let event = keel_observability::Event::new("node", "node.response_transport")
            .req(self.req_id.0)
            .num("replica", self.replica_id.0.into())
            .num("pending_output_bytes", self.pending_bytes as u64)
            .num("sent_frames", self.delivery.sent_frames)
            .num("sent_bytes", self.delivery.sent_bytes)
            .num("peak_pending_bytes", self.delivery.peak_bytes as u64)
            .num("peak_pending_frames", self.delivery.peak_frames as u64)
            .duration("backpressure_us", self.delivery.blocked_for);
        if let Some(code) = error {
            event
                .label("error_stage", "response_transport")
                .label("error_code", code)
                .warn()
                .emit();
        } else {
            event
                .label(
                    "outcome",
                    if self.closed {
                        "sent"
                    } else if self.pending_frames.is_empty() {
                        "resumed"
                    } else {
                        "blocked"
                    },
                )
                .emit();
        }
    }

    pub fn push_frame(&mut self, frame: ResponseFrame) {
        self.pending_bytes = self.pending_bytes.saturating_add(frame.payload.len());
        self.pending_frames.push_back(frame);
        self.delivery.peak_bytes = self.delivery.peak_bytes.max(self.pending_bytes);
        self.delivery.peak_frames = self.delivery.peak_frames.max(self.pending_frames.len());
    }

    /// Keep the front frame and its byte charge until Link accepts the entire item.
    pub fn flush_pending(&mut self) -> Result<usize, keel_link::Error> {
        let Some(tx) = self.tx.as_mut() else {
            return Ok(0);
        };
        let mut sent = 0;
        while sent < FRAME_LIMIT
            && let Some(frame) = self.pending_frames.front_mut()
        {
            let len = frame.payload.len();
            let chunk = EncodedChunk {
                seq: frame.seq,
                payload: std::mem::take(&mut frame.payload),
                is_final: frame.is_final,
                output_tokens: frame.output_tokens,
                generated_tokens: frame.generated_tokens,
                failed: frame.failed,
            };
            if let Some(pending) = tx.try_send(chunk)? {
                frame.payload = pending.payload;
                break;
            }
            self.pending_bytes -= len;
            self.delivery.sent_bytes = self.delivery.sent_bytes.saturating_add(len as u64);
            self.delivery.sent_frames += 1;
            sent += 1;
            let finished = frame.is_final;
            self.pending_frames.pop_front();
            if finished {
                self.closed = true;
                // The gateway retires its receiver on the final item and can
                // close it before the redundant transport end reaches the link.
                match self.tx.take().unwrap().end() {
                    Ok(()) | Err(keel_link::Error::Closed) => {}
                    Err(err) => return Err(err),
                }
                break;
            }
        }
        Ok(sent)
    }

    pub fn exceeds_backpressure(&self, max_frames: usize, max_bytes: usize) -> bool {
        self.pending_frames.len() > max_frames || self.pending_bytes > max_bytes
    }
}

/// Completed output of an asynchronous `StreamOutputFactory::build_stream` call.
pub(crate) struct BuiltDecodeStream {
    pub factory: Option<(String, Vec<u8>)>,
    pub req_id: ReqId,
    pub cancelled: Arc<AtomicBool>,
    pub result: Result<StreamInit, String>,
}

#[derive(Default)]
struct ReadyStreamState {
    ready: VecDeque<BuiltDecodeStream>,
    waker: Option<Arc<Waker>>,
}

/// Lock-guarded queue transferring completed [`BuiltDecodeStream`] builds from
/// `keel-multithread` workers back to `NodeMaster`'s single-threaded poll loop.
#[derive(Default)]
pub(crate) struct ReadyStreamQueue {
    inner: Mutex<ReadyStreamState>,
}

impl ReadyStreamQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Installs or clears the loop waker notified whenever a worker finishes building a stream.
    pub fn set_waker(&self, waker: Option<Waker>) {
        let waker = waker.map(Arc::new);
        let (previous, ready) = {
            let mut state = self.inner.lock();
            let previous = std::mem::replace(&mut state.waker, waker.clone());
            (previous, !state.ready.is_empty())
        };
        drop(previous);
        if ready && let Some(w) = waker {
            w.wake_by_ref();
        }
    }

    /// Enqueues a built stream result and wakes the owning loop on empty -> non-empty transition.
    pub fn push(&self, item: BuiltDecodeStream) {
        let waker = {
            let mut state = self.inner.lock();
            let was_empty = state.ready.is_empty();
            state.ready.push_back(item);
            if was_empty { state.waker.clone() } else { None }
        };
        if let Some(w) = waker {
            w.wake_by_ref();
        }
    }

    /// Drains all completed stream builds in FIFO order.
    pub fn drain(&self) -> Vec<BuiltDecodeStream> {
        let mut state = self.inner.lock();
        state.ready.drain(..).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.lock().ready.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_protocol::Surface;
    use keel_render::OutputEvent;
    use std::sync::Weak;
    use std::task::Wake;

    #[test]
    fn replacing_a_waker_allows_reentrant_cleanup() {
        struct CheckLocks(Arc<ChunkQueue>, Arc<ReadyStreamQueue>);
        impl Wake for CheckLocks {
            fn wake(self: Arc<Self>) {}
        }
        impl Drop for CheckLocks {
            fn drop(&mut self) {
                assert!(self.0.waker.try_lock().is_some());
                assert!(self.0.shards.iter().all(|s| s.try_lock().is_some()));
                assert!(self.1.inner.try_lock().is_some());
            }
        }
        let frames = Arc::new(ChunkQueue::new());
        let ready = Arc::new(ReadyStreamQueue::new());
        let waker = || Waker::from(Arc::new(CheckLocks(frames.clone(), ready.clone())));
        frames.set_waker(Some(waker()));
        ready.set_waker(Some(waker()));
        frames.set_waker(None);
        ready.set_waker(None);
    }

    struct FailOnWake(Weak<EncodingChunkSink>);

    impl Wake for FailOnWake {
        fn wake(self: Arc<Self>) {
            self.0.upgrade().unwrap().fail(
                ReqId(42),
                &ApiError::unavailable("replica_dead", "replica unavailable"),
            );
        }
    }

    fn test_sink(queue: &Arc<ChunkQueue>) -> Arc<EncodingChunkSink> {
        let target = ResponseTarget {
            req_id: 42,
            model: "test".into(),
            envelope: keel_protocol::convert(
                Surface::Chat,
                br#"{"messages":[{"content":"q"}]}"#,
                &[],
            )
            .unwrap()
            .envelope,
            stream: true,
            include_usage: false,
            prompt_usage: Default::default(),
            created_at: Some(1),
        };
        Arc::new(EncodingChunkSink::new(target, queue.clone()))
    }

    #[test]
    fn second_cut_keeps_transport_until_receipt_and_replays_private_fifo() {
        use keel_link::{Incoming, Link, LinkConfig};
        use keel_multithread::{LaneConfig, Pool, PoolConfig};
        use keel_tokenize::{TokenRole, Tokenizer};

        let link = Link::new(LinkConfig {
            name: "second-cut".into(),
            ..Default::default()
        })
        .unwrap();
        let node = link.endpoint("node", Default::default()).unwrap();
        let mut gw = link.endpoint("gateway", Default::default()).unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("output")],
            ..Default::default()
        })
        .unwrap();
        let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
        let tok = Tokenizer::from_json(&keel_tokenize::mock_tokenizer(&[]).to_string()).unwrap();
        let init = || StreamInit {
            parser: Box::new(keel_render::TextOutput::new(Vec::new())),
            detokenizer: tok.detokenizer(|_| TokenRole::Text).unwrap(),
            stop: Vec::new(),
        };
        let queue = Arc::new(ChunkQueue::new());
        let sink = test_sink(&queue);
        table.admit(42, init(), Default::default(), sink.clone());
        sink.send(
            42,
            vec![StreamEvent::Output(OutputEvent::Content("first".into()))],
        );
        let factory = handover::factory_digest("test", b"round-trip");
        let first = sink
            .begin_seal(&mut table, 1, factory, 0, &mut VecDeque::new())
            .unwrap();
        let receipt = WriterSealed {
            req_id: 42,
            owner_epoch: 1,
            accepted_seq: 0,
            terminal_accepted: false,
        };
        let saved = first.seal_and_export(receipt).unwrap();
        let prepared = PreparedWriter::restore(saved, factory, init(), 2).unwrap();
        let binding = prepared.binding();
        let tx = node
            .open_stream(gw.addr(), &ATTACH_WRITER, binding, Default::default())
            .unwrap();
        let Some(Incoming::StreamOpen(_rx)) = gw.poll() else {
            panic!("open")
        };
        let ack = WriterAttached {
            binding,
            stream_id: tx.id().id,
            accepted: true,
        };
        let mut writer =
            AttachedWriter::attach(prepared, ack, tx, &mut table, queue.clone()).unwrap();
        writer.sink.send(
            42,
            vec![StreamEvent::Output(OutputEvent::Content("second".into()))],
        );
        assert!(queue.drain().is_empty());
        assert!(writer.needs_poll());
        let second = writer.begin_seal(&mut table, factory).unwrap();
        drop(writer);
        assert!(gw.poll().is_none());
        let saved = second
            .seal_and_export(WriterSealed {
                owner_epoch: 2,
                ..receipt
            })
            .unwrap();
        assert!(matches!(gw.poll(), Some(Incoming::StreamEnd { .. })));
        let replay = saved.restore(factory).unwrap().replay;
        assert_eq!(replay.iter().map(|f| f.seq).collect::<Vec<_>>(), [1, 2]);
        assert!(String::from_utf8_lossy(&replay[0].payload).contains("first"));
        assert!(String::from_utf8_lossy(&replay[1].payload).contains("second"));
    }

    #[test]
    fn sealed_suffix_precedes_new_frames_on_all_surfaces() {
        use keel_link::{Link, LinkConfig, StreamOpts};
        use keel_multithread::{LaneConfig, Pool, PoolConfig};
        use keel_render::{ToolIdentity, Usage};
        use keel_tokenize::{TokenRole, Tokenizer};

        let link = Link::new(LinkConfig {
            name: "bridge".into(),
            ..Default::default()
        })
        .unwrap();
        let from = link.endpoint("target", Default::default()).unwrap();
        let to = link.endpoint("ingress", Default::default()).unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("output")],
            ..Default::default()
        })
        .unwrap();
        let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
        let tok = Tokenizer::from_json(&keel_tokenize::mock_tokenizer(&[]).to_string()).unwrap();
        let init = || StreamInit {
            parser: Box::new(keel_render::TextOutput::new(Vec::new())),
            detokenizer: tok.detokenizer(|_| TokenRole::Text).unwrap(),
            stop: vec!["STOP".into()],
        };
        let factory = handover::factory_digest("test", b"fixture");
        let before = vec![
            StreamEvent::Output(OutputEvent::Reasoning("thought".into())),
            StreamEvent::Output(OutputEvent::Content("hello".into())),
            StreamEvent::Output(OutputEvent::ToolCallStart {
                index: 7,
                tool: ToolIdentity {
                    kind: keel_protocol::ToolType::Function,
                    name: "ping".into(),
                    namespace: None,
                },
            }),
            StreamEvent::Output(OutputEvent::ToolCallDelta {
                index: 7,
                delta: "{".into(),
            }),
        ];
        let after = vec![
            StreamEvent::Output(OutputEvent::ToolCallDelta {
                index: 7,
                delta: "}".into(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallEnd { index: 7 }),
            StreamEvent::Usage(Usage {
                completion_tokens: 11,
                reasoning_tokens: 3,
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ];
        for surface in [Surface::Chat, Surface::Messages, Surface::Responses] {
            for stream in [true, false] {
                let target = ResponseTarget {
                    req_id: 42,
                    envelope: keel_protocol::Envelope {
                        surface,
                        anthropic_version: None,
                        anthropic_beta: None,
                        include: None,
                        reasoning_summary: None,
                        reasoning_exclude: None,
                        thinking_display: None,
                        context_window_capped: false,
                    },
                    stream,
                    model: "test".into(),
                    include_usage: true,
                    prompt_usage: Default::default(),
                    created_at: Some(1_700_000_123),
                };
                let mut baseline = ResponseEncoder::new(target.clone());
                let mut expected = baseline.push(&before);
                expected.extend(baseline.push(&after));
                let queue = Arc::new(ChunkQueue::new());
                let sink = Arc::new(EncodingChunkSink::new(target, queue.clone()));
                let old = table.admit(42, init(), Default::default(), sink.clone());
                sink.send(42, before[..2].to_vec());
                let mut retained: VecDeque<_> = queue.drain().into_iter().map(|(_, f)| f).collect();
                let transmitted = retained.len() as u64;
                let accepted_seq = transmitted.min(1);
                let mut actual = retained
                    .iter()
                    .take(accepted_seq as usize)
                    .cloned()
                    .collect::<Vec<_>>();
                sink.send(42, before[2..].to_vec());
                let pending = sink
                    .begin_seal(&mut table, 3, factory, transmitted, &mut retained)
                    .unwrap();
                assert!(retained.is_empty());
                assert!(!old.append(0, &[1]));
                sink.fail(ReqId(42), &ApiError::internal("late", "old owner"));
                assert!(queue.is_empty());
                let saved = pending
                    .seal_and_export(WriterSealed {
                        req_id: 42,
                        owner_epoch: 3,
                        accepted_seq,
                        terminal_accepted: false,
                    })
                    .unwrap();
                let bytes = saved.to_bytes().unwrap();
                let mut corrupt = bytes.clone();
                let pos = corrupt
                    .windows(11)
                    .position(|s| s == b"keel.output")
                    .unwrap();
                corrupt[pos] = b'x';
                assert!(OutputCheckpoint::from_bytes(&corrupt).is_err());
                assert!(saved.clone().restore([0; 32]).is_err());
                let saved = OutputCheckpoint::from_bytes(&bytes).unwrap();
                let prepared = PreparedWriter::restore(saved, factory, init(), 4).unwrap();
                let binding = prepared.binding();
                assert_eq!(binding.next_seq, accepted_seq + 1);
                let tx = from
                    .open_stream(to.addr(), &ATTACH_WRITER, binding, StreamOpts::default())
                    .unwrap();
                let ack = WriterAttached {
                    binding,
                    stream_id: tx.id().id,
                    accepted: true,
                };
                let (slot, new) = prepared
                    .restore_and_attach(ack, &tx, &mut table, queue.clone())
                    .unwrap();
                assert_eq!(slot.epoch(), 0);
                new.send(42, after.clone());
                actual.extend(queue.drain().into_iter().map(|(_, f)| f));
                assert_eq!(actual, expected);
                assert_eq!(actual.iter().filter(|f| f.is_final).count(), 1);
                table.retire(42);
            }
        }
    }

    #[test]
    fn delivery_pressure_charges_each_blocked_interval_once() {
        let mut d = Delivery::default();
        let t = Instant::now();
        for (ms, pending) in [
            (0, true),
            (1, true),
            (3, false),
            (7, false),
            (9, true),
            (13, false),
        ] {
            d.update(t + Duration::from_millis(ms), pending);
        }
        assert_eq!(d.blocked_for, Duration::from_millis(7));
        assert!(d.blocked.is_none());
    }

    #[test]
    fn reused_id_discards_queued_and_late_frames_from_previous_encoder() {
        let queue = Arc::new(ChunkQueue::new());
        let old = test_sink(&queue);
        old.send(
            42,
            vec![StreamEvent::Output(OutputEvent::Content("stale".into()))],
        );
        let current = test_sink(&queue);
        let mut streams = HashMap::from([(
            ReqId(42),
            OutboundStream {
                factory: None,
                delivery: Default::default(),
                req_id: ReqId(42),
                replica_id: ReplicaId(1),
                ingress: IngressReturn {
                    proc_name: "gateway".into(),
                    ep_id: 1,
                    link_addr: None,
                },
                encoder: current.clone(),
                tx: None,
                pending_frames: VecDeque::new(),
                pending_bytes: 0,
                open_deadline: None,
                closed: false,
            },
        )]);
        current.send(
            42,
            vec![StreamEvent::Output(OutputEvent::Content("fresh".into()))],
        );
        old.fail(ReqId(42), &ApiError::unavailable("old", "late failure"));
        let mut dirty = DirtyStreams::default();
        queue.drain_into(&mut streams, &mut dirty);
        assert!(dirty.queued.contains(&ReqId(42)));
        let stream = &streams[&ReqId(42)];
        assert_eq!(stream.pending_frames.len(), 1);
        let first = &stream.pending_frames[0];
        assert!(first.head.is_some() && !first.is_final);
        assert!(String::from_utf8_lossy(&first.payload).contains("fresh"));
        assert_eq!(stream.pending_bytes, first.payload.len());
    }

    #[test]
    fn terminal_error_cannot_overtake_frames_in_a_batch() {
        let queue = Arc::new(ChunkQueue::new());
        let sink = test_sink(&queue);
        queue.set_waker(Some(Arc::new(FailOnWake(Arc::downgrade(&sink))).into()));
        sink.send_counted(
            42,
            vec![
                StreamEvent::Output(OutputEvent::Reasoning("step".into())),
                StreamEvent::Output(OutputEvent::Content("answer".into())),
            ],
            &[Some(3), Some(2)],
        );
        let frames = queue.drain();
        assert_eq!(frames[0].1.output_tokens, Some(3));
        assert_eq!(frames[1].1.output_tokens, Some(2));
        assert!(frames[2].1.failed);
        assert_eq!(
            frames
                .iter()
                .map(|(_, f)| (f.seq, f.head.is_some(), f.is_final))
                .collect::<Vec<_>>(),
            [(1, true, false), (2, false, false), (3, false, true)]
        );
    }

    #[test]
    fn chunk_queue_wakes_only_on_empty_to_nonempty_transition() {
        struct CountWaker(std::sync::atomic::AtomicUsize);
        impl Wake for CountWaker {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let queue = Arc::new(ChunkQueue::new());
        let counter = Arc::new(CountWaker(std::sync::atomic::AtomicUsize::new(0)));
        queue.set_waker(Some(counter.clone().into()));

        let sink = test_sink(&queue);
        for i in 0..64 {
            sink.send(
                42,
                vec![StreamEvent::Output(OutputEvent::Content(format!("tok{i}")))],
            );
        }
        assert_eq!(
            counter.0.load(Ordering::Relaxed),
            1,
            "ChunkQueue must only wake on empty->non-empty transition"
        );

        let drained = queue.drain();
        assert_eq!(drained.len(), 64);
        sink.send(
            42,
            vec![StreamEvent::Output(OutputEvent::Content("next".into()))],
        );
        assert_eq!(counter.0.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn frame_intake_bounds_each_pass_and_preserves_remaining_order() {
        let queue = Arc::new(ChunkQueue::new());
        let sink = test_sink(&queue);
        for i in 0..INGEST_LIMIT + 3 {
            sink.send(
                42,
                vec![StreamEvent::Output(OutputEvent::Content(format!("tok{i}")))],
            );
        }
        queue.drain_into(&mut HashMap::new(), &mut DirtyStreams::default());
        let frames = queue.drain();
        assert_eq!(frames.len(), 3);
        assert!(
            frames
                .windows(2)
                .all(|pair| pair[0].1.seq + 1 == pair[1].1.seq)
        );
    }

    #[test]
    fn credit_return_during_a_sweep_revisits_earlier_writers() {
        let mut dirty = DirtyStreams::default();
        for id in 0..=STREAM_LIMIT {
            dirty.mark(ReqId(id as u64));
        }
        for id in dirty.turn() {
            dirty.requeue(id, false);
        }
        dirty.rearm();
        assert!(dirty.turn().any(|id| id == ReqId(0)));
    }

    #[test]
    fn blocked_streams_rotate_once_then_sleep_until_more_work() {
        let mut dirty = DirtyStreams::default();
        for id in 0..259 {
            dirty.mark(ReqId(id));
            dirty.mark(ReqId(id));
        }
        let mut seen = Vec::new();
        loop {
            let turn: Vec<_> = dirty.turn().collect();
            assert!(turn.len() <= STREAM_LIMIT);
            for id in turn {
                seen.push(id);
                dirty.requeue(id, false);
            }
            if !dirty.more() {
                break;
            }
        }
        assert_eq!(seen, (0..259).map(ReqId).collect::<Vec<_>>());
        for id in dirty.turn() {
            dirty.requeue(id, true);
        }
        assert!(dirty.more());
        assert_eq!(dirty.turn().next(), Some(ReqId(STREAM_LIMIT as u64)));
    }

    #[test]
    fn concurrent_sweeps_account_for_every_published_frame() {
        let queue = Arc::new(ChunkQueue::new());
        let start = Arc::new(std::sync::Barrier::new(5));
        let writers: Vec<_> = (0..4)
            .map(|id| {
                let q = queue.clone();
                let gate = start.clone();
                std::thread::spawn(move || {
                    let sink = test_sink(&q);
                    gate.wait();
                    for _ in 0..1024 {
                        sink.send(
                            id,
                            vec![StreamEvent::Output(OutputEvent::Content("a".into()))],
                        );
                    }
                })
            })
            .collect();
        start.wait();
        let mut total = 0;
        while writers.iter().any(|w| !w.is_finished()) {
            total += queue.drain().len();
            assert!(queue.pending.load(Ordering::Acquire) <= 4096);
            std::thread::yield_now();
        }
        for writer in writers {
            writer.join().unwrap();
        }
        assert_eq!(total + queue.drain().len(), 4096);
        assert!(queue.is_empty());
    }

    #[test]
    fn sharded_chunk_queue_preserves_per_req_order_under_concurrent_producers() {
        let queue = Arc::new(ChunkQueue::new());
        let threads: Vec<_> = (0..8u64)
            .map(|tid| {
                let q = queue.clone();
                std::thread::spawn(move || {
                    let req = ReqId(100 + tid);
                    let sink = test_sink(&q);
                    for i in 0..32 {
                        sink.send(
                            req.0,
                            vec![StreamEvent::Output(OutputEvent::Content(format!(
                                "t{tid}-{i}"
                            )))],
                        );
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert!(!queue.is_empty());
        let drained = queue.drain();
        assert!(queue.is_empty());
        assert_eq!(drained.len(), 8 * 32);
        let mut last_seq: HashMap<ReqId, u64> = HashMap::new();
        for (req, frame) in drained {
            if let Some(prev) = last_seq.insert(req, frame.seq) {
                assert_eq!(prev + 1, frame.seq, "per-request FIFO violated for {req:?}");
            }
        }
        assert_eq!(last_seq.len(), 8);
    }
}
