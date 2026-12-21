//! The node owns staging independently of the engine process. An import
//! receipt is also the reader fence for the exported host or device ranges.
use super::*;
use crate::stream_bridge::{
    ATTACH_WRITER, AttachedWriter, PendingSeal, PreparedWriter, SEAL_WRITER,
};
use keel_engine::{Admission, CutRequest, ResourceGrant, SlotRequest};
use keel_engine_protocol::{ExecutionRole, sha256};
use keel_response::handover::{OutputCheckpoint, WriterAttached, WriterSealed, factory_digest};
use keel_router::wire::{
    DirectPages, FreezeMoveDone, FreezeMoveReq, ImportMoveDone, ImportMoveReq, MoveCommand,
    MoveKey, MovePayload, MoveReceipt,
};
use keel_transport::RemoteRegion;
use keel_transport::{Batch, HostOpts, Loc, Op, Region, RegionDesc, RegionRef, Ticket, Transfer};
use std::sync::mpsc::{Receiver, TryRecvError};

struct PublicationFence(Arc<StreamSlot>);

impl keel_engine::OutputFence for PublicationFence {
    fn poll_sealed(
        &self,
        attempt: keel_engine_protocol::AttemptId,
        generated: u32,
    ) -> Result<Option<keel_engine_protocol::elastic::Output>, keel_engine::RejectReason> {
        let epoch = attempt.output_epoch;
        match self.0.hold_output(epoch, generated) {
            Ok(committed) => Ok(Some(keel_engine_protocol::elastic::Output {
                epoch,
                retained: generated,
                committed,
                sealed: true,
                requires_attach: true,
                ..Default::default()
            })),
            Err(keel_render::CheckpointError::Busy) => Ok(None),
            Err(_) => Err(keel_engine::RejectReason::Invalid),
        }
    }

    fn thaw(&self, attempt: keel_engine_protocol::AttemptId) {
        self.0.thaw_output(attempt.output_epoch);
    }
}

#[derive(Default)]
struct CancelFence(Option<Instant>);

impl CancelFence {
    fn expired(&mut self, now: Instant, grace: Duration) -> bool {
        now.saturating_duration_since(*self.0.get_or_insert(now)) >= grace
    }
}

// The spare has never been exported or read by a peer. Published memory
// is never recycled into this cache, even after a successful migration.
const SPARE_BYTES: u64 = 256 << 20;

enum Staged {
    Allocated(Region),
    Packed(Region, Box<FreezeMoveDone>),
    Unpacked(Box<MovePayload>),
}

// Only a live owner can consume a completed job. Dropping the handle never
// publishes a stale receipt and the worker owns its private backing until exit.
fn poll_job<T>(task: &mut Task<Option<T>>, wake: Option<&Waker>) -> std::task::Poll<Option<T>> {
    use std::task::Context;
    std::pin::Pin::new(task)
        .poll(&mut Context::from_waker(wake.unwrap_or(Waker::noop())))
        .map(|result| result.ok().flatten())
}

struct Source {
    fence: CancelFence,
    cut: CutRequest,
    request: FreezeMoveReq,
    charged_bytes: u64,
    freezing: bool,
    backing: Option<Region>,
    payload: Option<MovePayload>,
    staging: Option<Task<Option<Staged>>>,
    seal: Option<(CallId, PendingSeal)>,
    old: Option<OutboundStream>,
    receipt: Option<FreezeMoveDone>,
    storage: Option<Region>,
    ticket: Option<Ticket>,
    host_bytes: u64,
    payload_budget: u64,
    sealed: bool,
    thaw: bool,
    retire: bool,
    cancel: bool,
}

struct ResolvedMove {
    request: ImportMoveReq,
    remote: RemoteRegion,
    direct: HashMap<(KindId, u32), (usize, RemoteRegion)>,
    storage: Region,
}

struct Resolving {
    _interest: Arc<()>,
    result: Receiver<Option<ResolvedMove>>,
    deadline: Instant,
}

// The engine owns a short, nonblocking submission barrier. A move may
// span several such windows, but cannot refresh its phase deadline.
#[derive(Default)]
struct CutWait {
    since: Option<Instant>,
    retry_at: Option<Instant>,
}

impl CutWait {
    fn retry(&mut self, now: Instant) {
        self.retry_at = Some(now + Duration::from_millis(2));
    }

    fn expired(&mut self, now: Instant, limit: Duration) -> bool {
        now.saturating_duration_since(*self.since.get_or_insert(now)) >= limit
    }
}

struct VerifiedMove {
    image: MovePayload,
    writer: Option<Box<PreparedWriter>>,
}

// A Gateway receipt reserves the physical channel. It must not start a
// parser while the device can still return Busy or reject the activation.
struct ConfirmedWriter {
    prepared: Box<PreparedWriter>,
    ack: WriterAttached,
    tx: keel_link::StreamTx<keel_response::ResponseFrame>,
}

struct Import {
    fence: CancelFence,
    request: ImportMoveReq,
    transfer: Option<(Ticket, Region)>,
    verifying: Option<Task<Option<VerifiedMove>>>,
    verified: Option<Box<MovePayload>>,
    confirmed: Option<ConfirmedWriter>,
    window: CutWait,
    prepared: Option<Box<PreparedWriter>>,
    deferred: Option<Arc<DeferredDecodeOutput>>,
    tx: Option<keel_link::StreamTx<keel_response::ResponseFrame>>,
    usage: Option<Box<OutputPrefix>>,
    factory: Option<(String, Vec<u8>)>,
    ready: bool,
    reported: bool,
    activation: bool,
    abort: bool,
}

struct LiveWriter {
    key: MoveKey,
    writer: AttachedWriter,
    ingress: IngressReturn,
    model: String,
    init: Vec<u8>,
}

#[derive(Default)]
pub(super) struct Transfers {
    spare: Option<Task<Option<Staged>>>,
    warm: bool,
    sources: HashMap<MoveKey, Source>,
    imports: HashMap<MoveKey, Import>,
    resolving: HashMap<MoveKey, Resolving>,
    last_import: u64,
    windows: HashSet<ReplicaId>,
    pub(super) seals: HashMap<CallId, MoveKey>,
    attaching: HashMap<keel_link::StreamId, MoveKey>,
    writers: HashMap<ReqId, LiveWriter>,
    advancing: HashMap<MoveKey, (u64, [u8; 32])>,
    history: VecDeque<MoveReceipt>,
    reserved: u64,
}

impl Transfers {
    pub(super) fn prewarm(&mut self, fabric: &Arc<Fabric>, pool: &Pool, lane: &Lane) {
        self.warm = true;
        if self.spare.is_none() {
            self.spare = Some(Self::allocate(fabric, pool, lane, SPARE_BYTES));
        }
    }

    fn allocate(
        fabric: &Arc<Fabric>,
        pool: &Pool,
        lane: &Lane,
        bytes: u64,
    ) -> Task<Option<Staged>> {
        let fabric = fabric.clone();
        pool.group(lane)
            .spawn(move || host(&fabric, bytes).map(Staged::Allocated))
    }

    pub(super) fn discard_resolvers(&mut self) {
        // Only the node loop can submit DMA. Dropping these receivers revokes
        // that permission without changing any active reader or writer fence.
        self.resolving.clear();
        for source in self.sources.values_mut() {
            if source.staging.is_some() {
                source.retire = true;
            }
        }
        for import in self.imports.values_mut() {
            if import.verifying.is_some() || import.verified.is_some() {
                import.abort = true;
            }
        }
    }

    // These CPU-only jobs have neither published their result nor acquired
    // an engine slot. Keep their resources charged until the task exits.
    pub(super) fn needs_reader_fence(&self) -> bool {
        self.sources
            .values()
            .any(|s| !s.retire || s.staging.is_none() || s.ticket.is_some() || s.receipt.is_some())
            || self.imports.values().any(|i| {
                !i.abort
                    || i.ready
                    || i.transfer.is_some()
                    || (i.verifying.is_none() && i.verified.is_none())
            })
            || !self.writers.is_empty()
            || !self.advancing.is_empty()
            || !self.resolving.is_empty()
    }

    // Checkpoint copies bypass KvMover. The owner must consume completion
    // and inspect quarantine before recovery can return the workspace.
    pub(super) fn dma_pending(&self, rid: ReplicaId) -> bool {
        self.sources
            .iter()
            .any(|(k, s)| k.replica == rid && s.ticket.is_some())
            || self
                .imports
                .iter()
                .any(|(k, i)| k.replica == rid && i.transfer.is_some())
    }

    pub(super) fn activation_pending(&self, rid: ReplicaId) -> bool {
        self.resolving
            .keys()
            .chain(self.imports.keys())
            .chain(self.advancing.keys())
            .any(|key| key.replica == rid)
    }

    pub(super) fn idle(&self) -> bool {
        self.sources.is_empty()
            && self.imports.is_empty()
            && self.resolving.is_empty()
            && self.writers.is_empty()
            && self.advancing.is_empty()
    }

    pub(super) fn deadline(&self) -> Option<Instant> {
        (!self.idle()).then(|| Instant::now() + Duration::from_millis(2))
    }

    fn release(&mut self, key: MoveKey) {
        if let Some(s) = self.sources.remove(&key) {
            self.reserved -= s.charged_bytes;
            if let Some((call, _)) = s.seal {
                self.seals.remove(&call);
            }
        }
    }
}

fn host(fabric: &Fabric, bytes: u64) -> Option<Region> {
    fabric
        .alloc_host(
            bytes,
            HostOpts {
                lock: false,
                ..Default::default()
            },
        )
        .ok()
}

fn submit(fabric: &Fabric, transfers: Vec<Transfer>) -> Option<Ticket> {
    fabric
        .try_submit(
            Batch::new(vec![Op::moves(transfers)]),
            keel_transport::SubmitOpts {
                priority: Priority::Expedited,
                ..Default::default()
            },
        )
        .ok()
}

fn valid_ranks(ranks: &[RankPlace], spec: &keel_engine_protocol::KvKindSpec, high: u32) -> bool {
    !ranks.is_empty()
        && ranks.len() == spec.ranks.len()
        && ranks.windows(2).all(|pair| pair[0].rank < pair[1].rank)
        && ranks.iter().all(|rank| {
            let RegionRef::Local(region) = &rank.region else {
                return false;
            };
            spec.ranks.iter().any(|declared| {
                declared.rank == rank.rank
                    && declared.parts.iter().map(|part| part.len).eq(rank
                        .geometry
                        .parts()
                        .iter()
                        .map(|part| part.len))
            }) && rank.geometry.extent(region.len(), high).is_ok()
        })
}

fn source_geometry(
    d: &DirectPages,
    dst: &keel_pages::Geometry,
    len: u64,
) -> Option<keel_pages::Geometry> {
    let high = d.indices.iter().max()?.checked_add(1)?;
    let geometry = keel_pages::Geometry::new(
        d.parts
            .iter()
            .map(|p| Part {
                base: p.base,
                stride: p.stride,
                len: p.len,
            })
            .collect(),
    );
    if !geometry.compatible(dst) || geometry.extent(len, high).is_err() {
        return None;
    }
    Some(geometry)
}

impl NodeMaster {
    pub fn checkpoint_count(&self) -> usize {
        self.elastic.sources.len()
    }

    pub fn inactive_import_count(&self) -> usize {
        self.elastic.imports.len()
    }

    fn move_reply(&mut self, done: MoveReceipt) {
        if !matches!(
            done,
            MoveReceipt::Reserved(_) | MoveReceipt::Frozen(_) | MoveReceipt::Ready(_)
        ) {
            if self.elastic.history.len() >= 256 {
                self.elastic.history.pop_front();
            }
            self.elastic.history.push_back(done.clone());
        }
        self.enqueue_ctrl(OutboundCtrl::Elastic(Box::new(done)));
    }

    fn current_key(&self, k: MoveKey) -> bool {
        self.move_replica(k).is_some()
    }

    fn move_replica(&self, k: MoveKey) -> Option<&ManagedReplica> {
        if self.node_id != Some(k.node) || self.config.incarnation != k.incarnation {
            return None;
        }
        self.replicas.get(&k.replica).filter(|r| {
            r.role_generation == k.generation
                && r.replica_epoch == k.replica_epoch
                && r.healthy
                && r.restart_target.is_none()
        })
    }

    pub(super) fn handle_move(&mut self, cmd: MoveCommand) {
        let k = cmd.key();
        if self.node_id != Some(k.node) || self.config.incarnation != k.incarnation {
            return;
        }
        if matches!(cmd, MoveCommand::Retire(_)) {
            if let Some(s) = self.elastic.sources.get_mut(&k)
                && (s.ticket.is_some() || s.staging.is_some())
            {
                s.retire = true;
                if let Some(ticket) = &s.ticket {
                    ticket.cancel();
                }
                return;
            }
            self.elastic.release(k);
            self.move_reply(MoveReceipt::Retired(k));
            return;
        }
        if let Some(done) = self
            .elastic
            .history
            .iter()
            .rev()
            .find(|r| r.key() == k)
            .cloned()
        {
            self.enqueue_ctrl(OutboundCtrl::Elastic(Box::new(done)));
            return;
        }
        match cmd {
            MoveCommand::Freeze(req) => {
                let Some(s) = self.elastic.sources.get_mut(&k) else {
                    self.move_reply(MoveReceipt::Rejected(k));
                    return;
                };
                if s.request != req {
                    self.move_reply(MoveReceipt::Failed(k));
                    return;
                }
                if s.backing.is_none() {
                    // A freeze cannot precede the reservation receipt.
                    return;
                }
                if s.freezing {
                    if s.ticket.is_none()
                        && let Some(c) = s.receipt.clone()
                    {
                        self.move_reply(MoveReceipt::Frozen(c));
                    }
                    return;
                }
                s.freezing = true;
                let cut = s.cut.clone();
                if !self.current_key(k)
                    || self
                        .replicas
                        .get_mut(&k.replica)
                        .unwrap()
                        .replica
                        .runtime
                        .begin_freeze(k.req.0, cut)
                        .is_err()
                {
                    self.elastic.release(k);
                    self.move_reply(MoveReceipt::Rejected(k));
                }
            }
            MoveCommand::Reserve(req) => {
                if let Some(source) = self.elastic.sources.get(&k) {
                    if source.request != req {
                        self.move_reply(MoveReceipt::Rejected(k));
                    } else if source.backing.is_some() && !source.retire && !source.cancel {
                        self.move_reply(MoveReceipt::Reserved(k));
                    }
                    return;
                }
                let owned = if req.prompt {
                    self.active_prefills.get(&k.req).is_some_and(|p| {
                        p.replica_id == k.replica
                            && p.lease == k.lease
                            && !p.replica_done
                            && p.bound.is_none()
                    })
                } else {
                    self.active_decodes.get(&k.req).is_some_and(|d| {
                        d.replica_id == k.replica
                            && d.lease == k.lease
                            && d.handoff_pull_started.is_none()
                    }) && (self
                        .outbound_streams
                        .get(&k.req)
                        .is_some_and(|o| o.factory.is_some() && !o.closed)
                        || self.elastic.writers.get(&k.req).is_some_and(|w| {
                            w.key.lease == k.lease
                                && w.key.owner_epoch == k.owner_epoch
                                && !w.writer.is_closed()
                        }))
                };
                if !owned
                    || !self.current_key(k)
                    || self.node_draining
                    || self.elastic.sources.len() >= req.max_requests as usize
                    || req.reservation > req.max_bytes.saturating_sub(self.elastic.reserved)
                    || self
                        .replica(k.replica)
                        .and_then(|r| r.movement_cursor(k.req.0))
                        .is_none_or(|c| c < req.min_cursor)
                {
                    self.move_reply(MoveReceipt::Rejected(k));
                    return;
                }
                let mut cut = CutRequest {
                    owner_epoch: k.owner_epoch,
                    output: None,
                };
                if !req.prompt {
                    let Some(slot) = self.streams.get(k.req.0) else {
                        self.move_reply(MoveReceipt::Rejected(k));
                        return;
                    };
                    cut.output = Some(Arc::new(PublicationFence(slot.clone())));
                }
                let driver = &mut self.replicas.get_mut(&k.replica).unwrap().replica;
                if driver.can_freeze(k.req.0, &cut).is_err() {
                    self.move_reply(MoveReceipt::Rejected(k));
                    return;
                }
                // Charge the entire grant before scheduling registration. Keep
                // heartbeats and ordinary steps live even during a cold MR.
                let spare = if req.reservation <= SPARE_BYTES
                    && SPARE_BYTES <= req.max_bytes.saturating_sub(self.elastic.reserved)
                {
                    self.elastic.spare.take()
                } else {
                    None
                };
                let charged_bytes = if spare.is_some() {
                    SPARE_BYTES
                } else {
                    req.reservation
                };
                let task = spare.unwrap_or_else(|| {
                    Transfers::allocate(
                        &self.fabric,
                        &self.pool,
                        &self.stream_lane,
                        req.reservation,
                    )
                });
                self.elastic.reserved += charged_bytes;
                self.elastic.sources.insert(
                    k,
                    Source {
                        fence: CancelFence::default(),
                        request: req,
                        charged_bytes,
                        cut,
                        backing: None,
                        freezing: false,
                        payload: None,
                        staging: Some(task),
                        seal: None,
                        old: None,
                        receipt: None,
                        storage: None,
                        ticket: None,
                        host_bytes: 0,
                        payload_budget: 0,
                        sealed: false,
                        thaw: false,
                        cancel: false,
                        retire: false,
                    },
                );
            }
            MoveCommand::Park(_) => {
                // A positive target rejection closes the unique direct reader.
                let Some(s) = self.elastic.sources.get_mut(&k) else {
                    return;
                };
                if !s.request.direct {
                    if s.ticket.is_none()
                        && let Some(c) = s.receipt.clone()
                    {
                        self.move_reply(MoveReceipt::Frozen(c));
                    }
                    return;
                }
                let Some(c) = s.receipt.take() else { return };
                let Some(region) = s.storage.take() else {
                    return;
                };
                s.request.direct = false;
                s.staging = Some(self.pool.group(&self.stream_lane).spawn(move || {
                    // SAFETY: the sole direct reader has retired. The staging
                    // copy cannot start until this local reader also returns.
                    let data = unsafe {
                        std::slice::from_raw_parts(region.host_ptr()?, c.payload_bytes as usize)
                    };
                    Some(Staged::Unpacked(Box::new(MovePayload::decode(data)?)))
                }));
            }
            MoveCommand::Thaw(_) => {
                if let Some(s) = self.elastic.sources.get_mut(&k)
                    && !s.freezing
                {
                    if s.staging.is_some() {
                        s.thaw = true;
                        return;
                    }
                    self.elastic.release(k);
                    self.move_reply(MoveReceipt::Thawed(k));
                } else {
                    self.thaw_move(k);
                }
            }
            MoveCommand::Import(req) => {
                if self.elastic.resolving.contains_key(&k) {
                    return;
                }
                if let Some(imp) = self.elastic.imports.get(&k) {
                    if imp.reported
                        && !imp.abort
                        && imp.request.checkpoint.digest == req.checkpoint.digest
                    {
                        self.move_reply(MoveReceipt::Ready(ImportMoveDone {
                            key: k,
                            digest: req.checkpoint.digest,
                        }));
                    }
                    return;
                }
                // Normal-priority import commands share the router session FIFO.
                // Never repeat DMA after the bounded receipt cache ages out.
                if req.dispatch <= self.elastic.last_import {
                    self.move_reply(MoveReceipt::Rejected(k));
                    return;
                }
                self.elastic.last_import = req.dispatch;
                if self.node_draining
                    || self.move_replica(k).is_none_or(|r| !r.accepting())
                    || self.start_import(req).is_none()
                {
                    self.move_reply(MoveReceipt::Rejected(k));
                }
            }
            MoveCommand::Activate(a) => {
                if let Some(i) = self.elastic.imports.get_mut(&k)
                    && i.reported
                    && !i.abort
                    && i.request.checkpoint.digest == a.digest
                {
                    i.activation = true;
                }
            }
            MoveCommand::Abort(_) => {
                self.elastic.resolving.remove(&k);
                if let Some(i) = self.elastic.imports.get_mut(&k) {
                    i.abort = true;
                    if let Some((t, _)) = &i.transfer {
                        t.cancel();
                    }
                } else {
                    self.move_reply(MoveReceipt::Aborted(k));
                }
            }
            MoveCommand::Retire(_) => unreachable!(),
        }
    }

    fn thaw_move(&mut self, k: MoveKey) {
        let Some(s) = self.elastic.sources.get_mut(&k) else {
            return;
        };
        if s.sealed || s.old.is_some() || s.seal.is_some() || s.receipt.is_some() {
            return;
        }
        s.thaw = true;
        if s.staging.is_some() {
            return;
        }
        if let Some(ticket) = &s.ticket {
            ticket.cancel();
            return;
        }
        let result = self
            .replicas
            .get_mut(&k.replica)
            .map(|r| r.replica.runtime.thaw(k.req.0));
        match result {
            Some(Err(keel_engine::RejectReason::Busy)) => return,
            Some(Err(keel_engine::RejectReason::Lost)) => {
                self.fence_kv_access();
                return;
            }
            _ => {}
        }
        self.elastic.release(k);
        self.move_reply(if result == Some(Ok(())) {
            MoveReceipt::Thawed(k)
        } else {
            MoveReceipt::Failed(k)
        });
    }

    pub(super) fn defer_move_cancel(&mut self, cancel: &CancelOnNodeMsg) -> bool {
        if let Some(k) = self.elastic.resolving.keys().copied().find(|k| {
            k.req == cancel.req_id && cancel.replica_id.is_none_or(|rid| k.replica == rid)
        }) {
            self.elastic.resolving.remove(&k);
            self.move_reply(MoveReceipt::Aborted(k));
            return true;
        }
        if let Some((_, imp)) = self.elastic.imports.iter_mut().find(|(k, _)| {
            k.req == cancel.req_id && cancel.replica_id.is_none_or(|rid| k.replica == rid)
        }) {
            imp.abort = true;
            imp.activation = true;
            return true;
        }
        if self.elastic.sources.is_empty() {
            return false;
        }
        for (k, s) in &mut self.elastic.sources {
            if k.req == cancel.req_id
                && cancel.replica_id.is_none_or(|r| r == k.replica)
                && (s.ticket.is_some() || s.staging.is_some())
            {
                s.cancel = true;
                if let Some(ticket) = &s.ticket {
                    ticket.cancel();
                }
                return true;
            }
        }
        false
    }

    pub(super) fn fail_elastic_writer(&self, id: ReqId, error: &ApiError) {
        if let Some(w) = self.elastic.writers.get(&id) {
            w.writer.sink.fail(id, error);
        }
    }

    pub(super) fn cancel_elastic_writer(&mut self, id: ReqId, replica: Option<ReplicaId>) {
        if self
            .elastic
            .writers
            .get(&id)
            .is_some_and(|w| replica.is_none_or(|r| r == w.key.replica))
        {
            self.elastic.writers.remove(&id);
        }
        for (key, imp) in &mut self.elastic.imports {
            if key.req == id && replica.is_none_or(|r| key.replica == r) {
                imp.abort = true;
            }
        }
    }

    fn freeze_ready(&mut self, k: MoveKey) {
        let Some(r) = self.replicas.get_mut(&k.replica) else {
            return;
        };
        let Ok(cut) = r.replica.runtime.export_cut(k.req.0) else {
            self.thaw_move(k);
            return;
        };
        let summary = &cut.manifest.execution.receipt.cut;
        if summary.generated_count == 0 && summary.kv_cursor == summary.prompt_len {
            self.thaw_move(k);
            return;
        }
        let Some((req, _)) = r.replica.frozen_input(k.req.0) else {
            self.thaw_move(k);
            return;
        };
        let image = MovePayload {
            manifest: cut.manifest,
            state: cut.state_bytes,
            media: req
                .media
                .iter()
                .map(|m| keel_router::MediaSpanInput {
                    media_id: m.digest,
                    start_token: m.span.0,
                    end_token: m.span.1,
                })
                .collect(),
            prompt: req.tokens.clone(),
            sampling: req.sampling.clone(),
            extra: req.extra.clone(),
            top_logprobs: req.top_logprobs,
            tenant: req.tenant.clone(),
            model: String::new(),
            init: Vec::new(),
            output: Vec::new(),
            usage: self
                .active_decodes
                .get(&k.req)
                .and_then(|d| d.output_prefix.as_ref())
                .map(|u| (u.previous, u.page, u.tail.clone(), u.digest)),
        };
        // Budget the exact prompt and opaque state before touching the
        // output writer. Its serialized checkpoint is bounded independently.
        let output_headroom = if image.manifest.execution.receipt.cut.generated_count == 0 {
            0
        } else {
            let factory = self
                .elastic
                .writers
                .get(&k.req)
                .map(|w| (&w.model, &w.init))
                .or_else(|| {
                    self.outbound_streams
                        .get(&k.req)?
                        .factory
                        .as_ref()
                        .map(|(model, init)| (model, init))
                });
            let Some((model, init)) = factory else {
                self.thaw_move(k);
                return;
            };
            // The binary initializer and bounded writer state, plus framing,
            // the writer digest and the final accepted sequence number.
            keel_response::handover::MAX_OUTPUT_BYTES as u64
                + model.len() as u64
                + init.len() as u64
                + 256
        };
        let Some(required) = image
            .encoded_len()
            .and_then(|n| n.checked_add(output_headroom))
        else {
            self.thaw_move(k);
            return;
        };
        let Some(source) = self.elastic.sources.get_mut(&k) else {
            return;
        };
        if required > source.request.reservation
            || required > MovePayload::LIMIT + image.state.len() as u64
        {
            self.thaw_move(k);
            return;
        }
        source.payload_budget = required;
        source.payload = Some(image);
        self.prepare_checkpoint(k);
    }

    // Fill the tail of the reservation while the incumbent can still thaw.
    // The exact metadata length is only known after Gateway confirms the cut.
    fn copy_host_pages(&mut self, k: MoveKey) -> Option<()> {
        let s = self.elastic.sources.get(&k)?;
        let (_, mut tables) = self.replica(k.replica)?.frozen_input(k.req.0)?;
        tables.sort_unstable_by_key(|(kind, _)| kind.0);
        let mut end = s.request.reservation;
        let mut ops = Vec::new();
        for (kind, ids) in tables.into_iter().rev() {
            if ids.is_empty() {
                continue;
            }
            let indices = Arc::from(ids);
            // Pack backwards from the tail. The receiver walks ascending
            // (kind, rank), independent of either engine's registration order.
            for rank in self.move_ranks(k, kind, ids)?.into_iter().rev() {
                let src = rank.geometry.loc(rank.region, &indices);
                end = end.checked_sub(src.len())?;
                let dst = Loc::span(s.backing.as_ref()?.clone(), end, src.len());
                ops.push(Transfer::new(src, dst));
            }
        }
        if end < s.payload_budget {
            return None;
        }
        let s = self.elastic.sources.get_mut(&k)?;
        s.host_bytes = s.request.reservation - end;
        if !ops.is_empty() {
            s.ticket = Some(submit(&self.fabric, ops)?);
        }
        Some(())
    }

    fn prepare_checkpoint(&mut self, k: MoveKey) {
        let Some(source) = self.elastic.sources.get(&k) else {
            return;
        };
        if !source.request.direct && self.copy_host_pages(k).is_none() {
            self.checkpoint_failed(k);
        } else if self
            .elastic
            .sources
            .get(&k)
            .is_some_and(|s| s.ticket.is_none())
        {
            self.publish_checkpoint(k);
        }
    }

    fn checkpoint_failed(&mut self, k: MoveKey) {
        let Some(s) = self.elastic.sources.get_mut(&k) else {
            return;
        };
        if s.sealed {
            // The incumbent has no publication authority after the seal.
            s.freezing = false;
            self.move_reply(MoveReceipt::Failed(k));
        } else {
            self.thaw_move(k);
        }
    }

    fn publish_checkpoint(&mut self, k: MoveKey) {
        let Some(s) = self.elastic.sources.get(&k) else {
            return;
        };
        if !s.request.prompt && !s.sealed {
            self.seal_output(k);
        } else if self.stage_frozen(k, None).is_none() {
            self.checkpoint_failed(k);
        }
    }

    fn seal_output(&mut self, k: MoveKey) {
        let (seal, addr, model, init) = if let Some(w) = self.elastic.writers.get_mut(&k.req) {
            let seal = match w
                .writer
                .begin_seal(&mut self.streams, factory_digest(&w.model, &w.init))
            {
                Ok(seal) => seal,
                Err(keel_render::CheckpointError::Busy) => return,
                Err(_) => {
                    self.thaw_move(k);
                    return;
                }
            };
            let w = self.elastic.writers.remove(&k.req).unwrap();
            (
                seal,
                resolve_ingress(&self.link, &w.ingress),
                w.model,
                w.init,
            )
        } else {
            let Some(out) = self.outbound_streams.get_mut(&k.req) else {
                return;
            };
            let addr = resolve_ingress(&self.link, &out.ingress);
            if addr.peer != Peer::LOCAL && self.link.session(addr.peer).is_none() {
                // No publication fence has been crossed. Let the existing
                // ingress dial complete or the Router request a thaw.
                return;
            }
            let Some((model, init)) = &out.factory else {
                return;
            };
            let seal = match out.encoder.begin_seal(
                &mut self.streams,
                k.owner_epoch,
                factory_digest(model, init),
                out.delivery.sent_frames,
                &mut out.pending_frames,
            ) {
                Ok(seal) => seal,
                Err(keel_render::CheckpointError::Busy) => return,
                Err(_) => {
                    self.thaw_move(k);
                    return;
                }
            };
            let (model, init) = out.factory.take().unwrap();
            (seal, addr, model, init)
        };
        let Some(source) = self.elastic.sources.get_mut(&k) else {
            return;
        };
        source.sealed = true;
        source.old = self.outbound_streams.remove(&k.req);
        let payload = source.payload.as_mut().unwrap();
        payload.model = model;
        payload.init = init;
        let opts = CallOpts {
            prio: Prio::Normal,
            flush: Flush::Now,
            deadline: Some(Instant::now() + self.config.rpc_timeout),
        };
        let call = if source.old.as_ref().is_some_and(|out| out.tx.is_none()) {
            self.endpoint.call(
                addr,
                &crate::stream_bridge::SEAL_PENDING_WRITER,
                (k, seal.request().last_encoded_seq),
                opts,
            )
        } else {
            self.endpoint.call(addr, &SEAL_WRITER, seal.request(), opts)
        };
        match call {
            Ok(call) => {
                self.elastic.seals.insert(call, k);
                source.seal = Some((call, seal));
            }
            Err(_) => self.checkpoint_failed(k),
        }
    }

    pub(super) fn seal_reply(&mut self, k: MoveKey, ack: Option<WriterSealed>) {
        let Some(s) = self.elastic.sources.get_mut(&k) else {
            return;
        };
        let Some((_, seal)) = s.seal.take() else {
            return;
        };
        if ack
            .and_then(|receipt| self.stage_frozen(k, Some((seal, receipt))))
            .is_none()
        {
            self.checkpoint_failed(k);
        }
    }

    fn move_ranks(&self, k: MoveKey, kind: KindId, ids: &[u32]) -> Option<Vec<RankPlace>> {
        let rep = self.move_replica(k)?;
        let idx = usize::from(kind.0);
        let rid = *rep.global_workspace_regions.get(idx)?;
        let topology = self.layouts.topology(EngineRegionId(rid.0))?;
        let spec = rep.replica.capabilities().kv_kinds.get(idx)?;
        let high = ids.iter().max()?.checked_add(1)?;
        if !topology.is_active()
            || topology.sharding().ok()?.rank_groups.len() > 1
            || high > *rep.slots_per_kind.get(idx)?
            || high > rep.replica.kv_pool().every_page_slots()
            || rep.replica.kv_pool().extent_mutating()
            || spec.id != kind
            || spec.coverage != Coverage::EveryPage
            || !valid_ranks(&topology.ranks, spec, high)
        {
            return None;
        }
        Some(topology.ranks.clone())
    }

    fn stage_frozen(
        &mut self,
        k: MoveKey,
        confirmation: Option<(PendingSeal, WriterSealed)>,
    ) -> Option<()> {
        let s = self.elastic.sources.get(&k)?;
        let mut direct = Vec::new();
        if s.request.direct {
            let (_, tables) = self.replica(k.replica)?.frozen_input(k.req.0)?;
            for (kind, ids) in tables {
                if ids.is_empty() {
                    continue;
                }
                for rank in self.move_ranks(k, kind, ids)? {
                    let RegionRef::Local(region) = rank.region else {
                        return None;
                    };
                    direct.push(DirectPages {
                        kind,
                        rank: rank.rank,
                        indices: ids.to_vec(),
                        descriptor: self.fabric.export(&region).ok()?.to_bytes(),
                        parts: rank
                            .geometry
                            .parts()
                            .iter()
                            .map(|p| PartWire {
                                base: p.base,
                                stride: p.stride,
                                len: p.len,
                            })
                            .collect(),
                    });
                }
            }
        }
        let directive = self.replica(k.replica)?.frozen_directive(k.req.0)?;
        let s = self.elastic.sources.get_mut(&k)?;
        let backing = s.backing.as_ref()?.clone();
        let host_bytes = s.host_bytes;
        let reservation = s.request.reservation;
        let mut image = s.payload.take()?;
        let sealed = s.sealed;
        let fabric = self.fabric.clone();
        s.staging = Some(self.pool.group(&self.stream_lane).spawn(move || {
            // Confirmation can re-encode a retained suffix. A parked retry
            // already carries the sealed output and the same manifest.
            if let Some((seal, receipt)) = confirmation {
                let saved = seal.seal_and_export(receipt).ok()?;
                image.output = saved.to_bytes().ok()?;
                image.manifest.output.requires_attach = true;
                image.manifest.output.frame_seq = receipt.accepted_seq;
                image.manifest.output.checkpoint = saved.digest().to_vec();
                image.manifest.seal(&image.state).ok()?;
            }
            let payload_bytes = image.encoded_len()?;
            let bytes = host_bytes.checked_add(payload_bytes)?;
            let storage = backing.slice(reservation.checked_sub(bytes)?, bytes).ok()?;
            // SAFETY: the zero-initialized host mapping has one writer. Any
            // previous direct reader retired before repacking. The disjoint
            // parked KV suffix is outside this slice and stays immutable.
            let data = unsafe {
                std::slice::from_raw_parts_mut(
                    storage.host_ptr()?,
                    usize::try_from(payload_bytes).ok()?,
                )
            };
            image.encode_into(data)?;
            let payload_digest = sha256(data);
            let receipt = FreezeMoveDone {
                key: k,
                digest: image.manifest.integrity.id,
                cut: image.manifest.execution.receipt.cut.clone(),
                directive,
                sealed_seq: sealed.then_some(image.manifest.output.frame_seq),
                descriptor: fabric.export(&storage).ok()?.to_bytes(),
                payload_digest,
                payload_bytes,
                bytes,
                direct,
            };
            Some(Staged::Packed(storage, Box::new(receipt)))
        }));
        Some(())
    }

    fn start_import(&mut self, req: ImportMoveReq) -> Option<()> {
        let k = req.key;
        let c = &req.checkpoint;
        if k.req != c.key.req
            || k.sequence != c.key.sequence
            || !matches!(k.owner_epoch.checked_sub(c.key.owner_epoch), Some(1 | 2))
            || c.payload_bytes == 0
            || c.payload_bytes > MovePayload::MAX_BYTES
            || c.payload_bytes > c.bytes
            || c.cut.validate().is_err()
        {
            return None;
        }
        if c.sealed_seq.is_some() {
            self.ensure_peer_dialed(&req.ingress.proc_name, req.ingress.link_addr.as_deref());
        }
        let fabric = self.fabric.clone();
        let deadline = Instant::now() + self.config.rpc_timeout;
        let interest = Arc::new(());
        let pending = Arc::downgrade(&interest);
        let result = self
            .spawn_import(move || {
                let remaining = || {
                    pending.upgrade()?;
                    deadline
                        .checked_duration_since(Instant::now())
                        .filter(|d| !d.is_zero())
                };
                let c = &req.checkpoint;
                let peer = fabric
                    .connect_timeout(
                        &req.peer.parse().ok()?,
                        Duration::from_millis(50).min(remaining()?),
                    )
                    .ok()?;
                let import = |bytes| {
                    fabric
                        .import_timeout(&peer, &RegionDesc::from_bytes(bytes).ok()?, remaining()?)
                        .ok()
                };
                let remote = import(&c.descriptor)?;
                if remote.len() < c.bytes {
                    return None;
                }
                let mut direct = HashMap::new();
                for (index, d) in c.direct.iter().enumerate() {
                    if direct
                        .insert((d.kind, d.rank), (index, import(&d.descriptor)?))
                        .is_some()
                    {
                        return None;
                    }
                }
                remaining()?;
                let storage = host(&fabric, c.payload_bytes)?;
                Some(ResolvedMove {
                    request: req,
                    remote,
                    direct,
                    storage,
                })
            })
            .ok()?;
        self.elastic.resolving.insert(
            k,
            Resolving {
                _interest: interest,
                result,
                deadline,
            },
        );
        Some(())
    }

    // No DMA was submitted by the resolver. Recheck the destination grant
    // on the node loop before constructing any writable workspace locations.
    fn submit_resolved_move(&mut self, resolved: ResolvedMove, deadline: Instant) -> Option<()> {
        let ResolvedMove {
            request: req,
            remote,
            mut direct,
            storage,
        } = resolved;
        let k = req.key;
        let c = &req.checkpoint;
        if !self.is_registered() || self.node_draining {
            return None;
        }
        let r = self
            .move_replica(k)
            .filter(|r| !r.draining && r.accepting())?;
        let caps = r.replica.capabilities();
        let pt = u64::from(caps.page_tokens);
        if pt == 0 {
            return None;
        }
        let count = usize::try_from(c.cut.kv_cursor.max(c.cut.protected_end).div_ceil(pt)).ok()?;
        let mut ops = vec![Transfer::new(
            Loc::span(remote.clone(), 0, c.payload_bytes),
            Loc::span(storage.clone(), 0, c.payload_bytes),
        )];
        let mut offset = c.payload_bytes;
        let mut tables: Vec<_> = req.page_tables.iter().collect();
        tables.sort_unstable_by_key(|(kind, _)| kind.0);
        if !tables.iter().map(|t| t.0).eq(caps
            .kv_kinds
            .iter()
            .filter(|spec| spec.coverage == Coverage::EveryPage)
            .map(|spec| spec.id))
        {
            return None;
        }
        for (kind, table) in tables {
            if count == 0 {
                continue;
            }
            let region = *r.global_workspace_regions.get(kind.0 as usize)?;
            let slots = table.get(..count)?;
            let mut unique = HashSet::with_capacity(count);
            if slots
                .iter()
                .any(|s| s.region != region || s.span.is_some() || !unique.insert(s.index))
            {
                return None;
            }
            let ids: Arc<[u32]> = slots.iter().map(|s| s.index).collect();
            let mut source_ids: Option<Arc<[u32]>> = None;
            for rank in self.move_ranks(k, *kind, &ids)? {
                let dst = rank.geometry.loc(rank.region, &ids);
                let src = if c.direct.is_empty() {
                    let src = Loc::span(remote.clone(), offset, dst.len());
                    offset = offset.checked_add(dst.len())?;
                    src
                } else {
                    let (index, remote) = direct.remove(&(*kind, rank.rank))?;
                    let d = c.direct.get(index)?;
                    let source_ids =
                        source_ids.get_or_insert_with(|| Arc::from(d.indices.as_slice()));
                    if source_ids.len() != count || **source_ids != d.indices {
                        return None;
                    }
                    let geometry = source_geometry(d, &rank.geometry, remote.len())?;
                    geometry.loc(remote, source_ids)
                };
                ops.push(Transfer::new(src, dst));
            }
        }
        if !direct.is_empty() || offset != c.bytes {
            return None;
        }
        let moved = ops
            .iter()
            .try_fold(0u64, |total, op| total.checked_add(op.src.len()))?;
        if Instant::now() >= deadline {
            return None;
        }
        let ticket = submit(&self.fabric, ops)?;
        keel_observability::count("elastic_import_bytes_total", moved);
        self.elastic.imports.insert(
            k,
            Import {
                fence: CancelFence::default(),
                request: req,
                transfer: Some((ticket, storage)),
                verifying: None,
                verified: None,
                confirmed: None,
                window: CutWait::default(),
                prepared: None,
                deferred: None,
                tx: None,
                usage: None,
                factory: None,
                ready: false,
                reported: false,
                activation: false,
                abort: false,
            },
        );
        Some(())
    }

    fn install_import(&mut self, imp: &mut Import) -> Option<()> {
        let image = imp.verified.as_mut()?;
        let req = &imp.request;
        let k = req.key;
        let c = &req.checkpoint;
        if self.node_draining || !self.move_replica(k)?.accepting() {
            return None;
        }
        let m = &image.manifest;
        if let Some((previous, page, tail, digest)) = image.usage.take() {
            if page == 0 || tail.len() >= page {
                return None;
            }
            imp.usage = Some(Box::new(OutputPrefix {
                previous,
                page,
                tail,
                digest,
            }));
        }
        if m.integrity.id != c.digest
            || m.execution.receipt.cut != c.cut
            || m.logical.job != k.req.0
            || m.execution.receipt.owner_epoch != c.key.owner_epoch
            || m.output.requires_attach != c.sealed_seq.is_some()
            || c.sealed_seq.is_some_and(|seq| m.output.frame_seq != seq)
        {
            return None;
        }
        let prompt = c.sealed_seq.is_none();
        let output: Arc<dyn Output> = if let Some(deferred) = &imp.deferred {
            deferred.clone()
        } else if c.sealed_seq.is_some() {
            imp.prepared.as_ref()?;
            let deferred = Arc::new(DeferredDecodeOutput::new(
                self.config.stream_config.max_retries,
                &image.sampling,
            ));
            imp.factory = Some((
                std::mem::take(&mut image.model),
                std::mem::take(&mut image.init),
            ));
            imp.deferred = Some(deferred.clone());
            deferred
        } else {
            self.noop_output.clone()
        };
        let request = EngineRequest {
            id: k.req.0,
            tokens: image.prompt.clone(),
            media: image
                .media
                .iter()
                .map(|m| MediaInput {
                    span: (m.start_token, m.end_token),
                    digest: m.media_id,
                })
                .collect(),
            sampling: image.sampling.clone(),
            max_new_tokens: m.execution.original_budget,
            priority: m.logical.tier,
            tenant: image.tenant.clone(),
            top_logprobs: image.top_logprobs,
            extra: image.extra.clone(),
            output,
        };
        let mut admission = Admission::local(request);
        admission.attempt = m.execution.receipt.attempt;
        admission.role = if prompt {
            ExecutionRole::Produce
        } else {
            ExecutionRole::Consume
        };
        admission.grant = ResourceGrant::Managed(Box::new(ExternalAdmit {
            lease: EngineLeaseId(k.lease.0),
            matched_pages: 0,
            page_tables: convert_page_tables(&req.page_tables),
            boundary_slots: convert_kind_slots(&req.boundary_slots),
            private_slots: convert_kind_slots(&req.private_slots),
            loads: vec![],
            handoff_loads: vec![],
            restore_pos: None,
            restore_plan: None,
            load_ticket: None,
            shared_tickets: vec![],
            first_token: None,
            first_token_logprob: None,
            snapshots: None,
        }));
        let result = self
            .replicas
            .get_mut(&k.replica)?
            .replica
            .runtime
            .import_inactive(
                SlotRequest {
                    admission,
                    owner_epoch: k.owner_epoch,
                    output_ack: Some(c.digest),
                },
                m,
                &image.state,
            );
        if result == Err(keel_engine::RejectReason::Busy) {
            // A just-retired slot may still need a release ticket. Keep the
            // verified state and give ordinary polling a chance to publish it.
            imp.window.retry(Instant::now());
            return Some(());
        }
        if result == Err(keel_engine::RejectReason::Lost) {
            // A lost mutation is not a negative import receipt. Withdraw the
            // workload before returning any directory reservation.
            self.fence_kv_access();
        }
        result.ok()?;
        if prompt {
            self.replicas
                .get_mut(&k.replica)?
                .replica
                .set_prefill_directive(k.req.0, c.directive);
        }
        imp.verified = None;
        imp.window = CutWait::default();
        imp.ready = true;
        Some(())
    }

    fn activate_move(&mut self, mut imp: Import) {
        let k = imp.request.key;
        let result = self
            .current_key(k)
            .then(|| self.replicas.get_mut(&k.replica))
            .flatten()
            .map(|r| {
                let page_tokens = r.replica.capabilities().page_tokens;
                r.replica
                    .runtime
                    .activate_imported(k.req.0, k.owner_epoch)
                    .map(|()| page_tokens)
            });
        let Some(Ok(page_tokens)) = result else {
            if result == Some(Err(keel_engine::RejectReason::Busy)) {
                imp.window.retry(Instant::now());
                self.elastic.imports.insert(k, imp);
                return;
            }
            if result == Some(Err(keel_engine::RejectReason::Lost)) {
                self.fence_kv_access();
                return;
            }
            imp.abort = true;
            self.elastic.imports.insert(k, imp);
            self.move_reply(MoveReceipt::Failed(k));
            return;
        };
        if let Some(channel) = imp.confirmed {
            self.active_decodes.insert(
                k.req,
                ActiveDecode {
                    output_prefix: imp.usage,
                    replica_id: k.replica,
                    lease: k.lease,
                    backpressure_aborted: false,
                    handoff_pull_started: None,
                },
            );
            let deferred = imp.deferred.unwrap();
            let Ok(writer) = AttachedWriter::attach(
                *channel.prepared,
                channel.ack,
                channel.tx,
                &mut self.streams,
                self.chunk_queue.clone(),
            ) else {
                // Activation is already committed. Finish the live lease
                // through ordinary cancellation, never abort an inactive slot.
                deferred.abort();
                self.replicas
                    .get_mut(&k.replica)
                    .unwrap()
                    .replica
                    .cancel(k.req.0);
                self.move_reply(MoveReceipt::Failed(k));
                return;
            };
            deferred.attach(writer.slot.clone());
            let (model, init) = imp.factory.unwrap();
            self.elastic.writers.insert(
                k.req,
                LiveWriter {
                    key: k,
                    writer,
                    ingress: imp.request.ingress,
                    model,
                    init,
                },
            );
        } else {
            self.active_prefills.insert(
                k.req,
                ActivePrefill {
                    replica_id: k.replica,
                    lease: k.lease,
                    prompt_tokens: imp.request.checkpoint.cut.prompt_len as u32,
                    matched_pages: 0,
                    page_tokens,
                    sealed_pages: 0,
                    page_tables: imp.request.page_tables,
                    replica_done: false,
                    release_target: None,
                    bound: None,
                },
            );
        }
        // Keep the pause watchdog armed until the first accepted advancing step.
        self.elastic.advancing.insert(
            k,
            (
                imp.request.checkpoint.cut.kv_cursor,
                imp.request.checkpoint.digest,
            ),
        );
    }

    pub(super) fn writer_attached(&mut self, from: Addr, ack: WriterAttached) {
        let stream = keel_link::StreamId {
            peer: from.peer,
            id: ack.stream_id,
        };
        let Some(&k) = self.elastic.attaching.get(&stream) else {
            return;
        };
        let Some(i) = self.elastic.imports.get_mut(&k) else {
            return;
        };
        if k.req.0 != ack.binding.req_id
            || !i.activation
            || i.abort
            || !i
                .prepared
                .as_ref()
                .is_some_and(|p| p.binding() == ack.binding)
            || !i.tx.as_ref().is_some_and(|t| t.id() == stream)
            || resolve_ingress(&self.link, &i.request.ingress) != from
        {
            return;
        }
        self.elastic.attaching.remove(&stream);
        let tx = i.tx.take().unwrap();
        if ack.accepted {
            i.confirmed = Some(ConfirmedWriter {
                prepared: i.prepared.take().unwrap(),
                ack,
                tx,
            });
        } else {
            i.window.retry(Instant::now());
        }
    }

    fn drive_writer_attach(&mut self, i: &mut Import) {
        let k = i.request.key;
        let now = Instant::now();
        let expired = i.activation && i.window.expired(now, self.config.rpc_timeout);
        if !i.abort
            && (expired
                || i.confirmed
                    .as_ref()
                    .is_some_and(|c| c.tx.is_closed() || self.streams.get(k.req.0).is_some()))
        {
            i.abort = true;
            self.move_reply(MoveReceipt::Failed(k));
        }
        if (i.abort || i.tx.as_ref().is_some_and(|tx| tx.is_closed()))
            && let Some(tx) = i.tx.take()
        {
            self.elastic.attaching.remove(&tx.id());
            i.window.retry(now);
        }
        if i.abort {
            i.confirmed = None;
            return;
        }
        let Some(prepared) = &i.prepared else { return };
        if !i.activation || i.tx.is_some() || i.window.retry_at.is_some_and(|at| now < at) {
            return;
        }
        let addr = resolve_ingress(&self.link, &i.request.ingress);
        match self.endpoint.open_stream(
            addr,
            &ATTACH_WRITER,
            prepared.binding(),
            StreamOpts::default(),
        ) {
            Ok(tx) => {
                self.elastic.attaching.insert(tx.id(), k);
                i.tx = Some(tx);
            }
            Err(_) => i.window.retry(now),
        }
    }

    pub(super) fn drive_elastic(&mut self) -> usize {
        if self.elastic.idle() || self.kv_fence != KvFence::Open {
            return 0;
        }
        let mut work = 0;
        let mut resolved = Vec::new();
        self.elastic.resolving.retain(|&k, p| {
            let result = match p.result.try_recv() {
                Ok(result) => result,
                Err(TryRecvError::Empty) if Instant::now() < p.deadline => return true,
                Err(_) => None,
            };
            resolved.push((k, p.deadline, result));
            false
        });
        for (k, deadline, result) in resolved {
            if result
                .filter(|_| Instant::now() < deadline)
                .and_then(|r| self.submit_resolved_move(r, deadline))
                .is_none()
            {
                self.move_reply(MoveReceipt::Rejected(k));
            }
            work += 1;
        }
        let mut advanced = Vec::new();
        for (&key, &(cut, digest)) in &self.elastic.advancing {
            let cursor = self
                .replica(key.replica)
                .and_then(|r| r.movement_cursor(key.req.0));
            if cursor.is_some_and(|c| c > cut) {
                advanced.push((key, Some(digest)));
            } else if self
                .active_prefills
                .get(&key.req)
                .is_none_or(|p| p.lease != key.lease)
                && self
                    .active_decodes
                    .get(&key.req)
                    .is_none_or(|d| d.lease != key.lease)
            {
                // The terminal lease receipt owns cleanup without inventing progress.
                advanced.push((key, None));
            }
        }
        for (key, digest) in advanced {
            self.elastic.advancing.remove(&key);
            if let Some(digest) = digest {
                self.move_reply(MoveReceipt::Activated(ImportMoveDone { key, digest }));
            }
        }
        if self.elastic.warm && self.elastic.spare.is_none() {
            self.elastic
                .prewarm(&self.fabric, &self.pool, &self.stream_lane);
        }
        let keys: Vec<_> = self.elastic.sources.keys().copied().collect();
        for k in keys {
            if self.kv_fence != KvFence::Open {
                return work;
            }
            let Some(s) = self.elastic.sources.get_mut(&k) else {
                continue;
            };
            if !s.freezing && s.staging.is_none() {
                continue;
            }
            if let Some(task) = &mut s.staging {
                let std::task::Poll::Ready(result) =
                    poll_job(task, self.recovery_waker.lock().as_ref())
                else {
                    continue;
                };
                s.staging = None;
                if s.retire || s.cancel {
                    let cancel = s.cancel;
                    drop(result);
                    self.elastic.release(k);
                    self.move_reply(MoveReceipt::Retired(k));
                    if cancel {
                        self.on_cancel(CancelOnNodeMsg {
                            req_id: k.req,
                            replica_id: Some(k.replica),
                        });
                    }
                    work += 1;
                    continue;
                }
                if !s.freezing {
                    let thaw = s.thaw;
                    let req = &s.request;
                    let owned = if req.prompt {
                        self.active_prefills.get(&k.req).is_some_and(|p| {
                            p.replica_id == k.replica
                                && p.lease == k.lease
                                && !p.replica_done
                                && p.bound.is_none()
                        })
                    } else {
                        self.active_decodes.get(&k.req).is_some_and(|d| {
                            d.replica_id == k.replica
                                && d.lease == k.lease
                                && d.handoff_pull_started.is_none()
                        })
                    };
                    if let Some(Staged::Allocated(region)) = result
                        && !thaw
                        && owned
                        && !self.node_draining
                        && self.current_key(k)
                    {
                        self.elastic.sources.get_mut(&k).unwrap().backing = Some(region);
                        self.move_reply(MoveReceipt::Reserved(k));
                    } else {
                        self.elastic.release(k);
                        self.move_reply(if thaw {
                            MoveReceipt::Thawed(k)
                        } else {
                            MoveReceipt::Rejected(k)
                        });
                    }
                    work += 1;
                    continue;
                }
                if s.thaw {
                    drop(result);
                    self.thaw_move(k);
                    work += 1;
                    continue;
                }
                if !self.current_key(k) {
                    // Never publish a stale view or thaw a replacement session.
                    self.elastic.release(k);
                    self.move_reply(MoveReceipt::Failed(k));
                    work += 1;
                    continue;
                }
                let s = self
                    .elastic
                    .sources
                    .get_mut(&k)
                    .expect("pending checkpoint");
                match result {
                    Some(Staged::Packed(storage, receipt)) => {
                        s.cut.output = None;
                        s.old = None;
                        s.storage = Some(storage);
                        s.receipt = Some((*receipt).clone());
                        self.move_reply(MoveReceipt::Frozen(*receipt));
                    }
                    Some(Staged::Unpacked(payload)) => {
                        s.payload = Some(*payload);
                        self.prepare_checkpoint(k);
                    }
                    Some(Staged::Allocated(_)) | None => self.checkpoint_failed(k),
                }
                work += 1;
            } else if let Some(t) = &s.ticket {
                let Some(done) = t.try_get() else {
                    if (s.retire || s.thaw || s.cancel)
                        && s.fence
                            .expired(Instant::now(), self.config.kv_cancel_fence_timeout())
                    {
                        self.fence_kv_access();
                        return work + 1;
                    }
                    continue;
                };
                if s.backing.as_ref().is_none_or(Region::is_quarantined)
                    || self.layouts.access_lost()
                {
                    self.fence_kv_access();
                    return work + 1;
                }
                let (cancel, retire, thaw) = (s.cancel, s.retire, s.thaw);
                s.ticket = None;
                if retire || cancel {
                    self.elastic.release(k);
                    self.move_reply(MoveReceipt::Retired(k));
                } else if thaw || !done.is_ok() {
                    self.checkpoint_failed(k);
                } else {
                    self.publish_checkpoint(k);
                }
                if cancel {
                    self.on_cancel(CancelOnNodeMsg {
                        req_id: k.req,
                        replica_id: Some(k.replica),
                    });
                }
                work += 1;
            } else if s.receipt.is_none() && s.old.is_none() && s.seal.is_none() {
                if s.payload.is_some() {
                    if s.thaw {
                        self.thaw_move(k);
                    } else {
                        self.publish_checkpoint(k);
                    }
                    continue;
                }
                let Some(r) = self.replicas.get_mut(&k.replica) else {
                    continue;
                };
                match r.replica.poll_frozen_member(k.req.0) {
                    Err(keel_engine::RejectReason::Lost) => {
                        self.fence_kv_access();
                        return work + 1;
                    }
                    _ if s.thaw => self.thaw_move(k),
                    Ok(Some(_)) => {
                        self.freeze_ready(k);
                        work += 1;
                    }
                    Err(keel_engine::RejectReason::Busy) | Ok(None) => {}
                    Err(_) => self.thaw_move(k),
                }
            }
        }
        // A committed writer and a pending abort own physical state.
        // Service those before new installations, in dispatch order.
        let mut keys: Vec<_> = self
            .elastic
            .imports
            .iter()
            .map(|(&k, i)| ((!i.abort, !i.activation, i.request.dispatch), k))
            .collect();
        keys.sort_unstable_by_key(|(order, _)| *order);
        let mut used = HashSet::new();
        let mut waiting = HashSet::new();
        for (_, k) in keys {
            if self.kv_fence != KvFence::Open {
                return work;
            }
            let Some(mut i) = self.elastic.imports.remove(&k) else {
                continue;
            };
            if let Some((t, _)) = &i.transfer {
                let Some(done) = t.try_get() else {
                    if i.abort {
                        t.cancel();
                        if i.fence
                            .expired(Instant::now(), self.config.kv_cancel_fence_timeout())
                        {
                            self.elastic.imports.insert(k, i);
                            self.fence_kv_access();
                            return work + 1;
                        }
                    }
                    self.elastic.imports.insert(k, i);
                    continue;
                };
                let (_, storage) = i.transfer.take().unwrap();
                if storage.is_quarantined() || self.layouts.access_lost() {
                    self.fence_kv_access();
                    return work + 1;
                }
                if !i.abort {
                    if !done.is_ok() {
                        self.move_reply(MoveReceipt::Rejected(k));
                        continue;
                    }
                    let digest = i.request.checkpoint.payload_digest;
                    let sealed = i.request.checkpoint.sealed_seq;
                    let factory = self.output_factory.clone();
                    i.verifying = Some(self.pool.group(&self.stream_lane).spawn(move || {
                        // SAFETY: the DMA ticket completed before publication to
                        // this worker. Its region is held until decoding ends.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(storage.host_ptr()?, storage.len() as usize)
                        };
                        if sha256(bytes) != digest {
                            return None;
                        }
                        let mut image = MovePayload::decode(bytes)?;
                        drop(storage);
                        // Rebuild parser tables on the worker, before taking
                        // a control window from the destination replica.
                        let writer = if let Some(accepted) = sealed {
                            let saved = OutputCheckpoint::from_bytes(&image.output).ok()?;
                            if image.manifest.output.checkpoint != saved.digest() {
                                return None;
                            }
                            image.output = Vec::new();
                            let prepared = PreparedWriter::from_cut(
                                saved,
                                factory.as_ref(),
                                &image.model,
                                &image.init,
                                k.owner_epoch,
                                image.manifest.execution.receipt.cut.generated_count,
                                accepted,
                            )
                            .ok()?;
                            if prepared.binding().req_id != k.req.0 {
                                return None;
                            }
                            Some(Box::new(prepared))
                        } else {
                            None
                        };
                        Some(VerifiedMove { image, writer })
                    }));
                }
                work += 1;
            }
            if let Some(task) = &mut i.verifying {
                let std::task::Poll::Ready(image) =
                    poll_job(task, self.recovery_waker.lock().as_ref())
                else {
                    self.elastic.imports.insert(k, i);
                    continue;
                };
                i.verifying = None;
                if !i.abort {
                    let Some(image) = image else {
                        self.move_reply(MoveReceipt::Rejected(k));
                        continue;
                    };
                    i.prepared = image.writer;
                    i.verified = Some(Box::new(image.image));
                }
                work += 1;
            }
            if i.ready {
                self.drive_writer_attach(&mut i);
            }
            let mutating = if i.abort {
                i.ready
            } else {
                i.verified.is_some() || (i.activation && i.prepared.is_none())
            };
            if mutating {
                let now = Instant::now();
                let expired = if i.abort {
                    i.fence.expired(now, self.config.kv_cancel_fence_timeout())
                } else {
                    i.window.expired(now, self.config.rpc_timeout)
                };
                let window = if expired || !self.current_key(k) {
                    Err(keel_engine::RejectReason::Invalid)
                } else if i.window.retry_at.is_some_and(|at| now < at) || !used.insert(k.replica) {
                    self.elastic.imports.insert(k, i);
                    continue;
                } else {
                    self.replicas
                        .get_mut(&k.replica)
                        .unwrap()
                        .replica
                        .poll_cut_window()
                };
                match window {
                    Ok(true) => {}
                    Ok(false) => {
                        waiting.insert(k.replica);
                        self.elastic.imports.insert(k, i);
                        continue;
                    }
                    Err(keel_engine::RejectReason::Busy) => {
                        i.window.retry(now);
                        self.elastic.imports.insert(k, i);
                        continue;
                    }
                    Err(keel_engine::RejectReason::Lost) => {
                        self.fence_kv_access();
                        return work + 1;
                    }
                    Err(_) if i.abort => {
                        self.fence_kv_access();
                        return work + 1;
                    }
                    Err(_) if i.ready => {
                        i.abort = true;
                        self.elastic.imports.insert(k, i);
                        self.move_reply(MoveReceipt::Failed(k));
                        work += 1;
                        continue;
                    }
                    Err(_) => {
                        self.move_reply(MoveReceipt::Rejected(k));
                        work += 1;
                        continue;
                    }
                }
            }
            if !i.abort && i.verified.is_some() {
                if self.install_import(&mut i).is_none() {
                    if self.kv_fence != KvFence::Open {
                        return work + 1;
                    }
                    self.move_reply(MoveReceipt::Rejected(k));
                    continue;
                }
                work += 1;
            }
            if i.abort {
                if i.ready {
                    match self
                        .replicas
                        .get_mut(&k.replica)
                        .map(|r| r.replica.runtime.abort_import(k.req.0))
                    {
                        Some(Ok(())) => {}
                        None | Some(Err(keel_engine::RejectReason::Lost)) => {
                            self.fence_kv_access();
                            return work + 1;
                        }
                        Some(Err(_)) => {
                            i.window.retry(Instant::now());
                            let expired = i
                                .fence
                                .expired(Instant::now(), self.config.kv_cancel_fence_timeout());
                            self.elastic.imports.insert(k, i);
                            if expired {
                                self.fence_kv_access();
                                return work + 1;
                            }
                            continue;
                        }
                    }
                }
                if i.activation {
                    self.send_finish_lease(k.req, k.lease, Some("aborted".into()));
                }
                self.move_reply(MoveReceipt::Aborted(k));
                continue;
            }
            if i.ready && !i.reported {
                if i.prepared.is_some() {
                    let addr = resolve_ingress(&self.link, &i.request.ingress);
                    if addr.peer != Peer::LOCAL && self.link.session(addr.peer).is_none() {
                        self.elastic.imports.insert(k, i);
                        continue;
                    }
                }
                self.move_reply(MoveReceipt::Ready(ImportMoveDone {
                    key: k,
                    digest: i.request.checkpoint.digest,
                }));
                i.reported = true;
            }
            if i.activation && i.prepared.is_none() {
                self.activate_move(i);
                continue;
            }
            self.elastic.imports.insert(k, i);
        }
        // A cancelled job can disappear before the engine becomes quiet.
        // Do not leave an unused barrier installed for its entire lifetime.
        for id in self.elastic.windows.difference(&waiting) {
            if let Some(r) = self.replicas.get_mut(id) {
                r.replica.cancel_cut_window();
            }
        }
        self.elastic.windows = waiting;
        let mut closed = Vec::new();
        for (&id, w) in &mut self.elastic.writers {
            let writer = &mut w.writer;
            match writer.flush(
                self.config.max_outbound_pending_frames,
                self.config.max_outbound_pending_bytes,
            ) {
                Ok(n) => {
                    work += n;
                    if writer.is_closed() {
                        closed.push((id, None));
                    }
                }
                Err(_) => closed.push((id, Some(w.key.replica))),
            }
        }
        for (id, replica_id) in closed {
            self.elastic.writers.remove(&id);
            if replica_id.is_some() {
                self.on_cancel(CancelOnNodeMsg {
                    req_id: id,
                    replica_id,
                });
            }
        }
        work
    }
}

#[test]
fn disconnect_revokes_unsubmitted_checkpoint_without_fencing_workspace() {
    let (mut node, _router) = super::recovery::tests::fixture();
    let key = MoveKey {
        req: ReqId(11),
        sequence: 1,
        owner_epoch: 1,
        lease: RouterLeaseId(7),
        replica: node.replica_ids()[0],
        replica_epoch: 0,
        generation: 0,
        node: node.node_id.unwrap(),
        incarnation: node.config.incarnation,
    };
    let (tx, result) = std::sync::mpsc::channel();
    node.elastic.resolving.insert(
        key,
        Resolving {
            _interest: Arc::new(()),
            result,
            deadline: Instant::now() + Duration::from_secs(1),
        },
    );
    node.mark_router_peer_lost();
    assert!(tx.send(None).is_err());
    assert!(node.elastic.idle());
    assert!(!node.kv_access_lost());
}

#[cfg(test)]
fn staging_fixture() -> (NodeMaster, Endpoint, MoveKey) {
    let (mut node, router) = super::recovery::tests::fixture();
    let replica = node.replica_ids()[0];
    let key = MoveKey {
        req: ReqId(11),
        sequence: 1,
        owner_epoch: 0,
        lease: RouterLeaseId(7),
        replica,
        replica_epoch: 0,
        generation: 0,
        node: node.node_id.unwrap(),
        incarnation: node.config.incarnation,
    };
    let backing = host(&node.fabric, 64).unwrap();
    node.elastic.reserved = 64;
    node.elastic.sources.insert(
        key,
        Source {
            fence: CancelFence::default(),
            cut: CutRequest::default(),
            request: FreezeMoveReq {
                key,
                prompt: true,
                min_cursor: 0,
                direct: false,
                reservation: 64,
                max_requests: 1,
                max_bytes: 64,
            },
            freezing: true,
            charged_bytes: 64,
            backing: Some(backing),
            payload: None,
            staging: None,
            seal: None,
            old: None,
            receipt: None,
            storage: None,
            ticket: None,
            host_bytes: 64,
            payload_budget: 0,
            sealed: false,
            thaw: false,
            cancel: false,
            retire: false,
        },
    );
    (node, router, key)
}

#[test]
fn recovery_waits_for_checkpoint_dma_receipt() {
    let (mut node, _router, key) = staging_fixture();
    let replica = key.replica;
    let backing = node.elastic.sources[&key].backing.clone().unwrap();
    let ticket = submit(
        &node.fabric,
        vec![Transfer::new(
            Loc::span(host(&node.fabric, 64).unwrap(), 0, 64),
            Loc::span(backing.clone(), 0, 64),
        )],
    )
    .unwrap();
    node.elastic.sources.get_mut(&key).unwrap().ticket = Some(ticket);
    node.handle_move(MoveCommand::Retire(key));
    assert!(node.replica_dma_pending(replica));
    let until = Instant::now() + Duration::from_secs(2);
    while node.replica_dma_pending(replica) {
        node.drive_elastic();
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    assert_eq!(node.checkpoint_count(), 0);
    assert_eq!(node.elastic.reserved, 0);
}

#[test]
fn repeated_abort_does_not_extend_the_reader_fence() {
    let mut fence = CancelFence::default();
    let start = Instant::now();
    let grace = Duration::from_millis(100);
    assert!(!fence.expired(start, grace));
    assert!(!fence.expired(start + grace / 2, grace));
    assert!(fence.expired(start + grace, grace));
}

#[test]
fn all_declared_ranks_and_every_partition_must_fit_the_grant() {
    use keel_engine_mock::MockConfig;
    use keel_pages::Geometry;
    let (node, _router) = super::recovery::tests::fixture();
    let caps = MockConfig {
        ranks: 4,
        slot_bytes: 128,
        ..Default::default()
    }
    .capabilities();
    let spec = &caps.kv_kinds[0];
    let mut ranks: Vec<_> = spec
        .ranks
        .iter()
        .map(|r| {
            let parts: Vec<_> = r.parts.iter().map(|p| p.len).collect();
            RankPlace::local(
                r.rank,
                host(&node.fabric, 512).unwrap(),
                Geometry::packed(&parts, 0, 1),
            )
        })
        .collect();
    assert!(valid_ranks(&ranks, spec, 4));
    assert!(!valid_ranks(&ranks, spec, 5));
    assert!(!valid_ranks(&ranks[..3], spec, 4));
    ranks[3].rank = 2;
    assert!(!valid_ranks(&ranks, spec, 4));
    ranks[3].rank = 3;
    ranks[3].geometry = Geometry::single(0, 128, 127);
    assert!(!valid_ranks(&ranks, spec, 4));
}

#[test]
fn direct_pages_check_both_part_widths_and_the_final_slot_extent() {
    use keel_pages::Geometry;
    let mut pages = DirectPages {
        kind: KindId(0),
        rank: 3,
        descriptor: Vec::new(),
        indices: vec![1, 0, 3],
        parts: vec![
            PartWire {
                base: 0,
                stride: 16,
                len: 16,
            },
            PartWire {
                base: 64,
                stride: 32,
                len: 32,
            },
        ],
    };
    let dst = Geometry::packed(&[16, 32], 0, 8);
    assert!(source_geometry(&pages, &dst, 192).is_some());
    assert!(source_geometry(&pages, &dst, 191).is_none());
    assert!(source_geometry(&pages, &Geometry::packed(&[32, 16], 0, 8), 192).is_none());
    pages.indices[0] = u32::MAX;
    assert!(source_geometry(&pages, &dst, u64::MAX).is_none());
    pages.indices.clear();
    assert!(source_geometry(&pages, &dst, 192).is_none());
}

#[test]
fn retire_and_disconnect_keep_running_staging_charged_until_result_is_dropped() {
    for disconnect in [false, true] {
        let (mut node, _router, key) = staging_fixture();
        let (start, started) = std::sync::mpsc::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let backing = node.elastic.sources[&key].backing.clone().unwrap();
        let task = node.pool.group(&node.stream_lane).spawn(move || {
            start.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(4)).unwrap();
            drop(backing);
            None
        });
        node.elastic.sources.get_mut(&key).unwrap().staging = Some(task);
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        if disconnect {
            node.mark_router_peer_lost();
            assert!(!node.kv_access_lost());
            assert!(node.reregister().unwrap().is_none());
        } else {
            node.handle_move(MoveCommand::Retire(key));
            node.handle_move(MoveCommand::Retire(key));
        }
        node.drive_elastic();
        assert_eq!(node.elastic.reserved, 64);
        assert_eq!(node.checkpoint_count(), 1);
        assert!(node.elastic.history.is_empty());
        release.send(()).unwrap();
        let until = Instant::now() + Duration::from_secs(2);
        while !node.elastic.idle() {
            node.drive_elastic();
            assert!(Instant::now() < until);
            std::thread::yield_now();
        }
        assert_eq!(node.elastic.reserved, 0);
        assert_eq!(node.elastic.history.len(), 1);
        assert!(matches!(node.elastic.history.front(), Some(MoveReceipt::Retired(k)) if *k == key));
        assert!(!node.kv_access_lost());
    }
}

#[test]
fn registration_does_not_ack_a_duplicate_or_drop_credit_before_a_late_cancel() {
    for thaw in [true, false] {
        let (mut node, _router, k) = staging_fixture();
        let source = node.elastic.sources.get_mut(&k).unwrap();
        source.freezing = false;
        let request = source.request.clone();
        let region = source.backing.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        source.staging = Some(node.pool.group(&node.stream_lane).spawn(move || {
            rx.recv_timeout(Duration::from_secs(4)).unwrap();
            Some(Staged::Allocated(region))
        }));
        let before = node.elastic.history.len();
        node.handle_move(MoveCommand::Reserve(request.clone()));
        node.handle_move(MoveCommand::Freeze(request));
        if thaw {
            node.handle_move(MoveCommand::Thaw(k));
        } else {
            node.handle_move(MoveCommand::Retire(k));
        }
        node.drive_elastic();
        assert_eq!(node.elastic.reserved, 64);
        assert_eq!(node.elastic.history.len(), before);
        assert!(!node.elastic.sources[&k].freezing);
        tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while !node.elastic.idle() {
            node.drive_elastic();
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(node.elastic.reserved, 0);
        assert_eq!(node.elastic.history.len(), 1);
        match node.elastic.history.front().unwrap() {
            MoveReceipt::Thawed(key) if thaw => assert_eq!(key, &k),
            MoveReceipt::Retired(key) if !thaw => assert_eq!(key, &k),
            _ => panic!("unexpected move receipt"),
        }
    }
}

#[test]
fn busy_window_retries_do_not_postpone_the_absolute_phase_deadline() {
    let now = Instant::now();
    let mut wait = CutWait::default();
    let timeout = Duration::from_millis(100);
    assert!(!wait.expired(now, timeout));
    for offset in (0..100).step_by(2) {
        let at = now + Duration::from_millis(offset);
        wait.retry(at);
        assert!(!wait.expired(at, timeout));
        assert!(wait.retry_at.unwrap() > at);
    }
    assert!(wait.expired(now + timeout, timeout));
}

#[cfg(test)]
fn import_fixture(k: MoveKey) -> Import {
    use keel_engine_protocol::elastic::{CutPhase, CutSummary};
    let request = ImportMoveReq {
        key: k,
        dispatch: 1,
        peer: "loopback:source".into(),
        ingress: super::recovery::tests::decode_job(k.req).ingress,
        page_tables: vec![],
        boundary_slots: vec![],
        private_slots: vec![],
        checkpoint: FreezeMoveDone {
            key: MoveKey {
                node: NodeId(2),
                ..k
            },
            cut: CutSummary {
                phase: CutPhase::Prompt,
                prompt_len: 1,
                generated_count: 0,
                kv_cursor: 0,
                protected_end: 0,
                pending_sample: None,
                state_digest: [0; 32],
            },
            directive: Default::default(),
            digest: [0; 32],
            sealed_seq: None,
            descriptor: vec![],
            payload_digest: [0; 32],
            payload_bytes: 64,
            bytes: 64,
            direct: vec![],
        },
    };
    Import {
        fence: CancelFence::default(),
        request,
        transfer: None,
        verifying: None,
        verified: None,
        confirmed: None,
        window: CutWait::default(),
        prepared: None,
        deferred: None,
        tx: None,
        usage: None,
        factory: None,
        ready: false,
        reported: false,
        activation: false,
        abort: false,
    }
}

#[test]
fn decode_tier_change_waits_for_local_activation() {
    let (mut node, _router, k) = staging_fixture();
    node.elastic.release(k);
    let rep = node.replicas.get_mut(&k.replica).unwrap();
    rep.role = ReplicaRole::Decode;
    rep.tier = Some(keel_router::TierId::new("fast"));
    let change = SetReplicaRoleCmd {
        restart: false,
        node_id: k.node,
        incarnation: k.incarnation,
        replica_id: k.replica,
        generation: k.generation + 1,
        role: ReplicaRole::Decode,
        tier: Some(keel_router::TierId::new("other")),
        extra_config_json: None,
        capabilities: None,
        receipt: None,
        kv_extent_action: None,
        updated_region_exports: vec![],
        active_slots_per_kind: vec![],
    };
    let mut import = import_fixture(k);
    import.reported = true;
    import.ready = true;
    import.activation = true;
    node.elastic.imports.insert(k, import);
    node.on_set_replica_role(change.clone());
    assert_eq!(node.replicas[&k.replica].role_generation, k.generation);
    node.elastic.imports.remove(&k);
    node.elastic.advancing.insert(k, (4, [0; 32]));
    node.on_set_replica_role(change.clone());
    assert_eq!(node.replicas[&k.replica].role_generation, k.generation);
    node.elastic.advancing.remove(&k);
    node.on_set_replica_role(change);
    assert_eq!(node.replicas[&k.replica].role_generation, k.generation + 1);
}

#[test]
fn cancelled_verification_cannot_ack_before_the_host_reader_exits() {
    let (mut node, _router, k) = staging_fixture();
    let region = node.elastic.sources[&k].backing.clone().unwrap();
    node.elastic.release(k);
    let (start, started) = std::sync::mpsc::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let reading = region.clone();
    let task = node.pool.group(&node.stream_lane).spawn(move || {
        start.send(()).unwrap();
        wait.recv_timeout(Duration::from_secs(4)).unwrap();
        drop(reading);
        None
    });
    started.recv_timeout(Duration::from_secs(3)).unwrap();
    let mut import = import_fixture(k);
    import.verifying = Some(task);
    node.elastic.imports.insert(k, import);
    node.handle_move(MoveCommand::Abort(k));
    node.drive_elastic();
    assert_eq!(node.inactive_import_count(), 1);
    assert!(node.elastic.history.is_empty());
    release.send(()).unwrap();
    let until = Instant::now() + Duration::from_secs(2);
    while !node.elastic.idle() {
        node.drive_elastic();
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    assert_eq!(node.elastic.history.len(), 1);
    assert!(matches!(node.elastic.history.front(), Some(MoveReceipt::Aborted(old)) if *old == k));
    assert!(!node.kv_access_lost());
}

#[test]
fn duplicate_import_cannot_publish_or_activate_an_unreported_or_aborting_slot() {
    let (mut node, mut router, k) = staging_fixture();
    node.elastic.release(k);
    let mut i = import_fixture(k);
    i.ready = true;
    let req = i.request.clone();
    let done = ImportMoveDone {
        key: k,
        digest: req.checkpoint.digest,
    };
    node.elastic.imports.insert(k, i);
    for (reported, abort) in [(false, false), (true, true)] {
        let i = node.elastic.imports.get_mut(&k).unwrap();
        i.reported = reported;
        i.abort = abort;
        node.handle_move(MoveCommand::Import(req.clone()));
        node.handle_move(MoveCommand::Activate(done));
        assert!(!node.elastic.imports[&k].activation);
        assert!(router.poll().is_none());
        assert!(node.outbound_ctrl.is_empty());
    }
    node.elastic.imports.get_mut(&k).unwrap().abort = false;
    node.handle_move(MoveCommand::Import(req));
    node.handle_move(MoveCommand::Activate(done));
    assert!(node.elastic.imports[&k].activation);
    assert!(router.poll().is_some() || !node.outbound_ctrl.is_empty());
}

#[cfg(test)]
fn prepared_writer(node: &mut NodeMaster, k: MoveKey) -> Box<PreparedWriter> {
    use keel_tokenize::{TokenRole, Tokenizer};
    let tok = Tokenizer::from_json(&keel_tokenize::mock_tokenizer(&[]).to_string()).unwrap();
    let init = || keel_stream::StreamInit {
        parser: Box::new(keel_render::TextOutput::new(Vec::new())),
        detokenizer: tok.detokenizer(|_| TokenRole::Text).unwrap(),
        stop: Vec::new(),
    };
    let sink = Arc::new(EncodingChunkSink::new(
        ResponseTarget {
            req_id: k.req.0,
            model: "test".into(),
            envelope: super::recovery::tests::decode_job(k.req).envelope,
            stream: true,
            include_usage: false,
            prompt_usage: Default::default(),
            created_at: Some(1),
        },
        node.chunk_queue.clone(),
    ));
    node.streams
        .admit(k.req.0, init(), Default::default(), sink.clone());
    let factory = factory_digest("test", b"test");
    let pending = sink
        .begin_seal(&mut node.streams, 1, factory, 0, &mut VecDeque::new())
        .unwrap();
    let saved = pending
        .seal_and_export(WriterSealed {
            req_id: k.req.0,
            owner_epoch: 1,
            accepted_seq: 0,
            terminal_accepted: false,
        })
        .unwrap();
    Box::new(PreparedWriter::restore(saved, factory, init(), k.owner_epoch).unwrap())
}

#[test]
fn attachment_is_private_until_device_activation_and_cancellation_releases_the_channel() {
    let (mut node, mut gateway, source) = staging_fixture();
    node.elastic.release(source);
    let k = MoveKey {
        owner_epoch: 2,
        ..source
    };
    let mut i = import_fixture(k);
    i.prepared = Some(prepared_writer(&mut node, k));
    i.request.ingress.proc_name = node.link.name().into();
    i.request.ingress.ep_id = gateway.addr().ep.0;
    i.ready = true;
    i.reported = true;
    i.activation = true;
    let binding = i.prepared.as_ref().unwrap().binding();
    node.drive_writer_attach(&mut i);
    let Some(Incoming::StreamOpen(first)) = gateway.poll() else {
        panic!("first open")
    };
    let mut ack = WriterAttached {
        binding,
        stream_id: first.id().id,
        accepted: false,
    };
    node.elastic.imports.insert(k, i);
    node.writer_attached(node.endpoint.addr(), ack);
    assert_eq!(node.elastic.attaching.len(), 1);
    node.writer_attached(gateway.addr(), ack);
    assert!(node.elastic.attaching.is_empty());
    let mut i = node.elastic.imports.remove(&k).unwrap();
    assert!(i.tx.is_none());
    let phase_start = i.window.since.unwrap();
    assert!(i.window.retry_at.is_some());
    i.window.retry_at = None;
    node.drive_writer_attach(&mut i);
    assert_eq!(i.window.since, Some(phase_start));
    let Some(Incoming::StreamEnd { .. }) = gateway.poll() else {
        panic!("close")
    };
    let Some(Incoming::StreamOpen(second)) = gateway.poll() else {
        panic!("retry")
    };
    node.elastic.imports.insert(k, i);
    ack.accepted = true;
    node.writer_attached(gateway.addr(), ack);
    assert!(node.elastic.imports[&k].confirmed.is_none());
    ack.stream_id = second.id().id;
    node.writer_attached(gateway.addr(), ack);
    node.writer_attached(gateway.addr(), ack);
    assert!(node.elastic.attaching.is_empty());
    assert!(node.elastic.imports[&k].confirmed.is_some());
    node.drive_stream_feedback();
    assert!(node.streams.get(k.req.0).is_none());
    assert!(gateway.poll().is_none());
    node.handle_move(MoveCommand::Abort(k));
    let mut i = node.elastic.imports.remove(&k).unwrap();
    node.drive_writer_attach(&mut i);
    assert!(i.confirmed.is_none());
    assert!(matches!(gateway.poll(), Some(Incoming::StreamEnd { .. })));
    assert!(node.streams.get(k.req.0).is_none());
}

#[test]
fn pending_writer_ack_timeout_releases_the_stream_index_and_fails_once() {
    let (mut node, mut gateway, source) = staging_fixture();
    node.elastic.release(source);
    let k = MoveKey {
        owner_epoch: 2,
        ..source
    };
    let mut i = import_fixture(k);
    i.prepared = Some(prepared_writer(&mut node, k));
    i.request.ingress.proc_name = node.link.name().into();
    i.request.ingress.ep_id = gateway.addr().ep.0;
    i.ready = true;
    i.reported = true;
    i.activation = true;
    node.drive_writer_attach(&mut i);
    let Some(Incoming::StreamOpen(_rx)) = gateway.poll() else {
        panic!("open")
    };
    i.window.since = Some(Instant::now() - node.config.rpc_timeout);
    node.drive_writer_attach(&mut i);
    node.drive_writer_attach(&mut i);
    assert!(i.abort && i.tx.is_none());
    assert!(node.elastic.attaching.is_empty());
    assert!(
        matches!(&node.elastic.history.make_contiguous()[..], [MoveReceipt::Failed(key)] if *key == k)
    );
}

#[test]
fn restored_writer_observes_disconnect_and_reports_failure_before_first_frame() {
    for disconnect in [true, false] {
        let (mut node, mut gateway, source) = staging_fixture();
        node.elastic.release(source);
        let k = MoveKey {
            owner_epoch: 2,
            ..source
        };
        let prepared = prepared_writer(&mut node, k);
        let binding = prepared.binding();
        let tx = node
            .endpoint
            .open_stream(gateway.addr(), &ATTACH_WRITER, binding, Default::default())
            .unwrap();
        let Some(Incoming::StreamOpen(rx)) = gateway.poll() else {
            panic!("open")
        };
        let ack = WriterAttached {
            binding,
            stream_id: rx.id().id,
            accepted: true,
        };
        let writer = AttachedWriter::attach(
            *prepared,
            ack,
            tx,
            &mut node.streams,
            node.chunk_queue.clone(),
        )
        .unwrap();
        node.elastic.writers.insert(
            k.req,
            LiveWriter {
                key: k,
                writer,
                ingress: super::recovery::tests::decode_job(k.req).ingress,
                model: "test".into(),
                init: vec![],
            },
        );
        if disconnect {
            drop(rx);
            node.drive_elastic();
        } else {
            node.fail_decode_stream(
                k.req,
                &ApiError::unavailable("replica_dead", "replica unavailable"),
            );
            node.drive_elastic();
            let Some(Incoming::StreamItem { item, .. }) = gateway.poll() else {
                panic!("error")
            };
            let frame = item.take(&ATTACH_WRITER).unwrap();
            assert_eq!(frame.head.unwrap().status, 503);
            assert!(frame.is_final);
            assert!(String::from_utf8_lossy(&frame.payload).contains("replica_dead"));
        }
        assert!(node.elastic.writers.is_empty());
    }
}
