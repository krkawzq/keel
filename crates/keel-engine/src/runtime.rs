//! Shared, single-reactor runtime. Command ownership transfers on success only.
pub use crate::request::RequestReplica;
use crate::{
    ExternalAdmit, KindId, Notice, Output, Replica, ReplicaDefaults, ReplicaSchedMetrics, Request,
    SessionDriver, SlotRef,
};
use keel_engine_protocol::{
    AttemptId, AuxCancel, AuxSubmit, CacheAuthority, CacheSync, CancelReason, ExecutionRole,
    Notifier, PressureSample, Registration, RequestOutcome, RequestUsage, RingCommand, RingEvent,
    Ticket, TransferCommand, TransferReservation, TransferResult,
};
use keel_render::FinishReason;
use keel_runtime::{Cx, FdKey, Flow, Interest, Registrar, Source};
use keel_stream::{Feedback, RawTokenLogprob};
use parking_lot::Mutex;
use std::{
    collections::{HashMap, VecDeque},
    io,
    os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
    sync::Arc,
    time::{Duration, Instant},
};

pub use keel_engine_protocol::{CheckpointManifest, CutReceipt};

/// The writer owns the publication fence. Return None while feedback can still
/// change this boundary. A retry or terminal feedback invalidates the freeze.
pub trait OutputFence: Send + Sync {
    fn poll_sealed(
        &self,
        attempt: AttemptId,
        generated: u32,
    ) -> Result<Option<keel_engine_protocol::elastic::Output>, RejectReason>;
    fn thaw(&self, attempt: AttemptId);
}

#[derive(Clone, Default)]
pub struct CutRequest {
    pub owner_epoch: u64,
    /// Omit only for a synchronous sink with no outstanding parser or writer work.
    pub output: Option<Arc<dyn OutputFence>>,
}

pub struct SlotRequest {
    pub admission: Admission,
    pub owner_epoch: u64,
    /// Manifest ID acknowledged by the output restorer for an asynchronous sink.
    pub output_ack: Option<[u8; 32]>,
}

pub struct ExportedCut {
    pub manifest: CheckpointManifest,
    pub state_bytes: Vec<u8>,
}

macro_rules! optional_cut_controls {
    () => {
        fn begin_freeze(
            &mut self,
            _seq: u64,
            _cut: $crate::CutRequest,
        ) -> Result<(), $crate::RejectReason> {
            Err($crate::RejectReason::Unsupported)
        }
        fn poll_frozen(&mut self) -> Result<Option<$crate::CutReceipt>, $crate::RejectReason> {
            Err($crate::RejectReason::Unsupported)
        }
        fn export_cut(&mut self, _seq: u64) -> Result<$crate::ExportedCut, $crate::RejectReason> {
            Err($crate::RejectReason::Unsupported)
        }
        fn thaw(&mut self, _seq: u64) -> Result<(), $crate::RejectReason> {
            Err($crate::RejectReason::Unsupported)
        }
        fn import_inactive(
            &mut self,
            _target: $crate::SlotRequest,
            _manifest: &$crate::CheckpointManifest,
            _state: &[u8],
        ) -> Result<(), $crate::RejectReason> {
            Err($crate::RejectReason::Unsupported)
        }
        fn activate_imported(
            &mut self,
            _seq: u64,
            _owner_epoch: u64,
        ) -> Result<(), $crate::RejectReason> {
            Err($crate::RejectReason::Unsupported)
        }
        fn abort_import(&mut self, _seq: u64) -> Result<(), $crate::RejectReason> {
            Err($crate::RejectReason::Unsupported)
        }
    };
}
pub(crate) use optional_cut_controls;

pub trait ReplicaRuntime: Send {
    optional_cut_controls!();
    fn attempt(&self, _id: u64) -> Option<AttemptId> {
        None
    }
    fn managed(&self) -> Option<&Replica> {
        None
    }
    fn managed_mut(&mut self) -> Option<&mut Replica> {
        None
    }
    fn registration(&self) -> &Registration;
    fn snapshot(&self) -> RuntimeSnapshot;
    /// All stream and ancillary access must be retired before a stop barrier.
    /// An opaque leased backend must explicitly attest physical quiescence.
    fn is_quiescent(&self) -> bool {
        self.registration().cache.authority == CacheAuthority::Private
            && self.snapshot().reservations == 0
    }
    /// Whether the driver can retire its current router binding without
    /// retaining external grants. Request retirement is checked separately.
    fn can_rebind(&self) -> bool {
        self.registration().cache.authority == CacheAuthority::Private && self.snapshot().ready
    }
    fn wait_fd(&self) -> BorrowedFd<'_>;
    fn next_deadline(&self) -> Option<Instant>;
    #[expect(
        clippy::result_large_err,
        reason = "Backpressure returns ownership of the original command without allocating on every retry"
    )]
    fn try_accept(&mut self, command: Command) -> Result<(), Rejected>;
    fn poll(&mut self, budget: PollBudget, out: &mut Vec<Notice>) -> PollState;
}
#[derive(Clone)]
pub enum ResourceGrant {
    Local,
    Private {
        permit: u64,
    },
    Leased {
        permit: u64,
        transfer: Option<TransferReservation>,
    },
    Managed(Box<ExternalAdmit>),
}
#[derive(Clone)]
pub struct Admission {
    pub attempt: AttemptId,
    pub role: ExecutionRole,
    pub request: Request,
    pub grant: ResourceGrant,
    pub deadline: Option<Instant>,
    pub continuation: Option<keel_engine_protocol::Continuation>,
    pub optional_frontier_loads: Vec<crate::LogicalCopy>,
    pub frontier_capture: bool,
    /// Trusted physical prompt keys after the router resolves the tenant namespace.
    pub prompt_keys: Option<(crate::Domain, Vec<crate::Key>)>,
}
impl Admission {
    pub fn local(request: Request) -> Self {
        Self {
            attempt: AttemptId {
                request_id: request.id.into(),
                ..Default::default()
            },
            role: ExecutionRole::Generate,
            request,
            grant: ResourceGrant::Local,
            deadline: None,
            continuation: None,
            optional_frontier_loads: Vec::new(),
            frontier_capture: false,
            prompt_keys: None,
        }
    }
}
pub enum Command {
    Admit(Box<Admission>),
    Cancel {
        attempt: AttemptId,
        reason: CancelReason,
    },
    Feedback {
        attempt: AttemptId,
        feedback: Feedback,
    },
    Consumed {
        attempt: AttemptId,
        retained: u32,
        committed: u32,
    },
    Grant {
        attempt: AttemptId,
        pages: Vec<(KindId, Vec<SlotRef>)>,
    },
    Denied(AttemptId),
    Loaded {
        ticket: crate::TicketId,
        ok: bool,
    },
    Transfer(TransferCommand),
    PeerTransfer(ExecutionRole, TransferCommand),
    TransferResult(TransferResult),
    AcknowledgeTransfer(keel_engine_protocol::TransferId),
    Aux(AuxSubmit),
    AuxCancel(AuxCancel),
    CacheSync(CacheSync),
    Tune(keel_scheduling::BatchTuning),
    Drain,
    Shutdown,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    Busy,
    Unsupported,
    Invalid,
    Lost,
}
pub struct Rejected {
    pub reason: RejectReason,
    pub command: Command,
}
impl std::fmt::Debug for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.reason.fmt(f)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct PollBudget {
    pub records: usize,
    pub bytes: usize,
    pub elapsed: Duration,
}
impl Default for PollBudget {
    fn default() -> Self {
        Self {
            records: 64,
            bytes: 1 << 20,
            elapsed: Duration::from_millis(2),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PollState {
    ReadyAgain,
    Waiting,
    Stopped,
}
#[derive(Clone, Debug, Default)]
pub struct RuntimeSnapshot {
    pub ready: bool,
    pub pressure: Option<PressureSample>,
    pub reservations: usize,
    pub queued_tokens: Option<u64>,
    pub step_tpot_us: Option<u32>,
    pub generation_tpot_us: Option<u32>,
    pub step: Option<ReplicaSchedMetrics>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifecycle {
    Draining,
    Lost,
    Stopped,
}

pub(crate) struct Wake {
    epoll: OwnedFd,
    pub signal: Notifier,
}
impl Wake {
    pub fn new(engine: BorrowedFd<'_>) -> io::Result<Self> {
        let signal = Notifier::new()?;
        // SAFETY: epoll_create1 returns a fresh fd on success.
        let raw = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        let epoll = unsafe { OwnedFd::from_raw_fd(raw) };
        for fd in [engine, signal.as_fd()] {
            let mut ev = libc::epoll_event {
                events: libc::EPOLLIN as _,
                u64: fd.as_raw_fd() as _,
            };
            // SAFETY: epoll and both inputs live through registration.
            if unsafe { libc::epoll_ctl(raw, libc::EPOLL_CTL_ADD, fd.as_raw_fd(), &mut ev) } != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(Self { epoll, signal })
    }
    pub fn detach(&self, engine: BorrowedFd<'_>) {
        // SAFETY: both descriptors are live and DEL ignores the event pointer.
        unsafe {
            libc::epoll_ctl(
                self.epoll.as_raw_fd(),
                libc::EPOLL_CTL_DEL,
                engine.as_raw_fd(),
                std::ptr::null_mut(),
            );
        }
    }
    pub fn fd(&self) -> BorrowedFd<'_> {
        self.epoll.as_fd()
    }
}

#[derive(Default)]
struct Boundaries {
    reported: u32,
    produced: u32,
    retained: u32,
    committed: u32,
    closed: bool,
    epoch: u32,
}
/// Exclusive publication gate. Cancellation closes this before touching the writer queue.
pub(crate) struct Ledger {
    pub attempt: AttemptId,
    pub deadline: Option<Instant>,
    pub prompt: u64,
    output: Arc<dyn Output>,
    state: Mutex<Boundaries>,
}
impl Ledger {
    pub fn new(a: &Admission) -> Self {
        Self {
            attempt: a.attempt,
            deadline: a.deadline,
            prompt: a.request.tokens.len() as u64,
            output: a.request.output.clone(),
            state: Mutex::new(Boundaries {
                epoch: a.attempt.output_epoch,
                produced: a.continuation.as_ref().map_or(0, |c| c.generated_g),
                ..Default::default()
            }),
        }
    }
    pub fn current(&self) -> AttemptId {
        AttemptId {
            output_epoch: self.state.lock().epoch,
            ..self.attempt
        }
    }
    pub fn produced(&self) -> u32 {
        self.state.lock().produced
    }
    pub fn consume(&self, retained: u32, committed: u32) -> bool {
        let mut s = self.state.lock();
        if retained < s.retained
            || retained > s.produced
            || committed < s.committed
            || committed > retained
        {
            return false;
        }
        s.retained = retained;
        s.committed = committed;
        true
    }
    pub fn rewind(&self, epoch: u32, from: usize) -> bool {
        let mut s = self.state.lock();
        if s.epoch.checked_add(1) != Some(epoch)
            || from < s.committed as usize
            || from > s.produced as usize
        {
            return false;
        }
        s.epoch = epoch;
        s.produced = from as u32;
        s.retained = from as u32;
        s.closed = false;
        true
    }
    pub fn publish_pending(&self, token: u32, logprob: Option<f32>) -> bool {
        let s = self.state.lock();
        if s.closed || s.produced != 1 {
            return false;
        }
        match logprob {
            None => self.output.append(s.epoch, &[token]),
            Some(logprob) => self.output.append_with_logprobs(
                s.epoch,
                &[token],
                &[Some(RawTokenLogprob {
                    logprob,
                    top_logprobs: vec![],
                })],
            ),
        }
    }
    pub fn usage(&self, cached: Option<u64>) -> RequestUsage {
        RequestUsage {
            prompt_tokens: self.prompt,
            generated_tokens: self.produced().into(),
            cached_tokens: cached,
            replayed_tokens: Some(0),
        }
    }
}
impl Output for Ledger {
    fn append(&self, e: u32, t: &[u32]) -> bool {
        self.append_with_logprobs(e, t, &[])
    }
    fn append_with_logprobs(&self, e: u32, t: &[u32], p: &[Option<RawTokenLogprob>]) -> bool {
        let mut s = self.state.lock();
        if s.closed || e != s.epoch {
            return false;
        }
        let Some(end) = s.produced.checked_add(t.len() as u32) else {
            return false;
        };
        let ok = self.output.append_with_logprobs(e, t, p);
        if ok {
            s.produced = end
        } else {
            s.closed = true
        }
        ok
    }
    fn waits_for_feedback(&self) -> bool {
        self.output.waits_for_feedback()
    }
    fn finish_batch(
        &self,
        e: u32,
        t: &[u32],
        p: &[Option<RawTokenLogprob>],
        reason: FinishReason,
    ) -> bool {
        let mut s = self.state.lock();
        if s.closed || e != s.epoch {
            return false;
        }
        let Some(end) = s.produced.checked_add(t.len() as u32) else {
            return false;
        };
        s.closed = true;
        let ok = self.output.finish_batch(e, t, p, reason);
        if ok {
            s.produced = end
        }
        ok
    }
    fn finish(&self, e: u32, reason: FinishReason) -> bool {
        let mut s = self.state.lock();
        if s.closed || e != s.epoch {
            return false;
        }
        s.closed = true;
        self.output.finish(e, reason)
    }
    fn abort_epoch(&self, e: u32) {
        let mut s = self.state.lock();
        if !s.closed && s.epoch == e {
            s.closed = true;
            self.output.abort_epoch(e)
        }
    }
}
pub(crate) fn outcome(f: FinishReason) -> RequestOutcome {
    match f {
        FinishReason::Abort => RequestOutcome::Cancelled,
        FinishReason::Eos => RequestOutcome::Eos,
        FinishReason::Stop => RequestOutcome::Stop,
        FinishReason::Length => RequestOutcome::Length,
    }
}

pub(crate) fn check_admission(
    a: &Admission,
    driver: &SessionDriver,
) -> Result<crate::journal::BoundGeneration, RejectReason> {
    let r = driver.registration();
    if !r.roles.contains(&a.role) {
        return Err(RejectReason::Unsupported);
    }
    if a.request.id as u128 != a.attempt.request_id
        || a.deadline.is_some_and(|t| t <= Instant::now())
        || a.request.tokens.is_empty()
        || a.request.max_new_tokens == 0
        || a.request.tokens.len() > r.limits.max_prompt_tokens as usize
        || a.request.tokens.len() + a.request.max_new_tokens as usize
            > r.limits.max_context_tokens as usize
        || a.request.tokens.iter().any(|&t| t >= r.identity.vocab_size)
    {
        return Err(RejectReason::Invalid);
    }
    if a.request.top_logprobs.is_some()
        && driver
            .extensions()
            .lookup(
                "std",
                "scores",
                keel_engine_protocol::ExtensionScope::Generation,
                keel_engine_protocol::ExtensionDirection::NodeToEngine,
            )
            .is_none()
    {
        return Err(RejectReason::Unsupported);
    }
    let bound =
        crate::journal::generation(&a.request, driver).map_err(|_| RejectReason::Invalid)?;
    match (&a.grant, r.cache.authority) {
        (ResourceGrant::Local, _)
        | (ResourceGrant::Private { permit: 1.. }, CacheAuthority::Private)
        | (ResourceGrant::Leased { permit: 1.., .. }, CacheAuthority::Leased)
        | (ResourceGrant::Managed(_), CacheAuthority::Managed) => Ok(bound),
        _ => Err(RejectReason::Invalid),
    }
}

#[derive(Default)]
pub(crate) struct Sideband {
    feed: Option<(u64, u64)>,
    pub queue: VecDeque<RingCommand>,
    // Wire numbers are shared with locally scheduled steps and media.
    // Caller tickets remain stable across a failed ring push.
    wire_aux: HashMap<Ticket, Ticket>,
    wire_transfers: HashMap<Ticket, Ticket>,
    pub transfers: crate::TransferCoordinator,
    aux: HashMap<Ticket, AuxSubmit>,
    pub notices: Vec<Notice>,
    pub pressure: Option<PressureSample>,
}
impl Sideband {
    pub fn accept(&mut self, c: &Command, d: &mut SessionDriver) -> Result<(), RejectReason> {
        use RejectReason::*;
        let limits = d.effective_limits();
        if self.queue.len() >= limits.max_unretired_tickets as usize
            && !matches!(
                c,
                Command::AuxCancel(_)
                    | Command::TransferResult(_)
                    | Command::AcknowledgeTransfer(_)
            )
        {
            return Err(Busy);
        }
        let cmd = match c {
            Command::Aux(a) => {
                if self.aux.len() >= limits.max_aux_tasks.min(d.plan.aux.max_concurrency) as usize {
                    return Err(Busy);
                }
                if !d
                    .extensions()
                    .get(a.task_schema_id)
                    .is_some_and(|s| s.scope == keel_engine_protocol::ExtensionScope::Aux)
                    || a.ticket.0 == 0
                    || self.aux.contains_key(&a.ticket)
                    || a.dependencies.iter().any(|t| *t >= a.ticket)
                    || a.input_slices
                        .iter()
                        .map(|s| (s, false))
                        .chain(a.output_grants.iter().map(|s| (s, true)))
                        .any(|(s, w)| {
                            let Some((meta, _)) = d.pinned.get(&s.buffer_id) else {
                                return true;
                            };
                            s.generation != meta.generation
                                || s.validate().is_err()
                                || s.offset + s.byte_len > meta.byte_len
                                || if w {
                                    !meta.access.write
                                } else {
                                    !meta.access.read
                                }
                        })
                {
                    return Err(Invalid);
                }
                let overlaps =
                    |x: &keel_engine_protocol::BufferSlice,
                     y: &keel_engine_protocol::BufferSlice| {
                        x.buffer_id == y.buffer_id
                            && x.offset < y.offset + y.byte_len
                            && y.offset < x.offset + x.byte_len
                    };
                for (i, w) in a.output_grants.iter().enumerate() {
                    if a.input_slices
                        .iter()
                        .chain(&a.output_grants[..i])
                        .any(|s| overlaps(w, s))
                    {
                        return Err(Invalid);
                    }
                    if self.aux.values().any(|pending| {
                        pending
                            .input_slices
                            .iter()
                            .chain(&pending.output_grants)
                            .any(|s| overlaps(w, s))
                    }) {
                        return Err(Busy);
                    }
                }
                if self.aux.values().any(|pending| {
                    pending
                        .output_grants
                        .iter()
                        .any(|w| a.input_slices.iter().any(|s| overlaps(w, s)))
                }) {
                    return Err(Busy);
                }
                self.aux.insert(a.ticket, a.clone());
                RingCommand::AuxSubmit(a.clone())
            }
            Command::AuxCancel(a) => {
                if !self.aux.contains_key(&a.ticket) {
                    return Err(Invalid);
                }
                if self
                    .queue
                    .iter()
                    .any(|q| matches!(q,RingCommand::AuxCancel(x) if x.ticket==a.ticket))
                {
                    return Ok(());
                }
                RingCommand::AuxCancel(*a)
            }
            Command::CacheSync(s) if d.plan.cache.observation_feed => {
                RingCommand::CacheSync(s.clone())
            }
            Command::AcknowledgeTransfer(id) => {
                if self.transfers.acknowledge(*id) {
                    return Ok(());
                }
                return Err(Invalid);
            }
            Command::Transfer(t) | Command::PeerTransfer(_, t) => {
                let role = match c {
                    Command::PeerTransfer(role, _) => {
                        if d.plan.cache.authority != CacheAuthority::Leased
                            || !d.plan.roles.contains(role)
                        {
                            return Err(Unsupported);
                        }
                        Some(*role)
                    }
                    _ => None,
                };
                if d.plan.cache.authority == CacheAuthority::Private {
                    return Err(Unsupported);
                }
                if self.transfers.tracked() >= limits.max_transfer_grants as usize
                    && !self.transfers.contains(t.transfer_id)
                {
                    return Err(Busy);
                }
                if let Some(result) = self.transfers.begin_at(t, role).map_err(|_| Invalid)? {
                    self.notices.push(Notice::Transfer(result));
                    return Ok(());
                }
                if d.plan.cache.authority == CacheAuthority::Managed {
                    self.notices.push(Notice::Move(t.clone()));
                    return Ok(());
                }
                RingCommand::TransferCommand(t.clone())
            }
            Command::TransferResult(r) if d.plan.cache.authority == CacheAuthority::Managed => {
                self.transfers.complete(r).map_err(|_| Invalid)?;
                self.notices.push(Notice::Transfer(r.clone()));
                return Ok(());
            }
            _ => return Err(Unsupported),
        };
        self.queue.push_back(cmd);
        Ok(())
    }
    pub fn publish(
        &mut self,
        d: &mut SessionDriver,
    ) -> Result<usize, keel_engine_protocol::SubmitError> {
        use keel_engine_protocol::{SubmitError, ipc::codec};
        let Some(mut cmd) = self.queue.front().cloned() else {
            return Ok(0);
        };
        let aux_wire = |ticket: Ticket| {
            self.wire_aux
                .iter()
                .find_map(|(&wire, &external)| (external == ticket).then_some(wire))
        };
        match &mut cmd {
            RingCommand::AuxSubmit(a) => {
                a.ticket = d.wire.next_ticket()?;
                // FIFO publication means a missing earlier dependency has retired.
                a.dependencies = a
                    .dependencies
                    .iter()
                    .copied()
                    .filter_map(aux_wire)
                    .collect();
            }
            RingCommand::AuxCancel(a) => {
                a.ticket = aux_wire(a.ticket).ok_or_else(|| {
                    SubmitError::Invalid("cancel without a published task".into())
                })?;
            }
            RingCommand::TransferCommand(t) => t.ticket = d.wire.next_ticket()?,
            _ => {}
        }
        let size = codec::encode_command(&cmd)
            .map_err(|e| SubmitError::Invalid(e.into()))?
            .1
            .len();
        d.wire.submit_command(&cmd)?;
        match (self.queue.pop_front().unwrap(), cmd) {
            (RingCommand::AuxSubmit(a), RingCommand::AuxSubmit(b)) => {
                self.wire_aux.insert(b.ticket, a.ticket);
            }
            (RingCommand::TransferCommand(a), RingCommand::TransferCommand(b)) => {
                self.wire_transfers.insert(b.ticket, a.ticket);
            }
            _ => {}
        }
        Ok(size)
    }

    pub fn event(&mut self, e: RingEvent) -> Result<(), &'static str> {
        self.notices.push(match e {
            RingEvent::AuxDone(mut a) => {
                a.ticket = self
                    .wire_aux
                    .remove(&a.ticket)
                    .ok_or("unknown wire aux ticket")?;
                self.queue
                    .retain(|c| !matches!(c, RingCommand::AuxCancel(x) if x.ticket == a.ticket));
                let expected = self.aux.get(&a.ticket).ok_or("unknown aux ticket")?;
                if !a.readers_released
                    || expected.artifact_keys.len() != a.items.len()
                    || a.items
                        .iter()
                        .zip(&expected.artifact_keys)
                        .any(|(i, k)| i.artifact_id != k.artifact_id)
                {
                    return Err("aux release mismatch");
                }
                self.aux.remove(&a.ticket);
                Notice::Aux(a)
            }
            RingEvent::TransferResult(mut t) => {
                t.ticket = self
                    .wire_transfers
                    .remove(&t.ticket)
                    .ok_or("unknown wire transfer ticket")?;
                self.transfers.complete(&t)?;
                Notice::Transfer(t)
            }
            RingEvent::Pressure(p) => {
                if p.interval_ms == 0
                    || self.pressure.as_ref().is_some_and(|old| {
                        (p.incarnation, p.sequence) <= (old.incarnation, old.sequence)
                    })
                {
                    return Ok(());
                }
                self.pressure = Some(p.clone());
                Notice::Pressure(p)
            }
            RingEvent::CacheEvent(mut c) => {
                if let Some((incarnation, seq)) = self.feed {
                    if (c.feed_incarnation, c.sequence) <= (incarnation, seq) {
                        return Ok(());
                    }
                    if incarnation != c.feed_incarnation || seq.checked_add(1) != Some(c.sequence) {
                        c.gap_reset = true;
                        c.block_keys.clear();
                        c.kind = keel_engine_protocol::CacheEventKind::Reset;
                    }
                }
                self.feed = Some((c.feed_incarnation, c.sequence));
                Notice::Cache(c)
            }
            _ => return Err("unexpected event family"),
        });
        Ok(())
    }
    pub fn idle(&self) -> bool {
        self.queue.is_empty() && self.aux.is_empty() && self.transfers.active() == 0
    }
}

/// Control RPCs and child reaping stay off the node reactor.
#[derive(Default)]
pub(crate) struct Shutdown {
    pub requested: bool,
    worker: Option<std::sync::mpsc::Receiver<bool>>,
}
impl Shutdown {
    pub fn start(&mut self, mut driver: SessionDriver, wake: &Wake) {
        let (send, recv) = std::sync::mpsc::sync_channel(1);
        let signal = wake.signal.clone();
        self.worker = Some(recv);
        std::thread::spawn(move || {
            let ok = if driver.supervised_config().is_some() {
                driver.shutdown_fenced(true)
            } else {
                driver.shutdown(true)
            }
            .is_ok();
            drop(driver);
            let _ = send.send(ok);
            signal.notify();
        });
    }
    pub fn started(&self) -> bool {
        self.worker.is_some()
    }
    pub fn poll(&mut self, wake: &Wake, out: &mut Vec<Notice>) -> PollState {
        use std::sync::mpsc::TryRecvError;
        wake.signal.drain();
        match self.worker.as_ref().unwrap().try_recv() {
            Ok(success) => {
                out.push(Notice::Lifecycle(if success {
                    Lifecycle::Stopped
                } else {
                    Lifecycle::Lost
                }));
                PollState::Stopped
            }
            Err(TryRecvError::Empty) => PollState::Waiting,
            Err(TryRecvError::Disconnected) => PollState::Stopped,
        }
    }
}

pub struct StepReplica {
    shutdown: Shutdown,
    retiring: HashMap<u64, AttemptId>,
    deadlines: HashMap<u64, Instant>,
    pub inner: Replica,
    registration: Registration,
    wake: Wake,
    ledger: HashMap<u64, Arc<Ledger>>,
    defaults: ReplicaDefaults,
    side: Sideband,
    draining: bool,
    lost: bool,
}
impl StepReplica {
    pub fn new(mut inner: Replica) -> Result<Self, crate::ReplicaError> {
        let registration = inner
            .engine_client_mut()
            .ok_or(crate::ReplicaError::Draining)?
            .registration()
            .clone();
        let defaults = inner.runtime_defaults();
        let wake = Wake::new(inner.wait_fd()).map_err(crate::ReplicaError::Wake)?;
        Ok(Self {
            shutdown: Shutdown::default(),
            retiring: HashMap::new(),
            deadlines: HashMap::new(),
            inner,
            registration,
            wake,
            ledger: HashMap::new(),
            defaults,
            side: Sideband::default(),
            draining: false,
            lost: false,
        })
    }
    fn accept(&mut self, c: &Command) -> Result<(), RejectReason> {
        use RejectReason::*;
        if self.lost || self.shutdown.started() {
            return Err(Lost);
        }
        if (self.inner.profile_change_pending() || self.inner.needs_profile_restore())
            && !matches!(c, Command::Drain | Command::Shutdown)
        {
            return Err(Busy);
        }
        let lookup = |a: &AttemptId| {
            self.ledger
                .get(&(a.request_id as u64))
                .filter(|l| l.current() == *a)
                .ok_or(Invalid)
        };
        match c {
            Command::Admit(a) => {
                if let Some(r) = self.inner.profile_registration()
                    && (!r.roles.contains(&a.role)
                        || matches!(&a.grant, ResourceGrant::Managed(grant)
                            if grant.first_token.is_some() != (a.role == ExecutionRole::Consume)))
                {
                    return Err(Unsupported);
                }
                if self.draining
                    || self.ledger.len() >= self.registration.limits.max_active_requests as usize
                {
                    return Err(Busy);
                }
                check_admission(a, self.inner.engine_client_mut().ok_or(Lost)?)?;
                if a.continuation.is_some() {
                    return Err(Unsupported);
                }
                let id = a.request.id;
                if self.ledger.contains_key(&id) || self.retiring.contains_key(&id) {
                    return Err(Invalid);
                }
                let l = Arc::new(Ledger::new(a));
                let mut req = a.request.clone();
                req.output = l.clone();
                let result = match &a.grant {
                    ResourceGrant::Managed(x) => self.inner.submit_admitted_at_with_frontier(
                        req,
                        a.role == ExecutionRole::Produce,
                        (**x).clone(),
                        a.attempt.output_epoch,
                        a.optional_frontier_loads.clone(),
                        a.frontier_capture,
                        a.prompt_keys.as_ref(),
                        false,
                    ),
                    ResourceGrant::Local => match a.role {
                        ExecutionRole::Generate | ExecutionRole::Produce => self.inner.enqueue_at(
                            req,
                            a.role == ExecutionRole::Produce,
                            None,
                            a.attempt.output_epoch,
                        ),
                        _ => return Err(Unsupported),
                    },
                    _ => return Err(Invalid),
                };
                result.map_err(|e| {
                    let reason = match &e {
                        crate::ReplicaError::Dead(_) => Lost,
                        crate::ReplicaError::Busy(_)
                        | crate::ReplicaError::Cache(_)
                        | crate::ReplicaError::Draining
                        | crate::ReplicaError::Load
                        | crate::ReplicaError::Notify(_)
                        | crate::ReplicaError::Submit(_) => Busy,
                        crate::ReplicaError::Layout(
                            crate::LayoutError::Missing(_) | crate::LayoutError::InvalidTopology(_),
                        ) => Busy,
                        _ => Invalid,
                    };
                    if keel_observability::enabled() {
                        keel_observability::Event::new("engine", "engine.admission_rejected")
                            .req(id)
                            .warn()
                            .label(
                                "reject_reason",
                                match reason {
                                    Busy => "busy",
                                    Lost => "lost",
                                    Unsupported => "unsupported",
                                    Invalid => "invalid",
                                },
                            )
                            .text("reason", &e.to_string())
                            .emit();
                    }
                    reason
                })?;
                self.inner
                    .engine_client_mut()
                    .unwrap()
                    .journal
                    .attempts
                    .insert(id, a.attempt);
                if let Some(deadline) = a.deadline {
                    self.deadlines.insert(id, deadline);
                }
                self.ledger.insert(id, l);
            }
            Command::Cancel { attempt, .. } => {
                lookup(attempt)?;
                self.deadlines.remove(&(attempt.request_id as u64));
                self.inner.cancel(attempt.request_id as u64)
            }
            Command::Consumed {
                attempt,
                retained,
                committed,
            } => {
                if self.inner.inactive_import(attempt.request_id as u64) {
                    return Err(Invalid);
                }
                if !lookup(attempt)?.consume(*retained, *committed) {
                    return Err(Invalid);
                }
            }
            Command::Feedback { attempt, feedback } => {
                let l = lookup(attempt)?;
                if self.inner.inactive_import(attempt.request_id as u64) {
                    return Err(Invalid);
                }
                let request_id = match feedback {
                    Feedback::Retry { req, .. }
                    | Feedback::Stop { req, .. }
                    | Feedback::Fail { req, .. }
                    | Feedback::Done { req } => *req,
                };
                if request_id as u128 != attempt.request_id {
                    return Err(Invalid);
                }
                if let Feedback::Retry { epoch, from, .. } = feedback
                    && !l.rewind(*epoch, *from)
                {
                    return Err(Invalid);
                }
                self.inner
                    .feedback(attempt.request_id as u64, feedback.clone())
            }
            Command::Grant { attempt, pages } => {
                lookup(attempt)?;
                self.inner
                    .apply_grow(attempt.request_id as u64, pages.clone(), false)
            }
            Command::Denied(a) => {
                lookup(a)?;
                self.inner.apply_grow(a.request_id as u64, vec![], true)
            }
            Command::Loaded { ticket, ok } => self.inner.notify_shared_load(*ticket, *ok),
            Command::Tune(t) if self.defaults.accepts(*t) => {
                self.inner.tune_batch(&self.defaults, *t)
            }
            Command::Drain | Command::Shutdown => {
                self.draining = true;
                self.side
                    .notices
                    .push(Notice::Lifecycle(Lifecycle::Draining));
                self.inner.drain();
                if matches!(c, Command::Shutdown) {
                    self.shutdown.requested = true;
                    for &id in self.ledger.keys() {
                        self.inner.cancel(id)
                    }
                }
            }
            _ => self
                .side
                .accept(c, self.inner.engine_client_mut().ok_or(Lost)?)?,
        }
        Ok(())
    }
}
impl ReplicaRuntime for StepReplica {
    fn begin_freeze(&mut self, id: u64, cut: CutRequest) -> Result<(), RejectReason> {
        self.inner.begin_freeze(id, cut)
    }
    fn poll_frozen(&mut self) -> Result<Option<CutReceipt>, RejectReason> {
        self.inner.poll_frozen()
    }
    fn export_cut(&mut self, id: u64) -> Result<ExportedCut, RejectReason> {
        self.inner.export_cut(id)
    }
    fn thaw(&mut self, id: u64) -> Result<(), RejectReason> {
        self.inner.thaw(id)
    }
    fn import_inactive(
        &mut self,
        mut target: SlotRequest,
        m: &CheckpointManifest,
        state: &[u8],
    ) -> Result<(), RejectReason> {
        let a = &mut target.admission;
        let id = a.request.id;
        if self.draining
            || self.lost
            || self.shutdown.started()
            || self.ledger.contains_key(&id)
            || self.retiring.contains_key(&id)
            || self.ledger.len() >= self.registration.limits.max_active_requests as usize
        {
            return Err(RejectReason::Busy);
        }
        let ledger = Arc::new(Ledger::new(a));
        {
            let mut b = ledger.state.lock();
            b.produced = m.output.retained;
            b.reported = b.produced;
            b.retained = b.produced;
            b.committed = m.output.committed;
            // Session loss must not abort the incumbent's writer.
            b.closed = true;
        }
        a.request.output = ledger.clone();
        self.inner.import_inactive(target, m, state)?;
        if let Some(t) = ledger.deadline {
            self.deadlines.insert(id, t);
        }
        self.ledger.insert(id, ledger);
        Ok(())
    }
    fn activate_imported(&mut self, id: u64, epoch: u64) -> Result<(), RejectReason> {
        if self.draining
            || self
                .deadlines
                .get(&id)
                .is_some_and(|t| *t <= Instant::now())
        {
            return Err(RejectReason::Busy);
        }
        let ledger = self.ledger.get(&id).ok_or(RejectReason::Invalid)?;
        self.inner.activate_imported(id, epoch)?;
        ledger.state.lock().closed = false;
        Ok(())
    }
    fn abort_import(&mut self, id: u64) -> Result<(), RejectReason> {
        let inactive = self.inner.inactive_import(id);
        self.inner.abort_import(id)?;
        if inactive {
            self.ledger.remove(&id);
            self.deadlines.remove(&id);
        }
        Ok(())
    }
    fn attempt(&self, id: u64) -> Option<AttemptId> {
        self.ledger.get(&id).map(|l| l.current())
    }
    fn managed(&self) -> Option<&Replica> {
        Some(&self.inner)
    }
    fn managed_mut(&mut self) -> Option<&mut Replica> {
        Some(&mut self.inner)
    }
    fn registration(&self) -> &Registration {
        self.inner
            .profile_registration()
            .unwrap_or(&self.registration)
    }
    fn snapshot(&self) -> RuntimeSnapshot {
        RuntimeSnapshot {
            ready: !self.draining
                && !self.lost
                && !self.inner.stalled()
                && !self.inner.profile_change_pending()
                && !self.inner.needs_profile_restore(),
            reservations: self.ledger.len(),
            queued_tokens: Some(self.inner.queued_tokens()),
            pressure: self.side.pressure.clone(),
            step_tpot_us: std::num::NonZeroU32::new(self.inner.step_tpot_us()).map(|v| v.get()),
            generation_tpot_us: std::num::NonZeroU32::new(self.inner.generation_tpot_us())
                .map(|v| v.get()),
            step: Some(self.inner.sched_metrics()),
        }
    }
    fn is_quiescent(&self) -> bool {
        self.ledger.is_empty()
            && self.retiring.is_empty()
            && self.side.idle()
            && self.inner.quiescent()
    }
    fn wait_fd(&self) -> BorrowedFd<'_> {
        self.wake.fd()
    }
    fn next_deadline(&self) -> Option<Instant> {
        self.inner
            .next_deadline()
            .into_iter()
            .chain(self.deadlines.values().copied())
            .min()
    }
    fn try_accept(&mut self, c: Command) -> Result<(), Rejected> {
        self.accept(&c)
            .map_err(|reason| Rejected { reason, command: c })?;
        self.wake.signal.notify();
        Ok(())
    }
    fn poll(&mut self, budget: PollBudget, out: &mut Vec<Notice>) -> PollState {
        if self.shutdown.started() {
            return self.shutdown.poll(&self.wake, out);
        }
        if budget.records == 0 || budget.bytes == 0 || budget.elapsed.is_zero() {
            return PollState::ReadyAgain;
        }
        self.wake.signal.drain();
        let now = Instant::now();
        self.deadlines.retain(|&id, deadline| {
            if *deadline > now {
                return true;
            }
            self.inner.cancel(id);
            false
        });
        if let Some(d) = self.inner.engine_client_mut() {
            d.journal.handoffs.get_or_insert_default();
            d.budget = Some((budget, Instant::now()));
        }
        let was_recovering = !matches!(self.inner.recovery_status(), crate::RecoveryStatus::Online);
        let mut more = self.inner.poll_budgeted(budget.records);
        if was_recovering
            && matches!(self.inner.recovery_status(), crate::RecoveryStatus::Online)
            && self.side.idle()
        {
            self.lost = false;
            self.registration = self.inner.registration().clone();
        }
        for ledger in self.ledger.values() {
            let mut s = ledger.state.lock();
            if s.produced != s.reported {
                out.push(Notice::Progress {
                    attempt: AttemptId {
                        output_epoch: s.epoch,
                        ..ledger.attempt
                    },
                    produced: s.produced,
                });
                s.reported = s.produced;
            }
        }
        if let Some(d) = self.inner.engine_client_mut() {
            more |= !d.can_drive();
            d.budget = None;
        }
        if let Some(d) = self.inner.engine_client_mut() {
            for e in d.events.drain(..) {
                if self.side.event(e).is_err() {
                    self.lost = true
                }
            }
        }
        // Arm the reader first so a space notification cannot be consumed
        // between a failed push and returning Waiting.
        if !self.lost
            && (!self.inner.cut_window_active()
                || matches!(self.side.queue.front(), Some(RingCommand::AuxCancel(_))))
            && let Some(d) = self.inner.engine_client_mut()
        {
            match self.side.publish(d) {
                Ok(size) => more |= size != 0 && !self.side.queue.is_empty(),
                Err(keel_engine_protocol::SubmitError::Full) => {}
                Err(_) => self.lost = true,
            }
        }
        out.append(&mut self.side.notices);
        let mut transfers_active = None;
        for n in self.inner.take_notices() {
            let end = match &n {
                Notice::Finished {
                    id, reason, usage, ..
                } => Some((
                    *id,
                    outcome(*reason),
                    Some(u64::from(usage.hit) * u64::from(self.inner.capabilities().page_tokens)),
                )),
                Notice::Failed { id, .. } => Some((*id, RequestOutcome::Error, None)),
                Notice::Handoff { id, .. } => Some((*id, RequestOutcome::ProducedCut, None)),
                Notice::Dead { .. } => {
                    self.lost = true;
                    None
                }
                _ => None,
            };
            out.push(n);
            if let Some((id, outcome, cached)) = end
                && let Some(l) = self.ledger.remove(&id)
            {
                self.deadlines.remove(&id);
                if let Some(d) = self.inner.engine_client_mut() {
                    d.journal.attempts.remove(&id);
                }
                let mut usage = l.usage(cached);
                if outcome == RequestOutcome::ProducedCut {
                    usage.generated_tokens = 1;
                }
                if outcome == RequestOutcome::Error {
                    l.abort_epoch(l.current().output_epoch);
                }
                out.push(Notice::Terminal {
                    attempt: l.current(),
                    outcome,
                    usage,
                });
                if outcome == RequestOutcome::ProducedCut
                    || *transfers_active.get_or_insert_with(|| self.side.transfers.active() != 0)
                {
                    self.retiring.insert(id, l.current());
                } else {
                    out.push(Notice::Retired(l.current()));
                }
            }
        }
        if !self.lost && !self.retiring.is_empty() && self.side.idle() {
            if let Some(d) = self.inner.engine_client_mut() {
                for attempt in d.journal.released_handoffs.drain(..) {
                    let id = attempt.request_id as u64;
                    if self.retiring.get(&id) == Some(&attempt) {
                        self.retiring.remove(&id);
                        out.push(Notice::Retired(attempt));
                    }
                }
            }
            if self.inner.quiescent() {
                out.extend(self.retiring.drain().map(|(_, a)| Notice::Retired(a)));
            }
        }
        if self.lost {
            self.deadlines.clear();
            for (_, l) in self.ledger.drain() {
                l.abort_epoch(l.current().output_epoch);
                out.push(Notice::Terminal {
                    attempt: l.current(),
                    outcome: RequestOutcome::Error,
                    usage: l.usage(None),
                });
            }
            return PollState::Stopped;
        }
        if self.draining && self.ledger.is_empty() && self.side.idle() && self.inner.quiescent() {
            if self.shutdown.requested
                && let Some(client) = self.inner.take_drained_client()
            {
                self.shutdown.start(client, &self.wake);
                return PollState::Waiting;
            }
            PollState::Stopped
        } else if more {
            PollState::ReadyAgain
        } else {
            PollState::Waiting
        }
    }
}

/// Poll-driven `keel-runtime::Source` wrapping a `Replica` and forwarding emitted `Notice`s.
pub struct ReplicaSource<F, R = StepReplica> {
    replica: R,
    on_notices: F,
    fd_key: Option<FdKey>,
}

impl<R: ReplicaRuntime + 'static, F: FnMut(&mut R, Vec<Notice>) + 'static> ReplicaSource<F, R> {
    pub fn new(replica: R, on_notices: F) -> Self {
        Self {
            replica,
            on_notices,
            fd_key: None,
        }
    }

    pub fn replica(&self) -> &R {
        &self.replica
    }

    pub fn replica_mut(&mut self) -> &mut R {
        &mut self.replica
    }
}

impl<R: ReplicaRuntime + 'static, F: FnMut(&mut R, Vec<Notice>) + 'static> Source
    for ReplicaSource<F, R>
{
    fn name(&self) -> &str {
        "keel-replica"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        let fd = self.replica.wait_fd().as_raw_fd();
        let key = reg.register(fd, Interest::READABLE)?;
        self.fd_key = Some(key);
        reg.waker().wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let mut notices = vec![];
        let more = self.replica.poll(
            PollBudget {
                records: cx.remaining_budget(),
                ..Default::default()
            },
            &mut notices,
        ) == PollState::ReadyAgain;
        if !notices.is_empty() {
            (self.on_notices)(&mut self.replica, notices);
        }
        if let Some(deadline) = self.replica.next_deadline() {
            cx.set_deadline(deadline);
        } else {
            cx.clear_deadline();
        }
        if more { Flow::Again } else { Flow::Idle }
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        if let Some(key) = self.fd_key.take() {
            let _ = reg.deregister(key);
        }
    }
}

impl<R: ReplicaRuntime + ?Sized> ReplicaRuntime for Box<R> {
    fn begin_freeze(&mut self, id: u64, cut: CutRequest) -> Result<(), RejectReason> {
        (**self).begin_freeze(id, cut)
    }
    fn poll_frozen(&mut self) -> Result<Option<CutReceipt>, RejectReason> {
        (**self).poll_frozen()
    }
    fn export_cut(&mut self, id: u64) -> Result<ExportedCut, RejectReason> {
        (**self).export_cut(id)
    }
    fn thaw(&mut self, id: u64) -> Result<(), RejectReason> {
        (**self).thaw(id)
    }
    fn import_inactive(
        &mut self,
        target: SlotRequest,
        m: &CheckpointManifest,
        state: &[u8],
    ) -> Result<(), RejectReason> {
        (**self).import_inactive(target, m, state)
    }
    fn activate_imported(&mut self, id: u64, epoch: u64) -> Result<(), RejectReason> {
        (**self).activate_imported(id, epoch)
    }
    fn abort_import(&mut self, id: u64) -> Result<(), RejectReason> {
        (**self).abort_import(id)
    }
    fn attempt(&self, id: u64) -> Option<AttemptId> {
        (**self).attempt(id)
    }
    fn managed(&self) -> Option<&Replica> {
        (**self).managed()
    }
    fn managed_mut(&mut self) -> Option<&mut Replica> {
        (**self).managed_mut()
    }
    fn registration(&self) -> &Registration {
        (**self).registration()
    }
    fn snapshot(&self) -> RuntimeSnapshot {
        (**self).snapshot()
    }
    fn can_rebind(&self) -> bool {
        (**self).can_rebind()
    }
    fn is_quiescent(&self) -> bool {
        (**self).is_quiescent()
    }
    fn wait_fd(&self) -> BorrowedFd<'_> {
        (**self).wait_fd()
    }
    fn next_deadline(&self) -> Option<Instant> {
        (**self).next_deadline()
    }
    fn try_accept(&mut self, command: Command) -> Result<(), Rejected> {
        (**self).try_accept(command)
    }
    fn poll(&mut self, b: PollBudget, out: &mut Vec<Notice>) -> PollState {
        (**self).poll(b, out)
    }
}
