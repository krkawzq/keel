//! Batch execution: operation dependencies within and across batches,
//! completion accounting, and the hand-off of steps to backends.
//!
//! A batch is a DAG of operations (`Op::after` names earlier operations
//! only). Its transfers are validated and planned at submit, so malformed
//! ones fail at once and GPU work is known before anything runs; each
//! operation starts once its dependencies have succeeded (and, for the
//! roots, once the batches in `SubmitOpts::after` have), or is skipped when
//! one has not. Everything is driven by completion callbacks: no thread
//! waits for a dependency.
//!
//! State changes go through one inbox per batch. Whoever posts an event
//! while no other thread is draining the inbox drains it, so a long chain of
//! operations that finish synchronously (notifications, invalid transfers)
//! runs in a loop rather than as nested calls.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::backend::cuda::{BatchGpu, GpuGate};
use crate::backend::file::FileDevice;
use crate::backend::{Gate, Side, Step};
use crate::batch::{Batch, GpuWait, OpKind, Priority};
use crate::completion::{
    Completion, CompletionQueue, Failure, Notifier, Status, Ticket, TicketShared,
};
use crate::control;
use crate::fabric::Core;
use crate::loc::{Loc, Transfer};
use crate::metrics;
use crate::region::{Link, Owner, Peer, RegionKind, RegionRef};
use crate::xfer::{self, XferExec};
use crate::{Error, Result};

static NEXT_TICKET: AtomicU64 = AtomicU64::new(1);

/// How often a `RemoteCopy` waiting for its GPU position looks again.
const GATE_POLL: Duration = Duration::from_micros(100);

/// Cancellation, deadline, priority and GPU tracking shared by every part
/// of a batch (and by the peer's half of a `RemoteCopy`).
pub(crate) struct Ctl {
    pub cancelled: AtomicBool,
    /// A terminal error alone cannot release guard pins after a lost DMA fence.
    pub dma_unconfirmed: AtomicBool,
    pub deadline: Option<Instant>,
    pub prio: Priority,
    /// What `Ticket::gpu_state` and `enqueue_wait` report on.
    pub gpu: Arc<BatchGpu>,
    /// Run once on cancellation, e.g. to forward it to a peer.
    hooks: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
}

impl Ctl {
    pub fn new(deadline: Option<Instant>, prio: Priority, gpu: Arc<BatchGpu>) -> Ctl {
        Ctl {
            cancelled: AtomicBool::new(false),
            dma_unconfirmed: AtomicBool::new(false),
            deadline,
            prio,
            gpu,
            hooks: Mutex::new(Vec::new()),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        let hooks = std::mem::take(&mut *self.hooks.lock());
        for h in hooks {
            h();
        }
    }

    /// Runs `f` when the batch is cancelled (now, if it already is).
    pub fn on_cancel(&self, f: Box<dyn FnOnce() + Send>) {
        let mut hooks = self.hooks.lock();
        if self.cancelled.load(Ordering::Acquire) {
            drop(hooks);
            return f();
        }
        hooks.push(f);
    }
}

impl Gate for Ctl {
    fn admit(&self) -> Result<()> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(Error::Cancelled);
        }
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(Error::TimedOut);
        }
        Ok(())
    }
}

/// Where a batch's completion goes.
pub(crate) enum Sink {
    /// The fabric's completion queue (public submissions).
    Queue {
        queue: Arc<CompletionQueue>,
        notify: Option<Notifier>,
    },
    /// A callback (internal submissions, such as the peer half of a
    /// `RemoteCopy`).
    Callback(Box<dyn FnOnce(Completion) + Send>),
}

/// How a batch is submitted besides its operations.
pub(crate) struct Submit {
    pub ctl: Arc<Ctl>,
    pub gpu_after: Option<GpuWait>,
    pub after: Vec<Ticket>,
    pub sink: Sink,
}

/// Failure of a peer-side transfer or a notification: `(transfer, dst,
/// error)` of one operation.
pub(crate) type OpFailures = Vec<(u32, Option<u32>, Error)>;

enum Work {
    Move(Vec<Prepared>),
    /// With the GPU position the peer's accesses to this process's GPU
    /// memory wait for.
    Remote(Peer, Vec<Transfer>, Arc<GpuGate>),
    Notify(Peer, Vec<u8>),
}

/// A transfer of a `Move` after submit.
enum Prepared {
    Run(Arc<XferExec>),
    /// Moves no bytes.
    Empty,
    /// Failed validation (already reported).
    Failed,
    /// Not prepared: the op or the batch cannot run.
    Unprepared,
}

struct OpState {
    work: Option<Work>,
    /// Destinations per transfer (1 for a `Notify`), for the batch status.
    dsts: Vec<u32>,
    /// Unfinished dependencies whose failure skips this op.
    hard_left: usize,
    /// Unfinished earlier notifications to the same peer (ordering only).
    soft_left: usize,
    dep_failed: bool,
    /// Why the op cannot run at all (an `after` that is not earlier).
    invalid: Option<Error>,
    dependents: Vec<(usize, bool)>,
    /// Units (transfers, the remote copy, the notification) still running.
    pending: usize,
    started: bool,
    done: bool,
    failed_any: bool,
}

enum GateState {
    /// Dependencies of `SubmitOpts::after` left, and the first reason the
    /// batch cannot start.
    Waiting(usize, Option<Error>),
    Open,
    Failed(Error),
}

struct Prog {
    ops: Vec<OpState>,
    gate: GateState,
    /// Ops not finished, plus one until submission has set everything up.
    left: usize,
    kicked: bool,
    finished: bool,
    failures: Vec<Failure>,
}

enum Ev {
    /// Submission is set up; ready ops may start.
    Kick,
    /// A batch of `SubmitOpts::after` completed, successfully or not.
    Dep(bool),
    /// The gate cannot open (cancel, deadline, closed fabric).
    GateFail(Error),
    /// A unit of an op finished.
    Unit(usize, Vec<Failure>),
}

pub(crate) struct BatchState {
    pub(super) core: Arc<Core>,
    ticket: Arc<TicketShared>,
    pub(super) ctl: Arc<Ctl>,
    prog: Mutex<Prog>,
    sink: Mutex<Option<Sink>>,
    hold: Mutex<Vec<Owner>>,
    inbox: Mutex<VecDeque<Ev>>,
    draining: AtomicBool,
    timer: AtomicU64,
}

/// Starts a batch on `core`.
pub(crate) fn submit(core: &Arc<Core>, batch: Batch, s: Submit) -> Ticket {
    deferring(|| submit_now(core, batch, s, false))
        .expect("admission failures are reported through the ticket")
}

pub(crate) fn try_submit(core: &Arc<Core>, batch: Batch, s: Submit) -> Result<Ticket> {
    deferring(|| submit_now(core, batch, s, true))
}

fn submit_now(core: &Arc<Core>, batch: Batch, s: Submit, fail_fast: bool) -> Result<Ticket> {
    let Submit {
        ctl,
        gpu_after,
        after,
        sink,
    } = s;
    let id = NEXT_TICKET.fetch_add(1, Ordering::Relaxed);
    let queue = match &sink {
        Sink::Queue { queue, .. } => Some(Arc::downgrade(queue)),
        Sink::Callback(_) => None,
    };
    let n = batch.ops.len();
    let ticket = Arc::new(TicketShared::new(
        id,
        batch.tag,
        core.id,
        n,
        ctl.clone(),
        queue,
    ));
    let state = Arc::new(BatchState {
        core: core.clone(),
        ticket: ticket.clone(),
        ctl: ctl.clone(),
        prog: Mutex::new(Prog {
            ops: Vec::new(),
            gate: GateState::Open,
            left: n + 1,
            kicked: false,
            finished: false,
            failures: Vec::new(),
        }),
        sink: Mutex::new(Some(sink)),
        hold: Mutex::new(Vec::new()),
        inbox: Mutex::new(VecDeque::new()),
        draining: AtomicBool::new(false),
        timer: AtomicU64::new(0),
    });

    let admission = if core.metrics.dma_unconfirmed() {
        Err(Error::RegistrationInvalid(
            "fabric fenced after unconfirmed DMA".into(),
        ))
    } else {
        core.admission.begin(id, &batch, &state)
    };
    if let Err(error) = admission {
        if fail_fast {
            return Err(error);
        }
        let mut failed = Vec::new();
        for (i, op) in batch.ops.iter().enumerate() {
            ticket.op_finished(i, false);
            for j in 0..op.transfers().len().max(1) {
                failed.push(Failure {
                    op: i as u32,
                    transfer: j as u32,
                    dst: None,
                    error: error.clone(),
                });
            }
        }
        if failed.is_empty() {
            failed.push(Failure {
                op: 0,
                transfer: 0,
                dst: None,
                error,
            });
        }
        metrics::add(&core.metrics.batches, 1);
        state.publish(
            Completion {
                id,
                tag: batch.tag,
                status: Status::Failed,
                failed,
            },
            || {},
        );
        return Ok(Ticket { shared: ticket });
    }
    *state.hold.lock() = batch.hold;
    metrics::add(&core.metrics.batches, 1);
    let batch_gate = core.cuda.gate(gpu_after);
    let mut staged = false;
    let mut ops = Vec::with_capacity(n);
    let mut failures = Vec::new();
    let mut last_notify: Vec<(Peer, usize)> = Vec::new();
    for (i, op) in batch.ops.into_iter().enumerate() {
        let dsts: Vec<u32> = match &op.kind {
            OpKind::Notify { .. } => vec![1],
            _ => op
                .transfers()
                .iter()
                .map(|t| (t.dsts.len() as u32).max(1))
                .collect(),
        };
        let mut st = OpState {
            work: None,
            dsts,
            hard_left: 0,
            soft_left: 0,
            dep_failed: false,
            invalid: None,
            dependents: Vec::new(),
            pending: 0,
            started: false,
            done: false,
            failed_any: false,
        };
        if let OpKind::Notify { peer, .. } | OpKind::RemoteCopy { peer, .. } = &op.kind {
            st.invalid = peer.check_fabric(core.id).err();
        }
        let mut deps: Vec<usize> = Vec::new();
        for &a in &op.after {
            if a as usize >= i {
                st.invalid = Some(Error::invalid(format!(
                    "operation {i} depends on operation {a}, which is not earlier"
                )));
            } else if !deps.contains(&(a as usize)) {
                deps.push(a as usize);
            }
        }
        if st.invalid.is_none() {
            for d in deps {
                st.hard_left += 1;
                ops_dependent(&mut ops, d, i, true);
            }
        }
        let gate = match op.gpu_after {
            Some(w) => core.cuda.gate(Some(w)),
            None => batch_gate.clone(),
        };
        st.work = Some(match op.kind {
            OpKind::Move(ts) => {
                let mut planned = Vec::with_capacity(ts.len());
                for (j, t) in ts.into_iter().enumerate() {
                    if st.invalid.is_some() {
                        planned.push(Prepared::Unprepared);
                        continue;
                    }
                    match xfer::prepare(core, &ctl, &gate, i as u32, j as u32, t) {
                        Ok(Some(x)) => {
                            staged |= x.uses_staging();
                            planned.push(Prepared::Run(x));
                        }
                        Ok(None) => planned.push(Prepared::Empty),
                        Err(e) => {
                            st.failed_any = true;
                            failures.push(Failure {
                                op: i as u32,
                                transfer: j as u32,
                                dst: None,
                                error: e,
                            });
                            planned.push(Prepared::Failed);
                        }
                    }
                }
                Work::Move(planned)
            }
            OpKind::RemoteCopy { peer, transfers } => {
                // The peer reaches this process's GPU memory with GPUDirect
                // RDMA: one GPU step, settled when the copy is done.
                let local_gpu = |l: &Loc| matches!(l.region(), RegionRef::Local(r) if r.kind() == RegionKind::Device);
                if transfers
                    .iter()
                    .any(|t| t.src.loc().is_some_and(local_gpu) || t.dsts.iter().any(local_gpu))
                {
                    ctl.gpu.expect(i as u32, 1);
                    Work::Remote(peer, transfers, gate)
                } else {
                    Work::Remote(peer, transfers, GpuGate::none())
                }
            }
            OpKind::Notify { peer, payload } => {
                if st.invalid.is_none() {
                    if let Some(&(_, prev)) =
                        last_notify.iter().find(|(p, _)| p.name() == peer.name())
                    {
                        st.soft_left += 1;
                        ops_dependent(&mut ops, prev, i, false);
                    }
                    match last_notify
                        .iter_mut()
                        .find(|(p, _)| p.name() == peer.name())
                    {
                        Some(e) => e.1 = i,
                        None => last_notify.push((peer.clone(), i)),
                    }
                }
                Work::Notify(peer, payload)
            }
        });
        ops.push(st);
    }

    let mut gate = GateState::Open;
    if let Some(t) = after.iter().find(|t| t.shared.fabric != core.id) {
        gate = GateState::Failed(Error::invalid(format!(
            "batch {} it depends on belongs to another fabric",
            t.id()
        )));
    } else if !after.is_empty() {
        gate = GateState::Waiting(after.len(), None);
    }
    let waiting = matches!(gate, GateState::Waiting(..));
    {
        let mut p = state.prog.lock();
        p.ops = ops;
        p.failures = failures;
        p.gate = gate;
    }
    // An unrelated in-flight hop may hold the last staging slot. Its
    // release cannot be the only wakeup for an expired or cancelled waiter.
    let sweep = staged || (ctl.prio == Priority::Background && core.limited());
    if waiting {
        for t in &after {
            let weak = Arc::downgrade(&state);
            t.shared.on_done(Box::new(move |c: &Completion| {
                if let Some(st) = weak.upgrade() {
                    st.post(Ev::Dep(c.status == Status::Ok));
                }
            }));
        }
    }
    if waiting || sweep {
        let weak = Arc::downgrade(&state);
        ctl.on_cancel(Box::new(move || {
            if let Some(st) = weak.upgrade() {
                st.post(Ev::GateFail(Error::Cancelled));
                if sweep {
                    st.core.expire_queued();
                }
            }
        }));
        if let Some(d) = ctl.deadline {
            let weak: Weak<BatchState> = Arc::downgrade(&state);
            let t = core.control.timer.at(
                d,
                Box::new(move || {
                    if let Some(st) = weak.upgrade() {
                        st.post(Ev::GateFail(Error::TimedOut));
                        if sweep {
                            st.core.expire_queued();
                        }
                    }
                }),
            );
            if state
                .timer
                .compare_exchange(0, t, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                core.control.timer.cancel(t);
            }
        }
    }
    state.post(Ev::Kick);
    Ok(Ticket { shared: ticket })
}

fn ops_dependent(ops: &mut [OpState], on: usize, op: usize, hard: bool) {
    ops[on].dependents.push((op, hard));
}

/// An operation to start outside the batch lock.
struct Start(usize, Work);

impl BatchState {
    fn post(self: &Arc<Self>, ev: Ev) {
        self.inbox.lock().push_back(ev);
        loop {
            if self.draining.swap(true, Ordering::AcqRel) {
                return;
            }
            loop {
                let ev = self.inbox.lock().pop_front();
                let Some(ev) = ev else { break };
                self.handle(ev);
            }
            self.draining.store(false, Ordering::Release);
            if self.inbox.lock().is_empty() {
                return;
            }
        }
    }

    fn handle(self: &Arc<Self>, ev: Ev) {
        let mut starts = Vec::new();
        let finish = {
            let mut p = self.prog.lock();
            let p = &mut *p;
            let mut ready: Vec<usize> = Vec::new();
            let mut finished: Vec<usize> = Vec::new();
            let mut gate_changed = false;
            match ev {
                Ev::Kick => {
                    p.kicked = true;
                    p.left -= 1;
                    ready.extend((0..p.ops.len()).rev());
                }
                Ev::Dep(ok) => {
                    if let GateState::Waiting(n, why) = &mut p.gate {
                        *n -= 1;
                        if !ok && why.is_none() {
                            *why = Some(Error::Skipped(
                                "a batch it depends on did not succeed".into(),
                            ));
                        }
                        if *n == 0 {
                            p.gate = match why.take() {
                                Some(e) => GateState::Failed(e),
                                None => GateState::Open,
                            };
                            gate_changed = true;
                        }
                    }
                }
                Ev::GateFail(e) => {
                    if matches!(p.gate, GateState::Waiting(..)) {
                        p.gate = GateState::Failed(e);
                        gate_changed = true;
                    }
                }
                Ev::Unit(op, fails) => {
                    let o = &mut p.ops[op];
                    o.failed_any |= !fails.is_empty();
                    o.pending -= 1;
                    if o.pending == 0 {
                        finished.push(op);
                    }
                    p.failures.extend(fails);
                }
            }
            if gate_changed {
                ready.extend((0..p.ops.len()).rev());
            }
            loop {
                while let Some(i) = finished.pop() {
                    let o = &mut p.ops[i];
                    o.done = true;
                    let ok = !o.failed_any;
                    self.ticket.op_finished(i, ok);
                    self.ctl.gpu.op_finished(i as u32);
                    p.left -= 1;
                    for (d, hard) in std::mem::take(&mut o.dependents) {
                        let dep = &mut p.ops[d];
                        if hard {
                            dep.hard_left -= 1;
                            dep.dep_failed |= !ok;
                        } else {
                            dep.soft_left -= 1;
                        }
                        ready.push(d);
                    }
                }
                let Some(i) = ready.pop() else { break };
                if !p.kicked || p.ops[i].started || p.ops[i].done {
                    continue;
                }
                let o = &mut p.ops[i];
                let blocked = if let Some(e) = o.invalid.clone() {
                    Some(e)
                } else if o.hard_left > 0 {
                    continue;
                } else if o.dep_failed {
                    Some(Error::Skipped("an operation it depends on failed".into()))
                } else {
                    match &p.gate {
                        GateState::Waiting(..) => continue,
                        GateState::Failed(e) => Some(e.clone()),
                        GateState::Open => None,
                    }
                };
                let o = &mut p.ops[i];
                o.started = true;
                let work = o.work.take().expect("work of an op not started");
                match blocked {
                    Some(e) => {
                        let fails = blocked_failures(i, &work, e);
                        o.failed_any |= !fails.is_empty();
                        p.failures.extend(fails);
                        finished.push(i);
                    }
                    None if o.soft_left > 0 => {
                        o.started = false;
                        o.work = Some(work);
                    }
                    None => {
                        let units = match &work {
                            Work::Move(v) => {
                                v.iter().filter(|x| matches!(x, Prepared::Run(_))).count()
                            }
                            Work::Remote(..) | Work::Notify(..) => 1,
                        };
                        if units == 0 {
                            finished.push(i);
                        } else {
                            o.pending = units;
                            starts.push(Start(i, work));
                        }
                    }
                }
            }
            let done = p.left == 0 && !p.finished;
            if done {
                p.finished = true;
            }
            done
        };
        for Start(i, work) in starts {
            self.start(i, work);
        }
        if finish {
            self.finish();
        }
    }

    fn start(self: &Arc<Self>, op: usize, work: Work) {
        match work {
            Work::Move(planned) => {
                for x in planned {
                    let Prepared::Run(x) = x else { continue };
                    let st = self.clone();
                    x.start(Box::new(move |fails| st.post(Ev::Unit(op, fails))));
                }
            }
            Work::Remote(peer, transfers, gate) => {
                let st = self.clone();
                let n = transfers.len();
                when_reached(
                    &self.core,
                    gate,
                    self.ctl.clone(),
                    Box::new(move |r: Result<()>| {
                        let st2 = st.clone();
                        let done = Box::new(move |fails: OpFailures| {
                            st2.post(Ev::Unit(op, to_failures(op, fails)))
                        });
                        match r {
                            Ok(()) => control::remote_copy(
                                &st.core,
                                &peer,
                                transfers,
                                st.ctl.clone(),
                                done,
                            ),
                            Err(e) => {
                                done((0..n.max(1) as u32).map(|t| (t, None, e.clone())).collect())
                            }
                        }
                    }),
                );
            }
            Work::Notify(peer, payload) => {
                if let Err(e) = self.ctl.admit() {
                    return self.post(Ev::Unit(
                        op,
                        vec![Failure {
                            op: op as u32,
                            transfer: 0,
                            dst: None,
                            error: e,
                        }],
                    ));
                }
                let st = self.clone();
                let done = Box::new(move |r: Result<()>| {
                    let fails = r
                        .err()
                        .map(|e| {
                            vec![Failure {
                                op: op as u32,
                                transfer: 0,
                                dst: None,
                                error: e,
                            }]
                        })
                        .unwrap_or_default();
                    st.post(Ev::Unit(op, fails))
                });
                control::notify(&self.core, &peer, payload, &self.ctl, done);
            }
        }
    }

    fn finish(&self) {
        self.core
            .control
            .timer
            .cancel(self.timer.swap(u64::MAX, Ordering::AcqRel));
        let (mut failed, units) = {
            let mut p = self.prog.lock();
            // An operation without transfers counts as one unit.
            let units: u64 = p
                .ops
                .iter()
                .map(|o| o.dsts.iter().map(|&d| d as u64).sum::<u64>().max(1))
                .sum();
            (std::mem::take(&mut p.failures), units)
        };
        failed.sort_by_key(|f| (f.op, f.transfer, f.dst));
        let has = |e: &Error| failed.iter().any(|f| &f.error == e);
        let status = if failed.is_empty() {
            Status::Ok
        } else if self.ctl.cancelled.load(Ordering::Acquire) && has(&Error::Cancelled) {
            Status::Cancelled
        } else if has(&Error::TimedOut) {
            Status::TimedOut
        } else if self.failed_units(&failed) >= units {
            Status::Failed
        } else {
            Status::Partial
        };
        self.core.admission.publishing(self.ticket.id);
        self.publish(
            Completion {
                id: self.ticket.id,
                tag: self.ticket.tag,
                status,
                failed,
            },
            || self.core.admission.published(),
        );
        let owners = std::mem::take(&mut *self.hold.lock());
        if self.ctl.dma_unconfirmed.load(Ordering::Acquire) {
            // A guarded remote source can live outside the gate, in Batch.hold.
            std::mem::forget(owners);
        }
    }

    #[cold]
    fn report_failure(&self, completion: &Completion) {
        let mut event = keel_observability::Event::new("transport", "transport.batch_failed")
            .num("fabric", self.core.id)
            .num("ticket", completion.id)
            .label("outcome", completion.status.as_str())
            .num("failures", completion.failed.len() as u64);
        if let Some(first) = completion.failed.first() {
            event = event
                .label("error_code", first.error.kind())
                .num("op", first.op as u64)
                .num("transfer", first.transfer as u64);
        }
        if completion.status == Status::Cancelled {
            event.debug().emit();
        } else {
            event.warn().emit();
        }
    }

    fn publish(&self, c: Completion, published: impl FnOnce()) {
        let m = &self.core.metrics;
        if c.status != Status::Ok {
            metrics::add(&m.batches_failed, 1);
            metrics::add(&m.transfers_failed, c.failed.len() as u64);
            if keel_observability::enabled() {
                self.report_failure(&c);
            }
        }
        let sink = self.sink.lock().take();
        let notify = match sink {
            Some(Sink::Queue { queue, notify }) => {
                queue.push(c.clone());
                notify
            }
            Some(Sink::Callback(f)) => {
                f(c.clone());
                None
            }
            None => None,
        };
        self.ticket.set(c, notify, published);
    }

    /// Destinations that failed, counting a whole-transfer failure as all of
    /// its destinations.
    fn failed_units(&self, failed: &[Failure]) -> u64 {
        let p = self.prog.lock();
        let mut n = 0u64;
        let mut i = 0;
        while i < failed.len() {
            let (op, t) = (failed[i].op, failed[i].transfer);
            let mut j = i;
            while j < failed.len() && failed[j].op == op && failed[j].transfer == t {
                j += 1;
            }
            let all = p
                .ops
                .get(op as usize)
                .and_then(|o| o.dsts.get(t as usize))
                .copied()
                .unwrap_or(1) as u64;
            let group = &failed[i..j];
            n += if group.iter().any(|f| f.dst.is_none()) {
                all
            } else {
                let mut d: Vec<u32> = group.iter().filter_map(|f| f.dst).collect();
                d.dedup();
                d.len() as u64
            };
            i = j;
        }
        n
    }
}

/// Failures of an op that will not run: each transfer still to run fails
/// with `e` (those that failed validation keep their error); an op without
/// transfers reports one failure at transfer 0.
fn blocked_failures(op: usize, work: &Work, e: Error) -> Vec<Failure> {
    let f = |t: usize| Failure {
        op: op as u32,
        transfer: t as u32,
        dst: None,
        error: e.clone(),
    };
    match work {
        Work::Move(v) if v.is_empty() => vec![f(0)],
        Work::Move(v) => v
            .iter()
            .enumerate()
            .filter(|(_, x)| !matches!(x, Prepared::Failed))
            .map(|(j, _)| f(j))
            .collect(),
        Work::Remote(_, t, _) if t.is_empty() => vec![f(0)],
        Work::Remote(_, t, _) => (0..t.len()).map(f).collect(),
        Work::Notify(..) => vec![f(0)],
    }
}

fn to_failures(op: usize, fails: OpFailures) -> Vec<Failure> {
    fails
        .into_iter()
        .map(|(t, dst, error)| Failure {
            op: op as u32,
            transfer: t,
            dst,
            error,
        })
        .collect()
}

/// Steps waiting to be queued, with the fabric they belong to.
type Deferred = Vec<(Arc<Core>, Step)>;

thread_local! {
    /// Steps created while this thread runs [`submit`]; queued together when
    /// it returns, so a batch of many transfers takes each backend's lock once.
    static DEFERRED: RefCell<Option<Deferred>> = const { RefCell::new(None) };
}

/// Runs `f`, collecting the steps it dispatches and queueing them at the end.
fn deferring<R>(f: impl FnOnce() -> R) -> R {
    // Submissions nest (a RemoteCopy submits on the peer): keep the outer list.
    let outer = DEFERRED.with(|d| d.replace(Some(Vec::new())));
    let r = f();
    let mine = DEFERRED.with(|d| d.replace(outer)).unwrap_or_default();
    let mut by_core: Vec<(Arc<Core>, Vec<Step>)> = Vec::new();
    for (core, step) in mine {
        match by_core.iter_mut().find(|(c, _)| Arc::ptr_eq(c, &core)) {
            Some((_, v)) => v.push(step),
            None => by_core.push((core, vec![step])),
        }
    }
    for (core, steps) in by_core {
        route(&core, steps);
    }
    r
}

/// Hands a step to the backend owning the resource it uses.
pub(crate) fn dispatch(core: &Arc<Core>, step: Step) {
    let mut step = Some(step);
    DEFERRED.with(|d| {
        if let Some(v) = d.borrow_mut().as_mut() {
            v.push((core.clone(), step.take().unwrap()));
        }
    });
    if let Some(step) = step {
        use crate::backend::Backend;
        match (&step.src, &step.dst) {
            (Side::Mem(_) | Side::Fill(_), Side::Mem(_)) => core.copy.submit(step),
            (Side::File(f, _), Side::Mem(_)) | (Side::Mem(_), Side::File(f, _)) => {
                f.dev.clone().submit(step)
            }
            _ => route(core, vec![step]),
        }
    }
}

fn route(core: &Arc<Core>, steps: Vec<Step>) {
    let (mut copy, mut files, mut remote, mut gpu) = (
        Vec::new(),
        Vec::<(Arc<FileDevice>, Vec<Step>)>::new(),
        Vec::new(),
        Vec::new(),
    );
    for step in steps {
        match (&step.src, &step.dst) {
            (Side::Remote(rr, _), _) | (_, Side::Remote(rr, _))
                if matches!(rr.peer.0.link, Link::Net(_)) =>
            {
                let step = settle_gpu_on_finish(step);
                match core.rdma() {
                    Some(rdma) => crate::backend::Backend::submit(&**rdma, step),
                    None => step.finish(Err(Error::Unsupported(
                        "one-sided access to network peers needs the RDMA backend".into(),
                    ))),
                }
            }
            (Side::Device(_), _) | (_, Side::Device(_)) => gpu.push(step),
            (Side::Mem(_) | Side::Fill(_), Side::Mem(_)) => copy.push(step),
            (Side::File(f, _), Side::Mem(_)) | (Side::Mem(_), Side::File(f, _)) => {
                match files.iter_mut().find(|(d, _)| Arc::ptr_eq(d, &f.dev)) {
                    Some((_, v)) => v.push(step),
                    None => files.push((f.dev.clone(), vec![step])),
                }
            }
            (Side::Remote(..), Side::Mem(_)) | (Side::Mem(_) | Side::Fill(_), Side::Remote(..)) => {
                remote.push(step)
            }
            _ => step.finish(Err(Error::invalid("no backend moves between these sides"))),
        }
    }
    crate::backend::Backend::submit_many(&core.copy, copy);
    for (dev, steps) in files {
        crate::backend::Backend::submit_many(&*dev, steps);
    }
    crate::backend::Backend::submit_many(&core.loopback, remote);
    if !gpu.is_empty() {
        core.cuda.submit_many(gpu);
    }
}

/// A network step on GPU memory is a GPU step of its batch that no GPU
/// thread enqueues: it counts as settled once the NIC is done with it.
fn settle_gpu_on_finish(mut step: Step) -> Step {
    let (batch, op) = match (&step.src, &step.dst) {
        (Side::Device(d), _) | (_, Side::Device(d)) => (d.batch.clone(), d.op),
        _ => return step,
    };
    let done = std::mem::replace(&mut step.done, Box::new(|_| {}));
    step.done = Box::new(move |r| {
        batch.settle_outside(op);
        done(r)
    });
    step
}

/// Runs `f` once the GPU position `gate` has been reached, polling on the
/// timer thread meanwhile; with the reason when it cannot be used or the
/// batch was cancelled or timed out first.
fn when_reached(
    core: &Arc<Core>,
    gate: Arc<GpuGate>,
    ctl: Arc<Ctl>,
    f: Box<dyn FnOnce(Result<()>) + Send>,
) {
    match gate.reached() {
        Ok(true) => f(Ok(())),
        Err(e) => f(Err(e)),
        Ok(false) => {
            if let Err(e) = ctl.admit() {
                return f(Err(e));
            }
            let c = core.clone();
            core.control.timer.at(
                Instant::now() + GATE_POLL,
                Box::new(move || when_reached(&c, gate, ctl, f)),
            );
        }
    }
}
