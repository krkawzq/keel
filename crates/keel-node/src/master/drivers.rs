use super::*;
use keel_engine::{
    Admission, Command, PollBudget, PollState, ReplicaRuntime, ResourceGrant, StepReplica,
};
use keel_engine_protocol::{AttemptId, CacheAuthority, CancelReason, ExecutionRole};
use keel_router::wire::{
    NativeRegistration, ReplicaReport, RequestGrant, RuntimeReport, StartRequest,
};

/// Only managed endpoints have a local allocator and policy tuning hooks.
pub(super) struct ManagedDriver {
    pub runtime: Box<dyn ReplicaRuntime>,
}
impl std::ops::Deref for ManagedDriver {
    type Target = Replica;
    fn deref(&self) -> &Replica {
        self.runtime.managed().expect("managed driver")
    }
}
impl std::ops::DerefMut for ManagedDriver {
    fn deref_mut(&mut self) -> &mut Replica {
        self.runtime.managed_mut().expect("managed driver")
    }
}
impl ManagedDriver {
    pub fn feedback(&mut self, id: u64, feedback: Feedback) {
        if let Some(attempt) = self.runtime.attempt(id) {
            let _ = self
                .runtime
                .try_accept(Command::Feedback { attempt, feedback });
        }
    }
    pub fn cancel(&mut self, id: u64) {
        if let Some(attempt) = self.runtime.attempt(id) {
            let _ = self.runtime.try_accept(Command::Cancel {
                attempt,
                reason: CancelReason::ClientDisconnected,
            });
        }
    }
    pub fn wait_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        self.runtime.wait_fd()
    }
    pub fn next_deadline(&self) -> Option<Instant> {
        self.runtime.next_deadline()
    }
    pub fn submit_admitted_with_frontier(
        &mut self,
        request: EngineRequest,
        job: &mut PreprocessedJob,
        produce: bool,
        admit: ExternalAdmit,
        optional_frontier_loads: Vec<keel_engine::LogicalCopy>,
        frontier_capture: bool,
    ) -> Result<(), ReplicaError> {
        let role = if produce {
            ExecutionRole::Produce
        } else if admit.first_token.is_some() {
            ExecutionRole::Consume
        } else {
            ExecutionRole::Generate
        };
        let mut a = Admission::local(request);
        if !job.shared_page_keys
            && let Some(domain) = &job.cache_domain
        {
            a.prompt_keys = Some((domain.clone(), std::mem::take(&mut job.page_keys)));
        }
        a.role = role;
        a.grant = ResourceGrant::Managed(Box::new(admit));
        a.optional_frontier_loads = optional_frontier_loads;
        a.frontier_capture = frontier_capture;
        self.runtime
            .try_accept(Command::Admit(Box::new(a)))
            .map_err(|r| match r.reason {
                keel_engine::RejectReason::Lost => ReplicaError::Draining,
                keel_engine::RejectReason::Busy => {
                    ReplicaError::Busy("managed admission temporarily unavailable")
                }
                _ => ReplicaError::Invalid("managed admission rejected"),
            })
    }
}
pub(super) struct PendingManaged {
    pub replica: ManagedDriver,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub ep_name: String,
    pub slots_per_kind: Vec<u32>,
    pub role_rebuilder: Option<RoleRestartRebuilder>,
    pub cold_rebuilder: Option<ReplicaColdRebuilder>,
}
impl TryFrom<ManagedReplicaSpec> for PendingManaged {
    type Error = NodeError;
    fn try_from(s: ManagedReplicaSpec) -> Result<Self, NodeError> {
        if s.slots_per_kind.len() != s.replica.kv_pool().layout_regions().len() {
            return Err(NodeError::Registration(
                "workspace dimensions do not match the bound layout".into(),
            ));
        }
        let driver =
            StepReplica::new(s.replica).map_err(|e| NodeError::Registration(e.to_string()))?;
        Ok(Self {
            replica: ManagedDriver {
                runtime: Box::new(driver),
            },
            role: s.role,
            tier: s.tier,
            ep_name: s.ep_name,
            slots_per_kind: s.slots_per_kind,
            role_rebuilder: s.role_rebuilder,
            cold_rebuilder: s.cold_rebuilder,
        })
    }
}
pub(super) struct NativeDriver {
    runtime: Box<dyn ReplicaRuntime>,
    registration: ReplicaRegistration,
    last_permit: u64,
    throttle: Option<keel_engine_protocol::ThrottleState>,
}
struct Running {
    id: ReplicaId,
    attempt: AttemptId,
    permit: u64,
}
#[derive(Default)]
pub(super) struct NativeSet {
    pending: Vec<NativeDriver>,
    drivers: HashMap<ReplicaId, NativeDriver>,
    running: HashMap<ReqId, Running>,
}
impl NativeSet {
    pub(super) fn permits(&self) -> usize {
        self.running.len()
    }
    pub fn can_rebind(&self) -> bool {
        self.drivers
            .values()
            .chain(&self.pending)
            .all(|d| d.runtime.can_rebind())
    }

    pub fn cancel_all(&mut self) {
        for running in self.running.values() {
            if let Some(d) = self.drivers.get_mut(&running.id) {
                let _ = d.runtime.try_accept(Command::Cancel {
                    attempt: running.attempt,
                    reason: CancelReason::Drain,
                });
            }
        }
    }

    /// Keep pending order stable through RPC retries. A replacement router
    /// assigns fresh replica IDs and starts a separate permit sequence.
    pub fn prepare_rebind(&mut self) {
        debug_assert!(self.idle());
        let mut registered: Vec<_> = self.drivers.drain().collect();
        registered.sort_unstable_by_key(|(id, _)| *id);
        for (_, mut driver) in registered {
            driver.last_permit = 0;
            driver.throttle = None;
            self.pending.push(driver);
        }
    }

    pub fn registrations(&self) -> impl Iterator<Item = ReplicaRegistration> + '_ {
        self.pending.iter().map(|d| d.registration.clone())
    }
    pub fn register(&mut self, rs: &[keel_router::wire::RegisteredReplica]) {
        for (driver, r) in self.pending.drain(..).zip(rs) {
            self.drivers.insert(r.replica_id, driver);
        }
    }
    pub fn contains(&self, id: ReplicaId) -> bool {
        self.drivers.contains_key(&id)
    }
    pub fn ids(&self) -> impl Iterator<Item = ReplicaId> + '_ {
        self.drivers.keys().copied()
    }
    pub fn fds(&self) -> impl Iterator<Item = std::os::fd::RawFd> + '_ {
        self.pending
            .iter()
            .chain(self.drivers.values())
            .map(|x| x.runtime.wait_fd().as_raw_fd())
    }
    pub fn deadline(&self) -> Option<Instant> {
        self.drivers
            .values()
            .filter_map(|x| x.runtime.next_deadline())
            .min()
    }
    pub fn idle(&self) -> bool {
        self.running.is_empty()
            && self
                .drivers
                .values()
                .chain(&self.pending)
                .all(|d| d.runtime.is_quiescent())
    }
    pub fn stop(&mut self, drain: bool) {
        for d in self.pending.iter_mut().chain(self.drivers.values_mut()) {
            let _ = d.runtime.try_accept(if drain {
                Command::Drain
            } else {
                Command::Shutdown
            });
        }
    }
    pub fn cancel(&mut self, req: ReqId, replica: Option<ReplicaId>) {
        if let Some(s) = self.running.get(&req)
            && replica.is_none_or(|id| s.id == id)
            && let Some(d) = self.drivers.get_mut(&s.id)
        {
            let _ = d.runtime.try_accept(Command::Cancel {
                attempt: s.attempt,
                reason: CancelReason::ClientDisconnected,
            });
        }
    }
    pub fn feedback(&mut self, req: ReqId, feedback: Feedback) {
        if let Some(s) = self.running.get(&req)
            && let Some(d) = self.drivers.get_mut(&s.id)
        {
            let _ = d.runtime.try_accept(Command::Feedback {
                attempt: s.attempt,
                feedback,
            });
        }
    }
}
// Native roles are fixed for the lifetime of a registration. The high
// word of a permit advances its generation on dispatch counter rollover.
fn native_attempt(req: ReqId, replica: ReplicaId, permit: u64) -> AttemptId {
    AttemptId {
        request_id: req.0.into(),
        replica_incarnation: replica.0,
        dispatch_gen: permit as u32,
        role_gen: (permit >> 32) as u32,
        output_epoch: 0,
    }
}

impl NodeMaster {
    pub fn add_request_runtime(
        &mut self,
        ep_name: String,
        role: ReplicaRole,
        tier: Option<TierId>,
        runtime: Box<dyn ReplicaRuntime>,
    ) -> Result<(), NodeError> {
        if self.node_id.is_some() || self.register_call.is_some() {
            return Err(NodeError::AlreadyRegistered);
        }
        let receipt = runtime.registration().clone();
        let n = NativeRegistration {
            ep_name,
            role,
            tier,
            receipt,
        };
        let registration = match n.receipt.cache.authority {
            CacheAuthority::Private => ReplicaRegistration::Private(n),
            CacheAuthority::Leased => ReplicaRegistration::Leased(n),
            CacheAuthority::Managed => {
                return Err(NodeError::Registration(
                    "managed replica needs delegated workspace".into(),
                ));
            }
        };
        self.native.pending.push(NativeDriver {
            registration,
            runtime,
            last_permit: 0,
            throttle: None,
        });
        Ok(())
    }
    fn report(&mut self, replica: ReplicaId, event: RuntimeReport) {
        self.observe_report(replica, &event);
        self.enqueue_ctrl(OutboundCtrl::Runtime(ReplicaReport { replica, event }));
    }
    pub(super) fn transfer(&mut self, dispatch: keel_router::wire::TransferDispatch) {
        let id = dispatch.replica;
        let Some(d) = self.native.drivers.get_mut(&id) else {
            return;
        };
        let cmd = dispatch.command;
        if d.runtime
            .try_accept(Command::PeerTransfer(dispatch.role, cmd.clone()))
            .is_err()
        {
            self.report(
                id,
                RuntimeReport::Transfer(keel_engine_protocol::TransferResult {
                    transfer_id: cmd.transfer_id,
                    ticket: cmd.ticket,
                    op: cmd.op,
                    status: keel_engine_protocol::TransferStatus::Quarantined,
                    grant_gen: 1,
                    manifest_digest: cmd.manifest_digest,
                    bytes_transferred: 0,
                    opaque_handle: vec![],
                    failure: None,
                    ext: vec![],
                }),
            );
        }
    }
    pub(super) fn start_request(&mut self, mut c: StartRequest) {
        let req = c.job.req_id;
        let id = c.replica;
        let permit = c.permit;
        self.received(&c.job, id, "native_admission")
            .num("permit", permit)
            .emit();
        let rejected = RuntimeReport::Rejected { req, permit };
        let Some(d) = self.native.drivers.get_mut(&id) else {
            self.report(id, rejected);
            return;
        };
        if permit <= d.last_permit {
            return;
        }
        d.last_permit = permit;
        if self.node_draining
            || self.native.running.contains_key(&req)
            || c.job.model_id != d.runtime.registration().identity.model_id
        {
            self.report(id, rejected);
            return;
        }
        let usage = c.usage;
        let deferred = Arc::new(DeferredDecodeOutput::new(0, &c.job.sampling));
        let producing = matches!(c.grant, RequestGrant::Produce(_));
        let request = execution_request(
            &mut c.job,
            if producing {
                self.noop_output.clone()
            } else {
                deferred.clone()
            },
        );
        let mut a = Admission::local(request);
        a.attempt = native_attempt(req, id, permit);
        a.grant = match c.grant {
            RequestGrant::Produce(t) => {
                a.role = ExecutionRole::Produce;
                ResourceGrant::Leased {
                    permit,
                    transfer: Some(t),
                }
            }
            RequestGrant::Consume(t, mut cut) => {
                a.role = ExecutionRole::Consume;
                cut.attempt = a.attempt;
                a.continuation = Some(*cut);
                ResourceGrant::Leased {
                    permit,
                    transfer: Some(t),
                }
            }
            RequestGrant::Private => ResourceGrant::Private { permit },
            RequestGrant::Leased(transfer) => ResourceGrant::Leased { permit, transfer },
        };
        if c.remaining_ms > 0 {
            a.deadline = Instant::now().checked_add(Duration::from_millis(c.remaining_ms));
        }
        let attempt = a.attempt;
        if d.runtime.try_accept(Command::Admit(Box::new(a))).is_err() {
            self.report(id, rejected);
            return;
        }
        self.native.running.insert(
            req,
            Running {
                id,
                attempt,
                permit,
            },
        );
        if producing {
            return;
        }
        self.ensure_peer_dialed(&c.job.ingress.proc_name, c.job.ingress.link_addr.as_deref());
        self.launch_stream(id, &mut c.job, usage, deferred);
    }
    pub(super) fn poll_native(&mut self, limit: usize) -> bool {
        let mut more = false;
        for id in self.native.ids().collect::<Vec<_>>() {
            let mut out = vec![];
            let d = self.native.drivers.get_mut(&id).unwrap();
            more |= d.runtime.poll(
                PollBudget {
                    records: limit,
                    ..Default::default()
                },
                &mut out,
            ) == PollState::ReadyAgain;
            for notice in out {
                match notice {
                    Notice::Transfer(result) => {
                        if matches!(
                            result.op,
                            keel_engine_protocol::TransferOp::Abort
                                | keel_engine_protocol::TransferOp::Release
                        ) && result.status == keel_engine_protocol::TransferStatus::Ok
                        {
                            let _ = self
                                .native
                                .drivers
                                .get_mut(&id)
                                .unwrap()
                                .runtime
                                .try_accept(Command::AcknowledgeTransfer(result.transfer_id));
                        }
                        self.report(id, RuntimeReport::Transfer(result));
                    }
                    Notice::Cut(cut) => {
                        if let Some(r) = self
                            .native
                            .running
                            .get(&ReqId(cut.attempt.request_id as u64))
                            && r.attempt == cut.attempt
                        {
                            self.report(
                                id,
                                RuntimeReport::Cut {
                                    permit: r.permit,
                                    cut,
                                },
                            );
                        }
                    }
                    Notice::Pressure(p) => {
                        if let Some(driver) = self.native.drivers.get_mut(&id)
                            && driver.throttle.replace(p.throttle_state) != Some(p.throttle_state)
                        {
                            self.event("node.native_pressure")
                                .num("replica", id.0.into())
                                .num("throttle_state", p.throttle_state.to_wire().into())
                                .num("active", p.active_requests.into())
                                .num("queued", p.queued_requests.into())
                                .emit();
                        }
                        self.report(id, RuntimeReport::Pressure(p));
                    }
                    Notice::Cache(e) => {
                        if e.gap_reset
                            && let Some(d) = self.native.drivers.get_mut(&id)
                            && d.runtime.registration().cache.supports_snapshots
                        {
                            let _ = d.runtime.try_accept(Command::CacheSync(
                                keel_engine_protocol::CacheSync {
                                    feed_incarnation: e.feed_incarnation,
                                    after_sequence: e.sequence,
                                    op: keel_engine_protocol::CacheSyncOp::RequestSnapshot,
                                    scope: e.scope.clone(),
                                    ext: vec![],
                                },
                            ));
                        }
                        self.report(id, RuntimeReport::Cache(e));
                    }
                    Notice::Lifecycle(keel_engine::Lifecycle::Lost) => {
                        self.report(id, RuntimeReport::Lost);
                        if !self.native.drivers[&id].runtime.is_quiescent() {
                            // Losing a peer is not a receipt for its outstanding
                            // access to a leased mapping or auxiliary buffer.
                            self.fence_kv_access();
                            return false;
                        }
                    }
                    Notice::Progress { attempt, produced } => {
                        if let Some(d) = self.native.drivers.get_mut(&id) {
                            let _ = d.runtime.try_accept(Command::Consumed {
                                attempt,
                                retained: produced,
                                committed: 0,
                            });
                        }
                    }
                    Notice::Terminal {
                        attempt,
                        outcome,
                        usage,
                    } => {
                        let req = ReqId(attempt.request_id as u64);
                        if let Some(s) = self
                            .native
                            .running
                            .get(&req)
                            .filter(|s| s.attempt == attempt)
                        {
                            let permit = s.permit;
                            if outcome == keel_engine_protocol::RequestOutcome::Error {
                                self.fail_decode_stream(
                                    req,
                                    &ApiError::unavailable(
                                        "native_error",
                                        "engine failed to generate",
                                    ),
                                );
                            }
                            self.report(
                                id,
                                RuntimeReport::Terminal {
                                    req,
                                    permit,
                                    outcome,
                                    usage,
                                },
                            );
                        }
                    }
                    Notice::Retired(attempt) => {
                        let req = ReqId(attempt.request_id as u64);
                        if self
                            .native
                            .running
                            .get(&req)
                            .is_some_and(|s| s.attempt == attempt)
                        {
                            let permit = self.native.running.remove(&req).unwrap().permit;
                            self.report(id, RuntimeReport::Retired { req, permit });
                        }
                    }
                    _ => {}
                }
            }
        }
        more
    }
}

/// Poll disjoint managed drivers together. The join ends all mutable borrows
/// before lifecycle transitions, region retirement or notice delivery.
pub(super) struct ReplicaPolls(Option<rayon::ThreadPool>);

impl ReplicaPolls {
    pub(super) fn new(count: usize) -> Result<Self, NodeError> {
        if count < 2 {
            return Ok(Self(None));
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .thread_name(|i| format!("replica-poll-{i}"))
            .build()
            .map(|pool| Self(Some(pool)))
            .map_err(|e| NodeError::Registration(format!("replica poll threads: {e}")))
    }

    pub(super) fn run<T: Send, R: Send>(
        &self,
        jobs: Vec<T>,
        poll: impl Fn(T) -> R + Send + Sync,
    ) -> Vec<R> {
        use rayon::prelude::*;
        if let Some(pool) = &self.0
            && jobs.len() > 1
        {
            pool.install(|| jobs.into_par_iter().map(poll).collect())
        } else {
            jobs.into_iter().map(poll).collect()
        }
    }
}

#[test]
fn sibling_poll_progresses_while_first_completion_is_blocked() {
    use std::sync::mpsc;
    let pool = ReplicaPolls::new(2).unwrap();
    let (first, wait_first) = mpsc::channel();
    let (second, wait_second) = mpsc::channel();
    let jobs = vec![(first, wait_second), (second, wait_first)];
    let ids = pool.run(jobs, |(signal, wait)| {
        signal.send(()).unwrap();
        wait.recv_timeout(Duration::from_secs(3)).unwrap();
        std::thread::current().id()
    });
    assert_ne!(ids[0], ids[1]);
}

#[test]
fn native_dispatch_preserves_both_permit_words() {
    let req = ReqId(5);
    let replica = ReplicaId(9);
    for permit in [1, u64::from(u32::MAX), 1 << 32, (1 << 32) + 1, u64::MAX] {
        let attempt = native_attempt(req, replica, permit);
        assert_eq!(attempt.request_id, u128::from(req.0));
        assert_eq!(attempt.replica_incarnation, replica.0);
        assert_eq!(
            (u64::from(attempt.role_gen) << 32) | u64::from(attempt.dispatch_gen),
            permit
        );
    }
    assert_ne!(
        native_attempt(req, replica, 1),
        native_attempt(req, replica, 1 + (1 << 32))
    );
}
