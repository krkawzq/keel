//! Request ownership. Queue entries own pending inputs and pins. Admission
//! transfers a lease into one of these states; terminal paths consume it once.
use super::*;

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) enum RequestState {
    Prefill(Prefill),
    Generation(Generation),
    Cancelling(Fence),
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(super) struct PendingLeadTrigger {
    /// Input ordinal at which the first buffered report can be used. Zero for capacity retries.
    pub(super) after_receive: u64,
    pub(super) computed_tokens: u32,
    pub(super) remaining_tokens: u32,
    pub(super) ready_full_pages: u32,
    pub(super) remaining_steps_est: u32,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Prefill {
    pub(super) queue_wait: Duration,
    pub(super) job: Box<PreprocessedJob>,
    pub(super) p: Allocation,
    pub(super) matched: u32,
    pub(super) gather_clamped: bool,
    pub(super) usage: PromptUsage,
    pub(super) binding: Option<Box<Binding>>,
    pub(super) pending_lead: Option<PendingLeadTrigger>,
    /// Do not grant another writer destination during or after a drain recall.
    pub(super) release_requested: bool,
}

impl Prefill {
    pub(super) fn can_release_for_role(&self) -> bool {
        !self.release_requested
            && self
                .binding
                .as_ref()
                .is_some_and(|b| b.finish.is_none() && b.uncommitted())
    }
}

/// Index every early binding by decode lease. Only incomplete receipt pairs
/// enter the deadline index, so polling never scans unrelated active requests.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct BoundDecodes {
    #[cfg(test)]
    #[serde(skip)]
    pub(super) reservations: usize,
    #[serde(with = "super::migrate_work::bound_owners")]
    owners: HashMap<LeaseId, (ReqId, Option<Instant>)>,
    #[serde(skip)]
    deadlines: BTreeSet<(Instant, LeaseId)>,
}

impl BoundDecodes {
    pub(super) fn is_empty(&self) -> bool {
        self.owners.is_empty()
    }

    pub(super) fn insert(&mut self, lease: LeaseId, id: ReqId) {
        #[cfg(test)]
        {
            self.reservations += 1;
        }
        self.owners.insert(lease, (id, None));
    }

    pub(super) fn get(&self, lease: &LeaseId) -> Option<&ReqId> {
        self.owners.get(lease).map(|(id, _)| id)
    }

    pub(super) fn remove(&mut self, lease: &LeaseId) {
        if let Some((_, Some(at))) = self.owners.remove(lease) {
            self.deadlines.remove(&(at, *lease));
        }
    }

    pub(super) fn await_peer(&mut self, lease: LeaseId) {
        if let Some((_, at @ None)) = self.owners.get_mut(&lease) {
            // Bound the reorder window to the same span as a managed node's
            // early commit. Duplicates must not postpone expiry.
            let deadline = Instant::now() + Duration::from_secs(60);
            *at = Some(deadline);
            self.deadlines.insert((deadline, lease));
        }
    }

    pub(super) fn next_deadline(&self) -> Option<Instant> {
        self.deadlines.first().map(|&(at, _)| at)
    }

    pub(super) fn pop_expired(&mut self, now: Instant) -> Option<(ReqId, LeaseId)> {
        let &(at, lease) = self.deadlines.first()?;
        if at > now {
            return None;
        }
        self.deadlines.pop_first();
        Some((self.owners.get(&lease)?.0, lease))
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Binding {
    /// D declined admission before publication. P still owns the write fence.
    pub(super) preparation_cancelled: bool,
    pub(super) activation: Option<[u8; 32]>,
    pub(super) producer: Option<PrefillHandoffSentMsg>,
    pub(super) finish: Option<FinishLeaseMsg>,
    pub(super) require_receipt: bool,
    // D can finish after a direct commit before P's final report reaches Router.
    pub(super) lease: LeaseId,
    pub(super) d: Option<Allocation>,
    pub(super) matched: u32,
    pub(super) transferred: u32,
    pub(super) seals: Vec<(PageKey, Vec<SlotRef>)>,
    /// Early `SealRangeMsg` batches parked under the binding until P's seals & commit resolve.
    pub(super) seal_ranges: Vec<SealRangeMsg>,
    /// Early `FrontierWrittenMsg` reports parked until P's commit and D's seals settle.
    pub(super) frontier_writes: Vec<FrontierWrittenMsg>,
}

impl Binding {
    pub(super) fn uncommitted(&self) -> bool {
        self.d.is_some()
            && self.activation.is_none()
            && self.producer.is_none()
            && self.frontier_writes.is_empty()
            && self.seal_ranges.is_empty()
            && self.seals.is_empty()
    }

    pub(super) fn may_extend(&self) -> bool {
        !self.preparation_cancelled
            && self.producer.is_none()
            && self.activation.is_none()
            && self.finish.is_none()
            && self.d.is_some()
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Generation {
    pub(super) ingress: IngressReturn,
    pub(super) media: Vec<crate::ids::MediaBlobRef>,
    pub(super) d: Allocation,
    pub(super) source: Option<PullSource>,
    /// A queued relay can be discarded only when D has attested activation.
    pub(super) push_activated: bool,
    // Hybrid can be replayed until the local generation command enters Link.
    pub(super) pending_job: Option<Box<PreprocessedJob>>,
    /// Parked clean finish waiting for in-flight physical `SealRange` batches to settle.
    #[serde(with = "super::migrate_work::pending_finish")]
    pub(super) pending_finish: Option<(Box<FinishLeaseMsg>, Instant)>,
    /// Parked `FrontierWrittenMsg` reports waiting for physical `SealRange` progress to reach `required_sealed_depth`.
    pub(super) frontier_writes: Vec<FrontierWrittenMsg>,
}

impl RequestState {
    pub(super) fn unbound_prefill(&self) -> Option<&PreprocessedJob> {
        match self {
            Self::Prefill(p) if p.binding.is_none() => Some(&p.job),
            _ => None,
        }
    }

    pub(super) fn ingress(&self) -> Option<&IngressReturn> {
        match self {
            Self::Prefill(p)
                if p.binding
                    .as_ref()
                    .is_some_and(|binding| binding.d.is_none()) =>
            {
                None
            }
            Self::Prefill(p) => Some(&p.job.ingress),
            Self::Generation(g) => Some(&g.ingress),
            Self::Cancelling(_) => None,
        }
    }

    pub(super) fn dependencies(&self) -> impl Iterator<Item = resources::Dependency<'_>> {
        let (first, second) = match self {
            Self::Prefill(state) => (
                state.p.dependency(),
                state
                    .binding
                    .as_ref()
                    .and_then(|b| b.d.as_ref())
                    .map(Allocation::dependency),
            ),
            Self::Generation(state) => (
                state.d.dependency(),
                state.source.as_ref().map(PullSource::dependency),
            ),
            Self::Cancelling(fence) => fence.dependencies(),
        };
        std::iter::once(first).chain(second)
    }

    pub(super) fn owns_replica(&self, id: ReplicaId) -> bool {
        self.dependencies().any(|d| d.replica == Some(id))
    }

    pub(super) fn loads_from_any_region(&self, regions: &HashSet<RegionId>) -> bool {
        if regions.is_empty() {
            return false;
        }
        match self {
            Self::Prefill(state) => {
                state.p.loads_from_any_region(regions)
                    || state
                        .binding
                        .as_ref()
                        .and_then(|b| b.d.as_ref())
                        .is_some_and(|d| d.loads_from_any_region(regions))
            }
            Self::Generation(state) => state.d.loads_from_any_region(regions),
            Self::Cancelling(_) => false,
        }
    }

    pub(super) fn touches(&self, node: NodeId) -> bool {
        self.dependencies().any(|d| d.touches(node))
    }

    pub(super) fn owns_lease(&self, l: LeaseId) -> bool {
        match self {
            Self::Prefill(state) => {
                state.p.lease == l
                    || state
                        .binding
                        .as_ref()
                        .and_then(|b| b.d.as_ref())
                        .is_some_and(|d| d.lease == l)
            }
            Self::Generation(state) => state.d.lease == l,
            Self::Cancelling(_) => false,
        }
    }

    pub(super) fn take_ticket(&mut self, ticket: TicketId) -> bool {
        match self {
            Self::Prefill(state) => {
                state.p.take_ticket(ticket)
                    || state
                        .binding
                        .as_mut()
                        .and_then(|b| b.d.as_mut())
                        .is_some_and(|d| d.take_ticket(ticket))
            }
            Self::Generation(state) => state.d.take_ticket(ticket),
            Self::Cancelling(fence) => fence.take_ticket(ticket),
        }
    }
}

impl<P: RouterPolicy> Router<P> {
    /// Revalidate the attempt before applying the logical request deadline.
    /// A failed node may leave an earlier lease in the outbound queue.
    pub(super) fn ready_dispatch(&mut self, cmd: &mut RunPrefillCmd) -> bool {
        let id = cmd.job.req_id;
        if !self
            .active
            .get(&id)
            .is_some_and(|state| state.owns_lease(cmd.lease))
        {
            return false;
        }
        if self.prefill_queue.waits.overdue(id, Instant::now()) {
            self.expire_prefill(id);
            return false;
        }
        if !self.prepare_dispatch(cmd) {
            return false;
        }
        if self.prefill_queue.waits.overdue(id, Instant::now()) {
            self.expire_prefill(id);
            return false;
        }
        true
    }

    pub(super) fn accept_dispatch(&mut self, node: NodeId, cmd: &RunPrefillCmd) {
        let id = cmd.job.req_id;
        if !cmd.region_exports.is_empty() {
            self.node_known_regions.entry(node).or_default().extend(
                cmd.region_exports
                    .iter()
                    .filter(|e| {
                        !cmd.optional_frontier_loads
                            .iter()
                            .any(|c| c.src.region == e.region)
                    })
                    .map(|e| e.region),
            );
        }
        let prior = if obs::enabled() {
            self.prefill_queue.prior_wait(id)
        } else {
            Duration::ZERO
        };
        let spent = self
            .prefill_queue
            .waits
            .leave(id)
            .expect("pending dispatch");
        self.accounting.record_wait(id, spent);
        match self.active.get_mut(&id) {
            Some(RequestState::Prefill(p)) => p.queue_wait = spent,
            Some(RequestState::Generation(g)) => {
                if let Some(job) = g.pending_job.take() {
                    self.cache.hold_hybrid_keys(g.d.lease, job.page_keys);
                }
            }
            _ => unreachable!("pending dispatch"),
        }
        if obs::enabled() {
            self.observe_dispatch(node, cmd, spent, prior);
        }
        self.policy.on_prefill_dispatched(cmd);
        self.commit_dispatch(id);
    }

    /// Includes cancelled requests draining DMA, which still own their request IDs.
    pub fn contains_request(&self, id: ReqId) -> bool {
        self.active.contains_key(&id)
            || self.movement.owners.contains_key(&id)
            || self.fleet.requests.contains_key(&id)
            || self.prefill_queue.get(id).is_some()
            || self.decode_queue.get(id).is_some()
            || self.retiring.contains_key(&id)
    }

    pub fn request_ingress(&self, id: ReqId) -> Option<&IngressReturn> {
        self.active
            .get(&id)
            .and_then(RequestState::ingress)
            .or_else(|| self.movement.owners.get(&id).map(|m| &m.ingress))
            .or_else(|| self.fleet.requests.get(&id).map(|p| &p.ingress))
            .or_else(|| self.prefill_queue.get(id).map(|e| &e.job.ingress))
            .or_else(|| self.decode_queue.get(id).map(|e| &e.job.ingress))
    }

    pub(super) fn count_active_requests_on_node(&self, node: NodeId) -> u32 {
        let remote = self.remote_replicas_for(node);
        let running = self
            .active
            .values()
            .filter(|s| s.touches(node) || remote.iter().any(|&r| s.owns_replica(r)))
            .count()
            + self
                .fleet
                .requests
                .values()
                .filter(|s| self.fleet.touches(s, node, remote))
                .count();
        let staging = self
            .decode_queue
            .tiers()
            .map(|tier| {
                self.decode_queue
                    .iter_tier(tier)
                    .filter(|e| {
                        e.handoff.prefill_node == node
                            || remote.contains(&e.handoff.prefill_replica)
                    })
                    .count()
            })
            .sum::<usize>();
        let retiring = self
            .retiring
            .values()
            .filter(|a| a.touches(node) || remote.contains(&a.replica))
            .count();
        let preparing = self
            .vision
            .values()
            .filter(|p| p.node == node || remote.contains(&p.replica))
            .count();
        let suspended = self
            .movement
            .touching(node)
            .filter(|id| !self.active.get(id).is_some_and(|s| s.touches(node)))
            .count();
        u32::try_from(running + staging + retiring + preparing + suspended).unwrap_or(u32::MAX)
    }

    pub(super) fn node_has_active_requests(&self, node: NodeId) -> bool {
        self.count_active_requests_on_node(node) > 0
    }

    pub(super) fn cancel_requests_on_node(
        &mut self,
        node: NodeId,
        detail: &str,
        include_remote: bool,
    ) {
        // Group drains visit every coordinator. Only an individual member
        // pause needs to cancel work through remote coordinator IDs.
        let remote = if include_remote {
            self.remote_replicas_for(node)
        } else {
            &[]
        };
        let ids: Vec<_> = self
            .active
            .iter()
            .filter(|(_, s)| s.touches(node) || remote.iter().any(|&r| s.owns_replica(r)))
            .map(|(&id, _)| id)
            .chain(
                self.movement
                    .touching(node)
                    .filter(|id| !self.active.get(id).is_some_and(|s| s.touches(node))),
            )
            .chain(self.fleet.requests.iter().filter_map(|(&id, p)| {
                (p.open() && self.fleet.touches(p, node, remote)).then_some(id)
            }))
            .chain(
                self.decode_queue
                    .tiers()
                    .flat_map(|tier| self.decode_queue.iter_tier(tier))
                    .filter(|e| {
                        e.handoff.prefill_node == node
                            || remote.contains(&e.handoff.prefill_replica)
                    })
                    .map(|e| e.job.req_id),
            )
            .chain(
                self.vision
                    .iter()
                    .filter(|(_, p)| p.node == node || remote.contains(&p.replica))
                    .map(|(&id, _)| id),
            )
            .collect();
        for id in ids {
            let ingress = self.request_ingress(id).cloned();
            self.cancel_request(id);
            if let Some(ingress) = ingress {
                self.fail_request(id, ingress, ApiError::unavailable("node_draining", detail));
            }
        }
    }

    pub(super) fn clear_request_retries(&mut self, id: ReqId) {
        self.prefill_retries.remove(&id);
        self.replica_crash_retries.remove(&id);
    }

    pub(super) fn fail_request(&mut self, req_id: ReqId, ingress: IngressReturn, error: ApiError) {
        observation::failure(req_id, &error);
        self.end_accounting(req_id, Terminal::Failed);
        self.clear_request_retries(req_id);
        self.actions.push(RouterAction::JobFailed {
            ingress,
            msg: JobFailedMsg { req_id, error },
        });
    }

    pub(super) fn finish_load_ticket(&mut self, ticket: TicketId, ok: bool) {
        let success =
            !self.io_fences.defer_load(ticket) && self.cache.finish_load(ticket, ok).is_ok() && ok;
        self.notify_shared_load(ticket, success);
    }

    pub(super) fn notify_shared_load(&mut self, ticket: TicketId, ok: bool) {
        if !ok {
            self.cache.invalidate_load(ticket);
        }
        if let Some(waiters) = self.shared_waiters.remove(&ticket) {
            for (node_id, replica_id) in waiters {
                self.actions.push(RouterAction::SharedLoadDone {
                    node_id,
                    msg: SharedLoadDoneMsg {
                        replica_id,
                        ticket,
                        ok,
                    },
                });
            }
        }
    }

    pub(super) fn wait_fence(&mut self, id: ReqId, fence: Fence) {
        if obs::enabled() {
            obs::Event::new("router", "router.fence_pending")
                .req(id.0)
                .label("stage", "resource_retirement")
                .detail()
                .emit();
        }
        self.active.insert(id, RequestState::Cancelling(fence));
    }

    pub(super) fn acknowledge(&mut self, id: ReqId, ack: Ack) -> bool {
        if !matches!(self.active.get(&id), Some(RequestState::Cancelling(_))) {
            return false;
        }
        let Some(RequestState::Cancelling(fence)) = self.active.remove(&id) else {
            unreachable!()
        };
        if let Some(next) = fence.acknowledge(self, ack) {
            self.active.insert(id, RequestState::Cancelling(next));
        } else if obs::enabled() {
            obs::Event::new("router", "router.fence_cleared")
                .req(id.0)
                .detail()
                .emit();
        }
        true
    }

    pub(super) fn retire_attempt(&mut self, id: ReqId, mut allocation: Allocation) {
        // Cancellation uses a request ID. Wait for the old worker to relinquish
        // the ID before issuing another command with that identity.
        allocation.cancel(self, id);
        let old = self.retiring.insert(id, allocation);
        debug_assert!(old.is_none());
    }

    pub(super) fn drop_queued_handoff(&mut self, e: DecodeQueueEntry) -> PreprocessedJob {
        if let Some(pin) = e.pin {
            let _ = self.cache.unpin_prefix(pin);
        }
        match e.location {
            HandoffLocation::OnPrefillGpu => {
                self.release_observed(e.job.req_id, e.handoff.prefill_lease);
            }
            HandoffLocation::OffloadedToHost => {
                if let Some(grant) = e.staging_grant {
                    self.cluster.free_handoff_staging(&grant);
                }
            }
            HandoffLocation::Offloading => {
                self.wait_fence(
                    e.job.req_id,
                    Fence::Offload {
                        req: e.job.req_id,
                        node: e.handoff.prefill_node,
                        replica: e.handoff.prefill_replica,
                        lease: e.handoff.prefill_lease,
                        ticket: e.offload_ticket.expect("offload ticket"),
                        grant: e.staging_grant.expect("offload staging"),
                    },
                );
            }
        }
        e.job
    }

    pub fn cancel_job(&mut self, id: ReqId) {
        self.cancel_from(id, "embedder");
    }

    pub(super) fn cancel_from(&mut self, id: ReqId, origin: &'static str) {
        if obs::enabled() && self.contains_request(id) {
            obs::count("router_cancel_total", 1);
            obs::Event::new("router", "router.cancel_requested")
                .req(id.0)
                .label("stage", "cancellation")
                .label("cancel_origin", origin)
                .emit();
        }
        self.record_queue_exit(id, false);
        self.end_accounting(id, Terminal::Cancelled);
        if !self.cancel_native(id) {
            self.revoke_managed(id);
        }
    }

    pub(super) fn cancel_request(&mut self, id: ReqId) {
        if !self.cancel_native(id) {
            self.end_accounting(id, Terminal::Failed);
            self.revoke_managed(id);
        }
    }

    fn revoke_managed(&mut self, id: ReqId) {
        if self.cancel_movement(id) {
            return;
        }
        self.clear_request_retries(id);
        self.release_vision(id);
        let waiting_for_prefill = self.prefill_queue.waits.leave(id).is_some();
        if let Some(e) = self.pop_prefill(id) {
            self.emit_drop_media(id, &e.job.media_blobs);
        } else if let Some(e) = self.decode_queue.remove(id) {
            let job = self.drop_queued_handoff(e);
            self.emit_drop_media(id, &job.media_blobs);
        } else if let Some(state) = self.active.remove(&id) {
            // A queued RUN_PREFILL has no remote DMA owner. Release its
            // lease immediately even if the Link stays full indefinitely.
            if waiting_for_prefill {
                let (allocation, media) = match state {
                    RequestState::Prefill(p) => (p.p, p.job.media_blobs),
                    RequestState::Generation(g) => (g.d, g.media),
                    RequestState::Cancelling(_) => unreachable!(),
                };
                if !media.is_empty() {
                    // Vision preparation can precede the text lease.
                    self.actions.push(RouterAction::CancelOnNode {
                        node_id: allocation.node,
                        msg: CancelOnNodeMsg {
                            req_id: id,
                            replica_id: Some(allocation.replica),
                        },
                    });
                    self.emit_drop_media(id, &media);
                }
                allocation.release(self, false);
                return;
            }
            let pending = match state {
                RequestState::Prefill(mut state) => {
                    self.emit_drop_media(id, &state.job.media_blobs);
                    if let Some(binding) = state.binding {
                        self.bound_decode_leases.remove(&binding.lease);
                        if binding.producer.is_some() {
                            // P's only terminal receipt is already parked. A second
                            // cancellation cannot produce another acknowledgment.
                            state.p.release(self, false);
                            if let Some(d) = binding.d {
                                self.finish_failed_binding(id, d, binding.finish.is_some());
                            }
                            return;
                        }
                        state.p.cancel(self, id);
                        let release = if state.release_requested
                            && binding.uncommitted()
                            && binding
                                .finish
                                .as_ref()
                                .is_none_or(|f| f.error.is_some() && f.outputs == 0)
                        {
                            resources::PushRelease::Requested
                        } else {
                            resources::PushRelease::Bound
                        };
                        if let Some(mut d) = binding.d {
                            let decode_done =
                                binding.finish.is_some() || binding.preparation_cancelled;
                            if !decode_done {
                                d.cancel(self, id);
                            }
                            // An early decoder receipt does not retire the producer's DMA.
                            Fence::Push {
                                p: state.p,
                                d,
                                decode_done,
                                release,
                            }
                        } else {
                            Fence::Single(state.p)
                        }
                    } else {
                        state.p.cancel(self, id);
                        Fence::Single(state.p)
                    }
                }
                RequestState::Generation(mut g) => {
                    self.emit_drop_media(id, &g.media);
                    if g.pending_finish.is_some() {
                        g.d.release(self, false);
                        if let Some(source) = g.source {
                            source.release(self);
                        }
                        return;
                    }
                    g.d.cancel(self, id);
                    if let Some(source) = g.source {
                        Fence::Pull { d: g.d, source }
                    } else {
                        Fence::Single(g.d)
                    }
                }
                RequestState::Cancelling(fence) => {
                    self.active.insert(id, RequestState::Cancelling(fence));
                    return;
                }
            };
            self.wait_fence(id, pending);
        }
    }

    pub(super) fn pop_prefill(&mut self, id: ReqId) -> Option<crate::queue::PrefillQueueEntry> {
        self.deferred_prefills.remove(&id);
        let e = self.prefill_queue.take_for_dispatch(id)?;
        if let Some(pin) = e.pin {
            let _ = self.cache.unpin_prefix(pin);
        }
        Some(e)
    }

    pub(super) fn clear_retiring(&mut self, id: ReqId) -> bool {
        let Some(d) = self.retiring.remove(&id) else {
            return false;
        };
        let reject = d.require_preparation_cancel && self.prefill_queue.get(id).is_some();
        d.release(self, false);
        if reject {
            self.fail_queued(
                id,
                ApiError::unavailable(
                    "node_unavailable",
                    "lost decoder could not confirm cancellation before execution",
                ),
            );
        }
        reject
    }

    pub(super) fn force_clear_cancelling_for_node(&mut self, node: NodeId) {
        let orphans: Vec<_> = self
            .retiring
            .iter()
            .filter(|(_, d)| d.node == node)
            .map(|(&id, _)| id)
            .collect();
        for id in orphans {
            self.clear_retiring(id);
        }
        let ids: Vec<_> = self
            .active
            .iter()
            .filter_map(|(&id, state)| {
                matches!(state,RequestState::Cancelling(fence) if fence.touches(node)).then_some(id)
            })
            .collect();
        for id in ids {
            self.acknowledge(id, Ack::Node(node));
        }
    }

    /// Dispatch failure is a terminal acknowledgment only for the command that
    /// never reached its target. A peer on a different link can still be writing.
    pub(super) fn failed_dispatch(
        &mut self,
        id: ReqId,
        lease: LeaseId,
        terminal: bool,
        error: ApiError,
    ) {
        let ingress = if let Some(state) = self.active.get(&id)
            && state.owns_lease(lease)
        {
            state.ingress().cloned()
        } else {
            None
        };
        if let Some(ingress) = ingress {
            self.cancel_request(id);
            self.fail_request(id, ingress, error);
        }
        if terminal {
            self.acknowledge(id, Ack::Lease(lease));
        }
    }

    pub(super) fn rollback_run_prefill(&mut self, cmd: &RunPrefillCmd) {
        self.failed_dispatch(
            cmd.job.req_id,
            cmd.lease,
            true,
            ApiError::unavailable(
                "prefill_dispatch_failed",
                "failed to deliver RunPrefill command to prefill node",
            ),
        );
    }

    pub(super) fn rollback_prepare_decode(&mut self, cmd: &PrepareDecodeCmd) {
        if self
            .retiring
            .get(&cmd.job.req_id)
            .is_some_and(|d| d.lease == cmd.lease)
        {
            self.on_preparation_cancelled(cmd.job.req_id, cmd.lease);
            // The outbox runs after placement. No remote acknowledgement
            // will wake a pull skipped while this reservation was retiring.
            self.decode_changed |= self.decode_queue.get(cmd.job.req_id).is_some();
            return;
        }
        self.failed_dispatch(
            cmd.job.req_id,
            cmd.lease,
            true,
            ApiError::unavailable(
                "decode_prepare_failed",
                "failed to deliver PrepareDecode command to decode node",
            ),
        );
    }

    pub(super) fn rollback_start_decode(&mut self, cmd: &StartDecodeCmd) {
        self.failed_dispatch(
            cmd.job.req_id,
            cmd.lease,
            true,
            ApiError::unavailable(
                "decode_dispatch_failed",
                "failed to deliver StartDecode command to decode node",
            ),
        );
    }

    pub(super) fn bind_pending(&self, cmd: &BindDecodeTargetCmd) -> bool {
        matches!(self.active.get(&cmd.req_id), Some(RequestState::Prefill(p))
            if p.p.lease == cmd.prefill_lease && p.binding.as_ref()
                .is_some_and(|b| b.lease == cmd.decode_lease && b.may_extend()))
    }

    pub(super) fn rollback_bind_decode_target(&mut self, cmd: &BindDecodeTargetCmd) {
        if !self.bind_pending(cmd) {
            return;
        }
        self.failed_dispatch(
            cmd.req_id,
            cmd.decode_lease,
            // A previous incremental bind may already have launched DMA.
            false,
            ApiError::unavailable(
                "bind_decode_target_failed",
                "failed to deliver BindDecodeTarget command to prefill node",
            ),
        );
    }
}

impl BoundDecodes {
    pub(super) fn rebuild(&mut self, active: &HashMap<ReqId, RequestState>) -> Result<(), String> {
        for (&lease, &(id, deadline)) in &self.owners {
            if !matches!(active.get(&id), Some(RequestState::Prefill(p)) if p.binding.as_ref().is_some_and(|b| b.lease == lease))
            {
                return Err("orphan bound decode lease".into());
            }
            if let Some(at) = deadline {
                self.deadlines.insert((at, lease));
            }
        }
        Ok(())
    }
}
