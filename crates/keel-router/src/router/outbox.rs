//! Freeze the destination of a command before it can wait for Link capacity.
//! Each pass rechecks ownership and dependencies before delivery.
use super::*;
use keel_link::Target;

pub(super) struct Delivery {
    action: RouterAction,
    destination: Option<Target<'static>>,
    generation: Option<u64>,
    blocked_at: Option<Instant>,
}

impl Delivery {
    fn mark_blocked(&mut self) {
        if self.blocked_at.is_none() && obs::enabled() {
            self.blocked_at = Some(Instant::now());
            self.action.observe_pressure(None, false);
        }
    }

    fn finish_block(&self, accepted: bool) {
        if let Some(at) = self.blocked_at {
            self.action.observe_pressure(Some(at), accepted);
        }
    }
}

#[derive(Default)]
pub(super) struct Outbox {
    pub(super) pending: VecDeque<Delivery>,
    pub(super) deferred: VecDeque<Delivery>,
    blocked: HashSet<ActionTarget>,
    retries: HashSet<RetryKey>,
    pub(super) retry_at: Option<Instant>,
    pub(super) retry_ready: bool,
}

// Track only commands that can be regenerated while an identical delivery
// waits for capacity. A retry must keep the first copy's FIFO position.
#[derive(PartialEq, Eq, Hash)]
enum RetryKey {
    Abort(crate::wire::MoveKey),
    Activate(crate::wire::MoveKey),
    Writer(crate::wire::MoveKey),
    Prepare(crate::wire::DrainBarrier),
    Stop(StopWorkloadMsg),
}

impl RetryKey {
    fn of(action: &RouterAction) -> Option<Self> {
        use crate::wire::MoveCommand;
        match action {
            RouterAction::Elastic(cmd) => match cmd.as_ref() {
                MoveCommand::Abort(key) => Some(Self::Abort(*key)),
                MoveCommand::Activate(req) => Some(Self::Activate(req.key)),
                _ => None,
            },
            RouterAction::GrantWriter { grant, .. } => Some(Self::Writer(grant.key)),
            RouterAction::PrepareStop { msg, .. } => Some(Self::Prepare(*msg)),
            RouterAction::StopWorkload { msg, .. } => Some(Self::Stop(msg.clone())),
            _ => None,
        }
    }
}

impl<P: RouterPolicy> Router<P> {
    // Base copies may be queued across a tail change. A command may carry
    // the old descriptor or omit it because the peer knew the old mapping.
    pub(super) fn refresh_queued_extents<'a>(
        &'a mut self,
        pending: impl Iterator<Item = &'a mut RouterAction>,
    ) {
        if self.changed_extents.is_empty() {
            return;
        }
        for action in self.actions.iter_mut().chain(pending) {
            for &rid in &self.changed_extents {
                let Some(meta) = self.cluster.region(rid) else {
                    continue;
                };
                let touches = |c: &SlotCopy| c.src.region == rid || c.dst.region == rid;
                let (target, exports, peers, referenced) = match action {
                    RouterAction::RunPrefill { node_id, cmd } => (
                        *node_id,
                        &mut cmd.region_exports,
                        &mut cmd.peer_addrs,
                        cmd.loads
                            .iter()
                            .chain(&cmd.optional_frontier_loads)
                            .any(touches),
                    ),
                    RouterAction::StartDecode { node_id, cmd } => (
                        *node_id,
                        &mut cmd.region_exports,
                        &mut cmd.peer_addrs,
                        cmd.loads.iter().chain(&cmd.handoff_loads).any(touches),
                    ),
                    RouterAction::PrepareDecode { node_id, cmd } => (
                        *node_id,
                        &mut cmd.region_exports,
                        &mut cmd.peer_addrs,
                        cmd.loads.iter().any(touches),
                    ),
                    RouterAction::BindDecodeTarget { node_id, cmd } => (
                        *node_id,
                        &mut cmd.region_exports,
                        &mut cmd.peer_addrs,
                        cmd.page_tables
                            .iter()
                            .any(|(_, t)| t.iter().any(|s| s.region == rid))
                            || cmd
                                .tail_slots
                                .iter()
                                .chain(&cmd.state_slots)
                                .any(|(_, s)| s.region == rid),
                    ),
                    RouterAction::ReclaimMove { node_id, cmd } => (
                        *node_id,
                        &mut cmd.region_exports,
                        &mut cmd.peer_addrs,
                        cmd.copies.iter().any(touches),
                    ),
                    RouterAction::OffloadHandoff { node_id, cmd } => (
                        *node_id,
                        &mut cmd.region_exports,
                        &mut cmd.peer_addrs,
                        cmd.copies.iter().any(touches),
                    ),
                    _ => break,
                };
                if target == meta.node || (!referenced && !exports.iter().any(|e| e.region == rid))
                {
                    continue;
                }
                exports.retain(|e| e.region != rid);
                exports.extend_from_slice(&meta.exports);
                if !peers.iter().any(|(n, _)| *n == meta.node)
                    && let Some(owner) = self.cluster.node(meta.node)
                {
                    peers.push((meta.node, owner.transport_peer_addr.clone()));
                }
            }
        }
        self.changed_extents.clear();
    }

    pub(super) fn rollback_failed_action(&mut self, action: &RouterAction) {
        match action {
            RouterAction::Elastic(cmd) => self.undelivered_move(cmd),
            RouterAction::GrantWriter { grant, .. } if self.valid_writer(grant.key) => {
                self.on_move_receipt(crate::wire::MoveReceipt::Failed(grant.key))
            }
            RouterAction::AssignNodeSpec { node_id, .. }
                if self.valid_action(action) && self.distributed_assignment(*node_id).is_some() =>
            {
                self.retire_nodes(&[*node_id], NodeLossReason::RegistrationFailed)
            }
            RouterAction::Transfer { node_id, cmd }
                if self.fleet.node(cmd.replica) == Some(*node_id)
                    && self.fleet.pending_transfer(cmd) =>
            {
                self.on_node_down(*node_id)
            }
            RouterAction::StartRequest { cmd, .. } if self.fleet.pending_request(cmd).is_some() => {
                self.reject_native(cmd.job.req_id, cmd.permit)
            }
            RouterAction::PrepareVision { cmd, .. } if self.valid_action(action) => {
                self.fail_queued(
                    cmd.req_id,
                    ApiError::unavailable("vision_unreachable", "vision replica unavailable"),
                );
            }
            RouterAction::RunPrefill { cmd, .. } => {
                if self
                    .active
                    .get(&cmd.job.req_id)
                    .is_some_and(|state| state.owns_lease(cmd.lease))
                {
                    self.record_dispatch_failure(cmd.job.req_id);
                }
                self.rollback_run_prefill(cmd);
            }
            RouterAction::StartDecode { node_id, cmd } => {
                self.unmark_known_regions(*node_id, &cmd.region_exports);
                self.rollback_start_decode(cmd);
            }
            RouterAction::PrepareDecode { node_id, cmd } => {
                self.unmark_known_regions(*node_id, &cmd.region_exports);
                self.rollback_prepare_decode(cmd);
            }
            RouterAction::BindDecodeTarget { node_id, cmd } => {
                self.unmark_known_regions(*node_id, &cmd.region_exports);
                self.rollback_bind_decode_target(cmd);
            }
            RouterAction::RelayHandoffCommit { msg, .. } => {
                if self.relay_superseded(msg) {
                    return;
                }
                // The decoder already owns its workspace and may still be loading.
                self.failed_dispatch(
                    msg.req_id,
                    msg.decode_lease,
                    false,
                    ApiError::unavailable(
                        "handoff_relay_failed",
                        "failed to deliver handoff commit",
                    ),
                );
            }
            RouterAction::ReclaimMove { node_id, cmd } => {
                self.unmark_known_regions(*node_id, &cmd.region_exports);
                self.rollback_reclaim_move(cmd.ticket);
            }
            RouterAction::OffloadHandoff { node_id, cmd } => {
                self.unmark_known_regions(*node_id, &cmd.region_exports);
                self.rollback_offload_handoff(cmd.req_id, cmd.ticket);
            }
            _ => {}
        }
    }
}

impl<P: RouterPolicy> RouterEndpoint<P> {
    /// A deferred item precedes every unscanned item on its lane. Rebuild
    /// blocked targets and retry keys from that order on the new sessions.
    pub(super) fn export_effects(&self, _now: Instant) -> Result<Vec<u8>, String> {
        let mut actions = Vec::with_capacity(self.pending_actions_len());
        for item in self.outbox.deferred.iter().chain(&self.outbox.pending) {
            let (destination, generation) = self.delivery_target(&item.action);
            let same_target = match (item.destination, destination) {
                (Some(Target::Addr(a)), Some(Target::Addr(b))) => a == b,
                (Some(Target::Session(a, s)), Some(Target::Session(b, t))) => {
                    a == b && s == t && self.link.session(a.peer).is_some_and(|(sid, _)| sid == s)
                }
                _ => false,
            };
            if !same_target || item.generation != generation {
                return Err("unsent command has a stale destination".into());
            }
            actions.push(&item.action);
        }
        actions.extend(&self.router.actions);
        if actions
            .iter()
            .any(|a| matches!(action_target(a), ActionTarget::Addr(_)))
        {
            return Err("settle address-only shutdown and fence commands before migration".into());
        }
        postcard::to_allocvec(&actions).map_err(|e| format!("encode router effects: {e}"))
    }

    pub(super) fn import_effects(&mut self, data: &[u8], _now: Instant) -> Result<(), String> {
        let (actions, rest) = postcard::take_from_bytes::<Vec<RouterAction>>(data)
            .map_err(|e| format!("decode router effects: {e}"))?;
        if !rest.is_empty()
            || actions
                .iter()
                .any(|a| matches!(action_target(a), ActionTarget::Addr(_)))
        {
            return Err("invalid router effects".into());
        }
        self.outbox = Outbox::default();
        self.router.actions = actions;
        self.pending_poll |= !self.router.actions.is_empty();
        Ok(())
    }

    pub(super) fn flush_actions(
        &mut self,
        mut limit: usize,
        charge: &mut impl FnMut() -> bool,
    ) -> bool {
        if self
            .worker_handoff
            .as_ref()
            .is_some_and(migrate_peers::WorkerHandoff::blocks_dispatch)
        {
            return false;
        }
        self.router.refresh_queued_extents(
            self.outbox
                .pending
                .iter_mut()
                .chain(&mut self.outbox.deferred)
                .map(|d| &mut d.action),
        );
        // A resumed scan visits a finite snapshot before retrying the
        // blocked prefix. Keep capacity notifications latched across yields.
        // Admissions arriving after the snapshot stay in Router::actions.
        // Otherwise an unrelated busy target could stretch this scan forever.
        if !self.outbox.pending.is_empty() && (self.send_slice(&mut limit, charge) || limit == 0) {
            return !self.outbox.pending.is_empty()
                || !self.router.actions.is_empty()
                || (self.outbox.retry_ready && !self.outbox.deferred.is_empty());
        }
        if self.outbox.retry_ready || self.outbox.retry_at.is_some_and(|at| at <= Instant::now()) {
            std::mem::swap(&mut self.outbox.pending, &mut self.outbox.deferred);
            self.outbox.blocked.clear();
            self.outbox.retry_ready = false;
            self.outbox.retry_at = None;
        }
        loop {
            let mut drained = std::mem::take(&mut self.router.actions);
            for action in drained.drain(..) {
                if let Some(key) = RetryKey::of(&action)
                    && !self.outbox.retries.insert(key)
                {
                    continue;
                }
                let delivery = self.delivery(action);
                self.outbox.pending.push_back(delivery);
            }
            // Delivery construction is read-only. Return the allocation before
            // send_slice can enqueue follow-up actions, bounding retained space
            // after exceptional bursts.
            if drained.capacity() <= 1024 {
                self.router.actions = drained;
            }
            if self.send_slice(&mut limit, charge) || limit == 0 || self.router.actions.is_empty() {
                return !self.outbox.pending.is_empty() || !self.router.actions.is_empty();
            }
        }
    }

    fn send_slice(&mut self, limit: &mut usize, charge: &mut impl FnMut() -> bool) -> bool {
        while *limit > 0
            && let Some(delivery) = self.outbox.pending.pop_front()
        {
            *limit = if charge() { 0 } else { *limit - 1 };
            let retry = RetryKey::of(&delivery.action);
            if let Some(blocked) = self.try_delivery(delivery) {
                self.outbox.deferred.push_back(blocked);
            } else if let Some(key) = retry {
                self.outbox.retries.remove(&key);
            }
        }
        !self.outbox.pending.is_empty()
    }

    fn try_delivery(&mut self, mut delivery: Delivery) -> Option<Delivery> {
        let action = &mut delivery.action;
        let target = action_target(action);
        if !self.router.valid_action(action)
            || !self.generation_matches(&target, delivery.generation)
        {
            self.router.rollback_failed_action(action);
            delivery.finish_block(false);
            return None;
        }
        // Role commands have their own retry timer. Enqueuing another
        // copy while the destination is blocked would grow without bound.
        if let RouterAction::SetReplicaRole(cmd) = &*action {
            if !self.outbox.blocked.contains(&target)
                && matches!(self.send_to_target(action, delivery.destination), Ok(true))
            {
                self.router.role_command_sent(cmd);
            }
            return None;
        }
        if self.outbox.blocked.contains(&target) {
            delivery.mark_blocked();
            return Some(delivery);
        }
        if self.router.expire_unsent(action) {
            delivery.finish_block(false);
            return None;
        }
        if let RouterAction::StartRequest { cmd, .. } = action
            && !self.router.ready_native(cmd)
        {
            delivery.finish_block(false);
            return None;
        }
        if let RouterAction::RunPrefill { cmd, .. } = action
            && !self.router.ready_dispatch(cmd)
        {
            delivery.finish_block(false);
            return None;
        }
        match self.send_to_target(action, delivery.destination) {
            Ok(true) => {
                self.router.io_fences.delivered(action);
                if obs::enabled() {
                    action.observe_delivery();
                }
                if let RouterAction::StartRequest { cmd, .. } = action {
                    self.router.fleet.publish(cmd);
                    self.router.commit_dispatch(cmd.job.req_id);
                }
                if let RouterAction::RunPrefill { node_id, cmd } = action {
                    self.router.accept_dispatch(*node_id, cmd);
                }
                delivery.finish_block(true);
            }
            Err(keel_link::Error::Full) => {
                self.outbox.blocked.insert(target);
                delivery.mark_blocked();
                self.outbox
                    .retry_at
                    .get_or_insert_with(|| Instant::now() + Duration::from_millis(1));
                return Some(delivery);
            }
            Ok(false) | Err(_) => {
                self.router.rollback_failed_action(action);
                delivery.finish_block(false);
            }
        }
        None
    }
}

impl<P: RouterPolicy> Router<P> {
    // Check identity before deadlines. Another queue entry may already
    // occupy a cancelled request's ID when a blocked command wakes up.
    pub(super) fn expire_unsent(&mut self, action: &RouterAction) -> bool {
        match action {
            RouterAction::PrepareVision { cmd, .. }
                if self.prefill_queue.waits.overdue(cmd.req_id, Instant::now()) =>
            {
                self.expire_prefill(cmd.req_id);
            }
            RouterAction::OffloadHandoff { cmd, .. }
                if self.decode_queue.waits.overdue(cmd.req_id, Instant::now()) =>
            {
                self.expire_decode(cmd.req_id);
                // The command never left the outbox. Settle its staging
                // reservation here because no remote receipt can arrive.
                self.rollback_failed_action(action);
            }
            _ => return false,
        }
        true
    }

    // A direct commit can overtake the relay on another Link connection.
    // A stale relay failure cannot revoke an already active decoder.
    fn relay_superseded(&self, msg: &HandoffCommitMsg) -> bool {
        match self.active.get(&msg.req_id) {
            Some(RequestState::Generation(g)) => g.d.lease == msg.decode_lease && g.push_activated,
            Some(RequestState::Prefill(p)) => p.binding.as_ref().is_some_and(|b| {
                b.lease == msg.decode_lease && (b.activation.is_some() || b.finish.is_some())
            }),
            _ => false,
        }
    }

    /// Validate execution ownership at the delivery boundary. A command queued
    /// for a surviving node can refer to a remote region withdrawn in the meantime.
    pub(super) fn valid_action(&self, action: &RouterAction) -> bool {
        let cluster = &self.cluster;
        let replica = |id, node_id| cluster.replica(id).is_some_and(|r| r.node_id == node_id);
        let attempt = |id, lease| self.active.get(&id).is_some_and(|s| s.owns_lease(lease));
        let assignment = |id, incarnation, generation| {
            cluster.node(id).is_some_and(|n| {
                n.incarnation == incarnation
                    && n.assignment_generation == generation
                    && !matches!(
                        n.lifecycle,
                        NodeLifecycle::Failed | NodeLifecycle::Deregistered
                    )
            })
        };
        let copies = |list: &[SlotCopy]| {
            list.iter().all(|copy| {
                cluster
                    .region(copy.src.region)
                    .is_some_and(|src| src.node == copy.src_node)
                    && cluster.region(copy.dst.region).is_some()
            })
        };
        match action {
            RouterAction::StartRequest { node_id, cmd } => {
                self.fleet
                    .pending_request(cmd)
                    .is_some_and(|p| p.node == *node_id)
                    && self.fleet.node(cmd.replica) == Some(*node_id)
                    && cluster
                        .node(*node_id)
                        .is_some_and(|n| n.healthy && n.lifecycle == NodeLifecycle::Active)
            }
            RouterAction::Transfer { node_id, cmd } => {
                self.fleet.node(cmd.replica) == Some(*node_id) && self.fleet.pending_transfer(cmd)
            }
            RouterAction::PrepareVision { node_id, cmd } => {
                self.vision.get(&cmd.req_id).is_some_and(|p| {
                    p.replica == cmd.replica_id && p.node == *node_id && p.attempt == cmd.attempt
                })
            }
            RouterAction::Elastic(cmd) => self.valid_move_command(cmd),
            RouterAction::GrantWriter { grant, .. } => self.valid_writer(grant.key),
            RouterAction::SetReplicaRole(cmd) => self
                .role_changes
                .get(&cmd.replica_id)
                .is_some_and(|op| op.command == *cmd),
            RouterAction::RecoverReplica { node_id, cmd } => {
                assignment(*node_id, cmd.incarnation, cmd.generation)
                    && replica(cmd.replica_id, *node_id)
            }
            RouterAction::UpdateReplicaSchedParams { node_id, cmd } => {
                replica(cmd.replica_id, *node_id)
            }
            RouterAction::RunPrefill { node_id, cmd } => {
                attempt(cmd.job.req_id, cmd.lease)
                    && replica(cmd.replica_id, *node_id)
                    && copies(&cmd.loads)
            }
            RouterAction::PrepareDecode { node_id, cmd } => {
                attempt(cmd.job.req_id, cmd.lease)
                    && replica(cmd.replica_id, *node_id)
                    && replica(cmd.prefill_replica, cmd.prefill_node)
                    && copies(&cmd.loads)
            }
            RouterAction::StartDecode { node_id, cmd } => {
                attempt(cmd.job.req_id, cmd.lease)
                    && replica(cmd.replica_id, *node_id)
                    && copies(&cmd.loads)
                    && copies(&cmd.handoff_loads)
            }
            RouterAction::ReleaseDecodeTarget { node_id, cmd } => {
                self.release_pending(*cmd) == Some(*node_id)
            }
            RouterAction::BindDecodeTarget { node_id, cmd } => {
                self.bind_pending(cmd)
                    && replica(cmd.replica_id, *node_id)
                    && replica(cmd.decode_replica, cmd.decode_node)
            }
            RouterAction::RelayHandoffCommit { node_id, msg } => {
                attempt(msg.req_id, msg.decode_lease)
                    && replica(msg.replica_id, *node_id)
                    && !self.relay_superseded(msg)
            }
            RouterAction::ReclaimMove { cmd, .. } => copies(&cmd.copies),
            RouterAction::OffloadHandoff { cmd, .. } => {
                self.decode_queue
                    .get(cmd.req_id)
                    .is_some_and(|e| e.offload_ticket == Some(cmd.ticket))
                    && copies(&cmd.copies)
            }
            RouterAction::SharedLoadDone { node_id, msg } => replica(msg.replica_id, *node_id),
            RouterAction::SealProgress { node_id, .. } => cluster.node(*node_id).is_some_and(|n| {
                !matches!(
                    n.lifecycle,
                    NodeLifecycle::Failed | NodeLifecycle::Deregistered
                )
            }),
            RouterAction::CancelOnNode { node_id, msg } => msg
                .replica_id
                .is_none_or(|id| replica(id, *node_id) || self.fleet.node(id) == Some(*node_id)),
            RouterAction::AssignNodeSpec { node_id, cmd } => {
                assignment(*node_id, cmd.incarnation, cmd.assignment.generation)
                    && cluster
                        .node(*node_id)
                        .is_some_and(|n| n.lifecycle == NodeLifecycle::Starting)
            }
            RouterAction::PrepareStop { node_id, msg } => {
                assignment(*node_id, msg.incarnation, msg.generation)
                    && self.current_operation(*node_id) == Some(msg.operation)
            }
            RouterAction::StopWorkload { node_id, msg } => {
                assignment(*node_id, msg.incarnation, msg.generation)
            }
            RouterAction::SetNodeDrain { node_id, msg } => {
                assignment(*node_id, msg.incarnation, msg.generation)
            }
            RouterAction::ShutdownNode { msg, .. } => cluster.node(msg.node_id).is_none_or(|n| {
                n.incarnation == msg.incarnation && n.assignment_generation == msg.generation
            }),
            RouterAction::RegionFailed { node_id, .. } => {
                cluster.node(*node_id).is_some_and(|n| n.healthy)
            }
            RouterAction::JobFailed { .. }
            | RouterAction::DropMedia { .. }
            | RouterAction::FenceNode { .. } => true,
        }
    }
}

impl<P: RouterPolicy> RouterEndpoint<P> {
    fn direct_target(&self, addr: Addr) -> Option<Target<'static>> {
        if addr.peer == Peer::LOCAL {
            Some(Target::Addr(addr))
        } else {
            self.link
                .session(addr.peer)
                .map(|(id, _)| Target::Session(addr, id))
        }
    }

    fn delivery(&self, action: RouterAction) -> Delivery {
        let (destination, generation) = self.delivery_target(&action);
        Delivery {
            action,
            generation,
            destination,
            blocked_at: None,
        }
    }

    fn delivery_target(&self, action: &RouterAction) -> (Option<Target<'static>>, Option<u64>) {
        let mut generation = None;
        let destination = match action {
            RouterAction::FenceNode { target_addr, .. } => self.direct_target(*target_addr),
            RouterAction::ShutdownNode { target_addr, msg } => {
                self.sessions.target(*target_addr, msg.node_id)
            }
            RouterAction::GrantWriter { ingress, grant } => {
                let addr = Addr {
                    peer: self.link.peer(&ingress.proc_name),
                    ep: EpId(ingress.ep_id),
                };
                self.gateways
                    .accepts(addr, self.link.session(addr.peer), grant.key.req)
                    .then(|| self.direct_target(addr))
                    .flatten()
            }
            RouterAction::JobFailed { ingress, msg } => {
                let addr = Addr {
                    peer: self.link.peer(&ingress.proc_name),
                    ep: EpId(ingress.ep_id),
                };
                let session = self.link.session(addr.peer);
                if self.gateways.accepts(addr, session, msg.req_id) {
                    if addr.peer == Peer::LOCAL {
                        Some(Target::Addr(addr))
                    } else {
                        session.map(|(id, _)| Target::Session(addr, id))
                    }
                } else {
                    None
                }
            }
            RouterAction::DropMedia {
                worker_proc,
                worker_ep,
                ..
            } => {
                let ep = if worker_ep.is_empty() {
                    self.router
                        .cluster()
                        .preprocess_workers()
                        .find(|w| &w.proc_name == worker_proc)
                        .map(|w| w.ep_name.as_str())
                } else {
                    Some(worker_ep.as_str())
                };
                ep.and_then(|ep| {
                    self.direct_target(Addr {
                        peer: self.link.peer(worker_proc),
                        ep: EpId::of(ep),
                    })
                })
            }
            _ => {
                let ActionTarget::Node(id) = action_target(action) else {
                    unreachable!()
                };
                generation = self
                    .router
                    .cluster
                    .node(id)
                    .map(|n| n.assignment_generation);
                self.node_target(id)
            }
        };
        (destination, generation)
    }

    fn generation_matches(&self, target: &ActionTarget, generation: Option<u64>) -> bool {
        match target {
            ActionTarget::Node(id) => self.router.cluster.node(*id).is_some_and(|n| {
                n.control_addr.is_some() && Some(n.assignment_generation) == generation
            }),
            _ => true,
        }
    }

    fn send_to_target(
        &self,
        action: &RouterAction,
        destination: Option<Target<'static>>,
    ) -> Result<bool, keel_link::Error> {
        let Some(to) = destination else {
            return Ok(false);
        };
        let normal = SendOpts {
            prio: Prio::Normal,
            flush: if self.link.has_runtime_driver() {
                Flush::Defer
            } else {
                Flush::Now
            },
        };
        let urgent = SendOpts {
            prio: Prio::Urgent,
            flush: Flush::Now,
        };
        let ep = &self.endpoint;
        // Invalidation, cancellation and stop barriers follow preceding admissions on the same FIFO.
        match action {
            RouterAction::StartRequest { cmd, .. } => {
                ep.send_notify_ref(to, &crate::wire::START_REQUEST, cmd, normal)
            }
            RouterAction::Transfer { cmd, .. } => {
                ep.send_notify_ref(to, &crate::wire::TRANSFER, cmd, normal)
            }
            RouterAction::PrepareVision { cmd, .. } => {
                ep.send_notify_ref(to, &PREPARE_VISION, cmd, normal)
            }
            RouterAction::RunPrefill { cmd, .. } => {
                ep.send_notify_ref(to, &RUN_PREFILL, cmd, normal)
            }
            RouterAction::Elastic(cmd) => {
                ep.send_notify_ref(to, &crate::wire::MOVE_COMMAND, cmd.as_ref(), normal)
            }
            RouterAction::GrantWriter { grant, .. } => {
                ep.send_notify_ref(to, &crate::wire::WRITER_GRANT, grant, normal)
            }
            RouterAction::SetReplicaRole(cmd) => {
                ep.send_notify_ref(to, &SET_REPLICA_ROLE, cmd, normal)
            }
            RouterAction::RecoverReplica { cmd, .. } => {
                ep.send_notify_ref(to, &crate::wire::RECOVER_REPLICA, cmd, normal)
            }
            RouterAction::UpdateReplicaSchedParams { cmd, .. } => {
                ep.send_notify(to, &UPDATE_REPLICA_SCHED_PARAMS, *cmd, normal)
            }
            RouterAction::StartDecode { cmd, .. } => {
                ep.send_notify_ref(to, &START_DECODE, cmd, normal)
            }
            RouterAction::PrepareDecode { cmd, .. } => {
                ep.send_notify_ref(to, &PREPARE_DECODE, cmd, normal)
            }
            RouterAction::ReleaseDecodeTarget { cmd, .. } => {
                ep.send_notify(to, &crate::wire::RELEASE_DECODE_TARGET, *cmd, normal)
            }
            RouterAction::BindDecodeTarget { cmd, .. } => {
                ep.send_notify_ref(to, &BIND_DECODE_TARGET, cmd, normal)
            }
            RouterAction::RelayHandoffCommit { msg, .. } => {
                ep.send_notify_ref(to, &HANDOFF_COMMIT, msg, urgent)
            }
            RouterAction::ReclaimMove { cmd, .. } => {
                ep.send_notify_ref(to, &RECLAIM_MOVE, cmd, normal)
            }
            RouterAction::OffloadHandoff { cmd, .. } => {
                ep.send_notify_ref(to, &OFFLOAD_HANDOFF, cmd, normal)
            }
            RouterAction::RegionFailed { msg, .. } => {
                ep.send_notify_ref(to, &REGION_FAILED, msg, normal)
            }
            RouterAction::SharedLoadDone { msg, .. } => {
                ep.send_notify_ref(to, &SHARED_LOAD_DONE, msg, normal)
            }
            RouterAction::SealProgress { msg, .. } => {
                ep.send_notify(to, &SEAL_PROGRESS, *msg, normal)
            }
            RouterAction::JobFailed { msg, .. } => ep.send_notify_ref(to, &JOB_FAILED, msg, urgent),
            RouterAction::CancelOnNode { msg, .. } => {
                ep.send_notify_ref(to, &CANCEL_ON_NODE, msg, normal)
            }
            RouterAction::DropMedia { msg, .. } => ep.send_notify_ref(to, &DROP_MEDIA, msg, urgent),
            RouterAction::AssignNodeSpec { cmd, .. } => {
                ep.send_notify_ref(to, &ASSIGN_NODE_SPEC, cmd, urgent)
            }
            RouterAction::SetNodeDrain { msg, .. } => {
                ep.send_notify_ref(to, &SET_NODE_DRAIN, msg, normal)
            }
            RouterAction::PrepareStop { msg, .. } => {
                ep.send_notify(to, &crate::wire::PREPARE_STOP, *msg, normal)
            }
            RouterAction::StopWorkload { msg, .. } => {
                ep.send_notify_ref(to, &STOP_WORKLOAD, msg, normal)
            }
            RouterAction::ShutdownNode { msg, .. } => {
                ep.send_notify_ref(to, &SHUTDOWN_NODE, msg, urgent)
            }
            RouterAction::FenceNode { msg, .. } => ep.send_notify_ref(to, &FENCE_NODE, msg, urgent),
        }?;
        if matches!(normal.flush, Flush::Defer) && !self.link.has_runtime_driver() {
            self.link.flush();
        }
        Ok(true)
    }

    #[cfg(test)]
    pub(super) fn try_send_action(&self, action: &RouterAction) -> Result<bool, keel_link::Error> {
        let ActionTarget::Node(id) = action_target(action) else {
            unreachable!()
        };
        self.send_to_target(action, self.node_target(id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::default_policy;

    fn stop(id: u32, generation: u64) -> RouterAction {
        RouterAction::StopWorkload {
            node_id: NodeId(id),
            msg: StopWorkloadMsg {
                node_id: NodeId(id),
                incarnation: IncarnationId(1),
                generation,
                reason: StopWorkloadMsg::DRAIN_TIMEOUT.into(),
            },
        }
    }

    #[test]
    fn lifecycle_retries_coalesce_across_slices_and_retire_with_delivery() {
        let link = keel_link::Link::new(Default::default()).unwrap();
        let ep = link.endpoint("router", Default::default()).unwrap();
        let mut svc = RouterEndpoint::new(
            Router::new(default_policy(), RouterConfig::default()),
            link,
            ep,
        );
        for generation in [1, 1, 2, 2] {
            for id in 0..128 {
                svc.router.actions.push(stop(id, generation));
            }
        }
        assert!(svc.flush_actions(0, &mut || false));
        assert_eq!(svc.pending_actions_len(), 256);
        // Preserve the blocked FIFO across new arrivals. A different
        // generation must retain an independent delivery.
        std::mem::swap(&mut svc.outbox.pending, &mut svc.outbox.deferred);
        svc.router.actions.push(stop(0, 1));
        svc.router.actions.push(stop(0, 3));
        assert!(svc.flush_actions(0, &mut || false));
        assert_eq!(svc.pending_actions_len(), 257);
        svc.outbox.retry_ready = true;
        for _ in 0..40 {
            if !svc.flush_actions(7, &mut || false) {
                break;
            }
        }
        assert_eq!(svc.pending_actions_len(), 0);
        svc.router.actions.push(stop(0, 1));
        assert!(svc.flush_actions(0, &mut || false));
        assert_eq!(svc.pending_actions_len(), 1);
    }
}
