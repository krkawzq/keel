//! A heartbeat timeout withdraws a peer from placement. It says nothing
//! about reads or writes the peer may have already posted to a surviving NIC.
use super::*;

/// A fence covers every access issued by this workload, across all transport
/// registrations. A provider must never acknowledge a subset of its regions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FenceTarget {
    pub epoch: u64,
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FenceStatus {
    Pending,
    Confirmed(FenceTarget),
    Unsupported,
    Failed,
}

/// Nonblocking adapter to an independent transport owner. Requests are
/// idempotent per target. Implementations may start revocation on first poll.
pub trait TransportFenceProvider: Send {
    fn poll_fence(&mut self, target: FenceTarget) -> FenceStatus;
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct IoFences {
    // Sent migration work can still reach a surviving destination.
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    moves: HashMap<TicketId, NodeId>,
    // The request may leave the active table before its producer's last read.
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    captures: HashMap<LeaseId, CaptureSource>,
    // A load may retain candidates in several remote pools.
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    loads: HashMap<TicketId, (NodeId, ReqId, LeaseId)>,
    // A producer can write D until its push stops. D also has to release the lease.
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    pushes: HashMap<LeaseId, Push>,
    // START_DECODE owns a remote source only after Link accepts delivery.
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    pulls: HashMap<LeaseId, (NodeId, ReqId)>,
    // Checkpoint DMA may be independent of the ordinary page fill ticket.
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    restores: HashMap<LeaseId, (NodeId, ReqId)>,
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    held: HashMap<NodeId, Held>,
    pub(super) retired: VecDeque<RetirementReport>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CaptureSource {
    req: ReqId,
    node: NodeId,
    scope: Option<u128>,
    released: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Push {
    producer: NodeId,
    req: ReqId,
    prefill: LeaseId,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct HeldLease {
    req: ReqId,
    push: Option<Push>,
    // A checkpoint access is independent of the inbound push, even for
    // colocated replicas. A producer receipt cannot release both.
    checkpoint: bool,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Held {
    imports: Vec<crate::wire::MoveKey>,
    target: FenceTarget,
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    tickets: HashMap<TicketId, (ReqId, LeaseId)>,
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    leases: HashMap<LeaseId, HeldLease>,
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    sources: HashMap<LeaseId, (ReqId, PullSource)>,
}

impl IoFences {
    /// Detached captures and retired DMA can outlive the logical request.
    /// Multiple failed executors may independently hold the same lease.
    pub(super) fn migration_holds(&self) -> impl Iterator<Item = (LeaseId, ReqId)> + '_ {
        self.held
            .values()
            .flat_map(|held| held.leases.iter().map(|(&lease, h)| (lease, h.req)))
            .chain(
                self.captures
                    .iter()
                    .filter_map(|(&lease, c)| c.released.then_some((lease, c.req))),
            )
    }

    pub(super) fn migration_sources(&self) -> impl Iterator<Item = &(ReqId, PullSource)> {
        self.held.values().flat_map(|h| h.sources.values())
    }

    pub(super) fn validate_migration_io(
        &self,
        leases: &HashMap<LeaseId, ReqId>,
        loads: &HashMap<TicketId, (NodeId, ReqId, LeaseId)>,
    ) -> Result<(), String> {
        let owns = |lease, req| leases.get(&lease) == Some(&req);
        if self
            .loads
            .iter()
            .any(|(ticket, owner)| loads.get(ticket) != Some(owner))
            || self.captures.iter().any(|(&l, c)| !owns(l, c.req))
            || self
                .pulls
                .iter()
                .chain(&self.restores)
                .any(|(&l, &(_, id))| !owns(l, id))
            || self.pushes.iter().any(|(&l, p)| !owns(l, p.req))
        {
            return Err("I/O obligation has no matching request grant".into());
        }
        Ok(())
    }

    pub(super) fn validate_held(&self) -> Result<(), String> {
        for (node, held) in &self.held {
            if held.target.node_id != *node
                || held.leases.values().any(|lease| {
                    (!lease.checkpoint && lease.push.is_none())
                        || lease
                            .push
                            .is_some_and(|push| push.producer != *node || push.req != lease.req)
                })
            {
                return Err("inconsistent inherited I/O fence".into());
            }
        }
        Ok(())
    }

    pub(super) fn delivered(&mut self, action: &RouterAction) {
        let (node, req, lease, loads, ticket) = match action {
            RouterAction::ReclaimMove { node_id, cmd } => {
                self.moves.insert(cmd.ticket, *node_id);
                return;
            }
            RouterAction::RunPrefill { node_id, cmd } => {
                if (cmd.restore_pos.is_some() && cmd.loads.iter().any(|c| c.src_node != *node_id))
                    || cmd
                        .optional_frontier_loads
                        .iter()
                        .any(|c| c.src_node != *node_id)
                {
                    self.track_frontier(cmd.lease, *node_id, cmd.job.req_id);
                }
                (
                    *node_id,
                    cmd.job.req_id,
                    cmd.lease,
                    &cmd.loads,
                    cmd.load_ticket,
                )
            }
            RouterAction::StartDecode { node_id, cmd } => {
                if cmd.handoff.prefill_node != *node_id {
                    self.pulls.insert(cmd.lease, (*node_id, cmd.job.req_id));
                }
                (
                    *node_id,
                    cmd.job.req_id,
                    cmd.lease,
                    &cmd.loads,
                    cmd.load_ticket,
                )
            }
            RouterAction::PrepareDecode { node_id, cmd } => (
                *node_id,
                cmd.job.req_id,
                cmd.lease,
                &cmd.loads,
                cmd.load_ticket,
            ),
            RouterAction::BindDecodeTarget { node_id, cmd } => {
                self.pushes.insert(
                    cmd.decode_lease,
                    Push {
                        producer: *node_id,
                        req: cmd.req_id,
                        prefill: cmd.prefill_lease,
                    },
                );
                return;
            }
            _ => return,
        };
        if let Some(ticket) = ticket
            && loads.iter().any(|c| c.src_node != node)
        {
            self.loads.insert(ticket, (node, req, lease));
        }
    }

    pub(super) fn forget_empty(&mut self, node: NodeId) {
        self.held.remove(&node);
    }

    fn start(&mut self, target: FenceTarget) {
        self.held.entry(target.node_id).or_insert_with(|| Held {
            imports: Vec::new(),
            target,
            tickets: HashMap::new(),
            leases: HashMap::new(),
            sources: HashMap::new(),
        });
    }

    pub(super) fn pending(&self, node: NodeId) -> (usize, usize) {
        let Some(held) = self.held.get(&node) else {
            return (0, 0);
        };
        let transfers = held.tickets.len()
            + held.imports.len()
            + self
                .loads
                .values()
                .map(|(n, _, _)| n)
                .chain(self.moves.values())
                .filter(|&&n| n == node)
                .count();
        let leases = held.leases.len()
            + held.sources.len()
            + self
                .restores
                .values()
                .map(|(n, _)| n)
                .chain(self.pushes.values().map(|p| &p.producer))
                .filter(|&&n| n == node)
                .count();
        let captures = self.captures.values().filter(|c| c.node == node).count();
        (transfers, leases + captures)
    }

    pub(super) fn owns_move(&self, node: NodeId, ticket: TicketId) -> bool {
        self.moves.get(&ticket) == Some(&node)
    }

    pub(super) fn owns_load(&self, node: NodeId, req: ReqId, ticket: TicketId) -> bool {
        self.loads
            .get(&ticket)
            .is_some_and(|&(n, r, _)| (n, r) == (node, req))
            || self
                .held
                .get(&node)
                .and_then(|held| held.tickets.get(&ticket))
                .is_some_and(|&(r, _)| r == req)
    }

    /// Return a live executor only for the first receipt of a delivered move.
    /// A retired executor can settle its old ticket but cannot publish a copy.
    pub(super) fn finish_move(&mut self, ticket: TicketId, ok: bool) -> (bool, Option<NodeId>) {
        match self.moves.remove(&ticket) {
            Some(node) if self.held.contains_key(&node) => (false, None),
            owner => (ok, owner),
        }
    }

    pub(super) fn load_executor(&self, ticket: TicketId) -> Option<NodeId> {
        self.loads.get(&ticket).map(|&(node, _, _)| node)
    }

    pub(super) fn defer_load(&mut self, ticket: TicketId) -> bool {
        if let Some((node, req, lease)) = self.loads.remove(&ticket)
            && let Some(held) = self.held.get_mut(&node)
        {
            held.tickets.insert(ticket, (req, lease));
            return true;
        }
        false
    }

    pub(super) fn retire_late_load(&mut self, ticket: TicketId) -> bool {
        self.held
            .values_mut()
            .any(|held| held.tickets.remove(&ticket).is_some())
    }

    pub(super) fn track_frontier(&mut self, lease: LeaseId, node: NodeId, req: ReqId) {
        self.restores.insert(lease, (node, req));
    }

    pub(super) fn pulled(&mut self, lease: LeaseId) {
        self.pulls.remove(&lease);
    }

    pub(super) fn restored(&mut self, lease: LeaseId) {
        self.restores.remove(&lease);
    }

    pub(super) fn pushed(&mut self, lease: LeaseId) {
        self.pushes.remove(&lease);
    }

    pub(super) fn defer_lease(&mut self, req: ReqId, lease: LeaseId) -> bool {
        self.pulled(lease);
        let push = self.pushes.remove(&lease);
        let reader = self.restores.remove(&lease).map(|(node, _)| node);
        let mut deferred = false;
        for node in push.map(|p| p.producer).into_iter().chain(reader) {
            if let Some(held) = self.held.get_mut(&node) {
                held.leases.insert(
                    lease,
                    HeldLease {
                        req,
                        push: push.filter(|p| p.producer == node),
                        checkpoint: reader == Some(node),
                    },
                );
                deferred = true;
            }
        }
        deferred
    }
}

impl<P: RouterPolicy> Router<P> {
    /// A registered peer can share a request with other nodes. Only its own
    /// allocation can attest to completion of a copy or handoff pull.
    pub(super) fn owns_load_receipt(&self, node: NodeId, msg: &KvLoadedMsg) -> bool {
        let matches = |a: &Allocation| {
            a.node == node
                && msg.ticket.is_none_or(|t| a.load == Some(t))
                && msg.handoff.is_none_or(|transfer| a.lease.0 == transfer.0)
        };
        if self.retiring.get(&msg.req_id).is_some_and(matches) {
            return true;
        }
        match self.active.get(&msg.req_id) {
            Some(RequestState::Prefill(s)) => {
                matches(&s.p)
                    || s.binding
                        .as_ref()
                        .and_then(|b| b.d.as_ref())
                        .is_some_and(matches)
            }
            Some(RequestState::Generation(g)) => matches(&g.d),
            Some(RequestState::Cancelling(Fence::Single(d) | Fence::Pull { d, .. })) => matches(d),
            Some(RequestState::Cancelling(Fence::Push { p, d, .. })) => matches(p) || matches(d),
            _ => false,
        }
    }

    pub(super) fn capture_owner(&self, req: ReqId, lease: LeaseId) -> Option<NodeId> {
        self.io_fences
            .captures
            .get(&lease)
            .filter(|c| c.req == req)
            .map(|c| c.node)
            .or_else(|| self.finish_owner(req, lease))
    }

    pub(super) fn detached_scope(&self, req: ReqId, lease: LeaseId) -> Option<u128> {
        self.io_fences
            .captures
            .get(&lease)
            .filter(|c| c.req == req)
            .and_then(|c| c.scope)
    }

    /// Process a producer report with a concurrent optional reader. The
    /// caller must resolve the sender through the current control session.
    pub fn on_frontier_producer(&mut self, node: NodeId, report: crate::wire::FrontierProducer) {
        use crate::wire::FrontierProducer;
        let (req, lease) = match &report {
            FrontierProducer::Done(p) => (p.handoff.req_id, p.handoff.prefill_lease),
            FrontierProducer::Sent(p) => (p.req_id, p.prefill_lease),
            FrontierProducer::Drained { req_id, lease } => {
                if self
                    .io_fences
                    .captures
                    .get(lease)
                    .is_some_and(|c| c.node == node && c.req == *req_id)
                {
                    self.io_fences.restored(*lease);
                    self.drain_capture(*lease);
                }
                return;
            }
        };
        if self.finish_owner(req, lease) != Some(node) {
            return;
        }
        let scope = self.checkpoint_scopes.get(&req).copied();
        self.io_fences
            .captures
            .entry(lease)
            .or_insert(CaptureSource {
                req,
                node,
                scope,
                released: false,
            });
        match report {
            FrontierProducer::Done(p) => self.on_prefill_done(p),
            FrontierProducer::Sent(p) => self.on_prefill_handoff_sent(p),
            FrontierProducer::Drained { .. } => unreachable!(),
        }
    }

    fn drain_capture(&mut self, lease: LeaseId) {
        if let Some(reader) = self.io_fences.captures.remove(&lease)
            && reader.released
        {
            self.release_observed(reader.req, lease);
        }
    }

    pub(super) fn fence_io(&mut self, node: NodeId) {
        let Some(n) = self.cluster.node(node) else {
            return;
        };
        let first_fence = !self.io_fences.held.contains_key(&node);
        self.io_fences.start(FenceTarget {
            epoch: self.master_epoch(),
            node_id: node,
            incarnation: n.incarnation,
            generation: n.assignment_generation,
        });
        self.io_fences.held.get_mut(&node).unwrap().imports = self.movement.readers(node);
        // A terminal decoder can still be waiting for publication or P's
        // independent write fence. Its own reads need no second receipt.
        let finished = |req: ReqId, lease: LeaseId| match self.active.get(&req) {
            Some(RequestState::Prefill(p)) => p.binding.as_ref().is_some_and(|b| {
                b.lease == lease && (b.finish.is_some() || b.preparation_cancelled)
            }),
            Some(RequestState::Generation(g)) => g.d.lease == lease && g.pending_finish.is_some(),
            Some(RequestState::Cancelling(Fence::Push { d, decode_done, .. })) => {
                // A forced stop can also mark D done via a logical node
                // acknowledgement, which cannot certify physical completion.
                first_fence && d.lease == lease && *decode_done
            }
            _ => false,
        };
        self.io_fences
            .loads
            .retain(|_, (owner, req, lease)| *owner != node || !finished(*req, *lease));
        self.io_fences.restores.retain(|&lease, (owner, req)| {
            *owner != node
                || (!self.cache.retire_fenced_captures(lease, false) && !finished(*req, lease))
        });
        // Detached producers have already closed their restore. Drained
        // remains independent of each individual destination receipt.
        for (&lease, capture) in &self.io_fences.captures {
            if capture.node == node {
                self.cache.retire_fenced_captures(lease, false);
            }
        }
        self.cache.abort_unsent_moves(node, &self.io_fences.moves);
    }

    pub(super) fn release_allocation(&mut self, req: ReqId, lease: LeaseId) {
        if self.io_fences.defer_lease(req, lease) {
            if obs::enabled() {
                obs::Event::new("router", "router.lease_deferred")
                    .req(req.0)
                    .num("lease", lease.0)
                    .warn()
                    .emit();
            }
        } else {
            self.release_observed(req, lease);
        }
    }

    pub(super) fn release_observed(&mut self, req: ReqId, lease: LeaseId) {
        if let Some(reader) = self.io_fences.captures.get_mut(&lease) {
            reader.released = true;
            return;
        }
        let released = self.cache.release(lease).is_ok();
        if obs::detail_for(req.0) || !released {
            let event = obs::Event::new("router", "router.lease_release")
                .req(req.0)
                .num("lease", lease.0)
                .flag("released", released);
            if released {
                event.detail()
            } else {
                event.warn()
            }
            .emit();
        }
    }

    pub(super) fn release_pull(
        &mut self,
        node: NodeId,
        req: ReqId,
        lease: LeaseId,
        source: PullSource,
    ) {
        if self.io_fences.pulls.remove(&lease) == Some((node, req))
            && source.node() != node
            && let Some(held) = self.io_fences.held.get_mut(&node)
        {
            held.sources.insert(lease, (req, source));
        } else {
            source.release(self);
        }
    }

    /// Receipt from the retired control session. Ignore the logical outcome
    /// and settle only this producer's physical access to the decoder.
    pub(super) fn retire_push(&mut self, node: NodeId, msg: &PrefillHandoffSentMsg) {
        let expected = Push {
            producer: node,
            req: msg.req_id,
            prefill: msg.prefill_lease,
        };
        self.settle_push(expected, msg.decode_lease);
    }

    /// A terminal unbound report may cross BIND_DECODE_TARGET in flight.
    /// P never saw D's lease. Settle it only if this attempt has one target
    /// across both the live decoder and already released decoder tables.
    pub(super) fn retire_unbound_push(&mut self, node: NodeId, done: &PrefillDoneMsg) {
        let Some(held) = self.io_fences.held.get(&node) else {
            return;
        };
        if done.handoff.prefill_node != node {
            return;
        }
        let expected = Push {
            producer: node,
            req: done.handoff.req_id,
            prefill: done.handoff.prefill_lease,
        };
        let mut targets =
            self.io_fences
                .pushes
                .iter()
                .filter_map(|(&lease, &push)| (push == expected).then_some(lease))
                .chain(held.leases.iter().filter_map(|(&lease, access)| {
                    (access.push == Some(expected)).then_some(lease)
                }));
        if let Some(lease) = targets.next()
            && targets.next().is_none()
        {
            self.settle_push(expected, lease);
        }
    }

    fn settle_push(&mut self, expected: Push, lease: LeaseId) {
        let Some(held) = self.io_fences.held.get_mut(&expected.producer) else {
            return;
        };
        if self.io_fences.pushes.get(&lease) == Some(&expected) {
            // D is still using the destination. Its release path owns it.
            self.io_fences.pushed(lease);
        } else if let Some(access) = held.leases.get_mut(&lease)
            && access.req == expected.req
            && access.push == Some(expected)
        {
            access.push = None;
            if !access.checkpoint {
                held.leases.remove(&lease);
                self.release_if_unheld(expected.req, lease);
            }
        }
    }

    fn release_if_unheld(&mut self, req: ReqId, lease: LeaseId) {
        if !self
            .io_fences
            .held
            .values()
            .any(|other| other.leases.contains_key(&lease))
        {
            self.release_observed(req, lease);
        }
    }

    pub(super) fn retire_pull(&mut self, node: NodeId, req: ReqId, lease: LeaseId) {
        if let Some(held) = self.io_fences.held.get_mut(&node)
            && held
                .sources
                .get(&lease)
                .is_some_and(|(owner, _)| *owner == req)
            && let Some((_, source)) = held.sources.remove(&lease)
        {
            source.release(self);
        }
    }

    /// A rejected dispatch can terminate without a separate KV_LOADED.
    /// A retry can share the request ID but never this lease.
    pub(super) fn retire_terminal_load(&mut self, node: NodeId, req: ReqId, lease: LeaseId) {
        let Some(held) = self.io_fences.held.get_mut(&node) else {
            return;
        };
        if let Some(ticket) = held
            .tickets
            .iter()
            .find_map(|(&t, &owner)| (owner == (req, lease)).then_some(t))
        {
            held.tickets.remove(&ticket);
            let _ = self.cache.finish_load(ticket, false);
        }
    }

    pub(super) fn owns_retired_checkpoint(&self, node: NodeId, req: ReqId, lease: LeaseId) -> bool {
        self.io_fences.restores.get(&lease) == Some(&(node, req))
            || self
                .io_fences
                .captures
                .get(&lease)
                .is_some_and(|c| c.node == node && c.req == req)
            || self
                .io_fences
                .held
                .get(&node)
                .and_then(|held| held.leases.get(&lease))
                .is_some_and(|a| a.req == req && a.checkpoint)
    }

    /// Ordinary terminal reports wait for optional readers. A detached
    /// producer sends a separate Drained report for this obligation.
    pub(super) fn retire_checkpoint(&mut self, node: NodeId, req: ReqId, lease: LeaseId) {
        let Some(held) = self.io_fences.held.get_mut(&node) else {
            return;
        };
        if self.io_fences.restores.get(&lease) == Some(&(node, req)) {
            // A decoder can finish its own capture before P has stopped writing.
            self.io_fences.restored(lease);
        } else if let Some(access) = held.leases.get_mut(&lease)
            && access.req == req
            && access.checkpoint
        {
            access.checkpoint = false;
            if access.push.is_none() {
                held.leases.remove(&lease);
                self.release_if_unheld(req, lease);
            }
        }
    }

    /// Reservations awaiting an independent transport fence after loss of a peer.
    pub fn unfenced_operations(&self, node: NodeId) -> usize {
        let (transfers, leases) = self.io_fences.pending(node);
        transfers + leases
    }

    /// Kept independently of the live node table, including after replacement.
    pub fn fence_target(&self, node: NodeId) -> Option<FenceTarget> {
        self.io_fences.held.get(&node).map(|held| held.target)
    }

    /// Poll once from an embedding controller. Blocking transport work must
    /// take place outside the router loop.
    pub fn poll_transport_fence(
        &mut self,
        node: NodeId,
        provider: &mut dyn TransportFenceProvider,
    ) -> FenceStatus {
        let Some(target) = self.fence_target(node) else {
            return FenceStatus::Failed;
        };
        let status = provider.poll_fence(target);
        if let FenceStatus::Confirmed(proven) = status
            && (proven != target || !self.confirm_io_stopped(proven))
        {
            return FenceStatus::Failed;
        }
        status
    }

    /// Trusted embedder boundary. Call only after all accesses issued by this
    /// workload have drained or its registrations have been revoked. A control
    /// disconnect is insufficient. A delayed proof never releases a new fence.
    pub fn confirm_io_stopped(&mut self, target: FenceTarget) -> bool {
        let node = target.node_id;
        if self.fence_target(node) != Some(target) {
            return false;
        }
        self.node_event(node, ClusterEventKind::IoFenced, "");
        let held = self.io_fences.held.remove(&node).expect("verified target");
        let sources: Vec<_> = self
            .io_fences
            .captures
            .iter()
            .filter_map(|(&lease, c)| (c.node == node).then_some(lease))
            .collect();
        for lease in sources {
            self.drain_capture(lease);
        }
        self.io_fences.moves.retain(|_, n| *n != node);
        self.io_fences.pushes.retain(|_, p| p.producer != node);
        self.io_fences.pulls.retain(|_, (n, _)| *n != node);
        self.io_fences.restores.retain(|_, (n, _)| *n != node);
        self.io_fences.loads.retain(|_, (n, _, _)| *n != node);
        self.cache.abort_unsent_moves(node, &self.io_fences.moves);
        for key in held.imports {
            self.on_move_receipt(crate::wire::MoveReceipt::Aborted(key));
        }
        for ticket in held.tickets.into_keys() {
            let _ = self.cache.finish_load(ticket, false);
        }
        for (lease, access) in held.leases {
            // An early-bound decoder can also be doing a remote capture.
            self.release_if_unheld(access.req, lease);
        }
        for (_, source) in held.sources.into_values() {
            source.release(self);
        }
        self.prune_retirements();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbound_receipt_does_not_choose_between_two_matching_pushes() {
        let mut r = Router::new(crate::defaults::default_policy(), RouterConfig::default());
        let node = NodeId(2);
        let req = ReqId(32);
        let prefill = LeaseId(41);
        r.io_fences.start(FenceTarget {
            epoch: r.master_epoch(),
            node_id: node,
            incarnation: IncarnationId(3),
            generation: 1,
        });
        let push = Push {
            producer: node,
            req,
            prefill,
        };
        r.io_fences.pushes.insert(LeaseId(42), push);
        r.io_fences.pushes.insert(LeaseId(43), push);
        assert!(r.io_fences.defer_lease(req, LeaseId(42)));
        r.retire_unbound_push(
            node,
            &PrefillDoneMsg {
                handoff: crate::HandoffDesc {
                    req_id: req,
                    prefill_node: node,
                    prefill_replica: ReplicaId(1),
                    prefill_lease: prefill,
                    first_token: 1,
                    first_token_logprob: None,
                    sealed_pages: 0,
                    tail_pages: vec![],
                    state_slots: vec![],
                    prompt_usage: Default::default(),
                },
                sealed: vec![],
                error: None,
            },
        );
        assert_eq!(r.unfenced_operations(node), 2);
    }

    #[test]
    fn colocated_checkpoint_and_push_release_independently() {
        for push_first in [false, true] {
            let mut r = Router::new(crate::defaults::default_policy(), RouterConfig::default());
            let node = NodeId(2);
            let req = ReqId(32);
            let prefill = LeaseId(41);
            let decode = LeaseId(42);
            r.io_fences.start(FenceTarget {
                epoch: r.master_epoch(),
                node_id: node,
                incarnation: IncarnationId(3),
                generation: 1,
            });
            r.io_fences.track_frontier(decode, node, req);
            r.io_fences.pushes.insert(
                decode,
                Push {
                    producer: node,
                    req,
                    prefill,
                },
            );
            assert!(r.io_fences.defer_lease(req, decode));
            let sent = PrefillHandoffSentMsg {
                req_id: req,
                prefill_lease: prefill,
                decode_lease: decode,
                manifest: [0; 32],
                sealed: vec![],
                sealed_pages: 0,
                ok: false,
                error: None,
                relay_commit: None,
            };
            if push_first {
                r.retire_push(node, &sent);
                r.retire_push(node, &sent);
                assert_eq!(r.unfenced_operations(node), 1);
                r.retire_checkpoint(node, req, decode);
            } else {
                r.retire_checkpoint(node, req, decode);
                r.retire_checkpoint(node, req, decode);
                assert_eq!(r.unfenced_operations(node), 1);
                r.retire_push(node, &sent);
            }
            assert_eq!(r.unfenced_operations(node), 0);
        }
    }
}

#[test]
fn migration_preserves_the_issuer_of_pending_io_proofs() {
    let mut a = Router::new(crate::defaults::default_policy(), RouterConfig::default());
    let target = FenceTarget {
        epoch: 17,
        node_id: NodeId(2),
        incarnation: IncarnationId(3),
        generation: 4,
    };
    a.io_fences.start(target);
    a.io_fences
        .track_frontier(LeaseId(8), target.node_id, ReqId(3));
    assert!(a.io_fences.defer_lease(ReqId(3), LeaseId(8)));
    let now = Instant::now();
    let mut b = Router::new(crate::defaults::default_policy(), RouterConfig::default());
    b.import_work(&a.export_work(now).unwrap(), now).unwrap();
    assert_eq!(b.fence_target(target.node_id), Some(target));
    assert!(!b.confirm_io_stopped(FenceTarget {
        epoch: 18,
        ..target
    }));
    assert_eq!(b.unfenced_operations(target.node_id), 1);
    assert!(b.confirm_io_stopped(target));
    assert_eq!(b.unfenced_operations(target.node_id), 0);
    assert!(!b.confirm_io_stopped(target));
}
