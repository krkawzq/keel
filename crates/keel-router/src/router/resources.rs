//! Physical leases live until queue ownership is transferred or the last DMA fence arrives.
//! Scheduling charges may be returned earlier, e.g. when a client disconnects.
use super::*;

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(super) enum Charge {
    Prefill,
    Reserved(u64),
    Pulling(u64),
    Generating(u64),
    Released,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Allocation {
    req: ReqId,
    pub(super) tier: TierId,
    pub(super) node: NodeId,
    pub(super) replica: ReplicaId,
    pub(super) lease: LeaseId,
    pub(super) load: Option<TicketId>,
    pub(super) load_sources: Vec<NodeId>,
    pub(super) load_source_regions: Vec<RegionId>,
    // Replay must wait for a positive cancellation receipt from an early decoder.
    pub(super) require_preparation_cancel: bool,
    pub(super) charge: Charge,
    pub(super) owner_slot: Option<u32>,
    pub(super) charged_prefill_pages: Option<u32>,
    prefill_group: Option<u32>,
    pub(super) vision: bool,
    pub(super) seal_epoch: u32,
    pub(super) generation_recorded: bool,
}

/// A request may depend on two allocations and their outstanding load sources.
/// A staging grant holds its node without holding the producer's replica.
pub(super) struct Dependency<'a> {
    pub(super) node: NodeId,
    pub(super) replica: Option<ReplicaId>,
    pub(super) sources: &'a [NodeId],
}

impl Dependency<'_> {
    pub(super) fn touches(&self, node: NodeId) -> bool {
        self.node == node || self.sources.contains(&node)
    }
}

impl Allocation {
    pub(super) fn dependency(&self) -> Dependency<'_> {
        Dependency {
            node: self.node,
            replica: Some(self.replica),
            sources: &self.load_sources,
        }
    }

    pub(super) fn acquire<P: RouterPolicy>(
        r: &mut Router<P>,
        req: ReqId,
        tier: TierId,
        node: NodeId,
        replica: ReplicaId,
        admit: &crate::cache::AdmitResult,
        charge: Charge,
    ) -> Self {
        let mut load_sources = Vec::new();
        let mut load_source_regions = Vec::new();
        for copy in &admit.owned_loads {
            if copy.src_node != node && !load_sources.contains(&copy.src_node) {
                load_sources.push(copy.src_node);
            }
            if !load_source_regions.contains(&copy.src.region) {
                load_source_regions.push(copy.src.region);
            }
        }
        if obs::detail_for(req.0) {
            obs::Event::new("router", "router.lease_acquired")
                .req(req.0)
                .num("lease", admit.lease.0)
                .num("replica", replica.0.into())
                .num("node", node.0.into())
                .detail()
                .emit();
        }
        let mut guard = Self {
            req,
            tier,
            load_sources,
            load_source_regions,
            require_preparation_cancel: false,
            node,
            replica,
            lease: admit.lease,
            load: admit.load_ticket,
            charge: Charge::Released,
            owner_slot: r
                .movement
                .index
                .get_mut(&replica)
                .map(|index| index.acquire(req)),
            charged_prefill_pages: None,
            prefill_group: None,
            vision: false,
            seal_epoch: 0,
            generation_recorded: false,
        };
        for &ticket in &admit.shared_tickets {
            let waiters = r.shared_waiters.entry(ticket).or_default();
            if !waiters.contains(&(node, replica)) {
                waiters.push((node, replica));
            }
        }
        guard.recharge(r, charge);
        r.refresh_replica_slots(replica);
        guard
    }

    pub(super) fn charge_prefill<P: RouterPolicy>(
        &mut self,
        r: &mut Router<P>,
        pages: u32,
        group: Option<u32>,
    ) {
        if let Some(b) = r.resources.get_mut(&self.replica) {
            self.charged_prefill_pages = Some(pages);
            self.prefill_group = group;
            if let Some(id) = group {
                let count = b.active_by_group.entry(id).or_default();
                count.requests += 1;
                count.pages = count.pages.saturating_add(pages);
            }
            b.active_prefills += 1;
            b.active_prefill_pages = b.active_prefill_pages.saturating_add(pages);
        }
    }

    pub(super) fn release_prefill(
        &mut self,
        resources: &mut HashMap<ReplicaId, ReplicaResource>,
        policy: &mut impl RouterPolicy,
        budget: &mut crate::vision::VisionLedger,
    ) {
        if std::mem::take(&mut self.vision) {
            budget.release(self.replica, self.req);
        }
        let Some(pages) = self.charged_prefill_pages.take() else {
            return;
        };
        policy.on_prefill_released(self.replica, self.lease);
        if let Some(b) = resources.get_mut(&self.replica) {
            if let Some(id) = self.prefill_group.take()
                && let Some(count) = b.active_by_group.get_mut(&id)
            {
                count.requests -= 1;
                count.pages = count.pages.saturating_sub(pages);
                if count.requests == 0 {
                    b.active_by_group.remove(&id);
                }
            }
            b.active_prefills = b.active_prefills.saturating_sub(1);
            b.active_prefill_pages = b.active_prefill_pages.saturating_sub(pages);
        }
    }

    fn recharge<P: RouterPolicy>(&mut self, r: &mut Router<P>, next: Charge) {
        let prev = std::mem::replace(&mut self.charge, next);
        if matches!(next, Charge::Released) {
            if matches!(prev, Charge::Prefill | Charge::Generating(_)) {
                r.finish_prefix_writer(self.lease);
            }
            if let Some(slot) = self.owner_slot.take()
                && let Some(index) = r.movement.index.get_mut(&self.replica)
            {
                index.release(slot);
            }
            self.release_prefill(&mut r.resources, &mut r.policy, &mut r.vision_budget);
        }
        if let Some(b) = r.resources.get_mut(&self.replica) {
            let decode = |c| {
                matches!(
                    c,
                    Charge::Reserved(_) | Charge::Pulling(_) | Charge::Generating(_)
                )
            };
            match (decode(prev), decode(next)) {
                (true, false) => {
                    b.active_decodes = b.active_decodes.saturating_sub(1);
                    if let Some(count) = b.active_decodes_by_tier.get_mut(&self.tier) {
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            b.active_decodes_by_tier.remove(&self.tier);
                        }
                    }
                }
                (false, true) => {
                    b.active_decodes += 1;
                    *b.active_decodes_by_tier
                        .entry(self.tier.clone())
                        .or_default() += 1;
                    if b.normal_decode_limit
                        .is_some_and(|normal| b.active_decodes > normal)
                        && let Some(rep) = r.cluster.replica(self.replica)
                    {
                        let h = r
                            .group_history
                            .entry((rep.model_id().to_owned(), self.tier.clone()))
                            .or_insert_with(|| capacity::GroupHistory::new(r.accounting_start));
                        h.degraded = h.degraded.saturating_add(1);
                    }
                }
                _ => {}
            }
        }
        let Some(rep) = r.cluster.replica_mut(self.replica) else {
            return;
        };
        if matches!(next, Charge::Released) {
            rep.prefill_work.remove(&self.lease);
        }
        use Charge::*;
        let subtract = |n: &mut u32| *n = n.saturating_sub(1);
        match prev {
            Prefill => subtract(&mut rep.load.active_seqs),
            Reserved(tokens) | Pulling(tokens) => {
                if matches!(prev, Reserved(_)) {
                    subtract(&mut rep.reserved_seqs)
                } else {
                    subtract(&mut rep.load.active_seqs)
                }
                rep.reserved_kv_tokens = rep.reserved_kv_tokens.saturating_sub(tokens);
            }
            Generating(tokens) => {
                subtract(&mut rep.load.active_seqs);
                rep.load.active_kv_tokens = rep.load.active_kv_tokens.saturating_sub(tokens);
                if rep.load.active_seqs == 0 {
                    rep.load.active_kv_tokens = 0;
                    rep.load.effective_spec_width = 0;
                    rep.load.accept_rate_permille = 0;
                }
                rep.load.max_kv_tokens = rep.load.max_kv_tokens.min(rep.load.active_kv_tokens);
            }
            Released => {}
        }
        let add = |n: &mut u32| *n = n.saturating_add(1);
        match next {
            Prefill => add(&mut rep.load.active_seqs),
            Reserved(tokens) | Pulling(tokens) => {
                if matches!(next, Reserved(_)) {
                    add(&mut rep.reserved_seqs)
                } else {
                    add(&mut rep.load.active_seqs)
                }
                rep.reserved_kv_tokens = rep.reserved_kv_tokens.saturating_add(tokens);
            }
            Generating(tokens) => {
                add(&mut rep.load.active_seqs);
                rep.load.active_kv_tokens = rep.load.active_kv_tokens.saturating_add(tokens);
                rep.load.max_kv_tokens = rep.load.max_kv_tokens.max(tokens);
            }
            Released => {}
        }
    }

    pub(super) fn touches(&self, node: NodeId) -> bool {
        self.dependency().touches(node)
    }

    pub(super) fn loads_from_any_region(&self, regions: &HashSet<RegionId>) -> bool {
        !regions.is_empty()
            && self
                .load_source_regions
                .iter()
                .any(|rid| regions.contains(rid))
    }

    pub(super) fn activate<P: RouterPolicy>(&mut self, r: &mut Router<P>) {
        if let Charge::Reserved(tokens) | Charge::Pulling(tokens) = self.charge {
            self.recharge(r, Charge::Generating(tokens));
        }
    }

    pub(super) fn retire<P: RouterPolicy>(&mut self, r: &mut Router<P>) {
        self.recharge(r, Charge::Released);
        // Wake dependants immediately. The ticket still owns physical source and
        // destination references until this replica confirms the copy stopped.
        if let Some(t) = self.load {
            r.notify_shared_load(t, false);
        }
    }

    pub(super) fn cancel<P: RouterPolicy>(&mut self, r: &mut Router<P>, req_id: ReqId) {
        self.retire(r);
        r.actions.push(RouterAction::CancelOnNode {
            node_id: self.node,
            msg: CancelOnNodeMsg {
                req_id,
                replica_id: Some(self.replica),
            },
        });
    }

    pub(super) fn finish_load<P: RouterPolicy>(&mut self, r: &mut Router<P>, ok: bool) {
        self.load_sources = Vec::new();
        self.load_source_regions = Vec::new();
        if let Some(t) = self.load.take() {
            r.finish_load_ticket(t, ok);
        }
    }

    pub(super) fn release<P: RouterPolicy>(mut self, r: &mut Router<P>, ok: bool) {
        self.recharge(r, Charge::Released);
        self.finish_load(r, ok);
        r.release_allocation(self.req, self.lease);
        r.refresh_replica_slots(self.replica);
    }
}

/// A pull borrows either a live prefill lease or an offloaded staging slot.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) enum PullSource {
    Workspace(NodeId, ReplicaId, LeaseId, ReqId),
    Staging(NodeId, StagingGrant),
}

impl PullSource {
    pub(super) fn dependency(&self) -> Dependency<'_> {
        Dependency {
            node: self.node(),
            replica: match self {
                Self::Workspace(_, id, ..) => Some(*id),
                Self::Staging(..) => None,
            },
            sources: &[],
        }
    }
    pub(super) fn node(&self) -> NodeId {
        match self {
            Self::Workspace(n, ..) | Self::Staging(n, _) => *n,
        }
    }
    pub(super) fn release<P: RouterPolicy>(self, r: &mut Router<P>) {
        match self {
            Self::Workspace(_, _, lease, req) => r.release_observed(req, lease),
            Self::Staging(_, grant) => r.cluster.free_handoff_staging(&grant),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) enum PushRelease {
    Bound,
    Requested,
    Confirmed,
}

/// Cancellation state is the set of physical users that have yet to acknowledge.
/// P pushes into D, D pulls from P, or P offloads into staging. The direction
/// determines which side can be reclaimed on the first acknowledgment.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) enum Fence {
    Single(Allocation),
    Push {
        p: Allocation,
        d: Allocation,
        decode_done: bool,
        release: PushRelease,
    },
    Pull {
        d: Allocation,
        source: PullSource,
    },
    Offload {
        req: ReqId,
        node: NodeId,
        replica: ReplicaId,
        ticket: keel_engine_protocol::TransferId,
        lease: LeaseId,
        grant: StagingGrant,
    },
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Ack {
    Lease(LeaseId),
    Producer(LeaseId, Option<LeaseId>),
    Released(LeaseId, LeaseId),
    Node(NodeId),
    Replica(ReplicaId),
    Pulled,
    Offloaded(keel_engine_protocol::TransferId),
}

impl Ack {
    fn matches(self, a: &Allocation) -> bool {
        match self {
            Self::Lease(id) => id == a.lease,
            Self::Node(id) => id == a.node,
            Self::Replica(id) => id == a.replica,
            Self::Producer(lease, _) => lease == a.lease,
            _ => false,
        }
    }
}

impl Fence {
    pub(super) fn acknowledge<P: RouterPolicy>(self, r: &mut Router<P>, ack: Ack) -> Option<Self> {
        match self {
            Self::Single(a) if ack.matches(&a) => {
                a.release(r, false);
                None
            }
            Self::Push {
                p,
                mut d,
                mut decode_done,
                mut release,
            } => {
                if release == PushRelease::Requested
                    && matches!(ack, Ack::Released(src, dst) if src == p.lease && dst == d.lease)
                {
                    r.io_fences.pushed(d.lease);
                    release = PushRelease::Confirmed;
                }
                if matches!(ack,Ack::Producer(_,Some(l)) if l!=d.lease) {
                    return Some(Self::Push {
                        p,
                        d,
                        decode_done,
                        release,
                    });
                }
                if ack.matches(&d) {
                    d.finish_load(r, false);
                    decode_done = true;
                }
                if ack.matches(&p) {
                    if !matches!(ack, Ack::Node(_)) {
                        r.io_fences.pushed(d.lease);
                    }
                    p.release(r, false);
                    if decode_done {
                        d.release(r, false);
                        None
                    } else {
                        Some(Self::Single(d))
                    }
                } else if decode_done && release == PushRelease::Confirmed {
                    // P can still own prompt KV after irrevocably returning D.
                    d.release(r, false);
                    Some(Self::Single(p))
                } else {
                    Some(Self::Push {
                        p,
                        d,
                        decode_done,
                        release,
                    })
                }
            }
            Self::Pull { mut d, source } if matches!(ack, Ack::Pulled) || ack.matches(&d) => {
                r.release_pull(d.node, d.req, d.lease, source);
                d.finish_load(r, false);
                if matches!(ack, Ack::Pulled) {
                    Some(Self::Single(d))
                } else {
                    d.release(r, false);
                    None
                }
            }
            Self::Offload {
                req,
                node,
                replica,
                ticket,
                lease,
                grant,
            } if matches!(ack,Ack::Offloaded(t) if t==ticket)
                || matches!(ack,Ack::Node(n) if n==node)
                || matches!(ack,Ack::Replica(r) if r==replica) =>
            {
                r.cluster.free_handoff_staging(&grant);
                r.release_observed(req, lease);
                None
            }
            other => Some(other),
        }
    }

    pub(super) fn failed_owner(&self, failed: &HashSet<NodeId>) -> Option<NodeId> {
        let node = match self {
            Self::Single(a) => a.node,
            Self::Push { p, d, .. } => {
                if failed.contains(&p.node) {
                    p.node
                } else {
                    d.node
                }
            }
            Self::Pull { d, .. } => d.node,
            Self::Offload { node, .. } => *node,
        };
        failed.contains(&node).then_some(node)
    }

    pub(super) fn dependencies(&self) -> (Dependency<'_>, Option<Dependency<'_>>) {
        match self {
            Self::Single(a) => (a.dependency(), None),
            Self::Push { p, d, .. } => (p.dependency(), Some(d.dependency())),
            Self::Pull { d, source } => (d.dependency(), Some(source.dependency())),
            Self::Offload { node, replica, .. } => (
                Dependency {
                    node: *node,
                    replica: Some(*replica),
                    sources: &[],
                },
                None,
            ),
        }
    }

    pub(super) fn touches(&self, node: NodeId) -> bool {
        let (first, second) = self.dependencies();
        first.touches(node) || second.is_some_and(|d| d.touches(node))
    }

    pub(super) fn take_ticket(&mut self, ticket: TicketId) -> bool {
        match self {
            Self::Single(a) | Self::Pull { d: a, .. } => a.take_ticket(ticket),
            Self::Push { p, d, .. } => p.take_ticket(ticket) || d.take_ticket(ticket),
            Self::Offload { .. } => false,
        }
    }
}

impl Allocation {
    pub(super) fn take_ticket(&mut self, ticket: TicketId) -> bool {
        if self.load != Some(ticket) {
            return false;
        }
        self.load_sources = Vec::new();
        self.load_source_regions = Vec::new();
        self.load = None;
        true
    }
}

/// Cross-check the scheduler's totals against actual owners. An early Decode
/// reservation can still own its lease after the sequence charge was returned.
pub(super) fn validate_charges(
    active: &HashMap<ReqId, RequestState>,
    retiring: &HashMap<ReqId, Allocation>,
    resources: &HashMap<ReplicaId, ReplicaResource>,
    cache: Option<&ClusterCache>,
) -> Result<(), String> {
    use crate::resource::ActivePrefills;
    #[derive(Default)]
    struct Totals {
        prefill: ActivePrefills,
        groups: HashMap<u32, ActivePrefills>,
        decodes: BTreeMap<TierId, u32>,
    }
    let mut totals = HashMap::<ReplicaId, Totals>::new();
    let mut leases = HashSet::new();
    let mut check = |id: ReqId, a: &Allocation| -> Result<(), String> {
        if a.req != id
            || !leases.insert(a.lease)
            || cache.is_some_and(|c| c.lease_depth(a.lease).is_none())
        {
            return Err("invalid allocation owner or lease".into());
        }
        if matches!(a.charge, Charge::Released) {
            if a.charged_prefill_pages.is_some() || a.owner_slot.is_some() {
                return Err("released allocation still carries a charge".into());
            }
            return Ok(());
        }
        let t = totals.entry(a.replica).or_default();
        if let Some(pages) = a.charged_prefill_pages {
            let add = |p: &mut ActivePrefills| {
                p.requests += 1;
                p.pages = p.pages.saturating_add(pages);
            };
            add(&mut t.prefill);
            if let Some(group) = a.prefill_group {
                add(t.groups.entry(group).or_default());
            }
        }
        if !matches!(a.charge, Charge::Prefill) {
            *t.decodes.entry(a.tier.clone()).or_default() += 1;
        }
        Ok(())
    };
    for (&id, state) in active {
        match state {
            RequestState::Prefill(p) => {
                check(id, &p.p)?;
                if let Some(d) = p.binding.as_ref().and_then(|b| b.d.as_ref()) {
                    check(id, d)?;
                }
            }
            RequestState::Generation(g) => check(id, &g.d)?,
            RequestState::Cancelling(fence) => match fence {
                Fence::Single(a) | Fence::Pull { d: a, .. } => check(id, a)?,
                Fence::Push { p, d, .. } => {
                    check(id, p)?;
                    check(id, d)?;
                }
                Fence::Offload { req, .. } if *req != id => {
                    return Err("invalid offload owner".into());
                }
                Fence::Offload { .. } => {}
            },
        }
    }
    for (&id, a) in retiring {
        check(id, a)?;
    }
    for (replica, resource) in resources {
        let t = totals.remove(replica).unwrap_or_default();
        if resource.active_prefills != t.prefill.requests
            || resource.active_prefill_pages != t.prefill.pages
            || resource.active_by_group != t.groups
            || resource.active_decodes_by_tier != t.decodes
            || resource.active_decodes != t.decodes.values().sum::<u32>()
        {
            return Err("inconsistent replica allocation totals".into());
        }
    }
    if !totals.is_empty() {
        return Err("allocation has no replica resource".into());
    }
    Ok(())
}
