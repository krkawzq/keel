use super::migrate_ops::Offset;
use super::*;
use crate::wire::{ReplicaRegistration, ReplicaReport, RequestGrant, RuntimeReport, StartRequest};
use keel_engine_protocol::{
    CacheAuthority, ExecutionRole, PressureSample, Registration, RequestUsage, ThrottleState,
    generation::GenerationRequirements,
};
use keel_scheduling::placement::{Observations, capacity};
use std::sync::Arc;

pub(super) struct NativeChoice {
    pub(super) cost: u64,
    source: ReplicaId,
    partner: Option<ReplicaId>,
    predicted: Option<u32>,
}

struct Endpoint {
    parallelism: crate::Parallelism,
    node: NodeId,
    tier: Option<TierId>,
    role: ReplicaRole,
    receipt: Arc<Registration>,
    route_class: usize,
    pressure: Option<PressureSample>,
    measured: Option<Instant>,
    hints: Observations,
    accepting: bool,
    group_ready: bool,
    permits: u32,
    last_usage: Option<RequestUsage>,
    predicted_tokens: Option<u32>,
}
pub(super) struct Permit {
    pub replica: ReplicaId,
    pub node: NodeId,
    pub ingress: IngressReturn,
    number: u64,
    queue_wait: Duration,
    published: bool,
    terminal: bool,
    retired: bool,
    cancelled: bool,
    transfer: Option<TransferId>,
}
impl Permit {
    pub(super) fn open(&self) -> bool {
        !self.terminal && !self.cancelled
    }
}

#[derive(Default)]
pub(super) struct Fleet {
    endpoints: HashMap<ReplicaId, Endpoint>,
    native_count: usize,
    routes: crate::cluster::RouteMatrix<Arc<Registration>>,
    pub requests: HashMap<ReqId, Permit>,
    waits: crate::queue::WaitIndex,
    transfer_deadlines: BTreeSet<(Instant, TransferId)>,
    next: u64,
    ticket: u64,
    transfers: HashMap<TransferId, Handoff>,
}
impl crate::cluster::RouteMatrix<Arc<Registration>> {
    fn bind(&mut self, receipt: &Arc<Registration>) -> usize {
        self.acquire(
            Arc::clone(receipt),
            |a, b| keel_scheduling::placement::same_route_class(a, b),
            |a, b| keel_scheduling::placement::registered_continuation(a, b),
        )
    }

    fn replace(&mut self, endpoint: &mut Endpoint, receipt: Arc<Registration>) {
        self.release(endpoint.route_class);
        endpoint.route_class = self.bind(&receipt);
        endpoint.receipt = receipt;
    }
}

impl Fleet {
    pub(super) fn has_native(&self) -> bool {
        self.native_count != 0
    }

    pub(super) fn set_group_ready(&mut self, id: ReplicaId, ready: bool) {
        if let Some(e) = self.endpoints.get_mut(&id) {
            e.group_ready = ready;
        }
    }
    fn continuation(&self, src: &Endpoint, dst: &Endpoint) -> bool {
        self.routes.reachable(src.route_class, dst.route_class)
    }
    /// A connector reserves both endpoints before publication. After the
    /// producer releases its read grant only the consumer can delay a drain.
    pub(super) fn dependencies(
        &self,
        permit: &Permit,
    ) -> impl Iterator<Item = (Option<NodeId>, ReplicaId)> {
        let tx = permit.transfer.and_then(|id| self.transfers.get(&id));
        tx.into_iter()
            .flat_map(|t| t.dependencies())
            .map(|r| (self.node(r), r))
            .chain(tx.is_none().then_some((Some(permit.node), permit.replica)))
    }

    pub(super) fn touches(&self, permit: &Permit, node: NodeId, remote: &[ReplicaId]) -> bool {
        self.dependencies(permit)
            .any(|(owner, r)| owner == Some(node) || remote.contains(&r))
    }

    pub(super) fn node(&self, id: ReplicaId) -> Option<NodeId> {
        self.endpoints.get(&id).map(|e| e.node)
    }
    /// A queued dispatch can outlive its reservation under Link backpressure.
    /// Superseded entries must neither retain the prompt nor roll back a new owner.
    pub(super) fn pending_request(&self, cmd: &StartRequest) -> Option<&Permit> {
        self.requests.get(&cmd.job.req_id).filter(|p| {
            p.number == cmd.permit
                && p.replica == cmd.replica
                && !p.published
                && p.open()
                && p.transfer
                    .is_none_or(|id| self.transfers.get(&id).is_some_and(|tx| !tx.aborted))
        })
    }

    pub(super) fn pending_transfer(&self, dispatch: &crate::wire::TransferDispatch) -> bool {
        self.transfers
            .get(&dispatch.command.transfer_id)
            .and_then(|tx| tx.pending.as_ref())
            .is_some_and(|(replica, cmd, _)| {
                *replica == dispatch.replica && cmd == &dispatch.command
            })
    }
    pub(super) fn receipt(&self, id: ReplicaId) -> Option<&Registration> {
        self.endpoints.get(&id).map(|e| e.receipt.as_ref())
    }
    pub(super) fn apply_replica_role(
        &mut self,
        cmd: &crate::wire::SetReplicaRoleCmd,
    ) -> Option<Arc<Registration>> {
        let e = self.endpoints.get_mut(&cmd.replica_id)?;
        e.role = cmd.role;
        e.tier = cmd.tier.clone();
        if let Some(receipt) = &cmd.receipt {
            self.routes.replace(e, Arc::new(receipt.clone()));
        }
        Some(Arc::clone(&e.receipt))
    }
    pub(super) fn update_receipt(&mut self, id: ReplicaId, receipt: Arc<Registration>) {
        if let Some(e) = self.endpoints.get_mut(&id) {
            self.routes.replace(e, receipt);
        }
    }
    /// Initial registration, role replacement and reattachment must project
    /// the same cache identity, geometry, capacity and executable role.
    pub(super) fn valid_managed_projection(
        r: &Registration,
        caps: &keel_engine_protocol::Capabilities,
        role: ReplicaRole,
    ) -> bool {
        let needed = match role {
            ReplicaRole::Hybrid => ExecutionRole::Generate,
            ReplicaRole::Prefill => ExecutionRole::Produce,
            ReplicaRole::Decode => ExecutionRole::Consume,
        };
        r.identity.model_id == caps.model_id
            && r.identity.vocab_size == caps.vocab_size
            && r.identity.prefix_fingerprint == caps.cache_compat
            && u128::from_str_radix(&r.identity.handoff_fingerprint, 16).ok() == caps.handoff_tag()
            && r.kv_kinds == caps.kv_kinds
            && r.cache.authority == CacheAuthority::Managed
            && capacity(r) == caps.max_seqs
            && caps.max_seqs > 0
            && matches!(&r.execution, keel_engine_protocol::ExecutionSpec::Step(s)
                if s.page_tokens == caps.page_tokens
                    && s.max_rows == caps.max_batch_tokens
                    && s.max_tickets.min(r.limits.max_unretired_tickets) == caps.max_queue_depth
                    && s.modes == caps.modes)
            && r.roles.contains(&needed)
            && role.supported_by(caps)
            && !r.identity.tokenizer_id.is_empty()
            && !r.identity.model_id.is_empty()
            && keel_scheduling::placement::valid_transfer_inventory(r)
            && keel_engine_protocol::validate_legal_combination(
                r.execution.owner(),
                r.cache.authority,
                r.backing,
                &r.movement.kind,
            )
            .is_ok()
    }
    pub(super) fn validate(&self, regs: &[ReplicaRegistration]) -> Result<(), ClusterCacheError> {
        for reg in regs {
            let (r, authority, role, tier) = match reg {
                ReplicaRegistration::Managed(m) => {
                    let Some(r) = &m.receipt else { continue };
                    if !Self::valid_managed_projection(r, &m.capabilities, m.role) {
                        return Err(ClusterCacheError::Other(
                            "inconsistent managed projection".into(),
                        ));
                    }
                    continue;
                }
                ReplicaRegistration::Private(n) => {
                    (&n.receipt, CacheAuthority::Private, n.role, &n.tier)
                }
                ReplicaRegistration::Leased(n) => {
                    (&n.receipt, CacheAuthority::Leased, n.role, &n.tier)
                }
            };
            let required = match role {
                ReplicaRole::Hybrid => ExecutionRole::Generate,
                ReplicaRole::Prefill => ExecutionRole::Produce,
                ReplicaRole::Decode => ExecutionRole::Consume,
            };
            if authority != r.cache.authority
                || !keel_scheduling::placement::valid_transfer_inventory(r)
                || capacity(r) == 0
                || !r.roles.contains(&required)
                || r.identity.tokenizer_id.is_empty()
                || r.identity.model_id.is_empty()
                || role.can_decode() && tier.as_ref().is_none_or(|v| v.as_str().is_empty())
                || authority == CacheAuthority::Private
                    && (required != ExecutionRole::Generate || !r.kv_kinds.is_empty())
                || keel_engine_protocol::validate_legal_combination(
                    r.execution.owner(),
                    authority,
                    r.backing,
                    &r.movement.kind,
                )
                .is_err()
            {
                return Err(ClusterCacheError::Other(
                    "invalid registration or deployment role".into(),
                ));
            }
        }
        Ok(())
    }
    pub(super) fn register(
        &mut self,
        node: NodeId,
        id: ReplicaId,
        reg: &ReplicaRegistration,
        parallelism: Option<&crate::Parallelism>,
    ) -> Option<Arc<Registration>> {
        let (role, tier, receipt) = match reg {
            ReplicaRegistration::Managed(m) => {
                let r = m.receipt.as_ref()?;
                (m.role, m.tier.clone(), r.clone())
            }
            ReplicaRegistration::Private(n) | ReplicaRegistration::Leased(n) => {
                (n.role, n.tier.clone(), n.receipt.clone())
            }
        };
        if receipt.cache.authority != CacheAuthority::Managed {
            self.native_count += 1;
        }
        let receipt = Arc::new(receipt);
        self.endpoints.insert(
            id,
            Endpoint {
                parallelism: parallelism.cloned().unwrap_or_else(|| crate::Parallelism {
                    tp: receipt.identity.tp_size,
                    pp: receipt.identity.pp_size,
                    ..Default::default()
                }),
                node,
                tier,
                role,
                route_class: self.routes.bind(&receipt),
                receipt: Arc::clone(&receipt),
                pressure: None,
                measured: None,
                hints: Default::default(),
                accepting: true,
                group_ready: true,
                permits: 0,
                last_usage: None,
                predicted_tokens: None,
            },
        );
        Some(receipt)
    }
    pub(super) fn publish(&mut self, c: &StartRequest) {
        if let Some(p) = self
            .requests
            .get_mut(&c.job.req_id)
            .filter(|p| p.number == c.permit)
        {
            p.published = true;
            if let Some(spent) = self.waits.leave(c.job.req_id) {
                p.queue_wait = spent;
            }
        }
    }
    pub(super) fn release(&mut self, id: ReqId) -> Option<Permit> {
        let permit = self.requests.remove(&id)?;
        if !permit.published {
            self.waits.leave(id);
        }
        if let Some(e) = self.endpoints.get_mut(&permit.replica) {
            e.permits -= 1;
        }
        if obs::enabled() {
            obs::Event::new("router", "router.permit_released")
                .req(id.0)
                .num("node", permit.node.0.into())
                .num("replica", permit.replica.0.into())
                .num("permit", permit.number)
                .flag("published", permit.published)
                .detail()
                .emit();
        }
        Some(permit)
    }
}
impl<P: RouterPolicy> Router<P> {
    pub(super) fn resource_snapshots(&self) -> HashMap<NodeId, Vec<crate::wire::ResourceSnapshot>> {
        use crate::wire::{RequestSnapshot, ResourceSnapshot};
        let mut by_node = HashMap::new();
        let mut ids = self.fleet.endpoints.keys().copied().collect::<Vec<_>>();
        ids.sort_unstable();
        for replica in ids {
            let e = &self.fleet.endpoints[&replica];
            let out = by_node.entry(e.node).or_insert_with(Vec::new);
            let permits = self.available_permits(replica).unwrap_or(0);
            if let Some(m) = self.cluster.replica(replica) {
                out.push(ResourceSnapshot::Managed {
                    replica,
                    workspace: m.workspace_pool,
                    permits,
                    step: Some(m.load.sched),
                });
            } else {
                let s = RequestSnapshot {
                    replica,
                    model_id: e.receipt.identity.model_id.clone(),
                    tier: e.tier.clone(),
                    reserved: e.permits,
                    pressure: e.pressure.clone(),
                    permits,
                    step: None,
                    last_usage: e.last_usage,
                    predicted_tokens: e.predicted_tokens,
                };
                out.push(if e.receipt.cache.authority == CacheAuthority::Private {
                    ResourceSnapshot::Private(s)
                } else {
                    ResourceSnapshot::Leased(s)
                });
            }
        }
        by_node
    }
    pub(super) fn local_routes(
        &self,
        excluded: &[NodeId],
        replicas: &[ReplicaId],
    ) -> Vec<(String, TierId, bool)> {
        let mut routes = Vec::new();
        let live = |id: ReplicaId, e: &Endpoint| {
            !excluded.contains(&e.node)
                && !replicas.contains(&id)
                && e.accepting
                && e.group_ready
                && e.receipt.cache.authority != CacheAuthority::Managed
                && self
                    .cluster
                    .node(e.node)
                    .is_some_and(|n| n.healthy && n.lifecycle == NodeLifecycle::Active)
        };
        for (&id, e) in &self.fleet.endpoints {
            if !live(id, e) {
                continue;
            }
            let Some(tier) = &e.tier else { continue };
            if e.role != ReplicaRole::Hybrid
                && !(e.role == ReplicaRole::Decode
                    && self.fleet.endpoints.iter().any(|(&id, p)| {
                        live(id, p)
                            && p.role == ReplicaRole::Prefill
                            && matches!(
                                p.receipt.movement.kind,
                                keel_engine_protocol::MovementKind::NativeConnector { .. }
                            )
                            && self.fleet.continuation(p, e)
                    }))
            {
                continue;
            }
            let model = &e.receipt.identity.model_id;
            let route = (
                model.clone(),
                tier.clone(),
                self.cluster
                    .preprocess_workers()
                    .any(|w| !excluded.contains(&w.node_id) && w.supports_model(Some(model))),
            );
            if !routes.contains(&route) {
                routes.push(route);
            }
        }
        routes.sort_by(|a, b| (&a.0, a.1.as_str()).cmp(&(&b.0, b.1.as_str())));
        routes
    }
}

impl PreprocessedJob {
    fn tokenizer_matches(job: &PreprocessedJob, r: &Registration) -> bool {
        job.tokenizer_id.as_ref().is_none_or(|id| {
            id == &r.identity.tokenizer_id
                || (r.identity.synthetic && r.identity.tokenizer_id == "mock")
        })
    }
    fn accepts_generation(
        job: &PreprocessedJob,
        options: &GenerationRequirements,
        r: &Registration,
    ) -> bool {
        Self::tokenizer_matches(job, r)
            && job
                .sampling
                .eos_token
                .iter()
                .chain(&job.sampling.stop_token_ids)
                .all(|&token| token < r.identity.vocab_size)
            && job.tokens.len() <= r.limits.max_prompt_tokens as usize
            && job.tokens.len() + job.max_new_tokens as usize
                <= r.limits.max_context_tokens as usize
            && job
                .logprobs
                .is_none_or(|n| u16::from(n) <= r.generation.max_top_logprobs)
            && (keel_scheduling::kv::can_restore(&job.sampling) || r.generation.supports_penalties)
            && options
                .check_capabilities(&r.generation, r.identity.vocab_size)
                .is_ok()
    }
    /// Check the generation contract before ranking a candidate. Live
    /// admission rechecks the current registration and available permits.
    pub fn meets_generation_limits(&self, replica: &ReplicaState) -> bool {
        self.eligible_for(replica.registration.as_deref())
    }

    fn eligible_for(&self, registration: Option<&Registration>) -> bool {
        let Some(options) = &self.engine_extra.requirements else {
            return false;
        };
        match registration {
            Some(r) => Self::accepts_generation(self, options, r),
            None => !options.requires_registration(),
        }
    }
}

impl<P: RouterPolicy> Router<P> {
    pub(super) fn eligible(&self, job: &PreprocessedJob, m: &ReplicaState) -> bool {
        job.eligible_for(self.registration(m.id))
    }
    pub(super) fn execution_edge(&self, p: &ReplicaState, d: &ReplicaState) -> bool {
        if p.id == d.id || p.registration.is_none() || d.registration.is_none() {
            return p.execution_edge(d);
        }
        self.fleet
            .endpoints
            .get(&p.id)
            .zip(self.fleet.endpoints.get(&d.id))
            .is_some_and(|(a, b)| self.fleet.continuation(a, b))
    }
    pub(super) fn native_identity(&self, id: ReplicaId) -> Option<(&str, &TierId)> {
        let e = self.fleet.endpoints.get(&id)?;
        Some((&e.receipt.identity.model_id, e.tier.as_ref()?))
    }
    pub fn registration(&self, id: ReplicaId) -> Option<&Registration> {
        self.fleet.receipt(id)
    }
    pub fn available_permits(&self, id: ReplicaId) -> Option<u32> {
        let e = self.fleet.endpoints.get(&id)?;
        if !e.accepting
            || !e.group_ready
            || !self
                .cluster
                .node(e.node)
                .is_some_and(|n| n.healthy && n.lifecycle == NodeLifecycle::Active)
        {
            return Some(0);
        }
        let mut used = e.permits;
        if let Some(s) = &e.pressure
            && e.measured.is_some_and(|at| {
                at.elapsed()
                    < Duration::from_millis(u64::from(s.interval_ms).saturating_mul(3).max(100))
            })
        {
            if matches!(
                s.throttle_state,
                ThrottleState::Hard | ThrottleState::Draining
            ) {
                return Some(0);
            }
            used = used.max(s.active_requests.saturating_add(s.queued_requests));
        }
        if let Some(m) = self.cluster.replica(id) {
            if !m.healthy || m.is_draining() {
                return Some(0);
            }
            used = used.max(m.load.active_seqs.saturating_add(m.reserved_seqs));
        }
        Some(self.endpoint_limit(e).saturating_sub(used))
    }
    fn endpoint_limit(&self, e: &Endpoint) -> u32 {
        let limit = capacity(&e.receipt);
        if e.receipt.cache.authority != CacheAuthority::Managed
            && let Some(tier) = &e.tier
        {
            return self.policy.request_capacity(tier, limit).min(limit);
        }
        limit
    }
    pub(super) fn native_capacity(&self) -> impl Iterator<Item = (&str, &TierId, u32, u32)> {
        self.fleet
            .endpoints
            .values()
            .filter(|e| {
                e.accepting
                    && e.group_ready
                    && e.role == ReplicaRole::Hybrid
                    && e.receipt.cache.authority != CacheAuthority::Managed
                    && self
                        .cluster
                        .node(e.node)
                        .is_some_and(|n| n.healthy && n.lifecycle == NodeLifecycle::Active)
            })
            .filter_map(move |e| {
                Some((
                    e.receipt.identity.model_id.as_str(),
                    e.tier.as_ref()?,
                    self.endpoint_limit(e),
                    e.permits,
                ))
            })
    }
    pub(super) fn choose_native(&self, job: &PreprocessedJob) -> Option<NativeChoice> {
        if self.migration_frozen() || !self.fleet.has_native() {
            return None;
        }
        if !job.media_spans.is_empty() || !job.media_blobs.is_empty() {
            return None;
        }
        let opts = job.engine_extra.requirements.as_ref()?;
        if opts.vendor {
            return None;
        }
        let eligible = |id: &ReplicaId, e: &Endpoint| {
            let r = &e.receipt;
            r.cache.authority != CacheAuthority::Managed
                && r.identity.model_id == job.model_id
                && PreprocessedJob::accepts_generation(job, opts, r)
                && self.available_permits(*id).is_some_and(|n| n > 0)
        };
        let stage = |id: ReplicaId| {
            let e = &self.fleet.endpoints[&id];
            crate::policy::NativeStage {
                replica: id,
                role: e.role,
                identity: &e.receipt.identity,
                parallelism: &e.parallelism,
                device: self
                    .cluster
                    .node(e.node)
                    .and_then(|n| n.inventory.as_ref())
                    .and_then(|inv| {
                        let first = &inv.gpus.first()?.name;
                        inv.gpus
                            .iter()
                            .all(|g| &g.name == first)
                            .then_some(first.as_str())
                    }),
                active: self
                    .endpoint_limit(e)
                    .saturating_sub(self.available_permits(id).unwrap_or(0)),
            }
        };
        let mut best = None;
        for (&id, p) in &self.fleet.endpoints {
            if !eligible(&id, p) {
                continue;
            }
            let source = stage(id);
            let predicted = p.predict(job);
            let mut consider = |dst| {
                let destination = stage(dst);
                let active = source.active.max(destination.active);
                let cost = self.policy.path_cost(&crate::policy::PathWork {
                    path: crate::policy::ExecutionPath::Native {
                        source,
                        destination,
                    },
                    prompt_tokens: job.tokens.len() as u32,
                    max_new_tokens: job.max_new_tokens,
                    prefill_tokens: (job.tokens.len() as u64)
                        .saturating_sub(u64::from(predicted.unwrap_or(0))),
                    active,
                });
                let key = (cost, active, id != dst, id, dst);
                if best.as_ref().is_none_or(|(k, _)| key < *k) {
                    best = Some((
                        key,
                        NativeChoice {
                            cost,
                            source: id,
                            partner: (id != dst).then_some(dst),
                            predicted,
                        },
                    ));
                }
            };
            if p.role == ReplicaRole::Hybrid && p.tier.as_ref() == Some(&job.tier) {
                consider(id);
            } else if job.logprobs.is_none()
                && p.role == ReplicaRole::Prefill
                && matches!(
                    p.receipt.movement.kind,
                    keel_engine_protocol::MovementKind::NativeConnector { .. }
                )
            {
                for (&dst, d) in &self.fleet.endpoints {
                    if d.role == ReplicaRole::Decode
                        && d.tier.as_ref() == Some(&job.tier)
                        && self.fleet.continuation(p, d)
                        && eligible(&dst, d)
                    {
                        consider(dst);
                    }
                }
            }
        }
        best.map(|(_, v)| v)
    }
    pub(super) fn start_native(
        &mut self,
        mut job: PreprocessedJob,
        choice: NativeChoice,
    ) -> SubmitJobReply {
        let NativeChoice {
            source: id,
            partner,
            predicted,
            ..
        } = choice;
        let req_id = job.req_id;
        // Reject before opening accounting or charging either endpoint.
        let rejected = || SubmitJobReply {
            req_id,
            accepted: false,
            queue_depth: 0,
            reject_error: Some(ApiError::unavailable(
                "native_unavailable",
                "native reservation unavailable",
            )),
        };
        if self.migration_frozen() {
            return rejected();
        }
        let Some(number) = self.fleet.next.checked_add(1) else {
            return rejected();
        };
        let Some(endpoint) = self.fleet.endpoints.get(&id) else {
            return rejected();
        };
        let mut grant = match endpoint.receipt.cache.authority {
            CacheAuthority::Private if partner.is_none() => RequestGrant::Private,
            CacheAuthority::Leased
                if partner.is_none_or(|d| self.fleet.endpoints.contains_key(&d)) =>
            {
                RequestGrant::Leased(None)
            }
            _ => return rejected(),
        };
        let mut usage = PromptUsage {
            prompt_tokens: job.tokens.len() as u32,
            best_candidate_tokens: predicted.unwrap_or(0),
            ..Default::default()
        };
        self.stage_usage(
            &mut job,
            crate::DispatchFacts {
                prompt_tokens: usage.prompt_tokens,
                best_candidate_tokens: usage.best_candidate_tokens,
                physical_tokens: 0,
            },
            false,
        );
        Self::prepare_usage(
            &mut self.accounting,
            &mut self.usage_policy,
            &job,
            &mut usage,
        );
        let e = self.fleet.endpoints.get_mut(&id).unwrap();
        e.predicted_tokens = predicted;
        self.fleet.next = number;
        let node_id = e.node;
        self.fleet.requests.insert(
            req_id,
            Permit {
                replica: id,
                node: node_id,
                ingress: job.ingress.clone(),
                number,
                queue_wait: Duration::ZERO,
                published: false,
                terminal: false,
                retired: false,
                cancelled: false,
                transfer: partner.map(|_| TransferId(number)),
            },
        );
        e.permits += 1;
        if let Some(dst) = partner {
            let transfer = TransferId(number);
            self.fleet.endpoints.get_mut(&dst).unwrap().permits += 1;
            let tx = Handoff {
                source: id,
                target: dst,
                req_id,
                trace_id: job.trace_id,
                job: Some(Box::new(job.clone())),
                usage,
                cut: None,
                digest: [0; 32],
                pending: None,
                cut_confirmed: false,
                source_released: false,
                read: false,
                write: false,
                aborted: false,
                activated: false,
            };
            grant = RequestGrant::Produce(tx.reserve(transfer));
            self.fleet.transfers.insert(transfer, tx);
        }
        self.queue_native(
            node_id,
            Duration::ZERO,
            StartRequest {
                replica: id,
                permit: number,
                grant,
                usage,
                job,
                remaining_ms: 0,
            },
        );
        SubmitJobReply {
            req_id,
            accepted: true,
            queue_depth: 0,
            reject_error: None,
        }
    }

    fn queue_native(&mut self, node_id: NodeId, spent: Duration, cmd: StartRequest) {
        // The queue budget stops at successful publication. Connector work
        // and engine execution have independent progress and timeout rules.
        let limit = self.wait_limit(&cmd.job, spent);
        if limit.is_some() {
            self.fleet
                .waits
                .enter(cmd.job.req_id, Instant::now(), spent, limit);
        }
        self.actions
            .push(RouterAction::StartRequest { node_id, cmd });
    }
    fn expire_native(&mut self, id: ReqId) {
        let Some(p) = self.fleet.requests.get(&id) else {
            return;
        };
        let ingress = p.ingress.clone();
        let code = if p.transfer.is_some_and(|t| t.0 != p.number) {
            "decode_queue_timeout"
        } else {
            "prefill_queue_timeout"
        };
        self.cancel_native(id);
        self.fail_request(
            id,
            ingress,
            ApiError::timeout(code, "native request dispatch timed out"),
        );
    }
    pub(super) fn ready_native(&mut self, c: &StartRequest) -> bool {
        let Some(p) = self.fleet.pending_request(c) else {
            return false;
        };
        // A role change can replace the receipt after reservation but before publication.
        if !self.fleet.endpoints.get(&c.replica).is_some_and(|e| {
            e.accepting
                && e.group_ready
                && e.node == p.node
                && e.receipt.cache.authority != CacheAuthority::Managed
                && match &c.grant {
                    RequestGrant::Produce(_) => e.role == ReplicaRole::Prefill,
                    RequestGrant::Consume(..) => {
                        e.role == ReplicaRole::Decode && e.tier.as_ref() == Some(&c.job.tier)
                    }
                    RequestGrant::Leased(_) | RequestGrant::Private => {
                        e.role == ReplicaRole::Hybrid && e.tier.as_ref() == Some(&c.job.tier)
                    }
                }
                && e.receipt.identity.model_id == c.job.model_id
                && c.job
                    .engine_extra
                    .requirements
                    .as_ref()
                    .is_some_and(|opts| {
                        !opts.vendor
                            && PreprocessedJob::accepts_generation(&c.job, opts, &e.receipt)
                    })
        }) {
            self.reject_native(c.job.req_id, c.permit);
            return false;
        }
        if self.fleet.waits.overdue(c.job.req_id, Instant::now()) {
            self.expire_native(c.job.req_id);
            return false;
        }
        true
    }
    pub(super) fn reject_native(&mut self, id: ReqId, number: u64) {
        let Some(p) = self
            .fleet
            .requests
            .get(&id)
            .filter(|p| p.number == number && !p.terminal && !p.retired)
        else {
            return;
        };
        if let Some(transfer) = p.transfer {
            if self
                .fleet
                .transfers
                .get(&transfer)
                .is_some_and(|t| t.source == p.replica && t.cut.is_some())
            {
                // A producer that has supplied a cut cannot reject admission.
                return;
            }
            self.fleet.waits.leave(id);
            self.fail_connector(transfer, false);
            return;
        }
        if let Some(p) = self.fleet.release(id)
            && p.open()
        {
            self.fail_request(
                id,
                p.ingress,
                ApiError::unavailable("request_rejected", "engine rejected request"),
            );
        }
    }
    pub(super) fn cancel_native(&mut self, id: ReqId) -> bool {
        let Some(p) = self.fleet.requests.get_mut(&id) else {
            return false;
        };
        if !p.open() {
            return true;
        }
        p.cancelled = true;
        if !p.published {
            self.fleet.waits.leave(id);
        }
        if let Some(t) = p.transfer
            && let Some(tx) = self.fleet.transfers.get_mut(&t)
        {
            if !p.published {
                self.fail_connector(t, false);
                return true;
            }
            if p.replica == tx.source {
                tx.aborted = true;
                // The producer's cut has already closed its generation.
                // Wait for retirement or the outstanding transfer receipt.
                if tx.cut.is_some() {
                    return true;
                }
            }
        }
        if !p.published {
            self.fleet.release(id);
        } else {
            self.actions.push(RouterAction::CancelOnNode {
                node_id: p.node,
                msg: CancelOnNodeMsg {
                    req_id: id,
                    replica_id: Some(p.replica),
                },
            });
        }
        true
    }
    pub(super) fn fence_native(&mut self, node: NodeId) {
        let failed = self
            .fleet
            .transfers
            .iter()
            .filter_map(|(&id, t)| {
                t.dependencies()
                    .any(|r| self.fleet.node(r) == Some(node))
                    .then_some(id)
            })
            .collect::<Vec<_>>();
        for id in failed {
            self.fail_connector(id, true);
        }
        self.fleet.endpoints.retain(|_, e| {
            if e.node != node {
                return true;
            }
            if e.receipt.cache.authority != CacheAuthority::Managed {
                self.fleet.native_count -= 1;
            }
            self.fleet.routes.release(e.route_class);
            false
        });
        self.fence_permits(|p| p.node == node);
    }
    fn fence_permits(&mut self, fenced: impl Fn(&Permit) -> bool) {
        let ids: Vec<_> = self
            .fleet
            .requests
            .iter()
            // Connector grants settle through fail_connector. A pending
            // destination abort can outlive an already released producer.
            .filter_map(|(&id, p)| (p.transfer.is_none() && fenced(p)).then_some(id))
            .collect();
        for id in ids {
            if let Some(p) = self.fleet.release(id)
                && p.open()
            {
                self.fail_request(
                    id,
                    p.ingress,
                    ApiError::unavailable("request_fenced", "engine authority lost"),
                );
            }
        }
    }
    pub fn on_replica_report(&mut self, report: ReplicaReport) {
        if let RuntimeReport::Transfer(result) = report.event {
            self.connector_receipt(report.replica, result);
            return;
        }
        if let RuntimeReport::Activated {
            req,
            transfer,
            manifest,
        } = report.event
        {
            self.activated(report.replica, req, transfer, manifest);
            return;
        }
        let Some(e) = self.fleet.endpoints.get_mut(&report.replica) else {
            return;
        };
        let owns = |req: &ReqId, n| {
            self.fleet
                .requests
                .get(req)
                .is_some_and(|p| p.replica == report.replica && p.number == n && p.published)
        };
        match report.event {
            RuntimeReport::Cut { permit, cut } => {
                let Ok(req) = u64::try_from(cut.attempt.request_id).map(ReqId) else {
                    return;
                };
                if owns(&req, permit)
                    && cut_permit(&cut.attempt) == permit
                    && let Some(tx) = self.fleet.transfers.get_mut(&TransferId(permit))
                    && tx.source == report.replica
                    && tx.cut.is_none()
                    && tx.pending.is_none()
                    && cut.attempt.replica_incarnation == report.replica.0
                    && cut.generated_g == 1
                    && tx.job.as_ref().is_some_and(|job| {
                        cut.prompt_len == job.tokens.len() as u64
                            && cut.original_budget == job.max_new_tokens
                    })
                    && cut.validate().is_ok()
                    && let Ok(bytes) = keel_engine_protocol::ipc::codec::encode_continuation(&cut)
                {
                    tx.digest = keel_engine_protocol::sha256(&bytes);
                    tx.cut = Some(cut);
                }
            }
            RuntimeReport::Pressure(s)
                if s.interval_ms > 0
                    && e.pressure.as_ref().is_none_or(|old| {
                        (s.incarnation, s.sequence) > (old.incarnation, old.sequence)
                    }) =>
            {
                e.measured = Some(Instant::now());
                e.pressure = Some(s)
            }
            RuntimeReport::Cache(c) if e.receipt.cache.observation_feed => {
                e.hints.apply(&c, Instant::now());
            }
            RuntimeReport::Lost => {
                if self.executions.active.contains_key(&report.replica) {
                    let node = e.node;
                    self.retire_nodes(&[node], NodeLossReason::WorkloadExited);
                    return;
                }
                e.accepting = false;
                // A lost owner cannot attest to outstanding grants. Quarantine
                // their peers as well and never dispatch a replacement.
                let transfers = self
                    .fleet
                    .transfers
                    .iter()
                    .filter_map(|(&id, t)| {
                        t.dependencies().any(|r| r == report.replica).then_some(id)
                    })
                    .collect::<Vec<_>>();
                for id in transfers {
                    self.fail_connector(id, true);
                }
                self.fence_permits(|p| p.replica == report.replica);
            }
            RuntimeReport::Rejected { req, permit } if owns(&req, permit) => {
                self.reject_native(req, permit)
            }
            RuntimeReport::Terminal {
                req,
                permit,
                outcome,
                usage,
            } if owns(&req, permit) => {
                let p = self.fleet.requests.get_mut(&req).unwrap();
                if let Some(id) = p.transfer
                    && let Some(tx) = self.fleet.transfers.get_mut(&id)
                    && tx.source == report.replica
                {
                    if tx.cut_confirmed {
                        return;
                    }
                    if outcome == keel_engine_protocol::RequestOutcome::ProducedCut
                        && tx.cut.is_some()
                        && !tx.aborted
                    {
                        tx.cut_confirmed = true;
                        if p.retired {
                            self.start_connector(
                                id,
                                report.replica,
                                TransferOp::ReserveRead,
                                vec![],
                            );
                        }
                    } else {
                        let tx = self.fleet.transfers.remove(&id).unwrap();
                        self.fail_production(tx, false);
                    }
                    return;
                }
                if !p.terminal {
                    if obs::enabled() {
                        let mut ev = obs::Event::new("router", "router.native_usage")
                            .req(req.0)
                            .num("permit", permit)
                            .num("replica", report.replica.0.into())
                            .num("engine_prompt_tokens", usage.prompt_tokens)
                            .num("engine_generated_tokens", usage.generated_tokens);
                        if let Some(n) = usage.cached_tokens {
                            ev = ev.num("engine_cached_tokens", n);
                        }
                        if let Some(n) = usage.replayed_tokens {
                            ev = ev.num("engine_replayed_tokens", n);
                        }
                        ev.emit();
                    }
                    let release = p.transfer;
                    let retired = p.retired;
                    p.terminal = true;
                    e.last_usage = Some(usage);
                    let terminal = match outcome {
                        keel_engine_protocol::RequestOutcome::Cancelled => Terminal::Cancelled,
                        keel_engine_protocol::RequestOutcome::Error => Terminal::Failed,
                        _ => Terminal::Completed {
                            outputs: usage.generated_tokens as u32,
                            keys: &[],
                        },
                    };
                    if let Terminal::Completed { outputs, .. } = terminal {
                        self.record_generation(report.replica, None, outputs);
                    }
                    self.end_accounting(req, terminal);
                    if let Some(id) = release {
                        self.start_connector(id, report.replica, TransferOp::Release, vec![]);
                    } else if retired {
                        self.fleet.release(req);
                    }
                }
            }
            RuntimeReport::Retired { req, permit } if owns(&req, permit) => {
                // The stream and write grant retire independently. Keep
                // the request ID and capacity until both receipts arrive.
                let p = self.fleet.requests.get_mut(&req).unwrap();
                if std::mem::replace(&mut p.retired, true) {
                    return;
                }
                if p.terminal {
                    if p.transfer.is_none() {
                        self.fleet.release(req);
                    }
                } else if let Some(tx) = self.fleet.transfers.get(&TransferId(permit))
                    && tx.source == report.replica
                    && tx.cut_confirmed
                {
                    if tx.aborted {
                        self.fail_connector(TransferId(permit), false);
                        return;
                    }
                    self.start_connector(
                        TransferId(permit),
                        report.replica,
                        TransferOp::ReserveRead,
                        vec![],
                    )
                }
            }
            _ => {}
        }
    }
}

impl Endpoint {
    fn predict(&self, job: &PreprocessedJob) -> Option<u32> {
        let domain = job.cache_domain.as_ref()?;
        if !self.receipt.cache.observation_feed
            || format!("{:032x}", domain.cache_compat) != self.receipt.identity.prefix_fingerprint
        {
            return None;
        }
        let keys: Vec<_> = job
            .page_keys
            .iter()
            .map(|k| keel_engine_protocol::sha256(&k.observation_bytes()))
            .collect();
        let groups: Vec<_> = domain
            .kinds
            .iter()
            .enumerate()
            .filter_map(|(i, (_, coverage))| {
                (*coverage == keel_engine_protocol::Coverage::EveryPage).then_some(i as u32)
            })
            .collect();
        if groups.is_empty() {
            return None;
        }
        let space = format!(
            "keel.page.v1/{:032x}/{}",
            domain.cache_compat, domain.page_tokens
        );
        let blocks = self.hints.predict(
            &keel_engine_protocol::hex_encode(&job.tenant),
            &space,
            &groups,
            keel_engine_protocol::CacheMedium::Device,
            &keys,
            Instant::now(),
        );
        Some((blocks as u32).saturating_mul(domain.page_tokens))
    }
}

use keel_engine_protocol::{
    Continuation, StreamId, Ticket, TransferCommand, TransferId, TransferOp, TransferReservation,
    TransferResult, TransferStatus,
};
fn cut_permit(attempt: &keel_engine_protocol::AttemptId) -> u64 {
    u64::from(attempt.role_gen) << 32 | u64::from(attempt.dispatch_gen)
}

#[test]
fn native_cut_proves_the_full_permit() {
    let attempt = keel_engine_protocol::AttemptId {
        role_gen: 0xF123_4567,
        dispatch_gen: 0x89AB_CDEF,
        ..Default::default()
    };
    assert_eq!(cut_permit(&attempt), 0xF123_4567_89AB_CDEF);
}

struct Handoff {
    source: ReplicaId,
    target: ReplicaId,
    req_id: ReqId,
    trace_id: u128,
    // Move the prompt into the consumer command once the source is released.
    job: Option<Box<PreprocessedJob>>,
    usage: PromptUsage,
    cut: Option<Continuation>,
    digest: [u8; 32],
    pending: Option<(ReplicaId, TransferCommand, Instant)>,
    cut_confirmed: bool,
    source_released: bool,
    read: bool,
    write: bool,
    aborted: bool,
    activated: bool,
}
impl Handoff {
    fn dependencies(&self) -> impl Iterator<Item = ReplicaId> {
        std::iter::once(self.target).chain((!self.source_released).then_some(self.source))
    }

    fn reserve(&self, id: TransferId) -> TransferReservation {
        TransferReservation {
            transfer_id: id,
            grant_id: id.0,
            grant_gen: 1,
            flags: 0,
            handle: vec![],
        }
    }
}
impl<P: RouterPolicy> Router<P> {
    fn start_connector(
        &mut self,
        id: TransferId,
        endpoint: ReplicaId,
        op: TransferOp,
        handle: Vec<u8>,
    ) {
        let Some(flow) = self.fleet.transfers.get_mut(&id) else {
            return;
        };
        let Some(e) = self.fleet.endpoints.get(&endpoint) else {
            self.fail_connector(id, true);
            return;
        };
        if flow.pending.is_some() {
            return;
        }
        let role = if endpoint == flow.source {
            ExecutionRole::Produce
        } else {
            ExecutionRole::Consume
        };
        let Some(ticket) = self.fleet.ticket.checked_add(1) else {
            self.fail_connector(id, true);
            return;
        };
        self.fleet.ticket = ticket;
        let cmd = TransferCommand {
            ticket: Ticket(ticket),
            transfer_id: id,
            op,
            has_manifest: true,
            src_grant_gen: 1,
            dst_grant_gen: 1,
            flags: 0,
            manifest_digest: flow.digest,
            stream_id: StreamId(0),
            ranges: vec![],
            opaque_handle: handle,
            ext: vec![],
        };
        let deadline = Instant::now() + Duration::from_secs(60);
        self.fleet.transfer_deadlines.insert((deadline, id));
        flow.pending = Some((endpoint, cmd.clone(), deadline));
        self.actions.push(RouterAction::Transfer {
            node_id: e.node,
            cmd: crate::wire::TransferDispatch {
                replica: endpoint,
                role,
                command: cmd,
            },
        });
    }
    pub(super) fn native_deadline(&self) -> Option<Instant> {
        self.fleet
            .waits
            .next()
            .into_iter()
            .chain(self.fleet.transfer_deadlines.first().map(|entry| entry.0))
            .min()
    }
    pub(super) fn expire_native_work(
        &mut self,
        now: Instant,
        limit: usize,
        charge: &mut impl FnMut() -> bool,
    ) {
        while let Some(&(deadline, id)) = self.fleet.transfer_deadlines.first()
            && deadline <= now
        {
            self.fleet.transfer_deadlines.pop_first();
            self.fail_connector(id, true);
        }
        // Connector fences above must take effect before the next dispatch.
        // Native dispatches independently recheck expiry before publication.
        for id in self.fleet.waits.expired_limited(now, limit) {
            self.expire_native(id);
            if charge() {
                break;
            }
        }
    }
    // A stream can outlive its terminal result. Until ReserveRead starts,
    // no bytes have crossed the connector. Release only the unused target
    // seat and retain the published producer until retirement or owner loss.
    fn fail_production(&mut self, tx: Handoff, withdraw: bool) {
        let req = tx.req_id;
        let p = self
            .fleet
            .requests
            .get_mut(&req)
            .expect("live transfer permit");
        debug_assert_eq!(p.replica, tx.source);
        let report = p.open().then(|| p.ingress.clone());
        // A lost consumer can race producer admission. Only a stream that
        // actually reached Terminal is guaranteed to receive Retired.
        p.terminal = !withdraw;
        p.cancelled |= withdraw;
        p.transfer = None;
        if let Some(target) = self.fleet.endpoints.get_mut(&tx.target) {
            target.permits -= 1;
        }
        if !p.published || p.retired {
            self.fleet.release(req);
        } else if withdraw && tx.cut.is_none() && report.is_some() {
            self.actions.push(RouterAction::CancelOnNode {
                node_id: p.node,
                msg: CancelOnNodeMsg {
                    req_id: req,
                    replica_id: Some(p.replica),
                },
            });
        }
        if let Some(ingress) = report {
            self.fail_request(
                req,
                ingress,
                ApiError::unavailable("handoff_failed", "producer could not hand off the request"),
            );
        }
    }

    fn fail_connector(&mut self, id: TransferId, quarantine: bool) {
        let Some(mut tx) = self.fleet.transfers.remove(&id) else {
            return;
        };
        let req = tx.req_id;
        if quarantine
            && self
                .fleet
                .requests
                .get(&req)
                .is_some_and(|p| p.replica == tx.source && (!p.retired || !tx.cut_confirmed))
        {
            self.fail_production(tx, true);
            return;
        }
        if obs::enabled() && (quarantine || !tx.aborted) {
            obs::Event::new("router", "router.connector_aborted")
                .req(req.0)
                .trace(tx.trace_id)
                .warn()
                .num("transfer", id.0)
                .flag("quarantined", quarantine)
                .num("source_replica", tx.source.0.into())
                .num("target_replica", tx.target.0.into())
                .emit();
        }
        if quarantine {
            if let Some((_, _, deadline)) = tx.pending {
                self.fleet.transfer_deadlines.remove(&(deadline, id));
            }
            for r in tx.dependencies() {
                if let Some(e) = self.fleet.endpoints.get_mut(&r) {
                    e.accepting = false;
                }
            }
        } else if tx.read || tx.write {
            tx.aborted = true;
            let endpoint = if tx.read { tx.source } else { tx.target };
            // Once Activate is confirmed the target holds a committed
            // grant, even if its request has not been accepted yet.
            let op = if tx.activated {
                TransferOp::Release
            } else {
                TransferOp::Abort
            };
            self.fleet.transfers.insert(id, tx);
            self.start_connector(id, endpoint, op, vec![]);
            return;
        }
        if let Some(p) = self.fleet.release(req) {
            if p.replica == tx.source
                && let Some(d) = self.fleet.endpoints.get_mut(&tx.target)
            {
                d.permits -= 1;
            }
            if p.open() {
                self.fail_request(
                    req,
                    p.ingress,
                    ApiError::unavailable("handoff_failed", "connector transfer unavailable"),
                );
            }
        }
    }
    fn connector_receipt(&mut self, replica: ReplicaId, result: TransferResult) {
        use TransferOp::*;
        let id = result.transfer_id;
        let Some(tx) = self.fleet.transfers.get_mut(&id) else {
            return;
        };
        let Some((expected, cmd, deadline)) = tx.pending.as_ref() else {
            return;
        };
        if *expected != replica || cmd.ticket != result.ticket || cmd.op != result.op {
            return;
        }
        self.fleet.transfer_deadlines.remove(&(*deadline, id));
        tx.pending = None;
        if result.grant_gen != 1
            || result.manifest_digest != tx.digest
            || result.opaque_handle.len() > 65536
            || result.status == TransferStatus::Quarantined
        {
            self.fail_connector(id, true);
            return;
        }
        if result.status != TransferStatus::Ok {
            // A negative reserve can follow a partial mutation. Require a
            // drain receipt from that endpoint as well as its peer.
            tx.read |= result.op == ReserveRead;
            tx.write |= result.op == ReserveWrite;
            self.fail_connector(id, matches!(result.op, Activate | Release | Abort));
            return;
        }
        let (src, dst, req) = (tx.source, tx.target, tx.req_id);
        if obs::enabled() {
            let op = match result.op {
                ReserveRead => "reserve_read",
                ReserveWrite => "reserve_write",
                Execute => "execute",
                Import => "import",
                Activate => "activate",
                Release => "release",
                Abort => "abort",
            };
            obs::Event::new("router", "router.connector_receipt")
                .req(req.0)
                .trace(tx.trace_id)
                .num("replica", replica.0.into())
                .num("transfer", id.0)
                .label("transfer_op", op)
                .detail()
                .emit();
        }
        match result.op {
            ReserveRead => tx.read = true,
            ReserveWrite => tx.write = true,
            Activate => tx.activated = true,
            Abort | Release if replica == src => {
                tx.read = false;
                tx.source_released = true;
            }
            Abort | Release => tx.write = false,
            _ => {}
        }
        if tx.aborted {
            self.fail_connector(id, false);
            return;
        }
        let (to, op) = match result.op {
            ReserveRead => (dst, ReserveWrite),
            ReserveWrite => (src, Execute),
            Execute => (dst, Import),
            Import => (dst, Activate),
            Activate => (src, Release),
            Release if replica == src => {
                let Some(p) = self.fleet.requests.get_mut(&req) else {
                    return;
                };
                let Some(next) = self.fleet.next.checked_add(1) else {
                    self.fail_connector(id, false);
                    return;
                };
                // A release receipt can outlive either endpoint. Check both
                // before transferring the permit or consuming the prompt.
                let Some(node) = self.fleet.endpoints.get(&dst).map(|e| e.node) else {
                    self.fail_connector(id, true);
                    return;
                };
                let Some(source) = self.fleet.endpoints.get_mut(&src) else {
                    self.fail_connector(id, true);
                    return;
                };
                self.fleet.next = next;
                source.permits -= 1;
                p.node = node;
                p.replica = dst;
                p.number = next;
                p.published = false;
                p.retired = false;
                let grant = RequestGrant::Consume(
                    tx.reserve(id),
                    Box::new(tx.cut.take().expect("finalized cut")),
                );
                let (node, spent) = (p.node, p.queue_wait);
                let cmd = StartRequest {
                    replica: dst,
                    permit: next,
                    grant,
                    usage: tx.usage,
                    job: *tx
                        .job
                        .take()
                        .expect("committed transfer owns the consumer prompt"),
                    remaining_ms: 0,
                };
                self.queue_native(node, spent, cmd);
                return;
            }
            Release => {
                self.fleet.transfers.remove(&id);
                if let Some(p) = self.fleet.requests.get_mut(&req)
                    && p.transfer == Some(id)
                {
                    p.transfer = None;
                    if p.retired {
                        self.fleet.release(req);
                    }
                }
                return;
            }
            Abort => return,
        };
        self.start_connector(id, to, op, result.opaque_handle);
    }
}

#[test]
fn missing_connector_endpoint_retires_unstartable_transfer() {
    let mut router = Router::new(crate::defaults::default_policy(), RouterConfig::default());
    let id = TransferId(12);
    let source = ReplicaId(1);
    router.fleet.transfers.insert(
        id,
        Handoff {
            source,
            target: ReplicaId(2),
            req_id: ReqId(7),
            trace_id: 0,
            job: None,
            usage: PromptUsage::default(),
            cut: None,
            digest: [0; 32],
            pending: None,
            cut_confirmed: true,
            source_released: false,
            read: false,
            write: false,
            aborted: false,
            activated: false,
        },
    );
    router.start_connector(id, source, TransferOp::ReserveRead, Vec::new());
    assert!(!router.fleet.transfers.contains_key(&id));
    assert!(router.fleet.transfer_deadlines.is_empty());
}

#[test]
fn native_timeout_wave_yields_and_cancellation_disarms_late_failures() {
    use crate::router::handoff_tests::fixtures;
    let mut r = Router::new(crate::defaults::default_policy(), RouterConfig::default());
    let now = Instant::now();
    for id in 1..=4096 {
        r.fleet.requests.insert(
            ReqId(id),
            Permit {
                replica: ReplicaId(1),
                node: NodeId(1),
                ingress: fixtures::make_job(id, "model", vec![1], vec![]).ingress,
                number: id,
                queue_wait: Duration::ZERO,
                published: false,
                terminal: false,
                retired: false,
                cancelled: false,
                transfer: None,
            },
        );
        r.fleet
            .waits
            .enter(ReqId(id), now, Duration::ZERO, Some(Duration::ZERO));
    }
    let more = r.expire_placements(now, 8, 32, &mut || true);
    assert!(more);
    assert_eq!(r.fleet.requests.len(), 4095);
    r.cancel_job(ReqId(2));
    assert!(r.expire_placements(now, 8, 32, &mut || false));
    assert_eq!(r.fleet.requests.len(), 4086);
    assert_eq!(r.queue_deadline(), Some(now));
    r.step();
    assert!(r.queue_deadline().is_none());
    assert!(r.fleet.requests.is_empty());
    let failures: Vec<_> = r
        .take_actions()
        .into_iter()
        .map(|action| match action {
            RouterAction::JobFailed { msg, .. } => msg.req_id.0,
            _ => panic!("unexpected action"),
        })
        .collect();
    assert_eq!(
        failures,
        (1..=4096).filter(|&id| id != 2).collect::<Vec<_>>()
    );
}

#[derive(serde::Serialize, serde::Deserialize)]
struct EndpointImage {
    pressure: Option<(PressureSample, Offset)>,
    accepting: bool,
    group_ready: bool,
    last_usage: Option<RequestUsage>,
    predicted_tokens: Option<u32>,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct FleetImage {
    endpoints: BTreeMap<ReplicaId, EndpointImage>,
    next: u64,
    ticket: u64,
}

impl Fleet {
    pub(super) fn preflight(&self) -> Result<(), String> {
        if self.has_native()
            || !self.requests.is_empty()
            || !self.transfers.is_empty()
            || !self.transfer_deadlines.is_empty()
            || self.waits.next().is_some()
            || self
                .endpoints
                .values()
                .any(|e| e.permits != 0 || e.receipt.cache.authority != CacheAuthority::Managed)
        {
            return Err("native routes, permits or connector transfers require a drain and fresh registration".into());
        }
        Ok(())
    }

    pub(super) fn migration_image(
        &self,
        cluster: &ClusterState,
        now: Instant,
    ) -> Result<FleetImage, String> {
        let mut endpoints = BTreeMap::new();
        for (&id, e) in &self.endpoints {
            let r = cluster.replica(id).ok_or("endpoint has no replica")?;
            if r.node_id != e.node
                || r.role != e.role
                || r.tier != e.tier
                || r.registration.as_deref() != Some(e.receipt.as_ref())
                || e.measured.is_some() != e.pressure.is_some()
            {
                return Err("managed endpoint does not match its registered replica".into());
            }
            endpoints.insert(
                id,
                EndpointImage {
                    pressure: e
                        .pressure
                        .clone()
                        .zip(e.measured.map(|t| Offset::new(t, now))),
                    accepting: e.accepting,
                    group_ready: e.group_ready,
                    last_usage: e.last_usage,
                    predicted_tokens: e.predicted_tokens,
                },
            );
        }
        Ok(FleetImage {
            endpoints,
            next: self.next,
            ticket: self.ticket,
        })
    }

    pub(super) fn from_image(
        mut image: FleetImage,
        cluster: &ClusterState,
        now: Instant,
    ) -> Result<Self, String> {
        let mut fleet = Self {
            next: image.next,
            ticket: image.ticket,
            ..Self::default()
        };
        for r in cluster.all_replicas() {
            let Some(receipt) = &r.registration else {
                continue;
            };
            let row = image
                .endpoints
                .remove(&r.id)
                .ok_or("missing managed endpoint")?;
            if !Self::valid_managed_projection(receipt, &r.capabilities, r.role) {
                return Err("invalid managed endpoint receipt".into());
            }
            let (pressure, measured) = row.pressure.unzip();
            fleet.endpoints.insert(
                r.id,
                Endpoint {
                    parallelism: r.parallelism.clone(),
                    node: r.node_id,
                    tier: r.tier.clone(),
                    role: r.role,
                    receipt: Arc::clone(receipt),
                    route_class: fleet.routes.bind(receipt),
                    pressure,
                    measured: measured.map(|v| v.at(now)).transpose()?,
                    // Prefix predictions are disposable endpoint-local observations.
                    hints: Default::default(),
                    accepting: row.accepting,
                    group_ready: row.group_ready,
                    permits: 0,
                    last_usage: row.last_usage,
                    predicted_tokens: row.predicted_tokens,
                },
            );
        }
        if !image.endpoints.is_empty() {
            return Err("orphaned managed endpoint".into());
        }
        Ok(fleet)
    }
}

#[cfg(test)]
#[test]
fn native_grants_block_handoff_until_release_and_keep_retired_floors() {
    use crate::router::handoff_tests::fixtures;
    let mut r = Router::new(crate::defaults::default_policy(), RouterConfig::default());
    let now = Instant::now();
    r.fleet.next = 51;
    r.fleet.ticket = 33;
    r.fleet.requests.insert(
        ReqId(1),
        Permit {
            replica: ReplicaId(1),
            node: NodeId(1),
            ingress: fixtures::make_job(1, "model", vec![1], vec![]).ingress,
            number: 51,
            queue_wait: Duration::ZERO,
            published: true,
            terminal: true,
            retired: false,
            cancelled: false,
            transfer: None,
        },
    );
    assert!(r.export_ops(now).is_err());
    r.fleet.release(ReqId(1)).unwrap();
    r.fleet.transfer_deadlines.insert((now, TransferId(2)));
    assert!(r.export_ops(now).is_err());
    r.fleet.transfer_deadlines.clear();
    let mut target = Router::new(crate::defaults::default_policy(), RouterConfig::default());
    target.import_ops(&r.export_ops(now).unwrap(), now).unwrap();
    assert_eq!((target.fleet.next, target.fleet.ticket), (51, 33));
}
