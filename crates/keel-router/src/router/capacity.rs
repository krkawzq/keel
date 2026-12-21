//! Global admission budgets. Execution stays on each worker; active leases
//! keep their charges when an operator or a model reduces future capacity.
use super::*;
use crate::resource::{AdmissionLimits, ResourceAction, ResourceView};
use crate::wire::{AdminGroupLoad, AdminReplicaResourceReq, HybridPrefillDone};

/// Borrow the Router's ownership tables so a policy need not mirror lease
/// transitions or allocate a full request snapshot for standby checks.
pub struct InflightView<'a> {
    active: &'a HashMap<ReqId, RequestState>,
    retiring: &'a HashMap<ReqId, Allocation>,
    vision: &'a HashMap<ReqId, Placement>,
    vision_budget: &'a crate::vision::VisionLedger,
    prefill: &'a crate::queue::PrefillQueue,
    pinned_vision: std::sync::OnceLock<std::collections::HashSet<ReplicaId>>,
    role_changes: &'a HashMap<ReplicaId, roles::RoleChange>,
    movement: &'a movement::Movement,
}

impl InflightView<'_> {
    /// Visit ownership that can delay a role change. The optional pair
    /// identifies an early Decode binding eligible to request producer release.
    /// A policy must also check queued handoffs and the physical seat count.
    pub fn role_holds(
        &self,
    ) -> impl Iterator<Item = (ReplicaId, Option<(ReplicaId, LeaseId)>)> + '_ {
        let active = self.active.values().flat_map(|state| {
            let binding = match state {
                RequestState::Prefill(p) => p
                    .binding
                    .as_ref()
                    .filter(|b| p.can_release_for_role() && b.may_extend())
                    .and_then(|b| b.d.as_ref())
                    .map(|d| (d.replica, (p.p.replica, p.p.lease))),
                _ => None,
            };
            state.dependencies().filter_map(move |dep| {
                let id = dep.replica?;
                Some((id, binding.filter(|b| b.0 == id).map(|b| b.1)))
            })
        });
        active
            .chain(self.retiring.values().map(|d| (d.replica, None)))
            .chain(self.movement.target_replicas().map(|id| (id, None)))
    }

    /// A completed or cancelled early binding no longer represents runnable work.
    pub fn remote_prefills(&self) -> impl Iterator<Item = crate::resource::RemotePrefill<'_>> {
        let active = self.active.values().filter_map(|state| {
            let RequestState::Prefill(p) = state else {
                return None;
            };
            if p.binding.as_ref().is_some_and(|b| !b.may_extend()) {
                return None;
            }
            Some(crate::resource::RemotePrefill {
                producer: p.p.replica,
                lease: p.p.lease,
                job: &p.job,
                bound: p.binding.is_some(),
                importing_remaining: None,
            })
        });
        active.chain(self.movement.importing_prefills())
    }

    /// A producer fixes the private layout even when several layouts can
    /// reuse the same cached prefix.
    pub fn unbound_prefills(&self) -> impl Iterator<Item = (ReplicaId, &PreprocessedJob)> {
        self.remote_prefills()
            .filter(|p| !p.bound)
            .map(|p| (p.producer, p.job))
    }

    /// Unplaced continuations by source, tier, optional (prompt, remaining)
    /// token counts, and pause start. Imports already hold a charged seat.
    pub fn queued_resumes(
        &self,
    ) -> impl Iterator<Item = (ReplicaId, &TierId, Option<(u32, u32)>, Instant)> {
        self.movement.queued()
    }

    pub fn vision_replica(&self, id: ReqId) -> Option<ReplicaId> {
        self.vision.get(&id).map(|p| p.replica)
    }

    /// An incoming loan uses a borrowing permit but supplies no capacity until ACK.
    pub fn pending_tier(&self, id: ReplicaId) -> Option<&TierId> {
        self.role_changes.get(&id)?.command.tier.as_ref()
    }

    /// A preparation without retained inputs cannot be replayed on another
    /// producer. Index these owners at most once per placement snapshot.
    pub fn has_pinned_vision(&self, replica: ReplicaId) -> bool {
        self.has_vision(replica)
            && self
                .pinned_vision
                .get_or_init(|| {
                    self.vision
                        .iter()
                        .filter_map(|(&req, placement)| {
                            self.prefill
                                .get(req)
                                .is_none_or(|e| e.job.media_blobs.is_empty())
                                .then_some(placement.replica)
                        })
                        .collect()
                })
                .contains(&replica)
    }

    pub fn has_vision(&self, replica: ReplicaId) -> bool {
        self.vision_budget.pending(replica) != 0
    }
}

impl ReplicaResource {
    pub(super) fn new(rep: &ReplicaState) -> Self {
        Self {
            home_role: rep.role,
            home_tier: rep.tier.clone(),
            base_role: rep.role,
            base_tier: rep.tier.clone(),
            tier_slot: None,
            node_slot: 0,
            role_locked: false,
            tier_locked: false,
            preemptible: true,
            locked: false,
            manual: false,
            limits: AdmissionLimits::default(),
            normal_decode_limit: None,
            last_role_reason: None,
            applied_role_changes: 0,
            active_by_group: HashMap::new(),
            active_prefills: 0,
            active_prefill_pages: 0,
            active_decodes: 0,
            active_decodes_by_tier: BTreeMap::new(),
            usage: Vec::new(),
        }
    }

    /// Slot numbers never compact when a peer drains, leaves or changes its base.
    pub(super) fn assign_tier_slot(
        &mut self,
        model: &str,
        next: &mut HashMap<(String, TierId), usize>,
    ) {
        self.tier_slot = self.base_tier.as_ref().map(|tier| {
            let counter = next.entry((model.to_owned(), tier.clone())).or_default();
            let slot = *counter;
            *counter += 1;
            slot
        });
    }

    pub fn allows_prefill(&self, charged_pages: u32) -> bool {
        let max_pages = self.limits.prefill_pages.unwrap_or(u32::MAX);
        self.active_prefills < self.limits.prefill.unwrap_or(u32::MAX)
            && max_pages != 0
            && self
                .active_prefill_pages
                .checked_add(charged_pages)
                .is_some_and(|n| n <= max_pages)
    }

    pub(super) fn decode_capacity(resource: Option<&Self>, rep: &ReplicaState) -> u32 {
        let physical = rep.capabilities.max_seqs;
        let Some(b) = resource else {
            return physical;
        };
        // Remote prefills on Hybrid consume physical slots without consuming Decode quota.
        let remote_prefills = if rep.role == ReplicaRole::Hybrid {
            rep.effective_seqs().saturating_sub(b.active_decodes)
        } else {
            0
        };
        b.limits
            .decode
            .unwrap_or(physical)
            .min(physical.saturating_sub(remote_prefills))
    }

    pub(crate) fn free_decode_slots(resource: Option<&Self>, rep: &ReplicaState) -> u32 {
        let free = rep
            .capabilities
            .max_seqs
            .saturating_sub(rep.effective_seqs());
        resource
            .and_then(|b| b.limits.decode.map(|n| n.saturating_sub(b.active_decodes)))
            .map_or(free, |limit| free.min(limit))
    }

    pub fn allows_decode(&self) -> bool {
        self.limits
            .decode
            .is_none_or(|max| self.active_decodes < max)
    }
}

impl<P: RouterPolicy> Router<P> {
    /// Install one authoritative planner. Resource policies also own automatic role changes.
    pub fn set_resource_policy<R: ResourcePolicy>(&mut self, policy: R) {
        if let Err(reason) = self.try_set_resource_policy(policy) {
            keel_observability::Event::new("qos", "qos.policy_rejected")
                .text("reason", &reason)
                .warn()
                .emit();
        }
    }

    /// A rejected live edit leaves the installed policy and its grants intact.
    pub fn try_set_resource_policy<R: ResourcePolicy>(
        &mut self,
        mut policy: R,
    ) -> Result<(), String> {
        self.validate_resource_policy(&policy)?;
        if let Some(previous) = self.resource_policy.as_deref_mut()
            && let Some(previous) = (previous as &mut dyn std::any::Any).downcast_mut::<R>()
        {
            policy.inherit_history(previous);
        }
        self.role_policy = None;
        self.reset_planner_limits();
        self.resource_policy = Some(Box::new(policy));
        self.invalidate_limits();
        Ok(())
    }

    pub fn validate_resource_policy<R: ResourcePolicy>(&self, policy: &R) -> Result<(), String> {
        if let Some(previous) = self.resource_policy.as_deref()
            && let Some(previous) = (previous as &dyn std::any::Any).downcast_ref::<R>()
        {
            previous.validate_replacement(policy)?;
        }
        Ok(())
    }

    pub(super) fn reset_planner_limits(&mut self) {
        for resource in self.resources.values_mut() {
            if !resource.manual {
                resource.normal_decode_limit = None;
                resource.limits = Default::default();
            }
        }
    }

    pub fn validate_idle_decode_order(&self, next: &[String]) -> Result<(), String> {
        if let Some(policy) = &self.resource_policy {
            policy.validate_idle_decode_order(next)?;
        }
        Ok(())
    }

    pub fn resources(&self) -> &HashMap<ReplicaId, ReplicaResource> {
        &self.resources
    }

    pub(super) fn invalidate_limits(&mut self) {
        self.prefill_queue.mark_projection_changed();
        if self.resource_policy.is_some() {
            self.next_role_sample = Some(Instant::now());
        }
    }

    pub(super) fn forget_resources(&mut self, ids: &[ReplicaId]) {
        for id in ids {
            self.resources.remove(id);
            self.movement.index.remove(id);
            self.role_changes.remove(id);
            self.extent_reservations.remove(id);
            self.reconcile_loan(*id, true);
        }
        self.invalidate_limits();
    }

    pub(super) fn resource_view(&self) -> ResourceView<'_> {
        ResourceView {
            now: Instant::now(),
            cluster: &self.cluster,
            cache: &self.cache,
            prefill: &self.prefill_queue,
            inflight: InflightView {
                active: &self.active,
                retiring: &self.retiring,
                vision: &self.vision,
                vision_budget: &self.vision_budget,
                prefill: &self.prefill_queue,
                pinned_vision: Default::default(),
                role_changes: &self.role_changes,
                movement: &self.movement,
            },
            decode: &self.decode_queue,
            replicas: &self.resources,
        }
    }

    /// Standby routes only extend bounded queueing. Worker commands must
    /// still match the live, acknowledged generation and serving tier.
    pub(super) fn standby_routes(&self) -> Vec<(ReplicaId, TierId)> {
        let Some(policy) = &self.resource_policy else {
            return Vec::new();
        };
        if self.config.queue_timeout.is_zero() {
            return Vec::new();
        }
        let mut routes = policy.standby_routes(&self.resource_view());
        routes.retain(|(id, _)| {
            self.cluster.replica(*id).is_some_and(|r| {
                r.healthy
                    && !r.is_draining()
                    && r.role.can_decode()
                    && self
                        .resources
                        .get(id)
                        .is_some_and(|b| !b.locked && !b.manual)
            })
        });
        routes.extend(self.role_changes.values().filter_map(|op| {
            let cmd = &op.command;
            self.cluster.replica(cmd.replica_id).filter(|r| r.healthy)?;
            Some((cmd.replica_id, cmd.tier.clone()?))
        }));
        routes
    }

    pub(super) fn note_queued_work(&mut self, id: ReqId, spent: Duration) {
        let Some(policy) = &self.resource_policy else {
            return;
        };
        let (tier, start) = if let Some(e) = self.prefill_queue.get(id) {
            (&e.job.tier, e.enqueued_at)
        } else if let Some(e) = self.decode_queue.get(id) {
            (&e.job.tier, e.enqueued_at)
        } else {
            return;
        };
        if let Some(delay) = policy.wait_threshold(tier)
            && let Some(at) = start.checked_add(delay.saturating_sub(spent))
        {
            self.next_role_sample = Some(self.next_role_sample.map_or(at, |next| at.min(next)));
        }
    }

    pub(super) fn sample_resource_policy(&mut self, now: Instant) {
        if self.migration_frozen() {
            return;
        }
        if self.next_role_sample.is_none_or(|time| now < time) {
            return;
        }
        let Some(planner) = self.resource_policy.as_mut() else {
            return;
        };
        let tick = now + Duration::from_millis(200);
        let plan = planner.plan(&ResourceView {
            now,
            cluster: &self.cluster,
            cache: &self.cache,
            prefill: &self.prefill_queue,
            inflight: InflightView {
                active: &self.active,
                retiring: &self.retiring,
                vision: &self.vision,
                vision_budget: &self.vision_budget,
                prefill: &self.prefill_queue,
                pinned_vision: Default::default(),
                role_changes: &self.role_changes,
                movement: &self.movement,
            },
            decode: &self.decode_queue,
            replicas: &self.resources,
        });
        self.next_role_sample = Some(planner.next_wakeup().map_or(tick, |at| at.min(tick)));
        for (&id, resource) in &mut self.resources {
            resource.normal_decode_limit = planner.decode_target(id).filter(|_| !resource.manual);
        }
        for action in plan.actions {
            match action {
                ResourceAction::SetLimits {
                    replica_id,
                    expected_generation,
                    limits,
                } => {
                    if self.resources.get(&replica_id).is_some_and(|b| !b.manual)
                        && let Some(rep) = self.cluster.replica(replica_id)
                        && rep.role_generation == expected_generation
                        && rep.healthy
                        && !rep.is_draining()
                    {
                        let limits = self.clamp_limits(rep, limits);
                        if let Some(b) = self.resources.get_mut(&replica_id) {
                            b.limits = limits;
                        }
                    }
                }
                ResourceAction::ChangeRole(req) => self.apply_auto_role(req),
            }
        }
    }

    pub(super) fn apply_auto_role(&mut self, req: crate::wire::AdminReplicaRoleReq) {
        let id = req.replica_id;
        let changes_role = self.cluster.replica(id).is_some_and(|r| r.role != req.role);
        let limits = self.resource_policy.as_ref().and_then(|p| p.move_limits());
        let hot = changes_role && !req.restart;
        let reason = self
            .resource_policy
            .as_ref()
            .and_then(|p| p.role_reason(id));
        if !(changes_role && limits.is_some() && req.restart)
            && self.resources.get(&id).is_some_and(|b| {
                self.cluster.replica(id).is_some_and(|rep| {
                    b.allows_move(rep.role, req.role)
                        && (b.preemptible || (req.role == b.base_role && req.tier == b.base_tier))
                })
            })
            && self.enqueue_role_change(req).is_ok()
        {
            if let Some(op) = self.role_changes.get_mut(&id) {
                op.reason = reason.unwrap_or("auto");
            }
            if hot && limits.is_some() {
                self.journal_automatic(id);
            }
        } else if let Some(planner) = self.resource_policy.as_mut()
            && let Some(rep) = self.cluster.replica(id)
        {
            planner.role_outcome(rep, None);
        }
    }

    fn clamp_limits(&self, rep: &ReplicaState, limits: AdmissionLimits) -> AdmissionLimits {
        let cap = rep.capabilities.max_seqs;
        AdmissionLimits {
            prefill: limits.prefill.map(|n| n.min(cap)),
            decode: limits.decode.map(|n| n.min(cap)),
            prefill_pages: limits
                .prefill_pages
                .map(|n| n.min(self.cache.workspace_page_budget(rep))),
        }
    }

    /// Manual caps last until cleared or the replica enters a new role generation.
    pub fn update_replica_resource(&mut self, req: AdminReplicaResourceReq) -> Result<(), String> {
        let id = req.replica_id;
        let rep = self.cluster.replica(id).ok_or("unknown replica")?;
        if req.expected_generation != rep.role_generation {
            return Err("stale replica role generation".into());
        }
        if rep.pending_role.is_some() || !rep.healthy {
            return Err("replica unavailable or already switching".into());
        }
        if self.execution_group(id).is_some()
            && [req.locked, req.role_locked, req.tier_locked].contains(&Some(false))
        {
            return Err("distributed role and tier changes require a group placement".into());
        }
        if req.limits.is_some() && req.clear_limits {
            return Err("cannot set and clear limits together".into());
        }
        if req.locked.is_none()
            && req.role_locked.is_none()
            && req.tier_locked.is_none()
            && req.preemptible.is_none()
            && !req.adopt_current
            && !req.clear_limits
            && req.limits.is_none()
        {
            return Err("empty replica resource update".into());
        }
        if let Some(limits) = req.limits
            && self.clamp_limits(rep, limits) != limits
        {
            return Err("limits exceed physical replica capacity".into());
        }
        let b = self.resources.get_mut(&id).ok_or("no replica resources")?;
        if let Some(locked) = req.locked {
            b.lock_both(locked);
        }
        if let Some(v) = req.role_locked {
            b.role_locked = v;
        }
        if let Some(v) = req.tier_locked {
            b.tier_locked = v;
        }
        b.locked = b.role_locked && b.tier_locked;
        if let Some(v) = req.preemptible {
            b.preemptible = v;
        }
        if req.adopt_current {
            if b.base_tier != rep.tier {
                b.base_tier = rep.tier.clone();
                b.assign_tier_slot(rep.model_id(), &mut self.next_tier_slot);
            }
            b.base_role = rep.role;
        }
        if let Some(limits) = req.limits {
            b.limits = limits;
            b.normal_decode_limit = None;
            b.manual = true;
        } else if req.clear_limits {
            b.manual = false;
            b.limits = AdmissionLimits::default();
        }
        if req.adopt_current {
            self.reconcile_loan(id, false);
        }
        self.invalidate_limits();
        Ok(())
    }

    pub fn handle_admin_replica_resource(&mut self, req: AdminReplicaResourceReq) -> AdminOpReply {
        let node_id = self.cluster.replica(req.replica_id).map(|r| r.node_id);
        let lifecycle = node_id.and_then(|id| self.cluster.node(id).map(|n| n.lifecycle));
        let result = self.update_replica_resource(req);
        AdminOpReply {
            ok: result.is_ok(),
            node_id,
            lifecycle,
            message: result
                .err()
                .unwrap_or_else(|| "replica resource settings updated".into()),
            kv_migration: None,
        }
    }

    /// Keep demand visible to the planner while a group's last home replica serves a loan.
    /// This is a queue/readiness hint only; dispatch always uses the active tier.
    pub(super) fn returnable_tier(&self, rep: &ReplicaState) -> Option<&TierId> {
        let policy = self.resource_policy.as_ref()?;
        if !rep.healthy
            || rep.admin_draining
            || !self
                .cluster
                .node(rep.node_id)
                .is_some_and(|n| n.healthy && n.lifecycle == NodeLifecycle::Active)
        {
            return None;
        }
        let b = self.resources.get(&rep.id)?;
        if !b.allows_move(rep.role, b.base_role)
            || !b.base_role.can_decode()
            || (rep.draining && rep.pending_role.is_none())
        {
            return None;
        }
        let home = b.base_tier.as_ref()?;
        if rep.tier.as_ref() != Some(home) && !policy.permits_recall(&self.resource_view(), rep) {
            return None;
        }
        Some(home)
    }

    pub(super) fn can_admit_prefill(&self, rep: &ReplicaState, pages: u32) -> bool {
        self.available_permits(rep.id) != Some(0)
            && rep.effective_seqs() < rep.capabilities.max_seqs
            && self
                .resources
                .get(&rep.id)
                .is_none_or(|b| b.allows_prefill(pages))
    }

    pub(super) fn can_admit_decode(&self, rep: &ReplicaState) -> bool {
        rep.healthy
            && !rep.is_draining()
            && rep.role.can_decode()
            && self.available_permits(rep.id) != Some(0)
            && rep.effective_seqs() < rep.capabilities.max_seqs
            && self
                .resources
                .get(&rep.id)
                .is_none_or(ReplicaResource::allows_decode)
    }

    pub(super) fn decode_capacity(&self, rep: &ReplicaState) -> u32 {
        ReplicaResource::decode_capacity(self.resources.get(&rep.id), rep)
    }

    pub fn on_hybrid_prefill_done(&mut self, done: HybridPrefillDone) {
        if let Some(RequestState::Generation(g)) = self.active.get_mut(&done.req_id)
            && g.d.replica == done.replica_id
            && g.d.lease == done.lease
        {
            if let Some(rep) = self.cluster.replica_mut(done.replica_id) {
                rep.prefill_work.remove(&done.lease);
            }
            g.d.release_prefill(
                &mut self.resources,
                &mut self.policy,
                &mut self.vision_budget,
            );
            self.finish_prefix_writer(done.lease);
        }
    }
}

use keel_scheduling::metrics::ServiceCounter;

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct GroupHistory {
    pub(super) rejected: u64,
    pub(super) degraded: u64,
    #[serde(with = "super::migrate_work::counter")]
    pub(super) prefill: ServiceCounter<10>,
    #[serde(with = "super::migrate_work::counter")]
    generated: ServiceCounter<10>,
    completed: u64,
    prefill_timeouts: u64,
    decode_timeouts: u64,
    prefill_cancels: u64,
    decode_cancels: u64,
}

impl GroupHistory {
    pub(super) fn new(start: Instant) -> Self {
        Self {
            rejected: 0,
            degraded: 0,
            prefill: ServiceCounter::new(start),
            generated: ServiceCounter::new(start),
            completed: 0,
            prefill_timeouts: 0,
            decode_timeouts: 0,
            prefill_cancels: 0,
            decode_cancels: 0,
        }
    }
}

type Groups = BTreeMap<(String, TierId), AdminGroupLoad>;

fn row<'a>(groups: &'a mut Groups, model: &str, tier: &TierId) -> &'a mut AdminGroupLoad {
    groups
        .entry((model.to_owned(), tier.clone()))
        .or_insert_with(|| AdminGroupLoad {
            model_id: model.to_owned(),
            tier: tier.clone(),
            ..Default::default()
        })
}

impl<P: RouterPolicy> Router<P> {
    /// Terminal sequence counts are consumed only after matching the live Decode lease.
    pub(super) fn record_generation(
        &mut self,
        id: ReplicaId,
        request_tier: Option<&TierId>,
        outputs: u32,
    ) {
        let key = if let Some(rep) = self.cluster.replica(id) {
            let Some(tier) = request_tier.or(rep.tier.as_ref()) else {
                return;
            };
            (rep.model_id().to_owned(), tier.clone())
        } else if let Some((model, tier)) = self.native_identity(id) {
            (model.to_owned(), request_tier.unwrap_or(tier).clone())
        } else {
            return;
        };
        let history = self
            .group_history
            .entry(key)
            .or_insert_with(|| GroupHistory::new(self.accounting_start));
        history.completed = history.completed.saturating_add(1);
        history.generated.add(Instant::now(), u64::from(outputs));
    }

    pub(super) fn record_queue_exit(&mut self, id: ReqId, expired: bool) {
        // Only configured routing groups can create persistent metric series.
        if self.resource_policy.is_none() {
            return;
        }
        let (model, tier, prefill) = if let Some(e) = self.prefill_queue.get(id) {
            (e.job.model_id.as_str(), &e.job.tier, true)
        } else if let Some(e) = self.decode_queue.get(id) {
            (e.job.model_id.as_str(), &e.job.tier, false)
        } else if self.prefill_queue.waits.contains(id) {
            match self.active.get(&id) {
                Some(RequestState::Prefill(p)) => (p.job.model_id.as_str(), &p.job.tier, true),
                Some(RequestState::Generation(g)) => {
                    let Some(rep) = self.cluster.replica(g.d.replica) else {
                        return;
                    };
                    (rep.model_id(), &g.d.tier, true)
                }
                _ => return,
            }
        } else {
            return;
        };
        let h = self
            .group_history
            .entry((model.to_owned(), tier.clone()))
            .or_insert_with(|| GroupHistory::new(self.accounting_start));
        let n = match (expired, prefill) {
            (true, true) => &mut h.prefill_timeouts,
            (true, false) => &mut h.decode_timeouts,
            (false, true) => &mut h.prefill_cancels,
            (false, false) => &mut h.decode_cancels,
        };
        *n = n.saturating_add(1);
    }

    pub(super) fn group_load(&self, now: Instant) -> Vec<AdminGroupLoad> {
        let mut groups = Groups::new();
        for ((model, tier), history) in &self.group_history {
            let g = row(&mut groups, model, tier);
            g.degraded_decode_admissions = history.degraded;
            g.prefill_queue_rejected = history.rejected;
            g.completed_generations = history.completed;
            g.prefill_timeouts = history.prefill_timeouts;
            g.decode_timeouts = history.decode_timeouts;
            g.prefill_queue_cancels = history.prefill_cancels;
            g.decode_queue_cancels = history.decode_cancels;
            g.generated_tokens = history.generated.total();
            (g.window_seconds, g.window_finished_tokens) = history.generated.window(now);
            g.window_prefill_submitted_tokens = history.prefill.window(now).1;
        }
        for e in self.prefill_queue.iter_fifo() {
            let g = row(&mut groups, &e.job.model_id, &e.job.tier);
            g.prefill_queued += 1;
            g.prefill_queue_bytes += e.approx_bytes as u64;
            g.prefill_queue_pinned_pages += u64::from(e.pinned_pages);
            let cumulative = self
                .prefill_queue
                .prior_wait(e.job.req_id)
                .saturating_add(now.saturating_duration_since(e.enqueued_at));
            g.oldest_queue_wait_ms = g.oldest_queue_wait_ms.max(cumulative.as_millis() as u64);
            g.prefill_wait_ms = g
                .prefill_wait_ms
                .max(now.saturating_duration_since(e.enqueued_at).as_millis() as u64);
            let pt = e.job.cache_domain.as_ref().map_or(0, |d| d.page_tokens);
            let hit = e.prefix_hit.usable_pages.saturating_mul(pt);
            g.prefill_queued_tokens = g.prefill_queued_tokens.saturating_add(
                (e.job.tokens.len() as u64)
                    .saturating_sub(u64::from(hit))
                    .max(1),
            );
        }
        for tier in self.decode_queue.tiers() {
            for e in self.decode_queue.iter_tier(tier) {
                let g = row(&mut groups, &e.job.model_id, tier);
                g.decode_queued += 1;
                let cumulative = self
                    .decode_queue
                    .prior_wait(e.job.req_id)
                    .saturating_add(now.saturating_duration_since(e.enqueued_at));
                g.oldest_queue_wait_ms = g.oldest_queue_wait_ms.max(cumulative.as_millis() as u64);
                g.decode_wait_ms = g
                    .decode_wait_ms
                    .max(now.saturating_duration_since(e.enqueued_at).as_millis() as u64);
            }
        }
        for rep in self.cluster.all_replicas() {
            let Some(b) = self.resources.get(&rep.id) else {
                continue;
            };
            if let Some(home) = &b.base_tier {
                row(&mut groups, rep.model_id(), home);
            }
            if !b.active_decodes_by_tier.is_empty() {
                for (tier, &count) in &b.active_decodes_by_tier {
                    let g = row(&mut groups, rep.model_id(), tier);
                    g.active_decodes = g.active_decodes.saturating_add(count);
                }
            } else if let Some(tier) = &rep.tier {
                let g = row(&mut groups, rep.model_id(), tier);
                g.active_decodes = g.active_decodes.saturating_add(b.active_decodes);
            }
            if let Some(tier) = &rep.tier {
                let g = row(&mut groups, rep.model_id(), tier);
                if rep.role.can_decode() && rep.healthy && !rep.is_draining() {
                    g.decode_capacity = g.decode_capacity.saturating_add(self.decode_capacity(rep));
                }
            }
            for w in rep.prefill_work.values() {
                if let (Some(group), Some(age)) = (w.group, w.service_age)
                    && let Some(tier) = self.group_tiers.get(&(rep.model_id().to_owned(), group.id))
                {
                    let g = row(&mut groups, rep.model_id(), tier);
                    g.prefill_awaiting_first += u32::from(!age.started);
                    g.prefill_oldest_ready_ms = g.prefill_oldest_ready_ms.max(age.wait_ms);
                }
            }
            for count in &b.usage {
                if let Some(tier) = self.group_tiers.get(&(rep.model_id().to_owned(), count.id)) {
                    let g = row(&mut groups, rep.model_id(), tier);
                    g.prefill_submitted_tokens =
                        g.prefill_submitted_tokens.saturating_add(count.submitted);
                    g.prefill_completed_tokens =
                        g.prefill_completed_tokens.saturating_add(count.completed);
                    g.prefill_aborted_tokens =
                        g.prefill_aborted_tokens.saturating_add(count.aborted);
                }
            }
        }
        for (&id, state) in &self.active {
            if let Some(job) = state.unbound_prefill() {
                row(&mut groups, &job.model_id, &job.tier).unbound_prefills += 1;
            }
            let (g, pages) = match state {
                RequestState::Prefill(p) => (
                    row(&mut groups, &p.job.model_id, &p.job.tier),
                    p.p.charged_prefill_pages,
                ),
                RequestState::Generation(g) if g.d.charged_prefill_pages.is_some() => {
                    let Some(rep) = self.cluster.replica(g.d.replica) else {
                        continue;
                    };
                    (
                        row(&mut groups, rep.model_id(), &g.d.tier),
                        g.d.charged_prefill_pages,
                    )
                }
                _ => continue,
            };
            if let Some(pages) = pages {
                if let Some((stage, total)) = self.prefill_queue.waits.elapsed(id, now) {
                    g.prefill_wait_ms = g.prefill_wait_ms.max(stage.as_millis() as u64);
                    g.oldest_queue_wait_ms = g.oldest_queue_wait_ms.max(total.as_millis() as u64);
                }
                g.active_prefills += 1;
                g.active_prefill_pages += u64::from(pages);
            }
        }
        for (model, tier, capacity, used) in self.native_capacity() {
            let group = row(&mut groups, model, tier);
            group.local_generation_capacity =
                group.local_generation_capacity.saturating_add(capacity);
            group.active_local_generations = group.active_local_generations.saturating_add(used);
        }
        groups.into_values().collect()
    }
}
