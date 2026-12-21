//! Deterministic, single-compatible-domain planner shared with the simulator.
mod elastic;
mod migration;

use super::{
    CapacityModel, ElasticMode, GroupConfig, ModelScope, PlanningPolicy, PreemptSelector,
    QosConfig, RebalancePolicy,
};
use crate::cost::{
    ComputeProfile, CostConfig, DecodeLoad, DecodeWork, PrefillWork, ProfileKey, SharedCostModel,
    Target,
};
use keel_router::{
    ReplicaId, ReplicaRole, TierId,
    resource::{AdmissionLimits, ResourceAction, ResourcePlan},
    wire::AdminReplicaRoleReq,
};
use std::sync::Arc;
use std::{
    cmp::Reverse,
    collections::HashMap,
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Default)]
pub struct Demand {
    pub tier: TierId,
    pub prefill: u32,
    /// Distinct queued prompts targeting this Decode pool. A single-pool
    /// projection sends all its local prefills to the same pool.
    pub downstream_prefills: Option<u32>,
    pub prefill_us: u64,
    pub vision: u32,
    pub decode: u32,
    /// Remote prompts awaiting a Decode lease, including parked continuations.
    pub unbound_prefills: u32,
    pub oldest_wait_ms: u64,
}

/// Which additional producer could serve this demand after checking Decode capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillEligibility {
    Blocked,
    Text,
    Vision,
}

/// One producer's remaining compute in a single planning sample.
#[derive(Clone, Debug, Default)]
pub struct PrefillBacklog {
    total_us: u64,
    largest: (u64, bool),
    excess_us: u64,
    text: bool,
    vision: bool,
}

impl PrefillBacklog {
    /// Include blocked work for idle detection. Only runnable prompts with
    /// downstream capacity can contribute to expansion.
    pub fn record(&mut self, remaining_us: u64, eligibility: PrefillEligibility) {
        self.total_us = self.total_us.saturating_add(remaining_us);
        if eligibility == PrefillEligibility::Blocked || remaining_us == 0 {
            return;
        }
        // Keep one longest prompt on this producer. On a tie keep Vision
        // here so a text-only peer can serve the excess. Accumulating the
        // smaller terms directly also preserves excess when the sum saturates.
        let mut extra = (remaining_us, eligibility == PrefillEligibility::Vision);
        if extra > self.largest {
            std::mem::swap(&mut self.largest, &mut extra);
        }
        if extra.0 > 0 {
            self.excess_us = self.excess_us.saturating_add(extra.0);
            self.vision |= extra.1;
            self.text |= !extra.1;
        }
    }
}

#[derive(Clone, Debug)]
pub struct Worker {
    pub id: ReplicaId,
    /// Live snapshots always include the model. Synthetic single-pool
    /// simulations may omit it.
    pub model_id: String,
    pub node: String,
    pub ep_name: String,
    pub generation: u64,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    /// Effective return target from the current resource policy.
    pub home_role: ReplicaRole,
    pub home_tier: Option<TierId>,
    pub limits: AdmissionLimits,
    pub locked: bool,
    pub role_locked: bool,
    pub tier_locked: bool,
    pub preemptible: bool,
    pub tier_slot: Option<usize>,
    pub node_slot: Option<usize>,
    /// Explicit operator admission settings take precedence over calibrated limits.
    pub manual: bool,
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    pub max_spec_tokens: Option<u16>,
    /// Known cost of a cold role transition and remaining local prompt rows.
    pub restart_cost_us: u64,
    pub queued_tokens: u64,
    pub prefill_backlog: PrefillBacklog,
    /// Physical slot occupancy; a Hybrid's local continuation still uses one.
    pub active: u32,
    /// Optional Decode-only charge (total active decodes including any draining other-tier sequences).
    pub active_decodes: Option<u32>,
    /// Decode allocations from other tiers, including shared seats and draining work.
    pub draining_other_tier_decodes: u32,
    pub parallelism: keel_router::Parallelism,
    pub device: Option<String>,
    pub engine: String,
    pub spec_width: u16,
    /// Nonempty schedules override the fixed width, with Decode above the last bound.
    pub adaptive_spec_widths: Vec<(usize, u16)>,
    pub context_tokens: u64,
    pub tpot_us: u32,
    /// Live effective speculative width reported by the worker (`0` = unobserved or disabled).
    pub effective_spec_width: u16,
    /// Live smoothed speculative acceptance rate in permille (`0..=1000`, `0` = unobserved).
    pub accept_rate_permille: u16,
    pub can_prefill: bool,
    pub can_decode: bool,
    pub can_restart: bool,
    pub vision: bool,
    /// Estimated transfer cost avoided by assigning queued prefixes here.
    pub affinity_us: HashMap<TierId, u64>,
}

impl Worker {
    pub fn new(id: ReplicaId, role: ReplicaRole, tier: Option<TierId>, max_seqs: u32) -> Self {
        Self {
            id,
            model_id: String::new(),
            node: String::new(),
            ep_name: String::new(),
            generation: 0,
            role,
            home_role: role,
            home_tier: tier.clone(),
            tier,
            limits: AdmissionLimits::default(),
            locked: false,
            role_locked: false,
            tier_locked: false,
            preemptible: true,
            tier_slot: None,
            node_slot: None,
            manual: false,
            max_seqs,
            max_batch_tokens: u32::MAX,
            max_spec_tokens: None,
            restart_cost_us: 0,
            queued_tokens: 0,
            prefill_backlog: PrefillBacklog::default(),
            active: 0,
            active_decodes: None,
            draining_other_tier_decodes: 0,
            parallelism: Default::default(),
            device: None,
            engine: String::new(),
            spec_width: 0,
            adaptive_spec_widths: Vec::new(),
            context_tokens: 0,
            tpot_us: 0,
            effective_spec_width: 0,
            accept_rate_permille: 0,
            can_prefill: true,
            can_decode: true,
            can_restart: false,
            vision: false,
            affinity_us: HashMap::new(),
        }
    }

    pub(super) fn allows(&self, target: Option<&TierId>) -> bool {
        let role = if target.is_some() {
            ReplicaRole::Decode
        } else {
            ReplicaRole::Prefill
        };
        let returning = role == self.home_role && target == self.home_tier.as_ref();
        !self.locked
            && !self.manual
            && (returning || self.preemptible)
            && if role == self.role {
                !self.tier_locked
            } else {
                !self.role_locked
            }
    }

    pub(super) fn own_tier_active(&self) -> u32 {
        self.active_decodes
            .unwrap_or(self.active)
            .saturating_sub(self.draining_other_tier_decodes)
    }

    pub(super) fn physical_limit(&self) -> u32 {
        let prefill_only = self
            .active
            .saturating_sub(self.active_decodes.unwrap_or(self.active));
        self.max_seqs.saturating_sub(prefill_only)
    }

    pub fn target(&self, role: ReplicaRole) -> Target<'_> {
        Target {
            replica: self.id,
            key: ProfileKey {
                parallelism: &self.parallelism,
                model: &self.model_id,
                device: self.device.as_deref(),
                engine: &self.engine,
                role,
            },
        }
    }

    pub fn profile(&self, cost: &CostConfig) -> ComputeProfile {
        cost.resolve(self.target(self.role).key)
    }

    /// Dedicated Prefill donors contribute Decode capacity after changing role.
    pub fn decode_profile(&self, cost: &CostConfig) -> ComputeProfile {
        let role = if self.role.can_decode() {
            self.role
        } else {
            ReplicaRole::Decode
        };
        cost.resolve(self.target(role).key)
    }

    pub(super) fn mean_context(&self) -> u64 {
        self.context_tokens.div_ceil(u64::from(self.active.max(1)))
    }

    fn affinity(&self, tier: Option<&TierId>) -> u64 {
        match tier {
            Some(tier) => self.affinity_us.get(tier).copied().unwrap_or(0),
            None => self
                .affinity_us
                .values()
                .copied()
                .fold(0, u64::saturating_add),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Capacity {
    pub normal: u32,
    pub peak: u32,
}

#[derive(Default)]
pub(super) struct ReplicaIndex {
    home_tier_slot: HashMap<ReplicaId, usize>,
    node_decode_slot: HashMap<ReplicaId, usize>,
}

impl ReplicaIndex {
    pub(super) fn build(workers: &[Worker]) -> Self {
        let mut by_tier: HashMap<TierId, Vec<usize>> = HashMap::new();
        let mut by_node: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, w) in workers.iter().enumerate() {
            // Router snapshots carry stable slots. Only synthetic workers need sorting.
            if w.home_role == ReplicaRole::Decode {
                if w.tier_slot.is_none()
                    && let Some(home) = &w.home_tier
                {
                    by_tier.entry(home.clone()).or_default().push(idx);
                }
                if w.node_slot.is_none() && !w.node.is_empty() {
                    by_node.entry(w.node.as_str()).or_default().push(idx);
                }
            }
        }
        let mut home_tier_slot = HashMap::new();
        for mut idxs in by_tier.into_values() {
            idxs.sort_by(|&a, &b| {
                let wa = &workers[a];
                let wb = &workers[b];
                (&wa.node, &wa.ep_name, wa.id).cmp(&(&wb.node, &wb.ep_name, wb.id))
            });
            for (slot, idx) in idxs.into_iter().enumerate() {
                home_tier_slot.insert(workers[idx].id, slot);
            }
        }
        let mut node_decode_slot = HashMap::new();
        for mut idxs in by_node.into_values() {
            idxs.sort_by(|&a, &b| {
                let wa = &workers[a];
                let wb = &workers[b];
                (&wa.ep_name, wa.id).cmp(&(&wb.ep_name, wb.id))
            });
            for (slot, idx) in idxs.into_iter().enumerate() {
                node_decode_slot.insert(workers[idx].id, slot);
            }
        }
        Self {
            home_tier_slot,
            node_decode_slot,
        }
    }
}

#[derive(Default)]
struct Load {
    // Dedicated decoders with ordinary seats, including locked servers.
    serving: u64,
    occupied: u64,
    physical_decodes: u64,
    protected_seats: u64,
    replicas: u32,
    borrowed: u32,
    active: u32,
    normal: u32,
    peak: u32,
    granted: u32,
    waiting: u32,
    upstream: u32,
    unbound: u32,
    normal_free: u32,
    room: Vec<(ReplicaId, u32)>,
    oldest_wait_ms: u64,
}

impl Load {
    fn can_remove(&self, cap: Capacity, group: &GroupConfig) -> bool {
        let seats = |normal: u32| normal.min(group.decode.return_batch.unwrap_or(u32::MAX));
        let rest = self
            .protected_seats
            .saturating_sub(u64::from(seats(cap.normal)));
        let required = self
            .physical_decodes
            .saturating_add(u64::from(self.arrivals()));
        self.serving >= u64::from(group.borrowing.min_replicas) + u64::from(cap.normal > 0)
            && self.waiting == 0
            && rest >= required
    }

    // A pending prompt represents one near-future admission, not the whole
    // prefill backlog. In particular it can wake a tier with no Decode worker.
    fn required(&self) -> u32 {
        self.active.saturating_add(self.arrivals())
    }
    fn arrivals(&self) -> u32 {
        self.waiting
            .saturating_add(self.unbound)
            .max(u32::from(self.upstream > 0))
    }
    fn deficit(&self) -> u32 {
        self.required().saturating_sub(self.normal)
    }
    fn should_prewarm(&self, normal: u32, group: &GroupConfig) -> bool {
        let trigger = group.borrowing.borrow_at_percent;
        trigger < 100
            && normal > 0
            && u64::from(self.required()) * 100 >= u64::from(normal) * u64::from(trigger)
    }
    fn expand(&self, delay_ms: u64, grants: &mut HashMap<ReplicaId, u32>) {
        // Once P admission is constrained by D, the D queue alone hides blocked
        // jobs. Include upstream demand only once normal D headroom is saturated.
        let incoming = self.waiting.saturating_add(self.unbound);
        if self.oldest_wait_ms < delay_ms || incoming < self.normal_free || self.room.is_empty() {
            return;
        }
        let total_demand = self
            .active
            .saturating_add(incoming)
            .saturating_add(self.upstream);
        if total_demand <= self.normal {
            return;
        }
        let extra = total_demand.saturating_sub(self.granted);
        if extra > 0 {
            let slots = keel_scheduling::allocation::proportional_slots(extra, &self.room);
            for (&(id, _), count) in self.room.iter().zip(slots) {
                *grants.get_mut(&id).expect("worker has a normal limit") += count;
            }
        }
    }
}

#[derive(Default)]
struct Pressure {
    tiers: HashMap<TierId, Load>,
    grants: HashMap<ReplicaId, u32>,
    drain_before_return: Option<ReplicaId>,
    prefill_replicas: u32,
    vision_replicas: u32,
    prefill_us: u64,
    inflight_us: u64,
    excess_us: u64,
    excess_text: bool,
    excess_vision: bool,
    vision: bool,
    text: bool,
}

impl Pressure {
    fn new(
        groups: &[GroupConfig],
        elastic: bool,
        pending: Option<ReplicaId>,
        workers: &[Worker],
        demand: &[Demand],
        capacities: &HashMap<ReplicaId, Capacity>,
    ) -> Self {
        let mut p = Self::default();
        for w in workers {
            if elastic && Some(w.id) == pending {
                continue;
            }
            if elastic && w.role.can_prefill() {
                let backlog = &w.prefill_backlog;
                p.inflight_us = p.inflight_us.saturating_add(backlog.total_us);
                p.excess_us = p.excess_us.saturating_add(backlog.excess_us);
                p.excess_text |= backlog.text;
                p.excess_vision |= backlog.vision;
            }
            if w.role.can_prefill()
                && !(w.manual && (w.limits.prefill == Some(0) || w.limits.prefill_pages == Some(0)))
            {
                p.prefill_replicas += 1;
                p.vision_replicas += u32::from(w.vision);
            }
            if !w.role.can_decode() {
                continue;
            }
            let Some(tier) = &w.tier else {
                continue;
            };
            let Some(&capacity) = capacities.get(&w.id) else {
                continue;
            };
            let s = p.tiers.entry(tier.clone()).or_default();
            let total_active = w.active_decodes.unwrap_or(w.active);
            if elastic {
                let charged = if w.role == ReplicaRole::Decode {
                    w.active.max(total_active)
                } else {
                    total_active
                };
                if w.role == ReplicaRole::Decode && capacity.normal > 0 {
                    s.serving += 1;
                    s.occupied += u64::from(charged);
                }
                s.physical_decodes += u64::from(charged);
                let ceiling = groups
                    .iter()
                    .find(|g| g.tier == tier.as_str())
                    .and_then(|g| g.decode.return_batch)
                    .unwrap_or(u32::MAX);
                s.protected_seats += u64::from(capacity.normal.min(ceiling));
            }
            let own_active = w.own_tier_active();
            s.active = s.active.saturating_add(own_active);
            s.borrowed += u32::from(w.tier != w.home_tier);
            s.replicas += u32::from(capacity.peak > 0);
            s.normal_free = s
                .normal_free
                .saturating_add(capacity.normal.saturating_sub(total_active));
            // Keep still-finishing other-tier sequences from inflating this tier's
            // base admission limit; the replica naturally waits until total active
            // sequences drop below `capacity.normal` (or expanded `queue_batch`).
            let limit = own_active.clamp(capacity.normal, capacity.peak);
            s.granted = s.granted.saturating_add(limit);
            if !w.manual {
                p.grants.insert(w.id, limit);
                if limit < capacity.peak {
                    s.room.push((w.id, capacity.peak - limit));
                }
            }
            s.normal = s.normal.saturating_add(capacity.normal);
            s.peak = s.peak.saturating_add(capacity.peak);
        }
        for d in demand {
            if !groups.iter().any(|g| g.tier == d.tier.as_str()) {
                continue;
            }
            let s = p.tiers.entry(d.tier.clone()).or_default();
            s.waiting = s.waiting.saturating_add(d.decode);
            s.upstream = s
                .upstream
                .saturating_add(d.downstream_prefills.unwrap_or(d.prefill));
            s.unbound = s.unbound.saturating_add(d.unbound_prefills);
            s.oldest_wait_ms = s.oldest_wait_ms.max(d.oldest_wait_ms);
        }
        // Count only transferable work that has a downstream path. A
        // saturated tier must neither trigger nor veto P scaling for peers.
        for d in demand {
            let routed = elastic && d.downstream_prefills.is_some();
            if routed
                || p.tiers
                    .get(&d.tier)
                    .is_some_and(|s| s.waiting == 0 && s.normal_free > s.unbound)
            {
                p.prefill_us = p.prefill_us.saturating_add(d.prefill_us);
                p.vision |= d.vision > 0;
                p.text |= d.prefill > d.vision;
            }
        }
        p
    }
}

/// Queued work is calibrated on the first producer. Compare candidate
/// service rates in those same units so moving a slow replica cannot claim
/// the throughput of a fast one.
#[derive(Default)]
struct PrefillRates {
    work: u128,
    total: u128,
}

impl PrefillRates {
    fn rate(worker: &Worker, cost: &CostConfig) -> u128 {
        let role = if worker.role.can_prefill() {
            worker.role
        } else {
            ReplicaRole::Prefill
        };
        crate::cost::service_rate(cost.resolve(worker.target(role).key).prefill_ns_per_token)
    }

    fn measure(workers: &[Worker], backlog_us: u64, cost: &CostConfig) -> Self {
        if backlog_us == 0 {
            return Self::default();
        }
        let mut rates = Self::default();
        for worker in workers.iter().filter(|w| w.role.can_prefill()) {
            let rate = Self::rate(worker, cost);
            if rates.work == 0 {
                rates.work = u128::from(backlog_us) * rate;
            }
            if worker.manual
                && (worker.limits.prefill == Some(0) || worker.limits.prefill_pages == Some(0))
            {
                continue;
            }
            rates.total += rate;
        }
        rates
    }

    fn queue_us(&self, rate: u128) -> u64 {
        u64::try_from(self.work.div_ceil(rate.max(1))).unwrap_or(u64::MAX)
    }

    fn gain(&self, worker: &Worker, cost: &CostConfig) -> u64 {
        self.queue_us(self.total)
            .saturating_sub(self.queue_us(self.total + Self::rate(worker, cost)))
    }

    fn loss(&self, worker: &Worker, cost: &CostConfig) -> u64 {
        self.queue_us(self.total.saturating_sub(Self::rate(worker, cost)))
            .saturating_sub(self.queue_us(self.total))
    }
}

pub(super) struct Proposal {
    pub cmd: AdminReplicaRoleReq,
    /// A failed or fully lent tier must be able to recover before the cooldown expires.
    pub missing: bool,
    pub reason: &'static str,
    pub delay_ms: u64,
}

#[derive(Default)]
pub(super) struct MoveClock {
    held: Option<(Proposal, Instant)>,
    last_move: Option<Instant>,
    issued: Option<(ReplicaId, u64)>,
}

impl MoveClock {
    pub(super) fn observe(&mut self, now: Instant, proposal: Option<Proposal>) -> Option<Proposal> {
        let Some(req) = proposal else {
            self.held = None;
            return None;
        };
        let start = match &self.held {
            Some((prior, start)) if prior.cmd == req.cmd && prior.reason == req.reason => *start,
            _ => now,
        };
        if req.missing
            || now.saturating_duration_since(start) >= Duration::from_millis(req.delay_ms)
        {
            self.held = None;
            self.last_move = Some(now);
            self.issued = Some((req.cmd.replica_id, req.cmd.expected_generation));
            Some(req)
        } else {
            self.held = Some((req, start));
            None
        }
    }

    pub(super) fn next_wakeup(&self, now: Instant, cooldown_ms: u64) -> Option<Instant> {
        if let Some((proposal, start)) = &self.held {
            return start.checked_add(Duration::from_millis(proposal.delay_ms));
        }
        self.last_move?
            .checked_add(Duration::from_millis(cooldown_ms))
            .filter(|at| *at > now)
    }

    pub(super) fn outcome(&mut self, at: Option<Instant>) {
        self.last_move = at;
        self.issued = None;
        self.held = None;
    }
}

/// A pending move occupies its lane until the router confirms the generation.
/// Cooling lanes still allow emergency recovery of a missing route.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Gate {
    Ready,
    Cooling,
    Pending,
}

#[derive(Default)]
pub(super) struct PendingMoves {
    pub tier: bool,
    pub pd: bool,
    pub pd_replica: Option<ReplicaId>,
    pub unavailable: Vec<Worker>,
    pub incoming_loans: Vec<TierId>,
}

/// Snapshot of barriers a role change would need to drain. These are
/// ranking signals only, never additional charges against Decode capacity.
#[derive(Clone, Copy, Default)]
pub(super) struct RoleDrain {
    pub holders: u32,
    pub reserved: u32,
    pub releasable: u32,
    pub longest_bound_rows: u32,
}

pub(super) struct MoveWindow {
    pub(super) drain: HashMap<ReplicaId, RoleDrain>,
    tier: Gate,
    pd: Gate,
    held: Option<(ReplicaId, u64)>,
    pd_replica: Option<ReplicaId>,
    unavailable: Vec<Worker>,
    incoming_loans: Vec<TierId>,
}

impl MoveWindow {
    fn drain_rank(&self, w: &Worker) -> (bool, u32, u32, u32, u32) {
        let d = self.drain.get(&w.id).copied().unwrap_or_default();
        let seats = w
            .active
            .max(w.active_decodes.unwrap_or(0))
            .max(d.holders)
            .max(d.reserved);
        // Rank release candidates behind an empty peer. Until the producer
        // confirms release they still count in every capacity and floor check.
        let releasable = d.releasable.min(d.reserved);
        (
            seats != 0,
            seats.saturating_sub(releasable),
            d.reserved - releasable,
            d.reserved,
            d.longest_bound_rows,
        )
    }

    fn permits(&self, tier: bool, missing: bool) -> bool {
        let gate = if tier { self.tier } else { self.pd };
        gate == Gate::Ready || (missing && gate == Gate::Cooling)
    }
}

#[derive(Default)]
pub(super) struct MoveClocks {
    tier: MoveClock,
    pd: MoveClock,
    last_tier: bool,
    pub(super) elastic: elastic::Pool,
}

impl MoveClocks {
    pub(super) fn reconcile_pending(&mut self, pending: Option<ReplicaId>) {
        if self.elastic.has_issued()
            && let Some((id, generation)) = self.pd.issued
            && Some(id) != pending
        {
            // Withdrawn nodes can disappear without a role callback.
            self.finish(id, generation, None);
        }
    }

    pub(super) fn reset_proposals(&mut self) {
        self.tier.held = None;
        self.pd.held = None;
        self.elastic.reset_samples();
    }

    pub(super) fn window(
        &self,
        now: Instant,
        cfg: &super::RebalanceConfig,
        pending: PendingMoves,
    ) -> MoveWindow {
        let gate = |clock: &MoveClock, pending, ms| {
            if pending {
                Gate::Pending
            } else if clock
                .last_move
                .is_some_and(|at| now.saturating_duration_since(at) < Duration::from_millis(ms))
            {
                Gate::Cooling
            } else {
                Gate::Ready
            }
        };
        MoveWindow {
            drain: HashMap::new(),
            tier: gate(
                &self.tier,
                pending.tier || (pending.pd && cfg.elastic_mode() != ElasticMode::Off),
                cfg.tier_cooldown_ms.unwrap_or(cfg.cooldown_ms),
            ),
            pd: gate(&self.pd, pending.pd || pending.tier, cfg.cooldown_ms),
            held: self
                .tier
                .held
                .as_ref()
                .or(self.pd.held.as_ref())
                .map(|(p, _)| (p.cmd.replica_id, p.cmd.expected_generation)),
            pd_replica: pending.pd_replica,
            unavailable: pending.unavailable,
            incoming_loans: pending.incoming_loans,
        }
    }

    pub(super) fn observe(
        &mut self,
        now: Instant,
        proposal: Option<Proposal>,
        workers: &[Worker],
    ) -> Option<Proposal> {
        let tier = proposal.as_ref().is_some_and(|p| {
            p.cmd.role == ReplicaRole::Decode
                && workers
                    .iter()
                    .any(|w| w.id == p.cmd.replica_id && w.role == ReplicaRole::Decode)
        });
        let result = if tier {
            self.pd.held = None;
            self.tier.observe(now, proposal)
        } else {
            self.tier.held = None;
            let committed = self.pd.last_move;
            let change = self.pd.observe(now, proposal);
            if self.elastic.has_issued() {
                // Only the ACK publishes capacity and starts cooldown.
                self.pd.last_move = committed;
            }
            change
        };
        if result.is_some() {
            self.last_tier = tier;
        }
        result
    }

    pub(super) fn finish(&mut self, id: ReplicaId, generation: u64, at: Option<Instant>) {
        if self.elastic.finish(id, generation, at) {
            self.pd.outcome(at.or(self.pd.last_move));
            return;
        }
        for clock in [&mut self.tier, &mut self.pd] {
            if clock.issued.is_some_and(|(rid, before)| {
                id == rid && before.checked_add(u64::from(at.is_some())) == Some(generation)
            }) {
                clock.outcome(at);
            }
        }
    }

    pub(super) fn next_wakeup(
        &self,
        now: Instant,
        cfg: &super::RebalanceConfig,
    ) -> Option<Instant> {
        self.tier
            .next_wakeup(now, cfg.tier_cooldown_ms.unwrap_or(cfg.cooldown_ms))
            .into_iter()
            .chain(self.pd.next_wakeup(now, cfg.cooldown_ms))
            .chain(self.elastic.wakeup)
            .min()
    }
}

pub struct QosPlanner {
    pub(super) planning: PlanningPolicy,
    pub(super) config: QosConfig,
    pub(super) cost: CostConfig,
    pub(super) cost_model: Option<SharedCostModel>,
    pub(super) media_units: crate::cost::MediaUnits,
    pub(super) clock: MoveClocks,
    pub(super) clocks: HashMap<super::live::PoolKey, MoveClocks>,
    pub(super) wakeup: Option<Instant>,
    pub(super) reasons: HashMap<ReplicaId, &'static str>,
    pub(super) targets: HashMap<ReplicaId, u32>,
}

impl QosPlanner {
    pub fn with_cost_model(self, model: SharedCostModel) -> Self {
        self.with_optional_cost_model(Some(model))
    }

    pub(crate) fn with_optional_cost_model(mut self, model: Option<SharedCostModel>) -> Self {
        self.cost_model = model;
        self
    }

    pub(super) fn estimator(&self) -> crate::cost::Estimator<'_> {
        self.cost.estimator(self.cost_model.as_deref())
    }

    pub fn with_media_units(mut self, work: crate::cost::MediaUnits) -> Self {
        self.media_units = work;
        self
    }

    pub fn new(model: String, config: QosConfig, cost: CostConfig) -> Self {
        Self::for_models(ModelScope::Only(model), config, cost)
    }

    pub fn with_capacity_model(mut self, model: impl CapacityModel + 'static) -> Self {
        self.planning.capacity = Some(Arc::new(model));
        self
    }

    pub fn with_rebalance_policy(mut self, policy: impl RebalancePolicy + 'static) -> Self {
        self.planning.rebalance = Some(Arc::new(policy));
        self
    }

    pub fn for_models(models: ModelScope, config: QosConfig, cost: CostConfig) -> Self {
        Self::with_planning(
            PlanningPolicy {
                models,
                ..Default::default()
            },
            config,
            cost,
        )
    }

    pub(crate) fn with_planning(
        planning: PlanningPolicy,
        config: QosConfig,
        cost: CostConfig,
    ) -> Self {
        Self {
            planning,
            config,
            cost,
            cost_model: None,
            media_units: crate::cost::media_tokens,
            clock: Default::default(),
            clocks: Default::default(),
            wakeup: None,
            reasons: Default::default(),
            targets: Default::default(),
        }
    }

    /// The planner enforces operator overrides and hardware limits for every
    /// estimator. A malformed peak cannot make the normal grant invalid.
    pub fn capacity(&self, worker: &Worker, group: &GroupConfig) -> Capacity {
        let physical = worker.physical_limit();
        if !worker.can_decode {
            return Capacity::default();
        }
        if worker.manual && self.config.rebalance.elastic_mode() == ElasticMode::Off {
            let n = worker.limits.decode.unwrap_or(physical).min(physical);
            return Capacity { normal: n, peak: n };
        }
        let cap = match &self.planning.capacity {
            Some(model) => model.estimate(worker, group, worker.decode_profile(&self.cost)),
            None => group.capacity(worker, &self.cost),
        };
        if worker.manual {
            let peak = worker.limits.decode.unwrap_or(physical).min(physical);
            return Capacity {
                normal: cap.normal.min(peak),
                peak,
            };
        }
        let normal = cap.normal.min(physical);
        Capacity {
            normal,
            peak: normal.max(cap.peak.min(physical)),
        }
    }

    pub(super) fn current_capacities(&self, workers: &[Worker]) -> HashMap<ReplicaId, Capacity> {
        workers
            .iter()
            .filter(|w| w.role.can_decode())
            .filter_map(|w| {
                let tier = w.tier.as_ref()?;
                let group = self.config.group(tier.as_str())?;
                Some((w.id, self.capacity(w, group)))
            })
            .collect()
    }

    /// Plan a single compatible domain. The caller owns the generation fence,
    /// drain, acknowledgments and subsequent snapshots. Mixed model inputs
    /// produce no actions. Give each simulated pool its own planner clock.
    pub fn project(&mut self, now: Instant, workers: &[Worker], demand: &[Demand]) -> ResourcePlan {
        if let Some(first) = workers.first()
            && (!first.model_id.is_empty() && !self.planning.models.contains(&first.model_id)
                || workers.iter().any(|w| w.model_id != first.model_id))
        {
            return ResourcePlan::default();
        }
        let capacities = self.current_capacities(workers);
        let mut clock = std::mem::take(&mut self.clock);
        if let Some((id, generation, at)) = clock.elastic.replay_outcome(workers) {
            clock.finish(id, generation, at);
        }
        let pending = clock.elastic.replay_pending();
        let window = clock.window(now, &self.config.rebalance, pending);
        let (mut plan, proposal) = self.project_domain(
            now,
            workers,
            demand,
            &capacities,
            window,
            &mut clock.elastic,
        );
        self.clock = clock;
        if let Some(change) = self.clock.observe(now, proposal, workers) {
            plan.actions.push(ResourceAction::ChangeRole(change.cmd));
        }
        self.wakeup = self.clock.next_wakeup(now, &self.config.rebalance);
        plan
    }

    /// Rebase the single-pool replay clock on the effective role transition.
    pub fn acknowledge_move(&mut self, applied_at: Option<Instant>) {
        if self.clock.elastic.has_issued() {
            if let Some(at) = applied_at {
                self.clock.elastic.replay_ack = Some(at);
            } else if let Some((id, generation)) = self.clock.pd.issued {
                self.clock.finish(id, generation, None);
            }
        } else if self.clock.last_tier && self.clock.tier.issued.is_some() {
            self.clock.tier.outcome(applied_at);
        } else if self.clock.pd.issued.is_some() {
            self.clock.pd.outcome(applied_at);
        }
    }

    pub(super) fn project_domain(
        &self,
        now: Instant,
        workers: &[Worker],
        demand: &[Demand],
        capacities: &HashMap<ReplicaId, Capacity>,
        window: MoveWindow,
        elastic: &mut elastic::Pool,
    ) -> (ResourcePlan, Option<Proposal>) {
        let mut plan = ResourcePlan::default();
        if self.config.groups.is_empty() {
            return (plan, None);
        }
        let active = self.config.rebalance.elastic_mode() != ElasticMode::Off;
        let managed = active || elastic.has_obligations();
        if managed {
            elastic.reconcile(
                workers,
                &window.unavailable,
                &self.config.rebalance.elastic.idle_decode_order,
                window.pd_replica,
                now,
            );
        }
        let mut pressure = Pressure::new(
            &self.config.groups,
            active,
            window.pd_replica,
            workers,
            demand,
            capacities,
        );
        for worker in &window.unavailable {
            if worker.tier != worker.home_tier
                && let Some(tier) = &worker.tier
            {
                pressure.tiers.entry(tier.clone()).or_default().borrowed += 1;
            }
        }
        for tier in &window.incoming_loans {
            pressure.tiers.entry(tier.clone()).or_default().borrowed += 1;
        }
        let pd_replica = window.pd_replica;
        let pd = if active {
            elastic.plan(self, now, workers, &pressure, capacities, &window)
        } else {
            None
        };
        let (proposal, preempting_tier) = if pd.is_some() {
            (pd, None)
        } else if self.config.rebalance.enabled {
            self.choose(workers, &mut pressure, capacities, window, managed)
        } else {
            (None, None)
        };
        for (tier, load) in &pressure.tiers {
            if let Some(g) = self.config.group(tier.as_str()) {
                let can_expand = if preempting_tier.as_ref() == Some(tier) {
                    // While a preemption move is available for this tier, hold
                    // `preempt_batch` unless an explicit `degrade_after_ms` escape
                    // hatch has elapsed.
                    g.decode.degrade_after_ms > 0
                } else {
                    true
                };
                if can_expand {
                    load.expand(g.decode.degrade_after_ms, &mut pressure.grants);
                }
            }
        }
        for w in workers {
            if w.manual || (managed && Some(w.id) == pd_replica) {
                continue;
            }
            let mut limits = AdmissionLimits::default();
            if w.role.can_prefill() {
                limits.prefill = self.config.max_active_prefills.map(|n| n.min(w.max_seqs));
                limits.prefill_pages = self.config.max_admitted_kv_pages;
            }
            limits.decode = if pressure.drain_before_return == Some(w.id) {
                Some(0)
            } else {
                pressure.grants.get(&w.id).copied()
            };
            if limits != w.limits {
                plan.actions.push(ResourceAction::SetLimits {
                    replica_id: w.id,
                    expected_generation: w.generation,
                    limits,
                });
            }
        }
        (plan, proposal)
    }

    fn command(&self, w: &Worker, tier: Option<TierId>) -> AdminReplicaRoleReq {
        let role = if tier.is_some() {
            ReplicaRole::Decode
        } else {
            ReplicaRole::Prefill
        };
        AdminReplicaRoleReq {
            replica_id: w.id,
            expected_generation: w.generation,
            role,
            tier,
            restart: role != w.role && self.config.rebalance.restart_on_pd_change,
        }
    }
}

impl QosPlanner {
    /// Lower ranks are preferred. Selectors choose candidates within hard donor limits.
    /// - When `group.borrowing.preempt_order` is non-empty, entries are scanned in order.
    /// - Otherwise, `group.borrowing.borrow_from` is expanded in order as tier-level selectors.
    /// - When both are empty, all strictly lower-priority tiers are expanded in ascending
    ///   priority order (lowest priority first), followed by Prefill donors if applicable.
    pub(super) fn preempt_rank(
        &self,
        group: &GroupConfig,
        w: &Worker,
        index: &ReplicaIndex,
    ) -> Option<usize> {
        if !group.borrowing.allow_borrow {
            return None;
        }
        let node_allowed = || {
            group.borrowing.overflow_nodes.is_empty()
                || group.borrowing.overflow_nodes.iter().any(|n| n == &w.node)
        };
        if !node_allowed() {
            return None;
        }
        if !group.borrowing.preempt_order.is_empty() {
            if w.role != ReplicaRole::Decode {
                return None;
            }
            for (rank, raw) in group.borrowing.preempt_order.iter().enumerate() {
                let Ok(selector) = PreemptSelector::parse(raw, &self.config) else {
                    continue;
                };
                let matched = match selector {
                    PreemptSelector::Tier(name) => {
                        w.home_role == ReplicaRole::Decode
                            && w.home_tier.as_ref().is_some_and(|t| t.as_str() == name)
                    }
                    PreemptSelector::TierSlot { tier, index: slot } => {
                        w.home_role == ReplicaRole::Decode
                            && w.home_tier.as_ref().is_some_and(|t| t.as_str() == tier)
                            && w.tier_slot
                                .or_else(|| index.home_tier_slot.get(&w.id).copied())
                                == Some(slot)
                    }
                    PreemptSelector::NodeSlot { node, index: slot } => {
                        w.home_role == ReplicaRole::Decode
                            && w.node == node
                            && w.node_slot
                                .or_else(|| index.node_decode_slot.get(&w.id).copied())
                                == Some(slot)
                    }
                    PreemptSelector::NodeEndpoint { node, ep_name } => {
                        w.home_role == ReplicaRole::Decode && w.node == node && w.ep_name == ep_name
                    }
                    PreemptSelector::Replica(id) => w.id == ReplicaId(id),
                };
                if matched {
                    return Some(rank);
                }
            }
            return None;
        }
        if !group.borrowing.borrow_from.is_empty() {
            if w.home_role != ReplicaRole::Decode {
                return None;
            }
            let tier_rank = w
                .home_tier
                .as_ref()
                .and_then(|t| {
                    group
                        .borrowing
                        .borrow_from
                        .iter()
                        .position(|name| name == t.as_str())
                })
                .or_else(|| {
                    w.tier.as_ref().and_then(|t| {
                        group
                            .borrowing
                            .borrow_from
                            .iter()
                            .position(|name| name == t.as_str())
                    })
                })?;
            return Some(tier_rank);
        }
        match w.role {
            ReplicaRole::Prefill => Some(usize::MAX - 1),
            ReplicaRole::Decode => {
                let mut lower: Vec<(i32, &str)> = self
                    .config
                    .groups
                    .iter()
                    .filter(|g| g.priority < group.priority)
                    .map(|g| (g.priority, g.tier.as_str()))
                    .collect();
                lower.sort_unstable();
                let key = w.home_tier.as_ref().or(w.tier.as_ref())?.as_str();
                let pos = lower.iter().position(|&(_, t)| t == key)?;
                Some(pos)
            }
            ReplicaRole::Hybrid => None,
        }
    }

    /// A role change requiring drain or restart pays for finishing work and cold
    /// startup. Same-engine Decode <-> Decode tier switches happen in place with
    /// zero drain and zero restart cost.
    fn move_cost(&self, w: &Worker, target: ReplicaRole) -> u64 {
        let in_place_decode = w.role == ReplicaRole::Decode && target == ReplicaRole::Decode;
        let current = w.target(w.role);
        let drain = if in_place_decode {
            0
        } else if w.role == ReplicaRole::Prefill && w.queued_tokens > 0 {
            self.estimator().prefill_work_us(PrefillWork {
                target: current,
                tokens: w.queued_tokens,
                media_units: 0,
                sharing_streams: 0,
                context_tokens: 0,
                late_rows: 0,
                draft_rows: 0,
            })
        } else if w.role.can_decode() && w.active > 0 {
            self.estimator().decode_step_us(DecodeWork {
                target: current,
                load: DecodeLoad {
                    tpot_us: w.tpot_us,
                    ..Default::default()
                },
                prompt_tokens: 0,
            })
        } else {
            0
        };
        let restart = if w.role != target && self.config.rebalance.restart_on_pd_change {
            w.restart_cost_us
        } else {
            0
        };
        self.config
            .rebalance
            .switch_cost_us
            .saturating_add(drain)
            .saturating_add(restart)
    }

    pub(super) fn can_swap_pd(&self, w: &Worker) -> bool {
        self.config.rebalance.pd_balance
            && (!self.config.rebalance.restart_on_pd_change || w.can_restart)
    }

    fn can_spare_p(&self, w: &Worker, p: &Pressure) -> bool {
        self.can_swap_pd(w)
            && w.can_decode
            && p.prefill_replicas > self.config.rebalance.min_prefill_replicas
            && (!w.vision || p.vision_replicas > 1)
    }

    /// Check whether a Decode worker can be spared without degrading its current
    /// tier (used for P scaling, proactive idle prewarm, and spare-capacity recall).
    fn spare_d_idle(
        &self,
        w: &Worker,
        p: &Pressure,
        capacities: &HashMap<ReplicaId, Capacity>,
    ) -> bool {
        let Some(tier) = w.tier.as_ref() else {
            return false;
        };
        let Some(group) = self.config.group(tier.as_str()) else {
            return false;
        };
        let Some(source) = p.tiers.get(tier) else {
            return false;
        };
        if source.replicas <= group.borrowing.min_replicas {
            return false;
        }
        let Some(cap) = capacities.get(&w.id) else {
            return false;
        };
        source.normal.saturating_sub(cap.normal) >= source.required()
    }

    /// Check whether `w` is under `group`'s hysteresis return threshold so removing
    /// `w` keeps remaining replicas safely below `return_batch` / `return_below_percent`.
    fn can_return_decode(
        &self,
        w: &Worker,
        workers: &[Worker],
        p: &Pressure,
        capacities: &HashMap<ReplicaId, Capacity>,
    ) -> bool {
        let Some(tier) = w.tier.as_ref() else {
            return false;
        };
        let Some(group) = self.config.group(tier.as_str()) else {
            return false;
        };
        let Some(load) = p.tiers.get(tier) else {
            return false;
        };
        let Some(capacity) = capacities.get(&w.id) else {
            return false;
        };
        if load.replicas <= group.borrowing.min_replicas
            && !(load.required() == 0 && w.tier != w.home_tier)
        {
            return false;
        }
        if w.home_role == ReplicaRole::Prefill && (!w.can_prefill || !self.can_swap_pd(w)) {
            return false;
        }
        let rest = load.normal.saturating_sub(capacity.normal);
        // An explicit return_batch can overlap the proactive borrow threshold.
        if w.home_role == ReplicaRole::Decode && load.should_prewarm(rest, group) {
            return false;
        }
        if let Some(rb) = group.decode.return_batch {
            let rest_return = workers
                .iter()
                .filter(|other| {
                    other.id != w.id && other.role.can_decode() && other.tier.as_ref() == Some(tier)
                })
                .filter_map(|other| capacities.get(&other.id))
                .map(|c| c.normal.min(rb))
                .fold(0u32, u32::saturating_add);
            load.required() <= rest_return
        } else {
            u64::from(load.required()) * 100
                <= u64::from(rest) * u64::from(group.borrowing.return_below_percent)
        }
    }

    /// When a higher-priority tier returns a preempted Decode replica, hand it
    /// directly to the highest-priority intermediate tier that currently needs
    /// preemption and lists this replica in its preemption candidates, rather
    /// than ping-ponging through `home_tier`.
    fn return_destination(
        &self,
        w: &Worker,
        serving: &GroupConfig,
        p: &Pressure,
        index: &ReplicaIndex,
        elastic: bool,
    ) -> Option<(Option<TierId>, &'static str)> {
        if w.home_role != ReplicaRole::Decode {
            return self
                .planning
                .priority(w, None)
                .map(|_| (None, "return_home"));
        }
        let home_tier = w.home_tier.as_ref()?;
        if elastic {
            return self
                .planning
                .priority(w, Some(home_tier))
                .map(|_| (Some(home_tier.clone()), "return_home"));
        }
        let home_group = self.config.group(home_tier.as_str());
        let home_priority = home_group.map_or(i32::MIN, |g| g.priority);
        let mut intermediate: Vec<_> = self
            .config
            .groups
            .iter()
            .filter(|g| g.priority < serving.priority && g.priority > home_priority)
            .collect();
        intermediate.sort_by_key(|g| Reverse(g.priority));
        for g in intermediate {
            let target = TierId::new(g.tier.clone());
            let Some(load) = p.tiers.get(&target) else {
                continue;
            };
            let need = load.deficit() > 0
                || (load.required() > 0 && load.replicas < g.borrowing.min_replicas);
            if !need
                || g.borrowing
                    .max_borrowed_replicas
                    .is_some_and(|n| load.borrowed >= n)
            {
                continue;
            }
            if self.preempt_rank(g, w, index).is_none() || !w.allows(Some(&target)) {
                continue;
            }
            if let Some(hg) = home_group {
                let home_replicas = p.tiers.get(home_tier).map_or(0, |l| l.replicas);
                if !hg.borrowing.allow_lend || home_replicas < hg.borrowing.min_replicas {
                    continue;
                }
            }
            if self.capacity(w, g).normal == 0 || self.planning.priority(w, Some(&target)).is_none()
            {
                continue;
            }
            return Some((Some(target), "preempt_handover"));
        }
        self.planning
            .priority(w, Some(home_tier))
            .map(|_| (Some(home_tier.clone()), "return_home"))
    }

    fn sustain(&self, worker: &Worker, to_decode: bool) -> u64 {
        let cfg = &self.config.rebalance;
        if worker.role == ReplicaRole::Decode && to_decode {
            cfg.tier_sustain_ms.unwrap_or(cfg.sustain_ms)
        } else {
            cfg.sustain_ms
        }
    }

    fn choose(
        &self,
        workers: &[Worker],
        p: &mut Pressure,
        capacities: &HashMap<ReplicaId, Capacity>,
        window: MoveWindow,
        elastic: bool,
    ) -> (Option<Proposal>, Option<TierId>) {
        let replica_index = ReplicaIndex::build(workers);
        let rates = PrefillRates::measure(workers, p.prefill_us, &self.cost);
        let mut targets: Vec<_> = self
            .config
            .groups
            .iter()
            .filter_map(|group| {
                let tier = TierId::new(group.tier.clone());
                let s = p.tiers.get(&tier)?;
                let missing = s.required() > 0 && s.replicas == 0;
                let early = s.should_prewarm(s.normal, group);
                let need = s.deficit() > 0
                    || (s.required() > 0 && s.replicas < group.borrowing.min_replicas);
                (early || need).then_some((group, tier, s, missing, !need))
            })
            .collect();
        // A borrower cannot prevent an owner with no route from getting its
        // worker back. All other claims follow the strict descending priority order.
        targets.sort_by_key(|(g, t, load, missing, early)| {
            (
                !*missing,
                *early,
                Reverse(g.priority),
                Reverse(load.oldest_wait_ms),
                t.clone(),
            )
        });
        let eligible = |w: &&Worker| {
            (!elastic || (w.role == ReplicaRole::Decode && w.home_role == ReplicaRole::Decode))
                && !w.locked
                && !w.manual
                && w.role != ReplicaRole::Hybrid
                && w.home_role != ReplicaRole::Hybrid
        };
        let mut claims = Vec::new();
        let mut choices = Vec::new();
        for (g, tier, load, missing, early) in targets {
            let mut candidates = Vec::new();
            for (index, w) in workers.iter().enumerate().filter(|(_, w)| eligible(w)) {
                if !window.permits(w.role == ReplicaRole::Decode, missing)
                    || !w.can_decode
                    || w.tier.as_ref() == Some(&tier)
                    || !w.allows(Some(&tier))
                {
                    continue;
                }
                let recall =
                    w.home_role == ReplicaRole::Decode && w.home_tier.as_ref() == Some(&tier);
                if elastic && !recall && w.tier != w.home_tier {
                    continue;
                }
                let order_rank = if recall {
                    0
                } else {
                    if g.borrowing
                        .max_borrowed_replicas
                        .is_some_and(|n| load.borrowed >= n)
                    {
                        continue;
                    }
                    let Some(sel) = self.preempt_rank(g, w, &replica_index) else {
                        continue;
                    };
                    sel
                };
                let needs_route = missing || load.replicas < g.borrowing.min_replicas;
                let mut move_cost = self.move_cost(w, ReplicaRole::Decode);
                let (preempt_busy, donor_priority) = match w.role {
                    ReplicaRole::Decode => {
                        let Some(donor_tier) = w.tier.as_ref() else {
                            continue;
                        };
                        let Some(donor) = self.config.group(donor_tier.as_str()) else {
                            continue;
                        };
                        let Some(donor_load) = p.tiers.get(donor_tier) else {
                            continue;
                        };
                        let spare = self.spare_d_idle(w, p, capacities);
                        if recall {
                            // A lower-priority owner with no Decode replicas left (e.g.
                            // min_replicas == 0) may emergency-recall its sole home replica.
                            // Otherwise, returning a replica from a higher-priority borrower
                            // goes through the hysteresis return path so `return_batch` /
                            // `return_below_percent`, `return_hold_ms`, reverse `preempt_order`,
                            // and intermediate-tier handover are always respected.
                            if !missing && g.priority <= donor.priority {
                                continue;
                            }
                            (!spare, donor.priority)
                        } else {
                            // Hard preemption requires strictly higher priority than the
                            // replica's current serving tier (works identically for Normal
                            // and already-Preempted replicas).
                            if g.priority <= donor.priority {
                                continue;
                            }
                            let home_allows_lend = w
                                .home_tier
                                .as_ref()
                                .and_then(|t| self.config.group(t.as_str()))
                                .is_none_or(|hg| hg.borrowing.allow_lend);
                            let floor = donor
                                .borrowing
                                .min_replicas
                                .max(u32::from(donor_load.required() > 0));
                            if !home_allows_lend
                                || !donor.borrowing.allow_lend
                                || donor_load.replicas <= floor
                            {
                                continue;
                            }
                            (!spare, donor.priority)
                        }
                    }
                    ReplicaRole::Prefill => {
                        if !self.can_spare_p(w, p) {
                            continue;
                        }
                        if !recall && (w.role != w.home_role || w.tier != w.home_tier) {
                            continue;
                        }
                        let queue_cost = rates.loss(w, &self.cost);
                        move_cost = move_cost.saturating_add(queue_cost);
                        (false, i32::MAX)
                    }
                    ReplicaRole::Hybrid => continue,
                };
                // Prewarming can use truly spare, idle Decode capacity only.
                if early && (preempt_busy || w.active != 0 || w.role != ReplicaRole::Decode) {
                    continue;
                }
                let benefit = w.affinity(Some(&tier));
                let loss = w.affinity(w.tier.as_ref());
                let capacity = self.capacity(w, g).normal;
                if capacity == 0 {
                    continue;
                }
                let Some(policy_priority) = self.planning.priority(w, Some(&tier)) else {
                    continue;
                };
                // P -> D role switches pay for drain, restart, and lost locality.
                // Same-engine Decode -> Decode preemption is in-place (zero drain/restart)
                // and must not be vetoed by lower-priority prefix locality.
                let is_pd_switch = w.role != ReplicaRole::Decode;
                if is_pd_switch && !needs_route && !recall {
                    let slots = load.deficit().max(u32::from(early)).min(capacity);
                    let gain = u64::from(slots)
                        .saturating_mul(self.estimator().decode_step_us(DecodeWork {
                            target: w.target(ReplicaRole::Decode),
                            load: DecodeLoad::default(),
                            prompt_tokens: 0,
                        }))
                        .saturating_mul(u64::from(self.cost.output_horizon))
                        .saturating_add(benefit);
                    let penalty = move_cost.saturating_add(loss);
                    if gain <= penalty {
                        continue;
                    }
                }
                let explicit_order = !g.borrowing.preempt_order.is_empty();
                let class = (
                    !recall,
                    order_rank,
                    if explicit_order { false } else { preempt_busy },
                    if explicit_order { false } else { w.active > 0 },
                    w.role == ReplicaRole::Prefill,
                    Reverse(capacity.min(load.deficit())),
                    Reverse(policy_priority),
                );
                let score = (
                    class,
                    donor_priority,
                    w.active,
                    move_cost.saturating_add(loss).saturating_sub(benefit),
                    Reverse(benefit),
                    Reverse(capacity),
                    w.id,
                );
                candidates.push((score, index));
            }
            candidates.sort_unstable_by_key(|&(score, _)| score);
            let Some(&((class, ..), _)) = candidates.first() else {
                continue;
            };
            // Other claimants may reroute this claim only within the same
            // service class. Never trade an explicit slot, recall, or idle loan
            // for a worse candidate.
            choices.push(
                candidates
                    .into_iter()
                    .take_while(|((c, ..), _)| *c == class)
                    .map(|(_, index)| index)
                    .collect::<Vec<_>>(),
            );
            let reason = if !class.0 {
                "recall"
            } else if missing {
                "failover"
            } else if early {
                "prewarm"
            } else if class.4 {
                "prefill_to_decode"
            } else if class.2 {
                "preemption"
            } else {
                "decode_overflow"
            };
            claims.push((tier, missing, early, reason));
        }
        // Match the first unit of demand across all competing tiers. Commit
        // one move, then recheck joint donor reserves on the next snapshot.
        if let Some((tier, missing, early, reason)) = claims.into_iter().next() {
            let matched = keel_scheduling::matching::match_claims(workers.len(), &choices);
            let w = &workers[matched[0].expect("first claim has eligible resources")];
            let preempting = (!early).then(|| tier.clone());
            return (
                Some(Proposal {
                    cmd: self.command(w, Some(tier)),
                    missing,
                    reason,
                    delay_ms: self.sustain(w, true),
                }),
                preempting,
            );
        }

        let restore_p = p.prefill_replicas < self.config.rebalance.min_prefill_replicas
            || (p.vision && p.vision_replicas == 0);
        let backlog = p.prefill_us > 0 && p.prefill_us >= self.config.rebalance.backlog_us;
        if !elastic
            && (restore_p || backlog)
            && window.permits(
                false,
                p.prefill_replicas == 0 || (p.vision && p.vision_replicas == 0),
            )
        {
            let candidate = workers
                .iter()
                .filter(eligible)
                .filter(|w| {
                    w.role == ReplicaRole::Decode
                        && w.can_prefill
                        && w.allows(None)
                        && self.can_swap_pd(w)
                })
                .filter(|w| !p.vision || (p.text && p.vision_replicas > 0) || w.vision)
                .filter(|w| {
                    w.home_role == ReplicaRole::Prefill
                        || (w.tier == w.home_tier
                            && w.tier
                                .as_ref()
                                .and_then(|t| self.config.group(t.as_str()))
                                .is_some_and(|g| g.borrowing.allow_lend))
                })
                .filter(|w| self.spare_d_idle(w, p, capacities))
                .filter(|w| {
                    restore_p || rates.gain(w, &self.cost) > self.move_cost(w, ReplicaRole::Prefill)
                })
                .filter_map(|w| self.planning.priority(w, None).map(|rank| (w, rank)))
                .min_by_key(|(w, rank)| {
                    (
                        w.home_role != ReplicaRole::Prefill,
                        Reverse(*rank),
                        self.move_cost(w, ReplicaRole::Prefill),
                        w.active,
                        Reverse(w.affinity(None)),
                        self.cost
                            .resolve(w.target(ReplicaRole::Prefill).key)
                            .prefill_ns_per_token,
                        w.id,
                    )
                });
            if let Some((w, _)) = candidate {
                return (
                    Some(Proposal {
                        cmd: self.command(w, None),
                        missing: p.prefill_replicas == 0 || (p.vision && p.vision_replicas == 0),
                        reason: if p.vision && p.vision_replicas == 0 {
                            "vision_recovery"
                        } else {
                            "prefill_capacity"
                        },
                        delay_ms: self.config.rebalance.sustain_ms,
                    }),
                    None,
                );
            }
        }

        // Retire a borrowed P only once removing it cannot immediately
        // trigger another scale-out under the same queue pressure.
        let keep_p = |w: &Worker| {
            restore_p
                || (backlog && rates.loss(w, &self.cost) > self.config.rebalance.switch_cost_us)
        };
        // Keep an eligible return within its policy rank while traffic shifts
        // between peers. Changing the command restarts its sustain clock.
        let held = |w: &Worker| window.held == Some((w.id, w.generation));
        let needs_drain = |w: &Worker, delay: u64| {
            w.home_role == ReplicaRole::Prefill
                && delay > 0
                && (w.active > 0 || w.active_decodes.unwrap_or(0) > 0)
        };
        let Some((donor, target, reason, delay)) = workers
            .iter()
            .filter(eligible)
            .filter(|w| w.home_role != w.role || w.home_tier != w.tier)
            .filter_map(|w| match w.role {
                ReplicaRole::Decode => {
                    if !self.can_return_decode(w, workers, p, capacities) {
                        return None;
                    }
                    let serving_tier = w.tier.as_ref()?;
                    let serving_group = self.config.group(serving_tier.as_str())?;
                    let (target, reason) =
                        self.return_destination(w, serving_group, p, &replica_index, elastic)?;
                    if !window.permits(target.is_some(), false) || !w.allows(target.as_ref()) {
                        return None;
                    }
                    let policy_priority = self.planning.priority(w, target.as_ref())?;
                    let order_rank = self
                        .preempt_rank(serving_group, w, &replica_index)
                        .unwrap_or(usize::MAX);
                    let delay = serving_group.borrowing.return_hold_ms;
                    Some((
                        (
                            Reverse(order_rank),
                            Reverse(policy_priority),
                            !held(w),
                            w.active,
                            w.affinity(w.tier.as_ref()),
                            w.id,
                        ),
                        w,
                        target,
                        reason,
                        delay,
                    ))
                }
                ReplicaRole::Prefill => {
                    if !window.permits(false, false)
                        || keep_p(w)
                        || !w.allows(w.home_tier.as_ref())
                        || !self.can_spare_p(w, p)
                    {
                        return None;
                    }
                    let policy_priority = self.planning.priority(w, w.home_tier.as_ref())?;
                    Some((
                        (
                            Reverse(usize::MAX),
                            Reverse(policy_priority),
                            !held(w),
                            w.active,
                            w.affinity(w.tier.as_ref()),
                            w.id,
                        ),
                        w,
                        w.home_tier.clone(),
                        "return_home",
                        0,
                    ))
                }
                ReplicaRole::Hybrid => None,
            })
            // A busy producer loan must not block a ready in-place tier return.
            .min_by_key(|(key, w, _, _, delay)| (needs_drain(w, *delay), *key))
            .map(|(_, donor, target, reason, delay)| (donor, target, reason, delay))
        else {
            return (None, None);
        };
        // Only an ordinary return to Prefill with a positive hold needs
        // an idle interval. Close this worker's admissions through the hold
        // and restore its grant on any sample that withdraws the return.
        if target.is_none() && delay > 0 {
            p.drain_before_return = Some(donor.id);
            if needs_drain(donor, delay) {
                return (None, None);
            }
        }
        (
            Some(Proposal {
                delay_ms: self.sustain(donor, target.is_some()).max(delay),
                cmd: self.command(donor, target),
                missing: false,
                reason,
            }),
            None,
        )
    }
}
