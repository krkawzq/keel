//! Virtual-clock execution of a single compatible, dedicated Prefill/Decode pool.
mod planning;
use planning::Planning;
mod queue;
mod worker;

use crate::{Arrivals, Metrics, Report, Request, Stream};
use keel_qos::{
    Demand, QosConfig, QosPlanner, RunningPool, Worker,
    cost::{CostConfig, Estimator, SharedCostModel},
};
use keel_router::{
    PrefillRequestDirective, ReplicaId, ReplicaRole, RouterConfig, TierId,
    policy::HandoffPressure,
    resource::{ActivePrefills, ResourceAction, ResourcePolicy},
    wire::AdminReplicaRoleReq,
};
use keel_scheduling::service::{ServiceLedger, ServiceRound};
use queue::Lane;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    time::{Duration, Instant},
};
use worker::Replica;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub qos: QosConfig,
    #[serde(default)]
    pub prefill: keel_scheduling::PrefillAssemblyConfig,
    #[serde(default)]
    pub cost: CostConfig,
    pub page_tokens: u32,
    pub batch_tokens: u32,
    pub max_seqs: u32,
    pub prefill_replicas: u32,
    pub decode_tiers: Vec<String>,
    #[serde(default)]
    pub decode_nodes: Vec<String>,
    pub tp: Option<u32>,
    pub pp: Option<u32>,
    pub dcp: Option<u32>,
    #[serde(default)]
    pub axes: BTreeMap<String, u32>,
    pub device: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub engine: String,
    #[serde(default)]
    pub spec_width: u16,
    #[serde(default)]
    pub adaptive_spec_widths: Vec<(usize, u16)>,
    pub duration_us: u64,
    /// Each queue has a separate timeout. Zero disables the stage timer.
    #[serde(default = "default_timeout_us")]
    pub queue_timeout_us: u64,
    pub streams: Vec<Stream>,
    pub max_prefill_queue_requests: Option<usize>,
    pub max_prefill_queue_bytes: Option<usize>,
    #[serde(default)]
    pub worker_profiles: Vec<WorkerProfile>,
}

/// Zero-based worker indices follow Prefill replicas then declared Decode tiers.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerProfile {
    pub replica: u32,
    pub tp: Option<u32>,
    pub pp: Option<u32>,
    pub dcp: Option<u32>,
    #[serde(default)]
    pub axes: BTreeMap<String, u32>,
    pub device: Option<String>,
    pub engine: Option<String>,
    pub node: Option<String>,
    pub max_seqs: Option<u32>,
    pub batch_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RoleChange {
    pub at_us: u64,
    pub replica: u32,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TierReport {
    #[serde(flatten)]
    pub metrics: Report,
    pub requests: usize,
    pub rejected: usize,
    pub expired_prefill: usize,
    pub expired_decode: usize,
    pub unfinished: usize,
    pub parked_handoff_peak: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SimulationReport {
    pub elapsed_us: u64,
    pub requests: usize,
    pub finished: usize,
    pub unfinished: usize,
    pub expired: usize,
    pub rejected: usize,
    pub queue_timeouts: BTreeMap<String, usize>,
    pub groups: BTreeMap<String, TierReport>,
    pub role_changes: Vec<RoleChange>,
    pub limit_changes: usize,
}

fn default_timeout_us() -> u64 {
    RouterConfig::default().queue_timeout.as_micros() as u64
}

impl Scenario {
    pub fn run(&self) -> Result<SimulationReport, String> {
        self.simulation()?.run()
    }

    pub fn simulation(&self) -> Result<Simulation<'_>, String> {
        self.qos.validate()?;
        self.prefill.validate()?;
        self.cost.validate()?;
        let names: Vec<_> = self.qos.groups.iter().map(|g| g.tier.as_str()).collect();
        let incoming = Arrivals::new(&names, &self.streams, self.page_tokens)?;
        if incoming.last_us() >= self.duration_us || incoming.len() > u32::MAX as usize {
            return Err("arrival outside horizon or request count exceeds planner range".into());
        }
        if self.prefill_replicas == 0
            || self.decode_tiers.is_empty()
            || self.max_seqs == 0
            || self.batch_tokens == 0
            || self.tp == Some(0)
        {
            return Err("need positive worker counts, TP width and budgets".into());
        }
        if self
            .decode_tiers
            .iter()
            .any(|t| !names.contains(&t.as_str()))
            || (!self.decode_nodes.is_empty() && self.decode_nodes.len() != self.decode_tiers.len())
        {
            return Err("invalid Decode tier or node list".into());
        }
        let model = self.model.as_deref().unwrap_or("simulation");
        if model.trim() != model || model.is_empty() {
            return Err("invalid model identity".into());
        }
        self.qos.validate_queue(&RouterConfig {
            queue_timeout: Duration::from_micros(self.queue_timeout_us),
            max_prefill_queue_requests: self
                .max_prefill_queue_requests
                .unwrap_or(u32::MAX as usize),
            max_prefill_queue_bytes: self.max_prefill_queue_bytes.unwrap_or(usize::MAX),
            max_pinned_queue_pages: u64::MAX,
            ..Default::default()
        })?;
        for stream in &self.streams {
            let pages = stream.prompt.div_ceil(self.page_tokens);
            let g = self.qos.group(&stream.tier).unwrap();
            if self.qos.max_admitted_kv_pages.is_some_and(|n| pages > n)
                || g.running.max_pages.is_some_and(|n| pages > n)
            {
                return Err(format!("prompt exceeds Prefill page budget for {}", g.tier));
            }
        }
        let total = self.prefill_replicas as usize + self.decode_tiers.len();
        if total > u32::MAX as usize {
            return Err("worker count exceeds replica ID space".into());
        }
        let mut workers = Vec::new();
        workers
            .try_reserve_exact(total)
            .map_err(|e| format!("invalid replica allocation: {e}"))?;
        for id in 0..total {
            let decode = id.checked_sub(self.prefill_replicas as usize);
            let tier = decode.map(|i| TierId::new(&self.decode_tiers[i]));
            let role = if tier.is_some() {
                ReplicaRole::Decode
            } else {
                ReplicaRole::Prefill
            };
            let mut w = Worker::new(ReplicaId(id as u32), role, tier, self.max_seqs);
            w.node = decode.map_or_else(
                || format!("p{id}"),
                |i| {
                    self.decode_nodes
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("d{i}"))
                },
            );
            w.model_id = model.into();
            w.engine.clone_from(&self.engine);
            w.device.clone_from(&self.device);
            w.parallelism = keel_router::Parallelism {
                tp: self.tp.unwrap_or(1),
                pp: self.pp.unwrap_or(1),
                dcp: self.dcp.unwrap_or(1),
                axes: self.axes.clone(),
            };
            w.parallelism.validate()?;
            w.max_batch_tokens = self.batch_tokens;
            w.spec_width = self.spec_width;
            w.adaptive_spec_widths
                .clone_from(&self.adaptive_spec_widths);
            workers.push(w);
        }
        let mut seen = HashSet::new();
        for o in &self.worker_profiles {
            let Some(w) = workers.get_mut(o.replica as usize) else {
                return Err("unknown worker profile ID".into());
            };
            if !seen.insert(o.replica) {
                return Err("duplicate worker profile ID".into());
            }
            if let Some(device) = &o.device {
                w.device = Some(device.clone());
            }
            if let Some(node) = &o.node {
                w.node.clone_from(node);
            }
            if let Some(engine) = &o.engine {
                w.engine.clone_from(engine);
            }
            w.max_batch_tokens = o.batch_tokens.unwrap_or(w.max_batch_tokens);
            w.max_seqs = o.max_seqs.unwrap_or(w.max_seqs);
            let p = &mut w.parallelism;
            p.tp = o.tp.unwrap_or(p.tp);
            p.pp = o.pp.unwrap_or(p.pp);
            p.dcp = o.dcp.unwrap_or(p.dcp);
            p.axes.extend(o.axes.clone());
            p.validate()?;
        }
        for w in &workers {
            if w.max_seqs == 0 || w.max_batch_tokens == 0 || w.node.trim().is_empty() {
                return Err("invalid worker profile".into());
            }
            keel_scheduling::validate_spec_widths(
                w.spec_width,
                &w.adaptive_spec_widths,
                w.max_batch_tokens,
            )?;
        }
        Ok(Simulation {
            s: self,
            workers,
            incoming,
            cost: None,
            planner: QosPlanner::new(model.to_owned(), self.qos.clone(), self.cost.clone()),
        })
    }
}

/// One run owns its planner, clocks and feedback. A scenario can be rerun with
/// alternative estimators without carrying policy state between experiments.
pub struct Simulation<'a> {
    s: &'a Scenario,
    workers: Vec<Worker>,
    incoming: Arrivals,
    planner: QosPlanner,
    cost: Option<SharedCostModel>,
}

fn decode_limit(w: &Worker) -> u32 {
    w.limits
        .decode
        .unwrap_or(w.max_seqs)
        .min(w.max_seqs)
        .min(w.max_batch_tokens)
}

struct Round<'a> {
    now: u64,
    scenario: &'a Scenario,
    windows: &'a mut [u32],
    remaining: usize,
    service: ServiceRound,
    region: keel_scheduling::regions::Region,
    ledger: &'a mut ServiceLedger,
    estimator: Estimator<'a>,
}

impl Simulation<'_> {
    pub fn with_cost_model(mut self, cost: SharedCostModel) -> Self {
        self.planner = self.planner.with_cost_model(cost.clone());
        self.cost = Some(cost);
        self
    }
    pub fn with_capacity_model(mut self, model: impl keel_qos::CapacityModel + 'static) -> Self {
        self.planner = self.planner.with_capacity_model(model);
        self
    }
    pub fn with_rebalance_policy(
        mut self,
        policy: impl keel_qos::RebalancePolicy + 'static,
    ) -> Self {
        self.planner = self.planner.with_rebalance_policy(policy);
        self
    }

    pub fn run(self) -> Result<SimulationReport, String> {
        let Self {
            s,
            mut workers,
            mut incoming,
            planner,
            cost,
        } = self;
        let count = incoming.len();
        let estimator = s.cost.estimator(cost.as_deref());
        let mut lanes: Vec<_> = s.qos.groups.iter().map(|g| Lane::new(s, g)).collect();
        let mut states: Vec<_> = workers.iter().map(|_| Replica::default()).collect();
        let mut ledger = ServiceLedger::new(s.qos.groups.iter().map(|g| g.prefill.share));
        let mut pressure = vec![HandoffPressure::default(); lanes.len()];
        let mut windows = vec![0; lanes.len()];
        let mut demand = vec![false; lanes.len()];
        let mut changes = vec![];
        let mut planning = Planning::new(planner);
        let mut now = incoming.next_us().unwrap();

        let tier_ids: BTreeMap<_, _> = lanes
            .iter()
            .enumerate()
            .map(|(i, l)| (l.demand.tier.clone(), i))
            .collect();
        loop {
            let mut changed = false;
            for (w, state) in workers.iter_mut().zip(&mut states) {
                if state.complete(now, w, &mut lanes) {
                    changes.push(RoleChange {
                        at_us: now,
                        replica: w.id.0,
                        role: w.role,
                        tier: w.tier.clone(),
                    });
                    changed = true;
                }
            }
            // Expiry releases the previous queue charge before arrivals at the same tick.
            for l in &mut lanes {
                l.expire(now, s.page_tokens);
            }
            while incoming.next_us() == Some(now) {
                let (req, n) = incoming.next_burst().unwrap();
                queue::enqueue(s, &mut lanes, req, n as usize);
            }
            planning.update(now, changed, s, &mut workers, &mut states, &mut lanes)?;
            pressure.fill(HandoffPressure::default());
            for (l, h) in lanes.iter().zip(&mut pressure) {
                h.queued = l.d.len() as u32;
                h.unbound_prefills = l.demand.unbound_prefills;
            }
            // Sample the handoff peak before dispatch. Charge the admission
            // window after dispatch so one-token completions free slots now.
            for (w, state) in workers.iter_mut().zip(&mut states) {
                let Some(tier) = &w.tier else { continue };
                let i = tier_ids[tier];
                let h = &mut pressure[i];
                if state.pending.is_none() {
                    let slots = decode_limit(w);
                    h.decoders += u32::from(slots > 0);
                    h.free_slots = h.free_slots.saturating_add(slots.saturating_sub(w.active));
                }
                if state.finish.is_none() {
                    state.decode(now, w, &mut lanes[i], s, estimator)?;
                }
            }
            for (i, l) in lanes.iter_mut().enumerate() {
                let mut h = pressure[i];
                l.peak_handoffs = l.peak_handoffs.max(h.queued.saturating_sub(h.free_slots));
                h.queued = l.d.len() as u32;
                h.free_slots = 0;
                pressure[i] = h;
            }
            for (w, state) in workers.iter().zip(&states) {
                if let Some(tier) = &w.tier
                    && state.pending.is_none()
                {
                    let h = &mut pressure[tier_ids[tier]];
                    h.free_slots = h
                        .free_slots
                        .saturating_add(decode_limit(w).saturating_sub(w.active));
                }
            }
            for (i, h) in pressure.iter().enumerate() {
                windows[i] = s.qos.groups[i].prefill_window(*h);
                demand[i] = windows[i] > 0 && lanes[i].p.len > 0;
            }
            if now == s.duration_us || lanes.iter().map(Lane::terminal).sum::<usize>() == count {
                break;
            }
            let mut next = planning.next.min(s.duration_us);
            let any_demand = demand.contains(&true);
            if workers.iter().zip(&states).any(|(w, st)| {
                w.role.can_prefill() && st.finish.is_none() && (w.active > 0 || any_demand)
            }) {
                let bound = workers
                    .iter()
                    .filter(|w| w.role.can_prefill())
                    .fold(0u64, |sum, w| {
                        let unit = w.profile(&s.cost).prefill_ns_per_token;
                        sum.saturating_add((2 * u64::from(w.max_batch_tokens)).saturating_mul(unit))
                    });
                let regions = keel_scheduling::regions::Regions::new(
                    s.qos.groups.iter().map(|g| g.prefill.share),
                );
                let producers = workers.iter().filter(|w| w.role.can_prefill()).count();
                let mut producer = 0;
                let share_barrier = s.qos.prefill_share_barrier;
                let inactive = (!share_barrier).then(|| vec![false; lanes.len()]);
                let mut round = Round {
                    region: Default::default(),
                    now,
                    scenario: s,
                    windows: &mut windows,
                    remaining: s.qos.selection.prefill_batch,
                    service: ledger.round(inactive.as_deref().unwrap_or(&demand), bound),
                    ledger: &mut ledger,
                    estimator,
                };
                for (w, state) in workers.iter_mut().zip(&mut states) {
                    if w.role.can_prefill() {
                        round.region = regions.worker(producer, producers);
                        producer += 1;
                    }
                    if w.role.can_prefill() && state.finish.is_none() {
                        if round.remaining == 0 && w.active == 0 && state.pending.is_none() {
                            next = next.min(now + 1);
                        }
                        state.prefill(w, &mut lanes, &mut round)?;
                    }
                }
            }
            if let Some(arrival) = incoming.next_us() {
                // At home with no outstanding work the next arrival is the
                // only event that can change a static pool.
                if !s.qos.rebalance.enabled
                    && lanes.iter().all(|l| l.oldest().is_none())
                    && states
                        .iter()
                        .all(|st| st.finish.is_none() && st.pending.is_none())
                {
                    next = arrival;
                    planning.next = arrival;
                } else {
                    next = next.min(arrival);
                }
            }
            for (lane, g) in lanes.iter().zip(&s.qos.groups) {
                if let Some(at) = lane.oldest() {
                    if let Some(deadline) = lane.deadline() {
                        next = next.min(deadline);
                    }
                    let trigger = at.saturating_add(g.decode.degrade_after_ms.saturating_mul(1000));
                    if trigger > now {
                        next = next.min(trigger);
                    }
                }
            }
            for state in &states {
                if let Some(t) = state.finish {
                    next = next.min(t);
                } else if state.pending.is_some() {
                    next = next.min(now + 1);
                }
            }
            if next <= now {
                return Err("virtual clock stalled".into());
            }
            now = next;
        }
        Ok(SimulationReport::collect(
            now,
            count,
            lanes,
            changes,
            planning.changes,
        ))
    }
}

impl SimulationReport {
    fn collect(
        now: u64,
        count: usize,
        lanes: Vec<Lane>,
        changes: Vec<RoleChange>,
        limit_changes: usize,
    ) -> Self {
        let mut report = SimulationReport {
            elapsed_us: now,
            requests: count,
            finished: 0,
            expired: 0,
            rejected: 0,
            unfinished: 0,
            groups: BTreeMap::new(),
            queue_timeouts: BTreeMap::new(),
            role_changes: changes,
            limit_changes,
        };
        for l in lanes {
            let unfinished = l.work_in - l.terminal();
            let expired = l.expired_p + l.expired_d;
            report.finished += l.done;
            report.expired += expired;
            report.rejected += l.rejected;
            report.unfinished += unfinished;
            report
                .queue_timeouts
                .insert(l.demand.tier.0.clone(), expired);
            report.groups.insert(
                l.demand.tier.0,
                TierReport {
                    requests: l.work_in,
                    metrics: l.metrics.report(l.done),
                    parked_handoff_peak: l.peak_handoffs,
                    rejected: l.rejected,
                    expired_prefill: l.expired_p,
                    expired_decode: l.expired_d,
                    unfinished,
                },
            );
        }
        report
    }
}
