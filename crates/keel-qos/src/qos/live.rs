//! Translate Router state to bounded locality probes and group-level work.
use super::planner::RoleDrain;
use super::{Capacity, Demand, ElasticMode, PrefillEligibility, QosPlanner, Worker};
use keel_engine_protocol::{Capabilities, ExecMode, ShardingSpec, VISION_BATCH_V1};
use keel_router::{
    CacheDomain, ClusterCache, PreprocessedJob, ReplicaId, ReplicaRole, ReplicaState, TierId,
    resource::{RemotePrefill, ResourcePlan, ResourcePolicy, ResourceView},
};
use std::{
    cmp::Reverse,
    collections::HashMap,
    time::{Duration, Instant},
};

// Sampling the heads of the queues keeps planning independent of the full
// sequence length. The exact prefix is still checked at request placement.
const AFFINITY_JOBS: usize = 16;
const AFFINITY_PAGES: usize = 128;

/// A role change must preserve every member's inbound and outbound routes.
/// One-way converters never imply interchangeability or clock sharing.
#[derive(Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub(super) struct PoolKey {
    model: String,
    domain: CacheDomain,
    vocab: u32,
    handoff: Option<u128>,
    layouts: Vec<KindLayout>,
    contract: Option<RouteIdentity>,
    /// A private local generator can spend only its own slots.
    isolated: Option<ReplicaId>,
}

/// Hold one immutable receipt rather than duplicating rank tables and
/// capture inventories in every policy clock. Hardware limits vary within a
/// pool, but a different continuation contract changes the set of lenders.
#[derive(Clone, Eq, serde::Serialize, serde::Deserialize)]
struct RouteIdentity {
    receipt: std::sync::Arc<keel_engine_protocol::Registration>,
    resident_pd: bool,
}

impl RouteIdentity {
    fn roles(&self) -> &[keel_engine_protocol::ExecutionRole] {
        use keel_engine_protocol::ExecutionRole::{Consume, Produce};
        // The active role is a projection of a symmetric resident contract.
        // ACKs and reservations must use the same clock through both projections.
        if self.resident_pd {
            &[Produce, Consume]
        } else {
            &self.receipt.roles
        }
    }
}

impl PartialEq for RouteIdentity {
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (&self.receipt, &other.receipt);
        self.roles() == other.roles()
            && (std::sync::Arc::ptr_eq(a, b)
                || (a.identity == b.identity
                    && a.generation == b.generation
                    && a.cache == b.cache
                    && a.movement == b.movement))
    }
}

impl std::hash::Hash for RouteIdentity {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.receipt.identity.weights_fingerprint.hash(h);
        self.receipt.identity.numerical_config.hash(h);
        self.roles().hash(h);
        self.receipt.movement.kind.hash(h);
        self.receipt.generation.rng_algo.hash(h);
    }
}

#[derive(Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct KindLayout {
    ranks: Vec<(u32, Vec<u64>)>,
    sharding: ShardingSpec,
    format: String,
    span: Option<(u64, u64)>,
    aligned: bool,
    reusable: bool,
    independent: bool,
}

impl PoolKey {
    fn of(rep: &ReplicaState) -> Self {
        let mut key = Self::from_caps(&rep.capabilities, &rep.domain);
        if let Some(receipt) = &rep.registration {
            if rep.role == ReplicaRole::Hybrid
                && !keel_scheduling::placement::registered_continuation(receipt, receipt)
            {
                key.isolated = Some(rep.id);
            }
            key.contract = Some(RouteIdentity {
                receipt: receipt.clone(),
                resident_pd: rep.role != ReplicaRole::Hybrid
                    && rep.capabilities.extensions["profile_activation"].is_object()
                    && matches!(
                        receipt.execution,
                        keel_engine_protocol::ExecutionSpec::Step(_)
                    ),
            });
        }
        key
    }

    fn from_caps(caps: &Capabilities, domain: &CacheDomain) -> Self {
        let layouts = caps
            .kv_kinds
            .iter()
            .map(|kind| {
                let mut ranks: Vec<_> = kind
                    .ranks
                    .iter()
                    .map(|r| (r.rank, r.parts.iter().map(|p| p.len).collect()))
                    .collect();
                ranks.sort_unstable_by_key(|r| r.0);
                KindLayout {
                    ranks,
                    sharding: caps.sharding(kind.id),
                    format: caps.cache_format(kind.id).to_owned(),
                    span: caps.span_spec(kind.id),
                    aligned: caps.aligned_payload(kind.id),
                    reusable: caps.reusable(kind.id),
                    independent: kind.schema.independent,
                }
            })
            .collect();
        Self {
            model: caps.model_id.clone(),
            domain: domain.clone(),
            vocab: caps.vocab_size,
            handoff: caps.handoff_tag(),
            contract: None,
            isolated: None,
            layouts,
        }
    }
}

struct PlanningPool<'a> {
    key: PoolKey,
    reps: Vec<&'a ReplicaState>,
    workers: Vec<Worker>,
    drain: HashMap<ReplicaId, RoleDrain>,
    capacities: HashMap<ReplicaId, Capacity>,
    demand: Vec<Demand>,
    headroom: Vec<u32>,
    decode_pages: Vec<u32>,
    standby_pages: Vec<u32>,
    base: &'a ReplicaState,
    prefill_pages: u32,
    vision_pages: u32,
    probes: usize,
}

impl Demand {
    fn has_decode_headroom(&self, free: u32) -> bool {
        self.decode == 0 && self.unbound_prefills < free
    }

    /// Test the seat before charging this arrival. Even overflow must protect
    /// the destination from losing a decoder and block further queued work.
    fn charge_unbound(&mut self, free: u32) -> bool {
        let eligible = self.has_decode_headroom(free);
        self.unbound_prefills = self.unbound_prefills.saturating_add(1);
        eligible
    }
}

impl PlanningPool<'_> {
    /// Charge each unplaced job once. Prefer a serving route and spread
    /// pending work over its spare slots before projecting any overload.
    fn rank(
        &self,
        job: &PreprocessedJob,
        group: usize,
    ) -> Option<(bool, u8, u32, Reverse<u32>, ReplicaId)> {
        let first = self.reps[0];
        if !job.compatible(first) {
            return None;
        }
        let pages = job
            .tokens
            .len()
            .div_ceil(first.domain.page_tokens.max(1) as usize);
        let capacity = if job.media_spans.is_empty() {
            self.prefill_pages
        } else {
            self.vision_pages
        };
        let load = &self.demand[group];
        let work = load
            .downstream_prefills
            .unwrap_or(load.prefill)
            .saturating_add(load.unbound_prefills)
            .saturating_add(load.decode);
        let free = self.headroom[group];
        // A queued failover may have a donor in only one of several
        // prefix-compatible pools. Keep its demand visible there.
        let route = if self.decode_pages[group] > 0 && pages <= self.decode_pages[group] as usize {
            0
        } else if self.standby_pages[group] > 0 && pages <= self.standby_pages[group] as usize {
            1
        } else {
            2
        };
        Some((
            capacity == 0 || pages > capacity as usize,
            route,
            work.saturating_sub(free),
            Reverse(free.saturating_sub(work)),
            first.id,
        ))
    }
}

/// The advertised edges are not transitive. Charge a pending transfer to
/// one compatible decoder pool, even when its producer has no local decoder.
/// The second result distinguishes a serving route from standby demand.
fn decode_pool(
    pools: &[PlanningPool<'_>],
    destinations: &[usize],
    job: &PreprocessedJob,
    group: usize,
) -> Option<(usize, bool)> {
    destinations
        .iter()
        .copied()
        .filter_map(|i| {
            pools[i]
                .rank(job, group)
                .map(|rank| (rank.1, rank.2, rank.3, i))
        })
        .min()
        .map(|(route, _, _, i)| (i, route == 0))
}

fn workspace_pages(cache: &ClusterCache, r: &ReplicaState) -> u32 {
    cache.workspace_capacity(r)
}

fn earlier(deadline: &mut Option<Instant>, wake: Option<Instant>) {
    if let Some(at) = wake {
        *deadline = Some(deadline.map_or(at, |previous| previous.min(at)));
    }
}

impl QosPlanner {
    fn snapshot(&self, view: &ResourceView<'_>, rep: &ReplicaState) -> Option<Worker> {
        let resource = view.replicas.get(&rep.id)?;
        let caps = &rep.capabilities;
        let mut w = Worker::new(rep.id, rep.role, rep.tier.clone(), caps.max_seqs);
        w.model_id = rep.model_id().to_owned();
        w.generation = rep.role_generation;
        w.max_batch_tokens = caps.max_batch_tokens;
        w.max_spec_tokens = caps.max_spec_tokens();
        w.queued_tokens = rep.effective_queued_tokens();
        w.restart_cost_us = caps
            .extensions
            .get("restart_cost_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            .saturating_mul(1000);
        w.node = view.cluster.node(rep.node_id)?.name.clone();
        w.ep_name = rep.ep_name.clone();
        w.limits = resource.limits;
        w.home_role = resource.base_role;
        w.home_tier = resource.base_tier.clone();
        w.role_locked = resource.role_locked;
        w.tier_locked = resource.tier_locked;
        w.preemptible = resource.preemptible;
        w.node_slot = Some(resource.node_slot);
        w.tier_slot = resource.tier_slot;
        // A hot P→D proposal gets a request-level vision compatibility
        // check at publication. Keep restart and hybrid placement pinned.
        w.locked = resource.locked
            || (rep.role.can_prefill()
                && view.inflight.has_vision(rep.id)
                && (rep.role != ReplicaRole::Prefill
                    || self.config.rebalance.restart_on_pd_change
                    || view.inflight.has_pinned_vision(rep.id)));
        w.manual = resource.manual;
        // A Hybrid request can be charged to both phases while using a single slot.
        w.active = rep.effective_seqs();
        w.active_decodes = Some(resource.active_decodes);
        w.draining_other_tier_decodes = resource.draining_other_tier_decodes(rep.tier.as_ref());
        w.context_tokens = rep.effective_kv_tokens();
        w.tpot_us = rep.load.tpot_us;
        w.effective_spec_width = rep.load.effective_spec_width;
        w.accept_rate_permille = rep.load.accept_rate_permille;
        w.can_prefill = caps.supports_mode(ExecMode::Prefill);
        w.can_decode = caps.supports_mode(ExecMode::Decode);
        if self.config.rebalance.elastic_mode() != ElasticMode::Off {
            if rep.role == ReplicaRole::Decode {
                w.active = w.active.max(resource.active_decodes);
                w.active_decodes = Some(w.active);
                w.can_prefill &= rep.free_handoff_slots > 0;
            }
            if caps.extensions["profile_activation"].is_object() {
                w.can_prefill = rep.role.can_prefill() || rep.free_handoff_slots > 0;
                w.can_decode = true;
            } else if let Some(reg) = &rep.registration {
                use keel_engine_protocol::ExecutionRole;
                if !rep.role.can_prefill() {
                    w.can_prefill &= reg.roles.contains(&ExecutionRole::Produce);
                }
                if !rep.role.can_decode() {
                    w.can_decode &= reg.roles.contains(&ExecutionRole::Consume);
                }
            }
        }
        w.can_restart = caps.has_feature("supervised_restart_v1");
        w.vision = caps.has_feature(VISION_BATCH_V1)
            || (rep.role == ReplicaRole::Decode
                && caps.extensions["profile_activation"]["vision"] == true);
        if self
            .planning
            .capacity
            .as_ref()
            .is_none_or(|m| m.uses_spec_schedule())
        {
            super::CalibratedCapacity::read_schedule(&mut w, caps);
        }
        let key = crate::cost::ProfileKey::from(rep);
        w.parallelism.clone_from(key.parallelism);
        w.engine = key.engine.to_owned();
        w.device = key.device.map(str::to_owned);
        Some(w)
    }

    fn sample_prefix(
        &self,
        cache: &ClusterCache,
        reps: &[&ReplicaState],
        workers: &mut [Worker],
        job: &PreprocessedJob,
        budget: &mut usize,
    ) {
        if *budget == 0 || job.page_keys.is_empty() {
            return;
        }
        *budget -= 1;
        let keys = &job.page_keys[..job.page_keys.len().min(AFFINITY_PAGES)];
        let hits = cache.workspace_prefixes(keys, reps);
        for ((rep, w), (_, pages)) in reps.iter().zip(workers.iter_mut()).zip(hits) {
            if pages > 0 {
                let avoided = w.affinity_us.entry(job.tier.clone()).or_default();
                *avoided = avoided.saturating_add(self.estimator().gather_us(rep, pages));
            }
        }
    }

    fn may_return_home(&self, w: &Worker, home: &TierId) -> bool {
        if !w.role.can_decode()
            && self.config.rebalance.elastic_mode() == ElasticMode::Off
            && self
                .clocks
                .values()
                .any(|c| c.elastic.status.loans.iter().any(|l| l.replica == w.id))
        {
            return false;
        }
        self.config.rebalance.enabled
            && !w.manual
            && !w.locked
            && w.allows(Some(home))
            && w.can_decode
            && w.home_role == keel_router::ReplicaRole::Decode
            && w.role != keel_router::ReplicaRole::Hybrid
            && (w.role.can_decode()
                || (self.can_swap_pd(w)
                    && self.config.rebalance.elastic_mode() != ElasticMode::Observe
                    && (self.config.rebalance.elastic_mode() == ElasticMode::Off
                        || !w.tier_locked)))
            && self.planning.priority(w, Some(home)).is_some()
            && self
                .config
                .group(home.as_str())
                .is_some_and(|g| self.capacity(w, g).normal > 0)
    }

    fn planning_pool<'a>(
        &self,
        key: PoolKey,
        mut reps: Vec<&'a ReplicaState>,
        view: &ResourceView<'_>,
    ) -> PlanningPool<'a> {
        reps.sort_by_key(|r| r.id);
        let workers: Vec<_> = reps
            .iter()
            .map(|r| self.snapshot(view, r).expect("registered planning worker"))
            .collect();
        let capacities = self.current_capacities(&workers);
        let mut headroom = vec![0u32; self.config.groups.len()];
        let mut decode_pages = vec![0; self.config.groups.len()];
        let mut standby_pages = vec![0; self.config.groups.len()];
        let base = reps
            .iter()
            .copied()
            .find(|r| r.role.can_prefill())
            .unwrap_or(reps[0]);
        let mut prefill_pages = 0;
        let mut vision_pages = 0;
        for (w, r) in workers.iter().zip(&reps) {
            let pages = workspace_pages(view.cache, r);
            if let Some(home) = &w.home_tier
                && w.tier.as_ref() != Some(home)
                && self.may_return_home(w, home)
                && let Some(i) = self
                    .config
                    .groups
                    .iter()
                    .position(|g| g.tier == home.as_str())
            {
                standby_pages[i] = pages.max(standby_pages[i]);
            }
            if w.role.can_prefill()
                && !(w.manual && (w.limits.prefill == Some(0) || w.limits.prefill_pages == Some(0)))
            {
                // Physical context capacity is independent of the incremental page quota.
                prefill_pages = prefill_pages.max(pages);
                if w.vision {
                    vision_pages = vision_pages.max(pages);
                }
            }
            if let Some(tier) = w.tier.as_ref().filter(|_| w.role.can_decode())
                && let Some(i) = self
                    .config
                    .groups
                    .iter()
                    .position(|g| g.tier == tier.as_str())
            {
                let cap = capacities[&w.id];
                if cap.peak > 0 {
                    decode_pages[i] = pages.max(decode_pages[i]);
                }
                headroom[i] = headroom[i].saturating_add(
                    cap.normal
                        .saturating_sub(w.active_decodes.unwrap_or(w.active)),
                );
            }
        }
        let demand = self
            .config
            .groups
            .iter()
            .map(|g| Demand {
                tier: TierId::new(g.tier.clone()),
                downstream_prefills: Some(0),
                ..Default::default()
            })
            .collect();
        PlanningPool {
            key,
            reps,
            workers,
            drain: HashMap::new(),
            capacities,
            demand,
            headroom,
            decode_pages,
            standby_pages,
            base,
            prefill_pages,
            vision_pages,
            probes: AFFINITY_JOBS,
        }
    }

    // Collect role ownership once per sample across all pools. The
    // producer of a bound prompt need not share the decoder's pool.
    fn sample_drains(
        view: &ResourceView<'_>,
        pools: &mut [PlanningPool<'_>],
        owners: &HashMap<ReplicaId, (usize, usize)>,
    ) {
        for pool in pools.iter_mut() {
            for r in &pool.reps {
                if r.reserved_seqs != 0 {
                    pool.drain.entry(r.id).or_default().reserved = r.reserved_seqs;
                }
            }
        }
        for (id, producer) in view.inflight.role_holds() {
            let Some(&(pool, _)) = owners.get(&id) else {
                continue;
            };
            let load = pools[pool].drain.entry(id).or_default();
            load.holders = load.holders.saturating_add(1);
            if let Some((source, lease)) = producer {
                load.releasable = load.releasable.saturating_add(1);
                let rows = view
                    .cluster
                    .replica(source)
                    .and_then(|p| p.prefill_work.get(&lease))
                    .map_or(u32::MAX, |work| work.remaining);
                load.longest_bound_rows = load.longest_bound_rows.max(rows);
            }
        }
    }

    fn charge_inflight_prefills(
        &self,
        view: &ResourceView<'_>,
        pools: &mut [PlanningPool<'_>],
        owners: &HashMap<ReplicaId, (usize, usize)>,
        groups: &HashMap<&str, usize>,
        destinations: &HashMap<ReplicaId, std::sync::Arc<[usize]>>,
    ) {
        let elastic = self.config.rebalance.elastic_mode() != ElasticMode::Off;
        let mut routes = HashMap::new();
        let charge = |active: RemotePrefill<'_>| {
            if active.bound && !elastic {
                return;
            }
            let job = active.job;
            // A parked import reserves a producer before it publishes progress.
            // It can prevent an idle loan but cannot run on another producer.
            if elastic
                && let Some(remaining) = active.importing_remaining
                && remaining > 0
                && let Some(&(owner, index)) = owners.get(&active.producer)
            {
                let pool = &mut pools[owner];
                let us = self.estimator().span_us(
                    pool.reps[index],
                    job.tokens.len() as u32,
                    remaining,
                    remaining,
                    0,
                );
                pool.workers[index]
                    .prefill_backlog
                    .record(us, PrefillEligibility::Blocked);
            }
            let Some(&i) = groups.get(job.tier.as_str()) else {
                return;
            };
            // A live binding already occupies its Decode seat.
            if !active.bound {
                let Some((pool, serving)) = destinations
                    .get(&active.producer)
                    .and_then(|d| decode_pool(pools, d, job, i))
                else {
                    return;
                };
                let destination = &mut pools[pool];
                let eligible = destination.demand[i].charge_unbound(destination.headroom[i]);
                if !serving || !eligible {
                    return;
                }
            }
            if elastic
                && active.importing_remaining.is_none()
                && owners.contains_key(&active.producer)
            {
                let kind = if job.media_spans.is_empty() {
                    PrefillEligibility::Text
                } else {
                    PrefillEligibility::Vision
                };
                routes.insert(active.lease, kind);
            }
        };
        if !elastic {
            view.inflight.remote_prefills().for_each(charge);
            return;
        }
        // A shared destination may have fewer seats than arrivals. Lease order
        // keeps the eligible subset stable across request table reshuffles.
        let mut prefills: Vec<_> = view.inflight.remote_prefills().collect();
        prefills.sort_unstable_by_key(|p| p.lease);
        prefills.into_iter().for_each(charge);
        for pool in pools.iter_mut() {
            for (rep, worker) in pool.reps.iter().zip(&mut pool.workers) {
                for (lease, work) in &rep.prefill_work {
                    if work.remaining == 0 {
                        continue;
                    }
                    // Remaining rows already include the submitted batch.
                    // Vision preparation and prefix restore are separate costs.
                    let us = self.estimator().span_us(
                        rep,
                        work.prompt,
                        work.remaining,
                        work.remaining,
                        0,
                    );
                    let eligibility = routes
                        .get(lease)
                        .filter(|_| !work.loading)
                        .copied()
                        .unwrap_or(PrefillEligibility::Blocked);
                    worker.prefill_backlog.record(us, eligibility);
                }
            }
        }
    }

    fn workload(
        &self,
        view: &ResourceView<'_>,
        pools: &mut [PlanningPool<'_>],
        owners: &HashMap<ReplicaId, (usize, usize)>,
    ) -> Option<Instant> {
        let groups: HashMap<_, _> = self
            .config
            .groups
            .iter()
            .enumerate()
            .map(|(i, g)| (g.tier.as_str(), i))
            .collect();
        if pools.len() > 1 && !view.prefill.is_empty() {
            for (id, tier) in self.standby_routes(view) {
                if let Some(&(index, _)) = owners.get(&id)
                    && let Some(&i) = groups.get(tier.as_str())
                    && let Some(replica) = view.cluster.replica(id)
                {
                    let pool = &mut pools[index];
                    pool.standby_pages[i] =
                        pool.standby_pages[i].max(workspace_pages(view.cache, replica));
                }
            }
        }
        // Only directed execution edges can spend downstream headroom.
        // Share the index across interchangeable producers, including those
        // with a one-way route to a decoder in a different layout pool.
        let targets = |producer: &ReplicaState| -> std::sync::Arc<[usize]> {
            pools
                .iter()
                .enumerate()
                .filter_map(|(j, d)| {
                    d.reps
                        .iter()
                        .any(|rep| rep.role.can_decode() && producer.execution_edge(rep))
                        .then_some(j)
                })
                .collect()
        };
        let mut destinations = HashMap::new();
        for p in pools.iter() {
            let routes = targets(p.base);
            for &producer in &p.reps {
                let routes = if producer.id == p.base.id || producer.same_handoff_class(p.base) {
                    routes.clone()
                } else {
                    targets(producer)
                };
                destinations.insert(producer.id, routes);
            }
        }
        for rep in view
            .cluster
            .all_replicas()
            .filter(|r| r.healthy && r.is_draining() && self.manages_model(r.model_id()))
        {
            destinations.insert(rep.id, targets(rep));
        }
        let mut next = None;
        let mut observe = |load: &mut Demand, i: usize, since: Instant, prior: Duration| {
            let age = view
                .now
                .saturating_duration_since(since)
                .saturating_add(prior);
            load.oldest_wait_ms = load
                .oldest_wait_ms
                .max(age.as_millis().min(u128::from(u64::MAX)) as u64);
            let delay = Duration::from_millis(self.config.groups[i].decode.degrade_after_ms);
            if age < delay {
                earlier(&mut next, view.now.checked_add(delay - age));
            }
        };
        // Parked work has no live allocation. Once an import acquires a
        // destination the normal lease accounting takes over.
        for (source, tier, prompt, since) in view.inflight.queued_resumes() {
            let Some(&i) = groups.get(tier.as_str()) else {
                continue;
            };
            let Some(r) = view.cluster.replica(source) else {
                continue;
            };
            let key = PoolKey::of(r);
            let Some(pool) = pools.iter_mut().find(|p| p.key == key) else {
                continue;
            };
            let load = &mut pool.demand[i];
            if let Some((tokens, remaining)) = prompt {
                load.prefill = load.prefill.saturating_add(1);
                load.unbound_prefills = load.unbound_prefills.saturating_add(1);
                load.prefill_us = load.prefill_us.saturating_add(
                    self.estimator()
                        .span_us(pool.base, tokens, remaining, remaining, 0),
                );
            } else {
                load.decode = load.decode.saturating_add(1);
            }
            observe(load, i, since, Duration::ZERO);
        }
        for tier in view.decode.tiers() {
            let Some(&i) = groups.get(tier.as_str()) else {
                continue;
            };
            for entry in view.decode.iter_tier(tier) {
                let producer = entry.handoff.prefill_replica;
                if self.config.rebalance.elastic_mode() != ElasticMode::Off
                    && entry.location != keel_router::HandoffLocation::OffloadedToHost
                    && let Some(&(pool, _)) = owners.get(&producer)
                {
                    let load = pools[pool].drain.entry(producer).or_default();
                    load.holders = load.holders.saturating_add(1);
                }
                let Some((pool, _)) = destinations
                    .get(&entry.handoff.prefill_replica)
                    .and_then(|d| decode_pool(pools, d, &entry.job, i))
                else {
                    continue;
                };
                let p = &mut pools[pool];
                let load = &mut p.demand[i];
                load.decode = load.decode.saturating_add(1);
                observe(
                    load,
                    i,
                    entry.enqueued_at,
                    view.decode.prior_wait(entry.job.req_id),
                );
                if self.config.rebalance.enabled {
                    self.sample_prefix(
                        view.cache,
                        &p.reps,
                        &mut p.workers,
                        &entry.job,
                        &mut p.probes,
                    );
                }
            }
        }
        self.charge_inflight_prefills(view, pools, owners, &groups, &destinations);
        for p in pools.iter_mut() {
            p.probes = AFFINITY_JOBS;
        }
        // Each prompt can only reach its own model's pools, even when
        // several models deliberately use identical cache and handoff tags.
        let mut by_model = HashMap::<&str, Vec<usize>>::new();
        for (idx, pool) in pools.iter().enumerate() {
            by_model.entry(pool.base.model_id()).or_default().push(idx);
        }
        for e in view.prefill.iter_fifo() {
            let Some(&i) = groups.get(e.job.tier.as_str()) else {
                continue;
            };
            let placed = view.inflight.vision_replica(e.job.req_id);
            let select = |j: usize, producer: ReplicaId| {
                let rank = pools[j].rank(&e.job, i)?;
                let routes = &destinations[&producer];
                let target = if routes.as_ref() == [j] {
                    Some(j)
                } else {
                    decode_pool(pools, routes, &e.job, i).map(|(pool, _)| pool)
                };
                let destination = target.unwrap_or(j);
                let downstream = if destination == j {
                    rank
                } else {
                    pools[destination].rank(&e.job, i)?
                };
                // Prefer a feasible route. A donor can still reopen a missing
                // tier when none of the live routes can serve it.
                let status = if target.is_some() { downstream.1 } else { 2 };
                Some((
                    (
                        rank.0,
                        status,
                        downstream.2,
                        downstream.3,
                        pools[j].demand[i].prefill,
                        rank.4,
                    ),
                    j,
                    destination,
                ))
            };
            let placement = match placed {
                Some(id) => owners.get(&id).and_then(|&(j, _)| select(j, id)),
                None => by_model
                    .get(e.job.model_id.as_str())
                    .into_iter()
                    .flatten()
                    .filter_map(|&j| select(j, pools[j].base.id))
                    .min(),
            };
            let Some((rank, pool, destination)) = placement else {
                continue;
            };
            let target = &mut pools[destination];
            let downstream = &mut target.demand[i];
            let headroom = downstream.has_decode_headroom(target.headroom[i]);
            let count = downstream.downstream_prefills.get_or_insert(0);
            *count = count.saturating_add(1);
            if destination != pool || self.config.rebalance.elastic_mode() != ElasticMode::Off {
                observe(
                    downstream,
                    i,
                    e.enqueued_at,
                    view.prefill.prior_wait(e.job.req_id),
                );
            }
            // Use the selected downstream pool even when the route crosses
            // layouts. A blocked prompt still counts in that pool's arrivals.
            if self.config.rebalance.elastic_mode() != ElasticMode::Off
                && (placed.is_some()
                    || rank.1 != 0
                    || !headroom
                    || !view.prefill.may_wait_for_prefill(e.job.req_id))
            {
                continue;
            }
            let p = &mut pools[pool];
            let load = &mut p.demand[i];
            load.prefill = load.prefill.saturating_add(1);
            if destination != pool || self.config.rebalance.elastic_mode() == ElasticMode::Off {
                observe(
                    load,
                    i,
                    e.enqueued_at,
                    view.prefill.prior_wait(e.job.req_id),
                );
            }
            // Work pinned by Vision cannot move to a newly added P replica.
            if placed.is_some() || !self.config.rebalance.enabled {
                continue;
            }
            let base = p.base;
            let patches = (self.media_units)((&e.job).into());
            load.vision = load
                .vision
                .saturating_add(u32::from(!e.job.media_spans.is_empty()));
            let hit = e.prefix_hit.usable_pages;
            let resume = view.cache.projected_resume(view.cluster, base, e, hit);
            let remaining = (e.job.tokens.len() as u64).saturating_sub(resume).max(1);
            load.prefill_us = load.prefill_us.saturating_add(self.estimator().span_us(
                base,
                e.job.tokens.len() as u32,
                remaining as u32,
                remaining as u32,
                patches,
            ));
            if hit > 0 {
                self.sample_prefix(view.cache, &p.reps, &mut p.workers, &e.job, &mut p.probes);
            }
        }
        next
    }
}

impl ResourcePolicy for QosPlanner {
    fn migration_export(&self, now: Instant) -> Result<Vec<u8>, String> {
        self.export_planner(now)
    }

    fn migration_import(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
        self.import_planner(data, now)
    }

    fn move_limits(&self) -> Option<keel_router::resource::MoveLimits> {
        (self.config.rebalance.elastic_mode() == ElasticMode::Enforce)
            .then(|| self.operator_move_limits())
    }

    fn operator_move_limits(&self) -> keel_router::resource::MoveLimits {
        let c = &self.config.rebalance.elastic;
        keel_router::resource::MoveLimits {
            pause: Duration::from_millis(c.max_pause_ms),
            requests: c.max_parked_requests,
            bytes: c.max_parked_bytes,
            progress: c.min_progress_between_moves,
        }
    }

    fn donor_floors(&self, tier: Option<&TierId>) -> (u32, u32) {
        (
            self.config.rebalance.min_prefill_replicas,
            tier.and_then(|t| self.config.group(t.as_str()))
                .map_or(0, |g| g.borrowing.min_replicas),
        )
    }

    fn tier_policy(&self) -> Option<keel_router::wire::fleet::TierPolicyStatus> {
        use keel_router::wire::fleet::{TierPolicyStatus, TierRule};
        let cfg = &self.config;
        let r = &cfg.rebalance;
        let groups = cfg
            .groups
            .iter()
            .map(|g| {
                let b = &g.borrowing;
                TierRule {
                    tier: g.tier.clone(),
                    priority: g.priority,
                    prefill_share: g.prefill.share,
                    max_requests: g.running.max_requests,
                    min_replicas: b.min_replicas,
                    allow_borrow: b.allow_borrow,
                    allow_lend: b.allow_lend,
                    accept_idle_prefill: b.accept_idle_prefill,
                    pd_lend_below_batch: g.decode.pd_lend_below_batch,
                    max_borrowed_replicas: b.max_borrowed_replicas,
                    preempt_order: b.preempt_order.clone(),
                    borrow_from: b.borrow_from.clone(),
                    overflow_nodes: b.overflow_nodes.clone(),
                    borrow_at_percent: b.borrow_at_percent,
                    return_below_percent: b.return_below_percent,
                    return_hold_ms: b.return_hold_ms,
                    preempt_batch: g.decode.preempt_batch,
                    queue_batch: g.decode.effective_queue_batch(),
                    return_batch: g.decode.return_batch,
                    degrade_after_ms: g.decode.degrade_after_ms,
                }
            })
            .collect();
        let mut pools = Vec::new();
        for clocks in self
            .clocks
            .values()
            .filter(|c| r.elastic_mode() != ElasticMode::Off || c.elastic.has_obligations())
        {
            pools.push(clocks.elastic.status.clone());
        }
        if let Some(status) = self.replay_elastic_status() {
            pools.push(status.clone());
        }
        pools.sort_by_key(|p| p.members.first().copied());
        Some(TierPolicyStatus {
            elastic: keel_router::wire::fleet::ElasticStatus {
                mode: r.elastic_mode().as_str().into(),
                idle_decode_order: r.elastic.idle_decode_order.clone(),
                protect_order: r.elastic.protect_order.clone(),
                pools,
            },
            enabled: r.enabled,
            pd_balance: r.pd_balance,
            min_prefill_replicas: r.min_prefill_replicas,
            tier_sustain_ms: r.tier_sustain_ms.unwrap_or(r.sustain_ms),
            tier_cooldown_ms: r.tier_cooldown_ms.unwrap_or(r.cooldown_ms),
            max_active_prefills: cfg.max_active_prefills,
            max_admitted_kv_pages: cfg.max_admitted_kv_pages,
            prefill_share_barrier: cfg.prefill_share_barrier,
            groups,
        })
    }

    fn validate_idle_decode_order(&self, next: &[String]) -> Result<(), String> {
        let order = &self.config.rebalance.elastic.idle_decode_order;
        for clocks in self.clocks.values().chain([&self.clock]) {
            let pool = &clocks.elastic;
            let occupied = pool.status.occupied_slots.keys().copied();
            for idx in occupied.chain(pool.reserved_slot()) {
                if order.get(idx) != next.get(idx) {
                    return Err(format!("elastic idle_decode_order slot {idx} is in use"));
                }
            }
        }
        Ok(())
    }

    fn validate_replacement(&self, next: &Self) -> Result<(), String> {
        if next.config.rebalance.elastic.enabled {
            next.config.validate()?;
        }
        self.validate_idle_decode_order(&next.config.rebalance.elastic.idle_decode_order)?;
        for clocks in self.clocks.values().chain([&self.clock]) {
            clocks.elastic.validate_groups(&next.config)?;
        }
        Ok(())
    }

    fn inherit_history(&mut self, previous: &mut Self) {
        self.clocks = std::mem::take(&mut previous.clocks);
        self.clock = std::mem::take(&mut previous.clock);
        for clocks in self.clocks.values_mut().chain([&mut self.clock]) {
            clocks.reset_proposals();
        }
    }

    fn manages_model(&self, model: &str) -> bool {
        self.planning.models.contains(model)
    }

    fn validate_manual_move(
        &self,
        view: &ResourceView<'_>,
        req: &keel_router::wire::AdminReplicaRoleReq,
    ) -> Result<(), String> {
        let rep = view
            .cluster
            .replica(req.replica_id)
            .ok_or("unknown replica")?;
        if !self.manages_model(rep.model_id()) || self.config.groups.is_empty() {
            return Ok(());
        }
        if let Some(tier) = &req.tier
            && self.config.group(tier.as_str()).is_none()
        {
            return Err("unknown target tier".into());
        }
        let elastic = self.config.rebalance.elastic_mode() != ElasticMode::Off
            || self
                .clocks
                .get(&PoolKey::of(rep))
                .is_some_and(|c| c.elastic.has_obligations());
        if elastic
            && let Some(base) = view.replicas.get(&rep.id)
            && (rep.role != base.base_role || rep.tier != base.base_tier)
            && (req.role != rep.role || req.tier != rep.tier)
            && (req.role != base.base_role || req.tier != base.base_tier)
        {
            return Err("return or adopt the current loan before changing placement".into());
        }
        if elastic
            && (req.role != rep.role || req.tier != rep.tier || req.restart)
            && view.cluster.all_replicas().any(|r| {
                r.pending_role
                    .is_some_and(|target| target != r.role || req.role != rep.role)
                    && PoolKey::of(r) == PoolKey::of(rep)
            })
        {
            return Err("P/D transition pending in this pool".into());
        }
        let loses_d = rep.role.can_decode() && (!req.role.can_decode() || req.tier != rep.tier);
        let loses_p = rep.role.can_prefill() && !req.role.can_prefill();
        if !loses_d && !loses_p {
            return Ok(());
        }
        // An accepted command reserves the source immediately. A target is never
        // counted before its ACK, even for two admin calls in one router turn.
        let pool = PoolKey::of(rep);
        let peers = view
            .cluster
            .all_replicas()
            .filter(|r| {
                r.id != rep.id
                    && r.healthy
                    && (!elastic || r.is_transfer_available())
                    && !r.is_draining()
                    && view.cluster.node(r.node_id).is_some_and(|n| {
                        n.healthy && n.lifecycle == keel_router::NodeLifecycle::Active
                    })
                    && r.same_handoff_class(rep)
                    && PoolKey::of(r) == pool
            })
            .filter_map(|r| self.snapshot(view, r));
        let group = rep
            .tier
            .as_ref()
            .and_then(|t| self.config.group(t.as_str()));
        let (mut p, mut d, mut vision) = (0u32, 0u32, false);
        let mut has_decode = false;
        for w in peers {
            if w.role.can_prefill()
                && w.limits.prefill != Some(0)
                && w.limits.prefill_pages != Some(0)
            {
                p += 1;
                vision |= w.vision;
            }
            if w.role.can_decode()
                && w.tier
                    .as_ref()
                    .and_then(|t| self.config.group(t.as_str()))
                    .is_some_and(|g| {
                        let cap = self.capacity(&w, g);
                        if elastic {
                            cap.normal > 0
                        } else {
                            cap.peak > 0
                        }
                    })
            {
                has_decode = true;
                d += u32::from(w.tier == rep.tier);
            }
        }
        if elastic && loses_d && !has_decode {
            return Err("move would remove the last serving decoder".into());
        }
        if loses_d && group.is_some_and(|g| d < g.borrowing.min_replicas) {
            return Err("move would violate donor min_replicas".into());
        }
        if loses_p
            && (p < self.config.rebalance.min_prefill_replicas
                || (rep.capabilities.has_feature(VISION_BATCH_V1) && !vision))
        {
            return Err("move would violate Prefill or Vision minimum".into());
        }
        Ok(())
    }

    fn permits_recall(&self, view: &ResourceView<'_>, replica: &ReplicaState) -> bool {
        self.snapshot(view, replica).is_some_and(|w| {
            w.home_tier
                .as_ref()
                .is_some_and(|home| self.may_return_home(&w, home))
        })
    }

    fn standby_routes(
        &self,
        view: &ResourceView<'_>,
    ) -> Vec<(keel_router::ReplicaId, keel_router::TierId)> {
        use keel_router::{ReplicaRole, TierId};
        let mut routes = Vec::new();
        if !self.config.rebalance.enabled
            || !self
                .config
                .groups
                .iter()
                .any(|g| g.borrowing.queue_on_failover)
        {
            return routes;
        }
        let available: Vec<_> = view
            .cluster
            .all_replicas()
            .filter(|r| {
                r.healthy
                    && (self.config.rebalance.elastic_mode() == ElasticMode::Off
                        || r.is_transfer_available())
                    && !r.is_draining()
                    && self.manages_model(r.model_id())
                    && view.cluster.node(r.node_id).is_some_and(|n| {
                        n.healthy && n.lifecycle == keel_router::NodeLifecycle::Active
                    })
            })
            .collect();
        let snapshots: Vec<_> = available
            .iter()
            .filter_map(|rep| Some((*rep, self.snapshot(view, rep)?)))
            .collect();
        // Live snapshots have slots assigned at registration.
        let replica_index = super::planner::ReplicaIndex::default();
        let usable: std::collections::HashSet<_> = snapshots
            .iter()
            .filter(|(r, _)| r.role.can_decode())
            .filter_map(|(_, w)| {
                let tier = self.config.group(w.tier.as_ref()?.as_str())?;
                (self.capacity(w, tier).peak > 0).then_some(w.id)
            })
            .collect();
        // Standby admission must respect the same donor protections as actual moves.
        for (rep, w) in snapshots
            .iter()
            .filter(|(r, _)| r.role == ReplicaRole::Decode)
        {
            let Some(tier) = &w.tier else { continue };
            if w.manual
                || w.locked
                || w.tier_locked
                || !w.preemptible
                || w.home_role != ReplicaRole::Decode
                || (self.config.rebalance.elastic_mode() != ElasticMode::Off
                    && w.home_tier != w.tier)
                || !w.can_decode
            {
                continue;
            }
            let Some(donor) = self.config.group(tier.as_str()) else {
                continue;
            };
            let home_allows_lend = w
                .home_tier
                .as_ref()
                .and_then(|t| self.config.group(t.as_str()))
                .is_none_or(|hg| hg.borrowing.allow_lend);
            if !home_allows_lend {
                continue;
            }
            let peer_count = available
                .iter()
                .filter(|p| {
                    p.same_handoff_class(rep)
                        && p.role.can_decode()
                        && p.tier == w.tier
                        && usable.contains(&p.id)
                })
                .count();
            for group in &self.config.groups {
                if !group.borrowing.queue_on_failover
                    || tier.as_str() == group.tier
                    || group.priority <= donor.priority
                {
                    continue;
                }
                if self.preempt_rank(group, w, &replica_index).is_none()
                    || !donor.borrowing.allow_lend
                    || peer_count <= donor.borrowing.min_replicas as usize
                {
                    continue;
                }
                let target = TierId::new(&group.tier);
                if self.planning.priority(w, Some(&target)).is_some()
                    && self.capacity(w, group).normal > 0
                {
                    routes.push((w.id, target));
                }
            }
        }
        routes
    }

    fn decode_target(&self, id: keel_router::ReplicaId) -> Option<u32> {
        self.targets.get(&id).copied()
    }

    fn role_reason(&self, id: keel_router::ReplicaId) -> Option<&'static str> {
        self.reasons.get(&id).copied()
    }

    fn role_outcome(&mut self, replica: &ReplicaState, applied_at: Option<Instant>) {
        if self.manages_model(replica.model_id())
            && let Some(clock) = self.clocks.get_mut(&PoolKey::of(replica))
        {
            clock.finish(replica.id, replica.role_generation, applied_at);
            if let Some(at) = applied_at
                && self.config.rebalance.elastic_mode() != ElasticMode::Observe
            {
                clock
                    .elastic
                    .returned_home(replica.id, replica.role, replica.tier.as_ref(), at);
            }
        }
    }

    fn wait_threshold(&self, tier: &TierId) -> Option<Duration> {
        let g = self.config.group(tier.as_str())?;
        if g.borrowing.queue_on_failover {
            return Some(Duration::ZERO);
        }
        (g.decode.degrade_after_ms > 0
            || g.decode.effective_queue_batch() > g.decode.preempt_batch
            || g.decode
                .profiles
                .iter()
                .any(|p| p.queue_batch.is_some_and(|peak| peak > p.preempt_batch)))
        .then(|| Duration::from_millis(g.decode.degrade_after_ms))
    }

    fn next_wakeup(&self) -> Option<Instant> {
        self.wakeup
    }

    fn plan(&mut self, view: &ResourceView<'_>) -> ResourcePlan {
        let mut out = ResourcePlan::default();
        if self.config.groups.is_empty() {
            return out;
        }
        let mut domains: HashMap<PoolKey, Vec<&ReplicaState>> = HashMap::new();
        let mut pending = HashMap::<PoolKey, super::planner::PendingMoves>::new();
        let active = self.config.rebalance.elastic_mode() != ElasticMode::Off;
        let retained = !active && self.clocks.values().any(|c| c.elastic.has_obligations());
        self.reasons.clear();
        self.targets.clear();
        for rep in view
            .cluster
            .all_replicas()
            .filter(|r| self.manages_model(r.model_id()))
        {
            let elastic = active
                || (retained
                    && self
                        .clocks
                        .get(&PoolKey::of(rep))
                        .is_some_and(|c| c.elastic.has_obligations()));
            if !elastic && !rep.healthy {
                continue;
            }
            if let Some(target) = rep.pending_role {
                let moves = pending.entry(PoolKey::of(rep)).or_default();
                if let Some(tier) = view.inflight.pending_tier(rep.id)
                    && view
                        .replicas
                        .get(&rep.id)
                        .is_some_and(|b| b.base_tier.as_ref() != Some(tier))
                {
                    moves.incoming_loans.push(tier.clone());
                }
                if rep.role == target && (elastic || target == ReplicaRole::Decode) {
                    moves.tier = true;
                } else {
                    moves.pd = true;
                    moves.pd_replica = Some(rep.id);
                }
            }
            if !rep.is_draining()
                && (!elastic || rep.is_transfer_available())
                && view.replicas.contains_key(&rep.id)
                && view
                    .cluster
                    .node(rep.node_id)
                    .is_some_and(|n| n.healthy && n.lifecycle == keel_router::NodeLifecycle::Active)
            {
                domains.entry(PoolKey::of(rep)).or_default().push(rep);
            } else if elastic && let Some(w) = self.snapshot(view, rep) {
                // Draining or fenced capacity cannot serve traffic, but its
                // registration still owns any acknowledged loan.
                pending
                    .entry(PoolKey::of(rep))
                    .or_default()
                    .unavailable
                    .push(w);
            }
        }
        self.clocks
            .retain(|key, _| domains.contains_key(key) || pending.contains_key(key));
        for (key, clocks) in &mut self.clocks {
            let moves = pending.get(key);
            let id = moves.and_then(|m| m.pd_replica);
            clocks.reconcile_pending(id);
            if !domains.contains_key(key) {
                clocks.reset_proposals();
                if let Some(m) = moves
                    && (active || clocks.elastic.has_obligations())
                {
                    clocks.elastic.reconcile(
                        &[],
                        &m.unavailable,
                        &self.config.rebalance.elastic.idle_decode_order,
                        id,
                        view.now,
                    );
                }
            }
        }
        let mut pools: Vec<_> = domains
            .into_iter()
            .map(|(k, reps)| self.planning_pool(k, reps, view))
            .collect();
        pools.sort_by_key(|pool| pool.reps[0].id);
        let mut owners = HashMap::new();
        for (i, p) in pools.iter().enumerate() {
            for (index, rep) in p.reps.iter().enumerate() {
                owners.insert(rep.id, (i, index));
            }
        }
        if active {
            Self::sample_drains(view, &mut pools, &owners);
        }
        self.wakeup = self.workload(view, &mut pools, &owners);
        for PlanningPool {
            key,
            workers,
            drain,
            capacities,
            demand,
            ..
        } in pools
        {
            let mut clocks = self.clocks.remove(&key).unwrap_or_default();
            let mut window = clocks.window(
                view.now,
                &self.config.rebalance,
                pending.remove(&key).unwrap_or_default(),
            );
            window.drain = drain;
            let (plan, next) = self.project_domain(
                view.now,
                &workers,
                &demand,
                &capacities,
                window,
                &mut clocks.elastic,
            );
            for worker in &workers {
                if worker.role.can_decode()
                    && !worker.manual
                    && let Some(cap) = capacities.get(&worker.id)
                {
                    self.targets.insert(worker.id, cap.normal);
                }
            }
            if let Some(change) = clocks.observe(view.now, next, &workers) {
                if keel_observability::enabled() {
                    for d in demand.iter().take(64) {
                        keel_observability::Event::new("qos", "qos.rebalance")
                            .label("stage", "demand")
                            .text("tier", d.tier.as_str())
                            .num("replica", change.cmd.replica_id.0.into())
                            .num("prefill_queued", d.prefill.into())
                            .num("decode_queued", d.decode.into())
                            .num("oldest_wait_ms", d.oldest_wait_ms)
                            .num("unbound_prefills", d.unbound_prefills.into())
                            .label("reason", change.reason)
                            .emit();
                    }
                    for w in workers.iter().take(64) {
                        keel_observability::Event::new("qos", "qos.rebalance_candidate")
                            .num("replica", w.id.0.into())
                            .flag("selected", w.id == change.cmd.replica_id)
                            .text("tier", w.tier.as_ref().map_or("", TierId::as_str))
                            .num("generation", w.generation)
                            .flag("locked", w.locked || w.tier_locked)
                            .flag("preemptible", w.preemptible)
                            .num("capacity", w.max_seqs.into())
                            .num("active", w.active.into())
                            .num(
                                "reserved_seqs",
                                view.cluster
                                    .replica(w.id)
                                    .map_or(0, |r| r.reserved_seqs.into()),
                            )
                            .num("draining", w.draining_other_tier_decodes.into())
                            .emit();
                    }
                }
                self.reasons.insert(change.cmd.replica_id, change.reason);
                out.actions
                    .push(keel_router::resource::ResourceAction::ChangeRole(
                        change.cmd,
                    ));
            }
            earlier(
                &mut self.wakeup,
                clocks.next_wakeup(view.now, &self.config.rebalance),
            );
            self.clocks.insert(key, clocks);
            out.actions.extend(plan.actions);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbound_arrivals_keep_their_own_seats_but_protect_all_demand() {
        for (free, arrivals, waiting, expected) in [
            (50, 61, 0, 50),
            (20, 20, 0, 20),
            (0, 20, 0, 0),
            (50, 20, 1, 0),
            (50, 20, 0, 20),
        ] {
            let mut load = Demand {
                decode: waiting,
                ..Default::default()
            };
            let eligible = (0..arrivals).filter(|_| load.charge_unbound(free)).count();
            assert_eq!(eligible, expected);
            assert_eq!(load.unbound_prefills, arrivals);
            assert_eq!(
                load.has_decode_headroom(free),
                waiting == 0 && arrivals < free
            );
        }
    }

    fn receipt() -> keel_engine_protocol::Registration {
        use keel_engine_protocol::{ExecutionRole, Registration, SessionId};
        let offer = keel_engine_mock::MockConfig::default().offer(SessionId([1; 16]));
        Registration {
            identity: offer.identity,
            execution: offer.execution_options[0].clone(),
            roles: vec![ExecutionRole::Produce],
            cache: offer.cache_options[0].clone(),
            backing: offer.backing_options[0].ownership,
            movement: offer.movement_options[0].clone(),
            generation: offer.generation,
            aux: offer.aux,
            limits: offer.limits,
            kv_kinds: offer.kv_kinds,
            captured_shapes: None,
        }
    }

    #[test]
    fn migration_restores_registered_pool_identity_and_targets() {
        let caps = keel_engine_mock::MockConfig::default().capabilities();
        let mut key = PoolKey::from_caps(&caps, &CacheDomain::of(&caps));
        key.handoff = Some(u128::MAX);
        key.contract = Some(RouteIdentity {
            receipt: receipt().into(),
            resident_pd: true,
        });
        let make = || {
            QosPlanner::new(
                caps.model_id.clone(),
                Default::default(),
                Default::default(),
            )
        };
        let mut source = make();
        let id = ReplicaId(9);
        source.reasons.insert(id, "pressure_recall");
        source.targets.insert(id, 7);
        source.clocks.insert(key.clone(), Default::default());
        let start = Instant::now();
        let data = source.migration_export(start).unwrap();
        let mut target = make();
        let now = start + Duration::from_secs(7);
        target.migration_import(&data, now).unwrap();
        assert_eq!(target.migration_export(now).unwrap(), data);
        assert!(target.clocks.contains_key(&key));
        assert_eq!(target.decode_target(id), Some(7));
        assert_eq!(target.role_reason(id), Some("pressure_recall"));
        source.reasons.insert(id, "unknown");
        let bad = source.migration_export(start).unwrap();
        assert!(target.migration_import(&bad, now).is_err());
        assert_eq!(target.migration_export(now).unwrap(), data);
    }

    #[test]
    fn resident_role_receipts_keep_the_same_loan_clock() {
        use keel_engine_protocol::{ExecutionRole, Registration};
        let mut reg = receipt();
        let key = |r: &Registration, resident_pd| RouteIdentity {
            receipt: std::sync::Arc::new(r.clone()),
            resident_pd,
        };
        let clocks = HashMap::from([(key(&reg, true), 7)]);
        reg.roles = vec![ExecutionRole::Consume];
        assert_eq!(clocks.get(&key(&reg, true)), Some(&7));
        assert!(!clocks.contains_key(&key(&reg, false)));
        reg.generation.exact_resume = !reg.generation.exact_resume;
        assert!(!clocks.contains_key(&key(&reg, true)));
    }

    #[test]
    fn scheduling_pools_separate_incompatible_frontier_semantics() {
        let mut caps = keel_engine_mock::MockConfig {
            has_boundary: false,
            has_handoff: true,
            ..Default::default()
        }
        .capabilities();
        caps.kv_kinds[1].schema.format = "state".into();
        let domain = CacheDomain::of(&caps);
        let original = PoolKey::from_caps(&caps, &domain);
        for reusable in [false, true] {
            let mut other = caps.clone();
            let schema = &mut other.kv_kinds[1].schema;
            if reusable {
                schema.reusable = !schema.reusable;
            } else {
                schema.independent = !schema.independent;
            }
            assert!(caps.shares_prefix_domain(&other));
            assert!(!caps.handoff_compatible(&other));
            assert!(original != PoolKey::from_caps(&other, &domain));
        }
    }
}
