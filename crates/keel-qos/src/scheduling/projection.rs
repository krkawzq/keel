//! Disposable resources for one batch of proposals. Actual downstream leases
//! remain the router's responsibility at lead selection and handoff.
use super::{PrefillResources, PrefillSchedView, QosPolicy, QueuedPrefillView};
use keel_router::{
    CacheDomain, PageKey, PrefillPolicy, ReplicaId, ReplicaRole, ReplicaState, TierId,
};
use std::{cmp::Reverse, collections::HashMap};

use crate::qos::{ActiveQuota, RunningPool};
use keel_router::resource::ActivePrefills;

struct Running {
    groups: HashMap<String, usize>,
    pools: Vec<RunningPool>,
}

impl Running {
    fn new(
        view: &PrefillSchedView<'_>,
        resources: &PrefillResources<'_>,
        policy: &QosPolicy,
    ) -> Option<Self> {
        let groups = &policy.qos.as_ref()?.config.groups;
        if groups.iter().all(|g| g.running == ActiveQuota::default()) {
            return None;
        }
        let indices: HashMap<_, _> = groups
            .iter()
            .enumerate()
            .map(|(i, g)| (g.tier.clone(), i))
            .collect();
        let lend = groups
            .iter()
            .any(|g| g.running.lend_idle_max_pages.is_some());
        // Include pending Vision and jobs deferred for this sweep. Index
        // demand once per pool so lending never scans the queue per worker.
        let mut demand = HashMap::new();
        if lend {
            for e in resources.queue.iter_fifo() {
                if let Some(&id) = indices.get(e.job.tier.as_str())
                    && groups[id].running.lend_idle_max_pages.is_some()
                {
                    demand
                        .entry((e.job.model_id.as_str(), e.job.cache_domain.as_ref()))
                        .or_insert_with(|| vec![false; groups.len()])[id] = true;
                }
            }
        }
        let pools = view
            .replicas
            .iter()
            .map(|r| {
                let b = resources.replicas.get(&r.id);
                let exact = demand.get(&(r.model_id(), Some(&r.domain)));
                let any = demand.get(&(r.model_id(), None));
                let limits = b.map(|b| b.limits).unwrap_or_default();
                let slots = r.capabilities.max_seqs.saturating_sub(r.effective_seqs());
                // A per-prompt context limit must not cap the sum across active prompts.
                let pages = resources.cache.workspace_page_budget(r);
                let free = ActivePrefills {
                    requests: slots.min(
                        limits
                            .prefill
                            .unwrap_or(u32::MAX)
                            .saturating_sub(b.map_or(0, |b| b.active_prefills)),
                    ),
                    pages: pages
                        .min(limits.prefill_pages.unwrap_or(u32::MAX))
                        .saturating_sub(b.map_or(0, |b| b.active_prefill_pages)),
                };
                RunningPool::new(
                    free,
                    groups.iter().enumerate().map(|(i, g)| {
                        let used = b
                            .and_then(|b| b.active_by_group.get(&(i as u32 + 1)))
                            .copied()
                            .unwrap_or_default();
                        (
                            g.running,
                            used,
                            exact.is_some_and(|v| v[i]) || any.is_some_and(|v| v[i]),
                        )
                    }),
                )
            })
            .collect();
        Some(Self {
            groups: indices,
            pools,
        })
    }
}

use super::work::Backlog;

struct Projected {
    pool: ReplicaId,
    capacity: u32,
    seqs: u32,
    free: u32,
    backlog_work: Backlog,
    new_prefill_us: u64,
    extra_step_us: u64,
    vision: usize,
    prefill_slots: u32,
    prefill_pages: u32,
    workspace: u32,
    growth_debt: u32,
    hold: Option<PageHold>,
    decode_slots: u32,
    guest_slots: u32,
    backlog: u32,
}

impl Projected {
    fn ready(&self, r: &ReplicaState) -> bool {
        self.decode_slots > 0 && self.seqs < r.capabilities.max_seqs
    }

    fn accepts(&self, r: &ReplicaState, tier: &TierId) -> bool {
        if r.tier.as_ref() == Some(tier) {
            self.ready(r) || self.backlog > 0
        } else {
            self.ready(r) && self.guest_slots > 0
        }
    }

    fn extra_decode_us(&self, policy: &QosPolicy, r: &ReplicaState, horizon: u64) -> u64 {
        self.extra_step_us
            .saturating_add(policy.estimator().projected_width_us(r, self.seqs))
            .saturating_mul(horizon)
    }

    fn project_decode(
        &mut self,
        cost: crate::cost::Estimator<'_>,
        r: &ReplicaState,
        tokens: u32,
        pages: u32,
        local: bool,
        tier: &TierId,
    ) {
        if r.tier.as_ref() != Some(tier) {
            self.guest_slots -= 1;
        }
        if self.ready(r) || local {
            self.decode_slots -= 1;
            // Local continuation occupies the same physical slot as Prefill.
            if !local {
                self.seqs += 1;
            }
        } else {
            self.backlog -= 1;
        }
        if !local {
            self.free = self.free.saturating_sub(pages);
        }
        // Members in the same Decode batch share the fixed step cost.
        self.extra_step_us = self
            .extra_step_us
            .saturating_add(cost.decode_member_us(r, tokens));
    }
}

#[derive(Clone, Copy)]
pub(super) struct Choice {
    pub index: usize,
    pub best_candidate_tokens: u32,
    pub local: bool,
    pub remaining: u32,
    pub group: Option<keel_scheduling::GroupBudget>,
    variable_ns: u64,
    pub max_use_pages: u32,
    /// A hard budget or a failed path can leave only private execution.
    private: bool,
    defer_gather: bool,
    idle_warm: bool,
    insertion_us: u64,
    gather_bytes: u64,
    gather_us: u64,
    pub gather_rate: &'static str,
    downstream_us: u64,
    target: Option<usize>,
    wait_for_decode: bool,
    score: u64,
    extra_pages: u32,
    workspace_pages: u32,
    decode_pages: u32,
    work_us: u64,
    prepare_vision: bool,
    oversized: bool,
}

// A fixed list of unique workspace indices gives every prefix sample the same
// shape. A chained key identifies the complete path without hashing a prompt.
type ResidentPrefixes = HashMap<(PageKey, usize), Vec<(ReplicaId, u32)>>;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Blocked {
    GatherBudget,
    Route,
    Capacity,
    Pages(ReplicaId, u32, u32),
    Workspace(ReplicaId, u32),
    PageHold,
    Quota,
    Vision,
    Handoff,
}

const HOLD_AGE: std::time::Duration = std::time::Duration::from_millis(500);

/// One sweep only. Protect both the logical charge and physical growth.
struct PageHold {
    owner: keel_router::ReqId,
    age: std::time::Duration,
    logical: u32,
    physical: u32,
}

impl PageHold {
    fn fits_after_drain(policy: &QosPolicy, tier: &TierId, limit: u32, charge: u32) -> bool {
        let Some(qos) = &policy.qos else {
            return charge <= limit;
        };
        let Some(group) = qos.group(tier.as_str()) else {
            return false;
        };
        let usable = qos
            .config
            .groups
            .iter()
            .filter(|other| other.tier != tier.as_str())
            .fold(limit, |left, other| {
                left.saturating_sub(other.running.reserve_pages)
            });
        charge <= usable.min(group.running.max_pages.unwrap_or(u32::MAX))
    }

    fn protects(
        &self,
        age: std::time::Duration,
        logical: u32,
        physical: u32,
        p: &Projected,
    ) -> bool {
        age < self.age
            && (logical > p.prefill_pages.saturating_sub(self.logical)
                || physical > p.workspace.saturating_sub(self.physical))
    }
}

struct Route {
    indices: Vec<usize>,
    window: u32,
    max_pages: u32,
}

impl Route {
    fn refresh(&mut self, replicas: &[&ReplicaState], load: &[Projected], tier: &TierId) {
        self.max_pages = self
            .indices
            .iter()
            .copied()
            .filter(|&i| load[i].accepts(replicas[i], tier))
            .map(|i| load[i].capacity)
            .max()
            .unwrap_or(0);
    }
}

pub(super) struct Projection<'a> {
    prefix_routes: Option<keel_router::cache::PrefixRoutes<'a>>,
    resources: Option<&'a PrefillResources<'a>>,
    replicas: Vec<&'a ReplicaState>,
    load: Vec<Projected>,
    prefill_count: usize,
    routes: HashMap<(ReplicaId, &'a TierId), Route>,
    open: HashMap<(&'a str, &'a TierId, &'a CacheDomain), u32>,
    grouped: bool,
    running: Option<Running>,
    gather_left: Option<u64>,
    prefixes: ResidentPrefixes,
    vision: Vec<keel_router::vision::VisionProjection<'a>>,
}

impl<'a> Projection<'a> {
    pub(super) fn new(
        view: &PrefillSchedView<'a>,
        resources: Option<&'a PrefillResources<'a>>,
        policy: &QosPolicy,
    ) -> Self {
        let mut replicas = view.replicas.to_vec();
        let mut routes = HashMap::new();
        let mut open = HashMap::<_, u32>::new();
        if let Some(s) = resources {
            let mut positions: HashMap<_, _> = replicas
                .iter()
                .enumerate()
                .map(|(i, r)| (r.id, i))
                .collect();
            let pools: std::collections::HashSet<_> = view
                .replicas
                .iter()
                .filter_map(|r| s.handoffs.topology.pool(r.id))
                .collect();
            for (&key, pool) in &s.handoffs.pools {
                // A draining producer cannot accept new prompts but its
                // pending handoffs still occupy seats on shared decoders.
                let accepting = pools.contains(&key.0);
                if pool.decoders.is_empty() || (!accepting && pool.pending.is_empty()) {
                    continue;
                }
                // Resolve a complete route or leave it closed. Truncating the
                // indices alone would charge a peer's slots to another decoder.
                let mut indices = Vec::with_capacity(pool.decoders.len());
                for &(id, _) in &pool.decoders {
                    let index = match positions.entry(id) {
                        std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let Some(replica) = s.cluster.replica(id) else {
                                break;
                            };
                            replicas.push(replica);
                            *e.insert(replicas.len() - 1)
                        }
                    };
                    indices.push(index);
                }
                if indices.len() != pool.decoders.len() {
                    continue;
                }
                let group = policy.qos.as_ref().and_then(|q| q.group(key.1.as_str()));
                let window = if accepting {
                    group.map_or(u32::MAX, |g| g.prefill_window(pool.pressure))
                } else {
                    0
                };
                if window > 0 {
                    let d = replicas[indices[0]];
                    let n = open.entry((d.model_id(), key.1, &d.domain)).or_default();
                    *n = n.saturating_add(window);
                }
                routes.insert(
                    key,
                    Route {
                        indices,
                        window,
                        max_pages: 0,
                    },
                );
            }
        }
        let mut load: Vec<_> = replicas
            .iter()
            .map(|r| {
                let resource = resources.and_then(|s| s.replicas.get(&r.id));
                let remaining =
                    |limit: Option<u32>, used: u32| limit.unwrap_or(u32::MAX).saturating_sub(used);
                let growth_debt = resources.map_or(0, |s| s.cache.prefill_growth_debt(r));
                let workspace = resources
                    .filter(|_| r.capabilities.has_page_cache())
                    .map_or(u32::MAX, |s| {
                        s.cache
                            .pool_available_min(r.workspace_pool)
                            .unwrap_or(0)
                            .saturating_sub(growth_debt)
                    });
                Projected {
                    workspace,
                    growth_debt,
                    hold: None,
                    pool: resources
                        .and_then(|s| s.handoffs.topology.pool(r.id))
                        .unwrap_or(r.id),
                    capacity: resources.map_or(u32::MAX, |s| s.capacity_pages(r)),
                    seqs: r.effective_seqs(),
                    free: r.load.free_kv_slots,
                    backlog_work: Backlog::new(r, policy),
                    new_prefill_us: 0,
                    extra_step_us: 0,
                    vision: resources.map_or(0, |s| (s.pending_vision)(r.id)),
                    prefill_slots: resource.map_or(u32::MAX, |s| {
                        if !s.allows_prefill(0) {
                            0
                        } else {
                            remaining(s.limits.prefill, s.active_prefills)
                        }
                    }),
                    prefill_pages: resource.map_or(u32::MAX, |s| {
                        remaining(s.limits.prefill_pages, s.active_prefill_pages)
                    }),
                    guest_slots: 0,
                    decode_slots: if resources.is_none() { u32::MAX } else { 0 },
                    backlog: 0,
                }
            })
            .collect();
        if let Some(s) = resources {
            // Initialize each physical budget before spending any of it.
            // A decoder reachable from several layouts has a single budget.
            let mut budgets: Vec<_> = routes
                .iter()
                .filter_map(|(&key, route)| {
                    Some((key, &route.indices, s.handoffs.pools.get(&key)?))
                })
                .collect();
            // Allocate outstanding work with fewer destinations first.
            budgets.sort_unstable_by_key(|(key, indices, _)| (indices.len(), *key));
            for &(key, indices, pool) in &budgets {
                let backlog = policy
                    .qos
                    .as_ref()
                    .and_then(|q| q.group(key.1.as_str()))
                    .map_or(0, |g| g.decode.handoff_backlog_per_replica);
                for (&i, &(_, slots)) in indices.iter().zip(&pool.decoders) {
                    if replicas[i].tier.as_ref() == Some(key.1) {
                        load[i].decode_slots = slots;
                        load[i].backlog = backlog;
                    } else {
                        load[i].guest_slots = slots;
                    }
                }
            }
            for (key, indices, pool) in budgets {
                // Preserve scarce large workspaces for the longest outstanding
                // prompts. A paused or undersized decoder cannot fund a new job.
                for p in &pool.pending {
                    let target = indices
                        .iter()
                        .copied()
                        .filter(|&i| {
                            let d = replicas[i];
                            p.producer != d.id
                                && load[i].capacity >= p.pages
                                && load[i].accepts(d, key.1)
                        })
                        .min_by_key(|&i| {
                            (
                                !load[i].ready(replicas[i]),
                                load[i].capacity,
                                load[i].seqs,
                                replicas[i].id,
                            )
                        });
                    if let Some(i) = target {
                        let d = replicas[i];
                        load[i].project_decode(
                            policy.estimator(),
                            d,
                            p.pages.saturating_mul(d.domain.page_tokens),
                            p.pages,
                            false,
                            key.1,
                        );
                    }
                }
            }
            for ((_, tier), route) in &mut routes {
                route.refresh(&replicas, &load, tier);
            }
        }
        if let Some(state) = &policy.qos {
            let regions = keel_scheduling::regions::Regions::new(
                state.config.groups.iter().map(|g| g.prefill.share),
            );
            let mut pools = HashMap::<_, Vec<usize>>::new();
            for (i, r) in view.replicas.iter().enumerate() {
                if r.healthy && !r.is_draining() && r.role == ReplicaRole::Prefill {
                    pools.entry((r.model_id(), &r.domain)).or_default().push(i);
                }
            }
            for workers in pools.values_mut().filter(|v| v.len() > 1) {
                workers.sort_unstable_by_key(|&i| replicas[i].id);
                for (rank, &i) in workers.iter().enumerate() {
                    load[i].backlog_work.region = regions.worker(rank, workers.len());
                }
            }
        }
        Self {
            prefix_routes: resources.map(|s| s.cache.prefix_routes(s.cluster)),
            resources,
            replicas,
            load,
            prefill_count: view.replicas.len(),
            routes,
            open,
            grouped: policy.qos.is_some() && resources.is_some(),
            running: resources.and_then(|s| Running::new(view, s, policy)),
            gather_left: policy
                .qos
                .as_ref()
                .and_then(|q| q.config.max_gather_bytes_per_round),
            prefixes: HashMap::new(),
            vision: Default::default(),
        }
    }

    pub(super) fn has_prefill_slot(&self) -> bool {
        self.load[..self.prefill_count]
            .iter()
            .zip(&self.replicas)
            .any(|(p, r)| p.prefill_slots > 0 && p.seqs < r.capabilities.max_seqs)
    }

    #[inline]
    pub(super) fn eligible(&self, request: &QueuedPrefillView<'_>) -> bool {
        !self.grouped
            || request.domain.is_none_or(|domain| {
                self.open
                    .get(&(request.model_id, request.tier, domain))
                    .is_some_and(|n| *n > 0)
            })
    }

    fn check(&self, i: usize, request: &QueuedPrefillView<'_>) -> Result<(), Blocked> {
        let r = self.replicas[i];
        let p = &self.load[i];
        let pages = request.prompt_tokens.div_ceil(r.domain.page_tokens.max(1));
        if !r.healthy
            || r.is_draining()
            || !r.role.can_prefill()
            || p.capacity < pages
            || !request.accepts(r)
            || self
                .resources
                .and_then(|s| s.queue.get(request.req_id))
                .is_some_and(|e| {
                    !e.job.meets_generation_limits(r)
                        || request
                            .prompt_tokens
                            .checked_add(e.job.max_new_tokens)
                            .is_none_or(|n| n > r.capabilities.max_context_tokens())
                })
        {
            return Err(Blocked::Route);
        }
        if p.seqs >= r.capabilities.max_seqs || p.prefill_slots == 0 {
            return Err(Blocked::Capacity);
        }
        if r.free_handoff_slots == 0
            && !(r.role == ReplicaRole::Hybrid
                && r.tier.as_ref() == Some(request.tier)
                && p.ready(r))
        {
            return Err(Blocked::Capacity);
        }
        if self.grouped
            && !self
                .routes
                .get(&(p.pool, request.tier))
                .is_some_and(|route| {
                    route.window > 0
                        && pages <= route.max_pages
                        && (route.indices.as_slice() != [i] || p.ready(r))
                })
        {
            return Err(Blocked::Handoff);
        }
        Ok(())
    }

    pub(super) fn sample(
        &self,
        request: &QueuedPrefillView<'_>,
        choice: Choice,
    ) -> keel_router::wire::PlacementSample {
        keel_router::wire::PlacementSample {
            request: request.req_id,
            replica: self.replicas[choice.index].id,
            decode: choice.target.map(|i| self.replicas[i].id),
            wait_us: request.wait_time.as_micros().min(u128::from(u64::MAX)) as u64,
            queued_work_us: self.load[choice.index].backlog_work.total,
            insertion_us: choice.insertion_us,
            in_flight_us: self.load[choice.index].backlog_work.issued,
            prefill_us: choice.work_us.saturating_sub(choice.gather_us),
            gather_us: choice.gather_us,
            downstream_us: choice.downstream_us,
            waits_for_decode: choice.wait_for_decode,
        }
    }

    /// Check the oldest waiter before tier ordering can spend its headroom.
    pub(super) fn reserve_head(&mut self, view: &PrefillSchedView<'_>, policy: &QosPolicy) {
        if self.resources.is_none() {
            return;
        }
        if let Some(head) = view
            .queued
            .iter()
            .filter(|q| q.wait_time >= HOLD_AGE && self.eligible(q))
            .max_by_key(|q| q.wait_time)
            && let Ok(choice) = self.place(head, policy, false)
            && !choice.prepare_vision
        {
            self.load[choice.index].hold = Some(PageHold {
                owner: head.req_id,
                age: head.wait_time,
                logical: choice.extra_pages,
                physical: choice.workspace_pages,
            });
        }
    }

    pub(super) fn place(
        &mut self,
        request: &QueuedPrefillView<'_>,
        policy: &QosPolicy,
        trace: bool,
    ) -> Result<Choice, Blocked> {
        let excluded = |i: usize, reason: Blocked| {
            if trace && i < 64 {
                keel_observability::Event::new("qos", "qos.candidate")
                    .req(request.req_id.0)
                    .num("replica", self.replicas[i].id.0.into())
                    .label("outcome", "excluded")
                    .label(
                        "blocked_reason",
                        match reason {
                            Blocked::Route => "route",
                            Blocked::Capacity => "capacity",
                            Blocked::Pages(..) => "prefill_pages",
                            Blocked::Workspace(..) => "kv_workspace",
                            Blocked::PageHold => "prefill_page_hold",
                            Blocked::Quota => "quota",
                            Blocked::Handoff => "handoff",
                            Blocked::Vision => "vision",
                            Blocked::GatherBudget => "gather_budget",
                        },
                    )
                    .detail()
                    .emit();
            }
        };
        if !self.eligible(request) {
            return Err(Blocked::Handoff);
        }
        // Report the furthest check reached on any candidate. Do not query
        // the directory until there is at least one feasible workspace.
        let mut reason = Blocked::Route;
        let first = (0..self.prefill_count)
            .find(|&i| match self.check(i, request) {
                Ok(()) => true,
                Err(blocked) => {
                    excluded(i, blocked);
                    reason = reason.max(blocked);
                    false
                }
            })
            .ok_or(reason)?;
        let entry = self.resources.and_then(|s| s.queue.get(request.req_id));
        let max_new = entry.map_or(1, |e| e.job.max_new_tokens);
        let horizon = u64::from(max_new.saturating_sub(1).min(policy.cost.output_horizon));
        if request.has_media
            && request.placed.is_none()
            && self.vision.is_empty()
            && let Some(s) = self.resources
        {
            self.vision = self.replicas[..self.prefill_count]
                .iter()
                .map(|r| s.vision.project(r))
                .collect();
        }
        let patches = entry
            .filter(|_| request.placed.is_none())
            .map_or(0, |e| (policy.media_units)((&e.job).into()));
        // Pin expiry and reclamation can shorten the enqueue-time hit.
        // Reuse the router's epoch-stamped parallel batch cache when unchanged.
        let cached = match (self.resources, request.domain) {
            (Some(s), Some(domain)) => s
                .cache
                .mutation_epoch(domain)
                .and_then(|ep| s.queue.cached_prefix(request.req_id, ep)),
            _ => None,
        };
        let usable_pages = match (cached, self.resources, entry, request.domain) {
            (Some(c), ..) => c.prefix_hit.usable_pages,
            (None, Some(s), Some(e), Some(domain)) => {
                s.cache
                    .query_prefix(domain, &e.job.page_keys, &[], None)
                    .usable_pages
            }
            _ => request.prefix_hit.usable_pages,
        };
        let sample = if let (Some(s), Some(entry)) = (self.resources, entry)
            && usable_pages > 0
            && !entry.job.page_keys.is_empty()
        {
            let usable = (usable_pages as usize).min(entry.job.page_keys.len());
            let keys = &entry.job.page_keys[..usable];
            let key = (keys[usable - 1], usable);
            self.prefixes.entry(key).or_insert_with(|| {
                if let (Some(c), Some(domain)) = (cached, request.domain)
                    && let Some(hits) =
                        c.local_hits_for(domain, &self.replicas[..self.prefill_count])
                {
                    // Handoff planning appends decoder-only replicas to the producer list.
                    let mut all = Vec::with_capacity(self.replicas.len());
                    all.extend_from_slice(hits);
                    if self.prefill_count < self.replicas.len() {
                        all.extend(
                            s.cache
                                .workspace_prefixes(keys, &self.replicas[self.prefill_count..]),
                        );
                    }
                    all
                } else {
                    s.cache.workspace_prefixes(keys, &self.replicas)
                }
            });
            Some(key)
        } else {
            None
        };
        let counts = sample.and_then(|key| self.prefixes.get(&key));
        let local_pages = |i: usize| counts.and_then(|hits| hits.get(i)).map_or(0, |hit| hit.1);
        let min_gather = self.resources.map_or(0, |s| s.min_gather_tokens);
        let group = policy
            .qos
            .as_ref()
            .and_then(|q| q.config.budget(request.tier.as_str()));
        let mut best_candidate_tokens = 0;
        let mut best: Option<Choice> = None;
        let mut blocked = Blocked::Handoff;
        let mut shortage = None;
        let mut hold: Option<(u32, usize, Blocked, PageHold)> = None;
        if request.wait_time >= HOLD_AGE {
            // A preflight reservation belongs to this waiter until its turn.
            for p in &mut self.load[..self.prefill_count] {
                if p.hold.as_ref().is_some_and(|h| h.owner == request.req_id) {
                    p.hold = None;
                    break;
                }
            }
        }
        for index in first..self.prefill_count {
            if index != first
                && let Err(reason) = self.check(index, request)
            {
                excluded(index, reason);
                continue;
            }
            let r = self.replicas[index];
            let p = &self.load[index];
            let pt = r.domain.page_tokens.max(1);
            let pages = request.prompt_tokens.div_ceil(pt);
            let hit = match (&self.prefix_routes, entry) {
                (Some(routes), Some(e)) => routes.reachable_chain_prefix(
                    &r.domain,
                    r.workspace_pool,
                    &e.job.page_keys,
                    usable_pages.min(pages),
                ),
                _ => usable_pages.min(pages),
            };
            let resident = local_pages(index).min(hit);
            // Remote hits still require workspace pages on this producer.
            let extra_pages = if r.capabilities.has_page_cache() {
                pages.saturating_sub(resident)
            } else {
                1
            };
            let remote = hit - resident;
            // A shared fill is already charged to its producer. Only probe
            // the short head here, keeping long prompt planning bounded.
            let local_only = entry.is_some_and(|e| e.local_prefix_only);
            let shared = !local_only
                && remote > 0
                && self.resources.zip(entry).is_some_and(|(s, e)| {
                    e.job
                        .page_keys
                        .get(..hit as usize)
                        .is_some_and(|keys| s.cache.prefix_loading(r.workspace_pool, keys))
                });
            let bytes = if shared || remote == 0 {
                0
            } else {
                self.gather_left
                    .map_or(0, |_| policy.cost.transfer_bytes(r, remote, false))
            };
            let over_budget = self.gather_left.is_some_and(|left| bytes > left);
            let gather = if local_only || over_budget { 0 } else { remote };
            let defer_gather = !local_only
                && over_budget
                && hit == usable_pages
                && policy
                    .qos
                    .as_ref()
                    .and_then(|q| q.config.max_gather_bytes_per_round)
                    .is_some_and(|budget| bytes <= budget);
            let resume = |pages: u32| {
                keel_scheduling::kv::prefix_restore_pos(
                    &r.capabilities,
                    u64::from(pages) * u64::from(pt),
                    u64::from(request.prompt_tokens),
                    false,
                )
            };
            let matched = resident + gather;
            let workspace_pages = if r.capabilities.has_page_cache() {
                let plan = keel_router::policy::PrefillPages::plan(
                    r,
                    p.capacity,
                    pages,
                    matched,
                    policy.selection.prefill_extra_pages,
                    u32::MAX,
                    self.resources
                        .map_or(0, |s| s.incremental_prefill_min_pages),
                );
                plan.committed.saturating_sub(resident)
            } else {
                0
            };
            if p.hold
                .as_ref()
                .is_some_and(|h| h.protects(request.wait_time, extra_pages, workspace_pages, p))
            {
                blocked = Blocked::PageHold;
                excluded(index, blocked);
                continue;
            }
            let logical_gap = extra_pages.saturating_sub(p.prefill_pages);
            let physical_gap = workspace_pages.saturating_sub(p.workspace);
            let deficit = logical_gap.max(physical_gap);
            if deficit > 0 {
                let reason = if logical_gap > 0 {
                    Blocked::Pages(r.id, extra_pages, p.prefill_pages)
                } else {
                    Blocked::Workspace(r.id, workspace_pages.saturating_add(p.growth_debt))
                };
                excluded(index, reason);
                if shortage.is_none_or(|(best, _)| deficit < best) {
                    shortage = Some((deficit, reason));
                }
                if request.wait_time >= HOLD_AGE
                    && let Some(s) = self.resources
                    && p.hold.is_none()
                    && hold.as_ref().is_none_or(|(best, ..)| deficit < *best)
                {
                    let limit = s
                        .replicas
                        .get(&r.id)
                        .and_then(|b| b.limits.prefill_pages)
                        .unwrap_or(u32::MAX)
                        .min(s.cache.workspace_page_budget(r));
                    if PageHold::fits_after_drain(policy, request.tier, limit, extra_pages) {
                        hold = Some((
                            deficit,
                            index,
                            reason,
                            PageHold {
                                owner: request.req_id,
                                age: request.wait_time,
                                logical: extra_pages,
                                physical: workspace_pages,
                            },
                        ));
                    }
                }
                continue;
            }
            if let Some(run) = &self.running
                && !run
                    .groups
                    .get(request.tier.as_str())
                    .is_some_and(|&g| run.pools[index].allows(g, extra_pages))
            {
                blocked = Blocked::Quota;
                excluded(index, blocked);
                continue;
            }
            let projected = match (self.resources, entry) {
                (Some(resources), Some(entry)) if gather == remote => resources
                    .cache
                    .projected_resume(resources.cluster, r, entry, matched),
                _ => resume(matched),
            };
            let tokens = request.prompt_tokens.saturating_sub(projected as u32);
            let covered = resume(resident) as u32;
            let prepare_vision = request.has_media
                && request.placed.is_none()
                && !entry
                    .is_some_and(|e| covered > 0 && policy.can_skip_vision(&e.job, r, covered));
            let mut oversized = false;
            if prepare_vision {
                if p.vision >= r.capabilities.max_seqs as usize {
                    blocked = Blocked::Vision;
                    excluded(index, blocked);
                    continue;
                }
                if let Some(demand) = entry.and_then(|e| e.vision.as_deref())
                    && !self.vision[index].fits(demand)
                {
                    if !demand.exceeds(r) {
                        blocked = Blocked::Vision;
                        excluded(index, blocked);
                        continue;
                    }
                    // Keep a last-choice proposal so the router can reject an
                    // impossible request after checking KV bypass and all replicas.
                    oversized = true;
                }
            }
            let (gather_us, gather_rate) = if gather == 0 || shared {
                (0, if shared { "shared" } else { "none" })
            } else if policy.cost.local_gather_bytes_per_us > 0
                && self.resources.zip(entry).is_some_and(|(s, e)| {
                    e.job
                        .page_keys
                        .get(resident as usize)
                        .is_some_and(|&key| s.cache.has_node_copy(s.cluster, r, key))
                })
            {
                (policy.estimator().local_gather_us(r, gather), "local")
            } else {
                (policy.estimator().gather_us(r, gather), "general")
            };
            let profile = policy.cost.profile(r);
            // One fixed launch component per wave. Do not charge it for every
            // waiting member of a batch that can share the same launch.
            let timing = r.load.sched.prefill_timing;
            let work_us = policy
                .estimator()
                .span_us(
                    r,
                    request.prompt_tokens,
                    tokens.max(1),
                    tokens.max(1),
                    if prepare_vision { patches } else { 0 },
                )
                .saturating_add(u64::from(profile.prefill_setup_us))
                .saturating_add(gather_us);
            let allow_local = r.role == ReplicaRole::Hybrid
                && r.tier.as_ref() == Some(request.tier)
                && p.ready(r);
            let local_cost = allow_local.then(|| {
                policy
                    .estimator()
                    .decode_us(r, request.prompt_tokens, max_new)
                    .saturating_add(p.extra_decode_us(policy, r, horizon))
            });
            let route_indices = self
                .routes
                .get(&(p.pool, request.tier))
                .map(|route| route.indices.as_slice())
                .unwrap_or(&[]);
            let eligible_remote = |i: usize| {
                let d = self.replicas[i];
                let dst = &self.load[i];
                let waiting = !dst.ready(d);
                if r.free_handoff_slots == 0
                    || index == i
                    || dst.capacity < pages
                    || !dst.accepts(d, request.tier)
                    || entry.is_some_and(|e| !e.job.meets_generation_limits(d))
                    || request
                        .prompt_tokens
                        .checked_add(max_new)
                        .is_none_or(|n| n > d.capabilities.max_context_tokens())
                {
                    return None;
                }
                let missing = if d.capabilities.has_page_cache() {
                    pages
                        .saturating_add(policy.selection.decode_extra_pages)
                        .min(dst.capacity)
                        .saturating_sub(local_pages(i).min(pages))
                } else {
                    1
                };
                Some((d, dst, waiting, missing))
            };
            let has_long_peer = u64::from(request.prompt_tokens)
                >= super::decode::LONG_CONTEXT_THRESHOLD
                && route_indices.iter().copied().any(|i| {
                    eligible_remote(i).is_some_and(|(d, dst, waiting, missing)| {
                        !waiting
                            && dst.free >= missing
                            && (d.effective_seqs() == 0
                                || d.effective_max_kv_tokens()
                                    >= super::decode::LONG_CONTEXT_THRESHOLD)
                            && !policy.decode_tpot_slo_violated(request.tier, d)
                            && policy.estimator().decode_overrun_us(d) == 0
                    })
                });
            let has_short_peer = u64::from(request.prompt_tokens)
                < super::decode::LONG_CONTEXT_THRESHOLD
                && route_indices.iter().copied().any(|i| {
                    eligible_remote(i).is_some_and(|(d, dst, waiting, missing)| {
                        !waiting
                            && dst.free >= missing
                            && d.effective_max_kv_tokens() < super::decode::SHORT_REGIME_CEILING
                            && !policy.decode_tpot_slo_violated(request.tier, d)
                            && policy.estimator().decode_overrun_us(d) == 0
                    })
                });
            let remote = route_indices
                .iter()
                .copied()
                .filter_map(|i| {
                    let (d, dst, waiting, missing) = eligible_remote(i)?;
                    let kv_pressure = dst.free < missing;
                    let regime_mismatch = super::decode::regime_mismatch(
                        request.prompt_tokens,
                        d,
                        has_long_peer,
                        has_short_peer,
                    );
                    let source = crate::cost::HandoffSource {
                        node: r.node_id,
                        replica: Some(r),
                        location: keel_router::HandoffLocation::OnPrefillGpu,
                    };
                    let mut cost = policy
                        .estimator()
                        .remote_decode_us(d, source, request.prompt_tokens, max_new, local_pages(i))
                        .saturating_add(dst.extra_decode_us(policy, d, horizon))
                        .saturating_add(dst.new_prefill_us);
                    if !waiting
                        && !kv_pressure
                        && policy.estimator().decode_overrun_us(d) == 0
                        && !policy.decode_tpot_slo_violated(request.tier, d)
                        && policy
                            .estimator()
                            .width_penalty_us(d, d.effective_seqs().saturating_add(1))
                            == 0
                    {
                        let discount = policy.estimator().prefix_affinity_discount_us(
                            d,
                            source,
                            request.prompt_tokens,
                            max_new,
                            local_pages(i),
                        );
                        cost = cost.saturating_sub(discount);
                    }
                    Some((
                        waiting,
                        kv_pressure,
                        regime_mismatch,
                        cost,
                        d.id,
                        i,
                        missing,
                    ))
                })
                .min();
            let (target, wait_for_decode, decode, decode_pages) = match (local_cost, remote) {
                (Some(l), Some((false, false, _, d, _, i, n))) if d < l => (Some(i), false, d, n),
                (Some(l), _) => (Some(index), false, l, 0),
                (None, Some((waiting, _, _, d, _, i, n))) => (Some(i), waiting, d, n),
                (None, None) if self.grouped => {
                    excluded(index, Blocked::Handoff);
                    continue;
                }
                (None, None) => (None, true, 0, 0),
            };
            // Billing observes the usable full pages. Execution cost includes
            // replay and may also benefit from an unbilled private frontier.
            best_candidate_tokens =
                best_candidate_tokens.max(matched.saturating_mul(pt).min(request.prompt_tokens));
            let share_barrier = policy.prefill_share_barrier();
            let lane = group.map(|g| p.backlog_work.region.local(g));
            let delay_group = share_barrier.then_some(lane).flatten();
            let variable_ns = profile.span_ns(r, projected, tokens.max(1));
            let insertion_us = p
                .backlog_work
                .delay_us(delay_group, variable_ns, policy.prefill.cost_exponent)
                .max(p.backlog_work.launch_floor_us(r, profile, tokens.max(1)));
            let step_ns = profile
                .step_curve(timing, r.capabilities.max_batch_tokens)
                .work_ns(projected, r.capabilities.max_batch_tokens);
            let window_ns =
                step_ns.saturating_mul(u64::from(policy.prefill.planning_horizon_steps));
            let spill = if share_barrier {
                lane.map_or(0, |g| {
                    p.backlog_work
                        .spill_us(g.id, window_ns, step_ns.min(variable_ns))
                })
            } else {
                0
            };
            let service_us = insertion_us
                .max(gather_us)
                .saturating_add(work_us.saturating_sub(gather_us))
                .saturating_add(spill)
                .saturating_add(decode);
            let score = policy.rules.placement.as_ref().map_or(service_us, |rule| {
                rule(crate::Candidate {
                    phase: crate::Phase::Prefill,
                    model: request.model_id,
                    tier: request.tier,
                    prompt_tokens: request.prompt_tokens,
                    replica: r.id,
                    node: r.node_id,
                    resident_pages: resident,
                    free_pages: p.free,
                    active_sequences: p.seqs,
                    service_us,
                })
            });
            let candidate = Choice {
                best_candidate_tokens,
                index,
                target,
                local: target == Some(index),
                wait_for_decode,
                work_us,
                extra_pages,
                workspace_pages,
                remaining: tokens.max(1),
                group: lane,
                variable_ns,
                max_use_pages: if self.gather_left.is_some() {
                    resident + gather
                } else {
                    u32::MAX
                },
                private: matched < usable_pages,
                defer_gather,
                idle_warm: usable_pages > 0
                    && usable_pages.saturating_mul(pt) < min_gather
                    && (resident == hit || shared)
                    && p.backlog_work.total == 0
                    && policy.rules.placement.is_none(),
                gather_us,
                gather_rate,
                downstream_us: decode,
                insertion_us,
                gather_bytes: if gather == 0 { 0 } else { bytes },
                decode_pages,
                prepare_vision,
                oversized,
                score,
            };
            if trace && index < 64 {
                keel_observability::Event::new("qos", "qos.candidate")
                    .req(request.req_id.0)
                    .num("replica", r.id.0.into())
                    .num("node", r.node_id.0.into())
                    .num("score", score)
                    .num("matched_pages", matched.into())
                    .num("resident_pages", resident.into())
                    .num("gather_bytes", candidate.gather_bytes)
                    .num("predicted_gather_us", gather_us)
                    .num("predicted_downstream_us", decode)
                    .num("predicted_prefill_us", work_us.saturating_sub(gather_us))
                    .num("predicted_insertion_us", insertion_us)
                    .flag("private", candidate.private)
                    .flag("defer_gather", defer_gather)
                    .flag("waits_for_decode", wait_for_decode)
                    .flag("oversized", oversized)
                    .flag("idle_warm", candidate.idle_warm)
                    .label("outcome", "ranked")
                    .detail()
                    .emit();
            }
            let rank = |c: &Choice| {
                let p = &self.load[c.index];
                (
                    c.oversized,
                    c.private,
                    !c.defer_gather,
                    c.wait_for_decode,
                    p.free < c.extra_pages,
                    // Prefer local or shared pages among idle candidates.
                    // A busy owner must not serialize an entire hot prefix.
                    !c.idle_warm,
                    c.score,
                    p.backlog_work.total,
                    p.vision,
                    p.seqs,
                    Reverse(p.free),
                    self.replicas[c.index].id,
                )
            };
            if best.as_ref().is_none_or(|b| rank(&candidate) < rank(b)) {
                best = Some(candidate);
            }
        }
        if best.is_some_and(|c| c.defer_gather) {
            return Err(Blocked::GatherBudget);
        }
        if best.is_none()
            && let Some((_, reason)) = shortage
        {
            if let Some((_, index, reason, reservation)) = hold {
                self.load[index].hold = Some(reservation);
                return Err(reason);
            }
            return Err(reason);
        }
        best.map(|choice| Choice {
            best_candidate_tokens,
            ..choice
        })
        .ok_or(blocked)
    }

    #[inline]
    pub(super) fn commit(
        &mut self,
        request: &QueuedPrefillView<'a>,
        choice: Choice,
        policy: &QosPolicy,
    ) {
        let rep = self.replicas[choice.index];
        let p = &mut self.load[choice.index];
        if self.grouped {
            self.routes
                .get_mut(&(p.pool, request.tier))
                .expect("open pool")
                .window -= 1;
            *self
                .open
                .get_mut(&(request.model_id, request.tier, &rep.domain))
                .expect("open domain") -= 1;
        }
        p.backlog_work.push(
            policy
                .prefill_share_barrier()
                .then_some(choice.group)
                .flatten(),
            choice.variable_ns,
            choice.gather_us,
        );
        if !choice.prepare_vision && choice.gather_us == 0 && choice.gather_rate != "shared" {
            p.backlog_work.ready(choice.remaining);
        }
        p.new_prefill_us = p.new_prefill_us.saturating_add(choice.work_us);
        if choice.prepare_vision {
            if !choice.oversized {
                p.vision += 1;
                if let Some(s) = self.resources
                    && let Some(demand) = s
                        .queue
                        .get(request.req_id)
                        .and_then(|e| e.vision.as_deref())
                {
                    self.vision[choice.index].charge(demand);
                }
            }
        } else {
            if let Some(run) = &mut self.running {
                let g = run.groups[request.tier.as_str()];
                run.pools[choice.index].charge(g, choice.extra_pages);
            }
            if let Some(left) = &mut self.gather_left {
                *left -= choice.gather_bytes;
            }
            p.seqs += 1;
            p.prefill_slots -= 1;
            p.prefill_pages -= choice.extra_pages;
            p.workspace -= choice.workspace_pages;
            p.free = p
                .free
                .saturating_sub(choice.workspace_pages.max(choice.extra_pages));
        }
        if let Some(i) = choice.target {
            self.load[i].project_decode(
                policy.estimator(),
                self.replicas[i],
                request.prompt_tokens,
                choice.decode_pages,
                choice.local,
                request.tier,
            );
        }
        if self.grouped {
            let pool = self.load[choice.index].pool;
            if let Some(route) = self.routes.get_mut(&(pool, request.tier)) {
                route.refresh(&self.replicas, &self.load, request.tier);
            }
            if let Some(tier) = rep.tier.as_ref()
                && tier != request.tier
                && let Some(route) = self.routes.get_mut(&(pool, tier))
            {
                route.refresh(&self.replicas, &self.load, tier);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_hold_requires_a_feasible_charge_even_without_tiers() {
        let policy = QosPolicy::default();
        let tier = TierId::new("fast");
        assert!(PageHold::fits_after_drain(&policy, &tier, 64, 64));
        assert!(!PageHold::fits_after_drain(&policy, &tier, 64, 65));
    }
}
