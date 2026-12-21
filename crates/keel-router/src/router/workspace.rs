//! Collect physical demand across incoming RPCs, scheduling and periodic eviction.
use super::*;
use crate::ReclaimProgress;

type Key = (PoolId, KindId);
type Demand = (ReclaimPlan, Option<u64>);
type LogKey = (&'static str, ReplicaId, PoolId, KindId);

const RETRY: Duration = Duration::from_millis(50);
const LOG_INTERVAL: Duration = Duration::from_secs(1);
const MAX_LOG_KEYS: usize = 4096;

#[derive(serde::Serialize, serde::Deserialize)]
struct Stall {
    #[serde(with = "crate::router::migrate_work::clock")]
    until: Instant,
    epoch: (u64, u64),
    available: Option<u32>,
    quota: Option<u32>,
    outcome: ReclaimOutcome,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Workspace {
    pub(super) collecting: bool,
    pub(super) draining: bool,
    pub(super) maintenance: bool,
    pub(super) eager_lead_used: bool,
    pub(super) plans: BTreeMap<Key, Demand>,
    #[serde(serialize_with = "super::migrate_work::sorted_set")]
    attempted: HashSet<Key>,
    freed: bool,
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    stalled: HashMap<Key, Stall>,
    #[serde(skip)]
    logs: HashMap<LogKey, Instant>,
    #[serde(skip)]
    next_log_gc: Option<Instant>,
    #[serde(skip)]
    reports: HashMap<Key, Vec<Pressure>>,
    handoff_pages: Option<u64>,
}

impl Workspace {
    pub(super) fn begin(&mut self, now: Instant) -> bool {
        self.collecting = true;
        self.eager_lead_used = false;
        self.handoff_pages = None;
        let before = self.stalled.len();
        self.stalled.retain(|_, s| s.until > now);
        before != self.stalled.len()
    }

    pub(super) fn next_retry(&self) -> Option<Instant> {
        self.stalled.values().map(|s| s.until).min()
    }

    pub(super) fn enqueue(&mut self, plan: ReclaimPlan, bytes: Option<u64>) {
        let (p, size) = self
            .plans
            .entry((plan.pool, plan.kind))
            .or_insert((plan, bytes));
        p.target_free = p.target_free.max(plan.target_free);
        p.max_nodes = p.max_nodes.max(plan.max_nodes);
        // The directory interprets an unspecified length as the arena's
        // maximum object size. A small migration must preserve that demand.
        *size = (*size).zip(bytes).map(|(a, b)| a.max(b));
    }

    // A cascade can encounter a pool that also has a foreground demand.
    pub(super) fn take(&mut self, plan: ReclaimPlan, bytes: Option<u64>) -> Option<Demand> {
        let key = (plan.pool, plan.kind);
        if !self.attempted.insert(key) {
            return None;
        }
        if !self.plans.contains_key(&key) {
            return Some((plan, bytes));
        }
        self.enqueue(plan, bytes);
        self.plans.remove(&key)
    }

    pub(super) fn wake(&mut self, pool: PoolId, kind: KindId) {
        self.stalled.remove(&(pool, kind));
    }

    pub(super) fn paused(
        &self,
        cache: &ClusterCache,
        pool: PoolId,
        kind: KindId,
    ) -> Option<&ReclaimOutcome> {
        let stall = self.stalled.get(&(pool, kind))?;
        (Instant::now() < stall.until
            && cache.reclaim_epoch(pool) == stall.epoch
            && cache.pool_kind_available(pool, kind) == stall.available
            && cache.pool_kind_quota(pool, kind) == stall.quota)
            .then_some(&stall.outcome)
    }

    pub(super) fn pool_paused(&self, cache: &ClusterCache, rep: &ReplicaState) -> bool {
        !self.stalled.is_empty()
            && rep.workspace_regions.iter().enumerate().any(|(i, _)| {
                self.paused(cache, rep.workspace_pool, KindId(i as u16))
                    .is_some()
            })
    }

    pub(super) fn under_pressure(&self) -> bool {
        !self.plans.is_empty() || !self.stalled.is_empty()
    }

    // Directory admission can scan victims itself. Only defer when even the
    // best possible prefix would leave more mandatory rows than are free.
    pub(super) fn known_deficit(
        &self,
        cache: &ClusterCache,
        rep: &ReplicaState,
        required: u32,
    ) -> Option<(ReclaimPlan, u32)> {
        if required == 0 || !self.under_pressure() {
            return None;
        }
        let pool = rep.workspace_pool;
        for kind in rep.domain.kinds_with(Coverage::EveryPage) {
            if self.plans.contains_key(&(pool, kind)) || self.paused(cache, pool, kind).is_some() {
                let available = cache.pool_kind_available(pool, kind)?;
                if available < required {
                    return Some((
                        ReclaimPlan {
                            pool,
                            kind,
                            target_free: required,
                            max_nodes: 64,
                        },
                        available,
                    ));
                }
            }
        }
        None
    }

    pub(super) fn record(&mut self, cache: &ClusterCache, plan: ReclaimPlan, out: &ReclaimOutcome) {
        let ReclaimPlan { pool, kind, .. } = plan;
        if out.made_progress() {
            self.wake(pool, kind);
            self.freed |= self.draining && out.freed > 0;
        } else {
            self.stalled.insert(
                (pool, kind),
                Stall {
                    until: Instant::now() + RETRY,
                    epoch: cache.reclaim_epoch(pool),
                    available: cache.pool_kind_available(pool, kind),
                    quota: cache.pool_kind_quota(pool, kind),
                    outcome: out.clone(),
                },
            );
        }
    }

    fn allow_log(&mut self, key: LogKey, now: Instant) -> bool {
        if self.logs.get(&key).is_some_and(|until| *until > now) {
            return false;
        }
        if self.logs.len() >= MAX_LOG_KEYS {
            if self.next_log_gc.is_some_and(|at| now < at) {
                return false;
            }
            self.next_log_gc = Some(now + LOG_INTERVAL);
            self.logs.retain(|_, until| *until > now);
            if self.logs.len() >= MAX_LOG_KEYS {
                return false;
            }
        }
        self.logs.insert(key, now + LOG_INTERVAL);
        true
    }
}

impl<P: RouterPolicy> Router<P> {
    pub(super) fn mark_partial_sweeps_changed(&mut self) {
        self.prefill_queue.mark_projection_changed();
        self.decode_changed |= !self.decode_sweep.is_empty();
        self.prefill_changed |= self.prefill_cutoff.is_some();
        self.lead_changed |= self.lead_cursor.is_some();
    }

    pub(super) fn begin_workspace(&mut self, now: Instant) {
        if self.workspace.begin(now) {
            // A retry timer can fire after its waiter has already been visited.
            self.mark_partial_sweeps_changed();
        }
    }

    /// Embedded callbacks outside a poll can use synchronously released slots.
    pub(super) fn request_reclaim(&mut self, plan: ReclaimPlan) -> bool {
        self.workspace.enqueue(plan, None);
        if !self.workspace.collecting {
            self.begin_workspace(Instant::now());
            return self.flush_reclaim();
        }
        false
    }

    pub(super) fn flush_reclaim(&mut self) -> bool {
        if std::mem::take(&mut self.workspace.maintenance)
            || self.last_reclaim.elapsed() >= self.config.reclaim_interval
            || self
                .workspace
                .plans
                .keys()
                .any(|&(pool, kind)| self.workspace.paused(&self.cache, pool, kind).is_none())
        {
            self.last_reclaim = Instant::now();
            self.drive_cache_maintenance();
        }
        self.workspace.collecting = false;
        self.workspace.draining = true;
        while let Some((_, (plan, bytes))) = self.workspace.plans.pop_first() {
            self.drive_reclaim_chain_inner(plan, 0, &mut HashSet::new(), bytes);
        }
        self.workspace.draining = false;
        self.workspace.attempted.clear();
        let freed = std::mem::take(&mut self.workspace.freed);
        if freed {
            self.refresh_replica_free_kv_slots();
            self.mark_partial_sweeps_changed();
        }
        freed
    }
}

struct Pressure {
    key: LogKey,
    req_id: ReqId,
    node: NodeId,
    requested: u32,
    available: u32,
    quota: u32,
    growth_debt: u32,
    active_prefill_pages: u32,
    queue_pinned_pages: u64,
    handoff_pinned_pages: u64,
    projected: bool,
}

impl Pressure {
    fn cause(&self, result: Option<&ReclaimOutcome>) -> &'static str {
        if result.is_none() {
            return "quota";
        }
        if self.projected
            && self.growth_debt > 0
            && self.requested.saturating_sub(self.growth_debt) <= self.available
        {
            return "growth_debt";
        }
        if self.requested > self.quota {
            return "quota";
        }
        match result.map(|out| out.progress) {
            Some(ReclaimProgress::Blocked) => "reclaim_blocked",
            Some(ReclaimProgress::Pending) => "reclaim_pending",
            _ => "allocator_exhausted",
        }
    }

    fn emit(self, cache: &ClusterCache, result: Option<&ReclaimOutcome>) {
        let (stage, replica, pool, kind) = self.key;
        let stats = cache.reclaim_stats(pool);
        let progress = match result.map(|out| out.progress) {
            Some(ReclaimProgress::Ready) => "ready",
            Some(ReclaimProgress::Pending) => "pending",
            Some(ReclaimProgress::Blocked) => "blocked",
            Some(ReclaimProgress::Yield) => "yield",
            Some(ReclaimProgress::NoCandidate) => "no_candidate",
            Some(ReclaimProgress::Impossible) => "impossible",
            None => "not_run",
        };
        let empty = ReclaimOutcome::default();
        let out = result.unwrap_or(&empty);
        let mut event = obs::Event::new("router", "router.workspace_pressure")
            .req(self.req_id.0)
            .warn()
            .label("stage", stage)
            .label("cause", self.cause(result))
            .num("replica", replica.0.into())
            .num("node", self.node.0.into())
            .num("pool", pool.0.into())
            .num("kind", kind.0.into())
            .num("requested", self.requested.into())
            .num("available", self.available.into())
            .num("quota", self.quota.into())
            .num("growth_debt", self.growth_debt.into())
            .num("active_prefill_pages", self.active_prefill_pages.into())
            .num("queue_pinned_pages", self.queue_pinned_pages)
            .num("handoff_pinned_pages", self.handoff_pinned_pages)
            .num("moves_in_flight", stats.moves_in_flight.into())
            .num(
                "tickets_outstanding",
                stats.tickets_started - stats.tickets_committed - stats.tickets_aborted,
            )
            .label("reclaim_progress", progress)
            .num("nodes_scanned", out.nodes_scanned.into())
            .num("downstream_nodes", out.downstream_nodes.into())
            .num("freed", out.freed.into())
            .num("pages_removed", out.pages_removed.into())
            .num("pressure_pages_removed", out.pressure_pages_removed.into())
            .num("moves", out.moves.into())
            .num("tickets", out.tickets.into());
        if let Some(blocked) = out.blocked_pool() {
            event = event.num("blocked_pool", blocked.0.into());
        }
        if let Some(blocked) = out.blocked_kind {
            event = event.num("blocked_kind", blocked.0.into());
        }
        event.emit();
    }
}

impl<P: RouterPolicy> Router<P> {
    fn pressure(
        &mut self,
        key: LogKey,
        req_id: ReqId,
        requested: u32,
        available: u32,
        projected: bool,
    ) -> Option<Pressure> {
        let (_, replica, pool, kind) = key;
        let rep = self.cluster.replica(replica)?;
        // Sample queue-wide logical references once per poll, across all pressured replicas.
        let handoff_pinned_pages = *self.workspace.handoff_pages.get_or_insert_with(|| {
            self.decode_queue
                .tiers()
                .flat_map(|tier| self.decode_queue.iter_tier(tier))
                .map(|e| {
                    u64::from(
                        self.cache
                            .lease_capacity(e.handoff.prefill_lease)
                            .unwrap_or(e.handoff.sealed_pages),
                    )
                })
                .sum()
        });
        Some(Pressure {
            key,
            req_id,
            node: rep.node_id,
            requested,
            available,
            projected,
            quota: self.cache.pool_kind_quota(pool, kind).unwrap_or(0),
            growth_debt: self.cache.prefill_growth_debt(rep),
            active_prefill_pages: self
                .resources
                .get(&replica)
                .map_or(0, |r| r.active_prefill_pages),
            queue_pinned_pages: self.prefill_queue.pinned_pages(),
            handoff_pinned_pages,
        })
    }

    pub(super) fn note_shortage(
        &mut self,
        stage: &'static str,
        req_id: ReqId,
        replica: ReplicaId,
        plan: ReclaimPlan,
        available: u32,
        projected: bool,
    ) {
        let key = (stage, replica, plan.pool, plan.kind);
        if obs::enabled()
            && self.workspace.allow_log(key, Instant::now())
            && let Some(sample) = self.pressure(key, req_id, plan.target_free, available, projected)
        {
            self.workspace
                .reports
                .entry((plan.pool, plan.kind))
                .or_default()
                .push(sample);
        }
    }

    pub(super) fn report_pressure(&mut self, plan: ReclaimPlan, out: &ReclaimOutcome) {
        if let Some(samples) = self.workspace.reports.remove(&(plan.pool, plan.kind)) {
            for sample in samples {
                sample.emit(&self.cache, Some(out));
            }
        }
    }

    pub(super) fn prefill_shortage(
        &mut self,
        req_id: Option<ReqId>,
        replica: ReplicaId,
        required: u32,
        quota_free: Option<u32>,
    ) {
        let Some(rep) = self.cluster.replica(replica) else {
            return;
        };
        let pool = rep.workspace_pool;
        let kinds: Vec<_> = rep.domain.kinds_with(Coverage::EveryPage).collect();
        for kind in kinds {
            if let (Some(available), Some(req_id)) = (quota_free, req_id) {
                let key = ("prefill", replica, pool, kind);
                if obs::enabled()
                    && self.workspace.allow_log(key, Instant::now())
                    && let Some(mut sample) = self.pressure(key, req_id, required, available, false)
                {
                    if let Some(limit) = self
                        .resources
                        .get(&replica)
                        .and_then(|r| r.limits.prefill_pages)
                    {
                        sample.quota = sample.quota.min(limit);
                    }
                    sample.emit(&self.cache, None);
                }
                continue;
            }
            let available = self.cache.pool_kind_available(pool, kind).unwrap_or(0);
            if available < required {
                let target = required.min(self.cache.pool_kind_quota(pool, kind).unwrap_or(0));
                let mut plan = ReclaimPlan {
                    pool,
                    kind,
                    target_free: required,
                    max_nodes: 64,
                };
                if let Some(req_id) = req_id {
                    self.note_shortage("prefill", req_id, replica, plan, available, true);
                }
                if available < target {
                    plan.target_free = target;
                    self.request_reclaim(plan);
                } else {
                    self.report_pressure(
                        plan,
                        &ReclaimOutcome {
                            progress: ReclaimProgress::Impossible,
                            ..Default::default()
                        },
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
