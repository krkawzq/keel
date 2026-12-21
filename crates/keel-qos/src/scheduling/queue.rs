//! Weighted service is local to a shared Prefill pool. Different cache
//! domains can advance independently even when the tier names coincide.

use super::{PrefillSchedView, QosPolicy, QueuedPrefillView};
use crate::qos::{GroupConfig, QosConfig};
use keel_router::{CacheDomain, LeaseId, PrefillRequestDirective, ReplicaId, wire::RunPrefillCmd};
use keel_scheduling::service::{ServiceLedger, ServiceRound};
use std::cell::OnceCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::time::Duration;
mod migration;

fn worker_bound(step: u32, rate: u64) -> u64 {
    (u64::from(step) * 2).saturating_mul(rate)
}

#[derive(Debug, Clone)]
struct Pool {
    model: String,
    domain: CacheDomain,
    ledger: ServiceLedger,
    bound: u64,
}

#[derive(Debug, Clone)]
pub struct TierRouting {
    pub(super) slot_sources: HashMap<String, Vec<keel_router::policy::DecodeSlotSource>>,
    pub(super) config: QosConfig,
    groups: HashMap<String, usize>,
    directives: Vec<PrefillRequestDirective>,
    pools: Vec<Pool>,
    workers: HashMap<ReplicaId, (usize, u32, u64)>,
    pub(super) stats: Vec<keel_router::wire::PrefillPlanning>,
    cursor: usize,
}

impl TierRouting {
    fn new(config: QosConfig) -> Self {
        let groups = config
            .groups
            .iter()
            .enumerate()
            .map(|(i, g)| (g.tier.clone(), i))
            .collect();
        let directives = config
            .groups
            .iter()
            .map(|g| PrefillRequestDirective {
                group: config.budget(&g.tier),
                ..Default::default()
            })
            .collect();
        let mut slot_sources = HashMap::<_, Vec<_>>::new();
        for g in &config.groups {
            if let Some(sharing) = &g.decode.share_slots {
                slot_sources.entry(sharing.tier.clone()).or_default().push(
                    keel_router::policy::DecodeSlotSource {
                        owner: keel_router::TierId::new(&g.tier),
                        reserve: sharing.reserve,
                        max_slots: sharing.max_slots,
                    },
                );
            }
        }
        Self {
            slot_sources,
            stats: config
                .groups
                .iter()
                .map(|g| keel_router::wire::PrefillPlanning {
                    tier: keel_router::TierId::new(&g.tier),
                    ..Default::default()
                })
                .collect(),
            config,
            groups,
            directives,
            pools: Vec::new(),
            workers: HashMap::new(),
            cursor: 0,
        }
    }

    #[inline]
    fn group_index(&self, tier: &str) -> Option<usize> {
        // Tiny service tables fit in cache. Avoid hashing the same short
        // labels for every job in a long lane.
        if self.directives.len() <= 4 {
            self.config.groups.iter().position(|g| g.tier == tier)
        } else {
            self.groups.get(tier).copied()
        }
    }

    pub(super) fn group(&self, tier: &str) -> Option<&GroupConfig> {
        self.group_index(tier).map(|i| &self.config.groups[i])
    }

    pub(super) fn prepare(
        &self,
        job: &mut keel_router::PreprocessedJob,
    ) -> Result<(), keel_protocol::ApiError> {
        use keel_protocol::ApiError;
        let Some(group) = self.group(job.tier.as_str()) else {
            return Err(ApiError::bad_request(
                "unknown_tier",
                format!("unknown service tier '{}'", job.tier.as_str()),
            ));
        };
        job.priority = group.priority;
        // Incremental page demand depends on the selected producer's live residency.
        Ok(())
    }

    pub(super) fn dispatched(&mut self, cmd: &RunPrefillCmd) {
        let Some(budget) = cmd.directive.group else {
            return;
        };
        let Some(&(pool, step, _)) = self.workers.get(&cmd.replica_id) else {
            return;
        };
        let Some(active) = self.pools.get(pool) else {
            return;
        };
        let pt = active.domain.page_tokens.max(1);
        let cursor = cmd
            .restore_plan
            .as_ref()
            .map(|p| p.cursor)
            .or(cmd.restore_pos)
            .unwrap_or_else(|| u64::from(cmd.matched_pages) * u64::from(pt));
        self.reserve_suffix(
            pool,
            step,
            cmd.replica_id,
            cmd.lease,
            cmd.job.tokens.len() as u64,
            cursor,
            cmd.directive,
            budget.id,
        );
    }

    pub(super) fn resumed(
        &mut self,
        worker: ReplicaId,
        lease: LeaseId,
        prompt: u64,
        cursor: u64,
        directive: PrefillRequestDirective,
    ) {
        let Some(group) = directive.group else { return };
        let Some(&(pool, step, _)) = self.workers.get(&worker) else {
            return;
        };
        self.reserve_suffix(
            pool, step, worker, lease, prompt, cursor, directive, group.id,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn reserve_suffix(
        &mut self,
        pool: usize,
        step: u32,
        worker: ReplicaId,
        lease: LeaseId,
        prompt: u64,
        cursor: u64,
        directive: PrefillRequestDirective,
        group: u32,
    ) {
        let Some(group) = group
            .checked_sub(1)
            .map(|i| i as usize)
            .filter(|&i| i < self.config.groups.len())
        else {
            return;
        };
        let Some(pool) = self.pools.get_mut(pool) else {
            return;
        };
        let remaining = prompt.saturating_sub(cursor).max(1) as u32;
        let estimated = remaining.min(step).min(directive.chunk_limit());
        pool.ledger.reserve(
            lease.0,
            worker.0,
            group,
            directive
                .cost
                .work_ns(prompt.saturating_sub(u64::from(remaining)), estimated),
            directive.cost.work_ns(prompt, step).saturating_mul(2),
        );
    }

    pub(super) fn record(&mut self, worker: ReplicaId, group: u32, delta: u64) {
        if let Some(&(pool, ..)) = self.workers.get(&worker)
            && let Some(index) = group.checked_sub(1)
            && let Some(pool) = self.pools.get_mut(pool)
        {
            pool.ledger.record(worker.0, index as usize, delta);
        }
    }

    pub(super) fn release(&mut self, worker: ReplicaId, lease: LeaseId) {
        if let Some(&(pool, ..)) = self.workers.get(&worker)
            && let Some(pool) = self.pools.get_mut(pool)
        {
            pool.ledger.release(lease.0);
        }
    }

    /// Borrow the topology keys from this view. Clone a domain only when
    /// establishing a new pool. A returning worker receives only new deltas.
    fn refresh<'a>(
        &mut self,
        view: &'a PrefillSchedView<'a>,
        cost: &crate::cost::CostConfig,
    ) -> HashMap<(&'a str, &'a CacheDomain), OnceCell<usize>> {
        // For one stable pool the queue never needs a domain lookup table.
        // Registration, role changes or new coefficients force a fresh baseline.
        if let [pool] = self.pools.as_slice()
            && self.workers.len() == view.replicas.len()
            && view.replicas.iter().all(|r| {
                let profile = cost.profile(r);
                pool.model == r.model_id()
                    && pool.domain == r.domain
                    && self.workers.get(&r.id)
                        == Some(&(
                            0,
                            r.capabilities.max_batch_tokens,
                            profile.prefill_ns_per_token,
                        ))
            })
        {
            return HashMap::new();
        }
        let index: HashMap<_, _> = view
            .replicas
            .iter()
            .map(|r| ((r.model_id(), &r.domain), OnceCell::new()))
            .collect();
        // Assign offsets in retention order so surviving pools need one
        // topology lookup each. Only one ledger owns each model and domain.
        let mut next = 0;
        self.pools.retain_mut(|pool| {
            let Some(cell) = index.get(&(pool.model.as_str(), &pool.domain)) else {
                return false;
            };
            cell.set(next).expect("unique service pool");
            next += 1;
            pool.bound = 0;
            true
        });
        self.workers.clear();
        for r in view.replicas {
            // Every key was just collected from this immutable view.
            let id = index[&(r.model_id(), &r.domain)].get_or_init(|| {
                let i = self.pools.len();
                self.pools.push(Pool {
                    model: r.model_id().into(),
                    domain: r.domain.clone(),
                    ledger: ServiceLedger::new(self.config.groups.iter().map(|g| g.prefill.share)),
                    bound: 0,
                });
                i
            });
            let step = r.capabilities.max_batch_tokens;
            let rate = cost.profile(r).prefill_ns_per_token;
            let pool = &mut self.pools[*id];
            pool.bound = pool.bound.saturating_add(worker_bound(step, rate));
            self.workers.insert(r.id, (*id, step, rate));
        }
        for (i, pool) in self.pools.iter_mut().enumerate() {
            pool.ledger.retain_workers(|id| {
                self.workers
                    .get(&ReplicaId(id))
                    .is_some_and(|&(p, ..)| p == i)
            });
        }
        index
    }
}

impl QosPolicy {
    pub fn with_capacity_model(mut self, model: impl crate::CapacityModel + 'static) -> Self {
        self.planning.capacity = Some(std::sync::Arc::new(model));
        self
    }

    pub fn with_rebalance_policy(mut self, policy: impl crate::RebalancePolicy + 'static) -> Self {
        self.planning.rebalance = Some(std::sync::Arc::new(policy));
        self
    }

    /// Use the same workload estimator and limits for placement and capacity
    /// planning. A model can add response accounting independently afterwards.
    pub fn into_router(
        self,
        model: impl Into<crate::ModelScope>,
        config: keel_router::RouterConfig,
    ) -> Result<keel_router::Router<Self>, String> {
        let (policy, planner) = self.prepare_router(model, &config)?;
        let prefill = policy.prefill;
        let mut router =
            keel_router::Router::new(policy, config).with_prefill_assembly(Some(prefill));
        if let Some(planner) = planner {
            router.set_resource_policy(planner);
        }
        Ok(router)
    }

    /// Compile the planner without allocating a new router or touching live state.
    pub fn prepare_router(
        mut self,
        model: impl Into<crate::ModelScope>,
        config: &keel_router::RouterConfig,
    ) -> Result<(Self, Option<crate::QosPlanner>), String> {
        self.prefill.validate()?;
        self.cost.validate()?;
        self.selection.validate()?;
        self.planning.models = model.into();
        self.planning.models.validate()?;
        let planner = if let Some(state) = &self.qos {
            state.config.validate_queue(config)?;
            Some(
                crate::QosPlanner::with_planning(
                    self.planning.clone(),
                    state.config.clone(),
                    self.cost.clone(),
                )
                .with_optional_cost_model(self.cost_model.clone())
                .with_media_units(self.media_units),
            )
        } else {
            None
        };
        Ok((self, planner))
    }

    /// Group IDs are positional on the wire. Keep service forecasts and
    /// counters when updating an existing set of tiers in the same units.
    pub fn inherit_service(&mut self, previous: &mut Self) {
        let (Some(new), Some(old)) = (&mut self.qos, &mut previous.qos) else {
            return;
        };
        if !new
            .config
            .groups
            .iter()
            .map(|g| &g.tier)
            .eq(old.config.groups.iter().map(|g| &g.tier))
        {
            return;
        }
        std::mem::swap(&mut new.stats, &mut old.stats);
        new.cursor = old.cursor;
        new.workers = std::mem::take(&mut old.workers);
        new.pools = std::mem::take(&mut old.pools);
        for pool in &mut new.pools {
            pool.ledger
                .set_shares(new.config.groups.iter().map(|g| g.prefill.share));
        }
    }

    /// Validate before compiling directives, even when the policy runs
    /// without a resource planner or groups are disabled.
    pub fn with_qos(mut self, config: QosConfig) -> Result<Self, String> {
        config.validate()?;
        self.selection = config.selection;
        self.qos = (!config.groups.is_empty()).then(|| TierRouting::new(config));
        Ok(self)
    }
}

type Rank = (i128, Reverse<u64>);
// Equal ranks follow the input FIFO. The position also points to the
// queued request, avoiding a second ID in every heap entry.
type Candidate = Reverse<(Rank, usize)>;
type PlainCandidate = (
    i32,
    Reverse<u64>,
    Duration,
    u32,
    Reverse<keel_router::ReqId>,
    usize,
);

fn entry<'a>(
    q: &'a QueuedPrefillView<'_>,
    remaining: u32,
    limit_ms: Option<u64>,
) -> crate::QueueEntry<'a> {
    crate::QueueEntry {
        model: q.model_id,
        tier: q.tier,
        phase: crate::Phase::Prefill,
        prompt_tokens: q.prompt_tokens,
        remaining_tokens: remaining.max(1),
        waited: q.wait_time,
        wait_budget_left: limit_ms.map(|ms| Duration::from_millis(ms).saturating_sub(q.wait_time)),
    }
}

impl GroupConfig {
    /// Bound the advantage of a new arrival by two physical service turns.
    pub fn prefill_rank(&self, work_ns: u64, wait: Duration, step_ns: u64) -> Rank {
        let elapsed = wait.as_nanos().min(u128::from(u64::MAX)) as u64;
        let bounded = work_ns.min(step_ns.saturating_mul(2));
        (i128::from(bounded) - i128::from(elapsed), Reverse(elapsed))
    }
}

struct Lane {
    priority: i32,
    directive: PrefillRequestDirective,
    waiting: BinaryHeap<Candidate>,
}

struct PoolRound {
    lanes: Vec<Lane>,
    projected: ServiceRound,
    share_barrier: bool,
}

impl PoolRound {
    #[inline]
    fn pop(&mut self, policy: &QosPolicy) -> Option<(usize, PrefillRequestDirective)> {
        let i = if self.share_barrier {
            self.lanes
                .iter()
                .enumerate()
                .filter(|(_, lane)| !lane.waiting.is_empty())
                .min_by_key(|&(i, lane)| {
                    let work = self.projected.service(i);
                    if let Some(rule) = &policy.rules.fairness {
                        let group = &policy.qos.as_ref().unwrap().config.groups[i];
                        (
                            rule(crate::TierService {
                                tier: &group.tier,
                                priority: lane.priority,
                                weighted_work: work,
                                queued: lane.waiting.len(),
                            }),
                            work.to_bits(),
                        )
                    } else {
                        (
                            work.to_bits(),
                            (i64::from(i32::MAX) - i64::from(lane.priority)) as u64,
                        )
                    }
                })?
                .0
        } else {
            self.lanes
                .iter()
                .enumerate()
                .filter_map(|(i, lane)| {
                    let Reverse((rank, position)) = *lane.waiting.peek()?;
                    Some((i, (rank, Reverse(lane.priority), position)))
                })
                .min_by_key(|&(_, key)| key)?
                .0
        };
        let lane = &mut self.lanes[i];
        let Reverse((_, index)) = lane.waiting.pop()?;
        Some((index, lane.directive))
    }
}

pub(super) struct Order<'a> {
    queued: &'a [QueuedPrefillView<'a>],
    plain: BinaryHeap<PlainCandidate>,
    pools: VecDeque<PoolRound>,
}

impl<'a> Order<'a> {
    pub(super) fn new(
        state: Option<&mut TierRouting>,
        view: &'a PrefillSchedView<'a>,
        cost: &crate::cost::CostConfig,
        rules: &crate::SelectionRules,
        models: &crate::ModelScope,
        eligible: impl Fn(&QueuedPrefillView<'_>) -> bool,
    ) -> Self {
        let queued = view.queued;
        let Some(state) = state else {
            let plain = queued
                .iter()
                .enumerate()
                .filter(|(_, q)| models.contains(q.model_id) && eligible(q))
                .map(|(i, q)| {
                    (
                        q.priority,
                        Reverse(rules.queue.as_ref().map_or(0, |rank| {
                            let pt = q
                                .domain
                                .map_or(view.replicas[0].domain.page_tokens, |d| d.page_tokens);
                            rank(entry(
                                q,
                                q.prompt_tokens
                                    .saturating_sub(q.prefix_hit.usable_pages.saturating_mul(pt)),
                                None,
                            ))
                        })),
                        q.wait_time,
                        q.prefix_hit.usable_pages,
                        Reverse(q.req_id),
                        i,
                    )
                })
                .collect();
            return Self {
                queued,
                plain,
                pools: VecDeque::new(),
            };
        };
        let index = state.refresh(view, cost);
        // Use a common clock within each pool, including on topology cache hits.
        let mut clocks = vec![None; state.pools.len()];
        for &r in view.replicas {
            let Some(&(pool, ..)) = state.workers.get(&r.id) else {
                continue;
            };
            let profile = cost.profile(r);
            let step = r.capabilities.max_batch_tokens.max(1);
            let step_ns = profile
                .step_curve(r.load.sched.prefill_timing, step)
                .work_ns(0, step)
                .saturating_add(u64::from(profile.prefill_setup_us) * 1000);
            let key = (step_ns, r.id);
            if clocks[pool].is_none_or(|(best, _)| key < best) {
                clocks[pool] = Some((key, (r, profile)));
            }
        }
        let groups = state.config.groups.len();
        // Scope is a property of the pool. A model allowlist need only
        // be consulted once per pool, even for a long homogeneous queue.
        let single = match state.pools.as_slice() {
            [p] if models.contains(&p.model) => Some(view.replicas[0]),
            [_] => {
                return Self {
                    queued,
                    plain: BinaryHeap::new(),
                    pools: VecDeque::new(),
                };
            }
            _ => None,
        };
        let capacity = queued.len().div_ceil(groups * state.pools.len());
        let mut waiting: Vec<Vec<_>> = (0..state.pools.len())
            .map(|_| {
                (0..groups)
                    .map(|_| Vec::<Candidate>::with_capacity(capacity))
                    .collect()
            })
            .collect();
        for (position, q) in queued.iter().enumerate() {
            let Some(group) = state.group_index(q.tier.as_str()) else {
                continue;
            };
            if !eligible(q) {
                state.stats[group].handoff_blocked += 1;
                continue;
            }
            let pool = if let Some(only) = single {
                (q.model_id == only.model_id()
                    && q.domain
                        .is_none_or(|d| std::ptr::eq(d, &only.domain) || d == &only.domain))
                .then_some(0)
            } else if !models.contains(q.model_id) {
                None
            } else if let Some(domain) = q.domain {
                index
                    .get(&(q.model_id, domain))
                    .and_then(OnceCell::get)
                    .copied()
            } else if let Some(replica) = q.placed {
                state.workers.get(&replica).map(|&(pool, ..)| pool)
            } else {
                state.pools.iter().position(|p| p.model == q.model_id)
            };
            let Some(pool) = pool else {
                state.stats[group].no_route += 1;
                continue;
            };
            let pt = state.pools[pool].domain.page_tokens.max(1);
            let remaining = q
                .prompt_tokens
                .saturating_sub(q.prefix_hit.usable_pages.saturating_mul(pt));
            let cfg = &state.config.groups[group];
            let rows = remaining.max(1);
            let start = u64::from(q.prompt_tokens.saturating_sub(rows));
            let Some(((step_ns, _), (reference, profile))) = clocks.get(pool).copied().flatten()
            else {
                state.stats[group].no_route += 1;
                continue;
            };
            let mut rank = cfg.prefill_rank(
                profile.span_ns(reference, start, rows),
                q.wait_time,
                step_ns,
            );
            if let Some(custom) = &rules.queue {
                rank.0 = i128::from(custom(entry(q, remaining, cfg.max_queue_wait_ms)));
            }
            waiting[pool][group].push(Reverse((rank, position)));
        }

        // Heapify once in linear time. Only visited candidates incur log(N)
        // extraction cost, and a blocked prefix never hides the rest of a lane.
        let share_barrier = state.config.prefill_share_barrier;
        let inactive = (!share_barrier).then(|| vec![false; groups]);
        let mut pools = VecDeque::with_capacity(state.pools.len());
        for (pool, items) in state.pools.iter_mut().zip(waiting) {
            let demand: Vec<_> = items.iter().map(|v| !v.is_empty()).collect();
            let projected = pool
                .ledger
                .round(inactive.as_deref().unwrap_or(&demand), pool.bound);
            if !demand.contains(&true) {
                continue;
            }
            let lanes = items
                .into_iter()
                .enumerate()
                .map(|(i, v)| Lane {
                    priority: state.config.groups[i].priority,
                    directive: state.directives[i],
                    waiting: BinaryHeap::from(v),
                })
                .collect();
            pools.push_back(PoolRound {
                lanes,
                projected,
                share_barrier,
            });
        }
        if pools.len() > 1 {
            pools.rotate_left(state.cursor % pools.len());
        }
        state.cursor = state.cursor.wrapping_add(1);
        Self {
            queued,
            plain: BinaryHeap::new(),
            pools,
        }
    }

    #[inline]
    pub(super) fn pop(
        &mut self,
        policy: &QosPolicy,
    ) -> Option<(&'a QueuedPrefillView<'a>, PrefillRequestDirective)> {
        if self.pools.is_empty() {
            return Some((&self.queued[self.plain.pop()?.5], Default::default()));
        }
        // No candidate enters a pool during a planning pass. Retire each
        // empty pool once so a long tail cannot repeatedly probe all peers.
        while let Some(pool) = self.pools.front_mut() {
            if let Some((i, directive)) = pool.pop(policy) {
                if self.pools.len() > 1 {
                    self.pools.rotate_left(1);
                }
                return Some((&self.queued[i], directive));
            }
            self.pools.pop_front();
        }
        None
    }

    #[inline]
    pub(super) fn project(
        &mut self,
        directive: &PrefillRequestDirective,
        start: u64,
        remaining: u32,
        step: u32,
    ) {
        if let Some(b) = directive.group {
            let pool = self
                .pools
                .back_mut()
                .expect("grouped candidate has a service pool");
            if pool.share_barrier {
                let work = remaining.max(1).min(step).min(directive.chunk_limit());
                // The pool that supplied the last candidate just took its turn.
                pool.projected
                    .charge((b.id - 1) as usize, directive.cost.work_ns(start, work));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_service_groups_and_workers_cannot_debit_a_pool() {
        let mut state = TierRouting::new(QosConfig {
            groups: vec![GroupConfig::default()],
            ..Default::default()
        });
        state.pools.push(Pool {
            model: "model".into(),
            domain: CacheDomain {
                cache_compat: 1,
                page_tokens: 16,
                kinds: vec![],
            },
            ledger: ServiceLedger::new([1]),
            bound: 1_000,
        });
        for group in [0, 2] {
            state.reserve_suffix(
                0,
                16,
                ReplicaId(1),
                LeaseId(1),
                16,
                0,
                PrefillRequestDirective::default(),
                group,
            );
        }
        state.workers.insert(ReplicaId(2), (1, 16, 1));
        state.record(ReplicaId(2), 1, 17);
        state.release(ReplicaId(2), LeaseId(1));
        assert_eq!(state.pools[0].ledger.round(&[true], 1000).service(0), 0.);
    }

    #[test]
    fn queue_finish_prices_the_cursor_and_guarantees_progress_with_bounded_work() {
        let g = GroupConfig::default();
        let c = keel_scheduling::PrefillCost {
            base_ns: 15000,
            context_ns_per_128k: 600,
        };
        let rank =
            |p, n, ms| g.prefill_rank(c.work_ns(p, n), Duration::from_millis(ms), 250_000_000);
        assert!(rank(0, 64, 0) < rank(524288, 64, 0));
        assert!(rank(524288, 64, 100) < rank(0, 64, 0));
        for step_ns in [10_000_000, 175_000_000, 800_000_000] {
            let wait = Duration::from_nanos(step_ns * 2);
            assert!(
                g.prefill_rank(u64::MAX, wait, step_ns)
                    < g.prefill_rank(0, Duration::ZERO, step_ns)
            );
        }
        for rows in [131072, 262144, 524288, 1048576] {
            assert!(rank(0, 64, 0) < rank(0, rows, 499));
            assert!(rank(0, rows, 500) < rank(0, 64, 0));
            assert!(rank(0, rows, 501) < rank(0, rows, 500));
        }
    }
}
