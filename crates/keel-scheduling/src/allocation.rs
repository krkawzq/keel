//! Bounded weighted service with two levels of deficit accounting.
//! A plan is speculative until its caller commits the subset actually submitted.
use crate::{PrefillAssemblyConfig, PrefillRequestDirective};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Debug)]
pub struct ChunkRequest {
    pub id: u64,
    pub start: u64,
    pub remaining: u32,
    pub directive: PrefillRequestDirective,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkAllocation {
    pub id: u64,
    pub rows: u32,
}

/// Divide a budget in proportion to positive weights, returning capped excess
/// to the unsaturated participants. Fractional amounts are kept until alignment.
pub fn weighted_shares(total: u32, demands: &[(f64, u32)]) -> Vec<f64> {
    let demands: Vec<_> = demands.iter().map(|&(w, n)| (w, f64::from(n))).collect();
    fill(f64::from(total), &demands)
}

fn fill(total: f64, demands: &[(f64, f64)]) -> Vec<f64> {
    let mut order: Vec<_> = demands
        .iter()
        .enumerate()
        .filter(|(_, (w, cap))| *cap > 0. && w.is_finite() && *w > 0.)
        .map(|(i, &(w, cap))| (i, w.clamp(1e-32, 1e32), cap))
        .collect();
    order.sort_by(|&(_, wa, ca), &(_, wb, cb)| (ca / wa).total_cmp(&(cb / wb)));
    // Suffix sums avoid subtracting a very large capped weight from a small remainder.
    let mut suffix = vec![0.; order.len() + 1];
    for i in (0..order.len()).rev() {
        suffix[i] = suffix[i + 1] + order[i].1;
    }
    let mut left = total;
    let mut out = vec![0.; demands.len()];
    for (i, &(id, weight, cap)) in order.iter().enumerate() {
        let scale = left / suffix[i];
        if scale * weight < cap {
            // All remaining requests are unsaturated. Use one multiplier so
            // equal weights tie exactly when the scheduler ranks their shares.
            for &(j, w, limit) in &order[i..] {
                out[j] = (scale * w).min(limit);
            }
            break;
        }
        out[id] = cap;
        left -= cap;
    }
    out
}

/// Allocate indivisible slots in proportion to available capacity. Use the
/// largest remainders, then the caller's stable key, to resolve rounding.
/// The result follows input order and sums to min(total, summed capacity).
pub fn proportional_slots<K: Ord>(total: u32, capacities: &[(K, u32)]) -> Vec<u32> {
    let room: u64 = capacities.iter().map(|(_, n)| u64::from(*n)).sum();
    if u64::from(total) >= room {
        return capacities.iter().map(|(_, n)| *n).collect();
    }
    let mut slots = vec![0; capacities.len()];
    if total == 0 {
        return slots;
    }
    let mut left = total;
    let mut fractions = Vec::new();
    for (i, (key, cap)) in capacities.iter().enumerate() {
        let numerator = u64::from(*cap) * u64::from(total);
        slots[i] = (numerator / room) as u32;
        left -= slots[i];
        let fraction = numerator % room;
        if fraction != 0 {
            fractions.push((std::cmp::Reverse(fraction), key, i));
        }
    }
    if left > 0 {
        fractions.sort_unstable();
        for (_, _, i) in fractions.into_iter().take(left as usize) {
            slots[i] += 1;
        }
    }
    slots
}

/// Fluid service consumed by a job by the time a job of cost `incoming` finishes.
/// For alpha < 1, remaining work raised to (1-alpha) moves at a common speed.
pub fn completion_ns(jobs: &[u64], incoming: u64, exponent: f64) -> u64 {
    if incoming == 0 {
        return 0;
    }
    let alpha = valid_exponent(exponent);
    let q = incoming as f64;
    let mut total = q;
    for &cost in jobs {
        let c = cost as f64;
        total += if cost <= incoming || alpha == 1. {
            c
        } else if alpha == 0. {
            q
        } else if alpha == 0.5 {
            2. * q.sqrt() * c.sqrt() - q
        } else {
            // log1p and expm1 preserve small differences at extreme cost ratios.
            let beta = 1. - alpha;
            -c * ((-(q / c).powf(beta)).ln_1p() / beta).exp_m1()
        };
    }
    total.ceil() as u64
}

fn valid_exponent(alpha: f64) -> f64 {
    if alpha.is_finite() {
        alpha.clamp(-1., 1.)
    } else {
        0.5
    }
}

/// Solve the finite service window for simultaneous, continuously reweighted jobs.
/// Costs and budget are nanoseconds. A caller may spend less if demand runs out.
pub fn window_costs(jobs: &[u64], budget: u64, exponent: f64) -> Vec<f64> {
    let inputs: Vec<_> = jobs.iter().map(|&c| (c as f64, c as f64)).collect();
    solve(&inputs, budget as f64, exponent)
}

/// Each input is (remaining work, feasible work in the window). Chunk
/// limits constrain service, but must not lower the cost used for weighting.
fn solve(jobs: &[(f64, f64)], budget: f64, exponent: f64) -> Vec<f64> {
    if jobs.iter().map(|&(_, cap)| cap).sum::<f64>() <= budget {
        return jobs.iter().map(|&(_, cap)| cap).collect();
    }
    if budget <= 0. {
        return vec![0.; jobs.len()];
    }
    let alpha = valid_exponent(exponent);
    if alpha == 1. {
        return fill(budget, jobs);
    }
    if alpha == 0. {
        return fill(
            budget,
            &jobs.iter().map(|&(_, cap)| (1., cap)).collect::<Vec<_>>(),
        );
    }
    if alpha == 0.5 {
        // At common progress z, each active job spends 2 sqrt(C) z - z².
        // Remove jobs reaching a cap before z and solve the smaller quadratic.
        let mut roots: Vec<_> = jobs
            .iter()
            .filter(|(_, cap)| *cap > 0.)
            .map(|&(cost, cap)| {
                let root = cost.sqrt();
                (cap / (root + (cost - cap).sqrt()), root, cap)
            })
            .collect();
        roots.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut sum: f64 = roots.iter().map(|x| x.1).sum();
        let mut left = budget;
        let mut z = 0.;
        for (i, &(limit, root, cap)) in roots.iter().enumerate() {
            let n = (roots.len() - i) as f64;
            z = left / (sum + (sum * sum - n * left).max(0.).sqrt());
            if z <= limit {
                break;
            }
            sum -= root;
            left -= cap;
        }
        return jobs
            .iter()
            .map(|&(cost, cap)| {
                let root = cost.sqrt();
                if root <= z {
                    cap
                } else {
                    (z * (2. * root - z)).min(cap)
                }
            })
            .collect();
    }

    let beta = 1. - alpha;
    let advance =
        |c: f64, p: f64, amount: f64| -p * (beta * (-amount / c).max(-1.).ln_1p()).exp_m1();
    let powers: Vec<_> = jobs.iter().map(|&(c, _)| c.powf(beta)).collect();
    let spend = |(c, cap): (f64, f64), p: f64, z: f64| {
        if z >= p {
            cap
        } else {
            (-c * ((-z / p).ln_1p() / beta).exp_m1()).min(cap)
        }
    };
    // Bound the search by saturating jobs in the order they hit their caps.
    // This keeps the interval tight when a large job coexists with tiny ones.
    let mut order: Vec<_> = jobs
        .iter()
        .zip(&powers)
        .filter(|&(&(_, cap), _)| cap > 0.)
        .map(|(&(c, cap), &p)| (advance(c, p, cap), c, cap, p))
        .collect();
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut lo = 0.;
    let mut hi = f64::INFINITY;
    let mut previous: f64 = 0.;
    let mut left = budget;
    for (z, c, cap, p) in order {
        if cap >= budget {
            hi = hi.min(advance(c, p, budget));
        }
        if left > 0. && cap >= left {
            hi = hi.min(previous.max(advance(c, p, left)));
        }
        left -= cap;
        previous = z;
    }
    hi = hi.min(previous);
    for _ in 0..56 {
        let mid = (lo + hi) * 0.5;
        let sum: f64 = jobs
            .iter()
            .zip(&powers)
            .map(|(&job, &p)| spend(job, p, mid))
            .sum();
        if (sum - budget).abs() <= 1e-13 * budget {
            hi = mid;
            break;
        }
        if sum < budget {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    jobs.iter()
        .zip(&powers)
        .map(|(&job, &p)| spend(job, p, hi))
        .collect()
}

/// The next proposal includes every ready request, even if its context
/// cannot execute with the chosen members. Only submitted work settles debt.
#[derive(Clone, Debug, Default)]
pub struct ChunkAllocator {
    group_credit: HashMap<Option<u32>, f64>,
    request_credit: HashMap<u64, f64>,
    pending: Vec<Member>,
    refill_order: Vec<usize>,
    group_targets: HashMap<Option<u32>, f64>,
    step: f64,
}

#[derive(Clone, Debug)]
struct Member {
    request: ChunkRequest,
    cap: u32,
    minimum: u32,
    rows: u32,
    demand: f64,
    packet: f64,
    window: f64,
    fraction: f64,
    target: f64,
}

fn aligned(start: u64, rows: u32, remaining: u32, page: u32) -> u32 {
    if rows == remaining {
        return rows;
    }
    let offset = ((start % u64::from(page) + u64::from(rows)) % u64::from(page)) as u32;
    rows.saturating_sub(offset)
}

impl Member {
    fn new(request: ChunkRequest, tokens: u32, page: u32, cfg: PrefillAssemblyConfig) -> Self {
        let d = request.directive;
        let cap = request.remaining.min(tokens).min(d.chunk_limit());
        let min = d.min_chunk_tokens.unwrap_or(cfg.min_chunk_tokens);
        let min = if min == 0 { page } else { min }.min(cap);
        let pad = (u64::from(page)
            - (request.start % u64::from(page) + u64::from(min)) % u64::from(page))
            % u64::from(page);
        let minimum = min.saturating_add(pad as u32).min(cap);
        let cap = aligned(request.start, cap, request.remaining, page).max(minimum);
        Self {
            request,
            cap,
            minimum,
            rows: 0,
            demand: d.cost.work_ns(request.start, request.remaining) as f64,
            packet: d.cost.work_ns(request.start, cap) as f64,
            window: d.cost.work_ns(
                request.start,
                request
                    .remaining
                    .min(cap.saturating_mul(cfg.planning_horizon_steps.clamp(1, 64))),
            ) as f64,
            fraction: 0.,
            target: 0.,
        }
    }

    fn cost(&self, rows: u32) -> f64 {
        self.request
            .directive
            .cost
            .work_ns(self.request.start, rows) as f64
    }

    fn accrue(&mut self, fraction: f64, step: f64, credits: &HashMap<u64, f64>) {
        self.fraction = fraction;
        let prior = credits.get(&self.request.id).copied().unwrap_or_default();
        self.target = step * fraction + prior.max(-self.packet);
    }

    fn group(&self) -> Option<u32> {
        self.request.directive.group.map(|g| g.id)
    }

    fn pack(&mut self, room: u32, page: u32, budget: Option<f64>) -> u32 {
        let req = self.request;
        let limit = self.cap.min(self.rows.saturating_add(room));
        if limit < self.minimum {
            return 0;
        }
        let rows = match budget {
            None => limit,
            Some(b) => req
                .directive
                .cost
                .rows_for(req.start, b.round() as u64, limit),
        };
        let rows = aligned(req.start, rows, req.remaining, page).max(self.minimum);
        let extra = rows.saturating_sub(self.rows);
        self.rows += extra;
        extra
    }
}

#[derive(Default)]
struct Region {
    grant: f64,
    fraction: f64,
    share: u32,
    demand: f64,
    packet: f64,
    members: Vec<usize>,
    target: f64,
}

// A short suffix can earn its entire window while waiting for a seat.
// Beyond full funding, compare credit in common step units. Otherwise
// a tiny window can outrank even the two-step credit ceiling forever.
fn service_score(target: f64, fraction: f64, window: f64, step: f64) -> f64 {
    if target <= 0. {
        return target / window;
    }
    let credit = (target / step - fraction).max(0.);
    (target / window).clamp(credit, credit + 1.)
}

impl ChunkAllocator {
    pub fn discard(&mut self) {
        self.pending.clear();
        self.refill_order.clear();
        self.group_targets.clear();
    }

    /// Plan one physical step from a rolling horizon. Request IDs are unique.
    /// Temporal fairness is measured in estimated work, while step and page
    /// limits apply to rows. No future launch is committed here.
    pub fn plan_window(
        &mut self,
        tokens: u32,
        max_members: usize,
        page: u32,
        ready: &[ChunkRequest],
        cfg: PrefillAssemblyConfig,
    ) -> Vec<ChunkAllocation> {
        self.discard();
        let max_members = if cfg.max_concurrent_prefills == 0 {
            max_members
        } else {
            max_members.min(cfg.max_concurrent_prefills as usize)
        };
        if tokens == 0 || max_members == 0 || ready.is_empty() {
            return Vec::new();
        }
        let page = page.max(1);
        let horizon = cfg.planning_horizon_steps.clamp(1, 64);
        if let [r] = ready
            && r.remaining > 0
            && r.directive.group.is_none_or(|g| g.share > 0)
        {
            // One eligible job needs neither a virtual solve nor a sort.
            let mut m = Member::new(*r, tokens, page, cfg);
            m.rows = m.cap;
            self.pending.push(m);
            return vec![ChunkAllocation {
                id: r.id,
                rows: self.pending[0].rows,
            }];
        }
        let mut groups = BTreeMap::<Option<u32>, Region>::new();
        let mut capacity = 0.;
        let mut rows = 0.;
        for &r in ready {
            let share = r.directive.group.map_or(1, |g| g.share);
            if share == 0 || r.remaining == 0 {
                continue;
            }
            let m = Member::new(r, tokens, page, cfg);
            let g = groups.entry(m.group()).or_default();
            g.share = g.share.max(share);
            g.demand += m.window;
            g.packet += m.packet;
            capacity += m.packet;
            rows += f64::from(m.cap);
            g.members.push(self.pending.len());
            self.pending.push(m);
        }
        if self.pending.is_empty() {
            return Vec::new();
        }
        // Predict a full step from the mean unit cost of actual runnable spans.
        // Reconcile against the integral of the submitted spans on commit.
        self.step = capacity * (f64::from(tokens) / rows).min(1.);
        let horizon_cost = self.step * f64::from(horizon);
        let claims: Vec<_> = groups
            .values()
            .map(|g| (f64::from(g.share), g.demand))
            .collect();
        let grants = fill(horizon_cost, &claims);
        let total: f64 = grants.iter().sum();
        for ((id, g), grant) in groups.iter_mut().zip(grants) {
            let fraction = grant / total;
            g.grant = grant;
            g.fraction = fraction;
            // No ready set inherits more than one current packet of
            // historical debt when a large job departs or reaches its tail.
            let prior = self.group_credit.get(id).copied().unwrap_or_default();
            g.target = self.step * fraction + prior.max(-g.packet);
            self.group_targets.insert(*id, g.target);
            if let [i] = g.members.as_slice() {
                self.pending[*i].accrue(fraction, self.step, &self.request_credit);
                continue;
            }
            let jobs: Vec<_> = g
                .members
                .iter()
                .map(|&i| (self.pending[i].demand, self.pending[i].window))
                .collect();
            let costs = solve(&jobs, grant, cfg.cost_exponent);
            let normalizer: f64 = costs.iter().sum();
            for (&idx, cost) in g.members.iter().zip(costs) {
                self.pending[idx].accrue(
                    fraction * cost / normalizer,
                    self.step,
                    &self.request_credit,
                );
            }
            // Rank by the fraction of each feasible window the member has
            // earned. Dividing a finite grant by H on every replan would
            // repeatedly defer its last rows even with space to finish.
            let score =
                |m: &Member| service_score(m.target, m.fraction, m.window.min(total), self.step);
            g.members.sort_unstable_by(|&i, &j| {
                let (a, b) = (&self.pending[i], &self.pending[j]);
                score(b)
                    .total_cmp(&score(a))
                    .then_with(|| a.request.id.cmp(&b.request.id))
            });
        }
        let mut regions: Vec<_> = groups.into_values().collect();
        let score =
            |g: &Region| service_score(g.target, g.fraction, g.demand.min(total), self.step);
        regions.sort_by(|a, b| score(b).total_cmp(&score(a)));
        let mut left = tokens;
        let mut members = max_members;
        let mut selected = Vec::new();
        // Bound the advance across all tiers so a stream of new short
        // requests cannot continuously displace the earned window grants.
        let mut finish_left = self.step * 0.25;
        let mut earned_finish = true;
        // Delaying expansion keeps a later Early member eligible for backfill
        // when the physical planner trims Late rows.
        #[derive(Clone, Copy, PartialEq)]
        enum Pass {
            Minimum,
            Finish,
            Window,
            Spare,
        }
        for pass in [Pass::Minimum, Pass::Finish, Pass::Window, Pass::Spare] {
            for g in &regions {
                let advance = if g.demand <= g.grant {
                    (g.grant - self.step * g.fraction).max(0.)
                } else {
                    0.
                };
                let mut target = g.target + advance;
                if matches!(pass, Pass::Finish | Pass::Window) {
                    target -= g
                        .members
                        .iter()
                        .map(|&i| self.pending[i].cost(self.pending[i].rows))
                        .sum::<f64>();
                }
                for &idx in &g.members {
                    if left == 0 {
                        break;
                    }
                    let m = &mut self.pending[idx];
                    if m.rows == 0 && members == 0 {
                        continue;
                    }
                    if pass != Pass::Spare
                        && !selected.is_empty()
                        && (target <= 0. || m.target <= 0.)
                    {
                        continue;
                    }
                    let first = m.rows == 0;
                    let allowance = m.target + (total - self.step).max(0.) * m.fraction;
                    let before = m.cost(m.rows);
                    let budget = match pass {
                        Pass::Minimum => Some(0.),
                        Pass::Finish => {
                            // Pay for a small final suffix in one launch when the
                            // tier has credit. Leave every competing minimum intact.
                            if first
                                || m.cap != m.request.remaining
                                || m.rows == m.cap
                                || m.cap - m.rows > left
                                || m.packet - before > target
                            {
                                continue;
                            }
                            let extra = m.packet - before;
                            if extra <= finish_left {
                                finish_left -= extra;
                            } else if earned_finish
                                && m.packet <= self.step * 0.25
                                && m.packet <= m.target
                                && extra <= target - advance
                            {
                                // Allow one fully funded suffix beyond the advance
                                // pool. Competing minima and tier credit stay intact.
                                earned_finish = false;
                            } else {
                                continue;
                            }
                            None
                        }
                        Pass::Window => Some(allowance.min(before + target)),
                        Pass::Spare => None,
                    };
                    let spent = m.pack(left, page, budget);
                    target -= m.cost(m.rows) - before;
                    if spent == 0 {
                        continue;
                    }
                    if first {
                        members -= 1;
                        selected.push(idx);
                    }
                    left -= spent;
                }
            }
        }
        // Preserve the same inter-group and intra-group credit order for physical refill.
        if selected.len() < self.pending.len() {
            self.refill_order.extend(
                regions
                    .iter()
                    .flat_map(|g| g.members.iter().copied())
                    .filter(|&i| self.pending[i].rows == 0),
            );
        }
        selected
            .into_iter()
            .map(|i| ChunkAllocation {
                id: self.pending[i].request.id,
                rows: self.pending[i].rows,
            })
            .collect()
    }

    /// Unselected positive-share requests in service order with their minimum and cap.
    /// They belong to the same tentative window as the first physical pack.
    pub fn refill_candidates(&self) -> impl Iterator<Item = (u64, u32, u32)> + '_ {
        self.refill_order.iter().map(|&i| {
            let m = &self.pending[i];
            (m.request.id, m.minimum, m.cap)
        })
    }

    pub fn submitted(&mut self, actual: &[ChunkAllocation]) {
        self.submitted_rows(actual.iter().map(|c| (c.id, c.rows)));
    }

    /// Late filtering may change both membership and row counts. Any
    /// retained member can absorb spare rows subject to its original cap.
    pub fn submitted_rows(&mut self, actual: impl IntoIterator<Item = (u64, u32)>) {
        if self.pending.is_empty() {
            return;
        }
        if let [m] = self.pending.as_slice() {
            if actual
                .into_iter()
                .any(|(id, n)| n > 0 && id == m.request.id)
            {
                // A solo service interval has no other claimant.
                self.group_credit.clear();
                self.request_credit.clear();
            }
            self.discard();
            return;
        }
        let rows: HashMap<_, _> = actual.into_iter().collect();
        let mut total = 0.;
        for m in &mut self.pending {
            // Physical refill may submit a claimant with no initial row assignment.
            m.rows = rows.get(&m.request.id).copied().unwrap_or(0).min(m.cap);
            total += m.cost(m.rows);
        }
        if total > 0. {
            // A completed member must not erase its group's balance.
            std::mem::swap(&mut self.group_credit, &mut self.group_targets);
            self.request_credit.clear();
            let bound = 2. * self.step.max(total);
            for m in &self.pending {
                let balance = m.target + (total - self.step) * m.fraction - m.cost(m.rows);
                self.request_credit
                    .insert(m.request.id, balance.clamp(-bound, bound));
                *self.group_credit.get_mut(&m.group()).unwrap() +=
                    (total - self.step) * m.fraction - m.cost(m.rows);
            }
            for value in self.group_credit.values_mut() {
                *value = value.clamp(-bound, bound);
            }
        }
        self.discard();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GroupBudget;

    #[test]
    fn equal_uncapped_demands_keep_exact_ties_after_saturation() {
        let mut demands = vec![(1489_f64.sqrt(), 1489); 48];
        demands.push((100., 64));
        for budget in [16384, 16448] {
            let shares = weighted_shares(budget, &demands);
            assert_eq!(shares[48], 64.);
            assert!(shares[..48].iter().all(|&s| s == shares[0]));
            assert!((shares.iter().sum::<f64>() - f64::from(budget)).abs() < 1e-9);
        }
    }

    #[test]
    fn integer_slots_respect_caps_and_stable_ties_even_at_large_widths() {
        assert_eq!(proportional_slots(1, &[(3, 5), (2, 5), (1, 5)]), [0, 0, 1]);
        assert_eq!(proportional_slots(7, &[(1, 3), (2, 5), (3, 8)]), [1, 2, 4]);
        assert_eq!(
            proportional_slots(u32::MAX, &[(1, u32::MAX), (2, u32::MAX)]),
            [1 << 31, (1 << 31) - 1]
        );
        for total in 0..64 {
            let caps = [(1, 0), (2, 11), (3, 13), (4, 19)];
            let slots = proportional_slots(total, &caps);
            assert_eq!(slots.iter().sum::<u32>(), total.min(43));
            assert!(slots.iter().zip(caps).all(|(n, (_, cap))| *n <= cap));
        }
    }

    fn req(id: u64, group: u32, share: u32) -> ChunkRequest {
        ChunkRequest {
            id,
            start: 0,
            remaining: 100_000,
            directive: PrefillRequestDirective {
                min_chunk_tokens: Some(64),
                group: Some(GroupBudget { id: group, share }),
                ..Default::default()
            },
        }
    }

    #[test]
    fn scarce_members_and_tiny_shares_make_progress_through_deficits() {
        let mut a = ChunkAllocator::default();
        let ready = [req(1, 1, 99), req(2, 1, 99), req(3, 2, 1)];
        let mut rows = [0; 4];
        for _ in 0..1000 {
            let plan = a.plan_window(512, 1, 64, &ready, Default::default());
            assert_eq!(plan.len(), 1);
            assert_eq!(plan[0].rows, 512);
            rows[plan[0].id as usize] += 1;
            a.submitted(&plan);
        }
        assert_eq!(rows, [0, 495, 495, 10]);
    }

    #[test]
    fn physical_refill_debits_only_the_submitted_claimant() {
        let mut a = ChunkAllocator::default();
        let ready = [req(1, 1, 1), req(2, 2, 1), req(3, 3, 0)];
        let plan = a.plan_window(512, 1, 64, &ready, Default::default());
        assert_eq!(plan[0].id, 1);
        assert_eq!(a.refill_candidates().collect::<Vec<_>>(), [(2, 64, 512)]);
        a.discard();
        assert!(a.request_credit.is_empty() && a.group_credit.is_empty());
        assert_eq!(a.plan_window(512, 1, 64, &ready, Default::default()), plan);
        a.submitted_rows([(2, 128)]);
        assert_eq!(a.request_credit[&1], 64.);
        assert_eq!(a.request_credit[&2], -64.);
        assert_eq!(a.group_credit[&Some(2)], -64.);
    }

    #[test]
    fn only_retained_members_are_charged_and_replans_are_free() {
        let mut a = ChunkAllocator::default();
        let ready = [req(1, 1, 1), req(2, 2, 1)];
        let planned = a.plan_window(1024, 2, 64, &ready, Default::default());
        assert_eq!(
            planned,
            a.plan_window(1024, 2, 64, &ready, Default::default())
        );
        a.submitted(&planned[..1]);
        let next = a.plan_window(1024, 2, 64, &ready, Default::default());
        assert_eq!(
            next[0],
            ChunkAllocation {
                id: planned[1].id,
                rows: 768
            }
        );
        assert_eq!(
            next[1],
            ChunkAllocation {
                id: planned[0].id,
                rows: 256
            }
        );
    }

    #[test]
    fn early_backfill_charges_the_actual_rows_against_group_credit() {
        let mut allocator = ChunkAllocator::default();
        let ready = [req(1, 1, 1), req(2, 2, 1)];
        let plan = allocator.plan_window(1024, 2, 64, &ready, Default::default());
        assert_eq!(plan[0].rows, 512);
        allocator.submitted_rows([(1, 256), (2, 768)]);
        assert_eq!(allocator.group_credit[&Some(1)], 256.);
        assert_eq!(allocator.group_credit[&Some(2)], -256.);
    }

    #[test]
    fn groups_keep_their_share_when_the_member_limit_binds() {
        let mut alloc = ChunkAllocator::default();
        let mut ready = Vec::new();
        for (group, share) in [(0, 5), (1, 3), (2, 2)] {
            for id in 0..8 {
                let mut c = req(u64::from(group) * 8 + id, group, share);
                c.directive.min_chunk_tokens = Some(512);
                ready.push(c);
            }
        }
        for members in [1, 3, 6, 16] {
            let mut totals = [0u64; 3];
            let mut per_request = [0u64; 24];
            for _ in 0..250 {
                let plan = alloc.plan_window(8192, members, 64, &ready, Default::default());
                assert_eq!(plan.iter().map(|c| c.rows).sum::<u32>(), 8192);
                for c in &plan {
                    totals[c.id as usize / 8] += u64::from(c.rows);
                    per_request[c.id as usize] += u64::from(c.rows);
                }
                alloc.submitted(&plan);
            }
            for (served, weight) in totals.into_iter().zip([5, 3, 2]) {
                assert!(
                    served.abs_diff(8192 * 25 * weight) <= 16384,
                    "members={members} totals={totals:?}"
                );
            }
            assert!(per_request.iter().all(|r| *r > 0));
        }
    }

    #[test]
    fn short_work_cannot_starve_a_sibling_larger_than_its_region() {
        let mut a = ChunkAllocator::default();
        let mut ready = [req(0, 10, 1), req(1, 10, 1), req(2, 20, 1)];
        ready[0].directive.min_chunk_tokens = Some(1024);
        ready[1].remaining = 512;
        let mut totals = [0u32; 3];
        for _ in 0..64 {
            let plan = a.plan_window(1024, 3, 64, &ready, Default::default());
            for c in &plan {
                totals[c.id as usize] += c.rows;
            }
            a.submitted(&plan);
        }
        assert!(totals[0] > 0 && totals[1] > 0);
        assert!(totals[2].abs_diff(32 * 1024) <= 1024);
    }

    #[test]
    fn pressure_preserves_budgets_bounds_and_valid_chunk_geometry() {
        let mut seed = 789303u32;
        let mut next = |limit| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed % limit
        };
        let mut alloc = ChunkAllocator::default();
        for _ in 0..2000 {
            let page = 1 << next(9);
            let budget = next(8192) + 1;
            let members = next(17) as usize + 1;
            let ready: Vec<_> = (0..next(50) + 1)
                .map(|id| {
                    let g = next(6);
                    let mut r = req(u64::from(id), g, 1 + g * g);
                    r.start = u64::from(next(350000));
                    r.directive.cost.context_ns_per_128k = u64::from(next(4));
                    r.remaining = next(8192) + 1;
                    r.directive.min_chunk_tokens = Some(next(512) + 1);
                    r.directive.max_chunk_tokens = Some(next(2048) + 1);
                    r
                })
                .collect();
            let p = alloc.plan_window(
                budget,
                members,
                page,
                &ready,
                PrefillAssemblyConfig {
                    cost_exponent: [0., 0.5, 1., -0.5][next(4) as usize],
                    ..Default::default()
                },
            );
            assert!(!p.is_empty() && p.len() <= members);
            assert!(p.iter().map(|c| c.rows).sum::<u32>() <= budget);
            let mut seen = std::collections::HashSet::new();
            for c in &p {
                assert!(seen.insert(c.id));
                let r = ready[c.id as usize];
                let cap = r
                    .remaining
                    .min(r.directive.max_chunk_tokens.unwrap())
                    .min(budget);
                let min = r.directive.min_chunk_tokens.unwrap().min(cap);
                assert!((min..=cap).contains(&c.rows));
                // A cap shorter than the first full boundary may force a
                // partial page. Otherwise non-final chunks end on boundaries.
                let first = (r.start + u64::from(min)).div_ceil(u64::from(page)) * u64::from(page);
                if c.rows < r.remaining && first <= r.start + u64::from(cap) {
                    assert_eq!((r.start + u64::from(c.rows)) % u64::from(page), 0);
                }
            }
            alloc.submitted(&p);
        }
    }
    #[test]
    fn transformed_costs_define_both_allocations_and_completion() {
        let jobs = [1, 16];
        assert_eq!(window_costs(&jobs, 1, 0.), vec![0.5, 0.5]);
        assert_eq!(window_costs(&jobs, 8, 0.5), vec![1., 7.]);
        assert_eq!(completion_ns(&[16], 1, 0.), 2);
        assert_eq!(completion_ns(&[16], 1, 0.5), 8);
        assert_eq!(completion_ns(&[16], 1, 1.), 17);
        assert_eq!(completion_ns(&[16], 0, 1.), 0);
        let balanced = window_costs(&jobs, 1, 1.);
        assert_eq!(balanced[1], 16. * balanced[0]);
        let small = window_costs(&jobs, 1, -0.5);
        assert!(small[0] > small[1]);
        assert_eq!(completion_ns(&[u64::MAX], u64::MAX, 1.), u64::MAX);
    }

    #[test]
    fn window_solver_conserves_nanoseconds_and_handles_empty_domains() {
        for alpha in [-1., -0.5, 0., 0.25, 0.5, 0.75, 0.999999, 1.] {
            for budget in [0, 1, 100, 100_000, 1_000_000_000, u64::MAX] {
                let jobs = [0, 1, 10, 32, 1536, 99553, 1500000000, u64::MAX];
                let costs = window_costs(&jobs, budget, alpha);
                let total = costs.iter().sum::<f64>();
                assert!(
                    (total - budget as f64).abs() <= 1e-10 * total.max(1.),
                    "a {alpha}, b {budget}, total {total}"
                );
                assert!(
                    costs
                        .iter()
                        .zip(jobs)
                        .all(|(&c, n)| c >= 0. && c <= n as f64)
                );
            }
            assert!(window_costs(&[], 10, alpha).is_empty());
            assert_eq!(window_costs(&[1, 2], 12, alpha), [1., 2.]);
        }
    }

    #[test]
    fn equal_cost_service_counts_prefix_position_and_retains_full_physical_steps() {
        let mut a = ChunkAllocator::default();
        let mut ready = [req(1, 1, 1), req(2, 1, 1)];
        for r in &mut ready {
            r.directive.cost.context_ns_per_128k = 4;
            r.directive.min_chunk_tokens = Some(1);
        }
        ready[1].start = 65536;
        let cfg = PrefillAssemblyConfig {
            cost_exponent: 0.,
            ..Default::default()
        };
        let mut served = [0_u64; 2];
        for _ in 0..64 {
            let plan = a.plan_window(1024, 2, 1, &ready, cfg);
            assert_eq!(plan.iter().map(|m| m.rows).sum::<u32>(), 1024);
            for m in &plan {
                let i = m.id as usize - 1;
                served[i] += ready[i].directive.cost.work_ns(ready[i].start, m.rows);
            }
            a.submitted(&plan);
        }
        assert!(served[0].abs_diff(served[1]) < 1024, "{served:?}");
    }

    #[test]
    fn arbitrary_cursors_share_the_entire_step() {
        let mut ready = [req(0, 1, 4), req(1, 2, 1), req(2, 1, 4), req(3, 2, 1)];
        for (r, start) in ready.iter_mut().zip([0, 16_384, 262_144, 1_048_576]) {
            r.start = start;
            r.remaining = 4096;
        }
        let plan = ChunkAllocator::default().plan_window(16384, 4, 64, &ready, Default::default());
        assert_eq!(plan.len(), 4);
        assert!(plan.iter().all(|c| c.rows == 4096));
    }

    #[test]
    fn capped_tier_lends_idle_service_and_cancellation_drops_old_debt() {
        let mut a = ChunkAllocator::default();
        let mut ready = [req(1, 1, 8), req(2, 2, 1)];
        ready[0].directive.max_chunk_tokens = Some(64);
        let p = a.plan_window(1024, 2, 64, &ready, Default::default());
        assert_eq!(p.iter().find(|m| m.id == 1).unwrap().rows, 64);
        assert_eq!(p.iter().find(|m| m.id == 2).unwrap().rows, 960);
        a.submitted_rows([(1, 64)]);
        let p = a.plan_window(1024, 2, 64, &ready[..1], Default::default());
        a.discard();
        a.submitted(&p);
        assert!(a.request_credit.contains_key(&2));
        let p = a.plan_window(1024, 2, 64, &ready[..1], Default::default());
        a.submitted(&p);
        assert!(!a.request_credit.contains_key(&2));
        assert!(!a.group_credit.contains_key(&Some(2)));
    }

    #[test]
    fn a_funded_window_is_not_resliced_into_geometrically_smaller_grants() {
        let mut ready = [req(1, 1, 4), req(2, 1, 4), req(3, 1, 4)];
        for (r, n) in ready.iter_mut().zip([192000, 4096, 1024]) {
            r.start = 320000;
            r.remaining = n;
        }
        let mut a = ChunkAllocator::default();
        let plan = a.plan_window(8192, 3, 64, &ready, Default::default());
        assert_eq!(plan.iter().map(|x| x.rows).sum::<u32>(), 8192);
        assert_eq!(plan.iter().find(|c| c.id == 3).map(|c| c.rows), Some(1024));
    }

    #[test]
    fn finite_service_and_credit_at_extreme_cost_and_share_ratios() {
        let mut heavy = req(1, 1, 1);
        heavy.start = u64::MAX;
        heavy.directive.cost.context_ns_per_128k = u64::MAX;
        let mut tiny = req(2, 1, 1);
        tiny.remaining = 1;
        tiny.directive.cost.base_ns = 0;
        let other = req(3, 2, u32::MAX);
        for cost_exponent in [-1., 0., 0.5, 1. - f64::EPSILON, 1., f64::NAN, f64::INFINITY] {
            let cfg = PrefillAssemblyConfig {
                cost_exponent,
                ..Default::default()
            };
            let mut allocator = ChunkAllocator::default();
            for _ in 0..4 {
                let plan = allocator.plan_window(2048, 1, 64, &[tiny, heavy, other], cfg);
                assert_eq!(plan.len(), 1);
                for m in &allocator.pending {
                    assert!(m.fraction.is_finite() && m.fraction > 0.);
                    assert!(
                        service_score(m.target, m.fraction, m.window, allocator.step).is_finite()
                    );
                }
                allocator.submitted(&plan);
                assert!(allocator.request_credit.values().all(|v| v.is_finite()));
                assert!(allocator.group_credit.values().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn replenished_short_queue_cannot_lock_out_an_expensive_cursor() {
        for (start, cost_exponent, backlog) in [
            (136_000, 0., 128),
            (1_000_000, 0., 32),
            (1_000_000, 0.5, 32),
        ] {
            let mut long = req(0, 1, 1);
            long.start = start;
            long.remaining = 1_048_576 - start as u32;
            long.directive.cost.context_ns_per_128k = 2;
            let mut ready = vec![long];
            for id in 1..=backlog {
                let mut short = req(id, 1, 1);
                short.remaining = 16384 / backlog as u32;
                ready.push(short);
            }
            let mut allocator = ChunkAllocator::default();
            let mut served = 0;
            for id in backlog + 1..=backlog + 8192 {
                let plan = allocator.plan_window(
                    1024,
                    1,
                    64,
                    &ready,
                    PrefillAssemblyConfig {
                        cost_exponent,
                        ..Default::default()
                    },
                );
                assert_eq!(plan.len(), 1);
                if plan[0].id == 0 {
                    assert_eq!(plan[0].rows, 1024);
                    served += 1;
                    ready[0].start += 1024;
                    ready[0].remaining -= 1024;
                } else {
                    ready.iter_mut().find(|r| r.id == plan[0].id).unwrap().id = id;
                }
                allocator.submitted(&plan);
                if served == 2 {
                    break;
                }
            }
            assert_eq!(served, 2, "start={start}");
        }
    }

    #[test]
    fn new_short_arrivals_leave_no_holes_and_long_work_advances() {
        let mut long = req(1, 1, 4);
        long.start = 262144;
        long.remaining = 1_048_576;
        let mut allocator = ChunkAllocator::default();
        for id in 2..130 {
            let mut short = req(id, 1, 4);
            short.remaining = 128;
            let plan = allocator.plan_window(1024, 2, 64, &[short, long], Default::default());
            assert_eq!(plan.iter().map(|c| c.rows).sum::<u32>(), 1024);
            let rows = plan.iter().find(|c| c.id == 1).unwrap().rows;
            assert!(rows >= 896);
            long.start += u64::from(rows);
            long.remaining -= rows;
            allocator.submitted(&plan);
        }
    }

    #[test]
    fn earned_short_finishes_preserve_long_progress_and_the_step_budget() {
        let mut a = ChunkAllocator::default();
        let mut ready = [req(1, 1, 1), req(2, 2, 1), req(3, 2, 1), req(4, 2, 1)];
        ready[0].start = 136 * 1024;
        ready[0].remaining = 120 * 1024;
        // The long cursor ranks first. Three peers have earned their whole suffix.
        a.group_credit.insert(Some(1), 24576.);
        a.request_credit.insert(1, 24576.);
        a.group_credit.insert(Some(2), 3. * 2048.);
        for r in &mut ready[1..] {
            r.remaining = 2048;
            a.request_credit.insert(r.id, 2048.);
        }
        let plan = a.plan_window(16384, 4, 64, &ready, Default::default());
        assert_eq!(plan.len(), 4);
        assert_eq!(plan[0], ChunkAllocation { id: 1, rows: 10240 });
        assert!(plan[1..].iter().all(|m| m.rows == 2048));
        a.submitted(&plan);
        assert!(a.request_credit[&2] < 2048.);
    }

    #[test]
    fn competing_long_prompts_leave_room_to_finish_small_unaligned_suffixes() {
        let mut ready: Vec<_> = (1..=8).map(|id| req(id, 1, 4)).collect();
        for r in &mut ready {
            r.start = 192_000;
            r.remaining = 612_000;
            r.directive.min_chunk_tokens = Some(128);
        }
        ready[0].start += 21;
        ready[0].remaining = 397;
        ready[1].remaining = 1156;
        let mut a = ChunkAllocator::default();
        let plan = a.plan_window(16384, 8, 64, &ready, Default::default());
        // Only whole pages can extend the remaining long prompts.
        let used = plan.iter().map(|m| m.rows).sum::<u32>();
        assert_eq!(used, 397 + 1156 + (16384 - 397 - 1156) / 64 * 64);
        for m in &plan {
            if m.id <= 2 {
                assert_eq!(m.rows, ready[m.id as usize - 1].remaining);
            } else {
                assert!(m.rows >= 128 && m.rows.is_multiple_of(64));
            }
        }
        assert_eq!(plan.len(), ready.len());
        // Packing may reject a tail. Replanning must keep all its credit.
        a.discard();
        assert_eq!(
            plan,
            a.plan_window(16384, 8, 64, &ready, Default::default())
        );
    }

    #[test]
    fn cap_constrains_service_without_changing_the_weight() {
        for alpha in [-1., -0.25, 0., 0.25, 0.5, 0.75, 1.] {
            let costs = solve(&[(1e12, 32.), (10000., 10000.), (1., 1.)], 8192., alpha);
            assert!(costs[0] <= 32. && costs[2] <= 1.);
            assert!((costs.iter().sum::<f64>() - 8192.).abs() < 1e-7);
            if alpha >= 0. {
                assert_eq!(costs[0], 32.);
            }
        }
    }

    #[test]
    fn a_departed_jobs_debt_cannot_hold_a_small_replacement_indefinitely() {
        let mut a = ChunkAllocator::default();
        let mut ready = [req(1, 1, 1), req(2, 2, 1)];
        let plan = a.plan_window(8192, 1, 64, &ready, Default::default());
        assert_eq!(plan[0].id, 1);
        a.submitted(&plan);
        ready[0].id = 3;
        ready[0].remaining = 1;
        for _ in 0..12 {
            let p = a.plan_window(8192, 1, 64, &ready, Default::default());
            if p[0].id == 3 {
                return;
            }
            a.submitted(&p);
        }
        panic!("stale debt outlived the replacement demand");
    }

    #[test]
    fn single_member_keeps_the_largest_aligned_chunk_and_additive_work() {
        let mut a = ChunkAllocator::default();
        let mut r = req(1, 1, 1);
        r.start = 19;
        r.directive.cost.base_ns = 15000;
        r.directive.cost.context_ns_per_128k = 600;
        let p = a.plan_window(8192, 1, 64, &[r], Default::default());
        assert_eq!(p[0].rows, 8192 - 19);
        a.submitted(&p);
        let cost = r.directive.cost;
        assert_eq!(
            cost.rows_for(r.start, cost.work_ns(r.start, p[0].rows), 8192),
            p[0].rows
        );
        assert_eq!(
            cost.work_ns(r.start, 8192),
            cost.work_ns(r.start, p[0].rows) + cost.work_ns(8192, 19)
        );
    }
}
