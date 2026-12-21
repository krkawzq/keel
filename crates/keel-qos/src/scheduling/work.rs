//! Projected service in one shared prompt pool. All variable work is in ns.
//! A region is a placement preference, never an admission or memory fence.
use super::QosPolicy;
use keel_router::{PrefillPolicy, ReplicaState};
use keel_scheduling::{GroupBudget, allocation::completion_ns};
use std::collections::BTreeMap;

#[derive(Default)]
struct Lane {
    jobs: Vec<u64>,
    total: u64,
    share: u32,
}

#[derive(Default)]
pub(super) struct Backlog {
    pub total: u64,
    pub issued: u64,
    ready_floor_us: u64,
    ready_rows: u32,
    loading: u64,
    lanes: BTreeMap<u32, Lane>,
    pub region: keel_scheduling::regions::Region,
}

impl Backlog {
    pub fn new(r: &ReplicaState, policy: &QosPolicy) -> Self {
        let estimate = policy.estimator();
        let profile = policy.cost.profile(r);
        let curve = profile.calibrated(r.load.sched.prefill_timing);
        let issued_curve = profile.prefill_steps.map(|_| {
            profile.step_curve(
                r.load.sched.prefill_timing,
                r.prefill_work
                    .values()
                    .fold(0u32, |n, w| n.saturating_add(w.submitted)),
            )
        });
        let share_barrier = policy.prefill_share_barrier();
        let mut work = Self::default();
        let mut oldest_ms = 0;
        let mut ready_ns = 0u64;
        for w in r.prefill_work.values() {
            let curve = w.cost.unwrap_or(curve);
            let cursor = u64::from(w.prompt.saturating_sub(w.remaining));
            let issued = issued_curve
                .unwrap_or(curve)
                .work_ns(cursor, w.submitted)
                .div_ceil(1000);
            let gather = if !w.loading || w.gather_pages == 0 {
                0
            } else if w.local_gather {
                estimate.local_gather_us(r, w.gather_pages)
            } else {
                estimate.gather_us(r, w.gather_pages)
            };
            let start = cursor + u64::from(w.submitted);
            let left = w.remaining.saturating_sub(w.submitted);
            let pending = if profile.prefill_steps.is_some() {
                profile.span_ns(r, start, left)
            } else {
                curve.work_ns(start, left)
            };
            if let Some(age) = w.service_age {
                work.ready(left);
                oldest_ms = oldest_ms.max(age.wait_ms);
                ready_ns = ready_ns.saturating_add(pending);
            }
            work.push(share_barrier.then_some(w.group).flatten(), pending, gather);
            work.issued = work.issued.saturating_add(issued);
        }
        // A fluid share can be much shorter than one physical turn. Price
        // observed ready contention at most once and never beyond the
        // reported next launch. A missing ready set clears this floor.
        let rows = r
            .load
            .sched
            .prefill_next_rows
            .min(r.capabilities.max_batch_tokens);
        let turn_ns = profile
            .step_curve(r.load.sched.prefill_timing, rows)
            .work_ns(0, rows)
            .min(ready_ns);
        if turn_ns > 0 {
            work.ready_floor_us = (u64::from(oldest_ms) * 1_000).min(
                turn_ns
                    .div_ceil(1_000)
                    .saturating_add(u64::from(profile.prefill_setup_us)),
            );
        }
        if work.issued > 0 {
            let predicted = work
                .issued
                .saturating_add(u64::from(profile.prefill_setup_us));
            let elapsed = u64::from(r.load.sched.prefill_in_flight_elapsed_us);
            // A visible ticket that outlives its estimate still blocks the
            // next launch. Price the overrun until a completion clears it.
            work.issued = predicted.abs_diff(elapsed).max(1);
            work.total = work.total.saturating_add(work.issued);
        }
        work
    }

    pub fn ready(&mut self, rows: u32) {
        self.ready_rows = self.ready_rows.saturating_add(rows);
    }

    /// A short member cannot finish before its whole physical launch.
    /// Count at most one physical batch, without charging its peers'
    /// rows to this member's service ledger or duplicating the fluid wait.
    pub fn launch_floor_us(
        &self,
        r: &ReplicaState,
        profile: crate::cost::ComputeProfile,
        rows: u32,
    ) -> u64 {
        let limit = r.capabilities.max_batch_tokens;
        if profile.prefill_steps.is_none() || rows == 0 || rows >= limit {
            return 0;
        }
        let peers = self.ready_rows;
        if peers == 0 {
            return 0;
        }
        let batch = limit.min(rows.saturating_add(peers));
        let body = |n| {
            profile
                .step_curve(r.load.sched.prefill_timing, n)
                .work_ns(0, n)
        };
        self.issued
            .saturating_add(body(batch).saturating_sub(body(rows)).div_ceil(1000))
    }

    pub fn push(&mut self, group: Option<GroupBudget>, pending: u64, gather_us: u64) {
        self.loading = self.loading.saturating_add(gather_us);
        self.total = self
            .total
            .saturating_add(pending.div_ceil(1000))
            .saturating_add(gather_us);
        if pending == 0 {
            return;
        }
        let lane = self.lanes.entry(group.map_or(0, |g| g.id)).or_default();
        lane.jobs.push(pending);
        lane.share = lane.share.max(group.map_or(1, |g| g.share));
        lane.total = lane.total.saturating_add(pending);
    }

    /// Fluid finish on the selected worker. Other tiers consume at most
    /// their demand before this tier finishes, returning unused capacity.
    pub fn delay_us(&self, group: Option<GroupBudget>, incoming: u64, exponent: f64) -> u64 {
        let id = group.map_or(0, |g| g.id);
        let this = self.lanes.get(&id);
        let jobs = this.map_or(&[][..], |lane| lane.jobs.as_slice());
        let finish = completion_ns(jobs, incoming, exponent);
        let share = group
            .map_or(1, |g| g.share)
            .max(this.map_or(1, |lane| lane.share));
        let mut wait = finish.saturating_sub(incoming);
        for (&other, lane) in &self.lanes {
            if other != id {
                let concurrent = u128::from(finish) * u128::from(lane.share) / u128::from(share);
                wait = wait.saturating_add(concurrent.min(u128::from(lane.total)) as u64);
            }
        }
        self.issued
            .saturating_add(wait.div_ceil(1000))
            .max(self.ready_floor_us)
            .max(self.loading)
    }

    /// Price opening an extra region only within a rolling window. Idle
    /// capacity is always eligible, including an entirely idle foreign pool.
    pub fn spill_us(&self, id: u32, window_ns: u64, step_ns: u64) -> u64 {
        let Some(target) = self.region.budget_ns(id, window_ns) else {
            return 0;
        };
        if self.total == 0 {
            // Break idle ties in favor of home without pricing a busy turn.
            return u64::from(target == 0);
        }
        let used = self.lanes.get(&id).map_or(0, |lane| lane.total);
        // Favor an underfilled contiguous region before splitting across
        // another worker. Overflow competes on projected finish time.
        if used >= target {
            return step_ns.div_ceil(1000);
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contiguous_pool_and_idle_borrowing() {
        let layout = keel_scheduling::regions::Regions::new([4, 4, 1]);
        let mut work = Backlog {
            region: layout.worker(3, 4),
            ..Default::default()
        };
        assert_eq!(
            work.region.local(GroupBudget { id: 1, share: 4 }).share,
            444444
        );
        let std = work.region.local(GroupBudget { id: 2, share: 4 });
        let low = work.region.local(GroupBudget { id: 3, share: 1 });
        assert_eq!(work.delay_us(Some(low), 10_000, 0.5), 0);
        assert_eq!(work.spill_us(1, 400000, 100000), 1);
        assert_eq!(work.spill_us(2, 400000, 100000), 0);
        work.push(Some(std), 1_000_000, 0);
        assert_eq!(work.spill_us(1, 400000, 100000), 100);
        assert_eq!(work.delay_us(Some(low), 100_000, 0.5), 125);
    }
    #[test]
    fn ready_wait_overlaps_existing_flight_and_loading() {
        let mut work = Backlog {
            ready_floor_us: 500_000,
            issued: 400_000,
            ..Default::default()
        };
        work.push(None, 200_000_000, 300_000);
        assert_eq!(work.delay_us(None, 1_000, 0.), 500_000);
        assert_eq!(work.delay_us(None, 200_000_000, 0.), 600_000);
        work.push(None, 0, 400_000);
        assert_eq!(work.delay_us(None, 1_000, 0.), 700_000);
    }

    #[test]
    fn fluid_wait_separates_transfers_and_irrevocable_rows() {
        let mut work = Backlog {
            issued: 12,
            ..Default::default()
        };
        work.push(None, 16_000, 10);
        assert_eq!(work.delay_us(None, 1000, 0.), 13);
        assert_eq!(work.delay_us(None, 1000, 0.5), 19);
        assert_eq!(work.delay_us(None, 1000, 1.), 28);
    }
}
