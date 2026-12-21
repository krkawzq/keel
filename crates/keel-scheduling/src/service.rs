//! Weighted service accounting for one pool of competing workers.
//! The owner turns cumulative samples into deltas at the worker epoch boundary.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

mod snapshot;
pub use snapshot::ServiceSnapshot;

/// Aggregate reports cannot attribute a submitted row to a particular lease.
/// Settle forecasts in lease order and retain the unpaid portion of each one.
#[derive(Clone, Debug, Default)]
struct Meter {
    outstanding: u128,
    bound: u64,
    forecasts: BTreeMap<u64, u64>,
}

/// A service unit may be a token, an execution time or another additive quantity.
/// Only compare workers that use the same unit. Group indices are zero-based.
#[derive(Clone, Debug)]
pub struct ServiceLedger {
    weight: Arc<[f64]>,
    active: Vec<bool>,
    spent: Vec<f64>,
    meters: HashMap<(u32, usize), Meter>,
    owners: HashMap<u64, (u32, usize)>,
}

impl ServiceLedger {
    pub fn new(shares: impl IntoIterator<Item = u32>) -> Self {
        let weight: Arc<[f64]> = shares.into_iter().map(|s| f64::from(s.max(1))).collect();
        Self {
            active: vec![false; weight.len()],
            spent: vec![0.; weight.len()],
            weight,
            meters: HashMap::new(),
            owners: HashMap::new(),
        }
    }

    /// Retain settled virtual time and outstanding leases. New shares apply
    /// to subsequent service and forecasts for the same ordered groups.
    pub fn set_shares(&mut self, shares: impl IntoIterator<Item = u32>) {
        let weights: Arc<[f64]> = shares.into_iter().map(|s| f64::from(s.max(1))).collect();
        assert_eq!(weights.len(), self.weight.len());
        self.weight = weights;
    }

    /// Apply each measured increment once. A partial sample consumes only
    /// that much forecast. The rest remains visible to subsequent rounds.
    pub fn record(&mut self, worker: u32, group: usize, mut units: u64) {
        if units == 0 {
            return;
        }
        if self.active.get(group) == Some(&true) {
            self.spent[group] += units as f64 / self.weight[group];
        }
        let key = (worker, group);
        let Some(meter) = self.meters.get_mut(&key) else {
            return;
        };
        while units > 0
            && let Some(mut first) = meter.forecasts.first_entry()
        {
            let paid = units.min(*first.get());
            meter.outstanding -= u128::from(paid);
            units -= paid;
            *first.get_mut() -= paid;
            if *first.get() == 0 {
                self.owners.remove(first.key());
                first.remove();
            }
        }
        if meter.forecasts.is_empty() {
            self.meters.remove(&key);
        }
    }

    /// A lease identifies one accepted attempt, even across transparent retries.
    /// Cap the amount visible to the scheduler, keeping every live forecast so
    /// cancelling one request does not erase another request's estimate.
    pub fn reserve(&mut self, lease: u64, worker: u32, group: usize, units: u64, bound: u64) {
        if units == 0 || bound == 0 || group >= self.weight.len() {
            return;
        }
        let key = (worker, group);
        let std::collections::hash_map::Entry::Vacant(entry) = self.owners.entry(lease) else {
            return;
        };
        entry.insert(key);
        let meter = self.meters.entry(key).or_default();
        meter.bound = bound;
        let amount = units.min(bound);
        meter.outstanding += u128::from(amount);
        meter.forecasts.insert(lease, amount);
    }

    /// Return only the unsettled portion. Measured service is irreversible.
    pub fn release(&mut self, lease: u64) {
        let Some(key) = self.owners.remove(&lease) else {
            return;
        };
        let meter = self.meters.get_mut(&key).unwrap();
        meter.outstanding -= u128::from(meter.forecasts.remove(&lease).unwrap());
        if meter.forecasts.is_empty() {
            self.meters.remove(&key);
        }
    }

    /// Remove forecasts of workers that can no longer compete for this pool.
    pub fn retain_workers(&mut self, mut live: impl FnMut(u32) -> bool) {
        self.meters.retain(|&(worker, _), meter| {
            if live(worker) {
                return true;
            }
            for lease in meter.forecasts.keys() {
                self.owners.remove(lease);
            }
            false
        });
    }

    /// Start a contention interval. An idle group accrues no entitlement.
    /// Normalize before clamping so a common offset has no effect on order.
    pub fn round(&mut self, demand: &[bool], bound: u64) -> ServiceRound {
        assert_eq!(demand.len(), self.active.len());
        let base = self
            .spent
            .iter()
            .enumerate()
            .filter(|(i, _)| self.active[*i] && demand[*i])
            .map(|(_, s)| *s)
            .reduce(f64::min)
            .unwrap_or_default();
        for (i, v) in self.spent.iter_mut().enumerate() {
            *v = if demand[i] && self.active[i] {
                (*v - base).clamp(0., bound as f64 / self.weight[i])
            } else {
                0.
            };
        }
        self.active.copy_from_slice(demand);
        let mut projected = self.spent.clone();
        for (&(_, g), meter) in &self.meters {
            if demand[g] {
                projected[g] +=
                    meter.outstanding.min(u128::from(meter.bound)) as f64 / self.weight[g];
            }
        }
        ServiceRound {
            weight: self.weight.clone(),
            projected,
        }
    }
}

/// Disposable shadow for one policy call. Failed placement never debits the ledger.
pub struct ServiceRound {
    weight: Arc<[f64]>,
    projected: Vec<f64>,
}

impl ServiceRound {
    pub fn service(&self, group: usize) -> f64 {
        self.projected[group]
    }
    pub fn charge(&mut self, group: usize, units: u64) {
        self.projected[group] += units as f64 / self.weight[group];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_feedback_and_cancellation_preserve_other_reservations() {
        let mut ledger = ServiceLedger::new([3, 1]);
        let round = |ledger: &mut ServiceLedger| ledger.round(&[true, true], 8192).service(0);
        assert_eq!(round(&mut ledger), 0.);
        ledger.reserve(11, 1, 0, 3000, 4096);
        ledger.reserve(12, 1, 0, 900, 4096);
        ledger.reserve(12, 1, 0, 900, 4096);
        ledger.record(1, 0, 300);
        assert_eq!(round(&mut ledger), 1300.);
        ledger.release(11);
        ledger.release(11);
        assert_eq!(round(&mut ledger), 400.);
        ledger.record(1, 0, 1000);
        ledger.release(12);
        assert_eq!(round(&mut ledger), 1300. / 3.);
        assert!(ledger.owners.is_empty() && ledger.meters.is_empty());
    }

    #[test]
    fn bound_applies_to_each_worker_and_excess_leases_remain_cancellable() {
        let mut ledger = ServiceLedger::new([1, 1]);
        ledger.round(&[true, true], 100);
        ledger.reserve(1, 1, 0, 32, 32);
        ledger.reserve(2, 1, 0, 32, 32);
        ledger.reserve(3, 2, 0, 32, 32);
        ledger.release(1);
        assert_eq!(ledger.round(&[true, true], 100).service(0), 64.);
        ledger.record(2, 0, 12);
        ledger.release(3);
        assert_eq!(ledger.round(&[true, true], 100).service(0), 44.);
        ledger.release(2);
        assert_eq!(ledger.round(&[true, true], 100).service(0), 12.);
        ledger.round(&[true, false], 100);
        ledger.record(1, 0, 90_000);
        ledger.record(2, 1, 70_000);
        let r = ledger.round(&[true, true], 100);
        assert_eq!(r.service(0), r.service(1));
    }

    #[test]
    fn heterogeneous_charges_share_capacity_by_work_not_request_count() {
        let mut ledger = ServiceLedger::new([5, 3, 2]);
        let mut totals = [0_u64; 3];
        for _ in 0..2_000 {
            let r = ledger.round(&[true; 3], 8192);
            let i = (0..3)
                .min_by(|&a, &b| r.service(a).total_cmp(&r.service(b)))
                .unwrap();
            let delta = [256, 1024, 512][i];
            totals[i] += delta;
            ledger.record(i as u32, i, delta);
        }
        for i in 0..3 {
            assert!(totals[i].abs_diff(totals.iter().sum::<u64>() * [5, 3, 2][i] / 10) <= 1024);
        }
    }
}
