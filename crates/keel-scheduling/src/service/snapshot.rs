use super::{Meter, ServiceLedger};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Ordered virtual time and the unpaid portion of each forecast. The enclosing
/// policy binds the group order and shares. Totals and reverse indices are derived.
#[derive(Serialize, Deserialize)]
pub struct ServiceSnapshot {
    groups: Vec<(bool, f64)>,
    meters: BTreeMap<(u32, u32), Forecasts>,
}

#[derive(Serialize, Deserialize)]
struct Forecasts {
    bound: u64,
    leases: BTreeMap<u64, u64>,
}

impl ServiceLedger {
    pub fn snapshot(&self) -> Result<ServiceSnapshot, String> {
        let mut meters = BTreeMap::new();
        for (&(worker, group), meter) in &self.meters {
            let index = u32::try_from(group).map_err(|_| "service group overflow")?;
            meters.insert(
                (worker, index),
                Forecasts {
                    bound: meter.bound,
                    leases: meter.forecasts.clone(),
                },
            );
        }
        Ok(ServiceSnapshot {
            groups: self
                .active
                .iter()
                .copied()
                .zip(self.spent.iter().copied())
                .collect(),
            meters,
        })
    }

    /// The pool checks ownership across workers and ledgers before publication.
    pub fn from_snapshot(
        snapshot: ServiceSnapshot,
        shares: impl IntoIterator<Item = u32>,
        mut accepts: impl FnMut(u32, u64) -> bool,
    ) -> Result<Self, String> {
        let mut ledger = Self::new(shares);
        if snapshot.groups.len() != ledger.weight.len() {
            return Err("service group count mismatch".into());
        }
        for (group, (active, spent)) in snapshot.groups.into_iter().enumerate() {
            if !spent.is_finite() || spent < 0. || (!active && spent != 0.) {
                return Err("invalid virtual service time".into());
            }
            ledger.active[group] = active;
            ledger.spent[group] = spent;
        }
        for ((worker, group), forecasts) in snapshot.meters {
            let key = (worker, group as usize);
            if key.1 >= ledger.weight.len() || forecasts.bound == 0 || forecasts.leases.is_empty() {
                return Err("invalid service meter".into());
            }
            let mut outstanding = 0u128;
            for (&lease, &units) in &forecasts.leases {
                if units == 0
                    || ledger.owners.insert(lease, key).is_some()
                    || !accepts(worker, lease)
                {
                    return Err("invalid service forecast owner or amount".into());
                }
                // The meter's bound may change while older leases remain unpaid.
                outstanding += u128::from(units);
            }
            ledger.meters.insert(
                key,
                Meter {
                    outstanding,
                    bound: forecasts.bound,
                    forecasts: forecasts.leases,
                },
            );
        }
        Ok(ledger)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_rejects_duplicate_leases_and_invalid_service_time() {
        let mut ledger = ServiceLedger::new([1, 2]);
        ledger.round(&[true, true], 100);
        ledger.reserve(2, 3, 0, 4, 10);
        ledger.reserve(5, 6, 1, 7, 10);
        let mut duplicate = ledger.snapshot().unwrap();
        duplicate
            .meters
            .get_mut(&(6, 1))
            .unwrap()
            .leases
            .insert(2, 4);
        assert!(ServiceLedger::from_snapshot(duplicate, [1, 2], |_, _| true).is_err());
        let mut invalid = ledger.snapshot().unwrap();
        invalid.groups[1].1 = f64::NAN;
        assert!(ServiceLedger::from_snapshot(invalid, [1, 2], |_, _| true).is_err());
    }
}
