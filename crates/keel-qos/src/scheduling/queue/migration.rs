use super::*;
use crate::migration::{check_plugins, decode, encode};
use keel_router::wire::PrefillPlanning;
use keel_scheduling::service::ServiceSnapshot;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

const SCHEMA: &str = "qos-routing/1";

#[derive(Serialize, Deserialize)]
struct PoolState {
    model: String,
    domain: CacheDomain,
    ledger: ServiceSnapshot,
}

#[derive(Serialize, Deserialize)]
struct ServiceState {
    pools: Vec<PoolState>,
    workers: BTreeMap<ReplicaId, (u32, u32, u64)>,
    stats: Vec<PrefillPlanning>,
    cursor: u64,
}

impl TierRouting {
    fn snapshot(&self) -> Result<ServiceState, String> {
        let pools = self
            .pools
            .iter()
            .map(|p| {
                Ok(PoolState {
                    model: p.model.clone(),
                    domain: p.domain.clone(),
                    ledger: p.ledger.snapshot()?,
                })
            })
            .collect::<Result<_, String>>()?;
        let mut workers = BTreeMap::new();
        for (&id, &(pool, step, rate)) in &self.workers {
            workers.insert(
                id,
                (
                    pool.try_into().map_err(|_| "service pool overflow")?,
                    step,
                    rate,
                ),
            );
        }
        Ok(ServiceState {
            pools,
            workers,
            stats: self.stats.clone(),
            cursor: self.cursor as u64,
        })
    }

    fn restore(&mut self, image: ServiceState) -> Result<(), String> {
        if !image.stats.iter().map(|s| s.tier.as_str()).eq(self
            .config
            .groups
            .iter()
            .map(|g| g.tier.as_str()))
        {
            return Err("invalid service tier order".into());
        }
        let mut workers = HashMap::new();
        let mut bounds = vec![None; image.pools.len()];
        for (id, (index, step, rate)) in image.workers {
            let pool = index as usize;
            let bound = bounds.get_mut(pool).ok_or("invalid service pool index")?;
            *bound = Some(
                bound
                    .unwrap_or(0u64)
                    .saturating_add(worker_bound(step, rate)),
            );
            workers.insert(id, (pool, step, rate));
        }
        let mut unique = HashSet::new();
        for pool in &image.pools {
            if !unique.insert((&pool.model, &pool.domain)) {
                return Err("duplicate service pool".into());
            }
        }
        let mut pools = Vec::new();
        let mut leases = HashSet::new();
        for (index, p) in image.pools.into_iter().enumerate() {
            let ledger = ServiceLedger::from_snapshot(
                p.ledger,
                self.config.groups.iter().map(|g| g.prefill.share),
                |id, lease| {
                    workers.get(&ReplicaId(id)).is_some_and(|w| w.0 == index)
                        && leases.insert(lease)
                },
            )?;
            pools.push(Pool {
                model: p.model,
                domain: p.domain,
                ledger,
                bound: bounds[index].ok_or("empty service pool")?,
            });
        }
        self.cursor = image
            .cursor
            .try_into()
            .map_err(|_| "service cursor overflow")?;
        self.stats = image.stats;
        self.workers = workers;
        self.pools = pools;
        Ok(())
    }
}

impl QosPolicy {
    fn binding(&self) -> Result<impl Serialize + '_, String> {
        check_plugins(&self.planning, &self.cost_model)?;
        if self.rules.has_hooks() {
            return Err("custom QoS selection rule lacks a migration adapter".into());
        }
        Ok((
            &self.planning.models,
            self.qos.as_ref().map(|s| &s.config),
            &self.prefill,
            &self.cost,
            &self.preprocess,
            &self.selection,
            &self.cache,
            &self.handoff_lead,
        ))
    }

    pub(in crate::scheduling) fn export_service(&self) -> Result<Vec<u8>, String> {
        encode(
            SCHEMA,
            self.binding()?,
            self.qos.as_ref().map(TierRouting::snapshot).transpose()?,
        )
    }

    pub(in crate::scheduling) fn import_service(&mut self, data: &[u8]) -> Result<(), String> {
        let image: Option<ServiceState> = decode(SCHEMA, self.binding()?, data)?;
        match (&mut self.qos, image) {
            (Some(qos), Some(state)) => qos.restore(state),
            (None, None) => Ok(()),
            _ => Err("QoS routing state mismatch".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_router::RouterPolicy;
    use std::time::Instant;

    fn policy() -> QosPolicy {
        let mut cfg = QosConfig::default();
        for tier in ["a", "b"] {
            cfg.groups.push(GroupConfig {
                tier: tier.into(),
                ..Default::default()
            });
        }
        QosPolicy {
            qos: Some(TierRouting::new(cfg)),
            ..Default::default()
        }
    }

    #[test]
    fn service_migration_preserves_unpaid_work_and_cursor() {
        let now = Instant::now();
        let mut source = policy();
        let routing = source.qos.as_mut().unwrap();
        routing.workers.insert(ReplicaId(9), (0, 50, 10));
        routing.cursor = 5;
        routing.stats[0].proposed = 7;
        let mut ledger = ServiceLedger::new([1, 1]);
        ledger.round(&[true, true], 1000);
        ledger.reserve(10, 9, 0, 200, 800);
        ledger.reserve(12, 9, 0, 50, 800);
        ledger.record(9, 0, 20);
        routing.pools.push(Pool {
            model: "m".into(),
            domain: CacheDomain {
                cache_compat: u128::MAX,
                page_tokens: 16,
                kinds: vec![],
            },
            ledger,
            bound: 1000,
        });
        let bytes = source.migration_export(now).unwrap();
        let mut target = policy();
        target.migration_import(&bytes, now).unwrap();
        assert_eq!(target.migration_export(now).unwrap(), bytes);

        let mut image: Option<ServiceState> =
            decode(SCHEMA, source.binding().unwrap(), &bytes).unwrap();
        image.as_mut().unwrap().workers.clear();
        let broken = encode(SCHEMA, source.binding().unwrap(), image).unwrap();
        assert!(target.migration_import(&broken, now).is_err());
        assert_eq!(target.migration_export(now).unwrap(), bytes);
        let routing = target.qos.as_mut().unwrap();
        assert_eq!(routing.pools[0].bound, 1000);
        routing.record(ReplicaId(9), 1, 30);
        routing.release(ReplicaId(9), LeaseId(10));
        assert_eq!(
            routing.pools[0]
                .ledger
                .round(&[true, true], 1000)
                .service(0),
            100.
        );
    }

    #[test]
    fn migration_rejects_different_groups_and_unknown_hooks() {
        let now = Instant::now();
        let bytes = policy().migration_export(now).unwrap();
        let mut target = policy();
        target.qos.as_mut().unwrap().config.groups.swap(0, 1);
        assert!(target.migration_import(&bytes, now).is_err());
        assert!(
            policy()
                .with_queue_rank(|_| 0)
                .migration_export(now)
                .is_err()
        );
        let mut plain = QosPolicy::default();
        let mut image = plain.migration_export(now).unwrap();
        plain.migration_import(&image, now).unwrap();
        image.push(0);
        assert!(plain.migration_import(&image, now).is_err());
    }
}
