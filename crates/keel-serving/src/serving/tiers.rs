//! Partition node budgets after negotiation, when the actual set of cache
//! domains is known. A physical layout may service several local partitions.
use super::*;
use keel_node::{
    CachePartitions, FrontierBudgetConfig, FrontierPoolAttachment, FrontierTierPlan, PendingPools,
};

#[derive(Default)]
pub(super) struct Tiers {
    pub host: Vec<HostPoolAttachment>,
    pub frontier: Vec<FrontierPoolAttachment>,
    pub storage: Vec<(StoragePoolAttachment, StoragePoolSpec, u32)>,
}

#[derive(Default)]
pub(super) struct PendingTiers<'a> {
    tiers: Tiers,
    pending: Vec<PendingPools<'a>>,
    pub host_dur: Duration,
    pub frontier_dur: Duration,
    pub storage_dur: Duration,
}

impl PendingTiers<'_> {
    pub fn commit(self) -> Tiers {
        for guard in self.pending {
            guard.commit();
        }
        self.tiers
    }
}

struct Share {
    index: u64,
    count: u64,
}

impl Share {
    // Remainders go to the first domains in assignment order. Never turn a
    // positive budget into a silently disabled tier for another domain.
    fn split(&self, total: u64) -> Result<u64, String> {
        if total > 0 && total < self.count {
            return Err(format!(
                "tier budget {total} too small for {} cache domains",
                self.count
            ));
        }
        Ok(total / self.count + u64::from(self.index < total % self.count))
    }

    fn capacity(&self, total: PersistentCapacity) -> Result<PersistentCapacity, String> {
        Ok(match total {
            PersistentCapacity::Slots(n) => PersistentCapacity::Slots(self.split(n.into())? as u32),
            PersistentCapacity::Bytes(n) => PersistentCapacity::Bytes(self.split(n)?),
        })
    }
}

pub(super) fn build_tiers<'a>(
    partitions: Option<&'a CachePartitions>,
    fabric: &'a Fabric,
    layouts: &'a Layouts,
    host: HostTierPlan,
    frontier: FrontierBudgetConfig,
    storage: &[(StoragePoolSpec, StorageScope)],
    hooks: Option<&crate::hooks::LocalHooks>,
) -> Result<PendingTiers<'a>, String> {
    let mut pending_tiers = PendingTiers::default();
    let Some(caches) = partitions else {
        return Ok(pending_tiers);
    };
    let cancel = keel_engine_protocol::client::startup_cancel_token();
    let check = || {
        if cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            Err("tier startup cancelled")
        } else {
            Ok(())
        }
    };
    if host.handoff_staging_slots > 0 || frontier.is_enabled() {
        caches.validate_shared_staging()?;
    }
    let domains: Vec<_> = caches.domains().collect();
    for (index, &(cache, caps)) in domains.iter().enumerate() {
        check()?;
        let share = Share {
            index: index as u64,
            count: domains.len() as u64,
        };
        let pools = PoolBuilder {
            fabric,
            cache,
            layouts,
            caps,
        };
        let mut pending = pools.pending();
        let start = Instant::now();
        let attachments = pools.host_tiers(HostTierPlan {
            local: share.capacity(host.local)?,
            pooled: share.capacity(host.pooled)?,
            handoff_staging_slots: share.split(host.handoff_staging_slots.into())? as u32,
            prefer_locked: host.prefer_locked,
        })?;
        for att in &attachments {
            pending.track_host(&att.pool);
        }
        pending_tiers.tiers.host.extend(attachments);
        pending_tiers.host_dur += start.elapsed();

        check()?;
        let start = Instant::now();
        let attachments = pools.frontier_tiers(FrontierTierPlan::from_budget(
            FrontierBudgetConfig::new(
                share.split(frontier.host_local_frontier_bytes)?,
                share.split(frontier.host_pool_frontier_bytes)?,
            ),
            host.prefer_locked,
        ))?;
        for att in &attachments {
            pending.track_frontier(att);
        }
        pending_tiers.tiers.frontier.extend(attachments);
        pending_tiers.frontier_dur += start.elapsed();

        let start = Instant::now();
        for (spec, scope) in storage {
            check()?;
            let mut spec = spec.clone();
            spec.size_bytes = share.split(spec.size_bytes)?;
            if domains.len() > 1 {
                spec.dir.push(format!("domain-{index}"));
            }
            let opened = pools.storage_with_options(
                &spec.dir,
                spec.priority,
                spec.size_bytes,
                *scope,
                keel_transport::FileOpts {
                    ephemeral: spec.file_lifetime == crate::config::FileLifetime::Ephemeral,
                    ..Default::default()
                },
            );
            let mut info = crate::hooks::StorageData {
                path: spec.dir.clone(),
                priority: spec.priority,
                scope: if *scope == StorageScope::Local {
                    "local"
                } else {
                    "shared"
                },
                file_lifetime: spec.file_lifetime,
                owned: false,
                released: false,
            };
            let (mut attachment, slots) = match opened {
                Ok(pool) => pool,
                Err(error) => {
                    if let Some(hooks) = hooks {
                        hooks.track_storage(info, None);
                    }
                    return Err(error);
                }
            };
            if let Some(hooks) = hooks {
                info.owned = spec.file_lifetime == crate::config::FileLifetime::Ephemeral;
                hooks.track_storage(info, Some(Box::new(attachment.take_release_probe())));
            }
            pending.track_storage(&attachment);
            pending_tiers.tiers.storage.push((attachment, spec, slots));
        }
        pending_tiers.storage_dur += start.elapsed();
        pending_tiers.pending.push(pending);
    }
    Ok(pending_tiers)
}

#[cfg(test)]
mod tests {
    use super::super::{launch::launch_replica_set, tests::Fixture};
    use super::*;

    #[test]
    fn distinct_domains_split_budgets_and_rollback_without_losing_other_owners() {
        let cfg = StandaloneConfig::<Fixture> {
            mock: true,
            ..Default::default()
        };
        let mut plans = cli_plans(&cfg, Path::new("."), NodeRole::Both).unwrap();
        plans[1].page_tokens = plans[0].page_tokens.max(4) * 2;
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let group = launch_replica_set(&plans, &fabric, &layouts, |_| {}).unwrap();
        assert_eq!(group.caches.domains().count(), 2);
        assert!(group.caches.preprocess_domain().is_none());
        let workspace_ids: Vec<_> = group
            .specs
            .iter()
            .flat_map(|s| s.replica.kv_pool().layout_regions().iter().copied())
            .collect();
        let mut ids = std::collections::HashSet::new();
        for &id in &workspace_ids {
            assert!(ids.insert(id));
        }
        let host = HostTierPlan {
            local: PersistentCapacity::Slots(7),
            pooled: PersistentCapacity::Bytes(8192),
            handoff_staging_slots: 3,
            prefer_locked: false,
        };
        let dir = env::temp_dir().join(format!("keel-domain-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let pending = build_tiers(
            Some(&group.caches),
            &fabric,
            &layouts,
            host,
            FrontierBudgetConfig::new(8192, 0),
            &[(
                StoragePoolSpec {
                    file_lifetime: Default::default(),
                    priority: 0,
                    dir: dir.clone(),
                    size_bytes: 32768,
                },
                StorageScope::Local,
            )],
            None,
        )
        .unwrap();
        let tiers = &pending.tiers;
        assert_eq!(tiers.host.len(), 4);
        assert_eq!(tiers.frontier.len(), 2);
        assert_eq!(tiers.storage.len(), 2);
        assert_ne!(tiers.storage[0].1.dir, tiers.storage[1].1.dir);
        for (_, spec, slots) in &tiers.storage {
            let bytes: u64 = fs::read_dir(&spec.dir)
                .unwrap()
                .map(|entry| entry.unwrap().metadata().unwrap().len())
                .sum();
            assert_eq!(spec.size_bytes, 16384);
            assert!(bytes > 0 && bytes <= spec.size_bytes && *slots > 0);
        }
        assert_eq!(
            tiers
                .frontier
                .iter()
                .map(|t| t.requested_bytes)
                .sum::<u64>(),
            8192
        );
        assert_eq!(
            tiers
                .host
                .iter()
                .filter(|t| t.tier == keel_router::CacheTier::HostLocal)
                .map(|t| t.slots_per_kind[0].1)
                .sum::<u32>(),
            7
        );
        assert_eq!(
            tiers
                .host
                .iter()
                .map(|t| t.handoff_staging_slots)
                .sum::<u32>(),
            3
        );
        for (_, id) in tiers
            .host
            .iter()
            .flat_map(|h| h.pool.regions().iter().chain(h.pool.staging_regions()))
            .chain(tiers.frontier.iter().flat_map(|t| &t.regions))
            .chain(tiers.storage.iter().flat_map(|(t, _, _)| &t.regions))
        {
            assert!(ids.insert(*id), "overlapping registry ID {id:?}");
            assert!(layouts.ranks(*id).is_some());
        }
        drop(pending);
        fs::remove_dir_all(dir).unwrap();
        for id in ids {
            assert_eq!(layouts.ranks(id).is_some(), workspace_ids.contains(&id));
        }
    }
}
