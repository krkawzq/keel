//! Preview and execution use the same selectors and layout checks.
use super::*;
use crate::cluster::{HostPoolState, RegionMeta};
use crate::ids::{MigrationMode, NodeLifecycle, StorageScope};
use serde::Serialize;

pub struct MigrationTargetView<'a> {
    pub cluster: &'a ClusterState,
    pub cache: &'a ClusterCache,
    pub source: RegionId,
    pub spec: &'a KvMigrationSpec,
    /// Surviving reachable candidates in the default preference order.
    pub candidates: &'a [PoolId],
}

/// Select a persistent destination. Results are constrained to the
/// prevalidated set, including user-specified node and tier restrictions.
pub trait CacheMigrationPolicy: Send {
    fn select(&self, view: &MigrationTargetView<'_>) -> Option<PoolId>;
}

#[derive(Debug, Serialize)]
pub struct MigrationPreview {
    pub node_id: NodeId,
    pub mode: MigrationMode,
    pub regions: Vec<RegionPreview>,
    pub occupied_slots: u64,
    pub estimated_bytes: Option<u64>,
    pub missing_target_slots: u64,
    pub capacity_deficit_slots: u64,
}

#[derive(Debug, Serialize)]
pub struct RegionPreview {
    pub region: RegionId,
    pub occupied_slots: u32,
    pub estimated_bytes: Option<u64>,
    pub target_pool: Option<PoolId>,
    pub available_slots: u64,
}

fn geometry(cluster: &ClusterState, meta: &RegionMeta) -> (u64, u64) {
    if !meta.exports.is_empty() {
        let replicated = keel_scheduling::prefix::ShardingSpec::decode(&meta.exports[0].sharding)
            .is_ok_and(|s| s.replicated);
        if replicated {
            let bytes = meta.exports[0]
                .parts
                .iter()
                .try_fold(0u64, |sum, part| sum.checked_add(part.len));
            return (bytes.unwrap_or(0), 1);
        }
        let bytes = meta
            .exports
            .iter()
            .flat_map(|e| &e.parts)
            .try_fold(0u64, |sum, part| sum.checked_add(part.len));
        return (bytes.unwrap_or(0), meta.exports.len() as u64);
    }
    // Embedded engines can supply the layout through their registration.
    if let Some(k) = cluster
        .node(meta.node)
        .into_iter()
        .flat_map(|n| &n.replica_ids)
        .filter_map(|id| cluster.replica(*id))
        .find(|r| r.workspace_regions.contains(&meta.region))
        .and_then(|r| r.capabilities.kv_kinds.get(usize::from(meta.kind.0)))
    {
        let ranks = k.persistent_ranks();
        let bytes = ranks
            .iter()
            .flat_map(|r| &r.parts)
            .try_fold(0u64, |sum, part| sum.checked_add(part.len));
        return (bytes.unwrap_or(0), ranks.len() as u64);
    }
    (0, 1)
}

pub(super) fn sources(
    cluster: &ClusterState,
    cache: &ClusterCache,
    node: NodeId,
    spec: &KvMigrationSpec,
) -> Vec<RegionMigrationState> {
    let mut regions = Vec::new();
    if let Some(max_tier) = spec.max_tier
        && let Some(n) = cluster.node(node)
    {
        for &region in &n.region_ids {
            let Some(meta) = cluster.region(region) else {
                continue;
            };
            if meta.tier > max_tier
                || spec.skip_shared_storage && meta.scope == StorageScope::Shared
                || spec.source_region.is_some_and(|id| id != region)
                || spec.source_replica.is_some_and(|id| {
                    cluster
                        .replica(id)
                        .is_none_or(|r| !r.workspace_regions.contains(&region))
                })
                || !cache.region_in_any_pool(region)
                || spec
                    .source_pool
                    .is_some_and(|p| cache.region_occupancy(region, p).is_none())
            {
                continue;
            }
            let Some(domain) = cache.region_domain(region).cloned() else {
                continue;
            };
            let (slot_bytes, ranks) = geometry(cluster, meta);
            regions.push(RegionMigrationState {
                region,
                domain,
                kind: meta.kind,
                tier: meta.tier,
                slot_bytes,
                ranks,
                was_draining: meta.draining,
                missed_target: false,
                cursor: 0,
                pass_done: false,
                saw_pinned: false,
            });
        }
    }
    regions.sort_by_key(|r| (r.tier, r.region));
    regions
}

impl RegionMigrationState {
    pub(super) fn occupied(&self, cache: &ClusterCache, spec: &KvMigrationSpec) -> u32 {
        cache.region_used(self.region, spec.source_pool)
    }

    fn targets<'a>(
        &'a self,
        cluster: &'a ClusterState,
        spec: &'a KvMigrationSpec,
        pool: &'a HostPoolState,
    ) -> impl Iterator<Item = RegionId> + 'a {
        pool.regions.iter().filter_map(move |&(kind, id)| {
            let meta = cluster.region(id)?;
            let source = cluster.region(self.region)?;
            (kind == self.kind
                && meta.node != source.node
                && !meta.draining
                && cluster
                    .node(meta.node)
                    .is_some_and(|n| n.healthy && n.lifecycle == NodeLifecycle::Active)
                && spec.target_node.is_none_or(|target| target == meta.node)
                && cluster.can_transfer(self.region, id))
            .then_some(id)
        })
    }

    pub(super) fn destination(
        &self,
        cluster: &ClusterState,
        cache: &ClusterCache,
        spec: &KvMigrationSpec,
        policy: Option<&dyn CacheMigrationPolicy>,
    ) -> Option<PoolId> {
        let mut pools: Vec<_> = cluster
            .host_pools()
            .filter(|p| {
                p.domain == self.domain
                    && spec.target_pool.is_none_or(|id| id == p.pool_id)
                    && match spec.target_policy {
                        MigrationTargetPolicy::ExplicitTier(t) => p.tier == t,
                        MigrationTargetPolicy::AutoFallback => {
                            p.tier >= CacheTier::HostPool
                                || spec.target_pool.is_some()
                                || spec.target_node.is_some()
                        }
                    }
                    && self.targets(cluster, spec, p).next().is_some()
            })
            .collect();
        pools.sort_by_key(|p| (self.tier != p.tier, p.tier, p.pool_id));
        if let Some(policy) = policy {
            let candidates: Vec<_> = pools.iter().map(|p| p.pool_id).collect();
            policy
                .select(&MigrationTargetView {
                    cluster,
                    cache,
                    source: self.region,
                    spec,
                    candidates: &candidates,
                })
                .filter(|p| candidates.contains(p))
        } else {
            pools.first().map(|p| p.pool_id)
        }
    }
}

impl KvMigrationManager {
    pub(crate) fn validate(
        &self,
        cluster: &ClusterState,
        cache: &ClusterCache,
        node: NodeId,
        spec: &KvMigrationSpec,
    ) -> Result<(), String> {
        if cluster.node(node).is_none_or(|n| !n.healthy) {
            return Err("migration needs a live source".into());
        }
        if spec.max_in_flight_batches == 0
            || spec.max_slots_per_batch == 0
            || [
                spec.max_in_flight_bytes,
                spec.max_batch_bytes,
                spec.bandwidth_bytes_per_sec,
            ]
            .contains(&Some(0))
        {
            return Err("migration budgets must be positive".into());
        }
        if let Some(id) = spec.target_node
            && (id == node
                || !cluster
                    .node(id)
                    .is_some_and(|n| n.healthy && n.lifecycle == NodeLifecycle::Active))
        {
            return Err("target must be a distinct active node".into());
        }
        if let Some(id) = spec.target_pool
            && cluster.host_pool(id).is_none()
        {
            return Err("unknown persistent target pool".into());
        }
        if spec.target_policy == MigrationTargetPolicy::ExplicitTier(CacheTier::GpuWorkspace) {
            return Err("migration requires a persistent destination".into());
        }
        let regions = sources(cluster, cache, node, spec);
        if regions.is_empty()
            && (spec.source_replica.is_some()
                || spec.source_pool.is_some()
                || spec.source_region.is_some())
        {
            return Err("migration selectors do not match any source region".into());
        }
        let cap = spec
            .max_in_flight_bytes
            .into_iter()
            .chain(spec.max_batch_bytes)
            .min();
        if cap.is_some() || spec.bandwidth_bytes_per_sec.is_some() {
            for r in &regions {
                if r.slot_bytes == 0 {
                    return Err(format!(
                        "missing migration byte geometry for {:?}",
                        r.region
                    ));
                }
                if cap.is_some_and(|c| c < r.slot_bytes) && !cache.variable_region(r.region) {
                    return Err(format!("budget cannot fit one slot of {:?}", r.region));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn preview(
        &self,
        cluster: &ClusterState,
        cache: &ClusterCache,
        node: NodeId,
        spec: &KvMigrationSpec,
    ) -> Result<MigrationPreview, String> {
        self.validate(cluster, cache, node, spec)?;
        let mut plan = MigrationPreview {
            node_id: node,
            mode: spec.mode,
            regions: Vec::new(),
            occupied_slots: 0,
            estimated_bytes: Some(0),
            missing_target_slots: 0,
            capacity_deficit_slots: 0,
        };
        let mut available = HashMap::new();
        for r in sources(cluster, cache, node, spec) {
            let occupied_slots = r.occupied(cache, spec);
            let estimated_bytes = (r.slot_bytes != 0 || occupied_slots == 0)
                .then(|| r.slot_bytes.checked_mul(u64::from(occupied_slots)))
                .flatten();
            plan.estimated_bytes = plan
                .estimated_bytes
                .zip(estimated_bytes)
                .and_then(|(a, b)| a.checked_add(b));
            plan.occupied_slots += u64::from(occupied_slots);
            let target_pool = r.destination(cluster, cache, spec, self.policy.as_deref());
            let mut available_slots = 0;
            if let Some(pool) = target_pool.and_then(|p| cluster.host_pool(p)) {
                let mut needed = u64::from(occupied_slots);
                for region in r.targets(cluster, spec, pool) {
                    let left = available.entry((pool.pool_id, region)).or_insert_with(|| {
                        cache
                            .region_occupancy(region, pool.pool_id)
                            .map_or(0, |(_, free)| u64::from(free))
                    });
                    available_slots += *left;
                    let count = (*left).min(needed);
                    *left -= count;
                    needed -= count;
                }
                plan.capacity_deficit_slots += needed;
            } else {
                plan.missing_target_slots += u64::from(occupied_slots);
            }
            plan.regions.push(RegionPreview {
                region: r.region,
                occupied_slots,
                estimated_bytes,
                target_pool,
                available_slots,
            });
        }
        Ok(plan)
    }
}
