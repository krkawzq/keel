use super::*;
use crate::wire::fleet::{FrontierStatus, RegionShare, RegionStatus};

impl ClusterCache {
    pub(crate) fn registrations(
        &self,
        cluster: &ClusterState,
    ) -> (Vec<RegionStatus>, Vec<FrontierStatus>) {
        // Index pool shares once. Scanning slots or rescanning every pool for
        // every region would put dashboard polling on the scheduling hot path.
        let mut shares: BTreeMap<RegionId, Vec<RegionShare>> = BTreeMap::new();
        let mut frontiers = Vec::new();
        for dom in &self.domains {
            for (&pool, regions) in &dom.pool_regions {
                for &(_, region) in regions {
                    let occupancy = self.region_occupancy(region, pool);
                    shares.entry(region).or_default().push(RegionShare {
                        pool,
                        used: occupancy.map(|(used, _)| used),
                        free: occupancy.map(|(_, free)| free),
                    });
                }
            }
            for (&id, pool) in &dom.frontier_pools {
                let capacity = dom.dir.frontiers().pool_availability(id);
                frontiers.push(FrontierStatus {
                    node: pool.node,
                    tier: match pool.tier {
                        pages::FrontierTier::HostLocal => CacheTier::HostLocal,
                        pages::FrontierTier::HostPool => CacheTier::HostPool,
                    },
                    regions: pool
                        .snapshot_regions
                        .iter()
                        .chain(&pool.tail_regions)
                        .map(|r| r.1)
                        .collect(),
                    groups: pool.groups,
                    free_groups: capacity.and_then(|v| v.0),
                    writable: capacity.is_some_and(|v| v.1) && dom.frontier_admissions_enabled,
                    allocated_bytes: pool.actual_bytes,
                    group_bytes: pool.group_bytes,
                });
            }
        }
        frontiers.sort_by_key(|f| (f.node, f.tier, f.regions.first().copied()));
        let mut regions = Vec::new();
        for node in cluster.all_nodes() {
            for &region in &node.region_ids {
                let Some(meta) = cluster.region(region) else {
                    continue;
                };
                let arena = self
                    .global_to_native_region
                    .get(&region)
                    .and_then(|&(idx, native)| self.domains[idx].dir.arena_stats(native));
                let slot_bytes = if arena.is_some() {
                    None
                } else {
                    cluster.fixed_slot_payload_bytes(region)
                };
                let mut entries = shares.remove(&region).unwrap_or_default();
                entries.sort_by_key(|s| s.pool);
                regions.push(RegionStatus {
                    node: node.id,
                    region,
                    tier: meta.tier,
                    scope: meta.scope,
                    kind: meta.kind,
                    name: self
                        .region_domain(region)
                        .and_then(|d| d.kinds.get(meta.kind.0 as usize))
                        .map(|k| k.0.clone()),
                    slots: meta.slots,
                    exports: meta.exports.len(),
                    draining: meta.draining || self.is_region_draining(region),
                    shares: entries,
                    slot_bytes,
                    arena_capacity_bytes: arena.map(|v| v.capacity_bytes),
                    arena_reserved_bytes: arena.map(|v| v.reserved_bytes),
                });
            }
        }
        (regions, frontiers)
    }
}
