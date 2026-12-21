//! Allocation of node-local physical resources for a single cache domain.
use std::path::Path;

use keel_engine::{
    CacheControl, FrontierGroupGeometry, HostFrontierArena, HostFrontierConfig, HostPool,
    HostPoolConfig, HostPoolError, Layouts, PersistentCapacity,
};
use keel_engine_protocol::Capabilities;
use keel_router::{CacheDomain, CacheTier, StorageScope};
use keel_transport::{Fabric, FileOpts, HostOpts};

use crate::{
    FrontierBudgetConfig, FrontierPoolAttachment, HostPoolAttachment, StoragePoolAttachment,
    validate_frontier_tier,
};

pub struct HostTierPlan {
    pub local: PersistentCapacity,
    pub pooled: PersistentCapacity,
    pub handoff_staging_slots: u32,
    pub prefer_locked: bool,
}

/// Host Frontier Group tier budgets for a single cache domain on one node.
/// Zero disables retention on that tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontierTierPlan {
    pub host_local_frontier_bytes: u64,
    pub host_pool_frontier_bytes: u64,
    pub prefer_locked: bool,
    pub align: u64,
}

impl Default for FrontierTierPlan {
    fn default() -> Self {
        Self {
            host_local_frontier_bytes: 0,
            host_pool_frontier_bytes: 0,
            prefer_locked: false,
            align: 64,
        }
    }
}

impl FrontierTierPlan {
    pub const fn from_budget(budget: FrontierBudgetConfig, prefer_locked: bool) -> Self {
        Self {
            host_local_frontier_bytes: budget.host_local_frontier_bytes,
            host_pool_frontier_bytes: budget.host_pool_frontier_bytes,
            prefer_locked,
            align: 64,
        }
    }
}

/// Borrows a single domain's resources. Callers choose which tiers to enable
/// and own the resulting attachments until their NodeMaster shuts down.
pub struct PoolBuilder<'a> {
    pub fabric: &'a Fabric,
    pub cache: &'a dyn CacheControl,
    pub layouts: &'a Layouts,
    pub caps: &'a Capabilities,
}

/// Owns unpublished registrations while a multi-tier workload is being built.
pub struct PendingPools<'a> {
    layouts: &'a Layouts,
    cache: &'a dyn CacheControl,
    cache_ids: Vec<keel_engine::RegionId>,
    ids: Vec<keel_engine::RegionId>,
}

impl PendingPools<'_> {
    pub fn track_host(&mut self, pool: &HostPool) {
        self.cache_ids.extend_from_slice(pool.cache_regions());
        self.ids.extend(
            pool.regions()
                .iter()
                .chain(pool.staging_regions())
                .map(|r| r.1),
        );
    }

    pub fn track_frontier(&mut self, pool: &FrontierPoolAttachment) {
        self.cache_ids
            .extend(pool.arena.regions().iter().map(|r| r.1));
        self.ids.extend(pool.regions.iter().map(|r| r.1));
    }

    pub fn track_storage(&mut self, pool: &StoragePoolAttachment) {
        self.cache_ids.extend_from_slice(&pool.cache_regions);
        self.ids.extend(pool.regions.iter().map(|r| r.1));
    }

    pub fn commit(mut self) {
        self.ids.clear();
    }
}

impl Drop for PendingPools<'_> {
    fn drop(&mut self) {
        if !self.ids.is_empty() {
            self.cache.fail_regions(&self.cache_ids);
            for &id in &self.ids {
                self.layouts.remove(id);
            }
        }
    }
}

impl<'a> PoolBuilder<'a> {
    pub fn pending(&self) -> PendingPools<'a> {
        PendingPools {
            layouts: self.layouts,
            cache: self.cache,
            ids: Vec::new(),
            cache_ids: Vec::new(),
        }
    }

    pub fn host_tiers(&self, plan: HostTierPlan) -> Result<Vec<HostPoolAttachment>, String> {
        let slots = |size: PersistentCapacity| size.slots(self.caps, 64).map_err(|e| e.to_string());
        let pooled = slots(plan.pooled)?;
        let mut local = slots(plan.local)?;
        if local == 0 && pooled == 0 && plan.handoff_staging_slots > 0 {
            // The staging regions travel with a persistent pool registration.
            local = 1;
        }
        let mut attachments = Vec::new();
        let mut pending = self.pending();
        let mut next_pool = None;
        for (tier, count) in [(CacheTier::HostPool, pooled), (CacheTier::HostLocal, local)] {
            if count == 0 {
                continue;
            }
            let staging = if tier == CacheTier::HostLocal || local == 0 {
                plan.handoff_staging_slots
            } else {
                0
            };
            let alloc = |lock| {
                HostPool::alloc_with_config(
                    self.fabric,
                    self.cache,
                    self.layouts,
                    self.caps,
                    &HostPoolConfig {
                        slots: count,
                        handoff_staging_slots: staging,
                        opts: HostOpts {
                            lock,
                            ..HostOpts::default()
                        },
                        align: 64,
                        next_pool,
                    },
                )
            };
            let pool = match alloc(plan.prefer_locked) {
                Err(HostPoolError::Transport(keel_transport::Error::Io(err)))
                    if plan.prefer_locked && err.starts_with("mlock ") =>
                {
                    eprintln!("keel-node: {tier:?} {err}, using unlocked host memory");
                    alloc(false)
                }
                result => result,
            }
            .map_err(|e| format!("allocate {tier:?}: {e}"))?;
            pending.track_host(&pool);
            next_pool = Some(pool.pool());
            attachments.push(HostPoolAttachment {
                tier,
                domain: CacheDomain::from_capabilities(self.caps),
                slots_per_kind: pool
                    .regions()
                    .iter()
                    .map(|(kind, _)| (*kind, count))
                    .collect(),
                handoff_staging_slots: staging,
                scope: StorageScope::Local,
                pool,
            });
        }
        pending.commit();
        attachments.reverse();
        Ok(attachments)
    }

    pub fn storage(
        &self,
        dir: &Path,
        priority: u16,
        budget: u64,
        scope: StorageScope,
    ) -> Result<(StoragePoolAttachment, u32), String> {
        self.storage_with_options(dir, priority, budget, scope, FileOpts::default())
    }

    pub fn storage_with_options(
        &self,
        dir: &Path,
        priority: u16,
        budget: u64,
        scope: StorageScope,
        opts: FileOpts,
    ) -> Result<(StoragePoolAttachment, u32), String> {
        if opts.ephemeral && scope != StorageScope::Local {
            return Err("ephemeral storage requires local scope".into());
        }
        let direct_align = 4096u64;
        let slots = PersistentCapacity::Bytes(budget)
            .slots_with_alignment(self.caps, |kind| {
                if self.caps.span_spec(kind.id).is_some()
                    || StoragePoolAttachment::direct_compatible(kind, direct_align)
                {
                    direct_align
                } else {
                    64
                }
            })
            .map_err(|e| format!("size storage {}: {e}", dir.display()))?;
        if slots == 0 {
            return Err(format!("zero storage budget for {}", dir.display()));
        }
        let attachment = StoragePoolAttachment::open(
            self.fabric,
            self.cache,
            self.layouts,
            self.caps,
            dir,
            priority,
            slots,
            opts,
            direct_align,
        )
        .map_err(|e| format!("open storage {}: {e}", dir.display()))?;
        Ok((attachment.with_scope(scope), slots))
    }

    /// Allocates one dedicated host Frontier Group arena on `tier`
    /// (`CacheTier::HostLocal` or `CacheTier::HostPool`).
    ///
    /// - Rejects `CacheTier::GpuWorkspace` and `CacheTier::Storage { .. }`.
    /// - Returns `Ok(None)` when `budget_bytes == 0`.
    /// - Rejects any nonzero `budget_bytes` smaller than one fixed group.
    /// - Publishes the rounded group capacity and actual allocated bytes.
    pub fn frontier_tier_for(
        &self,
        tier: CacheTier,
        budget_bytes: u64,
        prefer_locked: bool,
        align: u64,
    ) -> Result<Option<FrontierPoolAttachment>, String> {
        validate_frontier_tier(tier).map_err(|e| e.to_string())?;
        if budget_bytes == 0 {
            return Ok(None);
        }
        let eff_align = align.max(1);
        let geom = FrontierGroupGeometry::from_capabilities(self.caps, eff_align)
            .map_err(|e| format!("size frontier {tier:?}: {e}"))?;
        let planned = geom
            .plan_budget(budget_bytes)
            .map_err(|e| format!("size frontier {tier:?}: {e}"))?;
        debug_assert!(planned.groups > 0);

        let alloc = |lock| {
            HostFrontierArena::alloc(
                self.fabric,
                self.cache,
                self.layouts,
                self.caps,
                &HostFrontierConfig {
                    budget_bytes,
                    opts: HostOpts {
                        lock,
                        ..HostOpts::default()
                    },
                    align: eff_align,
                },
            )
        };
        let arena = match alloc(prefer_locked) {
            Err(HostPoolError::Transport(keel_transport::Error::Io(err)))
                if prefer_locked && err.starts_with("mlock ") =>
            {
                eprintln!("keel-node: frontier {tier:?} {err}, using unlocked host memory");
                alloc(false)
            }
            result => result,
        }
        .map_err(|e| format!("allocate frontier {tier:?}: {e}"))?;

        let cap = arena.capacity();
        let regions = arena.layout_regions().to_vec();
        Ok(Some(FrontierPoolAttachment {
            arena,
            tier,
            domain: CacheDomain::from_capabilities(self.caps),
            groups: cap.groups,
            actual_bytes: cap.actual_bytes,
            requested_bytes: cap.requested_bytes,
            group_bytes: cap.group_bytes,
            regions,
            scope: StorageScope::Local,
        }))
    }

    /// Allocates dedicated `HostLocal` and/or `HostPool` Frontier Group arenas
    /// for this cache domain. Supports a host-only frontier cache even when
    /// regular host page slots are zero, and never allocates persistent GPU
    /// request slots or Storage/file regions.
    pub fn frontier_tiers(
        &self,
        plan: FrontierTierPlan,
    ) -> Result<Vec<FrontierPoolAttachment>, String> {
        let mut attachments = Vec::new();
        let mut pending = self.pending();
        for (tier, budget) in [
            (CacheTier::HostLocal, plan.host_local_frontier_bytes),
            (CacheTier::HostPool, plan.host_pool_frontier_bytes),
        ] {
            if let Some(att) =
                self.frontier_tier_for(tier, budget, plan.prefer_locked, plan.align)?
            {
                pending.track_frontier(&att);
                attachments.push(att);
            }
        }
        pending.commit();
        Ok(attachments)
    }

    /// Allocates both regular persistent host page pools (if enabled) and
    /// dedicated host Frontier Group arenas (if enabled).
    pub fn host_tiers_with_frontiers(
        &self,
        host: HostTierPlan,
        frontier: FrontierTierPlan,
    ) -> Result<(Vec<HostPoolAttachment>, Vec<FrontierPoolAttachment>), String> {
        let host_pools = self.host_tiers(host)?;
        let mut pending = self.pending();
        for att in &host_pools {
            pending.track_host(&att.pool);
        }
        let frontier_pools = self.frontier_tiers(frontier)?;
        pending.commit();
        Ok((host_pools, frontier_pools))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine::{Domain, LocalCache};
    use keel_engine_mock::MockConfig;

    #[test]
    fn unpublished_tiers_release_persistent_and_staging_layouts() {
        let caps = frontier_tp4_caps();
        let fabric = Fabric::new(Default::default()).unwrap();
        let cache = LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();
        let builder = PoolBuilder {
            fabric: &fabric,
            cache: &cache,
            layouts: &layouts,
            caps: &caps,
        };
        let tiers = builder
            .host_tiers(HostTierPlan {
                local: PersistentCapacity::Slots(2),
                pooled: PersistentCapacity::Slots(1),
                handoff_staging_slots: 1,
                prefer_locked: false,
            })
            .unwrap();
        let mut pending = builder.pending();
        for tier in &tiers {
            pending.track_host(&tier.pool);
        }
        let ids = pending.ids.clone();
        assert!(ids.len() > 4);
        assert!(ids.iter().all(|&id| layouts.topology(id).is_some()));
        drop(pending);
        assert!(ids.iter().all(|&id| layouts.topology(id).is_none()));
    }

    #[test]
    fn mixed_file_geometry_fits_the_declared_budget() {
        use keel_engine_protocol::{KvLayout, PartSpec};

        let mut caps = MockConfig {
            has_handoff: false,
            has_boundary: true,
            ..Default::default()
        }
        .capabilities();
        assert_eq!(caps.kv_kinds.len(), 2);
        for (kind, offset) in caps.kv_kinds.iter_mut().zip([0, 64]) {
            for rank in &mut kind.ranks {
                rank.layout = KvLayout::SlotMajor;
                rank.slot_bytes = 4160;
                rank.parts = vec![PartSpec { offset, len: 4096 }];
                rank.part_ids = vec!["payload".into()];
            }
        }
        caps.validate().unwrap();
        let stride = (8192 + 4160) * caps.kv_kinds[0].ranks.len() as u64;
        let dir = std::env::temp_dir().join(format!("keel-mixed-storage-{}", std::process::id()));
        let fabric = Fabric::new(Default::default()).unwrap();
        let cache = LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();
        let builder = PoolBuilder {
            fabric: &fabric,
            cache: &cache,
            layouts: &layouts,
            caps: &caps,
        };
        let (_, slots) = builder
            .storage(&dir, 0, stride * 4, StorageScope::Local)
            .unwrap();
        assert_eq!(slots, 4);
        let bytes: u64 = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();
        assert_eq!(bytes, stride * 4);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn storage_rejects_unaligned_spans_before_opening_files() {
        let mut caps = MockConfig {
            has_handoff: false,
            has_boundary: false,
            ..Default::default()
        }
        .capabilities();
        caps.kv_kinds[0].ranks[0].part_ids = vec!["payload".into()];
        caps.kv_kinds[0].ranks[0].parts = vec![keel_engine_protocol::PartSpec {
            offset: 0,
            len: 128,
        }];
        caps.kv_kinds[0].schema = serde_json::from_value(serde_json::json!({
            "storage": "span", "max_object_bytes": 128, "align": 8
        }))
        .unwrap();
        caps.validate().unwrap();
        let fabric = Fabric::new(Default::default()).unwrap();
        let cache = LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();
        let builder = PoolBuilder {
            fabric: &fabric,
            cache: &cache,
            layouts: &layouts,
            caps: &caps,
        };
        let err = builder
            .storage(Path::new("/dev/null"), 0, 8192, StorageScope::Local)
            .err()
            .expect("misaligned payload must be rejected");
        assert!(err.contains("aligned_payload"), "{err}");
    }

    #[test]
    fn state_only_staging_does_not_allocate_persistent_pages() {
        let mut caps = MockConfig {
            has_handoff: false,
            has_boundary: false,
            ..Default::default()
        }
        .capabilities();
        caps.kv_kinds[0].coverage = keel_engine_protocol::Coverage::Handoff;
        caps.kv_kinds[0].ranks[0].part_ids = vec!["payload".into()];
        caps.kv_kinds[0].ranks[0].parts = vec![keel_engine_protocol::PartSpec {
            offset: 0,
            len: 128,
        }];
        caps.kv_kinds[0].schema = serde_json::from_value(serde_json::json!({
            "storage": "span", "max_object_bytes": 128, "align": 8, "independent": true
        }))
        .unwrap();
        caps.validate().unwrap();
        let fabric = Fabric::new(Default::default()).unwrap();
        let cache = LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();
        let builder = PoolBuilder {
            fabric: &fabric,
            cache: &cache,
            layouts: &layouts,
            caps: &caps,
        };
        let tiers = builder
            .host_tiers(HostTierPlan {
                local: PersistentCapacity::Bytes(4096),
                pooled: PersistentCapacity::Slots(12),
                handoff_staging_slots: 3,
                prefer_locked: false,
            })
            .unwrap();
        assert_eq!(tiers.len(), 1);
        assert!(tiers[0].pool.regions().is_empty());
        assert_eq!(tiers[0].pool.staging_regions().len(), 1);
        assert_eq!(tiers[0].handoff_staging_slots, 3);
    }

    #[test]
    fn staging_follows_the_nearest_enabled_tier_once() {
        let caps = MockConfig::default().capabilities();
        let fabric = Fabric::new(Default::default()).unwrap();
        for (local, pooled, nearest) in [
            (2, 3, CacheTier::HostLocal),
            (0, 3, CacheTier::HostPool),
            (2, 0, CacheTier::HostLocal),
            (0, 0, CacheTier::HostLocal),
        ] {
            let cache = LocalCache::new(Domain::of(&caps));
            let layouts = Layouts::default();
            let builder = PoolBuilder {
                fabric: &fabric,
                cache: &cache,
                layouts: &layouts,
                caps: &caps,
            };
            let tiers = builder
                .host_tiers(HostTierPlan {
                    local: PersistentCapacity::Slots(local),
                    pooled: PersistentCapacity::Slots(pooled),
                    handoff_staging_slots: 4,
                    prefer_locked: false,
                })
                .unwrap();
            assert_eq!(tiers[0].tier, nearest);
            assert_eq!(tiers[0].handoff_staging_slots, 4);
            assert_eq!(tiers[0].pool.staging_regions().len(), 2);
            assert!(
                tiers[1..]
                    .iter()
                    .all(|tier| tier.pool.staging_regions().is_empty())
            );
        }
    }

    fn frontier_tp4_caps() -> Capabilities {
        use keel_engine_protocol::{KindId, KvKindSpec, KvLayout, KvRankSpec, PartSpec};
        let mut caps = MockConfig {
            ranks: 4,
            has_boundary: false,
            has_handoff: false,
            ..Default::default()
        }
        .capabilities();
        caps.page_tokens = 64;
        let mk_ranks = |slot_bytes: u64| -> Vec<KvRankSpec> {
            (0..4u32)
                .map(|rank| KvRankSpec {
                    rank,
                    gpu_uuid: None,
                    gpu_ordinal: None,
                    numa: None,
                    slot_bytes,
                    parts: vec![PartSpec {
                        offset: 0,
                        len: slot_bytes,
                    }],
                    part_ids: vec!["data".into()],
                    dtype: "bf16".into(),
                    packing: "dense".into(),
                    layout: KvLayout::SlotMajor,
                })
                .collect()
        };
        caps.kv_kinds = vec![
            KvKindSpec {
                id: KindId(0),
                name: "kv0".into(),
                coverage: keel_engine_protocol::Coverage::EveryPage,
                schema: Default::default(),
                ranks: mk_ranks(32_768),
            },
            KvKindSpec {
                id: KindId(1),
                name: "kv1".into(),
                coverage: keel_engine_protocol::Coverage::EveryPage,
                schema: Default::default(),
                ranks: mk_ranks(8_192),
            },
            KvKindSpec {
                id: KindId(2),
                name: "handoff_state".into(),
                coverage: keel_engine_protocol::Coverage::Handoff,
                schema: Default::default(),
                ranks: mk_ranks(1_048_576),
            },
        ];
        caps.validate().unwrap();
        caps
    }

    #[test]
    fn frontier_budgets_merge_colocated_roles_by_max_per_tier_per_domain() {
        let caps_a = frontier_tp4_caps();
        let mut caps_b = frontier_tp4_caps();
        caps_b.cache_compat = "00000000000000000000000000000002".into();
        let domain_a = CacheDomain::from_capabilities(&caps_a);
        let domain_b = CacheDomain::from_capabilities(&caps_b);

        let merged = FrontierBudgetConfig::merge_colocated_by_domain([
            (domain_a.clone(), FrontierBudgetConfig::new(24_000_000, 0)),
            (
                domain_a.clone(),
                FrontierBudgetConfig::new(12_000_000, 48_000_000),
            ),
            (domain_b.clone(), FrontierBudgetConfig::new(0, 36_000_000)),
        ]);

        assert_eq!(merged.len(), 2);
        assert_eq!(
            merged[&domain_a],
            FrontierBudgetConfig::new(24_000_000, 48_000_000)
        );
        assert_eq!(merged[&domain_b], FrontierBudgetConfig::new(0, 36_000_000));
    }

    #[test]
    fn frontier_tiers_reject_storage_gpu_and_sub_group_and_support_zero_regular_host_slots() {
        let caps = frontier_tp4_caps();
        let group_bytes = 4_358_144u64;
        let fabric = Fabric::new(Default::default()).unwrap();
        let cache = LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();
        let builder = PoolBuilder {
            fabric: &fabric,
            cache: &cache,
            layouts: &layouts,
            caps: &caps,
        };

        // Storage and GPU tiers are explicitly rejected for frontier arenas.
        let err_storage = builder
            .frontier_tier_for(CacheTier::Storage { priority: 0 }, group_bytes, false, 64)
            .err()
            .expect("Storage tier must be rejected");
        assert!(err_storage.contains("Storage"), "{err_storage}");

        let err_gpu = builder
            .frontier_tier_for(CacheTier::GpuWorkspace, group_bytes, false, 64)
            .err()
            .expect("GpuWorkspace tier must be rejected");
        assert!(err_gpu.contains("GpuWorkspace"), "{err_gpu}");

        // Nonzero budget below one fixed group is rejected.
        let err_small = builder
            .frontier_tiers(FrontierTierPlan {
                host_local_frontier_bytes: group_bytes - 1,
                host_pool_frontier_bytes: 0,
                prefer_locked: false,
                align: 64,
            })
            .err()
            .expect("nonzero budget < 1 group must be rejected");
        assert!(
            err_small.contains("smaller than a single slot"),
            "{err_small}"
        );

        // Default zero budgets disable both tiers cleanly.
        let empty = builder.frontier_tiers(FrontierTierPlan::default()).unwrap();
        assert!(empty.is_empty());

        // Host-only frontier cache with ZERO regular host page slots succeeds
        // and publishes rounded group capacity & actual bytes.
        let (host_pools, frontier_pools) = builder
            .host_tiers_with_frontiers(
                HostTierPlan {
                    local: PersistentCapacity::Slots(0),
                    pooled: PersistentCapacity::Slots(0),
                    handoff_staging_slots: 0,
                    prefer_locked: false,
                },
                FrontierTierPlan {
                    host_local_frontier_bytes: 2 * group_bytes + 1234,
                    host_pool_frontier_bytes: 3 * group_bytes + 9999,
                    prefer_locked: false,
                    align: 64,
                },
            )
            .unwrap();

        assert!(host_pools.is_empty());
        assert_eq!(frontier_pools.len(), 2);
        assert_eq!(frontier_pools[0].tier, CacheTier::HostLocal);
        assert_eq!(frontier_pools[0].groups, 2);
        assert_eq!(frontier_pools[0].actual_bytes, 2 * group_bytes);
        assert_eq!(frontier_pools[0].group_bytes, group_bytes);
        assert_eq!(frontier_pools[0].regions.len(), 3);

        assert_eq!(frontier_pools[1].tier, CacheTier::HostPool);
        assert_eq!(frontier_pools[1].groups, 3);
        assert_eq!(frontier_pools[1].actual_bytes, 3 * group_bytes);
        assert_eq!(frontier_pools[1].group_bytes, group_bytes);
        assert_eq!(frontier_pools[1].regions.len(), 3);

        // Spec conversion for FrontierDirectory registration preserves groups/bytes and tier.
        let spec_local = frontier_pools[0]
            .to_frontier_pool_spec(keel_pages::FrontierNodeId(7))
            .unwrap();
        assert_eq!(spec_local.capacity_groups, 2);
        assert_eq!(spec_local.group_bytes, group_bytes);
        assert_eq!(spec_local.tier, keel_pages::FrontierRouteTier::HostLocal);
    }

    #[test]
    fn storage_supports_sub_4k_parts_and_roundtrips_pages() {
        use keel_engine::{LogicalAnchor, LogicalCopy, SlotRef};
        use keel_engine_protocol::{KindId, KvKindSpec, KvLayout, KvRankSpec, PartSpec};

        let mut caps = MockConfig {
            ranks: 2,
            has_boundary: false,
            has_handoff: false,
            ..Default::default()
        }
        .capabilities();
        let mk_ranks = |slot_bytes: u64, lens: &[u64]| -> Vec<KvRankSpec> {
            let mut off = 0u64;
            let parts: Vec<PartSpec> = lens
                .iter()
                .map(|&len| {
                    let spec = PartSpec { offset: off, len };
                    off += len;
                    spec
                })
                .collect();
            (0..2u32)
                .map(|rank| KvRankSpec {
                    rank,
                    gpu_uuid: None,
                    gpu_ordinal: None,
                    numa: None,
                    slot_bytes,
                    parts: parts.clone(),
                    part_ids: (0..lens.len()).map(|i| format!("p{i}")).collect(),
                    dtype: "uint8".into(),
                    packing: "dense".into(),
                    layout: KvLayout::LayerMajor,
                })
                .collect()
        };
        caps.kv_kinds = vec![
            KvKindSpec {
                id: KindId(0),
                name: "kv0".into(),
                coverage: keel_engine_protocol::Coverage::EveryPage,
                schema: Default::default(),
                ranks: mk_ranks(32_000, &[6_400, 6_400, 6_400, 12_800]),
            },
            KvKindSpec {
                id: KindId(1),
                name: "kv1".into(),
                coverage: keel_engine_protocol::Coverage::EveryPage,
                schema: Default::default(),
                ranks: mk_ranks(9_600, &[1_920, 1_920, 1_920, 3_840]),
            },
        ];
        caps.validate().unwrap();

        let dir = std::env::temp_dir().join(format!("keel-sub4k-storage-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let fabric = Fabric::new(Default::default()).unwrap();
        let cache = LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();
        let builder = PoolBuilder {
            fabric: &fabric,
            cache: &cache,
            layouts: &layouts,
            caps: &caps,
        };

        let host_pools = builder
            .host_tiers(HostTierPlan {
                local: PersistentCapacity::Slots(4),
                pooled: PersistentCapacity::Slots(0),
                handoff_staging_slots: 0,
                prefer_locked: false,
            })
            .unwrap();
        let (storage, slots) = builder
            .storage(&dir, 0, 1 << 20, StorageScope::Local)
            .unwrap();
        assert!(slots >= 4, "expected >=4 storage slots, got {slots}");

        let host_k0 = host_pools[0].pool.regions()[0].1;
        let host_k1 = host_pools[0].pool.regions()[1].1;
        let stor_k0 = storage.regions[0].1;
        let stor_k1 = storage.regions[1].1;

        // Fill slot 0 on host, copy Host -> Storage -> Host slot 1, verify byte-exact match.
        let snap = layouts.snapshot([host_k0, host_k1]).unwrap();
        for (rid, seed) in [(host_k0, 0x33u8), (host_k1, 0x77u8)] {
            for rp in &snap.get(rid).unwrap().ranks {
                let keel_transport::RegionRef::Local(r) = &rp.region else {
                    unreachable!()
                };
                let ptr = r.host_ptr().unwrap();
                for (pi, part) in rp.geometry.parts().iter().enumerate() {
                    let start = part.base as usize;
                    let len = part.len as usize;
                    // SAFETY: exclusively owned test buffer.
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(start), len) };
                    slice.fill(seed.wrapping_add(pi as u8).wrapping_add(rp.rank as u8));
                }
            }
        }

        let write_plan = layouts
            .plan(&[
                LogicalCopy {
                    kind: KindId(0),
                    anchor: LogicalAnchor::Page { index: 0 },
                    src: SlotRef {
                        region: host_k0,
                        index: 0,
                        span: None,
                    },
                    dst: SlotRef {
                        region: stor_k0,
                        index: 2,
                        span: None,
                    },
                },
                LogicalCopy {
                    kind: KindId(1),
                    anchor: LogicalAnchor::Page { index: 0 },
                    src: SlotRef {
                        region: host_k1,
                        index: 0,
                        span: None,
                    },
                    dst: SlotRef {
                        region: stor_k1,
                        index: 2,
                        span: None,
                    },
                },
            ])
            .unwrap();
        let batch = keel_transport::Batch::new(write_plan.fabric_ops().to_vec());
        assert!(fabric.submit(batch, Default::default()).wait().is_ok());

        let read_plan = layouts
            .plan(&[
                LogicalCopy {
                    kind: KindId(0),
                    anchor: LogicalAnchor::Page { index: 0 },
                    src: SlotRef {
                        region: stor_k0,
                        index: 2,
                        span: None,
                    },
                    dst: SlotRef {
                        region: host_k0,
                        index: 1,
                        span: None,
                    },
                },
                LogicalCopy {
                    kind: KindId(1),
                    anchor: LogicalAnchor::Page { index: 0 },
                    src: SlotRef {
                        region: stor_k1,
                        index: 2,
                        span: None,
                    },
                    dst: SlotRef {
                        region: host_k1,
                        index: 1,
                        span: None,
                    },
                },
            ])
            .unwrap();
        let batch = keel_transport::Batch::new(read_plan.fabric_ops().to_vec());
        assert!(fabric.submit(batch, Default::default()).wait().is_ok());

        for (rid, seed) in [(host_k0, 0x33u8), (host_k1, 0x77u8)] {
            for rp in &snap.get(rid).unwrap().ranks {
                let keel_transport::RegionRef::Local(r) = &rp.region else {
                    unreachable!()
                };
                let ptr = r.host_ptr().unwrap();
                for (pi, part) in rp.geometry.parts().iter().enumerate() {
                    let start = (part.base + part.stride) as usize;
                    let len = part.len as usize;
                    let expected = seed.wrapping_add(pi as u8).wrapping_add(rp.rank as u8);
                    // SAFETY: exclusively owned test buffer after completed transfer.
                    let slice = unsafe { std::slice::from_raw_parts(ptr.add(start), len) };
                    assert!(slice.iter().all(|&b| b == expected));
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn replicated_planar_kinds_quadruple_host_and_l3_capacity_and_roundtrips_4_rank_gpu() {
        use keel_engine::{LogicalAnchor, LogicalCopy, RankPlace, RegionId, SlotRef};
        use keel_engine_protocol::{KindId, KvKindSpec, KvLayout, KvRankSpec, PartSpec};

        let build_caps = |replicated: bool| -> Capabilities {
            let mut caps = MockConfig {
                ranks: 4,
                has_boundary: false,
                has_handoff: false,
                ..Default::default()
            }
            .capabilities();
            caps.page_tokens = 64;
            let mk_ranks = |slot_bytes: u64, lens: &[u64], layout: KvLayout, packing: &str| {
                let mut off = 0u64;
                let parts: Vec<PartSpec> = lens
                    .iter()
                    .map(|&len| {
                        let spec = PartSpec { offset: off, len };
                        off += len;
                        spec
                    })
                    .collect();
                (0..4u32)
                    .map(|rank| KvRankSpec {
                        rank,
                        gpu_uuid: None,
                        gpu_ordinal: None,
                        numa: None,
                        slot_bytes,
                        parts: parts.clone(),
                        part_ids: (0..lens.len()).map(|i| format!("p{i}")).collect(),
                        dtype: "uint8".into(),
                        packing: packing.into(),
                        layout,
                    })
                    .collect::<Vec<_>>()
            };
            caps.kv_kinds = vec![
                KvKindSpec {
                    id: KindId(0),
                    name: "kv0".into(),
                    coverage: keel_engine_protocol::Coverage::EveryPage,
                    schema: keel_engine_protocol::CacheKindSchema {
                        replicated,
                        ..Default::default()
                    },
                    ranks: mk_ranks(
                        32_000,
                        &[6_400, 6_400, 6_400, 12_800],
                        KvLayout::LayerMajor,
                        "wide-plane",
                    ),
                },
                KvKindSpec {
                    id: KindId(1),
                    name: "kv1".into(),
                    coverage: keel_engine_protocol::Coverage::EveryPage,
                    schema: keel_engine_protocol::CacheKindSchema {
                        replicated,
                        ..Default::default()
                    },
                    ranks: mk_ranks(
                        9_600,
                        &[1_920, 1_920, 1_920, 3_840],
                        KvLayout::LayerMajor,
                        "narrow-plane",
                    ),
                },
                KvKindSpec {
                    id: KindId(2),
                    name: "handoff_state".into(),
                    coverage: keel_engine_protocol::Coverage::Handoff,
                    schema: Default::default(),
                    ranks: mk_ranks(1_048_576, &[1_048_576], KvLayout::SlotMajor, "state"),
                },
            ];
            caps.validate().unwrap();
            caps
        };

        let register = |layouts: &Layouts| {
            layouts
                .register_packings([
                    (
                        "wide-plane",
                        keel_engine::KvPacking::default()
                            .with_planes([160, 40])
                            .unwrap(),
                    ),
                    (
                        "narrow-plane",
                        keel_engine::KvPacking::default()
                            .with_planes([48, 12])
                            .unwrap(),
                    ),
                ])
                .unwrap();
        };
        let sharded_caps = build_caps(false);
        let dedup_caps = build_caps(true);
        // Same byte budget (10 sharded pages = 1,664,000 B) yields exact 4x (40) Host & L3 pages!
        let budget = 166_400u64 * 10;

        let dir_dedup =
            std::env::temp_dir().join(format!("keel-rep-l3-dedup-{}", std::process::id()));
        let dir_sharded =
            std::env::temp_dir().join(format!("keel-rep-l3-sharded-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_dedup);
        let _ = std::fs::remove_dir_all(&dir_sharded);

        let fabric = Fabric::new(Default::default()).unwrap();

        let sharded_cache = LocalCache::new(Domain::of(&sharded_caps));
        let sharded_layouts = Layouts::default();
        register(&sharded_layouts);
        let sharded_builder = PoolBuilder {
            fabric: &fabric,
            cache: &sharded_cache,
            layouts: &sharded_layouts,
            caps: &sharded_caps,
        };
        let sharded_host = sharded_builder
            .host_tiers(HostTierPlan {
                local: PersistentCapacity::Bytes(budget),
                pooled: PersistentCapacity::Slots(0),
                handoff_staging_slots: 0,
                prefer_locked: false,
            })
            .unwrap();
        let (_, sharded_l3_slots) = sharded_builder
            .storage(&dir_sharded, 0, budget, StorageScope::Local)
            .unwrap();
        assert_eq!(sharded_host[0].slots_per_kind[0].1, 10);
        assert_eq!(sharded_l3_slots, 10);

        let cache = LocalCache::new(Domain::of(&dedup_caps));
        let layouts = Layouts::default();
        register(&layouts);
        let builder = PoolBuilder {
            fabric: &fabric,
            cache: &cache,
            layouts: &layouts,
            caps: &dedup_caps,
        };
        let host_pools = builder
            .host_tiers(HostTierPlan {
                local: PersistentCapacity::Bytes(budget),
                pooled: PersistentCapacity::Slots(0),
                handoff_staging_slots: 2,
                prefer_locked: false,
            })
            .unwrap();
        let (storage, dedup_l3_slots) = builder
            .storage(&dir_dedup, 0, budget, StorageScope::Local)
            .unwrap();
        assert_eq!(host_pools[0].slots_per_kind[0].1, 40);
        assert_eq!(host_pools[0].slots_per_kind[1].1, 40);
        assert_eq!(dedup_l3_slots, 40);

        // Verify L3 opened ONLY 1 file per replicated kind (2 files total instead of 8!).
        let mut files: Vec<String> = std::fs::read_dir(&dir_dedup)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        files.sort();
        assert_eq!(files, vec!["storage_p0_k0_r0.kv", "storage_p0_k1_r0.kv"]);
        let disk_bytes: u64 = std::fs::read_dir(&dir_dedup)
            .unwrap()
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();
        assert_eq!(disk_bytes, 40 * (32_000 + 9_600));

        // Simulate 4-rank GPU workspace regions for Kind 0 and Kind 1
        // and roundtrip: GPU(4) -> Host(1) -> L3(1) -> Host(1) -> GPU(4).
        let gpu_slots = 4u32;
        let gpu_k0 = RegionId(900);
        let gpu_k1 = RegionId(901);
        for (kind_idx, rid) in [(0usize, gpu_k0), (1usize, gpu_k1)] {
            let kind = &dedup_caps.kv_kinds[kind_idx];
            let sharding = kind.schema.sharding().encode();
            let (geom, _, total) =
                keel_engine::planar_geometry(&kind.ranks[0].parts, 64, gpu_slots).unwrap();
            let fmt = layouts.packing(&kind.ranks[0].packing).planar_tail(64);
            let mut places = Vec::new();
            for r in 0..4u32 {
                let reg = fabric.alloc_host(total, HostOpts::default()).unwrap();
                places.push(
                    RankPlace::local(r, reg, geom.clone())
                        .with_sharding(sharding.clone())
                        .with_planar_tail(fmt.clone()),
                );
            }
            layouts.insert(rid, places);
        }

        // Write deterministic pattern into slot 0 of all 4 GPU ranks.
        let snap = layouts.snapshot([gpu_k0, gpu_k1]).unwrap();
        for (rid, seed) in [(gpu_k0, 0x3Au8), (gpu_k1, 0x7Cu8)] {
            for rp in &snap.get(rid).unwrap().ranks {
                let keel_transport::RegionRef::Local(r) = &rp.region else {
                    unreachable!()
                };
                let ptr = r.host_ptr().unwrap();
                for (pi, part) in rp.geometry.parts().iter().enumerate() {
                    let start = part.base as usize;
                    let len = part.len as usize;
                    // SAFETY: exclusively owned test buffer before submission.
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.add(start), len) };
                    for (i, b) in slice.iter_mut().enumerate() {
                        *b = seed.wrapping_add(pi as u8).wrapping_add((i % 239) as u8);
                    }
                }
            }
        }

        let host_k0 = host_pools[0].pool.regions()[0].1;
        let host_k1 = host_pools[0].pool.regions()[1].1;
        let stor_k0 = storage.regions[0].1;
        let stor_k1 = storage.regions[1].1;

        // The storage tier must preserve the same plane geometry as the workspace.
        assert_eq!(
            layouts.ranks(stor_k0).unwrap()[0].planar_tail,
            Some(keel_engine::PlanarTailFormat::new(64, [160, 40]).unwrap())
        );
        assert_eq!(
            layouts.ranks(stor_k1).unwrap()[0].planar_tail,
            Some(keel_engine::PlanarTailFormat::new(64, [48, 12]).unwrap())
        );

        // GPU(4) slot 0 -> Host(1) slot 12 -> L3(1) slot 35 -> Host(1) slot 27 -> GPU(4) slot 3
        let steps: &[(&[LogicalCopy], u64)] = &[
            (
                &[
                    LogicalCopy {
                        kind: KindId(0),
                        anchor: LogicalAnchor::Page { index: 0 },
                        src: SlotRef {
                            region: gpu_k0,
                            index: 0,
                            span: None,
                        },
                        dst: SlotRef {
                            region: host_k0,
                            index: 12,
                            span: None,
                        },
                    },
                    LogicalCopy {
                        kind: KindId(1),
                        anchor: LogicalAnchor::Page { index: 0 },
                        src: SlotRef {
                            region: gpu_k1,
                            index: 0,
                            span: None,
                        },
                        dst: SlotRef {
                            region: host_k1,
                            index: 12,
                            span: None,
                        },
                    },
                ],
                32_000 + 9_600,
            ),
            (
                &[
                    LogicalCopy {
                        kind: KindId(0),
                        anchor: LogicalAnchor::Page { index: 0 },
                        src: SlotRef {
                            region: host_k0,
                            index: 12,
                            span: None,
                        },
                        dst: SlotRef {
                            region: stor_k0,
                            index: 35,
                            span: None,
                        },
                    },
                    LogicalCopy {
                        kind: KindId(1),
                        anchor: LogicalAnchor::Page { index: 0 },
                        src: SlotRef {
                            region: host_k1,
                            index: 12,
                            span: None,
                        },
                        dst: SlotRef {
                            region: stor_k1,
                            index: 35,
                            span: None,
                        },
                    },
                ],
                32_000 + 9_600,
            ),
            (
                &[
                    LogicalCopy {
                        kind: KindId(0),
                        anchor: LogicalAnchor::Page { index: 0 },
                        src: SlotRef {
                            region: stor_k0,
                            index: 35,
                            span: None,
                        },
                        dst: SlotRef {
                            region: host_k0,
                            index: 27,
                            span: None,
                        },
                    },
                    LogicalCopy {
                        kind: KindId(1),
                        anchor: LogicalAnchor::Page { index: 0 },
                        src: SlotRef {
                            region: stor_k1,
                            index: 35,
                            span: None,
                        },
                        dst: SlotRef {
                            region: host_k1,
                            index: 27,
                            span: None,
                        },
                    },
                ],
                32_000 + 9_600,
            ),
            (
                &[
                    LogicalCopy {
                        kind: KindId(0),
                        anchor: LogicalAnchor::Page { index: 0 },
                        src: SlotRef {
                            region: host_k0,
                            index: 27,
                            span: None,
                        },
                        dst: SlotRef {
                            region: gpu_k0,
                            index: 3,
                            span: None,
                        },
                    },
                    LogicalCopy {
                        kind: KindId(1),
                        anchor: LogicalAnchor::Page { index: 0 },
                        src: SlotRef {
                            region: host_k1,
                            index: 27,
                            span: None,
                        },
                        dst: SlotRef {
                            region: gpu_k1,
                            index: 3,
                            span: None,
                        },
                    },
                ],
                32_000 + 9_600,
            ),
        ];

        for &(copies, expected_bytes) in steps {
            let plan = layouts.plan(copies).unwrap();
            assert_eq!(plan.payload_bytes(), expected_bytes);
            let batch = keel_transport::Batch::new(plan.fabric_ops().to_vec());
            assert!(fabric.submit(batch, Default::default()).wait().is_ok());
        }

        // Verify ALL 4 GPU ranks at slot 3 match slot 0 byte-for-byte!
        for (rid, seed) in [(gpu_k0, 0x3Au8), (gpu_k1, 0x7Cu8)] {
            for rp in &snap.get(rid).unwrap().ranks {
                let keel_transport::RegionRef::Local(r) = &rp.region else {
                    unreachable!()
                };
                let ptr = r.host_ptr().unwrap();
                for (pi, part) in rp.geometry.parts().iter().enumerate() {
                    let start = (part.base + 3 * part.stride) as usize;
                    let len = part.len as usize;
                    // SAFETY: transfer completed and buffer is exclusively owned.
                    let slice = unsafe { std::slice::from_raw_parts(ptr.add(start), len) };
                    for (i, &b) in slice.iter().enumerate() {
                        let expected = seed.wrapping_add(pi as u8).wrapping_add((i % 239) as u8);
                        assert_eq!(
                            b, expected,
                            "mismatch at region {rid:?} rank {} part {pi} byte {i}",
                            rp.rank
                        );
                    }
                }
            }
        }

        let _ = std::fs::remove_dir_all(&dir_dedup);
        let _ = std::fs::remove_dir_all(&dir_sharded);
    }
}
