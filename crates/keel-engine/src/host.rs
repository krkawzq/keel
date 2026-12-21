use keel_engine_protocol::{Capabilities, Coverage, KvLayout, KvRankSpec};
use keel_pages::Geometry;
use keel_scheduling::kv::ArenaConfig;
use keel_transport::{Fabric, HostOpts};

use crate::layout::packed_geometry;
use crate::{
    CacheControl, CacheError, Domain, KindId, Layouts, PoolClass, PoolId, PoolSpec, RankPlace,
    RegionId, SlotRef,
};

/// Configuration for allocating a persistent Host KV pool and optional independent
/// `HostHandoffStaging` regions (kept outside `keel-pages` LRU pools).
#[derive(Debug, Clone)]
pub struct HostPoolConfig {
    /// Logical slot count for each persistent `EveryPage` and `Boundary` kind.
    pub slots: u32,
    /// Optional independent staging slots for each `EveryPage` and `Handoff` kind,
    /// used to offload unsealed Prefill tail pages and Handoff state when Decode is saturated.
    pub handoff_staging_slots: u32,
    pub opts: HostOpts,
    pub align: u64,
    /// Optional downstream persistent pool in the multi-level LRU chain (e.g. `ClusterCold`).
    pub next_pool: Option<PoolId>,
}

impl Default for HostPoolConfig {
    fn default() -> Self {
        Self {
            slots: 64,
            handoff_staging_slots: 0,
            opts: HostOpts::default(),
            align: 64,
            next_pool: None,
        }
    }
}

/// A persistent Master-owned host memory pool registered in `CacheControl` and `Layouts`,
/// with optional non-LRU `HostHandoffStaging` regions.
#[derive(Debug)]
pub struct HostPool {
    pool: PoolId,
    cache_regions: Vec<RegionId>,
    regions: Vec<(KindId, RegionId)>,
    staging_regions: Vec<(KindId, RegionId)>,
}

/// Failure allocating or registering a persistent host pool.
#[derive(Debug, thiserror::Error)]
pub enum HostPoolError {
    #[error(transparent)]
    Cache(#[from] CacheError),
    #[error(transparent)]
    Transport(#[from] keel_transport::Error),
    #[error("persistent KV budget {budget} bytes is smaller than a single slot ({stride} bytes)")]
    Insufficient { budget: u64, stride: u64 },
    #[error("frontier host arena requires at least one Handoff snapshot kind")]
    UnsupportedFrontier,
    #[error("host pool slot geometry overflow")]
    Size,
}

impl HostPool {
    /// Allocates packed persistent host regions for every `EveryPage` and `Boundary`
    /// kind declared in `caps`.
    pub fn alloc(
        fabric: &Fabric,
        cache: &dyn CacheControl,
        layouts: &Layouts,
        caps: &Capabilities,
        slots: u32,
        opts: HostOpts,
        align: u64,
    ) -> Result<Self, HostPoolError> {
        Self::alloc_with_config(
            fabric,
            cache,
            layouts,
            caps,
            &HostPoolConfig {
                slots,
                handoff_staging_slots: 0,
                opts,
                align,
                next_pool: None,
            },
        )
    }

    /// Allocates packed persistent host regions and optional independent `HostHandoffStaging`
    /// regions according to `config`.
    pub fn alloc_with_config(
        fabric: &Fabric,
        cache: &dyn CacheControl,
        layouts: &Layouts,
        caps: &Capabilities,
        config: &HostPoolConfig,
    ) -> Result<Self, HostPoolError> {
        if *cache.domain() != Domain::of(caps) {
            return Err(CacheError::Domain.into());
        }
        layouts.validate_planners(caps)?;
        cache.configure_schema(caps)?;
        // A failed mlock may be retried with pageable memory. Acquire all
        // physical buffers concurrently before publishing any of them to cache or layouts.
        struct HostAllocTask<'a> {
            group_idx: usize,
            rank: &'a KvRankSpec,
            geometry: Geometry,
            len: u64,
        }

        let mut groups: Vec<(KindId, bool, u32, usize)> = Vec::new();
        let mut tasks: Vec<HostAllocTask<'_>> = Vec::new();
        for kind in &caps.kv_kinds {
            for (staging, slots) in [(false, config.slots), (true, config.handoff_staging_slots)] {
                let include = if staging {
                    slots > 0 && matches!(kind.coverage, Coverage::EveryPage | Coverage::Handoff)
                } else {
                    matches!(kind.coverage, Coverage::EveryPage | Coverage::Boundary)
                };
                if include {
                    let persistent_ranks = kind.persistent_ranks();
                    let group_idx = groups.len();
                    groups.push((kind.id, staging, slots, persistent_ranks.len()));
                    for rank in persistent_ranks {
                        let (geometry, len) = persistent_geometry(
                            rank,
                            config.align,
                            caps.physical_slots(kind.id, slots),
                            ArenaConfig::from_caps(caps, kind.id),
                        )
                        .ok_or(HostPoolError::Size)?;
                        tasks.push(HostAllocTask {
                            group_idx,
                            rank,
                            geometry,
                            len,
                        });
                    }
                }
            }
        }

        let specs: Vec<(u64, HostOpts)> = tasks
            .iter()
            .map(|task| {
                let mut rank_opts = config.opts;
                if rank_opts.numa.is_none() {
                    rank_opts.numa = task.rank.numa;
                }
                (task.len, rank_opts)
            })
            .collect();
        let allocated = fabric.alloc_host_batch(&specs)?;

        let mut group_ranks: Vec<Vec<RankPlace>> = groups
            .iter()
            .map(|&(_, _, _, n)| Vec::with_capacity(n))
            .collect();
        for (task, region) in tasks.into_iter().zip(allocated) {
            let kind = groups[task.group_idx].0;
            if let Some((align, _)) = caps.span_spec(kind)
                && region
                    .host_ptr()
                    .is_none_or(|addr| !(addr as u64).is_multiple_of(align))
            {
                return Err(HostPoolError::Cache(CacheError::Config(format!(
                    "host arena base is not aligned to {align} bytes"
                ))));
            }
            group_ranks[task.group_idx].push(
                RankPlace::local(task.rank.rank, region, task.geometry)
                    .with_sharding(caps.sharding(kind).encode())
                    .with_planar_tail(
                        layouts
                            .packing(&task.rank.packing)
                            .planar_tail(caps.page_tokens),
                    ),
            );
        }
        let mut cache_regions = Vec::with_capacity(groups.len());
        let registration = (|| {
            let mut quotas = Vec::new();
            for &(kind, staging, slots, _) in &groups {
                let region = cache.add_region(kind, slots)?;
                cache_regions.push(region);
                if !staging {
                    quotas.push((region, slots));
                }
            }
            cache.add_pool(&PoolSpec {
                class: PoolClass::Persistent,
                quotas,
                next: config.next_pool,
            })
        })();
        let pool = registration.inspect_err(|_| {
            cache.fail_regions(&cache_regions);
        })?;
        // Each local directory starts at zero. The registry is shared by
        // every partition until the router assigns global IDs.
        let mut regions = Vec::new();
        let mut staging_regions = Vec::new();
        for (((kind, staging, _, _), ranks), &region) in
            groups.into_iter().zip(group_ranks).zip(&cache_regions)
        {
            let out = if staging {
                &mut staging_regions
            } else {
                &mut regions
            };
            out.push((kind, layouts.insert_non_colliding(region, ranks)));
        }
        Ok(Self {
            pool,
            cache_regions,
            regions,
            staging_regions,
        })
    }

    /// Directory IDs for rolling back the persistent and staging allocations.
    pub fn cache_regions(&self) -> &[RegionId] {
        &self.cache_regions
    }

    pub fn pool(&self) -> PoolId {
        self.pool
    }

    pub fn regions(&self) -> &[(KindId, RegionId)] {
        &self.regions
    }

    /// Independent `HostHandoffStaging` regions (not managed by any `keel-pages` LRU pool).
    pub fn staging_regions(&self) -> &[(KindId, RegionId)] {
        &self.staging_regions
    }
}

/// One descriptor per worst-case object on a persistent tier. The workspace
/// byte limit applies only to the active arena.
pub fn persistent_geometry(
    rank: &KvRankSpec,
    align: u64,
    slots: u32,
    span: Option<ArenaConfig>,
) -> Option<(Geometry, u64)> {
    if let Some(arena) = span {
        return Some((
            Geometry::single(0, arena.stride, arena.max),
            arena.bytes(slots, false)?,
        ));
    }
    match rank.layout {
        KvLayout::SlotMajor => packed_geometry(&rank.parts, rank.slot_bytes, align, slots),
        KvLayout::LayerMajor => {
            let lens: Vec<u64> = rank.parts.iter().map(|p| p.len).collect();
            let geometry = Geometry::packed(&lens, 0, align);
            let stride = geometry.parts().first()?.stride;
            let total = stride.checked_mul(u64::from(slots))?;
            geometry.extent(total, slots).ok()?;
            Some((geometry, total.max(1)))
        }
    }
}

/// Capacity of each persistent KV kind, excluding private handoff staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersistentCapacity {
    Slots(u32),
    Bytes(u64),
}

impl PersistentCapacity {
    pub fn from_limits(slots: u32, bytes: Option<u64>) -> Result<Self, &'static str> {
        match (slots, bytes.unwrap_or(0)) {
            (slots, 0) => Ok(Self::Slots(slots)),
            (0, bytes) => Ok(Self::Bytes(bytes)),
            _ => Err("specify only one of slots and bytes"),
        }
    }

    pub fn slots(self, caps: &Capabilities, align: u64) -> Result<u32, HostPoolError> {
        self.slots_with_alignment(caps, |_| align)
    }

    /// Size mixed storage tiers using each kind's actual packing alignment.
    pub fn slots_with_alignment(
        self,
        caps: &Capabilities,
        alignment: impl Fn(&keel_engine_protocol::KvKindSpec) -> u64,
    ) -> Result<u32, HostPoolError> {
        if !caps.has_page_cache() {
            return Ok(0);
        }
        let budget = match self {
            Self::Slots(slots) => return Ok(slots),
            Self::Bytes(0) => return Ok(0),
            Self::Bytes(bytes) => bytes,
        };
        let schema = caps
            .cache_schema()
            .map_err(|e| CacheError::Config(e.to_string()))?;
        let mut stride = 0u64;
        let mut grouped = Vec::new();
        for (kind, spec) in caps.kv_kinds.iter().zip(schema) {
            if !matches!(kind.coverage, Coverage::EveryPage | Coverage::Boundary) {
                continue;
            }
            let align = alignment(kind);
            let mut rank_bytes = 0u64;
            for rank in kind.persistent_ranks() {
                let (_, bytes) =
                    persistent_geometry(rank, align, 1, ArenaConfig::from_caps(caps, kind.id))
                        .ok_or(HostPoolError::Size)?;
                rank_bytes = rank_bytes.checked_add(bytes).ok_or(HostPoolError::Size)?;
            }
            stride = stride.checked_add(rank_bytes).ok_or(HostPoolError::Size)?;
            if spec.rank_groups.len() > 1 {
                grouped.push((spec.rank_groups.len() as u32, rank_bytes));
            }
        }
        let count = budget.checked_div(stride).ok_or(HostPoolError::Size)?;
        if count == 0 {
            return Err(HostPoolError::Insufficient { budget, stride });
        }
        let mut low = count.min(u64::from(u32::MAX)) as u32;
        if grouped.is_empty() {
            return Ok(low);
        }

        // Each kind rounds up independently. Mixed group counts and full
        // replication make an average bytes-per-slot estimate unsafe.
        let ungrouped = stride - grouped.iter().map(|&(_, bytes)| bytes).sum::<u64>();
        let mut high = u32::MAX;
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            let mut need = u128::from(ungrouped) * u128::from(mid);
            for &(groups, bytes) in &grouped {
                need += u128::from(bytes) * u128::from(mid.div_ceil(groups));
            }
            if need <= u128::from(budget) {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        Ok(low)
    }
}

/// Per-kind byte sizing for one fixed Frontier Group across all participating ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontierKindSizing {
    pub kind: KindId,
    pub coverage: Coverage,
    pub rank_count: usize,
    /// Unaligned payload bytes per rank before extra alignment (sum of part lengths).
    pub raw_bytes_per_rank: u64,
    /// Aligned stride bytes per rank in the dedicated host frontier arena.
    pub aligned_bytes_per_rank: u64,
    /// Unaligned payload bytes across all participating ranks for this kind.
    pub raw_group_bytes: u64,
    /// Aligned host arena bytes across all participating ranks for this kind.
    pub aligned_group_bytes: u64,
}

/// Fixed sizing of one Frontier Group derived from registered part geometry:
/// compact snapshot (`Coverage::Handoff`) + one full page of each
/// `Coverage::EveryPage` kind reserved in lockstep at the same group index
/// across every participating rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontierGroupGeometry {
    pub kinds: Vec<FrontierKindSizing>,
    pub align: u64,
    pub rank_count: usize,
    /// Largest combined payload of any one persistent rank.
    pub raw_bytes_per_rank: u64,
    /// Unaligned bytes per group across all materialized ranks.
    pub raw_group_bytes: u64,
    /// Largest combined aligned allocation of any one persistent rank.
    pub aligned_bytes_per_rank: u64,
    /// Aligned bytes per group across all ranks in host arenas.
    pub aligned_group_bytes: u64,
}

/// Published sizing result for one host frontier tier (`HostLocal` or `HostPool`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontierTierCapacity {
    /// Configured node-wide byte budget for this tier (`0` = disabled).
    pub requested_bytes: u64,
    /// Rounded capacity in fixed Frontier Groups (`0` when disabled).
    pub groups: u32,
    /// Actual allocated host bytes (`groups * group_bytes`).
    pub actual_bytes: u64,
    /// Aligned bytes per fixed Frontier Group across all ranks.
    pub group_bytes: u64,
    /// Unaligned payload bytes per fixed Frontier Group across all ranks.
    pub raw_group_bytes: u64,
}

impl FrontierGroupGeometry {
    /// Compute fixed Frontier Group geometry from registered `Capabilities`.
    ///
    /// Includes every `Coverage::Handoff` kind (snapshot) and every
    /// `Coverage::EveryPage` kind (private tail), preserving all participating
    /// ranks without collapsing rank groups.
    pub fn from_capabilities(caps: &Capabilities, align: u64) -> Result<Self, HostPoolError> {
        caps.validate()
            .map_err(|e| CacheError::Config(e.to_string()))?;
        let eff_align = align.max(1);
        let mut kinds = Vec::new();
        let mut has_handoff = false;
        let rank_count = usize::from(keel_scheduling::kv::frontier_rank_count(caps));
        if rank_count == 0 {
            return Err(HostPoolError::UnsupportedFrontier);
        }
        let mut totals = std::collections::BTreeMap::new();
        let mut raw_group_bytes = 0u64;
        let mut aligned_group_bytes = 0u64;

        for kind in &caps.kv_kinds {
            if !matches!(kind.coverage, Coverage::Handoff | Coverage::EveryPage) {
                continue;
            }
            if kind.coverage == Coverage::Handoff {
                has_handoff = true;
            }
            let persistent_ranks = kind.persistent_ranks();
            if persistent_ranks.is_empty() {
                return Err(HostPoolError::Size);
            }
            let span = ArenaConfig::from_caps(caps, kind.id);
            let mut kind_raw_total = 0u64;
            let mut kind_aligned_total = 0u64;
            let mut kind_raw_per_rank = 0u64;
            let mut kind_aligned_per_rank = 0u64;

            for rank in &persistent_ranks {
                let raw_rank = if let Some(arena) = span {
                    arena.max
                } else {
                    rank.parts
                        .iter()
                        .try_fold(0u64, |acc, p| acc.checked_add(p.len))
                        .ok_or(HostPoolError::Size)?
                };
                let (_, aligned_rank) =
                    persistent_geometry(rank, eff_align, 1, span).ok_or(HostPoolError::Size)?;
                let (raw, aligned) = totals.entry(rank.rank).or_insert((0u64, 0u64));
                *raw = raw.checked_add(raw_rank).ok_or(HostPoolError::Size)?;
                *aligned = aligned
                    .checked_add(aligned_rank)
                    .ok_or(HostPoolError::Size)?;
                kind_raw_per_rank = kind_raw_per_rank.max(raw_rank);
                kind_aligned_per_rank = kind_aligned_per_rank.max(aligned_rank);
                kind_raw_total = kind_raw_total
                    .checked_add(raw_rank)
                    .ok_or(HostPoolError::Size)?;
                kind_aligned_total = kind_aligned_total
                    .checked_add(aligned_rank)
                    .ok_or(HostPoolError::Size)?;
            }

            raw_group_bytes = raw_group_bytes
                .checked_add(kind_raw_total)
                .ok_or(HostPoolError::Size)?;
            aligned_group_bytes = aligned_group_bytes
                .checked_add(kind_aligned_total)
                .ok_or(HostPoolError::Size)?;

            kinds.push(FrontierKindSizing {
                kind: kind.id,
                coverage: kind.coverage,
                rank_count: persistent_ranks.len(),
                raw_bytes_per_rank: kind_raw_per_rank,
                aligned_bytes_per_rank: kind_aligned_per_rank,
                raw_group_bytes: kind_raw_total,
                aligned_group_bytes: kind_aligned_total,
            });
        }

        if !has_handoff || aligned_group_bytes == 0 {
            return Err(HostPoolError::UnsupportedFrontier);
        }

        Ok(Self {
            kinds,
            align: eff_align,
            rank_count,
            raw_bytes_per_rank: totals
                .values()
                .map(|v| v.0)
                .max()
                .ok_or(HostPoolError::Size)?,
            raw_group_bytes,
            aligned_bytes_per_rank: totals
                .values()
                .map(|v| v.1)
                .max()
                .ok_or(HostPoolError::Size)?,
            aligned_group_bytes,
        })
    }

    /// Size a host frontier tier from a byte budget.
    ///
    /// - `0` disables retention on that tier (`groups == 0`, `actual_bytes == 0`).
    /// - Any nonzero value below one full Frontier Group is rejected with
    ///   [`HostPoolError::Insufficient`].
    /// - Otherwise rounds down to whole fixed Frontier Groups and reports both
    ///   the rounded group count and exact allocated bytes.
    pub fn plan_budget(&self, budget_bytes: u64) -> Result<FrontierTierCapacity, HostPoolError> {
        if budget_bytes == 0 {
            return Ok(FrontierTierCapacity {
                requested_bytes: 0,
                groups: 0,
                actual_bytes: 0,
                group_bytes: self.aligned_group_bytes,
                raw_group_bytes: self.raw_group_bytes,
            });
        }
        if budget_bytes < self.aligned_group_bytes {
            return Err(HostPoolError::Insufficient {
                budget: budget_bytes,
                stride: self.aligned_group_bytes,
            });
        }
        let groups = (budget_bytes / self.aligned_group_bytes).min(u64::from(u32::MAX)) as u32;
        let actual_bytes = u64::from(groups)
            .checked_mul(self.aligned_group_bytes)
            .ok_or(HostPoolError::Size)?;
        Ok(FrontierTierCapacity {
            requested_bytes: budget_bytes,
            groups,
            actual_bytes,
            group_bytes: self.aligned_group_bytes,
            raw_group_bytes: self.raw_group_bytes,
        })
    }
}

/// Configuration for allocating a dedicated host Frontier Group arena.
#[derive(Debug, Clone)]
pub struct HostFrontierConfig {
    /// Node-wide byte budget across all participating ranks (`0` disables).
    pub budget_bytes: u64,
    pub opts: HostOpts,
    pub align: u64,
}

impl Default for HostFrontierConfig {
    fn default() -> Self {
        Self {
            budget_bytes: 0,
            opts: HostOpts::default(),
            align: 64,
        }
    }
}

/// Lockstep host slots belonging to one Frontier Group index.
///
/// For an aligned cursor (`tail_len == 0`), `tail_present` is `false` and
/// `tails` is empty without charging any common page pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontierGroupSlots {
    pub group_index: u32,
    pub tail_present: bool,
    pub snapshots: Vec<(KindId, SlotRef)>,
    pub tails: Vec<(KindId, SlotRef)>,
}

/// Dedicated host memory arena for fixed Frontier Groups (snapshot + one full
/// page per `EveryPage` kind in lockstep at the same group index across every
/// rank).
///
/// Registered in `CacheControl` (as standalone regions, NEVER added to any
/// common page LRU pool) and `Layouts`, so it works even when regular host
/// page slots are zero (host-only frontier cache) and never allocates
/// persistent GPU request slots.
#[derive(Debug)]
pub struct HostFrontierArena {
    page_tokens: u32,
    geometry: FrontierGroupGeometry,
    capacity: FrontierTierCapacity,
    snapshot_regions: Vec<(KindId, RegionId)>,
    tail_regions: Vec<(KindId, RegionId)>,
    layout_regions: Vec<(KindId, RegionId)>,
    regions: Vec<(KindId, RegionId)>,
}

impl HostFrontierArena {
    /// Allocates a dedicated host frontier arena if `config.budget_bytes > 0`.
    /// Returns `Ok(None)` when `budget_bytes == 0`, and rejects nonzero budgets
    /// smaller than one fixed Frontier Group.
    pub fn alloc_if_enabled(
        fabric: &Fabric,
        cache: &dyn CacheControl,
        layouts: &Layouts,
        caps: &Capabilities,
        config: &HostFrontierConfig,
    ) -> Result<Option<Self>, HostPoolError> {
        if config.budget_bytes == 0 {
            return Ok(None);
        }
        Self::alloc(fabric, cache, layouts, caps, config).map(Some)
    }

    /// Allocates dedicated host frontier regions for all participating snapshot
    /// (`Handoff`) and private-tail (`EveryPage`) kinds in lockstep across all
    /// ranks.
    pub fn alloc(
        fabric: &Fabric,
        cache: &dyn CacheControl,
        layouts: &Layouts,
        caps: &Capabilities,
        config: &HostFrontierConfig,
    ) -> Result<Self, HostPoolError> {
        if *cache.domain() != Domain::of(caps) {
            return Err(CacheError::Domain.into());
        }
        let geometry = FrontierGroupGeometry::from_capabilities(caps, config.align)?;
        let capacity = geometry.plan_budget(config.budget_bytes)?;
        if capacity.groups == 0 {
            return Err(HostPoolError::Insufficient {
                budget: config.budget_bytes,
                stride: geometry.aligned_group_bytes,
            });
        }
        layouts.validate_planners(caps)?;
        cache.configure_schema(caps)?;

        struct FrontierAllocTask<'a> {
            kind_idx: usize,
            rank: &'a KvRankSpec,
            geometry: Geometry,
            len: u64,
        }

        let mut kind_entries: Vec<(KindId, Coverage, usize)> = Vec::new();
        let mut tasks: Vec<FrontierAllocTask<'_>> = Vec::new();
        for ks in &geometry.kinds {
            let kind = &caps.kv_kinds[ks.kind.0 as usize];
            let persistent_ranks = kind.persistent_ranks();
            let kind_idx = kind_entries.len();
            kind_entries.push((kind.id, kind.coverage, persistent_ranks.len()));
            let span = ArenaConfig::from_caps(caps, kind.id);
            for rank in persistent_ranks {
                // Preserve each materialized rank at the exact same lockstep group index.
                let (geom, len) = persistent_geometry(rank, geometry.align, capacity.groups, span)
                    .ok_or(HostPoolError::Size)?;
                tasks.push(FrontierAllocTask {
                    kind_idx,
                    rank,
                    geometry: geom,
                    len,
                });
            }
        }

        let specs: Vec<(u64, HostOpts)> = tasks
            .iter()
            .map(|task| {
                let mut rank_opts = config.opts;
                if rank_opts.numa.is_none() {
                    rank_opts.numa = task.rank.numa;
                }
                (task.len, rank_opts)
            })
            .collect();
        let allocated = fabric.alloc_host_batch(&specs)?;

        let mut per_kind_ranks: Vec<Vec<RankPlace>> = kind_entries
            .iter()
            .map(|&(_, _, n)| Vec::with_capacity(n))
            .collect();
        for (task, region) in tasks.into_iter().zip(allocated) {
            let kind = kind_entries[task.kind_idx].0;
            if let Some((align, _)) = caps.span_spec(kind)
                && region
                    .host_ptr()
                    .is_none_or(|addr| !(addr as u64).is_multiple_of(align))
            {
                return Err(HostPoolError::Cache(CacheError::Config(format!(
                    "host frontier arena base is not aligned to {align} bytes"
                ))));
            }
            per_kind_ranks[task.kind_idx].push(
                RankPlace::local(task.rank.rank, region, task.geometry)
                    .with_sharding(caps.sharding(kind).encode())
                    .with_planar_tail(
                        layouts
                            .packing(&task.rank.packing)
                            .planar_tail(caps.page_tokens),
                    ),
            );
        }

        // Register dedicated non-LRU regions in CacheControl and Layouts.
        // Never add them to a common page PoolSpec.
        let mut snapshot_regions = Vec::new();
        let mut tail_regions = Vec::new();
        let mut regions = Vec::new();
        let mut placements = Vec::new();
        let reg_result: Result<(), CacheError> = (|| {
            for ((kind, coverage, _), ranks) in kind_entries.into_iter().zip(per_kind_ranks) {
                let rid = cache.add_region(kind, capacity.groups)?;
                match coverage {
                    Coverage::Handoff => snapshot_regions.push((kind, rid)),
                    Coverage::EveryPage => tail_regions.push((kind, rid)),
                    Coverage::Boundary => {}
                }
                regions.push((kind, rid));
                placements.push((rid, ranks));
            }
            Ok(())
        })();
        if let Err(err) = reg_result {
            let pending: Vec<_> = placements.iter().map(|(id, _)| *id).collect();
            cache.fail_regions(&pending);
            return Err(err.into());
        }
        let layout_regions = placements
            .into_iter()
            .zip(&regions)
            .map(|((rid, ranks), &(kind, _))| (kind, layouts.insert_non_colliding(rid, ranks)))
            .collect();

        Ok(Self {
            layout_regions,
            page_tokens: caps.page_tokens,
            geometry,
            capacity,
            snapshot_regions,
            tail_regions,
            regions,
        })
    }

    pub fn geometry(&self) -> &FrontierGroupGeometry {
        &self.geometry
    }

    pub const fn capacity(&self) -> FrontierTierCapacity {
        self.capacity
    }

    pub const fn groups(&self) -> u32 {
        self.capacity.groups
    }

    pub const fn actual_bytes(&self) -> u64 {
        self.capacity.actual_bytes
    }

    /// Node-local transport IDs, independent of the arena's directory IDs.
    pub fn layout_regions(&self) -> &[(KindId, RegionId)] {
        &self.layout_regions
    }

    pub fn snapshot_regions(&self) -> &[(KindId, RegionId)] {
        &self.snapshot_regions
    }

    pub fn tail_regions(&self) -> &[(KindId, RegionId)] {
        &self.tail_regions
    }

    pub fn regions(&self) -> &[(KindId, RegionId)] {
        &self.regions
    }

    /// Resolve lockstep physical slots for `group_index`. When `tail_len == 0`
    /// (aligned cursor), the private tail is marked absent.
    pub fn group_slots(&self, group_index: u32, tail_len: u32) -> Option<FrontierGroupSlots> {
        if group_index >= self.capacity.groups || tail_len >= self.page_tokens {
            return None;
        }
        let snapshots = self
            .snapshot_regions
            .iter()
            .map(|&(kind, region)| {
                (
                    kind,
                    SlotRef {
                        span: None,
                        region,
                        index: group_index,
                    },
                )
            })
            .collect();
        let tail_present = tail_len > 0;
        let tails = if tail_present {
            self.tail_regions
                .iter()
                .map(|&(kind, region)| {
                    (
                        kind,
                        SlotRef {
                            span: None,
                            region,
                            index: group_index,
                        },
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        Some(FrontierGroupSlots {
            group_index,
            tail_present,
            snapshots,
            tails,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine_mock::MockConfig;

    #[test]
    fn span_tiers_reserve_full_objects_across_ranks_and_export_sharding() {
        let mut caps = MockConfig {
            ranks: 2,
            has_handoff: false,
            has_boundary: false,
            ..Default::default()
        }
        .capabilities();
        for rank in &mut caps.kv_kinds[0].ranks {
            rank.part_ids = vec!["payload".into()];
            rank.parts = vec![keel_engine_protocol::PartSpec {
                offset: 0,
                len: 128,
            }];
        }
        caps.extensions = serde_json::json!({"cache_schema": [{
            "storage": "span", "align": 16, "max_object_bytes": 65,
            "arena_bytes": 80, "layout": "row-shards"
        }]});
        for (k, s) in caps
            .kv_kinds
            .iter_mut()
            .zip(caps.extensions["cache_schema"].as_array().unwrap())
        {
            k.schema = serde_json::from_value(s.clone()).unwrap();
        }
        caps.validate().unwrap();
        let count = PersistentCapacity::Bytes(2 * 80 * 3 + 1)
            .slots(&caps, 64)
            .unwrap();
        assert_eq!(count, 3);
        let cache = crate::LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();
        let fabric = Fabric::new(Default::default()).unwrap();
        let host = HostPool::alloc(
            &fabric,
            &cache,
            &layouts,
            &caps,
            count,
            HostOpts {
                lock: false,
                ..Default::default()
            },
            64,
        )
        .unwrap();
        let ranks = layouts.ranks(host.regions()[0].1).unwrap();
        assert_eq!(ranks.len(), 2);
        for rank in ranks {
            let keel_transport::RegionRef::Local(region) = rank.region else {
                panic!()
            };
            assert_eq!(region.len(), 240);
            assert_eq!(rank.geometry.parts()[0].stride, 80);
            assert_eq!(rank.sharding.as_ref(), caps.sharding(KindId(0)).encode());
        }
        caps.extensions["cache_schema"][0]["routes"] = serde_json::json!([
            {"from":"row-shards","to":"paired","planner":"zip"}
        ]);
        caps.kv_kinds[0].schema =
            serde_json::from_value(caps.extensions["cache_schema"][0].clone()).unwrap();
        let error = layouts.validate_planners(&caps).unwrap_err();
        assert!(error.to_string().contains("zip"));
    }

    #[test]
    fn mixed_rank_groups_size_host_and_staging_by_physical_rows() {
        let mut caps = MockConfig {
            ranks: 4,
            slot_bytes: 128,
            has_boundary: true,
            has_handoff: false,
            ..Default::default()
        }
        .capabilities();
        caps.extensions = serde_json::json!({"cache_schema": [
            {"layout":"split", "rank_groups":[[0, 2], [1, 3]]}, {}
        ]});
        for (k, s) in caps
            .kv_kinds
            .iter_mut()
            .zip(caps.extensions["cache_schema"].as_array().unwrap())
        {
            k.schema = serde_json::from_value(s.clone()).unwrap();
        }
        caps.validate().unwrap();
        // Five logical pages need three physical KV rows and five boundary rows on each rank.
        let budget = (3 + 5) * 4 * 128;
        assert_eq!(
            PersistentCapacity::Bytes(budget).slots(&caps, 64).unwrap(),
            5
        );
        assert_eq!(
            PersistentCapacity::Bytes(budget - 1)
                .slots(&caps, 64)
                .unwrap(),
            4
        );
        let cache = crate::LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();
        let fabric = Fabric::new(Default::default()).unwrap();
        let host = HostPool::alloc_with_config(
            &fabric,
            &cache,
            &layouts,
            &caps,
            &HostPoolConfig {
                slots: 5,
                handoff_staging_slots: 3,
                opts: HostOpts {
                    lock: false,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cache.available(host.pool(), KindId(0)), 5);
        for (rid, rows) in [
            (host.regions()[0].1, 3),
            (host.regions()[1].1, 5),
            (host.staging_regions()[0].1, 2),
        ] {
            let ranks = layouts.ranks(rid).unwrap();
            assert_eq!(ranks.len(), 4);
            for rank in ranks {
                let keel_transport::RegionRef::Local(region) = rank.region else {
                    panic!()
                };
                assert_eq!(region.len(), rows * 128);
            }
        }
    }

    #[test]
    fn capacity_counts_all_ranks_and_persistent_kinds_with_per_part_alignment() {
        for (layout, stride) in [(KvLayout::SlotMajor, 192_u64), (KvLayout::LayerMajor, 256)] {
            let caps = MockConfig {
                ranks: 2,
                slot_bytes: 130,
                has_boundary: true,
                has_handoff: true,
                layout,
                ..Default::default()
            }
            .capabilities();
            let bytes = stride * 2 * 2;
            assert_eq!(
                PersistentCapacity::Bytes(bytes * 4 - 1)
                    .slots(&caps, 64)
                    .unwrap(),
                3
            );
            assert!(
                PersistentCapacity::Bytes(bytes - 1)
                    .slots(&caps, 64)
                    .is_err()
            );
            assert_eq!(PersistentCapacity::Slots(7).slots(&caps, 64).unwrap(), 7);
            assert!(PersistentCapacity::from_limits(7, Some(bytes)).is_err());
        }
    }

    fn frontier_tp4_capabilities() -> Capabilities {
        use keel_engine_protocol::{KvKindSpec, PartSpec};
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
                name: "mla".into(),
                coverage: Coverage::EveryPage,
                schema: Default::default(),
                ranks: mk_ranks(46_080),
            },
            KvKindSpec {
                id: KindId(1),
                name: "index".into(),
                coverage: Coverage::EveryPage,
                schema: Default::default(),
                ranks: mk_ranks(10_880),
            },
            KvKindSpec {
                id: KindId(2),
                name: "swa_snapshot".into(),
                coverage: Coverage::Handoff,
                schema: Default::default(),
                ranks: mk_ranks(2_918_720),
            },
        ];
        caps.validate().unwrap();
        caps
    }

    #[test]
    fn frontier_group_sizing_matches_tp4_and_rejects_under_one_group() {
        let caps = frontier_tp4_capabilities();
        let geom = FrontierGroupGeometry::from_capabilities(&caps, 64).unwrap();
        assert_eq!(geom.rank_count, 4);
        assert_eq!(geom.raw_bytes_per_rank, 2_975_680);
        assert_eq!(geom.raw_group_bytes, 11_902_720);
        assert_eq!(geom.aligned_bytes_per_rank, 2_975_680);
        assert_eq!(geom.aligned_group_bytes, 11_902_720);

        // Zero budget disables retention on the tier.
        let disabled = geom.plan_budget(0).unwrap();
        assert_eq!(disabled.groups, 0);
        assert_eq!(disabled.actual_bytes, 0);

        // Nonzero budget smaller than one fixed group must be rejected.
        let err = geom.plan_budget(11_902_719).unwrap_err();
        assert!(matches!(
            err,
            HostPoolError::Insufficient {
                budget: 11_902_719,
                stride: 11_902_720
            }
        ));

        // Exact and rounded budgets publish rounded group count & actual bytes.
        let plan = geom.plan_budget(3 * 11_902_720 - 1).unwrap();
        assert_eq!(plan.groups, 2);
        assert_eq!(plan.actual_bytes, 2 * 11_902_720);
        assert_eq!(plan.group_bytes, 11_902_720);
    }

    #[test]
    fn host_only_frontier_arena_works_with_zero_regular_host_page_slots() {
        let caps = frontier_tp4_capabilities();
        let cache = crate::LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();
        let fabric = Fabric::new(Default::default()).unwrap();

        // Zero budget cleanly returns None.
        let none = HostFrontierArena::alloc_if_enabled(
            &fabric,
            &cache,
            &layouts,
            &caps,
            &HostFrontierConfig {
                budget_bytes: 0,
                opts: HostOpts {
                    lock: false,
                    ..Default::default()
                },
                align: 64,
            },
        )
        .unwrap();
        assert!(none.is_none());

        // Allocate a 2-group host-only frontier arena with zero regular HostPool page slots.
        let arena = HostFrontierArena::alloc(
            &fabric,
            &cache,
            &layouts,
            &caps,
            &HostFrontierConfig {
                budget_bytes: 2 * 11_902_720 + 4096,
                opts: HostOpts {
                    lock: false,
                    ..Default::default()
                },
                align: 64,
            },
        )
        .unwrap();

        assert_eq!(arena.groups(), 2);
        assert_eq!(arena.actual_bytes(), 2 * 11_902_720);
        assert_eq!(arena.snapshot_regions().len(), 1);
        assert_eq!(arena.tail_regions().len(), 2);
        assert_eq!(arena.regions().len(), 3);

        // Verify all 4 ranks are preserved in lockstep with exact expected byte lengths.
        for &(kind, rid) in arena.regions() {
            let ranks = layouts.ranks(rid).unwrap();
            assert_eq!(ranks.len(), 4);
            let expected_len = match kind {
                KindId(0) => 2 * 46_080,
                KindId(1) => 2 * 10_880,
                KindId(2) => 2 * 2_918_720,
                _ => unreachable!(),
            };
            for rank in ranks {
                let keel_transport::RegionRef::Local(region) = rank.region else {
                    panic!("expected local host region");
                };
                assert_eq!(region.len(), expected_len);
            }
        }

        // Aligned cursor marks private tail absent; unaligned cursor includes all EveryPage tails in lockstep.
        let aligned = arena.group_slots(1, 0).unwrap();
        assert!(!aligned.tail_present);
        assert_eq!(aligned.snapshots.len(), 1);
        assert!(aligned.tails.is_empty());

        let unaligned = arena.group_slots(1, 37).unwrap();
        assert!(unaligned.tail_present);
        assert_eq!(unaligned.snapshots.len(), 1);
        assert_eq!(unaligned.tails.len(), 2);
        assert_eq!(unaligned.snapshots[0].1.index, 1);
        assert_eq!(unaligned.tails[0].1.index, 1);
        assert_eq!(unaligned.tails[1].1.index, 1);
        assert!(arena.group_slots(2, 0).is_none());
        assert!(arena.group_slots(0, caps.page_tokens).is_none());
    }

    #[test]
    fn replicated_every_page_kinds_quadruple_host_capacity_and_keep_swa_per_rank() {
        let mut caps = frontier_tp4_capabilities();
        caps.kv_kinds[0].schema.replicated = true;
        caps.kv_kinds[1].schema.replicated = true;
        caps.validate().unwrap();

        let sharded_caps = frontier_tp4_capabilities();
        let budget = 227_840u64 * 10;
        assert_eq!(
            PersistentCapacity::Bytes(budget)
                .slots(&sharded_caps, 64)
                .unwrap(),
            10
        );
        assert_eq!(
            PersistentCapacity::Bytes(budget).slots(&caps, 64).unwrap(),
            40
        );

        let fabric = Fabric::new(Default::default()).unwrap();
        let cache = crate::LocalCache::new(Domain::of(&caps));
        let layouts = Layouts::default();

        let host = HostPool::alloc_with_config(
            &fabric,
            &cache,
            &layouts,
            &caps,
            &HostPoolConfig {
                slots: 8,
                handoff_staging_slots: 2,
                opts: HostOpts::default(),
                align: 64,
                next_pool: None,
            },
        )
        .unwrap();

        assert_eq!(host.regions().len(), 2);
        for &(kind, rid) in host.regions() {
            let ranks = layouts.ranks(rid).unwrap();
            assert_eq!(
                ranks.len(),
                1,
                "replicated kind {kind:?} must store 1 host copy"
            );
            assert_eq!(ranks[0].rank, 0);
            let spec = keel_scheduling::prefix::ShardingSpec::decode(&ranks[0].sharding).unwrap();
            assert!(spec.replicated);
            let keel_transport::RegionRef::Local(reg) = &ranks[0].region else {
                panic!("expected local host region");
            };
            let expected = match kind {
                KindId(0) => 8 * 46_080,
                KindId(1) => 8 * 10_880,
                _ => unreachable!(),
            };
            assert_eq!(reg.len(), expected);
        }

        assert_eq!(host.staging_regions().len(), 3);
        for &(kind, rid) in host.staging_regions() {
            let ranks = layouts.ranks(rid).unwrap();
            match kind {
                KindId(0) | KindId(1) => {
                    assert_eq!(ranks.len(), 1);
                    assert_eq!(ranks[0].rank, 0);
                }
                KindId(2) => {
                    assert_eq!(ranks.len(), 4);
                    assert_eq!(
                        ranks.iter().map(|r| r.rank).collect::<Vec<_>>(),
                        vec![0, 1, 2, 3]
                    );
                }
                _ => unreachable!(),
            }
        }

        let geom = FrontierGroupGeometry::from_capabilities(&caps, 64).unwrap();
        assert_eq!(geom.aligned_group_bytes, 46_080 + 10_880 + 4 * 2_918_720);
        assert_eq!(geom.rank_count, 4);
        assert_eq!(geom.kinds[0].rank_count, 1);
        assert_eq!(geom.kinds[1].rank_count, 1);
        assert_eq!(geom.kinds[2].rank_count, 4);

        let arena = HostFrontierArena::alloc(
            &fabric,
            &cache,
            &layouts,
            &caps,
            &HostFrontierConfig {
                budget_bytes: 2 * geom.aligned_group_bytes,
                opts: HostOpts::default(),
                align: 64,
            },
        )
        .unwrap();
        assert_eq!(arena.groups(), 2);
        for &(kind, rid) in arena.regions() {
            let ranks = layouts.ranks(rid).unwrap();
            assert_eq!(ranks.len(), if kind == KindId(2) { 4 } else { 1 });
        }
    }
}
