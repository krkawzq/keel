//! Shareable KV storage. A region ID addresses one kind across its participating ranks.

use std::sync::Arc;

use crate::memory::{self, MemoryPolicy, Reservation};
use crate::planning::{
    Capabilities, EngineClient, KindId, KvKindSpec, KvLayout, KvRankSpec, OpenError, PartPlacement,
    PoolId as EnginePoolId,
};
use keel_cuda::{Device, Driver};
use keel_engine_protocol::{
    AccessRights, BackingOwnership, CacheStorage, ExecutionSpec, Plan, PreparePurpose,
    RegionBacking, RegionBinding, RegionHandleKind, hex_decode, hex_encode,
};
use keel_pages::Geometry;
use keel_transport::{Fabric, HostOpts, Region, RegionInfo};
use std::os::fd::{AsFd, AsRawFd, OwnedFd};

use crate::layout::{packed_geometry_with_placements, planar_geometry};
use crate::{
    CacheControl, CacheError, Domain, Layouts, PoolId, RankPlace, RegionId, Workspace,
    WorkspaceSpec,
};

/// Backing memory choice for Master's active KV Cache Pool.
#[derive(Debug, Clone)]
pub enum KvBacking {
    /// Sealed `memfd` host memory (always shareable; works on CPU-only machines and mocks).
    SharedHost { numa: Option<u16>, lock: bool },
    /// CUDA VMM shareable device memory exported via POSIX fd (`keel-cuda` + `Fabric`).
    CudaDevice { gpu_direct_rdma: bool },
}

impl KvBacking {
    pub(crate) fn handle(&self) -> RegionHandleKind {
        match self {
            Self::CudaDevice { .. } => RegionHandleKind::CudaVmmFd,
            Self::SharedHost { .. } => RegionHandleKind::SharedHostMemfd,
        }
    }

    pub(crate) fn for_rank(&self, rank: &KvRankSpec, layouts: &Layouts) -> Self {
        match layouts.packing(&rank.packing).backing {
            crate::PackingBacking::Pool => self.clone(),
            crate::PackingBacking::Host | crate::PackingBacking::HostSnapshot => Self::SharedHost {
                numa: rank.numa,
                lock: false,
            },
        }
    }
}

impl Default for KvBacking {
    fn default() -> Self {
        Self::SharedHost {
            numa: None,
            lock: false,
        }
    }
}

/// Slot counts and backing configuration for allocating a Master-owned active KV pool.
#[derive(Debug, Clone)]
pub struct KvPoolSpec {
    /// When Decode has a higher budget, bind only the aligned Prefill capacity.
    pub prefill_available_kv_bytes: Option<u64>,
    pub decode_available_kv_bytes: Option<u64>,
    /// Explicit logical base count for fixed-size pools.
    pub elastic_base_slots: Option<u32>,
    /// Logical page slots across all participating rank groups. Zero selects automatic sizing.
    pub every_page_slots: u32,
    pub boundary_slots: u32,
    pub handoff_slots: u32,
    pub memory: MemoryPolicy,
    pub align: u64,
    pub backing: KvBacking,
    pub next_pool: Option<PoolId>,
}

impl Default for KvPoolSpec {
    fn default() -> Self {
        Self {
            every_page_slots: 64,
            prefill_available_kv_bytes: None,
            decode_available_kv_bytes: None,
            elastic_base_slots: None,
            boundary_slots: 16,
            handoff_slots: 16,
            memory: MemoryPolicy::default(),
            align: 64,
            backing: KvBacking::default(),
            next_pool: None,
        }
    }
}

/// Failure allocating, registering, or sharing a Master-owned KV Cache Pool.
#[derive(Debug, thiserror::Error)]
pub enum KvPoolError {
    #[error(transparent)]
    Cache(#[from] CacheError),
    #[error(transparent)]
    Transport(#[from] keel_transport::Error),
    #[error(transparent)]
    Cuda(#[from] keel_cuda::Error),
    #[error(transparent)]
    Engine(#[from] OpenError),
    #[error("KV pool slot geometry overflow")]
    Size,
    #[error(
        "invalid workspace arena for kind {kind:?}, requested {bytes} bytes with alignment {align} and capacity {limit}"
    )]
    Arena {
        kind: KindId,
        bytes: u64,
        align: u64,
        limit: u64,
    },
    #[error("GPUDirect registration failed for KV kind {kind:?} rank {rank} GPU {gpu}: {source}")]
    Rdma {
        kind: KindId,
        rank: u32,
        gpu: u32,
        source: keel_transport::Error,
    },
    #[error("KV reservation or binding failed: {0}")]
    AutoSlots(String),
    #[error("engine kind {0:?} rank {1} lacks a GPU ordinal for CudaDevice backing")]
    MissingGpu(KindId, u32),
    #[error("engine kind {0:?} rank {1} reported a GPU UUID not visible to Master")]
    UnknownGpuUuid(KindId, u32),
}

#[derive(Clone)]
pub(crate) struct RankAttachment {
    base: Option<Region>,
    buffer: Option<SegmentedBuffer>,
    binding: RegionBinding,
    /// Reattachment preserves the devices of compute-only ranks too.
    devices: Arc<[Option<[u8; 16]>]>,
    pub(crate) region: Region,
    plan: keel_engine_protocol::Plan,
    spec: KvPoolSpec,
    reserve: Arc<parking_lot::Mutex<Reservation>>,
}

impl RankAttachment {
    pub(crate) fn spawn_replacement(
        &self,
        cfg: crate::planning::SpawnConfig,
        layouts: &Layouts,
    ) -> Result<EngineClient, OpenError> {
        EngineClient::spawn_replacement(cfg, &self.plan.backing, &self.spec, layouts)
    }
}

type SegmentedBuffer = Arc<keel_cuda::SegmentedVmmBuffer>;
type ReleaseProbe = Arc<dyn Fn() -> bool + Send + Sync>;

/// Unpublished workspace handed to the recovery worker after the engine fence.
/// Dropping the last rank attachment can synchronously deregister GPU memory.
pub struct RetiredWorkspace {
    bindings: Vec<RankAttachment>,
    released: ReleaseProbe,
}

impl RetiredWorkspace {
    /// Release the pool's own references and check registration and CUDA teardown.
    /// A false result must block the next allocation, including on an operator retry.
    pub fn try_release(&mut self) -> bool {
        self.bindings.clear();
        (self.released)()
    }
}

/// Active KV Cache Pool owned by Master and mapped into one Engine Slave process.
pub struct KvPool {
    // Equal geometry and numeric IDs do not imply shared physical ownership.
    session: keel_engine_protocol::SessionId,
    fabric: Arc<Fabric>,
    directory: Arc<()>,
    caps: Capabilities,
    pub(crate) snapshot_kind: Option<KindId>,
    workspace: Workspace,
    layout_regions: Vec<RegionId>,
    layouts: Arc<Layouts>,
    attachments: Vec<RankAttachment>,
    retired: Option<ReleaseProbe>,
    active_every_page_slots: u32,
    base_every_page_slots: u32,
    total_every_page_slots: u32,
    expansion: Option<extent::Expansion>,
    mutation: Option<extent::Mutation>,
    ext_mapped: bool,
    expansion_uses_prepare_reserve: bool,
    mapping_gen: u64,
}

fn plan_compatible_for_role_switch(old: &Plan, new: &Plan) -> bool {
    old.identity == new.identity
        && old.cache == new.cache
        && old.backing == new.backing
        && old.movement == new.movement
        && matches!(
            (&old.execution, &new.execution),
            (ExecutionSpec::Step(a), ExecutionSpec::Step(b)) if a.page_tokens == b.page_tokens
        )
}

impl Drop for KvPool {
    fn drop(&mut self) {
        for &region_id in &self.layout_regions {
            self.layouts.remove(region_id);
        }
    }
}

impl Layouts {
    /// Check all routes and rank packings before publication. Returns the optional
    /// host snapshot metadata kind shared by the ranks.
    pub fn validate_planners(&self, caps: &Capabilities) -> Result<Option<KindId>, CacheError> {
        for kind in caps
            .cache_schema()
            .map_err(|e| CacheError::Config(e.to_string()))?
        {
            for route in kind.routes {
                if !self.has_planner(&route.planner) {
                    return Err(CacheError::Config(format!(
                        "missing transfer planner {} for {} to {}",
                        route.planner, route.from, route.to,
                    )));
                }
            }
        }
        self.validate_packings(&caps.kv_kinds, caps.page_tokens)
            .map_err(|e| CacheError::Config(e.to_string()))
    }
}

mod extent;

// Both managed and leased bindings reserve zero and use one pool per
// logical kind across all ranks. Mapping generations change only the views.
fn pool_for_kind(kind: KindId) -> EnginePoolId {
    EnginePoolId(u32::from(kind.0) + 1)
}

fn check_backing(
    fabric: &Fabric,
    layouts: &Layouts,
    attachments: &[RankAttachment],
) -> Result<(), KvPoolError> {
    if fabric.dma_unconfirmed() {
        layouts.mark_access_lost();
    }
    if layouts.access_lost() || attachments.iter().any(|a| a.region.is_quarantined()) {
        return Err(invalid("workspace lost its DMA ownership fence"));
    }
    Ok(())
}

impl KvPool {
    pub(crate) fn session_fenced(&self) -> bool {
        if self.fabric.dma_unconfirmed() {
            self.layouts.mark_access_lost();
        }
        self.layouts.access_lost()
    }

    pub(crate) fn binding_fenced(&self) -> bool {
        self.session_fenced() || self.has_quarantined_region()
    }

    pub fn alloc_and_attach(
        fabric: &Arc<Fabric>,
        cache: &dyn CacheControl,
        layouts: &Arc<Layouts>,
        client: &mut EngineClient,
        spec: &KvPoolSpec,
    ) -> Result<Self, KvPoolError> {
        spec.check_plan(client.offer(), &client.plan, layouts)?;
        check_backing(fabric, layouts, &[])?;
        let caps = client.capabilities().clone();
        if *cache.domain() != Domain::of(&caps) {
            return Err(CacheError::Domain.into());
        }
        let snapshot_kind = layouts.validate_planners(&caps)?;
        cache.configure_schema(&caps)?;
        let mut workspace = None;
        let inventory = client.offer().memory.clone();
        // Offer validation establishes dense global IDs independently of the
        // rank subset for each kind. Inventory ordering is not significant.
        let mut devices = vec![None; inventory.ranks.len()];
        for rank in &inventory.ranks {
            devices[rank.rank as usize] = rank.gpu_uuid;
        }
        let devices: Arc<[_]> = devices.into();
        let hold = Arc::new(parking_lot::Mutex::new(Reservation::default()));
        let started = std::time::Instant::now();
        let res = memory::transaction(
            &caps.kv_kinds,
            &inventory,
            spec,
            client.plan.resources.reserved_private_peak_bytes,
            Some(layouts),
            |n, list, driver| {
                let counts = caps
                    .kv_kinds
                    .iter()
                    .map(|k| memory::slots(k, n, spec))
                    .collect();
                let ws = cache.add_workspace(&WorkspaceSpec {
                    kinds: counts,
                    next: spec.next_pool,
                })?;
                workspace = Some(ws.clone());
                let mut places = vec![Vec::new(); caps.kv_kinds.len()];
                if ws.regions.len() != caps.kv_kinds.len() {
                    return Err(invalid("workspace region count disagrees with KV kinds"));
                }
                let mut attachments = Vec::new();
                let base = list
                    .iter()
                    .find_map(|a| {
                        a.segmented
                            .as_ref()
                            .map(|s| s.base_slots * a.kind.schema.rank_groups.len().max(1) as u32)
                    })
                    .unwrap_or(n);
                if base < n {
                    for name in ["kv_extent_map", "kv_extent_unmap"] {
                        if keel_engine_protocol::elastic::binding(client.extensions(), name)
                            .is_none()
                        {
                            return Err(invalid("missing KV extent controls"));
                        }
                    }
                    for kind in caps
                        .kv_kinds
                        .iter()
                        .filter(|k| k.coverage == keel_engine_protocol::Coverage::EveryPage)
                    {
                        cache
                            .exclude_extent(ws.regions[kind.id.0 as usize], base..n)
                            .ok_or_else(|| invalid("local cache cannot exclude extension"))?;
                    }
                }
                let mut allocated = std::collections::HashSet::new();
                let expansion_uses_prepare_reserve = list.iter().any(|a| a.uses_prepare_reserve);
                for a in list {
                    let k = a.kind;
                    let i = usize::from(k.id.0);
                    let id = pool_for_kind(k.id);
                    let (binding, region, buffer) = materialize(client, fabric, driver, &a, id)
                        .map_err(|e| KvPoolError::AutoSlots(format!("{}: {e}", a.detail())))?;
                    if !allocated.insert((binding.rank, binding.allocation_id, binding.view_id)) {
                        return Err(invalid("duplicate writable allocation"));
                    }
                    let base = binding.segmented.is_some().then(|| region.clone());
                    let region = if base.is_some() {
                        region.slice(0, region.len())?
                    } else {
                        region
                    };
                    places[i].push(
                        RankPlace::local(a.rank.rank, region.clone(), a.layout.geometry)
                            .with_sharding(k.schema.sharding().encode())
                            .with_planar_tail(
                                layouts
                                    .packing(&a.rank.packing)
                                    .planar_tail(caps.page_tokens),
                            ),
                    );
                    attachments.push(RankAttachment {
                        base,
                        buffer,
                        binding,
                        devices: devices.clone(),
                        region,
                        plan: client.plan.clone(),
                        spec: spec.clone(),
                        reserve: hold.clone(),
                    });
                }
                let bindings: Vec<_> = attachments.iter().map(|a| a.binding.clone()).collect();
                check_backing(fabric, layouts, &attachments)?;
                let prepared = std::time::Instant::now();
                client.activate_bound(PreparePurpose::Fresh, &bindings, spec.memory.reserve()?)?;
                check_backing(fabric, layouts, &attachments)?;
                keel_observability::Event::new("kv", "kv.workspace_bound")
                    .num("bindings", bindings.len() as u64)
                    .duration("materialize_us", prepared.duration_since(started))
                    .duration("activate_us", prepared.elapsed())
                    .emit();
                let mut layout_regions = Vec::with_capacity(ws.regions.len());
                for (&rid, ranks) in ws.regions.iter().zip(places) {
                    layout_regions.push(layouts.insert_non_colliding(rid, ranks));
                }
                Ok(Self {
                    session: client.session_id(),
                    fabric: fabric.clone(),
                    directory: cache.workspace_owner().clone(),
                    caps: client.capabilities().clone(),
                    snapshot_kind,
                    workspace: ws,
                    layout_regions,
                    layouts: layouts.clone(),
                    attachments,
                    retired: None,
                    active_every_page_slots: base,
                    base_every_page_slots: base,
                    total_every_page_slots: n,
                    expansion: None,
                    mutation: None,
                    ext_mapped: false,
                    expansion_uses_prepare_reserve,
                    mapping_gen: 0,
                })
            },
        );
        match res {
            Ok((pool, reserve)) => {
                *hold.lock() = reserve;
                Ok(pool)
            }
            Err(e) => {
                client.rollback();
                if let Some(ws) = workspace {
                    let _ = cache.fail_regions(&ws.regions);
                }
                Err(e)
            }
        }
    }
    /// Crash recovery compares against the plan that last activated these bindings.
    pub(crate) fn commit_rebind(&mut self, client: &EngineClient) {
        self.session = client.session_id();
        self.caps = client.capabilities().clone();
        for attachment in &mut self.attachments {
            attachment.plan.clone_from(&client.plan);
        }
    }

    pub(crate) fn attachments(&self) -> Vec<RankAttachment> {
        self.attachments.clone()
    }
    /// Hand the retired registrations and their private-memory reservation to the
    /// recovery worker. In-flight transfers retain independent Region references.
    pub(crate) fn take_retired_bindings(&mut self) -> RetiredWorkspace {
        debug_assert!(self.layout_regions.is_empty());
        self.active_every_page_slots = 0;
        let bindings = std::mem::take(&mut self.attachments);
        let released = self.retired.get_or_insert_with(|| {
            let probes: Vec<_> = bindings.iter().map(|a| a.region.released_probe()).collect();
            let cuda: Vec<_> = bindings
                .iter()
                .filter_map(|a| a.buffer.as_ref().map(|b| b.release_probe()))
                .collect();
            Arc::new(move || {
                probes.iter().all(|probe| probe())
                    && cuda.iter().all(|p| matches!(p.result(), Some(Ok(()))))
            })
        });
        RetiredWorkspace {
            bindings,
            released: released.clone(),
        }
    }

    /// True only after cold retirement, deregistration and device backing release.
    pub fn retirement_complete(&self) -> bool {
        self.retired.as_ref().is_some_and(|released| released())
    }

    pub(crate) fn using_prepare_reserve(&self) -> bool {
        self.ext_mapped && self.expansion_uses_prepare_reserve
    }

    pub fn safe_to_rebind(&self, caps: &Capabilities) -> bool {
        self.retired.is_none()
            && !self.expansion_pending()
            && !self.session_fenced()
            && crate::replica::compatible_for_role_switch(&self.caps, caps)
            && self.attachments.iter().all(|a| {
                a.plan.resources.requires_kv_preservation
                    && a.plan.backing.ownership == BackingOwnership::NodeAllocation
                    && !a.region.is_quarantined()
                    && (a.region.kind() != keel_transport::RegionKind::Device
                        || a.binding.gpu_uuid.is_some())
            })
    }
    pub(crate) fn attach_regions(
        attachments: &[RankAttachment],
        fabric: &Fabric,
        layouts: &Layouts,
        client: &mut EngineClient,
        aux: &[(keel_engine_protocol::AuxBufferAttach, Arc<OwnedFd>)],
        allow_role_switch: bool,
    ) -> Result<(), KvPoolError> {
        let first = attachments
            .first()
            .ok_or_else(|| invalid("empty retained workspace"))?;
        check_backing(fabric, layouts, attachments)?;
        first
            .spec
            .check_plan(client.offer(), &client.plan, layouts)?;
        let plan_ok = if allow_role_switch {
            plan_compatible_for_role_switch(&first.plan, &client.plan)
        } else {
            client.plan == first.plan
        };
        if !client.reattach_allowed()
            || !plan_ok
            || client
                .offer()
                .memory
                .ranks
                .iter()
                .any(|m| first.devices.get(m.rank as usize) != Some(&m.gpu_uuid))
            || attachments.iter().any(|a| {
                a.region.len() != a.binding.backing_extent
                    || !client
                        .plan
                        .backing
                        .handle_kinds
                        .contains(&a.binding.handle_kind)
                    || !client.offer().memory.ranks.iter().any(|m| {
                        m.rank == a.binding.rank && m.handle_kinds.contains(&a.binding.handle_kind)
                    })
            })
        {
            return Err(invalid("incompatible or quarantined reattach"));
        }
        keel_engine_protocol::validate_state_bindings(
            &client.offer().kv_kinds,
            attachments.iter().map(|a| &a.binding),
        )?;
        let inventory = client.offer().memory.clone();
        let spec = &first.spec;
        let mut held = first.reserve.lock();
        *held = Reservation::default();
        let result = memory::transaction(
            &[],
            &inventory,
            spec,
            client.plan.resources.reserved_private_peak_bytes,
            None,
            |_, _, _| {
                let mut bindings = Vec::new();
                for a in attachments {
                    let mut b = a.binding.clone();
                    bind_local(
                        client,
                        fabric,
                        a.base.as_ref().unwrap_or(&a.region),
                        &mut b,
                        a.buffer.as_ref(),
                    )?;
                    bindings.push(b);
                }
                for (b, fd) in aux {
                    client.attach_buffer(b.clone(), fd.as_fd())?;
                }
                check_backing(fabric, layouts, attachments)?;
                client.activate_bound(
                    PreparePurpose::Reattach,
                    &bindings,
                    spec.memory.reserve()?,
                )?;
                check_backing(fabric, layouts, attachments)
            },
        );
        match result {
            Ok(((), r)) => {
                *held = r;
                Ok(())
            }
            Err(e) => {
                client.rollback();
                Err(e)
            }
        }
    }

    /// Called only after the engine's Save completion and before releasing the writer.
    pub(crate) fn saved_frontier(
        &self,
        adapter: &dyn crate::ReplayAdapter,
        kind: KindId,
        index: u32,
        position: u64,
    ) -> Option<(keel_pages::GroupIntervals, keel_pages::ResidualValidity)> {
        let mut result = None;
        for a in self.attachments.iter().filter(|a| a.binding.kind == kind) {
            let b = &a.binding;
            if index >= b.slot_count || a.region.is_quarantined() {
                return None;
            }
            let [part] = b.placements.as_slice() else {
                return None;
            };
            let offset = b
                .offset
                .checked_add(part.base)?
                .checked_add(part.stride.checked_mul(u64::from(index))?)?;
            let slot = a.region.slice(offset, part.len).ok()?;
            let ptr = slot.host_ptr()?;
            let len = isize::try_from(part.len).ok()? as usize;
            // SAFETY: the checked slice owns a live host mapping. Save has retired on
            // every rank and this lease precludes another writer until publication.
            let bytes = unsafe { std::slice::from_raw_parts(ptr.cast_const(), len) };
            let metadata = adapter.saved_frontier(bytes, position)?;
            match &result {
                Some(prev) if prev != &metadata => return None,
                Some(_) => {}
                None => result = Some(metadata),
            }
        }
        result
    }

    /// Returns `true` if any underlying transport region in this workspace is quarantined.
    pub fn has_quarantined_region(&self) -> bool {
        self.attachments.iter().any(|a| a.region.is_quarantined())
    }

    /// Marks every backing region of this workspace quarantined (e.g. after GPU context/DMA
    /// corruption on this replica) so hot reattach is refused and Tier-2 cold rebuild is forced.
    pub fn quarantine_regions(&self) {
        for a in &self.attachments {
            a.region.mark_quarantined();
        }
    }

    /// Direct engine writes can bypass the transport's admission checks.
    pub(crate) fn access_lost(&self) -> bool {
        if self.has_quarantined_region() {
            self.layouts.mark_access_lost();
        }
        self.session_fenced()
    }

    /// Region IDs currently registered in `Layouts` for this workspace (initially non-colliding
    /// local IDs; updated to Router global IDs once `Replica::rebind_global_regions` runs).
    pub fn layout_regions(&self) -> &[RegionId] {
        &self.layout_regions
    }

    pub(crate) fn set_layout_regions(&mut self, regions: Vec<RegionId>) {
        self.layout_regions = regions;
    }

    pub(crate) fn validate_binding(
        &self,
        client: &EngineClient,
        fabric: &Arc<Fabric>,
        caps: &Capabilities,
        cache: &dyn CacheControl,
        layouts: &Arc<Layouts>,
    ) -> Result<(), CacheError> {
        if self.session != client.session_id()
            || !Arc::ptr_eq(&self.fabric, fabric)
            || !Arc::ptr_eq(&self.directory, cache.workspace_owner())
            || self.retired.is_some()
            || self.expansion_pending()
            || self.binding_fenced()
        {
            return Err(CacheError::Config(
                "workspace is fenced, busy, or belongs to a different session, fabric or cache"
                    .into(),
            ));
        }
        if !self.compatible(caps, cache) {
            return Err(CacheError::Domain);
        }
        if !Arc::ptr_eq(&self.layouts, layouts) {
            return Err(CacheError::Config(
                "workspace belongs to a different layout registry".into(),
            ));
        }
        Ok(())
    }

    fn check_packings(&self, layouts: &Layouts) -> Result<(), CacheError> {
        if !std::ptr::eq(self.layouts.as_ref(), layouts)
            && self
                .caps
                .kv_kinds
                .iter()
                .flat_map(|k| &k.ranks)
                .any(|r| self.layouts.packing(&r.packing) != layouts.packing(&r.packing))
        {
            return Err(CacheError::Config(
                "workspace packing differs from node registry".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn migrate_layouts(&mut self, layouts: Arc<Layouts>) -> Result<(), CacheError> {
        if Arc::ptr_eq(&self.layouts, &layouts) {
            return Ok(());
        }
        if self.binding_fenced() || layouts.access_lost() || self.expansion_pending() {
            return Err(CacheError::Config(
                "cannot migrate a fenced or active workspace".into(),
            ));
        }
        self.check_packings(&layouts)?;
        layouts.validate_planners(&self.caps)?;
        // Resolve every source before inserting anything into the shared registry.
        let ranks = self
            .layout_regions
            .iter()
            .map(|&id| self.layouts.ranks(id).map(|r| (id, r)))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| CacheError::Config("missing workspace region".into()))?;
        let regions = ranks
            .into_iter()
            .map(|(id, ranks)| layouts.insert_non_colliding(id, ranks))
            .collect();
        for &old_id in &self.layout_regions {
            self.layouts.remove(old_id);
        }
        self.layouts = layouts;
        self.layout_regions = regions;
        Ok(())
    }

    pub fn mapping_generation(&self, cache: &dyn CacheControl, kind: KindId) -> Option<u64> {
        cache.mapping_generation(*self.workspace.regions.get(kind.0 as usize)?)
    }

    pub fn exclude_extent(
        &self,
        cache: &dyn CacheControl,
        kind: KindId,
        range: std::ops::Range<u32>,
    ) -> Option<u64> {
        cache.exclude_extent(*self.workspace.regions.get(kind.0 as usize)?, range)
    }

    /// Local completion alone cannot fence a remote reader or a graph binding.
    pub fn include_extent(
        &self,
        cache: &dyn CacheControl,
        kind: KindId,
        generation: u64,
        mover: &crate::KvMover,
        peers_fenced: bool,
    ) -> Option<u64> {
        let layout = *self.layout_regions.get(kind.0 as usize)?;
        if self.binding_fenced() || !mover.quiescent(&[layout]) {
            return None;
        }
        cache.include_extent(
            *self.workspace.regions.get(kind.0 as usize)?,
            generation,
            peers_fenced,
        )
    }

    pub fn workspace(&self) -> &Workspace {
        &self.workspace
    }

    /// Translate a kind to its wire ID. Binding and admission validate membership.
    pub fn engine_pool_id(&self, kind: KindId) -> EnginePoolId {
        pool_for_kind(kind)
    }

    pub fn region_ids(&self) -> Vec<RegionId> {
        self.workspace.regions.clone()
    }

    pub fn every_page_slots(&self) -> u32 {
        self.active_every_page_slots
    }

    pub fn compatible(&self, caps: &Capabilities, cache: &dyn CacheControl) -> bool {
        *cache.domain() == Domain::of(caps)
            && crate::replica::compatible_for_role_switch(&self.caps, caps)
    }
}

pub(crate) struct RankAllocation {
    geometry: Geometry,
    pub(crate) placements: Vec<PartPlacement>,
    pub total_len: u64,
}

pub(crate) fn rank_allocation(
    kind: &KvKindSpec,
    rank: &KvRankSpec,
    slots: u32,
    fixed_align: u64,
) -> Result<RankAllocation, KvPoolError> {
    if let Some((align, max)) = kind.schema.span_spec() {
        let stride = max
            .checked_next_multiple_of(align)
            .ok_or(KvPoolError::Size)?;
        let limit = stride
            .checked_mul(u64::from(slots))
            .ok_or(KvPoolError::Size)?;
        let bytes = kind.schema.arena_bytes.unwrap_or(limit);
        if bytes < stride || bytes > limit {
            return Err(KvPoolError::Arena {
                kind: kind.id,
                bytes,
                align,
                limit,
            });
        }
        return Ok(RankAllocation {
            geometry: Geometry::single(0, stride, max),
            placements: vec![PartPlacement {
                base: 0,
                stride,
                len: max,
            }],
            total_len: bytes,
        });
    }
    let (geometry, placements, total_len) = match rank.layout {
        KvLayout::SlotMajor => {
            packed_geometry_with_placements(&rank.parts, rank.slot_bytes, fixed_align, slots)
        }
        KvLayout::LayerMajor => planar_geometry(&rank.parts, fixed_align, slots),
    }
    .ok_or(KvPoolError::Size)?;
    Ok(RankAllocation {
        geometry,
        placements,
        total_len,
    })
}
fn resolve_rank_gpu_ordinal(
    driver: &Driver,
    kind_id: KindId,
    rank: &KvRankSpec,
) -> Result<u32, KvPoolError> {
    resolve_rank_gpu_ordinal_with(kind_id, rank, |uuid| driver.device_ordinal_by_uuid(uuid))
}

fn resolve_rank_gpu_ordinal_with(
    kind_id: KindId,
    rank: &KvRankSpec,
    lookup_uuid: impl FnOnce(&[u8; 16]) -> keel_cuda::Result<Option<u32>>,
) -> Result<u32, KvPoolError> {
    if let Some(uuid) = rank.gpu_uuid {
        match lookup_uuid(&uuid) {
            Ok(Some(ord)) => return Ok(ord),
            Ok(None) => return Err(KvPoolError::UnknownGpuUuid(kind_id, rank.rank)),
            Err(keel_cuda::Error::Unsupported(_)) => {}
            Err(err) => return Err(err.into()),
        }
    }
    rank.gpu_ordinal
        .ok_or(KvPoolError::MissingGpu(kind_id, rank.rank))
}

#[cfg(test)]
mod tests {
    use crate::planning::{KindId, KvLayout, KvRankSpec, PartSpec};

    use super::{KvPoolError, resolve_rank_gpu_ordinal_with};

    #[test]
    fn gpu_ordinal_resolution_prefers_uuid_over_local_ordinal() {
        let uuid = [0xabu8; 16];
        let rank = KvRankSpec {
            rank: 0,
            slot_bytes: 64,
            parts: vec![PartSpec { offset: 0, len: 64 }],
            gpu_ordinal: Some(0),
            gpu_uuid: Some(uuid),
            numa: None,
            layout: KvLayout::SlotMajor,
            part_ids: vec![],
            dtype: String::new(),
            packing: String::new(),
        };
        let ord = resolve_rank_gpu_ordinal_with(KindId(0), &rank, |u| {
            assert_eq!(u, &uuid);
            Ok(Some(4))
        })
        .expect("resolved by uuid");
        assert_eq!(ord, 4);

        let missing = resolve_rank_gpu_ordinal_with(KindId(0), &rank, |_| Ok(None)).unwrap_err();
        assert!(matches!(missing, KvPoolError::UnknownGpuUuid(KindId(0), 0)));

        let fallback = resolve_rank_gpu_ordinal_with(KindId(0), &rank, |_| {
            Err(keel_cuda::Error::Unsupported("no uuid api".into()))
        })
        .expect("fallback to gpu_ordinal when uuid api unsupported");
        assert_eq!(fallback, 0);
    }
}

fn invalid(msg: &str) -> KvPoolError {
    OpenError::Invalid(msg.into()).into()
}
fn track(client: &mut EngineClient, id: EnginePoolId) {
    if !client.bound.contains(&(id, 1)) {
        client.bound.push((id, 1));
    }
}
fn plane_fds(exports: Vec<keel_cuda::IpcExport>) -> Result<Vec<OwnedFd>, KvPoolError> {
    exports
        .into_iter()
        .map(|export| export.fd.ok_or_else(|| invalid("missing VMM plane FD")))
        .collect()
}

fn bind_local(
    client: &mut EngineClient,
    fabric: &Fabric,
    region: &Region,
    b: &mut RegionBinding,
    buffer: Option<&SegmentedBuffer>,
) -> Result<(), KvPoolError> {
    if b.expected_fd_count() > keel_engine_protocol::CTRL_MAX_FDS {
        return Err(invalid("region exceeds control FD limit"));
    }
    let fds = match region.info() {
        RegionInfo::Host { .. } => (0..b.expected_fd_count())
            .map(|_| fabric.share_host(region))
            .collect::<Result<Vec<_>, _>>()?,
        RegionInfo::Device { .. } => {
            let (desc, fds) = if let Some(buffer) = buffer {
                let mut exports = buffer.export_base_planes()?;
                if b.segmented.as_ref().is_some_and(|s| s.ext_initially_mapped) {
                    exports.extend(buffer.export_extension_planes()?);
                }
                (exports[0].desc.to_bytes(), plane_fds(exports)?)
            } else {
                let share = fabric.share_device(region)?;
                (
                    share.desc,
                    vec![
                        share
                            .fd
                            .ok_or_else(|| invalid("node VMM export missing FD"))?,
                    ],
                )
            };
            b.backing = RegionBacking::CudaDevice {
                desc_hex: hex_encode(&desc),
                handle_kind: b.handle_kind,
            };
            fds
        }
        _ => return Err(invalid("unsupported region")),
    };
    client.mapping_owners.push(region.clone());
    client.bind_region(
        b.clone(),
        &fds.iter().map(AsRawFd::as_raw_fd).collect::<Vec<_>>(),
    )?;
    track(client, b.region_id);
    Ok(())
}

fn materialize(
    client: &mut EngineClient,
    fabric: &Fabric,
    driver: Option<&Arc<Driver>>,
    a: &memory::Allocation<'_>,
    id: EnginePoolId,
) -> Result<(RegionBinding, Region, Option<SegmentedBuffer>), KvPoolError> {
    let k = a.kind;
    let r = a.rank;
    let logical = a.layout.total_len;
    let backing = a.backing.clone();
    let handle = backing.handle();
    if !client.plan.backing.handle_kinds.contains(&handle)
        || !client
            .offer()
            .memory
            .ranks
            .iter()
            .any(|m| m.rank == r.rank && m.handle_kinds.contains(&handle))
    {
        return Err(invalid("handle not negotiated"));
    }
    let part_ids = if r.part_ids.is_empty() {
        (0..r.parts.len())
            .map(|i| format!("{}.{i}", k.name))
            .collect()
    } else {
        r.part_ids.clone()
    };
    let slots = if k.schema.storage == CacheStorage::Span {
        1
    } else {
        a.slots
    };
    let mut b = RegionBinding {
        segmented: a.segmented.clone(),
        region_id: id,
        region_gen: 1,
        allocation_id: (u64::from(id.0) << 32) | u64::from(r.rank),
        view_id: 1,
        rank: r.rank,
        gpu_uuid: r.gpu_uuid,
        kind: k.id,
        coverage: k.coverage,
        storage: k.schema.storage,
        part_ids,
        dtype: r.dtype.clone(),
        packing: r.packing.clone(),
        slot_count: slots,
        backing_extent: logical,
        offset: 0,
        placements: a.layout.placements.clone(),
        access: AccessRights::READ_WRITE,
        alignment: k.schema.align,
        handle_kind: handle,
        backing: RegionBacking::SharedHostMemfd {
            len: logical,
            numa: r.numa,
        },
        sharding: k.schema.sharding(),
    };
    let imported = client.plan.backing.ownership == BackingOwnership::EngineExport;
    let mut fds = Vec::new();
    let mut buffer = None;
    if imported && b.segmented.is_some() {
        return Err(invalid("segmented regions require node ownership"));
    }
    if imported {
        track(client, id);
        let (export, handles) = client.export_region(id, 1, r.rank, k.id)?;
        b.backing = export.backing.clone();
        b.allocation_id = export.allocation_id;
        b.view_id = export.view_id;
        if export != b || b.allocation_id == 0 || b.view_id == 0 {
            return Err(invalid("exported view differs from planned geometry"));
        }
        fds = handles;
    }
    let region = match backing {
        KvBacking::SharedHost { numa, lock } => {
            let opts = HostOpts {
                numa: numa.or(r.numa),
                lock,
                shareable: true,
            };
            if imported {
                if !matches!(b.backing,RegionBacking::SharedHostMemfd{len,..} if len==logical) {
                    return Err(invalid("host length mismatch"));
                }
                fabric.import_host_exact(
                    fds.pop().ok_or_else(|| invalid("missing host FD"))?,
                    logical,
                    opts,
                )?
            } else {
                fabric.alloc_host(logical, opts)?
            }
        }
        KvBacking::CudaDevice { gpu_direct_rdma } => {
            let d = driver.ok_or_else(|| invalid("missing driver"))?;
            let gpu = resolve_rank_gpu_ordinal(d, k.id, r)?;
            if imported {
                let RegionBacking::CudaDevice { desc_hex, .. } = &b.backing else {
                    return Err(invalid("expected CUDA IPC"));
                };
                let desc = hex_decode(desc_hex).map_err(|_| invalid("invalid IPC descriptor"))?;
                let ipc = keel_cuda::IpcDesc::from_bytes(&desc)?;
                if ipc.kind() != keel_cuda::IpcKind::Vmm
                    || ipc.len() != logical
                    || ipc.alloc_len() != a.charge
                    || ipc.offset() != 0
                {
                    return Err(invalid("VMM extent or handle mismatch"));
                }
                fabric.import_device_exact(
                    &keel_transport::DeviceShare {
                        desc,
                        fd: fds.pop(),
                    },
                    gpu,
                    logical,
                    gpu_direct_rdma,
                )?
            } else if let Some(s) = &b.segmented {
                let planes = s
                    .planes
                    .iter()
                    .map(|p| keel_cuda::PlaneSpan {
                        va_offset: p.va_offset,
                        base_len: p.base_len,
                        ext_len: p.ext_len,
                    })
                    .collect::<Vec<_>>();
                let buf = Device::open(d, gpu)?.alloc_segmented_vmm(
                    logical,
                    &planes,
                    false,
                    gpu_direct_rdma,
                )?;
                let ptr = buf.ptr();
                let ranges = buf.base_segments();
                let owner = Arc::new(buf);
                buffer = Some(owner.clone());
                // SAFETY: the registration retains the buffer and base mappings are permanent.
                unsafe {
                    fabric.register_device_segmented(
                        gpu,
                        ptr,
                        logical,
                        &ranges,
                        owner,
                        gpu_direct_rdma,
                        None,
                    )?
                }
            } else {
                let buf = Device::open(d, gpu)?.alloc_shareable_with(logical, gpu_direct_rdma)?;
                if buf.mapped_bytes() != a.charge || buf.len() != logical {
                    return Err(invalid("unexpected physical charge"));
                }
                let ptr = buf.ptr();
                // Keep the concrete DeviceBuffer as the registration owner so
                // released_probe can observe the driver's final release result.
                let owner: keel_transport::Owner = Arc::new(buf);
                // SAFETY: owner is the complete live VMM allocation on this local GPU.
                unsafe {
                    if gpu_direct_rdma {
                        fabric.register_device_rdma(gpu, ptr, logical, Some(owner))?
                    } else {
                        fabric.register_device(gpu, ptr, logical, Some(owner))?
                    }
                }
            }
        }
    };
    let addr = match region.info() {
        RegionInfo::Host { addr, .. } | RegionInfo::Device { addr, .. } => addr,
        _ => return Err(invalid("unsupported mapping")),
    };
    if !addr.is_multiple_of(b.alignment) || region.len() != logical {
        return Err(invalid("mapping size or alignment mismatch"));
    }
    if !imported {
        bind_local(client, fabric, &region, &mut b, buffer.as_ref())?;
    } else {
        client.mapping_owners.push(region.clone());
    }
    Ok((b, region, buffer))
}

/// Engine-allocated leased blocks have local Fabric mappings but no directory
/// allocator. Only an explicit external grant can name an address in them.
pub struct LeasedRegions {
    pub regions: Vec<RegionId>,
    layouts: Arc<Layouts>,
    _reservation: Reservation,
}
impl Drop for LeasedRegions {
    fn drop(&mut self) {
        for &id in self.regions.iter().rev() {
            self.layouts.remove(id)
        }
    }
}
impl LeasedRegions {
    pub(crate) fn bind(
        fabric: &Fabric,
        layouts: &Arc<Layouts>,
        client: &mut EngineClient,
        spec: &KvPoolSpec,
    ) -> Result<Self, KvPoolError> {
        let kinds = client.offer().kv_kinds.clone();
        let memory = client.offer().memory.clone();
        if kinds.is_empty() {
            return Err(invalid("leased export requires geometry"));
        }
        let page_tokens = client.step_capabilities().map(|c| c.page_tokens);
        layouts
            .check_geometry(&kinds, page_tokens)
            .map_err(|e| CacheError::Config(e.to_string()))?;
        let result = memory::transaction(
            &kinds,
            &memory,
            spec,
            client.plan.resources.reserved_private_peak_bytes,
            Some(layouts),
            |_, list, d| {
                let mut placements = vec![vec![]; kinds.len()];
                let mut bindings = vec![];
                for a in list {
                    let id = pool_for_kind(a.kind.id);
                    if a.segmented.is_some() {
                        return Err(invalid("leased regions require fixed capacity"));
                    }
                    let (b, r, _) = materialize(client, fabric, d, &a, id)?;
                    placements[a.kind.id.0 as usize].push(
                        RankPlace::local(a.rank.rank, r, a.layout.geometry)
                            .with_sharding(b.sharding.encode())
                            .with_planar_tail(page_tokens.and_then(|width| {
                                layouts.packing(&a.rank.packing).planar_tail(width)
                            })),
                    );
                    bindings.push(b);
                }
                keel_engine_protocol::validate_non_overlapping_views(&bindings)?;
                client.activate_bound(PreparePurpose::Fresh, &bindings, spec.memory.reserve()?)?;
                layouts
                    .install_leased(placements)
                    .ok_or_else(|| invalid("local region IDs exhausted"))
            },
        );
        match result {
            Ok((regions, reservation)) => Ok(Self {
                regions,
                layouts: layouts.clone(),
                _reservation: reservation,
            }),
            Err(e) => {
                client.rollback();
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use crate::{LocalCache, SessionDriver};
    use keel_engine_mock::{MockConfig, mock_binary_path};
    use keel_engine_protocol::SpawnConfig;
    fn supervised(config: &MockConfig) -> SessionDriver {
        let mut cmd = SpawnConfig::new(mock_binary_path());
        cmd.args = vec![
            "--config-json".into(),
            serde_json::to_string(config).unwrap(),
        ];
        SessionDriver::spawn_supervised(cmd).unwrap()
    }
    #[test]
    fn non_draining_fence_terminates_workers_in_the_supervised_group() {
        use std::os::unix::process::CommandExt;
        use std::process::Command;

        let mut client = supervised(&MockConfig::default());
        let group = client.child_id().unwrap() as i32;
        let mut worker = Command::new("sleep")
            .arg("5")
            .process_group(group)
            .spawn()
            .unwrap();
        let reaper = std::thread::spawn(move || worker.wait().unwrap());
        client.shutdown_fenced(false).unwrap();
        assert!(!reaper.join().unwrap().success());
    }

    #[test]
    #[ignore = "requires CUDA VMM and the CUDA transport backend"]
    fn cuda_retirement_waits_for_owned_and_shared_imports() {
        let driver = Driver::load(None).unwrap();
        let gpu = Device::open(&driver, 0).unwrap();
        let fabric = Fabric::new(Default::default()).unwrap();
        let len = 4 << 20;
        let buf = Arc::new(gpu.alloc_shareable(len).unwrap());
        // SAFETY: the registration directly owns a reference to the whole buffer.
        let region =
            unsafe { fabric.register_device(0, buf.ptr(), len, Some(buf.clone())) }.unwrap();
        let owned = region.released_probe();
        let share = fabric.share_device(&region).unwrap();
        let imported = fabric.import_device_exact(&share, 0, len, false).unwrap();
        let alias = fabric.import_device_exact(&share, 0, len, false).unwrap();
        let receipt = imported.released_probe();
        drop(share);
        drop(imported);
        assert!(!receipt(), "the alias still owns the imported mapping");
        drop(alias);
        assert!(receipt());
        drop(region);
        assert!(!owned(), "the allocation still has an external owner");
        drop(buf);
        assert!(owned());
    }

    #[test]
    fn expanded_recovery_requires_room_for_prepare_or_full_retirement() {
        let config = MockConfig {
            has_boundary: false,
            has_handoff: false,
            extensions: keel_engine_protocol::ext::elastic_descriptors()
                .into_iter()
                .filter(|d| d.name.starts_with("kv_extent"))
                .collect(),
            ..Default::default()
        };
        let spec = KvPoolSpec {
            every_page_slots: 128,
            elastic_base_slots: Some(64),
            ..Default::default()
        };
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        for uses_reserve in [true, false] {
            let mut client = supervised(&config);
            let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
            let mut pool =
                KvPool::alloc_and_attach(&fabric, cache.as_ref(), &layouts, &mut client, &spec)
                    .unwrap();
            // Model both device budgets with the same host-backed workspace.
            pool.expansion_uses_prepare_reserve = uses_reserve;
            assert!(!pool.using_prepare_reserve());
            let ids = pool.layout_regions().to_vec();
            let mut replica = crate::Replica::open(
                client,
                pool,
                cache,
                fabric.clone(),
                layouts.clone(),
                Box::new(crate::DefaultPolicy::default()),
                crate::ReplicaConfig::default(),
            )
            .unwrap();
            replica.rebind_global_regions(ids.clone());
            replica.expand_kv_extent(1).unwrap();
            let transfer = replica.kv_pool().attachments[0].region.slice(0, 1).unwrap();
            let released = transfer.released_probe();
            replica.force_hot_recovery("stalled engine".into()).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let result = loop {
                replica.poll();
                if let Some(result) = replica.take_recovery_result() {
                    break result;
                }
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(1));
            };
            assert!(!replica.engine_fence_pending());
            if uses_reserve {
                let reason = result.unwrap_err();
                assert!(reason.contains("prepare reserve"), "{reason}");
                assert!(replica.detach_client_for_cold_rebuild(reason).is_none());
                for id in ids {
                    layouts.remove(id);
                }
                replica.rebind_global_regions(Vec::new());
                let mut retired = replica.take_retired_workspace().unwrap();
                assert!(!retired.try_release());
                drop(transfer);
                assert!(retired.try_release());
                assert!(released());
            } else {
                result.unwrap();
                drop(transfer);
                assert!(!released());
                assert_eq!(replica.kv_pool().every_page_slots(), 128);
                replica.shutdown(false);
            }
        }
    }

    #[test]
    fn workspace_requires_its_activating_session_fabric_and_directory() {
        let mut client = supervised(&MockConfig::default());
        let mut other = supervised(&MockConfig::default());
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let cache = LocalCache::new(Domain::of(client.capabilities()));
        let other_cache = LocalCache::new(Domain::of(client.capabilities()));
        let pool = KvPool::alloc_and_attach(
            &fabric,
            &cache,
            &layouts,
            &mut client,
            &KvPoolSpec::default(),
        )
        .unwrap();
        let other_pool = KvPool::alloc_and_attach(
            &fabric,
            &cache,
            &layouts,
            &mut other,
            &KvPoolSpec::default(),
        )
        .unwrap();
        let check = |c: &EngineClient, f: &Arc<Fabric>, directory: &LocalCache| {
            pool.validate_binding(c, f, c.capabilities(), directory, &layouts)
        };
        check(&client, &fabric, &cache).unwrap();
        assert!(check(&other, &fabric, &cache).is_err());
        assert!(check(&client, &Fabric::new(Default::default()).unwrap(), &cache).is_err());
        assert!(check(&client, &fabric, &other_cache).is_err());
        assert!(pool.safe_to_rebind(client.capabilities()));
        layouts.mark_access_lost();
        assert!(!pool.has_quarantined_region());
        assert!(!pool.safe_to_rebind(client.capabilities()));
        assert!(check(&client, &fabric, &cache).is_err());
        client.shutdown_fenced(false).unwrap();
        other.shutdown_fenced(false).unwrap();
        drop(other_pool);
    }

    #[test]
    fn cold_retirement_fences_the_slave_and_waits_for_every_transport_owner() {
        let mut client = supervised(&MockConfig::default());
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
        let pool = KvPool::alloc_and_attach(
            &fabric,
            cache.as_ref(),
            &layouts,
            &mut client,
            &KvPoolSpec::default(),
        )
        .unwrap();
        let reservation = Arc::downgrade(&pool.attachments[0].reserve);
        let transfer = pool.attachments[0].region.slice(0, 1).unwrap();
        let ids = pool.layout_regions().to_vec();
        let mut replica = crate::Replica::open(
            client,
            pool,
            cache,
            fabric,
            layouts.clone(),
            Box::new(crate::DefaultPolicy::default()),
            crate::ReplicaConfig::default(),
        )
        .unwrap();
        replica.rebind_global_regions(ids.clone());
        assert!(replica.take_retired_workspace().is_err());
        let mut old = replica
            .detach_client_for_cold_rebuild("retire".into())
            .unwrap();
        for id in ids {
            layouts.remove(id);
        }
        replica.rebind_global_regions(Vec::new());
        assert!(replica.take_retired_workspace().is_err());
        assert!(reservation.upgrade().is_some());
        old.shutdown_fenced(false).unwrap();
        drop(old);
        let mut retired = replica.take_retired_workspace().unwrap();
        assert!(!retired.try_release());
        assert!(reservation.upgrade().is_none());
        assert!(!replica.kv_pool().retirement_complete());
        assert!(!replica.kv_pool().safe_to_rebind(replica.capabilities()));
        let mut retry = replica.take_retired_workspace().unwrap();
        assert!(
            !retry.try_release(),
            "retry must observe the same transport fence"
        );
        drop(transfer);
        assert!(retry.try_release());
        assert!(retired.try_release());
        assert!(replica.kv_pool().retirement_complete());
    }

    #[test]
    fn retained_workspace_rejects_adapter_or_tokenizer_changes() {
        let offer = MockConfig::default().offer(keel_engine_protocol::SessionId([0; 16]));
        let plan = crate::select_plan(
            &offer,
            keel_engine_protocol::SchedulerOwner::Step,
            crate::RestartMode::Reattach,
        )
        .unwrap();
        let mut other = plan.clone();
        other.limits.max_active_requests += 1;
        assert!(plan_compatible_for_role_switch(&plan, &other));
        other.identity.active_adapter = Some("foreign".into());
        assert!(!plan_compatible_for_role_switch(&plan, &other));
        other.identity.active_adapter = None;
        other.identity.tokenizer_id.push('x');
        assert!(!plan_compatible_for_role_switch(&plan, &other));
    }

    #[test]
    fn incompatible_selected_pool_fails_before_export_or_allocation() {
        let cfg = MockConfig {
            export_slots: Some(16),
            ..Default::default()
        };
        let mut client = SessionDriver::step(cfg.spawn(mock_binary_path()).unwrap()).unwrap();
        let fabric = Fabric::new(Default::default()).unwrap();
        let cache = LocalCache::new(Domain::of(client.capabilities()));
        let layouts = Arc::new(Layouts::default());
        let spec = KvPoolSpec {
            backing: KvBacking::CudaDevice {
                gpu_direct_rdma: true,
            },
            ..Default::default()
        };
        assert!(matches!(
            KvPool::alloc_and_attach(&fabric, &cache, &layouts, &mut client, &spec),
            Err(KvPoolError::Engine(OpenError::Unsupported(_)))
        ));
        let (stats, _) = client
            .ext_call("pool_stats", serde_json::Value::Null, &[])
            .unwrap();
        assert_eq!(stats["bindings"], 0);
        assert_eq!(stats["pools"], 0);
        assert!(client.bound.is_empty());
        client.shutdown(false).unwrap();
    }

    #[test]
    fn rollback_each_rank_and_prepare_before_publishing_layouts() {
        let fabric = Fabric::new(Default::default()).unwrap();
        for export in [false, true] {
            for fail in 0..=6 {
                let cfg = MockConfig {
                    ranks: 2,
                    export_slots: export.then_some(16),
                    fail_bind: (fail < 6).then_some(fail),
                    fail_prepare: fail == 6,
                    ..Default::default()
                };
                let mut client =
                    SessionDriver::step(cfg.spawn(mock_binary_path()).unwrap()).unwrap();
                let cache = LocalCache::new(Domain::of(client.capabilities()));
                let layouts = Arc::new(Layouts::default());
                let spec = KvPoolSpec {
                    every_page_slots: 16,
                    ..Default::default()
                };
                assert!(
                    KvPool::alloc_and_attach(&fabric, &cache, &layouts, &mut client, &spec)
                        .is_err()
                );
                let (stats, _) = client
                    .ext_call("pool_stats", serde_json::Value::Null, &[])
                    .unwrap();
                assert_eq!(stats["pools"], 0);
                assert_eq!(stats["bindings"], 0);
                assert!(client.bound.is_empty());
                for id in 0..=3 {
                    assert!(!layouts.contains(RegionId(id)))
                }
                cache.check_invariants().unwrap();
                client.shutdown(false).unwrap();
            }
        }
    }
    #[test]
    fn sparse_rank_state_binds_and_reattaches_without_omitting_compute_only_receipts() {
        let fabric = Fabric::new(Default::default()).unwrap();
        let config = MockConfig {
            ranks: 5,
            state_ranks: vec![vec![1, 3], vec![2], vec![0, 2]],
            page_groups: vec![vec![3], vec![1]],
            ..Default::default()
        };
        let mut client = supervised(&config);
        let cache = LocalCache::new(Domain::of(client.capabilities()));
        let layouts = Arc::new(Layouts::default());
        let mut spec = KvPoolSpec::default();
        // The fifth rank performs computation, but cannot own even one KV byte.
        spec.memory.rank_caps.insert(4, 0);
        let pool = KvPool::alloc_and_attach(&fabric, &cache, &layouts, &mut client, &spec).unwrap();
        let (stats, _) = client
            .ext_call("pool_stats", serde_json::Value::Null, &[])
            .unwrap();
        assert_eq!(stats["bindings"], 5);
        for (&region, ranks) in pool.region_ids().iter().zip(&config.state_ranks) {
            let places = layouts.ranks(region).unwrap();
            assert_eq!(&places.iter().map(|p| p.rank).collect::<Vec<_>>(), ranks);
        }
        let geom =
            crate::FrontierGroupGeometry::from_capabilities(client.capabilities(), 64).unwrap();
        assert_eq!(geom.rank_count, 4);
        assert_eq!(geom.raw_group_bytes, 4 * config.slot_bytes);
        assert_eq!(geom.raw_bytes_per_rank, config.slot_bytes);
        assert_eq!(geom.aligned_bytes_per_rank, config.slot_bytes);
        let attachments = pool.attachments();
        client.shutdown_fenced(true).unwrap();

        for (deny, change, omit) in [
            (Some(4), false, false),
            (None, true, false),
            (None, false, true),
            (None, false, false),
        ] {
            let mut replacement = config.clone();
            replacement.deny_preserve_rank = deny;
            if change {
                // Preserve cardinality while assigning the boundary state to a foreign rank.
                replacement.state_ranks[1][0] = 4;
            }
            let mut new = supervised(&replacement);
            let bindings = &attachments[usize::from(omit)..];
            let result = KvPool::attach_regions(bindings, &fabric, &layouts, &mut new, &[], false);
            assert_eq!(
                result.is_ok(),
                deny.is_none() && !change && !omit,
                "{result:?}"
            );
            if result.is_err() {
                let (stats, _) = new
                    .ext_call("pool_stats", serde_json::Value::Null, &[])
                    .unwrap();
                assert_eq!(stats["bindings"], 0);
            }
            new.shutdown_fenced(false).unwrap();
        }
    }

    #[test]
    fn reattach_preserves_every_rank_even_when_capture_fails() {
        let fabric = Fabric::new(Default::default()).unwrap();
        let config = MockConfig {
            ranks: 2,
            ..Default::default()
        };
        let mut client = supervised(&config);
        let cache = LocalCache::new(Domain::of(client.capabilities()));
        let layouts = Arc::new(Layouts::default());
        let pool = KvPool::alloc_and_attach(
            &fabric,
            &cache,
            &layouts,
            &mut client,
            &KvPoolSpec::default(),
        )
        .unwrap();
        let attachments = pool.attachments();
        client.shutdown_fenced(true).unwrap();
        for (i, a) in attachments.iter().enumerate() {
            // SAFETY: old supervised process group has exited and no transfer is active.
            unsafe {
                a.region
                    .host_ptr()
                    .unwrap()
                    .write_bytes((i + 1) as u8, a.region.len() as usize)
            }
        }
        for case in 0..3 {
            let replacement = MockConfig {
                fail_prepare: case == 0,
                deny_preserve_rank: (case == 1).then_some(1),
                available_kv_bytes: Some(16),
                ..config.clone()
            };
            let mut new = supervised(&replacement);
            let result =
                KvPool::attach_regions(&attachments, &fabric, &layouts, &mut new, &[], false);
            assert_eq!(result.is_ok(), case == 2, "{result:?}");
            new.shutdown_fenced(false).unwrap();
            for (i, a) in attachments.iter().enumerate() {
                // SAFETY: both old and replacement process groups have exited.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        a.region.host_ptr().unwrap(),
                        a.region.len() as usize,
                    )
                };
                assert!(bytes.iter().all(|&v| v == (i + 1) as u8));
            }
        }
        let ids = pool.region_ids();
        drop(pool);
        assert!(ids.iter().all(|id| !layouts.contains(*id)));
    }
}
