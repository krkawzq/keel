//! Configuration and launch descriptors for [`crate::NodeMaster`].

use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use keel_engine::{
    CacheControl, CacheError, Domain, FrontierTierCapacity, HostFrontierArena, HostPool, Layouts,
    RankPlace, RegionId as EngineRegionId, Replica, persistent_geometry,
};
use keel_engine_protocol::{Capabilities, Coverage, KindId};
use keel_link::Addr;
use keel_pages::{FrontierNodeId, FrontierPoolSpec, FrontierRouteTier, FrontierTier};
use keel_router::wire::PreprocessWorkerInfo;
use keel_router::{
    CacheDomain, CacheTier, IncarnationId, NodeId, ReplicaRole, StorageScope, TierId,
};
use keel_scheduling::kv::ArenaConfig;
use keel_stream::StreamConfig;
use keel_transport::{Fabric, FileOpts};

use crate::NodeError;

/// Local persistent Host/Storage KV pool (and optional `HostHandoffStaging` regions) attached
/// to a [`crate::NodeMaster`] for export to `keel-router` and global `RegionId` re-binding.
pub struct HostPoolAttachment {
    pub pool: HostPool,
    pub tier: CacheTier,
    pub domain: CacheDomain,
    pub slots_per_kind: Vec<(KindId, u32)>,
    pub handoff_staging_slots: u32,
    pub scope: StorageScope,
}

impl HostPoolAttachment {
    pub fn with_scope(mut self, scope: StorageScope) -> Self {
        self.scope = scope;
        self
    }
}

/// Validates that a `CacheTier` is eligible for Frontier Groups (`HostLocal`
/// or `HostPool`), explicitly rejecting `GpuWorkspace` and `Storage` routes.
pub fn validate_frontier_tier(tier: CacheTier) -> Result<FrontierTier, NodeError> {
    match tier {
        CacheTier::HostLocal => Ok(FrontierTier::HostLocal),
        CacheTier::HostPool => Ok(FrontierTier::HostPool),
        CacheTier::GpuWorkspace => Err(NodeError::Registration(
            "frontier groups cannot be registered or routed on GpuWorkspace".into(),
        )),
        CacheTier::Storage { priority } => Err(NodeError::Registration(format!(
            "frontier groups cannot be registered or routed on Storage tier (priority {priority})"
        ))),
    }
}

/// Per-role host Frontier Group byte budgets (node-wide per cache domain,
/// aggregated across all participating ranks). Zero disables retention on that
/// tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrontierBudgetConfig {
    pub host_local_frontier_bytes: u64,
    pub host_pool_frontier_bytes: u64,
}

impl FrontierBudgetConfig {
    pub const fn new(host_local_frontier_bytes: u64, host_pool_frontier_bytes: u64) -> Self {
        Self {
            host_local_frontier_bytes,
            host_pool_frontier_bytes,
        }
    }

    pub const fn is_enabled(self) -> bool {
        self.host_local_frontier_bytes > 0 || self.host_pool_frontier_bytes > 0
    }

    /// Returns the configured byte budget for a host frontier tier, rejecting
    /// `GpuWorkspace` and `Storage` tiers.
    pub fn budget_for_tier(self, tier: CacheTier) -> Result<u64, NodeError> {
        match validate_frontier_tier(tier)? {
            FrontierTier::HostLocal => Ok(self.host_local_frontier_bytes),
            FrontierTier::HostPool => Ok(self.host_pool_frontier_bytes),
        }
    }

    /// Merge two colocated serving roles in the same cache domain by taking
    /// the maximum budget per tier.
    pub const fn merge_colocated(self, other: Self) -> Self {
        let local = if self.host_local_frontier_bytes >= other.host_local_frontier_bytes {
            self.host_local_frontier_bytes
        } else {
            other.host_local_frontier_bytes
        };
        let pool = if self.host_pool_frontier_bytes >= other.host_pool_frontier_bytes {
            self.host_pool_frontier_bytes
        } else {
            other.host_pool_frontier_bytes
        };
        Self {
            host_local_frontier_bytes: local,
            host_pool_frontier_bytes: pool,
        }
    }

    /// Merge colocated serving roles once per [`CacheDomain`] using the maximum
    /// budget per host tier (`HostLocal`, `HostPool`).
    pub fn merge_colocated_by_domain<I>(roles: I) -> HashMap<CacheDomain, Self>
    where
        I: IntoIterator<Item = (CacheDomain, Self)>,
    {
        let mut merged: HashMap<CacheDomain, Self> = HashMap::new();
        for (domain, budget) in roles {
            merged
                .entry(domain)
                .and_modify(|existing| *existing = existing.merge_colocated(budget))
                .or_insert(budget);
        }
        merged
    }
}

/// Dedicated host Frontier Group arena attached to a node for one cache domain
/// and one host tier (`HostLocal` or `HostPool`).
pub struct FrontierPoolAttachment {
    pub arena: HostFrontierArena,
    pub tier: CacheTier,
    pub domain: CacheDomain,
    /// Published rounded capacity in fixed Frontier Groups.
    pub groups: u32,
    /// Published actual allocated host bytes (`groups * group_bytes`).
    pub actual_bytes: u64,
    /// Configured byte budget requested for this tier.
    pub requested_bytes: u64,
    /// Aligned bytes per fixed Frontier Group across all ranks.
    pub group_bytes: u64,
    /// Dedicated `(KindId, RegionId)` registrations in lockstep across ranks.
    pub regions: Vec<(KindId, EngineRegionId)>,
    pub scope: StorageScope,
}

impl FrontierPoolAttachment {
    pub fn with_scope(mut self, scope: StorageScope) -> Self {
        self.scope = scope;
        self
    }

    /// Published rounded group capacity and actual bytes for this attachment.
    pub fn published_capacity(&self) -> FrontierTierCapacity {
        self.arena.capacity()
    }

    /// Build a `keel_pages::FrontierPoolSpec` for registering this host arena
    /// in `FrontierDirectory`, rejecting `Storage` or `GpuWorkspace` tiers.
    pub fn to_frontier_pool_spec(
        &self,
        node: FrontierNodeId,
    ) -> Result<FrontierPoolSpec, NodeError> {
        let tier = FrontierRouteTier::from(validate_frontier_tier(self.tier)?);
        let region_ids = self
            .arena
            .regions()
            .iter()
            .map(|&(_, r)| keel_pages::RegionId(r.0))
            .collect();
        Ok(FrontierPoolSpec {
            node,
            tier,
            capacity_groups: self.groups,
            group_bytes: self.group_bytes,
            region_ids,
        })
    }
}

/// File-backed L3 persistent storage pool opened via `Fabric::open_file` and registered
/// in `Layouts`, attached to a [`crate::NodeMaster`] under `CacheTier::Storage { priority }`.
pub struct StoragePoolAttachment {
    file_probes: Vec<Box<dyn Fn() -> bool + Send + Sync>>,
    pub(crate) cache_regions: Vec<EngineRegionId>,
    pub tier: CacheTier,
    pub domain: CacheDomain,
    pub slots_per_kind: Vec<(KindId, u32)>,
    pub regions: Vec<(KindId, EngineRegionId)>,
    pub scope: StorageScope,
}

impl StoragePoolAttachment {
    /// Move non-owning probes to the lifecycle owner before handing this pool to the node.
    pub fn take_release_probe(&mut self) -> impl Fn() -> bool + Send + Sync + use<> {
        let probes = std::mem::take(&mut self.file_probes);
        move || !probes.is_empty() && probes.iter().all(|released| released())
    }
    /// A slot-major layout retains its original part offsets even when the stride
    /// is rounded up. Layer-major parts are repacked by persistent_geometry.
    pub(crate) fn direct_compatible(kind: &keel_engine_protocol::KvKindSpec, align: u64) -> bool {
        kind.persistent_ranks().into_iter().all(|rank| {
            rank.parts.iter().all(|part| {
                part.len.is_multiple_of(align)
                    && (rank.layout == keel_engine_protocol::KvLayout::LayerMajor
                        || part.offset.is_multiple_of(align))
            })
        })
    }

    /// Opens one file per `(kind, rank)` under `dir` for every `EveryPage` and
    /// `Boundary` kind declared in `caps`, registers them in `cache` and `layouts`, and returns
    /// an attachment ready for [`crate::NodeMaster::attach_storage_pool`].
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        fabric: &Fabric,
        cache: &dyn CacheControl,
        layouts: &Layouts,
        caps: &Capabilities,
        dir: &Path,
        priority: u16,
        slots: u32,
        opts: FileOpts,
        align: u64,
    ) -> Result<Self, NodeError> {
        if *cache.domain() != Domain::of(caps) {
            return Err(NodeError::Registration(CacheError::Domain.to_string()));
        }
        let file_align = u64::from(opts.align.unwrap_or(if opts.direct { 4096 } else { 1 }));
        if !file_align.is_power_of_two() || (opts.direct && file_align < 512) {
            return Err(NodeError::Registration(
                "invalid storage file alignment".into(),
            ));
        }
        let persistent = || {
            caps.kv_kinds
                .iter()
                .filter(|kind| matches!(kind.coverage, Coverage::EveryPage | Coverage::Boundary))
        };
        if slots == 0 || persistent().next().is_none() {
            return Err(NodeError::Registration(
                "storage requires at least one persistent kind and a nonzero capacity".into(),
            ));
        }
        // Fabric can stage an unaligned host address, but every file
        // range still has to meet the device's direct-I/O alignment for span kinds.
        for kind in persistent() {
            if let Some((offset_align, _)) = caps.span_spec(kind.id)
                && (!offset_align.is_multiple_of(file_align) || !caps.aligned_payload(kind.id))
            {
                return Err(NodeError::Registration(format!(
                    "storage kind {:?} requires aligned_payload and span alignment divisible by {file_align}",
                    kind.id
                )));
            }
        }
        layouts
            .validate_planners(caps)
            .map_err(|e| NodeError::Registration(e.to_string()))?;
        cache
            .configure_schema(caps)
            .map_err(|e| NodeError::Registration(e.to_string()))?;
        std::fs::create_dir_all(dir).map_err(|e| {
            NodeError::Registration(format!("create storage dir {}: {e}", dir.display()))
        })?;

        let mut placements = Vec::new();
        let mut file_probes: Vec<Box<dyn Fn() -> bool + Send + Sync>> = Vec::new();
        let mut warned_buffered = false;
        for kind in persistent() {
            let sharding = std::sync::Arc::<[u8]>::from(caps.sharding(kind.id).encode());
            let physical_slots = caps.physical_slots(kind.id, slots);
            let is_span = caps.span_spec(kind.id).is_some();
            // Fixed EveryPage/Boundary kinds whose part lengths are not multiples of `file_align`
            // cannot satisfy O_DIRECT length
            // alignment directly; open them with buffered io_uring + page-cache eviction hints
            // and 64-byte packed layout (zero 4 KiB padding waste).
            let kind_direct_ok =
                opts.direct && (is_span || Self::direct_compatible(kind, file_align));
            let (kind_direct, kind_file_align, kind_pack_align) = if kind_direct_ok {
                (true, file_align, align.max(file_align))
            } else if !opts.direct {
                (false, file_align, align.max(file_align))
            } else {
                if opts.direct && !warned_buffered {
                    warned_buffered = true;
                    eprintln!(
                        "keel-node: storage {} kind {:?} has parts incompatible with {}B alignment; using buffered io_uring with cache-drop hints",
                        dir.display(),
                        kind.id,
                        file_align
                    );
                }
                (false, 1u64, align.clamp(1, 64))
            };
            let persistent_ranks = kind.persistent_ranks();
            let mut ranks = Vec::with_capacity(persistent_ranks.len());
            for rank in persistent_ranks {
                let (geometry, raw_len) = persistent_geometry(
                    rank,
                    kind_pack_align,
                    physical_slots,
                    ArenaConfig::from_caps(caps, kind.id),
                )
                .ok_or_else(|| NodeError::Registration("storage pool geometry overflow".into()))?;
                if !is_span
                    && geometry.parts().iter().any(|part| {
                        !part.base.is_multiple_of(kind_file_align)
                            || !part.stride.is_multiple_of(kind_file_align)
                            || !part.len.is_multiple_of(kind_file_align)
                    })
                {
                    return Err(NodeError::Registration(format!(
                        "storage kind {:?} rank {} has parts incompatible with file alignment {kind_file_align}",
                        kind.id, rank.rank
                    )));
                }
                let len = raw_len
                    .checked_next_multiple_of(kind_file_align)
                    .filter(|&n| i64::try_from(n).is_ok())
                    .ok_or_else(|| {
                        NodeError::Registration("storage pool alignment overflow".into())
                    })?;
                let mut rank_opts = opts;
                rank_opts.direct = kind_direct;
                rank_opts.align = Some(kind_file_align as u32);
                if rank_opts.numa.is_none() {
                    rank_opts.numa = rank.numa;
                }
                let path = dir.join(format!(
                    "storage_p{priority}_k{}_r{}.kv",
                    kind.id.0, rank.rank
                ));
                let region = match fabric.open_file(&path, len, rank_opts) {
                    Ok(r) => r,
                    Err(keel_transport::Error::Unsupported(msg)) if rank_opts.direct => {
                        if !warned_buffered {
                            warned_buffered = true;
                            eprintln!(
                                "keel-node: storage {} ({msg}); falling back to buffered io_uring",
                                dir.display()
                            );
                        }
                        let mut fallback_opts = rank_opts;
                        fallback_opts.direct = false;
                        fallback_opts.align = Some(1);
                        fabric.open_file(&path, len, fallback_opts)?
                    }
                    Err(e) => return Err(e.into()),
                };
                file_probes.push(Box::new(region.file_release_probe().expect("file backing")));
                ranks.push(
                    RankPlace::local(rank.rank, region, geometry)
                        .with_sharding(sharding.clone())
                        .with_planar_tail(
                            layouts.packing(&rank.packing).planar_tail(caps.page_tokens),
                        ),
                );
            }
            placements.push((kind.id, ranks));
        }

        // The directory and layouts must never expose a partially opened tier.
        let mut regions = Vec::with_capacity(placements.len());
        let mut slots_per_kind = Vec::with_capacity(placements.len());
        for &(kind, _) in &placements {
            let region = cache.add_region(kind, slots).map_err(|e| {
                let pending = regions.iter().map(|&(_, id)| id).collect::<Vec<_>>();
                cache.fail_regions(&pending);
                NodeError::Registration(e.to_string())
            })?;
            regions.push((kind, region));
            slots_per_kind.push((kind, slots));
        }
        let cache_regions = regions.iter().map(|r| r.1).collect();
        for ((_, ranks), (_, region)) in placements.into_iter().zip(&mut regions) {
            *region = layouts.insert_non_colliding(*region, ranks);
        }
        Ok(Self {
            file_probes,
            cache_regions,
            tier: CacheTier::Storage { priority },
            domain: CacheDomain::from_capabilities(caps),
            slots_per_kind,
            regions,
            scope: StorageScope::Local,
        })
    }

    pub fn with_scope(mut self, scope: StorageScope) -> Self {
        self.scope = scope;
        self
    }
}

/// Callback that rebuilds a replica's launch configuration, batch policy, and optional
/// Vision media component when restarting into a target `(role, tier, extra_config_json)`.
pub type RoleRestartRebuilder = std::sync::Arc<
    dyn Fn(
            ReplicaRole,
            Option<&TierId>,
            Option<&str>,
        ) -> Result<keel_engine::RoleRestartPlan, String>
        + Send
        + Sync,
>;

/// Callback that cold-rebuilds a failed replica from scratch (fresh engine process group and
/// fresh GPU/host KV workspace allocations in `Fabric` + `Layouts`) for its current
/// `(role, tier, extra_config_json)`.
pub type ReplicaColdRebuilder = std::sync::Arc<
    dyn Fn(ReplicaRole, Option<&TierId>, Option<&str>) -> Result<(Replica, Vec<u32>), String>
        + Send
        + Sync,
>;

/// Constructed local [`Replica`] and its cluster registration metadata.
pub struct ManagedReplicaSpec {
    pub replica: Replica,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub ep_name: String,
    pub slots_per_kind: Vec<u32>,
    /// Optional target-template rebuilder invoked when `SetReplicaRoleCmd { restart: true, .. }` arrives.
    pub role_rebuilder: Option<RoleRestartRebuilder>,
    /// Optional Tier-2 cold rebuilder invoked when hot reattach is unsafe or exhausted, or on
    /// explicit `RECOVER_REPLICA { force_cold: true }`.
    pub cold_rebuilder: Option<ReplicaColdRebuilder>,
}

impl ManagedReplicaSpec {
    /// Attaches a target-template role-restart rebuilder to this replica spec.
    pub fn with_role_rebuilder(mut self, rebuilder: RoleRestartRebuilder) -> Self {
        self.role_rebuilder = Some(rebuilder);
        self
    }

    /// Attaches a Tier-2 cold rebuilder to this replica spec.
    pub fn with_cold_rebuilder(mut self, rebuilder: ReplicaColdRebuilder) -> Self {
        self.cold_rebuilder = Some(rebuilder);
        self
    }
}

/// Runtime configuration for a [`crate::NodeMaster`].
#[derive(Debug, Clone)]
pub struct NodeMasterConfig {
    /// Control-plane `keel-link` address of the cluster Router endpoint.
    pub router_addr: Addr,
    /// Endpoint name bound on this Node Master's `Link` for Router control messages.
    pub control_ep: String,
    /// Optional `keel-link` dial address (`tcp:ip:port` / `unix:path`) advertised to peers
    /// in `RegisterNodeReq` so Gateways and other nodes can dial this process directly.
    pub link_addr: Option<String>,
    /// Reachable `keel-transport` peer address advertised to peer nodes (e.g. `loopback:node-p` or `rdma:...`).
    pub transport_peer_addr: String,
    /// Advertised host memory capacity in bytes.
    pub host_mem_bytes: u64,
    /// Interval between periodic `NODE_HEARTBEAT` messages (`Duration::ZERO` disables heartbeats).
    pub heartbeat_interval: Duration,
    /// Streaming detokenization/parsing batch configuration for `keel-stream`.
    pub stream_config: StreamConfig,
    /// Enable tier-aware SSE flush defaults (`StreamConfig::for_tier`) unless explicitly overridden.
    pub tier_aware_stream: bool,
    /// Optional explicit per-tier `StreamConfig` overrides (authoritative when `tier_aware_stream` is true).
    pub tier_stream_configs: std::collections::BTreeMap<String, StreamConfig>,
    /// Optional Host `PreprocessWorker` advertisement attached to this node.
    pub preprocess_info: Option<PreprocessWorkerInfo>,
    /// Endpoint name used when dispatching `DECODE_MEDIA` RPCs to `PreprocessWorker` processes.
    pub preprocess_ep: String,
    /// Deadline timeout applied to outbound control-plane RPCs (`REGISTER_NODE`, `DECODE_MEDIA`, `GROW_LEASE`).
    pub rpc_timeout: Duration,
    /// Maximum buffered outbound `RESPONSE_STREAM` frames per request before aborting a slow stream.
    pub max_outbound_pending_frames: usize,
    /// Maximum buffered outbound `RESPONSE_STREAM` payload bytes per request before aborting a slow stream.
    pub max_outbound_pending_bytes: usize,
    /// Optional pre-assigned `NodeId` obtained from `NODE_HELLO` in managed daemon mode.
    pub node_id: Option<NodeId>,
    /// Process incarnation identifier echoed in `REGISTER_NODE` and `NODE_HEARTBEAT`.
    pub incarnation: IncarnationId,
    /// Assignment generation materialized by this workload registration.
    pub assignment_generation: u64,
}

impl NodeMasterConfig {
    /// Creates a `NodeMasterConfig` with sensible defaults for `control_ep`, heartbeats,
    /// streaming config, preprocess endpoint, and RPC timeouts.
    pub fn new(router_addr: Addr, transport_peer_addr: impl Into<String>) -> Self {
        Self {
            router_addr,
            control_ep: "node".into(),
            link_addr: None,
            transport_peer_addr: transport_peer_addr.into(),
            host_mem_bytes: 0,
            heartbeat_interval: Duration::from_secs(1),
            stream_config: StreamConfig::default(),
            tier_aware_stream: false,
            tier_stream_configs: std::collections::BTreeMap::new(),
            preprocess_info: None,
            preprocess_ep: "preprocess".into(),
            rpc_timeout: Duration::from_secs(30),
            max_outbound_pending_frames: 256,
            max_outbound_pending_bytes: 16 << 20,
            node_id: None,
            incarnation: IncarnationId(0),
            assignment_generation: 0,
        }
    }

    /// Grace window before fencing a node for an unconfirmed local-write DMA
    /// cancellation. Kept well above transport peer-error detection timeouts
    /// so dead-peer RDMA failures settle cleanly without cascading fences.
    pub fn kv_cancel_fence_timeout(&self) -> Duration {
        self.rpc_timeout.saturating_mul(3)
    }

    /// Upper-bound watchdog for an unconfirmed outbound-only DMA cancellation
    /// (`writes_local() == false`). Outbound reads cannot corrupt local KV
    /// memory, so they get a wider grace window than local writes, while still
    /// bounding how long a hung remote transfer can leave a node drained.
    pub fn kv_outbound_cancel_fence_timeout(&self) -> Duration {
        self.rpc_timeout.saturating_mul(6)
    }
}
