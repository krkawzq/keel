//! Cluster-wide KV cache directory wrapping `keel-pages::Directory` per `CacheDomain`.
//!
//! Manages:
//! - Page-level `EveryPage` KV slots across all Prefill/Decode GPU workspaces and pooled Host KV
//! - Request/boundary-level `Boundary` (e.g. SWA/recurrent state) and `Handoff` slots
//! - Multi-level LRU eviction chains (L1 GPU -> L2 HostLocal -> L2 HostPool -> L3 Storage)
//! - Cross-node copy planning using pluggable source selection

use std::collections::{BTreeMap, HashMap, HashSet};

use keel_engine_protocol::{Coverage, KindId};
use keel_pages as pages;
pub use keel_pages::ReclaimProgress;

use crate::cluster::ClusterState;
use keel_scheduling::kv::{ArenaConfig, LogicalAnchor};
mod checkpoint;
mod migration;
mod precopy;
pub use precopy::{CacheCopy, FrozenCache};
mod monitor;
mod routes;
pub use routes::PrefixRoutes;

use crate::ids::{
    BoundaryGrant, CacheDomain, CacheTier, LeaseId, NodeId, PageKey, PinId, PoolId, RegionId,
    ReqId, SlotCopy, SlotRef, TicketId,
};

type CreateEviction = dyn Fn(&CacheDomain) -> Box<dyn pages::EvictionPolicy> + Send + Sync;

/// Constructs an independent retention rule for each cache domain, including
/// directories rebuilt after their last region and transfer have retired.
#[derive(Clone)]
pub struct EvictionFactory(std::sync::Arc<CreateEviction>);

impl EvictionFactory {
    pub fn new(
        create: impl Fn(&CacheDomain) -> Box<dyn pages::EvictionPolicy> + Send + Sync + 'static,
    ) -> Self {
        Self(std::sync::Arc::new(create))
    }

    /// A zero idle limit leaves chained reclaim unchanged.
    pub fn idle(limit: std::time::Duration) -> Option<Self> {
        pages::IdleExpiration::new(limit).map(|rule| Self::new(move |_| Box::new(rule)))
    }
}

impl std::fmt::Debug for EvictionFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvictionFactory").finish_non_exhaustive()
    }
}

/// LRU work performed on a source pool. Tickets may contain several component copies.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReclaimStats {
    /// Directory counters also cover allocation and nested reclaim.
    #[serde(default)]
    pub eviction: pages::EvictionStats,
    pub scans: u64,
    pub nodes_scanned: u64,
    pub pages_removed: u64,
    pub blocked: u64,
    pub moves_planned: u64,
    /// Component copies reserved until all source nodes finish their sub-tickets.
    #[serde(default)]
    pub moves_in_flight: u32,
    pub tickets_started: u64,
    pub tickets_committed: u64,
    pub tickets_aborted: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CachePoolStatus {
    pub pool: PoolId,
    pub next: Option<PoolId>,
    pub tier: Option<CacheTier>,
    pub members: Vec<NodeId>,
    pub occupancy: Vec<PoolOccupancy>,
    pub reclaim: ReclaimStats,
}

/// Pool occupancy and eviction counters exposed to `CachePolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PoolOccupancy {
    pub pool: PoolId,
    pub kind: KindId,
    pub quota: u32,
    pub used: u32,
    pub available: u32,
    pub evacuating: u32,
    pub nodes: u32,
    pub parked: u32,
}

/// Candidate physical replica of a cached page component inspected by `CachePolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotLocation {
    pub slot: SlotRef,
    pub node: NodeId,
    pub tier: CacheTier,
    pub same_node_as_dst: bool,
}

/// Prefix match result returned by `ClusterCache::query`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PrefixQueryResult {
    /// Deepest cached page count (ignoring boundary constraints).
    pub deepest_pages: u32,
    /// Longest usable prefix satisfying all requested `Boundary` kinds.
    pub usable_pages: u32,
    /// Number of usable pages already resident in the target workspace.
    pub local_pages: u32,
}

/// Evidence at the first absent full page, before this lease becomes a writer.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) enum PrefixGap {
    #[default]
    Complete,
    BranchWriter,
    SameWriter,
    Evicted,
    Diverged,
    Absent,
}

impl PrefixGap {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::BranchWriter => "branch_writer",
            Self::SameWriter => "same_writer",
            Self::Evicted => "evicted",
            Self::Diverged => "diverged",
            Self::Absent => "absent",
        }
    }
}

/// Parameters for admitting a request into a replica's workspace.
pub struct AdmitParams<'a> {
    pub domain: &'a CacheDomain,
    pub workspace: PoolId,
    pub dst_node: NodeId,
    pub keys: &'a [PageKey],
    pub max_use_pages: u32,
    pub need_boundary: &'a [KindId],
    pub total_pages: u32,
    pub private_slots: &'a [(KindId, u32)],
    pub snapshots: Option<BoundaryGrant>,
    pub accounted_pages: u32,
}

/// Admitted lease and planned cross-node/local KV copies.
#[derive(Debug, Clone)]
pub struct AdmitResult {
    pub lease: LeaseId,
    pub matched_pages: u32,
    pub page_tables: Vec<(KindId, Vec<SlotRef>)>,
    pub boundary_slots: Vec<(KindId, SlotRef)>,
    pub private_slots: Vec<(KindId, SlotRef)>,
    pub owned_loads: Vec<SlotCopy>,
    /// Optional host frontier snapshot and partial-page tail/fork copies.
    /// Kept separate from mandatory full-page `owned_loads` so an optional load
    /// failure can fence, discard partial writes, and replan cleanly from `R`.
    pub optional_frontier_loads: Vec<SlotCopy>,
    pub optional_frontier_tier: Option<pages::FrontierTier>,
    pub shared_tickets: Vec<TicketId>,
    pub load_ticket: Option<TicketId>,
    pub physical_hit_pages: u32,
}

/// Reclaim request issued by `CachePolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReclaimPlan {
    pub pool: PoolId,
    pub kind: KindId,
    pub target_free: u32,
    pub max_nodes: u32,
}

/// Grouped eviction migration batch produced by `ClusterCache::reclaim`.
/// Executed on `exec_node` (the source node: Source-Push via local D2H or one-sided RDMA WRITE).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MigrationBatch {
    pub ticket: TicketId,
    pub exec_node: NodeId,
    pub copies: Vec<SlotCopy>,
}

/// Full outcome of one `ClusterCache::reclaim` pass, including any downstream pool blocking eviction.
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReclaimOutcome {
    #[serde(with = "ProgressImage")]
    pub progress: ReclaimProgress,
    pub nodes_scanned: u32,
    pub downstream_nodes: u32,
    pub pages_removed: u32,
    pub pressure_pages_removed: u32,
    pub moves: u32,
    pub tickets: u32,
    pub blocked_kind: Option<KindId>,
    pub blocked_bytes: Option<u64>,
    pub batches: Vec<MigrationBatch>,
    pub freed: u32,
    pub blocked: Option<PoolId>,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "ReclaimProgress")]
enum ProgressImage {
    Ready,
    Pending,
    Blocked,
    Yield,
    NoCandidate,
    Impossible,
}

impl ReclaimOutcome {
    pub fn blocked_pool(&self) -> Option<PoolId> {
        self.blocked
    }

    pub fn made_progress(&self) -> bool {
        self.progress == ReclaimProgress::Ready
            || self.freed > 0
            || self.moves > 0
            || self.tickets > 0
    }
}

/// Full outcome of one incremental `ClusterCache::evacuate_region` step.
#[derive(Debug, Default)]
pub struct EvacuateOutcome {
    pub waiting_bytes: Option<u64>,
    pub already_present: u32,
    pub blocked_kind: Option<KindId>,
    pub blocked_bytes: Option<u64>,
    pub next_cursor: u32,
    pub done_pass: bool,
    pub dropped_dedup: u32,
    pub skipped_pinned: u32,
    pub skipped_evacuating: u32,
    pub skipped_unsupported: u32,
    pub blocked: Option<PoolId>,
    pub batches: Vec<MigrationBatch>,
}

/// Errors from global cache directory operations.
#[derive(Debug, thiserror::Error)]
pub enum ClusterCacheError {
    #[error("unknown cache domain")]
    UnknownDomain,
    #[error(
        "workspace exhausted: pool {pool:?}, kind {kind:?} (need {requested}, avail {available})"
    )]
    Exhausted {
        pool: PoolId,
        kind: KindId,
        requested: u32,
        available: u32,
    },
    #[error("unknown lease {0:?}")]
    UnknownLease(LeaseId),
    #[error("unknown pin {0:?}")]
    UnknownPin(PinId),
    #[error("unknown ticket {0:?}")]
    UnknownTicket(TicketId),
    #[error("cache broken")]
    Broken,
    #[error("prefix not cached")]
    NotCached,
    #[error("cache error: {0}")]
    Other(String),
}

impl From<pages::ConfigError> for ClusterCacheError {
    fn from(e: pages::ConfigError) -> Self {
        Self::Other(e.to_string())
    }
}

impl From<pages::Error> for ClusterCacheError {
    fn from(e: pages::Error) -> Self {
        match e {
            pages::Error::Broken => Self::Broken,
            pages::Error::NotCached => Self::NotCached,
            pages::Error::Exhausted {
                pool,
                kind,
                requested,
                available,
            } => Self::Exhausted {
                pool: PoolId(pool.0),
                kind: KindId(kind.0),
                requested,
                available,
            },
            other => Self::Other(other.to_string()),
        }
    }
}

#[derive(Default)]
pub(crate) struct RegionLoss {
    pub copies_lost: u64,
    pub pages_removed: u64,
    pub leases_broken: u64,
}

pub(crate) struct MoveCompletion {
    pub pool: PoolId,
    pub committed: bool,
    pub reclaim: bool,
    pub transport_ok: bool,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct MigrationBarrier {
    /// Zero for administrative migrations.
    reclaim_moves: u32,
    native_ticket: pages::Ticket,
    src_pool: PoolId,
    remaining: u32,
    all_ok: bool,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct RouterFrontierPool {
    pub(crate) tier: pages::FrontierTier,
    pub(crate) node: NodeId,
    pub(crate) group_bytes: u64,
    pub(crate) actual_bytes: u64,
    pub(crate) groups: u32,
    pub(crate) snapshot_regions: Vec<(KindId, RegionId)>,
    pub(crate) tail_regions: Vec<(KindId, RegionId)>,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct FrontierLeaseRead {
    pub(crate) read_pin: pages::FrontierReadPin,
    pub(crate) fork_page_pin: Option<pages::PinId>,
    pub(crate) tier: pages::FrontierTier,
    pub(crate) plan: keel_scheduling::kv::RestorePlan,
    pub(crate) matched_pages: u32,
    pub(crate) reported: bool,
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
struct PrefixWriter {
    request: ReqId,
    lease: LeaseId,
    last: PageKey,
}

// Queue caches are process-local. A replacement or imported domain must
// never alias a live token even when its page count and mutation history match.
fn next_prefix_generation() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct DomainCache {
    #[serde(skip, default = "next_prefix_generation")]
    prefix_generation: u64,
    // Native IDs are dense and append-only within one directory. A retired
    // slot can outlive its transport mapping, so leave a hole until reset.
    regions: RegionMap,
    checkpoint_grants: u64,
    #[serde(with = "migration::arenas")]
    arenas: Vec<Option<ArenaConfig>>,
    #[serde(with = "migration::metadata")]
    contracts: Vec<keel_engine_protocol::Capabilities>,
    /// Persistent copies may outlive the last publisher of a domain.
    #[serde(with = "migration::metadata")]
    identity: Option<Box<keel_engine_protocol::ModelIdentity>>,
    #[serde(with = "migration::ordered")]
    sessions: HashMap<LeaseId, checkpoint::Session>,
    #[serde(with = "migration::ordered")]
    frontier_pools: HashMap<pages::FrontierPoolId, RouterFrontierPool>,
    #[serde(with = "migration::ordered")]
    frontier_reads: HashMap<LeaseId, FrontierLeaseRead>,
    #[serde(with = "migration::ordered")]
    frontier_writers: HashMap<LeaseId, Vec<(pages::FrontierReservation, bool)>>,
    frontier_admissions_enabled: bool,
    frontier_obs: keel_scheduling::metrics::FrontierObservabilityMetrics,
    domain: CacheDomain,
    #[serde(skip, default = "migration::unbound_directory")]
    dir: pages::Directory,
    pool_classes: Vec<pages::PoolClass>,
    #[serde(with = "migration::ordered")]
    pool_regions: HashMap<PoolId, Vec<(KindId, RegionId)>>,
    #[serde(with = "migration::ordered")]
    reclaim: HashMap<PoolId, ReclaimStats>,
    // Releasing the last reader can make a victim eligible without changing free slots.
    #[serde(with = "migration::ordered")]
    releases: HashMap<pages::PoolId, u64>,
    directory_epoch: u64,
    #[serde(skip)]
    pending_loads: HashMap<pages::Ticket, TicketId>,
    #[serde(with = "migration::ordered")]
    load_tickets: HashMap<TicketId, pages::Ticket>,
    #[serde(with = "migration::ordered")]
    move_barriers: HashMap<u64, MigrationBarrier>,
    #[serde(with = "migration::ordered")]
    sub_ticket_to_barrier: HashMap<TicketId, (u64, NodeId)>,
    #[serde(with = "migration::ordered")]
    leases: HashMap<LeaseId, pages::LeaseId>,
    #[serde(with = "migration::ordered")]
    lease_prompt_full_pages: HashMap<LeaseId, u32>,
    /// A single outstanding page per writer. The lease still owns all data.
    #[serde(with = "migration::ordered")]
    writers: HashMap<PageKey, PrefixWriter>,
    #[serde(skip)]
    writing: HashMap<LeaseId, PageKey>,
    #[serde(with = "migration::ordered")]
    hybrid_keys: HashMap<LeaseId, Vec<PageKey>>,
    #[serde(with = "migration::heads")]
    prefill_heads: HashSet<LeaseId>,
    #[serde(with = "migration::ordered")]
    pins: HashMap<PinId, pages::PinId>,
}

impl DomainCache {
    fn finish_writer(&mut self, lease: LeaseId) {
        if let Some(key) = self.writing.remove(&lease) {
            self.writers.remove(&key);
            self.hybrid_keys.remove(&lease);
        }
    }
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct RegionMap(Vec<Option<RegionId>>);

impl RegionMap {
    fn get(&self, id: pages::RegionId) -> Option<RegionId> {
        self.0.get(id.0 as usize).copied().flatten()
    }

    fn set(&mut self, id: pages::RegionId, global: RegionId) {
        let i = id.0 as usize;
        if i >= self.0.len() {
            self.0.resize(i + 1, None);
        }
        self.0[i] = Some(global);
    }

    fn remove(&mut self, id: pages::RegionId) {
        if let Some(slot) = self.0.get_mut(id.0 as usize) {
            *slot = None;
        }
    }

    fn reachable(
        &self,
        cluster: &ClusterState,
        src: pages::RegionId,
        dst: pages::RegionId,
    ) -> bool {
        self.get(src)
            .zip(self.get(dst))
            .is_some_and(|(a, b)| cluster.can_transfer(a, b))
    }
}

impl DomainCache {
    fn slot(&self, s: pages::SlotId) -> Option<SlotRef> {
        Some(SlotRef {
            region: self.regions.get(s.region())?,
            index: s.index(),
            span: self.dir.span(s),
        })
    }

    fn copy(
        &self,
        cluster: &ClusterState,
        kind: KindId,
        anchor: LogicalAnchor,
        src: pages::SlotId,
        dst: pages::SlotId,
    ) -> Option<SlotCopy> {
        let src = self.slot(src)?;
        let dst = self.slot(dst)?;
        let src_node = cluster.transfer_source(src.region, dst.region)?.node;
        Some(SlotCopy {
            kind,
            anchor,
            src_node,
            src,
            dst,
        })
    }

    fn page_copy(&self, cluster: &ClusterState, m: &pages::Move) -> Option<SlotCopy> {
        self.copy(
            cluster,
            KindId(m.kind.0),
            LogicalAnchor::Page { index: m.page },
            m.src,
            m.dst,
        )
    }
}

/// Cluster-wide KV directory managing all domains, pooled Host/Storage KV, and GPU workspaces.
pub struct ClusterCache {
    pub(crate) extent_bases: HashMap<RegionId, u32>,
    eviction: Option<EvictionFactory>,
    // Domain indices remain stable even when the directory inside is rebuilt.
    domains: Vec<DomainCache>,
    domain_index: HashMap<CacheDomain, usize>,
    lease_to_domain: HashMap<LeaseId, usize>,
    pin_to_domain: HashMap<PinId, usize>,
    ticket_to_domain: HashMap<TicketId, usize>,
    frontier_moves: HashMap<TicketId, (usize, NodeId, pages::FrontierMoveId)>,
    global_to_native_region: HashMap<RegionId, (usize, pages::RegionId)>,
    global_to_native_pool: HashMap<PoolId, (usize, pages::PoolId)>,
    native_to_global_pool: HashMap<(usize, pages::PoolId), PoolId>,
    next_region_id: u32,
    next_pool_id: u32,
    next_id: u64,
    min_frontier_branch_tokens: u32,
}

impl Default for ClusterCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ClusterCache {
    pub fn new() -> Self {
        Self {
            eviction: None,
            extent_bases: HashMap::new(),
            domains: Vec::new(),
            domain_index: HashMap::new(),
            lease_to_domain: HashMap::new(),
            pin_to_domain: HashMap::new(),
            ticket_to_domain: HashMap::new(),
            frontier_moves: HashMap::new(),
            global_to_native_region: HashMap::new(),
            global_to_native_pool: HashMap::new(),
            native_to_global_pool: HashMap::new(),
            next_region_id: 1,
            next_pool_id: 1,
            next_id: 1,
            min_frontier_branch_tokens: 0,
        }
    }

    /// Install the same factory for existing and future domains.
    pub fn set_eviction_factory(&mut self, factory: Option<EvictionFactory>) {
        match (&self.eviction, &factory) {
            (None, None) => return,
            (Some(a), Some(b)) if std::sync::Arc::ptr_eq(&a.0, &b.0) => return,
            _ => {}
        }
        for dom in &mut self.domains {
            dom.dir
                .set_eviction_policy(factory.as_ref().map(|f| (f.0)(&dom.domain)));
        }
        self.eviction = factory;
    }

    pub fn set_min_frontier_branch_tokens(&mut self, tokens: u32) {
        self.min_frontier_branch_tokens = tokens;
    }

    pub fn min_frontier_branch_tokens(&self) -> u32 {
        self.min_frontier_branch_tokens
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn alloc_region_id(&mut self) -> RegionId {
        let id = RegionId(self.next_region_id);
        self.next_region_id = self
            .next_region_id
            .checked_add(1)
            .expect("region id overflow");
        id
    }

    fn alloc_pool_id(&mut self) -> PoolId {
        let id = PoolId(self.next_pool_id);
        self.next_pool_id = self.next_pool_id.checked_add(1).expect("pool id overflow");
        id
    }

    fn register_region_mapping(&mut self, dom_idx: usize, native: pages::RegionId) -> RegionId {
        let global = self.alloc_region_id();
        self.global_to_native_region
            .insert(global, (dom_idx, native));
        self.domains[dom_idx].regions.set(native, global);
        global
    }

    fn register_pool_mapping(&mut self, dom_idx: usize, native: pages::PoolId) -> PoolId {
        let global = self.alloc_pool_id();
        self.global_to_native_pool.insert(global, (dom_idx, native));
        self.native_to_global_pool.insert((dom_idx, native), global);
        global
    }

    fn resolve_native_region(
        &self,
        dom_idx: usize,
        region: RegionId,
    ) -> Result<pages::RegionId, ClusterCacheError> {
        match self.global_to_native_region.get(&region) {
            Some(&(d, native)) if d == dom_idx => Ok(native),
            Some(_) => Err(ClusterCacheError::Other(format!(
                "region {region:?} belongs to a different cache domain"
            ))),
            None => Err(ClusterCacheError::Other(format!(
                "unknown region {region:?}"
            ))),
        }
    }

    fn resolve_native_pool(
        &self,
        dom_idx: usize,
        pool: PoolId,
    ) -> Result<pages::PoolId, ClusterCacheError> {
        match self.global_to_native_pool.get(&pool) {
            Some(&(d, native)) if d == dom_idx => Ok(native),
            Some(_) => Err(ClusterCacheError::Other(format!(
                "pool {pool:?} belongs to a different cache domain"
            ))),
            None => Err(ClusterCacheError::Other(format!("unknown pool {pool:?}"))),
        }
    }

    fn map_pages_err(
        native_to_global_pool: &HashMap<(usize, pages::PoolId), PoolId>,
        dom_idx: usize,
        e: pages::Error,
    ) -> ClusterCacheError {
        match e {
            pages::Error::Broken => ClusterCacheError::Broken,
            pages::Error::NotCached => ClusterCacheError::NotCached,
            pages::Error::Exhausted {
                pool,
                kind,
                requested,
                available,
            } => {
                let global_pool = native_to_global_pool
                    .get(&(dom_idx, pool))
                    .copied()
                    .unwrap_or(PoolId(pool.0));
                ClusterCacheError::Exhausted {
                    pool: global_pool,
                    kind: KindId(kind.0),
                    requested,
                    available,
                }
            }
            other => ClusterCacheError::Other(other.to_string()),
        }
    }

    fn empty_directory(
        domain: &CacheDomain,
        factory: Option<&EvictionFactory>,
    ) -> pages::Directory {
        let kinds: Vec<pages::Coverage> = domain
            .kinds
            .iter()
            .map(|(_, cov)| match cov {
                Coverage::EveryPage => pages::Coverage::EveryPage,
                Coverage::Boundary => pages::Coverage::Boundary,
                Coverage::Handoff => pages::Coverage::Request,
            })
            .collect();
        let mut dir = pages::Directory::new(&kinds);
        dir.set_eviction_policy(factory.map(|f| (f.0)(domain)));
        dir
    }

    fn ensure_domain(&mut self, domain: &CacheDomain) -> usize {
        if let Some(&idx) = self.domain_index.get(domain) {
            return idx;
        }
        let idx = self.domains.len();
        self.domains.push(DomainCache {
            regions: RegionMap::default(),
            checkpoint_grants: 0,
            arenas: Vec::new(),
            contracts: Vec::new(),
            identity: None,
            sessions: HashMap::new(),
            frontier_pools: HashMap::new(),
            frontier_reads: HashMap::new(),
            frontier_writers: HashMap::new(),
            frontier_admissions_enabled: true,
            frontier_obs: Default::default(),
            domain: domain.clone(),
            dir: Self::empty_directory(domain, self.eviction.as_ref()),
            pool_classes: Vec::new(),
            pool_regions: HashMap::new(),
            reclaim: HashMap::new(),
            releases: HashMap::new(),
            prefix_generation: next_prefix_generation(),
            directory_epoch: 0,
            pending_loads: HashMap::new(),
            load_tickets: HashMap::new(),
            move_barriers: HashMap::new(),
            sub_ticket_to_barrier: HashMap::new(),
            leases: HashMap::new(),
            lease_prompt_full_pages: HashMap::new(),
            writers: HashMap::new(),
            writing: HashMap::new(),
            hybrid_keys: HashMap::new(),
            prefill_heads: HashSet::new(),
            pins: HashMap::new(),
        });
        self.domain_index.insert(domain.clone(), idx);
        idx
    }

    /// Registers a persistent pooled Host KV pool (LocalWarm or ClusterCold) and optionally
    /// chains its eviction target to `next_pool`.
    pub fn add_host_pool(
        &mut self,
        domain: &CacheDomain,
        slots_per_kind: &[(KindId, u32)],
        next_pool: Option<PoolId>,
    ) -> Result<(PoolId, Vec<(KindId, RegionId)>), ClusterCacheError> {
        let dom_idx = self.ensure_domain(domain);
        let native_next = match next_pool {
            Some(p) => Some(self.resolve_native_pool(dom_idx, p)?),
            None => None,
        };
        let mut native_regions = Vec::with_capacity(slots_per_kind.len());
        let mut quotas = Vec::with_capacity(slots_per_kind.len());
        {
            let dom = &mut self.domains[dom_idx];
            for &(kind, slots) in slots_per_kind {
                let rid = dom.add_region(kind, slots, false)?;
                native_regions.push((kind, rid));
                quotas.push((rid, slots));
            }
        }
        let native_pool = self.domains[dom_idx].dir.add_pool(&pages::PoolSpec {
            class: pages::PoolClass::Persistent,
            quotas: &quotas,
            next: native_next,
        })?;
        self.domains[dom_idx]
            .pool_classes
            .push(pages::PoolClass::Persistent);
        let mut regions = Vec::with_capacity(native_regions.len());
        for (kind, native_rid) in native_regions {
            let rid = self.register_region_mapping(dom_idx, native_rid);
            regions.push((kind, rid));
        }
        let pool_id = self.register_pool_mapping(dom_idx, native_pool);
        self.domains[dom_idx]
            .pool_regions
            .insert(pool_id, regions.clone());
        Ok((pool_id, regions))
    }

    /// Registers a standalone region outside any LRU pool (e.g. for `HostHandoffStaging` or
    /// prior to constructing a multi-node `ClusterCold` persistent pool).
    pub fn add_staging_region(
        &mut self,
        domain: &CacheDomain,
        kind: KindId,
        slots: u32,
    ) -> Result<RegionId, ClusterCacheError> {
        let dom_idx = self.ensure_domain(domain);
        let native_rid = self.domains[dom_idx].add_region(kind, slots, false)?;
        let region_id = self.register_region_mapping(dom_idx, native_rid);
        Ok(region_id)
    }

    /// Creates a persistent Host KV pool spanning pre-registered regions (potentially across
    /// multiple nodes for a cluster-wide `ClusterCold` pool).
    pub fn add_persistent_pool_from_regions(
        &mut self,
        domain: &CacheDomain,
        quotas: &[(KindId, RegionId, u32)],
        next_pool: Option<PoolId>,
    ) -> Result<PoolId, ClusterCacheError> {
        let dom_idx = self.ensure_domain(domain);
        let native_next = match next_pool {
            Some(p) => Some(self.resolve_native_pool(dom_idx, p)?),
            None => None,
        };
        let mut dir_quotas = Vec::with_capacity(quotas.len());
        for &(_, r, q) in quotas {
            let native_r = self.resolve_native_region(dom_idx, r)?;
            dir_quotas.push((native_r, q));
        }
        let native_pool = self.domains[dom_idx].dir.add_pool(&pages::PoolSpec {
            class: pages::PoolClass::Persistent,
            quotas: &dir_quotas,
            next: native_next,
        })?;
        self.domains[dom_idx]
            .pool_classes
            .push(pages::PoolClass::Persistent);
        let pool_id = self.register_pool_mapping(dom_idx, native_pool);
        let regions: Vec<(KindId, RegionId)> = quotas.iter().map(|&(k, r, _)| (k, r)).collect();
        self.domains[dom_idx].pool_regions.insert(pool_id, regions);
        Ok(pool_id)
    }

    /// Dynamically updates the downstream eviction target of `pool` within the same `CacheDomain`.
    pub fn set_pool_next(
        &mut self,
        pool: PoolId,
        next: Option<PoolId>,
    ) -> Result<(), ClusterCacheError> {
        let &(dom_idx, native_pool) = self
            .global_to_native_pool
            .get(&pool)
            .ok_or_else(|| ClusterCacheError::Other(format!("unknown pool {pool:?}")))?;
        let native_next = match next {
            Some(n) => Some(self.resolve_native_pool(dom_idx, n)?),
            None => None,
        };
        self.domains[dom_idx]
            .dir
            .set_pool_next(native_pool, native_next)?;
        self.domains[dom_idx].directory_epoch += 1;
        Ok(())
    }

    /// Marks or clears `draining` on a physical region. Draining regions remain readable for
    /// existing cached copies while excluding new allocations, fills, and eviction targets.
    pub fn set_region_draining(
        &mut self,
        region: RegionId,
        draining: bool,
    ) -> Result<(), ClusterCacheError> {
        let &(dom_idx, native_rid) = self
            .global_to_native_region
            .get(&region)
            .ok_or_else(|| ClusterCacheError::Other(format!("unknown region {region:?}")))?;
        self.domains[dom_idx]
            .dir
            .set_region_draining(native_rid, draining)?;
        Ok(())
    }

    pub(crate) fn cordon_region(&mut self, region: RegionId) {
        if let Some(&(i, r)) = self.global_to_native_region.get(&region) {
            self.domains[i]
                .dir
                .set_region_read_only(r)
                .expect("registered region");
        }
    }

    /// Returns whether `region` is currently cordoned from new writes.
    pub fn is_region_draining(&self, region: RegionId) -> bool {
        let Some(&(dom_idx, native_rid)) = self.global_to_native_region.get(&region) else {
            return false;
        };
        self.domains[dom_idx].dir.is_region_draining(native_rid)
    }

    /// Returns the `CacheDomain` owning `region`, if known.
    pub fn region_domain(&self, region: RegionId) -> Option<&CacheDomain> {
        let &(dom_idx, _) = self.global_to_native_region.get(&region)?;
        Some(&self.domains[dom_idx].domain)
    }

    /// Returns whether `region` is attached to any LRU pool (excluding standalone staging regions).
    pub fn region_in_any_pool(&self, region: RegionId) -> bool {
        let Some(&(dom_idx, _)) = self.global_to_native_region.get(&region) else {
            return false;
        };
        self.domains[dom_idx]
            .pool_regions
            .values()
            .any(|regs| regs.iter().any(|&(_, r)| r == region))
    }

    pub(crate) fn region_busy(&self, region: RegionId) -> bool {
        self.global_to_native_region
            .get(&region)
            .is_some_and(|&(i, r)| self.domains[i].dir.region_in_use(r))
    }

    pub(crate) fn region_occupancy(&self, region: RegionId, pool: PoolId) -> Option<(u32, u32)> {
        let &(idx, native) = self.global_to_native_region.get(&region)?;
        let native_pool = self.resolve_native_pool(idx, pool).ok()?;
        self.domains[idx].dir.region_occupancy(native, native_pool)
    }

    pub(crate) fn variable_region(&self, region: RegionId) -> bool {
        self.global_to_native_region
            .get(&region)
            .is_some_and(|&(idx, r)| self.domains[idx].dir.arena_stats(r).is_some())
    }

    pub(crate) fn region_used(&self, region: RegionId, pool: Option<PoolId>) -> u32 {
        let Some(&(idx, _)) = self.global_to_native_region.get(&region) else {
            return 0;
        };
        self.domains[idx]
            .pool_regions
            .keys()
            .filter(|p| pool.is_none_or(|id| **p == id))
            .filter_map(|&p| self.region_occupancy(region, p))
            .map(|(used, _)| used)
            .sum()
    }

    /// Examine the requested range after a migration barrier. A full target,
    /// a failed move, or a missing destination can leave the source populated.
    pub(crate) fn range_is_empty(&self, region: RegionId, start: u32, end: u32) -> bool {
        let Some(&(dom_idx, native)) = self.global_to_native_region.get(&region) else {
            return false;
        };
        let dir = &self.domains[dom_idx].dir;
        (start..end).all(|idx| {
            matches!(
                dir.slot_state(pages::SlotId::new(native, idx)),
                Some(pages::SlotState::Free)
            )
        })
    }

    /// Allocates fresh regions for `slots_per_kind` in `domain` and appends them to an existing
    /// shared persistent `pool_id` via `Directory::add_pool_region`.
    pub fn attach_regions_to_pool(
        &mut self,
        domain: &CacheDomain,
        pool_id: PoolId,
        slots_per_kind: &[(KindId, u32)],
    ) -> Result<Vec<(KindId, RegionId)>, ClusterCacheError> {
        let dom_idx = self.ensure_domain(domain);
        let native_pool = self.resolve_native_pool(dom_idx, pool_id)?;
        let mut native_regions = Vec::with_capacity(slots_per_kind.len());
        {
            let dom = &mut self.domains[dom_idx];
            for &(kind, slots) in slots_per_kind {
                let rid = dom.add_region(kind, slots, false)?;
                dom.dir.add_pool_region(native_pool, rid, slots)?;
                native_regions.push((kind, rid));
            }
        }
        let mut regions = Vec::with_capacity(native_regions.len());
        for (kind, native_rid) in native_regions {
            let rid = self.register_region_mapping(dom_idx, native_rid);
            regions.push((kind, rid));
        }
        self.domains[dom_idx]
            .pool_regions
            .entry(pool_id)
            .or_default()
            .extend(regions.iter().copied());
        Ok(regions)
    }

    /// Returns the downstream eviction target of `pool`, if any.
    pub fn pool_next(&self, pool: PoolId) -> Option<PoolId> {
        let &(dom_idx, native_pool) = self.global_to_native_pool.get(&pool)?;
        let native_next = self.domains[dom_idx].dir.pool_next(native_pool)?;
        self.native_to_global_pool
            .get(&(dom_idx, native_next))
            .copied()
    }

    /// Returns the total quota of `pool` across all kinds.
    pub fn pool_quota(&self, pool: PoolId) -> Option<u32> {
        let &(dom_idx, native_pool) = self.global_to_native_pool.get(&pool)?;
        Some(self.domains[dom_idx].dir.pool_stats(native_pool).quota)
    }

    /// Tags a region with its host so eviction keeps copies on that host
    /// when a destination there has room.
    pub(crate) fn set_region_locality(&mut self, region: RegionId, node: NodeId) {
        if let Some(&(dom_idx, native)) = self.global_to_native_region.get(&region) {
            let _ = self.domains[dom_idx]
                .dir
                .set_region_locality(native, Some(node.0));
        }
    }

    /// Returns the live quota of `kind` in `pool` (for per-kind cascading reclaim sizing).
    pub fn pool_kind_quota(&self, pool: PoolId, kind: KindId) -> Option<u32> {
        let &(dom_idx, native_pool) = self.global_to_native_pool.get(&pool)?;
        Some(
            self.domains[dom_idx]
                .dir
                .writable_capacity(native_pool, pages::KindId(kind.0)),
        )
    }

    /// Physical rows available to all requests in a workspace, in pages.
    /// A state-only workspace has no aggregate token-page constraint.
    pub fn workspace_page_budget(&self, replica: &crate::ReplicaState) -> u32 {
        if !replica.capabilities.has_page_cache() {
            return u32::MAX;
        }
        replica
            .domain
            .kinds_with(Coverage::EveryPage)
            .map(|kind| {
                self.pool_kind_quota(replica.workspace_pool, kind)
                    .unwrap_or(0)
            })
            .min()
            .unwrap_or(0)
    }

    /// Free physical slots already exclude all pins, handoffs and shared
    /// copies. Reserve only the outstanding growth of each active prompt.
    pub fn prefill_growth_debt(&self, replica: &crate::ReplicaState) -> u32 {
        if !replica.capabilities.has_page_cache() {
            return 0;
        }
        let pt = replica.domain.page_tokens.max(1);
        replica.prefill_work.iter().fold(0u32, |sum, (&lease, w)| {
            // The table includes writable, unsealed rows. A forecast without
            // a live lease cannot issue a growth request.
            let Some(held) = self.lease_capacity(lease) else {
                return sum;
            };
            sum.saturating_add(w.prompt.div_ceil(pt).saturating_sub(held))
        })
    }

    /// Workspace admission limit in logical prompt pages. A state-only model
    /// consumes one request allocation irrespective of prompt length.
    pub fn workspace_capacity(&self, replica: &crate::ReplicaState) -> u32 {
        let quota = |kind| {
            self.pool_kind_quota(replica.workspace_pool, kind)
                .unwrap_or(0)
        };
        let context = replica
            .capabilities
            .max_context_tokens()
            .div_ceil(replica.domain.page_tokens.max(1));
        if replica.capabilities.has_page_cache() {
            return self.workspace_page_budget(replica).min(context);
        }
        if replica
            .domain
            .kinds_with(Coverage::Handoff)
            .all(|k| quota(k) > 0)
        {
            context
        } else {
            0
        }
    }

    /// Minimum free page slots or, for state-only workspaces, request slots.
    pub fn pool_available_min(&self, pool: PoolId) -> Option<u32> {
        let &(dom_idx, native_pool) = self.global_to_native_pool.get(&pool)?;
        let dom = &self.domains[dom_idx];
        let required = if dom.domain.kinds_with(Coverage::EveryPage).next().is_some() {
            Coverage::EveryPage
        } else {
            Coverage::Handoff
        };
        dom.domain
            .kinds_with(required)
            .map(|k| dom.dir.available(native_pool, pages::KindId(k.0)))
            .min()
    }

    /// Available slots for one specific `(pool, kind)` pair.
    pub(crate) fn pool_kind_available(&self, pool: PoolId, kind: KindId) -> Option<u32> {
        let &(dom_idx, native_pool) = self.global_to_native_pool.get(&pool)?;
        Some(
            self.domains[dom_idx]
                .dir
                .available(native_pool, pages::KindId(kind.0)),
        )
    }

    /// Returns the minimum available private slots across all `Coverage::Handoff` kinds
    /// in `pool`, or `None` if the pool's domain has no `Coverage::Handoff` kinds.
    pub fn pool_handoff_available(&self, pool: PoolId) -> Option<u32> {
        let &(dom_idx, native_pool) = self.global_to_native_pool.get(&pool)?;
        let dom = &self.domains[dom_idx];
        dom.domain
            .kinds_with(Coverage::Handoff)
            .map(|k| dom.dir.available(native_pool, pages::KindId(k.0)))
            .min()
    }

    /// Admission can synchronously evict an idle checkpoint. Offer one
    /// tentative seat under pressure, then recheck actual quota and holes.
    pub(crate) fn handoff_capacity(&self, pool: PoolId) -> Option<u32> {
        let &(idx, native) = self.global_to_native_pool.get(&pool)?;
        let dom = &self.domains[idx];
        dom.domain
            .kinds_with(Coverage::Handoff)
            .map(|k| {
                let kind = pages::KindId(k.0);
                let free = dom.dir.available(native, kind);
                if free == 0 && dom.dir.has_idle_checkpoint(native, kind) {
                    1
                } else {
                    free
                }
            })
            .min()
    }

    /// Registers a Prefill or Decode replica's GPU workspace pool, optionally chained to a
    /// persistent Host KV pool for automatic multi-level eviction.
    pub fn add_workspace(
        &mut self,
        domain: &CacheDomain,
        slots_per_kind: &[u32],
        next_pool: Option<PoolId>,
    ) -> Result<(PoolId, Vec<RegionId>), ClusterCacheError> {
        let dom_idx = self.ensure_domain(domain);
        if slots_per_kind.len() != self.domains[dom_idx].domain.kinds.len() {
            return Err(ClusterCacheError::Other(
                "workspace kind count mismatch".into(),
            ));
        }
        let native_next = match next_pool {
            Some(p) => Some(self.resolve_native_pool(dom_idx, p)?),
            None => None,
        };
        let mut native_regions = Vec::with_capacity(slots_per_kind.len());
        let mut quotas = Vec::with_capacity(slots_per_kind.len());
        {
            let dom = &mut self.domains[dom_idx];
            for (i, &slots) in slots_per_kind.iter().enumerate() {
                let kind = KindId(i as u16);
                let rid = dom.add_region(kind, slots, true)?;
                native_regions.push((kind, rid));
                quotas.push((rid, slots));
            }
        }
        let native_pool = self.domains[dom_idx].dir.add_pool(&pages::PoolSpec {
            class: pages::PoolClass::Workspace,
            quotas: &quotas,
            next: native_next,
        })?;
        self.domains[dom_idx]
            .pool_classes
            .push(pages::PoolClass::Workspace);
        let mut regions = Vec::with_capacity(native_regions.len());
        let mut kind_regions = Vec::with_capacity(native_regions.len());
        for (kind, native_rid) in native_regions {
            let rid = self.register_region_mapping(dom_idx, native_rid);
            regions.push(rid);
            kind_regions.push((kind, rid));
        }
        let pool_id = self.register_pool_mapping(dom_idx, native_pool);
        self.domains[dom_idx]
            .pool_regions
            .insert(pool_id, kind_regions);
        Ok((pool_id, regions))
    }

    /// Read-only prefix query for routing decisions, optionally counting pages already present
    /// in a candidate workspace's regions.
    pub fn query_prefix(
        &self,
        domain: &CacheDomain,
        keys: &[PageKey],
        need_boundary: &[KindId],
        workspace_regions: Option<&[RegionId]>,
    ) -> PrefixQueryResult {
        let Some(&dom_idx) = self.domain_index.get(domain) else {
            return PrefixQueryResult::default();
        };
        let dom = &self.domains[dom_idx];
        let mut need = pages::KindSet::new();
        for &k in need_boundary {
            if !matches!(
                domain.kinds.get(usize::from(k.0)),
                Some((_, Coverage::Boundary))
            ) {
                return Default::default();
            }
            need.insert(pages::KindId(k.0));
        }
        let hit = dom.dir.query(keys, need);
        let mut local_pages = 0u32;
        if let Some(ws_regions) = workspace_regions
            && hit.usable > 0
        {
            let ws_set: HashSet<pages::RegionId> = ws_regions
                .iter()
                .filter_map(|r| {
                    self.global_to_native_region
                        .get(r)
                        .filter(|&&(d, _)| d == dom_idx)
                        .map(|&(_, nr)| nr)
                })
                .collect();
            let mut locs = pages::Locations::new();
            let listed = dom.dir.locate(keys, 0..hit.usable, &mut locs);
            for p in 0..listed as usize {
                if locs.page(p).iter().any(|s| ws_set.contains(&s.region())) {
                    local_pages += 1;
                }
            }
        }
        PrefixQueryResult {
            deepest_pages: hit.deepest,
            usable_pages: hit.usable,
            local_pages,
        }
    }

    /// Process-local domain identity and revision for physical prefix lookups.
    /// Does not cover frontier grants, pending fills or transfer reachability.
    pub fn mutation_epoch(&self, domain: &CacheDomain) -> Option<(u64, u64)> {
        let &d = self.domain_index.get(domain)?;
        let dom = &self.domains[d];
        Some((dom.prefix_generation, dom.dir.mutation_epoch()))
    }

    pub(crate) fn read_view(&self, domain: &CacheDomain) -> Option<DomainReadView<'_>> {
        self.domain_index.get(domain).map(|&d| self.domain_view(d))
    }

    fn domain_view(&self, d: usize) -> DomainReadView<'_> {
        let dom = &self.domains[d];
        DomainReadView {
            index: d,
            global_to_native_region: &self.global_to_native_region,
            epoch: (dom.prefix_generation, dom.dir.mutation_epoch()),
            domain: &dom.domain,
            dir: dom.dir.read_view(),
            regions: &dom.regions,
            pool_regions: &dom.pool_regions,
        }
    }

    /// Intersect certified per-kind paths, then check the remaining pages
    /// exactly. Owner migration and reader retirement can leave local holes
    /// even though global directory membership is prefix closed.
    pub fn workspace_prefixes(
        &self,
        keys: &[PageKey],
        candidates: &[&crate::ReplicaState],
    ) -> Vec<(crate::ReplicaId, u32)> {
        self.workspace_counts(keys, candidates, false)
    }

    /// Router jobs carry the same chained hashes used for Directory::query.
    pub(crate) fn workspace_chain_prefixes(
        &self,
        keys: &[PageKey],
        candidates: &[&crate::ReplicaState],
    ) -> Vec<(crate::ReplicaId, u32)> {
        self.workspace_counts(keys, candidates, true)
    }

    fn workspace_counts(
        &self,
        keys: &[PageKey],
        candidates: &[&crate::ReplicaState],
        chained: bool,
    ) -> Vec<(crate::ReplicaId, u32)> {
        if let Some(first) = candidates.first()
            && candidates.iter().all(|rep| rep.domain == first.domain)
            && let Some(&d) = self.domain_index.get(&first.domain)
        {
            let pairs: Vec<(crate::ReplicaId, PoolId)> = candidates
                .iter()
                .map(|rep| (rep.id, rep.workspace_pool))
                .collect();
            return self.domain_prefixes_slice(d, keys, &pairs, chained);
        }
        candidates
            .iter()
            .map(|rep| {
                let pages = self.workspace_prefix(&rep.domain, rep.workspace_pool, keys, chained);
                (rep.id, pages)
            })
            .collect()
    }

    #[cfg(test)]
    fn domain_prefixes(
        &self,
        d: usize,
        keys: &[PageKey],
        candidates: impl ExactSizeIterator<Item = (crate::ReplicaId, PoolId)>,
        chained: bool,
    ) -> Vec<(crate::ReplicaId, u32)> {
        let pairs: Vec<_> = candidates.collect();
        self.domain_prefixes_slice(d, keys, &pairs, chained)
    }

    fn domain_prefixes_slice(
        &self,
        d: usize,
        keys: &[PageKey],
        candidates: &[(crate::ReplicaId, PoolId)],
        chained: bool,
    ) -> Vec<(crate::ReplicaId, u32)> {
        self.domain_view(d)
            .domain_prefixes(keys, candidates, chained)
    }

    fn workspace_prefix(
        &self,
        domain: &CacheDomain,
        pool: PoolId,
        keys: &[PageKey],
        chained: bool,
    ) -> u32 {
        let Some(&d) = self.domain_index.get(domain) else {
            return 0;
        };
        let out = self.domain_prefixes_slice(d, keys, &[(crate::ReplicaId(0), pool)], chained);
        out.first().map_or(0, |&(_, pages)| pages)
    }

    /// Bounded source hint for placement. Admission still resolves every page and kind.
    pub fn has_node_copy(
        &self,
        cluster: &ClusterState,
        rep: &crate::ReplicaState,
        key: PageKey,
    ) -> bool {
        let Some(&idx) = self.domain_index.get(&rep.domain) else {
            return false;
        };
        let dom = &self.domains[idx];
        let Some(dst) = dom.pool_regions.get(&rep.workspace_pool) else {
            return false;
        };
        let required_mask = rep
            .domain
            .kinds_with(Coverage::EveryPage)
            .fold(0u64, |mask, k| mask | (1 << k.0));
        let mut matched = 0u64;
        let present = dom.dir.read_view().visit_page_regions(key, |native| {
            if matched == required_mask {
                return;
            }
            let Some(src) = dom.regions.get(native) else {
                return;
            };
            let Some(meta) = cluster.region(src).filter(|r| r.node == rep.node_id) else {
                return;
            };
            let kind = meta.kind;
            if kind.0 < 64
                && (required_mask & !matched) & (1 << kind.0) != 0
                && let Some(&(_, target)) = dst.iter().find(|&&(k, _)| k == kind)
                && cluster.can_transfer(src, target)
            {
                matched |= 1 << kind.0;
            }
        });
        present && matched == required_mask
    }

    /// Planning hint for short prefixes. Pending copies must still be
    /// fenced via the shared tickets returned by admission.
    pub fn prefix_loading(&self, workspace: PoolId, keys: &[PageKey]) -> bool {
        keys.len() <= pages::Directory::HOT_PREFIX_PAGES
            && self
                .global_to_native_pool
                .get(&workspace)
                .is_some_and(|&(idx, pool)| self.domains[idx].dir.prefix_loading(pool, keys))
    }

    /// Computes `(usable_pages, local_l1_contiguous_pages)` for `keys[..max_use_pages]` against
    /// `workspace`. `local_l1_contiguous_pages` is the longest contiguous prefix starting at
    /// page 0 whose `EveryPage` kinds are all already resident in `workspace`.
    pub fn prefix_local_contiguous(
        &self,
        domain: &CacheDomain,
        workspace: PoolId,
        keys: &[PageKey],
        max_use_pages: u32,
        need_boundary: &[KindId],
    ) -> (u32, u32) {
        // Arbitrary public slices can diverge and then rejoin a live chain.
        // Validate the parent links before using the prefix-closed lookup.
        let Some(&d) = self.domain_index.get(domain) else {
            return (0, 0);
        };
        let mut parent = None;
        let mut verified = 0;
        for &key in keys.iter().take(max_use_pages as usize) {
            if self.domains[d].dir.page_parent(key) != Some(parent) {
                break;
            }
            parent = Some(key);
            verified += 1;
        }
        self.chain_local_contiguous(domain, workspace, keys, verified, need_boundary)
    }

    pub(crate) fn chain_local_contiguous(
        &self,
        domain: &CacheDomain,
        workspace: PoolId,
        keys: &[PageKey],
        max_use_pages: u32,
        need_boundary: &[KindId],
    ) -> (u32, u32) {
        let Some(&dom_idx) = self.domain_index.get(domain) else {
            return (0, 0);
        };
        let dom = &self.domains[dom_idx];
        let mut need = pages::KindSet::new();
        for &k in need_boundary {
            if !matches!(
                domain.kinds.get(usize::from(k.0)),
                Some((_, Coverage::Boundary))
            ) {
                return Default::default();
            }
            need.insert(pages::KindId(k.0));
        }
        let max_len = keys.len().min(max_use_pages as usize);
        if max_len == 0 {
            return (0, 0);
        }
        let pkeys = &keys[..max_len];
        let usable = dom.dir.query(pkeys, need).usable;
        if usable == 0 {
            return (0, 0);
        }
        (
            usable,
            self.workspace_prefix(domain, workspace, &pkeys[..usable as usize], true),
        )
    }

    /// Pins the cached prefix `keys[..depth]` against eviction without allocating workspace slots.
    pub fn pin_prefix(
        &mut self,
        domain: &CacheDomain,
        keys: &[PageKey],
        depth: u32,
    ) -> Result<PinId, ClusterCacheError> {
        let Some(&dom_idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        let native_pin = self.domains[dom_idx].dir.pin_prefix(keys, depth)?;
        let pin_id = PinId(self.alloc_id());
        self.domains[dom_idx].pins.insert(pin_id, native_pin);
        self.pin_to_domain.insert(pin_id, dom_idx);
        Ok(pin_id)
    }

    /// Releases a prefix pin issued by [`Self::pin_prefix`].
    pub fn unpin_prefix(&mut self, pin: PinId) -> Result<(), ClusterCacheError> {
        let Some(dom_idx) = self.pin_to_domain.remove(&pin) else {
            return Err(ClusterCacheError::UnknownPin(pin));
        };
        let native = self.domains[dom_idx]
            .pins
            .remove(&pin)
            .ok_or(ClusterCacheError::UnknownPin(pin))?;
        self.domains[dom_idx].dir.unpin_prefix(native)?;
        self.domains[dom_idx].directory_epoch += 1;
        Ok(())
    }

    /// Reuse the cluster availability scan across an immutable placement round.
    pub fn prefix_routes<'a>(&'a self, cluster: &'a ClusterState) -> PrefixRoutes<'a> {
        PrefixRoutes::new(self, cluster)
    }

    /// A hit in a shared domain can have no source in the right direction.
    /// Only the nonuniform path needs an extra scan before reserving fills.
    pub fn reachable_prefix(
        &self,
        cluster: &ClusterState,
        domain: &CacheDomain,
        workspace: PoolId,
        keys: &[PageKey],
        need: &[KindId],
        hit: u32,
    ) -> u32 {
        self.prefix_routes(cluster)
            .reachable_prefix(domain, workspace, keys, need, hit)
    }

    /// Atomically admits a request into `params.workspace`, planning local/RDMA prefix copies
    /// using the caller's `select_source` callback.
    pub fn admit(
        &mut self,
        cluster: &ClusterState,
        params: &AdmitParams<'_>,
        mut select_source: impl FnMut(NodeId, &[SlotLocation]) -> Option<SlotRef>,
    ) -> Result<AdmitResult, ClusterCacheError> {
        let Some(&dom_idx) = self.domain_index.get(params.domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        let native_workspace = self.resolve_native_pool(dom_idx, params.workspace)?;
        let lease_id = LeaseId(self.alloc_id());
        let candidate_ticket_id = TicketId(self.alloc_id());

        let mut need = pages::KindSet::new();
        for &k in params.need_boundary {
            if !matches!(
                params.domain.kinds.get(usize::from(k.0)),
                Some((_, Coverage::Boundary))
            ) {
                return Err(ClusterCacheError::Other(
                    "invalid required boundary kind".into(),
                ));
            }
            need.insert(pages::KindId(k.0));
        }
        let pkeys = params.keys;
        let max_len = pkeys.len().min(params.max_use_pages as usize);
        let hit = self.domains[dom_idx]
            .dir
            .query(&pkeys[..max_len], need)
            .usable;
        let used = self.reachable_prefix(
            cluster,
            params.domain,
            params.workspace,
            pkeys,
            params.need_boundary,
            hit,
        );
        let new_pages = params.total_pages.saturating_sub(used);
        let dom = &mut self.domains[dom_idx];
        let native_to_global_pool = &self.native_to_global_pool;

        let mut private: Vec<(pages::KindId, u32)> = params
            .private_slots
            .iter()
            .map(|&(k, n)| (pages::KindId(k.0), n))
            .collect();
        if let Some(snap) = params.snapshots {
            let count = snap.slots(used, used.saturating_add(new_pages));
            if count > 0 {
                for bk in dom.domain.kinds_with(Coverage::Boundary) {
                    private.push((pages::KindId(bk.0), count));
                }
            }
        }

        let native_lease = dom
            .dir
            .admit(&pages::Admit {
                keys: pkeys,
                use_pages: used,
                need,
                workspace: native_workspace,
                new_pages,
                private: &private,
                accounted: params.accounted_pages,
            })
            .map_err(|e| Self::map_pages_err(native_to_global_pool, dom_idx, e))?;

        let view = dom.dir.lease(native_lease).expect("fresh lease");
        let usage = view.usage();
        let native_ticket = view.ticket();

        // Resolve load sources for owned fills.
        let mut owned_loads = Vec::new();
        let mut shared_tickets = Vec::new();
        let mut owned_pages_iter = view
            .loads()
            .iter()
            .filter(|l| Some(l.ticket) == native_ticket)
            .map(|l| l.page);
        let first_owned = owned_pages_iter.next();
        let mut locations = pages::Locations::new();
        if let Some(first) = first_owned {
            let end = owned_pages_iter.next_back().unwrap_or(first) + 1;
            if dom.dir.locate(pkeys, first..end, &mut locations) != end - first {
                if let Some(t) = native_ticket {
                    let _ = dom.dir.finish(t, false);
                }
                let _ = dom.dir.release(native_lease);
                return Err(ClusterCacheError::NotCached);
            }
        }

        let mut candidates = Vec::new();
        let mut seen_shared = HashSet::new();
        // A workspace normally supplies one destination per kind. Cache
        // negative decisions too and verify the actual destination on reuse.
        let mut sources = if first_owned.is_some() {
            vec![None; dom.regions.0.len()]
        } else {
            Vec::new()
        };
        for load in view.loads() {
            if Some(load.ticket) == native_ticket {
                let Some(dst_rid) = dom.regions.get(load.dst.region()) else {
                    if let Some(t) = native_ticket {
                        let _ = dom.dir.finish(t, false);
                    }
                    let _ = dom.dir.release(native_lease);
                    return Err(ClusterCacheError::Broken);
                };
                candidates.clear();
                let first = first_owned.expect("owned load range");
                for &slot_id in locations.page((load.page - first) as usize) {
                    if dom.dir.region_kind(slot_id.region()) != Some(load.kind) {
                        continue;
                    }
                    let Some(rid) = dom.regions.get(slot_id.region()) else {
                        continue;
                    };
                    let source = &mut sources[slot_id.region().0 as usize];
                    let meta = match *source {
                        Some((dst, meta)) if dst == dst_rid => meta,
                        _ => {
                            let meta = cluster.transfer_source(rid, dst_rid);
                            *source = Some((dst_rid, meta));
                            meta
                        }
                    };
                    let Some(meta) = meta else {
                        continue;
                    };
                    candidates.push(SlotLocation {
                        slot: SlotRef {
                            span: dom.dir.span(slot_id),
                            region: rid,
                            index: slot_id.index(),
                        },
                        node: meta.node,
                        tier: meta.tier,
                        same_node_as_dst: meta.node == params.dst_node,
                    });
                }
                let Some(chosen) = select_source(params.dst_node, &candidates)
                    .and_then(|s| candidates.iter().find(|c| c.slot == s))
                else {
                    if let Some(t) = native_ticket {
                        let _ = dom.dir.finish(t, false);
                    }
                    let _ = dom.dir.release(native_lease);
                    return Err(ClusterCacheError::NotCached);
                };
                owned_loads.push(SlotCopy {
                    anchor: LogicalAnchor::Page { index: load.page },
                    kind: KindId(load.kind.0),
                    src_node: chosen.node,
                    src: chosen.slot,
                    dst: SlotRef {
                        span: dom.dir.span(load.dst),
                        region: dst_rid,
                        index: load.dst.index(),
                    },
                });
            } else if let Some(&tid) = dom.pending_loads.get(&load.ticket)
                && seen_shared.insert(tid)
            {
                shared_tickets.push(tid);
            }
        }

        let mut page_tables = Vec::new();
        for kind in dom.domain.kinds_with(Coverage::EveryPage) {
            // The lease allocates one table for every EveryPage kind.
            let table = view.table(pages::KindId(kind.0)).expect("EveryPage table");
            let mut tbl = Vec::with_capacity(table.len());
            for &s in table {
                let Some(slot) = dom.slot(s) else {
                    if let Some(t) = native_ticket {
                        let _ = dom.dir.finish(t, false);
                    }
                    let _ = dom.dir.release(native_lease);
                    return Err(ClusterCacheError::Broken);
                };
                tbl.push(slot);
            }
            page_tables.push((kind, tbl));
        }

        let mut boundary_slots = Vec::new();
        for &(k, s) in view.boundary() {
            let Some(region) = dom.regions.get(s.region()) else {
                if let Some(t) = native_ticket {
                    let _ = dom.dir.finish(t, false);
                }
                let _ = dom.dir.release(native_lease);
                return Err(ClusterCacheError::Broken);
            };
            boundary_slots.push((
                KindId(k.0),
                SlotRef {
                    region,
                    index: s.index(),
                    span: dom.dir.span(s),
                },
            ));
        }

        let mut private_slots = Vec::with_capacity(view.private().len());
        for &s in view.private() {
            let Some((kind, slot)) = dom.dir.region_kind(s.region()).zip(dom.slot(s)) else {
                if let Some(t) = native_ticket {
                    let _ = dom.dir.finish(t, false);
                }
                let _ = dom.dir.release(native_lease);
                return Err(ClusterCacheError::Broken);
            };
            private_slots.push((KindId(kind.0), slot));
        }

        // Only the sources in the submitted plan can be read by DMA. An
        // unreachable backup may belong to a node waiting for quiescence.
        if let Some(ticket) = native_ticket
            && view.has_alternate_sources()
        {
            // bind_load_sources requires exactly one distinct source per fill.
            let selected = owned_loads.iter().filter_map(|copy| {
                let &(idx, native) = self.global_to_native_region.get(&copy.src.region)?;
                (idx == dom_idx).then(|| pages::SlotId::new(native, copy.src.index))
            });
            if let Err(err) = dom.dir.bind_load_sources(ticket, selected) {
                let _ = dom.dir.finish(ticket, false);
                let _ = dom.dir.release(native_lease);
                return Err(err.into());
            }
        }
        dom.leases.insert(lease_id, native_lease);
        let load_ticket = native_ticket.map(|nt| {
            dom.pending_loads.insert(nt, candidate_ticket_id);
            dom.load_tickets.insert(candidate_ticket_id, nt);
            candidate_ticket_id
        });

        self.lease_to_domain.insert(lease_id, dom_idx);
        if let Some(tid) = load_ticket {
            self.ticket_to_domain.insert(tid, dom_idx);
        }

        Ok(AdmitResult {
            lease: lease_id,
            matched_pages: used,
            page_tables,
            boundary_slots,
            private_slots,
            owned_loads,
            optional_frontier_loads: Vec::new(),
            optional_frontier_tier: None,
            shared_tickets,
            load_ticket,
            physical_hit_pages: usage.hit,
        })
    }

    pub fn grow(
        &mut self,
        lease: LeaseId,
        additional_pages: u32,
    ) -> Result<Vec<(KindId, Vec<SlotRef>)>, ClusterCacheError> {
        self.grow_owned(lease, None, additional_pages, false)
    }

    pub(crate) fn grow_owned(
        &mut self,
        lease: LeaseId,
        first_page: Option<u32>,
        additional_pages: u32,
        finishing: bool,
    ) -> Result<Vec<(KindId, Vec<SlotRef>)>, ClusterCacheError> {
        let Some(&dom_idx) = self.lease_to_domain.get(&lease) else {
            return Err(ClusterCacheError::UnknownLease(lease));
        };
        let dom = &mut self.domains[dom_idx];
        let native_to_global_pool = &self.native_to_global_pool;
        let native = *dom
            .leases
            .get(&lease)
            .ok_or(ClusterCacheError::UnknownLease(lease))?;
        let view = dom
            .dir
            .lease(native)
            .ok_or(ClusterCacheError::UnknownLease(lease))?;
        if view.broken() {
            return Err(ClusterCacheError::Broken);
        }
        let allocated = {
            let mut lengths = dom.domain.kinds_with(Coverage::EveryPage).map(|kind| {
                view.table(pages::KindId(kind.0))
                    .expect("EveryPage table")
                    .len()
            });
            let allocated = lengths.next().ok_or(ClusterCacheError::Broken)?;
            if lengths.any(|n| n != allocated) {
                return Err(ClusterCacheError::Broken);
            }
            allocated
        };
        // The replica can retry a smaller deficit after losing a speculative grant.
        // Only allocate the suffix missing from the requested logical range.
        let start = first_page.map_or(allocated, |page| page as usize);
        let end = start
            .checked_add(additional_pages as usize)
            .filter(|&end| start <= allocated && end <= u32::MAX as usize)
            .ok_or_else(|| ClusterCacheError::Other("invalid growth range".into()))?;
        let missing = end.saturating_sub(allocated) as u32;
        if missing > 0 {
            if finishing {
                dom.dir.grow_finishing(native, missing)
            } else {
                dom.dir.grow(native, missing)
            }
            .map_err(|e| Self::map_pages_err(native_to_global_pool, dom_idx, e))?;
        }
        let view = dom.dir.lease(native).expect("live lease");
        let mut out = Vec::new();
        for kind in dom.domain.kinds_with(Coverage::EveryPage) {
            let tbl = view.table(pages::KindId(kind.0)).expect("EveryPage table");
            let slots = tbl
                .get(start..end)
                .ok_or(ClusterCacheError::Broken)?
                .iter()
                .map(|&slot| dom.slot(slot).ok_or(ClusterCacheError::Broken))
                .collect::<Result<Vec<_>, _>>()?;
            out.push((kind, slots));
        }
        Ok(out)
    }

    pub fn seal(
        &mut self,
        lease: LeaseId,
        key: PageKey,
        boundary: &[SlotRef],
    ) -> Result<(), ClusterCacheError> {
        let result = self.seal_next(lease, key, boundary);
        if result.is_err() {
            self.invalidate_publication(lease);
        }
        result
    }

    /// Identical full prompts can share the winner. Divergent continuations
    /// need the writer to establish their common parent before they fork.
    pub(crate) fn prefix_gap(
        &self,
        domain: &CacheDomain,
        keys: &[PageKey],
        depth: u32,
    ) -> PrefixGap {
        let Some(&key) = keys.get(depth as usize) else {
            return PrefixGap::Complete;
        };
        let Some(&idx) = self.domain_index.get(domain) else {
            return PrefixGap::Absent;
        };
        let dom = &self.domains[idx];
        if let Some(writer) = dom.writers.get(&key)
            && !self.lease_conflicted(writer.lease)
        {
            if Some(&writer.last) == keys.last() {
                PrefixGap::SameWriter
            } else {
                PrefixGap::BranchWriter
            }
        } else if dom.dir.evicted_head(key) {
            PrefixGap::Evicted
        } else if depth > 0 && dom.dir.has_continuation(keys[depth as usize - 1]) {
            PrefixGap::Diverged
        } else {
            PrefixGap::Absent
        }
    }

    pub(crate) fn prefix_writer(
        &self,
        domain: &CacheDomain,
        key: PageKey,
    ) -> Option<(ReqId, LeaseId, Option<&[PageKey]>)> {
        let dom = &self.domains[*self.domain_index.get(domain)?];
        let writer = dom.writers.get(&key)?;
        Some((
            writer.request,
            writer.lease,
            dom.hybrid_keys.get(&writer.lease).map(Vec::as_slice),
        ))
    }

    pub(crate) fn track_prefill(
        &mut self,
        request: ReqId,
        lease: LeaseId,
        keys: &[PageKey],
        matched: u32,
        hybrid: bool,
    ) {
        let Some(&idx) = self.lease_to_domain.get(&lease) else {
            return;
        };
        let dom = &mut self.domains[idx];
        if matched > 0 && !hybrid {
            dom.prefill_heads.insert(lease);
        }
        if let Some(&key) = keys.get(matched as usize)
            && let std::collections::hash_map::Entry::Vacant(slot) = dom.writers.entry(key)
        {
            slot.insert(PrefixWriter {
                request,
                lease,
                last: *keys.last().unwrap(),
            });
            dom.writing.insert(lease, key);
        }
    }

    /// Reuse the retry buffer after transport acceptance. A split prefill
    /// keeps its job through handoff and borrows the chain directly.
    pub(crate) fn hold_hybrid_keys(&mut self, lease: LeaseId, keys: Vec<PageKey>) {
        let Some(&idx) = self.lease_to_domain.get(&lease) else {
            return;
        };
        let dom = &mut self.domains[idx];
        if dom.writing.contains_key(&lease) {
            dom.hybrid_keys.insert(lease, keys);
        }
    }

    /// A completed or cancelled producer can retain its physical lease for DMA.
    pub(crate) fn finish_writer(&mut self, lease: LeaseId) {
        if let Some(&idx) = self.lease_to_domain.get(&lease) {
            self.domains[idx].finish_writer(lease);
        }
    }

    pub(crate) fn advance_writer(
        &mut self,
        lease: LeaseId,
        depth: u32,
        keys: Option<&[PageKey]>,
        rejected: bool,
    ) {
        let Some(&idx) = self.lease_to_domain.get(&lease) else {
            return;
        };
        let dom = &mut self.domains[idx];
        let Some(old) = dom.writing.remove(&lease) else {
            return;
        };
        let writer = dom.writers.remove(&old).expect("writer claim");
        if !rejected
            && let Some(&key) = keys
                .or_else(|| dom.hybrid_keys.get(&lease).map(AsRef::as_ref))
                .and_then(|k| k.get(depth as usize))
            && let std::collections::hash_map::Entry::Vacant(slot) = dom.writers.entry(key)
        {
            slot.insert(writer);
            dom.writing.insert(lease, key);
        } else {
            dom.hybrid_keys.remove(&lease);
        }
    }

    /// Records the number of full prompt pages (`prompt_tokens / page_tokens`) for `lease`
    /// so `generated_pages_sealed` counts only newly generated or mixed pages (`>= prompt_full_pages`).
    pub fn set_lease_prompt_full_pages(&mut self, lease: LeaseId, prompt_full_pages: u32) {
        if let Some(&dom_idx) = self.lease_to_domain.get(&lease) {
            self.domains[dom_idx]
                .lease_prompt_full_pages
                .insert(lease, prompt_full_pages);
        }
    }

    /// Applies a bounded, idempotent physical seal range on `lease` using the canonical
    /// physical chain policy. Does NOT break the lease on `CanonicalConflict`, `Gap`,
    /// `PredecessorMismatch`, or `ReplayConflict` so losing writers can finish privately
    /// and out-of-order messages cannot advance or corrupt the chain.
    pub fn seal_range(
        &mut self,
        lease: LeaseId,
        start_depth: u32,
        predecessor: Option<PageKey>,
        predecessor_incarnation: Option<u64>,
        pages: &[(PageKey, Vec<SlotRef>)],
        canonical: bool,
    ) -> pages::SealProgress {
        let Some(&dom_idx) = self.lease_to_domain.get(&lease) else {
            return pages::SealProgress {
                depth: 0,
                key: None,
                incarnation: 0,
                rejected_at: Some((start_depth, pages::SealReject::UnknownLease)),
            };
        };
        let mut converted: Vec<(PageKey, Vec<pages::SlotId>)> = Vec::with_capacity(pages.len());
        for (i, (key, boundary)) in pages.iter().enumerate() {
            let mut extra = Vec::with_capacity(boundary.len());
            for s in boundary {
                match self.resolve_native_region(dom_idx, s.region) {
                    Ok(native_r) => extra.push(pages::SlotId::new(native_r, s.index)),
                    Err(_) => {
                        let dom = &self.domains[dom_idx];
                        let cur = dom
                            .leases
                            .get(&lease)
                            .and_then(|&native| dom.dir.lease_seal_progress(native))
                            .unwrap_or(pages::SealProgress {
                                depth: 0,
                                key: None,
                                incarnation: 0,
                                rejected_at: None,
                            });
                        return pages::SealProgress {
                            rejected_at: Some((
                                start_depth.saturating_add(i as u32),
                                pages::SealReject::InvalidSlot,
                            )),
                            ..cur
                        };
                    }
                }
            }
            converted.push((*key, extra));
        }
        let dom = &mut self.domains[dom_idx];
        let Some(&native) = dom.leases.get(&lease) else {
            return pages::SealProgress {
                depth: 0,
                key: None,
                incarnation: 0,
                rejected_at: Some((start_depth, pages::SealReject::UnknownLease)),
            };
        };
        let slice: Vec<(PageKey, &[pages::SlotId])> =
            converted.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let before_depth = dom.dir.lease(native).map_or(0, |v| v.depth());
        let progress = dom.dir.seal_range(
            native,
            start_depth,
            predecessor,
            predecessor_incarnation,
            &slice,
            canonical,
        );
        let prompt_full = dom
            .lease_prompt_full_pages
            .get(&lease)
            .copied()
            .unwrap_or(0);
        let gen_before = before_depth.max(prompt_full);
        if progress.depth > gen_before {
            dom.frontier_obs.generated_pages_sealed = dom
                .frontier_obs
                .generated_pages_sealed
                .saturating_add(u64::from(progress.depth - gen_before));
        }
        progress
    }

    /// Seals verified P->D pushed pages `range` onto decode lease `d`, inheriting the
    /// exact canonical source incarnation from prefill lease `p`. If `p` stopped short
    /// due to a canonical conflict, `d` is clamped to `p`'s canonical depth and marked
    /// conflicted so `d` finishes privately without publishing dependent pages.
    pub fn seal_verified_pushed_pages(
        &mut self,
        p: LeaseId,
        d: LeaseId,
        range: std::ops::Range<usize>,
        keys: &[PageKey],
    ) -> Result<u32, ClusterCacheError> {
        let Some(&dom_idx) = self.lease_to_domain.get(&p) else {
            return Err(ClusterCacheError::UnknownLease(p));
        };
        let dom = &mut self.domains[dom_idx];
        let p_native = *dom
            .leases
            .get(&p)
            .ok_or(ClusterCacheError::UnknownLease(p))?;
        let d_native = *dom
            .leases
            .get(&d)
            .ok_or(ClusterCacheError::UnknownLease(d))?;
        let (p_depth, p_conflicted) = dom
            .dir
            .lease(p_native)
            .map(|v| (v.depth(), v.conflicted()))
            .ok_or(ClusterCacheError::UnknownLease(p))?;
        let clamped_end = range.end.min(p_depth as usize).min(keys.len());
        let start = range.start.min(clamped_end);
        // Collect only the copied suffix before mutating D. Re-walking P
        // from its deepest page for each key would stall long handoffs.
        let source = dom
            .dir
            .lease_path_rev(p_native)
            .into_iter()
            .flatten()
            .skip(p_depth as usize - clamped_end)
            .take(clamped_end - start)
            .collect::<Vec<_>>();
        if source.len() != clamped_end - start {
            let _ = dom.dir.mark_lease_conflicted(d_native);
        } else {
            for (&key, (p_key, p_inc)) in keys[start..clamped_end]
                .iter()
                .zip(source.into_iter().rev())
            {
                if p_key != key
                    || dom
                        .dir
                        .seal_verified_copy(d_native, key, p_inc, &[])
                        .is_err()
                {
                    let _ = dom.dir.mark_lease_conflicted(d_native);
                    break;
                }
            }
        }
        if p_conflicted || clamped_end < range.end {
            let _ = dom.dir.mark_lease_conflicted(d_native);
        }
        Ok(dom.dir.lease(d_native).map_or(0, |v| v.depth()))
    }

    /// Pull private full pages from the same producer as the handoff snapshot.
    /// The source lease remains pinned until the decoder reports KV_LOADED.
    pub(crate) fn private_handoff_pages(
        &self,
        lease: LeaseId,
        node: NodeId,
        pages: std::ops::Range<usize>,
        tables: &mut [(KindId, Vec<SlotRef>)],
    ) -> Option<Vec<SlotCopy>> {
        let idx = *self.lease_to_domain.get(&lease)?;
        let dom = &self.domains[idx];
        let view = dom.dir.lease(*dom.leases.get(&lease)?)?;
        if view.broken() {
            return None;
        }
        let mut copies = Vec::new();
        for (kind, table) in tables {
            let src_table = view.table(pages::KindId(kind.0))?;
            for index in pages.clone() {
                let &slot = src_table.get(index)?;
                let src = SlotRef {
                    region: dom.regions.get(slot.region())?,
                    index: slot.index(),
                    span: dom.dir.span(slot),
                };
                let dst = table.get_mut(index)?;
                match (src.span, &mut dst.span) {
                    (None, None) => {}
                    (Some(from), Some(to)) if from.len > 0 && from.len <= to.capacity => {
                        to.len = from.len;
                    }
                    _ => return None,
                }
                copies.push(SlotCopy {
                    anchor: LogicalAnchor::Page {
                        index: index as u32,
                    },
                    kind: *kind,
                    src_node: node,
                    src,
                    dst: *dst,
                });
            }
        }
        Some(copies)
    }

    pub(crate) fn lease_capacity(&self, lease: LeaseId) -> Option<u32> {
        let domain = &self.domains[*self.lease_to_domain.get(&lease)?];
        let view = domain.dir.lease(*domain.leases.get(&lease)?)?;
        if view.broken() {
            return None;
        }
        domain
            .domain
            .kinds
            .iter()
            .enumerate()
            .filter_map(|(i, (_, coverage))| {
                if *coverage != Coverage::EveryPage {
                    return None;
                }
                Some(view.table(pages::KindId(i as _))?.len() as u32)
            })
            .min()
    }

    pub(crate) fn lease_page_tokens(&self, lease: LeaseId) -> Option<u32> {
        let &idx = self.lease_to_domain.get(&lease)?;
        Some(self.domains[idx].domain.page_tokens)
    }

    pub fn lease_depth(&self, lease: LeaseId) -> Option<u32> {
        let &dom_idx = self.lease_to_domain.get(&lease)?;
        let dom = &self.domains[dom_idx];
        let &native = dom.leases.get(&lease)?;
        Some(dom.dir.lease(native)?.depth())
    }

    pub fn lease_seal_progress(&self, lease: LeaseId) -> Option<pages::SealProgress> {
        let &dom_idx = self.lease_to_domain.get(&lease)?;
        let dom = &self.domains[dom_idx];
        let &native = dom.leases.get(&lease)?;
        dom.dir.lease_seal_progress(native)
    }

    pub fn lease_conflicted(&self, lease: LeaseId) -> bool {
        let Some(&dom_idx) = self.lease_to_domain.get(&lease) else {
            return false;
        };
        let dom = &self.domains[dom_idx];
        dom.leases
            .get(&lease)
            .and_then(|&native| dom.dir.lease(native))
            .is_some_and(|v| v.conflicted() || v.broken())
    }

    pub fn mark_lease_conflicted(&mut self, lease: LeaseId) {
        if let Some(&dom_idx) = self.lease_to_domain.get(&lease) {
            let dom = &mut self.domains[dom_idx];
            if let Some(&native) = dom.leases.get(&lease) {
                let _ = dom.dir.mark_lease_conflicted(native);
            }
        }
    }

    pub fn page_incarnation(&self, domain: &CacheDomain, key: PageKey) -> Option<u64> {
        let &dom_idx = self.domain_index.get(domain)?;
        self.domains[dom_idx].dir.page_incarnation(key)
    }

    pub fn has_page(&self, domain: &CacheDomain, key: PageKey) -> bool {
        self.page_incarnation(domain, key).is_some()
    }

    // Seal events advance a relative cursor. After a rejected page the next
    // event cannot be interpreted safely, even if its own payload is valid.
    fn invalidate_publication(&mut self, lease: LeaseId) {
        if let Some(&idx) = self.lease_to_domain.get(&lease) {
            let dom = &mut self.domains[idx];
            if let Some(&native) = dom.leases.get(&lease) {
                let _ = dom.dir.invalidate_lease(native);
            }
        }
    }

    fn seal_next(
        &mut self,
        lease: LeaseId,
        key: PageKey,
        boundary: &[SlotRef],
    ) -> Result<(), ClusterCacheError> {
        let Some(&dom_idx) = self.lease_to_domain.get(&lease) else {
            return Err(ClusterCacheError::UnknownLease(lease));
        };
        let mut extra = Vec::with_capacity(boundary.len());
        for s in boundary {
            let native_r = self.resolve_native_region(dom_idx, s.region)?;
            extra.push(pages::SlotId::new(native_r, s.index));
        }
        let dom = &mut self.domains[dom_idx];
        let native = *dom
            .leases
            .get(&lease)
            .ok_or(ClusterCacheError::UnknownLease(lease))?;
        dom.dir
            .seal(native, key, &extra)
            .map_err(|e| Self::map_pages_err(&self.native_to_global_pool, dom_idx, e))?;
        Ok(())
    }

    /// Withdraw a failed producer while its physical ticket is still in flight.
    pub(crate) fn close_load_to_joiners(&mut self, ticket: TicketId) {
        let dom = &mut self.domains[self.ticket_to_domain[&ticket]];
        dom.dir
            .close_load_to_joiners(dom.load_tickets[&ticket])
            .expect("new load ticket");
    }

    pub(crate) fn invalidate_load(&mut self, ticket: TicketId) {
        if let Some(&idx) = self.ticket_to_domain.get(&ticket) {
            let dom = &mut self.domains[idx];
            if let Some(&native) = dom.load_tickets.get(&ticket) {
                dom.dir.invalidate_load(native).expect("live load ticket");
            }
        }
    }

    pub fn finish_load(&mut self, ticket: TicketId, ok: bool) -> Result<(), ClusterCacheError> {
        let Some(&dom_idx) = self.ticket_to_domain.get(&ticket) else {
            return Err(ClusterCacheError::UnknownTicket(ticket));
        };
        let dom = &mut self.domains[dom_idx];
        let native = dom
            .load_tickets
            .remove(&ticket)
            .ok_or(ClusterCacheError::UnknownTicket(ticket))?;
        dom.pending_loads.remove(&native);
        self.ticket_to_domain.remove(&ticket);
        if !dom.dir.finish_checked(native, ok)? && ok {
            return Err(ClusterCacheError::Broken);
        }
        Ok(())
    }

    /// Keep locally matched pages in the destination workspace at PD handoff.
    pub fn retain_workspace(&mut self, lease: LeaseId) -> Result<(), ClusterCacheError> {
        let &idx = self
            .lease_to_domain
            .get(&lease)
            .ok_or(ClusterCacheError::UnknownLease(lease))?;
        let dom = &mut self.domains[idx];
        let &native = dom
            .leases
            .get(&lease)
            .ok_or(ClusterCacheError::UnknownLease(lease))?;
        dom.dir.retain_workspace(native)?;
        Ok(())
    }

    /// Releases all `Coverage::Handoff` private slots (e.g. an attention-state kind) held by `lease`
    /// once Decode has finished `SlotOp::LoadState` into its working slot, so `handoff_slots`
    /// only bounds concurrent handoffs in flight rather than total active decoding sequences.
    pub fn release_handoff_slots(&mut self, lease: LeaseId) -> Result<usize, ClusterCacheError> {
        let Some(&dom_idx) = self.lease_to_domain.get(&lease) else {
            return Err(ClusterCacheError::UnknownLease(lease));
        };
        let dom = &mut self.domains[dom_idx];
        // A replayed inbound LoadState receipt must not free the fresh
        // outbound snapshot (or a prompt snapshot still being copied).
        if dom.frontier_writers.contains_key(&lease) {
            return Ok(0);
        }
        let native = *dom
            .leases
            .get(&lease)
            .ok_or(ClusterCacheError::UnknownLease(lease))?;
        let handoff_kinds: Vec<pages::KindId> = dom
            .domain
            .kinds_with(Coverage::Handoff)
            .map(|k| pages::KindId(k.0))
            .collect();
        let mut released = 0usize;
        for k in handoff_kinds {
            released += dom
                .dir
                .release_private(native, Some(k))
                .map_err(|e| Self::map_pages_err(&self.native_to_global_pool, dom_idx, e))?;
        }
        Ok(released)
    }

    pub fn release(&mut self, lease: LeaseId) -> Result<pages::Usage, ClusterCacheError> {
        let Some(dom_idx) = self.lease_to_domain.remove(&lease) else {
            return Err(ClusterCacheError::UnknownLease(lease));
        };
        let dom = &mut self.domains[dom_idx];
        let native = dom
            .leases
            .remove(&lease)
            .ok_or(ClusterCacheError::UnknownLease(lease))?;
        dom.finish_session(lease, native);
        if let Some(view) = dom.dir.lease(native) {
            *dom.releases.entry(view.workspace()).or_default() += 1;
        }
        Ok(dom.dir.release(native)?)
    }

    /// Physical reservations, including inactive imports and retiring sources.
    pub fn live_lease_count(&self) -> usize {
        self.lease_to_domain.len()
    }

    pub(crate) fn observe_live_counts(&self) {
        use keel_observability::gauge;
        gauge("kv_leases_active", self.lease_to_domain.len() as f64);
        gauge("kv_pins_active", self.pin_to_domain.len() as f64);
        gauge("kv_tickets_active", self.ticket_to_domain.len() as f64);
    }

    /// Runs `Directory::reclaim` for one `ReclaimPlan`, grouping planned moves by
    /// `(native_ticket, src_node)` so every migration executes on its source node (Source-Push)
    /// and multi-source tickets synchronize via a `MigrationBarrier`.
    pub fn reclaim(&mut self, cluster: &ClusterState, plan: ReclaimPlan) -> ReclaimOutcome {
        self.reclaim_sized(cluster, plan, None, u32::MAX)
    }

    pub(crate) fn reclaim_epoch(&self, pool: PoolId) -> (u64, u64) {
        let Some(&(idx, native)) = self.global_to_native_pool.get(&pool) else {
            return (0, 0);
        };
        let dom = &self.domains[idx];
        (
            dom.directory_epoch,
            dom.releases.get(&native).copied().unwrap_or_default(),
        )
    }

    pub(crate) fn reclaim_stats(&self, pool: PoolId) -> ReclaimStats {
        self.global_to_native_pool
            .get(&pool)
            .and_then(|&(idx, _)| self.domains[idx].reclaim.get(&pool))
            .copied()
            .unwrap_or_default()
    }

    pub(crate) fn reclaim_sized(
        &mut self,
        cluster: &ClusterState,
        plan: ReclaimPlan,
        bytes: Option<u64>,
        max_moves: u32,
    ) -> ReclaimOutcome {
        let Some(&(dom_idx, native_pool)) = self.global_to_native_pool.get(&plan.pool) else {
            return ReclaimOutcome::default();
        };
        let mut raw_moves = Vec::new();
        let request = pages::Reclaim {
            pool: native_pool,
            kind: pages::KindId(plan.kind.0),
            target_free: plan.target_free,
            max_nodes: plan.max_nodes,
        };
        let dom = &mut self.domains[dom_idx];
        let reclaimed =
            dom.dir
                .reclaim_bounded(&request, bytes, max_moves, &mut raw_moves, &|src, dst| {
                    dom.regions.reachable(cluster, src, dst)
                });
        let stats = self.domains[dom_idx].reclaim.entry(plan.pool).or_default();
        stats.scans += 1;
        stats.nodes_scanned += u64::from(reclaimed.nodes);
        stats.pages_removed += u64::from(reclaimed.pages_removed);
        stats.blocked += u64::from(reclaimed.blocked.is_some());
        stats.moves_planned += u64::from(reclaimed.moves);
        stats.tickets_started += u64::from(reclaimed.tickets);
        let outcome = ReclaimOutcome {
            progress: reclaimed.progress,
            nodes_scanned: reclaimed.nodes,
            downstream_nodes: reclaimed.downstream_nodes,
            pages_removed: reclaimed.pages_removed,
            pressure_pages_removed: reclaimed.pressure_pages_removed,
            moves: reclaimed.moves,
            tickets: reclaimed.tickets,
            blocked_kind: reclaimed.blocked_kind.map(|k| KindId(k.0)),
            blocked_bytes: reclaimed.blocked_bytes,
            batches: Vec::new(),
            freed: reclaimed.freed,
            blocked: reclaimed
                .blocked
                .and_then(|p| self.native_to_global_pool.get(&(dom_idx, p)).copied()),
        };
        if raw_moves.is_empty() {
            return outcome;
        }

        // Preserve deterministic grouping by native ticket, then by source node.
        let mut by_native: Vec<(pages::Ticket, Vec<pages::Move>)> = Vec::new();
        let mut native_idx: HashMap<pages::Ticket, usize> = HashMap::new();
        for m in raw_moves {
            if let Some(&idx) = native_idx.get(&m.ticket) {
                by_native[idx].1.push(m);
            } else {
                let idx = by_native.len();
                native_idx.insert(m.ticket, idx);
                by_native.push((m.ticket, vec![m]));
            }
        }

        let mut batches = Vec::new();
        for (native_ticket, moves) in by_native {
            let reclaim_moves = moves.len() as u32;
            let dom = &mut self.domains[dom_idx];
            let mut by_src_node: BTreeMap<NodeId, Vec<SlotCopy>> = BTreeMap::new();
            // Publish no sub-ticket until every copy in the native ticket resolves.
            if !moves.iter().all(|m| {
                let Some(copy) = dom.page_copy(cluster, m) else {
                    return false;
                };
                by_src_node.entry(copy.src_node).or_default().push(copy);
                true
            }) {
                dom.dir
                    .finish(native_ticket, false)
                    .expect("new reclaim ticket");
                dom.reclaim.entry(plan.pool).or_default().tickets_aborted += 1;
                continue;
            }
            dom.reclaim.entry(plan.pool).or_default().moves_in_flight += reclaim_moves;
            let barrier_id = self.alloc_id();
            let remaining = by_src_node.len() as u32;
            self.domains[dom_idx].move_barriers.insert(
                barrier_id,
                MigrationBarrier {
                    native_ticket,
                    reclaim_moves,
                    src_pool: plan.pool,
                    remaining,
                    all_ok: true,
                },
            );

            for (exec_node, copies) in by_src_node {
                let sub_ticket = TicketId(self.alloc_id());
                self.domains[dom_idx]
                    .sub_ticket_to_barrier
                    .insert(sub_ticket, (barrier_id, exec_node));
                self.ticket_to_domain.insert(sub_ticket, dom_idx);
                batches.push(MigrationBatch {
                    ticket: sub_ticket,
                    exec_node,
                    copies,
                });
            }
        }

        ReclaimOutcome { batches, ..outcome }
    }

    pub(crate) fn validate_extents(
        caps: &keel_engine_protocol::Capabilities,
        totals: &[u32],
        bases: &[u32],
        active: &[u32],
    ) -> Result<(), ClusterCacheError> {
        if bases.is_empty() && !active.is_empty() {
            return Err(ClusterCacheError::Other("missing base slots".into()));
        }
        if !bases.is_empty() {
            let bad = || ClusterCacheError::Other("invalid elastic workspace".into());
            if bases.len() != caps.kv_kinds.len()
                || bases.len() != totals.len()
                || (active != totals && active != bases)
            {
                return Err(bad());
            }
            let mut pair = None;
            for (i, (&base, &total)) in bases.iter().zip(totals).enumerate() {
                if caps.kv_kinds[i].coverage == keel_engine_protocol::Coverage::EveryPage {
                    if base == 0
                        || base > total
                        || pair
                            .replace((base, total))
                            .is_some_and(|prev| prev != (base, total))
                    {
                        return Err(bad());
                    }
                } else if base != total {
                    return Err(bad());
                }
            }
        }
        Ok(())
    }
    pub(crate) fn install_extents(
        &mut self,
        workspace_regions: &[RegionId],
        totals: &[u32],
        bases: &[u32],
        active: &[u32],
        prefill: bool,
    ) -> Result<(), ClusterCacheError> {
        if bases.is_empty() && active.is_empty() {
            return Ok(());
        }
        if bases.len() != totals.len()
            || bases.len() != workspace_regions.len()
            || (!active.is_empty() && active != totals && active != bases)
        {
            return Err(ClusterCacheError::Other("invalid elastic workspace".into()));
        }
        let close = prefill || active == bases;
        for ((&rid, &total), &base) in workspace_regions.iter().zip(totals).zip(bases) {
            if base > total || (base < total && !self.can_exclude_extent(rid, base..total)) {
                return Err(ClusterCacheError::Other("invalid KV extent".into()));
            }
        }
        for ((&rid, &total), &base) in workspace_regions.iter().zip(totals).zip(bases) {
            if base < total {
                if close {
                    self.exclude_extent(rid, base..total)
                        .ok_or_else(|| ClusterCacheError::Other("cannot close KV extent".into()))?;
                }
                self.extent_bases.insert(rid, base);
            }
        }
        Ok(())
    }

    pub(crate) fn can_exclude_extent(&self, region: RegionId, range: std::ops::Range<u32>) -> bool {
        self.global_to_native_region
            .get(&region)
            .is_some_and(|&(d, r)| self.domains[d].dir.exclusion_generation(r, range).is_some())
    }

    pub fn mapping_generation(&self, region: RegionId) -> Option<u64> {
        let &(d, r) = self.global_to_native_region.get(&region)?;
        self.domains[d].dir.mapping_generation(r)
    }
    pub fn exclude_extent(&mut self, region: RegionId, range: std::ops::Range<u32>) -> Option<u64> {
        let &(d, r) = self.global_to_native_region.get(&region)?;
        self.domains[d].dir.exclude_extent(r, range)
    }
    pub fn extent_drained(&self, region: RegionId, generation: u64) -> bool {
        self.global_to_native_region
            .get(&region)
            .is_some_and(|&(d, r)| self.domains[d].dir.extent_drained(r, generation))
    }
    pub fn include_extent(
        &mut self,
        region: RegionId,
        generation: u64,
        fenced: bool,
    ) -> Option<u64> {
        let &(d, r) = self.global_to_native_region.get(&region)?;
        self.domains[d].dir.include_extent(r, generation, fenced)
    }
    pub(crate) fn discard_extent(
        &mut self,
        region: RegionId,
        generation: u64,
        cursor: u32,
    ) -> Option<u32> {
        let &(d, r) = self.global_to_native_region.get(&region)?;
        self.domains[d]
            .dir
            .discard_extent(r, generation, cursor, 4096, 128)
    }

    pub fn evacuate_extent(
        &mut self,
        cluster: &ClusterState,
        region: RegionId,
        generation: u64,
        dst: PoolId,
        cursor: u32,
    ) -> Result<EvacuateOutcome, ClusterCacheError> {
        self.evacuate_region(
            cluster,
            region,
            dst,
            cursor,
            4096,
            128,
            false,
            None,
            None,
            Default::default(),
            Some(generation),
        )
    }

    /// Runs one bounded `Directory::migrate_reachable` pass, scheduling Source-Push
    /// `MigrationBatch`es executed by the draining region's owner node.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evacuate_region(
        &mut self,
        cluster: &ClusterState,
        region: RegionId,
        dst_pool: PoolId,
        cursor: u32,
        max_scan: u32,
        max_moves: u32,
        require_persistent_backup: bool,
        target_node: Option<NodeId>,
        source_pool: Option<PoolId>,
        mut options: pages::MigrationOptions,
        extent_generation: Option<u64>,
    ) -> Result<EvacuateOutcome, ClusterCacheError> {
        let &(dom_idx, native_region) = self
            .global_to_native_region
            .get(&region)
            .ok_or_else(|| ClusterCacheError::Other(format!("unknown region {region:?}")))?;
        let native_dst_pool = self.resolve_native_pool(dom_idx, dst_pool)?;
        let mut raw_moves = Vec::new();
        options.source_pool = source_pool
            .map(|p| self.resolve_native_pool(dom_idx, p))
            .transpose()?;
        let src_node = cluster
            .region(region)
            .ok_or_else(|| ClusterCacheError::Other("missing source".into()))?
            .node;
        let request = pages::Evacuate {
            region: native_region,
            dst_pool: native_dst_pool,
            cursor,
            max_scan,
            max_moves,
            require_persistent_backup,
        };
        let ev = if let Some(generation) = extent_generation {
            self.domains[dom_idx]
                .dir
                .evacuate_extent(generation, request, &mut raw_moves)
                .ok_or_else(|| ClusterCacheError::Other("invalid evacuation generation".into()))?
        } else {
            let dom = &mut self.domains[dom_idx];
            dom.dir
                .migrate_reachable(&request, &options, &mut raw_moves, &|src, dst| {
                    let (Some(src_rid), Some(dst_rid)) =
                        (dom.regions.get(src), dom.regions.get(dst))
                    else {
                        return false;
                    };
                    cluster.region(dst_rid).is_some_and(|meta| {
                        meta.node != src_node
                            && !meta.draining
                            && target_node.is_none_or(|id| id == meta.node)
                            && cluster.node(meta.node).is_some_and(|n| {
                                n.healthy && n.lifecycle == crate::NodeLifecycle::Active
                            })
                    }) && cluster.can_transfer(src_rid, dst_rid)
                })?
        };
        let blocked = ev
            .blocked
            .and_then(|p| self.native_to_global_pool.get(&(dom_idx, p)).copied());
        if raw_moves.is_empty() {
            return Ok(EvacuateOutcome {
                waiting_bytes: ev.waiting_bytes,
                already_present: ev.already_present,
                blocked_kind: ev.blocked_kind.map(|k| KindId(k.0)),
                blocked_bytes: ev.blocked_bytes,
                next_cursor: ev.next_cursor,
                done_pass: ev.done_pass,
                dropped_dedup: ev.dropped_dedup,
                skipped_pinned: ev.skipped_pinned,
                skipped_evacuating: ev.skipped_evacuating,
                skipped_unsupported: ev.skipped_unsupported,
                blocked,
                batches: Vec::new(),
            });
        }

        let region_pool = source_pool
            .or_else(|| {
                self.domains[dom_idx]
                    .pool_regions
                    .iter()
                    .find_map(|(&pid, regs)| regs.iter().any(|&(_, r)| r == region).then_some(pid))
            })
            .unwrap_or(dst_pool);
        let mut by_native: Vec<(pages::Ticket, Vec<pages::Move>)> = Vec::new();
        let mut native_idx: HashMap<pages::Ticket, usize> = HashMap::new();
        for m in raw_moves {
            if let Some(&idx) = native_idx.get(&m.ticket) {
                by_native[idx].1.push(m);
            } else {
                let idx = by_native.len();
                native_idx.insert(m.ticket, idx);
                by_native.push((m.ticket, vec![m]));
            }
        }

        let mut batches = Vec::with_capacity(by_native.len());
        let mut skipped_unsupported = ev.skipped_unsupported;
        for (native_ticket, moves) in by_native {
            let dom = &mut self.domains[dom_idx];
            let Some(copies) = moves
                .iter()
                .map(|m| dom.page_copy(cluster, m))
                .collect::<Option<Vec<_>>>()
            else {
                dom.dir.finish(native_ticket, false)?;
                skipped_unsupported = skipped_unsupported.saturating_add(moves.len() as u32);
                continue;
            };
            let barrier_id = self.alloc_id();
            self.domains[dom_idx].move_barriers.insert(
                barrier_id,
                MigrationBarrier {
                    native_ticket,
                    reclaim_moves: 0,
                    src_pool: region_pool,
                    remaining: 1,
                    all_ok: true,
                },
            );
            let sub_ticket = TicketId(self.alloc_id());
            self.domains[dom_idx]
                .sub_ticket_to_barrier
                .insert(sub_ticket, (barrier_id, src_node));
            self.ticket_to_domain.insert(sub_ticket, dom_idx);
            batches.push(MigrationBatch {
                ticket: sub_ticket,
                exec_node: src_node,
                copies,
            });
        }

        Ok(EvacuateOutcome {
            waiting_bytes: ev.waiting_bytes,
            already_present: ev.already_present,
            blocked_kind: ev.blocked_kind.map(|k| KindId(k.0)),
            blocked_bytes: ev.blocked_bytes,
            next_cursor: ev.next_cursor,
            done_pass: ev.done_pass,
            dropped_dedup: ev.dropped_dedup,
            skipped_pinned: ev.skipped_pinned,
            skipped_evacuating: ev.skipped_evacuating,
            skipped_unsupported,
            blocked,
            batches,
        })
    }

    /// Completes one Source-Push migration sub-ticket. Returns `Ok(Some((src_pool, all_ok)))` when
    /// all source-node parts of the underlying `MigrationBarrier` finish and `Directory::finish`
    /// runs.
    pub fn finish_move(
        &mut self,
        ticket: TicketId,
        ok: bool,
    ) -> Result<Option<(PoolId, bool)>, ClusterCacheError> {
        Ok(self
            .finish_move_report(ticket, ok)?
            .map(|m| (m.pool, m.committed)))
    }

    pub(crate) fn finish_move_report(
        &mut self,
        ticket: TicketId,
        ok: bool,
    ) -> Result<Option<MoveCompletion>, ClusterCacheError> {
        if let Some((idx, _, id)) = self.frontier_moves.remove(&ticket) {
            let dir = &mut self.domains[idx].dir;
            let result = if ok {
                dir.commit_frontier_move(id, true, true)
            } else {
                dir.abort_frontier_move(id, true, true)
            };
            result.map_err(|e| ClusterCacheError::Other(e.to_string()))?;
            return Ok(None);
        }
        let Some(&dom_idx) = self.ticket_to_domain.get(&ticket) else {
            return Err(ClusterCacheError::UnknownTicket(ticket));
        };
        let dom = &mut self.domains[dom_idx];
        let (barrier_id, _) = dom
            .sub_ticket_to_barrier
            .remove(&ticket)
            .ok_or(ClusterCacheError::UnknownTicket(ticket))?;
        self.ticket_to_domain.remove(&ticket);

        let std::collections::hash_map::Entry::Occupied(mut entry) =
            dom.move_barriers.entry(barrier_id)
        else {
            return Err(ClusterCacheError::UnknownTicket(ticket));
        };
        let barrier = entry.get_mut();
        barrier.remaining = barrier.remaining.saturating_sub(1);
        barrier.all_ok &= ok;
        if barrier.remaining > 0 {
            return Ok(None);
        }
        let finished = entry.remove();
        let committed = dom
            .dir
            .finish_checked(finished.native_ticket, finished.all_ok)?;
        if let Some(&(_, native)) = self.global_to_native_pool.get(&finished.src_pool) {
            *dom.releases.entry(native).or_default() += 1;
        }
        if finished.reclaim_moves != 0
            && let Some(stats) = dom.reclaim.get_mut(&finished.src_pool)
        {
            stats.moves_in_flight -= finished.reclaim_moves;
            if committed {
                stats.tickets_committed += 1;
            } else {
                stats.tickets_aborted += 1;
            }
        }
        Ok(Some(MoveCompletion {
            pool: finished.src_pool,
            committed,
            reclaim: finished.reclaim_moves != 0,
            transport_ok: finished.all_ok,
        }))
    }

    /// Cancel work that cannot have reached the executor. Sent commands
    /// retain their targets until a terminal receipt or a transport fence.
    pub(crate) fn abort_unsent_moves(
        &mut self,
        node_id: NodeId,
        issued: &HashMap<TicketId, NodeId>,
    ) {
        let spills: Vec<_> = self
            .frontier_moves
            .iter()
            .filter_map(|(&ticket, &(_, node, _))| {
                (node == node_id && !issued.contains_key(&ticket)).then_some(ticket)
            })
            .collect();
        for ticket in spills {
            let _ = self.finish_move(ticket, false);
        }
        let tickets: Vec<TicketId> = self
            .domains
            .iter()
            .flat_map(|dom| {
                dom.sub_ticket_to_barrier
                    .iter()
                    .filter_map(move |(&ticket, &(_, exec_node))| {
                        (exec_node == node_id && !issued.contains_key(&ticket)).then_some(ticket)
                    })
            })
            .collect();
        for ticket in tickets {
            let _ = self.finish_move(ticket, false);
        }
    }

    pub fn fail_regions(&mut self, regions: &[RegionId]) -> u32 {
        for rid in regions {
            self.extent_bases.remove(rid);
        }
        self.invalidate_regions(regions)
            .leases_broken
            .min(u64::from(u32::MAX)) as u32
    }

    fn invalidate_regions(&mut self, regions: &[RegionId]) -> RegionLoss {
        let mut loss = RegionLoss::default();
        for &rid in regions {
            if let Some(&(idx, native)) = self.global_to_native_region.get(&rid) {
                let report = self.domains[idx].dir.fail_region(native);
                self.domains[idx].directory_epoch += 1;
                loss.copies_lost += u64::from(report.copies_lost);
                loss.pages_removed += u64::from(report.pages_removed);
                loss.leases_broken += u64::from(report.leases_broken);
            }
        }
        loss
    }

    /// Evicts only the specified GPU workspace regions from `pool_id` without removing
    /// `pool_id` itself, so a Tier-2 cold rebuild can attach fresh GPU regions onto the
    /// same workspace pool and eviction chain while preserving Host KV / L3 / sibling pools.
    pub(crate) fn retire_workspace_regions(
        &mut self,
        pool_id: PoolId,
        regions: &[RegionId],
    ) -> RegionLoss {
        let loss = self.invalidate_regions(regions);
        let retired: HashSet<RegionId> = regions.iter().copied().collect();
        let mut dom_idx = None;
        for rid in regions {
            if let Some(pair) = self.global_to_native_region.remove(rid) {
                self.domains[pair.0].regions.remove(pair.1);
                self.extent_bases.remove(rid);
                dom_idx = Some(pair.0);
            }
        }
        if let Some(idx) = dom_idx
            && let Some(members) = self.domains[idx].pool_regions.get_mut(&pool_id)
        {
            members.retain(|(_, region)| !retired.contains(region));
        }
        loss
    }

    /// Allocates fresh GPU workspace regions for `slots_per_kind` and binds them onto an
    /// existing replica `pool_id` after a Tier-2 cold rebuild.
    pub(crate) fn replace_workspace_regions(
        &mut self,
        domain: &CacheDomain,
        pool_id: PoolId,
        slots_per_kind: &[u32],
    ) -> Result<Vec<RegionId>, ClusterCacheError> {
        let &(dom_idx, native_pool) = self
            .global_to_native_pool
            .get(&pool_id)
            .ok_or_else(|| ClusterCacheError::Other(format!("unknown pool {pool_id:?}")))?;
        if self.domains[dom_idx].domain != *domain {
            return Err(ClusterCacheError::Other(
                "workspace pool belongs to a different cache domain".into(),
            ));
        }
        if slots_per_kind.len() != self.domains[dom_idx].domain.kinds.len() {
            return Err(ClusterCacheError::Other(
                "workspace kind count mismatch".into(),
            ));
        }
        let mut native_regions = Vec::with_capacity(slots_per_kind.len());
        {
            let dom = &mut self.domains[dom_idx];
            for (i, &slots) in slots_per_kind.iter().enumerate() {
                let kind = KindId(i as u16);
                let rid = dom.add_region(kind, slots, true)?;
                dom.dir.add_pool_region(native_pool, rid, slots)?;
                native_regions.push((kind, rid));
            }
        }
        let mut regions = Vec::with_capacity(native_regions.len());
        let mut kind_regions = Vec::with_capacity(native_regions.len());
        for (kind, native_rid) in native_regions {
            let rid = self.register_region_mapping(dom_idx, native_rid);
            regions.push(rid);
            kind_regions.push((kind, rid));
        }
        self.domains[dom_idx]
            .pool_regions
            .insert(pool_id, kind_regions);
        Ok(regions)
    }

    /// A cold replacement leaves its workspace empty between invalidation
    /// and reattachment. Only the owning workload can retire that empty pool.
    pub(crate) fn withdraw_empty_workspace(&mut self, pool: PoolId) {
        let Some(&pair) = self.global_to_native_pool.get(&pool) else {
            return;
        };
        let pools = &mut self.domains[pair.0].pool_regions;
        if pools.get(&pool).is_some_and(Vec::is_empty) {
            pools.remove(&pool);
            self.domains[pair.0].reclaim.remove(&pool);
            self.domains[pair.0].releases.remove(&pair.1);
            self.global_to_native_pool.remove(&pool);
            self.native_to_global_pool.remove(&pair);
        }
    }

    /// Remove external addressing after invalidation. Outstanding native
    /// leases and tickets still refer to the directory's retired descriptors.
    pub(crate) fn withdraw_regions(&mut self, regions: &[RegionId]) -> RegionLoss {
        let loss = self.invalidate_regions(regions);
        let mut touched = HashSet::new();
        for rid in regions {
            if let Some(pair) = self.global_to_native_region.remove(rid) {
                self.domains[pair.0].regions.remove(pair.1);
                self.extent_bases.remove(rid);
                touched.insert(pair.0);
            }
        }
        for idx in touched {
            let domain = &mut self.domains[idx];
            domain.pool_regions.retain(|pool, members| {
                // No withdrawn region belongs to an already empty pool.
                if members.is_empty() {
                    return true;
                }
                members.retain(|(_, region)| self.global_to_native_region.contains_key(region));
                if members.is_empty() {
                    domain.reclaim.remove(pool);
                    if let Some(pair) = self.global_to_native_pool.remove(pool) {
                        domain.releases.remove(&pair.1);
                        self.native_to_global_pool.remove(&pair);
                    }
                    return false;
                }
                true
            });
        }
        loss
    }

    /// Preserve layout contracts across replacements. Once every region has
    /// left, the native slabs have no external users beyond these handles.
    pub(crate) fn reclaim_idle_directories(&mut self) {
        for (idx, dom) in self.domains.iter_mut().enumerate() {
            if !dom.pool_classes.is_empty()
                && dom.pool_regions.is_empty()
                && dom.pins.is_empty()
                && dom.leases.is_empty()
                && dom.sessions.is_empty()
                && dom.load_tickets.is_empty()
                && dom.move_barriers.is_empty()
                // Native frontier IDs restart at directory creation. Pending
                // receipts must never resolve against a replacement arena.
                && dom.frontier_pools.is_empty()
                && !dom.dir.frontiers().has_pending_access()
                && !self.frontier_moves.values().any(|&(d, _, _)| d == idx)
                && !self
                    .global_to_native_region
                    .values()
                    .any(|&(domain, _)| domain == idx)
            {
                dom.dir = Self::empty_directory(&dom.domain, self.eviction.as_ref());
                dom.prefix_generation = next_prefix_generation();
                dom.pool_classes.clear();
                dom.releases.clear();
                dom.regions = RegionMap::default();
            }
        }
    }

    /// Report directory metadata only. Shared tiers can span multiple machines.
    pub(crate) fn pool_status(&self, cluster: &ClusterState) -> Vec<CachePoolStatus> {
        let mut pools = BTreeMap::new();
        for row in self.pool_occupancies() {
            let status = pools.entry(row.pool).or_insert_with(|| {
                let (idx, native) = self.global_to_native_pool[&row.pool];
                let dom = &self.domains[idx];
                let mut tier = None;
                let mut members = Vec::new();
                for &(_, region) in &dom.pool_regions[&row.pool] {
                    if let Some(meta) = cluster.region(region) {
                        tier = Some(meta.tier);
                        members.push(meta.node);
                    }
                }
                members.sort_unstable();
                members.dedup();
                CachePoolStatus {
                    pool: row.pool,
                    next: self.pool_next(row.pool),
                    tier,
                    members,
                    occupancy: Vec::new(),
                    reclaim: ReclaimStats {
                        eviction: dom.dir.eviction_stats(native),
                        ..dom.reclaim.get(&row.pool).copied().unwrap_or_default()
                    },
                }
            });
            status.occupancy.push(row);
        }
        pools.into_values().collect()
    }

    /// Collects occupancy snapshots across all pools and kinds for `CachePolicy::plan_reclaim`.
    pub fn pool_occupancies(&self) -> Vec<PoolOccupancy> {
        let mut out = Vec::new();
        for dom in &self.domains {
            for (&pool_id, regions) in &dom.pool_regions {
                let Some(&(_, native_pool)) = self.global_to_native_pool.get(&pool_id) else {
                    continue;
                };
                let stats = dom.dir.pool_stats(native_pool);
                let mut seen_kinds = HashSet::new();
                for &(kind, _) in regions {
                    if !seen_kinds.insert(kind) {
                        continue;
                    }
                    let quota = dom
                        .dir
                        .writable_capacity(native_pool, pages::KindId(kind.0));
                    let available = dom.dir.available(native_pool, pages::KindId(kind.0));
                    let used = quota.saturating_sub(available);
                    out.push(PoolOccupancy {
                        pool: pool_id,
                        kind,
                        quota,
                        used,
                        available,
                        evacuating: stats.evacuating,
                        nodes: stats.nodes,
                        parked: stats.parked,
                    });
                }
            }
        }
        out
    }
}

/// A query borrows only the requested domain, regardless of cluster size.
pub(crate) struct DomainReadView<'a> {
    index: usize,
    global_to_native_region: &'a HashMap<RegionId, (usize, pages::RegionId)>,
    pub(crate) epoch: (u64, u64),
    domain: &'a CacheDomain,
    dir: pages::ReadView<'a>,
    regions: &'a RegionMap,
    pool_regions: &'a HashMap<PoolId, Vec<(KindId, RegionId)>>,
}

impl DomainReadView<'_> {
    pub(crate) fn query_prefix(&self, keys: &[PageKey]) -> PrefixQueryResult {
        if keys.is_empty() {
            return PrefixQueryResult::default();
        }
        let hit = self.dir.query(keys, pages::KindSet::new());
        PrefixQueryResult {
            deepest_pages: hit.deepest,
            usable_pages: hit.usable,
            local_pages: 0,
        }
    }

    pub(crate) fn domain_prefixes(
        &self,
        keys: &[PageKey],
        candidates: &[(crate::ReplicaId, PoolId)],
        chained: bool,
    ) -> Vec<(crate::ReplicaId, u32)> {
        domain_prefixes_with_view(self, keys, candidates, chained)
    }
}

fn certified_workspace_prefix_view(
    dom: &DomainReadView<'_>,
    pool: PoolId,
    keys: &[PageKey],
    chained: bool,
    mut visit: impl FnMut(pages::RegionId, usize),
) -> (usize, u64) {
    let Some(workspace) = dom.pool_regions.get(&pool) else {
        return (0, 0);
    };
    let mut required = 0u64;
    let mut certified = keys.len();
    for (row, kind) in dom.domain.kinds_with(Coverage::EveryPage).enumerate() {
        required |= 1u64 << row;
        let mut depth = 0;
        for &(k, rid) in workspace {
            if k == kind
                && let Some(&(idx, native)) = dom.global_to_native_region.get(&rid)
                && idx == dom.index
                && dom.regions.get(native) == Some(rid)
            {
                visit(native, row);
                let n = dom.dir.resident_chain_prefix(native, &keys[..certified]);
                if chained || dom.dir.resident_path(native)[..n] == keys[..n] {
                    depth = depth.max(n);
                }
            }
        }
        certified = certified.min(depth);
    }
    (certified, required)
}

fn domain_prefixes_with_view(
    dom: &DomainReadView<'_>,
    keys: &[PageKey],
    candidates: &[(crate::ReplicaId, PoolId)],
    chained: bool,
) -> Vec<(crate::ReplicaId, u32)> {
    let kinds = dom.domain.kinds_with(Coverage::EveryPage).count();
    if keys.is_empty() || kinds == 0 || candidates.is_empty() {
        return candidates.iter().map(|&(id, _)| (id, 0)).collect();
    }
    // Native IDs can contain arbitrarily many holes after replacement.
    // Bound per-thread scratch independently of the largest retired ID.
    if dom.regions.0.len() > 4096 {
        return candidates
            .iter()
            .map(|&(id, pool)| {
                let mut masks = HashMap::new();
                let (mut depth, required) =
                    certified_workspace_prefix_view(dom, pool, keys, chained, |region, row| {
                        *masks.entry(region).or_insert(0u64) |= 1 << row
                    });
                if required != 0 {
                    for &key in &keys[depth..] {
                        let mut hits = 0;
                        dom.dir.visit_page_regions(key, |r| {
                            hits |= masks.get(&r).copied().unwrap_or(0)
                        });
                        if hits != required {
                            break;
                        }
                        depth += 1;
                    }
                }
                (id, depth as u32)
            })
            .collect();
    }
    let max_width = u128::BITS as usize / kinds;
    let mut out = Vec::with_capacity(candidates.len());

    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<u128>, Vec<(usize, u128)>, Vec<u32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }

    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let (regions, starts, chunk_out) = &mut *scratch;
        let region_len = dom.regions.0.len();

        for chunk in candidates.chunks(max_width) {
            let width = chunk.len();
            regions.clear();
            regions.resize(region_len, 0);
            starts.clear();
            chunk_out.clear();
            chunk_out.resize(width, keys.len() as u32);

            for (i, &(_, pool)) in chunk.iter().enumerate() {
                let (certified, required) =
                    certified_workspace_prefix_view(dom, pool, keys, chained, |region, row| {
                        let idx = region.0 as usize;
                        if idx < region_len {
                            regions[idx] |= 1u128 << (row * width + i);
                        }
                    });
                if required == 0 {
                    chunk_out[i] = 0;
                } else if certified < keys.len() {
                    starts.push((certified, 1u128 << i));
                }
            }

            if !starts.is_empty() {
                starts.sort_unstable_by_key(|&(depth, _)| std::cmp::Reverse(depth));
                dom.dir.prefix_region_matches(
                    keys,
                    chained,
                    &regions[..region_len],
                    width,
                    kinds,
                    starts,
                    chunk_out,
                );
            }

            for (&(id, _), &pages) in chunk.iter().zip(chunk_out.iter()) {
                out.push((id, pages));
            }
        }
    });

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::ClusterState;

    use crate::ids::NodeId;
    use keel_engine_protocol::Coverage;

    #[test]
    fn retried_growth_seals_the_slots_installed_by_the_replica_for_each_kind() {
        let cluster = ClusterState::default();
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 16,
            kinds: vec![
                ("a".into(), Coverage::EveryPage),
                ("b".into(), Coverage::EveryPage),
            ],
        };
        let (workspace, _) = cache.add_workspace(&domain, &[8, 8], None).unwrap();
        let keys = [PageKey(1), PageKey(2), PageKey(3), PageKey(4)];
        let mut req = AdmitParams {
            domain: &domain,
            workspace,
            dst_node: NodeId(1),
            keys: &keys,
            max_use_pages: 0,
            need_boundary: &[],
            total_pages: 1,
            private_slots: &[],
            snapshots: None,
            accounted_pages: 0,
        };
        let writer = cache.admit(&cluster, &req, |_, _| None).unwrap();
        let lease = writer.lease;
        let lost = cache.grow_owned(lease, Some(1), 2, false).unwrap();
        let retry = cache.grow_owned(lease, Some(1), 1, false).unwrap();
        let next = cache.grow_owned(lease, Some(2), 2, false).unwrap();
        let mut installed = writer.page_tables;
        for (i, (_, slots)) in installed.iter_mut().enumerate() {
            assert_eq!(retry[i].1[0], lost[i].1[0]);
            assert_eq!(next[i].1[0], lost[i].1[1]);
            slots.extend_from_slice(&retry[i].1);
            slots.extend_from_slice(&next[i].1);
        }
        for key in keys {
            cache.seal(lease, key, &[]).unwrap();
        }
        cache.release(lease).unwrap();
        req.max_use_pages = 4;
        req.total_pages = 4;
        let reader = cache.admit(&cluster, &req, |_, _| None).unwrap();
        assert_eq!(reader.page_tables, installed);
        cache.release(reader.lease).unwrap();
    }

    #[test]
    fn policy_reaches_existing_and_rebuilt_directories() {
        struct Discard;
        impl pages::EvictionPolicy for Discard {
            fn decide(&self, _: &pages::EvictionCandidate) -> pages::EvictionAction {
                pages::EvictionAction::TryDiscard
            }
        }
        let cluster = ClusterState::default();
        let mut cache = ClusterCache::new();
        let domain = CacheDomain {
            cache_compat: 19,
            page_tokens: 16,
            kinds: vec![("kv".into(), Coverage::EveryPage)],
        };
        let factory = EvictionFactory::new(|domain| {
            assert_eq!(domain.cache_compat, 19);
            Box::new(Discard)
        });
        for pass in 0..2 {
            let (host, regions) = cache
                .add_host_pool(&domain, &[(KindId(0), 1)], None)
                .unwrap();
            let (pool, mut workspace) = cache.add_workspace(&domain, &[1], Some(host)).unwrap();
            let key = PageKey(11);
            let req = AdmitParams {
                domain: &domain,
                workspace: pool,
                dst_node: NodeId(1),
                keys: &[key],
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 1,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            };
            let lease = cache.admit(&cluster, &req, |_, _| None).unwrap().lease;
            cache.seal(lease, key, &[]).unwrap();
            if pass == 0 {
                cache.set_eviction_factory(Some(factory.clone()));
            }
            cache.release(lease).unwrap();
            let result = cache.reclaim(
                &cluster,
                ReclaimPlan {
                    pool,
                    kind: KindId(0),
                    target_free: 1,
                    max_nodes: 1,
                },
            );
            assert_eq!(result.freed, 1);
            assert!(result.batches.is_empty() && result.blocked.is_none());
            let row = cache
                .pool_status(&cluster)
                .into_iter()
                .find(|s| s.pool == pool)
                .unwrap();
            assert_eq!(row.reclaim.eviction.discard_pages, 1);
            assert_eq!(row.reclaim.tickets_started, 0);
            assert!(!cache.has_page(&domain, key));
            workspace.extend(regions.into_iter().map(|(_, r)| r));
            cache.withdraw_regions(&workspace);
            cache.reclaim_idle_directories();
            assert!(cache.domains[0].pool_classes.is_empty());
        }
    }

    #[test]
    fn workspace_prefix_requires_every_kind_and_stops_at_a_local_gap() {
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 64,
            kinds: vec![
                ("a".into(), Coverage::EveryPage),
                ("b".into(), Coverage::EveryPage),
            ],
        };
        let (pool, _) = cache.add_workspace(&domain, &[16_384; 2], None).unwrap();
        let (other, _) = cache.add_workspace(&domain, &[16; 2], None).unwrap();
        let (_, native) = cache.global_to_native_pool[&pool];
        let (_, dst) = cache.global_to_native_pool[&other];
        let keys: Vec<_> = (1..=16_384).map(PageKey).collect();
        let admit = |dir: &mut pages::Directory, workspace, use_pages, new_pages| {
            dir.admit(&pages::Admit {
                keys: &keys,
                workspace,
                use_pages,
                new_pages,
                need: pages::KindSet::new(),
                private: &[],
                accounted: 0,
            })
            .unwrap()
        };
        let counts = |cache: &ClusterCache, keys: &[PageKey], chained| {
            use crate::ReplicaId;
            cache
                .domain_prefixes(
                    0,
                    keys,
                    [
                        (ReplicaId(4), pool),
                        (ReplicaId(8), other),
                        (ReplicaId(9), pool),
                    ]
                    .into_iter(),
                    chained,
                )
                .into_iter()
                .map(|(_, pages)| pages)
                .collect::<Vec<_>>()
        };
        let dir = &mut cache.domains[0].dir;
        let seed = admit(dir, native, 0, 16_384);
        for &key in &keys {
            dir.seal(seed, key, &[]).unwrap();
        }
        dir.release(seed).unwrap();
        assert_eq!(cache.workspace_prefix(&domain, pool, &keys, true), 16_384);
        for len in [0, 1, 2, 7, 16_384] {
            assert_eq!(
                counts(&cache, &keys[..len], true),
                [len as u32, 0, len as u32]
            );
            assert_eq!(
                cache.workspace_prefix(&domain, pool, &keys[..len], true),
                len as u32
            );
        }
        let mut broken = keys[..16].to_vec();
        broken[2] = PageKey(100_000);
        assert_eq!(cache.prefix_gap(&domain, &broken, 2), PrefixGap::Diverged);
        assert_eq!(
            cache.prefix_gap(&domain, &keys, 16_384),
            PrefixGap::Complete
        );
        assert_eq!(
            cache.prefix_gap(&domain, &broken[2..], 0),
            PrefixGap::Absent
        );
        assert_eq!(counts(&cache, &broken, false), [2, 0, 2]);
        assert_eq!(cache.workspace_prefix(&domain, pool, &broken, false), 2);
        assert_eq!(
            cache.prefix_local_contiguous(&domain, pool, &broken, 16, &[]),
            (2, 2)
        );
        let dir = &mut cache.domains[0].dir;
        let reader = admit(dir, native, 7, 0);
        let load = admit(dir, dst, 8, 0);
        dir.finish(dir.lease(load).unwrap().ticket().unwrap(), true)
            .unwrap();
        assert_eq!(counts(&cache, &keys, true), [7, 8, 7]);
        assert_eq!(cache.workspace_prefix(&domain, pool, &keys, true), 7);
        assert_eq!(cache.workspace_prefix(&domain, other, &keys, true), 8);
        assert_eq!(
            cache.prefix_local_contiguous(&domain, pool, &keys, 16_384, &[]),
            (16_384, 7)
        );
        let dir = &mut cache.domains[0].dir;
        dir.release(reader).unwrap();
        dir.release(load).unwrap();
        assert_eq!(cache.workspace_prefix(&domain, pool, &keys, true), 0);
    }

    #[test]
    fn shared_workspace_scan_intersects_kinds_and_honors_exclusions() {
        use crate::ReplicaId;
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 64,
            kinds: vec![
                ("a".into(), Coverage::EveryPage),
                ("checkpoint".into(), Coverage::Boundary),
                ("b".into(), Coverage::EveryPage),
            ],
        };
        let (owner, _) = cache.add_workspace(&domain, &[16; 3], None).unwrap();
        let (reader, regions) = cache.add_workspace(&domain, &[16; 3], None).unwrap();
        let keys: Vec<_> = (1..=8).map(PageKey).collect();
        for (pool, depth) in [(owner, 8), (reader, 6)] {
            let workspace = cache.global_to_native_pool[&pool].1;
            let dir = &mut cache.domains[0].dir;
            let mut admit = |keys: &[PageKey], use_pages, new_pages| {
                let lease = dir
                    .admit(&pages::Admit {
                        keys,
                        workspace,
                        use_pages,
                        new_pages,
                        need: pages::KindSet::new(),
                        private: &[],
                        accounted: 0,
                    })
                    .unwrap();
                if use_pages > 0 {
                    dir.finish(dir.lease(lease).unwrap().ticket().unwrap(), true)
                        .unwrap();
                }
                for &key in &keys[use_pages as usize..] {
                    dir.seal(lease, key, &[]).unwrap();
                }
            };
            let used = if pool == owner { 0 } else { depth };
            admit(&keys[..depth as usize], used, depth - used);
            // Certify a different branch so the shared chain needs an exact scan.
            admit(&[PageKey(100 + depth as u128)], 0, 1);
        }
        let check = |cache: &ClusterCache, a, b| {
            for width in [2, 32, 33, 70] {
                let candidates =
                    (0..width).map(|i| (ReplicaId(i), if i % 2 == 0 { owner } else { reader }));
                let expected: Vec<_> = (0..width)
                    .map(|i| (ReplicaId(i), if i % 2 == 0 { a } else { b }))
                    .collect();
                assert_eq!(cache.domain_prefixes(0, &keys, candidates, true), expected);
            }
        };
        check(&cache, 8, 6);
        let epoch = cache.mutation_epoch(&domain);
        // Growing scratch cannot transfer owner bits to a fresh workspace.
        let (empty, _) = cache.add_workspace(&domain, &[2; 3], None).unwrap();
        assert_ne!(cache.mutation_epoch(&domain), epoch);
        let candidates = [(ReplicaId(0), empty), (ReplicaId(1), owner)];
        let expected = [(ReplicaId(0), 0), (ReplicaId(1), 8)];
        cache.domain_prefixes_slice(
            0,
            &keys,
            &[(ReplicaId(0), owner), (ReplicaId(1), reader)],
            true,
        );
        let (extra, _) = cache.add_workspace(&domain, &[2; 3], None).unwrap();
        assert_eq!(
            cache.domain_prefixes_slice(0, &keys, &candidates, true),
            expected
        );
        assert_eq!(cache.workspace_prefix(&domain, extra, &keys, false), 0);
        cache.domains[0].regions.0.resize(4097, None);
        check(&cache, 8, 6);
        let region = regions[2];
        let native = cache.global_to_native_region[&region].1;
        let index = cache.domains[0]
            .dir
            .replicas(keys[3])
            .unwrap()
            .find(|slot| slot.region() == native)
            .unwrap()
            .index();
        cache.exclude_extent(region, index..index + 1).unwrap();
        check(&cache, 3, 3);
        cache.withdraw_regions(&[region]);
        check(&cache, 8, 0);
    }

    #[test]
    fn retired_frontier_writer_is_fenced_across_domain_replacement() {
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 16,
            kinds: vec![("state".into(), Coverage::Handoff)],
        };
        let (_, mut regions) = cache.add_workspace(&domain, &[1], None).unwrap();
        let register = |cache: &mut ClusterCache, node| {
            cache
                .register_frontier_pool(
                    &domain,
                    NodeId(node),
                    CacheTier::HostPool,
                    2,
                    128,
                    512,
                    &[KindId(0)],
                )
                .unwrap()
        };
        let (old_pool, host) = register(&mut cache, 1);
        regions.extend(host.iter().map(|&(_, id)| id));
        let req = pages::ReserveFrontierReq {
            point: pages::FrontierPoint::Prompt,
            scope: 1,
            format: 1,
            tp_layout: pages::TpLayout {
                rank_count: 1,
                layout_tag: 0,
            },
            position: 1,
            epoch: 1,
            preferred_tier: pages::FrontierRouteTier::HostPool,
            preferred_node: None,
            allow_host_pool_fallback: false,
        };
        let (pages::ReserveFrontierOutcome::Reserved(old), _) =
            cache.reserve_frontier(&domain, req).unwrap()
        else {
            panic!()
        };
        cache.invalidate_frontier_node(NodeId(1), true);
        cache.withdraw_regions(&regions);
        cache.reclaim_idle_directories();
        assert_eq!(
            cache.frontier_metrics().allocated_frontier_bytes_host_pool,
            0
        );
        let (new_pool, new_host) = register(&mut cache, 2);
        assert_ne!(new_pool, old_pool);
        assert_eq!(
            cache.frontier_metrics().allocated_frontier_bytes_host_pool,
            512
        );
        assert_eq!(
            cache.frontier_metrics().allocated_frontier_groups_host_pool,
            2
        );
        let (pages::ReserveFrontierOutcome::Reserved(new), _) =
            cache.reserve_frontier(&domain, req).unwrap()
        else {
            panic!()
        };
        cache.finish_frontier_writer_fence(&domain, old).unwrap();
        assert!(cache.region_busy(new_host[0].1));
        cache.abort_frontier_write(&domain, new, true).unwrap();
        assert!(!cache.region_busy(new_host[0].1));
        assert!(!cache.domains[0].dir.frontiers().has_pending_access());
    }

    #[test]
    fn idle_checkpoint_allows_one_decode_admission_without_overstating_free_slots() {
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 16,
            kinds: vec![("state".into(), Coverage::Handoff)],
        };
        let (pool, _) = cache.add_workspace(&domain, &[1], None).unwrap();
        let cluster = ClusterState::default();
        let req = AdmitParams {
            domain: &domain,
            workspace: pool,
            dst_node: NodeId(1),
            keys: &[],
            max_use_pages: 0,
            need_boundary: &[],
            total_pages: 0,
            private_slots: &[(KindId(0), 1)],
            snapshots: None,
            accounted_pages: 0,
        };
        let first = cache.admit(&cluster, &req, |_, _| None).unwrap();
        let idx = cache.lease_to_domain[&first.lease];
        let dom = &mut cache.domains[idx];
        let lease = dom.leases[&first.lease];
        let state = dom.dir.lease(lease).unwrap().private()[0];
        let key = pages::catalog::CheckpointKey::new(1, 1, 2, None, &[5, 6], None);
        let id = dom
            .dir
            .checkpoint(lease, key, &[], &[state], true, None)
            .unwrap();
        cache.release(first.lease).unwrap();
        assert_eq!(cache.pool_handoff_available(pool), Some(0));
        assert_eq!(cache.handoff_capacity(pool), Some(1));
        let read = cache.domains[idx].dir.read_checkpoint(id, key).unwrap().0;
        assert_eq!(cache.handoff_capacity(pool), Some(0));
        cache.domains[idx].dir.finish_checkpoint_read(read).unwrap();
        let second = cache.admit(&cluster, &req, |_, _| None).unwrap();
        assert_eq!(cache.checkpoint_count(pool), 0);
        assert_eq!(cache.handoff_capacity(pool), Some(0));
        cache.release(second.lease).unwrap();
    }

    #[test]
    fn release_handoff_slots_frees_handoff_state_while_keeping_decode_lease_live() {
        let cluster = ClusterState::default();
        let mut cache = ClusterCache::default();

        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 16,
            kinds: vec![
                ("kv".into(), Coverage::EveryPage),
                ("handoff_state".into(), Coverage::Handoff),
            ],
        };

        // Workspace has 32 KV pages but ONLY 2 handoff_slots!
        let (pool_id, _regions) = cache
            .add_workspace(&domain, &[32, 2], None)
            .expect("add workspace");
        let node_id = NodeId(1);
        let private_handoff = vec![(KindId(1), 1u32)];
        let mut active_leases = Vec::new();

        // Admit 4 concurrent decode leases sequentially, releasing each lease's Handoff slot
        // right after simulated `SlotOp::LoadState` completes! Without early release, lease #3
        // would fail with `ClusterCacheError::Exhausted` on kind 1 (`handoff_state`).
        for i in 0..4u128 {
            let admitted = cache
                .admit(
                    &cluster,
                    &AdmitParams {
                        domain: &domain,
                        workspace: pool_id,
                        dst_node: node_id,
                        keys: &[PageKey(i + 1)],
                        max_use_pages: 0,
                        need_boundary: &[],
                        total_pages: 2,
                        private_slots: &private_handoff,
                        snapshots: None,
                        accounted_pages: 1,
                    },
                    |_, _| None,
                )
                .unwrap_or_else(|e| panic!("admit lease {i} failed: {e:?}"));
            assert_eq!(admitted.private_slots.len(), 1);
            // Release Handoff slot after LoadState completes; must return 1, and be idempotent.
            assert_eq!(cache.release_handoff_slots(admitted.lease).unwrap(), 1);
            assert_eq!(cache.release_handoff_slots(admitted.lease).unwrap(), 0);
            active_leases.push(admitted.lease);
        }
        assert_eq!(active_leases.len(), 4);

        // Final release of all 4 active leases must succeed cleanly without double-free.
        for lease in active_leases {
            cache.release(lease).expect("final release");
        }
    }

    #[test]
    fn reclaim_skips_withdrawn_eviction_target_region_without_panicking() {
        let cluster = ClusterState::default();
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 16,
            kinds: vec![("kv".into(), Coverage::EveryPage)],
        };
        let (downstream, downstream_regions) = cache
            .add_host_pool(&domain, &[(KindId(0), 4)], None)
            .unwrap();
        let downstream_rids: Vec<RegionId> =
            downstream_regions.into_iter().map(|(_, r)| r).collect();
        let (upstream, _upstream_regions) = cache
            .add_workspace(&domain, &[4], Some(downstream))
            .unwrap();

        let admitted = cache
            .admit(
                &cluster,
                &AdmitParams {
                    domain: &domain,
                    workspace: upstream,
                    dst_node: NodeId(1),
                    keys: &[PageKey(1), PageKey(2)],
                    max_use_pages: 0,
                    need_boundary: &[],
                    total_pages: 2,
                    private_slots: &[],
                    snapshots: None,
                    accounted_pages: 2,
                },
                |_, _| None,
            )
            .unwrap();
        cache.seal(admitted.lease, PageKey(1), &[]).unwrap();
        cache.seal(admitted.lease, PageKey(2), &[]).unwrap();
        cache.release(admitted.lease).unwrap();

        // The upstream eviction chain still points at the native pool.
        cache.withdraw_regions(&downstream_rids);

        let outcome = cache.reclaim(
            &cluster,
            ReclaimPlan {
                pool: upstream,
                kind: KindId(0),
                target_free: 4,
                max_nodes: 16,
            },
        );
        assert!(outcome.batches.is_empty());
        assert_eq!(cache.reclaim_stats(upstream).scans, 1);
    }

    #[test]
    fn asymmetric_extent_opens_only_after_the_matching_fence() {
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 16,
            kinds: vec![("kv".into(), Coverage::EveryPage)],
        };
        let base = 491_520;
        let total = 688_128;
        let (pool, regions) = cache.add_workspace(&domain, &[total], None).unwrap();
        cache
            .install_extents(&regions, &[total], &[base], &[base], false)
            .unwrap();
        let rid = regions[0];
        let g = cache.mapping_generation(rid).unwrap();
        assert_eq!(cache.pool_kind_quota(pool, KindId(0)), Some(base));
        assert!(cache.include_extent(rid, g, false).is_none());
        assert!(cache.include_extent(rid, g + 1, true).is_none());
        assert_eq!(cache.pool_available_min(pool), Some(base));
        cache.include_extent(rid, g, true).unwrap();
        assert_eq!(cache.pool_available_min(pool), Some(total));
        let shrink = cache.exclude_extent(rid, base..total).unwrap();
        assert!(cache.extent_drained(rid, shrink));
        assert!(cache.include_extent(rid, g, true).is_none());
        assert_eq!(cache.pool_available_min(pool), Some(base));
    }

    #[test]
    fn extent_installation_rejects_stale_kinds_before_closing_any_region() {
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 16,
            kinds: vec![
                ("a".into(), Coverage::EveryPage),
                ("b".into(), Coverage::EveryPage),
            ],
        };
        let (pool, regions) = cache.add_workspace(&domain, &[4, 4], None).unwrap();
        let before = cache.mapping_generation(regions[0]);
        assert!(
            cache
                .install_extents(&regions[..1], &[4, 4], &[2, 2], &[], true)
                .is_err()
        );
        cache.withdraw_regions(&regions[1..]);
        assert!(
            cache
                .install_extents(&regions, &[4, 4], &[2, 2], &[], true)
                .is_err()
        );
        assert_eq!(cache.mapping_generation(regions[0]), before);
        assert!(cache.extent_bases.is_empty());
        assert_eq!(cache.pool_quota(pool), Some(4));
    }

    #[test]
    fn retired_slots_do_not_resolve_against_replacement_workspace() {
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 16,
            kinds: vec![("kv".into(), Coverage::EveryPage)],
        };
        let (pool, regions) = cache.add_workspace(&domain, &[4], None).unwrap();
        cache
            .install_extents(&regions, &[4], &[2], &[], false)
            .unwrap();
        let (idx, native) = cache.global_to_native_region[&regions[0]];
        let old = pages::SlotId::new(native, 0);
        cache.retire_workspace_regions(pool, &regions);
        let fresh = cache
            .replace_workspace_regions(&domain, pool, &[4])
            .unwrap();
        let (_, new) = cache.global_to_native_region[&fresh[0]];
        let dom = &cache.domains[idx];
        assert!(dom.slot(old).is_none());
        assert_eq!(
            dom.slot(pages::SlotId::new(new, 0)).unwrap().region,
            fresh[0]
        );
        assert!(!cache.extent_bases.contains_key(&regions[0]));
    }

    #[test]
    fn missing_private_region_rolls_back_the_entire_admission() {
        let cluster = ClusterState::default();
        let mut cache = ClusterCache::default();
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 16,
            kinds: vec![
                ("kv".into(), Coverage::EveryPage),
                ("state".into(), Coverage::Handoff),
            ],
        };
        let (pool, regions) = cache.add_workspace(&domain, &[4, 4], None).unwrap();
        let (idx, native) = cache.global_to_native_region[&regions[1]];
        cache.domains[idx].regions.remove(native);
        let result = cache.admit(
            &cluster,
            &AdmitParams {
                domain: &domain,
                workspace: pool,
                dst_node: NodeId(1),
                keys: &[],
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 1,
                private_slots: &[(KindId(1), 1)],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        );
        assert!(matches!(result, Err(ClusterCacheError::Broken)));
        assert_eq!(cache.live_lease_count(), 0);
        assert_eq!(cache.region_used(regions[0], Some(pool)), 0);
        assert_eq!(cache.region_used(regions[1], Some(pool)), 0);
        cache.domains[idx].dir.check_invariants().unwrap();
    }
}
