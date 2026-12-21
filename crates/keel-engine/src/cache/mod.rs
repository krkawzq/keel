//! Cache control protocol and its embedded implementation.

mod local;
use keel_engine_protocol::Capabilities;
use keel_pages::catalog::CheckpointKey;
use keel_scheduling::kv::ResumeInput;

pub(crate) fn checkpoint_key(
    caps: &Capabilities,
    req: &crate::Request,
    keys: &[Key],
    position: u64,
) -> Option<CheckpointKey> {
    ResumeInput::new(caps, &req.tenant, &req.tokens, keys, &req.media).key(position)
}

pub(crate) fn checkpoint_keys(
    cache: &dyn CacheControl,
    caps: &Capabilities,
    req: &crate::Request,
    keys: &[Key],
) -> Vec<CheckpointKey> {
    if !keel_scheduling::kv::can_checkpoint(caps)
        || !keel_scheduling::kv::can_restore(&req.sampling)
    {
        return Vec::new();
    }
    let input = ResumeInput::new(caps, &req.tenant, &req.tokens, keys, &req.media);
    cache
        .checkpoint_positions(input.scope, input.format, input.max_position())
        .into_iter()
        .filter(|&p| input.valid(p))
        .filter_map(|p| input.key(p))
        .collect()
}

pub use keel_engine_protocol::KindId;
pub use keel_pages::{PhysicalUsage, SealProgress, SealReject, Usage};
pub use keel_scheduling::prefix::{
    CacheDomain as Domain, KeySalt, extend_page_keys_split, next_key, page_keys,
};
pub use local::{LocalCache, PageRecord, PoolStats};

/// Identifies one cache region, shared by all its ranks.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct RegionId(pub u32);

/// Identifies one allocation and eviction pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolId(pub u32);

/// A logical slot in a region. Grouped fixed pages map the index to one
/// participating rank group. Byte-backed objects carry their exact extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotRef {
    pub span: Option<keel_pages::pool::Span>,
    /// Region containing the slot.
    pub region: RegionId,
    /// Slot index within the region.
    pub index: u32,
}

/// Identifies a live request lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LeaseId(pub u64);

/// Identifies a pending cache transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TicketId(pub u64);

pub use keel_pages::PageKey as Key;

/// How slots in an eviction pool are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolClass {
    /// Engine-owned compute slots.
    Workspace,
    /// Slots that preserve copies between requests.
    Persistent,
}

/// Quotas and eviction destination of a pool.
#[derive(Debug, Clone)]
pub struct PoolSpec {
    /// Allocation class.
    pub class: PoolClass,
    /// Reserved slot counts by region.
    pub quotas: Vec<(RegionId, u32)>,
    /// Destination for evicted pages.
    pub next: Option<PoolId>,
}

/// Inputs for atomically provisioning an engine workspace.
#[derive(Debug, Clone)]
pub struct WorkspaceSpec {
    /// Slot counts in KindId order.
    pub kinds: Vec<u32>,
    /// Destination for evicted pages.
    pub next: Option<PoolId>,
}

/// Pool and region identifiers of an engine workspace.
#[derive(Debug, Clone)]
pub struct Workspace {
    /// The pool to admit requests into.
    pub pool: PoolId,
    /// One region per kind, in KindId order.
    pub regions: Vec<RegionId>,
}

/// Repairs performed after a set of regions was lost.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FailReport {
    /// Number of physical copies lost.
    pub copies_lost: u32,
    /// Number of logical pages removed.
    pub pages_removed: u32,
    /// Number of affected leases broken.
    pub leases_broken: u32,
}

/// Policy for consuming a cached prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// Use the longest usable prefix up to a limit.
    Best {
        /// Maximum number of cached pages to use.
        max: u32,
    },
    /// Require the specified prefix, including all its boundary kinds.
    Exactly(u32),
}

/// Number of entries to allocate in each EveryPage table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageGrant {
    /// Allocate this many additional entries after the hit.
    Additional(u32),
    /// Fill each table to this length, including cached entries.
    Total(u32),
}

/// Snapshot capacity reserved during admission, after the hit is known.
#[derive(Debug, Clone, Copy)]
pub struct BoundaryGrant {
    /// Snapshot period in full pages, or zero.
    pub every: u32,
    /// Reserve a slot for a final nonperiodic snapshot.
    pub last: bool,
    /// Maximum number of full pages the sequence can seal.
    pub max_full: u32,
}

impl BoundaryGrant {
    pub(crate) fn slots(self, prefix: u32, pages: u32) -> u32 {
        let end = pages.min(self.max_full);
        let periodic = end
            .checked_div(self.every)
            .unwrap_or(0)
            .saturating_sub(prefix.checked_div(self.every).unwrap_or(0));
        periodic + u32::from(self.last && periodic < end.saturating_sub(prefix))
    }
}

/// Atomic request for a cached prefix and writable workspace.
#[derive(Debug, Clone, Copy)]
pub struct AdmitReq<'a> {
    pub checkpoint: Option<&'a [CheckpointKey]>,
    /// Destination workspace.
    pub workspace: PoolId,
    /// Chained keys of full input pages.
    pub keys: &'a [Key],
    /// Policy for truncating the cached prefix.
    pub use_pages: Use,
    /// Boundary kinds required at the selected hit.
    pub need: &'a [KindId],
    /// Per-kind page table allocation.
    pub new_pages: PageGrant,
    /// Additional private slots outside the page table.
    pub private: &'a [(KindId, u32)],
    /// Optional private capacity for Boundary snapshots.
    pub snapshots: Option<BoundaryGrant>,
    /// Prefix pages already counted by this request's previous leases.
    pub accounted: u32,
}

/// Who is responsible for writing a prefix component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadSource {
    /// This lease must copy from the readable source slot.
    Own(SlotRef),
    /// Another lease owns the transfer ticket for this component.
    Shared(TicketId),
}

/// A required prefix component and its workspace destination.
#[derive(Debug, Clone, Copy)]
pub struct LoadPlan {
    /// Zero-based logical page index.
    pub page: u32,
    /// Component kind to copy.
    pub kind: KindId,
    /// Source slot or shared ticket, according to who initiates the copy.
    pub source: LoadSource,
    /// Reserved destination slot.
    pub dst: SlotRef,
}

/// An admitted lease and its workspace assignments.
#[derive(Debug, Clone)]
pub struct Admitted {
    pub restore_pos: Option<u64>,
    pub restore_plan: Option<keel_scheduling::kv::RestorePlan>,
    pub restore_loads: Vec<crate::LogicalCopy>,
    /// The lease to release when workspace access ends.
    pub lease: LeaseId,
    /// Number of cached full pages used.
    pub pages: u32,
    /// One table for each EveryPage kind, in KindId order.
    pub tables: Vec<Vec<SlotRef>>,
    /// Selected prefix boundary slots, by kind.
    pub boundary: Vec<(KindId, SlotRef)>,
    /// Private grants in logical use order, by kind.
    pub private: Vec<(KindId, SlotRef)>,
    /// Components that must be loaded, including shared loads.
    pub loads: Vec<LoadPlan>,
    /// Ticket for copies initiated by this lease, if any.
    pub ticket: Option<TicketId>,
    /// This lease's usage at admission, included in the total returned by release.
    pub usage: Usage,
}

/// Readiness of an admitted lease's cache loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadStatus {
    /// At least one required ticket is still pending.
    Waiting,
    /// All required cache components are ready.
    Ready,
    /// A load failed or the lease is no longer usable.
    Failed,
}

/// Watermark and work budget for one reclaim call.
#[derive(Debug, Clone, Copy)]
pub struct ReclaimReq {
    /// Pool to reclaim.
    pub pool: PoolId,
    /// Kind whose free space is targeted.
    pub kind: KindId,
    /// Desired free slots, counting moves out of the pool.
    pub target_free: u32,
    /// Maximum number of nodes to consider.
    pub max_nodes: u32,
}

/// One copy in a cache migration ticket.
#[derive(Debug, Clone, Copy)]
pub struct MovePlan {
    pub page: u32,
    pub kind: KindId,
    /// Ticket shared by the copies of one migration.
    pub ticket: TicketId,
    /// Readable source.
    pub src: SlotRef,
    /// Reserved destination.
    pub dst: SlotRef,
}

/// Cache reclaim result and any copies the caller must perform.
#[derive(Debug, Default)]
pub struct Reclaim {
    /// All planned migration copies.
    pub moves: Vec<MovePlan>,
    /// Number of nodes considered.
    pub nodes: u32,
    /// Slots of the requested kind freed immediately.
    pub freed: u32,
    /// Logical pages removed.
    pub pages_removed: u32,
    /// Downstream pool needing reclaim before further eviction.
    pub blocked: Option<PoolId>,
}

/// Cache control error, independent of the cache implementation.
#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    /// The engine belongs to another cache domain.
    #[error("incompatible cache domain")]
    Domain,
    /// The requested prefix is missing or incomplete.
    #[error("requested prefix is not cached")]
    NotCached,
    /// The workspace cannot currently supply sufficient slots.
    #[error("{pool:?}, {kind:?}: requested {requested} slots, {available} available")]
    Exhausted {
        /// Pool that could not supply the grant.
        pool: PoolId,
        /// Kind that ran out of room.
        kind: KindId,
        /// Requested slot count.
        requested: u32,
        /// Available slot count.
        available: u32,
    },
    /// A region failure invalidated the lease or transfer.
    #[error("cache lease or transfer is broken")]
    Broken,
    /// The lease no longer exists.
    #[error("unknown lease")]
    UnknownLease,
    /// The transfer ticket no longer exists or is of the wrong class.
    #[error("unknown ticket")]
    UnknownTicket,
    /// Invalid cache configuration.
    #[error("invalid cache configuration: {0}")]
    Config(String),
    /// The directory cannot address more physical slots.
    #[error("too many slots")]
    TooManySlots,
    /// The directory cannot allocate another pool ID.
    #[error("too many pools")]
    TooManyPools,
    /// The operation did not meet a cache invariant.
    #[error("invalid cache operation: {0}")]
    Operation(String),
}

/// Master-side cache operations used by a replica.
pub trait CacheControl: Send + Sync {
    /// Stable identity of the directory allocating workspace and region IDs.
    /// Store one fresh token per directory. Wrappers of the same directory
    /// must return that directory's token, including after a move.
    fn workspace_owner(&self) -> &std::sync::Arc<()>;
    fn configure_schema(&self, caps: &Capabilities) -> Result<(), CacheError>;
    fn commit_span(&self, lease: LeaseId, slot: SlotRef) -> Result<(), CacheError>;
    fn checkpoint_positions(&self, scope: u128, format: u128, max: u64) -> Vec<u64>;
    fn retain_checkpoint(
        &self,
        lease: LeaseId,
        key: CheckpointKey,
        keys: &[Key],
        states: &[(KindId, SlotRef)],
    ) -> Result<(), CacheError>;
    /// Returns the compatible engine domain.
    fn domain(&self) -> &Domain;
    /// Signals workspace or shared-load progress to a polling replica.
    fn subscribe(&self, _waker: std::sync::Weak<keel_engine_protocol::Notifier>) {}
    fn mapping_generation(&self, _region: RegionId) -> Option<u64> {
        None
    }
    fn exclude_extent(&self, _region: RegionId, _range: std::ops::Range<u32>) -> Option<u64> {
        None
    }
    fn extent_drained(&self, _region: RegionId, _generation: u64) -> bool {
        false
    }
    fn include_extent(&self, _region: RegionId, _generation: u64, _fenced: bool) -> Option<u64> {
        None
    }
    /// Registers a region of one kind.
    fn add_region(&self, kind: KindId, slots: u32) -> Result<RegionId, CacheError>;
    /// Creates a pool with the specified quotas and eviction chain.
    fn add_pool(&self, spec: &PoolSpec) -> Result<PoolId, CacheError>;
    /// Registers per-kind regions and creates an engine workspace pool.
    fn add_workspace(&self, spec: &WorkspaceSpec) -> Result<Workspace, CacheError>;
    /// Removes lost regions and repairs affected cache paths.
    fn fail_regions(&self, regions: &[RegionId]) -> FailReport;
    /// Selects and pins a prefix, allocates grants, and plans any loads.
    fn admit(&self, req: &AdmitReq<'_>) -> Result<Admitted, CacheError>;
    /// Appends entries to every EveryPage table and returns the new entries.
    fn grow(&self, lease: LeaseId, pages: u32) -> Result<Vec<Vec<SlotRef>>, CacheError>;
    /// Grants more private slots of the given kind.
    fn alloc_private(
        &self,
        lease: LeaseId,
        kind: KindId,
        n: u32,
    ) -> Result<Vec<SlotRef>, CacheError>;
    /// Releases private slots of `kind` currently held by `lease` while keeping the lease live.
    fn release_private(&self, _lease: LeaseId, _kind: KindId) -> Result<usize, CacheError> {
        Ok(0)
    }
    /// Registers the next full page and its available boundary state.
    fn seal(&self, lease: LeaseId, key: Key, boundary: &[SlotRef]) -> Result<(), CacheError>;
    /// Records the number of full prompt pages (`prompt_tokens / page_tokens`) for `lease`
    /// so `generated_pages_sealed` counts only newly generated or mixed pages (`>= prompt_full_pages`).
    fn set_lease_prompt_full_pages(&self, _lease: LeaseId, _prompt_full_pages: u32) {}
    /// Registers a bounded, idempotent range of physical pages using the canonical chain policy.
    fn seal_range(
        &self,
        lease: LeaseId,
        start_depth: u32,
        predecessor: Option<Key>,
        _predecessor_incarnation: Option<u64>,
        pages: &[(Key, &[SlotRef])],
        _canonical: bool,
    ) -> SealProgress {
        let mut depth = start_depth;
        let mut key = predecessor;
        for (i, &(k, boundary)) in pages.iter().enumerate() {
            if self.seal(lease, k, boundary).is_err() {
                return SealProgress {
                    depth,
                    key,
                    incarnation: 0,
                    rejected_at: Some((start_depth + i as u32, SealReject::Broken)),
                };
            }
            depth += 1;
            key = Some(k);
        }
        SealProgress {
            depth,
            key,
            incarnation: 0,
            rejected_at: None,
        }
    }
    /// Acknowledges a load ticket after all of its accesses have completed.
    fn loaded(&self, ticket: TicketId, ok: bool) -> Result<(), CacheError>;
    /// Checks whether both owned and shared cache loads are ready for this lease.
    fn load_status(&self, lease: LeaseId) -> LoadStatus;
    /// For wait telemetry, exclude the lease's own transfer when ticket detail is available.
    fn shared_load_pending(&self, lease: LeaseId, _own: Option<TicketId>) -> bool {
        self.load_status(lease) == LoadStatus::Waiting
    }
    /// Reads current usage while a lease stays live.
    fn lease_usage(&self, _lease: LeaseId) -> Option<Usage> {
        None
    }
    /// Ends a lease after all accesses to it have completed and returns its total usage.
    fn release(&self, lease: LeaseId) -> Result<Usage, CacheError>;
    /// Plans reclamation at a pool's watermark.
    fn reclaim(&self, req: &ReclaimReq) -> Reclaim;
    /// Acknowledges a migration ticket after all of its accesses have completed.
    fn moved(&self, ticket: TicketId, ok: bool) -> Result<(), CacheError>;
    /// Returns `true` when dedicated host frontier retention pools are active on this cache.
    fn has_frontier_pools(&self) -> bool {
        false
    }
    /// Plans and pins an optional host frontier restore for a local-cache lease.
    #[allow(clippy::too_many_arguments)]
    fn plan_local_frontier_restore(
        &self,
        _lease: LeaseId,
        _caps: &Capabilities,
        _tenant: &[u8],
        _tokens: &[u32],
        _page_keys: &[Key],
        _media: &[keel_scheduling::prefix::MediaInput],
        _matched_pages: u32,
    ) -> Option<(
        keel_scheduling::kv::RestorePlan,
        Vec<crate::LogicalCopy>,
        Option<keel_pages::FrontierTier>,
    )> {
        None
    }
    /// Completes or aborts a local-cache optional frontier read (recording executed hits only on `ok`).
    fn complete_local_frontier_read(
        &self,
        _lease: LeaseId,
        _plan: Option<&keel_scheduling::kv::RestorePlan>,
        _matched_pages: u32,
        _tier: Option<keel_pages::FrontierTier>,
        _ok: bool,
        _payload_bytes: u64,
    ) {
    }
    /// Reserves a host frontier group on this local cache and prepares the logical copies + commit metadata.
    #[allow(clippy::too_many_arguments)]
    fn reserve_local_frontier_capture(
        &self,
        _caps: &Capabilities,
        _point: keel_pages::FrontierPoint,
        _epoch: u64,
        _position: u64,
        _required_sealed_depth: u32,
        _tail_len: u32,
        _tail_slots: &[(KindId, SlotRef)],
        _state_slots: &[(KindId, SlotRef)],
        _page_keys: &[Key],
        _tokens: &[u32],
        _media: &[keel_scheduling::prefix::MediaInput],
        _tenant: &[u8],
        _intervals: keel_pages::GroupIntervals,
        _residual: keel_pages::ResidualValidity,
    ) -> Option<(
        keel_pages::FrontierReservation,
        Vec<crate::LogicalCopy>,
        keel_pages::FrontierCommit,
    )> {
        None
    }
    fn begin_local_spill(
        &self,
        _pool: keel_pages::FrontierPoolId,
    ) -> Option<(keel_pages::FrontierMoveId, Vec<crate::LogicalCopy>)> {
        None
    }
    fn finish_local_spill(&self, _id: keel_pages::FrontierMoveId, _ok: bool) {}

    /// Finalizes (commits or aborts) a local-cache host frontier capture after its host DMA copy completes.
    fn finish_local_frontier_capture(
        &self,
        _lease: LeaseId,
        _reservation: keel_pages::FrontierReservation,
        _commit: Option<keel_pages::FrontierCommit>,
        _required_sealed_depth: u32,
        _ok: bool,
    ) {
    }
}
