//! Compressed prefix indexes and a physical KV cache directory
//! (`docs/components/pages.md`).
//!
//! [`topology::PrefixTree`] attaches typed metadata to scoped ranges with
//! independent local and global recency. [`PrefixIndex`] inlines small values.
//! Both operate independently of physical residency.
//!
//! Tokens are cached in pages identified by chained keys
//! ([`PageKey`]). The [`Directory`] records which pages exist, where each
//! copy lives ([`SlotId`] in a fixed or byte-backed region), which slots are
//! free, and how pages age through a chain of pools (workspace, host copy,
//! host shared, storage). It never moves bytes: it hands out page tables,
//! loads and logically anchored moves, and the caller maps slots to transport
//! locations and acknowledges transfers with [`Directory::finish`].
//!
//! - Compressed prefix tree; splitting a segment redistributes the leases
//!   stopping in it so pins immediately reflect their paths.
//! - Unpinned nodes are evicted down the pool hierarchy, one segment at a
//!   time. Each pool parks nodes that its reclaim path must skip.
//! - Each page/kind has one owner across all tiers. A successful promotion
//!   or seal retires the old slot when its last physical reader exits,
//!   unless a bounded workspace or persistent backup retains it.
//! - Leases share in-flight loads of the same component into a workspace.
//! - Placement, watermarks and pool chains come from the caller.
//! - Single owner: every operation takes `&mut self`; the caller decides on a
//!   lock or a dedicated thread.
//!
//! `Geometry` (feature `geometry`, on by default) is an optional helper that
//! maps slot indices of a regular layout to transport locations.

#[cfg(feature = "serde")]
mod slab;
#[cfg(feature = "serde")]
use slab::Slab;
#[cfg(not(feature = "serde"))]
type Slab<T> = Vec<T>;

pub mod catalog;
mod directory;
#[cfg(feature = "serde")]
pub use directory::migration::precopy::{DirectoryCopy, FrozenDirectory};
mod eviction;
pub mod frontier;
mod index;
pub mod topology;
#[cfg(feature = "serde")]
pub use index::{FrozenPrefix, PrefixCopy};
pub use index::{IndexReclaim, IndexSize, PrefixIndex};
use topology::{lru, prefix};
#[cfg(feature = "geometry")]
mod geometry;
mod ids;
mod key;
mod placement;
pub mod pool;

pub use directory::{
    Admit, ByteQuota, ConfigError, Directory, Evacuate, Evacuated, Event, Failed, Hit, LeaseView,
    Load, Locations, MigrationOptions, Move, PageView, PhysicalUsage, PoolClass, PoolSpec,
    PoolStats, ReadView, Reclaim, ReclaimProgress, Reclaimed, ReplicaSlots, RestoreError,
    RestoreReport, Restored, SealProgress, SealReject, SlotState, SnapshotError, Usage,
};
pub use eviction::{
    EvictionAction, EvictionCandidate, EvictionPolicy, EvictionStats, IdleExpiration,
};
pub use frontier::{
    CommitOutcome, CutWitness, ExactCutKey, FrontierAnchor, FrontierCandidate, FrontierCommit,
    FrontierDirectory, FrontierError, FrontierGroupId, FrontierLookupQuery, FrontierMetrics,
    FrontierMoveGrant, FrontierMoveId, FrontierNodeId, FrontierPoint, FrontierPoolId,
    FrontierPoolSpec, FrontierPoolStats, FrontierReadGrant, FrontierReadPin, FrontierRecord,
    FrontierReservation, FrontierRouteTier, FrontierSlotAlloc, FrontierState, FrontierTier,
    FrontierTransferQueues, GroupIntervals, MAX_FRONTIER_WITNESSES, MAX_INDEXED_ANCHORS,
    ReserveFrontierOutcome, ReserveFrontierReq, ResidualValidity, SkipReason, TpLayout,
    TransferLane, TransferLaneCounters, ValidInterval, WitnessDigest, build_witnesses,
    seed_witness, step_witness,
};
#[cfg(feature = "geometry")]
pub use geometry::{Geometry, Part};
pub use ids::{Coverage, KindId, KindSet, LeaseId, PinId, PoolId, RegionId, SlotId, Ticket};
pub use key::{PageKey, Salt, chain};
pub use placement::{Candidate, DefaultPlacement, Placement};

/// An operation that could not be carried out; the directory is unchanged
/// unless the variant says otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Invalid span address, owner, or valid byte count.
    #[error("invalid span commit for {0:?}")]
    InvalidSpan(SlotId),
    /// The lease has ended or was never issued.
    #[error("unknown lease")]
    UnknownLease,
    /// The pin has ended or was never issued.
    #[error("unknown pin")]
    UnknownPin,
    /// The ticket has finished or was never issued.
    #[error("unknown ticket")]
    UnknownTicket,
    /// A region failure cut the lease's path; it can only be released.
    #[error("broken lease")]
    Broken,
    /// The lease has no page-table entry for its next page; grow it first.
    #[error("no page-table entry to seal")]
    NoEntry,
    /// The key is registered with a different previous page.
    #[error("page key does not follow the lease's current page")]
    ChainMismatch,
    /// A newly computed page collided with an existing canonical page from another writer.
    #[error("canonical physical chain conflict with existing page")]
    CanonicalConflict,
    /// The requested prefix is not cached with the requested kinds.
    #[error("requested prefix is not cached")]
    NotCached,
    /// An extra slot is repeated, or is not a private `Boundary` slot of the
    /// lease.
    #[error("extra slot is not a distinct private boundary slot")]
    NotPrivate,
    /// The pool does not exist or is not a workspace.
    #[error("invalid workspace pool {0:?}")]
    InvalidWorkspace(PoolId),
    /// The kind is not configured.
    #[error("unknown kind {0:?}")]
    UnknownKind(KindId),
    /// The pool cannot provide enough slots even after synchronous reclaim.
    /// Nothing was allocated; the synchronous reclaim may have run.
    #[error("{pool:?}, {kind:?}: requested {requested} slots, {available} available")]
    Exhausted {
        /// The pool.
        pool: PoolId,
        /// The kind.
        kind: KindId,
        /// Slots requested.
        requested: u32,
        /// Slots available.
        available: u32,
    },
    /// A geometry part extends past the region.
    #[cfg(feature = "geometry")]
    #[error(
        "part {part} of the highest page ends at byte {end}, past the region's {region_len} bytes"
    )]
    OutOfBounds {
        /// Index of the offending part.
        part: usize,
        /// Exclusive end of that part for the highest id, saturated at `u64::MAX`.
        end: u64,
        /// Length of the region checked against.
        region_len: u64,
    },
}

/// Result with this crate's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

// The directory moves to whichever thread the master runs it on.
const _: () = {
    const fn sendable<T: Send>() {}
    sendable::<Directory>();
};
