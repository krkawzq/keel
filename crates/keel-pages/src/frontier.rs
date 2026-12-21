//! Workspace-independent Frontier Group directory, host slot state machine,
//! anchor-bucket indexing, and bounded rolling prefix witnesses.
//!
//! A Frontier Group stores a compact state snapshot and a private partial-page
//! tail (`0..B` tokens) together in a fixed host arena slot (`HostLocal` or
//! `HostPool`). Frontier Groups never occupy GPU workspace slots, never route
//! to `Storage` / file tiers, and never appear in persistent page inventory.
//!
//! State machine:
//! ```text
//! Free -> Reserved -> Writing -> Ready -> Moving -> Ready
//!             \          \         |        /
//!              '---------> Retiring <------'  (invalidation / abort / eviction)
//!                             |   after final reader and writer fences
//!                            Free
//! ```

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use smallvec::SmallVec;
use twox_hash::XxHash3_128;

use crate::{PageKey, RegionId};

/// Maximum number of per-cut rolling prefix witnesses kept per frontier group.
pub const MAX_FRONTIER_WITNESSES: usize = 256;

/// Maximum number of anchor buckets indexed per frontier group.
pub const MAX_INDEXED_ANCHORS: usize = 4;

/// Allowed host residency tiers for Frontier Groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrontierTier {
    HostLocal,
    HostPool,
}

/// General cache tier used at registration, planning, and migration boundaries
/// so that GPU and Storage/file routes are explicitly rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrontierRouteTier {
    GpuWorkspace,
    HostLocal,
    HostPool,
    Storage { priority: u16 },
}

impl FrontierRouteTier {
    /// Validates that a tier is eligible for Frontier Groups (`HostLocal` or
    /// `HostPool`), rejecting `GpuWorkspace` and `Storage` tiers.
    pub const fn try_into_frontier_tier(self) -> Result<FrontierTier, FrontierError> {
        match self {
            Self::HostLocal => Ok(FrontierTier::HostLocal),
            Self::HostPool => Ok(FrontierTier::HostPool),
            Self::GpuWorkspace => Err(FrontierError::GpuTierRejected),
            Self::Storage { .. } => Err(FrontierError::StorageTierRejected),
        }
    }
}

impl From<FrontierTier> for FrontierRouteTier {
    fn from(tier: FrontierTier) -> Self {
        match tier {
            FrontierTier::HostLocal => Self::HostLocal,
            FrontierTier::HostPool => Self::HostPool,
        }
    }
}

/// Logical host node identifier owning one or more frontier host pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct FrontierNodeId(pub u32);

/// Identifier of one dedicated host frontier arena pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct FrontierPoolId(pub u32);

/// Generational handle for a frontier group record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierGroupId {
    index: u32,
    generation: u32,
}

impl FrontierGroupId {
    /// Construct from raw slab index and monotonic generation.
    pub const fn from_raw(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Slab index of the frontier record.
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Monotonic generation of the frontier record.
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Lifecycle state of a Frontier Group record and its physical host slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrontierState {
    Free,
    Reserved,
    Writing,
    Ready,
    Moving,
    Retiring,
}

/// Capture point of a frontier cut.
///
/// Prompt and output frontiers are indexed and retained separately, including
/// when both cuts fall inside the same page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrontierPoint {
    /// Captured at the prompt / prefill sample boundary (`F = P`).
    Prompt,
    /// Captured at decode or hybrid finish (`F = P + g - 1` or confirmed cut).
    Output,
}

/// TP layout and rank-count compatibility identity for a frontier group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TpLayout {
    /// Number of participating ranks stored in lockstep in one frontier group.
    pub rank_count: u16,
    /// Layout / sharding / draft-topology compatibility fingerprint.
    pub layout_tag: u64,
}

/// Half-open valid history interval `[begin, end)` for one layer group.
/// `begin == end` encodes an explicitly empty interval.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ValidInterval {
    pub begin: u64,
    pub end: u64,
}

impl ValidInterval {
    pub const fn new(begin: u64, end: u64) -> Self {
        Self { begin, end }
    }

    pub const fn empty_at(pos: u64) -> Self {
        Self {
            begin: pos,
            end: pos,
        }
    }

    pub const fn is_empty(self) -> bool {
        self.begin >= self.end
    }

    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.begin)
    }

    pub const fn is_valid_for_cut(self, cut: u64) -> bool {
        self.begin <= self.end && self.end <= cut
    }
}

/// State intervals in the order agreed at registration. Short lists stay inline.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct GroupIntervals(SmallVec<[ValidInterval; 4]>);

impl GroupIntervals {
    pub fn push(&mut self, interval: ValidInterval) {
        self.0.push(interval);
    }

    pub fn is_valid_for_cut(&self, cut: u64) -> bool {
        self.iter().all(|range| range.is_valid_for_cut(cut))
    }

    pub fn total_rows(&self) -> u64 {
        self.iter()
            .fold(0, |n, range| n.saturating_add(range.len()))
    }
}

impl std::ops::Deref for GroupIntervals {
    type Target = [ValidInterval];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for GroupIntervals {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl FromIterator<ValidInterval> for GroupIntervals {
    fn from_iter<I: IntoIterator<Item = ValidInterval>>(iter: I) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl<const N: usize> From<[ValidInterval; N]> for GroupIntervals {
    fn from(value: [ValidInterval; N]) -> Self {
        value.into_iter().collect()
    }
}

/// Evidence supplied by the snapshot decoder for a cut inside an alignment block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResidualValidity {
    /// Sources whose residual state belongs to this cut, indexed by the adapter.
    pub valid_mask: u32,
    /// The decoder verified that the residual can resume this exact cut.
    pub complete_at_cut: bool,
}

/// Logical anchor dependency for a frontier group.
///
/// Full-page anchors are logical dependencies (idle frontiers never pin GPU
/// residency). Zero-page frontiers (`F < B`) live under the tenant-authorized
/// scoped root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FrontierAnchor {
    /// Zero-page frontier anchored under an authorized tenant scope.
    Root { scope: u128 },
    /// Full-page logical anchor and its exact directory incarnation.
    Page { key: PageKey, incarnation: u64 },
}

impl FrontierAnchor {
    pub const fn page_key(self) -> Option<PageKey> {
        match self {
            Self::Root { .. } => None,
            Self::Page { key, .. } => Some(key),
        }
    }

    pub const fn incarnation(self) -> Option<u64> {
        match self {
            Self::Root { .. } => None,
            Self::Page { incarnation, .. } => Some(incarnation),
        }
    }

    pub const fn is_root(self) -> bool {
        matches!(self, Self::Root { .. })
    }
}

/// 128-bit rolling prefix witness digest binding the authorized predecessor,
/// absolute position, and exact residual tokens and media digests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct WitnessDigest(pub u128);

/// One cut entry in a frontier's bounded rolling witness chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CutWitness {
    /// Exclusive absolute token position.
    pub position: u64,
    /// Rolling digest from the earliest indexed page start through `position`.
    pub digest: WitnessDigest,
}

/// Seed a rolling witness chain at `base_position` (the earliest indexed page
/// start, or `0` for the scoped root).
pub fn seed_witness(
    scope: u128,
    format: u128,
    predecessor: Option<PageKey>,
    base_position: u64,
) -> WitnessDigest {
    let mut buf = [0u8; 57];
    buf[0..16].copy_from_slice(&scope.to_le_bytes());
    buf[16..32].copy_from_slice(&format.to_le_bytes());
    match predecessor {
        Some(key) => {
            buf[32] = 1;
            buf[33..49].copy_from_slice(&key.0.to_le_bytes());
        }
        None => {
            buf[32] = 0;
        }
    }
    buf[49..57].copy_from_slice(&base_position.to_le_bytes());
    WitnessDigest(XxHash3_128::oneshot(&buf))
}

/// Advance a rolling witness by one token and optional 16-byte media digest at
/// exclusive absolute position `position`.
pub fn step_witness(
    prev: WitnessDigest,
    position: u64,
    token: u32,
    media_digest: Option<&[u8; 16]>,
) -> WitnessDigest {
    let mut buf = [0u8; 45];
    buf[0..16].copy_from_slice(&prev.0.to_le_bytes());
    buf[16..24].copy_from_slice(&position.to_le_bytes());
    buf[24..28].copy_from_slice(&token.to_le_bytes());
    let len = match media_digest {
        Some(digest) => {
            buf[28] = 1;
            buf[29..45].copy_from_slice(digest);
            45
        }
        None => {
            buf[28] = 0;
            29
        }
    };
    WitnessDigest(XxHash3_128::oneshot(&buf[..len]))
}

/// Build bounded per-cut rolling witnesses from `base_position` through
/// `base_position + tokens.len()`.
///
/// Always includes the base cut at `base_position` when `tokens` is empty, and
/// produces one [`CutWitness`] per token step when `tokens` is non-empty
/// (plus the base cut when `include_base` is true and within bounds).
pub fn build_witnesses(
    scope: u128,
    format: u128,
    predecessor: Option<PageKey>,
    base_position: u64,
    tokens: &[u32],
    media_at: impl Fn(usize) -> Option<[u8; 16]>,
) -> Result<Vec<CutWitness>, FrontierError> {
    let total = if tokens.is_empty() { 1 } else { tokens.len() };
    if total > MAX_FRONTIER_WITNESSES {
        return Err(FrontierError::InvalidCommit(
            "rolling witness chain exceeds MAX_FRONTIER_WITNESSES",
        ));
    }
    let mut digest = seed_witness(scope, format, predecessor, base_position);
    let mut out = Vec::with_capacity(total);
    if tokens.is_empty() {
        out.push(CutWitness {
            position: base_position,
            digest,
        });
        return Ok(out);
    }
    for (idx, &tok) in tokens.iter().enumerate() {
        let pos = base_position
            .checked_add((idx as u64) + 1)
            .ok_or(FrontierError::InvalidCommit("witness position overflow"))?;
        let media = media_at(idx);
        digest = step_witness(digest, pos, tok, media.as_ref());
        out.push(CutWitness {
            position: pos,
            digest,
        });
    }
    Ok(out)
}

/// Generation-tagged physical host slot allocation for a Frontier Group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierSlotAlloc {
    pub pool: FrontierPoolId,
    pub node: FrontierNodeId,
    pub tier: FrontierTier,
    pub slot: u32,
    pub generation: u64,
}

/// Exact identity of a published cut used for exact lookup and coalescing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExactCutKey {
    pub scope: u128,
    pub format: u128,
    pub tp_layout: TpLayout,
    pub point: FrontierPoint,
    pub position: u64,
    pub primary_anchor: FrontierAnchor,
    pub tail_len: u32,
    pub cut_witness: WitnessDigest,
}

/// Configuration of one dedicated host Frontier Group pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontierPoolSpec {
    pub node: FrontierNodeId,
    /// Target tier; must be `HostLocal` or `HostPool` (`GpuWorkspace` and
    /// `Storage` are rejected).
    pub tier: FrontierRouteTier,
    /// Fixed capacity in Frontier Groups (must be `> 0`).
    pub capacity_groups: u32,
    /// Actual aligned bytes per fixed Frontier Group across all ranks (`> 0`).
    pub group_bytes: u64,
    /// Optional directory region IDs bound to this frontier arena for
    /// correlated region failure invalidation.
    pub region_ids: SmallVec<[RegionId; 4]>,
}

/// Request to reserve one host Frontier Group slot (`ReserveFrontier`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReserveFrontierReq {
    pub point: FrontierPoint,
    pub scope: u128,
    pub format: u128,
    pub tp_layout: TpLayout,
    pub position: u64,
    pub epoch: u64,
    /// Preferred host tier (typically `FrontierRouteTier::HostLocal`).
    /// `GpuWorkspace` and `Storage` are explicitly rejected.
    pub preferred_tier: FrontierRouteTier,
    /// Preferred host node for locality, if any.
    pub preferred_node: Option<FrontierNodeId>,
    /// When `preferred_tier` is `HostLocal` and full after unpinned LRU
    /// eviction, try `HostPool` directly.
    pub allow_host_pool_fallback: bool,
}

/// Handle returned by [`FrontierDirectory::reserve_frontier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierReservation {
    pub group: FrontierGroupId,
    pub alloc: FrontierSlotAlloc,
    pub point: FrontierPoint,
    pub epoch: u64,
}

/// Why an optional frontier reservation was skipped without blocking admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SkipReason {
    /// No healthy writable frontier pool exists on the requested tier(s).
    NoPoolAvailable,
    /// All candidate slots are pinned or actively writing/moving even after
    /// unpinned LRU eviction.
    CapacityExhausted,
}

/// Outcome of [`FrontierDirectory::reserve_frontier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ReserveFrontierOutcome {
    Reserved(FrontierReservation),
    Skipped(SkipReason),
}

#[cfg(feature = "serde")]
mod serde_anchors {
    use super::{FrontierAnchor, MAX_INDEXED_ANCHORS};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use smallvec::SmallVec;

    pub fn serialize<S: Serializer>(
        v: &SmallVec<[FrontierAnchor; MAX_INDEXED_ANCHORS]>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        v.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<SmallVec<[FrontierAnchor; MAX_INDEXED_ANCHORS]>, D::Error> {
        let items = Vec::<FrontierAnchor>::deserialize(d)?;
        Ok(SmallVec::from_vec(items))
    }
}

/// Publication payload for `FrontierWritten` / [`FrontierDirectory::commit_frontier`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierCommit {
    pub position: u64,
    pub page_tokens: u32,
    pub tail_len: u32,
    pub primary_anchor: FrontierAnchor,
    /// Anchors intersecting the retained history (must include `primary_anchor`,
    /// bounded by [`MAX_INDEXED_ANCHORS`]).
    #[cfg_attr(feature = "serde", serde(with = "serde_anchors"))]
    pub indexed_anchors: SmallVec<[FrontierAnchor; MAX_INDEXED_ANCHORS]>,
    pub intervals: GroupIntervals,
    pub residual: ResidualValidity,
    /// Sorted strictly ascending by position, ending at `position`.
    pub witnesses: Vec<CutWitness>,
    pub expected_ranks: u16,
    pub completed_ranks: u16,
    pub component_receipts_complete: bool,
    /// Must be `true` to confirm all writer transfers/DMAs have fenced.
    pub writer_fenced: bool,
    /// Actual payload bytes written for metrics accounting.
    pub payload_bytes: u64,
}

/// Outcome of [`FrontierDirectory::commit_frontier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CommitOutcome {
    /// Newly published as `Ready` and searchable.
    Published { id: FrontierGroupId },
    /// An identical cut was already `Ready` or `Moving`; the newly written
    /// duplicate slot was reclaimed cleanly.
    Coalesced { existing: FrontierGroupId },
}

/// Single-use read fence returned by [`FrontierDirectory::pin_frontier_read`].
#[must_use = "call unpin_frontier_read after all physical reads have fenced"]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierReadPin(u64);

/// Immutable metadata granted to a pinned frontier fork reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontierReadGrant {
    pub group: FrontierGroupId,
    pub alloc: FrontierSlotAlloc,
    pub scope: u128,
    pub format: u128,
    pub tp_layout: TpLayout,
    pub point: FrontierPoint,
    pub position: u64,
    pub tail_len: u32,
    pub primary_anchor: FrontierAnchor,
    pub intervals: GroupIntervals,
    pub residual: ResidualValidity,
}

/// Single-use move handle returned by [`FrontierDirectory::begin_move`].
#[must_use = "call commit_move or abort_move after transfer fences complete"]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierMoveId(u64);

/// Grant returned by [`FrontierDirectory::begin_move`] describing source and
/// destination host allocations for an atomic `HostLocal <-> HostPool` move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontierMoveGrant {
    pub move_id: FrontierMoveId,
    pub group: FrontierGroupId,
    pub src: FrontierSlotAlloc,
    pub dst: FrontierSlotAlloc,
}

/// Bounded lookup query for matching frontier candidates.
#[derive(Debug, Clone, Copy)]
pub struct FrontierLookupQuery<'a> {
    pub scope: u128,
    pub format: u128,
    pub tp_layout: TpLayout,
    /// Checked first in O(1) before scanning anchor buckets.
    pub exact_key: Option<ExactCutKey>,
    /// Relevant full-page anchors (and/or scoped root) to scan.
    pub anchors: &'a [FrontierAnchor],
    /// Maximum number of candidates returned.
    pub max_candidates: usize,
}

/// One candidate returned by [`FrontierDirectory::find_candidates`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontierCandidate {
    pub id: FrontierGroupId,
    pub exact: bool,
    pub tier: FrontierTier,
    pub node: FrontierNodeId,
    pub position: u64,
    pub tail_len: u32,
    pub point: FrontierPoint,
    pub primary_anchor: FrontierAnchor,
}

/// Public read-only record of a Frontier Group.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierRecord {
    pub id: FrontierGroupId,
    pub state: FrontierState,
    pub scope: u128,
    pub format: u128,
    pub tp_layout: TpLayout,
    pub point: FrontierPoint,
    pub position: u64,
    pub epoch: u64,
    pub page_tokens: u32,
    pub tail_len: u32,
    pub primary_anchor: FrontierAnchor,
    pub indexed_anchors: SmallVec<[FrontierAnchor; MAX_INDEXED_ANCHORS]>,
    pub intervals: GroupIntervals,
    pub residual: ResidualValidity,
    pub witnesses: Vec<CutWitness>,
    pub alloc: FrontierSlotAlloc,
}

impl FrontierRecord {
    /// Returns whether this frontier has an absent tail (`t == 0`, aligned cut).
    pub const fn tail_absent(&self) -> bool {
        self.tail_len == 0
    }

    /// Returns the cut witness at `position`, if stored in this record's
    /// bounded rolling witness chain.
    pub fn witness_at(&self, position: u64) -> Option<WitnessDigest> {
        let idx = self
            .witnesses
            .binary_search_by_key(&position, |w| w.position)
            .ok()?;
        Some(self.witnesses[idx].digest)
    }

    /// Verifies that the rolling witness at `position` equals `expected`.
    pub fn matches_witness(&self, position: u64, expected: WitnessDigest) -> bool {
        self.witness_at(position) == Some(expected)
    }

    /// Returns the deepest matching cut position proven by comparing `probe`
    /// (ascending cut witnesses of a new request) against this frontier's
    /// witnesses, stopping at the first divergence.
    pub fn longest_matching_cut(&self, probe: &[CutWitness]) -> Option<u64> {
        let mut best = None;
        for item in probe {
            match self.witness_at(item.position) {
                Some(digest) if digest == item.digest => best = Some(item.position),
                Some(_) => break,
                None => {
                    if best.is_some() {
                        break;
                    }
                }
            }
        }
        best
    }

    /// Exact cut key for this record if it has witnesses.
    pub fn exact_key(&self) -> Option<ExactCutKey> {
        let cut_witness = self.witnesses.last()?.digest;
        Some(ExactCutKey {
            scope: self.scope,
            format: self.format,
            tp_layout: self.tp_layout,
            point: self.point,
            position: self.position,
            primary_anchor: self.primary_anchor,
            tail_len: self.tail_len,
            cut_witness,
        })
    }
}

/// Occupancy and sizing stats for one host frontier pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierPoolStats {
    pub pool: FrontierPoolId,
    pub node: FrontierNodeId,
    pub tier: FrontierTier,
    pub capacity_groups: u32,
    pub group_bytes: u64,
    pub total_bytes: u64,
    pub free_groups: u32,
    pub reserved_or_writing: u32,
    pub ready_groups: u32,
    pub retiring_groups: u32,
    pub quarantined_groups: u32,
    pub draining: bool,
    pub failed: bool,
}

/// Dedicated counters for optional frontier operations, kept separate from
/// mandatory P/D handoff transfer counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrontierMetrics {
    pub optional_reservations_granted: u64,
    pub optional_saves_skipped_full: u64,
    pub optional_commits_published: u64,
    pub optional_commits_coalesced: u64,
    pub optional_commits_rejected: u64,
    pub optional_aborts: u64,
    pub optional_write_bytes: u64,
    pub optional_in_flight_writes: u32,
    pub evictions_host_local: u64,
    pub evictions_host_pool: u64,
    /// Capacity victims with no successful restore receipt during their lifetime.
    #[cfg_attr(feature = "serde", serde(default))]
    pub evictions_without_restore: u64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub restored_groups: u64,
    pub moves_started: u64,
    pub moves_committed: u64,
    pub moves_aborted: u64,
    pub invalidations_anchor: u64,
    pub invalidations_node: u64,
    pub invalidations_group: u64,
    pub reads_pinned: u64,
    pub reads_active: u32,
    pub storage_route_rejections: u64,
    pub gpu_route_rejections: u64,
    pub inventory_export_rejections: u64,
}

/// Errors returned by Frontier Group operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FrontierError {
    #[error("Storage / file tier routes are rejected for Frontier Groups")]
    StorageTierRejected,
    #[error("GPU workspace tier is rejected for persistent Frontier Groups")]
    GpuTierRejected,
    #[error("persistent inventory export is rejected for Frontier Groups")]
    InventoryExportRejected,
    #[error("invalid frontier pool configuration: {0}")]
    InvalidPool(&'static str),
    #[error("unknown frontier pool {0:?}")]
    UnknownPool(FrontierPoolId),
    #[error("unknown or stale frontier group {0:?}")]
    UnknownGroup(FrontierGroupId),
    #[error("unknown or already-consumed frontier read pin")]
    UnknownReadPin,
    #[error("unknown or already-completed frontier move")]
    UnknownMove,
    #[error("stale slot generation or mismatched allocation")]
    StaleGeneration,
    #[error("invalid frontier state transition: expected {expected}, found {found:?}")]
    InvalidState {
        expected: &'static str,
        found: FrontierState,
    },
    #[error("frontier group was invalidated before completion")]
    Invalidated,
    #[error("writer fence is still pending; slot cannot be committed or recycled yet")]
    WriterFencePending,
    #[error("move reader/writer fences are still pending")]
    MoveFencePending,
    #[error("incomplete rank or component receipts for frontier commit")]
    IncompleteReceipts,
    #[error("required logical anchor page is missing or rebuilt with a newer incarnation")]
    AnchorMissing,
    #[error("invalid frontier commit payload: {0}")]
    InvalidCommit(&'static str),
    #[error("move destination tier/pool has no available unpinned capacity")]
    MoveCapacityExhausted,
    #[error("move destination failed; healthy source preserved")]
    DestinationFailed,
    #[error("slot is not quarantined")]
    NotQuarantined,
}

/// Priority lane separating mandatory P/D handoff transfers from optional
/// frontier writes so optional saves can never starve mandatory P/D progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TransferLane {
    MandatoryPd,
    OptionalFrontier,
}

/// Separate counters for mandatory P/D transfers vs optional frontier writes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct TransferLaneCounters {
    pub mandatory_enqueued: u64,
    pub mandatory_in_flight: u32,
    pub mandatory_completed: u64,
    pub mandatory_queue_time_us_total: u64,
    pub optional_enqueued: u64,
    pub optional_in_flight: u32,
    pub optional_completed: u64,
    pub optional_queue_time_us_total: u64,
    pub optional_skipped_backpressure: u64,
}

/// Dual-lane transfer scheduler ensuring mandatory P/D transfers always have
/// dedicated progress and strict priority over optional frontier writes.
#[derive(Debug, Clone)]
pub struct FrontierTransferQueues<M, O> {
    mandatory_cap: usize,
    optional_cap: usize,
    mandatory_in_flight_limit: u32,
    optional_in_flight_limit: u32,
    mandatory: VecDeque<M>,
    optional: VecDeque<O>,
    counters: TransferLaneCounters,
}

impl<M, O> FrontierTransferQueues<M, O> {
    pub fn new(
        mandatory_cap: usize,
        optional_cap: usize,
        mandatory_in_flight_limit: u32,
        optional_in_flight_limit: u32,
    ) -> Self {
        Self {
            mandatory_cap: mandatory_cap.max(1),
            optional_cap,
            mandatory_in_flight_limit: mandatory_in_flight_limit.max(1),
            optional_in_flight_limit,
            mandatory: VecDeque::new(),
            optional: VecDeque::new(),
            counters: TransferLaneCounters::default(),
        }
    }

    /// Enqueue a mandatory P/D transfer. Fails only if the mandatory queue
    /// itself is at capacity (never blocked by optional frontier traffic).
    pub fn enqueue_mandatory(&mut self, item: M) -> Result<(), M> {
        if self.mandatory.len() >= self.mandatory_cap {
            return Err(item);
        }
        self.mandatory.push_back(item);
        self.counters.mandatory_enqueued += 1;
        Ok(())
    }

    /// P/D transfers submitted directly to the mover always get a seat.
    pub fn start_direct_mandatory(&mut self) {
        self.counters.mandatory_enqueued += 1;
        self.counters.mandatory_in_flight += 1;
    }

    /// Do not hold a producer lease in a background backlog under pressure.
    pub fn optional_saturated(&self) -> bool {
        !self.mandatory.is_empty()
            || self.counters.mandatory_in_flight >= self.mandatory_in_flight_limit
            || self.counters.optional_in_flight >= self.optional_in_flight_limit
    }

    /// Enqueue an optional frontier write. Cleanly skips when the optional queue
    /// is disabled or full without affecting mandatory P/D capacity.
    pub fn try_enqueue_optional(&mut self, item: O) -> bool {
        if self.optional_cap == 0
            || self.optional_saturated()
            || self.optional.len() >= self.optional_cap
        {
            self.counters.optional_skipped_backpressure += 1;
            return false;
        }
        self.optional.push_back(item);
        self.counters.optional_enqueued += 1;
        true
    }

    /// Pop the next mandatory P/D item if within its in-flight limit.
    pub fn pop_mandatory(&mut self) -> Option<M> {
        if self.counters.mandatory_in_flight >= self.mandatory_in_flight_limit {
            return None;
        }
        let item = self.mandatory.pop_front()?;
        self.counters.mandatory_in_flight += 1;
        Some(item)
    }

    /// Pop the next optional frontier item only if no mandatory item is queued
    /// waiting for dispatch and the optional lane is within its own limit.
    pub fn pop_optional(&mut self) -> Option<O> {
        if !self.mandatory.is_empty()
            || self.counters.optional_in_flight >= self.optional_in_flight_limit
        {
            return None;
        }
        let item = self.optional.pop_front()?;
        self.counters.optional_in_flight += 1;
        Some(item)
    }

    pub fn record_direct_mandatory_start(&mut self) {
        self.counters.mandatory_enqueued += 1;
        self.counters.mandatory_in_flight += 1;
    }

    pub fn complete_mandatory(&mut self) {
        self.complete_mandatory_with_wait(0);
    }

    pub fn complete_mandatory_with_wait(&mut self, queue_wait_us: u64) {
        self.counters.mandatory_in_flight = self.counters.mandatory_in_flight.saturating_sub(1);
        self.counters.mandatory_completed += 1;
        self.counters.mandatory_queue_time_us_total = self
            .counters
            .mandatory_queue_time_us_total
            .saturating_add(queue_wait_us);
    }

    pub fn abort_mandatory(&mut self) {
        self.counters.mandatory_in_flight = self.counters.mandatory_in_flight.saturating_sub(1);
    }

    /// Reserve the same bounded lane used by queued captures. An output
    /// snapshot may skip under pressure but cannot bypass older work.
    pub fn try_start_direct_optional(&mut self) -> bool {
        if self.optional_saturated() || !self.optional.is_empty() || self.optional_cap == 0 {
            self.counters.optional_skipped_backpressure += 1;
            return false;
        }
        self.counters.optional_enqueued += 1;
        self.counters.optional_in_flight += 1;
        true
    }

    pub fn record_optional_queue_wait(&mut self, queue_wait_us: u64) {
        self.counters.optional_queue_time_us_total = self
            .counters
            .optional_queue_time_us_total
            .saturating_add(queue_wait_us);
    }

    pub fn complete_optional(&mut self) {
        self.complete_optional_with_wait(0);
    }

    pub fn complete_optional_with_wait(&mut self, queue_wait_us: u64) {
        self.counters.optional_in_flight = self.counters.optional_in_flight.saturating_sub(1);
        self.counters.optional_completed += 1;
        self.counters.optional_queue_time_us_total = self
            .counters
            .optional_queue_time_us_total
            .saturating_add(queue_wait_us);
    }

    pub fn mandatory_queued(&self) -> usize {
        self.mandatory.len()
    }

    pub fn optional_queued(&self) -> usize {
        self.optional.len()
    }

    pub const fn counters(&self) -> TransferLaneCounters {
        self.counters
    }
}

// ---- Internal slot / pool / record / move state ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum SlotOwner {
    Group(FrontierGroupId),
    MoveDst(FrontierMoveId),
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct PhysicalSlot {
    state: FrontierState,
    generation: u64,
    owner: Option<SlotOwner>,
    user_readers: u32,
    move_readers: u32,
    // An aborted move still owns its source generation until both receipts arrive.
    move_pending: bool,
    writer_fences: u32,
    quarantined: bool,
    failed: bool,
}

impl PhysicalSlot {
    const fn new() -> Self {
        Self {
            state: FrontierState::Free,
            generation: 0,
            owner: None,
            user_readers: 0,
            move_readers: 0,
            move_pending: false,
            writer_fences: 0,
            quarantined: false,
            failed: false,
        }
    }

    const fn reader_fences(&self) -> u32 {
        self.user_readers + self.move_readers
    }

    const fn total_fences(&self) -> u32 {
        self.user_readers + self.move_readers + self.writer_fences
    }

    const fn can_recycle(&self) -> bool {
        !self.failed && !self.quarantined && !self.move_pending && self.total_fences() == 0
    }
}

#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct HostFrontierPool {
    id: FrontierPoolId,
    node: FrontierNodeId,
    tier: FrontierTier,
    group_bytes: u64,
    region_ids: SmallVec<[RegionId; 4]>,
    slots: Vec<PhysicalSlot>,
    free_list: Vec<u32>,
    draining: bool,
    region_draining: bool,
    failed: bool,
}

impl HostFrontierPool {
    fn writable(&self) -> bool {
        !self.failed && !self.draining && !self.region_draining
    }

    fn alloc_slot(&mut self, owner: SlotOwner, state: FrontierState) -> Option<FrontierSlotAlloc> {
        if !self.writable() {
            return None;
        }
        let slot_idx = self.free_list.pop()?;
        let slot = &mut self.slots[slot_idx as usize];
        debug_assert_eq!(slot.state, FrontierState::Free);
        debug_assert_eq!(slot.total_fences(), 0);
        debug_assert!(!slot.quarantined && !slot.failed);
        slot.generation = slot
            .generation
            .checked_add(1)
            .expect("frontier slot generation exhausted");
        slot.state = state;
        slot.owner = Some(owner);
        slot.writer_fences = 1;
        Some(FrontierSlotAlloc {
            pool: self.id,
            node: self.node,
            tier: self.tier,
            slot: slot_idx,
            generation: slot.generation,
        })
    }

    fn try_finish_retiring(&mut self, slot_idx: u32) -> bool {
        let slot = &mut self.slots[slot_idx as usize];
        if slot.state == FrontierState::Retiring && slot.can_recycle() {
            slot.state = FrontierState::Free;
            slot.owner = None;
            self.free_list.push(slot_idx);
            true
        } else {
            false
        }
    }
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct GroupRow {
    generation: u32,
    entry: Option<GroupEntry>,
}

#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct GroupEntry {
    record: FrontierRecord,
    exact_key: Option<ExactCutKey>,
    active_move: Option<FrontierMoveId>,
    lru_age: Option<u64>,
    // Moving a group changes its location, not its value to future readers.
    retention_age: u64,
    reuse_count: u8,
    restored: bool,
    indexed: bool,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct ReadPinEntry {
    group: FrontierGroupId,
    alloc: FrontierSlotAlloc,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct MoveEntry {
    group: FrontierGroupId,
    src: FrontierSlotAlloc,
    dst: FrontierSlotAlloc,
    src_fenced: bool,
    dst_fenced: bool,
    aborted: bool,
    src_failed: bool,
    dst_failed: bool,
}

type AnchorBucketKey = (u128, u128, TpLayout, FrontierAnchor);
type LruKey = (u64, FrontierGroupId);

/// Single-owner directory managing host Frontier Groups, their state machine,
/// generation-tagged host allocations, anchor-bucket indexes, and LRU eviction.
#[derive(Debug, Default)]
pub struct FrontierDirectory {
    pools: Vec<HostFrontierPool>,
    region_to_pools: HashMap<RegionId, SmallVec<[FrontierPoolId; 2]>>,
    groups: Vec<GroupRow>,
    free_groups: Vec<u32>,
    exact_cuts: HashMap<ExactCutKey, FrontierGroupId>,
    anchor_buckets: HashMap<AnchorBucketKey, BTreeSet<FrontierGroupId>>,
    page_dependents: HashMap<PageKey, HashSet<FrontierGroupId>>,
    // Last 8192 removed anchor references, with multiplicity for shared buckets.
    eviction_history: VecDeque<AnchorBucketKey>,
    recent_evictions: HashMap<AnchorBucketKey, usize>,
    lru_local: BTreeSet<LruKey>,
    lru_pool: BTreeSet<LruKey>,
    read_pins: HashMap<FrontierReadPin, ReadPinEntry>,
    moves: HashMap<FrontierMoveId, MoveEntry>,
    next_seq: u64,
    next_pin_id: u64,
    next_move_id: u64,
    metrics: FrontierMetrics,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(remote = "FrontierDirectory")]
pub(crate) struct FrontierImage {
    pools: Vec<HostFrontierPool>,
    #[serde(skip)]
    region_to_pools: HashMap<RegionId, SmallVec<[FrontierPoolId; 2]>>,
    groups: Vec<GroupRow>,
    free_groups: Vec<u32>,
    #[serde(skip)]
    exact_cuts: HashMap<ExactCutKey, FrontierGroupId>,
    #[serde(skip)]
    anchor_buckets: HashMap<AnchorBucketKey, BTreeSet<FrontierGroupId>>,
    #[serde(skip)]
    page_dependents: HashMap<PageKey, HashSet<FrontierGroupId>>,
    // Last 8192 removed anchor references, with multiplicity for shared buckets.
    eviction_history: VecDeque<AnchorBucketKey>,
    #[serde(skip)]
    recent_evictions: HashMap<AnchorBucketKey, usize>,
    #[serde(skip)]
    lru_local: BTreeSet<LruKey>,
    #[serde(skip)]
    lru_pool: BTreeSet<LruKey>,
    #[serde(with = "crate::directory::migration::ordered")]
    read_pins: HashMap<FrontierReadPin, ReadPinEntry>,
    #[serde(with = "crate::directory::migration::ordered")]
    moves: HashMap<FrontierMoveId, MoveEntry>,
    next_seq: u64,
    next_pin_id: u64,
    next_move_id: u64,
    metrics: FrontierMetrics,
}

impl FrontierDirectory {
    #[cfg(feature = "serde")]
    pub(crate) fn restore_indexes(&mut self) -> Result<(), String> {
        if self.eviction_history.len() > 8192
            || self
                .moves
                .keys()
                .any(|id| id.0 == 0 || id.0 > self.next_move_id)
            || self
                .read_pins
                .keys()
                .any(|id| id.0 == 0 || id.0 > self.next_pin_id)
        {
            return Err("invalid frontier history or allocator".into());
        }
        for (index, pool) in self.pools.iter().enumerate() {
            if pool.id.0 as usize != index || pool.slots.is_empty() || pool.group_bytes == 0 {
                return Err("invalid frontier pool".into());
            }
            for &region in &pool.region_ids {
                let pools = self.region_to_pools.entry(region).or_default();
                if !pools.contains(&pool.id) {
                    pools.push(pool.id);
                }
            }
        }
        for &key in &self.eviction_history {
            *self.recent_evictions.entry(key).or_default() += 1;
        }
        for index in 0..self.groups.len() {
            let row = &mut self.groups[index];
            let Some(entry) = &mut row.entry else {
                continue;
            };
            let id = entry.record.id;
            if id.index as usize != index
                || id.generation != row.generation
                || entry.lru_age.is_some_and(|age| age != entry.retention_age)
                || (entry.indexed && entry.exact_key.is_none())
                || entry
                    .active_move
                    .is_some_and(|m| !self.moves.contains_key(&m))
            {
                return Err("invalid frontier group".into());
            }
            let indexed = std::mem::take(&mut entry.indexed);
            let tier = entry.record.alloc.tier;
            if let Some(age) = entry.lru_age {
                self.lru_set_mut(tier).insert((age, id));
            }
            if indexed {
                self.index_group(id);
            }
        }
        Ok(())
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// Current optional frontier counters (separate from mandatory P/D traffic).
    pub const fn metrics(&self) -> FrontierMetrics {
        self.metrics
    }

    /// Validate a route target tier for Frontier Groups, rejecting GPU and
    /// Storage/file tiers.
    pub fn validate_route_tier(
        &mut self,
        tier: FrontierRouteTier,
    ) -> Result<FrontierTier, FrontierError> {
        match tier.try_into_frontier_tier() {
            Ok(t) => Ok(t),
            Err(FrontierError::StorageTierRejected) => {
                self.metrics.storage_route_rejections += 1;
                Err(FrontierError::StorageTierRejected)
            }
            Err(FrontierError::GpuTierRejected) => {
                self.metrics.gpu_route_rejections += 1;
                Err(FrontierError::GpuTierRejected)
            }
            Err(e) => Err(e),
        }
    }

    /// Frontier Groups are never exported to persistent storage inventory.
    pub fn export_inventory(&mut self) -> Result<(), FrontierError> {
        self.metrics.inventory_export_rejections += 1;
        Err(FrontierError::InventoryExportRejected)
    }

    /// Frontier Groups are never routed or exported to Storage / file tiers.
    pub fn export_inventory_to_tier(
        &mut self,
        tier: FrontierRouteTier,
    ) -> Result<(), FrontierError> {
        if matches!(tier, FrontierRouteTier::Storage { .. }) {
            self.metrics.storage_route_rejections += 1;
            return Err(FrontierError::StorageTierRejected);
        }
        self.metrics.inventory_export_rejections += 1;
        Err(FrontierError::InventoryExportRejected)
    }

    /// Register a dedicated host frontier pool (`HostLocal` or `HostPool`).
    ///
    /// Rejects `GpuWorkspace`, `Storage` tiers, zero group capacity, or zero
    /// group byte size.
    pub fn register_host_pool(
        &mut self,
        spec: FrontierPoolSpec,
    ) -> Result<FrontierPoolId, FrontierError> {
        let tier = self.validate_route_tier(spec.tier)?;
        if spec.capacity_groups == 0 {
            return Err(FrontierError::InvalidPool(
                "capacity_groups must be nonzero (0 disables retention without registering a pool)",
            ));
        }
        if spec.group_bytes == 0 {
            return Err(FrontierError::InvalidPool("group_bytes must be nonzero"));
        }
        let id = FrontierPoolId(
            u32::try_from(self.pools.len())
                .map_err(|_| FrontierError::InvalidPool("too many frontier pools"))?,
        );
        let cap = spec.capacity_groups as usize;
        let slots = vec![PhysicalSlot::new(); cap];
        let mut free_list = Vec::with_capacity(cap);
        for idx in (0..spec.capacity_groups).rev() {
            free_list.push(idx);
        }
        for &region in &spec.region_ids {
            let list = self.region_to_pools.entry(region).or_default();
            if !list.contains(&id) {
                list.push(id);
            }
        }
        self.pools.push(HostFrontierPool {
            id,
            node: spec.node,
            tier,
            group_bytes: spec.group_bytes,
            region_ids: spec.region_ids,
            slots,
            free_list,
            draining: false,
            region_draining: false,
            failed: false,
        });
        Ok(id)
    }

    /// Cordon or uncordon a frontier pool from new reservations and move writes.
    pub fn set_pool_draining(
        &mut self,
        pool: FrontierPoolId,
        draining: bool,
    ) -> Result<(), FrontierError> {
        let p = self
            .pools
            .get_mut(pool.0 as usize)
            .ok_or(FrontierError::UnknownPool(pool))?;
        p.draining = draining;
        Ok(())
    }

    /// Each group spans all component regions. A single component cordon
    /// excludes the whole pool from writes, independently of a pool cordon.
    pub(crate) fn refresh_region_cordon(
        &mut self,
        region: RegionId,
        draining: impl Fn(RegionId) -> bool,
    ) {
        if let Some(pools) = self.region_to_pools.get(&region) {
            for &pool in pools {
                let p = &mut self.pools[pool.0 as usize];
                p.region_draining = p.region_ids.iter().copied().any(&draining);
            }
        }
    }

    pub(crate) fn region_in_use(&self, region: RegionId) -> bool {
        self.region_to_pools.get(&region).is_some_and(|pools| {
            pools.iter().any(|pool| {
                self.pools[pool.0 as usize]
                    .slots
                    .iter()
                    .any(|slot| slot.total_fences() != 0 || slot.move_pending || slot.quarantined)
            })
        })
    }

    /// Constant-time free list and admission state for monitoring. Failed
    /// pools discard their free list, so their free count is unknown.
    pub fn pool_availability(&self, pool: FrontierPoolId) -> Option<(Option<u32>, bool)> {
        let p = self.pools.get(pool.0 as usize)?;
        Some((
            (!p.failed).then_some(p.free_list.len() as u32),
            p.writable(),
        ))
    }

    /// Inspect occupancy and sizing stats of a registered frontier pool.
    pub fn pool_stats(&self, pool: FrontierPoolId) -> Option<FrontierPoolStats> {
        let p = self.pools.get(pool.0 as usize)?;
        let mut free_groups = 0u32;
        let mut reserved_or_writing = 0u32;
        let mut ready_groups = 0u32;
        let mut retiring_groups = 0u32;
        let mut quarantined_groups = 0u32;
        for s in &p.slots {
            if s.quarantined {
                quarantined_groups += 1;
            }
            match s.state {
                FrontierState::Free => free_groups += 1,
                FrontierState::Reserved | FrontierState::Writing => reserved_or_writing += 1,
                FrontierState::Ready | FrontierState::Moving => ready_groups += 1,
                FrontierState::Retiring => retiring_groups += 1,
            }
        }
        let capacity_groups = p.slots.len() as u32;
        Some(FrontierPoolStats {
            pool: p.id,
            node: p.node,
            tier: p.tier,
            capacity_groups,
            group_bytes: p.group_bytes,
            total_bytes: u64::from(capacity_groups).saturating_mul(p.group_bytes),
            free_groups,
            reserved_or_writing,
            ready_groups,
            retiring_groups,
            quarantined_groups,
            draining: p.draining || p.region_draining,
            failed: p.failed,
        })
    }

    /// Outstanding grants that can still receive physical completion reports.
    /// A failed pool can retain quarantined slots after its last report.
    pub fn has_pending_access(&self) -> bool {
        !self.read_pins.is_empty()
            || !self.moves.is_empty()
            || self.pools.iter().any(|pool| {
                pool.slots
                    .iter()
                    .any(|slot| slot.total_fences() != 0 || slot.move_pending)
            })
    }

    /// All frontier transfers are settled and no slot remains quarantined.
    pub fn is_quiescent(&self) -> bool {
        self.read_pins.is_empty()
            && self.moves.is_empty()
            && self.metrics.optional_in_flight_writes == 0
            && self.pools.iter().all(|p| {
                p.slots
                    .iter()
                    .all(|s| s.total_fences() == 0 && !s.quarantined)
            })
    }

    /// Inspect a live frontier record by generational id.
    pub fn get(&self, id: FrontierGroupId) -> Option<&FrontierRecord> {
        let row = self.groups.get(id.index as usize)?;
        (row.generation == id.generation).then_some(())?;
        row.entry.as_ref().map(|e| &e.record)
    }

    /// Inspect a physical slot's current state and generation.
    pub fn slot_state(&self, pool: FrontierPoolId, slot: u32) -> Option<(FrontierState, u64)> {
        let s = self.pools.get(pool.0 as usize)?.slots.get(slot as usize)?;
        Some((s.state, s.generation))
    }

    /// Inspect `(reader_fences, writer_fences)` currently held on a physical slot.
    pub fn slot_fences(&self, pool: FrontierPoolId, slot: u32) -> Option<(u32, u32)> {
        let s = self.pools.get(pool.0 as usize)?.slots.get(slot as usize)?;
        Some((s.reader_fences(), s.writer_fences))
    }

    /// Directory regions associated with a frontier pool.
    pub fn pool_regions(&self, pool: FrontierPoolId) -> Option<&[RegionId]> {
        Some(self.pools.get(pool.0 as usize)?.region_ids.as_slice())
    }

    /// Reserve one generation-tagged Frontier Group slot (`ReserveFrontier`).
    ///
    /// Consume free capacity across eligible tiers before reclaiming an idle
    /// record. A write racing a demotion can land directly in HostPool.
    pub fn reserve_frontier(
        &mut self,
        req: ReserveFrontierReq,
    ) -> Result<ReserveFrontierOutcome, FrontierError> {
        let primary_tier = self.validate_route_tier(req.preferred_tier)?;
        if req.tp_layout.rank_count == 0 {
            return Err(FrontierError::InvalidCommit("rank_count must be nonzero"));
        }

        let mut tiers: SmallVec<[FrontierTier; 2]> = SmallVec::new();
        tiers.push(primary_tier);
        if primary_tier == FrontierTier::HostLocal && req.allow_host_pool_fallback {
            tiers.push(FrontierTier::HostPool);
        }

        let mut any_writable_pool = false;
        let mut chosen: Option<(FrontierPoolId, u32)> = None;
        for &tier in &tiers {
            if self.has_writable_pool(tier, None) {
                any_writable_pool = true;
            }
            if let Some(pool_id) = self.pick_free_pool(tier, req.preferred_node, None) {
                chosen = Some((pool_id, 0));
                break;
            }
        }
        // Locality breaks ties for free space only. Comparing both queues
        // also allows a full local arena to rotate after pooled space runs out.
        if chosen.is_none()
            && let Some((_, victim)) = tiers
                .iter()
                .filter_map(|&tier| self.oldest_eligible(tier, None, None))
                .min()
        {
            let pool = self.evict_victim(victim);
            chosen = Some((pool, 0));
        }

        let Some((pool_id, _)) = chosen else {
            self.metrics.optional_saves_skipped_full += 1;
            let reason = if any_writable_pool {
                SkipReason::CapacityExhausted
            } else {
                SkipReason::NoPoolAvailable
            };
            return Ok(ReserveFrontierOutcome::Skipped(reason));
        };

        let group_id = self.alloc_group_id();
        let alloc = self.pools[pool_id.0 as usize]
            .alloc_slot(SlotOwner::Group(group_id), FrontierState::Reserved)
            .expect("selected pool has a free writable slot");

        let record = FrontierRecord {
            id: group_id,
            state: FrontierState::Reserved,
            scope: req.scope,
            format: req.format,
            tp_layout: req.tp_layout,
            point: req.point,
            position: req.position,
            epoch: req.epoch,
            page_tokens: 0,
            tail_len: 0,
            primary_anchor: FrontierAnchor::Root { scope: req.scope },
            indexed_anchors: SmallVec::new(),
            intervals: GroupIntervals::default(),
            residual: ResidualValidity::default(),
            witnesses: Vec::new(),
            alloc,
        };
        self.groups[group_id.index as usize].entry = Some(GroupEntry {
            record,
            exact_key: None,
            active_move: None,
            lru_age: None,
            retention_age: 0,
            reuse_count: 0,
            restored: false,
            indexed: false,
        });
        self.metrics.optional_reservations_granted += 1;
        self.metrics.optional_in_flight_writes += 1;

        Ok(ReserveFrontierOutcome::Reserved(FrontierReservation {
            group: group_id,
            alloc,
            point: req.point,
            epoch: req.epoch,
        }))
    }

    fn reservation_entry(&self, res: FrontierReservation) -> Result<&GroupEntry, FrontierError> {
        let entry = self.group_entry(res.group)?;
        let record = &entry.record;
        if record.alloc != res.alloc || record.epoch != res.epoch || record.point != res.point {
            return Err(FrontierError::StaleGeneration);
        }
        Ok(entry)
    }

    /// Transition a reservation from `Reserved` to `Writing`.
    pub fn mark_writing(&mut self, reservation: FrontierReservation) -> Result<(), FrontierError> {
        let entry = self.reservation_entry(reservation)?;
        match entry.record.state {
            FrontierState::Reserved => {}
            FrontierState::Retiring => return Err(FrontierError::Invalidated),
            found => {
                return Err(FrontierError::InvalidState {
                    expected: "Reserved",
                    found,
                });
            }
        }
        let slot = self.slot_mut(reservation.alloc)?;
        if slot.state == FrontierState::Retiring || slot.failed {
            return Err(FrontierError::Invalidated);
        }
        slot.state = FrontierState::Writing;
        self.group_entry_mut(reservation.group)
            .expect("validated group")
            .record
            .state = FrontierState::Writing;
        Ok(())
    }

    /// Complete a frontier write (`FrontierWritten`), transitioning
    /// `Writing -> Ready` only when writer fences and all rank/component
    /// receipts are complete and every required logical anchor page is live
    /// with its recorded incarnation.
    ///
    /// Coalesces identical cuts (`CommitOutcome::Coalesced`) and keeps prompt
    /// and output frontiers separately (including both cuts inside one page).
    pub fn commit_frontier(
        &mut self,
        reservation: FrontierReservation,
        commit: FrontierCommit,
        anchor_live: impl Fn(PageKey, u64) -> bool,
    ) -> Result<CommitOutcome, FrontierError> {
        let (state, scope, format, tp_layout, point, reserved_pos) = {
            let e = self.reservation_entry(reservation)?;
            (
                e.record.state,
                e.record.scope,
                e.record.format,
                e.record.tp_layout,
                e.record.point,
                e.record.position,
            )
        };
        if !commit.writer_fenced {
            return Err(FrontierError::WriterFencePending);
        }
        match state {
            FrontierState::Writing => {}
            FrontierState::Retiring => {
                self.release_group_writer_fence(reservation.group, reservation.alloc);
                self.metrics.optional_commits_rejected += 1;
                return Err(FrontierError::Invalidated);
            }
            found => {
                return Err(FrontierError::InvalidState {
                    expected: "Writing",
                    found,
                });
            }
        }

        // Validate receipts, geometry, witnesses, and anchor liveness.
        let validation = Self::validate_commit(
            scope,
            tp_layout,
            reserved_pos,
            self.pools[reservation.alloc.pool.0 as usize].group_bytes,
            &commit,
            &anchor_live,
        );
        if let Err(err) = validation {
            self.retire_group_internal(reservation.group, false, true);
            self.metrics.optional_commits_rejected += 1;
            return Err(err);
        }

        // Release writer fence now that DMA is verified complete.
        {
            let slot = self.slot_mut(reservation.alloc).expect("live slot");
            debug_assert!(slot.writer_fences >= 1);
            slot.writer_fences -= 1;
        }
        self.metrics.optional_in_flight_writes =
            self.metrics.optional_in_flight_writes.saturating_sub(1);

        // If slot failed/quarantined/retiring concurrently, reject and recycle.
        if self
            .slot_ref(reservation.alloc)
            .is_none_or(|s| s.failed || s.state == FrontierState::Retiring)
        {
            self.retire_group_internal(reservation.group, false, false);
            self.metrics.optional_commits_rejected += 1;
            return Err(FrontierError::Invalidated);
        }

        let cut_witness = commit
            .witnesses
            .last()
            .expect("validated non-empty witnesses")
            .digest;
        let exact_key = ExactCutKey {
            scope,
            format,
            tp_layout,
            point,
            position: commit.position,
            primary_anchor: commit.primary_anchor,
            tail_len: commit.tail_len,
            cut_witness,
        };

        // Coalesce identical cuts cleanly: keep existing Ready/Moving copy and
        // retire/free the duplicate allocation.
        if let Some(&existing) = self.exact_cuts.get(&exact_key) {
            self.touch_lru(existing);
            self.retire_group_internal(reservation.group, false, false);
            self.metrics.optional_commits_coalesced += 1;
            return Ok(CommitOutcome::Coalesced { existing });
        }

        // Transition Writing -> Ready and publish to indexes + tier LRU.
        {
            let slot = self.slot_mut(reservation.alloc).expect("live slot");
            slot.state = FrontierState::Ready;
        }
        {
            let entry = self
                .group_entry_mut(reservation.group)
                .expect("validated group");
            entry.record.state = FrontierState::Ready;
            entry.record.page_tokens = commit.page_tokens;
            entry.record.tail_len = commit.tail_len;
            entry.record.primary_anchor = commit.primary_anchor;
            entry.record.indexed_anchors = commit.indexed_anchors;
            entry.record.intervals = commit.intervals;
            entry.record.residual = commit.residual;
            entry.record.witnesses = commit.witnesses;
            entry.exact_key = Some(exact_key);
        }
        self.index_group(reservation.group);
        self.link_lru(reservation.group);
        self.metrics.optional_commits_published += 1;
        self.metrics.optional_write_bytes = self
            .metrics
            .optional_write_bytes
            .saturating_add(commit.payload_bytes);

        Ok(CommitOutcome::Published {
            id: reservation.group,
        })
    }

    fn validate_commit(
        scope: u128,
        tp_layout: TpLayout,
        reserved_pos: u64,
        group_bytes: u64,
        commit: &FrontierCommit,
        anchor_live: &impl Fn(PageKey, u64) -> bool,
    ) -> Result<(), FrontierError> {
        if !commit.component_receipts_complete
            || commit.expected_ranks != tp_layout.rank_count
            || commit.completed_ranks != commit.expected_ranks
        {
            return Err(FrontierError::IncompleteReceipts);
        }
        if commit.payload_bytes == 0 || commit.payload_bytes > group_bytes {
            return Err(FrontierError::InvalidCommit(
                "payload does not fit the host slot",
            ));
        }
        if commit.position != reserved_pos {
            return Err(FrontierError::InvalidCommit(
                "commit position does not match reservation",
            ));
        }
        if commit.page_tokens == 0 {
            return Err(FrontierError::InvalidCommit("page_tokens must be nonzero"));
        }
        let expected_tail = (commit.position % u64::from(commit.page_tokens)) as u32;
        if commit.tail_len != expected_tail || commit.tail_len >= commit.page_tokens {
            return Err(FrontierError::InvalidCommit(
                "tail_len does not match position % page_tokens",
            ));
        }
        let expect_root = commit.position < u64::from(commit.page_tokens);
        match commit.primary_anchor {
            FrontierAnchor::Root { scope: s } => {
                if !expect_root || s != scope {
                    return Err(FrontierError::InvalidCommit(
                        "root anchor valid only for zero-page frontier with matching scope",
                    ));
                }
            }
            FrontierAnchor::Page { incarnation, .. } => {
                if expect_root || incarnation == 0 {
                    return Err(FrontierError::InvalidCommit(
                        "page anchor requires position >= page_tokens and nonzero incarnation",
                    ));
                }
            }
        }
        if commit.indexed_anchors.is_empty()
            || commit.indexed_anchors.len() > MAX_INDEXED_ANCHORS
            || !commit.indexed_anchors.contains(&commit.primary_anchor)
        {
            return Err(FrontierError::InvalidCommit(
                "indexed_anchors must include primary_anchor and stay within MAX_INDEXED_ANCHORS",
            ));
        }
        let mut seen_anchors = SmallVec::<[FrontierAnchor; MAX_INDEXED_ANCHORS]>::new();
        for &anchor in &commit.indexed_anchors {
            if seen_anchors.contains(&anchor) {
                return Err(FrontierError::InvalidCommit("duplicate indexed anchor"));
            }
            seen_anchors.push(anchor);
            match anchor {
                FrontierAnchor::Root { scope: s } => {
                    if s != scope {
                        return Err(FrontierError::InvalidCommit(
                            "indexed root anchor scope mismatch",
                        ));
                    }
                }
                FrontierAnchor::Page { key, incarnation } => {
                    if incarnation == 0 || !anchor_live(key, incarnation) {
                        return Err(FrontierError::AnchorMissing);
                    }
                }
            }
        }
        if !commit.intervals.is_valid_for_cut(commit.position) {
            return Err(FrontierError::InvalidCommit(
                "group valid intervals out of bounds for cut position",
            ));
        }
        if commit.witnesses.is_empty() || commit.witnesses.len() > MAX_FRONTIER_WITNESSES {
            return Err(FrontierError::InvalidCommit(
                "witnesses must be non-empty and <= MAX_FRONTIER_WITNESSES",
            ));
        }
        for pair in commit.witnesses.windows(2) {
            if pair[0].position >= pair[1].position {
                return Err(FrontierError::InvalidCommit(
                    "witnesses must be strictly ascending by position",
                ));
            }
        }
        if commit.witnesses.last().map(|w| w.position) != Some(commit.position) {
            return Err(FrontierError::InvalidCommit(
                "final witness position must equal cut position F",
            ));
        }
        Ok(())
    }

    /// Abort an in-flight frontier reservation or write.
    ///
    /// Transitions `{Reserved, Writing} -> Retiring`. If `writer_fenced` is
    /// `true`, immediately releases the writer fence and recycles the slot to
    /// `Free` if no other fences remain. If `writer_fenced` is `false`, keeps
    /// the slot in `Retiring` until [`Self::finish_writer_fence`] is called.
    pub fn abort_frontier_write(
        &mut self,
        reservation: FrontierReservation,
        writer_fenced: bool,
    ) -> Result<(), FrontierError> {
        let state = self.reservation_entry(reservation)?.record.state;
        match state {
            FrontierState::Reserved | FrontierState::Writing => {
                self.metrics.optional_aborts += 1;
                self.retire_group_internal(reservation.group, false, writer_fenced);
                Ok(())
            }
            FrontierState::Retiring => {
                if writer_fenced {
                    self.release_group_writer_fence(reservation.group, reservation.alloc);
                }
                Ok(())
            }
            found => Err(FrontierError::InvalidState {
                expected: "Reserved or Writing",
                found,
            }),
        }
    }

    /// Release the writer fence of a previously aborted or invalidated
    /// reservation once its DMA has stopped, allowing `Retiring -> Free`.
    pub fn finish_writer_fence(
        &mut self,
        reservation: FrontierReservation,
    ) -> Result<(), FrontierError> {
        let state = self.reservation_entry(reservation)?.record.state;
        if state != FrontierState::Retiring {
            return Err(FrontierError::InvalidState {
                expected: "Retiring",
                found: state,
            });
        }
        let has_fence = self
            .slot_ref(reservation.alloc)
            .is_some_and(|s| s.writer_fences > 0);
        if !has_fence {
            return Err(FrontierError::InvalidState {
                expected: "Retiring with pending writer fence",
                found: state,
            });
        }
        self.release_group_writer_fence(reservation.group, reservation.alloc);
        Ok(())
    }

    /// Pin a `Ready` (or `Moving`, reading its still-live source) frontier
    /// group and its physical allocation generation through the final physical
    /// read. Pinned groups are strictly skipped by LRU eviction.
    pub fn pin_frontier_read(
        &mut self,
        group: FrontierGroupId,
    ) -> Result<(FrontierReadPin, FrontierReadGrant), FrontierError> {
        let grant = {
            let entry = self.group_entry(group)?;
            match entry.record.state {
                FrontierState::Ready | FrontierState::Moving => {}
                FrontierState::Retiring => return Err(FrontierError::Invalidated),
                found => {
                    return Err(FrontierError::InvalidState {
                        expected: "Ready or Moving",
                        found,
                    });
                }
            }
            let r = &entry.record;
            FrontierReadGrant {
                group,
                alloc: r.alloc,
                scope: r.scope,
                format: r.format,
                tp_layout: r.tp_layout,
                point: r.point,
                position: r.position,
                tail_len: r.tail_len,
                primary_anchor: r.primary_anchor,
                intervals: r.intervals.clone(),
                residual: r.residual,
            }
        };

        let was_zero = {
            let slot = self.slot_mut(grant.alloc)?;
            if slot.failed || slot.state == FrontierState::Retiring {
                return Err(FrontierError::Invalidated);
            }
            let was_zero = slot.user_readers == 0;
            slot.user_readers = slot
                .user_readers
                .checked_add(1)
                .expect("frontier read pin count overflow");
            was_zero
        };
        if was_zero {
            self.unlink_lru(group);
            self.record_access(group);
        }
        self.next_pin_id = self
            .next_pin_id
            .checked_add(1)
            .expect("frontier read pin id exhausted");
        let pin = FrontierReadPin(self.next_pin_id);
        self.read_pins.insert(
            pin,
            ReadPinEntry {
                group,
                alloc: grant.alloc,
            },
        );
        self.metrics.reads_pinned += 1;
        self.metrics.reads_active += 1;
        Ok((pin, grant))
    }

    // A moved group may still have readers on a detached, retiring slot.
    // Test that source for failure and the logical group for invalidation
    // independently so retirement never scans unrelated readers.
    fn read_valid(&self, pin: ReadPinEntry) -> bool {
        self.slot_ref(pin.alloc).is_some_and(|s| !s.failed)
            && self
                .get(pin.group)
                .is_some_and(|r| matches!(r.state, FrontierState::Ready | FrontierState::Moving))
    }

    /// Reads may be speculative or cancelled. Count only successful restore receipts.
    pub fn note_restore(&mut self, pin: FrontierReadPin) {
        if let Some(rec) = self.read_pins.get(&pin).copied()
            && self.read_valid(rec)
            && let Ok(entry) = self.group_entry_mut(rec.group)
            && !entry.restored
        {
            entry.restored = true;
            self.metrics.restored_groups += 1;
        }
    }

    /// Release a read pin after all physical reads have fenced.
    ///
    /// Returns `Ok(true)` if the read remained valid through completion, or
    /// `Ok(false)` if the frontier or its backing node/anchor was invalidated
    /// during the read.
    pub fn unpin_frontier_read(&mut self, pin: FrontierReadPin) -> Result<bool, FrontierError> {
        let rec = self
            .read_pins
            .remove(&pin)
            .ok_or(FrontierError::UnknownReadPin)?;
        self.metrics.reads_active = self.metrics.reads_active.saturating_sub(1);

        let still_valid = self.read_valid(rec);
        let (slot_state, remaining_user_readers) = {
            let slot = self.slot_mut(rec.alloc).expect("pinned slot exists");
            debug_assert!(slot.user_readers >= 1);
            slot.user_readers -= 1;
            (slot.state, slot.user_readers)
        };

        if slot_state == FrontierState::Retiring {
            self.pools[rec.alloc.pool.0 as usize].try_finish_retiring(rec.alloc.slot);
            self.try_finalize_retiring_group(rec.group);
        } else if remaining_user_readers == 0
            && let Ok(entry) = self.group_entry(rec.group)
            && entry.record.state == FrontierState::Ready
            && entry.record.alloc == rec.alloc
        {
            self.link_lru(rec.group);
        }

        Ok(still_valid)
    }

    /// Keep room for the next local capture by demoting the oldest unpinned
    /// group into spare pooled capacity. Never evict for speculative headroom.
    pub fn begin_spill(&mut self, pool: FrontierPoolId) -> Option<FrontierMoveGrant> {
        let src = self.pools.get(pool.0 as usize)?;
        if src.tier != FrontierTier::HostLocal
            || !src.writable()
            || !src.free_list.is_empty()
            || self.moves.values().any(|m| m.src.pool == pool)
        {
            return None;
        }
        let node = src.node;
        self.pick_free_pool(FrontierTier::HostPool, Some(node), Some(pool))?;
        let victim = self
            .lru_local
            .iter()
            .find_map(|&(_, id)| (self.get(id)?.alloc.pool == pool).then_some(id))?;
        self.begin_move(victim, FrontierRouteTier::HostPool, Some(node))
            .ok()
    }

    /// Begin an atomic `HostLocal <-> HostPool` (or cross-node `HostPool`)
    /// promotion/demotion/evacuation move (`Ready -> Moving`).
    ///
    /// Keeps the old source readable until [`Self::commit_move`]. Explicitly
    /// rejects `GpuWorkspace` and `Storage` destinations.
    pub fn begin_move(
        &mut self,
        group: FrontierGroupId,
        dst_tier: FrontierRouteTier,
        preferred_dst_node: Option<FrontierNodeId>,
    ) -> Result<FrontierMoveGrant, FrontierError> {
        let target_tier = self.validate_route_tier(dst_tier)?;
        let src = {
            let entry = self.group_entry(group)?;
            match entry.record.state {
                FrontierState::Ready => entry.record.alloc,
                FrontierState::Retiring => return Err(FrontierError::Invalidated),
                found => {
                    return Err(FrontierError::InvalidState {
                        expected: "Ready",
                        found,
                    });
                }
            }
        };

        // Exclude the current source pool so a move always allocates a distinct
        // destination slot (another tier or another node's pool).
        let exclude_pool = Some(src.pool);
        let dst_pool =
            if let Some(p) = self.pick_free_pool(target_tier, preferred_dst_node, exclude_pool) {
                p
            } else if let Some((_, victim)) =
                self.oldest_eligible(target_tier, exclude_pool, Some(group))
            {
                self.evict_victim(victim)
            } else {
                return Err(FrontierError::MoveCapacityExhausted);
            };

        self.next_move_id = self
            .next_move_id
            .checked_add(1)
            .expect("frontier move id exhausted");
        let move_id = FrontierMoveId(self.next_move_id);

        let dst = self.pools[dst_pool.0 as usize]
            .alloc_slot(SlotOwner::MoveDst(move_id), FrontierState::Writing)
            .expect("selected move dst pool has a free slot");

        // Pin source slot with move's own reader fence and unlink group from LRU.
        self.unlink_lru(group);
        {
            let src_slot = self.slot_mut(src).expect("live move src slot");
            src_slot.move_readers += 1;
            src_slot.move_pending = true;
            src_slot.state = FrontierState::Moving;
        }
        {
            let entry = self.group_entry_mut(group).expect("live move group");
            entry.record.state = FrontierState::Moving;
            entry.active_move = Some(move_id);
        }

        self.moves.insert(
            move_id,
            MoveEntry {
                group,
                src,
                dst,
                src_fenced: false,
                dst_fenced: false,
                aborted: false,
                src_failed: false,
                dst_failed: false,
            },
        );
        self.metrics.moves_started += 1;

        Ok(FrontierMoveGrant {
            move_id,
            group,
            src,
            dst,
        })
    }

    /// Atomically swap a `Moving` frontier group to its new destination slot
    /// (`Moving -> Ready`) after both source-read and destination-write fences
    /// complete.
    ///
    /// Existing readers pinned on the old source slot keep the old slot in
    /// `Retiring` until their `unpin_frontier_read` completes. If the
    /// destination failed while moving, keeps the healthy source and retires
    /// the destination.
    pub fn commit_move(
        &mut self,
        move_id: FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), FrontierError> {
        let mv = *self.moves.get(&move_id).ok_or(FrontierError::UnknownMove)?;
        if mv.aborted {
            return Err(FrontierError::InvalidState {
                expected: "non-aborted move",
                found: FrontierState::Retiring,
            });
        }
        if !src_read_fenced || !dst_write_fenced {
            return Err(FrontierError::MoveFencePending);
        }
        self.moves.remove(&move_id);

        // Release move fences on src and dst.
        {
            let src_slot = self.slot_mut(mv.src).expect("move src slot");
            debug_assert!(src_slot.move_readers >= 1);
            src_slot.move_readers -= 1;
            src_slot.move_pending = false;
        }
        {
            let dst_slot = self.slot_mut(mv.dst).expect("move dst slot");
            debug_assert!(dst_slot.writer_fences >= 1);
            dst_slot.writer_fences -= 1;
        }

        let group_state = self.group_entry(mv.group).map(|e| e.record.state).ok();
        let group_retiring = group_state != Some(FrontierState::Moving) || mv.src_failed;

        if group_retiring {
            // Group was invalidated during move: retire both dst and src.
            self.retire_detached_slot(mv.dst);
            if let Ok(entry) = self.group_entry_mut(mv.group) {
                entry.active_move = None;
            }
            self.pools[mv.src.pool.0 as usize].try_finish_retiring(mv.src.slot);
            self.try_finalize_retiring_group(mv.group);
            self.metrics.moves_aborted += 1;
            return Err(FrontierError::Invalidated);
        }

        let dst_unusable = mv.dst_failed
            || self
                .slot_ref(mv.dst)
                .is_none_or(|s| s.failed || s.quarantined || s.state == FrontierState::Retiring);
        if dst_unusable {
            // Failure on destination: keep healthy source and retire destination!
            self.retire_detached_slot(mv.dst);
            let src_user_readers = {
                let src_slot = self.slot_mut(mv.src).expect("healthy src slot");
                src_slot.state = FrontierState::Ready;
                src_slot.user_readers
            };
            {
                let entry = self.group_entry_mut(mv.group).expect("live group");
                entry.active_move = None;
                entry.record.state = FrontierState::Ready;
            }
            if src_user_readers == 0 {
                self.link_lru(mv.group);
            }
            self.metrics.moves_aborted += 1;
            return Err(FrontierError::DestinationFailed);
        }

        // Atomic swap: detach old src into Retiring (still pinned by any
        // concurrent readers!) and attach dst as Ready owner of group.
        {
            let src_slot = self.slot_mut(mv.src).expect("old src slot");
            src_slot.owner = None;
            src_slot.state = FrontierState::Retiring;
        }
        self.pools[mv.src.pool.0 as usize].try_finish_retiring(mv.src.slot);

        {
            let dst_slot = self.slot_mut(mv.dst).expect("new dst slot");
            dst_slot.owner = Some(SlotOwner::Group(mv.group));
            dst_slot.state = FrontierState::Ready;
        }
        {
            let entry = self.group_entry_mut(mv.group).expect("live group");
            entry.active_move = None;
            entry.record.alloc = mv.dst;
            entry.record.state = FrontierState::Ready;
        }
        // New destination has 0 user readers so far; group is immediately LRU-eligible.
        self.link_lru(mv.group);
        self.metrics.moves_committed += 1;
        Ok(())
    }

    /// Abort an in-flight move, keeping the healthy source readable and
    /// retiring the destination.
    ///
    /// If either fence is not yet complete (`false`), the move remains tracked
    /// until [`Self::finish_move_fences`] releases the remaining fence(s),
    /// ensuring zero premature slot reuse.
    pub fn abort_move(
        &mut self,
        move_id: FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), FrontierError> {
        let mv = self
            .moves
            .get_mut(&move_id)
            .ok_or(FrontierError::UnknownMove)?;
        if !mv.aborted {
            mv.aborted = true;
            self.metrics.moves_aborted += 1;
        }
        self.apply_move_fences(move_id, src_read_fenced, dst_write_fenced)
    }

    /// Deliver delayed fence completion for an already-aborted move.
    pub fn finish_move_fences(
        &mut self,
        move_id: FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), FrontierError> {
        let mv = self.moves.get(&move_id).ok_or(FrontierError::UnknownMove)?;
        if !mv.aborted {
            return Err(FrontierError::InvalidState {
                expected: "aborted move",
                found: FrontierState::Moving,
            });
        }
        self.apply_move_fences(move_id, src_read_fenced, dst_write_fenced)
    }

    fn apply_move_fences(
        &mut self,
        move_id: FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), FrontierError> {
        let (group, src, dst, release_src, release_dst, dst_already_fenced, done) = {
            let mv = self
                .moves
                .get_mut(&move_id)
                .ok_or(FrontierError::UnknownMove)?;
            let dst_already_fenced = mv.dst_fenced;
            let release_src = src_read_fenced && !mv.src_fenced;
            let release_dst = dst_write_fenced && !mv.dst_fenced;
            if release_src {
                mv.src_fenced = true;
            }
            if release_dst {
                mv.dst_fenced = true;
            }
            (
                mv.group,
                mv.src,
                mv.dst,
                release_src,
                release_dst,
                dst_already_fenced,
                mv.src_fenced && mv.dst_fenced,
            )
        };

        // Mark destination Retiring on abort if its fence was not already released.
        if !dst_already_fenced {
            if let Ok(dst_slot) = self.slot_mut(dst) {
                if dst_slot.state != FrontierState::Free {
                    dst_slot.state = FrontierState::Retiring;
                }
                if release_dst {
                    debug_assert!(dst_slot.writer_fences >= 1);
                    dst_slot.writer_fences -= 1;
                    dst_slot.owner = None;
                }
            }
            if release_dst {
                self.pools[dst.pool.0 as usize].try_finish_retiring(dst.slot);
            }
        }
        if release_src {
            let src_slot = self.slot_mut(src).expect("move src slot");
            debug_assert!(src_slot.move_readers >= 1);
            src_slot.move_readers -= 1;
        }

        if !done {
            return Ok(());
        }

        // Both fences complete: finalize abort and restore healthy source or
        // finish retiring an invalidated group.
        let mv = self.moves.remove(&move_id).expect("live aborted move");
        self.slot_mut(src).expect("move source").move_pending = false;
        let group_retiring = self
            .group_entry(group)
            .map(|e| e.record.state != FrontierState::Moving)
            .unwrap_or(true)
            || mv.src_failed;

        if group_retiring {
            if let Ok(entry) = self.group_entry_mut(group) {
                entry.active_move = None;
            }
            self.pools[src.pool.0 as usize].try_finish_retiring(src.slot);
            self.try_finalize_retiring_group(group);
        } else {
            let src_user_readers = {
                let src_slot = self.slot_mut(src).expect("healthy src slot");
                src_slot.state = FrontierState::Ready;
                src_slot.user_readers
            };
            {
                let entry = self.group_entry_mut(group).expect("live group");
                entry.active_move = None;
                entry.record.state = FrontierState::Ready;
            }
            if src_user_readers == 0 {
                self.link_lru(group);
            }
        }
        Ok(())
    }

    /// Cascade invalidation when the last copy of a logical anchor page is lost
    /// (evicted or failed). Immediately transitions all dependent frontier
    /// groups to `Retiring`, freeing slots only once all reader/writer fences
    /// complete.
    pub fn invalidate_anchor(&mut self, key: PageKey) -> usize {
        let Some(dependents) = self.page_dependents.remove(&key) else {
            return 0;
        };
        let ids: Vec<FrontierGroupId> = dependents.into_iter().collect();
        let mut count = 0;
        for id in ids {
            if self.group_entry(id).is_ok() {
                self.retire_group_internal(id, false, false);
                count += 1;
            }
        }
        self.metrics.invalidations_anchor += count as u64;
        count
    }

    /// Invalidate dependent frontier groups anchored on `key` whose recorded
    /// incarnation does not match `live_incarnation` (e.g., after an anchor
    /// page is evicted and rebuilt).
    pub fn invalidate_stale_anchor_incarnations(
        &mut self,
        key: PageKey,
        live_incarnation: u64,
    ) -> usize {
        let Some(dependents) = self.page_dependents.get(&key) else {
            return 0;
        };
        let stale: Vec<FrontierGroupId> = dependents
            .iter()
            .copied()
            .filter(|&id| {
                self.group_entry(id).is_ok_and(|e| {
                    e.record.indexed_anchors.iter().any(|&a| {
                        matches!(a, FrontierAnchor::Page { key: k, incarnation } if k == key && incarnation != live_incarnation)
                    })
                })
            })
            .collect();
        let mut count = 0;
        for id in stale {
            if self.group_entry(id).is_ok() {
                self.retire_group_internal(id, false, false);
                count += 1;
            }
        }
        self.metrics.invalidations_anchor += count as u64;
        count
    }

    /// Invalidate all frontier pools hosted on `node` (e.g., on node loss).
    ///
    /// Invalidates groups first (`-> Retiring`), quarantining allocations when
    /// `quarantine_until_fenced` is `true`. If an in-flight move has its
    /// destination on `node` and its source on a healthy node, the healthy
    /// source is preserved and the destination is marked failed.
    pub fn invalidate_node(
        &mut self,
        node: FrontierNodeId,
        quarantine_until_fenced: bool,
    ) -> usize {
        let pool_ids: Vec<FrontierPoolId> = self
            .pools
            .iter()
            .filter(|p| p.node == node && !p.failed)
            .map(|p| p.id)
            .collect();
        let mut invalidated = 0usize;
        for pid in pool_ids {
            invalidated += self.fail_pool_internal(pid, quarantine_until_fenced);
        }
        self.metrics.invalidations_node += invalidated as u64;
        invalidated
    }

    /// Invalidate any frontier pools correlated with a failed directory
    /// [`RegionId`].
    pub fn invalidate_region(&mut self, region: RegionId, quarantine_until_fenced: bool) -> usize {
        let Some(pool_ids) = self.region_to_pools.get(&region).cloned() else {
            return 0;
        };
        let mut invalidated = 0usize;
        for pid in pool_ids {
            if self.pools.get(pid.0 as usize).is_some_and(|p| !p.failed) {
                invalidated += self.fail_pool_internal(pid, quarantine_until_fenced);
            }
        }
        self.metrics.invalidations_node += invalidated as u64;
        invalidated
    }

    fn fail_pool_internal(&mut self, pool_id: FrontierPoolId, quarantine: bool) -> usize {
        let (groups_on_pool, move_dsts_on_pool) = {
            let pool = &mut self.pools[pool_id.0 as usize];
            pool.failed = true;
            pool.draining = true;
            pool.free_list.clear();
            let mut groups = Vec::new();
            let mut move_dsts = Vec::new();
            for slot in &mut pool.slots {
                slot.failed = true;
                if quarantine && slot.state != FrontierState::Free {
                    slot.quarantined = true;
                }
                match slot.owner {
                    Some(SlotOwner::Group(g)) => groups.push(g),
                    Some(SlotOwner::MoveDst(m)) => move_dsts.push(m),
                    None => {}
                }
                if slot.state != FrontierState::Free {
                    slot.state = FrontierState::Retiring;
                }
            }
            (groups, move_dsts)
        };

        // Moves whose destination was on the failed pool keep their healthy
        // source alive and mark dst_failed.
        for move_id in move_dsts_on_pool {
            if let Some(mv) = self.moves.get_mut(&move_id) {
                mv.dst_failed = true;
            }
        }

        let mut invalidated = 0;
        for g in groups_on_pool {
            if let Ok(entry) = self.group_entry(g) {
                if let Some(mv_id) = entry.active_move
                    && let Some(mv) = self.moves.get_mut(&mv_id)
                {
                    mv.src_failed = true;
                }
                self.retire_group_internal(g, quarantine, false);
                invalidated += 1;
            }
        }
        invalidated
    }

    /// Explicitly invalidate a single frontier group (`-> Retiring`).
    ///
    /// When `quarantine_slot` is `true`, the physical slot will not be recycled
    /// back to `Free` even after fences drain until
    /// [`Self::release_quarantined_slot`] is called.
    pub fn invalidate_group(
        &mut self,
        group: FrontierGroupId,
        quarantine_slot: bool,
    ) -> Result<(), FrontierError> {
        let _ = self.group_entry(group)?;
        self.retire_group_internal(group, quarantine_slot, false);
        self.metrics.invalidations_group += 1;
        Ok(())
    }

    /// Clear quarantine on a previously quarantined slot after external fence
    /// verification; transitions `Retiring -> Free` if all fences have drained.
    pub fn release_quarantined_slot(
        &mut self,
        alloc: FrontierSlotAlloc,
    ) -> Result<(), FrontierError> {
        let owner_group = {
            let slot = self.slot_mut(alloc)?;
            if !slot.quarantined {
                return Err(FrontierError::NotQuarantined);
            }
            slot.quarantined = false;
            match slot.owner {
                Some(SlotOwner::Group(g)) => Some(g),
                _ => None,
            }
        };
        self.pools[alloc.pool.0 as usize].try_finish_retiring(alloc.slot);
        if let Some(g) = owner_group {
            self.try_finalize_retiring_group(g);
        }
        Ok(())
    }

    /// O(1) exact cut lookup returning a `Ready` or `Moving` frontier record.
    pub fn find_exact(&self, key: ExactCutKey) -> Option<&FrontierRecord> {
        let &id = self.exact_cuts.get(&key)?;
        self.get(id)
    }

    /// O(1) exact cut lookup returning the generational id.
    pub fn find_exact_id(&self, key: ExactCutKey) -> Option<FrontierGroupId> {
        self.exact_cuts.get(&key).copied()
    }

    /// Bounded candidate lookup with exact cut lookup first, scanning only the
    /// requested anchor buckets (retained full-page anchors and/or scoped
    /// root).
    pub fn find_candidates(&self, query: &FrontierLookupQuery<'_>) -> Vec<FrontierCandidate> {
        if query.max_candidates == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(query.max_candidates.min(16));
        let mut seen = HashSet::new();

        if let Some(exact_key) = query.exact_key
            && exact_key.scope == query.scope
            && exact_key.format == query.format
            && exact_key.tp_layout == query.tp_layout
            && let Some(&id) = self.exact_cuts.get(&exact_key)
            && let Some(rec) = self.get(id)
        {
            seen.insert(id);
            out.push(FrontierCandidate {
                id,
                exact: true,
                tier: rec.alloc.tier,
                node: rec.alloc.node,
                position: rec.position,
                tail_len: rec.tail_len,
                point: rec.point,
                primary_anchor: rec.primary_anchor,
            });
            if out.len() >= query.max_candidates {
                return out;
            }
        }

        let mut bucket_hits = Vec::new();
        for &anchor in query.anchors {
            let bucket_key = (query.scope, query.format, query.tp_layout, anchor);
            if let Some(ids) = self.anchor_buckets.get(&bucket_key) {
                for &id in ids {
                    if seen.insert(id)
                        && let Some(rec) = self.get(id)
                    {
                        bucket_hits.push(FrontierCandidate {
                            id,
                            exact: false,
                            tier: rec.alloc.tier,
                            node: rec.alloc.node,
                            position: rec.position,
                            tail_len: rec.tail_len,
                            point: rec.point,
                            primary_anchor: rec.primary_anchor,
                        });
                    }
                }
            }
        }

        // Prefer cheaper tier (HostLocal < HostPool), then deeper source
        // position so callers inspect the best candidates within the bound.
        bucket_hits.sort_unstable_by(|a, b| {
            a.tier
                .cmp(&b.tier)
                .then_with(|| b.position.cmp(&a.position))
                .then_with(|| a.id.cmp(&b.id))
        });
        let remaining = query.max_candidates - out.len();
        out.extend(bucket_hits.into_iter().take(remaining));
        out
    }

    /// Iterate over all currently searchable (`Ready` or `Moving`) frontier
    /// records.
    pub fn searchable_records(&self) -> impl Iterator<Item = &FrontierRecord> + '_ {
        self.exact_cuts.values().filter_map(|&id| self.get(id))
    }

    /// Verify all directory, slot-ownership, fence, LRU, and tier invariants.
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut expected_user_readers: HashMap<(u32, u32), u32> = HashMap::new();
        let mut expected_move_readers: HashMap<(u32, u32), u32> = HashMap::new();
        let mut expected_writers: HashMap<(u32, u32), u32> = HashMap::new();
        let mut claimed_slots: HashMap<(u32, u32), SlotOwner> = HashMap::new();

        // 1. Validate read pins.
        if self.read_pins.len() != self.metrics.reads_active as usize {
            return Err(format!(
                "reads_active {} != active read pins {}",
                self.metrics.reads_active,
                self.read_pins.len()
            ));
        }
        for pin in self.read_pins.values() {
            let slot = self
                .slot_ref(pin.alloc)
                .ok_or_else(|| format!("read pin references stale slot {:?}", pin.alloc))?;
            if slot.state == FrontierState::Free {
                return Err(format!("read pin references Free slot {:?}", pin.alloc));
            }
            *expected_user_readers
                .entry((pin.alloc.pool.0, pin.alloc.slot))
                .or_default() += 1;
        }

        // 2. Validate active moves.
        for (&move_id, mv) in &self.moves {
            if !mv.src_fenced {
                let src_slot = self
                    .slot_ref(mv.src)
                    .ok_or_else(|| format!("move {move_id:?} src slot stale"))?;
                if src_slot.state == FrontierState::Free {
                    return Err(format!("move {move_id:?} src recycled before fence"));
                }
                *expected_move_readers
                    .entry((mv.src.pool.0, mv.src.slot))
                    .or_default() += 1;
            }
            if !mv.dst_fenced {
                let dst_slot = self
                    .slot_ref(mv.dst)
                    .ok_or_else(|| format!("move {move_id:?} dst slot stale"))?;
                if dst_slot.state == FrontierState::Free {
                    return Err(format!("move {move_id:?} dst recycled before fence"));
                }
                *expected_writers
                    .entry((mv.dst.pool.0, mv.dst.slot))
                    .or_default() += 1;
                if let Some(prev) =
                    claimed_slots.insert((mv.dst.pool.0, mv.dst.slot), SlotOwner::MoveDst(move_id))
                {
                    return Err(format!(
                        "slot {:?} has duplicate owners {:?} and MoveDst({move_id:?})",
                        mv.dst, prev
                    ));
                }
            }
            let entry = self
                .group_entry(mv.group)
                .map_err(|_| format!("move {move_id:?} references missing group"))?;
            if entry.active_move != Some(move_id) {
                return Err(format!("move {move_id:?} not linked on group"));
            }
        }

        // 3. Validate groups, indexes, and LRU.
        let mut expected_exact = HashMap::new();
        let mut expected_buckets: HashMap<AnchorBucketKey, BTreeSet<FrontierGroupId>> =
            HashMap::new();
        let mut expected_dependents: HashMap<PageKey, HashSet<FrontierGroupId>> = HashMap::new();
        let mut expected_lru_local = BTreeSet::new();
        let mut expected_lru_pool = BTreeSet::new();
        let mut free_group_set: HashSet<u32> = self.free_groups.iter().copied().collect();
        if free_group_set.len() != self.free_groups.len() {
            return Err("duplicate index in free_groups".into());
        }
        let mut in_flight_writes = 0u32;

        for (idx, row) in self.groups.iter().enumerate() {
            let idx = idx as u32;
            let Some(entry) = &row.entry else {
                if row.generation < u32::MAX && !free_group_set.remove(&idx) {
                    return Err(format!("missing free group row {idx}"));
                }
                continue;
            };
            if free_group_set.contains(&idx) {
                return Err(format!("live group row {idx} also on free list"));
            }
            let r = &entry.record;
            if r.id.index != idx || r.id.generation != row.generation {
                return Err(format!("group {idx} id/generation mismatch"));
            }
            let slot = self
                .slot_ref(r.alloc)
                .ok_or_else(|| format!("group {:?} references stale slot {:?}", r.id, r.alloc))?;

            if slot.state != FrontierState::Free
                && let Some(prev) =
                    claimed_slots.insert((r.alloc.pool.0, r.alloc.slot), SlotOwner::Group(r.id))
            {
                return Err(format!(
                    "slot {:?} has duplicate owners {:?} and Group({:?})",
                    r.alloc, prev, r.id
                ));
            }

            match r.state {
                FrontierState::Free => {
                    return Err(format!("live group {:?} has state Free", r.id));
                }
                FrontierState::Reserved | FrontierState::Writing => {
                    if slot.state != r.state {
                        return Err(format!(
                            "group {:?} state {:?} != slot state {:?}",
                            r.id, r.state, slot.state
                        ));
                    }
                    if entry.indexed || entry.lru_age.is_some() || entry.active_move.is_some() {
                        return Err(format!("uncommitted group {:?} indexed or on LRU", r.id));
                    }
                    *expected_writers
                        .entry((r.alloc.pool.0, r.alloc.slot))
                        .or_default() += 1;
                    in_flight_writes += 1;
                }
                FrontierState::Ready => {
                    if slot.state != FrontierState::Ready || entry.active_move.is_some() {
                        return Err(format!("Ready group {:?} has invalid slot or move", r.id));
                    }
                    if !entry.indexed {
                        return Err(format!("Ready group {:?} not indexed", r.id));
                    }
                    let ek = entry
                        .exact_key
                        .ok_or_else(|| format!("Ready group {:?} missing exact_key", r.id))?;
                    if expected_exact.insert(ek, r.id).is_some() {
                        return Err("duplicate exact_key among Ready groups".into());
                    }
                    for &anchor in &r.indexed_anchors {
                        expected_buckets
                            .entry((r.scope, r.format, r.tp_layout, anchor))
                            .or_default()
                            .insert(r.id);
                        if let FrontierAnchor::Page { key, .. } = anchor {
                            expected_dependents.entry(key).or_default().insert(r.id);
                        }
                    }
                    if slot.user_readers == 0 {
                        let age = entry.lru_age.ok_or_else(|| {
                            format!("unpinned Ready group {:?} missing from LRU", r.id)
                        })?;
                        match r.alloc.tier {
                            FrontierTier::HostLocal => {
                                expected_lru_local.insert((age, r.id));
                            }
                            FrontierTier::HostPool => {
                                expected_lru_pool.insert((age, r.id));
                            }
                        }
                    } else if entry.lru_age.is_some() {
                        return Err(format!("pinned Ready group {:?} present on LRU", r.id));
                    }
                }
                FrontierState::Moving => {
                    if slot.state != FrontierState::Moving || entry.active_move.is_none() {
                        return Err(format!(
                            "Moving group {:?} missing move or slot state",
                            r.id
                        ));
                    }
                    if !entry.indexed || entry.lru_age.is_some() {
                        return Err(format!(
                            "Moving group {:?} must stay indexed and off LRU",
                            r.id
                        ));
                    }
                    let ek = entry
                        .exact_key
                        .ok_or_else(|| format!("Moving group {:?} missing exact_key", r.id))?;
                    if expected_exact.insert(ek, r.id).is_some() {
                        return Err("duplicate exact_key among Moving groups".into());
                    }
                    for &anchor in &r.indexed_anchors {
                        expected_buckets
                            .entry((r.scope, r.format, r.tp_layout, anchor))
                            .or_default()
                            .insert(r.id);
                        if let FrontierAnchor::Page { key, .. } = anchor {
                            expected_dependents.entry(key).or_default().insert(r.id);
                        }
                    }
                }
                FrontierState::Retiring => {
                    if entry.indexed || entry.lru_age.is_some() {
                        return Err(format!("Retiring group {:?} still indexed or on LRU", r.id));
                    }
                    if slot.writer_fences > 0 {
                        *expected_writers
                            .entry((r.alloc.pool.0, r.alloc.slot))
                            .or_default() += slot.writer_fences;
                        in_flight_writes += slot.writer_fences;
                    }
                    if slot.state == FrontierState::Free && entry.active_move.is_none() {
                        return Err(format!(
                            "Retiring group {:?} leaked after its slot freed and move ended",
                            r.id
                        ));
                    }
                }
            }
        }
        if !free_group_set.is_empty() {
            return Err("dangling index in free_groups".into());
        }
        if in_flight_writes != self.metrics.optional_in_flight_writes {
            return Err(format!(
                "optional_in_flight_writes {} != counted {in_flight_writes}",
                self.metrics.optional_in_flight_writes
            ));
        }
        if expected_exact != self.exact_cuts {
            return Err("exact_cuts index mismatch".into());
        }
        if expected_buckets != self.anchor_buckets {
            return Err("anchor_buckets index mismatch".into());
        }
        if expected_dependents != self.page_dependents {
            return Err("page_dependents index mismatch".into());
        }
        if expected_lru_local != self.lru_local || expected_lru_pool != self.lru_pool {
            return Err("tier LRU mismatch".into());
        }

        // 4. Validate every pool and physical slot.
        for (pid, pool) in self.pools.iter().enumerate() {
            let pid = pid as u32;
            let free_set: HashSet<u32> = pool.free_list.iter().copied().collect();
            if free_set.len() != pool.free_list.len() {
                return Err(format!("pool {pid} has duplicate slot in free_list"));
            }
            if pool.failed && !pool.free_list.is_empty() {
                return Err(format!("failed pool {pid} still has free slots"));
            }
            for (sidx, slot) in pool.slots.iter().enumerate() {
                let sidx = sidx as u32;
                let key = (pid, sidx);
                let exp_u = expected_user_readers.get(&key).copied().unwrap_or(0);
                let exp_m = expected_move_readers.get(&key).copied().unwrap_or(0);
                let exp_w = expected_writers.get(&key).copied().unwrap_or(0);
                if slot.user_readers != exp_u
                    || slot.move_readers != exp_m
                    || slot.writer_fences != exp_w
                {
                    return Err(format!(
                        "pool {pid} slot {sidx} fence mismatch: actual (u={},m={},w={}) vs expected (u={exp_u},m={exp_m},w={exp_w})",
                        slot.user_readers, slot.move_readers, slot.writer_fences
                    ));
                }
                let owns_move = matches!(slot.owner, Some(SlotOwner::Group(id))
                    if self.group_entry(id).is_ok_and(|g| g.active_move.is_some()));
                if slot.move_pending != owns_move {
                    return Err(format!("pool {pid} slot {sidx} move ownership mismatch"));
                }
                let on_free = free_set.contains(&sidx);
                match slot.state {
                    FrontierState::Free => {
                        if slot.total_fences() != 0 || slot.quarantined || slot.owner.is_some() {
                            return Err(format!(
                                "Free slot ({pid},{sidx}) still fenced, quarantined, or owned"
                            ));
                        }
                        if !pool.failed && !on_free {
                            return Err(format!("Free slot ({pid},{sidx}) missing from free_list"));
                        }
                    }
                    FrontierState::Retiring => {
                        if on_free {
                            return Err(format!("Retiring slot ({pid},{sidx}) on free_list"));
                        }
                        if slot.can_recycle() {
                            return Err(format!(
                                "Retiring slot ({pid},{sidx}) leaked with zero fences"
                            ));
                        }
                    }
                    _ => {
                        if on_free {
                            return Err(format!(
                                "Active slot ({pid},{sidx}) in {:?} is on free_list",
                                slot.state
                            ));
                        }
                        if slot.owner != claimed_slots.get(&key).copied() {
                            return Err(format!("slot ({pid},{sidx}) owner mismatch"));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // ---- Internal helpers ----

    fn next_age(&mut self) -> u64 {
        self.next_seq = self
            .next_seq
            .checked_add(1)
            .expect("frontier lru sequence exhausted");
        self.next_seq
    }

    fn alloc_group_id(&mut self) -> FrontierGroupId {
        let index = if let Some(idx) = self.free_groups.pop() {
            idx
        } else {
            let idx = u32::try_from(self.groups.len()).expect("frontier group index exhausted");
            self.groups.push(GroupRow::default());
            idx
        };
        let row = &mut self.groups[index as usize];
        row.generation = row
            .generation
            .checked_add(1)
            .expect("frontier group generation exhausted");
        FrontierGroupId {
            index,
            generation: row.generation,
        }
    }

    fn group_entry(&self, id: FrontierGroupId) -> Result<&GroupEntry, FrontierError> {
        let row = self
            .groups
            .get(id.index as usize)
            .ok_or(FrontierError::UnknownGroup(id))?;
        if row.generation != id.generation {
            return Err(FrontierError::UnknownGroup(id));
        }
        row.entry.as_ref().ok_or(FrontierError::UnknownGroup(id))
    }

    fn group_entry_mut(&mut self, id: FrontierGroupId) -> Result<&mut GroupEntry, FrontierError> {
        let row = self
            .groups
            .get_mut(id.index as usize)
            .ok_or(FrontierError::UnknownGroup(id))?;
        if row.generation != id.generation {
            return Err(FrontierError::UnknownGroup(id));
        }
        row.entry.as_mut().ok_or(FrontierError::UnknownGroup(id))
    }

    fn slot_ref(&self, alloc: FrontierSlotAlloc) -> Option<&PhysicalSlot> {
        let slot = self
            .pools
            .get(alloc.pool.0 as usize)?
            .slots
            .get(alloc.slot as usize)?;
        (slot.generation == alloc.generation).then_some(slot)
    }

    fn slot_mut(&mut self, alloc: FrontierSlotAlloc) -> Result<&mut PhysicalSlot, FrontierError> {
        let slot = self
            .pools
            .get_mut(alloc.pool.0 as usize)
            .ok_or(FrontierError::UnknownPool(alloc.pool))?
            .slots
            .get_mut(alloc.slot as usize)
            .ok_or(FrontierError::StaleGeneration)?;
        if slot.generation != alloc.generation {
            return Err(FrontierError::StaleGeneration);
        }
        Ok(slot)
    }

    fn has_writable_pool(&self, tier: FrontierTier, exclude: Option<FrontierPoolId>) -> bool {
        self.pools
            .iter()
            .any(|p| p.tier == tier && p.writable() && exclude != Some(p.id))
    }

    fn pick_free_pool(
        &self,
        tier: FrontierTier,
        preferred_node: Option<FrontierNodeId>,
        exclude: Option<FrontierPoolId>,
    ) -> Option<FrontierPoolId> {
        let fits = |p: &HostFrontierPool| {
            exclude.is_none_or(|src| p.group_bytes >= self.pools[src.0 as usize].group_bytes)
        };
        if let Some(node) = preferred_node
            && let Some(p) = self.pools.iter().find(|p| {
                fits(p)
                    && p.tier == tier
                    && p.node == node
                    && p.writable()
                    && exclude != Some(p.id)
                    && !p.free_list.is_empty()
            })
        {
            return Some(p.id);
        }
        self.pools
            .iter()
            .filter(|p| {
                fits(p)
                    && p.tier == tier
                    && p.writable()
                    && exclude != Some(p.id)
                    && !p.free_list.is_empty()
            })
            .max_by_key(|p| p.free_list.len())
            .map(|p| p.id)
    }

    fn lru_set_mut(&mut self, tier: FrontierTier) -> &mut BTreeSet<LruKey> {
        match tier {
            FrontierTier::HostLocal => &mut self.lru_local,
            FrontierTier::HostPool => &mut self.lru_pool,
        }
    }

    fn record_access(&mut self, id: FrontierGroupId) {
        // Express reuse protection in accesses, so it decays under pressure.
        // An output cut can extend a conversation, but proven reuse wins over
        // either kind of first publication. No class is permanently protected.
        let population = (self.lru_local.len() + self.lru_pool.len()) as u64;
        let age = self.next_age();
        let entry = self.group_entry_mut(id).expect("live frontier");
        if entry.retention_age != 0 {
            entry.reuse_count = (entry.reuse_count + 1).min(2);
        }
        let credit = match entry.reuse_count {
            0 if entry.record.point == FrontierPoint::Output => population / 16,
            0 => 0,
            1 => population / 4,
            _ => population / 2,
        };
        entry.retention_age = age.saturating_add(credit).max(entry.retention_age);
    }

    fn link_lru(&mut self, id: FrontierGroupId) {
        if self.group_entry(id).expect("live frontier").retention_age == 0 {
            self.record_access(id);
        }
        let (tier, age, prev_age) = {
            let entry = self.group_entry_mut(id).expect("live group for lru");
            let age = entry.retention_age;
            let prev = entry.lru_age.replace(age);
            (entry.record.alloc.tier, age, prev)
        };
        let set = self.lru_set_mut(tier);
        if let Some(old) = prev_age {
            set.remove(&(old, id));
        }
        set.insert((age, id));
    }

    fn unlink_lru(&mut self, id: FrontierGroupId) {
        let Ok(entry) = self.group_entry_mut(id) else {
            return;
        };
        let Some(age) = entry.lru_age.take() else {
            return;
        };
        let tier = entry.record.alloc.tier;
        self.lru_set_mut(tier).remove(&(age, id));
    }

    fn touch_lru(&mut self, id: FrontierGroupId) {
        let linked = self
            .group_entry(id)
            .is_ok_and(|entry| entry.lru_age.is_some());
        self.record_access(id);
        if linked {
            self.link_lru(id);
        }
    }

    fn oldest_eligible(
        &self,
        tier: FrontierTier,
        exclude_pool: Option<FrontierPoolId>,
        exclude_group: Option<FrontierGroupId>,
    ) -> Option<LruKey> {
        let lru = match tier {
            FrontierTier::HostLocal => &self.lru_local,
            FrontierTier::HostPool => &self.lru_pool,
        };
        for &(age, id) in lru {
            if exclude_group == Some(id) {
                continue;
            }
            let Ok(entry) = self.group_entry(id) else {
                continue;
            };
            let alloc = entry.record.alloc;
            if exclude_pool == Some(alloc.pool) {
                continue;
            }
            let pool = &self.pools[alloc.pool.0 as usize];
            if !pool.writable()
                || exclude_pool
                    .is_some_and(|src| pool.group_bytes < self.pools[src.0 as usize].group_bytes)
            {
                continue;
            }
            return Some((age, id));
        }
        None
    }

    /// Counts live candidates and reports recent eviction evidence at this
    /// exact scope and incarnation. A different branch may share the anchor.
    pub fn anchor_status(
        &self,
        scope: u128,
        format: u128,
        layout: TpLayout,
        anchor: FrontierAnchor,
    ) -> (usize, bool) {
        let key = (scope, format, layout, anchor);
        (
            self.anchor_buckets.get(&key).map_or(0, BTreeSet::len),
            self.recent_evictions.contains_key(&key),
        )
    }

    fn evict_victim(&mut self, victim: FrontierGroupId) -> FrontierPoolId {
        let alloc = self
            .group_entry(victim)
            .expect("eligible victim")
            .record
            .alloc;
        let tier = alloc.tier;
        let record = &self.groups[victim.index as usize]
            .entry
            .as_ref()
            .unwrap()
            .record;
        for &anchor in &record.indexed_anchors {
            let key = (record.scope, record.format, record.tp_layout, anchor);
            self.eviction_history.push_back(key);
            *self.recent_evictions.entry(key).or_default() += 1;
            if self.eviction_history.len() > 8192 {
                let expired = self.eviction_history.pop_front().unwrap();
                let count = self.recent_evictions.get_mut(&expired).unwrap();
                *count -= 1;
                if *count == 0 {
                    self.recent_evictions.remove(&expired);
                }
            }
        }
        if !self.group_entry(victim).expect("live victim").restored {
            self.metrics.evictions_without_restore += 1;
        }
        self.retire_group_internal(victim, false, false);
        match tier {
            FrontierTier::HostLocal => self.metrics.evictions_host_local += 1,
            FrontierTier::HostPool => self.metrics.evictions_host_pool += 1,
        }
        alloc.pool
    }

    fn index_group(&mut self, id: FrontierGroupId) {
        let (exact_key, scope, format, tp_layout, anchors) = {
            let entry = self.group_entry_mut(id).expect("live group");
            if entry.indexed {
                return;
            }
            entry.indexed = true;
            (
                entry.exact_key.expect("indexed group has exact_key"),
                entry.record.scope,
                entry.record.format,
                entry.record.tp_layout,
                entry.record.indexed_anchors.clone(),
            )
        };
        self.exact_cuts.insert(exact_key, id);
        for anchor in anchors {
            self.anchor_buckets
                .entry((scope, format, tp_layout, anchor))
                .or_default()
                .insert(id);
            if let FrontierAnchor::Page { key, .. } = anchor {
                self.page_dependents.entry(key).or_default().insert(id);
            }
        }
    }

    fn unindex_group(&mut self, id: FrontierGroupId) {
        let (exact_key, scope, format, tp_layout, anchors) = {
            let Ok(entry) = self.group_entry_mut(id) else {
                return;
            };
            if !entry.indexed {
                return;
            }
            entry.indexed = false;
            (
                entry.exact_key,
                entry.record.scope,
                entry.record.format,
                entry.record.tp_layout,
                entry.record.indexed_anchors.clone(),
            )
        };
        if let Some(ek) = exact_key
            && self.exact_cuts.get(&ek) == Some(&id)
        {
            self.exact_cuts.remove(&ek);
        }
        for anchor in anchors {
            let bkey = (scope, format, tp_layout, anchor);
            if let Some(set) = self.anchor_buckets.get_mut(&bkey) {
                set.remove(&id);
                if set.is_empty() {
                    self.anchor_buckets.remove(&bkey);
                }
            }
            if let FrontierAnchor::Page { key, .. } = anchor
                && let Some(deps) = self.page_dependents.get_mut(&key)
            {
                deps.remove(&id);
                if deps.is_empty() {
                    self.page_dependents.remove(&key);
                }
            }
        }
    }

    fn retire_detached_slot(&mut self, alloc: FrontierSlotAlloc) {
        if let Ok(slot) = self.slot_mut(alloc) {
            slot.owner = None;
            if slot.state != FrontierState::Free {
                slot.state = FrontierState::Retiring;
            }
        }
        self.pools[alloc.pool.0 as usize].try_finish_retiring(alloc.slot);
    }

    fn release_group_writer_fence(&mut self, group: FrontierGroupId, alloc: FrontierSlotAlloc) {
        let had_fence = if let Ok(slot) = self.slot_mut(alloc) {
            if slot.writer_fences > 0 {
                slot.writer_fences -= 1;
                true
            } else {
                false
            }
        } else {
            false
        };
        if had_fence {
            self.metrics.optional_in_flight_writes =
                self.metrics.optional_in_flight_writes.saturating_sub(1);
        }
        self.pools[alloc.pool.0 as usize].try_finish_retiring(alloc.slot);
        self.try_finalize_retiring_group(group);
    }

    fn retire_group_internal(
        &mut self,
        group: FrontierGroupId,
        quarantine: bool,
        release_writer_fence: bool,
    ) {
        self.unindex_group(group);
        self.unlink_lru(group);

        let alloc = {
            let Ok(entry) = self.group_entry_mut(group) else {
                return;
            };
            entry.record.state = FrontierState::Retiring;
            entry.record.alloc
        };

        let mut dec_in_flight = false;
        if let Ok(slot) = self.slot_mut(alloc) {
            if slot.state != FrontierState::Free {
                slot.state = FrontierState::Retiring;
            }
            if quarantine {
                slot.quarantined = true;
            }
            if release_writer_fence && slot.writer_fences > 0 {
                slot.writer_fences -= 1;
                dec_in_flight = true;
            }
        }
        if dec_in_flight {
            self.metrics.optional_in_flight_writes =
                self.metrics.optional_in_flight_writes.saturating_sub(1);
        }

        self.pools[alloc.pool.0 as usize].try_finish_retiring(alloc.slot);
        self.try_finalize_retiring_group(group);
    }

    fn try_finalize_retiring_group(&mut self, group: FrontierGroupId) {
        let ready_to_free = {
            let Ok(entry) = self.group_entry(group) else {
                return;
            };
            if entry.record.state != FrontierState::Retiring || entry.active_move.is_some() {
                return;
            }
            let alloc = entry.record.alloc;
            self.slot_ref(alloc)
                .map(|s| {
                    s.state == FrontierState::Free
                        || (s.failed && s.total_fences() == 0 && !s.quarantined)
                })
                .unwrap_or(true)
        };
        if ready_to_free {
            let alloc = self
                .group_entry(group)
                .expect("retiring group")
                .record
                .alloc;
            if let Ok(slot) = self.slot_mut(alloc)
                && slot.owner == Some(SlotOwner::Group(group))
            {
                slot.owner = None;
            }
            let row = &mut self.groups[group.index as usize];
            row.entry = None;
            if row.generation < u32::MAX {
                self.free_groups.push(group.index);
            }
        }
    }
}
