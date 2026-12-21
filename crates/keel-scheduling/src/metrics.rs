//! Compact counter history for control-plane snapshots and frontier observability.
use std::time::Instant;

use keel_pages::{FrontierMetrics, FrontierTier, TransferLaneCounters};
use serde::{Deserialize, Serialize};

use crate::kv::{RestorePlan, TailCopySource};

/// Reason an optional frontier save was skipped without failing admission or P/D.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FrontierSaveSkipReason {
    Disabled,
    Backpressure,
    NoStaging,
    TrimMismatch,
    CanonicalConflict,
    CapacityExhausted,
}

/// Comprehensive observability snapshot for KV pages and host Request Frontiers.
///
/// Shared across `keel-engine`, `keel-node`, `keel-router`, and `keel-models`
/// admin snapshots (`GET /admin/v1/cluster`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FrontierObservabilityMetrics {
    /// Complete immutable full-page hits served to admitted requests.
    pub full_page_hits: u64,
    /// Partial-page tail hits restored from a Frontier Group's private tail.
    pub partial_page_hits_private_tail: u64,
    /// Partial-page branch forks cloned from an older branch's sealed full page.
    pub partial_page_hits_sealed_fork: u64,
    /// Generated full pages physically sealed via `SealRange` / `LocalCache::seal_range`.
    pub generated_pages_sealed: u64,
    /// Exact cut frontier state hits (`C == F`) served from `HostLocal`.
    pub exact_frontier_hits_host_local: u64,
    /// Exact cut frontier state hits (`C == F`) served from `HostPool`.
    pub exact_frontier_hits_host_pool: u64,
    /// Clipped/interior frontier state hits (`C < F`) served from `HostLocal`.
    pub clipped_frontier_hits_host_local: u64,
    /// Clipped/interior frontier state hits (`C < F`) served from `HostPool`.
    pub clipped_frontier_hits_host_pool: u64,
    /// Rows restored at each negotiated group index.
    pub restored_rows: [u64; crate::kv::MAX_RESTORE_GROUPS],
    /// Optional frontier saves skipped because retention is disabled (`budget == 0`).
    pub skipped_saves_disabled: u64,
    /// Optional frontier saves skipped due to optional transfer lane backpressure.
    pub skipped_saves_backpressure: u64,
    /// Optional frontier saves skipped because no hybrid/staging slot was available.
    pub skipped_saves_no_staging: u64,
    /// Optional frontier saves skipped due to stop-trim / engine cursor disagreement.
    pub skipped_saves_trim_mismatch: u64,
    /// Optional frontier saves skipped due to canonical chain conflict or unconfirmed seal.
    pub skipped_saves_canonical_conflict: u64,
    /// Optional frontier saves skipped because host frontier pools were full/pinned.
    pub skipped_saves_capacity_exhausted: u64,
    /// Physical replay rows executed for new prompt suffix tokens past `K`.
    pub replay_rows_tail: u64,
    /// Protected rows replayed for window coverage or a legal media cut.
    pub replay_rows_prefix: u64,
    /// Physical replay rows added by alignment rounding.
    pub replay_rows_alignment: u64,
    /// Physical replay rows executed read-only below `R` on full prompt hits (`P == R`).
    pub replay_rows_read_only_full_hit: u64,
    /// Actual transferred payload bytes (distinct from selected row counts and allocated bytes).
    pub transferred_payload_bytes: u64,
    /// Allocated host frontier arena bytes on `HostLocal`.
    pub allocated_frontier_bytes_host_local: u64,
    /// Allocated host frontier arena bytes on `HostPool`.
    pub allocated_frontier_bytes_host_pool: u64,
    /// Allocated fixed Frontier Group slots on `HostLocal`.
    pub allocated_frontier_groups_host_local: u32,
    /// Allocated fixed Frontier Group slots on `HostPool`.
    pub allocated_frontier_groups_host_pool: u32,
    /// Currently in-flight mandatory P/D transfer operations.
    pub mandatory_pd_in_flight: u32,
    /// Currently in-flight optional frontier write operations.
    pub optional_frontier_in_flight: u32,
    /// Completed mandatory P/D transfers.
    pub mandatory_pd_completed: u64,
    /// Completed optional frontier writes.
    pub optional_frontier_completed: u64,
    /// Cumulative queue wait time (microseconds) for mandatory P/D transfers.
    pub mandatory_pd_queue_time_us_total: u64,
    /// Cumulative queue wait time (microseconds) for optional frontier transfers.
    pub optional_frontier_queue_time_us_total: u64,
    /// Optional frontier load failures that fenced, discarded partial writes, and replanned cleanly.
    pub optional_load_failures_recovered: u64,
    /// Underlying `FrontierDirectory` lifecycle counters.
    pub directory: FrontierMetrics,
}

impl FrontierObservabilityMetrics {
    /// Records an executed (not merely projected!) restore plan into the metrics.
    pub fn record_executed_restore(
        &mut self,
        plan: &RestorePlan,
        matched_pages: u32,
        frontier_tier: Option<FrontierTier>,
    ) {
        self.full_page_hits = self.full_page_hits.saturating_add(u64::from(matched_pages));
        for tc in &plan.tail_copies {
            match tc.source {
                TailCopySource::FrontierPrivateTail { .. } => {
                    self.partial_page_hits_private_tail =
                        self.partial_page_hits_private_tail.saturating_add(1);
                }
                TailCopySource::SealedPageClone { .. } => {
                    self.partial_page_hits_sealed_fork =
                        self.partial_page_hits_sealed_fork.saturating_add(1);
                }
            }
        }
        if let (Some(src), Some(tier)) = (plan.frontier, frontier_tier) {
            let exact = plan.cursor == src.source_position;
            match (tier, exact) {
                (FrontierTier::HostLocal, true) => {
                    self.exact_frontier_hits_host_local =
                        self.exact_frontier_hits_host_local.saturating_add(1);
                }
                (FrontierTier::HostPool, true) => {
                    self.exact_frontier_hits_host_pool =
                        self.exact_frontier_hits_host_pool.saturating_add(1);
                }
                (FrontierTier::HostLocal, false) => {
                    self.clipped_frontier_hits_host_local =
                        self.clipped_frontier_hits_host_local.saturating_add(1);
                }
                (FrontierTier::HostPool, false) => {
                    self.clipped_frontier_hits_host_pool =
                        self.clipped_frontier_hits_host_pool.saturating_add(1);
                }
            }
        }
        for (total, range) in self.restored_rows.iter_mut().zip(plan.groups.iter()) {
            *total = total.saturating_add(range.len());
        }

        // Classify physical replay rows (`N = P - C`) by reason.
        if !plan.is_handoff {
            let p = plan.prompt_len;
            let r = plan.protected_end;
            let k = plan.available_kv_end;
            let c = plan.cursor;
            let target = k.min(p.saturating_sub(1));
            let backup = target.saturating_sub(c);
            let alignment = plan.alignment_replay.min(backup);
            self.replay_rows_alignment = self.replay_rows_alignment.saturating_add(alignment);
            self.replay_rows_prefix = self.replay_rows_prefix.saturating_add(backup - alignment);
            if p <= r && c < r {
                self.replay_rows_read_only_full_hit =
                    self.replay_rows_read_only_full_hit.saturating_add(r - c);
            } else {
                self.replay_rows_tail = self.replay_rows_tail.saturating_add(p - target);
            }
        }
    }

    pub fn record_skip(&mut self, reason: FrontierSaveSkipReason) {
        match reason {
            FrontierSaveSkipReason::Disabled => {
                self.skipped_saves_disabled = self.skipped_saves_disabled.saturating_add(1);
            }
            FrontierSaveSkipReason::Backpressure => {
                self.skipped_saves_backpressure = self.skipped_saves_backpressure.saturating_add(1);
            }
            FrontierSaveSkipReason::NoStaging => {
                self.skipped_saves_no_staging = self.skipped_saves_no_staging.saturating_add(1);
            }
            FrontierSaveSkipReason::TrimMismatch => {
                self.skipped_saves_trim_mismatch =
                    self.skipped_saves_trim_mismatch.saturating_add(1);
            }
            FrontierSaveSkipReason::CanonicalConflict => {
                self.skipped_saves_canonical_conflict =
                    self.skipped_saves_canonical_conflict.saturating_add(1);
            }
            FrontierSaveSkipReason::CapacityExhausted => {
                self.skipped_saves_capacity_exhausted =
                    self.skipped_saves_capacity_exhausted.saturating_add(1);
            }
        }
    }

    pub fn sync_transfer_lanes(&mut self, lanes: TransferLaneCounters) {
        self.mandatory_pd_in_flight = lanes.mandatory_in_flight;
        self.optional_frontier_in_flight = lanes.optional_in_flight;
        self.mandatory_pd_completed = lanes.mandatory_completed;
        self.optional_frontier_completed = lanes.optional_completed;
        self.mandatory_pd_queue_time_us_total = lanes.mandatory_queue_time_us_total;
        self.optional_frontier_queue_time_us_total = lanes.optional_queue_time_us_total;
    }

    pub fn merge_from(&mut self, other: &Self) {
        self.full_page_hits = self.full_page_hits.saturating_add(other.full_page_hits);
        self.partial_page_hits_private_tail = self
            .partial_page_hits_private_tail
            .saturating_add(other.partial_page_hits_private_tail);
        self.partial_page_hits_sealed_fork = self
            .partial_page_hits_sealed_fork
            .saturating_add(other.partial_page_hits_sealed_fork);
        self.generated_pages_sealed = self
            .generated_pages_sealed
            .saturating_add(other.generated_pages_sealed);
        self.exact_frontier_hits_host_local = self
            .exact_frontier_hits_host_local
            .saturating_add(other.exact_frontier_hits_host_local);
        self.exact_frontier_hits_host_pool = self
            .exact_frontier_hits_host_pool
            .saturating_add(other.exact_frontier_hits_host_pool);
        self.clipped_frontier_hits_host_local = self
            .clipped_frontier_hits_host_local
            .saturating_add(other.clipped_frontier_hits_host_local);
        self.clipped_frontier_hits_host_pool = self
            .clipped_frontier_hits_host_pool
            .saturating_add(other.clipped_frontier_hits_host_pool);
        for (total, rows) in self.restored_rows.iter_mut().zip(other.restored_rows) {
            *total = total.saturating_add(rows);
        }
        self.skipped_saves_disabled = self
            .skipped_saves_disabled
            .saturating_add(other.skipped_saves_disabled);
        self.skipped_saves_backpressure = self
            .skipped_saves_backpressure
            .saturating_add(other.skipped_saves_backpressure);
        self.skipped_saves_no_staging = self
            .skipped_saves_no_staging
            .saturating_add(other.skipped_saves_no_staging);
        self.skipped_saves_trim_mismatch = self
            .skipped_saves_trim_mismatch
            .saturating_add(other.skipped_saves_trim_mismatch);
        self.skipped_saves_canonical_conflict = self
            .skipped_saves_canonical_conflict
            .saturating_add(other.skipped_saves_canonical_conflict);
        self.skipped_saves_capacity_exhausted = self
            .skipped_saves_capacity_exhausted
            .saturating_add(other.skipped_saves_capacity_exhausted);
        self.replay_rows_tail = self.replay_rows_tail.saturating_add(other.replay_rows_tail);
        self.replay_rows_prefix = self
            .replay_rows_prefix
            .saturating_add(other.replay_rows_prefix);
        self.replay_rows_alignment = self
            .replay_rows_alignment
            .saturating_add(other.replay_rows_alignment);
        self.replay_rows_read_only_full_hit = self
            .replay_rows_read_only_full_hit
            .saturating_add(other.replay_rows_read_only_full_hit);
        self.transferred_payload_bytes = self
            .transferred_payload_bytes
            .saturating_add(other.transferred_payload_bytes);
        self.allocated_frontier_bytes_host_local = self
            .allocated_frontier_bytes_host_local
            .saturating_add(other.allocated_frontier_bytes_host_local);
        self.allocated_frontier_bytes_host_pool = self
            .allocated_frontier_bytes_host_pool
            .saturating_add(other.allocated_frontier_bytes_host_pool);
        self.allocated_frontier_groups_host_local = self
            .allocated_frontier_groups_host_local
            .saturating_add(other.allocated_frontier_groups_host_local);
        self.allocated_frontier_groups_host_pool = self
            .allocated_frontier_groups_host_pool
            .saturating_add(other.allocated_frontier_groups_host_pool);
        self.mandatory_pd_in_flight = self
            .mandatory_pd_in_flight
            .saturating_add(other.mandatory_pd_in_flight);
        self.optional_frontier_in_flight = self
            .optional_frontier_in_flight
            .saturating_add(other.optional_frontier_in_flight);
        self.mandatory_pd_completed = self
            .mandatory_pd_completed
            .saturating_add(other.mandatory_pd_completed);
        self.optional_frontier_completed = self
            .optional_frontier_completed
            .saturating_add(other.optional_frontier_completed);
        self.mandatory_pd_queue_time_us_total = self
            .mandatory_pd_queue_time_us_total
            .saturating_add(other.mandatory_pd_queue_time_us_total);
        self.optional_frontier_queue_time_us_total = self
            .optional_frontier_queue_time_us_total
            .saturating_add(other.optional_frontier_queue_time_us_total);
        self.optional_load_failures_recovered = self
            .optional_load_failures_recovered
            .saturating_add(other.optional_load_failures_recovered);
        self.directory.optional_reservations_granted = self
            .directory
            .optional_reservations_granted
            .saturating_add(other.directory.optional_reservations_granted);
        self.directory.optional_saves_skipped_full = self
            .directory
            .optional_saves_skipped_full
            .saturating_add(other.directory.optional_saves_skipped_full);
        self.directory.optional_commits_published = self
            .directory
            .optional_commits_published
            .saturating_add(other.directory.optional_commits_published);
        self.directory.optional_commits_coalesced = self
            .directory
            .optional_commits_coalesced
            .saturating_add(other.directory.optional_commits_coalesced);
        self.directory.optional_commits_rejected = self
            .directory
            .optional_commits_rejected
            .saturating_add(other.directory.optional_commits_rejected);
        self.directory.optional_aborts = self
            .directory
            .optional_aborts
            .saturating_add(other.directory.optional_aborts);
        self.directory.optional_write_bytes = self
            .directory
            .optional_write_bytes
            .saturating_add(other.directory.optional_write_bytes);
        self.directory.optional_in_flight_writes = self
            .directory
            .optional_in_flight_writes
            .saturating_add(other.directory.optional_in_flight_writes);
        self.directory.evictions_without_restore = self
            .directory
            .evictions_without_restore
            .saturating_add(other.directory.evictions_without_restore);
        self.directory.restored_groups = self
            .directory
            .restored_groups
            .saturating_add(other.directory.restored_groups);
        self.directory.evictions_host_local = self
            .directory
            .evictions_host_local
            .saturating_add(other.directory.evictions_host_local);
        self.directory.evictions_host_pool = self
            .directory
            .evictions_host_pool
            .saturating_add(other.directory.evictions_host_pool);
        self.directory.moves_started = self
            .directory
            .moves_started
            .saturating_add(other.directory.moves_started);
        self.directory.moves_committed = self
            .directory
            .moves_committed
            .saturating_add(other.directory.moves_committed);
        self.directory.moves_aborted = self
            .directory
            .moves_aborted
            .saturating_add(other.directory.moves_aborted);
        self.directory.invalidations_anchor = self
            .directory
            .invalidations_anchor
            .saturating_add(other.directory.invalidations_anchor);
        self.directory.invalidations_node = self
            .directory
            .invalidations_node
            .saturating_add(other.directory.invalidations_node);
        self.directory.invalidations_group = self
            .directory
            .invalidations_group
            .saturating_add(other.directory.invalidations_group);
        self.directory.reads_pinned = self
            .directory
            .reads_pinned
            .saturating_add(other.directory.reads_pinned);
        self.directory.reads_active = self
            .directory
            .reads_active
            .saturating_add(other.directory.reads_active);
        self.directory.storage_route_rejections = self
            .directory
            .storage_route_rejections
            .saturating_add(other.directory.storage_route_rejections);
        self.directory.gpu_route_rejections = self
            .directory
            .gpu_route_rejections
            .saturating_add(other.directory.gpu_route_rejections);
        self.directory.inventory_export_rejections = self
            .directory
            .inventory_export_rejections
            .saturating_add(other.directory.inventory_export_rejections);
    }
}

/// Count events in the last N completed one-second buckets. Closing a bucket
/// before publishing it keeps a burst in the current second out of the rate.
pub struct ServiceCounter<const N: usize> {
    start: Instant,
    current: u64,
    open: u64,
    closed: [u64; N],
    total: u64,
}

impl<const N: usize> ServiceCounter<N> {
    /// Preserve the open second and the ring position, even during a quiet window.
    pub fn migration_export(&self) -> (Instant, u64, u64, [u64; N], u64) {
        (self.start, self.current, self.open, self.closed, self.total)
    }

    /// The caller rebases the monotonic origin before installing a passive counter.
    pub fn migration_import(image: (Instant, u64, u64, [u64; N], u64)) -> Self {
        assert!(N > 0);
        let (start, current, open, closed, total) = image;
        Self {
            start,
            current,
            open,
            closed,
            total,
        }
    }

    pub fn new(start: Instant) -> Self {
        assert!(N > 0);
        Self {
            start,
            current: 0,
            open: 0,
            closed: [0; N],
            total: 0,
        }
    }

    pub fn add(&mut self, now: Instant, units: u64) {
        let next = now.saturating_duration_since(self.start).as_secs();
        if next > self.current {
            if next - self.current > N as u64 {
                self.closed.fill(0);
            } else {
                self.closed[self.current as usize % N] = self.open;
                for i in self.current + 1..next {
                    self.closed[i as usize % N] = 0;
                }
            }
            self.current = next;
            self.open = 0;
        }
        self.open = self.open.saturating_add(units);
        self.total = self.total.saturating_add(units);
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    /// (elapsed whole seconds, units). An empty initial window has no rate.
    pub fn window(&self, now: Instant) -> (u64, u64) {
        let end = now.saturating_duration_since(self.start).as_secs();
        let start = end.saturating_sub(N as u64);
        let mut units = 0u64;
        for i in start..end {
            let n = if i == self.current {
                self.open
            } else if i < self.current {
                self.closed[i as usize % N]
            } else {
                0
            };
            units = units.saturating_add(n);
        }
        (end - start, units)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn only_full_intervals_contribute_and_a_quiet_window_clears() {
        let now = Instant::now();
        let at = |x| now + Duration::from_secs(x);
        let mut counter = ServiceCounter::<3>::new(now);
        counter.add(now, 2);
        counter.add(at(2), 4);
        assert_eq!(counter.window(at(2)), (2, 2));
        counter.add(at(3), 8);
        assert_eq!(counter.window(at(3)), (3, 6));
        assert_eq!(counter.window(at(4)), (3, 12));
        assert_eq!(counter.window(at(7)), (3, 0));
        counter.add(at(9), 16);
        assert_eq!(counter.window(at(10)), (3, 16));
        assert_eq!(counter.total(), 30);
    }
}
