//! Chunked streaming prefix restore state machine for large cold-tier KV loads.
//!
//! Large prefix loads (for example 512K–1M prompts restored from Host RAM, NVMe,
//! or CFS) are partitioned in ascending logical-page order into bounded waves
//! rather than submitted as one giant `Expedited` Fabric batch. This bounds
//! in-flight transport pressure, lets urgent short gathers and P/D handoffs
//! preempt bulk cold restores, engages `keel-transport` `QosConfig` limiters
//! when Decode is active, and stops unsubmitted waves immediately on cancel,
//! timeout, or wave failure while draining any in-flight DMA before release.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use keel_transport::Priority;

use crate::{ChunkedTransferPlan, TicketId, TransferWave};

/// Burst allowance kept by an idle replica wave pacer, matching `keel-transport` QoS.
const PACER_BURST: Duration = Duration::from_millis(10);

/// Chunked streaming prefix restore settings for a [`Replica`](super::Replica).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkedRestoreConfig {
    /// Minimum distinct logical pages in a prefix load before splitting into
    /// ordered waves. `0` disables chunked streaming (single-batch load).
    pub threshold_pages: u32,
    /// Maximum distinct logical pages per wave (clamped to `>= 1` when enabled).
    pub wave_pages: u32,
    /// Maximum concurrent in-flight waves per loading sequence (`>= 1`).
    pub max_inflight_waves: usize,
    /// Maximum concurrent in-flight chunked prefix waves across all sequences
    /// on this replica (`0` = unlimited).
    pub max_replica_inflight_waves: usize,
    /// Default transport priority for chunked prefix restore waves (`Normal`
    /// stays below `Expedited` short gathers and handoffs and off the
    /// high-priority CUDA stream).
    pub wave_priority: Priority,
    /// Optional priority override for cold-source (File/Host) chunked waves
    /// dispatched while Decode sequences are actively running (`Phase::Running`),
    /// engaging `keel-transport` `QosConfig` limiters to protect Decode TPOT.
    pub decode_active_priority: Option<Priority>,
    /// Optional replica-wide byte-rate cap (bytes/s) pacing chunked wave
    /// submission. `None` disables replica-level pacing.
    pub max_bytes_per_sec: Option<u64>,
}

impl Default for ChunkedRestoreConfig {
    fn default() -> Self {
        Self {
            threshold_pages: 512,
            wave_pages: 256,
            max_inflight_waves: 2,
            max_replica_inflight_waves: 4,
            wave_priority: Priority::Normal,
            decode_active_priority: Some(Priority::Background),
            max_bytes_per_sec: None,
        }
    }
}

impl ChunkedRestoreConfig {
    /// Returns true when chunked streaming restore is enabled.
    #[inline]
    pub const fn enabled(&self) -> bool {
        self.threshold_pages > 0 && self.wave_pages > 0
    }

    #[inline]
    pub const fn effective_wave_pages(&self) -> u32 {
        if self.wave_pages == 0 {
            1
        } else {
            self.wave_pages
        }
    }

    #[inline]
    pub const fn effective_max_inflight_waves(&self) -> usize {
        if self.max_inflight_waves == 0 {
            1
        } else {
            self.max_inflight_waves
        }
    }
}

/// Cumulative replica-side telemetry for chunked streaming prefix restores.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ChunkedRestoreStats {
    pub restores_started: u64,
    pub restores_completed: u64,
    pub restores_aborted: u64,
    pub restores_failed: u64,
    pub waves_submitted: u64,
    pub waves_completed: u64,
    /// Unsubmitted waves discarded early on cancellation, failure, or timeout.
    pub waves_cancelled: u64,
    pub pages_restored: u64,
    pub bytes_restored: u64,
    /// Number of times wave dispatch deferred due to `max_bytes_per_sec` pacing.
    pub paced_waits: u64,
}

/// Token bucket pacing chunked wave submission when `max_bytes_per_sec` is set.
#[derive(Default)]
pub(super) struct ChunkedWavePacer {
    configured_rate: Option<u64>,
    tokens: f64,
    last: Option<Instant>,
    pub(super) next_ready_at: Option<Instant>,
}

impl ChunkedWavePacer {
    pub(super) fn clear_wakeup(&mut self) {
        self.next_ready_at = None;
    }

    pub(super) fn try_admit(
        &mut self,
        bytes: u64,
        now: Instant,
        rate_bps: Option<u64>,
    ) -> Result<(), Instant> {
        let Some(rate_u64) = rate_bps.filter(|&r| r > 0) else {
            self.configured_rate = None;
            self.last = None;
            self.next_ready_at = None;
            return Ok(());
        };
        if bytes == 0 {
            self.next_ready_at = None;
            return Ok(());
        }
        let rate = rate_u64 as f64;
        let burst = (rate * PACER_BURST.as_secs_f64()).max(1.0);
        if self.configured_rate != Some(rate_u64) || self.last.is_none() {
            self.configured_rate = Some(rate_u64);
            self.tokens = burst;
            self.last = Some(now);
        } else if let Some(last) = self.last {
            let dt = now.saturating_duration_since(last).as_secs_f64();
            self.tokens = (self.tokens + dt * rate).min(burst);
            self.last = Some(now);
        }
        if self.tokens > 0.0 {
            self.tokens -= bytes as f64;
            self.next_ready_at = None;
            Ok(())
        } else {
            let wait_secs = (1.0 - self.tokens) / rate;
            let ready_at = self.last.unwrap_or(now) + Duration::from_secs_f64(wait_secs.max(0.0));
            self.next_ready_at = Some(ready_at);
            Err(ready_at)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChunkedPrefixOwner {
    External,
    Local { ticket: TicketId },
}

pub(super) struct ChunkedPrefixLoad {
    pub(super) owner: ChunkedPrefixOwner,
    pub(super) queued_waves: VecDeque<TransferWave>,
    pub(super) in_flight_waves: usize,
    pub(super) cold_source: bool,
    pub(super) total_waves: u32,
    pub(super) completed_waves: u32,
    pub(super) completed_watermark: u32,
    pub(super) next_wave_seq: u32,
    contiguous_wave_seq: u32,
    out_of_order_done: BTreeMap<u32, u32>,
    pub(super) aborted: bool,
    pub(super) failed: bool,
    pub(super) started_at: Instant,
}

impl ChunkedPrefixLoad {
    pub(super) fn new(
        owner: ChunkedPrefixOwner,
        plan: ChunkedTransferPlan,
        started_at: Instant,
    ) -> Self {
        let total_waves = plan.waves.len() as u32;
        Self {
            owner,
            queued_waves: plan.waves,
            in_flight_waves: 0,
            cold_source: plan.cold_source,
            total_waves,
            completed_waves: 0,
            completed_watermark: 0,
            next_wave_seq: 0,
            contiguous_wave_seq: 0,
            out_of_order_done: BTreeMap::new(),
            aborted: false,
            failed: false,
            started_at,
        }
    }

    /// Records a wave completion and advances the contiguous prefix watermark
    /// only across contiguous completed waves so holes are never exposed.
    pub(super) fn record_wave_ok(&mut self, wave_seq: u32, end_page: u32) -> u32 {
        self.completed_waves = self.completed_waves.saturating_add(1);
        self.out_of_order_done.insert(wave_seq, end_page);
        while let Some(&end) = self.out_of_order_done.get(&self.contiguous_wave_seq) {
            self.out_of_order_done.remove(&self.contiguous_wave_seq);
            self.completed_watermark = self.completed_watermark.max(end);
            self.contiguous_wave_seq = self.contiguous_wave_seq.saturating_add(1);
        }
        self.completed_watermark
    }

    /// True once no waves remain in flight and no further waves will be launched.
    pub(super) fn is_settled(&self) -> bool {
        self.in_flight_waves == 0 && (self.queued_waves.is_empty() || self.aborted || self.failed)
    }

    /// True only when every wave finished with `Status::Ok` and the load was not aborted.
    pub(super) fn is_complete_ok(&self) -> bool {
        !self.aborted
            && !self.failed
            && self.in_flight_waves == 0
            && self.queued_waves.is_empty()
            && self.completed_waves == self.total_waves
    }

    /// True while unsubmitted waves remain queued for dispatch.
    pub(super) fn has_unsubmitted_waves(&self) -> bool {
        !self.aborted && !self.failed && !self.queued_waves.is_empty()
    }
}
