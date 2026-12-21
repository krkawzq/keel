//! Pool snapshots and the fixed-size histogram behind queue-wait percentiles.

use std::sync::Arc;
use std::time::Duration;

/// A queue and occupancy sample. Durations count permit time, including
/// live segments. Take differences between consecutive samples to estimate
/// utilization. A sample does not traverse individual jobs or histograms.
#[derive(Clone, Copy, Debug, Default)]
pub struct PoolPressure {
    pub computing_workers: usize,
    pub external_running: usize,
    pub external_waiting: usize,
    pub queued_tasks: usize,
    /// Combined duration across workers and external permits.
    pub compute_duration: Duration,
    pub external_duration: Duration,
}

/// A point-in-time view of the pool.
///
/// Counters are cumulative since the pool started; diff two snapshots for a window.
#[derive(Clone, Debug, Default)]
pub struct PoolStats {
    pub threads: usize,
    /// Maximum active workers, including those running nested helpers.
    pub parallelism: usize,
    /// Jobs holding a compute permit, including any undeclared waits.
    pub computing_workers: usize,
    /// External helpers occupying shared compute permits.
    pub external_running: usize,
    /// External helpers awaiting admission.
    pub external_waiting: usize,
    /// Time charged to external permits, separate from lane compute time.
    pub external_duration: Duration,
    /// Workers inside an explicit external wait.
    pub blocked_workers: usize,
    /// Workers with nested jobs on their stack (may themselves be blocked).
    pub helping_workers: usize,
    /// Workers sleeping inside join/scope because no eligible help is queued.
    pub waiting_workers: usize,
    /// Workers queued to reclaim a compute permit.
    pub resuming_workers: usize,
    /// Idle workers asleep on the work queue.
    pub parked_workers: usize,
    /// Time charged by the built-in scheduler across lanes.
    pub compute_duration: Duration,
    /// Time in explicit external waits, including those still in progress.
    pub blocked_duration: Duration,
    /// Time spent waiting to reclaim a permit.
    pub resume_duration: Duration,
    /// Jobs waiting in all lanes, including jobs held back by limits.
    pub queued_tasks: usize,
    /// Workers occupied by a task they picked from the queue (nested helping is not counted twice).
    pub busy: usize,
    pub busy_ratio: f64,
    /// Groups with at least one queued or running task.
    pub active_groups: usize,
    pub lanes: Vec<LaneStats>,
}

impl PoolStats {
    pub fn lane(&self, name: &str) -> Option<&LaneStats> {
        self.lanes.iter().find(|lane| &*lane.name == name)
    }
}

#[derive(Clone, Debug)]
pub struct LaneStats {
    pub name: Arc<str>,
    pub queued: usize,
    /// Tasks currently executing, including those run by a worker while it waits.
    pub running: usize,
    pub completed: u64,
    /// Worker time spent in this lane's tasks, including the elapsed part of running tasks.
    /// A worker running a nested task charges the time to the innermost task only.
    pub run_time: Duration,
    /// Queue-wait percentiles. Each value is the upper bound of a log bucket (at most 25% above).
    pub wait_p50: Duration,
    pub wait_p99: Duration,
    /// Tasks whose own run time exceeded the lane's `long_task`.
    pub long_tasks: u64,
    /// This lane's fraction of the run time of all lanes.
    pub share: f64,
}

const SUB_BITS: u32 = 2;
const SUB: usize = 1 << SUB_BITS;
const MAX_BITS: u32 = 40;
const BUCKETS: usize = SUB * (MAX_BITS as usize - 1);

/// Log-linear histogram over nanoseconds: four buckets per power of two, up to about 18 minutes.
#[derive(Clone)]
pub(crate) struct Histogram {
    counts: [u64; BUCKETS],
    total: u64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            counts: [0; BUCKETS],
            total: 0,
        }
    }
}

impl Histogram {
    pub(crate) fn record(&mut self, nanos: u64) {
        self.counts[index(nanos)] += 1;
        self.total += 1;
    }

    pub(crate) fn quantile(&self, q: f64) -> Duration {
        if self.total == 0 {
            return Duration::ZERO;
        }
        let rank = ((q * self.total as f64).ceil() as u64).clamp(1, self.total);
        let mut seen = 0;
        for (bucket, &count) in self.counts.iter().enumerate() {
            seen += count;
            if seen >= rank {
                return Duration::from_nanos(upper(bucket));
            }
        }
        Duration::from_nanos(upper(BUCKETS - 1))
    }
}

fn index(nanos: u64) -> usize {
    let value = nanos.min((1 << MAX_BITS) - 1);
    if value < SUB as u64 {
        return value as usize;
    }
    let exponent = 63 - value.leading_zeros();
    SUB * (exponent as usize - 1) + ((value >> (exponent - SUB_BITS)) as usize & (SUB - 1))
}

fn upper(bucket: usize) -> u64 {
    if bucket < SUB {
        return bucket as u64 + 1;
    }
    let exponent = (bucket / SUB + 1) as u32;
    let width = 1u64 << (exponent - SUB_BITS);
    (SUB + bucket % SUB) as u64 * width + width
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_bound_their_values_within_a_quarter() {
        for value in (0..5_000).chain([1 << 20, 3 << 30, (1 << 40) - 1]) {
            let bucket = index(value);
            assert!(bucket < BUCKETS);
            let high = upper(bucket);
            assert!(value < high, "{value} >= {high}");
            assert!(high <= value + value / 4 + 1, "{value} -> {high}");
        }
        let mut histogram = Histogram::default();
        for value in 1..=100 {
            histogram.record(value * 1_000);
        }
        let p50 = histogram.quantile(0.5).as_nanos() as u64;
        assert!((50_000..=62_500).contains(&p50));
        let p99 = histogram.quantile(0.99).as_nanos() as u64;
        assert!((99_000..=123_750).contains(&p99));
    }
}
