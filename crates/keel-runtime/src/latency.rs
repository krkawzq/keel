//! Opt-in per-loop histograms. One writer per histogram; stats readers can
//! sample concurrently without accessing loop-local memory.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

const SUB_BITS: u32 = 3;
const SUB: usize = 1 << SUB_BITS;
const BINS: usize = SUB * (65 - SUB_BITS as usize);

fn index(ns: u64) -> usize {
    let shift = ns.max(1).ilog2().saturating_sub(SUB_BITS);
    shift as usize * SUB + (ns >> shift) as usize
}

fn upper(i: usize) -> Duration {
    let shift = (i / SUB).saturating_sub(1);
    let mantissa = i - shift * SUB;
    // Compute the inclusive upper endpoint without overflowing the last bin.
    Duration::from_nanos(((mantissa as u64) << shift) | ((1 << shift) - 1))
}

/// Cumulative nanosecond histogram. The first 16 values are exact and
/// subsequent powers of two have eight equally sized sub-buckets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LatencyHistogram {
    counts: Box<[u64]>,
}

impl LatencyHistogram {
    pub fn samples(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// Upper bound of the nearest-rank percentile in [0, 100].
    /// Empty histograms and invalid percentiles return None.
    pub fn percentile(&self, percent: f64) -> Option<Duration> {
        if !(0.0..=100.0).contains(&percent) {
            return None;
        }
        let mut rank = (self.samples() as f64 * (percent / 100.0)).ceil().max(1.0) as u64;
        for (i, &count) in self.counts.iter().enumerate() {
            if count >= rank {
                return Some(upper(i));
            }
            rank -= count;
        }
        None
    }

    /// Bin-wise difference of two snapshots taken from this loop in time order.
    pub fn since(&self, start: &Self) -> Self {
        Self {
            counts: self
                .counts
                .iter()
                .zip(start.counts.iter())
                .map(|(new, old)| new.saturating_sub(*old))
                .collect(),
        }
    }
}

pub(crate) struct Histogram([AtomicU64; BINS]);

impl Default for Histogram {
    fn default() -> Self {
        Self([const { AtomicU64::new(0) }; BINS])
    }
}

impl Histogram {
    #[inline]
    pub(crate) fn record(&self, ns: u64) {
        let bucket = &self.0[index(ns)];
        bucket.store(bucket.load(Relaxed).saturating_add(1), Relaxed);
    }

    fn snapshot(&self) -> LatencyHistogram {
        LatencyHistogram {
            counts: self.0.iter().map(|v| v.load(Relaxed)).collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopLatency {
    /// First eventfd notification to the start of the awakened round.
    pub wake: LatencyHistogram,
    /// Local ready queue insertion to dispatch. Excludes remote intake.
    pub ready: LatencyHistogram,
    /// Wheel advancement past the rounded deadline, in whole microseconds.
    pub timer_overshoot: LatencyHistogram,
    /// Individual callbacks, including block_on root polls.
    pub callback: LatencyHistogram,
    /// Active round, excluding idle probing, spin, sleep and block_on root poll.
    pub round: LatencyHistogram,
    /// Interval between consecutive nonblocking I/O polls during active driving.
    pub io_poll_gap: LatencyHistogram,
    /// Time inside the spin loop, including misses.
    pub spin: LatencyHistogram,
    /// Tasks awaiting intake (including the detached batch).
    pub remote_depth: u64,
}

#[derive(Default)]
pub(crate) struct LatencyCounters {
    pub(crate) wake: Histogram,
    pub(crate) ready: Histogram,
    pub(crate) timer_overshoot: Histogram,
    pub(crate) callback: Histogram,
    pub(crate) round: Histogram,
    pub(crate) io_poll_gap: Histogram,
    pub(crate) spin: Histogram,
    pub(crate) remote_depth: AtomicU64,
}

impl LatencyCounters {
    pub(crate) fn snapshot(&self) -> LoopLatency {
        LoopLatency {
            wake: self.wake.snapshot(),
            ready: self.ready.snapshot(),
            timer_overshoot: self.timer_overshoot.snapshot(),
            callback: self.callback.snapshot(),
            round: self.round.snapshot(),
            io_poll_gap: self.io_poll_gap.snapshot(),
            spin: self.spin.snapshot(),
            remote_depth: self.remote_depth.load(Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_bounds_and_window_percentiles() {
        for ns in (0..4096)
            .chain((4..64).flat_map(|bit| {
                let n = 1u64 << bit;
                [n - 1, n, n + 1]
            }))
            .chain([u64::MAX])
        {
            let i = index(ns);
            assert!(i < BINS);
            assert!(upper(i).as_nanos() >= ns as u128);
            if i > 0 {
                assert!(upper(i - 1).as_nanos() < ns as u128);
            }
        }
        let hist = Histogram::default();
        assert_eq!(hist.snapshot().percentile(50.0), None);
        hist.record(250);
        let base = hist.snapshot();
        for ns in 0..10 {
            hist.record(ns);
        }
        let window = hist.snapshot().since(&base);
        assert_eq!(window.samples(), 10);
        assert_eq!(window.percentile(0.0), Some(Duration::ZERO));
        assert_eq!(window.percentile(50.0), Some(Duration::from_nanos(4)));
        assert_eq!(window.percentile(100.0), Some(Duration::from_nanos(9)));
        assert_eq!(window.percentile(f64::NAN), None);
    }
}
