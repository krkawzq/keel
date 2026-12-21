use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Busy-poll policy for blocking Link and endpoint waits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    Off,
    Fixed(Duration),
    Adaptive(AdaptiveSpin),
}

impl Default for Spin {
    fn default() -> Self {
        Self::Adaptive(AdaptiveSpin::default())
    }
}

/// Determines the spin window from recent waits for readiness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveSpin {
    /// Maximum spin window. A longer wait or pause between waits returns to blocking.
    pub max: Duration,
    /// Multiply the estimated wait by this factor and cap the result at `max`.
    /// A zero multiplier disables spinning.
    pub multiplier: u32,
}

impl Default for AdaptiveSpin {
    fn default() -> Self {
        Self {
            max: Duration::from_micros(32),
            multiplier: 2,
        }
    }
}

/// Each wait path has one consumer, so sampling needs no read-modify-write.
pub(crate) struct SpinState {
    origin: Instant,
    last_wait_end_ns: AtomicU64,
    estimate_ns: AtomicU64,
}

impl Default for SpinState {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
            last_wait_end_ns: AtomicU64::new(0),
            estimate_ns: AtomicU64::new(0),
        }
    }
}

impl SpinState {
    pub(crate) fn start(&self, policy: Spin) -> (Duration, Option<Instant>) {
        match policy {
            Spin::Off => (Duration::ZERO, None),
            Spin::Fixed(budget) => (budget, (!budget.is_zero()).then(Instant::now)),
            Spin::Adaptive(config) => {
                let start = Instant::now();
                (self.budget(config, start), Some(start))
            }
        }
    }

    fn budget(&self, config: AdaptiveSpin, start: Instant) -> Duration {
        let last_end = self.last_wait_end_ns.load(Relaxed);
        let gap = start
            .duration_since(self.origin)
            .saturating_sub(Duration::from_nanos(last_end));
        if gap > config.max {
            // Brief waits on a reply can recur even when the caller sends infrequently.
            self.estimate_ns.store(0, Relaxed);
            return Duration::ZERO;
        }
        Duration::from_nanos(self.estimate_ns.load(Relaxed))
            .saturating_mul(config.multiplier)
            .min(config.max)
    }

    pub(crate) fn observe(&self, config: AdaptiveSpin, start: Instant, ready: bool) {
        self.observe_until(config, start, Instant::now(), ready);
    }

    fn observe_until(&self, config: AdaptiveSpin, start: Instant, end: Instant, ready: bool) {
        let last_end = end
            .duration_since(self.origin)
            .as_nanos()
            .min(u64::MAX.into()) as u64;
        self.last_wait_end_ns.store(last_end, Relaxed);
        let elapsed = end.duration_since(start);
        if elapsed > config.max {
            self.estimate_ns.store(0, Relaxed);
        } else if ready {
            let sample = elapsed.as_nanos().clamp(1, u64::MAX.into()) as u64;
            let estimate = self.estimate_ns.load(Relaxed);
            // Seed from the first ready wait after going idle, then use an EWMA.
            let next = match estimate {
                0 => sample,
                n if sample >= n => n + (sample - n).div_ceil(4),
                n => n - (n - sample).div_ceil(4),
            };
            self.estimate_ns.store(next, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_short_waits_and_caps_the_window() {
        let state = SpinState::default();
        let us = Duration::from_micros;
        let config = AdaptiveSpin {
            max: us(20),
            multiplier: 3,
        };
        let now = state.origin;
        assert_eq!(state.budget(config, now), Duration::ZERO);
        state.observe_until(config, now, now + us(4), true);
        assert_eq!(state.budget(config, now + us(4)), us(12));
        state.observe_until(config, now + us(4), now + us(12), true);
        assert_eq!(state.budget(config, now + us(12)), us(15));
        state.observe_until(config, now + us(12), now + us(29), true);
        assert_eq!(state.budget(config, now + us(29)), us(20));
    }

    #[test]
    fn stops_after_a_long_wait_and_recovers_on_the_next_short_wait() {
        let state = SpinState::default();
        let us = Duration::from_micros;
        let config = AdaptiveSpin::default();
        let now = state.origin;
        state.observe_until(config, now, now + us(5), true);
        state.observe_until(config, now + us(5), now + us(100), true);
        assert_eq!(state.budget(config, now + us(100)), Duration::ZERO);
        state.observe_until(config, now + us(100), now + us(116), true);
        assert_eq!(state.budget(config, now + us(116)), us(32).min(config.max));
        state.observe_until(config, now + us(116), now + us(117), false);
        assert_eq!(state.budget(config, now + us(117)), us(32).min(config.max));
        state.observe_until(config, now + us(117), now + us(212), false);
        assert_eq!(state.budget(config, now + us(212)), Duration::ZERO);
    }

    #[test]
    fn pauses_between_waits_skip_spinning_even_with_short_replies() {
        let state = SpinState::default();
        let us = Duration::from_micros;
        let config = AdaptiveSpin::default();
        let now = state.origin;
        state.observe_until(config, now, now + us(6), true);
        assert_eq!(state.budget(config, now + us(100)), Duration::ZERO);
        state.observe_until(config, now + us(100), now + us(108), true);
        assert_eq!(state.budget(config, now + us(200)), Duration::ZERO);
        state.observe_until(config, now + us(200), now + us(206), true);
        assert_eq!(state.budget(config, now + us(207)), us(12));
    }
}
