//! Allocation-free spin planning for an idle event loop or receiver.

use std::time::Duration;

/// How much time to spend polling for work before blocking.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpinPolicy {
    Off,
    Fixed(Duration),
    Adaptive(AdaptiveSpin),
}

impl Default for SpinPolicy {
    fn default() -> Self {
        Self::Adaptive(AdaptiveSpin::default())
    }
}

impl From<Duration> for SpinPolicy {
    fn from(window: Duration) -> Self {
        if window.is_zero() {
            Self::Off
        } else {
            Self::Fixed(window)
        }
    }
}

/// Parameters for adapting a polling window to observed idle durations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdaptiveSpin {
    /// Upper bound on each planned spin, including deadline-driven spins.
    pub max: Duration,
    /// First nonzero window and smallest retained window, capped at `max`.
    pub start: Duration,
    /// Window multiplier on a near miss. Zero is treated as one.
    pub grow: u32,
    /// Window divisor on a long idle. Zero is treated as one.
    pub shrink: u32,
    /// A deadline within this distance, capped at `max`, is worth spinning for.
    pub deadline: Duration,
}

impl Default for AdaptiveSpin {
    fn default() -> Self {
        Self {
            max: Duration::from_micros(50),
            start: Duration::from_micros(4),
            grow: 2,
            shrink: 2,
            deadline: Duration::from_micros(20),
        }
    }
}

/// The work that ended an idle period.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IdleEnd {
    External,
    /// The receiver blocked before detecting the deadline.
    Deadline,
    /// The receiver reached the deadline while spinning.
    SpinDeadline,
}

/// Tracks the spin window for one consumer.
#[derive(Debug)]
pub struct Spinner {
    policy: SpinPolicy,
    window: Duration,
}

impl Spinner {
    pub fn new(policy: SpinPolicy) -> Self {
        let window = match policy {
            SpinPolicy::Fixed(window) => window,
            SpinPolicy::Off | SpinPolicy::Adaptive(_) => Duration::ZERO,
        };
        Self { policy, window }
    }

    /// Maximum spin time for this idle period, or zero to skip spinning.
    pub fn plan(&self, until_deadline: Option<Duration>) -> Duration {
        let Some(remaining) = until_deadline else {
            return self.window;
        };
        if let SpinPolicy::Adaptive(config) = self.policy
            && remaining <= config.deadline.min(config.max)
        {
            return remaining;
        }
        self.window.min(remaining)
    }

    /// Update once per idle period, using its full duration including any sleep.
    pub fn observe(&mut self, idle: Duration, end: IdleEnd) {
        let SpinPolicy::Adaptive(config) = self.policy else {
            return;
        };
        if end == IdleEnd::SpinDeadline || idle <= self.window {
            return;
        }
        let start = config.start.min(config.max);
        let should_shrink = end == IdleEnd::Deadline || idle > config.max;
        if self.window.is_zero() {
            if !should_shrink {
                self.window = start;
            }
        } else if should_shrink {
            self.window /= config.shrink.max(1);
            if self.window < start {
                self.window = Duration::ZERO;
            }
        } else {
            self.window = self
                .window
                .saturating_mul(config.grow.max(1))
                .min(config.max);
        }
    }

    /// Learned window before applying the next deadline, or the fixed window.
    pub fn window(&self) -> Duration {
        self.window
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn us(micros: u64) -> Duration {
        Duration::from_micros(micros)
    }

    #[test]
    fn repeated_short_external_idles_converge_to_hits() {
        let mut spinner = Spinner::new(SpinPolicy::default());
        assert_eq!(spinner.plan(None), Duration::ZERO);
        for expected in [4, 8, 16, 16] {
            spinner.observe(us(9), IdleEnd::External);
            assert_eq!(spinner.plan(None), us(expected));
        }
    }

    #[test]
    fn repeated_long_external_idles_disable_polling() {
        let mut spinner = Spinner::new(SpinPolicy::default());
        for _ in 0..8 {
            spinner.observe(us(50), IdleEnd::External);
        }
        for expected in [25_000, 12_500, 6_250, 0, 0] {
            spinner.observe(us(200), IdleEnd::External);
            assert_eq!(spinner.plan(None), Duration::from_nanos(expected));
        }
    }

    #[test]
    fn deadlines_do_not_train_the_external_window() {
        let mut spinner = Spinner::new(SpinPolicy::default());
        spinner.observe(us(9), IdleEnd::External);
        spinner.observe(us(2), IdleEnd::Deadline);
        assert_eq!(spinner.window(), us(4));
        assert_eq!(spinner.plan(Some(us(10))), us(10));
        spinner.observe(us(10), IdleEnd::SpinDeadline);
        assert_eq!(spinner.window(), us(4));
        assert_eq!(spinner.plan(Some(us(100))), us(4));
        spinner.observe(us(100), IdleEnd::Deadline);
        assert_eq!(spinner.window(), Duration::ZERO);
        for _ in 0..4 {
            assert_eq!(spinner.plan(Some(us(10))), us(10));
            spinner.observe(us(10), IdleEnd::SpinDeadline);
            assert_eq!(spinner.window(), Duration::ZERO);
            for period in [100, 1_000] {
                assert_eq!(spinner.plan(Some(us(period))), Duration::ZERO);
                spinner.observe(us(period), IdleEnd::Deadline);
                assert_eq!(spinner.window(), Duration::ZERO);
            }
        }
    }

    #[test]
    fn adaptive_plan_stays_within_max_and_deadline() {
        let mut spinner = Spinner::new(SpinPolicy::Adaptive(AdaptiveSpin {
            max: us(30),
            start: us(5),
            grow: u32::MAX,
            deadline: us(60),
            ..AdaptiveSpin::default()
        }));
        assert_eq!(spinner.plan(Some(us(25))), us(25));
        assert_eq!(spinner.plan(Some(us(60))), Duration::ZERO);
        for _ in 0..8 {
            spinner.observe(us(30), IdleEnd::External);
        }
        assert_eq!(spinner.window(), us(30));
        for (deadline, expected) in [(0, 0), (25, 25), (30, 30), (40, 30), (60, 30)] {
            assert_eq!(spinner.plan(Some(us(deadline))), us(expected));
        }
        assert_eq!(spinner.plan(None), us(30));
    }

    #[test]
    fn explicit_policies_keep_their_windows() {
        let mut fixed = Spinner::new(us(50).into());
        let mut off = Spinner::new(Duration::ZERO.into());
        for (idle, end) in [(us(200), IdleEnd::External), (us(1), IdleEnd::Deadline)] {
            fixed.observe(idle, end);
            off.observe(idle, end);
            assert_eq!(fixed.plan(None), us(50));
            assert_eq!(fixed.plan(Some(us(3))), us(3));
            assert_eq!(off.plan(None), Duration::ZERO);
            assert_eq!(off.plan(Some(us(3))), Duration::ZERO);
        }
    }
}
