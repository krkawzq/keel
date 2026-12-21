//! Host-side measurements for the next placement decision.
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceAge {
    pub started: bool,
    pub wait_ms: u32,
}

/// Cost relative to the configured per-row rate. Zero denotes an untrained worker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepTiming {
    pub cost_permille: u32,
    pub samples: u64,
}

impl StepTiming {
    const MIN_RATE: u32 = 500;
    const MAX_RATE: u32 = 4000;

    pub fn rate(self) -> u32 {
        if self.samples == 0 {
            1000
        } else {
            self.cost_permille.clamp(Self::MIN_RATE, Self::MAX_RATE)
        }
    }

    /// With one predecessor, only the interval after its receipt belongs
    /// to this step. Independent auxiliary completions cannot start a sample.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_step(
        &mut self,
        ahead: usize,
        submitted: Instant,
        previous: Option<Instant>,
        completed: Instant,
        start: u64,
        rows: u32,
        hint: crate::PrefillRequestDirective,
    ) {
        let begin = match (ahead, previous) {
            (0, _) => submitted,
            (1, Some(done)) if done >= submitted => done,
            _ => return,
        };
        self.observe(
            completed.saturating_duration_since(begin).as_micros() as u64,
            start,
            rows,
            hint,
        );
    }

    /// Charge a completed single-member non-final step against the original
    /// curve. The dispatch multiplier can predate newer samples on this worker.
    pub fn observe(
        &mut self,
        elapsed_us: u64,
        start: u64,
        rows: u32,
        hint: crate::PrefillRequestDirective,
    ) {
        let expected_ns = hint.cost.work_ns(start, rows);
        let Some(variable_us) = elapsed_us.checked_sub(u64::from(hint.prefill_setup_us)) else {
            return;
        };
        // Avoid fitting launch jitter when setup dominates the body.
        if variable_us == 0 || expected_ns < u64::from(hint.prefill_setup_us).max(1) * 1000 {
            return;
        }
        let multiplier = if hint.cost_permille == 0 {
            1000
        } else {
            hint.cost_permille
        };
        // A single anomalous step can raise the estimate by at most 1/8.
        // Repeated expensive steps can still distinguish slower workers.
        let current = self.rate();
        let ceiling = (current * 2).min(Self::MAX_RATE);
        let sample = (u128::from(variable_us) * 1000 * u128::from(multiplier)
            / u128::from(expected_ns))
        .clamp(u128::from(Self::MIN_RATE), u128::from(ceiling)) as u32;
        self.cost_permille = (7 * current + sample + 4) / 8;
        self.samples = self.samples.saturating_add(1);
    }

    pub fn cost(self, nominal: u64) -> u64 {
        (u128::from(nominal) * u128::from(self.rate()) / 1000).min(u128::from(u64::MAX)) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookahead_prices_only_non_overlapping_service() {
        let hint = crate::PrefillRequestDirective {
            cost: crate::PrefillCost {
                base_ns: 10_000,
                ..Default::default()
            },
            ..Default::default()
        };
        let t = Instant::now();
        let step = std::time::Duration::from_millis(10);
        let mut timing = StepTiming::default();
        for (ahead, previous) in [(0, None), (1, Some(t + step))] {
            timing.observe_step(
                ahead,
                t,
                previous,
                t + step * (ahead as u32 + 1),
                0,
                1000,
                hint,
            );
        }
        assert_eq!((timing.samples, timing.rate()), (2, 1000));
        for (ahead, previous) in [(1, None), (1, Some(t)), (2, Some(t + step))] {
            timing.observe_step(ahead, t + step, previous, t + step * 2, 0, 1000, hint);
        }
        assert_eq!(timing.samples, 2);
    }

    #[test]
    fn feedback_removes_the_dispatch_multiplier_and_uses_absolute_position() {
        let hint = crate::PrefillRequestDirective {
            cost: crate::PrefillCost {
                base_ns: 15_000,
                context_ns_per_128k: 1500,
            },
            cost_permille: 1500,
            prefill_setup_us: 22000,
            ..Default::default()
        };
        let mut timing = StepTiming::default();
        timing.observe(300_000, 131072, 100, hint);
        assert_eq!(timing.samples, 0);
        let elapsed = 22_000 + hint.cost.work_ns(131072, 8192) / 1000;
        timing.observe(elapsed, 131072, 8192, hint);
        assert!((1062..=1063).contains(&timing.rate()));
        assert!(timing.cost(128000) > 128000);
        let prior = timing.rate();
        timing.observe(u64::MAX, 131072, 8192, hint);
        assert!(timing.rate() <= prior + prior.div_ceil(8));
        // A sustained threefold nominal cost must remain distinguishable.
        for _ in 0..80 {
            timing.observe(22_000 + 2 * (elapsed - 22_000), 131072, 8192, hint);
        }
        assert!(timing.rate().abs_diff(3000) <= 4);
        for _ in 0..100 {
            timing.observe(u64::MAX, 131072, 8192, hint);
        }
        assert!(timing.rate().abs_diff(StepTiming::MAX_RATE) <= 4);
        for _ in 0..80 {
            timing.observe(22_000 + 2 * (elapsed - 22_000) / 3, 131072, 8192, hint);
        }
        assert!(timing.rate().abs_diff(1000) <= 5);
    }
}
