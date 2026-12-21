//! Backend token progress observed at the host completion boundary.

use std::time::Instant;

/// One clock per sequence and output epoch. Weight time and token count
/// together so a Verify emitting four tokens has four times the weight of
/// a one-token Decode with the same age.
#[derive(Default)]
pub(super) struct GenerationClock {
    last: Option<Instant>,
    elapsed_us: f64,
    tokens: f64,
}

impl GenerationClock {
    pub(super) fn record(&mut self, now: Instant, count: usize) {
        if count == 0 {
            return;
        }
        let Some(last) = self.last.replace(now) else {
            return;
        };
        let gap = now.saturating_duration_since(last).as_secs_f64() * 1e6;
        self.elapsed_us = 0.75 * self.elapsed_us + gap;
        self.tokens = 0.75 * self.tokens + count as f64;
    }

    pub(super) fn tpot_us(&self) -> Option<u32> {
        (self.tokens > 0.0).then(|| ((self.elapsed_us / self.tokens).round() as u32).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn variable_verify_outputs_include_intervening_rounds() {
        let mut timing = GenerationClock::default();
        let base = Instant::now();
        timing.record(base, 1);
        assert_eq!(timing.tpot_us(), None);
        timing.record(base + Duration::from_millis(2), 0);
        timing.record(base + Duration::from_millis(10), 4);
        assert_eq!(timing.tpot_us(), Some(2500));
        timing.record(base + Duration::from_millis(14), 1);
        assert_eq!(timing.tpot_us(), Some(2875));
    }
}
