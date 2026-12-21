//! Request-local feedback. Selection reads only committed history, including
//! when the engine already holds a sampled proposal for the next Verify.
use super::SamplingParams;
use super::suffix::{SUFFIX_ALL_HIT_MIN_MATCH, SUFFIX_MIXED_MIN_MATCH};
use crate::suffix::MAX_MATCH;

const REPROBE_TOKENS: u32 = 8;
const RETENTION: f32 = 0.875;

#[derive(Default, Debug, PartialEq)]
struct Evidence {
    accepted: f32,
    tested: f32,
}

impl Evidence {
    fn discount(&mut self) {
        self.accepted *= RETENTION;
        self.tested *= RETENTION;
    }

    // A fractional Beta update estimates normalized accepted length. Prefix
    // positions are correlated, so this spread is an exploration heuristic.
    fn posterior(&self, prior_success: f32) -> (f32, f32) {
        let mass = self.tested + 4.0;
        let mean = (self.accepted + prior_success) / mass;
        (mean, mean * (1.0 - mean) / (mass + 1.0))
    }
}

#[derive(Default, Debug, PartialEq)]
pub(super) struct SuffixGate {
    suffix: Evidence,
    neural: Evidence,
    last_suffix_end: u32,
    misses: u8,
    full_width: u16,
    copy_end: u32,
    copied: u16,
}

impl SuffixGate {
    /// A full host block advances by its proposals plus one target sample.
    /// Any intervening output breaks the run, including partial acceptance.
    pub(super) fn record_copy(&mut self, start: u32, width: u16) {
        self.copied = if self.copy_end == start {
            self.copied.saturating_add(width)
        } else {
            width
        };
        self.copy_end = start + u32::from(width) + 1;
    }

    pub(super) fn can_widen(&self, generated: u32, width: u16) -> bool {
        self.copy_end == generated && self.copied >= width
    }

    #[cfg(test)]
    pub(super) fn tested(&self) -> (f32, f32) {
        (self.suffix.tested, self.neural.tested)
    }

    pub(super) fn observe(&mut self, host: bool, tested: u16, accepted: u16, width: u16, end: u32) {
        if tested == 0 {
            return;
        }
        debug_assert!(accepted <= tested && tested <= width);
        self.suffix.discount();
        self.neural.discount();
        let source = if host {
            &mut self.suffix
        } else {
            &mut self.neural
        };
        source.tested += f32::from(tested);
        source.accepted += f32::from(accepted);
        self.full_width = 0;
        if host {
            if accepted > 0 {
                self.misses = 0;
            } else if end.saturating_sub(self.last_suffix_end) > REPROBE_TOKENS {
                self.misses = 1;
            } else {
                self.misses = self.misses.saturating_add(1);
            }
            self.last_suffix_end = end;
            if accepted == width {
                self.full_width = width;
            }
        }
    }

    pub(super) fn continuing(&self, generated: u32, width: u16) -> bool {
        self.last_suffix_end == generated && self.full_width >= width
    }

    fn losing(&self, sampling: &SamplingParams, width: u16, mixed: bool) -> bool {
        if self.suffix.tested == 0.0 || self.neural.tested == 0.0 {
            return false;
        }
        let breadth = if sampling.top_k == 1 {
            0.0
        } else {
            sampling.temperature.clamp(0.0, 1.0) * sampling.top_p.clamp(0.0, 1.0)
        };
        let (s, vs) = self.suffix.posterior(2.0 - 0.25 * breadth);
        let (n, vn) = self.neural.posterior(2.0);
        let k = f32::from(width);
        // Only a complete rewrite can save Draft. Reserve a modest fraction
        // of the round for that saving and explore overlapping estimates.
        let credit = if mixed { 0.0 } else { (1.0 + k * n) / 8.0 };
        let gap = k * (n - s) - credit;
        gap > 0.0 && gap * gap > 4.0 * k * k * (vs + vn)
    }

    pub(super) fn minimum(
        &self,
        sampling: &SamplingParams,
        generated: u32,
        width: u16,
        mixed: bool,
    ) -> usize {
        let base = if mixed {
            SUFFIX_MIXED_MIN_MATCH
        } else {
            SUFFIX_ALL_HIT_MIN_MATCH
        };
        // Progress includes ordinary Decode and unscored Verify. Repeated
        // scheduling probes and failed submissions cannot spend this budget.
        if self.suffix.tested == 0.0
            || generated.saturating_sub(self.last_suffix_end) >= REPROBE_TOKENS
            || self.continuing(generated, width)
        {
            return base;
        }
        if self.misses >= 2 || self.losing(sampling, width, mixed) {
            return MAX_MATCH;
        }
        base + usize::from(self.misses != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_requires_contiguous_accepted_proposals() {
        let mut gate = SuffixGate::default();
        gate.record_copy(1, 5);
        assert!(!gate.can_widen(7, 7));
        gate.record_copy(7, 5);
        assert!(gate.can_widen(13, 7));
        assert!(!gate.can_widen(14, 7));
        gate.record_copy(14, 5);
        assert!(!gate.can_widen(20, 7));
    }

    #[test]
    fn two_round_false_loss_probability_for_prefix_acceptance() {
        fn mass(rate: f64, n: u16) -> f64 {
            rate.powi(i32::from(n)) * if n == 5 { 1.0 } else { 1.0 - rate }
        }
        let sampling = SamplingParams {
            temperature: 1.0,
            ..Default::default()
        };
        let mut raw = 0.0;
        let mut discounted = 0.0;
        for a in 0..=5 {
            for b in 0..=5 {
                for c in 0..=5 {
                    for d in 0..=5 {
                        let prob = mass(0.9, a) * mass(0.8, b) * mass(0.9, c) * mass(0.8, d);
                        let mut gate = SuffixGate::default();
                        let mut end = 0;
                        for (host, n) in [(true, a), (false, b), (true, c), (false, d)] {
                            end += u32::from(n) + 1;
                            gate.observe(host, 5, n, 5, end);
                        }
                        if gate.losing(&sampling, 5, true) {
                            discounted += prob;
                        }
                        if f64::from(3 * a + c) / 20.0 + 0.125 < f64::from(3 * b + d) / 20.0 {
                            raw += prob;
                        }
                    }
                }
            }
        }
        println!("false loss probability: raw={raw:.6}, discounted={discounted:.6}");
        assert!(discounted < raw / 4.0);
    }

    #[test]
    fn evidence_weights_tested_positions_and_respects_censoring() {
        let mut gate = SuffixGate::default();
        gate.observe(true, 0, 0, 5, 1);
        assert_eq!(gate, SuffixGate::default());
        gate.observe(true, 1, 1, 5, 3);
        assert!(!gate.continuing(3, 5));
        gate.observe(false, 5, 5, 5, 9);
        assert_eq!(gate.neural.tested, 5.0);
        assert_eq!(gate.suffix.tested, RETENTION);
        assert!(gate.suffix.posterior(2.0).0 < gate.neural.posterior(2.0).0);
        gate.observe(true, 5, 0, 5, 10);
        gate.observe(false, 5, 5, 5, 16);
        gate.observe(true, 5, 0, 5, 211);
        assert_eq!(gate.misses, 1);
        gate.observe(true, 5, 0, 5, 212);
        assert_eq!(
            gate.minimum(&SamplingParams::default(), 212, 5, true),
            MAX_MATCH
        );
        assert_eq!(gate.minimum(&SamplingParams::default(), 220, 5, true), 6);
    }

    #[test]
    fn a_complete_rewrite_receives_the_draft_saving() {
        let mut gate = SuffixGate::default();
        for end in [2, 8, 14] {
            gate.observe(true, 3, 1, 3, end);
            gate.observe(false, 3, 3, 3, end + 4);
        }
        let params = SamplingParams::default();
        assert_eq!(gate.minimum(&params, 18, 3, false), 5);
        assert_eq!(gate.minimum(&params, 18, 3, true), MAX_MATCH);
    }

    #[test]
    fn neural_feedback_alone_leaves_eight_token_matches_eligible() {
        let mut gate = SuffixGate::default();
        for i in 1..=40 {
            gate.observe(false, 5, 5, 5, i * 6);
            for temperature in [0.0, 0.6, 1.0] {
                let params = SamplingParams {
                    temperature,
                    ..Default::default()
                };
                assert!(gate.minimum(&params, i * 6, 5, true) <= 8);
            }
        }
    }
}
