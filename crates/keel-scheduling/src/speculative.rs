//! One draft-width calculation for execution, admission and offline planning.

use keel_engine_protocol::{Capabilities, ExecMode};

/// Physical member count for one execution mode, or the logical count for eager work.
pub fn graph_bucket(caps: &Capabilities, mode: ExecMode, batch: usize) -> usize {
    if !caps.has_feature("masked_padding") || batch == 0 {
        return batch;
    }
    if let Some(bucket) = caps
        .buckets
        .iter()
        .find(|b| b.mode == mode && !b.rows.is_empty())
    {
        return bucket
            .rows
            .iter()
            .copied()
            .map(|n| n as usize)
            .filter(|&n| n >= batch)
            .min()
            .unwrap_or(batch);
    }
    batch
}

pub fn promotion_limit(caps: &Capabilities) -> usize {
    caps.scheduling.promotion_max_members as usize
}

pub fn supports_promotion(caps: &Capabilities, batch: usize) -> bool {
    let limit = promotion_limit(caps);
    let width = caps.scheduling.promoted_width;
    if width < 2
        || batch == 0
        || batch > limit
        || caps.max_spec_tokens().is_none_or(|max| width > max)
    {
        return false;
    }
    [ExecMode::SpecDraft, ExecMode::SpecVerify]
        .into_iter()
        .all(|mode| {
            let members = graph_bucket(caps, mode, batch);
            members <= limit
                && members
                    .saturating_mul(usize::from(width) + usize::from(mode == ExecMode::SpecVerify))
                    <= caps.max_batch_tokens as usize
        })
}

pub fn supports_fused(caps: &Capabilities, batch: usize) -> bool {
    batch > 0
        && caps.has_feature(keel_engine_protocol::FUSED_SPEC_FAST_FEATURE)
        && fused_bucket(caps, batch) <= caps.scheduling.fused_max_members as usize
}

/// Fused Decode uses its own member ladder, independent of ordinary Decode.
pub fn fused_bucket(caps: &Capabilities, batch: usize) -> usize {
    if batch == 0 || !caps.has_feature("masked_padding") {
        return batch;
    }
    caps.extensions["fused_spec_buckets"]
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .filter_map(|n| n.as_u64())
                .find(|&n| n >= batch as u64)
        })
        .map_or(batch, |n| n as usize)
}

/// Borrow a validated configuration without copying batch thresholds on the hot path.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecSchedule<'a> {
    pub fixed: u16,
    /// Increasing inclusive batch bounds. Above the final bound use ordinary decode.
    pub adaptive: &'a [(usize, u16)],
}

impl SpecSchedule<'_> {
    pub fn validate(self, max_batch_tokens: u32) -> Result<(), String> {
        if self.fixed != 0 && !self.adaptive.is_empty() {
            return Err("spec_width and adaptive_spec_widths are mutually exclusive".into());
        }
        if self.adaptive.first().is_some_and(|&(n, _)| n == 0)
            || self.adaptive.windows(2).any(|w| w[0].0 >= w[1].0)
        {
            return Err(
                "adaptive_spec_widths batch bounds must be positive and strictly increasing".into(),
            );
        }
        let max_k = self.max_width();
        if max_k > 0 && u32::from(max_k) >= max_batch_tokens {
            return Err(
                "speculative width plus the verification token exceeds max_batch_tokens".into(),
            );
        }
        Ok(())
    }

    pub fn max_width(self) -> u16 {
        self.adaptive
            .iter()
            .map(|&(_, k)| k)
            .max()
            .unwrap_or(0)
            .max(self.fixed)
    }

    /// A fixed width limits how many members fit. An adaptive width shrinks
    /// so the candidate batch can verify together, with one extra target row.
    pub fn effective_width(
        self,
        batch: usize,
        max_batch_tokens: u32,
        max_spec_tokens: Option<u16>,
    ) -> u16 {
        self.bucket(batch, max_batch_tokens, max_spec_tokens).1
    }

    fn bucket(
        self,
        batch: usize,
        max_batch_tokens: u32,
        max_spec_tokens: Option<u16>,
    ) -> (u32, u16) {
        let (upper, width) = if self.adaptive.is_empty() {
            (usize::MAX, self.fixed)
        } else {
            let index = self.adaptive.partition_point(|&(n, _)| n < batch);
            self.adaptive.get(index).copied().unwrap_or((usize::MAX, 0))
        };
        let members = if self.adaptive.is_empty() {
            1
        } else {
            batch.max(1)
        };
        let rows = (max_batch_tokens as usize / members).saturating_sub(1);
        let k = width
            .min(max_spec_tokens.unwrap_or(u16::MAX))
            .min(rows.min(u16::MAX as usize) as u16);
        let mut end = upper.min(u32::MAX as usize) as u32;
        if !self.adaptive.is_empty() && k > 0 {
            end = end.min(max_batch_tokens / (u32::from(k) + 1));
        }
        (end, k)
    }

    /// Cover 1..=max_seqs with inclusive (last batch size, effective width)
    /// ranges. Jump directly to the next configured threshold or row-limit
    /// transition. Adjacent ranges with the same width share a single profile.
    pub fn intervals(
        self,
        max_seqs: u32,
        max_batch_tokens: u32,
        max_spec_tokens: Option<u16>,
    ) -> impl Iterator<Item = (u32, u16)> {
        let mut covered = 0;
        std::iter::from_fn(move || {
            if covered == max_seqs {
                return None;
            }
            let (end, width) = self.bucket(covered as usize + 1, max_batch_tokens, max_spec_tokens);
            covered = end.min(max_seqs);
            while covered < max_seqs {
                let (end, next) =
                    self.bucket(covered as usize + 1, max_batch_tokens, max_spec_tokens);
                if width != next {
                    break;
                }
                covered = end.min(max_seqs);
            }
            Some((covered, width))
        })
    }

    /// Largest batch size whose effective draft width is at least `target_k`.
    ///
    /// Caps coalesced `SpecVerify` batches under adaptive spec widths so two
    /// sub-batches drafted at a smaller tier bound never merge across that tier
    /// boundary into a bucket whose precaptured verify graphs only cover narrower
    /// widths.
    pub fn max_batch_for_width(
        self,
        target_k: u16,
        max_batch_tokens: u32,
        max_spec_tokens: Option<u16>,
    ) -> usize {
        if self.adaptive.is_empty() || target_k == 0 {
            return usize::MAX;
        }
        let max_seqs = self
            .adaptive
            .last()
            .map(|&(b, _)| b.min(u32::MAX as usize) as u32)
            .unwrap_or(0);
        self.intervals(max_seqs, max_batch_tokens, max_spec_tokens)
            .filter(|&(_, w)| w >= target_k)
            .map(|(end, _)| end as usize)
            .max()
            .unwrap_or(0)
    }
}

/// Validate the fixed and adaptive fields of a worker or simulation configuration.
pub fn validate_spec_widths(
    fixed: u16,
    adaptive: &[(usize, u16)],
    max_batch_tokens: u32,
) -> Result<(), String> {
    SpecSchedule { fixed, adaptive }.validate(max_batch_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planner_sees_width_changes_inside_a_configured_bucket() {
        let schedule = SpecSchedule {
            fixed: 0,
            adaptive: &[(256, 4)],
        };
        assert_eq!(
            schedule.intervals(300, 1024, None).collect::<Vec<_>>(),
            [(204, 4), (256, 3), (300, 0)]
        );
        assert_eq!(
            schedule.intervals(300, 1024, Some(2)).collect::<Vec<_>>(),
            [(256, 2), (300, 0)]
        );
        assert_eq!(schedule.intervals(0, 1024, None).count(), 0);
        assert_eq!(
            SpecSchedule {
                fixed: 4,
                adaptive: &[]
            }
            .intervals(u32::MAX, 1024, None)
            .collect::<Vec<_>>(),
            [(u32::MAX, 4)]
        );
    }

    #[test]
    fn ranges_match_execution_for_enabled_disabled_and_reenabled_buckets() {
        for adaptive in [
            &[(3, 0), (21, 8), (30, 2), (57, 2), (60, 6)][..],
            &[(usize::MAX, u16::MAX)][..],
        ] {
            let schedule = SpecSchedule { fixed: 0, adaptive };
            for tokens in [0, 1, 2, 8, 64, 150, 1024, u32::MAX] {
                for limit in [Some(0), Some(4), None] {
                    let mut covered = 0;
                    let mut prev = None;
                    for (upper, k) in schedule.intervals(100, tokens, limit) {
                        assert!(upper > covered);
                        assert_ne!(Some(k), prev);
                        prev = Some(k);
                        for n in covered + 1..=upper {
                            let raw = adaptive
                                .iter()
                                .find(|(b, _)| n as usize <= *b)
                                .map_or(0, |p| p.1);
                            let expected = u32::from(raw.min(limit.unwrap_or(u16::MAX)))
                                .min((tokens / n).saturating_sub(1));
                            assert_eq!(u32::from(k), expected);
                            assert_eq!(k, schedule.effective_width(n as usize, tokens, limit));
                        }
                        covered = upper;
                    }
                    assert_eq!(covered, 100);
                }
            }
        }
    }

    #[test]
    fn max_batch_for_width_respects_adaptive_tiers_and_token_budget() {
        let schedule = SpecSchedule {
            fixed: 0,
            adaptive: &[(64, 4), (384, 3), (512, 2)],
        };
        assert_eq!(schedule.max_batch_for_width(4, 2048, Some(4)), 64);
        assert_eq!(schedule.max_batch_for_width(3, 2048, Some(4)), 384);
        assert_eq!(schedule.max_batch_for_width(2, 2048, Some(4)), 512);
        assert_eq!(schedule.max_batch_for_width(1, 2048, Some(4)), 512);
        // Intra-tier token budget clamp: 1024 / (4 + 1) = 204.
        let tight = SpecSchedule {
            fixed: 0,
            adaptive: &[(256, 4)],
        };
        assert_eq!(tight.max_batch_for_width(4, 1024, None), 204);
        assert_eq!(tight.max_batch_for_width(3, 1024, None), 256);
        assert_eq!(tight.max_batch_for_width(5, 1024, None), 0);
        assert_eq!(tight.max_batch_for_width(4, 4, None), 0);
        assert_eq!(tight.max_batch_for_width(4, 1024, Some(3)), 0);
        // Fixed schedule imposes no adaptive tier cap.
        let fixed = SpecSchedule {
            fixed: 4,
            adaptive: &[],
        };
        assert_eq!(fixed.max_batch_for_width(4, 2048, Some(4)), usize::MAX);
    }
}
