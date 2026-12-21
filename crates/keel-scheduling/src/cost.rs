//! Additive prompt work. Position is the absolute restore cursor, never the billed hit.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillCost {
    pub base_ns: u64,
    pub context_ns_per_128k: u64,
}

impl Default for PrefillCost {
    fn default() -> Self {
        Self {
            base_ns: 1,
            context_ns_per_128k: 0,
        }
    }
}

impl PrefillCost {
    /// Integral over [start, start + rows), rounded once at each boundary.
    pub fn work_ns(self, start: u64, rows: u32) -> u64 {
        self.span_ns(start, u64::from(rows))
    }

    pub fn span_ns(self, start: u64, rows: u64) -> u64 {
        let base = self.base_ns.max(1).saturating_mul(rows);
        if self.context_ns_per_128k == 0 || rows == 0 {
            return base;
        }
        let p = u128::from(start);
        let n = u128::from(rows);
        let slope = u128::from(self.context_ns_per_128k);
        let denom = 262144;
        let rem = ((p % denom).pow(2) * (slope % denom)) % denom;
        let extra = (2 * p + n)
            .saturating_mul(n)
            .saturating_mul(slope)
            .saturating_add(rem)
            / denom;
        base.saturating_add(extra.min(u128::from(u64::MAX)) as u64)
    }

    /// Largest legal integral row count. Check the analytic estimate in integer units.
    pub fn rows_for(self, start: u64, budget: u64, limit: u32) -> u32 {
        if self.work_ns(start, limit) <= budget {
            return limit;
        }
        if self.context_ns_per_128k == 0 {
            return (budget / self.base_ns.max(1)) as u32;
        }
        let slope = self.context_ns_per_128k as f64 / 131072.;
        let a = self.base_ns.max(1) as f64 + slope * start as f64;
        let twice = 2. * budget as f64;
        let estimate = (twice / (a + (a * a + slope * twice).sqrt())) as u32;
        let mut n = estimate.min(limit);
        while n > 0 && self.work_ns(start, n) > budget {
            n -= 1;
        }
        while n < limit && self.work_ns(start, n + 1) <= budget {
            n += 1;
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cost_is_additive_at_real_and_partial_page_boundaries() {
        for slope in [0, 1, 600, 131072, u32::MAX as u64] {
            let c = PrefillCost {
                base_ns: 15000,
                context_ns_per_128k: slope,
            };
            for start in [0, 1, 63, 128000, 524288, 1048575] {
                for n in [1, 64, 511, 8192, 128000] {
                    let work = c.work_ns(start, n);
                    assert_eq!(
                        work,
                        c.work_ns(start, n / 2) + c.work_ns(start + u64::from(n / 2), n - n / 2)
                    );
                    assert_eq!(c.rows_for(start, work, n + 1), n);
                    assert_eq!(c.rows_for(start, work - 1, n + 1), n - 1);
                }
            }
        }
    }
    #[test]
    fn overflow_saturates_without_wrapping() {
        let c = PrefillCost {
            base_ns: 1,
            context_ns_per_128k: u64::MAX,
        };
        assert_eq!(c.span_ns(u64::MAX, u64::MAX), u64::MAX);
        assert_eq!(c.rows_for(u64::MAX, u64::MAX - 1, u32::MAX), 0);
    }
}
