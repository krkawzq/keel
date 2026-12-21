//! Contiguous logical regions over a stable ordering of dedicated producers.
//! Each worker contributes one second of service per wall-clock second.
use crate::GroupBudget;
use std::sync::Arc;

const UNIT: u64 = 1_000_000;

#[derive(Clone, Debug, Default)]
pub struct Regions {
    cuts: Arc<[u64]>,
}

impl Regions {
    pub fn new(shares: impl IntoIterator<Item = u32>) -> Self {
        let mut cuts = vec![0u64];
        for share in shares {
            cuts.push(cuts.last().unwrap().saturating_add(u64::from(share)));
        }
        Self { cuts: cuts.into() }
    }

    pub fn worker(&self, index: usize, workers: usize) -> Region {
        if workers < 2 || index >= workers {
            return Region::default();
        }
        Region {
            layout: self.clone(),
            index,
            workers,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Region {
    layout: Regions,
    index: usize,
    workers: usize,
}

impl Region {
    /// Parts per million of this producer. Absent on unsplit pools.
    pub fn fraction(&self, id: u32) -> Option<u32> {
        let i = usize::try_from(id.checked_sub(1)?).ok()?;
        let cuts = &self.layout.cuts;
        let total = u128::from(*cuts.last()?);
        if total == 0 {
            return None;
        }
        let lo = self.index as u128 * total;
        let left = u128::from(*cuts.get(i)?) * self.workers as u128;
        let right = u128::from(*cuts.get(i + 1)?) * self.workers as u128;
        let width = right.min(lo + total).saturating_sub(left.max(lo));
        Some(if width == 0 {
            0
        } else {
            (width * u128::from(UNIT) / total).max(1) as u32
        })
    }

    pub fn local(&self, group: GroupBudget) -> GroupBudget {
        // Borrowers retain their normalized pool weight if an owner returns.
        let share = match self.fraction(group.id) {
            None => group.share,
            Some(0) => (u64::from(group.share) * UNIT
                / self.layout.cuts.last().copied().unwrap_or(1))
            .clamp(1, UNIT) as u32,
            Some(n) => n,
        };
        GroupBudget { share, ..group }
    }

    pub fn budget_ns(&self, id: u32, window_ns: u64) -> Option<u64> {
        Some((u128::from(window_ns) * u128::from(self.fraction(id)?) / u128::from(UNIT)) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shares_span_contiguous_workers_with_bounded_rounding() {
        for n in 2..=32 {
            let layout = Regions::new([4, 4, 1]);
            let mut sum = [0u64; 3];
            for i in 0..n {
                let region = layout.worker(i, n);
                let cuts = [1, 2, 3].map(|id| region.fraction(id).unwrap());
                assert!((999998..=1000000).contains(&cuts.iter().sum::<u32>()));
                for (s, f) in sum.iter_mut().zip(cuts) {
                    *s += u64::from(f);
                }
            }
            for (s, share) in sum.into_iter().zip([4, 4, 1]) {
                assert!(s.abs_diff(n as u64 * UNIT * share / 9) <= 2);
            }
        }
    }
}
