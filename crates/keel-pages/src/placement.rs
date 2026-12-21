use crate::{KindId, PoolId, RegionId};

/// An eligible region with free quota and physical slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    /// Region that could supply the slot.
    pub region: RegionId,
    /// Number of slots immediately available in this region.
    pub available: u32,
    /// The region shares a locality group with `near`. Always false when
    /// either side has no group.
    pub local: bool,
}

/// Chooses a region for one component allocation.
pub trait Placement: Send {
    /// Chooses an eligible region or declines the allocation.
    ///
    /// `near` is the source's region during eviction, allowing transfers within
    /// one region to complete without copying bytes.
    fn place(
        &mut self,
        pool: PoolId,
        kind: KindId,
        near: Option<RegionId>,
        candidates: &[Candidate],
    ) -> Option<RegionId>;
}

/// Prefers the source region, then the local region with the most space,
/// then any region with the most space.
///
/// Keeping an eviction inside the source's locality group spreads write-back
/// across hosts. Without groups every copy would target the single largest
/// region, and its owner would execute the whole tier's write-back.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultPlacement;

impl Placement for DefaultPlacement {
    fn place(
        &mut self,
        _pool: PoolId,
        _kind: KindId,
        near: Option<RegionId>,
        candidates: &[Candidate],
    ) -> Option<RegionId> {
        if let Some(region) = near
            && candidates.iter().any(|c| c.region == region)
        {
            return Some(region);
        }
        candidates
            .iter()
            .max_by_key(|c| (c.local, c.available, std::cmp::Reverse(c.region)))
            .map(|c| c.region)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(region: u32, available: u32, local: bool) -> Candidate {
        Candidate {
            region: RegionId(region),
            available,
            local,
        }
    }

    #[test]
    fn default_placement_keeps_write_back_on_the_source_host() {
        let mut p = DefaultPlacement;
        let (pool, kind) = (PoolId(1), KindId(0));
        let pick = |p: &mut DefaultPlacement, near, c: &[Candidate]| p.place(pool, kind, near, c);
        let remote_large = cand(7, 1_000, false);
        let local_small = cand(3, 10, true);
        assert_eq!(
            pick(&mut p, Some(RegionId(2)), &[remote_large, local_small]),
            Some(RegionId(3))
        );
        assert_eq!(
            pick(&mut p, Some(RegionId(7)), &[remote_large, local_small]),
            Some(RegionId(7))
        );
        assert_eq!(
            pick(&mut p, None, &[remote_large, cand(4, 1_000, false)]),
            Some(RegionId(4))
        );
    }
}
