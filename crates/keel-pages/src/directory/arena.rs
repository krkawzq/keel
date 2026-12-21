//! Accounting and address resolution for variable data backed by fixed descriptors.

use super::{ConfigError, Directory, Quota, Region};
use crate::pool::{ArenaStats, Span, VarByteArena};
use crate::{Error, KindId, LeaseId, PoolId, RegionId, Result, SlotId};

/// Per-pool charge within one byte arena. Evacuating bytes remain reserved
/// until transport and all readers have relinquished their reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteQuota {
    pub limit: u64,
    pub reserved: u64,
    pub evacuating: u64,
}

impl Quota {
    fn byte_headroom(&self) -> u64 {
        self.byte_limit - self.bytes
    }

    #[inline]
    pub(super) fn fits(&self, region: &Region, len: Option<u64>, near: Option<RegionId>) -> bool {
        if self.used >= self.quota.min(region.len.saturating_sub(region.withheld)) {
            return false;
        }
        let Some(arena) = &region.arena else {
            return true;
        };
        let size = len.unwrap_or_else(|| arena.max_object_bytes());
        arena
            .charge(size)
            .is_some_and(|n| n <= self.byte_headroom())
            && (near == Some(RegionId(self.region)) || arena.can_fit(size))
    }

    pub(super) fn available_for(&self, region: &Region, len: Option<u64>, pending: bool) -> u32 {
        let descriptors = self.quota - self.used;
        let Some(arena) = &region.arena else {
            let usable = self.quota.min(region.len.saturating_sub(region.withheld));
            return usable.saturating_sub(self.used)
                + if pending && region.closed.is_empty() {
                    self.evac
                } else {
                    0
                };
        };
        let Some(charge) = arena.charge(len.unwrap_or_else(|| arena.max_object_bytes())) else {
            return 0;
        };
        let limit = u64::from(descriptors).min(self.byte_headroom() / charge) as u32;
        arena.available(charge, limit)
    }
}

impl Directory {
    /// Configure a byte-backed region before attaching it to any pool. All
    /// regions of a kind use the same maximum object size. Backing alignment
    /// and total bytes are local to each region.
    pub fn configure_arena(
        &mut self,
        region: RegionId,
        bytes: u64,
        align: u64,
        max_object_bytes: u64,
    ) -> Result<(), ConfigError> {
        let r = self
            .regions
            .get(region.0 as usize)
            .ok_or(ConfigError::UnknownRegion(region))?;
        if r.failed
            || !r.shares.is_empty()
            || r.arena.is_some()
            || self.regions.iter().any(|other| {
                other.kind == r.kind
                    && !other.failed
                    && match &other.arena {
                        Some(arena) => arena.max_object_bytes() != max_object_bytes,
                        None => !other.shares.is_empty(),
                    }
            })
        {
            return Err(ConfigError::InvalidArena(region));
        }
        let arena = VarByteArena::new(r.len, bytes, align, max_object_bytes)
            .ok_or(ConfigError::InvalidArena(region))?;
        self.span_mask |= 1u64 << r.kind.0;
        self.regions[region.0 as usize].arena = Some(Box::new(arena));
        Ok(())
    }

    pub(super) fn check_storage(&self, region: RegionId) -> Result<(), ConfigError> {
        let r = &self.regions[region.0 as usize];
        if !r.failed && (self.is_variable(r.kind) != r.arena.is_some()) {
            return Err(ConfigError::InvalidArena(region));
        }
        Ok(())
    }

    pub(super) fn is_variable(&self, kind: KindId) -> bool {
        kind.0 < 64 && self.span_mask & (1 << kind.0) != 0
    }

    pub(super) fn new_quota(&self, id: RegionId, quota: u32) -> Quota {
        let r = &self.regions[id.0 as usize];
        let byte_limit = if let Some(arena) = &r.arena
            && r.len > 0
        {
            let units = arena.stats().capacity_bytes / arena.alignment();
            let share = u128::from(units) * u128::from(quota) / u128::from(r.len);
            share as u64 * arena.alignment()
        } else {
            0
        };
        Quota {
            region: id.0,
            quota,
            used: 0,
            evac: 0,
            byte_limit,
            bytes: 0,
            evac_bytes: 0,
        }
    }

    /// Resolves a live descriptor. A previously returned span must not be
    /// reused after its owning lease, reader or ticket completes.
    pub fn span(&self, slot: SlotId) -> Option<Span> {
        self.regions
            .get(slot.region().0 as usize)?
            .arena
            .as_ref()?
            .at(slot.index())
    }

    pub fn arena_stats(&self, region: RegionId) -> Option<ArenaStats> {
        Some(self.regions.get(region.0 as usize)?.arena.as_ref()?.stats())
    }

    pub fn byte_quota(&self, pool: PoolId, region: RegionId) -> Option<ByteQuota> {
        self.regions.get(region.0 as usize)?.arena.as_ref()?;
        let q = self
            .pools
            .get(pool.0 as usize)?
            .quotas
            .iter()
            .find(|q| q.region == region.0)?;
        Some(ByteQuota {
            limit: q.byte_limit,
            reserved: q.bytes,
            evacuating: q.evac_bytes,
        })
    }

    /// Commit exactly one completed private write. A descriptor is valid only
    /// under the live writing lease. Submit after fencing the writer and before
    /// sealing or exporting the object to another reader.
    pub fn commit_span(
        &mut self,
        lease: LeaseId,
        slot: SlotId,
        generation: u64,
        len: u64,
    ) -> Result<()> {
        let li = self.lease_idx(lease)?;
        if self.leases[li as usize].broken {
            return Err(Error::Broken);
        }
        let s = self.slot_num(slot).ok_or(Error::InvalidSpan(slot))?;
        let entry = *self.entry(s);
        if !entry.owned_by_lease(li) {
            return Err(Error::InvalidSpan(slot));
        }
        let region = slot.region().0;
        let arena = self.regions[region as usize]
            .arena
            .as_mut()
            .ok_or(Error::InvalidSpan(slot))?;
        let id = arena
            .allocation(slot.index())
            .ok_or(Error::InvalidSpan(slot))?;
        if arena.span(id).is_none_or(|s| s.generation != generation) {
            return Err(Error::InvalidSpan(slot));
        }
        let before = arena.stats().reserved_bytes;
        arena.commit(id, len).ok_or(Error::InvalidSpan(slot))?;
        let freed = before - arena.stats().reserved_bytes;
        // A byte-only commit changes the quota charged to this descriptor.
        #[cfg(feature = "serde")]
        if freed != 0 {
            self.objects.entries.touch(s as usize);
        }
        self.quota_mut(entry.pool(), region).bytes -= freed;
        Ok(())
    }

    /// Reopen a fenced private state under exclusive ownership. Only the
    /// previously committed capacity remains writable. Shared prefix slots
    /// and page tables are never eligible for in-place updates.
    pub fn reopen_span(&mut self, lease: LeaseId, slot: SlotId) -> Result<Span> {
        let li = self.lease_idx(lease)?;
        let l = &self.leases[li as usize];
        if l.broken {
            return Err(Error::Broken);
        }
        let s = self.slot_num(slot).ok_or(Error::InvalidSpan(slot))?;
        if !l.private.contains(&slot) || !self.entry(s).owned_by_lease(li) {
            return Err(Error::NotPrivate);
        }
        let arena = self.regions[slot.region().0 as usize]
            .arena
            .as_mut()
            .ok_or(Error::InvalidSpan(slot))?;
        let id = arena
            .allocation(slot.index())
            .ok_or(Error::InvalidSpan(slot))?;
        let id = arena.reopen(id).ok_or(Error::InvalidSpan(slot))?;
        Ok(arena.span(id).expect("reopened state"))
    }

    pub(super) fn charge(&self, s: u32, region: u32) -> u64 {
        let r = &self.regions[region as usize];
        let Some(arena) = &r.arena else { return 0 };
        let span = arena.at(s - r.base).expect("allocated descriptor");
        arena.charge(span.capacity).expect("valid size")
    }

    pub(super) fn release_bytes(&mut self, s: u32, pool: u32, region: u32) {
        let r = &mut self.regions[region as usize];
        if let Some(arena) = &mut r.arena {
            let id = arena.allocation(s - r.base).expect("allocated descriptor");
            let bytes = arena.charge(arena.span(id).unwrap().capacity).unwrap();
            assert!(arena.release(id));
            self.quota_mut(pool, region).bytes -= bytes;
        }
    }

    /// New writes this pool could reserve at the maximum payload size if
    /// all eligible regions were empty. The descriptor limit returned by
    /// [Self::pool_kind_quota] can be higher on compressed tiers.
    pub fn writable_capacity(&self, pool: PoolId, kind: KindId) -> u32 {
        self.pools
            .get(pool.0 as usize)
            .map_or(0, |_| self.capacity_for(pool.0, kind, None))
    }

    pub(super) fn capacity_for(&self, pool: u32, kind: KindId, len: Option<u64>) -> u32 {
        if !self.is_variable(kind) {
            return self.live_quota(pool, kind);
        }
        self.pools[pool as usize]
            .quotas
            .iter()
            .map(|q| {
                let r = &self.regions[q.region as usize];
                if r.kind != kind || r.failed || r.draining {
                    return 0;
                }
                let arena = r.arena.as_ref().expect("configured arena");
                arena
                    .charge(len.unwrap_or_else(|| arena.max_object_bytes()))
                    .map_or(0, |n| (q.byte_limit / n).min(u64::from(q.quota)) as u32)
            })
            .sum()
    }

    pub(super) fn available_for(
        &self,
        pool: u32,
        kind: KindId,
        len: Option<u64>,
        pending: bool,
    ) -> u32 {
        self.pools[pool as usize]
            .quotas
            .iter()
            .map(|q| {
                let r = &self.regions[q.region as usize];
                if r.kind != kind || r.failed || r.draining {
                    0
                } else {
                    q.available_for(r, len, pending)
                }
            })
            .sum()
    }

    /// Exact single-object fit including region alignment, per-pool quota and
    /// contiguous free space. Fixed components use one descriptor.
    pub fn can_fit(&self, pool: PoolId, kind: KindId, len: u64) -> bool {
        self.pools.get(pool.0 as usize).is_some_and(|pool| {
            pool.quotas.iter().any(|q| {
                let r = &self.regions[q.region as usize];
                r.kind == kind && !r.failed && !r.draining && q.fits(r, Some(len), None)
            })
        })
    }

    /// All replicas of a single object must be interchangeable for source
    /// selection, including when an old fill outlives the original page.
    pub(super) fn compatible_payload(&self, page: u32, s: u32) -> bool {
        let Some(len) = self.copy_len(s) else {
            return true;
        };
        let kind = self.kind_of(s);
        len != 0
            && self
                .copies(page)
                .all(|other| self.kind_of(other) != kind || self.copy_len(other) == Some(len))
    }

    #[inline]
    pub(super) fn copy_len(&self, s: u32) -> Option<u64> {
        if self.span_mask == 0 {
            return None;
        }
        let region = &self.regions[self.region_of(s) as usize];
        region
            .arena
            .as_ref()
            .map(|arena| arena.at(s - region.base).expect("allocated span").len)
    }
}
