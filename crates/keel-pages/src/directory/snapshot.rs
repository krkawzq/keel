//! Stream a prefix-closed inventory of persistent owners in a drained directory.

use smallvec::SmallVec;

use super::{Directory, NONE, PoolClass, ROOT, Restored};
use crate::PoolId;

/// The directory cannot provide a stable inventory while any operation is live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SnapshotError {
    #[error("release leases and pins and finish all tickets before taking a snapshot")]
    Busy,
}

impl Directory {
    pub(super) fn quiescent(&self) -> bool {
        self.leases.len() == self.free_lease.len()
            && self.pins.len() == self.free_pin.len()
            && self.tickets.len() == self.free_ticket.len()
            && self.loading.is_empty()
            && !self.catalog.has_readers()
    }

    /// Export metadata for persistent pools selected by `include`. The predicate
    /// runs once per persistent pool. A missing required component cuts off
    /// that entire prefix. Optional boundary components outside the selection
    /// are omitted without shortening a complete prefix.
    ///
    /// The stream visits parents before children. Each stamp is a relative
    /// recency rank in its pool, with active members ahead of parked members.
    /// [Self::restore] rebuilds memberships from the surviving segments.
    ///
    /// No KV bytes are copied. Restore only after verifying the same cached
    /// data at every reported slot, or remap the slots to verified locations.
    pub fn snapshot(
        &self,
        mut include: impl FnMut(PoolId) -> bool,
    ) -> Result<impl Iterator<Item = Restored> + '_, SnapshotError> {
        if !self.quiescent() {
            return Err(SnapshotError::Busy);
        }
        let mut ranks = vec![0u32; self.members.len()];
        for (id, pool) in self.pools.iter().enumerate() {
            if pool.class != PoolClass::Persistent || !include(PoolId(id as u32)) {
                continue;
            }
            let mut rank = pool.chain.len + pool.parked.len;
            for chain in [pool.chain, pool.parked] {
                let mut member = chain.head;
                while member != NONE {
                    ranks[member as usize] = rank;
                    rank -= 1;
                    member = self.members[member as usize].links.next;
                }
            }
        }

        // Only a single page is buffered. Slots may be spread across pools
        // and all required kinds must be present before yielding any of them.
        let mut pending = SmallVec::<[Restored; 2]>::new();
        let mut stack = self.nodes[ROOT as usize].children.nodes();
        let mut node = ROOT;
        let mut page = NONE;
        Ok(std::iter::from_fn(move || {
            loop {
                if let Some(entry) = pending.pop() {
                    return Some(entry);
                }
                if page == NONE {
                    node = stack.pop()?;
                    page = self.nodes[node as usize].first;
                }
                let pg = &self.pages[page as usize];
                let mut mask = 0u64;
                for s in self.copies(page) {
                    let entry = self.entry(s);
                    if !entry.is_owner() || !entry.stationary_copy() {
                        continue;
                    }
                    let pool = entry.pool();
                    let member = self
                        .member(node, pool)
                        .expect("stationary owner has a member");
                    let rank = ranks[member as usize];
                    if rank == 0 {
                        continue;
                    }
                    let kind = self.kind_of(s);
                    mask |= 1 << kind.0;
                    pending.push(Restored {
                        slot: self.slot_id(s),
                        span: self.span(self.slot_id(s)),
                        key: pg.key(),
                        prev: (pg.prev != NONE).then(|| self.pages[pg.prev as usize].key()),
                        kind,
                        pool: Some(PoolId(pool)),
                        stamp: Some(u64::from(rank)),
                    });
                }
                if mask == 0 || mask & self.every_mask != self.every_mask {
                    pending.clear();
                    page = NONE;
                    continue;
                }
                page = pg.next();
                if page == NONE {
                    stack.extend(self.nodes[node as usize].children.nodes());
                }
            }
        }))
    }
}
