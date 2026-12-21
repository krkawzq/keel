//! Dense allocation ownership and physical reader records. The table is
//! indexed by descriptor number irrespective of the backing layout. A chunk
//! supplies its region and component kind without enlarging individual entries.

use crate::KindId;

const NONE: u32 = u32::MAX;
pub(crate) const CHUNK_SHIFT: u32 = 10;
pub(crate) const CHUNK: u32 = 1 << CHUNK_SHIFT;
const MAX_SLOTS: u32 = u32::MAX - 1;
pub(crate) const STATE_SHIFT: u32 = 29;
pub(crate) const NO_POOL: u32 = (1 << STATE_SHIFT) - 1;
pub(crate) const FREE: u32 = 0;
pub(crate) const LEASE: u32 = 1;
pub(crate) const TICKET: u32 = 2;
pub(crate) const HOLDS: u32 = 3;
pub(crate) const DEAD: u32 = 4;
pub(crate) const FILL: u32 = 5;
pub(crate) const MOVING: u32 = 6;
pub(crate) const RETIRED: u32 = 7;
/// Page indices occupy 31 bits. A non-owner is retained by physical readers
/// or by an explicit cache replication request.
pub(crate) const BORROWED: u32 = 1 << 31;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Slot {
    Free,
    /// Being written for a lease (lease slab index).
    Lease(u32),
    /// Target of a ticket (ticket slab index).
    Ticket(u32),
    /// Target of a shared load (fill slab index).
    Fill(u32),
    /// A registered component. At most one move can read it at a time.
    Holds {
        page: u32,
        moving: bool,
    },
    /// The prefix was removed while a lease or DMA was still reading.
    Retired,
    Dead,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", derive(zerocopy::FromZeros))]
pub(crate) struct SlotEntry {
    pub(crate) a: u32,
    pub(crate) b: u32,
    /// State in the high bits, pool ID in the low bits.
    pub(crate) meta: u32,
}

impl SlotEntry {
    /// Fresh slots may be backed by untouched demand-zero memory. Materialize
    /// the complete descriptor before advancing the frontier or linking a hole.
    pub(crate) const UNTOUCHED: Self = Self {
        a: 0,
        b: 0,
        meta: 0,
    };
    pub(crate) const FREE: Self = Self::new(Slot::Free, NO_POOL);
    pub(crate) const DEAD: Self = Self::new(Slot::Dead, NO_POOL);

    pub(crate) const fn new(slot: Slot, pool: u32) -> Self {
        let (state, a, b, pool) = match slot {
            Slot::Free => (FREE, NONE, NONE, NO_POOL),
            Slot::Lease(lease) => (LEASE, lease, NONE, pool),
            Slot::Ticket(ticket) => (TICKET, ticket, NONE, pool),
            Slot::Fill(fill) => (FILL, fill, NONE, pool),
            Slot::Holds { page, moving } => (if moving { MOVING } else { HOLDS }, page, 0, pool),
            Slot::Retired => (RETIRED, NONE, 0, pool),
            Slot::Dead => (DEAD, NONE, NONE, NO_POOL),
        };
        SlotEntry {
            a,
            b,
            meta: (state << STATE_SHIFT) | pool,
        }
    }

    pub(crate) fn state(self) -> Slot {
        match self.tag() {
            FREE => Slot::Free,
            LEASE => Slot::Lease(self.a),
            TICKET => Slot::Ticket(self.a),
            FILL => Slot::Fill(self.a),
            HOLDS | MOVING => Slot::Holds {
                page: self.a & !BORROWED,
                moving: self.tag() == MOVING,
            },
            RETIRED => Slot::Retired,
            DEAD => Slot::Dead,
            _ => unreachable!("invalid slot state"),
        }
    }

    pub(crate) fn tag(self) -> u32 {
        self.meta >> STATE_SHIFT
    }

    pub(crate) fn owned_by_lease(self, lease: u32) -> bool {
        self.tag() == LEASE && self.a == lease
    }

    pub(crate) fn owned_by_ticket(self, ticket: u32) -> bool {
        self.tag() == TICKET && self.a == ticket
    }

    pub(crate) fn is_owner(self) -> bool {
        matches!(self.tag(), HOLDS | MOVING) && self.a & BORROWED == 0
    }

    pub(crate) fn stationary_copy(self) -> bool {
        self.tag() == HOLDS
    }

    pub(crate) fn pool(self) -> u32 {
        self.meta & NO_POOL
    }

    pub(crate) fn set_state(&mut self, slot: Slot) {
        *self = Self::new(slot, self.pool());
    }

    pub(crate) fn set_pool(&mut self, pool: u32) {
        self.meta = (self.meta & !NO_POOL) | pool;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct SlotChunk {
    pub(crate) region: u32,
    pub(crate) kind: KindId,
}

#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct ObjectTable {
    pub(crate) entries: crate::Slab<SlotEntry>,
    pub(crate) chunks: Vec<SlotChunk>,
}

#[cfg(target_os = "linux")]
fn whole_pages(start: usize, bytes: usize, page: usize) -> Option<(usize, usize)> {
    if page == 0 {
        return None;
    }
    let end = start.checked_add(bytes)?;
    let first = start.checked_next_multiple_of(page)?;
    let last = end - end % page;
    (last > first).then(|| (first, last - first))
}

#[cfg(target_os = "linux")]
#[test]
fn advice_covers_only_complete_system_pages() {
    for page in [4096, 16384, 65536] {
        assert_eq!(whole_pages(page, page, page), Some((page, page)));
        assert_eq!(whole_pages(1, 3 * page - 2, page), Some((page, page)));
        assert_eq!(whole_pages(1, page, page), None);
        assert_eq!(whole_pages(usize::MAX, page, page), None);
    }
}

/// Best-effort transparent huge page hint for large contiguous directory slabs.
/// Reduces dTLB pressure when slot and page tables span tens of gigabytes.
#[inline]
pub(crate) fn advise_hugepage<T>(buf: &[T]) {
    #[cfg(target_os = "linux")]
    {
        const MIN_BYTES: usize = 4 * 1024 * 1024;
        let bytes = std::mem::size_of_val(buf);
        if bytes < MIN_BYTES {
            return;
        }
        static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let page = *PAGE.get_or_init(|| {
            // SAFETY: sysconf reads a process-wide constant and takes no pointers.
            usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(0)
        });
        if let Some((aligned_start, len)) = whole_pages(buf.as_ptr() as usize, bytes, page) {
            // SAFETY: The aligned slice lies strictly inside the live allocation
            // borrowed by `buf`, and MADV_HUGEPAGE is an advisory kernel hint.
            unsafe {
                libc::madvise(aligned_start as *mut libc::c_void, len, libc::MADV_HUGEPAGE);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = buf;
    }
}

impl ObjectTable {
    pub(crate) fn add_region(&mut self, region: u32, kind: KindId, slots: u32) -> Option<u32> {
        let base = (self.entries.len() as u64).next_multiple_of(u64::from(CHUNK));
        let end = base + u64::from(slots);
        if end > u64::from(MAX_SLOTS) {
            return None;
        }
        if slots != 0 {
            let prev_cap = self.entries.capacity();
            // A partial chunk cannot contain descriptors from another region.
            self.entries.resize(base as usize, SlotEntry::DEAD);
            self.entries.resize(end as usize, SlotEntry::FREE);
            self.chunks.resize(
                (end as usize).div_ceil(CHUNK as usize),
                SlotChunk { region, kind },
            );
            if self.entries.capacity() != prev_cap {
                advise_hugepage(&self.entries);
            }
        }
        Some(base as u32)
    }
}
