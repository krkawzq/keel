/// Identifies a physical region within a directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RegionId(pub u32);

/// Identifies an eviction pool within a directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct PoolId(pub u32);

/// Index of a component kind in the directory configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct KindId(pub u16);

/// Identifies a slot by region and index within the region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct SlotId(u64);

impl SlotId {
    /// Packs a region id into the high bits and a slot index into the low bits.
    pub const fn new(region: RegionId, index: u32) -> Self {
        Self((region.0 as u64) << 32 | index as u64)
    }

    /// The physical region the slot belongs to.
    pub const fn region(self) -> RegionId {
        RegionId((self.0 >> 32) as u32)
    }

    /// The slot's index within its physical region.
    pub const fn index(self) -> u32 {
        self.0 as u32
    }
}

/// Describes where a component kind must be present in a cached prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Coverage {
    /// Every cached page must contain a readable replica.
    EveryPage,
    /// A readable replica is required at the selected prefix boundary if requested.
    Boundary,
    /// One state object per request, absent from the page hash and physical inventory.
    Request,
}

/// Set of component kinds. Valid kind ids range from 0 to 63.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KindSet(u64);

impl KindSet {
    /// Constructs an empty set.
    pub const fn new() -> Self {
        Self(0)
    }

    /// Constructs a set from its raw bits.
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Returns the raw bit representation.
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Adds one kind. Panics if its id is at least 64.
    pub fn insert(&mut self, kind: KindId) {
        assert!(kind.0 < 64, "kind id outside bit set");
        self.0 |= 1u64 << kind.0;
    }

    /// Returns whether the set includes the kind.
    pub const fn contains(self, kind: KindId) -> bool {
        kind.0 < 64 && self.0 & (1u64 << kind.0) != 0
    }

    /// Returns whether every kind in `other` is in the set.
    pub const fn contains_all(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Returns whether the set is empty.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Iterates over included kinds in increasing id order.
    pub fn iter(self) -> impl Iterator<Item = KindId> {
        let mut bits = self.0;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let kind = KindId(bits.trailing_zeros() as u16);
            bits &= bits - 1;
            Some(kind)
        })
    }
}

impl FromIterator<KindId> for KindSet {
    fn from_iter<T: IntoIterator<Item = KindId>>(iter: T) -> Self {
        let mut set = Self::new();
        for kind in iter {
            set.insert(kind);
        }
        set
    }
}

/// A generational handle to a live request lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LeaseId(pub(crate) u64);

/// A generational handle to a lightweight prefix eviction pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PinId(pub u64);

/// A generational handle to a pending group of transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ticket(pub(crate) u64);
