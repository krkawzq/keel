//! Physical interpretation of engine-defined packing identifiers.
//! A layout registry belongs to one application, including all its cache tiers.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use keel_engine_protocol::{CacheStorage, Coverage, KindId, KvKindSpec};
use keel_pages::Geometry;

use crate::{LayoutError, Layouts};

/// Workspace placement and optional snapshot metadata source for a rank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PackingBacking {
    /// Use the pool's configured backing.
    #[default]
    Pool,
    /// Allocate host exchange storage on the rank's NUMA node.
    Host,
    /// Host exchange storage with one metadata-bearing slot per saved state.
    /// The replay adapter decodes this slot on each rank after completion.
    HostSnapshot,
}

/// A rank's slot semantics. Whole-slot copies need no plane description.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvPacking {
    pub backing: PackingBacking,
    planes: Option<Planes>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Planes {
    widths: Arc<[u32]>,
    row_bytes: u64,
}

impl KvPacking {
    pub fn new(backing: PackingBacking) -> Self {
        Self {
            backing,
            planes: None,
        }
    }

    /// Width of a single row in each consecutive plane of every part.
    /// Different parts may have different numbers of rows.
    pub fn with_planes(mut self, widths: impl Into<Arc<[u32]>>) -> Result<Self, LayoutError> {
        let widths = widths.into();
        if widths.is_empty() || widths.contains(&0) {
            return Err(LayoutError::InvalidPlan("empty plane or zero plane width"));
        }
        let row_bytes = widths
            .iter()
            .try_fold(0_u64, |n, &w| n.checked_add(u64::from(w)))
            .ok_or(LayoutError::InvalidPlan("plane width overflow"))?;
        self.planes = Some(Planes { widths, row_bytes });
        Ok(self)
    }

    pub fn planar_tail(&self, page_tokens: u32) -> Option<PlanarTailFormat> {
        if page_tokens == 0 {
            return None;
        }
        Some(PlanarTailFormat {
            page_tokens,
            planes: self.planes.clone()?,
        })
    }
}

#[derive(Default)]
pub(crate) struct PackingTable(OnceLock<HashMap<String, KvPacking>>);

impl Layouts {
    /// Install the complete table before binding storage. Concurrent identical
    /// installations are idempotent. The first lookup freezes even an empty table.
    pub fn register_packings<S: Into<String>>(
        &self,
        entries: impl IntoIterator<Item = (S, KvPacking)>,
    ) -> Result<(), LayoutError> {
        let mut table = HashMap::new();
        for (name, descriptor) in entries {
            let name = name.into();
            if name.is_empty() || table.insert(name, descriptor).is_some() {
                return Err(LayoutError::InvalidPlan("empty or duplicate packing name"));
            }
        }
        if let Err(other) = self.packings.0.set(table)
            && self.packings.0.get() != Some(&other)
        {
            return Err(LayoutError::InvalidPlan("inconsistent packing registry"));
        }
        Ok(())
    }

    /// Unregistered packings use pool backing and opaque whole-slot copies.
    pub fn packing(&self, name: &str) -> &KvPacking {
        static OPAQUE: KvPacking = KvPacking {
            backing: PackingBacking::Pool,
            planes: None,
        };
        self.packings
            .0
            .get_or_init(HashMap::new)
            .get(name)
            .unwrap_or(&OPAQUE)
    }

    pub(crate) fn validate_packings(
        &self,
        kinds: &[KvKindSpec],
        page_tokens: u32,
    ) -> Result<Option<KindId>, LayoutError> {
        self.check_geometry(kinds, Some(page_tokens))
    }

    /// A request-owned leased region exposes whole objects only. The
    /// negotiated step width is required only for partial page addressing.
    pub(crate) fn check_geometry(
        &self,
        kinds: &[KvKindSpec],
        page_tokens: Option<u32>,
    ) -> Result<Option<KindId>, LayoutError> {
        let mut snapshot = None;
        for kind in kinds {
            let mut metadata_ranks = 0;
            let mut planar_ranks = 0;
            for rank in &kind.ranks {
                let desc = self.packing(&rank.packing);
                if desc.backing == PackingBacking::HostSnapshot {
                    if kind.coverage != Coverage::Handoff
                        || kind.schema.storage != CacheStorage::Fixed
                        || rank.parts.len() != 1
                    {
                        return Err(LayoutError::InvalidPlan(
                            "snapshot metadata requires one fixed handoff part per rank",
                        ));
                    }
                    metadata_ranks += 1;
                }
                if let Some(planes) = &desc.planes {
                    planar_ranks += 1;
                    if kind.coverage != Coverage::EveryPage
                        || kind.schema.storage != CacheStorage::Fixed
                        || rank.parts.iter().any(|part| match page_tokens {
                            Some(width) => planes.rows(part.len, width).is_none(),
                            None => part.len == 0 || !part.len.is_multiple_of(planes.row_bytes),
                        })
                    {
                        return Err(LayoutError::InvalidPlan("invalid planar page packing"));
                    }
                }
            }
            if planar_ranks != 0 && planar_ranks != kind.ranks.len() {
                return Err(LayoutError::InvalidPlan(
                    "mixed whole-slot and planar ranks",
                ));
            }
            if metadata_ranks != 0
                && (metadata_ranks != kind.ranks.len() || snapshot.replace(kind.id).is_some())
            {
                return Err(LayoutError::InvalidPlan(
                    "snapshot metadata must identify one kind on every rank",
                ));
            }
        }
        Ok(snapshot)
    }
}

impl Planes {
    fn rows(&self, bytes: u64, page_tokens: u32) -> Option<u64> {
        if page_tokens == 0 || !bytes.is_multiple_of(self.row_bytes) {
            return None;
        }
        let rows = bytes / self.row_bytes;
        (rows != 0 && u64::from(page_tokens).is_multiple_of(rows)).then_some(rows)
    }
}

type TailExtents = Vec<(u64, u64)>;

/// Consecutive planes split each part into one prefix per plane.
/// A part with Q rows stores one row per page_tokens / Q tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PlanarTailFormat {
    pub page_tokens: u32,
    planes: Planes,
}

impl PlanarTailFormat {
    pub fn new(page_tokens: u32, widths: impl Into<Arc<[u32]>>) -> Result<Self, LayoutError> {
        KvPacking::default()
            .with_planes(widths)?
            .planar_tail(page_tokens)
            .ok_or(LayoutError::InvalidPlan(
                "planar page size must be positive",
            ))
    }

    pub fn plane_widths(&self) -> &[u32] {
        &self.planes.widths
    }

    pub const fn row_bytes(&self) -> u64 {
        self.planes.row_bytes
    }

    /// Return only complete rows in the common prefix at both endpoints.
    pub fn tail_extents(
        &self,
        src: &Geometry,
        src_slot: u32,
        dst: &Geometry,
        dst_slot: u32,
        valid_tokens: u32,
    ) -> Option<(TailExtents, TailExtents)> {
        if valid_tokens >= self.page_tokens || src.parts().len() != dst.parts().len() {
            return None;
        }
        let cap = src.parts().len().checked_mul(self.planes.widths.len())?;
        let mut src_extents = Vec::with_capacity(cap);
        let mut dst_extents = Vec::with_capacity(cap);
        for (sp, dp) in src.parts().iter().zip(dst.parts()) {
            if sp.len != dp.len {
                return None;
            }
            let q = self.planes.rows(sp.len, self.page_tokens)?;
            let rows = u64::from(valid_tokens) / (u64::from(self.page_tokens) / q);
            if rows == 0 {
                continue;
            }
            let s_base = sp
                .base
                .checked_add(u64::from(src_slot).checked_mul(sp.stride)?)?;
            let d_base = dp
                .base
                .checked_add(u64::from(dst_slot).checked_mul(dp.stride)?)?;
            s_base.checked_add(sp.len)?;
            d_base.checked_add(dp.len)?;
            let mut offset = 0;
            for &width in self.plane_widths() {
                // All planes together occupy exactly sp.len, and rows <= q.
                let len = rows * u64::from(width);
                src_extents.push((s_base.checked_add(offset)?, len));
                dst_extents.push((d_base.checked_add(offset)?, len));
                offset += q * u64::from(width);
            }
        }
        Some((src_extents, dst_extents))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine_mock::MockConfig;

    #[test]
    fn compressed_three_plane_tail_uses_separate_source_and_destination_strides() {
        let fmt = PlanarTailFormat::new(12, [5, 2, 1]).unwrap();
        let src = Geometry::single(64, 36, 32);
        let dst = Geometry::single(48, 48, 32);
        let (s, d) = fmt.tail_extents(&src, 1, &dst, 2, 7).unwrap();
        assert_eq!(s, [(100, 10), (120, 4), (128, 2)]);
        assert_eq!(d, [(144, 10), (164, 4), (172, 2)]);
        assert_eq!(
            fmt.tail_extents(&src, 1, &dst, 2, 2).unwrap(),
            (vec![], vec![])
        );
        assert!(fmt.tail_extents(&src, 0, &dst, 0, 12).is_none());
        assert!(PlanarTailFormat::new(12, [5, 0, 1]).is_err());
        let overflowing = Geometry::single(u64::MAX - 29, 32, 32);
        assert!(fmt.tail_extents(&overflowing, 0, &dst, 0, 3).is_none());
        let mismatched = Geometry::single(0, 31, 31);
        assert!(
            fmt.tail_extents(&mismatched, 0, &mismatched, 0, 3)
                .is_none()
        );
    }

    #[test]
    fn registries_are_local_and_immutable_during_parallel_binding() {
        let a = Layouts::default();
        let b = Layouts::default();
        let format = KvPacking::default().with_planes([1, 3]).unwrap();
        let install = || a.register_packings([("custom", format.clone())]);
        std::thread::scope(|scope| {
            let first = scope.spawn(install);
            install().unwrap();
            first.join().unwrap().unwrap();
        });
        assert_eq!(*a.packing("custom"), format);
        assert_eq!(*b.packing("custom"), KvPacking::default());
        assert!(
            a.register_packings([("custom", KvPacking::default())])
                .is_err()
        );
        assert!(b.register_packings([("custom", format)]).is_err());
    }

    #[test]
    fn page_geometry_is_verified_before_publication() {
        let layouts = Layouts::default();
        layouts
            .register_packings([("page", KvPacking::default().with_planes([3, 1]).unwrap())])
            .unwrap();
        let mut caps = MockConfig {
            ranks: 2,
            slot_bytes: 64,
            ..Default::default()
        }
        .capabilities();
        let kind = &mut caps.kv_kinds[0];
        kind.ranks[0].packing = "page".into();
        assert!(
            layouts
                .validate_packings(std::slice::from_ref(kind), 16)
                .is_err()
        );
        kind.ranks[1].packing = "page".into();
        assert_eq!(
            layouts
                .check_geometry(std::slice::from_ref(kind), None)
                .unwrap(),
            None
        );
        assert!(
            layouts
                .validate_packings(std::slice::from_ref(kind), 12)
                .is_err()
        );
        assert_eq!(
            layouts
                .validate_packings(std::slice::from_ref(kind), 16)
                .unwrap(),
            None
        );
    }

    #[test]
    fn bind_rejects_ambiguous_or_incomplete_snapshot_metadata() {
        let layouts = Layouts::default();
        layouts
            .register_packings([("state", KvPacking::new(PackingBacking::HostSnapshot))])
            .unwrap();
        let mut caps = MockConfig {
            ranks: 2,
            has_handoff: true,
            ..Default::default()
        }
        .capabilities();
        let kind = caps
            .kv_kinds
            .iter_mut()
            .find(|k| k.coverage == Coverage::Handoff)
            .unwrap();
        for rank in &mut kind.ranks {
            rank.parts.truncate(1);
            rank.part_ids.truncate(1);
        }
        kind.ranks[0].packing = "state".into();
        assert!(
            layouts
                .validate_packings(std::slice::from_ref(kind), 8)
                .is_err()
        );
        kind.ranks[1].packing = "state".into();
        assert_eq!(
            layouts
                .validate_packings(std::slice::from_ref(kind), 8)
                .unwrap(),
            Some(kind.id)
        );
        let mut other = kind.clone();
        other.id = KindId(kind.id.0 + 1);
        assert!(
            layouts
                .validate_packings(&[kind.clone(), other], 8)
                .is_err()
        );
    }
}
