use std::collections::{BTreeMap, HashMap, hash_map::Entry};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use keel_engine_protocol::{PartPlacement, PartSpec};
use keel_pages::{Geometry, Part};
use keel_scheduling::prefix::ShardingSpec;
use keel_transport::{Region, RegionRef, RemoteRegion};
use parking_lot::RwLock;

use crate::{PlanarTailFormat, RegionId, SlotRef, TransferPlanner};

/// Master-owned transport mapping and per-slot geometry for one rank.
#[derive(Clone, Debug)]
pub struct RankPlace {
    /// Engine-defined rank ordinal.
    pub rank: u32,
    /// Local or imported remote region registered in Master's Fabric.
    pub region: RegionRef,
    /// Slot addressing geometry within `region`.
    pub geometry: Geometry,
    /// Encoded layout identifier and negotiated directed routes.
    pub sharding: Arc<[u8]>,
    /// Retained across local-to-global ID rebinding. Only a catalog-validated
    /// member binding authorizes forwarding the original transport descriptor.
    pub(crate) origin: Option<crate::catalog::RankOrigin>,
    /// Optional plane-aware partial-page row geometry for planar KV tails.
    pub planar_tail: Option<PlanarTailFormat>,
}

impl RankPlace {
    pub fn local(rank: u32, region: Region, geometry: Geometry) -> Self {
        Self {
            rank,
            region: RegionRef::Local(region),
            geometry,
            sharding: Arc::default(),
            origin: None,
            planar_tail: None,
        }
    }

    pub fn remote(rank: u32, region: RemoteRegion, geometry: Geometry) -> Self {
        Self {
            rank,
            region: RegionRef::Remote(region),
            geometry,
            sharding: Arc::default(),
            origin: None,
            planar_tail: None,
        }
    }

    pub fn with_sharding(mut self, bytes: impl Into<Arc<[u8]>>) -> Self {
        self.sharding = bytes.into();
        self
    }

    pub fn with_planar_tail(mut self, planar_tail: Option<PlanarTailFormat>) -> Self {
        self.planar_tail = planar_tail;
        self
    }

    fn same_import(&self, other: &Self) -> bool {
        self.rank == other.rank
            && self.origin == other.origin
            && self.sharding == other.sharding
            && self.geometry == other.geometry
            && matches!(
                (&self.region, &other.region),
                (RegionRef::Remote(left), RegionRef::Remote(right)) if left.desc() == right.desc()
            )
    }

    pub(crate) fn backing_bytes(&self) -> u64 {
        match &self.region {
            RegionRef::Local(r) => r.len(),
            RegionRef::Remote(r) => r.len(),
        }
    }
}

/// A registration is immutable for the lifetime of every plan that references it.
/// Removal invalidates its identity even if the same region number is reused.
#[derive(Debug)]
pub struct RegionTopology {
    pub id: RegionId,
    pub ranks: Vec<RankPlace>,
    spec: Option<ShardingSpec>,
    active: AtomicBool,
}

impl RegionTopology {
    pub(crate) fn new(id: RegionId, mut ranks: Vec<RankPlace>) -> Self {
        ranks.sort_unstable_by_key(|p| p.rank);
        let spec = ranks
            .first()
            .filter(|_| {
                ranks
                    .windows(2)
                    .all(|w| w[0].rank != w[1].rank && w[0].sharding == w[1].sharding)
            })
            .and_then(|first| ShardingSpec::decode(&first.sharding).ok())
            .filter(|spec| {
                if spec.replicated {
                    return ranks[1..]
                        .iter()
                        .all(|p| ranks[0].geometry.compatible(&p.geometry));
                }
                let groups = &spec.rank_groups;
                if groups.is_empty() {
                    return true;
                }
                let width = groups[0].len();
                if spec.layout.is_empty()
                    || width == 0
                    || groups.iter().any(|g| g.len() != width)
                    || groups.len().checked_mul(width) != Some(ranks.len())
                {
                    return false;
                }
                // The peer describes its groups independently of its backing
                // descriptors. Neither declaration may invent or omit a rank.
                let mut ids: Vec<_> = groups.iter().flatten().copied().collect();
                ids.sort_unstable();
                ids.into_iter().eq(ranks.iter().map(|p| p.rank))
            });
        Self {
            id,
            ranks,
            spec,
            active: AtomicBool::new(true),
        }
    }

    pub fn sharding(&self) -> Result<&ShardingSpec, LayoutError> {
        self.spec
            .as_ref()
            .ok_or(LayoutError::InvalidTopology(self.id))
    }

    /// The ordered participants for a virtual slot, or all registered ranks
    /// when this layout has no physical grouping.
    pub fn rank_group(&self, index: u32) -> Result<Option<&[u32]>, LayoutError> {
        let groups = &self.sharding()?.rank_groups;
        Ok((!groups.is_empty()).then(|| groups[index as usize % groups.len()].as_slice()))
    }

    /// Each group has its own dense address space. The logical page number
    /// may differ from the virtual slot selected by the allocator.
    pub fn physical_index(&self, index: u32) -> Result<u32, LayoutError> {
        let count = self.sharding()?.rank_groups.len().max(1);
        Ok((index as usize / count) as u32)
    }

    pub fn rank(&self, rank: u32) -> Result<&RankPlace, LayoutError> {
        self.ranks
            .binary_search_by_key(&rank, |p| p.rank)
            .map(|i| &self.ranks[i])
            .map_err(|_| LayoutError::InvalidTopology(self.id))
    }

    pub fn is_active(&self) -> bool {
        // Transfer polling must not take the per-connection import lock.
        self.active.load(Ordering::Acquire)
            && self.ranks.iter().all(|p| match &p.region {
                RegionRef::Local(r) => !r.is_quarantined(),
                RegionRef::Remote(r) => r.peer().is_connected(),
            })
    }

    /// A dropped socket can be replaced in place. A retired identity or
    /// quarantined local resource cannot be brought back by a redial.
    pub(crate) fn can_replace(&self) -> bool {
        self.active.load(Ordering::Acquire) && !self.quarantined()
    }

    /// Publication checks revocations as well as connection liveness.
    pub(crate) fn can_publish(&self) -> bool {
        self.active.load(Ordering::Acquire)
            && self.ranks.iter().all(|p| match &p.region {
                RegionRef::Local(r) => !r.is_quarantined(),
                RegionRef::Remote(r) => r.is_live(),
            })
    }

    fn quarantined(&self) -> bool {
        self.ranks
            .iter()
            .any(|p| matches!(&p.region, RegionRef::Local(r) if r.is_quarantined()))
    }
}

/// One immutable view of exactly the regions needed for a batch. A planner
/// can consult it without holding any registration locks or copying rank lists.
#[derive(Default, Clone)]
pub struct TopologyRegistry {
    regions: Arc<BTreeMap<RegionId, Arc<RegionTopology>>>,
    access_lost: Arc<AtomicBool>,
}

impl TopologyRegistry {
    pub(crate) fn has_remote(&self) -> bool {
        self.regions.values().any(|t| {
            t.ranks
                .iter()
                .any(|p| matches!(p.region, RegionRef::Remote(_)))
        })
    }

    pub fn get(&self, id: RegionId) -> Result<&RegionTopology, LayoutError> {
        self.regions
            .get(&id)
            .map(Arc::as_ref)
            .ok_or(LayoutError::Missing(id))
    }

    pub fn is_active(&self) -> bool {
        let active = self.regions.values().all(|t| t.is_active());
        if !active && self.regions.values().any(|t| t.quarantined()) {
            self.access_lost.store(true, Ordering::Release);
        }
        active
    }

    /// An abandoned custom operation cannot attest its last access. Fence
    /// both the local registrations and the workload that granted remote I/O.
    pub(crate) fn quarantine(&self) {
        for topology in self.regions.values() {
            for place in &topology.ranks {
                if let RegionRef::Local(region) = &place.region {
                    region.mark_quarantined();
                }
            }
        }
        self.access_lost.store(true, Ordering::Release);
    }

    pub(crate) fn quarantined_regions(&self) -> impl Iterator<Item = RegionId> + '_ {
        self.regions
            .values()
            .filter(|t| t.active.load(Ordering::Acquire) && t.quarantined())
            .map(|t| t.id)
    }

    pub fn touches(&self, regions: &[RegionId]) -> bool {
        regions.iter().any(|id| self.regions.contains_key(id))
    }
}

/// Registry of physical layouts used by cache loads and migrations.
#[derive(Default)]
pub struct Layouts {
    pub(crate) packings: crate::packing::PackingTable,
    pub(crate) p2p: std::sync::OnceLock<Vec<Vec<bool>>>,
    access_lost: Arc<AtomicBool>,
    regions: RwLock<HashMap<RegionId, Arc<RegionTopology>>>,
    pub(crate) planners: RwLock<HashMap<String, Arc<dyn TransferPlanner>>>,
}

/// An invalid or unavailable physical mapping.
#[derive(Debug, thiserror::Error)]
pub enum LayoutError {
    #[error("no mapping for cache region {0:?}")]
    Missing(RegionId),
    #[error("invalid or inactive topology for cache region {0:?}")]
    InvalidTopology(RegionId),
    #[error("incompatible layouts for {0:?} and {1:?}")]
    Incompatible(RegionId, RegionId),
    #[error("slot {0:?} on rank {1} exceeds its backing region")]
    OutOfBounds(SlotRef, u32),
    #[error("rank {2} does not participate in region {0:?} slot {1}")]
    InactiveRank(RegionId, u32, u32),
    #[error("invalid transfer plan: {0}")]
    InvalidPlan(&'static str),
    #[error("no transfer planner registered for {0}")]
    MissingPlanner(String),
}

/// Why [`Layouts::fence`] could not deactivate a region immediately.
#[derive(Debug)]
pub(crate) enum FenceError {
    /// An active region is still referenced by at least one in-flight transfer.
    Busy(RegionId),
    /// A region is missing or already deactivated.
    Fatal(LayoutError),
}

impl Layouts {
    /// Block new planners while a replacement rebinds the workspace. Each
    /// transfer plan and custom completion holds a strong topology reference.
    pub(crate) fn fence(&self, ids: &[RegionId]) -> Result<Vec<Arc<RegionTopology>>, FenceError> {
        let regions = self.regions.write();
        let mut busy = None;
        for id in ids {
            let topology = regions
                .get(id)
                .ok_or(FenceError::Fatal(LayoutError::Missing(*id)))?;
            if !topology.is_active() {
                return Err(FenceError::Fatal(LayoutError::InvalidTopology(*id)));
            }
            if Arc::strong_count(topology) != 1 && busy.is_none() {
                busy = Some(*id);
            }
        }
        if let Some(id) = busy {
            return Err(FenceError::Busy(id));
        }
        Ok(ids
            .iter()
            .map(|id| {
                let topology = &regions[id];
                topology.active.store(false, Ordering::Release);
                topology.clone()
            })
            .collect())
    }
    pub(crate) fn reopen(&self, items: &[Arc<RegionTopology>]) -> Result<(), LayoutError> {
        let regions = self.regions.write();
        for item in items {
            if !regions.get(&item.id).is_some_and(|t| Arc::ptr_eq(t, item)) {
                return Err(LayoutError::InvalidTopology(item.id));
            }
        }
        for item in items {
            item.active.store(true, Ordering::Release);
        }
        Ok(())
    }
    /// Allocate IDs and publish every rank under the same lock. Leased
    /// regions have no corresponding keel-pages directory entry.
    pub(crate) fn install_leased(&self, entries: Vec<Vec<RankPlace>>) -> Option<Vec<RegionId>> {
        let mut regions = self.regions.write();
        let ids: Vec<_> = (1..=u32::MAX)
            .rev()
            .map(RegionId)
            .filter(|id| !regions.contains_key(id))
            .take(entries.len())
            .collect();
        if ids.len() != entries.len() {
            return None;
        }
        for (&id, places) in ids.iter().zip(entries) {
            regions.insert(id, Arc::new(RegionTopology::new(id, places)));
        }
        Some(ids)
    }
    /// Swap every kind of an extent under the same lock used by transfer snapshots.
    pub(crate) fn replace_extent(
        &self,
        updates: Vec<(RegionId, Vec<RankPlace>)>,
    ) -> Result<(), LayoutError> {
        let mut regions = self.regions.write();
        for (id, _) in &updates {
            if !regions.get(id).is_some_and(|old| old.is_active()) {
                return Err(LayoutError::InvalidTopology(*id));
            }
        }
        for (id, ranks) in updates {
            let old = regions
                .insert(id, Arc::new(RegionTopology::new(id, ranks)))
                .unwrap();
            old.active.store(false, Ordering::Release);
        }
        Ok(())
    }

    /// Registers the physical placement of every rank of a cache region.
    pub fn insert(&self, region: RegionId, ranks: Vec<RankPlace>) {
        let mapping = Arc::new(RegionTopology::new(region, ranks));
        let mut regions = self.regions.write();
        if let Some(previous) = regions.insert(region, mapping) {
            previous.active.store(false, Ordering::Release);
        }
    }

    /// Inserts `ranks` at `preferred` if unused; otherwise picks a free high-range
    /// staging `RegionId` so a background cold-rebuild never overwrites an active
    /// global region belonging to a sibling replica or host pool.
    pub fn insert_non_colliding(&self, preferred: RegionId, ranks: Vec<RankPlace>) -> RegionId {
        let mut regions = self.regions.write();
        let id = if !regions.contains_key(&preferred) {
            preferred
        } else {
            (1..=u32::MAX)
                .rev()
                .map(RegionId)
                .find(|candidate| !regions.contains_key(candidate))
                .expect("layout region ID space exhausted")
        };
        regions.insert(id, Arc::new(RegionTopology::new(id, ranks)));
        id
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, region: RegionId) -> bool {
        self.regions.read().contains_key(&region)
    }

    /// Validate all snapshot identities before publishing any imports. A
    /// planner takes the matching read lock once for its entire snapshot.
    pub(crate) fn publish_imports(
        &self,
        existing: &[Arc<RegionTopology>],
        pending: &[Arc<RegionTopology>],
        replacing: &std::collections::HashMap<RegionId, Arc<RegionTopology>>,
    ) -> bool {
        let mut regions = self.regions.write();
        if existing.iter().any(|item| {
            !regions
                .get(&item.id)
                .is_some_and(|stored| Arc::ptr_eq(stored, item) && stored.can_publish())
        }) || pending.iter().any(|item| {
            if !item.can_publish() {
                return true;
            }
            if let Some(old) = replacing.get(&item.id) {
                return !regions
                    .get(&item.id)
                    .is_some_and(|r| Arc::ptr_eq(old, r) && r.can_replace());
            }
            regions.get(&item.id).is_some_and(|other| {
                !other.can_publish()
                    || other.ranks.len() != item.ranks.len()
                    || other
                        .ranks
                        .iter()
                        .zip(&item.ranks)
                        .any(|(a, b)| !a.same_import(b))
            })
        }) {
            return false;
        }
        for item in pending {
            if let Some(old) = replacing.get(&item.id) {
                old.active.store(false, Ordering::Release);
                regions.insert(item.id, item.clone());
                continue;
            }
            regions.entry(item.id).or_insert_with(|| item.clone());
        }
        true
    }

    /// Inspect the current rank provenance under the registry lock. Local
    /// replacement workspaces may already reuse the same integer IDs.
    pub(crate) fn retire_imports(
        &self,
        ids: Option<&[RegionId]>,
        owner: Option<u32>,
    ) -> Vec<Arc<RegionTopology>> {
        let mut regions = self.regions.write();
        let mut removed = Vec::new();
        let matches = |t: &RegionTopology| {
            t.ranks.iter().any(|rank| {
                rank.origin
                    .is_some_and(|p| owner.is_none_or(|n| p.node == n))
            })
        };
        if let Some(ids) = ids {
            for id in ids {
                if let Entry::Occupied(entry) = regions.entry(*id)
                    && matches(entry.get())
                {
                    entry.get().active.store(false, Ordering::Release);
                    removed.push(entry.remove());
                }
            }
        } else {
            regions.retain(|_, item| {
                if !matches(item) {
                    return true;
                }
                item.active.store(false, Ordering::Release);
                removed.push(item.clone());
                false
            });
        }
        removed
    }

    pub fn remove(&self, region: RegionId) {
        let mut regions = self.regions.write();
        if let Some(previous) = regions.remove(&region) {
            previous.active.store(false, Ordering::Release);
        }
    }

    pub fn topology(&self, region: RegionId) -> Option<Arc<RegionTopology>> {
        self.regions.read().get(&region).cloned()
    }

    pub fn ranks(&self, region: RegionId) -> Option<Vec<RankPlace>> {
        self.topology(region).map(|t| t.ranks.clone())
    }

    /// A lost transport acknowledgement fenced a local registration in
    /// this workload. A new binding cannot clear the old workload's fence.
    pub fn access_lost(&self) -> bool {
        self.access_lost.load(Ordering::Acquire)
    }

    pub(crate) fn mark_access_lost(&self) {
        self.access_lost.store(true, Ordering::Release);
    }

    pub fn has_planner(&self, name: &str) -> bool {
        self.planners.read().contains_key(name)
    }

    pub fn snapshot(
        &self,
        ids: impl IntoIterator<Item = RegionId>,
    ) -> Result<TopologyRegistry, LayoutError> {
        let regions = self.regions.read();
        let mut snapshot = BTreeMap::new();
        for id in ids {
            if let std::collections::btree_map::Entry::Vacant(e) = snapshot.entry(id) {
                let topology = regions.get(&id).ok_or(LayoutError::Missing(id))?;
                if !topology.is_active() {
                    if topology.quarantined() {
                        self.access_lost.store(true, Ordering::Release);
                    }
                    return Err(LayoutError::InvalidTopology(id));
                }
                e.insert(topology.clone());
            }
        }
        Ok(TopologyRegistry {
            regions: Arc::new(snapshot),
            access_lost: self.access_lost.clone(),
        })
    }

    /// Install a named plugin. A route is usable only when both endpoints
    /// advertise this exact name for the requested direction.
    pub fn register_planner(&self, planner: Arc<dyn TransferPlanner>) -> Result<(), LayoutError> {
        let name = planner.name();
        if name.trim().is_empty() || name.len() > 128 || name.trim() != name {
            return Err(LayoutError::InvalidPlan("invalid planner name"));
        }
        let mut planners = self.planners.write();
        let Entry::Vacant(entry) = planners.entry(name.to_owned()) else {
            return Err(LayoutError::InvalidPlan("duplicate planner name"));
        };
        entry.insert(planner);
        Ok(())
    }
}

/// Builds a packed (`SlotMajor`) `Geometry`, per-part `PartPlacement`s, and total byte length
/// for `slots` slots of one rank.
pub fn packed_geometry_with_placements(
    parts: &[PartSpec],
    slot_bytes: u64,
    align: u64,
    slots: u32,
) -> Option<(Geometry, Vec<PartPlacement>, u64)> {
    let align = align.max(1);
    let stride = slot_bytes.checked_next_multiple_of(align)?;
    let total = stride.checked_mul(u64::from(slots))?;
    let mut g_parts = Vec::with_capacity(parts.len());
    let mut placements = Vec::with_capacity(parts.len());
    for p in parts {
        g_parts.push(Part {
            base: p.offset,
            stride,
            len: p.len,
        });
        placements.push(PartPlacement {
            base: p.offset,
            stride,
            len: p.len,
        });
    }
    Some((Geometry::new(g_parts), placements, total.max(1)))
}

/// Builds a packed `Geometry` and total byte length for `slots` slots of one rank.
pub fn packed_geometry(
    parts: &[PartSpec],
    slot_bytes: u64,
    align: u64,
    slots: u32,
) -> Option<(Geometry, u64)> {
    let (geometry, _, total) = packed_geometry_with_placements(parts, slot_bytes, align, slots)?;
    Some((geometry, total))
}

/// Count logical slots in whole physical planes across all rank groups.
pub(crate) fn slot_granularity(strides: impl IntoIterator<Item = (u64, u64, u64)>) -> Option<u32> {
    fn gcd(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }
    let mut step = 1;
    for (stride, g, groups) in strides {
        if stride == 0 || g == 0 || groups == 0 {
            return None;
        }
        let unit = (g / gcd(g, stride)).checked_mul(groups)?;
        step = (step / gcd(step, unit)).checked_mul(unit)?;
    }
    u32::try_from(step).ok()
}
#[test]
fn exact_plane_alignment() {
    assert_eq!(
        slot_granularity([(2176, 2 << 20, 1), (4096, 2 << 20, 1)]),
        Some(16384)
    );
}
/// Builds a planar (`LayerMajor`) `Geometry`, per-part `PartPlacement`s, and total byte length
/// for `slots` slots of one rank. Each part occupies a contiguous slab of `slots` aligned blocks.
pub fn planar_geometry(
    parts: &[PartSpec],
    align: u64,
    slots: u32,
) -> Option<(Geometry, Vec<PartPlacement>, u64)> {
    let align = align.max(1);
    let slots = u64::from(slots);
    let mut cursor = 0u64;
    let mut g_parts = Vec::with_capacity(parts.len());
    let mut placements = Vec::with_capacity(parts.len());
    for p in parts {
        let stride = p.len.checked_next_multiple_of(align)?;
        let slab = stride.checked_mul(slots)?;
        let base = cursor.checked_next_multiple_of(align)?;
        let end = base.checked_add(slab)?;
        cursor = end.checked_next_multiple_of(align)?;
        g_parts.push(Part {
            base,
            stride,
            len: p.len,
        });
        placements.push(PartPlacement {
            base,
            stride,
            len: p.len,
        });
    }
    Some((Geometry::new(g_parts), placements, cursor.max(1)))
}

#[cfg(test)]
mod tests {
    use keel_engine_protocol::{PartPlacement, PartSpec};
    use keel_transport::{
        Batch as TransportBatch, Fabric, FabricConfig, HostOpts, Status, SubmitOpts,
    };

    use super::{Layouts, RankPlace, packed_geometry_with_placements, planar_geometry};
    use crate::{KindId, LogicalAnchor, LogicalCopy, RegionId, SlotRef};

    #[test]
    fn planar_geometry_and_cross_layout_copies() {
        let parts = [
            PartSpec { offset: 0, len: 50 },
            PartSpec {
                offset: 64,
                len: 100,
            },
        ];
        let slots = 4u32;
        let align = 64u64;

        let (planar_g, planar_pl, planar_len) =
            planar_geometry(&parts, align, slots).expect("planar geometry");
        // Part 0: stride = 64, slab = 256, base = 0
        // Part 1: stride = 128, slab = 512, base = 256 -> total = 768
        assert_eq!(
            planar_pl,
            vec![
                PartPlacement {
                    base: 0,
                    stride: 64,
                    len: 50,
                },
                PartPlacement {
                    base: 256,
                    stride: 128,
                    len: 100,
                },
            ]
        );
        assert_eq!(planar_len, 768);
        assert!(planar_g.extent(planar_len, slots).is_ok());

        let (packed_g, packed_pl, packed_len) =
            packed_geometry_with_placements(&parts, 164, align, slots).expect("packed geometry");
        // slot_stride = next_multiple_of(164, 64) = 192
        assert_eq!(
            packed_pl,
            vec![
                PartPlacement {
                    base: 0,
                    stride: 192,
                    len: 50,
                },
                PartPlacement {
                    base: 64,
                    stride: 192,
                    len: 100,
                },
            ]
        );
        assert_eq!(packed_len, 192 * 4);
        assert!(planar_g.compatible(&packed_g));

        // Copy slots 1 and 3 from LayerMajor region into slots 2 and 0 of SlotMajor region.
        let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
        let src_reg = fabric
            .alloc_host(planar_len, HostOpts::default())
            .expect("src host");
        let dst_reg = fabric
            .alloc_host(packed_len, HostOpts::default())
            .expect("dst host");

        // SAFETY: host regions are writable for their full allocated lengths.
        unsafe {
            let src =
                std::slice::from_raw_parts_mut(src_reg.host_ptr().unwrap(), src_reg.len() as usize);
            for slot in 0..slots {
                for (p_idx, pl) in planar_pl.iter().enumerate() {
                    let start = (pl.base + u64::from(slot) * pl.stride) as usize;
                    let fill = ((slot as u8) << 4) | ((p_idx as u8) + 1);
                    src[start..start + pl.len as usize].fill(fill);
                }
            }
        }

        let layouts = Layouts::default();
        let r_src = RegionId(1);
        let r_dst = RegionId(2);
        layouts.insert(r_src, vec![RankPlace::local(0, src_reg, planar_g)]);
        layouts.insert(r_dst, vec![RankPlace::local(0, dst_reg.clone(), packed_g)]);

        let copies = [(1, 2), (3, 0)].map(|(source, target)| LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: source },
            src: SlotRef {
                region: r_src,
                index: source,
                span: None,
            },
            dst: SlotRef {
                region: r_dst,
                index: target,
                span: None,
            },
        });
        let plan = layouts.plan(&copies).expect("build cross-layout copies");
        assert_eq!(plan.fabric_ops().len(), 1);
        let ticket = fabric.submit(
            TransportBatch::new(plan.fabric_ops().to_vec()),
            SubmitOpts::default(),
        );
        let comp = ticket.wait();
        assert_eq!(comp.status, Status::Ok);

        // SAFETY: transfer completed and dst_reg is host-accessible.
        unsafe {
            let dst =
                std::slice::from_raw_parts(dst_reg.host_ptr().unwrap(), dst_reg.len() as usize);
            for &(src_slot, dst_slot) in &[(1u32, 2u32), (3u32, 0u32)] {
                for (p_idx, pl) in packed_pl.iter().enumerate() {
                    let start = (pl.base + u64::from(dst_slot) * pl.stride) as usize;
                    let expected = ((src_slot as u8) << 4) | ((p_idx as u8) + 1);
                    assert!(
                        dst[start..start + pl.len as usize]
                            .iter()
                            .all(|&b| b == expected)
                    );
                }
            }
        }
    }
}
