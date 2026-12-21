//! Node-side remote region catalog bridging `keel-transport::Fabric` peer imports
//! and `Layouts` physical addressing.

use std::collections::{BTreeMap, HashMap};
use std::str::FromStr;
use std::sync::{Arc, Weak};
use std::time::Instant;

use keel_pages::{Geometry, Part};
use keel_transport::{Fabric, Peer, PeerAddr, RegionDesc, RegionRef};
use parking_lot::Mutex;

use crate::{Layouts, RankPlace, RegionId, RegionTopology};

/// Wire-agnostic description of one rank of a remote KV region to import into `Layouts`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RemoteRegionSpec {
    #[serde(default)]
    pub mapping_generation: u64,
    pub region: RegionId,
    pub node_id: u32,
    pub incarnation: u64,
    pub generation: u32,
    pub rank: u32,
    pub parts: Vec<Part>,
    /// Encoded ShardingSpec, shared by every rank of this region.
    pub sharding: Vec<u8>,
    /// Serialized `keel_transport::RegionDesc::to_bytes()`.
    pub transport_desc: Vec<u8>,
}

/// Failure connecting to a peer fabric, exporting, or importing remote KV regions.
#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("missing transport peer address for node {0}")]
    MissingPeerAddr(u32),
    #[error("local region {0:?} is not registered in Layouts")]
    UnknownLocalRegion(RegionId),
    #[error("region {0:?} rank {1} is already remote and cannot be exported locally")]
    NotLocalRegion(RegionId, u32),
    #[error("remote mappings changed during import")]
    Invalidated,
    #[error("inconsistent mapping, invalid layout or duplicate rank for region {0:?}")]
    InvalidRegion(RegionId),
    #[error(transparent)]
    Transport(#[from] keel_transport::Error),
}

/// Node Master catalog caching connected peer `Fabric`s and lazily imported remote KV regions.
pub struct RegionCatalog {
    fabric: Arc<Fabric>,
    layouts: Arc<Layouts>,
    state: Mutex<CatalogState>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct RankOrigin {
    #[serde(default)]
    pub mapping_generation: u64,
    pub node: u32,
    incarnation: u64,
    generation: u32,
    member: bool,
}

impl RemoteRegionSpec {
    fn matches(&self, rank: &RankPlace) -> bool {
        rank.rank == self.rank
            && rank.origin == Some(self.origin(false))
            && rank.geometry.parts() == self.parts
            && rank.sharding.as_ref() == self.sharding
            && matches!(&rank.region, RegionRef::Remote(r) if r.desc().to_bytes() == self.transport_desc)
    }

    fn origin(&self, member: bool) -> RankOrigin {
        RankOrigin {
            node: self.node_id,
            mapping_generation: self.mapping_generation,
            incarnation: self.incarnation,
            generation: self.generation,
            member,
        }
    }
}

/// A replacement must account for every lost rank. An announcement containing
/// only survivors cannot silently narrow an ungrouped layout after invalidation.
#[derive(Default)]
struct RetiredRanks {
    versions: HashMap<(u32, u32), (u64, u32, u64)>,
}

impl RetiredRanks {
    fn permits(&self, ranks: &[&RemoteRegionSpec], local: &[RankPlace]) -> bool {
        self.versions.iter().all(|(&(rank, node), &version)| {
            match ranks.binary_search_by_key(&rank, |s| s.rank) {
                Ok(i) => {
                    node != ranks[i].node_id
                        || version
                            < (
                                ranks[i].incarnation,
                                ranks[i].generation,
                                ranks[i].mapping_generation,
                            )
                }
                Err(_) => local.iter().any(|p| p.rank == rank),
            }
        })
    }
}

/// A prepare owns its dependency set through publication. Keeping only weak
/// references lets failed or abandoned I/O drop its dependencies immediately,
/// without a tombstone for every region ever announced.
struct ImportDependencies {
    regions: Vec<RegionId>,
    owners: HashMap<u32, (u64, u32)>,
}

#[derive(Default)]
struct CatalogState {
    peers: HashMap<u32, ((u64, u32), Peer)>,
    preparing: Vec<Weak<ImportDependencies>>,
    departed: HashMap<u32, (u64, u32)>,
    retired: HashMap<RegionId, RetiredRanks>,
}

impl RegionCatalog {
    pub fn new(fabric: Arc<Fabric>, layouts: Arc<Layouts>) -> Self {
        layouts.p2p.get_or_init(|| {
            fabric
                .capabilities()
                .cuda
                .map(|caps| caps.p2p)
                .unwrap_or_default()
        });
        Self {
            fabric,
            layouts,
            state: Mutex::new(CatalogState::default()),
        }
    }

    pub fn fabric(&self) -> &Arc<Fabric> {
        &self.fabric
    }

    pub fn layouts(&self) -> &Arc<Layouts> {
        &self.layouts
    }

    /// Exports every rank of a local region already registered in `Layouts` so it can be sent
    /// to `keel-router` and lazily imported by peer nodes.
    pub fn export_local_region(
        &self,
        node_id: u32,
        region: RegionId,
    ) -> Result<Vec<RemoteRegionSpec>, CatalogError> {
        self.export_versioned(node_id, region, 1, 1)
    }

    /// Publish the original member identity alongside each transport handle.
    /// A cached peer mapping is never authority to re-export that peer.
    pub fn export_versioned(
        &self,
        node_id: u32,
        region: RegionId,
        incarnation: u64,
        generation: u32,
    ) -> Result<Vec<RemoteRegionSpec>, CatalogError> {
        if incarnation == 0 || generation == 0 {
            return Err(CatalogError::InvalidRegion(region));
        }
        let mapping = self
            .layouts
            .topology(region)
            .ok_or(CatalogError::UnknownLocalRegion(region))?;
        let mut out = Vec::with_capacity(mapping.ranks.len());
        for rp in &mapping.ranks {
            let (node_id, incarnation, generation, transport_desc) = match (&rp.region, rp.origin) {
                (RegionRef::Local(r), None) => (
                    node_id,
                    incarnation,
                    generation,
                    self.fabric.export(r)?.to_bytes(),
                ),
                (RegionRef::Remote(r), Some(origin)) if origin.member => (
                    origin.node,
                    origin.incarnation,
                    origin.generation,
                    r.desc().to_bytes(),
                ),
                _ => return Err(CatalogError::NotLocalRegion(region, rp.rank)),
            };
            out.push(RemoteRegionSpec {
                mapping_generation: rp.origin.map_or(0, |o| o.mapping_generation),
                region,
                node_id,
                incarnation,
                generation,
                rank: rp.rank,
                parts: rp.geometry.parts().to_vec(),
                sharding: rp.sharding.to_vec(),
                transport_desc,
            });
        }
        if !mapping.is_active() {
            return Err(CatalogError::Invalidated);
        }
        Ok(out)
    }

    /// Bind the local and remote shards of a new logical region in one
    /// transaction. The adapter supplies global rank IDs, matching layouts
    /// and authenticated member descriptors for the active execution group.
    /// The input region IDs are physical owner-local IDs. Peers subsequently
    /// import the combined mapping under the coordinator's logical ID.
    pub fn bind_member_region(
        &self,
        region: RegionId,
        local: Vec<RankPlace>,
        peer_addrs: &[(u32, String)],
        specs: &[RemoteRegionSpec],
    ) -> Result<(), CatalogError> {
        if specs.is_empty()
            || local
                .iter()
                .any(|p| !matches!(p.region, RegionRef::Local(_)) || p.origin.is_some())
        {
            return Err(CatalogError::InvalidRegion(region));
        }
        self.prepare(peer_addrs, specs, Some((region, local)), None, &|| false)?(self)
    }

    /// Each announcement describes all ranks of each included region. Repeat
    /// announcements must agree with the current owner, version and geometry.
    pub fn ensure_imported(
        &self,
        peer_addrs: &[(u32, String)],
        specs: &[RemoteRegionSpec],
    ) -> Result<(), CatalogError> {
        if specs.is_empty() {
            return Ok(());
        }
        self.prepare(peer_addrs, specs, None, None, &|| false)?(self)
    }

    /// Perform blocking peer setup and resolution without publishing to Layouts.
    /// The owner runs the returned commit on its event loop, or drops it if
    /// the session ended. Retirement is checked again at publication.
    pub fn prepare_import(
        self: &Arc<Self>,
        peer_addrs: &[(u32, String)],
        specs: &[RemoteRegionSpec],
    ) -> Result<impl FnOnce() -> Result<(), CatalogError> + Send + use<>, CatalogError> {
        let publish = self.prepare(peer_addrs, specs, None, None, &|| false)?;
        let catalog = self.clone();
        Ok(move || publish(&catalog))
    }

    /// Share one absolute I/O budget across all peers and ranks. Cancellation
    /// stops subsequent requests. The caller retains control of publication.
    pub fn prepare_import_until(
        self: &Arc<Self>,
        peer_addrs: &[(u32, String)],
        specs: &[RemoteRegionSpec],
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<impl FnOnce() -> Result<(), CatalogError> + Send + use<>, CatalogError> {
        let publish = self.prepare(peer_addrs, specs, None, Some(deadline), cancelled)?;
        let catalog = self.clone();
        Ok(move || publish(&catalog))
    }

    fn prepare(
        &self,
        peer_addrs: &[(u32, String)],
        specs: &[RemoteRegionSpec],
        mut binding: Option<(RegionId, Vec<RankPlace>)>,
        deadline: Option<Instant>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<impl FnOnce(&Self) -> Result<(), CatalogError> + Send + use<>, CatalogError> {
        let remaining = || {
            if cancelled() {
                return Err(CatalogError::Invalidated);
            }
            let limit = self.fabric.control_timeout();
            let budget = deadline.map_or(limit, |d| {
                d.saturating_duration_since(Instant::now()).min(limit)
            });
            if budget.is_zero() {
                return Err(keel_transport::Error::TimedOut.into());
            }
            Ok(budget)
        };
        remaining()?;
        let member = binding.is_some();
        let mut by_region: BTreeMap<RegionId, Vec<&RemoteRegionSpec>> = BTreeMap::new();
        for s in specs {
            let id = binding.as_ref().map_or(s.region, |(id, _)| *id);
            by_region.entry(id).or_default().push(s);
        }
        let mut peers = HashMap::new();
        let mut redial = HashMap::new();
        let mut existing = Vec::new();
        let mut replacing = HashMap::new();
        let deps = Arc::new(ImportDependencies {
            regions: by_region.keys().copied().collect(),
            owners: specs
                .iter()
                .map(|s| (s.node_id, (s.incarnation, s.generation)))
                .collect(),
        });
        // Never hold the catalog lock across peer connection or transport I/O.
        {
            let mut state = self.state.lock();
            for (&id, ranks) in &mut by_region {
                ranks.sort_unstable_by_key(|s| s.rank);
                let current = self.layouts.topology(id);
                if (member && current.is_some()) || ranks.windows(2).any(|p| p[0].rank == p[1].rank)
                {
                    return Err(CatalogError::InvalidRegion(id));
                }
                if let Some(retired) = state.retired.get(&id)
                    && !retired.permits(ranks, binding.as_ref().map_or(&[], |(_, r)| r.as_slice()))
                {
                    return Err(CatalogError::Invalidated);
                }
                for spec in ranks.iter() {
                    if spec.node_id == 0
                        || spec.incarnation == 0
                        || spec.generation == 0
                        || state
                            .departed
                            .get(&spec.node_id)
                            .is_some_and(|old| (spec.incarnation, spec.generation) <= *old)
                    {
                        return Err(CatalogError::Invalidated);
                    }
                    if let Some((version, peer)) = state.peers.get(&spec.node_id) {
                        if *version != (spec.incarnation, spec.generation) {
                            return Err(CatalogError::Invalidated);
                        }
                        if peer.is_connected() {
                            peers
                                .entry(spec.node_id)
                                .or_insert_with(|| (*version, peer.clone()));
                        } else {
                            redial
                                .entry(spec.node_id)
                                .or_insert_with(|| peer.addr().clone());
                        }
                    }
                }
                if let Some(mapping) = current {
                    if !mapping.can_replace() {
                        return Err(CatalogError::Invalidated);
                    }
                    if mapping.ranks.len() == ranks.len()
                        && mapping.ranks.iter().zip(ranks.iter()).all(|(r, s)| {
                            let mut next = s.origin(false);
                            let Some(old) = r.origin else { return false };
                            let advanced = next.mapping_generation > old.mapping_generation;
                            next.mapping_generation = old.mapping_generation;
                            advanced
                                && next == old
                                && r.rank == s.rank
                                && r.geometry.parts() == s.parts
                                && r.sharding.as_ref() == s.sharding
                        })
                    {
                        replacing.insert(id, mapping);
                        continue;
                    }
                    if mapping.ranks.len() != ranks.len()
                        || mapping
                            .ranks
                            .iter()
                            .zip(ranks.iter())
                            .any(|(r, s)| !s.matches(r))
                    {
                        return Err(CatalogError::InvalidRegion(id));
                    }
                    if mapping.can_publish() {
                        existing.push(mapping);
                        ranks.clear();
                    } else {
                        // Keep the old identity visible for compare-and-swap.
                        // Retirement would fence this still-current generation.
                        replacing.insert(id, mapping);
                    }
                }
            }
            state.preparing.retain(|w| w.strong_count() != 0);
            state.preparing.push(Arc::downgrade(&deps));
        }
        let mut pending = Vec::with_capacity(by_region.len() - existing.len());
        for (id, ranks) in by_region {
            if ranks.is_empty() {
                continue;
            }
            let mut places = binding
                .take()
                .map_or_else(|| Vec::with_capacity(ranks.len()), |(_, local)| local);
            for spec in ranks {
                let (version, peer) = match peers.entry(spec.node_id) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let addr = peer_addrs
                            .iter()
                            .find(|(node, _)| *node == spec.node_id)
                            .map(|(_, addr)| PeerAddr::from_str(addr))
                            .transpose()?
                            .or_else(|| redial.remove(&spec.node_id))
                            .ok_or(CatalogError::MissingPeerAddr(spec.node_id))?;
                        entry.insert((
                            (spec.incarnation, spec.generation),
                            self.fabric.connect_timeout(&addr, remaining()?)?,
                        ))
                    }
                };
                // A loopback-only announcement must never resolve against a
                // cached socket. Its caller can be an event loop.
                if *version != (spec.incarnation, spec.generation)
                    || (!matches!(peer.addr(), PeerAddr::Loopback(_))
                        && peer_addrs
                            .iter()
                            .any(|(n, a)| *n == spec.node_id && a.starts_with("loopback:")))
                {
                    return Err(CatalogError::Invalidated);
                }
                let desc = RegionDesc::from_bytes(&spec.transport_desc)?;
                let remote = self.fabric.import_timeout(peer, &desc, remaining()?)?;
                let mut place =
                    RankPlace::remote(spec.rank, remote, Geometry::new(spec.parts.clone()))
                        .with_sharding(spec.sharding.clone());
                place.origin = Some(spec.origin(member));
                places.push(place);
            }
            let topology = Arc::new(RegionTopology::new(id, places));
            if topology.sharding().is_err()
                || !topology.is_active()
                || topology.ranks.iter().any(|r| {
                    r.geometry.parts().is_empty()
                        || r.geometry.parts().iter().any(|part| part.len == 0)
                        || r.geometry.extent(r.backing_bytes(), 1).is_err()
                })
            {
                return Err(CatalogError::InvalidRegion(id));
            }
            pending.push(topology);
        }

        remaining()?;
        Ok(move |catalog: &Self| {
            let mut state = catalog.state.lock();
            let token = Arc::downgrade(&deps);
            let Some(index) = state.preparing.iter().position(|w| w.ptr_eq(&token)) else {
                return Err(CatalogError::Invalidated);
            };
            state.preparing.swap_remove(index);
            if peers.iter().any(|(node, (inc, peer))| {
                !peer.is_connected()
                    || state.peers.get(node).is_some_and(|(other, cached)| {
                        inc != other || (cached.is_connected() && cached.addr() != peer.addr())
                    })
            }) || !catalog
                .layouts
                .publish_imports(&existing, &pending, &replacing)
            {
                return Err(CatalogError::Invalidated);
            }
            for (id, peer) in peers {
                state
                    .peers
                    .entry(id)
                    .and_modify(|cached| {
                        if !cached.1.is_connected() {
                            *cached = peer.clone();
                        }
                    })
                    .or_insert(peer);
            }
            Ok(())
        })
    }

    /// Retire only imported mappings. A local rebind may already own the ID.
    pub fn remove_regions(&self, regions: &[RegionId]) {
        if !regions.is_empty() {
            self.retire(Some(regions), None, None);
        }
    }

    /// Retire the current transport binding. A managed stop can retain the
    /// process and assign it a new workload on a different Fabric.
    pub fn remove_peer(&self, node_id: u32) {
        self.retire(None, Some(node_id), None);
    }

    /// The departure can arrive before the first descriptor, or after a
    /// replacement has already established a newer connection.
    pub fn retire_workload(&self, node_id: u32, incarnation: u64, generation: u32) {
        self.retire(None, Some(node_id), Some((incarnation, generation)));
    }

    fn retire(&self, ids: Option<&[RegionId]>, owner: Option<u32>, through: Option<(u64, u32)>) {
        let mut state = self.state.lock();
        if let Some(node) = owner {
            let current = state.peers.get(&node).map(|p| p.0);
            if let Some(version) = through.or(current) {
                let last = state.departed.entry(node).or_default();
                *last = (*last).max(version);
                if current.is_some_and(|v| v > version) {
                    return;
                }
            }
        }
        let peer = owner.and_then(|node| state.peers.remove(&node));
        let retired = self.layouts.retire_imports(ids, owner);
        // Explicit removals also fence first imports whose physical mapping
        // has not yet been installed. A departed member retires its entire
        // logical layout, including concurrent prepares of that region ID.
        state.preparing.retain(|watch| {
            let Some(deps) = watch.upgrade() else {
                return false;
            };
            let touches = |id: &RegionId| deps.regions.binary_search(id).is_ok();
            if let Some(ids) = ids {
                return !ids.iter().any(touches);
            }
            let affected = owner
                .and_then(|node| deps.owners.get(&node))
                .is_some_and(|v| through.is_none_or(|limit| *v <= limit));
            !affected && !retired.iter().any(|mapping| touches(&mapping.id))
        });
        for mapping in &retired {
            for rank in &mapping.ranks {
                if let Some(origin) = rank.origin
                    && owner.is_none_or(|n| n == origin.node)
                {
                    let prior = state
                        .retired
                        .entry(mapping.id)
                        .or_default()
                        .versions
                        .entry((rank.rank, origin.node))
                        .or_default();
                    *prior = (*prior).max((
                        origin.incarnation,
                        origin.generation,
                        origin.mapping_generation,
                    ));
                }
            }
        }
        drop(state);
        drop(peer);
        drop(retired);
    }

    pub fn is_imported(&self, region: RegionId) -> bool {
        self.layouts
            .topology(region)
            .is_some_and(|t| t.ranks.iter().any(|r| r.origin.is_some()) && t.can_publish())
    }
}
