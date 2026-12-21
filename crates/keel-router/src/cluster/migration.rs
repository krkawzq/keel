//! Only the topology codec can deserialize a cluster. The resulting shadow
//! needs index validation and route reconstruction before it can be used.
use super::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cell::Cell;
use std::time::Duration;

#[derive(Serialize, Deserialize)]
#[serde(remote = "ClusterState")]
pub(crate) struct Membership {
    next_node: u32,
    next_replica: u32,
    nodes: BTreeMap<NodeId, NodeState>,
    // Multiple endpoints may share a peer or process. Preserve which
    // registration won the single-owner lookup, independently of node order.
    peer_to_node: HashMap<Peer, NodeId>,
    proc_to_node: HashMap<ProcName, NodeId>,
    preprocess: BTreeMap<NodeId, PreprocessWorkerState>,
    replicas: BTreeMap<ReplicaId, ReplicaState>,
    decode_tiers: BTreeMap<TierId, Vec<ReplicaId>>,
    host_pools: BTreeMap<PoolId, HostPoolState>,
    staging_pools: HashMap<(NodeId, CacheDomain), NodeStagingPool>,
    regions: HashMap<RegionId, RegionMeta>,
    #[serde(skip)]
    replica_by_region: HashMap<RegionId, ReplicaId>,
    #[serde(skip)]
    routes: routing::Routes,
    frozen: HashSet<NodeId>,
    awaiting_online: HashSet<ReplicaId>,
}

// Serde callbacks run synchronously on the owner thread. Nested callbacks
// share the cut's origin and restore the outer scope even on unwinding.
thread_local! {
    static ORIGIN: Cell<Option<Instant>> = const { Cell::new(None) };
}

pub(crate) fn at_cut<T>(now: Instant, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<Instant>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ORIGIN.set(self.0);
        }
    }
    let _reset = Reset(ORIGIN.replace(Some(now)));
    f()
}

#[derive(Serialize, Deserialize)]
struct Offset(bool, Duration);

impl Offset {
    fn encode(at: Instant) -> Result<Self, &'static str> {
        let base = ORIGIN.get().ok_or("missing topology clock")?;
        Ok(Self(
            at >= base,
            if at >= base { at - base } else { base - at },
        ))
    }

    fn decode(self) -> Result<Instant, &'static str> {
        let base = ORIGIN.get().ok_or("missing topology clock")?;
        if self.0 {
            base.checked_add(self.1)
        } else {
            base.checked_sub(self.1)
        }
        .ok_or("topology clock overflow")
    }
}

pub(crate) mod clock {
    use super::*;
    pub(crate) fn serialize<S: Serializer>(time: &Instant, s: S) -> Result<S::Ok, S::Error> {
        Offset::encode(*time)
            .map_err(serde::ser::Error::custom)?
            .serialize(s)
    }
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Instant, D::Error> {
        Offset::deserialize(d)?
            .decode()
            .map_err(serde::de::Error::custom)
    }
}

pub(crate) mod optional {
    use super::*;
    pub(crate) fn serialize<S: Serializer>(
        time: &Option<Instant>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        time.map(Offset::encode)
            .transpose()
            .map_err(serde::ser::Error::custom)?
            .serialize(s)
    }
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<Instant>, D::Error> {
        Option::<Offset>::deserialize(d)?
            .map(Offset::decode)
            .transpose()
            .map_err(serde::de::Error::custom)
    }
}

impl ClusterState {
    pub(crate) fn migration_staging_grant(&self, grant: &StagingGrant) -> bool {
        let Some(pool) = self
            .staging_pools
            .get(&(grant.node_id, grant.domain.clone()))
        else {
            return false;
        };
        let matches = |regions: &[(KindId, RegionId)], slots: &[(KindId, SlotRef)]| {
            // Staging retains only the ordered subset copied for this handoff.
            let mut remaining = regions.iter();
            slots.iter().all(|(kind, slot)| {
                remaining.any(|entry| entry == &(*kind, slot.region))
                    && slot.index == grant.slot_index
                    && slot
                        .span
                        .is_none_or(|s| s.generation == 0 && s.len <= s.capacity)
            })
        };
        pool.every_regions
            .iter()
            .chain(&pool.handoff_regions)
            .all(|(_, id)| self.region(*id).is_some_and(|r| grant.slot_index < r.slots))
            && matches(&pool.every_regions, &grant.tail_slots)
            && matches(&pool.handoff_regions, &grant.state_slots)
    }

    pub(crate) fn validate_staging_owners(
        &self,
        occupied: &HashMap<(NodeId, CacheDomain), HashSet<u32>>,
    ) -> Result<(), String> {
        for (key, pool) in &self.staging_pools {
            let used = occupied.get(key);
            let count = used.map_or(0, HashSet::len) + pool.free_indices.len();
            if used.is_some_and(|set| pool.free_indices.iter().any(|i| set.contains(i)))
                || pool
                    .every_regions
                    .iter()
                    .chain(&pool.handoff_regions)
                    .any(|(_, id)| self.region(*id).is_none_or(|r| r.slots as usize != count))
            {
                return Err("handoff grants conflict with staging inventory".into());
            }
        }
        Ok(())
    }

    pub(crate) fn restore_topology(&mut self) -> Result<(), String> {
        if self.next_node == 0
            || self.next_replica == 0
            || self
                .peer_to_node
                .iter()
                .any(|(&p, id)| self.nodes.get(id).and_then(|n| n.peer) != Some(p))
            || self
                .proc_to_node
                .iter()
                .any(|(p, id)| self.nodes.get(id).map(|n| &n.proc_name) != Some(p))
            || self
                .preprocess
                .iter()
                .any(|(&id, w)| w.node_id != id || !self.nodes.contains_key(&id))
            || self.frozen.iter().any(|id| !self.nodes.contains_key(id))
            || self
                .awaiting_online
                .iter()
                .any(|id| !self.replicas.contains_key(id))
        {
            return Err("invalid topology index or allocator".into());
        }
        let mut registered_replicas = HashSet::new();
        let mut registered_regions = HashSet::new();
        for (&id, node) in &self.nodes {
            if id != node.id
                || id.0 == 0
                || id.0 >= self.next_node
                || node.control_addr.map(|a| a.peer) != node.peer
                || node.replica_ids.iter().any(|rid| {
                    !registered_replicas.insert(*rid)
                        || self.replicas.get(rid).is_none_or(|r| r.node_id != id)
                })
                || node.region_ids.iter().any(|rid| {
                    !registered_regions.insert(*rid)
                        || self.regions.get(rid).is_none_or(|r| r.node != id)
                })
                || node
                    .host_pool_ids
                    .iter()
                    .any(|pool| !self.host_pools.contains_key(pool))
            {
                return Err(format!("invalid topology for node {id:?}"));
            }
        }
        let mut decoders = HashSet::new();
        for (tier, ids) in &self.decode_tiers {
            for id in ids {
                let r = self.replicas.get(id).ok_or("unknown decoder")?;
                if !decoders.insert(*id)
                    || !r.role.can_decode()
                    || r.tier.clone().unwrap_or_default() != *tier
                {
                    return Err("inconsistent decode tier".into());
                }
            }
        }
        for (&id, r) in &self.replicas {
            if id != r.id
                || id.0 == 0
                || id.0 >= self.next_replica
                || !registered_replicas.contains(&id)
                || decoders.contains(&id) != r.role.can_decode()
            {
                return Err(format!("invalid replica identity {id:?}"));
            }
            r.capabilities.validate().map_err(|e| e.to_string())?;
            r.parallelism.validate()?;
            if CacheDomain::from_capabilities(&r.capabilities) != r.domain {
                return Err("replica cache domain mismatch".into());
            }
            for &rid in &r.workspace_regions {
                let region = self.regions.get(&rid).ok_or("missing workspace region")?;
                if region.node != r.node_id
                    || region.tier != CacheTier::GpuWorkspace
                    || usize::from(region.kind.0) >= r.capabilities.kv_kinds.len()
                    || self.replica_by_region.insert(rid, id).is_some()
                {
                    return Err("inconsistent workspace region".into());
                }
            }
        }
        for (&rid, region) in &self.regions {
            let caps = self
                .replica_by_region
                .get(&rid)
                .map(|id| &self.replicas[id].capabilities);
            if region.region != rid
                || (region.tier == CacheTier::GpuWorkspace) != caps.is_some()
                || !registered_regions.contains(&rid)
                || region.exports.iter().any(|e| {
                    e.region != rid || e.kind != region.kind || !self.nodes.contains_key(&e.node)
                })
            {
                return Err("invalid region ownership".into());
            }
            self.routes.insert(region, caps);
        }
        for (id, pool) in &self.host_pools {
            if pool.pool_id != *id
                || !self.nodes.contains_key(&pool.node_id)
                || pool.regions.iter().any(|(kind, id)| {
                    self.regions
                        .get(id)
                        .is_none_or(|r| r.kind != *kind || r.tier != pool.tier)
                })
            {
                return Err("invalid host pool".into());
            }
        }
        for ((id, _), pool) in &self.staging_pools {
            let mut free = HashSet::new();
            if !self.nodes.contains_key(id) || pool.free_indices.iter().any(|i| !free.insert(i)) {
                return Err("invalid staging free list".into());
            }
            let max = pool.free_indices.iter().max();
            for (kind, rid) in pool.every_regions.iter().chain(&pool.handoff_regions) {
                let r = self.regions.get(rid).ok_or("missing staging region")?;
                if r.node != *id || r.kind != *kind || max.is_some_and(|&i| i >= r.slots) {
                    return Err("invalid staging slot or owner".into());
                }
            }
        }
        Ok(())
    }

    /// The entire mapping has been checked against live Link sessions.
    pub(crate) fn rebind_topology(&mut self, remap: &HashMap<Addr, Addr>) {
        for node in self.nodes.values_mut() {
            if let Some(addr) = &mut node.control_addr {
                *addr = remap[addr];
                node.peer = Some(addr.peer);
            }
        }
        self.peer_to_node = self
            .peer_to_node
            .values()
            .map(|&id| (self.nodes[&id].peer.unwrap(), id))
            .collect();
    }
}
