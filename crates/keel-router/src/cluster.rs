//! Cluster-wide inventory of nodes, pooled preprocess workers, shared Prefill pool,
//! tier-grouped Decode replicas, and pooled Host KV regions.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use keel_engine_protocol::{Capabilities, Coverage, KindId};
use keel_link::{Addr, Peer, ProcName};

pub(crate) mod migration;
mod routing;
pub(crate) use routing::{RouteMatrix, validate_exports, validate_persistent_exports};

use crate::ids::{
    CacheDomain, CacheTier, HardwareInventory, IncarnationId, NodeAssignment, NodeId,
    NodeLifecycle, PoolId, RegionExport, RegionId, ReplicaId, ReplicaRole, SlotRef, StorageScope,
    TierId,
};
use crate::wire::{
    NodeHeartbeatMsg, PreprocessLoadReport, PreprocessWorkerInfo, ReplicaHealthState,
    ReplicaLoadReport,
};

/// Result of applying an inbound `NodeHeartbeatMsg` against authoritative cluster state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeartbeatOutcome {
    Accepted,
    IgnoredStopped,
    IgnoredGeneration,
    Fence { reason: String },
}

/// Allocated slot index in a node's non-LRU `HostHandoffStaging` pool.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StagingGrant {
    pub node_id: NodeId,
    pub domain: CacheDomain,
    pub slot_index: u32,
    pub tail_slots: Vec<(KindId, SlotRef)>,
    pub state_slots: Vec<(KindId, SlotRef)>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct NodeStagingPool {
    free_indices: VecDeque<u32>,
    every_regions: Vec<(KindId, RegionId)>,
    handoff_regions: Vec<(KindId, RegionId)>,
}

/// Metadata describing one registered physical KV region in the cluster.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RegionMeta {
    pub region: RegionId,
    pub node: NodeId,
    pub kind: KindId,
    pub slots: u32,
    pub tier: CacheTier,
    pub scope: StorageScope,
    pub draining: bool,
    pub exports: Vec<RegionExport>,
}

/// Router-side advisory work. A worker report supersedes all estimates
/// for its own registration, without requiring per-request completion RPCs.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PreprocessDispatch {
    #[serde(with = "migration::clock")]
    pub(crate) reported: Instant,
    #[serde(with = "migration::optional")]
    pub(crate) last_pick: Option<Instant>,
    #[serde(with = "migration::clock")]
    window: Instant,
    units: u64,
}

impl Default for PreprocessDispatch {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            reported: now,
            last_pick: None,
            window: now,
            units: 0,
        }
    }
}

impl PreprocessDispatch {
    fn report(&mut self, now: Instant) {
        self.reported = now;
        self.window = now;
        self.units = 0;
    }

    pub(crate) fn stale(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.reported) >= std::time::Duration::from_secs(2)
    }

    pub(crate) fn pending(&self, now: Instant) -> u64 {
        if now.saturating_duration_since(self.window) < std::time::Duration::from_millis(250) {
            self.units
        } else {
            0
        }
    }

    pub(crate) fn charge(&mut self, now: Instant, units: u64) {
        if self.pending(now) == 0 {
            self.window = now;
            self.units = 0;
        }
        self.units = self.units.saturating_add(units);
        self.last_pick = Some(now);
    }
}

/// Live state of a Host-side pooled preprocess worker.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PreprocessWorkerState {
    pub node_id: NodeId,
    pub proc_name: ProcName,
    pub ep_name: String,
    pub models: Vec<String>,
    pub cpu_cores: u32,
    pub stash_capacity_bytes: u64,
    pub load: PreprocessLoadReport,
    pub dispatch: PreprocessDispatch,
    pub healthy: bool,
    pub draining: bool,
}

impl PreprocessWorkerState {
    pub fn supports_model(&self, model: Option<&str>) -> bool {
        let Some(m) = model else {
            return true;
        };
        self.models.is_empty() || self.models.iter().any(|x| x == m)
    }

    pub fn stash_free_bytes(&self) -> u64 {
        self.stash_capacity_bytes
            .saturating_sub(self.load.stash_used_bytes)
    }
}

/// One outstanding reservation, corrected only by the worker that owns this lease.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct PrefillWork {
    pub service_age: Option<keel_scheduling::turns::ServiceAge>,
    pub group: Option<keel_scheduling::GroupBudget>,
    pub cost: Option<keel_scheduling::PrefillCost>,
    pub prompt: u32,
    pub remaining: u32,
    pub submitted: u32,
    pub loading: bool,
    pub gather_pages: u32,
    pub local_gather: bool,
}

impl PrefillWork {
    pub fn new(prompt: u32, remaining: u32) -> Self {
        Self {
            prompt,
            service_age: None,
            group: None,
            cost: None,
            remaining: remaining.min(prompt),
            submitted: 0,
            loading: false,
            gather_pages: 0,
            local_gather: false,
        }
    }

    fn update(&mut self, sample: &crate::wire::PrefillProgress) {
        // A failed optional restore can rewind the cursor. A newer snapshot
        // may therefore increase the remaining work on a live lease.
        if sample.remaining <= self.prompt && sample.submitted <= sample.remaining {
            self.remaining = sample.remaining;
            self.submitted = sample.submitted;
            self.loading = sample.loading;
            self.service_age = sample
                .service_age
                .filter(|_| !sample.loading && sample.submitted == 0 && sample.remaining > 0);
        }
    }
}

/// Live state of one registered Prefill or Decode replica.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReplicaState {
    /// Execution dimensions for calibration, independent of per-kind KV placement.
    pub parallelism: crate::Parallelism,
    /// Shared with the live endpoint. Local embedded drivers can supply capabilities alone.
    pub registration: Option<Arc<keel_engine_protocol::Registration>>,
    /// Placement label resolved at registration. Mixed or unknown inventories
    /// carry no implicit device identity.
    pub device: Option<String>,
    pub role_generation: u64,
    pub pending_role: Option<ReplicaRole>,
    pub id: ReplicaId,
    pub node_id: NodeId,
    pub proc_name: ProcName,
    pub ep_name: String,
    pub role: ReplicaRole,
    pub tier: Option<TierId>,
    pub domain: CacheDomain,
    pub capabilities: Capabilities,
    pub workspace_pool: PoolId,
    pub workspace_regions: Vec<RegionId>,
    pub load: ReplicaLoadReport,
    /// Router-side in-flight sequence reservations not yet reflected in `load.active_seqs`.
    pub reserved_seqs: u32,
    /// Router-side in-flight KV token reservations (e.g. `TransferringToD`) awaiting heartbeat calibration.
    pub reserved_kv_tokens: u64,
    /// Only live producer leases count towards placement, including local hybrid work.
    pub prefill_work: HashMap<crate::LeaseId, PrefillWork>,
    /// Available `Coverage::Handoff` private slots (`u32::MAX` when no handoff kind exists).
    pub free_handoff_slots: u32,
    pub healthy: bool,
    pub draining: bool,
    /// Authoritative drain flag owned by Router; never cleared by node heartbeats.
    pub admin_draining: bool,
    /// Monotonic epoch incremented on each single-replica recovery & Master reattach.
    pub replica_epoch: u64,
    /// Authoritative single-replica health / self-healing state.
    pub health_state: ReplicaHealthState,
}

impl ReplicaState {
    /// Static eligibility only. Admission checks live roles, health, pressure,
    /// request features and transfer grants against the current generation.
    pub fn execution_edge(&self, dst: &Self) -> bool {
        if self.id == dst.id {
            return self.role == ReplicaRole::Hybrid
                && self.registration.as_ref().is_none_or(|r| {
                    r.roles
                        .contains(&keel_engine_protocol::ExecutionRole::Generate)
                });
        }
        match (&self.registration, &dst.registration) {
            (Some(a), Some(b)) => keel_scheduling::placement::registered_continuation(a, b),
            (None, None) => self.capabilities.handoff_compatible(&dst.capabilities),
            _ => false,
        }
    }

    /// Pool only interchangeable producers. Independent local generators with
    /// no handoff cannot lend each other sequence slots.
    pub fn same_handoff_class(&self, dst: &Self) -> bool {
        if self.id == dst.id {
            return true;
        }
        self.capabilities.same_handoff_class(&dst.capabilities)
            && match (&self.registration, &dst.registration) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.roles == b.roles
                        && a.identity == b.identity
                        && a.generation == b.generation
                        && a.movement == b.movement
                        && a.cache == b.cache
                        && (self.role == dst.role && self.role != ReplicaRole::Hybrid
                            || self.execution_edge(dst) && dst.execution_edge(self))
                }
                _ => false,
            }
    }

    pub fn model_id(&self) -> &str {
        &self.capabilities.model_id
    }

    pub fn is_draining(&self) -> bool {
        self.draining || self.admin_draining || self.pending_role.is_some()
    }

    /// Whether this replica's GPU workspace regions are safe to use as KV transfer
    /// sources or destinations. Unhealthy, recovering (`HotReattach` / `ColdRebuild`),
    /// and quarantined replicas have fenced or unstable GPU regions and must be excluded
    /// from transfer planning until `REPLICA_REATTACHED` transitions them back to `Online`.
    pub fn is_transfer_available(&self) -> bool {
        self.healthy && matches!(self.health_state, ReplicaHealthState::Online { .. })
    }

    pub fn effective_seqs(&self) -> u32 {
        self.load.active_seqs.saturating_add(self.reserved_seqs)
    }

    pub fn effective_kv_tokens(&self) -> u64 {
        self.load
            .active_kv_tokens
            .saturating_add(self.reserved_kv_tokens)
    }

    /// Best-available upper bound on the longest active or reserved KV context on this replica.
    pub fn effective_max_kv_tokens(&self) -> u64 {
        let reported = self.load.max_kv_tokens;
        let avg_active = self
            .load
            .active_kv_tokens
            .checked_div(u64::from(self.load.active_seqs))
            .unwrap_or(0);
        let avg_reserved = self
            .reserved_kv_tokens
            .checked_div(u64::from(self.reserved_seqs))
            .unwrap_or(0);
        let avg_effective = self
            .effective_kv_tokens()
            .checked_div(u64::from(self.effective_seqs()))
            .unwrap_or(0);
        reported
            .max(avg_active)
            .max(avg_reserved)
            .max(avg_effective)
    }

    pub fn effective_queued_tokens(&self) -> u64 {
        self.prefill_work
            .values()
            .map(|w| u64::from(w.remaining))
            .sum()
    }

    pub fn prefill_telemetry(&self) -> crate::wire::ReplicaSchedTelemetry {
        let mut sched = self.load.sched;
        sched.prefill_ready_deep = 0;
        sched.prefill_ready_shallow = 0;
        sched.prefill_ready_intermediate = 0;
        sched.prefill_oldest_ready_ms = 0;
        for w in self.prefill_work.values() {
            if let Some(age) = w.service_age {
                sched.prefill_oldest_ready_ms = sched.prefill_oldest_ready_ms.max(age.wait_ms);
                match keel_scheduling::deep_context(u64::from(w.prompt.saturating_sub(w.remaining)))
                {
                    Some(true) => sched.prefill_ready_deep += 1,
                    Some(false) => sched.prefill_ready_shallow += 1,
                    None => sched.prefill_ready_intermediate += 1,
                }
            }
        }
        sched.prefill_remaining_tokens = self.effective_queued_tokens();
        sched.prefill_in_flight_tokens = self
            .prefill_work
            .values()
            .map(|w| u64::from(w.submitted))
            .sum();
        sched.prefill_loading = self.prefill_work.values().filter(|w| w.loading).count() as u32;
        sched
    }
}

/// Registered pooled Host/Storage KV memory block contributed by a node.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HostPoolState {
    pub node_id: NodeId,
    pub tier: CacheTier,
    pub domain: CacheDomain,
    pub pool_id: PoolId,
    pub regions: Vec<(KindId, RegionId)>,
}

/// Registered Node Master hosting any combination of PreprocessWorker, HostPools, and Replicas.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct NodeState {
    pub id: NodeId,
    pub name: String,
    pub proc_name: ProcName,
    pub control_addr: Option<Addr>,
    pub peer: Option<Peer>,
    pub control_ep: String,
    pub link_addr: Option<String>,
    pub transport_peer_addr: String,
    pub host_mem_bytes: u64,
    #[serde(with = "migration::clock")]
    pub last_heartbeat: Instant,
    pub replica_ids: Vec<ReplicaId>,
    pub host_pool_ids: Vec<PoolId>,
    pub region_ids: Vec<RegionId>,
    pub healthy: bool,
    pub incarnation: IncarnationId,
    pub lifecycle: NodeLifecycle,
    pub labels: BTreeMap<String, String>,
    pub role_hint: Option<String>,
    pub inventory: Option<HardwareInventory>,
    pub assignment: Option<NodeAssignment>,
    pub assignment_generation: u64,
}

impl NodeState {
    pub(crate) fn device_label(&self) -> Option<&str> {
        if let Some(label) = self
            .labels
            .get("device")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            return Some(label);
        }
        let gpus = &self.inventory.as_ref()?.gpus;
        let name = gpus.first()?.name.trim();
        (!name.is_empty() && gpus.iter().all(|gpu| gpu.name.trim() == name)).then_some(name)
    }
}

/// Cluster-wide live topology and resource view.
pub struct ClusterState {
    next_node: u32,
    next_replica: u32,
    nodes: BTreeMap<NodeId, NodeState>,
    peer_to_node: HashMap<Peer, NodeId>,
    proc_to_node: HashMap<ProcName, NodeId>,
    preprocess: BTreeMap<NodeId, PreprocessWorkerState>,
    replicas: BTreeMap<ReplicaId, ReplicaState>,
    decode_tiers: BTreeMap<TierId, Vec<ReplicaId>>,
    host_pools: BTreeMap<PoolId, HostPoolState>,
    staging_pools: HashMap<(NodeId, CacheDomain), NodeStagingPool>,
    regions: HashMap<RegionId, RegionMeta>,
    replica_by_region: HashMap<RegionId, ReplicaId>,
    routes: routing::Routes,
    pub(crate) frozen: std::collections::HashSet<NodeId>,
    // A registered epoch is not routable until the worker installs the returned layouts.
    pub(crate) awaiting_online: HashSet<ReplicaId>,
}

impl Default for ClusterState {
    fn default() -> Self {
        Self::new()
    }
}

impl ClusterState {
    pub fn new() -> Self {
        Self {
            next_node: 1,
            next_replica: 1,
            nodes: BTreeMap::new(),
            peer_to_node: HashMap::new(),
            proc_to_node: HashMap::new(),
            preprocess: BTreeMap::new(),
            replicas: BTreeMap::new(),
            decode_tiers: BTreeMap::new(),
            host_pools: BTreeMap::new(),
            staging_pools: HashMap::new(),
            regions: HashMap::new(),
            replica_by_region: HashMap::new(),
            routes: routing::Routes::default(),
            frozen: Default::default(),
            awaiting_online: HashSet::new(),
        }
    }

    pub fn alloc_node_id(&mut self) -> NodeId {
        let id = NodeId(self.next_node);
        self.next_node += 1;
        id
    }

    pub fn alloc_replica_id(&mut self) -> ReplicaId {
        let id = ReplicaId(self.next_replica);
        self.next_replica += 1;
        id
    }

    pub fn insert_node(&mut self, node: NodeState) {
        if let Some(peer) = node.peer {
            self.peer_to_node.insert(peer, node.id);
        }
        self.proc_to_node.insert(node.proc_name.clone(), node.id);
        self.nodes.insert(node.id, node);
    }

    pub fn register_preprocess(
        &mut self,
        node_id: NodeId,
        proc_name: ProcName,
        info: PreprocessWorkerInfo,
    ) {
        self.preprocess.insert(
            node_id,
            PreprocessWorkerState {
                node_id,
                proc_name,
                ep_name: info.ep_name,
                models: info.models,
                cpu_cores: info.cpu_cores,
                stash_capacity_bytes: info.stash_capacity_bytes,
                load: PreprocessLoadReport::default(),
                dispatch: PreprocessDispatch::default(),
                healthy: true,
                draining: false,
            },
        );
    }

    /// Updates link routing indexes when an already-hello'd node re-binds its peer or proc name.
    pub fn update_node_links(
        &mut self,
        node_id: NodeId,
        new_peer: Option<Peer>,
        new_proc: &ProcName,
    ) {
        if let Some(old_peer) = self.nodes.get(&node_id).and_then(|n| n.peer)
            && self.peer_to_node.get(&old_peer) == Some(&node_id)
        {
            self.peer_to_node.remove(&old_peer);
        }
        if let Some(p) = new_peer {
            self.peer_to_node.insert(p, node_id);
        }
        self.proc_to_node.insert(new_proc.clone(), node_id);
    }

    /// Appends additional regions from `node_id` into an existing shared `HostPool` or `Storage` pool.
    pub fn attach_host_pool_regions(
        &mut self,
        pool_id: PoolId,
        node_id: NodeId,
        regions: &[(KindId, RegionId)],
        region_metas: Vec<RegionMeta>,
    ) {
        if let Some(node) = self.nodes.get_mut(&node_id) {
            if !node.host_pool_ids.contains(&pool_id) {
                node.host_pool_ids.push(pool_id);
            }
            for meta in &region_metas {
                node.region_ids.push(meta.region);
            }
        }
        for meta in region_metas {
            self.routes.insert(&meta, None);
            self.regions.insert(meta.region, meta);
        }
        if let Some(pool) = self.host_pools.get_mut(&pool_id) {
            pool.regions.extend(regions.iter().copied());
        }
    }

    pub fn register_host_pool(&mut self, pool: HostPoolState, region_metas: Vec<RegionMeta>) {
        let mut contributor_nodes = HashSet::new();
        for meta in &region_metas {
            if let Some(node) = self.nodes.get_mut(&meta.node) {
                node.region_ids.push(meta.region);
                if contributor_nodes.insert(meta.node)
                    && !node.host_pool_ids.contains(&pool.pool_id)
                {
                    node.host_pool_ids.push(pool.pool_id);
                }
            }
        }
        if contributor_nodes.is_empty()
            && let Some(node) = self.nodes.get_mut(&pool.node_id)
            && !node.host_pool_ids.contains(&pool.pool_id)
        {
            node.host_pool_ids.push(pool.pool_id);
        }
        for meta in region_metas {
            self.routes.insert(&meta, None);
            self.regions.insert(meta.region, meta);
        }
        self.host_pools.insert(pool.pool_id, pool);
    }

    /// Registers a node's independent non-LRU `HostHandoffStaging` pool for `domain`.
    pub fn register_handoff_staging(
        &mut self,
        node_id: NodeId,
        domain: CacheDomain,
        slots: u32,
        every_regions: Vec<(KindId, RegionId)>,
        handoff_regions: Vec<(KindId, RegionId)>,
        region_metas: Vec<RegionMeta>,
    ) {
        if slots == 0 {
            return;
        }
        if let Some(node) = self.nodes.get_mut(&node_id) {
            for meta in &region_metas {
                node.region_ids.push(meta.region);
            }
        }
        for meta in region_metas {
            self.routes.insert(&meta, None);
            self.regions.insert(meta.region, meta);
        }
        self.staging_pools.insert(
            (node_id, domain),
            NodeStagingPool {
                free_indices: (0..slots).collect(),
                every_regions,
                handoff_regions,
            },
        );
    }

    /// Registers a node's dedicated non-LRU host Frontier Group arena regions
    /// for transport reachability, remote export distribution, and node-down
    /// cleanup (never added to any common page LRU pool).
    pub fn register_frontier_regions(&mut self, node_id: NodeId, region_metas: Vec<RegionMeta>) {
        if let Some(node) = self.nodes.get_mut(&node_id) {
            for meta in &region_metas {
                node.region_ids.push(meta.region);
            }
        }
        for meta in region_metas {
            self.routes.insert(&meta, None);
            self.regions.insert(meta.region, meta);
        }
    }

    /// Allocates one free `HostHandoffStaging` slot index on `node_id` for `domain`.
    pub fn alloc_handoff_staging(
        &mut self,
        node_id: NodeId,
        domain: &CacheDomain,
    ) -> Option<StagingGrant> {
        let pool = self.staging_pools.get_mut(&(node_id, domain.clone()))?;
        let slot_index = pool.free_indices.pop_front()?;
        let tail_slots = pool
            .every_regions
            .iter()
            .map(|&(k, r)| {
                (
                    k,
                    SlotRef {
                        span: None,
                        region: r,
                        index: slot_index,
                    },
                )
            })
            .collect();
        let state_slots = pool
            .handoff_regions
            .iter()
            .map(|&(k, r)| {
                (
                    k,
                    SlotRef {
                        span: None,
                        region: r,
                        index: slot_index,
                    },
                )
            })
            .collect();
        Some(StagingGrant {
            node_id,
            domain: domain.clone(),
            slot_index,
            tail_slots,
            state_slots,
        })
    }

    /// Returns a previously allocated `HostHandoffStaging` slot back to its node's free list.
    pub fn free_handoff_staging(&mut self, grant: &StagingGrant) {
        if let Some(pool) = self
            .staging_pools
            .get_mut(&(grant.node_id, grant.domain.clone()))
        {
            pool.free_indices.push_back(grant.slot_index);
        }
    }

    /// Total number of currently free `HostHandoffStaging` slots across all domains on `node_id`.
    pub fn staging_free_slots(&self, node_id: NodeId) -> usize {
        self.staging_pools
            .iter()
            .filter(|((nid, _), _)| *nid == node_id)
            .map(|(_, p)| p.free_indices.len())
            .sum()
    }

    /// Number of currently free `HostHandoffStaging` slots on `node_id` for `domain`.
    pub fn staging_free_slots_for_domain(&self, node_id: NodeId, domain: &CacheDomain) -> usize {
        self.staging_pools
            .get(&(node_id, domain.clone()))
            .map_or(0, |p| p.free_indices.len())
    }

    /// Attaches or updates exported RDMA descriptors for an already-registered region.
    pub fn set_region_exports(&mut self, region: RegionId, exports: Vec<RegionExport>) {
        if let Some(meta) = self.regions.get_mut(&region) {
            meta.exports = exports;
            self.routes.insert(meta, None);
        }
    }

    pub fn register_replica(&mut self, replica: ReplicaState, region_metas: Vec<RegionMeta>) {
        let id = replica.id;
        if let Some(node) = self.nodes.get_mut(&replica.node_id) {
            node.replica_ids.push(id);
            for meta in &region_metas {
                node.region_ids.push(meta.region);
            }
        }
        for meta in region_metas {
            self.routes.insert(&meta, Some(&replica.capabilities));
            self.regions.insert(meta.region, meta);
        }
        for &rid in &replica.workspace_regions {
            self.replica_by_region.insert(rid, id);
        }
        if replica.role.can_decode() {
            let tier = replica.tier.clone().unwrap_or_default();
            self.decode_tiers.entry(tier).or_default().push(id);
        }
        self.replicas.insert(id, replica);
    }

    /// Publish the new role, tier index, and the resident capabilities in the same scheduler turn.
    pub(crate) fn apply_replica_role(
        &mut self,
        cmd: &crate::wire::SetReplicaRoleCmd,
        receipt: Option<Arc<keel_engine_protocol::Registration>>,
    ) {
        let Some(rep) = self.replicas.get_mut(&cmd.replica_id) else {
            return;
        };
        self.decode_tiers.retain(|_, ids| {
            ids.retain(|&id| id != cmd.replica_id);
            !ids.is_empty()
        });
        rep.role = cmd.role;
        rep.tier = cmd.tier.clone();
        rep.pending_role = None;
        rep.role_generation = cmd.generation;
        if let Some(caps) = &cmd.capabilities {
            rep.capabilities = caps.clone();
            rep.registration = receipt;
        }
        if rep.role.can_decode() {
            self.decode_tiers
                .entry(rep.tier.clone().unwrap_or_default())
                .or_default()
                .push(rep.id);
        }
    }

    /// Retires only the specified GPU workspace regions belonging to `replica_id` on a live node,
    /// leaving Host KV, Host Frontier, L3 Storage, and sibling replicas untouched.
    pub(crate) fn retire_replica_regions(
        &mut self,
        node_id: NodeId,
        replica_id: ReplicaId,
        regions: &[RegionId],
    ) -> Vec<RegionId> {
        let Some(rep) = self.replicas.get_mut(&replica_id) else {
            return Vec::new();
        };
        if rep.node_id != node_id {
            return Vec::new();
        }
        let requested: HashSet<RegionId> = regions.iter().copied().collect();
        let mut retired = Vec::new();
        rep.workspace_regions.retain(|rid| {
            if requested.contains(rid) {
                retired.push(*rid);
                false
            } else {
                true
            }
        });
        if retired.is_empty() {
            return retired;
        }
        let retired_set: HashSet<RegionId> = retired.iter().copied().collect();
        if let Some(node) = self.nodes.get_mut(&node_id) {
            node.region_ids.retain(|rid| !retired_set.contains(rid));
        }
        for &rid in &retired {
            self.routes.remove(rid);
            self.regions.remove(&rid);
            self.replica_by_region.remove(&rid);
        }
        retired
    }

    /// Attaches freshly allocated GPU workspace regions to an existing replica after a Tier-2
    /// cold rebuild and refreshes routing descriptors.
    pub(crate) fn attach_replica_regions(
        &mut self,
        node_id: NodeId,
        replica_id: ReplicaId,
        workspace_regions: Vec<RegionId>,
        region_metas: Vec<RegionMeta>,
        capabilities: &Capabilities,
    ) {
        if let Some(node) = self.nodes.get_mut(&node_id) {
            for meta in &region_metas {
                if !node.region_ids.contains(&meta.region) {
                    node.region_ids.push(meta.region);
                }
            }
        }
        for meta in region_metas {
            self.routes.insert(&meta, Some(capabilities));
            self.regions.insert(meta.region, meta);
        }
        if let Some(rep) = self.replicas.get_mut(&replica_id)
            && rep.node_id == node_id
        {
            for &old in &rep.workspace_regions {
                self.replica_by_region.remove(&old);
            }
            for &rid in &workspace_regions {
                self.replica_by_region.insert(rid, replica_id);
            }
            rep.workspace_regions = workspace_regions;
        }
    }

    pub fn apply_heartbeat(&mut self, hb: &NodeHeartbeatMsg) -> HeartbeatOutcome {
        let Some(node) = self.nodes.get_mut(&hb.node_id) else {
            return HeartbeatOutcome::Fence {
                reason: format!("unknown node {:?}", hb.node_id),
            };
        };
        if hb.incarnation != node.incarnation {
            return HeartbeatOutcome::Fence {
                reason: format!(
                    "incarnation mismatch for node {:?}: got {}, expected {}",
                    hb.node_id, hb.incarnation.0, node.incarnation.0
                ),
            };
        }
        if hb.generation != node.assignment_generation {
            return HeartbeatOutcome::IgnoredGeneration;
        }
        match node.lifecycle {
            NodeLifecycle::Failed | NodeLifecycle::Deregistered => {
                return HeartbeatOutcome::Fence {
                    reason: format!("node {:?} is {:?}", hb.node_id, node.lifecycle),
                };
            }
            NodeLifecycle::Stopped => {
                return HeartbeatOutcome::IgnoredStopped;
            }
            NodeLifecycle::Starting
            | NodeLifecycle::Active
            | NodeLifecycle::Cordoned
            | NodeLifecycle::Paused
            | NodeLifecycle::Stopping
            | NodeLifecycle::Draining => {}
        }
        if !node.healthy && node.lifecycle != NodeLifecycle::Starting {
            return HeartbeatOutcome::Fence {
                reason: format!("node {:?} is unhealthy", hb.node_id),
            };
        }
        node.last_heartbeat = Instant::now();
        if let Some(pp) = &hb.preprocess
            && let Some(worker) = self.preprocess.get_mut(&hb.node_id)
        {
            worker.load = pp.clone();
            worker.dispatch.report(node.last_heartbeat);
            worker.healthy = true;
        }
        for rep_load in &hb.replicas {
            if let Some(rep) = self.replicas.get_mut(&rep_load.replica_id)
                && rep.node_id == hb.node_id
            {
                if rep_load.replica_epoch < rep.replica_epoch.max(rep.load.replica_epoch) {
                    continue;
                }
                let online = matches!(rep_load.health_state, ReplicaHealthState::Online { epoch }
                    if epoch == rep.replica_epoch && epoch == rep_load.replica_epoch);
                // An old Online report must not resurrect a withdrawn workspace.
                // A recovering node sends a fresh Online report after it applies the RPC reply.
                let allowed = matches!(rep.health_state, ReplicaHealthState::Online { .. })
                    || self.awaiting_online.contains(&rep.id);
                if online && !allowed {
                    continue;
                }
                let next_healthy = rep_load.healthy && online;
                if next_healthy
                    || matches!(
                        rep_load.health_state,
                        ReplicaHealthState::Quarantined { .. }
                    )
                {
                    self.awaiting_online.remove(&rep.id);
                }
                rep.healthy = next_healthy;
                rep.draining = rep_load.draining;
                if online && next_healthy && rep_load.progress_sequence > rep.load.progress_sequence
                {
                    rep.load.sched = rep_load.sched;
                    rep.load.progress_sequence = rep_load.progress_sequence;
                    for progress in &rep_load.prefill_progress {
                        if let Some(work) = rep.prefill_work.get_mut(&progress.lease) {
                            work.update(progress);
                        }
                    }
                }
                rep.load.healthy = next_healthy;
                rep.load.draining = rep_load.draining;
                rep.load.queued_tokens = rep_load.queued_tokens;
                rep.load.active_kv_tokens = rep_load.active_kv_tokens;
                rep.load.max_kv_tokens = rep_load.max_kv_tokens;
                rep.load.accept_rate_permille = rep_load.accept_rate_permille;
                rep.load.effective_spec_width = rep_load.effective_spec_width;
                rep.load.tpot_us = rep_load.tpot_us;
                rep.load.decoded_tokens = rep_load.decoded_tokens;
                if rep_load.progress_sequence == 0 && rep.load.progress_sequence == 0 {
                    rep.load.sched = rep_load.sched;
                }
                if online || !matches!(rep_load.health_state, ReplicaHealthState::Online { .. }) {
                    rep.health_state = rep_load.health_state.clone();
                    rep.load.health_state = rep_load.health_state.clone();
                    rep.load.replica_epoch = rep_load.replica_epoch;
                }
            }
        }
        HeartbeatOutcome::Accepted
    }

    /// Withdraw the instance from placement. A failed node keeps its identity
    /// for diagnostics, while its resources disappear from live indexes.
    pub(crate) fn mark_node_down(&mut self, node_id: NodeId) -> (Vec<RegionId>, Vec<ReplicaId>) {
        let Some(node) = self.nodes.get_mut(&node_id) else {
            return (Vec::new(), Vec::new());
        };
        node.healthy = false;
        node.lifecycle = NodeLifecycle::Failed;
        node.control_addr = None;
        if let Some(peer) = node.peer.take()
            && self.peer_to_node.get(&peer) == Some(&node_id)
        {
            self.peer_to_node.remove(&peer);
        }
        if self.proc_to_node.get(&node.proc_name) == Some(&node_id) {
            self.proc_to_node.remove(&node.proc_name);
        }
        self.withdraw_workloads(node_id)
    }

    /// Detaches all active workloads (replicas, preprocess worker, regions, staging pools) from
    /// `node_id` and transitions it to `NodeLifecycle::Stopped` while preserving the node entry
    /// and its control channel for reassignment or deregistration.
    pub fn clear_node_workloads(&mut self, node_id: NodeId) -> (Vec<RegionId>, Vec<ReplicaId>) {
        let Some(node) = self.nodes.get_mut(&node_id) else {
            return (Vec::new(), Vec::new());
        };
        node.healthy = false;
        node.lifecycle = NodeLifecycle::Stopped;
        self.withdraw_workloads(node_id)
    }

    fn withdraw_workloads(&mut self, node_id: NodeId) -> (Vec<RegionId>, Vec<ReplicaId>) {
        let node = self.nodes.get_mut(&node_id).expect("known node");
        let regions = std::mem::take(&mut node.region_ids);
        let replicas = std::mem::take(&mut node.replica_ids);
        node.host_pool_ids.clear();

        self.detach_node_resources(node_id, &regions, &replicas);
        (regions, replicas)
    }

    /// Permanently removes a node and all of its associated replicas, preprocess worker, regions,
    /// host pool references, staging pools, and decode tier registrations.
    pub fn remove_node(&mut self, node_id: NodeId) -> Option<NodeState> {
        let node = self.nodes.remove(&node_id)?;
        if let Some(peer) = node.peer
            && self.peer_to_node.get(&peer) == Some(&node_id)
        {
            self.peer_to_node.remove(&peer);
        }
        if self.proc_to_node.get(&node.proc_name) == Some(&node_id) {
            self.proc_to_node.remove(&node.proc_name);
        }
        self.detach_node_resources(node_id, &node.region_ids, &node.replica_ids);
        Some(node)
    }

    fn detach_node_resources(
        &mut self,
        node_id: NodeId,
        regions: &[RegionId],
        replicas: &[ReplicaId],
    ) {
        self.preprocess.remove(&node_id);
        self.staging_pools.retain(|(nid, _), _| *nid != node_id);

        let dead_replicas: HashSet<ReplicaId> = replicas.iter().copied().collect();
        for &rid in replicas {
            self.awaiting_online.remove(&rid);
            self.replicas.remove(&rid);
        }
        if !dead_replicas.is_empty() {
            self.decode_tiers.retain(|_, ids| {
                ids.retain(|id| !dead_replicas.contains(id));
                !ids.is_empty()
            });
        }

        let dead_regions: HashSet<RegionId> = regions.iter().copied().collect();
        for &rid in regions {
            self.routes.remove(rid);
            self.regions.remove(&rid);
            self.replica_by_region.remove(&rid);
        }
        let regions_map = &self.regions;
        self.host_pools.retain(|_, pool| {
            pool.regions.retain(|&(_, r)| !dead_regions.contains(&r));
            if pool.regions.is_empty() {
                return false;
            }
            if pool.node_id == node_id
                && let Some(new_owner) = pool
                    .regions
                    .iter()
                    .find_map(|&(_, r)| regions_map.get(&r).map(|m| m.node))
            {
                pool.node_id = new_owner;
            }
            true
        });
    }

    pub fn node_by_peer(&self, peer: Peer) -> Option<NodeId> {
        self.peer_to_node.get(&peer).copied()
    }

    /// Returns all currently healthy nodes associated with `peer`.
    pub fn nodes_by_peer(&self, peer: Peer) -> Vec<NodeId> {
        self.nodes
            .values()
            .filter(|n| n.healthy && n.peer == Some(peer))
            .map(|n| n.id)
            .collect()
    }

    /// Returns all connected (non-Failed, non-Deregistered) nodes associated with `peer`,
    /// including `Starting` and `Stopped` managed daemons.
    pub fn connected_nodes_by_peer(&self, peer: Peer) -> Vec<NodeId> {
        self.nodes
            .values()
            .filter(|n| {
                n.peer == Some(peer)
                    && !matches!(
                        n.lifecycle,
                        NodeLifecycle::Failed | NodeLifecycle::Deregistered
                    )
            })
            .map(|n| n.id)
            .collect()
    }

    pub fn node_by_proc(&self, proc_name: &str) -> Option<NodeId> {
        self.proc_to_node.get(proc_name).copied()
    }

    pub fn node_by_name(&self, name: &str) -> Option<NodeId> {
        self.nodes
            .values()
            .filter(|n| n.name == name)
            .max_by_key(|n| {
                let rank = match n.lifecycle {
                    NodeLifecycle::Active => 4u8,
                    NodeLifecycle::Paused
                    | NodeLifecycle::Stopping
                    | NodeLifecycle::Cordoned
                    | NodeLifecycle::Draining => 3,
                    NodeLifecycle::Starting | NodeLifecycle::Stopped => 2,
                    NodeLifecycle::Failed => 1,
                    NodeLifecycle::Deregistered => 0,
                };
                (rank, n.id)
            })
            .map(|n| n.id)
    }

    pub fn node(&self, id: NodeId) -> Option<&NodeState> {
        self.nodes.get(&id)
    }

    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut NodeState> {
        self.nodes.get_mut(&id)
    }

    pub fn replica(&self, id: ReplicaId) -> Option<&ReplicaState> {
        self.replicas.get(&id)
    }

    pub fn replica_mut(&mut self, id: ReplicaId) -> Option<&mut ReplicaState> {
        self.replicas.get_mut(&id)
    }

    pub fn region(&self, id: RegionId) -> Option<&RegionMeta> {
        self.regions.get(&id)
    }

    pub fn region_mut(&mut self, id: RegionId) -> Option<&mut RegionMeta> {
        self.regions.get_mut(&id)
    }

    pub fn preprocess_worker(&self, node_id: NodeId) -> Option<&PreprocessWorkerState> {
        self.preprocess.get(&node_id)
    }

    pub fn preprocess_worker_mut(&mut self, node_id: NodeId) -> Option<&mut PreprocessWorkerState> {
        self.preprocess.get_mut(&node_id)
    }

    pub fn preprocess_workers(&self) -> impl Iterator<Item = &PreprocessWorkerState> {
        self.preprocess
            .values()
            .filter(|w| w.healthy && !w.draining)
    }

    pub fn prefill_replicas(&self) -> impl Iterator<Item = &ReplicaState> {
        self.replicas
            .values()
            .filter(|r| r.role.can_prefill() && r.healthy && !r.is_draining())
    }

    pub fn decode_tier_ids(&self) -> impl Iterator<Item = &TierId> {
        self.decode_tiers.keys()
    }

    pub fn decode_replicas_in_tier<'a>(
        &'a self,
        tier: &TierId,
    ) -> impl Iterator<Item = &'a ReplicaState> + 'a {
        self.decode_tiers
            .get(tier)
            .into_iter()
            .flat_map(|ids| ids.iter())
            .filter_map(|id| self.replicas.get(id))
            .filter(|r| r.healthy && !r.is_draining())
    }

    pub(crate) fn decode_candidates<'a, 'b>(
        &'a self,
        tier: &TierId,
        sources: &'b [crate::policy::DecodeSlotSource],
    ) -> impl Iterator<Item = &'a ReplicaState> + 'b
    where
        'a: 'b,
    {
        self.decode_replicas_in_tier(tier).chain(
            sources
                .iter()
                .flat_map(move |s| self.decode_replicas_in_tier(&s.owner)),
        )
    }

    pub fn host_pools(&self) -> impl Iterator<Item = &HostPoolState> {
        self.host_pools.values()
    }

    pub fn host_pool(&self, id: PoolId) -> Option<&HostPoolState> {
        self.host_pools.get(&id)
    }

    /// Whether a host pool still has at least one healthy, non-draining region for every
    /// `EveryPage` kind in its domain (so downstream eviction into it can still succeed).
    pub fn is_host_pool_healthy(&self, pool: &HostPoolState) -> bool {
        let mut any_every = false;
        for kind in pool.domain.kinds_with(Coverage::EveryPage) {
            any_every = true;
            let has_live = pool.regions.iter().any(|&(k, r)| {
                k == kind
                    && self.regions.get(&r).is_some_and(|m| {
                        !m.draining && self.nodes.get(&m.node).is_some_and(|n| n.healthy)
                    })
            });
            if !has_live {
                return false;
            }
        }
        if any_every {
            true
        } else {
            self.nodes.get(&pool.node_id).is_some_and(|n| n.healthy)
        }
    }

    /// Returns the existing shared cluster pool (`HostPool` or `Storage { priority }`) for
    /// `(domain, tier)` that still has at least one live or draining region so newly joined
    /// nodes merge into the same `PoolId`.
    pub fn cluster_pool_for_tier(&self, domain: &CacheDomain, tier: CacheTier) -> Option<PoolId> {
        if tier < CacheTier::HostPool {
            return None;
        }
        self.host_pools
            .values()
            .find(|p| {
                p.tier == tier
                    && &p.domain == domain
                    && p.regions.iter().any(|&(_, r)| {
                        self.regions.get(&r).is_some_and(|m| {
                            self.nodes.get(&m.node).is_some_and(|n| {
                                n.healthy
                                    && !matches!(
                                        n.lifecycle,
                                        NodeLifecycle::Failed
                                            | NodeLifecycle::Stopped
                                            | NodeLifecycle::Deregistered
                                    )
                            })
                        })
                    })
            })
            .map(|p| p.pool_id)
    }

    pub fn local_host_pool(&self, node_id: NodeId, domain: &CacheDomain) -> Option<PoolId> {
        self.host_pools
            .values()
            .find(|p| {
                p.node_id == node_id
                    && p.tier == CacheTier::HostLocal
                    && &p.domain == domain
                    && self.is_host_pool_healthy(p)
            })
            .map(|p| p.pool_id)
    }

    /// Returns all healthy cluster-level persistent pools (`HostPool` and `Storage { priority }`)
    /// in `domain`, ordered strictly from highest to lowest priority `(tier, pool_id)`.
    pub fn cluster_persistent_pools_in_domain(
        &self,
        domain: &CacheDomain,
    ) -> Vec<(CacheTier, PoolId)> {
        let mut pools: Vec<(CacheTier, PoolId)> = self
            .host_pools
            .values()
            .filter(|p| {
                p.tier >= CacheTier::HostPool && &p.domain == domain && self.is_host_pool_healthy(p)
            })
            .map(|p| (p.tier, p.pool_id))
            .collect();
        pools.sort_unstable();
        pools
    }

    /// Returns the first healthy persistent pool in `domain` with tier strictly deeper than `after`.
    pub fn next_persistent_pool_after(
        &self,
        domain: &CacheDomain,
        after: CacheTier,
    ) -> Option<PoolId> {
        self.cluster_persistent_pools_in_domain(domain)
            .into_iter()
            .find(|&(tier, _)| tier > after)
            .map(|(_, pool_id)| pool_id)
    }

    /// Returns all healthy persistent pools (`HostLocal`, `HostPool`, `Storage`) in `domain`.
    pub fn healthy_persistent_pools_in_domain(
        &self,
        domain: &CacheDomain,
    ) -> Vec<(CacheTier, PoolId)> {
        let mut pools: Vec<(CacheTier, PoolId)> = self
            .host_pools
            .values()
            .filter(|p| {
                p.tier.is_persistent() && &p.domain == domain && self.is_host_pool_healthy(p)
            })
            .map(|p| (p.tier, p.pool_id))
            .collect();
        pools.sort_unstable();
        pools
    }

    /// Returns `(node_id, workspace_pool)` for all healthy replicas belonging to `domain`.
    pub fn workspace_pools_in_domain(&self, domain: &CacheDomain) -> Vec<(NodeId, PoolId)> {
        self.replicas
            .values()
            .filter(|r| r.healthy && &r.domain == domain)
            .map(|r| (r.node_id, r.workspace_pool))
            .collect()
    }

    /// Returns all GPU workspace pool IDs for healthy replicas on `node_id` in `domain`.
    pub fn node_workspace_pools_in_domain(
        &self,
        node_id: NodeId,
        domain: &CacheDomain,
    ) -> Vec<PoolId> {
        self.replicas
            .values()
            .filter(|r| r.healthy && r.node_id == node_id && &r.domain == domain)
            .map(|r| r.workspace_pool)
            .collect()
    }

    pub fn all_nodes(&self) -> impl Iterator<Item = &NodeState> {
        self.nodes.values()
    }

    pub fn all_replicas(&self) -> impl Iterator<Item = &ReplicaState> {
        self.replicas.values()
    }

    pub(crate) fn all_replicas_mut(&mut self) -> impl Iterator<Item = &mut ReplicaState> {
        self.replicas.values_mut()
    }
}

#[test]
fn worker_dispatch_expires_and_reregistration_drops_projected_load() {
    let mut cluster = ClusterState::new();
    let info = PreprocessWorkerInfo {
        ep_name: "worker".into(),
        models: vec![],
        cpu_cores: 8,
        stash_capacity_bytes: 0,
    };
    let node = NodeId(42);
    cluster.register_preprocess(node, "first".into(), info.clone());
    let d = &mut cluster.preprocess_worker_mut(node).unwrap().dispatch;
    let now = d.reported;
    d.charge(now, 10);
    let later = now + std::time::Duration::from_millis(250);
    assert_eq!(d.pending(now), 10);
    assert_eq!(d.pending(later), 0);
    d.charge(later, 1);
    assert_eq!(d.pending(later), 1);
    assert!(d.stale(now + std::time::Duration::from_secs(2)));
    d.report(later);
    assert_eq!(d.pending(later), 0);
    assert!(!d.stale(later));
    d.charge(later, 3);
    cluster.register_preprocess(node, "second".into(), info);
    let new = &cluster.preprocess_worker(node).unwrap().dispatch;
    assert!(new.last_pick.is_none());
    assert_eq!(new.pending(later), 0);
}
