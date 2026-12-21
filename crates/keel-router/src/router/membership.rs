use super::*;

impl<P: RouterPolicy> Router<P> {
    /// Handles initial managed-node handshake (`NODE_HELLO`), recording hardware inventory and
    /// optionally computing an initial workload assignment via the configured [`NodeAssigner`].
    pub fn on_node_hello(
        &mut self,
        req: NodeHelloReq,
        peer: Option<Peer>,
        control_addr: Option<Addr>,
    ) -> Result<NodeHelloReply, RejectReason> {
        let assign = self.admit_hello(&req, peer.unwrap_or(Peer::LOCAL))? && !req.await_controller;
        Ok(self.on_admitted_hello(req, peer, control_addr, assign))
    }

    fn on_admitted_hello(
        &mut self,
        req: NodeHelloReq,
        peer: Option<Peer>,
        control_addr: Option<Addr>,
        assign: bool,
    ) -> NodeHelloReply {
        self.heartbeat_check = None;
        let node_name = if req.node_name.is_empty() {
            req.proc_name.to_string()
        } else {
            req.node_name
        };

        // Clean up any stale or failed node sharing the same logical name or proc/endpoint.
        let matching_old: Vec<(NodeId, NodeLifecycle)> = self
            .cluster
            .all_nodes()
            .filter(|n| {
                n.name == node_name
                    || (n.proc_name == req.proc_name && n.control_ep == req.control_ep)
                    || (peer.is_some_and(|p| p != Peer::LOCAL && n.peer == Some(p))
                        && n.control_ep == req.control_ep)
            })
            .map(|n| (n.id, n.lifecycle))
            .collect();
        for (old_id, lifecycle) in matching_old {
            if !matches!(
                lifecycle,
                NodeLifecycle::Failed | NodeLifecycle::Deregistered
            ) {
                self.retire_nodes(&[old_id], NodeLossReason::Superseded);
            }
            self.executions.forget(old_id);
            self.migrations.remove_node(old_id);
            self.node_known_regions.remove(&old_id);
            if let Some(removed) = self.cluster.remove_node(old_id) {
                self.forget_resources(&removed.replica_ids);
            }
        }

        let node_id = self.cluster.alloc_node_id();
        self.cluster.insert_node(NodeState {
            id: node_id,
            name: node_name,
            proc_name: req.proc_name,
            control_addr,
            peer,
            control_ep: req.control_ep,
            link_addr: req.link_addr,
            transport_peer_addr: req.transport_peer_addr,
            host_mem_bytes: req.inventory.host_mem_bytes,
            last_heartbeat: Instant::now(),
            replica_ids: Vec::new(),
            host_pool_ids: Vec::new(),
            region_ids: Vec::new(),
            healthy: false,
            incarnation: req.incarnation,
            lifecycle: NodeLifecycle::Stopped,
            labels: req.labels,
            role_hint: req.role_hint,
            inventory: Some(req.inventory),
            assignment: None,
            assignment_generation: 0,
        });

        self.node_event(node_id, ClusterEventKind::NodeJoined, "");
        if !assign {
            self.executions.standby(node_id);
        } else if self.node_assigner.is_some() {
            let result = self
                .plan_workloads(node_id, true)
                .and_then(|batch| self.assign_workloads(batch, Some(node_id)));
            if let Err(reason) = result {
                self.node_event(node_id, ClusterEventKind::WorkloadFailed, &reason);
            }
        }
        let node = self.cluster.node(node_id).unwrap();
        let lifecycle = node.lifecycle;
        let assignment = node.assignment.clone();
        NodeHelloReply {
            node_id,
            incarnation: req.incarnation,
            lifecycle,
            assignment,
        }
    }

    pub(super) fn obsolete_registration(&self, req: &RegisterNodeReq) -> bool {
        req.node_id
            .and_then(|id| self.cluster.node(id))
            .is_some_and(|node| {
                node.incarnation == req.incarnation
                    && (req.assignment_generation != node.assignment_generation
                        || matches!(
                            node.lifecycle,
                            NodeLifecycle::Stopping | NodeLifecycle::Stopped
                        ))
            })
    }

    /// Registers a Node Master along with its optional PreprocessWorker, pooled Host/Storage KV
    /// pools, and Prefill/Decode replicas. Automatically merges cluster-level `HostPool` /
    /// `Storage` regions into existing shared pools and wires multi-level LRU eviction chains:
    /// `GpuWorkspace -> HostLocal -> HostPool -> Storage(0) -> Storage(1) -> ...`.
    pub fn register_node(
        &mut self,
        req: RegisterNodeReq,
        peer: Option<Peer>,
        control_addr: Option<Addr>,
    ) -> Result<RegisterNodeReply, ClusterCacheError> {
        let preparing = req.node_id.filter(|&id| {
            self.distributed_assignment(id).is_some()
                && self.cluster.node(id).is_some_and(|n| {
                    n.incarnation == req.incarnation
                        && n.assignment_generation == req.assignment_generation
                        && n.lifecycle == NodeLifecycle::Starting
                })
        });
        let result = self.register_workload(req, peer, control_addr);
        if result.is_err()
            && let Some(id) = preparing
        {
            self.retire_nodes(&[id], NodeLossReason::RegistrationFailed);
        }
        result
    }

    fn register_workload(
        &mut self,
        req: RegisterNodeReq,
        peer: Option<Peer>,
        control_addr: Option<Addr>,
    ) -> Result<RegisterNodeReply, ClusterCacheError> {
        if self.obsolete_registration(&req) {
            return Err(ClusterCacheError::Other("obsolete node assignment".into()));
        }
        self.heartbeat_check = None;
        let mut req = req;
        let mut homes = Vec::with_capacity(req.replicas.len());
        for registration in &mut req.replicas {
            let home = match registration {
                crate::wire::ReplicaRegistration::Managed(r) => {
                    crate::wire::RegistrationHome::take(&mut r.capabilities)
                        .map_err(ClusterCacheError::Other)?
                }
                _ => None,
            };
            if home.is_some() && req.node_id.is_some() {
                return Err(ClusterCacheError::Other(
                    "managed placement belongs to the assignment".into(),
                ));
            }
            homes.push(home);
        }
        self.validate_coordinators(&req)?;
        self.fleet.validate(&req.replicas)?;
        let managed: Vec<_> = req
            .replicas
            .iter()
            .filter_map(crate::wire::ReplicaRegistration::managed)
            .collect();
        for (idx, spec) in managed.iter().enumerate() {
            let caps = &spec.capabilities;
            let schema = keel_scheduling::prefix::CacheSchema::compile(caps)
                .map_err(|err| ClusterCacheError::Other(err.to_string()))?;
            schema
                .validate_capacity(&spec.slots_per_kind)
                .map_err(|err| ClusterCacheError::Other(err.to_string()))?;
            ClusterCache::validate_extents(
                caps,
                &spec.slots_per_kind,
                &spec.base_slots_per_kind,
                &spec.active_slots_per_kind,
            )?;
            crate::cluster::validate_exports(&spec.exports, schema.kinds.len(), Some(caps))?;
            // Node zero denotes an allocation of the registering coordinator.
            // Forwarded handles must originate at the assigned physical owner.
            for export in spec.exports.iter().filter(|e| e.node.0 != 0) {
                let authorized = req
                    .node_id
                    .and_then(|id| self.cluster.node(id))
                    .and_then(|n| n.assignment.as_ref())
                    .and_then(|a| {
                        a.replicas
                            .iter()
                            .find(|r| r.ep_name == spec.ep_name && r.execution.is_coordinator())
                    })
                    .map(|r| &r.execution.group)
                    .filter(|g| g.distributed())
                    .and_then(|g| g.members.iter().skip(1).find(|m| m.node == export.node))
                    .is_some_and(|m| {
                        m.ranks.contains(&export.rank)
                            && m.incarnation.0 == export.incarnation
                            && self.cluster.node(m.node).is_some_and(|n| {
                                n.incarnation == m.incarnation
                                    && n.assignment_generation == u64::from(export.generation)
                                    && matches!(
                                        n.lifecycle,
                                        NodeLifecycle::Starting | NodeLifecycle::Active
                                    )
                            })
                    });
                if !authorized {
                    return Err(ClusterCacheError::Other(
                        "KV shard is not owned by this execution group".into(),
                    ));
                }
            }
            self.cache.check_contract(caps)?;
            let domain = schema.domain;
            let identity = spec.receipt.as_ref().map(|r| &r.identity);
            if identity.is_some_and(|id| id.tp_size == 0 || id.pp_size == 0) {
                return Err(ClusterCacheError::Other(
                    "invalid parallel dimensions in managed receipt".into(),
                ));
            }
            self.cache.check_identity(&domain, identity)?;
            // Host handoff staging is allocated once per node/domain.
            if req
                .host_pools
                .iter()
                .any(|p| p.domain == domain && p.handoff_staging_slots > 0)
                && managed[..idx].iter().any(|p| {
                    CacheDomain::from_capabilities(&p.capabilities) == domain
                        && (!caps.compatible_geometry(&p.capabilities)
                            || caps.kv_kinds.iter().any(|k| {
                                caps.sharding(k.id) != p.capabilities.sharding(k.id)
                                    || caps.span_spec(k.id) != p.capabilities.span_spec(k.id)
                            }))
                })
            {
                return Err(ClusterCacheError::Other(
                    "incompatible node handoff staging geometry".into(),
                ));
            }
            // Active and retired contracts were checked against the retained
            // domain. Peers from this registration are still unpublished.
            for peer in &managed[..idx] {
                if CacheDomain::of(&peer.capabilities) == domain
                    && (!caps.shares_prefix_domain(&peer.capabilities)
                        || !keel_scheduling::placement::same_prefix_identity(
                            identity,
                            peer.receipt.as_ref().map(|r| &r.identity),
                        ))
                {
                    return Err(ClusterCacheError::Other(
                        "cache domain collision: incompatible KV identity or layout".into(),
                    ));
                }
            }
        }
        for reg in &managed {
            if !reg.role.supported_by(&reg.capabilities) {
                return Err(ClusterCacheError::Other(format!(
                    "unsupported execution modes for {:?}",
                    reg.role
                )));
            }
            if reg.role.can_decode()
                && reg
                    .tier
                    .as_ref()
                    .is_none_or(|t| t.as_str().trim().is_empty())
            {
                return Err(ClusterCacheError::Other(
                    "decode and hybrid require a tier".into(),
                ));
            }
        }
        for hreg in &req.host_pools {
            let kinds = hreg.domain.kinds.len();
            if kinds == 0 || kinds > 64 || hreg.domain.page_tokens == 0 {
                return Err(ClusterCacheError::Other("invalid host pool domain".into()));
            }
            crate::cluster::validate_persistent_exports(&hreg.exports, kinds, None)?;
            let local = managed
                .iter()
                .find(|r| CacheDomain::of(&r.capabilities) == hreg.domain);
            crate::cluster::validate_persistent_exports(
                &hreg.staging_exports,
                kinds,
                local.map(|r| &r.capabilities),
            )?;
            if !hreg.tier.is_persistent() {
                return Err(ClusterCacheError::Other(
                    "GpuWorkspace cannot be registered as a persistent host/storage pool".into(),
                ));
            }
        }
        for freg in &req.frontier_pools {
            let kinds = freg.domain.kinds.len();
            if kinds == 0 || kinds > 64 || freg.domain.page_tokens == 0 {
                return Err(ClusterCacheError::Other(
                    "invalid frontier pool domain".into(),
                ));
            }
            if !matches!(freg.tier, CacheTier::HostLocal | CacheTier::HostPool) {
                return Err(ClusterCacheError::Other(format!(
                    "frontier groups cannot be registered on tier {:?}",
                    freg.tier
                )));
            }
            if freg.groups == 0 || freg.group_bytes == 0 {
                return Err(ClusterCacheError::Other(
                    "frontier pool requires positive group capacity and group_bytes".into(),
                ));
            }
            if u64::from(freg.groups).checked_mul(freg.group_bytes) != Some(freg.actual_bytes)
                || freg.actual_bytes > freg.requested_bytes
            {
                return Err(ClusterCacheError::Other(
                    "invalid frontier pool byte extent".into(),
                ));
            }
            let expected: HashSet<_> = freg
                .domain
                .kinds_with(Coverage::Handoff)
                .chain(freg.domain.kinds_with(Coverage::EveryPage))
                .collect();
            if !freg
                .domain
                .kinds
                .iter()
                .any(|(_, c)| *c == Coverage::Handoff)
                || freg.kinds.len() != expected.len()
                || freg.kinds.iter().copied().collect::<HashSet<_>>() != expected
                || freg.exports.iter().any(|e| !expected.contains(&e.kind))
            {
                return Err(ClusterCacheError::Other(
                    "incomplete frontier pool components".into(),
                ));
            }
            crate::cluster::validate_persistent_exports(&freg.exports, kinds, None)?;
        }

        let node_id = if let Some(existing_id) = req.node_id {
            let Some(existing) = self.cluster.node(existing_id) else {
                return Err(ClusterCacheError::Other(format!(
                    "unknown node {existing_id:?} in managed REGISTER_NODE"
                )));
            };
            if existing.incarnation != req.incarnation {
                return Err(ClusterCacheError::Other(format!(
                    "incarnation mismatch for node {existing_id:?}: got {}, expected {}",
                    req.incarnation.0, existing.incarnation.0
                )));
            }
            if existing.lifecycle != NodeLifecycle::Starting {
                return Err(ClusterCacheError::Other(format!(
                    "node {existing_id:?} cannot register workloads from lifecycle {:?}",
                    existing.lifecycle
                )));
            }
            if self.unfenced_operations(existing_id) > 0 {
                return Err(ClusterCacheError::Other(
                    "previous workload has unfenced KV accesses".into(),
                ));
            }
            self.io_fences.forget_empty(existing_id);
            self.cluster
                .update_node_links(existing_id, peer, &req.proc_name);
            let node = self.cluster.node_mut(existing_id).expect("checked exists");
            node.proc_name = req.proc_name.clone();
            if control_addr.is_some() {
                node.control_addr = control_addr;
            }
            if peer.is_some() {
                node.peer = peer;
            }
            node.control_ep = std::mem::take(&mut req.control_ep);
            node.link_addr = req.link_addr.take();
            node.transport_peer_addr = std::mem::take(&mut req.transport_peer_addr);
            node.host_mem_bytes = req.host_mem_bytes;
            node.last_heartbeat = Instant::now();
            node.healthy = true;
            node.lifecycle = NodeLifecycle::Active;
            existing_id
        } else {
            // Retire any previous live incarnation of the same node before registering the new one.
            let stale_nodes: Vec<NodeId> = self
                .cluster
                .all_nodes()
                .filter(|n| {
                    if !n.healthy {
                        return false;
                    }
                    let same_ep = n.control_ep == req.control_ep;
                    let same_proc = n.proc_name == req.proc_name && same_ep;
                    let same_remote_peer =
                        peer.is_some_and(|p| p != Peer::LOCAL && n.peer == Some(p)) && same_ep;
                    same_proc || same_remote_peer
                })
                .map(|n| n.id)
                .collect();
            if stale_nodes.iter().any(|&id| {
                self.cluster.node(id).is_some_and(|n| {
                    matches!(
                        n.lifecycle,
                        NodeLifecycle::Cordoned
                            | NodeLifecycle::Draining
                            | NodeLifecycle::Paused
                            | NodeLifecycle::Stopping
                    )
                })
            }) {
                return Err(ClusterCacheError::Other(
                    "registration would interrupt a cordoned or draining node".into(),
                ));
            }
            for old_id in stale_nodes {
                self.retire_nodes(&[old_id], NodeLossReason::Superseded);
            }

            let node_id = self.cluster.alloc_node_id();
            self.cluster.insert_node(NodeState {
                id: node_id,
                name: req.proc_name.to_string(),
                proc_name: req.proc_name.clone(),
                control_addr,
                peer,
                control_ep: std::mem::take(&mut req.control_ep),
                link_addr: req.link_addr.take(),
                transport_peer_addr: std::mem::take(&mut req.transport_peer_addr),
                host_mem_bytes: req.host_mem_bytes,
                last_heartbeat: Instant::now(),
                replica_ids: Vec::new(),
                host_pool_ids: Vec::new(),
                region_ids: Vec::new(),
                healthy: true,
                incarnation: req.incarnation,
                lifecycle: NodeLifecycle::Active,
                labels: BTreeMap::new(),
                role_hint: None,
                inventory: None,
                assignment: None,
                assignment_generation: req.assignment_generation,
            });
            node_id
        };

        // Registration publishes several indices. Withdraw all partial
        // contributions before the scheduler can observe a failed build.
        let result = self.install_workload(node_id, req, homes);
        match &result {
            Ok(_) => {
                self.refresh_execution_groups(node_id);
                self.registered(node_id);
            }
            Err(_) => self.retire_nodes(&[node_id], NodeLossReason::RegistrationFailed),
        }
        result
    }

    fn install_workload(
        &mut self,
        node_id: NodeId,
        req: RegisterNodeReq,
        homes: Vec<Option<crate::wire::RegistrationHome>>,
    ) -> Result<RegisterNodeReply, ClusterCacheError> {
        if let Some(pp) = req.preprocess {
            self.cluster
                .register_preprocess(node_id, req.proc_name.clone(), pp);
        }

        for r in req
            .replicas
            .iter()
            .filter_map(crate::wire::ReplicaRegistration::managed)
        {
            self.cache
                .configure_managed(&r.capabilities, r.receipt.as_ref().map(|v| &v.identity))?;
        }
        // Register deeper persistent tiers first (Storage(high) -> Storage(0) -> HostPool ->
        // HostLocal) so downstream links resolve immediately, while preserving req.host_pools
        // index alignment in the reply.
        let mut indexed_host_regs: Vec<(usize, HostPoolRegistration)> =
            req.host_pools.into_iter().enumerate().collect();
        indexed_host_regs.sort_by_key(|(_, h)| std::cmp::Reverse(h.tier));

        type RegisteredHostPool = (PoolId, Vec<(KindId, RegionId)>);
        let mut reply_host_pools: Vec<Option<RegisteredHostPool>> =
            vec![None; indexed_host_regs.len()];
        let mut staging_by_idx: Vec<Vec<(KindId, RegionId)>> =
            vec![Vec::new(); indexed_host_regs.len()];
        let mut touched_domains: HashSet<CacheDomain> = HashSet::new();

        for (orig_idx, hreg) in indexed_host_regs {
            let existing_shared = if hreg.tier >= CacheTier::HostPool {
                self.cluster.cluster_pool_for_tier(&hreg.domain, hreg.tier)
            } else {
                None
            };
            let (pool_id, regions) = if let Some(pool_id) = existing_shared {
                let regions = self.cache.attach_regions_to_pool(
                    &hreg.domain,
                    pool_id,
                    &hreg.slots_per_kind,
                )?;
                (pool_id, regions)
            } else {
                let next_pool = self
                    .cluster
                    .next_persistent_pool_after(&hreg.domain, hreg.tier);
                self.cache
                    .add_host_pool(&hreg.domain, &hreg.slots_per_kind, next_pool)?
            };
            for &(_, region) in &regions {
                self.cache.set_region_locality(region, node_id);
            }
            let metas = regions
                .iter()
                .zip(hreg.slots_per_kind.iter())
                .map(|(&(kind, rid), &(_, slots))| {
                    let exports = hreg
                        .exports
                        .iter()
                        .filter(|e| e.kind == kind)
                        .cloned()
                        .map(|mut e| {
                            e.region = rid;
                            e.node = node_id;
                            e
                        })
                        .collect();
                    RegionMeta {
                        region: rid,
                        node: node_id,
                        kind,
                        slots,
                        tier: hreg.tier,
                        scope: hreg.scope,
                        draining: false,
                        exports,
                    }
                })
                .collect();
            if existing_shared.is_some() {
                self.cluster
                    .attach_host_pool_regions(pool_id, node_id, &regions, metas);
            } else {
                self.cluster.register_host_pool(
                    HostPoolState {
                        node_id,
                        tier: hreg.tier,
                        domain: hreg.domain.clone(),
                        pool_id,
                        regions: regions.clone(),
                    },
                    metas,
                );
            }
            touched_domains.insert(hreg.domain.clone());
            reply_host_pools[orig_idx] = Some((pool_id, regions));

            if hreg.handoff_staging_slots > 0 {
                let mut every_regions = Vec::new();
                let mut handoff_regions = Vec::new();
                let mut staging_metas = Vec::new();
                for kind in hreg.domain.kinds_with(Coverage::EveryPage) {
                    let rid = self.cache.add_staging_region(
                        &hreg.domain,
                        kind,
                        hreg.handoff_staging_slots,
                    )?;
                    let exports = hreg
                        .staging_exports
                        .iter()
                        .filter(|e| e.kind == kind)
                        .cloned()
                        .map(|mut e| {
                            e.region = rid;
                            e.node = node_id;
                            e
                        })
                        .collect();
                    staging_metas.push(RegionMeta {
                        region: rid,
                        node: node_id,
                        kind,
                        slots: hreg.handoff_staging_slots,
                        tier: CacheTier::HostLocal,
                        scope: StorageScope::Local,
                        draining: false,
                        exports,
                    });
                    every_regions.push((kind, rid));
                    staging_by_idx[orig_idx].push((kind, rid));
                }
                for kind in hreg.domain.kinds_with(Coverage::Handoff) {
                    let rid = self.cache.add_staging_region(
                        &hreg.domain,
                        kind,
                        hreg.handoff_staging_slots,
                    )?;
                    let exports = hreg
                        .staging_exports
                        .iter()
                        .filter(|e| e.kind == kind)
                        .cloned()
                        .map(|mut e| {
                            e.region = rid;
                            e.node = node_id;
                            e
                        })
                        .collect();
                    staging_metas.push(RegionMeta {
                        region: rid,
                        node: node_id,
                        kind,
                        slots: hreg.handoff_staging_slots,
                        tier: CacheTier::HostLocal,
                        scope: StorageScope::Local,
                        draining: false,
                        exports,
                    });
                    handoff_regions.push((kind, rid));
                    staging_by_idx[orig_idx].push((kind, rid));
                }
                self.cluster.register_handoff_staging(
                    node_id,
                    hreg.domain.clone(),
                    hreg.handoff_staging_slots,
                    every_regions,
                    handoff_regions,
                    staging_metas,
                );
            }
        }
        let reply_host_pools: Vec<(PoolId, Vec<(KindId, RegionId)>)> = reply_host_pools
            .into_iter()
            .map(|slot| slot.expect("all host pools populated"))
            .collect();
        let reply_staging_regions: Vec<(KindId, RegionId)> =
            staging_by_idx.into_iter().flatten().collect();

        // Register dedicated host Frontier Group arenas (`HostLocal` / `HostPool`),
        // independent of regular host KV page pools (works with 0 regular host page slots).
        let mut reply_frontier_pools: Vec<(u32, Vec<(KindId, RegionId)>)> =
            Vec::with_capacity(req.frontier_pools.len());
        for freg in req.frontier_pools {
            let (fpool_id, regions) = self.cache.register_frontier_pool(
                &freg.domain,
                node_id,
                freg.tier,
                freg.groups,
                freg.group_bytes,
                freg.actual_bytes,
                &freg.kinds,
            )?;
            let metas: Vec<RegionMeta> = regions
                .iter()
                .map(|&(kind, rid)| {
                    let exports = freg
                        .exports
                        .iter()
                        .filter(|e| e.kind == kind)
                        .cloned()
                        .map(|mut e| {
                            e.region = rid;
                            e.node = node_id;
                            e
                        })
                        .collect();
                    RegionMeta {
                        region: rid,
                        node: node_id,
                        kind,
                        slots: freg.groups,
                        tier: freg.tier,
                        scope: freg.scope,
                        draining: false,
                        exports,
                    }
                })
                .collect();
            self.cluster.register_frontier_regions(node_id, metas);
            touched_domains.insert(freg.domain);
            reply_frontier_pools.push((fpool_id.0, regions));
        }

        let mut reply_replicas = Vec::with_capacity(req.replicas.len());
        for (reg, home) in req.replicas.into_iter().zip(homes) {
            let replica_id = self.cluster.alloc_replica_id();
            let ep = match &reg {
                crate::wire::ReplicaRegistration::Managed(r) => &r.ep_name,
                crate::wire::ReplicaRegistration::Leased(r)
                | crate::wire::ReplicaRegistration::Private(r) => &r.ep_name,
            };
            let placement = self
                .cluster
                .node(node_id)
                .and_then(|n| n.assignment.as_ref())
                .and_then(|a| {
                    a.replicas
                        .iter()
                        .find(|s| s.ep_name == *ep && s.execution.is_coordinator())
                })
                .map(|s| &s.execution.group.parallelism);
            let registration = self.fleet.register(node_id, replica_id, &reg, placement);
            self.bind_coordinator(node_id, ep, replica_id);
            let crate::wire::ReplicaRegistration::Managed(rreg) = reg else {
                let resources = if matches!(reg, crate::wire::ReplicaRegistration::Private(_)) {
                    crate::wire::RegisteredResources::Private
                } else {
                    crate::wire::RegisteredResources::Leased
                };
                reply_replicas.push(RegisteredReplica {
                    replica_id,
                    resources,
                });
                continue;
            };
            let domain = CacheDomain::from_capabilities(&rreg.capabilities);

            let next_pool = self.cluster.local_host_pool(node_id, &domain).or_else(|| {
                self.cluster
                    .next_persistent_pool_after(&domain, CacheTier::HostLocal)
            });

            let (workspace_pool, workspace_regions) =
                self.cache
                    .add_workspace(&domain, &rreg.slots_per_kind, next_pool)?;
            self.cache.install_extents(
                &workspace_regions,
                &rreg.slots_per_kind,
                &rreg.base_slots_per_kind,
                &rreg.active_slots_per_kind,
                rreg.role == ReplicaRole::Prefill,
            )?;
            for &region in &workspace_regions {
                self.cache.set_region_locality(region, node_id);
            }
            let metas = workspace_regions
                .iter()
                .enumerate()
                .map(|(i, &rid)| {
                    let kind = KindId(i as u16);
                    let slots = rreg.slots_per_kind[i];
                    let exports = rreg
                        .exports
                        .iter()
                        .filter(|e| e.kind == kind)
                        .cloned()
                        .map(|mut e| {
                            e.region = rid;
                            if e.node.0 == 0 {
                                e.node = node_id;
                            }
                            e
                        })
                        .collect();
                    RegionMeta {
                        region: rid,
                        node: node_id,
                        kind,
                        slots,
                        tier: CacheTier::GpuWorkspace,
                        scope: StorageScope::Local,
                        draining: false,
                        exports,
                    }
                })
                .collect();

            let free_kv_slots = self.cache.pool_available_min(workspace_pool).unwrap_or(0);
            let free_handoff_slots = self
                .cache
                .pool_handoff_available(workspace_pool)
                .unwrap_or(u32::MAX);
            touched_domains.insert(domain.clone());
            let device = rreg
                .capabilities
                .extensions
                .get("device")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| self.cluster.node(node_id)?.device_label())
                .map(str::to_owned);
            // An assignment may carry overlapping dimensions (e.g. DCP)
            // that the engine's local rank inventory cannot express.
            let placement = self
                .cluster
                .node(node_id)
                .and_then(|node| node.assignment.as_ref())
                .and_then(|assignment| {
                    assignment.replicas.iter().find(|spec| {
                        spec.ep_name == rreg.ep_name && spec.execution.is_coordinator()
                    })
                })
                .map(|spec| &spec.execution.group);
            let parallelism = match (placement, registration.as_deref()) {
                (Some(group), _) => group.parallelism.clone(),
                (None, Some(receipt)) => crate::Parallelism {
                    tp: receipt.identity.tp_size,
                    pp: receipt.identity.pp_size,
                    ..Default::default()
                },
                (None, None) => crate::Parallelism::default(),
            };
            self.cluster.register_replica(
                ReplicaState {
                    parallelism,
                    registration,
                    device,
                    role_generation: 0,
                    pending_role: None,
                    id: replica_id,
                    node_id,
                    proc_name: req.proc_name.clone(),
                    ep_name: rreg.ep_name,
                    role: rreg.role,
                    tier: rreg.tier,
                    domain,
                    capabilities: rreg.capabilities,
                    workspace_pool,
                    workspace_regions: workspace_regions.clone(),
                    load: crate::wire::ReplicaLoadReport {
                        replica_id,
                        free_kv_slots,
                        healthy: true,
                        health_state: crate::wire::ReplicaHealthState::Online { epoch: 0 },
                        ..Default::default()
                    },
                    reserved_seqs: 0,
                    reserved_kv_tokens: 0,
                    prefill_work: Default::default(),
                    free_handoff_slots,
                    healthy: true,
                    draining: false,
                    admin_draining: false,
                    replica_epoch: 0,
                    health_state: crate::wire::ReplicaHealthState::Online { epoch: 0 },
                },
                metas,
            );
            let replica = self.cluster.replica(replica_id).expect("registered");
            let mut resource = ReplicaResource::new(replica);
            if let Some(home) = home {
                resource.home_role = home.role;
                resource.home_tier = home.tier.clone();
                resource.base_role = home.role;
                resource.base_tier = home.tier;
            }
            if self.execution_group(replica_id).is_some() {
                resource.lock_both(true);
            }
            resource.node_slot = self
                .cluster
                .node(node_id)
                .and_then(|n| n.assignment.as_ref())
                .and_then(|a| a.replicas.iter().position(|r| r.ep_name == replica.ep_name))
                .unwrap_or(reply_replicas.len());
            resource.assign_tier_slot(replica.model_id(), &mut self.next_tier_slot);
            // Even a worker without checkpoint support can return an
            // early Decode reservation before its producer finishes.
            self.movement.index.insert(
                replica_id,
                movement::Incumbents::new(replica.capabilities.max_seqs),
            );
            self.resources.insert(replica_id, resource);
            self.invalidate_limits();
            reply_replicas.push(RegisteredReplica {
                replica_id,
                resources: crate::wire::RegisteredResources::Managed(
                    crate::wire::RegisteredWorkspace {
                        workspace_pool,
                        workspace_regions,
                    },
                ),
            });
        }

        for domain in touched_domains {
            self.rechain_domain(&domain);
        }

        Ok(RegisterNodeReply {
            node_id,
            host_pools: reply_host_pools,
            replicas: reply_replicas,
            prefill_assembly: self.initial_assembly,
            prefill_share_barrier: self.policy.prefill_share_barrier(),
            staging_regions: reply_staging_regions,
            frontier_pools: reply_frontier_pools,
        })
    }

    /// Registers one cluster-wide persistent pool at `tier` (`HostPool` or `Storage { priority }`)
    /// spanning regions from multiple already-registered nodes (enabling multi-destination eviction
    /// fan-out) and automatically re-chains all tiers in `domain`.
    #[allow(clippy::type_complexity)]
    pub fn register_pooled_tier(
        &mut self,
        tier: CacheTier,
        domain: CacheDomain,
        contributors: Vec<(NodeId, Vec<(KindId, u32)>, Vec<RegionExport>)>,
    ) -> Result<(PoolId, Vec<(NodeId, KindId, RegionId)>), ClusterCacheError> {
        if tier < CacheTier::HostPool {
            return Err(ClusterCacheError::Other(
                "register_pooled_tier requires HostPool or Storage tier".into(),
            ));
        }
        if domain.kinds.is_empty() || domain.kinds.len() > 64 || domain.page_tokens == 0 {
            return Err(ClusterCacheError::Other(
                "invalid pooled tier domain".into(),
            ));
        }
        for (_, _, exports) in &contributors {
            crate::cluster::validate_persistent_exports(exports, domain.kinds.len(), None)?;
        }
        let mut quotas = Vec::new();
        let mut assigned = Vec::new();
        let mut metas = Vec::new();
        let mut pool_regions = Vec::new();
        let mut first_node = NodeId(0);

        for (node_id, slots_per_kind, exports) in contributors {
            if first_node == NodeId(0) {
                first_node = node_id;
            }
            for (kind, slots) in slots_per_kind {
                let rid = self.cache.add_staging_region(&domain, kind, slots)?;
                self.cache.set_region_locality(rid, node_id);
                quotas.push((kind, rid, slots));
                assigned.push((node_id, kind, rid));
                pool_regions.push((kind, rid));
                let region_exports = exports
                    .iter()
                    .filter(|e| e.kind == kind)
                    .cloned()
                    .map(|mut e| {
                        e.region = rid;
                        e.node = node_id;
                        e
                    })
                    .collect();
                metas.push(RegionMeta {
                    region: rid,
                    node: node_id,
                    kind,
                    slots,
                    tier,
                    scope: StorageScope::Local,
                    draining: false,
                    exports: region_exports,
                });
            }
        }

        let next_pool = self.cluster.next_persistent_pool_after(&domain, tier);
        let pool_id = self
            .cache
            .add_persistent_pool_from_regions(&domain, &quotas, next_pool)?;
        self.cluster.register_host_pool(
            HostPoolState {
                node_id: first_node,
                tier,
                domain: domain.clone(),
                pool_id,
                regions: pool_regions,
            },
            metas,
        );
        self.rechain_domain(&domain);
        Ok((pool_id, assigned))
    }
}
