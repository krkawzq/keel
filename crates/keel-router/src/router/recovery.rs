//! Single-replica recovery handshake, partial GPU region invalidation, and operator recovery.
use super::*;
use crate::wire::{
    AdminReplicaRecoverReq, RecoverReplicaCmd, ReplicaHealthState, ReplicaReattachedReply,
    ReplicaReattachedReq, ReplicaRecoveryMode, ReplicaRegionsInvalidatedMsg,
};

impl<P: RouterPolicy> Router<P> {
    /// Immediately evicts ONLY the retired GPU workspace regions of a single failing replica
    /// during Tier-2 cold rebuild while preserving the host node's Host KV, Host Frontier,
    /// L3 Storage, and sibling healthy replicas.
    pub fn on_replica_regions_invalidated(&mut self, msg: ReplicaRegionsInvalidatedMsg) {
        let Some(node) = self.cluster.node(msg.node_id) else {
            return;
        };
        if node.incarnation != msg.incarnation
            || node.assignment_generation != msg.assignment_generation
            || matches!(
                node.lifecycle,
                NodeLifecycle::Failed | NodeLifecycle::Deregistered | NodeLifecycle::Stopped
            )
        {
            return;
        }
        let Some(rep) = self.cluster.replica(msg.replica_id) else {
            return;
        };
        if rep.node_id != msg.node_id || msg.replica_epoch < rep.replica_epoch {
            return;
        }
        if self.execution_group(msg.replica_id).is_some() {
            self.retire_nodes(&[msg.node_id], NodeLossReason::WorkloadExited);
            return;
        }
        let workspace_pool = rep.workspace_pool;
        self.cluster.awaiting_online.remove(&msg.replica_id);
        let retired = self.retire_replica_regions_inner(
            msg.node_id,
            msg.replica_id,
            workspace_pool,
            &msg.retired_region_ids,
        );
        if let Some(rep) = self.cluster.replica_mut(msg.replica_id) {
            rep.healthy = false;
            rep.load.healthy = false;
            if !matches!(rep.health_state, ReplicaHealthState::Quarantined { .. }) {
                rep.health_state = ReplicaHealthState::Recovering {
                    epoch: msg.replica_epoch,
                    mode: ReplicaRecoveryMode::ColdRebuild,
                    attempt: 1,
                    reason: msg.reason.clone(),
                };
                rep.load.health_state = rep.health_state.clone();
            }
            rep.load.free_kv_slots = self.cache.pool_available_min(workspace_pool).unwrap_or(0);
            rep.free_handoff_slots = self
                .cache
                .pool_handoff_available(workspace_pool)
                .unwrap_or(u32::MAX);
        }
        if obs::enabled() {
            obs::Event::new("router", "router.replica_regions_invalidated")
                .warn()
                .num("node", msg.node_id.0.into())
                .num("replica", msg.replica_id.0.into())
                .num("epoch", msg.replica_epoch)
                .num("retired_regions", retired.len() as u64)
                .text("reason", &msg.reason)
                .emit();
        }
        self.on_replica_unhealthy(msg.replica_id, &retired);
    }

    pub(super) fn retire_replica_regions_inner(
        &mut self,
        node_id: NodeId,
        replica_id: ReplicaId,
        workspace_pool: PoolId,
        region_ids: &[RegionId],
    ) -> Vec<RegionId> {
        let retired = self
            .cluster
            .retire_replica_regions(node_id, replica_id, region_ids);
        if retired.is_empty() {
            return retired;
        }
        self.management.reattached.remove(&replica_id);
        let _ = self
            .cache
            .retire_workspace_regions(workspace_pool, &retired);
        for known in self.node_known_regions.values_mut() {
            for rid in &retired {
                known.remove(rid);
            }
        }
        for survivor in self
            .cluster
            .all_nodes()
            .filter(|n| n.healthy && n.id != node_id)
        {
            self.actions.push(RouterAction::RegionFailed {
                node_id: survivor.id,
                msg: RegionFailedMsg {
                    dead_node: node_id,
                    regions: retired.clone(),
                    retired_through: None,
                },
            });
        }
        retired
    }

    /// Completes the explicit Master reconnection handshake after a single replica finishes
    /// Tier-1 hot reattach (`preserve_kv_v1`) or Tier-2 cold rebuild with fresh GPU regions.
    pub fn on_replica_reattached(
        &mut self,
        req: ReplicaReattachedReq,
    ) -> Result<ReplicaReattachedReply, String> {
        let node = self
            .cluster
            .node(req.node_id)
            .ok_or_else(|| format!("unknown node {:?}", req.node_id))?;
        if !node.healthy || node.lifecycle != NodeLifecycle::Active {
            return Err(format!(
                "node {:?} is not active (lifecycle {:?})",
                req.node_id, node.lifecycle
            ));
        }
        if node.incarnation != req.incarnation {
            return Err(format!("incarnation mismatch for node {:?}", req.node_id));
        }
        if node.assignment_generation != req.assignment_generation {
            return Err(format!(
                "assignment generation mismatch for node {:?}",
                req.node_id
            ));
        }

        let (role, domain, workspace_pool, current_epoch, current_regions) = {
            let rep = self
                .cluster
                .replica(req.replica_id)
                .ok_or_else(|| format!("unknown replica {:?}", req.replica_id))?;
            if rep.node_id != req.node_id {
                return Err(format!(
                    "replica {:?} does not belong to node {:?}",
                    req.replica_id, req.node_id
                ));
            }
            if self.execution_group(req.replica_id).is_some() {
                return Err("distributed replicas require a new group registration".into());
            }
            if req.replica_epoch < rep.load.replica_epoch {
                return Err("reattach superseded by a newer worker epoch".into());
            }
            (
                rep.role,
                rep.domain.clone(),
                rep.workspace_pool,
                rep.replica_epoch,
                rep.workspace_regions.clone(),
            )
        };

        if req.replica_epoch < current_epoch {
            return Err(format!(
                "stale replica_epoch {} < current {}",
                req.replica_epoch, current_epoch
            ));
        }
        if req.replica_epoch == current_epoch {
            // A lost RPC reply permits an identical retry. Returning IDs to
            // a different transport registration would bind unrelated memory.
            if current_regions.is_empty()
                || self
                    .management
                    .reattached
                    .get(&req.replica_id)
                    .map(Box::as_ref)
                    != Some(&req)
            {
                return Err("reattach retry does not match the installed workspace".into());
            }
            return Ok(ReplicaReattachedReply {
                replica_id: req.replica_id,
                replica_epoch: current_epoch,
                new_global_region_ids: match req.mode {
                    ReplicaRecoveryMode::HotReattach => Vec::new(),
                    ReplicaRecoveryMode::ColdRebuild => current_regions,
                },
            });
        }

        // Validate capabilities and optional engine registration receipt.
        req.capabilities
            .validate()
            .map_err(|e| format!("invalid capabilities: {e}"))?;
        if !role.supported_by(&req.capabilities) {
            return Err(format!(
                "reattached capabilities do not support role {role:?}"
            ));
        }
        if CacheDomain::from_capabilities(&req.capabilities) != domain {
            return Err("reattached replica cache domain mismatch".into());
        }
        self.cache
            .check_contract(&req.capabilities)
            .map_err(|e| e.to_string())?;
        let replica = self.cluster.replica(req.replica_id).expect("checked owner");
        match (replica.registration.as_deref(), req.receipt.as_ref()) {
            (None, None) => {}
            (Some(old), Some(new))
                if old.identity == new.identity
                    && fleet::Fleet::valid_managed_projection(new, &req.capabilities, role) => {}
            _ => return Err("inconsistent reattached engine receipt".into()),
        }
        if req.mode == ReplicaRecoveryMode::HotReattach
            && replica.capabilities.kv_kinds != req.capabilities.kv_kinds
        {
            return Err("hot reattach changed workspace layout".into());
        }

        let new_global_region_ids = match req.mode {
            ReplicaRecoveryMode::HotReattach => {
                if !req.new_region_exports.is_empty() || !req.retired_region_ids.is_empty() {
                    return Err("hot reattach cannot change workspace regions".into());
                }
                if current_regions.is_empty() {
                    return Err("cannot hot-reattach replica with retired workspace regions".into());
                }
                if !req.slots_per_kind.is_empty()
                    && (current_regions.len() != req.slots_per_kind.len()
                        || current_regions
                            .iter()
                            .zip(&req.slots_per_kind)
                            .any(|(&id, &slots)| {
                                self.cluster
                                    .region(id)
                                    .is_none_or(|meta| meta.slots != slots)
                            }))
                {
                    return Err("hot reattach changed workspace capacity".into());
                }
                // Hot recovery retains peer registrations. A larger physical
                // mapping can wait for its reserved publication, but a smaller
                // mapping cannot back the directory's existing grants.
                ClusterCache::validate_extents(
                    &req.capabilities,
                    &req.slots_per_kind,
                    &req.base_slots_per_kind,
                    &req.active_slots_per_kind,
                )
                .map_err(|e| e.to_string())?;
                for (i, &rid) in current_regions.iter().enumerate() {
                    let Some(meta) = self.cluster.region(rid) else {
                        return Err("missing hot workspace region".into());
                    };
                    let expected = self.cache.extent_bases.get(&rid).copied();
                    let reported = req
                        .base_slots_per_kind
                        .get(i)
                        .copied()
                        .filter(|&n| n < meta.slots);
                    if expected != reported {
                        return Err("hot reattach changed KV extent boundary".into());
                    }
                    if let Some(base) = expected {
                        let active = req
                            .active_slots_per_kind
                            .get(i)
                            .copied()
                            .ok_or("missing hot workspace active extent")?;
                        // Exclusion lowers the writable quota immediately. Old
                        // leases and readers can still address the closed tail.
                        if active == base {
                            let generation = self
                                .cache
                                .mapping_generation(rid)
                                .ok_or("missing hot workspace mapping")?;
                            if !self.cache.extent_drained(rid, generation) {
                                return Err("hot reattach lacks a drained KV extent".into());
                            }
                        } else if role == ReplicaRole::Prefill {
                            return Err("hot reattach changed active KV extent".into());
                        }
                    }
                }
                // A heartbeat during teardown can only close admission. The
                // fenced worker may finish reattaching before another heartbeat.
                self.fail_unhealthy_replica_requests(req.replica_id);
                Vec::new()
            }
            ReplicaRecoveryMode::ColdRebuild => {
                let schema = keel_scheduling::prefix::CacheSchema::compile(&req.capabilities)
                    .map_err(|e| e.to_string())?;
                schema
                    .validate_capacity(&req.slots_per_kind)
                    .map_err(|e| e.to_string())?;
                ClusterCache::validate_extents(
                    &req.capabilities,
                    &req.slots_per_kind,
                    &req.base_slots_per_kind,
                    &req.active_slots_per_kind,
                )
                .map_err(|e| e.to_string())?;
                crate::cluster::validate_exports(
                    &req.new_region_exports,
                    schema.kinds.len(),
                    Some(&req.capabilities),
                )
                .map_err(|e| e.to_string())?;

                self.cache
                    .configure_managed(&req.capabilities, req.receipt.as_ref().map(|v| &v.identity))
                    .map_err(|e| e.to_string())?;
                // Only a validated cold replacement may retire the old workspace.
                // An explicit invalidation can already have removed part or all of it.
                if !current_regions.is_empty() {
                    let retired = self.retire_replica_regions_inner(
                        req.node_id,
                        req.replica_id,
                        workspace_pool,
                        &current_regions,
                    );
                    if !retired.is_empty() {
                        self.on_replica_unhealthy(req.replica_id, &retired);
                    }
                }

                let new_regions = self
                    .cache
                    .replace_workspace_regions(&domain, workspace_pool, &req.slots_per_kind)
                    .map_err(|e| e.to_string())?;
                self.cache
                    .install_extents(
                        &new_regions,
                        &req.slots_per_kind,
                        &req.base_slots_per_kind,
                        &req.active_slots_per_kind,
                        role == ReplicaRole::Prefill,
                    )
                    .map_err(|e| e.to_string())?;
                let metas: Vec<RegionMeta> = new_regions
                    .iter()
                    .enumerate()
                    .map(|(i, &rid)| {
                        let kind = KindId(i as u16);
                        let slots = req.slots_per_kind[i];
                        let exports = req
                            .new_region_exports
                            .iter()
                            .filter(|e| e.kind == kind)
                            .cloned()
                            .map(|mut e| {
                                e.region = rid;
                                e.node = req.node_id;
                                e
                            })
                            .collect();
                        RegionMeta {
                            region: rid,
                            node: req.node_id,
                            kind,
                            slots,
                            tier: CacheTier::GpuWorkspace,
                            scope: StorageScope::Local,
                            draining: false,
                            exports,
                        }
                    })
                    .collect();
                self.cluster.attach_replica_regions(
                    req.node_id,
                    req.replica_id,
                    new_regions.clone(),
                    metas,
                    &req.capabilities,
                );
                // Ensure no peer thinks it already imported these brand-new global RegionIds
                // so `collect_missing_exports` delivers the fresh RDMA descriptors immediately.
                for known in self.node_known_regions.values_mut() {
                    for &rid in &new_regions {
                        known.remove(&rid);
                    }
                }
                self.rechain_domain(&domain);
                new_regions
            }
        };

        match req.mode {
            ReplicaRecoveryMode::HotReattach => {
                if let Some(pending) = self.extent_reservations.get_mut(&req.replica_id) {
                    pending.replica_epoch = req.replica_epoch;
                }
            }
            ReplicaRecoveryMode::ColdRebuild => {
                self.extent_reservations.remove(&req.replica_id);
            }
        }
        let free_kv_slots = self.cache.pool_available_min(workspace_pool).unwrap_or(0);
        let free_handoff_slots = self
            .cache
            .pool_handoff_available(workspace_pool)
            .unwrap_or(u32::MAX);
        // An RPC reply can be delayed or lost. Keep both compute and remote
        // reads closed until the node confirms that it installed this epoch.
        self.cluster.awaiting_online.insert(req.replica_id);
        let pending = ReplicaHealthState::Recovering {
            epoch: req.replica_epoch,
            mode: req.mode,
            attempt: 1,
            reason: "awaiting worker confirmation".into(),
        };

        if let Some(rep) = self.cluster.replica_mut(req.replica_id) {
            rep.capabilities = req.capabilities.clone();
            if let Some(receipt) = req.receipt.as_ref() {
                let receipt = std::sync::Arc::new(receipt.clone());
                self.fleet.update_receipt(req.replica_id, receipt.clone());
                rep.registration = Some(receipt);
            }
            rep.replica_epoch = req.replica_epoch;
            rep.health_state = pending.clone();
            rep.healthy = false;
            rep.load.healthy = false;
            rep.load.replica_epoch = req.replica_epoch;
            rep.load.health_state = pending;
            rep.load.active_seqs = 0;
            rep.load.queued_tokens = 0;
            rep.load.active_kv_tokens = 0;
            rep.load.max_kv_tokens = 0;
            rep.load.accept_rate_permille = 0;
            rep.load.effective_spec_width = 0;
            rep.load.tpot_us = 0;
            rep.load.free_kv_slots = free_kv_slots;
            rep.reserved_seqs = 0;
            rep.reserved_kv_tokens = 0;
            rep.prefill_work.clear();
            rep.load.progress_sequence = 0;
            rep.load.sched = Default::default();
            rep.free_handoff_slots = free_handoff_slots;
        }
        if let Some(res) = self.resources.get_mut(&req.replica_id) {
            res.active_prefills = 0;
            res.active_decodes = 0;
            res.active_prefill_pages = 0;
            res.active_by_group.clear();
        }
        self.invalidate_limits();
        self.decode_changed = true;
        self.prefill_changed = true;
        if !self.managed_worker_tuning {
            self.actions.push(RouterAction::UpdateReplicaSchedParams {
                node_id: req.node_id,
                cmd: crate::wire::UpdateReplicaSchedParamsCmd {
                    replica_id: req.replica_id,
                    prefill_assembly: None,
                    prefill_share_barrier: Some(self.policy.prefill_share_barrier()),
                },
            });
        }

        if obs::enabled() {
            obs::Event::new("router", "router.replica_reattached")
                .audit()
                .num("node", req.node_id.0.into())
                .num("replica", req.replica_id.0.into())
                .num("epoch", req.replica_epoch)
                .label(
                    "mode",
                    match req.mode {
                        ReplicaRecoveryMode::HotReattach => "hot_reattach",
                        ReplicaRecoveryMode::ColdRebuild => "cold_rebuild",
                    },
                )
                .num("new_regions", new_global_region_ids.len() as u64)
                .emit();
        }

        let reply = ReplicaReattachedReply {
            replica_id: req.replica_id,
            replica_epoch: req.replica_epoch,
            new_global_region_ids,
        };
        self.management
            .reattached
            .insert(req.replica_id, Box::new(req));
        Ok(reply)
    }

    /// Operator trigger (`POST /admin/v1/replicas/{id}/recover`) clearing quarantine and
    /// dispatching `RECOVER_REPLICA` to the owning active node.
    pub fn handle_admin_replica_recover(&mut self, req: AdminReplicaRecoverReq) -> AdminOpReply {
        let Some(rep) = self.cluster.replica(req.replica_id) else {
            return AdminOpReply {
                ok: false,
                node_id: None,
                lifecycle: None,
                message: format!("unknown replica {:?}", req.replica_id),
                kv_migration: None,
            };
        };
        let node_id = rep.node_id;
        let Some(node) = self.cluster.node(node_id) else {
            return AdminOpReply {
                ok: false,
                node_id: None,
                lifecycle: None,
                message: format!("unknown owning node {node_id:?}"),
                kv_migration: None,
            };
        };
        if !node.healthy || node.lifecycle != NodeLifecycle::Active {
            return AdminOpReply {
                ok: false,
                node_id: Some(node_id),
                lifecycle: Some(node.lifecycle),
                message: format!(
                    "owning node {node_id:?} is not active (healthy={}, lifecycle={:?})",
                    node.healthy, node.lifecycle
                ),
                kv_migration: None,
            };
        }
        if self.execution_group(req.replica_id).is_some() {
            return AdminOpReply {
                ok: false,
                node_id: Some(node_id),
                lifecycle: Some(node.lifecycle),
                message: "distributed recovery requires a group restart".into(),
                kv_migration: None,
            };
        }
        let cmd = RecoverReplicaCmd {
            node_id,
            incarnation: node.incarnation,
            generation: node.assignment_generation,
            replica_id: req.replica_id,
            force_cold: req.force_cold,
        };
        self.actions
            .push(RouterAction::RecoverReplica { node_id, cmd });
        if obs::enabled() {
            obs::Event::new("router", "router.replica_recover_requested")
                .audit()
                .num("node", node_id.0.into())
                .num("replica", req.replica_id.0.into())
                .flag("force_cold", req.force_cold)
                .emit();
        }
        AdminOpReply {
            ok: true,
            node_id: Some(node_id),
            lifecycle: Some(node.lifecycle),
            message: format!(
                "recovery triggered for replica {:?} (force_cold={})",
                req.replica_id, req.force_cold
            ),
            kv_migration: None,
        }
    }
}
