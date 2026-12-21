use std::time::{Duration, Instant};

use super::{AdminOpReply, ReplicaId, Router, RouterAction, RouterPolicy};
use crate::ids::NodeLifecycle;
use crate::wire::{AdminReplicaRoleReq, KvExtentAction, KvExtentQuery, SetReplicaRoleCmd};

enum ExtentReceipt {
    Shrink,
    ActivateDecode(KvExtentQuery),
    Expanded,
}

#[derive(Default)]
struct DrainCursor {
    next: u32,
    swept: bool,
}

impl DrainCursor {
    // Continue an advancing first pass without sleeping between sparse chunks.
    // After a complete pass, readers and tickets drive subsequent attempts.
    fn advance(&mut self, next: u32) -> bool {
        let progress = !self.swept && next > self.next;
        self.swept |= next == 0;
        self.next = next;
        progress
    }
}

/// Retry until the owner confirms the same generation, even if its first ACK was lost.
pub(super) struct RoleChange {
    cursors: std::collections::HashMap<crate::RegionId, DrainCursor>,
    started: Instant,
    ready: Option<Instant>,
    sent: Option<Instant>,
    pub(super) command: SetReplicaRoleCmd,
    pub(super) reason: &'static str,
    pub(super) retry_at: Option<Instant>,
    recall: Option<(Instant, usize)>,
    pub(super) evacuation: Option<super::movement::DeferredEvacuation>,
}

impl RoleChange {
    pub(super) fn deadline(&self) -> Option<Instant> {
        self.retry_at
            .into_iter()
            .chain(self.recall.map(|(due, _)| due))
            .chain(self.evacuation.map(|job| job.retry_at))
            .min()
    }
}

impl<P: RouterPolicy> Router<P> {
    /// A compatible decoder may become available after the admission fence
    /// closes. Revisit early bindings independently of exact-resume capability
    /// and movement credits. A receipt is still required before releasing D.
    fn recall_bindings(&mut self, id: ReplicaId, now: Instant) {
        let Some(op) = self.role_changes.get_mut(&id) else {
            return;
        };
        let Some((_, offset)) = op.recall.filter(|(due, _)| *due <= now) else {
            return;
        };
        op.recall = None;
        if self.bound_decode_leases.is_empty()
            || !self
                .cluster
                .replica(id)
                .is_some_and(|rep| rep.reserved_seqs != 0)
        {
            return;
        }
        let Some(index) = self.movement.index.get(&id) else {
            return;
        };
        let mut next = offset;
        let mut releases = Vec::new();
        for req in index.requests().skip(offset).take(256) {
            next += 1;
            if matches!(self.active.get(&req), Some(super::RequestState::Prefill(p))
                if p.can_release_for_role())
            {
                releases.push(req);
                if releases.len() == 8 {
                    break;
                }
            }
        }
        op.recall = Some(if next < index.len() {
            (now + Duration::from_millis(1), next)
        } else {
            (now + Duration::from_millis(50), 0)
        });
        for req in releases {
            self.release_decode_target(id, req);
        }
    }

    pub fn set_replica_role_policy(
        &mut self,
        policy: impl crate::policy::ReplicaRolePolicy + 'static,
    ) {
        self.resource_policy = None;
        self.reset_planner_limits();
        self.role_policy = Some(Box::new(policy));
        self.next_role_sample = Some(Instant::now());
    }

    pub(super) fn sample_role_policy(&mut self, now: Instant) {
        if self.role_policy.is_none() || self.next_role_sample.is_none_or(|time| now < time) {
            return;
        }
        self.next_role_sample = Some(now + Duration::from_millis(200));
        if let Some(policy) = self.role_policy.as_mut()
            && let Some(req) =
                policy.propose(now, &self.cluster, &self.prefill_queue, &self.decode_queue)
        {
            // A manual transition or a concurrent reservation can supersede
            // the sample. Wait for fresh pressure before trying again.
            self.apply_auto_role(req);
        }
    }

    /// Stop new admissions on one replica. Other replicas and all shared pools
    /// remain registered. The role is published only after the local ACK.
    pub fn request_role_change(&mut self, req: AdminReplicaRoleReq) -> Result<u64, String> {
        if let Some(policy) = self.resource_policy.as_ref() {
            policy.validate_manual_move(&self.resource_view(), &req)?;
        }
        self.enqueue_role_change(req)
    }

    pub(super) fn enqueue_role_change(&mut self, req: AdminReplicaRoleReq) -> Result<u64, String> {
        if self.migration_frozen() {
            return Err("master migration holds role changes".into());
        }
        let command = self.plan_role_change(&req)?;
        let id = req.replica_id;
        let replica = self.cluster.replica(id).ok_or("unknown replica")?;
        if !req.restart && replica.role == req.role && replica.tier == req.tier {
            return Ok(replica.role_generation);
        }
        let generation = command.generation;
        let evacuate = !req.restart
            && matches!(
                (replica.role, command.role),
                (crate::ReplicaRole::Decode, crate::ReplicaRole::Prefill)
                    | (crate::ReplicaRole::Prefill, crate::ReplicaRole::Decode)
            );
        self.publish_role_change(command)?;
        if evacuate {
            let limits = self
                .resource_policy
                .as_ref()
                .map(|policy| policy.operator_move_limits())
                .unwrap_or_default();
            self.start_evacuation(id, limits);
        }
        Ok(generation)
    }

    /// Before the first text lease, the queue still owns the compressed
    /// inputs. Check replayability without changing placement during preview.
    fn can_reassign_vision(&self, donor: &crate::ReplicaState) -> bool {
        let peers: Vec<_> = self
            .cluster
            .prefill_replicas()
            .filter(|p| {
                p.id != donor.id
                    && p.role == crate::ReplicaRole::Prefill
                    && p.is_transfer_available()
                    && p.domain == donor.domain
                    && p.capabilities
                        .has_feature(keel_engine_protocol::VISION_BATCH_V1)
                    && self
                        .cluster
                        .node(p.node_id)
                        .is_some_and(|n| n.healthy && n.lifecycle == NodeLifecycle::Active)
                    && self.resources.get(&p.id).is_some_and(|r| {
                        r.limits.prefill != Some(0) && r.limits.prefill_pages != Some(0)
                    })
                    && donor.same_handoff_class(p)
            })
            .collect();
        !peers.is_empty()
            && self
                .vision
                .iter()
                .filter(|(_, v)| v.replica == donor.id)
                .all(|(&req, _)| {
                    self.prefill_queue.get(req).is_some_and(|entry| {
                        !entry.job.media_blobs.is_empty()
                            && entry.vision.as_ref().is_some_and(|demand| {
                                peers.iter().any(|p| {
                                    !demand.exceeds(p)
                                        && entry.job.compatible(p)
                                        && self.prefill_candidate(&entry.job, p)
                                })
                            })
                    })
                })
    }

    pub(super) fn plan_role_change(
        &self,
        req: &AdminReplicaRoleReq,
    ) -> Result<SetReplicaRoleCmd, String> {
        let id = req.replica_id;
        if self.execution_group(id).is_some() {
            return Err("distributed role changes require a group placement".into());
        }
        if self.movement.targets(id) {
            return Err("inactive import on replica".into());
        }
        let replica = self.cluster.replica(id).ok_or("unknown replica")?;
        let node = self.cluster.node(replica.node_id).ok_or("unknown node")?;
        if !replica.is_transfer_available()
            || !node.healthy
            || node.lifecycle != NodeLifecycle::Active
        {
            return Err("node or replica unavailable".into());
        }
        if replica.role_generation != req.expected_generation {
            return Err("stale replica role generation".into());
        }
        if self.vision_pending_for(id)
            && (req.restart
                || replica.role != crate::ReplicaRole::Prefill
                || req.role != crate::ReplicaRole::Decode
                || !self.can_reassign_vision(replica))
        {
            return Err("replica has pending vision inputs".into());
        }
        if replica.is_draining() {
            return Err("replica draining or already switching".into());
        }
        if req.role.can_decode() != req.tier.is_some()
            || req
                .tier
                .as_ref()
                .is_some_and(|tier| tier.as_str().trim().is_empty())
        {
            return Err("decode and hybrid require a nonempty tier, prefill requires none".into());
        }
        let caps = &replica.capabilities;
        if req.restart {
            if !caps.has_feature("supervised_restart_v1") {
                return Err("slave cannot safely reattach a populated workspace".into());
            }
        } else if !profile_transition(replica, req.role) {
            if let Some(reg) = self.registration(id) {
                use crate::ReplicaRole;
                use keel_engine_protocol::ExecutionRole;
                let needed = match req.role {
                    ReplicaRole::Hybrid => ExecutionRole::Generate,
                    ReplicaRole::Prefill => ExecutionRole::Produce,
                    ReplicaRole::Decode => ExecutionRole::Consume,
                };
                if !reg.roles.contains(&needed) {
                    return Err("role not prepared".into());
                }
            }
            if !req.role.supported_by(caps) {
                return Err("engine has not prepared the required execution modes".into());
            }
        }
        let extra_config_json = if req.restart {
            self.node_assigner
                .as_ref()
                .and_then(|assigner| assigner.role_extra_config(node, req.role))
        } else {
            None
        };
        let generation = req
            .expected_generation
            .checked_add(1)
            .ok_or("role generation exhausted")?;
        if replica.role != req.role
            && replica
                .workspace_regions
                .iter()
                .any(|rid| self.cache.extent_bases.contains_key(rid))
            && (req.restart || !profile_transition(replica, req.role))
        {
            return Err("segmented workspace needs a resident profile switch".into());
        }
        let kv_extent_action = if !req.restart && profile_transition(replica, req.role) {
            if let Some((&rid, &base)) = replica
                .workspace_regions
                .iter()
                .find_map(|rid| self.cache.extent_bases.get_key_value(rid))
            {
                let total = self
                    .cluster
                    .region(rid)
                    .ok_or("missing workspace region")?
                    .slots;
                for &region in &replica.workspace_regions {
                    let meta = self
                        .cluster
                        .region(region)
                        .ok_or("missing workspace region")?;
                    if let Some(&start) = self.cache.extent_bases.get(&region)
                        && !self.cache.can_exclude_extent(region, start..meta.slots)
                    {
                        return Err("unavailable KV extent".into());
                    }
                }
                let last = replica
                    .workspace_regions
                    .iter()
                    .filter_map(|&rid| self.cluster.region(rid))
                    .flat_map(|m| &m.exports)
                    .map(|e| e.mapping_generation)
                    .max()
                    .unwrap_or(0);
                let mapping_gen = last
                    .max(
                        self.extent_reservations
                            .get(&id)
                            .map_or(0, |r| r.mapping_gen),
                    )
                    .max(
                        self.cache
                            .mapping_generation(rid)
                            .ok_or("missing KV mapping")?,
                    )
                    .checked_add(1)
                    .ok_or("mapping generation exhausted")?;
                Some(if req.role.can_decode() {
                    KvExtentAction::Expand {
                        total_slots: total,
                        mapping_gen,
                    }
                } else {
                    KvExtentAction::Shrink {
                        base_slots: base,
                        mapping_gen,
                    }
                })
            } else {
                None
            }
        } else {
            None
        };
        let command = SetReplicaRoleCmd {
            kv_extent_action,
            updated_region_exports: vec![],
            active_slots_per_kind: vec![],
            restart: req.restart,
            node_id: replica.node_id,
            incarnation: node.incarnation,
            replica_id: id,
            generation,
            role: req.role,
            tier: req.tier.clone(),
            extra_config_json,
            capabilities: None,
            receipt: None,
        };
        Ok(command)
    }

    fn publish_role_change(&mut self, command: SetReplicaRoleCmd) -> Result<(), String> {
        let id = command.replica_id;
        let generation = command.generation;
        let replica = self.cluster.replica(id).ok_or("unknown replica")?;
        let recall = replica.role == crate::ReplicaRole::Decode
            && command.role == crate::ReplicaRole::Prefill;
        if keel_observability::enabled() {
            keel_observability::Event::new("qos", "qos.rebalance")
                .label("stage", "requested")
                .num("replica", id.0.into())
                .num("generation", generation)
                .num("node", replica.node_id.0.into())
                .text(
                    "from_tier",
                    replica.tier.as_ref().map_or("", |t| t.as_str()),
                )
                .text("tier", command.tier.as_ref().map_or("", |t| t.as_str()))
                .num("active", replica.load.active_seqs.into())
                .num("reserved", replica.reserved_seqs.into())
                .num("early_bindings", self.movement.index.get(&id).into_iter()
                    .flat_map(|index| index.requests()).filter(|req| {
                        matches!(self.active.get(req), Some(super::RequestState::Prefill(p))
                            if p.binding.as_ref().and_then(|b| b.d.as_ref()).is_some_and(|d| d.replica == id))
                    }).count() as u64)
                .flag("restart", command.restart)
                .num("prefill_queued", self.prefill_queue_len() as u64)
                .num("decode_queued", self.decode_queue_len() as u64)
                .emit();
        }
        if matches!(
            command.kv_extent_action,
            Some(KvExtentAction::Shrink { .. })
        ) {
            for &rid in &replica.workspace_regions {
                if let Some(&base) = self.cache.extent_bases.get(&rid) {
                    let total = self
                        .cluster
                        .region(rid)
                        .ok_or("missing workspace region")?
                        .slots;
                    self.cache
                        .exclude_extent(rid, base..total)
                        .ok_or("unavailable KV extent")?;
                }
            }
            self.refresh_replica_free_kv_slots();
        }
        self.cluster
            .replica_mut(id)
            .ok_or("unknown replica")?
            .pending_role = Some(command.role);
        self.role_changes.insert(
            id,
            RoleChange {
                cursors: Default::default(),
                started: Instant::now(),
                ready: None,
                sent: None,
                command,
                reason: "manual",
                evacuation: None,
                recall: recall.then(|| (Instant::now(), 0)),
                retry_at: None,
            },
        );
        // Publish the admission fence before the producer can acknowledge
        // release. Existing execution retains its lease until both ends retire.
        if recall {
            self.recall_bindings(id, Instant::now());
        }
        if self.vision_pending_for(id) {
            let queued: Vec<_> = self
                .vision
                .iter()
                .filter_map(|(&req, v)| (v.replica == id).then_some(req))
                .collect();
            for req in queued {
                self.release_vision(req);
                self.deferred_prefills.remove(&req);
            }
            self.prefill_changed = true;
        }
        Ok(())
    }

    pub fn handle_admin_replica_role(&mut self, req: AdminReplicaRoleReq) -> AdminOpReply {
        let node_id = self.cluster.replica(req.replica_id).map(|r| r.node_id);
        let lifecycle = node_id.and_then(|id| self.cluster.node(id).map(|n| n.lifecycle));
        let id = req.replica_id;
        let result = self.request_role_change(req);
        if result.is_ok()
            && let Some(resource) = self.resources.get_mut(&id)
        {
            resource.lock_both(true);
        }
        AdminOpReply {
            ok: result.is_ok(),
            node_id,
            lifecycle,
            message: match result {
                Ok(generation) => format!("target role generation {generation}"),
                Err(reason) => reason,
            },
            kv_migration: None,
        }
    }

    pub(super) fn restart_pending(&self, id: ReplicaId) -> bool {
        self.role_changes
            .get(&id)
            .is_some_and(|op| op.command.restart)
    }

    /// A live indexed owner blocks immediately. The remaining cases include
    /// retired leases and handoff readers which have returned their charges.
    /// Resolve those for all due changes in a single pass, including after
    /// cancellation when a replica can have zero charged sequences.
    fn unoccupied_replicas(&self, ids: &[ReplicaId]) -> std::collections::HashSet<ReplicaId> {
        let mut clear: std::collections::HashSet<_> = ids
            .iter()
            .copied()
            .filter(|id| {
                self.movement
                    .index
                    .get(id)
                    .is_none_or(|rows| rows.len() == 0)
            })
            .collect();
        if clear.is_empty() {
            return clear;
        }
        let held = self
            .movement
            .target_replicas()
            .chain(self.retiring.values().map(|a| a.replica))
            .chain(
                self.active
                    .values()
                    .flat_map(|s| s.dependencies().filter_map(|d| d.replica)),
            )
            .chain(self.decode_queue.tiers().flat_map(|tier| {
                self.decode_queue.iter_tier(tier).filter_map(|e| {
                    (e.location != crate::HandoffLocation::OffloadedToHost)
                        .then_some(e.handoff.prefill_replica)
                })
            }));
        for id in held {
            clear.remove(&id);
            if clear.is_empty() {
                break;
            }
        }
        clear
    }

    fn drain_extents(&mut self, id: ReplicaId, more: &mut bool) -> bool {
        let Some(replica) = self.cluster.replica(id) else {
            return false;
        };
        let pool = replica.workspace_pool;
        let regions = replica.workspace_regions.clone();
        let mut ready = true;
        for rid in regions {
            if !self.cache.extent_bases.contains_key(&rid) {
                continue;
            }
            let Some(generation) = self.cache.mapping_generation(rid) else {
                return false;
            };
            if self.cache.extent_drained(rid, generation) {
                continue;
            }
            let Some(kind) = self.cluster.region(rid).map(|r| r.kind) else {
                return false;
            };
            if let Some(dst) = self.cache.pool_next(pool) {
                let Some(op) = self.role_changes.get_mut(&id) else {
                    return false;
                };
                let cursor = op.cursors.entry(rid).or_default();
                if let Ok(out) =
                    self.cache
                        .evacuate_extent(&self.cluster, rid, generation, dst, cursor.next)
                {
                    let next = if out.done_pass { 0 } else { out.next_cursor };
                    *more |=
                        cursor.advance(next) && out.blocked.is_none() && out.batches.is_empty();
                    for batch in out.batches {
                        let (region_exports, peer_addrs) =
                            self.collect_missing_exports(batch.exec_node, &batch.copies);
                        self.actions.push(RouterAction::ReclaimMove {
                            node_id: batch.exec_node,
                            cmd: crate::wire::ReclaimMoveCmd {
                                ticket: batch.ticket,
                                copies: batch.copies,
                                region_exports,
                                peer_addrs,
                            },
                        });
                    }
                    if let Some(blocked) = out.blocked {
                        self.drive_reclaim_chain(
                            crate::cache::ReclaimPlan {
                                pool: blocked,
                                kind,
                                target_free: 128,
                                max_nodes: 128,
                            },
                            0,
                        );
                    }
                }
            } else {
                let Some(op) = self.role_changes.get_mut(&id) else {
                    return false;
                };
                let cursor = op.cursors.entry(rid).or_default();
                let Some(next) = self.cache.discard_extent(rid, generation, cursor.next) else {
                    return false;
                };
                *more |= cursor.advance(next);
            }
            ready &= self.cache.extent_drained(rid, generation);
        }
        ready
    }
    pub(super) fn drive_role_changes(&mut self, now: Instant) -> bool {
        if self.role_changes.is_empty() {
            return false;
        }
        let mut more = false;
        let ids: Vec<_> = self
            .role_changes
            .iter()
            .filter(|(_, op)| op.retry_at.is_none_or(|deadline| deadline <= now))
            .map(|(&id, _)| id)
            .collect();
        let clear = self.unoccupied_replicas(&ids);
        for id in ids {
            if !self.cluster.replica(id).is_some_and(|r| r.healthy) {
                self.role_changes.remove(&id);
                self.reconcile_loan(id, false);
                if let Some(r) = self.cluster.replica_mut(id) {
                    if let Some(policy) = self.resource_policy.as_mut() {
                        policy.role_outcome(r, None);
                    }
                    r.pending_role = None;
                }
                continue;
            }
            let Some(op) = self.role_changes.get(&id) else {
                continue;
            };
            let in_place_decode_tier_switch = !op.command.restart
                && op.command.role == crate::ReplicaRole::Decode
                && self
                    .cluster
                    .replica(id)
                    .is_some_and(|r| r.role == crate::ReplicaRole::Decode);
            let draining =
                op.command.kv_extent_action.is_some() && !self.drain_extents(id, &mut more);
            let busy = draining || (!in_place_decode_tier_switch && !clear.contains(&id));
            let Some(op) = self.role_changes.get_mut(&id) else {
                continue;
            };
            if busy {
                op.retry_at = None;
                self.recall_bindings(id, now);
                self.retry_evacuation(id, now);
                continue;
            }
            op.ready.get_or_insert_with(Instant::now);
            op.evacuation = None;
            op.recall = None;
            op.retry_at = Some(now + Duration::from_millis(250));
            self.actions
                .push(RouterAction::SetReplicaRole(op.command.clone()));
        }
        more
    }

    pub(super) fn role_command_sent(&mut self, cmd: &SetReplicaRoleCmd) {
        if let Some(op) = self.role_changes.get_mut(&cmd.replica_id)
            && op.command.matches_command(cmd)
        {
            op.sent.get_or_insert_with(Instant::now);
        }
    }

    fn current_extent(&self, id: ReplicaId) -> Option<KvExtentQuery> {
        let expected = *self.extent_reservations.get(&id)?;
        let rep = self.cluster.replica(id)?;
        if rep.node_id != expected.node_id
            || rep.role != crate::ReplicaRole::Decode
            || rep.role_generation != expected.role_generation
            || rep.replica_epoch != expected.replica_epoch
            || rep.load.replica_epoch > expected.replica_epoch
            || !rep.is_transfer_available()
            || rep.is_draining()
            || self.role_changes.contains_key(&id)
            || !self.cluster.node(rep.node_id).is_some_and(|node| {
                node.healthy
                    && node.lifecycle == NodeLifecycle::Active
                    && node.incarnation == expected.incarnation
            })
        {
            return None;
        }
        Some(expected)
    }

    pub(super) fn extent_query(
        &self,
        node: crate::NodeId,
        load: &crate::wire::ReplicaLoadReport,
    ) -> Option<KvExtentQuery> {
        let query = self.current_extent(load.replica_id)?;
        let rep = self.cluster.replica(load.replica_id)?;
        (query.node_id == node
            && query.replica_epoch == load.replica_epoch
            && load.free_kv_slots > self.cache.workspace_page_budget(rep))
        .then_some(query)
    }

    pub fn on_kv_extent_expanded(&mut self, update: &crate::wire::KvExtentExpanded) {
        let id = update.replica_id;
        let received = KvExtentQuery {
            node_id: update.node_id,
            incarnation: update.incarnation,
            replica_id: id,
            role_generation: update.role_generation,
            replica_epoch: update.replica_epoch,
            mapping_gen: update.mapping_gen,
        };
        if self.current_extent(id) != Some(received) {
            return;
        }
        if self.apply_extent_receipt(
            id,
            update.mapping_gen,
            ExtentReceipt::Expanded,
            &update.active_slots_per_kind,
            &update.updated_region_exports,
        ) {
            self.invalidate_limits();
            self.decode_changed = true;
        }
    }

    fn apply_extent_receipt(
        &mut self,
        id: ReplicaId,
        generation: u64,
        receipt: ExtentReceipt,
        slots_per_kind: &[u32],
        updated: &[crate::RegionExport],
    ) -> bool {
        let Some(rep) = self.cluster.replica(id) else {
            return false;
        };
        let expand = !matches!(receipt, ExtentReceipt::Shrink);
        let require_full = matches!(receipt, ExtentReceipt::Expanded);
        if slots_per_kind.len() != rep.workspace_regions.len() {
            return false;
        }
        let mut changes = vec![];
        let mut expanded = None;
        let mut count = 0;
        for (i, &rid) in rep.workspace_regions.iter().enumerate() {
            let Some(meta) = self.cluster.region(rid) else {
                return false;
            };
            let slots = slots_per_kind[i];
            let Some(&base) = self.cache.extent_bases.get(&rid) else {
                if slots != meta.slots {
                    return false;
                }
                continue;
            };
            let full = slots == meta.slots;
            if (require_full && !full)
                || (full && !expand)
                || (!full && slots != base)
                || expanded.replace(full).is_some_and(|old| old != full)
            {
                return false;
            }
            let Some(g) = self.cache.mapping_generation(rid) else {
                return false;
            };
            if !self.cache.extent_drained(rid, g) || (full && g == u64::MAX) {
                return false;
            }
            if expand && !full && updated.is_empty() {
                if meta.exports.is_empty()
                    || meta
                        .exports
                        .iter()
                        .any(|e| e.mapping_generation >= generation)
                {
                    return false;
                }
                continue;
            }
            let exports = updated
                .iter()
                .filter(|e| e.region == rid)
                .cloned()
                .collect::<Vec<_>>();
            if exports.is_empty()
                || exports.len() != meta.exports.len()
                || meta.exports.iter().any(|old| {
                    !exports.iter().any(|e| {
                        e.rank == old.rank
                            && e.node == old.node
                            && e.kind == old.kind
                            && e.incarnation == old.incarnation
                            && e.generation == old.generation
                            && e.mapping_generation == generation
                            && generation > old.mapping_generation
                            && e.slots == old.slots
                            && e.parts == old.parts
                            && e.sharding == old.sharding
                            && !e.transport_desc.is_empty()
                            && e.transport_desc != old.transport_desc
                    })
                })
            {
                return false;
            }
            count += exports.len();
            changes.push((rid, g, exports));
        }
        if let ExtentReceipt::ActivateDecode(query) = receipt
            && expanded == Some(false)
            && updated.is_empty()
        {
            self.extent_reservations.insert(id, query);
            return true;
        }
        if count != updated.len() || changes.is_empty() {
            return false;
        }
        for (rid, g, exports) in changes {
            self.cluster.set_region_exports(rid, exports);
            self.changed_extents.insert(rid);
            for known in self.node_known_regions.values_mut() {
                known.remove(&rid);
            }
            if expanded == Some(true) {
                self.cache
                    .include_extent(rid, g, true)
                    .expect("verified extent fence");
            }
        }
        self.extent_reservations.remove(&id);
        self.refresh_replica_free_kv_slots();
        true
    }
    pub fn on_replica_role_applied(&mut self, cmd: &SetReplicaRoleCmd) {
        if self
            .role_changes
            .get(&cmd.replica_id)
            .is_some_and(|op| op.retry_at.is_some() && op.command.matches_command(cmd))
            && self
                .cluster
                .node(cmd.node_id)
                .is_some_and(|n| n.incarnation == cmd.incarnation)
        {
            let Some(rep) = self.cluster.replica(cmd.replica_id) else {
                return;
            };
            let activate = !cmd.restart && profile_transition(rep, cmd.role);
            let valid_metadata = cmd.valid_applied_metadata();
            if activate && (!valid_metadata || !valid_profile_projection(rep, cmd)) {
                // A device mutation may already have committed. Keep admissions
                // fenced until a complete matching receipt or a health fence.
                return;
            }
            let reject_reason =
                if !valid_metadata || (!cmd.restart && !activate && cmd.capabilities.is_some()) {
                    Some("invalid_applied_metadata")
                } else if let Some(new_caps) = &cmd.capabilities {
                    if !capabilities_compatible_for_role_switch(
                        &rep.capabilities,
                        &rep.domain,
                        new_caps,
                        cmd.role,
                    ) {
                        Some("incompatible_capabilities")
                    } else if self.registration(cmd.replica_id).is_some_and(|old| {
                        cmd.receipt.as_ref().is_none_or(|new| {
                            old.identity != new.identity
                                || old.cache != new.cache
                                || old.backing != new.backing
                                || old.movement != new.movement
                        })
                    }) {
                        Some("incompatible_receipt")
                    } else {
                        None
                    }
                } else {
                    None
                };
            if activate && reject_reason.is_some() {
                return;
            }
            if let Some(action) = &cmd.kv_extent_action {
                let (generation, receipt) = match action {
                    KvExtentAction::Expand { mapping_gen, .. } => (
                        *mapping_gen,
                        ExtentReceipt::ActivateDecode(KvExtentQuery {
                            node_id: cmd.node_id,
                            incarnation: cmd.incarnation,
                            replica_id: cmd.replica_id,
                            replica_epoch: rep.replica_epoch,
                            role_generation: cmd.generation,
                            mapping_gen: *mapping_gen,
                        }),
                    ),
                    KvExtentAction::Shrink { mapping_gen, .. } => {
                        (*mapping_gen, ExtentReceipt::Shrink)
                    }
                };
                if !self.apply_extent_receipt(
                    cmd.replica_id,
                    generation,
                    receipt,
                    &cmd.active_slots_per_kind,
                    &cmd.updated_region_exports,
                ) {
                    return;
                }
            }
            if let Some(reject_reason) = reject_reason {
                let op = self
                    .role_changes
                    .remove(&cmd.replica_id)
                    .expect("matching transition");
                keel_observability::Event::new("qos", "qos.rebalance")
                    .label("stage", "rejected")
                    .num("replica", cmd.replica_id.0.into())
                    .num("generation", cmd.generation)
                    .num("node", cmd.node_id.0.into())
                    .label("reason", op.reason)
                    .label("error_code", reject_reason)
                    .warn()
                    .emit();
                if let Some(r) = self.cluster.replica_mut(cmd.replica_id) {
                    if let Some(policy) = self.resource_policy.as_mut() {
                        policy.role_outcome(r, None);
                    }
                    r.pending_role = None;
                }
                self.reconcile_loan(cmd.replica_id, false);
                self.invalidate_limits();
                self.decode_changed = true;
                return;
            }
            let op = self
                .role_changes
                .remove(&cmd.replica_id)
                .expect("matching transition");
            if keel_observability::enabled() {
                let now = Instant::now();
                let mut event = keel_observability::Event::new("qos", "qos.rebalance")
                    .label("stage", "applied")
                    .num("replica", cmd.replica_id.0.into())
                    .num("generation", cmd.generation)
                    .text("tier", cmd.tier.as_ref().map_or("", |t| t.as_str()))
                    .duration("duration_us", now.saturating_duration_since(op.started))
                    .num("node", cmd.node_id.0.into())
                    .label("reason", op.reason);
                if let Some(ready) = op.ready {
                    event = event.duration("drain_us", ready.saturating_duration_since(op.started));
                    if let Some(sent) = op.sent {
                        event = event
                            .duration("delivery_us", sent.saturating_duration_since(ready))
                            .duration("ack_us", now.saturating_duration_since(sent));
                    }
                }
                event.emit();
            }
            if !cmd.restart
                && cmd.role == crate::ReplicaRole::Decode
                && cmd.kv_extent_action.is_none()
                && let Some(pending) = self.extent_reservations.get_mut(&cmd.replica_id)
            {
                pending.role_generation = cmd.generation;
            }
            // Profile switches retire all old allocations. Size the reverse
            // index for the newly acknowledged seat count.
            if activate
                && let (Some(reg), Some(caps)) = (&cmd.receipt, &cmd.capabilities)
                && reg.generation.exact_resume
            {
                self.movement.index.insert(
                    cmd.replica_id,
                    super::movement::Incumbents::new(caps.max_seqs),
                );
            }
            let receipt = self.fleet.apply_replica_role(cmd);
            self.cluster.apply_replica_role(cmd, receipt);
            self.reconcile_loan(cmd.replica_id, false);
            if let Some(planner) = self.resource_policy.as_mut()
                && let Some(rep) = self.cluster.replica(cmd.replica_id)
            {
                planner.role_outcome(rep, Some(Instant::now()));
            }
            if let Some(b) = self.resources.get_mut(&cmd.replica_id) {
                b.normal_decode_limit = None;
                b.last_role_reason = Some(op.reason.to_owned());
                b.applied_role_changes = b.applied_role_changes.saturating_add(1);
                b.limits = Default::default();
                b.manual = false;
            }
            self.invalidate_limits();
            self.decode_changed = true;
        }
    }
}

fn profile_transition(rep: &crate::ReplicaState, role: crate::ReplicaRole) -> bool {
    use crate::ReplicaRole::{Decode, Prefill};
    matches!((rep.role, role), (Prefill, Decode) | (Decode, Prefill))
        && rep.capabilities.extensions["profile_activation"].is_object()
}

fn valid_profile_projection(rep: &crate::ReplicaState, cmd: &SetReplicaRoleCmd) -> bool {
    use keel_engine_protocol::{ExecMode, ExecutionRole, ExecutionSpec, VISION_BATCH_V1};
    let (Some(caps), Some(reg)) = (&cmd.capabilities, &cmd.receipt) else {
        return false;
    };
    let envelope = &rep.capabilities.extensions["profile_activation"];
    let ExecutionSpec::Step(step) = &reg.execution else {
        return false;
    };
    let decode = cmd.role.can_decode();
    let limits = &envelope[if decode { "decode" } else { "prefill" }];
    caps.extensions["profile_activation"] == *envelope
        && (limits.is_null()
            || *limits == serde_json::json!([caps.max_batch_tokens, caps.max_seqs]))
        && (1..=envelope["rows"].as_u64().unwrap_or(0)).contains(&u64::from(caps.max_batch_tokens))
        && u64::from(caps.max_seqs) <= envelope["members"].as_u64().unwrap_or(0)
        && caps.has_feature(VISION_BATCH_V1)
            == (cmd.role.can_prefill() && envelope["vision"] == true)
        && reg.roles
            == [if cmd.role.can_decode() {
                ExecutionRole::Consume
            } else {
                ExecutionRole::Produce
            }]
        && caps.modes.iter().all(|m| {
            if cmd.role.can_decode() {
                matches!(
                    m,
                    ExecMode::Decode | ExecMode::SpecDraft | ExecMode::SpecVerify
                )
            } else {
                matches!(m, ExecMode::Prefill | ExecMode::ChunkedPrefill)
            }
        })
        && reg.captured_shapes.as_ref().is_some_and(|shapes| {
            shapes == &step.shapes
                && (!decode
                    || envelope["require_decode_graph"] != true
                    || shapes.iter().any(|s| s.mode == ExecMode::Decode))
                && shapes.iter().all(|s| {
                    caps.modes.contains(&s.mode)
                        && (1..=caps.max_seqs).contains(&s.member_count)
                        && (1..=caps.max_batch_tokens).contains(&s.token_rows)
                        && s.context_class <= u64::from(reg.limits.max_context_tokens)
                })
        })
}

fn capabilities_compatible_for_role_switch(
    old: &keel_engine_protocol::Capabilities,
    old_domain: &crate::CacheDomain,
    new: &keel_engine_protocol::Capabilities,
    target_role: crate::ReplicaRole,
) -> bool {
    if new.validate().is_err() || !target_role.supported_by(new) {
        return false;
    }
    if old.protocol_version != new.protocol_version
        || old.model_id != new.model_id
        || old.cache_compat != new.cache_compat
        || old.page_tokens != new.page_tokens
        || old.vocab_size != new.vocab_size
        || old.kv_kinds != new.kv_kinds
        || old.handoff_tag() != new.handoff_tag()
        || crate::CacheDomain::from_capabilities(new) != *old_domain
    {
        return false;
    }
    true
}

impl SetReplicaRoleCmd {
    /// A changed projection must carry both halves of the committed engine state.
    pub fn valid_applied_metadata(&self) -> bool {
        if !self.restart && self.capabilities.is_none() {
            return self.receipt.is_none();
        }
        let (Some(new), Some(r)) = (&self.capabilities, &self.receipt) else {
            return false;
        };
        new.validate().is_ok() && super::fleet::Fleet::valid_managed_projection(r, new, self.role)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::default_policy;
    use crate::{IncarnationId, NodeId, ReplicaRole, RouterConfig, wire::RegisterNodeReq};

    #[test]
    fn first_role_delivery_survives_retries_and_outdated_receipts() {
        let mut router = Router::new(default_policy(), RouterConfig::default());
        let reply = router
            .register_node(test_registration(), None, None)
            .unwrap();
        let id = reply.replicas[0].replica_id;
        router
            .request_role_change(AdminReplicaRoleReq {
                restart: false,
                replica_id: id,
                expected_generation: 0,
                role: ReplicaRole::Prefill,
                tier: None,
            })
            .unwrap();
        router.step();
        let change = &router.role_changes[&id];
        assert!(change.ready.is_some() && change.sent.is_none());
        let retry = change.retry_at.unwrap();
        let mut ack = change.command.clone();
        let _ = router.take_actions();
        let sent = router.role_changes[&id].sent.unwrap();
        router.drive_role_changes(retry);
        let _ = router.take_actions();
        assert_eq!(router.role_changes[&id].sent, Some(sent));
        ack.generation += 1;
        router.on_replica_role_applied(&ack);
        assert_eq!(router.role_changes[&id].sent, Some(sent));
        ack.generation -= 1;
        router.on_replica_role_applied(&ack);
        assert!(!router.role_changes.contains_key(&id));
        assert_eq!(
            router.cluster.replica(id).unwrap().role,
            ReplicaRole::Prefill
        );
    }

    #[test]
    fn sparse_drain_yields_only_for_an_advancing_first_sweep() {
        let mut cursor = DrainCursor::default();
        for i in 1..48 {
            assert!(cursor.advance(491_520 + 4096 * i));
        }
        assert!(!cursor.advance(0));
        assert!(!cursor.advance(495_616));
        assert!(!cursor.advance(495_616));
    }

    #[test]
    fn acknowledgement_must_match_the_instruction_and_metadata_shape() {
        let mut cmd = SetReplicaRoleCmd {
            kv_extent_action: None,
            updated_region_exports: vec![],
            active_slots_per_kind: vec![],
            restart: true,
            replica_id: ReplicaId(1),
            node_id: NodeId(2),
            generation: 3,
            incarnation: IncarnationId(4),
            role: ReplicaRole::Prefill,
            tier: None,
            extra_config_json: Some("{}".into()),
            capabilities: None,
            receipt: None,
        };
        assert!(!cmd.valid_applied_metadata());
        let mut reply = cmd.clone();
        reply.capabilities = Some(
            serde_json::from_value(serde_json::json!({
                "protocol_version": 1, "engine_name": "test", "build_id": "test",
                "model_id": "model", "cache_compat": "00000000000000000000000000000000",
                "page_tokens": 4, "vocab_size": 8, "max_seqs": 1, "max_batch_tokens": 4,
                "max_queue_depth": 1, "modes": [], "kv_kinds": []
            }))
            .unwrap(),
        );
        assert!(cmd.matches_command(&reply));
        assert!(!reply.valid_applied_metadata());
        reply.extra_config_json = None;
        assert!(!cmd.matches_command(&reply));
        cmd.restart = false;
        cmd.extra_config_json = None;
        reply.restart = false;
        assert!(cmd.valid_applied_metadata());
        assert!(!reply.valid_applied_metadata());
    }

    fn test_registration() -> RegisterNodeReq {
        use keel_engine_protocol::{
            Capabilities, Coverage, ExecMode, KindId, KvKindSpec, KvLayout, KvRankSpec,
            PROTOCOL_VERSION, PartSpec,
        };

        let caps = Capabilities {
            scheduling: Default::default(),
            replay: None,
            protocol_version: PROTOCOL_VERSION,
            engine_name: "test".into(),
            build_id: "test".into(),
            model_id: "model".into(),
            cache_compat: format!("{:032x}", 0x1234u128),
            page_tokens: 4,
            vocab_size: 8,
            max_seqs: 2,
            max_batch_tokens: 16,
            max_queue_depth: 2,
            modes: vec![ExecMode::Prefill, ExecMode::Decode, ExecMode::Mixed],
            features: vec!["supervised_restart_v1".into()],
            kv_kinds: vec![KvKindSpec {
                schema: Default::default(),
                id: KindId(0),
                name: "kv".into(),
                coverage: Coverage::EveryPage,
                ranks: vec![KvRankSpec {
                    rank: 0,
                    gpu_uuid: None,
                    gpu_ordinal: Some(0),
                    numa: Some(0),
                    slot_bytes: 64,
                    parts: vec![PartSpec { offset: 0, len: 64 }],
                    layout: KvLayout::LayerMajor,
                    part_ids: vec![],
                    dtype: "u8".into(),
                    packing: "plain".into(),
                }],
            }],
            buckets: vec![],
            extensions: serde_json::Value::Null,
        };
        RegisterNodeReq {
            node_id: None,
            incarnation: IncarnationId(1),
            assignment_generation: 0,
            proc_name: "node-0".into(),
            control_ep: "node-0".into(),
            link_addr: None,
            transport_peer_addr: "127.0.0.1:0".into(),
            host_mem_bytes: 0,
            preprocess: None,
            host_pools: vec![],
            frontier_pools: vec![],
            replicas: vec![crate::wire::ReplicaRegistration::Managed(
                crate::wire::ManagedRegistration {
                    base_slots_per_kind: vec![],
                    active_slots_per_kind: vec![],
                    ep_name: "rep-0".into(),
                    role: ReplicaRole::Hybrid,
                    tier: Some(crate::TierId::new("t0")),
                    capabilities: caps,
                    receipt: None,
                    slots_per_kind: vec![4],
                    exports: vec![],
                },
            )],
        }
    }

    #[test]
    fn extent_query_follows_hot_workspace_until_cold_replacement() {
        use crate::wire::{
            ReplicaHealthState, ReplicaLoadReport, ReplicaReattachedReq, ReplicaRecoveryMode,
        };
        let mut router = Router::new(default_policy(), RouterConfig::default());
        let mut req = test_registration();
        let crate::wire::ReplicaRegistration::Managed(managed) = &mut req.replicas[0] else {
            unreachable!()
        };
        managed.role = ReplicaRole::Decode;
        managed.base_slots_per_kind = vec![2];
        managed.active_slots_per_kind = vec![2];
        let capabilities = managed.capabilities.clone();
        let reply = router.register_node(req, None, None).unwrap();
        let id = reply.replicas[0].replica_id;
        let node = reply.node_id;
        let query = KvExtentQuery {
            node_id: node,
            incarnation: IncarnationId(1),
            replica_id: id,
            replica_epoch: 0,
            role_generation: 0,
            mapping_gen: 3,
        };
        router.extent_reservations.insert(id, query);
        let mut load = ReplicaLoadReport {
            replica_id: id,
            healthy: true,
            free_kv_slots: 2,
            ..Default::default()
        };
        assert_eq!(router.extent_query(node, &load), None);
        load.free_kv_slots = 4;
        assert_eq!(router.extent_query(node, &load), Some(query));
        let mut recovery = ReplicaReattachedReq {
            node_id: node,
            incarnation: query.incarnation,
            assignment_generation: 0,
            replica_id: id,
            replica_epoch: 1,
            mode: ReplicaRecoveryMode::HotReattach,
            capabilities,
            receipt: None,
            slots_per_kind: vec![4],
            base_slots_per_kind: vec![2],
            active_slots_per_kind: vec![4],
            retired_region_ids: vec![],
            new_region_exports: vec![],
        };
        let mut stale = recovery.clone();
        stale.base_slots_per_kind[0] = 1;
        assert!(router.on_replica_reattached(stale).is_err());
        let mut stale = recovery.clone();
        stale.active_slots_per_kind.clear();
        assert!(router.on_replica_reattached(stale).is_err());
        assert_eq!(router.extent_query(node, &load), Some(query));
        router.on_replica_reattached(recovery.clone()).unwrap();
        load.replica_epoch = 1;
        load.health_state = ReplicaHealthState::Online { epoch: 1 };
        assert_eq!(router.extent_query(node, &load), None);
        router.apply_heartbeat(&crate::wire::NodeHeartbeatMsg {
            node_id: node,
            incarnation: query.incarnation,
            generation: 0,
            replicas: vec![load.clone()],
            group_usage: vec![],
            preprocess: None,
            transfer_lanes: Default::default(),
        });
        assert_eq!(
            router.extent_query(node, &load),
            Some(KvExtentQuery {
                replica_epoch: 1,
                ..query
            })
        );
        let region = router.cluster.replica(id).unwrap().workspace_regions[0];
        let g = router.cache.mapping_generation(region).unwrap();
        router.cache.include_extent(region, g, true).unwrap();
        let mut stale = recovery.clone();
        stale.replica_epoch = 2;
        stale.active_slots_per_kind[0] = 2;
        assert!(router.on_replica_reattached(stale).is_err());
        assert_eq!(router.cluster.replica(id).unwrap().replica_epoch, 1);
        let rep = router.cluster.replica(id).unwrap();
        let pool = rep.workspace_pool;
        let lease = router
            .cache
            .admit(
                &router.cluster,
                &crate::cache::AdmitParams {
                    domain: &rep.domain,
                    workspace: pool,
                    dst_node: node,
                    keys: &[],
                    max_use_pages: 0,
                    need_boundary: &[],
                    total_pages: 4,
                    private_slots: &[],
                    snapshots: None,
                    accounted_pages: 4,
                },
                |_, _| None,
            )
            .unwrap()
            .lease;
        let g = router.cache.exclude_extent(region, 2..4).unwrap();
        assert_eq!(
            router
                .cache
                .pool_kind_quota(pool, keel_engine_protocol::KindId(0)),
            Some(2)
        );
        assert!(!router.cache.extent_drained(region, g));
        let mut shrinking = recovery.clone();
        shrinking.replica_epoch = 2;
        shrinking.active_slots_per_kind[0] = 2;
        assert!(router.on_replica_reattached(shrinking).is_err());
        assert_eq!(router.cluster.replica(id).unwrap().replica_epoch, 1);
        router.cache.release(lease).unwrap();
        assert!(router.cache.extent_drained(region, g));
        recovery.mode = ReplicaRecoveryMode::ColdRebuild;
        recovery.replica_epoch = 2;
        router.on_replica_reattached(recovery).unwrap();
        assert!(!router.extent_reservations.contains_key(&id));
    }

    #[test]
    fn incompatible_role_applied_ack_clears_pending_transition_instead_of_retrying() {
        let mut router = Router::new(default_policy(), RouterConfig::default());
        let req = test_registration();
        let reply = router.register_node(req, None, None).unwrap();
        let rid = reply.replicas[0].replica_id;
        let mut caps = router.cluster().replica(rid).unwrap().capabilities.clone();
        router
            .request_role_change(AdminReplicaRoleReq {
                restart: true,
                replica_id: rid,
                expected_generation: 0,
                role: ReplicaRole::Decode,
                tier: Some(crate::TierId::new("t0")),
            })
            .unwrap();
        router.step();
        let mut ack = router
            .take_actions()
            .into_iter()
            .find_map(|a| match a {
                RouterAction::SetReplicaRole(cmd) => Some(cmd),
                _ => None,
            })
            .expect("SetReplicaRole dispatched");
        // Corrupt capabilities so the ACK is incompatible with the registered replica.
        caps.vocab_size += 1;
        ack.capabilities = Some(caps);
        router.on_replica_role_applied(&ack);
        assert!(
            !router.role_changes.contains_key(&rid),
            "incompatible ACK must clear pending role_changes entry"
        );
        assert_eq!(router.cluster().replica(rid).unwrap().pending_role, None);
    }
}
