//! An instance leaves placement before its requests are considered for replay.
//! A later hello may replace its name while transport holds still exist.
use super::*;
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

/// Completed records are a diagnostic window. Pending I/O is never evicted.
const HISTORY: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeLossReason {
    PeerDisconnected,
    HeartbeatTimeout,
    StopTimeout,
    WorkloadExited,
    RegistrationFailed,
    TransportAccessLost,
    Superseded,
    Administrative,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetirementReport {
    pub node_id: NodeId,
    pub incarnation: IncarnationId,
    pub generation: u64,
    pub name: String,
    pub reason: NodeLossReason,
    pub retired_at_ms: u64,
    pub replicas_removed: usize,
    pub regions_removed: usize,
    pub cache_copies_lost: u64,
    pub cache_pages_removed: u64,
    pub leases_broken: u64,
    pub requests_retried: u64,
    pub requests_failed: u64,
    pub requests_cancelled: u64,
    pub pending_transfers: usize,
    pub pending_leases: usize,
    pub pending_io: usize,
    /// The original session acknowledged a stop after its deadline. This is
    /// a lifecycle observation and does not certify physical I/O completion.
    #[serde(default)]
    pub late_stop_ack: bool,
}

impl RetirementReport {
    fn new(
        node: &NodeState,
        reason: NodeLossReason,
        replicas_removed: usize,
        regions_removed: usize,
        loss: crate::cache::RegionLoss,
    ) -> Self {
        Self {
            node_id: node.id,
            incarnation: node.incarnation,
            generation: node.assignment_generation,
            name: node.name.clone(),
            reason,
            retired_at_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
            replicas_removed,
            regions_removed,
            cache_copies_lost: loss.copies_lost,
            cache_pages_removed: loss.pages_removed,
            leases_broken: loss.leases_broken,
            requests_retried: 0,
            requests_failed: 0,
            requests_cancelled: 0,
            pending_transfers: 0,
            pending_leases: 0,
            pending_io: 0,
            late_stop_ack: false,
        }
    }

    fn key(&self) -> (NodeId, IncarnationId, u64) {
        (self.node_id, self.incarnation, self.generation)
    }
}

impl<P: RouterPolicy> Router<P> {
    pub fn on_node_down(&mut self, node_id: NodeId) {
        self.retire_nodes(&[node_id], NodeLossReason::PeerDisconnected);
    }

    /// Withdraw the full failure set together. A request spanning multiple
    /// failed instances must be resolved once, using only surviving resources.
    pub fn retire_nodes(&mut self, nodes: &[NodeId], reason: NodeLossReason) {
        // A retained plan is reusable for an explicit start, but stopped
        // processes no longer depend on one another for failure isolation.
        let mut lost = self.execution_cohort(
            &nodes
                .iter()
                .copied()
                .filter(|id| {
                    self.cluster
                        .node(*id)
                        .is_some_and(|n| n.lifecycle != NodeLifecycle::Stopped)
                })
                .collect::<Vec<_>>(),
        );
        lost.extend_from_slice(nodes);
        lost.sort_unstable();
        lost.dedup();
        lost.retain(|&id| {
            self.cluster.node(id).is_some_and(|node| {
                !matches!(
                    node.lifecycle,
                    NodeLifecycle::Failed | NodeLifecycle::Deregistered
                )
            })
        });
        if lost.is_empty() {
            return;
        }
        self.heartbeat_check = None;
        let mut removed = Vec::with_capacity(lost.len());
        for &id in &lost {
            if self.distributed_assignment(id).is_some()
                && let Some(node) = self.cluster.node(id)
                && let Some(target_addr) = node.control_addr
            {
                self.actions.push(RouterAction::FenceNode {
                    target_addr,
                    msg: FenceNodeMsg {
                        node_id: id,
                        incarnation: node.incarnation,
                        reason: format!("execution group retired: {reason:?}"),
                    },
                });
            }
            self.withdraw_services(id);
            let (regions, replicas) = self.cluster.mark_node_down(id);
            self.fence_io(id);
            removed.push((id, regions, replicas));
        }

        let mut domains = HashSet::new();
        let mut reports = Vec::with_capacity(removed.len());
        for (id, regions, replicas) in removed {
            self.record_loss(id, reason);
            self.migrations.remove_node(id);
            let loss = self.withdraw_cache(id, &regions, &mut domains);
            self.forget_resources(&replicas);
            let node = self.cluster.node_mut(id).expect("retired instance");
            node.inventory = None;
            node.assignment = None;
            reports.push(RetirementReport::new(
                node,
                reason,
                replicas.len(),
                regions.len(),
                loss,
            ));
        }
        self.repair_after_withdrawal(&lost, domains);
        let counts = self.recover_node_requests(&lost);
        for mut report in reports {
            if let Some(c) = counts.get(&report.node_id) {
                report.requests_retried = c.retried;
                report.requests_failed = c.failed;
                report.requests_cancelled = c.cancelled;
            }
            let node = report.node_id;
            self.node_event(node, ClusterEventKind::NodeRetired, "");
            self.archive_retirement(report);
        }

        // Embedded dispatch can still have local, unsent actions at loss.
        self.actions.retain(|action| {
            !matches!(action_target(action), ActionTarget::Node(id) if lost.binary_search(&id).is_ok())
        });
        self.prune_retirements();
    }

    fn archive_retirement(&mut self, report: RetirementReport) {
        let node = report.node_id;
        // A forced stop can be followed by the loss of its idle agent.
        // Preserve the original loss counts for this workload generation.
        if let Some(existing) = self
            .io_fences
            .retired
            .iter_mut()
            .find(|r| r.key() == report.key())
        {
            existing.reason = report.reason;
            return;
        }
        if obs::enabled() {
            let reason = match report.reason {
                NodeLossReason::PeerDisconnected => "peer_disconnected",
                NodeLossReason::HeartbeatTimeout => "heartbeat_timeout",
                NodeLossReason::StopTimeout => "stop_timeout",
                NodeLossReason::WorkloadExited => "workload_exited",
                NodeLossReason::RegistrationFailed => "registration_failed",
                NodeLossReason::TransportAccessLost => "transport_access_lost",
                NodeLossReason::Superseded => "superseded",
                NodeLossReason::Administrative => "administrative",
            };
            obs::Event::new("router", "router.retirement")
                .audit()
                .num("master_epoch", self.master_epoch())
                .num("node", node.0.into())
                .num("incarnation", report.incarnation.0)
                .num("assignment_generation", report.generation)
                .label("reason", reason)
                .num("requests_failed", report.requests_failed)
                .num("requests_retried", report.requests_retried)
                .num("requests_cancelled", report.requests_cancelled)
                .num("leases_broken", report.leases_broken)
                .num("cache_pages_removed", report.cache_pages_removed)
                .num("pending_io", self.unfenced_operations(node) as u64)
                .emit();
        }
        self.io_fences.retired.push_back(report);
        if self.unfenced_operations(node) > 0 {
            self.node_event(node, ClusterEventKind::IoFencePending, "");
        } else {
            self.io_fences.forget_empty(node);
        }
    }

    fn retirement_pending(&self, r: &RetirementReport) -> (usize, usize) {
        if self
            .fence_target(r.node_id)
            .is_some_and(|t| r.key() == (t.node_id, t.incarnation, t.generation))
        {
            self.io_fences.pending(r.node_id)
        } else {
            (0, 0)
        }
    }

    /// Collect the latest transport obligations even when a replacement has
    /// already taken over the logical name and the old node entry is gone.
    pub fn retired_nodes(&self) -> Vec<RetirementReport> {
        self.io_fences
            .retired
            .iter()
            .rev()
            .cloned()
            .map(|mut r| {
                (r.pending_transfers, r.pending_leases) = self.retirement_pending(&r);
                r.pending_io = r.pending_transfers + r.pending_leases;
                r
            })
            .collect()
    }

    pub(super) fn prune_retirements(&mut self) {
        self.cache.reclaim_idle_directories();
        if self.io_fences.retired.len() <= HISTORY {
            return;
        }
        let mut completed = 0;
        let mut expired = HashSet::new();
        for report in self.io_fences.retired.iter().rev() {
            if self.retirement_pending(report) == (0, 0) {
                completed += 1;
                if completed > HISTORY {
                    expired.insert(report.key());
                }
            }
        }
        self.io_fences
            .retired
            .retain(|r| !expired.contains(&r.key()));
        for (id, incarnation, generation) in expired {
            if self
                .fence_target(id)
                .is_some_and(|t| t.incarnation == incarnation && t.generation == generation)
            {
                self.io_fences.forget_empty(id);
            }
            if self.cluster.node(id).is_some_and(|node| {
                node.lifecycle == NodeLifecycle::Failed
                    && node.incarnation == incarnation
                    && node.assignment_generation == generation
            }) {
                self.cluster.remove_node(id);
            }
        }
    }

    /// Planned stops share directory repair and role withdrawal with failures.
    /// The managed session survives so it can receive a new assignment.
    pub(super) fn detach_node_regions_and_workloads(&mut self, node_id: NodeId) -> bool {
        self.withdraw_services(node_id);
        let had_preprocess = self.cluster.preprocess_worker(node_id).is_some();
        let (regions, replicas) = self.cluster.clear_node_workloads(node_id);
        self.forget_resources(&replicas);
        let mut domains = HashSet::new();
        let loss = self.withdraw_cache(node_id, &regions, &mut domains);
        self.repair_after_withdrawal(&[node_id], domains);
        if self.unfenced_operations(node_id) > 0 {
            let node = self.cluster.node(node_id).expect("fenced workload");
            self.archive_retirement(RetirementReport::new(
                node,
                NodeLossReason::Administrative,
                replicas.len(),
                regions.len(),
                loss,
            ));
        } else {
            self.io_fences.forget_empty(node_id);
        }
        self.prune_retirements();
        !regions.is_empty() || !replicas.is_empty() || had_preprocess
    }

    fn withdraw_services(&mut self, id: NodeId) {
        self.executions.forget(id);
        self.fence_native(id);
        let Some(node) = self.cluster.node(id) else {
            return;
        };
        for rid in &node.replica_ids {
            self.management.reattached.remove(rid);
            if let Some(replica) = self.cluster.replica(*rid) {
                self.cache.withdraw_empty_workspace(replica.workspace_pool);
            }
        }
        // A delayed disconnect may refer to a process name already reused.
        if self.cluster.node_by_proc(&node.proc_name) == Some(id) {
            self.chunks.detach(&node.proc_name);
        }
        if let Some(policy) = self.resource_policy.as_mut() {
            for &rid in &node.replica_ids {
                if self.role_changes.contains_key(&rid)
                    && let Some(replica) = self.cluster.replica(rid)
                {
                    policy.role_outcome(replica, None);
                }
            }
        }
        self.node_known_regions.remove(&id);
        if let Some((_, prev)) = self.node_transfer_lanes.remove(&id) {
            Self::fold_retired_transfer_lanes(&mut self.retired_transfer_lanes, prev);
        }
    }

    fn withdraw_cache(
        &mut self,
        id: NodeId,
        regions: &[RegionId],
        domains: &mut HashSet<CacheDomain>,
    ) -> crate::cache::RegionLoss {
        for &region in regions {
            if let Some(domain) = self.cache.region_domain(region) {
                domains.insert(domain.clone());
            }
        }
        // Invalidate host frontier pools/groups owned by the departing node first,
        // quarantining allocations until transfer fences complete.
        self.cache.invalidate_frontier_node(id, true);
        let loss = self.cache.withdraw_regions(regions);
        // A follower may own physical shards but no logical regions.
        if !regions.is_empty() || self.distributed_assignment(id).is_some() {
            let owner = self.cluster.node(id).expect("retiring workload");
            let through = (
                owner.incarnation.0.max(1),
                u32::try_from(owner.assignment_generation.max(1)).unwrap_or(u32::MAX),
            );
            for known in self.node_known_regions.values_mut() {
                for region in regions {
                    known.remove(region);
                }
            }
            for survivor in self
                .cluster
                .all_nodes()
                .filter(|node| node.healthy && node.id != id)
            {
                self.actions.push(RouterAction::RegionFailed {
                    node_id: survivor.id,
                    msg: RegionFailedMsg {
                        dead_node: id,
                        regions: regions.to_vec(),
                        retired_through: Some(through),
                    },
                });
            }
        }
        loss
    }

    fn repair_after_withdrawal(&mut self, lost: &[NodeId], domains: HashSet<CacheDomain>) {
        self.shared_waiters.retain(|_, waiters| {
            waiters.retain(|(node, _)| lost.binary_search(node).is_err());
            !waiters.is_empty()
        });
        self.blocked_waiters.retain(|&pool, waiters| {
            let writable = self
                .cluster
                .host_pool(pool)
                .is_some_and(|hp| self.cluster.is_host_pool_healthy(hp));
            waiters.retain(|(plan, _)| self.cache.pool_quota(plan.pool).is_some());
            writable && !waiters.is_empty()
        });
        self.reclaim_backoff
            .retain(|&pool, _| self.cache.pool_quota(pool).is_some());
        for domain in domains {
            self.rechain_domain(&domain);
        }
    }
}
