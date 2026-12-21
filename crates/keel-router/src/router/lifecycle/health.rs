use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConnectivityState {
    Connected,
    Suspect,
    Lost,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkloadState {
    Empty,
    Starting,
    Running,
    Stopping,
    Stopped,
    Failed,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdmissionState {
    Enabled,
    Cordoned,
    Draining,
    Paused,
    Disabled,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HealthState {
    Unknown,
    Healthy,
    Degraded,
    Unhealthy,
    Quarantined,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheAccess {
    ReadWrite,
    ReadOnly,
    Evacuating,
    Offline,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeRuntimeState {
    pub connectivity: ConnectivityState,
    pub workload: WorkloadState,
    pub admission: AdmissionState,
    pub health: HealthState,
    pub cache: CacheAccess,
    pub blockers: Vec<String>,
}

impl NodeState {
    pub fn can_accept_compute(&self) -> bool {
        self.healthy && self.lifecycle == NodeLifecycle::Active && !self.replica_ids.is_empty()
    }
    pub fn can_change_assignment(&self) -> bool {
        self.lifecycle == NodeLifecycle::Stopped
            && self.replica_ids.is_empty()
            && self.region_ids.is_empty()
    }
}

impl<P: RouterPolicy> Router<P> {
    pub fn runtime_state(&self, n: &NodeState) -> NodeRuntimeState {
        use NodeLifecycle::*;
        let lost = matches!(n.lifecycle, Failed | Deregistered);
        let connectivity = if lost {
            ConnectivityState::Lost
        } else if self.management.suspect.contains_key(&n.id) {
            ConnectivityState::Suspect
        } else {
            ConnectivityState::Connected
        };
        let workload = match n.lifecycle {
            Failed => WorkloadState::Failed,
            Starting => WorkloadState::Starting,
            Stopping => WorkloadState::Stopping,
            Stopped if n.assignment_generation == 0 => WorkloadState::Empty,
            Stopped | Deregistered => WorkloadState::Stopped,
            _ => WorkloadState::Running,
        };
        let admission = match n.lifecycle {
            Active if n.healthy => AdmissionState::Enabled,
            Cordoned => AdmissionState::Cordoned,
            Paused => AdmissionState::Paused,
            Draining => AdmissionState::Draining,
            _ => AdmissionState::Disabled,
        };
        let bad = n
            .replica_ids
            .iter()
            .filter(|id| self.cluster.replica(**id).is_none_or(|r| !r.healthy))
            .count();
        let health = if self.unfenced_operations(n.id) > 0 {
            HealthState::Quarantined
        } else if lost || (bad > 0 && bad == n.replica_ids.len()) {
            HealthState::Unhealthy
        } else if !n.healthy {
            HealthState::Unknown
        } else if bad > 0 || connectivity == ConnectivityState::Suspect {
            HealthState::Degraded
        } else {
            HealthState::Healthy
        };
        let mut regions = self.dependent_regions(n).peekable();
        let cache = if !n.healthy || self.cluster.frozen.contains(&n.id) || regions.peek().is_none()
        {
            CacheAccess::Offline
        } else if self
            .migrations
            .progress(n.id)
            .is_some_and(|p| p.active && p.mode == crate::MigrationMode::Evacuate)
        {
            CacheAccess::Evacuating
        } else if regions.all(|r| self.cache.is_region_draining(r)) {
            CacheAccess::ReadOnly
        } else {
            CacheAccess::ReadWrite
        };
        let mut blockers = Vec::new();
        if self.distributed_assignment(n.id).is_some()
            && self.execution_cohort(&[n.id]).into_iter().any(|id| {
                self.cluster
                    .node(id)
                    .is_some_and(|n| n.lifecycle == NodeLifecycle::Starting)
            })
        {
            blockers.push("ExecutionGroupPreparing".into());
        }
        if connectivity != ConnectivityState::Connected {
            blockers.push(format!("{connectivity:?}"))
        }
        if workload != WorkloadState::Running {
            blockers.push(format!("{workload:?}"))
        }
        if admission != AdmissionState::Enabled {
            blockers.push(format!("{admission:?}"))
        }
        if matches!(health, HealthState::Unhealthy | HealthState::Quarantined) {
            blockers.push(format!("{health:?}"))
        }
        if n.can_accept_compute()
            && n.replica_ids.iter().all(|id| {
                self.cluster
                    .replica(*id)
                    .is_none_or(|r| r.is_draining() || !r.healthy)
            })
        {
            blockers.push("NoReadyReplica".into());
        }
        NodeRuntimeState {
            connectivity,
            workload,
            admission,
            health,
            cache,
            blockers,
        }
    }

    pub(in crate::router) fn started_loading(&mut self, node: NodeId) {
        self.heartbeat_check = None;
        if let Some(at) = Instant::now().checked_add(self.startup_timeout()) {
            self.management.loading.insert(node, at);
        }
        self.node_event(node, ClusterEventKind::WorkloadStarting, "");
    }

    pub(in crate::router) fn registered(&mut self, node: NodeId) {
        self.management.loading.remove(&node);
        if self.distributed_assignment(node).is_some() {
            let cohort = self.execution_cohort(&[node]);
            if cohort
                .iter()
                .any(|&id| self.cluster.node(id).is_none_or(|n| !n.healthy))
            {
                return;
            }
            for id in cohort {
                self.publish_registration(id);
            }
        } else {
            self.publish_registration(node);
        }
    }

    fn publish_registration(&mut self, node: NodeId) {
        self.policy_joined(node);
        self.node_event(node, ClusterEventKind::Ready, "");
        self.node_event(node, ClusterEventKind::CapacityChanged, "registered");
        if self
            .current_operation(node)
            .and_then(|id| self.operation(id))
            .is_some_and(|op| op.phase == OperationPhase::Starting)
        {
            self.finish_operation(node, OperationState::Succeeded, "registered");
        }
    }

    pub(in crate::router) fn record_loss(&mut self, node: NodeId, reason: NodeLossReason) {
        self.management.loading.remove(&node);
        self.management.suspect.remove(&node);
        self.cluster.frozen.remove(&node);
        let detail = format!("{reason:?}");
        self.node_event(node, ClusterEventKind::NodeLost, &detail);
        self.finish_operation(node, OperationState::Failed, &detail);
        self.node_event(node, ClusterEventKind::CapacityChanged, "lost");
        self.policy_lost(node, reason);
    }

    pub(in crate::router) fn restore_heartbeat(&mut self, node: NodeId) {
        if let Some((_, previous)) = self.management.suspect.remove(&node) {
            if previous == NodeLifecycle::Active {
                let _ = self.apply_resume(node);
            }
            self.node_event(node, ClusterEventKind::NodeRecovered, "");
            self.heartbeat_check = None;
        }
    }

    pub(in crate::router) fn check_health(&mut self, now: Instant) {
        if !self.management.loading.is_empty() {
            let expired: Vec<_> = self
                .management
                .loading
                .iter()
                .filter(|(_, at)| now >= **at)
                .map(|(id, _)| *id)
                .collect();
            if !expired.is_empty() {
                self.retire_nodes(&expired, NodeLossReason::RegistrationFailed);
            }
        }
        let Some(timeout) = self.config.heartbeat_timeout.filter(|t| !t.is_zero()) else {
            for node in self.management.suspect.keys().copied().collect::<Vec<_>>() {
                self.restore_heartbeat(node)
            }
            return;
        };
        if self.heartbeat_check.is_some_and(|at| now < at) {
            return;
        }
        let mut next = now.checked_add(timeout);
        let mut stale = Vec::new();
        // Teardown does not drive the workload heartbeat. The stop operation
        // has its own deadline, and Link still reports an actual disconnect.
        for n in self
            .cluster
            .all_nodes()
            .filter(|n| n.healthy && n.lifecycle != NodeLifecycle::Stopping)
        {
            if now.saturating_duration_since(n.last_heartbeat) >= timeout {
                stale.push((n.id, n.lifecycle));
            } else if let Some(at) = n.last_heartbeat.checked_add(timeout) {
                next = Some(next.map_or(at, |v| v.min(at)));
            }
        }
        let mut lost = Vec::new();
        for (id, previous) in stale {
            let until = if let Some(&(at, _)) = self.management.suspect.get(&id) {
                at
            } else {
                now.checked_add(self.suspect_grace(id)).unwrap_or(now)
            };
            if until <= now {
                lost.push(id);
                continue;
            }
            if !self.management.suspect.contains_key(&id) {
                if previous == NodeLifecycle::Active {
                    self.apply_node_cordon_flags(id, NodeLifecycle::Cordoned);
                }
                self.management.suspect.insert(id, (until, previous));
                self.node_event(id, ClusterEventKind::NodeSuspected, "heartbeat overdue");
            }
            next = Some(next.map_or(until, |v| v.min(until)));
        }
        self.heartbeat_check = next;
        if !lost.is_empty() {
            self.retire_nodes(&lost, NodeLossReason::HeartbeatTimeout);
        }
    }
}
