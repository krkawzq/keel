//! Synchronous management decisions. All callbacks borrow current state on
//! the router loop. Use the event journal for I/O and external orchestration.
use super::*;
use crate::wire::NODE_ADMISSION_REJECTED;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinDecision {
    Accept,
    Standby,
    RetryLater,
    Reject,
}

pub struct NodeJoinView<'a> {
    pub name: &'a str,
    pub hello: &'a NodeHelloReq,
    pub cluster: &'a ClusterState,
    /// A different live owner must be explicitly superseded.
    pub live_owner: Option<&'a NodeState>,
}

pub trait NodeAdmissionPolicy: Send {
    /// Return a stable identity and all configuration for a stateless policy.
    /// A stateful policy needs its own handoff codec.
    fn migration_binding(&self) -> Option<Vec<u8>> {
        None
    }

    fn admit(&mut self, view: &NodeJoinView<'_>) -> JoinDecision;
}

/// A policy can request capacity and hold a logical name after loss.
/// Directory repair and physical retirement always run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecoveryPlan {
    pub block_rejoin: bool,
    pub request_capacity: bool,
    pub rebalance: bool,
}

pub trait NodeLifecyclePolicy: Send {
    /// Return a stable identity and all configuration for a stateless policy.
    /// A stateful policy needs its own handoff codec.
    fn migration_binding(&self) -> Option<Vec<u8>> {
        None
    }

    fn on_suspect(&self, _node: &NodeState) -> Duration {
        Duration::ZERO
    }

    fn on_lost(&mut self, _node: &NodeState, _reason: NodeLossReason) -> RecoveryPlan {
        RecoveryPlan::default()
    }

    /// A failed startup leaves the agent in standby. Return true to ask
    /// the external controller for capacity.
    fn on_workload_failure(&mut self, _node: &NodeState) -> bool {
        false
    }

    fn on_drain_timeout(&mut self, _node: &NodeState, configured: TimeoutAction) -> TimeoutAction {
        configured
    }
}

/// Changes are coalesced between samples. Inspect the current cluster to
/// reconcile capacity even when several machines failed together.
#[derive(Debug, Default, Clone, Copy)]
pub struct MembershipChanges {
    pub registered: usize,
    pub lost: usize,
    pub failed_workloads: usize,
}

pub struct ClusterView<'a> {
    pub now: Instant,
    pub cluster: &'a ClusterState,
    pub cache: &'a ClusterCache,
    pub queued_prefills: usize,
    pub queued_decodes: usize,
    pub changes: MembershipChanges,
}

/// An assignment generation pins the decision to the workload observed by
/// the scheduler. The router validates it again at submission.
pub struct ClusterAction {
    pub target: WorkloadIdentity,
    pub command: NodeCommand,
}

impl ClusterAction {
    pub fn for_node(node: &NodeState, command: NodeCommand) -> Self {
        Self {
            target: node.identity(),
            command,
        }
    }
}

pub trait ClusterSchedulingPolicy: Send {
    /// One proposal per sample bounds work on the request scheduling loop.
    fn reconcile(&mut self, view: &ClusterView<'_>) -> Option<ClusterAction>;

    /// An accepted proposal has an operation ID. Watch the event journal
    /// for its eventual outcome.
    fn submitted(&mut self, _node: NodeId, _result: Result<u64, String>) {}
}

struct Planner {
    policy: Box<dyn ClusterSchedulingPolicy>,
    interval: Duration,
    next: Instant,
    changes: MembershipChanges,
}

pub(super) struct ManagementPolicies {
    admission: Option<Box<dyn NodeAdmissionPolicy>>,
    lifecycle: Option<Box<dyn NodeLifecyclePolicy>>,
    planner: Option<Planner>,
    blocked_names: HashSet<String>,
    startup_timeout: Duration,
}

impl Default for ManagementPolicies {
    fn default() -> Self {
        Self {
            admission: None,
            lifecycle: None,
            planner: None,
            blocked_names: HashSet::new(),
            startup_timeout: Duration::from_secs(1800),
        }
    }
}

impl<P: RouterPolicy> Router<P> {
    pub fn with_node_admission(mut self, policy: impl NodeAdmissionPolicy + 'static) -> Self {
        self.set_node_admission(policy);
        self
    }

    pub fn set_node_admission(&mut self, policy: impl NodeAdmissionPolicy + 'static) {
        self.management_policies.admission = Some(Box::new(policy));
    }

    pub fn with_lifecycle_policy(mut self, policy: impl NodeLifecyclePolicy + 'static) -> Self {
        self.set_lifecycle_policy(policy);
        self
    }

    pub fn set_lifecycle_policy(&mut self, policy: impl NodeLifecyclePolicy + 'static) {
        self.management_policies.lifecycle = Some(Box::new(policy));
        self.heartbeat_check = None;
    }

    pub fn set_startup_timeout(&mut self, timeout: Duration) {
        self.management_policies.startup_timeout = timeout;
        self.heartbeat_check = None;
    }

    pub fn startup_timeout(&self) -> Duration {
        self.management_policies.startup_timeout
    }

    pub fn with_cluster_policy(
        mut self,
        interval: Duration,
        policy: impl ClusterSchedulingPolicy + 'static,
    ) -> Self {
        self.set_cluster_policy(interval, policy);
        self
    }

    pub fn set_cluster_policy(
        &mut self,
        interval: Duration,
        policy: impl ClusterSchedulingPolicy + 'static,
    ) {
        self.management_policies.planner = Some(Planner {
            policy: Box::new(policy),
            interval: interval.clamp(Duration::from_millis(1), Duration::from_secs(86400)),
            next: Instant::now(),
            changes: MembershipChanges::default(),
        });
    }

    pub fn clear_cluster_policy(&mut self) {
        self.management_policies.planner = None;
    }

    pub fn clear_rejoin_blocks(&mut self) {
        self.management_policies.blocked_names.clear();
    }

    pub fn allow_rejoin(&mut self, name: &str) -> bool {
        self.management_policies.blocked_names.remove(name)
    }

    pub fn rejoin_blocked(&self, name: &str) -> bool {
        self.management_policies.blocked_names.contains(name)
    }

    pub(super) fn admit_hello(
        &mut self,
        hello: &NodeHelloReq,
        peer: Peer,
    ) -> Result<bool, RejectReason> {
        if self.migration_frozen() {
            return Err(RejectReason::Busy);
        }
        let name = if hello.node_name.is_empty() {
            &hello.proc_name
        } else {
            &hello.node_name
        };
        if name.trim().is_empty() || self.rejoin_blocked(name) {
            return Err(NODE_ADMISSION_REJECTED);
        }
        let mut live_owner = None;
        let mut continuing = false;
        for node in self.cluster.all_nodes().filter(|n| {
            n.name == *name
                || n.proc_name == hello.proc_name
                || (peer != Peer::LOCAL && n.peer == Some(peer) && n.control_ep == hello.control_ep)
        }) {
            match node.lifecycle {
                // A replacement must never interrupt planned maintenance.
                NodeLifecycle::Cordoned
                | NodeLifecycle::Draining
                | NodeLifecycle::Paused
                | NodeLifecycle::Stopping => {
                    return Err(RejectReason::Busy);
                }
                NodeLifecycle::Failed | NodeLifecycle::Deregistered => continue,
                _ => {}
            }
            if node.name != *name
                && node.proc_name == hello.proc_name
                && node.control_ep != hello.control_ep
            {
                return Err(RejectReason::Busy);
            }
            // A name and a process alias must not replace distinct owners.
            if continuing || live_owner.is_some() {
                return Err(RejectReason::Busy);
            }
            if node.peer == Some(peer) && node.control_ep == hello.control_ep {
                continuing = true;
            } else {
                live_owner = Some(node);
            }
        }
        let decision = if let Some(policy) = &mut self.management_policies.admission {
            policy.admit(&NodeJoinView {
                name,
                hello,
                cluster: &self.cluster,
                live_owner,
            })
        } else if live_owner.is_some() {
            JoinDecision::RetryLater
        } else {
            JoinDecision::Accept
        };
        match decision {
            JoinDecision::Accept => Ok(true),
            JoinDecision::Standby => Ok(false),
            JoinDecision::RetryLater => Err(RejectReason::Busy),
            JoinDecision::Reject => Err(NODE_ADMISSION_REJECTED),
        }
    }

    pub(super) fn suspect_grace(&self, node_id: NodeId) -> Duration {
        match (
            &self.management_policies.lifecycle,
            self.cluster.node(node_id),
        ) {
            (Some(policy), Some(node)) => policy.on_suspect(node),
            _ => Duration::ZERO,
        }
    }

    pub(super) fn policy_timeout(
        &mut self,
        node_id: NodeId,
        action: TimeoutAction,
    ) -> TimeoutAction {
        match (
            &mut self.management_policies.lifecycle,
            self.cluster.node(node_id),
        ) {
            (Some(policy), Some(node)) => policy.on_drain_timeout(node, action),
            _ => action,
        }
    }

    pub(super) fn policy_joined(&mut self, _node: NodeId) {
        if let Some(planner) = &mut self.management_policies.planner {
            planner.changes.registered += 1;
        }
    }

    pub(super) fn policy_workload_failed(&mut self, node_id: NodeId) {
        if let Some(planner) = &mut self.management_policies.planner {
            planner.changes.failed_workloads += 1;
        }
        if let Some(policy) = &mut self.management_policies.lifecycle
            && let Some(node) = self.cluster.node(node_id)
            && policy.on_workload_failure(node)
        {
            self.request_capacity(node_id, "WorkloadFailed");
        }
    }

    pub(super) fn policy_lost(&mut self, node_id: NodeId, reason: NodeLossReason) {
        let policies = &mut self.management_policies;
        if let Some(planner) = &mut policies.planner {
            planner.changes.lost += 1;
        }
        let Some(policy) = &mut policies.lifecycle else {
            return;
        };
        let Some(node) = self.cluster.node(node_id) else {
            return;
        };
        let plan = policy.on_lost(node, reason);
        if plan.block_rejoin {
            policies.blocked_names.insert(node.name.clone());
        }
        if plan.request_capacity {
            self.request_capacity(node_id, &format!("{reason:?}"));
        }
        if plan.rebalance && (self.resource_policy.is_some() || self.role_policy.is_some()) {
            self.next_role_sample = Some(Instant::now());
        }
    }

    pub(super) fn cluster_policy_deadline(&self) -> Option<Instant> {
        self.management_policies.planner.as_ref().map(|p| p.next)
    }

    pub(super) fn drive_cluster_policy(&mut self, now: Instant) {
        let Some(planner) = &mut self.management_policies.planner else {
            return;
        };
        if now < planner.next {
            return;
        }
        planner.next = now + planner.interval;
        let proposal = planner.policy.reconcile(&ClusterView {
            now,
            cluster: &self.cluster,
            cache: &self.cache,
            queued_prefills: self.prefill_queue.len(),
            queued_decodes: self.decode_queue.len(),
            changes: std::mem::take(&mut planner.changes),
        });
        let Some(action) = proposal else { return };
        let node_id = action.target.instance.node_id;
        let result = match self.cluster.node(node_id) {
            Some(node) if node.identity() == action.target => {
                self.submit_policy_command(node_id, action.command)
            }
            _ => Err("stale policy target".into()),
        };
        if let Some(planner) = &mut self.management_policies.planner {
            planner.policy.submitted(node_id, result);
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub(super) struct PolicyImage {
    admission: Option<Vec<u8>>,
    lifecycle: Option<Vec<u8>>,
    startup_timeout: Duration,
    blocked_names: BTreeSet<String>,
}

impl ManagementPolicies {
    pub(super) fn migration_image(&self) -> Result<PolicyImage, String> {
        if self.planner.is_some() {
            return Err("cluster policy has no migration codec".into());
        }
        Ok(PolicyImage {
            admission: self
                .admission
                .as_ref()
                .map(|p| p.migration_binding().ok_or("unbound admission policy"))
                .transpose()?,
            lifecycle: self
                .lifecycle
                .as_ref()
                .map(|p| p.migration_binding().ok_or("unbound lifecycle policy"))
                .transpose()?,
            startup_timeout: self.startup_timeout,
            blocked_names: self.blocked_names.iter().cloned().collect(),
        })
    }

    pub(super) fn restore_image(&mut self, image: PolicyImage) -> Result<(), String> {
        let local = self.migration_image()?;
        if local.admission != image.admission || local.lifecycle != image.lifecycle {
            return Err("incompatible management policies".into());
        }
        self.blocked_names = image.blocked_names.into_iter().collect();
        self.startup_timeout = image.startup_timeout;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::defaults;
    use std::sync::{Arc, Mutex};

    fn hello(incarnation: u64) -> NodeHelloReq {
        NodeHelloReq {
            await_controller: false,
            node_name: "n".into(),
            proc_name: "worker".into(),
            control_ep: "ctrl".into(),
            link_addr: None,
            transport_peer_addr: "local".into(),
            incarnation: IncarnationId(incarnation),
            labels: Default::default(),
            role_hint: None,
            inventory: Default::default(),
        }
    }

    struct Standby;
    impl NodeAdmissionPolicy for Standby {
        fn admit(&mut self, _: &NodeJoinView<'_>) -> JoinDecision {
            JoinDecision::Standby
        }
    }

    struct HoldName;
    impl NodeLifecyclePolicy for HoldName {
        fn on_lost(&mut self, _: &NodeState, _: NodeLossReason) -> RecoveryPlan {
            RecoveryPlan {
                block_rejoin: true,
                request_capacity: true,
                rebalance: false,
            }
        }
    }

    #[test]
    fn policy_holds_a_lost_name_until_released() {
        let mut router = Router::new(defaults::default_policy(), RouterConfig::default())
            .with_node_assigner(|_: &NodeState, _: &ClusterState| Some(NodeAssignment::default()))
            .with_node_admission(Standby)
            .with_lifecycle_policy(HoldName);
        let owner = router.on_node_hello(hello(1), Some(Peer(5)), None).unwrap();
        assert!(owner.assignment.is_none());
        assert_eq!(owner.lifecycle, NodeLifecycle::Stopped);
        router.on_node_down(owner.node_id);
        assert!(
            router
                .events_since(None, None)
                .events
                .iter()
                .any(|event| event.kind == ClusterEventKind::CapacityRequested
                    && event.node_id == owner.node_id)
        );
        assert_eq!(
            router
                .on_node_hello(hello(2), Some(Peer(6)), None)
                .unwrap_err(),
            NODE_ADMISSION_REJECTED
        );
        assert!(router.allow_rejoin("n"));
        let next = router.on_node_hello(hello(2), Some(Peer(6)), None).unwrap();
        assert_ne!(owner.node_id, next.node_id);
        assert_ne!(owner.incarnation, next.incarnation);
    }

    #[test]
    fn a_planned_drain_is_authoritative_during_hello() {
        let mut router = Router::new(defaults::default_policy(), RouterConfig::default())
            .with_node_admission(Standby);
        let node = router.on_node_hello(hello(1), Some(Peer(1)), None).unwrap();
        router
            .cluster_mut()
            .node_mut(node.node_id)
            .unwrap()
            .lifecycle = NodeLifecycle::Draining;
        assert_eq!(
            router
                .on_node_hello(hello(2), Some(Peer(1)), None)
                .unwrap_err(),
            RejectReason::Busy
        );
        assert!(router.cluster().node(node.node_id).is_some());
    }

    #[test]
    fn scheduler_submits_work_through_the_operation_manager() {
        struct Activate;
        impl ClusterSchedulingPolicy for Activate {
            fn reconcile(&mut self, view: &ClusterView<'_>) -> Option<ClusterAction> {
                let standby = view
                    .cluster
                    .all_nodes()
                    .find(|n| n.can_change_assignment())?;
                Some(ClusterAction::for_node(
                    standby,
                    NodeCommand::Start(Some(NodeAssignment::default())),
                ))
            }
        }
        let mut router = Router::new(defaults::default_policy(), RouterConfig::default())
            .with_cluster_policy(Duration::from_secs(1), Activate);
        let node = router.on_node_hello(hello(1), Some(Peer(1)), None).unwrap();
        router.drive_cluster_policy(Instant::now());
        let id = router.current_operation(node.node_id).unwrap();
        let operation = router.operation(id).unwrap();
        assert_eq!(operation.origin, OperationOrigin::ClusterPolicy);
        assert_eq!(operation.phase, OperationPhase::Starting);
        assert_eq!(
            router.cluster().node(node.node_id).unwrap().lifecycle,
            NodeLifecycle::Starting
        );
    }

    #[derive(Default)]
    struct PlannerLog {
        changes: Vec<MembershipChanges>,
        results: Vec<Result<u64, String>>,
    }

    struct Delayed(Arc<Mutex<PlannerLog>>);
    impl ClusterSchedulingPolicy for Delayed {
        fn reconcile(&mut self, view: &ClusterView<'_>) -> Option<ClusterAction> {
            self.0.lock().unwrap().changes.push(view.changes);
            let mut action =
                ClusterAction::for_node(view.cluster.all_nodes().next()?, NodeCommand::Start(None));
            action.target.generation += 1;
            Some(action)
        }

        fn submitted(&mut self, _: NodeId, result: Result<u64, String>) {
            self.0.lock().unwrap().results.push(result);
        }
    }

    #[test]
    fn scheduler_revalidates_workload_and_coalesces_changes() {
        let log = Arc::new(Mutex::new(PlannerLog::default()));
        let mut router = Router::new(defaults::default_policy(), RouterConfig::default())
            .with_cluster_policy(Duration::from_secs(1), Delayed(log.clone()));
        let node = router.on_node_hello(hello(1), Some(Peer(1)), None).unwrap();
        router.policy_joined(node.node_id);
        let now = Instant::now();
        router.drive_cluster_policy(now);
        router.drive_cluster_policy(now);
        router.drive_cluster_policy(now + Duration::from_secs(1));
        let log = log.lock().unwrap();
        assert_eq!(log.changes.len(), 2);
        assert_eq!(log.changes[0].registered, 1);
        assert_eq!(log.changes[1].registered, 0);
        assert_eq!(log.results.len(), 2);
        assert!(
            log.results
                .iter()
                .all(|r| matches!(r,Err(e) if e == "stale policy target"))
        );
        assert_eq!(router.operations().count(), 0);
    }
}
