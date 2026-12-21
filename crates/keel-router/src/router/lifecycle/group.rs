//! Every agent owns a workload, including its local transports and all
//! member processes. A planned stop crosses two barriers: all agents must
//! be quiescent before STOP, and all must acknowledge teardown before reuse.
use super::*;
use std::sync::Arc;

impl<P: RouterPolicy> Router<P> {
    // A new operation on the same member IDs must not inherit a stale
    // cancellation or STOP acknowledgement. Only this submission shares the Arc.
    pub(super) fn cohort_operation(&self, node: NodeId, cohort: &Arc<[NodeId]>) -> Option<u64> {
        let id = self.current_operation(node)?;
        let active = self.management.pending.get(&id)?.cohort.as_ref()?;
        Arc::ptr_eq(active, cohort).then_some(id)
    }

    pub(super) fn saved_batch(
        &self,
        nodes: &[NodeId],
    ) -> Result<Vec<(NodeId, NodeAssignment)>, String> {
        nodes
            .iter()
            .map(|&id| {
                let assignment = self
                    .cluster
                    .node(id)
                    .and_then(|n| n.assignment.clone())
                    .ok_or("missing execution group assignment")?;
                Ok((id, assignment))
            })
            .collect()
    }

    pub(super) fn submit_group_drain(
        &mut self,
        node: NodeId,
        spec: &DrainSpec,
        origin: OperationOrigin,
    ) -> Result<u64, String> {
        let members: Arc<[NodeId]> = self.execution_cohort(&[node]).into();
        // An explicit per-region migration cannot be applied to another
        // member. Its own evacuation must use the node's default selection.
        for &id in members.iter() {
            if self.current_operation(id).is_some()
                || self.management.suspect.contains_key(&id)
                || self.cluster.node(id).is_none_or(|n| {
                    !n.healthy
                        || !matches!(
                            n.lifecycle,
                            NodeLifecycle::Active | NodeLifecycle::Cordoned | NodeLifecycle::Paused
                        )
                })
            {
                return Err(format!("execution member {id:?} is not ready to drain"));
            }
        }
        if spec.cache == CacheDisposition::Evacuate {
            for &id in members.iter() {
                let target = (id == node)
                    .then_some(spec.migration.as_ref())
                    .flatten()
                    .unwrap_or(&self.config.default_kv_migration);
                if target.target_node.is_some_and(|t| members.contains(&t)) {
                    return Err("evacuation target belongs to the stopping execution group".into());
                }
                self.validate_migration(id, target)?;
            }
        }
        for &id in members.iter() {
            let mut local = spec.clone();
            if id != node {
                local.migration = None;
                if local.target != DrainTarget::Restart {
                    local.target = DrainTarget::WorkloadStopped;
                }
            }
            if let Err(reason) =
                self.submit_one(id, NodeCommand::Drain(local), origin, Some(members.clone()))
            {
                self.abort_group_drain(&members, OperationState::Failed);
                return Err(reason);
            }
        }
        // A sibling agent must not be selected as evacuation destination.
        if spec.cache == CacheDisposition::Evacuate {
            self.drive_migrations();
        }
        let op = self
            .current_operation(node)
            .ok_or("group drain no longer active")?;
        let now = Instant::now();
        for &id in members.iter() {
            self.drive_one(id, now);
        }
        Ok(op)
    }

    pub(super) fn abort_group_drain(&mut self, cohort: &Arc<[NodeId]>, state: OperationState) {
        for &member in cohort.iter() {
            let Some(id) = self.cohort_operation(member, cohort) else {
                continue;
            };
            self.stop_migration(member);
            let Some(p) = self.management.pending.get_mut(&id) else {
                continue;
            };
            p.cohort = None;
            p.deadline = None;
            p.retry = None;
            let previous = p.previous;
            // A cancellation can leave DMA completion in flight. Keep its
            // operation alive until the normal migration barrier retires it.
            if self
                .migrations
                .progress(member)
                .is_some_and(|m| m.in_flight_batches != 0)
            {
                self.progress(
                    member,
                    OperationState::Cancelling,
                    OperationPhase::Migrating,
                    "execution group waiting for transfer receipts",
                );
            } else {
                self.restore_admission(member, previous);
                self.finish_operation(member, state, "execution group drain aborted");
            }
        }
    }

    pub(super) fn group_member_stopped(&mut self, id: u64, cohort: &Arc<[NodeId]>) {
        let Some(pending) = self.management.pending.get_mut(&id) else {
            return;
        };
        pending.stopped = true;
        pending.retry = None;
        let mut restart = true;
        for &node in cohort.iter() {
            let Some(p) = self
                .cohort_operation(node, cohort)
                .and_then(|op| self.management.pending.get(&op))
            else {
                return;
            };
            if !p.stopped || self.cluster.node(node).is_none() {
                return;
            }
            let Some(spec) = p.command.drain() else {
                return;
            };
            restart &= p.agent_exit.is_none() && spec.target == DrainTarget::Restart;
        }
        for &node in cohort.iter() {
            self.detach_node_regions_and_workloads(node);
            self.cluster.frozen.remove(&node);
            self.node_event(node, ClusterEventKind::WorkloadStopped, "");
        }
        if restart {
            let result = self
                .saved_batch(cohort)
                .and_then(|batch| self.assign_batch(batch));
            for &node in cohort.iter() {
                // The loading watchdog takes over. A stop deadline must
                // never keep a long-running startup on a zero-delay poll.
                let Some(op) = self.cohort_operation(node, cohort) else {
                    continue;
                };
                let Some(pending) = self.management.pending.get_mut(&op) else {
                    continue;
                };
                pending.deadline = None;
                match &result {
                    Ok(()) => self.progress(
                        node,
                        OperationState::Running,
                        OperationPhase::Starting,
                        "waiting for execution group",
                    ),
                    Err(reason) => self.finish_operation(node, OperationState::Failed, reason),
                }
            }
            return;
        }
        for &node in cohort.iter() {
            let Some(pending) = self
                .cohort_operation(node, cohort)
                .and_then(|op| self.management.pending.get(&op))
            else {
                continue;
            };
            let Some(target) = pending.command.drain().map(|spec| spec.target) else {
                continue;
            };
            if pending.agent_exit == Some(AgentExit::Local)
                || matches!(
                    target,
                    DrainTarget::NodeShutdown | DrainTarget::Deregistered
                )
            {
                self.remove_daemon(node);
            }
            if target == DrainTarget::Restart {
                self.finish_operation(
                    node,
                    OperationState::Cancelled,
                    "group restart superseded by shutdown",
                );
            } else {
                self.finish_operation(node, OperationState::Succeeded, "");
            }
        }
    }
}

#[test]
fn late_group_receipts_cannot_stop_or_cancel_a_replacement_operation() {
    let mut router = Router::new(crate::defaults::default_policy(), RouterConfig::default());
    let member = NodeId(1);
    let missing = NodeId(2);
    let old: Arc<[NodeId]> = Arc::from([member, missing]);
    let new: Arc<[NodeId]> = Arc::from([member, missing]);
    router.management.current.insert(member, 2);
    router.management.pending.insert(
        2,
        Pending {
            command: NodeCommand::Drain(DrainSpec::default()),
            deadline: None,
            retry: None,
            wait_chunks: false,
            previous: NodeLifecycle::Active,
            was_frozen: false,
            cohort: Some(new.clone()),
            stopped: false,
            agent_exit: None,
            confirmed: false,
            forced: false,
        },
    );
    router.group_member_stopped(1, &old);
    router.abort_group_drain(&old, OperationState::Cancelled);
    assert_eq!(router.cohort_operation(member, &new), Some(2));
    assert!(!router.management.pending[&2].stopped);
    router.group_member_stopped(2, &new);
    assert_eq!(router.current_operation(member), Some(2));
}
