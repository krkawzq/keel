use super::*;
use crate::wire::{DrainBarrier, DrainRequestMsg};
use OperationPhase as Phase;
use OperationState as State;

impl<P: RouterPolicy> Router<P> {
    pub(in crate::router) fn drain_message(
        &mut self,
        node_id: NodeId,
        draining: bool,
    ) -> SetNodeDrainMsg {
        let n = self.cluster.node(node_id).unwrap();
        self.management.revision += 1;
        SetNodeDrainMsg {
            node_id,
            draining,
            incarnation: n.incarnation,
            generation: n.assignment_generation,
            revision: self.management.revision,
        }
    }

    pub(super) fn begin_operation(
        &mut self,
        node: NodeId,
        command: NodeCommand,
    ) -> Result<Phase, String> {
        let n = self.cluster.node(node).ok_or("unknown node")?;
        match command {
            NodeCommand::Cordon => {
                self.apply_cordon(node)?;
                self.node_event(node, ClusterEventKind::Cordoned, "");
            }
            NodeCommand::Resume => {
                if n.lifecycle != NodeLifecycle::Active {
                    self.apply_resume(node)?;
                }
                self.node_event(node, ClusterEventKind::Resumed, "");
            }
            NodeCommand::Start(assignment) => {
                if !n.can_change_assignment() || self.unfenced_operations(node) > 0 {
                    return Err("workload is not stopped or has unfenced I/O".into());
                }
                // The last per-transfer receipt may have drained an old fence
                // while the agent was in standby. Never attach a new workload
                // to the old generation's proof target.
                self.io_fences.forget_empty(node);
                if assignment.is_none() && self.distributed_assignment(node).is_some() {
                    let batch = self.saved_batch(&self.execution_cohort(&[node]))?;
                    self.assign_batch(batch)?;
                    return Ok(Phase::Starting);
                }
                if let Some(assignment) = assignment.or_else(|| n.assignment.clone()) {
                    self.reassign_node(node, assignment)?;
                } else {
                    let batch = self.plan_workloads(node, false)?;
                    if !batch.iter().any(|(id, _)| *id == node) {
                        return Err("missing workload assignment".into());
                    }
                    self.assign_batch(batch)?;
                }
                return Ok(Phase::Starting);
            }
            NodeCommand::Migrate(spec) => {
                self.begin_migration(node, spec)?;
                self.node_event(node, ClusterEventKind::MigrationStarted, "");
                return Ok(Phase::Migrating);
            }
            NodeCommand::Drain(spec) | NodeCommand::Pause(_, spec) => {
                if n.lifecycle == NodeLifecycle::Stopped || n.lifecycle == NodeLifecycle::Failed {
                    if matches!(
                        spec.target,
                        DrainTarget::NodeShutdown | DrainTarget::Deregistered
                    ) {
                        self.remove_daemon(node);
                        return Ok(Phase::Completed);
                    }
                    return Err("no running workload".into());
                }
                if spec.target == DrainTarget::Restart && n.assignment.is_none() {
                    return Err("cannot restart without an assignment".into());
                }
                if n.lifecycle == NodeLifecycle::Starting
                    && matches!(
                        spec.target,
                        DrainTarget::NodeShutdown
                            | DrainTarget::Deregistered
                            | DrainTarget::WorkloadStopped
                    )
                {
                    self.management.loading.remove(&node);
                    self.begin_stop(node);
                    return Ok(Phase::Stopping);
                }
                if !matches!(
                    n.lifecycle,
                    NodeLifecycle::Active | NodeLifecycle::Cordoned | NodeLifecycle::Paused
                ) {
                    return Err("node cannot begin a drain".into());
                }
                let migration = if spec.cache == CacheDisposition::Evacuate {
                    let selection = spec
                        .migration
                        .unwrap_or_else(|| self.config.default_kv_migration.clone());
                    if selection.mode != crate::MigrationMode::Evacuate {
                        return Err("drain requires evacuation mode".into());
                    }
                    self.validate_migration(node, &selection)?;
                    Some(selection)
                } else {
                    None
                };
                self.cluster.frozen.remove(&node);
                let chunk_mode = if spec.cache == CacheDisposition::Evacuate {
                    ChunkMode::Draining
                } else {
                    ChunkMode::Cordoned
                };
                self.update_admission(node, NodeLifecycle::Draining, chunk_mode);
                if spec.requests == RequestDisposition::Cancel {
                    self.cancel_requests_on_node(
                        node,
                        "drain requested cancellation",
                        spec.target == DrainTarget::Paused,
                    );
                }
                self.migrations.remove_node(node);
                if let Some(selection) = migration {
                    self.migrations.start_node_migration(
                        node,
                        selection,
                        &self.cluster,
                        &self.cache,
                    );
                    for region in self.migrations.evacuation_regions(node) {
                        let _ = self.cache.set_region_draining(region, true);
                    }
                    if self
                        .current_operation(node)
                        .and_then(|id| self.management.pending.get(&id))
                        .is_some_and(|p| p.cohort.is_none())
                    {
                        self.drive_migrations();
                    }
                }
                self.node_event(node, ClusterEventKind::DrainStarted, "");
                return Ok(Phase::Draining);
            }
        }
        Ok(Phase::Completed)
    }

    pub fn cancel_operation(&mut self, id: u64) -> Result<(), String> {
        let op = self.operation(id).ok_or("unknown operation")?;
        let node = op.node_id;
        if matches!(op.state, State::Cancelled | State::Cancelling) {
            return Ok(());
        }
        if op.state.terminal() || matches!(op.phase, Phase::Stopping | Phase::Starting) {
            return Err("operation is past the cancellation barrier".into());
        }
        let pending = self
            .management
            .pending
            .get(&id)
            .ok_or("operation no longer active")?;
        if pending.agent_exit.is_some() {
            return Err("agent shutdown is irreversible".into());
        }
        if let Some(cohort) = pending.cohort.clone() {
            self.abort_group_drain(&cohort, State::Cancelled);
            return Ok(());
        }
        let phase = op.phase;
        self.stop_migration(node);
        let pending = self
            .management
            .pending
            .get_mut(&id)
            .ok_or("operation no longer active")?;
        pending.deadline = None;
        pending.retry = None;
        self.progress(
            node,
            State::Cancelling,
            phase,
            "waiting for transfer receipts",
        );
        self.drive_one(node, Instant::now());
        Ok(())
    }

    pub(super) fn restore_admission(&mut self, node: NodeId, previous: NodeLifecycle) {
        self.cluster.frozen.remove(&node);
        if previous == NodeLifecycle::Active {
            let _ = self.apply_resume(node);
        } else {
            self.apply_node_cordon_flags(node, NodeLifecycle::Cordoned);
            if previous == NodeLifecycle::Paused {
                let Some(n) = self.cluster.node_mut(node) else {
                    return;
                };
                n.lifecycle = NodeLifecycle::Paused;
                if self
                    .current_operation(node)
                    .and_then(|id| self.management.pending.get(&id))
                    .is_some_and(|p| p.was_frozen)
                {
                    self.cluster.frozen.insert(node);
                }
            }
        }
    }

    /// A bounded snapshot ensures newly submitted commands cannot starve
    /// another instance or extend this scheduling turn indefinitely.
    pub(in crate::router) fn drive_operations(
        &mut self,
        now: Instant,
        charge: &mut impl FnMut() -> bool,
    ) -> bool {
        if self.management.sweep.is_empty() {
            self.management.sweep.extend(
                self.management
                    .current
                    .iter()
                    .map(|(&node, &id)| (node, id)),
            );
        }
        for _ in 0..32 {
            let Some((node, id)) = self.management.sweep.pop_front() else {
                return false;
            };
            if self.current_operation(node) == Some(id) {
                self.drive_one(node, now);
            }
            if charge() {
                break;
            }
        }
        !self.management.sweep.is_empty()
    }

    pub(super) fn drive_one(&mut self, node: NodeId, now: Instant) {
        let Some(id) = self.current_operation(node) else {
            return;
        };
        let Some(op) = self.management.operations.get(&id) else {
            return;
        };
        let phase = op.phase;
        let Some(p) = self.management.pending.get(&id) else {
            return;
        };
        let Some(n) = self.cluster.node(node) else {
            self.finish_operation(node, State::Failed, "node disappeared");
            return;
        };
        if n.incarnation != op.incarnation
            || (phase != Phase::Starting && n.assignment_generation != op.generation)
        {
            self.finish_operation(node, State::Failed, "obsolete workload");
            return;
        }
        if op.state == State::Cancelling {
            if self
                .migrations
                .progress(node)
                .is_none_or(|m| m.in_flight_batches == 0)
            {
                if p.command.drain().is_some() {
                    self.restore_admission(node, p.previous)
                }
                self.finish_operation(node, State::Cancelled, "cancelled");
            }
            return;
        }
        if phase == Phase::Starting {
            return;
        }
        if phase == Phase::Stopping {
            if p.deadline.is_some_and(|at| now >= at) {
                // The workload may still be tearing down locally. A shutdown
                // intent must reach the same session even if its stop receipt
                // will arrive after membership and routing have been withdrawn.
                if (p.agent_exit == Some(AgentExit::Local)
                    || p.command.drain().is_some_and(|spec| {
                        matches!(
                            spec.target,
                            DrainTarget::NodeShutdown | DrainTarget::Deregistered
                        )
                    }))
                    && let Some(target_addr) = n.control_addr
                {
                    self.actions.push(RouterAction::ShutdownNode {
                        target_addr,
                        msg: ShutdownNodeMsg {
                            node_id: node,
                            incarnation: n.incarnation,
                            generation: n.assignment_generation,
                            reason: ShutdownNodeMsg::STOP_TIMEOUT.into(),
                        },
                    });
                }
                self.retire_nodes(&[node], NodeLossReason::StopTimeout);
                return;
            }
            if !p.stopped && p.retry.is_none_or(|t| now >= t) {
                self.send_stop(node);
            }
            return;
        }
        if matches!(p.command, NodeCommand::Migrate(_)) {
            if let Some(m) = self.migrations.progress(node) {
                if m.active {
                    self.progress(
                        node,
                        if m.blocked_reason.is_some() {
                            State::Blocked
                        } else {
                            State::Running
                        },
                        Phase::Migrating,
                        m.blocked_reason.as_deref().unwrap_or(""),
                    );
                } else if m.cancelled {
                    if m.in_flight_batches == 0 {
                        self.finish_operation(node, State::Cancelled, "cancelled");
                    }
                } else if m.moves_failed > 0 || m.blocked_reason.is_some() {
                    self.node_event(node, ClusterEventKind::MigrationFailed, "");
                    self.finish_operation(
                        node,
                        State::Failed,
                        m.blocked_reason.as_deref().unwrap_or("migration failed"),
                    );
                } else {
                    self.node_event(node, ClusterEventKind::MigrationCompleted, "");
                    self.finish_operation(node, State::Succeeded, "");
                }
            } else {
                self.finish_operation(node, State::Failed, "migration removed");
            }
            return;
        }
        let Some(spec) = p.command.drain() else {
            return;
        };
        let target = spec.target;
        let all = !matches!(p.command, NodeCommand::Pause(PauseScope::Compute, _));
        let evacuate = spec.cache == CacheDisposition::Evacuate;
        let wait_chunks = evacuate && (p.wait_chunks || self.chunks.contains(&n.proc_name));
        let ready = p.confirmed;
        let cohort = p.cohort.clone();
        let previous = p.previous;
        let mut forced = p.forced;
        let retry = p.retry;
        if p.deadline.is_some_and(|at| now >= at) {
            self.chunks.mark_timeout(&n.proc_name);
            let on_timeout = if p.agent_exit.is_some() {
                TimeoutAction::Force
            } else {
                self.policy_timeout(node, spec.on_timeout)
            };
            let Some(pending) = self.management.pending.get_mut(&id) else {
                return;
            };
            pending.deadline = None;
            self.node_event(node, ClusterEventKind::DrainTimedOut, "");
            match on_timeout {
                TimeoutAction::KeepWaiting => {}
                TimeoutAction::Abort => {
                    if let Some(cohort) = cohort {
                        self.abort_group_drain(&cohort, State::TimedOut);
                        return;
                    }
                    self.stop_migration(node);
                    self.restore_admission(node, previous);
                    self.finish_operation(node, State::TimedOut, "drain aborted");
                    return;
                }
                TimeoutAction::Force => {
                    if cohort.is_none() {
                        self.cancel_requests_on_node(
                            node,
                            "drain deadline elapsed",
                            target == DrainTarget::Paused,
                        );
                    }
                    self.stop_migration(node);
                    let Some(pending) = self.management.pending.get_mut(&id) else {
                        return;
                    };
                    pending.forced = true;
                    forced = true;
                }
            }
        }
        let Some(n) = self.cluster.node(node) else {
            return;
        };
        if forced && target != DrainTarget::Paused {
            if let Some(cohort) = cohort {
                for &member in cohort.iter() {
                    let Some(op) = self.cohort_operation(member, &cohort) else {
                        continue;
                    };
                    let Some(pending) = self.management.pending.get_mut(&op) else {
                        continue;
                    };
                    pending.forced = true;
                    self.cancel_requests_on_node(
                        member,
                        "execution group drain deadline elapsed",
                        false,
                    );
                    self.stop_migration(member);
                    self.fence_io(member);
                    self.force_clear_cancelling_for_node(member);
                    self.begin_stop(member);
                }
                return;
            }
            self.fence_io(node);
            self.force_clear_cancelling_for_node(node);
            self.begin_stop(node);
            return;
        }
        if self.node_has_active_requests(node) {
            self.progress(node, State::Running, Phase::Draining, "active requests");
            return;
        }
        if evacuate && !forced {
            if wait_chunks && !self.chunks.drained(&n.proc_name) {
                self.progress(
                    node,
                    State::Blocked,
                    Phase::Migrating,
                    "waiting for chunk inventory",
                );
                return;
            }
            if !self
                .migrations
                .verify_drain(node, &self.cluster, &self.cache)
            {
                let m = self.migrations.progress(node);
                let reason = m
                    .as_ref()
                    .and_then(|m| m.blocked_reason.as_deref())
                    .unwrap_or("verifying cache evacuation");
                self.progress(
                    node,
                    if m.as_ref()
                        .is_some_and(|v| v.active && v.blocked_reason.is_none())
                    {
                        State::Running
                    } else {
                        State::Blocked
                    },
                    Phase::Migrating,
                    reason,
                );
                return;
            }
        }
        if all {
            self.cluster.frozen.insert(node);
            let Some(n) = self.cluster.node(node) else {
                return;
            };
            if self.unfenced_operations(node) > 0
                || self.dependent_regions(n).any(|r| self.cache.region_busy(r))
            {
                self.progress(
                    node,
                    State::Blocked,
                    Phase::WaitingForIo,
                    "waiting for KV access to finish",
                );
                return;
            }
        }
        let Some(n) = self.cluster.node(node) else {
            return;
        };
        if !ready && n.inventory.is_some() {
            if retry.is_none_or(|t| t <= now) {
                let msg = DrainBarrier {
                    node_id: node,
                    incarnation: n.incarnation,
                    generation: n.assignment_generation,
                    operation: id,
                    all,
                };
                self.actions
                    .push(RouterAction::PrepareStop { node_id: node, msg });
                if let Some(pending) = self.management.pending.get_mut(&id) {
                    pending.retry = Some(now + Duration::from_secs(1));
                }
            }
            self.progress(
                node,
                State::Running,
                Phase::PreparingStop,
                "waiting for local quiescence",
            );
            return;
        }
        if let Some(cohort) = cohort {
            self.progress(
                node,
                State::Running,
                Phase::PreparingStop,
                "waiting for execution group",
            );
            if cohort.iter().all(|m| {
                self.cohort_operation(*m, &cohort).is_some_and(|id| {
                    self.management
                        .pending
                        .get(&id)
                        .is_some_and(|p| p.confirmed)
                        && self
                            .management
                            .operations
                            .get(&id)
                            .is_some_and(|op| op.phase == Phase::PreparingStop)
                })
            }) {
                for &member in cohort.iter() {
                    self.node_event(member, ClusterEventKind::DrainCompleted, "");
                    self.begin_stop(member);
                }
            }
            return;
        }
        self.node_event(node, ClusterEventKind::DrainCompleted, "");
        if target == DrainTarget::Paused {
            self.cluster.node_mut(node).unwrap().lifecycle = NodeLifecycle::Paused;
            self.node_event(node, ClusterEventKind::Paused, "");
            self.finish_operation(node, State::Succeeded, "");
        } else {
            self.begin_stop(node);
        }
    }

    fn begin_stop(&mut self, node: NodeId) {
        let Some(id) = self.current_operation(node) else {
            return;
        };
        let Some(pending) = self.management.pending.get_mut(&id) else {
            return;
        };
        let Some(n) = self.cluster.node_mut(node) else {
            return;
        };
        n.lifecycle = NodeLifecycle::Stopping;
        self.management.suspect.remove(&node);
        let embedded = n.inventory.is_none();
        // Both construction and teardown can synchronously own the agent's
        // control endpoint. Keep the remaining operation budget for the ack.
        let minimum = Instant::now() + Duration::from_secs(30);
        pending.deadline = Some(pending.deadline.map_or(minimum, |at| at.max(minimum)));
        let send = !embedded || !n.replica_ids.is_empty();
        self.cluster.frozen.insert(node);
        if send {
            self.send_stop(node);
        }
        if embedded {
            self.stopped(node);
        }
    }

    fn send_stop(&mut self, node: NodeId) {
        let Some(id) = self.current_operation(node) else {
            return;
        };
        let Some(n) = self.cluster.node(node) else {
            return;
        };
        let Some(p) = self.management.pending.get_mut(&id) else {
            return;
        };
        p.retry = Some(Instant::now() + Duration::from_secs(1));
        let exiting = p.agent_exit == Some(AgentExit::Local)
            || p.command.drain().is_some_and(|spec| {
                matches!(
                    spec.target,
                    DrainTarget::NodeShutdown | DrainTarget::Deregistered
                )
            });
        self.actions.push(RouterAction::StopWorkload {
            node_id: node,
            msg: StopWorkloadMsg {
                node_id: node,
                incarnation: n.incarnation,
                generation: n.assignment_generation,
                reason: match (exiting, p.forced) {
                    (true, true) => StopWorkloadMsg::FORCED_SHUTDOWN,
                    (true, false) => StopWorkloadMsg::SHUTDOWN,
                    (false, true) => StopWorkloadMsg::DRAIN_TIMEOUT,
                    (false, false) => "workload stop",
                }
                .into(),
            },
        });
        self.progress(
            node,
            State::Running,
            Phase::Stopping,
            "waiting for WORKLOAD_STOPPED",
        );
    }

    fn stopped(&mut self, node: NodeId) {
        let Some(id) = self.current_operation(node) else {
            return;
        };
        let Some(p) = self.management.pending.get(&id) else {
            return;
        };
        if let Some(cohort) = p.cohort.clone() {
            self.group_member_stopped(id, &cohort);
            return;
        }
        let Some(target) = p.command.drain().map(|spec| spec.target) else {
            return;
        };
        let exiting = p.agent_exit == Some(AgentExit::Local);
        self.detach_node_regions_and_workloads(node);
        self.cluster.frozen.remove(&node);
        self.node_event(node, ClusterEventKind::WorkloadStopped, "");
        if exiting && target == DrainTarget::Restart {
            self.remove_daemon(node);
            self.finish_operation(node, State::Cancelled, "restart superseded by shutdown");
            return;
        }
        match target {
            DrainTarget::Restart => {
                let Some(assignment) = self.cluster.node(node).and_then(|n| n.assignment.clone())
                else {
                    self.finish_operation(node, State::Failed, "assignment unavailable");
                    return;
                };
                if self.unfenced_operations(node) > 0 {
                    self.finish_operation(node, State::Failed, "workload has unfenced I/O");
                    return;
                }
                if let Err(e) = self.reassign_node(node, assignment) {
                    self.finish_operation(node, State::Failed, &e);
                    return;
                }
                let Some(pending) = self.management.pending.get_mut(&id) else {
                    return;
                };
                pending.retry = None;
                pending.deadline = None;
                self.progress(
                    node,
                    State::Running,
                    Phase::Starting,
                    "waiting for registration",
                );
                return;
            }
            DrainTarget::NodeShutdown | DrainTarget::Deregistered => self.remove_daemon(node),
            _ if exiting => self.remove_daemon(node),
            _ => {}
        }
        self.finish_operation(node, State::Succeeded, "");
    }

    pub(super) fn remove_daemon(&mut self, node: NodeId) {
        self.node_event(node, ClusterEventKind::Deregistered, "");
        self.executions.forget(node);
        self.management.loading.remove(&node);
        self.migrations.remove_node(node);
        self.cluster.frozen.remove(&node);
        self.node_known_regions.remove(&node);
        if let Some(n) = self.cluster.remove_node(node) {
            self.forget_resources(&n.replica_ids);
            if let Some(target_addr) = n.control_addr {
                self.actions.push(RouterAction::ShutdownNode {
                    target_addr,
                    msg: ShutdownNodeMsg {
                        node_id: node,
                        incarnation: n.incarnation,
                        generation: n.assignment_generation,
                        reason: "deregistered".into(),
                    },
                });
            }
        }
    }

    pub fn on_stop_ready(&mut self, msg: DrainBarrier) {
        let Some(op) = self.operation(msg.operation) else {
            return;
        };
        if op.node_id == msg.node_id
            && op.phase == Phase::PreparingStop
            && op.state == State::Running
            && op.incarnation == msg.incarnation
            && op.generation == msg.generation
            && let Some(p) = self.management.pending.get_mut(&msg.operation)
            && msg.all == !matches!(p.command, NodeCommand::Pause(PauseScope::Compute, _))
        {
            p.confirmed = true;
            p.retry = None;
            self.drive_one(msg.node_id, Instant::now());
        }
    }

    pub fn on_workload_stopped(&mut self, msg: WorkloadStoppedMsg, from: Option<Addr>) {
        let node = msg.node_id;
        let Some(n) = self.cluster.node(node) else {
            return;
        };
        if msg.incarnation != n.incarnation
            || msg.generation != n.assignment_generation
            || from.is_some_and(|a| Some(a) != n.control_addr)
        {
            return;
        }
        match n.lifecycle {
            NodeLifecycle::Stopping => self.stopped(node),
            NodeLifecycle::Starting if self.distributed_assignment(node).is_some() => {
                self.retire_nodes(&[node], NodeLossReason::RegistrationFailed);
            }
            NodeLifecycle::Starting => {
                self.management.loading.remove(&node);
                let n = self.cluster.node_mut(node).unwrap();
                n.lifecycle = NodeLifecycle::Stopped;
                n.healthy = false;
                self.finish_operation(node, State::Failed, "workload startup failed");
                self.node_event(node, ClusterEventKind::WorkloadFailed, "");
                self.policy_workload_failed(node);
            }
            NodeLifecycle::Stopped | NodeLifecycle::Failed | NodeLifecycle::Deregistered => {}
            _ => self.retire_nodes(&[node], NodeLossReason::WorkloadExited),
        }
    }

    pub(in crate::router) fn on_drain_request(&mut self, msg: DrainRequestMsg) {
        let node = msg.node_id;
        let Some(n) = self.cluster.node(node) else {
            return;
        };
        if n.incarnation != msg.incarnation || n.assignment_generation != msg.generation {
            return;
        }
        let mut spec = self.management.defaults.clone();
        spec.target = DrainTarget::NodeShutdown;
        let budget = msg
            .timeout_ms
            .saturating_sub((msg.timeout_ms / 5).min(2000));
        spec.timeout_ms = Some(budget);
        spec.on_timeout = TimeoutAction::Force;
        let members = if n.lifecycle == NodeLifecycle::Stopped {
            vec![node]
        } else {
            self.execution_cohort(&[node])
        };
        if let Some(id) = self.current_operation(node) {
            let Some(op) = self.management.operations.get(&id) else {
                return;
            };
            let Some(p) = self.management.pending.get(&id) else {
                return;
            };
            let phase = op.phase;
            let cohort = p.cohort.clone();
            if phase == Phase::Stopping
                || p.agent_exit.is_some()
                || cohort.is_some() && phase != Phase::Starting
            {
                // All barriers share the shortest remaining process lifetime.
                // Once STOP has been issued only the teardown watchdog applies.
                let now = Instant::now();
                let deadline = now
                    .checked_add(Duration::from_millis(budget))
                    .unwrap_or(now);
                let deadline_ms = millis().saturating_add(budget);
                for &member in &members {
                    let op_id = match &cohort {
                        Some(group) => self.cohort_operation(member, group),
                        None => (member == node).then_some(id),
                    };
                    let Some(op_id) = op_id else { continue };
                    let Some(p) = self.management.pending.get_mut(&op_id) else {
                        continue;
                    };
                    if member == node {
                        p.agent_exit = Some(AgentExit::Local);
                    } else if p.agent_exit.is_none() {
                        p.agent_exit = Some(AgentExit::Peer);
                    }
                    if phase != Phase::Stopping && p.deadline.is_none_or(|at| deadline < at) {
                        p.deadline = Some(deadline);
                        if let Some(op) = self.management.operations.get_mut(&op_id) {
                            op.deadline_ms = Some(deadline_ms);
                        }
                    }
                }
                self.node_event(
                    node,
                    ClusterEventKind::ShutdownRequested,
                    "agent exit after stop",
                );
                return;
            }
        }
        // Individual pauses and migrations must yield to a mandatory group
        // stop. Do not reopen admission while changing operation ownership.
        for &member in &members {
            if let Some(id) = self.current_operation(member)
                && self
                    .management
                    .operations
                    .get(&id)
                    .is_some_and(|op| op.phase != Phase::Starting)
            {
                self.stop_migration(member);
                self.finish_operation(member, State::Cancelled, "agent requested shutdown");
                if let Some(n) = self.cluster.node_mut(member)
                    && n.lifecycle == NodeLifecycle::Draining
                {
                    n.lifecycle = NodeLifecycle::Cordoned;
                }
                if self
                    .migrations
                    .progress(member)
                    .is_some_and(|p| p.in_flight_batches > 0)
                {
                    spec.cache = CacheDisposition::Discard;
                }
            }
        }
        if let Err(detail) =
            self.submit_operation(node, NodeCommand::Drain(spec), OperationOrigin::NodeAgent)
        {
            self.node_event(node, ClusterEventKind::ShutdownRejected, &detail);
            // A partially prepared or suspect distributed group cannot reach
            // its barriers before the exiting agent relinquishes its resources.
            if members.len() > 1 {
                self.retire_nodes(&members, NodeLossReason::WorkloadExited);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_link::{EndpointOpts, Link, LinkConfig};

    #[test]
    fn stopping_uses_the_drain_budget_and_retires_only_the_original_session() {
        let link = Link::new(LinkConfig {
            name: "retirement".into(),
            ..Default::default()
        })
        .unwrap();
        let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
        let mut agent = link.endpoint("agent", EndpointOpts::default()).unwrap();
        let other = link.endpoint("other", EndpointOpts::default()).unwrap();
        let mut router = Router::new(
            crate::defaults::default_policy(),
            RouterConfig {
                heartbeat_timeout: Some(Duration::from_secs(5)),
                ..Default::default()
            },
        )
        .with_node_assigner(|_: &NodeState, _: &ClusterState| Some(NodeAssignment::default()));
        let addr = router_ep.addr();
        let hello = router
            .on_node_hello(
                NodeHelloReq {
                    node_name: "worker".into(),
                    proc_name: link.name().into(),
                    control_ep: "agent".into(),
                    incarnation: IncarnationId(42),
                    link_addr: None,
                    transport_peer_addr: "loopback:node".into(),
                    labels: Default::default(),
                    role_hint: None,
                    inventory: Default::default(),
                    await_controller: false,
                },
                Some(Peer::LOCAL),
                Some(agent.addr()),
            )
            .unwrap();
        let node = hello.node_id;
        router
            .register_node(
                RegisterNodeReq {
                    node_id: Some(node),
                    incarnation: hello.incarnation,
                    assignment_generation: 1,
                    proc_name: link.name().into(),
                    control_ep: "agent".into(),
                    link_addr: None,
                    transport_peer_addr: "loopback:node".into(),
                    host_mem_bytes: 0,
                    preprocess: None,
                    host_pools: vec![],
                    frontier_pools: vec![],
                    replicas: vec![],
                },
                Some(Peer::LOCAL),
                Some(agent.addr()),
            )
            .unwrap();
        let mut service = RouterEndpoint::new(router, link, router_ep);
        let router = service.router_mut();
        let op = router
            .submit_command(
                node,
                NodeCommand::Drain(DrainSpec {
                    target: DrainTarget::NodeShutdown,
                    cache: CacheDisposition::Discard,
                    timeout_ms: Some(180_000),
                    ..Default::default()
                }),
            )
            .unwrap();
        let barrier = router
            .take_actions()
            .into_iter()
            .find_map(|action| match action {
                RouterAction::PrepareStop { msg, .. } => Some(msg),
                _ => None,
            })
            .unwrap();
        router.on_stop_ready(barrier);
        let start = Instant::now();
        let middle = start + Duration::from_secs(90);
        router.check_health(middle);
        router.drive_one(node, middle);
        assert_eq!(router.operation(op).unwrap().phase, Phase::Stopping);
        router.drive_one(node, start + Duration::from_secs(181));
        assert_eq!(router.operation(op).unwrap().state, State::Failed);
        assert_eq!(
            router.retired_nodes()[0].reason,
            NodeLossReason::StopTimeout
        );
        service.poll();
        let Some(Incoming::Message(msg)) = agent.poll() else {
            panic!("expected shutdown")
        };
        let shutdown = msg.take(&SHUTDOWN_NODE).unwrap();
        assert_eq!(shutdown.node_id, node);
        assert_eq!(shutdown.incarnation, hello.incarnation);
        assert_eq!(shutdown.generation, 1);

        let ack = WorkloadStoppedMsg {
            node_id: node,
            incarnation: hello.incarnation,
            generation: 1,
        };
        other
            .send(addr, &WORKLOAD_STOPPED, ack.clone(), SendOpts::default())
            .unwrap();
        agent
            .send(
                addr,
                &WORKLOAD_STOPPED,
                WorkloadStoppedMsg {
                    generation: 2,
                    ..ack.clone()
                },
                SendOpts::default(),
            )
            .unwrap();
        service.poll();
        assert!(!service.router().retired_nodes()[0].late_stop_ack);
        agent
            .send(addr, &WORKLOAD_STOPPED, ack, SendOpts::default())
            .unwrap();
        service.poll();
        assert!(service.router().retired_nodes()[0].late_stop_ack);
        assert_eq!(service.router().operation(op).unwrap().state, State::Failed);
        assert_eq!(
            service.router().cluster().node(node).unwrap().lifecycle,
            NodeLifecycle::Failed
        );
    }
}
