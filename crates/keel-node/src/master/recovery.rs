//! Three-tier single-replica self-healing state machine and Master reconnection handshake.
//!
//! - Tier 1: Hot Reattach (`preserve_kv_v1`) -> `REPLICA_REATTACHED` (`HotReattach`)
//! - Tier 2: Cold Rebuild + Fresh GPU Region Allocation -> `REPLICA_REGIONS_INVALIDATED` ->
//!   non-blocking background rebuild -> `REPLICA_REATTACHED` (`ColdRebuild`)
//! - Tier 3: Sliding-Window Circuit Breaker + Hardware Fault Detection + Quarantine +
//!   optional cooldown single-probe retry + Operator `RECOVER_REPLICA`

use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};

use keel_engine::{RecoveryPolicy, RecoveryStatus, StepReplica, is_hardware_fault};
use keel_router::wire::{
    REPLICA_REATTACHED, RecoverReplicaCmd, ReplicaHealthState, ReplicaReattachedReply,
    ReplicaReattachedReq, ReplicaRecoveryMode, ReplicaRegionsInvalidatedMsg,
};

use super::*;

const REATTACH_INITIAL_BACKOFF: Duration = Duration::from_millis(100);
const REATTACH_MAX_BACKOFF: Duration = Duration::from_secs(2);

#[derive(Debug, Clone)]
pub(super) struct ReplicaCircuitBreaker {
    failures: VecDeque<Instant>,
    pub(super) max_failures: u32,
    pub(super) window: Duration,
    pub(super) cold_rebuild_attempts: u8,
    pub(super) initial_backoff: Duration,
    pub(super) max_backoff: Duration,
    pub(super) quarantine_cooldown: Option<Duration>,
    pub(super) quarantined_at: Option<Instant>,
    pub(super) hardware_fault: bool,
    pub(super) cooldown_probe_used: bool,
    pub(super) pending_failure: bool,
    pending_death: Option<String>,
}

impl ReplicaCircuitBreaker {
    pub(super) fn from_policy(policy: RecoveryPolicy) -> Self {
        Self {
            failures: VecDeque::new(),
            max_failures: policy.circuit_breaker_max_failures,
            window: policy.circuit_breaker_window,
            cold_rebuild_attempts: policy.cold_rebuild_attempts,
            initial_backoff: policy.initial_backoff,
            max_backoff: policy.max_backoff,
            quarantine_cooldown: policy.quarantine_cooldown,
            quarantined_at: None,
            hardware_fault: false,
            cooldown_probe_used: false,
            pending_failure: false,
            pending_death: None,
        }
    }

    pub(super) fn update_policy(&mut self, policy: RecoveryPolicy) {
        self.max_failures = policy.circuit_breaker_max_failures;
        self.window = policy.circuit_breaker_window;
        self.cold_rebuild_attempts = policy.cold_rebuild_attempts;
        self.initial_backoff = policy.initial_backoff;
        self.max_backoff = policy.max_backoff;
        self.quarantine_cooldown = policy.quarantine_cooldown;
    }

    pub(super) fn prune(&mut self, now: Instant) {
        while let Some(&oldest) = self.failures.front() {
            if now.saturating_duration_since(oldest) >= self.window {
                self.failures.pop_front();
            } else {
                break;
            }
        }
    }

    pub(super) fn record_failure(&mut self, now: Instant) -> u32 {
        self.prune(now);
        self.failures.push_back(now);
        self.failures.len() as u32
    }

    pub(super) fn failures_in_window(&mut self, now: Instant) -> u32 {
        self.prune(now);
        self.failures.len() as u32
    }

    pub(super) fn is_tripped(&mut self, now: Instant) -> bool {
        self.max_failures > 0 && self.failures_in_window(now) >= self.max_failures
    }

    pub(super) fn mark_quarantined(&mut self, now: Instant, hardware_fault: bool) {
        self.quarantined_at = Some(now);
        self.hardware_fault = hardware_fault;
    }

    pub(super) fn mark_recovered(&mut self) {
        self.quarantined_at = None;
        self.hardware_fault = false;
        self.cooldown_probe_used = false;
    }

    pub(super) fn reset(&mut self) {
        self.failures.clear();
        self.quarantined_at = None;
        self.hardware_fault = false;
        self.cooldown_probe_used = false;
    }

    pub(super) fn cooldown_deadline(&self) -> Option<Instant> {
        if self.hardware_fault || self.cooldown_probe_used {
            return None;
        }
        let cd = self.quarantine_cooldown?;
        let at = self.quarantined_at?;
        Some(at + cd)
    }
}

pub(super) enum ColdRebuildEvent {
    Fenced(mpsc::Sender<keel_engine::RetiredWorkspace>),
    BindingsDropped,
    Starting {
        attempt: u8,
    },
    Ready {
        replica: Box<Replica>,
        slots_per_kind: Vec<u32>,
    },
    Failed {
        reason: String,
        hardware_fault: bool,
    },
}

pub(super) struct ColdRebuildWorker {
    events: Receiver<ColdRebuildEvent>,
    cancel: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ColdRebuildWorker {
    pub(super) fn stop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
        for ev in self.events.try_iter() {
            if let ColdRebuildEvent::Ready { mut replica, .. } = ev {
                replica.shutdown(false);
            }
        }
    }

    pub(super) fn abandon_for_exit(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(handle) = self.handle.as_ref() {
            handle.thread().unpark();
        }
        for ev in self.events.try_iter() {
            if let ColdRebuildEvent::Ready { mut replica, .. } = ev {
                replica.shutdown(false);
                std::mem::forget(replica);
            }
        }
    }
}

impl Drop for ColdRebuildWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

pub(super) struct ColdRebuildState {
    reason: String,
    worker: ColdRebuildWorker,
    release: Option<mpsc::Sender<keel_engine::RetiredWorkspace>>,
}

pub(super) struct PendingReattach {
    pub(super) req: ReplicaReattachedReq,
    pub(super) in_flight_call: Option<CallId>,
    pub(super) retry_at: Option<Instant>,
    pub(super) backoff: Duration,
    pub(super) rebuilt: Option<(Box<Replica>, Vec<u32>, Vec<EngineRegionId>)>,
}

impl Drop for PendingReattach {
    fn drop(&mut self) {
        if let Some((mut replica, _, _)) = self.rebuilt.take() {
            replica.shutdown(false);
        }
    }
}

impl NodeMaster {
    pub(super) fn stop_replica_recovery_tasks(&mut self, rid: ReplicaId) {
        if let Some(managed) = self.replicas.get_mut(&rid) {
            // Dropping the worker cancels and joins it before another attempt.
            drop(managed.cold_rebuild.take());
            if let Some(fence) = managed.fence_worker.take() {
                let _ = fence.join();
            }
            if let Some(pending) = managed.pending_reattach.take()
                && let Some(call_id) = pending.in_flight_call
            {
                self.pending_reattach_calls.remove(&call_id);
                self.endpoint.cancel(call_id);
            }
        }
    }

    pub(super) fn stop_all_cold_rebuilds(&mut self) {
        let ids: Vec<ReplicaId> = self.replicas.keys().copied().collect();
        for rid in ids {
            self.stop_replica_recovery_tasks(rid);
        }
    }

    pub(super) fn abandon_all_recovery_tasks(&mut self) {
        let ids: Vec<ReplicaId> = self.replicas.keys().copied().collect();
        for rid in ids {
            let mut call_to_cancel = None;
            if let Some(managed) = self.replicas.get_mut(&rid) {
                if let Some(cold) = managed.cold_rebuild.as_mut() {
                    cold.worker.abandon_for_exit();
                }
                if let Some(pending) = managed.pending_reattach.as_mut() {
                    call_to_cancel = pending.in_flight_call.take();
                    if let Some((replica, _, _)) = pending.rebuilt.as_mut() {
                        replica.shutdown(false);
                    }
                }
            }
            if let Some(call_id) = call_to_cancel {
                self.pending_reattach_calls.remove(&call_id);
                self.endpoint.cancel(call_id);
            }
        }
    }

    pub(super) fn recovery_next_deadline(&self) -> Option<Instant> {
        let mut dl: Option<Instant> = None;
        let mut consider = |at: Instant| {
            dl = Some(dl.map_or(at, |cur| cur.min(at)));
        };
        for (&rid, managed) in &self.replicas {
            if managed.replica.kv_pool().expansion_pending() {
                consider(Instant::now() + Duration::from_millis(10));
            }
            if let Some(pending) = &managed.pending_reattach
                && pending.in_flight_call.is_none()
                && self.is_registered()
            {
                if self.replica_dma_pending(rid) {
                    consider(Instant::now() + Duration::from_millis(5));
                } else {
                    consider(pending.retry_at.unwrap_or_else(Instant::now));
                }
            }
            if managed
                .cold_rebuild
                .as_ref()
                .is_some_and(|state| state.release.is_some())
                || managed.fence_worker.is_some()
                || (managed.circuit_breaker.pending_failure
                    && !managed.replica.engine_fence_pending())
            {
                consider(Instant::now() + Duration::from_millis(5));
            }
            if !self.node_draining
                && matches!(managed.health_state, ReplicaHealthState::Quarantined { .. })
                && !managed.circuit_breaker.pending_failure
                && managed.cold_rebuilder.is_some()
                && managed.cold_rebuild.is_none()
                && managed.pending_reattach.is_none()
                && let Some(at) = managed.circuit_breaker.cooldown_deadline()
            {
                consider(at);
            }
        }
        dl
    }

    pub(super) fn on_replica_began_hot_recovery(&mut self, rid: ReplicaId) {
        let now = Instant::now();
        let (is_role_switch, cause, tripped, hardware_fault, epoch) = {
            let Some(managed) = self.replicas.get_mut(&rid) else {
                return;
            };
            managed
                .circuit_breaker
                .update_policy(managed.replica.recovery_policy());
            let is_role_switch = managed.restart_target.is_some();
            let cause = managed
                .replica
                .recovery_cause()
                .unwrap_or("engine replica lost")
                .to_owned();
            if is_role_switch {
                return;
            }
            let _failures = managed.circuit_breaker.record_failure(now);
            let tripped = managed.circuit_breaker.is_tripped(now);
            let hardware_fault = is_hardware_fault(&cause);
            (
                is_role_switch,
                cause,
                tripped,
                hardware_fault,
                managed.replica_epoch,
            )
        };
        if is_role_switch {
            return;
        }
        if hardware_fault {
            if let Some(managed) = self.replicas.get_mut(&rid) {
                managed.replica.abort_recovery_to_quarantine(cause.clone());
            }
            self.transition_replica_quarantined(rid, cause, true);
            return;
        }
        if tripped {
            let reason = format!("circuit breaker tripped: {cause}");
            if let Some(managed) = self.replicas.get_mut(&rid) {
                managed.replica.abort_recovery_to_quarantine(reason.clone());
            }
            self.transition_replica_quarantined(rid, reason, false);
            return;
        }
        if let Some(managed) = self.replicas.get_mut(&rid) {
            managed.healthy = false;
            managed.health_state = ReplicaHealthState::Recovering {
                epoch,
                mode: ReplicaRecoveryMode::HotReattach,
                attempt: 1,
                reason: cause.clone(),
            };
        }
        self.event("replica.recovering")
            .num("replica", rid.0.into())
            .num("epoch", epoch)
            .label("mode", "hot_reattach")
            .text("reason", &cause)
            .warn()
            .emit();
        self.send_heartbeat_now();
    }

    fn extent_exports(
        &self,
        managed: &ManagedReplica,
        node: NodeId,
    ) -> Result<Vec<RegionExport>, NodeError> {
        let pool = managed.replica.kv_pool();
        let bases = pool.extent_slots(true);
        if bases.len() != managed.global_workspace_regions.len()
            || bases.len() != managed.slots_per_kind.len()
        {
            return Err(NodeError::Registration("incomplete extent geometry".into()));
        }
        let mut exports = Vec::new();
        for (i, ((region, &slots), base)) in managed
            .global_workspace_regions
            .iter()
            .zip(&managed.slots_per_kind)
            .zip(bases)
            .enumerate()
        {
            if base == slots {
                continue;
            }
            let kind = u16::try_from(i)
                .map_err(|_| NodeError::Registration("extent kind out of range".into()))?;
            let mut ranks =
                self.export_local_region(KindId(kind), EngineRegionId(region.0), slots)?;
            for rank in &mut ranks {
                rank.node = node;
                rank.mapping_generation = pool.extent_generation();
            }
            exports.extend(ranks);
        }
        Ok(exports)
    }

    pub(super) fn on_kv_extent_query(&mut self, query: keel_router::wire::KvExtentQuery) {
        let Some(m) = self.replicas.get(&query.replica_id) else {
            return;
        };
        let pool = m.replica.kv_pool();
        if self.registered_id() == Some(query.node_id)
            && self.config.incarnation == query.incarnation
            && !self.node_draining
            && !self.drain.has_barrier()
            && m.accepting()
            && !m.draining
            && m.role == ReplicaRole::Decode
            && m.role_generation == query.role_generation
            && m.replica_epoch == query.replica_epoch
            && pool.segmented()
            && pool.extent_generation() == query.mapping_gen
            && pool.every_page_slots() == pool.total_every_page_slots()
        {
            self.send_kv_extent(query.replica_id, query.node_id);
        }
    }

    fn send_kv_extent(&mut self, rid: ReplicaId, node_id: NodeId) {
        let Some(m) = self.replicas.get(&rid) else {
            return;
        };
        let exports = match self.extent_exports(m, node_id) {
            Ok(exports) => exports,
            Err(e) => {
                self.transition_replica_quarantined(rid, e.to_string(), false);
                return;
            }
        };
        let pool = m.replica.kv_pool();
        let update = keel_router::wire::KvExtentExpanded {
            node_id,
            incarnation: self.config.incarnation,
            replica_id: rid,
            replica_epoch: m.replica_epoch,
            role_generation: m.role_generation,
            mapping_gen: pool.extent_generation(),
            active_slots_per_kind: pool.extent_slots(false),
            updated_region_exports: exports,
        };
        self.enqueue_ctrl(OutboundCtrl::ExtentExpanded(update));
    }

    pub(super) fn poll_kv_expansion(&mut self, rid: ReplicaId) -> usize {
        let node = self.registered_id();
        let Some(m) = self.replicas.get_mut(&rid) else {
            return 0;
        };
        if !m.replica.kv_pool().expansion_pending() {
            return 0;
        }
        if node.is_none()
            || self.node_draining
            || self.drain.has_barrier()
            || m.draining
            || !m.accepting()
            || m.role != ReplicaRole::Decode
            || m.last_role_ack.is_none()
        {
            m.replica.cancel_kv_expansion();
        }
        match m
            .replica
            .poll_kv_expansion(m.role_generation, m.replica_epoch, &self.mover)
        {
            Ok(false) => {
                if m.replica.kv_pool().expansion_pending() {
                    return 0;
                }
                if let Some((epoch, cmd)) = m.after_expansion.take()
                    && epoch == m.replica_epoch
                    && node == Some(cmd.node_id)
                {
                    self.on_set_replica_role(cmd);
                }
            }
            Err(e) => self.transition_replica_quarantined(rid, e.to_string(), false),
            Ok(true) => {
                if let Some(node_id) = node {
                    self.send_kv_extent(rid, node_id);
                }
            }
        }
        1
    }

    pub(super) fn on_replica_hot_recovery_result(
        &mut self,
        rid: ReplicaId,
        result: Result<(), String>,
    ) {
        match result {
            Ok(()) => {
                let role_cmd = self
                    .replicas
                    .get_mut(&rid)
                    .and_then(|m| m.restart_target.take());
                if let Some(mut cmd) = role_cmd {
                    if let Some(action) = &cmd.kv_extent_action {
                        let Some(managed) = self.replicas.get(&rid) else {
                            return;
                        };
                        cmd.active_slots_per_kind = managed.replica.kv_pool().extent_slots(false);
                        if matches!(action, keel_router::wire::KvExtentAction::Shrink { .. }) {
                            match self.extent_exports(managed, cmd.node_id) {
                                Ok(exports) => cmd.updated_region_exports = exports,
                                Err(e) => {
                                    self.transition_replica_quarantined(rid, e.to_string(), false);
                                    return;
                                }
                            }
                        }
                    }

                    let valid = {
                        let Some(managed) = self.replicas.get_mut(&rid) else {
                            return;
                        };
                        cmd.capabilities = Some(node_capabilities(
                            managed.replica.registration_capabilities(),
                        ));
                        cmd.receipt = Some(managed.replica.registration().clone());
                        cmd.valid_applied_metadata()
                    };
                    if !valid {
                        let reason = format!("engine does not support role {:?}", cmd.role);
                        self.transition_replica_quarantined(rid, reason, false);
                    } else if let Some(managed) = self.replicas.get_mut(&rid) {
                        managed.healthy = true;
                        managed.health_state = ReplicaHealthState::Online {
                            epoch: managed.replica_epoch,
                        };
                        if cmd.restart && managed.role_rebuilder.is_some() {
                            managed.defaults.refresh_batch(&managed.replica);
                            managed.refresh_input_defaults();
                        }
                        managed.restore_replica_tuning();
                        managed.role_generation = cmd.generation;
                        managed.role = cmd.role;
                        managed.tier = cmd.tier.clone();
                        managed.last_role_ack = Some(cmd.clone());
                        let epoch = managed.replica_epoch;
                        let mode = if cmd.restart {
                            "role_restart"
                        } else {
                            "profile_activation"
                        };
                        let expansion = match cmd.kv_extent_action {
                            Some(keel_router::wire::KvExtentAction::Expand {
                                mapping_gen, ..
                            }) => Some(mapping_gen),
                            _ => None,
                        };
                        let role_generation = cmd.generation;
                        self.enqueue_ctrl(OutboundCtrl::RoleApplied(Box::new(cmd)));
                        if let Some(generation) = expansion
                            && self.is_registered()
                            && !self.node_draining
                            && !self.drain.has_barrier()
                            && let Some(m) = self.replicas.get_mut(&rid)
                            && !m.draining
                            && let Err(e) =
                                m.replica
                                    .start_kv_expansion(generation, role_generation, epoch)
                        {
                            self.transition_replica_quarantined(rid, e.to_string(), false);
                            return;
                        }
                        self.event("replica.recovered")
                            .num("replica", rid.0.into())
                            .num("epoch", epoch)
                            .label("mode", mode)
                            .emit();
                        self.send_heartbeat_now();
                    }
                    return;
                }

                // Crash Tier-1 Hot Reattach succeeded: bump replica_epoch and execute explicit
                // `REPLICA_REATTACHED` handshake with Router BEFORE restoring `healthy = true`.
                let Some(node_id) = self.registered_id() else {
                    if let Some(managed) = self.replicas.get_mut(&rid) {
                        managed.replica_epoch = managed.replica_epoch.saturating_add(1);
                        managed.healthy = true;
                        managed.health_state = ReplicaHealthState::Online {
                            epoch: managed.replica_epoch,
                        };
                        managed.restore_replica_tuning();
                    }
                    return;
                };
                let req = {
                    let Some(managed) = self.replicas.get_mut(&rid) else {
                        return;
                    };
                    managed.replica_epoch = managed.replica_epoch.saturating_add(1);
                    let epoch = managed.replica_epoch;
                    managed.healthy = false;
                    managed.health_state = ReplicaHealthState::Recovering {
                        epoch,
                        mode: ReplicaRecoveryMode::HotReattach,
                        attempt: 1,
                        reason: "reattaching to master".into(),
                    };
                    ReplicaReattachedReq {
                        node_id,
                        incarnation: self.config.incarnation,
                        assignment_generation: self.config.assignment_generation,
                        replica_id: rid,
                        replica_epoch: epoch,
                        mode: ReplicaRecoveryMode::HotReattach,
                        retired_region_ids: Vec::new(),
                        new_region_exports: Vec::new(),
                        slots_per_kind: managed.slots_per_kind.clone(),
                        base_slots_per_kind: managed.replica.kv_pool().extent_slots(true),
                        active_slots_per_kind: managed.replica.kv_pool().extent_slots(false),
                        capabilities: node_capabilities(
                            managed.replica.registration_capabilities(),
                        ),
                        receipt: Some(managed.replica.registration().clone()),
                    }
                };
                self.start_replica_reattach_rpc(rid, req, None);
                self.send_heartbeat_now();
            }
            Err(reason) => {
                let is_role_switch = self
                    .replicas
                    .get_mut(&rid)
                    .is_some_and(|m| m.restart_target.take().is_some());
                if self
                    .replicas
                    .get(&rid)
                    .is_some_and(|m| m.replica.engine_fence_pending())
                {
                    self.transition_replica_quarantined(
                        rid,
                        format!("engine exit unconfirmed: {reason}"),
                        is_hardware_fault(&reason),
                    );
                    return;
                }
                if is_role_switch {
                    self.transition_replica_quarantined(rid, reason, false);
                    return;
                }
                if is_hardware_fault(&reason) {
                    self.transition_replica_quarantined(rid, reason, true);
                    return;
                }
                let can_cold_rebuild = {
                    let Some(managed) = self.replicas.get_mut(&rid) else {
                        return;
                    };
                    managed
                        .circuit_breaker
                        .update_policy(managed.replica.recovery_policy());
                    let now = Instant::now();
                    !managed.circuit_breaker.is_tripped(now)
                        && managed.cold_rebuilder.is_some()
                        && managed.circuit_breaker.cold_rebuild_attempts > 0
                };
                if can_cold_rebuild {
                    self.begin_cold_rebuild(rid, reason);
                } else {
                    self.transition_replica_quarantined(rid, reason, false);
                }
            }
        }
    }

    /// A death notice reports execution loss, not process exit. A direct
    /// death must first detach the client. Hot recovery owns its own fence.
    pub(super) fn on_replica_death(&mut self, rid: ReplicaId, reason: String) {
        let Some(managed) = self.replicas.get_mut(&rid) else {
            return;
        };
        managed.healthy = false;
        if managed.cold_rebuild.is_some() || managed.circuit_breaker.pending_failure {
            return;
        }
        if !matches!(managed.replica.recovery_status(), RecoveryStatus::Online)
            || matches!(managed.health_state, ReplicaHealthState::Recovering { .. })
        {
            managed.circuit_breaker.pending_death = Some(reason);
            self.flush_death(rid);
            return;
        }
        let now = Instant::now();
        let (hardware_fault, tripped, can_cold_rebuild) = {
            managed
                .circuit_breaker
                .update_policy(managed.replica.recovery_policy());
            managed.healthy = false;
            let _failures = managed.circuit_breaker.record_failure(now);
            let hw = is_hardware_fault(&reason);
            let tripped = managed.circuit_breaker.is_tripped(now);
            let can_cold = !hw
                && !tripped
                && managed.cold_rebuilder.is_some()
                && managed.circuit_breaker.cold_rebuild_attempts > 0;
            (hw, tripped, can_cold)
        };
        if hardware_fault {
            self.transition_replica_quarantined(rid, reason, true);
        } else if tripped {
            self.transition_replica_quarantined(
                rid,
                format!("circuit breaker tripped: {reason}"),
                false,
            );
        } else if can_cold_rebuild {
            self.begin_cold_rebuild(rid, reason);
        } else {
            self.transition_replica_quarantined(rid, reason, false);
        }
    }

    fn flush_death(&mut self, rid: ReplicaId) {
        if self.replica_dma_pending(rid) {
            return;
        }
        if let Some(reason) = self
            .replicas
            .get_mut(&rid)
            .and_then(|m| m.circuit_breaker.pending_death.take())
        {
            self.fail_replica_inflight(
                rid,
                "replica_dead",
                format!("replica {rid:?} dead: {reason}"),
            );
        }
    }

    /// Failure notifications return leases. A heartbeat may close admission
    /// while these users are still active, but cannot acknowledge their exit.
    pub(super) fn replica_dma_pending(&self, rid: ReplicaId) -> bool {
        self.replica_io_pending(rid)
            || self.replicas.get(&rid).is_some_and(|managed| {
                let pool = managed.replica.kv_pool();
                (managed.cold_rebuild.is_some() || pool.layout_regions().is_empty())
                    && !managed.global_workspace_regions.is_empty()
                    && !pool.retirement_complete()
            })
    }

    fn replica_io_pending(&self, rid: ReplicaId) -> bool {
        self.replicas.get(&rid).is_some_and(|managed| {
            managed.replica.engine_fence_pending()
                || managed.replica.kv_pool().expansion_pending()
                || managed.replica.has_pending_loads()
                || self.replica_moves_pending(rid)
        })
    }

    fn finish_retirement(&mut self, rid: ReplicaId, reason: &str) {
        let Some(managed) = self.replicas.get_mut(&rid) else {
            return;
        };
        if !managed.replica.kv_pool().retirement_complete() {
            return;
        }
        let retired = std::mem::take(&mut managed.global_workspace_regions);
        if retired.is_empty() {
            return;
        }
        let epoch = managed.replica_epoch;
        if let Some(node_id) = self.registered_id() {
            self.enqueue_ctrl(OutboundCtrl::ReplicaRegionsInvalidated(
                ReplicaRegionsInvalidatedMsg {
                    node_id,
                    incarnation: self.config.incarnation,
                    assignment_generation: self.config.assignment_generation,
                    replica_id: rid,
                    replica_epoch: epoch,
                    retired_region_ids: retired,
                    reason: reason.to_owned(),
                },
            ));
        }
    }

    fn release_cold_workspace(&mut self, rid: ReplicaId) -> bool {
        if !self.replicas.get_mut(&rid).is_some_and(|managed| {
            managed
                .cold_rebuild
                .as_ref()
                .is_some_and(|state| state.release.is_some())
                && managed.replica.poll_pending_loads_settled()
        }) || self.replica_io_pending(rid)
        {
            return false;
        }
        let Some(managed) = self.replicas.get_mut(&rid) else {
            return false;
        };
        let Some(release) = managed
            .cold_rebuild
            .as_mut()
            .and_then(|state| state.release.take())
        else {
            return false;
        };
        for &id in managed.replica.kv_pool().layout_regions() {
            self.layouts.remove(id);
        }
        managed.local_region_map.clear();
        for id in &managed.registration_regions {
            self.local_to_global_region.remove(id);
        }
        managed.replica.rebind_global_regions(Vec::new());
        match managed.replica.take_retired_workspace() {
            Ok(bindings) => {
                let _ = release.send(bindings);
            }
            Err(error) => {
                drop(release);
                self.transition_replica_quarantined(
                    rid,
                    format!("cannot retire old KV workspace: {error}"),
                    false,
                );
            }
        }
        true
    }

    pub(super) fn begin_cold_rebuild(&mut self, rid: ReplicaId, reason: String) {
        let Some(rebuilder) = self
            .replicas
            .get(&rid)
            .and_then(|m| m.cold_rebuilder.clone())
        else {
            self.transition_replica_quarantined(
                rid,
                format!("{reason} (no cold rebuilder configured)"),
                false,
            );
            return;
        };
        self.retire_workspace(rid, reason, Some(rebuilder));
    }

    fn retire_workspace(
        &mut self,
        rid: ReplicaId,
        reason: String,
        rebuilder: Option<ReplicaColdRebuilder>,
    ) {
        self.stop_replica_recovery_tasks(rid);
        let Some(managed) = self.replicas.get_mut(&rid) else {
            return;
        };
        managed.healthy = false;
        managed.restart_target = None;
        managed.circuit_breaker.pending_failure = false;
        managed.circuit_breaker.pending_death = None;
        let old_client = managed
            .replica
            .detach_client_for_cold_rebuild(reason.clone());
        if old_client.is_none() && managed.replica.engine_fence_pending() {
            self.transition_replica_quarantined(
                rid,
                format!("previous engine fence unconfirmed: {reason}"),
                false,
            );
            return;
        }
        self.mover
            .cancel_regions(managed.replica.kv_pool().layout_regions());
        let role = managed.role;
        let tier = managed.tier.clone();
        let attempts = managed.circuit_breaker.cold_rebuild_attempts.max(1);
        let initial_backoff = managed.circuit_breaker.initial_backoff;
        let max_backoff = managed.circuit_breaker.max_backoff;
        let epoch = managed.replica_epoch;
        if rebuilder.is_some() {
            managed.health_state = ReplicaHealthState::Recovering {
                epoch,
                mode: ReplicaRecoveryMode::ColdRebuild,
                attempt: 1,
                reason: reason.clone(),
            };
            self.event("replica.recovering")
                .num("replica", rid.0.into())
                .num("epoch", epoch)
                .label("mode", "cold_rebuild")
                .text("reason", &reason)
                .warn()
                .emit();
        }
        let (tx, events) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let waker = self.recovery_waker.clone();
        let wake = move || {
            let wake = waker.lock().clone();
            if let Some(w) = wake {
                w.wake();
            }
        };

        let spawn = thread::Builder::new()
            .name(format!("keel-cold-rebuild-{}", rid.0))
            .spawn(move || {
                if let Some(mut old) = old_client
                    && let Err(e) = old.shutdown_fenced(false)
                {
                    let _ = tx.send(ColdRebuildEvent::Failed {
                        reason: format!("cannot fence old engine before cold rebuild: {e}"),
                        hardware_fault: false,
                    });
                    wake();
                    return;
                }
                // Only the reactor owns the old replica. Ask for its backing
                // after the engine fence, then deregister off the reactor before
                // a fresh memory offer or reservation can include the old pool.
                let (release, backing) = mpsc::channel();
                if tx.send(ColdRebuildEvent::Fenced(release)).is_err() {
                    return;
                }
                wake();
                let mut retired = loop {
                    if stop.load(Ordering::Acquire) {
                        return;
                    }
                    match backing.recv_timeout(Duration::from_millis(50)) {
                        Ok(bindings) => break bindings,
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                };
                let Some(rebuilder) = rebuilder else {
                    drop(retired);
                    let _ = tx.send(ColdRebuildEvent::BindingsDropped);
                    wake();
                    return;
                };
                let mut delay = initial_backoff.min(max_backoff);
                for attempt in 1..=attempts {
                    if attempt > 1 {
                        thread::park_timeout(delay);
                        delay = delay.saturating_mul(2).min(max_backoff);
                    }
                    if stop.load(Ordering::Acquire) {
                        return;
                    }
                    let result = if retired.try_release() {
                        if tx.send(ColdRebuildEvent::Starting { attempt }).is_err() {
                            return;
                        }
                        wake();
                        keel_engine_protocol::client::with_startup_cancel(stop.clone(), || {
                            rebuilder(role, tier.as_ref(), None)
                        })
                    } else {
                        Err(
                            "old KV registration still referenced or deregistration unconfirmed"
                                .into(),
                        )
                    };
                    match result {
                        Ok((mut replica, slots_per_kind)) => {
                            if stop.load(Ordering::Acquire) {
                                replica.shutdown(false);
                                return;
                            }
                            let _ = tx.send(ColdRebuildEvent::Ready {
                                replica: Box::new(replica),
                                slots_per_kind,
                            });
                            wake();
                            return;
                        }
                        Err(err) => {
                            let hw = is_hardware_fault(&err);
                            if hw || attempt == attempts {
                                let msg = if hw {
                                    err
                                } else {
                                    format!("cold rebuild failed after {attempt} attempt(s): {err}")
                                };
                                let _ = tx.send(ColdRebuildEvent::Failed {
                                    reason: msg,
                                    hardware_fault: hw,
                                });
                                wake();
                                return;
                            }
                        }
                    }
                }
            });

        match spawn {
            Ok(handle) => {
                if let Some(managed) = self.replicas.get_mut(&rid) {
                    managed.cold_rebuild = Some(ColdRebuildState {
                        reason,
                        release: None,
                        worker: ColdRebuildWorker {
                            events,
                            cancel,
                            handle: Some(handle),
                        },
                    });
                }
            }
            Err(e) => {
                self.transition_replica_quarantined(
                    rid,
                    format!("failed to spawn cold rebuild thread: {e}"),
                    false,
                );
            }
        }
        self.send_heartbeat_now();
    }

    pub(super) fn poll_replica_recovery(&mut self) -> usize {
        let mut work = 0;
        let rids: Vec<ReplicaId> = self.replicas.keys().copied().collect();
        let now = Instant::now();

        for rid in rids {
            if let Some(managed) = self.replicas.get_mut(&rid)
                && managed
                    .fence_worker
                    .as_ref()
                    .is_some_and(|h| h.is_finished())
            {
                if let Some(handle) = managed.fence_worker.take() {
                    let _ = handle.join();
                }
                work += 1;
            }
            // Sync live HotReattach attempt number into `health_state`.
            if let Some(managed) = self.replicas.get_mut(&rid)
                && managed.cold_rebuild.is_none()
                && managed.pending_reattach.is_none()
                && let RecoveryStatus::Starting { attempt } = managed.replica.recovery_status()
                && let ReplicaHealthState::Recovering {
                    attempt: cur_attempt,
                    ..
                } = &mut managed.health_state
            {
                *cur_attempt = *attempt;
            }

            let mut finished_ev: Option<ColdRebuildEvent> = None;
            let mut started = None;
            if let Some(managed) = self.replicas.get_mut(&rid)
                && let Some(ColdRebuildState {
                    reason,
                    release,
                    worker,
                }) = &mut managed.cold_rebuild
            {
                loop {
                    match worker.events.try_recv() {
                        Ok(ColdRebuildEvent::Fenced(resume)) => {
                            *release = Some(resume);
                            work += 1;
                            break;
                        }
                        Ok(ColdRebuildEvent::Starting { attempt: a }) => {
                            started = Some(reason.clone());
                            managed.health_state = ReplicaHealthState::Recovering {
                                epoch: managed.replica_epoch,
                                mode: ReplicaRecoveryMode::ColdRebuild,
                                attempt: a,
                                reason: reason.clone(),
                            };
                            work += 1;
                        }
                        Ok(
                            ev @ (ColdRebuildEvent::Ready { .. }
                            | ColdRebuildEvent::BindingsDropped
                            | ColdRebuildEvent::Failed { .. }),
                        ) => {
                            finished_ev = Some(ev);
                            break;
                        }
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            finished_ev = Some(ColdRebuildEvent::Failed {
                                reason: "cold rebuild worker exited unexpectedly".into(),
                                hardware_fault: false,
                            });
                            break;
                        }
                    }
                }
            }
            work += usize::from(self.release_cold_workspace(rid));
            if let Some(reason) = started {
                self.finish_retirement(rid, &reason);
                self.fail_replica_inflight(
                    rid,
                    "replica_recovering",
                    format!("replica {rid:?} entering cold rebuild: {reason}"),
                );
                self.send_heartbeat_now();
            }
            if let Some(ev) = finished_ev {
                if let Some(managed) = self.replicas.get_mut(&rid) {
                    drop(managed.cold_rebuild.take());
                }
                match ev {
                    ColdRebuildEvent::BindingsDropped => {
                        // The worker relinquished its references. The final
                        // transport owner may still be using the backing.
                        if let Some(managed) = self.replicas.get_mut(&rid) {
                            managed.circuit_breaker.pending_failure = true;
                        }
                    }
                    ColdRebuildEvent::Ready {
                        replica,
                        slots_per_kind,
                    } => {
                        self.on_cold_rebuild_ready(rid, replica, slots_per_kind);
                    }
                    ColdRebuildEvent::Failed {
                        reason,
                        hardware_fault,
                    } => {
                        self.transition_replica_quarantined(rid, reason, hardware_fault);
                    }
                    ColdRebuildEvent::Starting { .. } | ColdRebuildEvent::Fenced(_) => {
                        unreachable!()
                    }
                }
                work += 1;
            }

            if self
                .replicas
                .get(&rid)
                .is_some_and(|m| m.circuit_breaker.pending_death.is_some())
            {
                self.flush_death(rid);
            }
            work += usize::from(self.finish_quarantine(rid));

            // Drive pending `REPLICA_REATTACHED` RPC retries.
            let should_send_reattach = self.replicas.get(&rid).is_some_and(|m| {
                m.pending_reattach.as_ref().is_some_and(|p| {
                    p.in_flight_call.is_none() && p.retry_at.is_none_or(|at| now >= at)
                })
            });
            if should_send_reattach && self.is_registered() && !self.replica_dma_pending(rid) {
                self.dispatch_pending_reattach(rid);
                work += 1;
            }

            // A rejected reattachment or a tripped breaker can leave a stopped
            // engine with live registrations. A full barrier needs retirement,
            // never an attempt to start a new engine on a draining node.
            if self.drain.pending()
                && self.drain.cache_closed()
                && let Some(managed) = self.replicas.get(&rid)
                && let ReplicaHealthState::Quarantined { reason, .. } = &managed.health_state
                && !managed.circuit_breaker.pending_failure
                && managed.cold_rebuild.is_none()
                && managed.pending_reattach.is_none()
                && !managed.replica.kv_pool().layout_regions().is_empty()
                && !self.replica_dma_pending(rid)
            {
                self.retire_workspace(rid, reason.clone(), None);
                work += 1;
            }

            // Optional single-probe auto-retry after quarantine cooldown (`!hardware_fault`).
            let trigger_cooldown_probe = !self.node_draining
                && self.replicas.get_mut(&rid).is_some_and(|m| {
                    m.circuit_breaker.update_policy(m.replica.recovery_policy());
                    if matches!(m.health_state, ReplicaHealthState::Quarantined { .. })
                        && m.cold_rebuild.is_none()
                        && m.pending_reattach.is_none()
                        && !m.circuit_breaker.pending_failure
                        && m.cold_rebuilder.is_some()
                        && m.circuit_breaker
                            .cooldown_deadline()
                            .is_some_and(|dl| now >= dl)
                    {
                        m.circuit_breaker.cooldown_probe_used = true;
                        true
                    } else {
                        false
                    }
                });
            if trigger_cooldown_probe {
                self.begin_cold_rebuild(rid, "quarantine cooldown probe".into());
                work += 1;
            }
        }

        work
    }

    fn on_cold_rebuild_ready(
        &mut self,
        rid: ReplicaId,
        mut new_replica: Box<Replica>,
        slots_per_kind: Vec<u32>,
    ) {
        let Some(current) = self.replicas.get(&rid) else {
            new_replica.shutdown(false);
            return;
        };
        let next_epoch = current.replica_epoch.saturating_add(1);
        if let Err(e) = new_replica.rebind_layouts(self.layouts.clone()) {
            new_replica.shutdown(false);
            self.transition_replica_quarantined(
                rid,
                format!("rebind cold-rebuilt workspace failed: {e}"),
                false,
            );
            return;
        }
        let staging_layout_ids = new_replica.kv_pool().layout_regions().to_vec();

        let mut new_exports = Vec::new();
        for (kind_idx, &staging_rid) in staging_layout_ids.iter().enumerate() {
            let kind = KindId(kind_idx as u16);
            let slots = slots_per_kind.get(kind_idx).copied().unwrap_or(0);
            match self.export_local_region(kind, staging_rid, slots) {
                Ok(mut ex) => new_exports.append(&mut ex),
                Err(e) => {
                    new_replica.shutdown(false);
                    self.transition_replica_quarantined(
                        rid,
                        format!("export cold-rebuilt region failed: {e}"),
                        false,
                    );
                    return;
                }
            }
        }

        let Some(node_id) = self.registered_id() else {
            self.stage_cold_registration(
                rid,
                new_replica,
                slots_per_kind,
                staging_layout_ids,
                next_epoch,
            );
            return;
        };

        let req = {
            let Some(managed) = self.replicas.get_mut(&rid) else {
                new_replica.shutdown(false);
                return;
            };
            managed.replica_epoch = next_epoch;
            let epoch = next_epoch;
            managed.healthy = false;
            managed.health_state = ReplicaHealthState::Recovering {
                epoch,
                mode: ReplicaRecoveryMode::ColdRebuild,
                attempt: 1,
                reason: "reattaching rebuilt replica to master".into(),
            };
            ReplicaReattachedReq {
                node_id,
                incarnation: self.config.incarnation,
                assignment_generation: self.config.assignment_generation,
                replica_id: rid,
                replica_epoch: epoch,
                mode: ReplicaRecoveryMode::ColdRebuild,
                retired_region_ids: Vec::new(),
                new_region_exports: new_exports,
                slots_per_kind: slots_per_kind.clone(),
                base_slots_per_kind: new_replica.kv_pool().extent_slots(true),
                active_slots_per_kind: new_replica.kv_pool().extent_slots(false),
                capabilities: node_capabilities(new_replica.registration_capabilities()),
                receipt: Some(new_replica.registration().clone()),
            }
        };

        self.start_replica_reattach_rpc(
            rid,
            req,
            Some((new_replica, slots_per_kind, staging_layout_ids)),
        );
        self.send_heartbeat_now();
    }

    fn stage_cold_registration(
        &mut self,
        rid: ReplicaId,
        mut new_replica: Box<Replica>,
        slots_per_kind: Vec<u32>,
        staging_layout_ids: Vec<EngineRegionId>,
        epoch: u64,
    ) {
        // A full registration exports from the current layout IDs. Until
        // its reply arrives the staged regions are the only live mapping.
        let Some(managed) = self.replicas.get_mut(&rid) else {
            new_replica.shutdown(false);
            return;
        };
        let driver = match StepReplica::new(*new_replica) {
            Ok(driver) => driver,
            Err(e) => {
                self.transition_replica_quarantined(
                    rid,
                    format!("cannot stage rebuilt replica for registration: {e}"),
                    false,
                );
                return;
            }
        };
        managed.replica = drivers::ManagedDriver {
            runtime: Box::new(driver),
        };
        managed.global_workspace_regions = staging_layout_ids
            .into_iter()
            .map(|id| RouterRegionId(id.0))
            .collect();
        managed.slots_per_kind = slots_per_kind;
        managed.replica_epoch = epoch;
        managed.healthy = true;
        managed.health_state = ReplicaHealthState::Online {
            epoch: managed.replica_epoch,
        };
        managed.circuit_breaker.mark_recovered();
        managed.defaults = managed.replica.runtime_defaults();
        managed.refresh_input_defaults();
        managed.restore_replica_tuning();
        self.replica_fds_generation = self.replica_fds_generation.wrapping_add(1);
    }

    /// The new registration replaces the per-replica handshake with the old
    /// router. Keep the rebuilt process and advertise its staging IDs once.
    pub(super) fn adopt_pending_reattachments(&mut self) {
        let pending_ids: Vec<_> = self
            .replicas
            .iter()
            .filter_map(|(&rid, r)| r.pending_reattach.as_ref().map(|_| rid))
            .collect();
        for rid in pending_ids {
            if self.replica_dma_pending(rid) {
                continue;
            }
            let managed = self.replicas.get_mut(&rid).unwrap();
            let mut pending = managed.pending_reattach.take().unwrap();
            debug_assert!(pending.in_flight_call.is_none());
            if let Some((replica, slots, staging)) = pending.rebuilt.take() {
                self.stage_cold_registration(
                    rid,
                    replica,
                    slots,
                    staging,
                    pending.req.replica_epoch,
                );
            } else if matches!(managed.replica.recovery_status(), RecoveryStatus::Online) {
                // Hot recovery already installed the client on the existing
                // layouts. Admission stays closed until full registration.
                managed.healthy = true;
                managed.health_state = ReplicaHealthState::Online {
                    epoch: managed.replica_epoch,
                };
                managed.restore_replica_tuning();
            }
        }
    }

    fn start_replica_reattach_rpc(
        &mut self,
        rid: ReplicaId,
        req: ReplicaReattachedReq,
        rebuilt: Option<(Box<Replica>, Vec<u32>, Vec<EngineRegionId>)>,
    ) {
        if let Some(managed) = self.replicas.get_mut(&rid) {
            if let Some(prev) = managed.pending_reattach.take()
                && let Some(call_id) = prev.in_flight_call
            {
                self.pending_reattach_calls.remove(&call_id);
                self.endpoint.cancel(call_id);
            }
            managed.pending_reattach = Some(PendingReattach {
                req,
                in_flight_call: None,
                retry_at: None,
                backoff: REATTACH_INITIAL_BACKOFF,
                rebuilt,
            });
        }
        self.dispatch_pending_reattach(rid);
    }

    fn dispatch_pending_reattach(&mut self, rid: ReplicaId) {
        if self.handoff.sealing() || !self.is_registered() || self.replica_dma_pending(rid) {
            return;
        }
        self.flush_death(rid);
        let Some(req) = self
            .replicas
            .get(&rid)
            .and_then(|m| m.pending_reattach.as_ref())
            .map(|p| p.req.clone())
        else {
            return;
        };
        let opts = CallOpts {
            prio: Prio::Normal,
            flush: Flush::Now,
            deadline: Some(Instant::now() + self.config.rpc_timeout),
        };
        match self
            .endpoint
            .call(self.config.router_addr, &REPLICA_REATTACHED, req, opts)
        {
            Ok(call_id) => {
                if let Some(pending) = self
                    .replicas
                    .get_mut(&rid)
                    .and_then(|m| m.pending_reattach.as_mut())
                {
                    pending.in_flight_call = Some(call_id);
                    pending.retry_at = None;
                }
                self.pending_reattach_calls.insert(call_id, rid);
            }
            Err(_) => {
                if let Some(pending) = self
                    .replicas
                    .get_mut(&rid)
                    .and_then(|m| m.pending_reattach.as_mut())
                {
                    pending.retry_at = Some(Instant::now() + pending.backoff);
                    pending.backoff = (pending.backoff * 2).min(REATTACH_MAX_BACKOFF);
                }
            }
        }
    }

    pub(super) fn on_replica_reattached_reply(
        &mut self,
        rid: ReplicaId,
        result: Result<keel_link::ReplyBody, keel_link::Error>,
    ) {
        match result.and_then(|body| body.take(&REPLICA_REATTACHED)) {
            Ok(reply) => {
                self.apply_replica_reattached(rid, reply);
            }
            Err(keel_link::Error::Rejected(_)) => {
                // Terminal rejection from Router (e.g. incompatible capabilities or stale epoch).
                if let Some(managed) = self.replicas.get_mut(&rid) {
                    managed.pending_reattach = None;
                }
                self.transition_replica_quarantined(
                    rid,
                    "router rejected REPLICA_REATTACHED handshake".into(),
                    false,
                );
            }
            Err(_) => {
                // Transient link error/timeout while Node remains registered -> retry with backoff.
                if let Some(pending) = self
                    .replicas
                    .get_mut(&rid)
                    .and_then(|m| m.pending_reattach.as_mut())
                {
                    pending.in_flight_call = None;
                    pending.retry_at = Some(Instant::now() + pending.backoff);
                    pending.backoff = (pending.backoff * 2).min(REATTACH_MAX_BACKOFF);
                }
            }
        }
    }

    fn apply_replica_reattached(&mut self, rid: ReplicaId, reply: ReplicaReattachedReply) {
        let Some(mut pending) = self
            .replicas
            .get_mut(&rid)
            .and_then(|m| m.pending_reattach.take())
        else {
            return;
        };
        let mode = pending.req.mode;
        let epoch = reply.replica_epoch;

        if let Some((mut new_replica, new_slots_per_kind, staging_layout_ids)) =
            pending.rebuilt.take()
        {
            if reply.new_global_region_ids.len() != staging_layout_ids.len() {
                new_replica.shutdown(false);
                self.transition_replica_quarantined(
                    rid,
                    "router returned mismatched global region count on cold rebuild".into(),
                    false,
                );
                return;
            }
            let mut saved_ranks = Vec::with_capacity(staging_layout_ids.len());
            for &staging_rid in &staging_layout_ids {
                let ranks = self.layouts.ranks(staging_rid);
                self.layouts.remove(staging_rid);
                saved_ranks.push(ranks);
            }
            let mut local_region_map = HashMap::new();
            for (kind_idx, ((&local_rid, &global_rid), ranks)) in new_replica
                .kv_pool()
                .workspace()
                .regions
                .iter()
                .zip(reply.new_global_region_ids.iter())
                .zip(saved_ranks)
                .enumerate()
            {
                let kind = KindId(kind_idx as u16);
                if let Some(ranks) = ranks {
                    self.layouts.insert(EngineRegionId(global_rid.0), ranks);
                }
                local_region_map.insert(local_rid, (kind, global_rid));
            }
            new_replica.rebind_global_regions(
                reply
                    .new_global_region_ids
                    .iter()
                    .map(|r| EngineRegionId(r.0))
                    .collect(),
            );
            let boundary_kinds = new_replica
                .capabilities()
                .kv_kinds
                .iter()
                .filter(|k| k.coverage == Coverage::Boundary)
                .map(|k| k.id)
                .collect();
            let driver = match StepReplica::new(*new_replica) {
                Ok(d) => d,
                Err(e) => {
                    self.transition_replica_quarantined(
                        rid,
                        format!("failed to wrap rebuilt replica driver: {e}"),
                        false,
                    );
                    return;
                }
            };
            if let Some(managed) = self.replicas.get_mut(&rid) {
                let new_driver = drivers::ManagedDriver {
                    runtime: Box::new(driver),
                };
                managed.replica = new_driver;
                managed.defaults = managed.replica.runtime_defaults();
                managed.refresh_input_defaults();
                managed.restore_replica_tuning();
                for (&id, &global) in managed
                    .registration_regions
                    .iter()
                    .zip(&reply.new_global_region_ids)
                {
                    self.local_to_global_region.insert(id, global);
                }
                managed.global_workspace_regions = reply.new_global_region_ids;
                managed.local_region_map = local_region_map;
                managed.boundary_kinds = boundary_kinds;
                managed.slots_per_kind = new_slots_per_kind;
                managed.replica_epoch = epoch;
                managed.healthy = true;
                managed.health_state = ReplicaHealthState::Online { epoch };
                managed.circuit_breaker.mark_recovered();
                self.replica_fds_generation = self.replica_fds_generation.wrapping_add(1);
            }
        } else if let Some(managed) = self.replicas.get_mut(&rid) {
            managed.replica_epoch = epoch;
            managed.healthy = true;
            managed.health_state = ReplicaHealthState::Online { epoch };
            managed.restore_replica_tuning();
            managed.circuit_breaker.mark_recovered();
        }

        self.event("replica.recovered")
            .num("replica", rid.0.into())
            .num("epoch", epoch)
            .label(
                "mode",
                match mode {
                    ReplicaRecoveryMode::HotReattach => "hot_reattach",
                    ReplicaRecoveryMode::ColdRebuild => "cold_rebuild",
                },
            )
            .emit();
        self.send_heartbeat_now();
    }

    pub(super) fn transition_replica_quarantined(
        &mut self,
        rid: ReplicaId,
        reason: String,
        hardware_fault: bool,
    ) {
        self.stop_replica_recovery_tasks(rid);
        let now = Instant::now();
        let (epoch, failures_in_window) = {
            let Some(managed) = self.replicas.get_mut(&rid) else {
                return;
            };
            managed.healthy = false;
            managed.after_expansion = None;
            managed.restart_target = None;
            let failures = managed.circuit_breaker.failures_in_window(now);
            managed
                .circuit_breaker
                .mark_quarantined(now, hardware_fault);
            managed.circuit_breaker.pending_failure = true;
            managed.circuit_breaker.pending_death = None;
            let detached = if managed.replica.engine_client_mut().is_some() {
                managed
                    .replica
                    .detach_client_for_cold_rebuild(reason.clone())
            } else {
                None
            };
            if let Some(mut old) = detached {
                let waker = self.recovery_waker.clone();
                if let Ok(handle) = thread::Builder::new()
                    .name(format!("keel-quarantine-fence-{}", rid.0))
                    .spawn(move || {
                        let _ = old.shutdown_fenced(false);
                        let wake = waker.lock().clone();
                        if let Some(w) = wake {
                            w.wake();
                        }
                    })
                {
                    managed.fence_worker = Some(handle);
                }
                // On spawn failure, dropping the closure runs `DetachedEngineClient::drop`,
                // which performs `shutdown_fenced(false)` synchronously as fallback.
            }
            managed.replica.cancel_pending_loads();
            self.mover
                .cancel_regions(managed.replica.kv_pool().layout_regions());
            let epoch = managed.replica_epoch;
            managed.health_state = ReplicaHealthState::Quarantined {
                epoch,
                reason: reason.clone(),
                failures_in_window: failures,
                hardware_fault,
            };
            (epoch, failures)
        };
        self.event("replica.quarantined")
            .num("replica", rid.0.into())
            .num("epoch", epoch)
            .num("failures_in_window", u64::from(failures_in_window))
            .flag("hardware_fault", hardware_fault)
            .text("reason", &reason)
            .error()
            .emit();
        if !self.finish_quarantine(rid) {
            self.send_heartbeat_now();
        }
    }

    fn finish_quarantine(&mut self, rid: ReplicaId) -> bool {
        if !self.replicas.get_mut(&rid).is_some_and(|managed| {
            managed.circuit_breaker.pending_failure && managed.replica.poll_pending_loads_settled()
        }) || self.replica_dma_pending(rid)
        {
            return false;
        }
        let Some(managed) = self.replicas.get_mut(&rid) else {
            return false;
        };
        let ReplicaHealthState::Quarantined { reason, .. } = &managed.health_state else {
            return false;
        };
        let reason = reason.clone();
        managed.circuit_breaker.pending_failure = false;
        self.finish_retirement(rid, &reason);
        self.fail_replica_inflight(
            rid,
            "replica_quarantined",
            format!("replica {rid:?} quarantined: {reason}"),
        );
        self.send_heartbeat_now();
        true
    }

    /// Handles operator-initiated `RECOVER_REPLICA` command dispatched by Router via
    /// `POST /admin/v1/replicas/{id}/recover`.
    pub(super) fn on_recover_replica(&mut self, cmd: RecoverReplicaCmd) {
        if !self.matches_workload(cmd.node_id, cmd.incarnation, cmd.generation) {
            return;
        }
        let rid = cmd.replica_id;
        // A repeated command cannot bypass a pending fence or interrupt the
        // router's in-flight identity handshake.
        if self.replicas.get(&rid).is_none_or(|managed| {
            managed.cold_rebuild.is_some()
                || managed.pending_reattach.is_some()
                || managed.circuit_breaker.pending_failure
                || managed.restart_target.is_some()
                || managed.replica.engine_fence_pending()
                || matches!(
                    managed.replica.recovery_status(),
                    RecoveryStatus::Fencing | RecoveryStatus::Starting { .. }
                )
        }) {
            return;
        }
        self.stop_replica_recovery_tasks(rid);
        let (should_cold, has_cold_rebuilder, can_hot) = {
            let Some(managed) = self.replicas.get_mut(&rid) else {
                return;
            };
            managed.circuit_breaker.reset();
            managed.restart_target = None;
            let is_quarantined =
                matches!(managed.health_state, ReplicaHealthState::Quarantined { .. });
            let can_hot = managed.replica.can_restart();
            let should_cold = cmd.force_cold || is_quarantined || !can_hot;
            (should_cold, managed.cold_rebuilder.is_some(), can_hot)
        };
        if should_cold {
            if has_cold_rebuilder {
                self.begin_cold_rebuild(rid, "admin_recover".into());
            } else {
                self.transition_replica_quarantined(
                    rid,
                    "admin_recover requested cold rebuild but no cold_rebuilder is configured"
                        .into(),
                    false,
                );
            }
            return;
        }
        if can_hot {
            let hot_res = self
                .replicas
                .get_mut(&rid)
                .expect("checked exists")
                .replica
                .force_hot_recovery("admin_recover".into());
            match hot_res {
                Ok(()) => {
                    if let Some(managed) = self.replicas.get_mut(&rid) {
                        managed.healthy = false;
                        managed.health_state = ReplicaHealthState::Recovering {
                            epoch: managed.replica_epoch,
                            mode: ReplicaRecoveryMode::HotReattach,
                            attempt: 1,
                            reason: "admin_recover".into(),
                        };
                    }
                    self.event("replica.recovering")
                        .num("replica", rid.0.into())
                        .label("mode", "hot_reattach")
                        .text("reason", "admin_recover")
                        .warn()
                        .emit();
                    self.send_heartbeat_now();
                }
                Err(e) => {
                    if has_cold_rebuilder {
                        self.begin_cold_rebuild(rid, format!("admin_recover fallback: {e}"));
                    } else {
                        self.transition_replica_quarantined(
                            rid,
                            format!("admin_recover failed: {e}"),
                            false,
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use keel_engine::{EngineSession, KvPoolSpec, ReplicaBuilder, RestartMode};
    use keel_engine_mock::{MockConfig, run_slave_conn};
    use keel_engine_protocol::{ClientConfig, EngineClient, SchedulerOwner, SlaveConn};
    use keel_multithread::{LaneConfig, PoolConfig};
    use keel_router::wire::{RegisteredReplica, RegisteredResources, RegisteredWorkspace};
    use std::os::unix::net::UnixStream;

    struct NoStreams;
    impl StreamOutputFactory for NoStreams {
        fn build_stream(&self, _: &str, _: &[u8], _: Vec<String>) -> Result<StreamInit, String> {
            unreachable!()
        }
    }

    const RID: ReplicaId = ReplicaId(9);
    fn spec(fabric: &Arc<Fabric>, layouts: &Arc<Layouts>) -> ManagedReplicaSpec {
        let (master, slave) = UnixStream::pair().unwrap();
        let slave = SlaveConn::from_stream(slave).unwrap();
        thread::spawn(move || {
            let _ = run_slave_conn(MockConfig::default(), slave);
        });
        let wire = EngineClient::from_stream(master, ClientConfig::default()).unwrap();
        let plan =
            keel_engine::select_plan(wire.offer(), SchedulerOwner::Step, RestartMode::Disabled)
                .unwrap();
        let session =
            EngineSession::bind(wire, plan, fabric, layouts, None, &KvPoolSpec::default()).unwrap();
        crate::launch::ReplicaTarget {
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p",
        }
        .assemble(
            session,
            fabric,
            layouts,
            Default::default(),
            Default::default(),
            ReplicaBuilder::build,
        )
        .unwrap()
        .0
    }

    fn reply(kinds: usize, n: u32) -> RegisterNodeReply {
        RegisterNodeReply {
            node_id: NodeId(n),
            host_pools: vec![],
            frontier_pools: vec![],
            staging_regions: vec![],
            prefill_assembly: None,
            prefill_share_barrier: true,
            replicas: vec![RegisteredReplica {
                replica_id: RID,
                resources: RegisteredResources::Managed(RegisteredWorkspace {
                    workspace_pool: keel_router::PoolId(5),
                    workspace_regions: (0..kinds as u32)
                        .map(|id| RouterRegionId(n * 100 + id))
                        .collect(),
                }),
            }],
        }
    }

    pub(in crate::master) fn fixture() -> (NodeMaster, Endpoint) {
        let link = Link::new(Default::default()).unwrap();
        let router = link.endpoint("router", Default::default()).unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("stream")],
            ..Default::default()
        })
        .unwrap();
        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Arc::new(Layouts::default());
        let spec = spec(&fabric, &layouts);
        let kinds = spec.slots_per_kind.len();
        let mut config = NodeMasterConfig::new(router.addr(), "loopback:recovery");
        config.heartbeat_interval = Duration::ZERO;
        let mut node = NodeMaster::new(
            config,
            link.clone(),
            link.endpoint("node", Default::default()).unwrap(),
            fabric,
            layouts,
            &pool,
            pool.lane("stream").unwrap(),
            Arc::new(NoStreams),
            vec![],
            vec![spec],
        )
        .unwrap();
        node.apply_registration(reply(kinds, 1));
        (node, router)
    }

    #[test]
    fn dead_notice_does_not_return_a_lease_before_process_exit() {
        let (mut node, mut router) = fixture();
        let mut old = node
            .replica_mut(RID)
            .unwrap()
            .detach_client_for_cold_rebuild("failed process fence".into())
            .unwrap();
        node.active_prefills.insert(
            ReqId(11),
            ActivePrefill {
                replica_id: RID,
                lease: RouterLeaseId(7),
                prompt_tokens: 4,
                matched_pages: 0,
                page_tokens: 4,
                sealed_pages: 0,
                page_tables: vec![],
                replica_done: false,
                release_target: None,
                bound: None,
            },
        );
        node.handle_replica_notice(
            RID,
            Notice::Dead {
                reason: keel_engine_protocol::Lost {
                    reason: "lost worker".into(),
                },
                report: Default::default(),
            },
        );
        node.on_replica_hot_recovery_result(RID, Err("worker disconnected".into()));
        node.poll_replica_recovery();
        assert_eq!(node.active_prefill_count(), 1);
        assert!(!node.is_drained());
        assert!(matches!(
            node.replicas[&RID].health_state,
            ReplicaHealthState::Quarantined { .. }
        ));
        while let Some(Incoming::Message(msg)) = router.poll() {
            assert_eq!(msg.method(), NODE_HEARTBEAT.id());
        }
        old.shutdown_fenced(false).unwrap();
        drop(old);
        node.poll_replica_recovery();
        assert_eq!(node.active_prefill_count(), 0);
        let mut receipts = 0;
        while let Some(Incoming::Message(msg)) = router.poll() {
            if msg.method() == PREFILL_DONE.id() {
                receipts += 1;
            }
        }
        assert_eq!(receipts, 1);
    }
    #[test]
    fn full_registration_supersedes_the_pending_hot_or_cold_rpc() {
        for cold in [false, true] {
            let (mut node, mut router) = fixture();
            if cold {
                let fabric = node.fabric.clone();
                let layouts = node.layouts.clone();
                node.replicas.get_mut(&RID).unwrap().cold_rebuilder =
                    Some(Arc::new(move |_, _, _| {
                        let new = spec(&fabric, &layouts);
                        Ok((new.replica, new.slots_per_kind))
                    }));
                node.begin_cold_rebuild(RID, "retry".to_owned());
            } else {
                node.on_replica_hot_recovery_result(RID, Ok(()));
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            while node.pending_reattach_calls.is_empty() {
                node.poll();
                assert!(Instant::now() < deadline, "missing pending handshake");
                thread::sleep(Duration::from_millis(1));
            }
            let kinds = node.replicas[&RID].slots_per_kind.len();
            assert!(node.reregister().unwrap().is_some(), "cold={cold}");
            assert!(node.pending_reattach_calls.is_empty());
            assert!(node.replicas[&RID].pending_reattach.is_none());
            // The stale call gets neither an approval nor a rejection.
            while router.poll().is_some() {}
            node.apply_reregistration(reply(kinds, 2));
            let r = &node.replicas[&RID];
            assert!(r.accepting(), "cold={cold}");
            assert_eq!(r.global_workspace_regions.len(), kinds);
            for region in &r.global_workspace_regions {
                assert!(node.layouts.ranks(EngineRegionId(region.0)).is_some());
            }
        }
    }
    #[test]
    fn full_drain_retires_a_quarantined_workspace_and_waits_for_last_reference() {
        let (mut node, mut router) = fixture();
        let pin = node.layouts.ranks(EngineRegionId(100)).unwrap();
        node.transition_replica_quarantined(RID, "circuit breaker".into(), false);
        node.drain_all();
        node.on_prepare_stop(keel_router::wire::DrainBarrier {
            node_id: node.node_id().unwrap(),
            incarnation: node.config.incarnation,
            generation: node.config.assignment_generation,
            operation: 42,
            all: true,
        });
        let deadline = Instant::now() + Duration::from_secs(3);
        while !node
            .replica(RID)
            .unwrap()
            .kv_pool()
            .layout_regions()
            .is_empty()
        {
            node.poll();
            assert!(
                Instant::now() < deadline,
                "quarantined workspace never retired"
            );
            thread::sleep(Duration::from_millis(1));
        }
        assert!(!node.is_drained());
        while let Some(Incoming::Message(msg)) = router.poll() {
            assert_ne!(msg.method(), keel_router::wire::STOP_READY.id());
        }
        drop(pin);
        while node.drain.pending() {
            node.poll();
            assert!(
                Instant::now() < deadline,
                "drain did not observe final release"
            );
            thread::sleep(Duration::from_millis(1));
        }
        assert!(node.replica(RID).unwrap().kv_pool().retirement_complete());
        assert!(node.is_drained());
    }

    #[test]
    fn circuit_breaker_mark_recovered_resets_cooldown_probe_and_keeps_failure_history() {
        let policy = RecoveryPolicy {
            quarantine_cooldown: Some(Duration::from_secs(30)),
            ..Default::default()
        };
        let mut cb = ReplicaCircuitBreaker::from_policy(policy);
        let now = Instant::now();
        cb.record_failure(now);
        cb.mark_quarantined(now, false);
        cb.cooldown_probe_used = true;
        assert!(cb.cooldown_deadline().is_none());

        cb.mark_recovered();
        assert!(!cb.cooldown_probe_used);
        assert!(cb.quarantined_at.is_none());
        assert!(!cb.hardware_fault);
        assert_eq!(cb.failures_in_window(now), 1);
    }

    #[test]
    fn on_recover_replica_ignores_command_while_restart_or_engine_fence_in_flight() {
        let (mut node, _router) = fixture();
        let node_id = node.node_id().unwrap();
        let inc = node.config.incarnation;
        let generation = node.config.assignment_generation;
        let cmd = RecoverReplicaCmd {
            node_id,
            incarnation: inc,
            generation,
            replica_id: RID,
            force_cold: true,
        };

        // Guard while role restart is in flight.
        node.replicas.get_mut(&RID).unwrap().restart_target = Some(SetReplicaRoleCmd {
            kv_extent_action: None,
            updated_region_exports: vec![],
            active_slots_per_kind: vec![],
            restart: true,
            node_id,
            incarnation: inc,
            replica_id: RID,
            generation: 1,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("t0")),
            extra_config_json: None,
            capabilities: None,
            receipt: None,
        });
        node.on_recover_replica(cmd.clone());
        assert!(node.replicas[&RID].restart_target.is_some());
        assert!(node.replicas[&RID].cold_rebuild.is_none());
        assert!(node.replicas[&RID].healthy);

        // Guard while an engine process fence is pending.
        node.replicas.get_mut(&RID).unwrap().restart_target = None;
        let mut old = node
            .replica_mut(RID)
            .unwrap()
            .detach_client_for_cold_rebuild("fencing".into())
            .unwrap();
        assert!(node.replicas[&RID].replica.engine_fence_pending());
        node.on_recover_replica(cmd);
        assert!(node.replicas[&RID].cold_rebuild.is_none());
        old.shutdown_fenced(false).unwrap();
    }

    #[test]
    fn preconnect_shutdown_releases_fabric() {
        let fabric = Arc::new(
            Fabric::new(keel_transport::FabricConfig {
                cuda: None,
                ..Default::default()
            })
            .unwrap(),
        );
        let weak = Arc::downgrade(&fabric);
        let mut worker = PreconnectWorker::default();
        // Enqueue an address that immediately refuses connection on loopback.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        worker.enqueue(&fabric, addr);
        worker.shutdown();
        drop(fabric);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn role_restart_defers_while_replica_moves_are_pending() {
        let (mut node, _router) = fixture();
        let node_id = node.node_id().unwrap();
        let inc = node.config.incarnation;
        node.track_move(
            99,
            MoveKind::DecodeFanoutWave { req_id: ReqId(5) },
            Some(RID),
        );
        node.on_set_replica_role(SetReplicaRoleCmd {
            kv_extent_action: None,
            updated_region_exports: vec![],
            active_slots_per_kind: vec![],
            restart: true,
            node_id,
            incarnation: inc,
            replica_id: RID,
            generation: 1,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("t0")),
            extra_config_json: None,
            capabilities: None,
            receipt: None,
        });
        assert!(node.replicas[&RID].healthy);
        assert!(node.replicas[&RID].restart_target.is_none());
        assert!(matches!(
            node.replicas[&RID].health_state,
            ReplicaHealthState::Online { .. }
        ));
    }

    pub(in crate::master) fn decode_job(req_id: ReqId) -> PreprocessedJob {
        PreprocessedJob {
            req_id,
            trace_id: 0,
            tokenizer_id: None,
            cache_domain: None,
            model_id: "m".into(),
            tier: TierId::new("standard"),
            priority: 0,
            tenant: Vec::new(),
            billing: keel_router::BillingIdentity::default(),
            ingress: IngressReturn {
                proc_name: "gw".into(),
                ep_id: 1,
                link_addr: None,
            },
            envelope: keel_protocol::Envelope {
                surface: keel_protocol::Surface::Chat,
                anthropic_version: None,
                anthropic_beta: None,
                include: None,
                reasoning_summary: None,
                reasoning_exclude: None,
                thinking_display: None,
                context_window_capped: false,
            },
            stream: true,
            include_usage: false,
            logprobs: None,
            tokens: vec![1, 2, 3, 4],
            media_spans: Vec::new(),
            media_blobs: Vec::new(),
            max_new_tokens: 4,
            sampling: Default::default(),
            output_init: Vec::new(),
            stop_strings: Vec::new(),
            engine_extra: Default::default(),
            policy_meta: Vec::new(),
            page_keys: Vec::new(),
            usage_keys: Vec::new(),
            usage_seed: None,
            shared_page_keys: false,
        }
    }

    fn preparing_with_pending_reads() -> (NodeMaster, Endpoint, ReqId) {
        let (mut node, router) = fixture();
        node.replicas.get_mut(&RID).unwrap().role = ReplicaRole::Decode;
        let req_id = ReqId(77);
        let lease = RouterLeaseId(55);
        let job = decode_job(req_id);
        let deferred = Arc::new(DeferredDecodeOutput::new(0, &job.sampling));
        node.prepared_decodes.insert(
            req_id,
            PreparedDecode {
                replica_id: RID,
                lease,
                source_lease: RouterLeaseId(0),
                job,
                matched_pages: 0,
                page_tables: vec![],
                boundary_slots: vec![],
                private_slots: vec![],
                continuation: None,
                frontier_capture: false,
                prefix_load_done: false,
                pending_shared_tickets: HashSet::new(),
                shared_deadline: None,
                commit: None,
                commit_received_at: None,
                deferred,
                load_failed: false,
                fail_error: None,
                cancelled: false,
                striped_kinds: vec![],
                fanned_pages: HashSet::new(),
                in_flight_wave_fanouts: 1,
                received_at: Instant::now(),
            },
        );
        node.track_move(201, MoveKind::DecodeFanoutWave { req_id }, Some(RID));
        node.track_move(
            202,
            MoveKind::DecodePrefix {
                req_id,
                ticket: None,
                fanout: false,
            },
            Some(RID),
        );

        (node, router, req_id)
    }

    struct RejectStream;
    impl StreamOutputFactory for RejectStream {
        fn build_stream(&self, _: &str, _: &[u8], _: Vec<String>) -> Result<StreamInit, String> {
            Err("stream setup failed".into())
        }
    }

    #[test]
    fn unactivated_replica_loss_cannot_publish_a_stream_failure() {
        let (mut node, _router, id) = preparing_with_pending_reads();
        node.output_factory = Arc::new(RejectStream);
        let deferred = node.prepared_decodes[&id].deferred.clone();
        node.launch_stream(RID, &mut decode_job(id), Default::default(), deferred);
        node.fail_replica_inflight(RID, "replica_lost", "replica lost".into());
        assert!(!node.outbound_streams.contains_key(&id));
        assert!(!node.pending_decode_builds.contains_key(&id));
        assert!(node.prepared_decodes[&id].load_failed);
        assert_eq!(node.flush_outbound_streams(), 0);
    }

    #[test]
    fn unactivated_parser_failure_has_no_output_authority_while_reads_drain() {
        let (mut node, mut router, id) = preparing_with_pending_reads();
        node.output_factory = Arc::new(RejectStream);
        let deferred = node.prepared_decodes[&id].deferred.clone();
        let mut job = decode_job(id);
        node.launch_stream(RID, &mut job, Default::default(), deferred);
        let limit = Instant::now() + Duration::from_secs(3);
        while node.pending_decode_builds.contains_key(&id) {
            assert!(Instant::now() < limit);
            node.poll();
            thread::yield_now();
        }
        assert!(node.prepared_decodes[&id].load_failed);
        assert!(!node.outbound_streams.contains_key(&id));
        assert!(node.streams.get(id.0).is_none());
        node.handle_move_done(201, keel_transport::Status::Cancelled);
        assert!(node.prepared_decodes.contains_key(&id));
        node.handle_move_done(202, keel_transport::Status::Cancelled);
        assert!(!node.prepared_decodes.contains_key(&id));
        node.poll();
        let mut finishes = 0;
        while let Some(ev) = router.poll() {
            if let Incoming::Message(env) = ev
                && env.method() == FINISH_LEASE.id()
            {
                let msg = env.take(&FINISH_LEASE).unwrap();
                assert_eq!((msg.req_id, msg.outputs), (id, 0));
                assert!(msg.error.is_some());
                finishes += 1;
            }
        }
        assert_eq!(finishes, 1);
    }

    #[test]
    fn cancelled_prepared_decode_move_sends_preparation_cancelled() {
        let (mut node, mut router, req_id) = preparing_with_pending_reads();
        node.on_cancel(CancelOnNodeMsg {
            req_id,
            replica_id: Some(RID),
        });
        // Both cancelled moves settle with Status::Cancelled.
        node.handle_move_done(201, keel_transport::Status::Cancelled);
        node.handle_move_done(202, keel_transport::Status::Cancelled);
        assert!(!node.prepared_decodes.contains_key(&req_id));
        node.poll();

        let mut saw_prep_cancelled = false;
        let mut saw_finish_lease = false;
        while let Some(Incoming::Message(msg)) = router.poll() {
            if msg.method() == keel_router::wire::PREPARATION_CANCELLED.id() {
                saw_prep_cancelled = true;
            }
            if msg.method() == keel_router::wire::FINISH_LEASE.id() {
                saw_finish_lease = true;
            }
        }
        assert!(
            saw_prep_cancelled,
            "expected PREPARATION_CANCELLED after cancelled decode moves"
        );
        assert!(
            !saw_finish_lease,
            "cancelled decode moves must not report FinishLease failure"
        );
    }
}
