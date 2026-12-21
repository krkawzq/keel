//! Per-session reports to the router. Link wakes the node when send space returns.
use super::*;
use keel_router::wire::{FRONTIER_PRODUCER, FrontierProducer};

const MAX_PENDING_REPORTS: usize = 65_536;

#[derive(Default)]
pub(super) struct ControlQueue {
    pending: VecDeque<OutboundCtrl>,
    blocked_until: Option<Instant>,
    retry: bool,
}

impl ControlQueue {
    pub(super) fn len(&self) -> usize {
        self.pending.len()
    }
    pub(super) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub(super) fn deadline(&self) -> Option<Instant> {
        self.blocked_until
    }

    pub(super) fn writable(&mut self) {
        self.retry = true;
    }
}

#[derive(Debug, Clone)]
pub(super) enum OutboundCtrl {
    HandoffMarker(keel_router::wire::handoff::Receipt),
    Runtime(keel_router::wire::ReplicaReport),
    HybridPrefillDone(keel_router::wire::HybridPrefillDone),
    Vision(VisionResult),
    Elastic(Box<keel_router::wire::MoveReceipt>),
    RoleApplied(Box<SetReplicaRoleCmd>),
    ExtentExpanded(keel_router::wire::KvExtentExpanded),
    KvLoaded(KvLoadedMsg),
    HandoffStateLoaded(HandoffStateLoadedMsg),
    SpanWritten(SpanWrittenMsg),
    CheckpointReady(RouterLeaseId),
    FrontierWritten(FrontierWrittenMsg),
    Producer(Box<FrontierProducer>),
    FrontierReadDone(FrontierReadDoneMsg),
    SealRange(SealRangeMsg),
    PrefillDone(PrefillDoneMsg),
    PrefillLeadTrigger(PrefillLeadTriggerMsg),
    PrefillHandoffSent(PrefillHandoffSentMsg),
    FinishLease(FinishLeaseMsg),
    ReclaimDone(ReclaimDoneMsg),
    HandoffOffloaded(HandoffOffloadedMsg),
    NodeHeartbeat(NodeHeartbeatMsg),
    PreparationCancelled(ReqId, RouterLeaseId),
    DecodeTargetReleased(keel_router::wire::ReleaseDecodeTarget),
    StopReady(keel_router::wire::DrainBarrier),
    DrainRequest(keel_router::wire::DrainRequestMsg),
    ReplicaRegionsInvalidated(keel_router::wire::ReplicaRegionsInvalidatedMsg),
}

impl NodeMaster {
    pub(super) fn maybe_send_heartbeat(&mut self) -> bool {
        if self.node_id.is_none()
            || self.config.heartbeat_interval.is_zero()
            || self.last_heartbeat.elapsed() < self.config.heartbeat_interval
        {
            return false;
        }
        // Periodic samples can skip a turn while a heartbeat is queued.
        // Never replace an older snapshot across intervening release reports.
        if self
            .outbound_ctrl
            .pending
            .iter()
            .any(|msg| matches!(msg, OutboundCtrl::NodeHeartbeat(_)))
        {
            self.last_heartbeat = Instant::now();
            self.sample_load(None);
            return false;
        }
        self.send_heartbeat_now()
    }

    /// State transitions, including the first Online report after reattach,
    /// need the same session FIFO and timeout as other control receipts.
    pub(super) fn send_heartbeat_now(&mut self) -> bool {
        self.last_heartbeat = Instant::now();
        let Some(node_id) = self.registered_id() else {
            self.sample_load(Some(&[]));
            return false;
        };
        let mut replicas = Vec::with_capacity(self.replicas.len());
        let mut group_usage = Vec::new();
        self.progress_sequence = self.progress_sequence.saturating_add(1);
        for (&rid, managed) in &self.replicas {
            let usage = managed.replica.group_usage();
            if !usage.is_empty() {
                group_usage.push((rid, usage));
            }
            let active_prefills = self
                .active_prefills
                .values()
                .filter(|p| p.replica_id == rid)
                .count() as u32;
            let active_decodes = self
                .active_decodes
                .values()
                .filter(|d| d.replica_id == rid)
                .count() as u32;
            let prepared_decodes = self
                .prepared_decodes
                .iter()
                .filter(|(id, p)| p.replica_id == rid && !self.active_decodes.contains_key(*id))
                .count() as u32;
            let pending_builds = self
                .pending_decode_builds
                .iter()
                .filter(|(id, p)| {
                    p.replica_id == rid
                        && !self.active_decodes.contains_key(*id)
                        && !self.prepared_decodes.contains_key(*id)
                })
                .count() as u32;
            let queued_tokens = managed.replica.queued_tokens();
            let producers = self
                .active_prefills
                .iter()
                .filter(|(_, p)| p.replica_id == rid)
                .map(|(id, p)| (id, p.lease))
                .chain(
                    self.hybrid_prefills
                        .iter()
                        .filter(|(_, (replica, _))| *replica == rid)
                        .map(|(id, (_, lease))| (id, *lease)),
                );
            let prefill_progress = producers
                .filter_map(|(id, lease)| {
                    let (remaining, submitted, loading) = managed.replica.prefill_pressure(id.0)?;
                    Some(keel_router::wire::PrefillProgress {
                        service_age: managed
                            .replica
                            .prefill_service_age(id.0, self.last_heartbeat),
                        lease,
                        remaining,
                        submitted,
                        loading,
                    })
                })
                .collect();
            let sm = managed.replica.sched_metrics();
            let (prefill_in_flight_elapsed_us, prefill_next_rows) =
                managed.replica.prefill_turn_pressure(self.last_heartbeat);
            // A slow transfer still owns its leases. Suspend placement without
            // advertising replica loss until the node can establish a fence.
            let healthy = managed.healthy
                && managed.cold_rebuild.is_none()
                && managed.pending_reattach.is_none()
                && (managed.restart_target.is_some()
                    || (matches!(
                        managed.health_state,
                        keel_router::wire::ReplicaHealthState::Online { .. }
                    ) && matches!(
                        managed.replica.recovery_status(),
                        keel_engine::RecoveryStatus::Online
                    )));
            let draining = if healthy {
                managed.draining
                    || managed.restart_target.is_some()
                    || managed.stalled_moves != 0
                    || managed.replica.stalled()
            } else {
                self.replica_dma_pending(rid)
            };
            replicas.push(ReplicaLoadReport {
                replica_id: rid,
                active_seqs: active_prefills + active_decodes + prepared_decodes + pending_builds,
                queued_tokens,
                progress_sequence: self.progress_sequence,
                prefill_progress,
                active_kv_tokens: managed.replica.active_kv_tokens(),
                max_kv_tokens: managed.replica.max_kv_tokens(),
                accept_rate_permille: if active_decodes == 0 {
                    0
                } else {
                    managed.replica.accept_rate_permille()
                },
                effective_spec_width: if active_decodes == 0 {
                    0
                } else {
                    managed.replica.effective_spec_width()
                },
                free_kv_slots: if draining {
                    0
                } else {
                    if managed.replica.kv_pool().segmented() {
                        managed.replica.kv_pool().every_page_slots()
                    } else {
                        managed.slots_per_kind.first().copied().unwrap_or(0)
                    }
                },
                // An idle replica has no current batch to measure. Its last
                // batch size and context can be unrelated to the next burst.
                tpot_us: if active_decodes == 0 {
                    0
                } else {
                    managed.replica.generation_tpot_us()
                },
                decoded_tokens: managed.replica.decoded_tokens(),
                healthy,
                draining,
                sched: keel_router::wire::ReplicaSchedTelemetry {
                    decode_head_elapsed_us: managed
                        .replica
                        .decode_head_elapsed_us(self.last_heartbeat),
                    prefill_timing: sm.prefill_timing,
                    prefill_in_flight_elapsed_us,
                    prefill_next_rows,
                    host_draft_required: sm.host_draft_required,
                    spec_pipeline_depth_max: sm.spec_pipeline_depth_max,
                    gap_d2v_ema_us: sm.gap_d2v_ema_us,
                    handoff_coalesce_waits: sm.handoff_coalesce_waits,
                    prefill_coalesce_waits: sm.prefill_coalesce_waits,
                    ops_only_batches: sm.ops_only_batches,
                    piggybacked_ops_batches: sm.piggybacked_ops_batches,
                    ..Default::default()
                },
                replica_epoch: managed.replica_epoch,
                health_state: managed.health_state.clone(),
            });
        }

        if let Some(observer) = &self.observer
            && !self.handoff.sealed()
        {
            crate::agent::report_hooks(
                observer.as_ref(),
                &self.endpoint,
                self.config.router_addr,
                node_id,
                self.config.incarnation,
                self.config.assignment_generation,
            );
        }
        self.sample_load(Some(&replicas));
        let preprocess = self.preprocess_load.as_ref().map(|f| f());
        self.enqueue_ctrl(OutboundCtrl::NodeHeartbeat(NodeHeartbeatMsg {
            generation: self.config.assignment_generation,
            group_usage,
            node_id,
            preprocess,
            replicas,
            incarnation: self.config.incarnation,
            transfer_lanes: self.frontier_queues.counters(),
        }));
        true
    }

    fn try_send_ctrl(&self, msg: &OutboundCtrl) -> Result<(), keel_link::Error> {
        let addr = self.config.router_addr;
        let route = match self.router_session {
            Some((id, _)) if self.is_managed_mode() => keel_link::Target::Session(addr, id),
            _ => keel_link::Target::Addr(addr),
        };
        let opts = SendOpts {
            prio: Prio::Normal,
            flush: Flush::Now,
        };
        match msg {
            OutboundCtrl::HandoffMarker(marker) => self.endpoint.send_notify(
                route,
                &keel_router::wire::handoff::RECEIPT,
                *marker,
                opts,
            ),
            OutboundCtrl::Runtime(r) => self.endpoint.send_notify(
                route,
                &keel_router::wire::REPLICA_REPORT,
                r.clone(),
                opts,
            ),
            OutboundCtrl::HybridPrefillDone(done) => self.endpoint.send_notify(
                route,
                &keel_router::wire::HYBRID_PREFILL_DONE,
                *done,
                opts,
            ),
            OutboundCtrl::Vision(m) => {
                self.endpoint
                    .send_notify(route, &VISION_RESULT, m.clone(), opts)
            }
            OutboundCtrl::Elastic(done) => self.endpoint.send_notify(
                route,
                &keel_router::wire::MOVE_RECEIPT,
                (**done).clone(),
                opts,
            ),
            OutboundCtrl::ExtentExpanded(update) => self.endpoint.send_notify(
                route,
                &keel_router::wire::KV_EXTENT_EXPANDED,
                update.clone(),
                opts,
            ),
            OutboundCtrl::RoleApplied(cmd) => {
                self.endpoint
                    .send_notify(route, &REPLICA_ROLE_APPLIED, (**cmd).clone(), opts)
            }
            OutboundCtrl::KvLoaded(m) => {
                self.endpoint
                    .send_notify(route, &KV_LOADED, m.clone(), opts)
            }
            OutboundCtrl::HandoffStateLoaded(m) => {
                self.endpoint
                    .send_notify(route, &HANDOFF_STATE_LOADED, *m, opts)
            }
            OutboundCtrl::SpanWritten(m) => {
                self.endpoint.send_notify(route, &SPAN_WRITTEN, *m, opts)
            }
            OutboundCtrl::CheckpointReady(m) => {
                self.endpoint
                    .send_notify(route, &CHECKPOINT_READY, *m, opts)
            }
            OutboundCtrl::Producer(m) => {
                self.endpoint
                    .send_notify(route, &FRONTIER_PRODUCER, (**m).clone(), opts)
            }
            OutboundCtrl::FrontierWritten(m) => {
                self.endpoint
                    .send_notify(route, &FRONTIER_WRITTEN, m.clone(), opts)
            }
            OutboundCtrl::FrontierReadDone(m) => {
                self.endpoint
                    .send_notify(route, &FRONTIER_READ_DONE, *m, opts)
            }
            OutboundCtrl::SealRange(m) => {
                self.endpoint
                    .send_notify(route, &SEAL_RANGE, m.clone(), opts)
            }
            OutboundCtrl::PrefillDone(m) => {
                self.endpoint
                    .send_notify(route, &PREFILL_DONE, m.clone(), opts)
            }
            OutboundCtrl::PrefillLeadTrigger(m) => {
                self.endpoint
                    .send_notify(route, &PREFILL_LEAD_TRIGGER, *m, opts)
            }
            OutboundCtrl::PrefillHandoffSent(m) => {
                self.endpoint
                    .send_notify(route, &PREFILL_HANDOFF_SENT, m.clone(), opts)
            }
            OutboundCtrl::FinishLease(m) => notify_finish(&self.endpoint, route, m, opts),
            OutboundCtrl::ReclaimDone(m) => {
                self.endpoint
                    .send_notify(route, &RECLAIM_DONE, m.clone(), opts)
            }
            OutboundCtrl::HandoffOffloaded(m) => {
                self.endpoint
                    .send_notify(route, &HANDOFF_OFFLOADED, m.clone(), opts)
            }
            OutboundCtrl::DecodeTargetReleased(msg) => self.endpoint.send_notify(
                route,
                &keel_router::wire::DECODE_TARGET_RELEASED,
                *msg,
                opts,
            ),
            OutboundCtrl::PreparationCancelled(req_id, lease) => self.endpoint.send_notify(
                route,
                &keel_router::wire::PREPARATION_CANCELLED,
                (*req_id, *lease),
                opts,
            ),
            OutboundCtrl::StopReady(m) => {
                self.endpoint
                    .send_notify(route, &keel_router::wire::STOP_READY, *m, opts)
            }
            OutboundCtrl::DrainRequest(m) => {
                self.endpoint
                    .send_notify(route, &keel_router::wire::DRAIN_REQUEST, *m, opts)
            }
            OutboundCtrl::ReplicaRegionsInvalidated(m) => self.endpoint.send_notify(
                route,
                &keel_router::wire::REPLICA_REGIONS_INVALIDATED,
                m.clone(),
                opts,
            ),
            OutboundCtrl::NodeHeartbeat(m) => {
                self.endpoint
                    .send_notify(route, &NODE_HEARTBEAT, m.clone(), opts)
            }
        }
    }

    pub(super) fn mark_router_peer_lost(&mut self) {
        self.imports.clear();
        self.elastic.discard_resolvers();
        for managed in self.replicas.values_mut() {
            managed.after_expansion = None;
            managed.replica.cancel_kv_expansion();
        }
        self.event("node.router_lost")
            .num("pending_reports", self.outbound_ctrl.pending.len() as u64)
            .warn()
            .emit();
        if self.published_network_kv || self.elastic.needs_reader_fence() {
            // A new router cannot attest to completion of old remote readers.
            self.fence_kv_access();
            return;
        }
        if self.is_managed_mode() {
            self.native.stop(false);
        } else {
            self.native.cancel_all();
        }
        self.outbound_ctrl = ControlQueue::default();
        self.lease_seals.clear();
        self.seal_deadlines.clear();
        if self.is_managed_mode() {
            self.record_lifecycle_signal(NodeLifecycleSignal::RouterDisconnected);
        } else {
            self.needs_reregister = true;
            self.reregister_retry_after = Some(Instant::now() + REREGISTER_RETRY_BACKOFF);
        }
    }

    fn control_failed(&mut self, err: keel_link::Error) {
        self.event("node.control_failed")
            .label("error_code", observe::link_code(&err))
            .num("pending_reports", self.outbound_ctrl.pending.len() as u64)
            .error()
            .emit();
        self.mark_router_peer_lost();
    }

    pub(super) fn enqueue_ctrl(&mut self, msg: OutboundCtrl) {
        if self.needs_reregister
            || self.lifecycle_signal.is_some()
            || self.kv_fence != KvFence::Open
            || self.mover.access_lost()
        {
            return;
        }
        // Let a successful P/D report dispatch decode immediately. Its last
        // capture reader releases the physical source independently.
        let retiring = match &msg {
            OutboundCtrl::FinishLease(f) => {
                self.discard_unused_output_grant(f.req_id, f.lease);
                Some(f.lease)
            }
            OutboundCtrl::PrefillDone(p) => Some(p.handoff.prefill_lease),
            OutboundCtrl::PrefillHandoffSent(p) => Some(p.prefill_lease),
            _ => None,
        };
        if let Some(lease) = retiring
            && self.lease_frontier_refs.contains_key(&lease)
        {
            let (req_id, producer) = match msg {
                OutboundCtrl::PrefillDone(p) if p.error.is_none() => {
                    (p.handoff.req_id, FrontierProducer::Done(p))
                }
                OutboundCtrl::PrefillHandoffSent(p) if p.ok => {
                    (p.req_id, FrontierProducer::Sent(p))
                }
                other => {
                    self.deferred_retirements.entry(lease).or_insert(other);
                    return;
                }
            };
            self.deferred_retirements.entry(lease).or_insert_with(|| {
                OutboundCtrl::Producer(Box::new(FrontierProducer::Drained { req_id, lease }))
            });
            self.enqueue_ctrl(OutboundCtrl::Producer(Box::new(producer)));
            return;
        }
        // A retransmitted Abort may arrive while its receipt is still
        // backpressured. It shares the one reserved slot for this cut.
        if let OutboundCtrl::HandoffMarker(receipt) = &msg
            && self
                .outbound_ctrl
                .pending
                .iter()
                .rev()
                .any(|m| matches!(m,OutboundCtrl::HandoffMarker(queued) if queued==receipt))
        {
            return;
        }
        if let OutboundCtrl::RoleApplied(ack) = &msg
            && self.outbound_ctrl.pending.iter().any(|m| {
                matches!(m, OutboundCtrl::RoleApplied(existing) if existing.matches_command(ack))
            })
        {
            return;
        }
        if let OutboundCtrl::Vision(v) = &msg {
            let ev = self
                .event("node.vision_result")
                .req(v.req_id.0)
                .num("replica", v.replica_id.0.into());
            if let Some(error) = &v.error {
                let ev = ev
                    .label("error_stage", "vision")
                    .text("error_code", &error.code);
                // Only reservation and encoder errors carry internal static messages.
                let ev = if matches!(
                    error.code.as_str(),
                    "vision_reservation" | "vision_failed" | "vision_busy" | "vision_too_large"
                ) {
                    ev.text("reason", &error.message)
                } else {
                    ev
                };
                ev.error().emit();
            } else {
                ev.detail().emit();
            }
        }
        if self.outbound_ctrl.is_empty() && !self.handoff.sealed() {
            match self.try_send_ctrl(&msg) {
                Ok(()) => {
                    if matches!(msg, OutboundCtrl::HandoffMarker(_)) {
                        self.resume_growth();
                    }
                    return;
                }
                Err(keel_link::Error::Full) => {
                    keel_observability::count("keel_node_control_backpressure_total", 1);
                    self.outbound_ctrl.blocked_until =
                        Some(Instant::now() + self.config.rpc_timeout);
                    self.outbound_ctrl.retry = false;
                }
                Err(err) => return self.control_failed(err),
            }
        }
        // Reserve a single extra place for the completion marker at the cut.
        if self.outbound_ctrl.pending.len() >= MAX_PENDING_REPORTS
            && !(self.outbound_ctrl.pending.len() == MAX_PENDING_REPORTS
                && matches!(msg, OutboundCtrl::HandoffMarker(_)))
        {
            return self.control_failed(keel_link::Error::Full);
        }
        self.outbound_ctrl.pending.push_back(msg);
    }

    pub(super) fn flush_outbound_ctrl(&mut self, limit: usize) -> (usize, bool) {
        if self.handoff.sealed() {
            return (0, false);
        }
        if let Some(deadline) = self.outbound_ctrl.blocked_until {
            if !self.outbound_ctrl.retry && Instant::now() < deadline {
                return (0, false);
            }
            self.outbound_ctrl.retry = false;
        }
        let mut sent = 0;
        while sent < limit {
            let Some(msg) = self.outbound_ctrl.pending.front() else {
                break;
            };
            match self.try_send_ctrl(msg) {
                Ok(()) => {
                    let marker = matches!(
                        self.outbound_ctrl.pending.pop_front(),
                        Some(OutboundCtrl::HandoffMarker(_))
                    );
                    self.outbound_ctrl.blocked_until = None;
                    sent += 1;
                    if marker {
                        sent += self.resume_growth();
                    }
                }
                Err(keel_link::Error::Full) => {
                    let now = Instant::now();
                    let deadline = self
                        .outbound_ctrl
                        .blocked_until
                        .get_or_insert(now + self.config.rpc_timeout);
                    if now >= *deadline {
                        self.control_failed(keel_link::Error::Timeout);
                    }
                    return (sent, false);
                }
                Err(err) => {
                    self.control_failed(err);
                    break;
                }
            }
        }
        (sent, !self.outbound_ctrl.is_empty())
    }

    // The replay marker is a fixed boundary. A continuous stream of later
    // reports must not indefinitely defer a sequence waiting for more pages.
    fn resume_growth(&mut self) -> usize {
        if self.handoff.sealing() || !self.is_registered() {
            return 0;
        }
        let pending = std::mem::take(&mut self.deferred_grows);
        let count = pending.len();
        for (replica, notice) in pending {
            self.handle_replica_notice(replica, notice);
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_link::{LinkConfig, Message};
    use keel_multithread::{LaneConfig, PoolConfig};
    use keel_transport::FabricConfig;

    struct NoStreams;
    impl StreamOutputFactory for NoStreams {
        fn build_stream(&self, _: &str, _: &[u8], _: Vec<String>) -> Result<StreamInit, String> {
            unreachable!()
        }
    }

    #[test]
    fn role_retry_uses_the_committed_receipt_and_exact_instruction() {
        use keel_engine_protocol::{Registration, SessionId};
        let mock = keel_engine_mock::MockConfig::default();
        let offer = mock.offer(SessionId([1; 16]));
        let request = SetReplicaRoleCmd {
            kv_extent_action: None,
            updated_region_exports: vec![],
            active_slots_per_kind: vec![],
            restart: true,
            node_id: NodeId(1),
            incarnation: Default::default(),
            replica_id: ReplicaId(2),
            generation: 1,
            role: ReplicaRole::Prefill,
            tier: None,
            extra_config_json: Some("{}".into()),
            capabilities: None,
            receipt: None,
        };
        let mut ack = request.clone();
        ack.capabilities = Some(mock.capabilities());
        ack.receipt = Some(Registration {
            identity: offer.identity,
            execution: offer.execution_options[0].clone(),
            roles: offer.roles,
            cache: offer.cache_options[0].clone(),
            backing: offer.backing_options[0].ownership,
            movement: offer.movement_options[0].clone(),
            generation: offer.generation,
            aux: offer.aux,
            limits: offer.limits,
            kv_kinds: offer.kv_kinds,
            captured_shapes: None,
        });
        assert!(ack.valid_applied_metadata());
        assert!(ack.matches_command(&request));
        ack.receipt.as_mut().unwrap().roles.clear();
        assert!(!ack.valid_applied_metadata());
        ack.extra_config_json = None;
        assert!(!ack.matches_command(&request));
    }

    #[test]
    fn seal_finish_arms_deadline_and_prevents_early_drain() {
        let link = Link::new(LinkConfig {
            name: "kv-fence".into(),
            ..Default::default()
        })
        .unwrap();
        let mut router = link.endpoint("router", Default::default()).unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("stream")],
            ..Default::default()
        })
        .unwrap();
        let mut node = NodeMaster::new(
            NodeMasterConfig::new(router.addr(), "loopback:kv-fence"),
            link.clone(),
            link.endpoint("node", Default::default()).unwrap(),
            Fabric::new(FabricConfig::default()).unwrap(),
            Arc::new(Layouts::default()),
            &pool,
            pool.lane("stream").unwrap(),
            Arc::new(NoStreams),
            vec![],
            vec![],
        )
        .unwrap();
        node.node_id = Some(NodeId(8));
        node.config.heartbeat_interval = Duration::ZERO;
        let deadline = Instant::now();
        let lease = RouterLeaseId(31);
        let finish = FinishLeaseMsg {
            req_id: ReqId(8),
            lease,
            outputs: 4,
            output_keys: vec![],
            physical_depth: 5,
            confirmed_tokens: 20,
            error: None,
        };
        node.acquire_frontier_lease_ref(lease);
        node.seal_deadlines.insert((deadline, lease));
        node.lease_seals.insert(
            lease,
            LeaseSealState {
                req_id: ReqId(8),
                epoch: 3,
                queued_depth: 5,
                confirmed_depth: 3,
                confirmed_key: None,
                confirmed_incarnation: 0,
                abandoned: false,
                pending_finish: Some((finish, deadline)),
            },
        );
        let mut ack = SealProgressMsg {
            req_id: ReqId(8),
            lease,
            epoch: 2,
            sealed_depth: 5,
            sealed_key: None,
            sealed_incarnation: 0,
            rejected: None,
        };
        node.on_seal_progress(ack);
        ack.epoch = 3;
        ack.req_id = ReqId(9);
        node.on_seal_progress(ack);
        assert!(!node.is_drained());
        assert!(node.next_deadline().is_some_and(|d| d <= deadline));
        assert_eq!(node.sweep_pending_seal_finishes(), 1);
        link.poll();
        assert!(
            router.poll().is_none(),
            "capture is still reading the lease"
        );
        assert!(!node.is_drained());
        node.release_frontier_lease_ref(lease);
        link.poll();
        let Some(Incoming::Message(env)) = router.poll() else {
            panic!("missing finish")
        };
        assert_eq!(env.take(&FINISH_LEASE).unwrap().physical_depth, 3);
        assert!(node.is_drained());
    }

    #[test]
    fn unconfirmed_kv_access_fences_the_session_before_returning_a_reservation() {
        let link = Link::new(LinkConfig {
            name: "kv-fence".into(),
            ..Default::default()
        })
        .unwrap();
        let mut router = link.endpoint("router", Default::default()).unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("stream")],
            ..Default::default()
        })
        .unwrap();
        let mut node = NodeMaster::new(
            NodeMasterConfig::new(router.addr(), "loopback:kv-fence"),
            link.clone(),
            link.endpoint("node", Default::default()).unwrap(),
            Fabric::new(FabricConfig::default()).unwrap(),
            Arc::new(Layouts::default()),
            &pool,
            pool.lane("stream").unwrap(),
            Arc::new(NoStreams),
            vec![],
            vec![],
        )
        .unwrap();
        node.node_id = Some(NodeId(8));
        node.config.incarnation = IncarnationId(63);
        assert!(!node.terminate_fenced_worker(true));
        node.kv_fence = KvFence::Reporting;
        assert!(!node.terminate_fenced_worker(true));
        node.kv_fence = KvFence::Open;
        node.outbound_ctrl
            .pending
            .push_back(OutboundCtrl::ReclaimDone(ReclaimDoneMsg {
                ticket: RouterTicketId(3),
                ok: false,
            }));
        node.fence_kv_access();
        node.send_reclaim_done(RouterTicketId(4), false);
        node.poll();
        assert!(!node.is_registered());
        assert!(node.reregister().is_err());
        assert!(node.kv_access_lost());
        assert!(!node.terminate_fenced_worker(false));
        assert!(node.terminate_fenced_worker(true));
        assert!(node.lifecycle_signal().is_none());
        let Some(Incoming::Message(msg)) = router.poll() else {
            panic!("missing loss report")
        };
        assert_eq!(
            msg.take(&keel_router::wire::KV_ACCESS_LOST).unwrap(),
            (NodeId(8), IncarnationId(63))
        );
        assert!(router.poll().is_none());
    }

    #[test]
    fn full_router_queue_resumes_in_order_and_terminal_errors_retire_the_session() {
        // Build the thread pool and fabric before starting the live Link clock.
        // Setup can block while other tests register their memory.
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("stream")],
            ..Default::default()
        })
        .unwrap();
        let fabric = Fabric::new(FabricConfig {
            name: "report-node".into(),
            io: None,
            cuda: None,
            ..Default::default()
        })
        .unwrap();
        let router = Link::new(LinkConfig {
            name: "report-router".into(),
            listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
            ..Default::default()
        })
        .unwrap();
        let mut receiver = router.endpoint("router", Default::default()).unwrap();
        let mut cfg = LinkConfig {
            name: "report-node".into(),
            ..Default::default()
        };
        cfg.limits.send_high_water = 2048;
        let link = Link::new(cfg).unwrap();
        let peer = link
            .dial(DialSpec {
                name: router.name().into(),
                addr: router.local_addr().unwrap(),
                retry: Retry::Never,
            })
            .unwrap();
        let addr = Addr {
            peer,
            ep: receiver.id(),
        };
        let connect_deadline = Instant::now() + Duration::from_secs(5);
        while link.session(peer).is_none() {
            link.poll();
            router.poll();
            assert!(
                Instant::now() < connect_deadline,
                "router handshake timed out"
            );
        }
        let mut node = NodeMaster::new(
            NodeMasterConfig::new(addr, "loopback:report-node"),
            link.clone(),
            link.endpoint("node", Default::default()).unwrap(),
            fabric,
            Arc::new(Layouts::default()),
            &pool,
            pool.lane("stream").unwrap(),
            Arc::new(NoStreams),
            vec![],
            vec![],
        )
        .unwrap();
        node.node_id = Some(NodeId(1));
        const FILL: Message<Vec<u8>> = Message::new("test.fill", 1);
        // Measure the full backpressure cycle independently of fixture setup.
        let drain_deadline = Instant::now() + Duration::from_secs(5);
        node.endpoint()
            .send(
                addr,
                &FILL,
                vec![0; 1950],
                SendOpts {
                    prio: Prio::Normal,
                    flush: Flush::Defer,
                },
            )
            .unwrap();
        // Simulate two explicit state transitions separated by a release.
        // The first hits a full Link, the second finds the FIFO nonempty.
        node.config.heartbeat_interval = Duration::ZERO;
        for id in [1, 2] {
            node.set_preprocess_load_provider(Box::new(move || PreprocessLoadReport {
                queued_bytes: id,
                ..Default::default()
            }));
            assert!(node.send_heartbeat_now());
            if id == 1 {
                assert!(node.outbound_ctrl.blocked_until.is_some());
            }
            node.send_reclaim_done(RouterTicketId(id), true);
        }
        // A later state must not overwrite either queued snapshot.
        node.set_preprocess_load_provider(Box::new(PreprocessLoadReport::default));
        assert!(!node.is_drained());
        assert!(node.is_registered());
        link.flush();
        let mut seen = Vec::new();
        while seen.len() < 4 {
            link.poll();
            router.poll();
            node.poll();
            while let Some(event) = receiver.poll() {
                if let Incoming::Message(env) = event {
                    if env.method() == RECLAIM_DONE.id() {
                        seen.push(("release", env.take(&RECLAIM_DONE).unwrap().ticket.0));
                    } else if env.method() == NODE_HEARTBEAT.id() {
                        let hb = env.take(&NODE_HEARTBEAT).unwrap();
                        seen.push(("heartbeat", hb.preprocess.unwrap().queued_bytes));
                    }
                }
            }
            assert!(
                Instant::now() < drain_deadline,
                "router queue drain timed out, seen={seen:?}, pending={}, blocked={:?}, registered={}",
                node.outbound_ctrl.pending.len(),
                node.outbound_ctrl.blocked_until,
                node.is_registered()
            );
        }
        assert_eq!(
            seen,
            [
                ("heartbeat", 1),
                ("release", 1),
                ("heartbeat", 2),
                ("release", 2)
            ]
        );
        assert!(node.is_drained());
        node.send_finish_lease(ReqId(3), RouterLeaseId(9), Some("x".repeat(3000)));
        assert!(!node.is_registered());
        assert!(node.needs_reregister());
    }
}
