//! Handoff DMA outlives engine execution and must be timed by its owner.
use super::*;

pub(super) struct PendingMove {
    pub kind: MoveKind,
    pub bytes: Option<u64>,
    pub start: Instant,
    pub owner: Option<ReplicaId>,
    pub deadline: Option<Instant>,
    pub expired: bool,
}

impl MoveKind {
    fn request(&self) -> Option<ReqId> {
        match *self {
            Self::PreTransfer { req_id, .. }
            | Self::FinalDelta { req_id }
            | Self::DecodePrefix { req_id, .. }
            | Self::DecodeFanoutWave { req_id }
            | Self::Offload { req_id, .. }
            | Self::FrontierCapture { req_id, .. } => Some(req_id),
            Self::Reclaim { .. } => None,
        }
    }
}

impl ManagedReplica {
    pub(super) fn transfer_fence_deadline(&self, grace: Duration) -> Option<Instant> {
        self.replica.transfer_stalled_since()?.checked_add(grace)
    }
}

impl NodeMaster {
    /// Include copies submitted on behalf of another replica or host pool
    /// when they touch this workspace, even without a request owner.
    pub(super) fn replica_moves_pending(&self, rid: ReplicaId) -> bool {
        self.elastic.dma_pending(rid)
            || self.pending_moves.values().any(|m| m.owner == Some(rid))
            || self.replicas.get(&rid).is_some_and(|managed| {
                !self
                    .mover
                    .quiescent(managed.replica.kv_pool().layout_regions())
            })
    }

    pub(super) fn track_move(&mut self, ticket: u64, kind: MoveKind, owner: Option<ReplicaId>) {
        let start = Instant::now();
        let deadline = match owner.and_then(|id| self.replicas.get(&id)) {
            // A background peer can acknowledge TCP without processing copies.
            // Keep purely local reclamation independent of the network clock.
            _ if matches!(kind, MoveKind::Reclaim { .. })
                && (owner.is_some() || self.mover.uses_peer(ticket)) =>
            {
                start.checked_add(self.config.rpc_timeout)
            }
            Some(rep) => rep.replica.load_deadline(start),
            // Offload can run on a storage-only node without a replica clock.
            None if kind.mandatory() => start.checked_add(self.config.rpc_timeout),
            None => None,
        };
        if let Some(at) = deadline {
            self.move_deadlines.insert((at, ticket));
        }
        self.pending_moves.insert(
            ticket,
            PendingMove {
                bytes: self.mover.submitted_payload(ticket),
                kind,
                start,
                owner,
                deadline,
                expired: false,
            },
        );
    }

    pub(super) fn cancel_request_moves(&self, req: ReqId, replica: Option<ReplicaId>) {
        for (&ticket, pending) in &self.pending_moves {
            if pending.kind.mandatory()
                && pending.kind.request() == Some(req)
                && replica.is_none_or(|rid| pending.owner == Some(rid))
            {
                self.mover.cancel(ticket);
            }
        }
    }

    pub(super) fn move_fence_deadline(&self) -> Option<(Instant, u64)> {
        let local_write = self
            .mover
            .oldest_local_write_cancellation()
            .map(|(at, ticket)| {
                (
                    at.checked_add(self.config.kv_cancel_fence_timeout())
                        .unwrap_or(at),
                    ticket,
                )
            });
        let any_outbound = self.mover.oldest_cancellation().map(|(at, ticket)| {
            (
                at.checked_add(self.config.kv_outbound_cancel_fence_timeout())
                    .unwrap_or(at),
                ticket,
            )
        });
        match (local_write, any_outbound) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    // Poll transport before advancing this clock. A completed ticket wins a race
    // with its deadline. A cancellation without a completion is never a receipt.
    pub(super) fn expire_moves(&mut self, now: Instant) -> usize {
        if let Some((deadline, ticket)) = self.move_fence_deadline()
            && deadline <= now
        {
            // This includes background transfers and tickets whose logical
            // ownership was cleared when the old registration was retired.
            self.event("node.kv_move_timeout")
                .num("local_ticket", ticket)
                .flag("awaiting_cancellation", true)
                .error()
                .emit();
            self.fence_kv_access();
            return 1;
        }
        let mut count = 0;
        while let Some(&(deadline, ticket)) = self.move_deadlines.first() {
            if deadline > now {
                break;
            }
            self.move_deadlines.pop_first();
            let Some(pending) = self.pending_moves.get(&ticket) else {
                continue;
            };
            let mut event = self
                .event("node.kv_move_timeout")
                .num("local_ticket", ticket)
                .duration("duration_us", now.saturating_duration_since(pending.start))
                .flag("awaiting_cancellation", false);
            if let Some(req) = pending.kind.request() {
                event = event.req(req.0);
            }
            if let Some(rid) = pending.owner {
                event = event.num("replica", rid.0.into());
            }
            event.error().emit();
            count += 1;
            let pending = self.pending_moves.get_mut(&ticket).unwrap();
            pending.deadline = None;
            pending.expired = true;
            if let Some(owner) = pending.owner.and_then(|id| self.replicas.get_mut(&id)) {
                owner.stalled_moves += 1;
            }
            self.mover.cancel(ticket);
        }
        if count > 0 {
            self.send_heartbeat_now();
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine::{
        CompletionHandle, CustomTransferOp, LayoutError, RegionTopology, TransferPlanner,
        TransferStep,
    };
    use keel_link::LinkConfig;
    use keel_multithread::{LaneConfig, PoolConfig};
    use keel_scheduling::prefix::{Route, ShardingSpec};
    use keel_transport::{HostOpts, Status};
    use parking_lot::Mutex;

    #[derive(Clone, Default)]
    struct Delayed {
        done: Arc<Mutex<Vec<CompletionHandle>>>,
        cancelled: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl TransferPlanner for Delayed {
        fn name(&self) -> &str {
            "delayed"
        }
        fn can_transfer(&self, _: KindId, _: &RegionTopology, _: &RegionTopology) -> bool {
            true
        }
        fn plan(
            &self,
            _: &[&LogicalCopy],
            _: &RegionTopology,
            _: &RegionTopology,
        ) -> Result<TransferStep, LayoutError> {
            Ok(TransferStep::Custom(Box::new(self.clone())))
        }
    }

    impl CustomTransferOp for Delayed {
        fn submit(self: Arc<Self>, _: Arc<Fabric>, _: Priority, done: CompletionHandle) {
            self.done.lock().push(done);
        }

        fn cancel(&self) {
            self.cancelled.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct NoStreams;
    impl StreamOutputFactory for NoStreams {
        fn build_stream(&self, _: &str, _: &[u8], _: Vec<String>) -> Result<StreamInit, String> {
            unreachable!()
        }
    }

    fn fixture() -> (NodeMaster, Endpoint, Arc<Delayed>) {
        let link = Link::new(LinkConfig::default()).unwrap();
        let router = link.endpoint("router", Default::default()).unwrap();
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("stream")],
            ..Default::default()
        })
        .unwrap();
        let layouts = Arc::new(Layouts::default());
        let transfer = Arc::new(Delayed::default());
        layouts.register_planner(transfer.clone()).unwrap();
        let fabric = Fabric::new(Default::default()).unwrap();
        for (id, name) in [(1, "prefill"), (2, "decode")] {
            let spec = ShardingSpec {
                layout: name.into(),
                routes: vec![Route {
                    from: "prefill".into(),
                    to: "decode".into(),
                    planner: "delayed".into(),
                }],
                ..Default::default()
            };
            let region = fabric.alloc_host(64, HostOpts::default()).unwrap();
            layouts.insert(
                EngineRegionId(id),
                vec![
                    RankPlace::local(0, region, keel_pages::Geometry::single(0, 8, 8))
                        .with_sharding(spec.encode()),
                ],
            );
        }
        let mut config = NodeMasterConfig::new(router.addr(), "loopback:move");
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
            vec![],
        )
        .unwrap();
        node.node_id = Some(NodeId(5));
        node.config.incarnation = IncarnationId(8);
        (node, router, transfer)
    }

    fn start_copy(node: &mut NodeMaster, req: u64) -> u64 {
        let ticket = submit_transfer(node, req, Priority::Expedited);
        node.frontier_queues.record_direct_mandatory_start();
        ticket
    }

    fn submit_transfer(node: &mut NodeMaster, req: u64, priority: Priority) -> u64 {
        let copy = LogicalCopy {
            kind: KindId(2),
            anchor: LogicalAnchor::Page { index: 0 },
            src: EngineSlotRef {
                region: EngineRegionId(1),
                index: req as u32,
                span: None,
            },
            dst: EngineSlotRef {
                region: EngineRegionId(2),
                index: req as u32,
                span: None,
            },
        };
        let ticket = node.alloc_mover_ticket();
        assert!(!node.mover.submit(ticket, &[copy], priority).unwrap());
        ticket
    }

    fn submit(node: &mut NodeMaster, req: u64) {
        let ticket = start_copy(node, req);
        node.track_move(
            ticket,
            MoveKind::Offload {
                req_id: ReqId(req),
                ticket: keel_engine_protocol::TransferId(req),
            },
            None,
        );
    }

    #[test]
    fn cancellation_targets_one_move_and_waits_for_its_physical_result() {
        let (mut node, mut router, transfer) = fixture();
        submit(&mut node, 1);
        submit(&mut node, 2);
        node.on_cancel(CancelOnNodeMsg {
            req_id: ReqId(1),
            replica_id: None,
        });
        assert_eq!(transfer.cancelled.load(Ordering::Relaxed), 1);
        node.poll();
        assert!(router.poll().is_none());
        assert_eq!(node.mover.in_flight(), 2);
        for (expected, ok) in [(2, true), (1, false)] {
            transfer.done.lock().pop().unwrap().finish(Status::Ok);
            node.poll();
            let Some(Incoming::Message(msg)) = router.poll() else {
                panic!("missing offload receipt")
            };
            let msg = msg.take(&HANDOFF_OFFLOADED).unwrap();
            assert_eq!((msg.req_id, msg.ok), (ReqId(expected), ok));
        }
        assert!(node.move_deadlines.is_empty());
        assert!(node.is_drained());
        let lanes = node.frontier_transfer_counters();
        assert_eq!(lanes.mandatory_in_flight, 0);
        assert_eq!(lanes.mandatory_completed, 1);
    }

    #[test]
    fn unconfirmed_cancellation_fences_without_sending_an_offload_receipt() {
        let (mut node, mut router, transfer) = fixture();
        submit(&mut node, 1);
        let at = node.next_deadline().unwrap();
        assert_eq!(node.expire_moves(at), 1);
        assert_eq!(transfer.cancelled.load(Ordering::Relaxed), 1);
        assert_eq!(node.mover.in_flight(), 1);
        assert!(!node.is_drained());
        assert!(!node.kv_access_lost());
        let grace = node.next_deadline().unwrap();
        assert_eq!(
            grace,
            node.mover.oldest_local_write_cancellation().unwrap().0
                + node.config.kv_cancel_fence_timeout()
        );
        node.expire_moves(grace);
        assert!(node.kv_access_lost());
        assert_eq!(node.mover.in_flight(), 1);
        transfer.done.lock().pop().unwrap().finish(Status::Ok);
        node.poll();
        let mut fenced = false;
        while let Some(Incoming::Message(msg)) = router.poll() {
            if msg.method() == keel_router::wire::KV_ACCESS_LOST.id() {
                fenced = true;
            } else {
                assert_eq!(msg.method(), NODE_HEARTBEAT.id());
            }
        }
        assert!(fenced);
    }

    #[test]
    fn unreachable_decoder_uses_router_relay_and_late_duplicate_is_harmless() {
        let (mut node, mut router, _transfer) = fixture();
        let commit = HandoffCommitMsg {
            req_id: ReqId(10),
            decode_lease: RouterLeaseId(25),
            replica_id: ReplicaId(4),
            first_token: 42,
            first_token_logprob: None,
            sealed_pages: 1,
            span_lengths: vec![64],
            prompt_usage: PromptUsage::default(),
            ok: true,
            error: None,
        };
        let sent = PrefillHandoffSentMsg {
            req_id: commit.req_id,
            prefill_lease: RouterLeaseId(24),
            decode_lease: commit.decode_lease,
            manifest: commit.manifest(RouterLeaseId(24)),
            sealed: vec![],
            sealed_pages: commit.sealed_pages,
            ok: true,
            error: None,
            relay_commit: None,
        };
        node.send_handoff_commit("unreachable".into(), "decoder".into(), commit.clone(), sent);
        let Some(Incoming::Message(msg)) = router.poll() else {
            panic!("no producer receipt")
        };
        let receipt = msg.take(&PREFILL_HANDOFF_SENT).unwrap();
        assert_eq!(receipt.manifest, commit.manifest(receipt.prefill_lease));
        assert_eq!(receipt.relay_commit.as_ref(), Some(&commit));
        node.on_handoff_commit(commit.clone());
        node.on_handoff_commit(receipt.relay_commit.unwrap());
        assert_eq!(node.pending_handoff_commits.len(), 1);
        node.retire_preparation(commit.req_id, commit.decode_lease);
        node.on_handoff_commit(commit);
        assert!(node.is_drained());
    }

    #[test]
    fn expired_pushes_cannot_publish_or_release_before_the_last_writer_finishes() {
        let (mut node, mut router, transfer) = fixture();
        let id = ReqId(1);
        let producer = ReplicaId(2);
        let consumer = ReplicaId(3);
        node.active_prefills.insert(
            id,
            ActivePrefill {
                replica_done: true,
                replica_id: producer,
                lease: RouterLeaseId(5),
                prompt_tokens: 8,
                matched_pages: 0,
                page_tokens: 4,
                sealed_pages: 2,
                page_tables: vec![],
                release_target: None,
                bound: Some(BoundDecodeTarget {
                    striped_kinds: Vec::new(),
                    decode_replica: consumer,
                    decode_proc: "decoder".into(),
                    decode_ep: "node".into(),
                    decode_lease: RouterLeaseId(6),
                    skip_pages: 0,
                    transferred_pages: 2,
                    pre_transfer_up_to: 2,
                    page_tables: vec![],
                    tail_slots: vec![],
                    state_slots: vec![],
                    in_flight_push_tickets: 2,
                    push_failed: false,
                    push_error: None,
                    handoff_ready: Some(PendingBoundHandoff {
                        span_lengths: vec![],
                        first_token: 33,
                        first_token_logprob: None,
                        sealed_pages: 2,
                        prompt_usage: PromptUsage::default(),
                    }),
                    cancelled: false,
                }),
            },
        );
        let early = start_copy(&mut node, 1);
        let final_delta = start_copy(&mut node, 2);
        node.track_move(
            early,
            MoveKind::PreTransfer {
                req_id: id,
                wave: None,
            },
            Some(producer),
        );
        node.track_move(
            final_delta,
            MoveKind::FinalDelta { req_id: id },
            Some(producer),
        );
        node.cancel_request_moves(id, Some(consumer));
        assert_eq!(transfer.cancelled.load(Ordering::Relaxed), 0);
        let deadline = node.pending_moves[&final_delta].deadline.unwrap();
        assert_eq!(node.expire_moves(deadline), 2);
        assert_eq!(transfer.cancelled.load(Ordering::Relaxed), 2);
        while let Some(Incoming::Message(msg)) = router.poll() {
            assert_eq!(msg.method(), NODE_HEARTBEAT.id());
        }
        transfer.done.lock().pop().unwrap().finish(Status::Ok);
        node.poll();
        assert_eq!(node.active_prefill_count(), 1);
        assert!(router.poll().is_none());
        transfer.done.lock().pop().unwrap().finish(Status::Ok);
        node.poll();
        let Some(Incoming::Message(msg)) = router.poll() else {
            panic!("missing failed handoff")
        };
        let receipt = msg.take(&PREFILL_HANDOFF_SENT).unwrap();
        assert!(!receipt.ok);
        assert!(receipt.relay_commit.is_none());
        assert_eq!(node.active_prefill_count(), 0);
        assert!(node.is_drained());
    }

    fn submit_reclaim(node: &mut NodeMaster) {
        let ticket = submit_transfer(node, 1, Priority::Background);
        node.track_move(
            ticket,
            MoveKind::Reclaim {
                ticket: RouterTicketId(5),
            },
            None,
        );
        assert!(node.next_deadline().is_none());
    }

    #[test]
    fn remote_reclaim_without_replica_waits_for_completion_after_expiry() {
        let (mut node, mut router, transfer) = fixture();
        let owner = Fabric::new(keel_transport::FabricConfig {
            name: "reclaim-remote-owner".into(),
            ..Default::default()
        })
        .unwrap();
        let region = owner.alloc_host(64, HostOpts::default()).unwrap();
        let peer = node
            .fabric
            .connect(&"loopback:reclaim-remote-owner".parse().unwrap())
            .unwrap();
        let remote = node
            .fabric
            .import(&peer, &owner.export(&region).unwrap())
            .unwrap();
        let id = EngineRegionId(1);
        let mut places = node.layouts.ranks(id).unwrap();
        places[0].region = keel_transport::RegionRef::Remote(remote);
        node.layouts.insert(id, places);
        let ticket = submit_transfer(&mut node, 1, Priority::Background);
        node.track_move(
            ticket,
            MoveKind::Reclaim {
                ticket: RouterTicketId(6),
            },
            None,
        );
        let deadline = node.pending_moves[&ticket].deadline.unwrap();
        assert_eq!(node.expire_moves(deadline), 1);
        assert_eq!(transfer.cancelled.load(Ordering::Relaxed), 1);
        assert!(!node.mover.quiescent(&[id]));
        while let Some(Incoming::Message(msg)) = router.poll() {
            assert_eq!(msg.method(), NODE_HEARTBEAT.id());
        }
        transfer.done.lock().pop().unwrap().finish(Status::Ok);
        node.poll();
        let Some(Incoming::Message(msg)) = router.poll() else {
            panic!("missing receipt")
        };
        assert!(!msg.take(&RECLAIM_DONE).unwrap().ok);
        assert!(node.mover.quiescent(&[id]));
    }

    #[test]
    fn lost_router_cannot_reissue_published_rdma_views() {
        let (mut node, _router, _transfer) = fixture();
        node.config.incarnation = IncarnationId(0);
        node.published_network_kv = true;
        assert!(node.workspace_idle());
        assert!(node.reregister().is_err());
        node.mark_router_peer_lost();
        assert!(node.kv_access_lost());
        assert!(!node.needs_reregister());
        assert!(node.reregister().is_err());
    }

    #[test]
    fn tail_evacuation_timeout_holds_the_mapping_until_transport_completion() {
        let (mut node, mut router, transfer) = fixture();
        let ticket = submit_transfer(&mut node, 1, Priority::Background);
        node.track_move(
            ticket,
            MoveKind::Reclaim {
                ticket: RouterTicketId(7),
            },
            Some(ReplicaId(1)),
        );
        let end = node.pending_moves[&ticket].deadline.unwrap();
        assert_eq!(node.expire_moves(end), 1);
        assert_eq!(transfer.cancelled.load(Ordering::Relaxed), 1);
        assert!(!node.mover.quiescent(&[EngineRegionId(1)]));
        while let Some(Incoming::Message(msg)) = router.poll() {
            assert_eq!(msg.method(), NODE_HEARTBEAT.id());
        }
        transfer.done.lock().pop().unwrap().finish(Status::Ok);
        node.poll();
        let Some(Incoming::Message(msg)) = router.poll() else {
            panic!("missing receipt")
        };
        assert!(!msg.take(&RECLAIM_DONE).unwrap().ok);
        assert!(node.mover.quiescent(&[EngineRegionId(1)]));
    }

    #[test]
    fn cancelled_reclaim_has_a_physical_deadline_and_never_reports_late_success() {
        let (mut node, mut router, transfer) = fixture();
        submit_reclaim(&mut node);
        assert_eq!(node.mover.cancel_regions(&[EngineRegionId(1)]), 1);
        let grace = node.next_deadline().unwrap();
        node.mover.cancel_regions(&[EngineRegionId(2)]);
        assert_eq!(node.next_deadline(), Some(grace));
        assert_eq!(transfer.cancelled.load(Ordering::Relaxed), 1);
        assert!(!node.mover.quiescent(&[EngineRegionId(1)]));
        node.poll();
        assert!(router.poll().is_none());
        transfer.done.lock().pop().unwrap().finish(Status::Ok);
        node.poll();
        let Some(Incoming::Message(msg)) = router.poll() else {
            panic!("missing reclaim receipt")
        };
        let receipt = msg.take(&RECLAIM_DONE).unwrap();
        assert_eq!(receipt.ticket, RouterTicketId(5));
        assert!(!receipt.ok);
        assert!(node.mover.quiescent(&[EngineRegionId(1)]));
        assert_eq!(node.expire_moves(grace), 0);
        assert!(!node.kv_access_lost());
    }

    #[test]
    fn repeated_reregistration_cannot_drop_or_extend_an_unconfirmed_background_fence() {
        let (mut node, mut router, transfer) = fixture();
        submit_reclaim(&mut node);
        assert!(node.reregister().unwrap().is_none());
        assert!(node.pending_moves.is_empty());
        assert_eq!(node.mover.in_flight(), 1);
        let grace = node.move_fence_deadline().unwrap();
        assert!(node.reregister().unwrap().is_none());
        assert_eq!(node.move_fence_deadline(), Some(grace));
        assert_eq!(transfer.cancelled.load(Ordering::Relaxed), 1);
        assert!(!node.workspace_idle());
        assert!(router.poll().is_none());
        assert_eq!(node.expire_moves(grace.0), 1);
        assert!(node.kv_access_lost());
        assert!(node.reregister().is_err());
        let Some(Incoming::Message(msg)) = router.poll() else {
            panic!("missing physical fence")
        };
        assert_eq!(msg.method(), keel_router::wire::KV_ACCESS_LOST.id());
        transfer.done.lock().pop().unwrap().finish(Status::Ok);
        node.poll();
        assert!(router.poll().is_none());
    }

    #[test]
    fn wave_incremental_fanout_copies_landed_waves_and_skips_them_at_commit() {
        let (mut node, _router, _transfer) = fixture();
        let region_id = EngineRegionId(10);
        let page_bytes = 64u64;
        let num_pages = 8u32;
        let total = page_bytes * u64::from(num_pages);
        let r0 = node.fabric.alloc_host(total, HostOpts::default()).unwrap();
        let r1 = node.fabric.alloc_host(total, HostOpts::default()).unwrap();
        let spec = ShardingSpec {
            layout: "replicated".into(),
            replicated: true,
            ..Default::default()
        };
        // Populate striped source pages: even pages on rank 0, odd pages on rank 1.
        // SAFETY: regions are exclusively owned before any transfer runs.
        unsafe {
            let s0 = std::slice::from_raw_parts_mut(r0.host_ptr().unwrap(), total as usize);
            let s1 = std::slice::from_raw_parts_mut(r1.host_ptr().unwrap(), total as usize);
            s0.fill(0);
            s1.fill(0);
            for p in 0..num_pages as usize {
                let lo = p * page_bytes as usize;
                let hi = lo + page_bytes as usize;
                let tag = (p as u8) + 11;
                if p % 2 == 0 {
                    s0[lo..hi].fill(tag);
                } else {
                    s1[lo..hi].fill(tag);
                }
            }
        }
        node.layouts.insert(
            region_id,
            vec![
                RankPlace::local(
                    0,
                    r0.clone(),
                    keel_pages::Geometry::single(0, page_bytes, page_bytes),
                )
                .with_sharding(spec.encode()),
                RankPlace::local(
                    1,
                    r1.clone(),
                    keel_pages::Geometry::single(0, page_bytes, page_bytes),
                )
                .with_sharding(spec.encode()),
            ],
        );

        let req_id = ReqId(77);
        let lease = RouterLeaseId(88);
        let rid = ReplicaId(9);
        let job = PreprocessedJob {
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
            tokens: vec![1; 16],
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
        };
        let deferred = Arc::new(DeferredDecodeOutput::new(0, &job.sampling));
        let table: Vec<RouterSlotRef> = (0..num_pages)
            .map(|i| RouterSlotRef {
                region: RouterRegionId(region_id.0),
                index: i,
                span: None,
            })
            .collect();
        node.prepared_decodes.insert(
            req_id,
            PreparedDecode {
                striped_kinds: vec![KindId(0)],
                fanned_pages: HashSet::new(),
                in_flight_wave_fanouts: 0,
                received_at: Instant::now(),
                source_lease: RouterLeaseId(87),
                continuation: None,
                replica_id: rid,
                lease,
                job,
                matched_pages: 0,
                page_tables: vec![(KindId(0), table)],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                deferred,
                prefix_load_done: true,
                pending_shared_tickets: HashSet::new(),
                shared_deadline: None,
                load_failed: false,
                fail_error: None,
                cancelled: false,
                commit: None,
                commit_received_at: None,
                frontier_capture: false,
            },
        );

        // Reject out-of-range hints before materializing any page indices.
        for (start_page, end_page) in [(0, u32::MAX), (7, 9), (7, 6)] {
            node.on_pre_transfer_wave_done(PreTransferWaveDoneMsg {
                req_id,
                decode_lease: lease,
                replica_id: rid,
                start_page,
                end_page,
            });
            assert!(node.prepared_decodes[&req_id].fanned_pages.is_empty());
        }
        // Deliver out-of-order wave [4..6) and wave [0..4), plus duplicate [0..4).
        for (start_page, end_page) in [(4, 6), (0, 4), (0, 4)] {
            node.on_pre_transfer_wave_done(PreTransferWaveDoneMsg {
                req_id,
                decode_lease: lease,
                replica_id: rid,
                start_page,
                end_page,
            });
        }
        // Poll until the async wave fanout transfers finish on the transport fabric.
        let deadline = Instant::now() + Duration::from_secs(5);
        while node.prepared_decodes[&req_id].in_flight_wave_fanouts > 0 {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for wave fanout"
            );
            node.poll();
            std::thread::sleep(Duration::from_millis(1));
        }
        let prep = &node.prepared_decodes[&req_id];
        assert_eq!(prep.fanned_pages.len(), 6);
        for p in 0..6 {
            assert!(prep.fanned_pages.contains(&p));
        }
        assert!(!prep.fanned_pages.contains(&6));
        assert!(!prep.fanned_pages.contains(&7));

        // Verify pages 0..6 were fanned out across both ranks, while pages 6..8 remain unfanned.
        // SAFETY: all wave transfers completed above.
        unsafe {
            let s0 = std::slice::from_raw_parts(r0.host_ptr().unwrap(), total as usize);
            let s1 = std::slice::from_raw_parts(r1.host_ptr().unwrap(), total as usize);
            for p in 0..6usize {
                let lo = p * page_bytes as usize;
                let hi = lo + page_bytes as usize;
                let tag = (p as u8) + 11;
                assert!(s0[lo..hi].iter().all(|&b| b == tag), "rank 0 page {p}");
                assert!(s1[lo..hi].iter().all(|&b| b == tag), "rank 1 page {p}");
            }
            // Page 6 (even) was only on rank 0; rank 1 is still 0.
            let lo6 = 6 * page_bytes as usize;
            assert!(s1[lo6..lo6 + page_bytes as usize].iter().all(|&b| b == 0));
            // Page 7 (odd) was only on rank 1; rank 0 is still 0.
            let lo7 = 7 * page_bytes as usize;
            assert!(s0[lo7..lo7 + page_bytes as usize].iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn tier_aware_stream_config_respects_tier_defaults_and_explicit_overrides() {
        let (mut node, _router, _transfer) = fixture();
        // Disabled by default on raw NodeMasterConfig: uses base stream_config verbatim.
        node.config.stream_config = keel_stream::StreamConfig {
            min_tokens: 9,
            flush: Duration::from_millis(25),
            first_token_immediate: true,
            max_retries: 1,
        };
        assert_eq!(node.effective_stream_config("fast", 1).min_tokens, 9);
        assert_eq!(
            node.effective_stream_config("fast", 1).flush,
            Duration::from_millis(25)
        );

        // When enabled, fast uses (3, 8ms) and standard uses (4, 15ms).
        node.config.tier_aware_stream = true;
        let fast = node.effective_stream_config("fast", 1);
        assert_eq!(fast.min_tokens, 3);
        assert_eq!(fast.flush, Duration::from_millis(8));
        let std_cfg = node.effective_stream_config("standard", 1);
        assert_eq!(std_cfg.min_tokens, 4);
        assert_eq!(std_cfg.flush, Duration::from_millis(15));

        // Explicit per-tier config overrides default tier profile.
        node.config.tier_stream_configs.insert(
            "fast".into(),
            keel_stream::StreamConfig {
                min_tokens: 2,
                flush: Duration::from_millis(5),
                first_token_immediate: true,
                max_retries: 1,
            },
        );
        let fast_custom = node.effective_stream_config("fast", 1);
        assert_eq!(fast_custom.min_tokens, 2);
        assert_eq!(fast_custom.flush, Duration::from_millis(5));

        // Explicit live NodeTuning override takes precedence over tier defaults.
        node.apply_tuning(
            keel_router::wire::NodeTuning {
                stream_min_tokens: Some(12),
                stream_flush_ms: Some(40),
                ..Default::default()
            },
            &[],
        )
        .unwrap();
        let tuned_fast = node.effective_stream_config("fast", 1);
        assert_eq!(tuned_fast.min_tokens, 12);
        assert_eq!(tuned_fast.flush, Duration::from_millis(40));
    }

    fn initial_grant(node: &mut NodeMaster) -> keel_router::wire::BindDecodeTargetCmd {
        let req_id = ReqId(77);
        let producer = ReplicaId(2);
        let p_lease = RouterLeaseId(10);
        let d_lease = RouterLeaseId(11);
        let p_slots: Vec<RouterSlotRef> = (0..4)
            .map(|index| RouterSlotRef {
                region: RouterRegionId(1),
                index,
                span: None,
            })
            .collect();
        let d_slots: Vec<RouterSlotRef> = (0..4)
            .map(|index| RouterSlotRef {
                region: RouterRegionId(2),
                index,
                span: None,
            })
            .collect();
        node.active_prefills.insert(
            req_id,
            ActivePrefill {
                replica_id: producer,
                lease: p_lease,
                prompt_tokens: 16,
                matched_pages: 0,
                page_tokens: 4,
                sealed_pages: 0,
                page_tables: vec![(KindId(0), p_slots)],
                replica_done: false,
                release_target: None,
                bound: None,
            },
        );
        keel_router::wire::BindDecodeTargetCmd {
            striped_kinds: Vec::new(),
            prefill_lease: p_lease,
            req_id,
            replica_id: producer,
            decode_node: NodeId(2),
            decode_replica: ReplicaId(3),
            decode_proc: "decoder".into(),
            decode_ep: "node".into(),
            decode_link_addr: None,
            decode_lease: d_lease,
            skip_pages: 0,
            pre_transfer_up_to: 3,
            page_tables: vec![(KindId(0), d_slots)],
            tail_slots: Vec::new(),
            state_slots: Vec::new(),
            region_exports: Vec::new(),
            peer_addrs: Vec::new(),
        }
    }

    #[test]
    fn recall_resumes_parked_terminal_without_waiting_for_import() {
        let (mut node, mut router, _transfer) = fixture();
        let mut grant = initial_grant(&mut node);
        let release = keel_router::wire::ReleaseDecodeTarget {
            req_id: grant.req_id,
            prefill_lease: grant.prefill_lease,
            decode_lease: grant.decode_lease,
        };
        let producer = grant.replica_id;
        grant.region_exports.push(RegionExport {
            mapping_generation: 0,
            incarnation: 1,
            generation: 1,
            region: RouterRegionId(2),
            node: NodeId(2),
            kind: KindId(0),
            rank: 0,
            slots: 4,
            parts: Vec::new(),
            sharding: Vec::new(),
            transport_desc: vec![1],
        });
        node.submit_import(Command::Bind(Box::new(grant)));
        node.handle_replica_notice(
            producer,
            Notice::Finished {
                id: release.req_id.0,
                reason: StreamFinish::Abort,
                outputs: 0,
                tokens: Vec::new(),
                usage: Default::default(),
                physical_depth: 0,
                confirmed_tokens: 0,
            },
        );
        assert!(node.active_prefills.contains_key(&release.req_id));
        assert!(router.poll().is_none());
        node.on_release_decode_target(release);
        assert!(!node.active_prefills.contains_key(&release.req_id));
        assert!(!node.imports.is_empty());
        let Some(Incoming::Message(ack)) = router.poll() else {
            panic!()
        };
        assert_eq!(
            ack.take(&keel_router::wire::DECODE_TARGET_RELEASED)
                .unwrap(),
            release
        );
        let Some(Incoming::Message(done)) = router.poll() else {
            panic!()
        };
        assert_eq!(
            done.take(&FINISH_LEASE).unwrap().lease,
            release.prefill_lease
        );
    }

    #[test]
    fn recall_before_binding_import_cannot_arm_a_future_push() {
        let (mut node, mut router, _transfer) = fixture();
        let grant = initial_grant(&mut node);
        let release = keel_router::wire::ReleaseDecodeTarget {
            req_id: grant.req_id,
            prefill_lease: grant.prefill_lease,
            decode_lease: grant.decode_lease,
        };
        node.on_release_decode_target(release);
        node.apply_bind_decode_target(grant);
        assert!(node.active_prefills[&release.req_id].bound.is_none());
        let Some(Incoming::Message(msg)) = router.poll() else {
            panic!("missing recall receipt")
        };
        assert_eq!(
            msg.take(&keel_router::wire::DECODE_TARGET_RELEASED)
                .unwrap(),
            release
        );
    }

    #[test]
    fn recall_fences_the_last_prefix_push_and_ignores_late_bind() {
        let (mut node, mut router, transfer) = fixture();
        let grant = initial_grant(&mut node);
        let req_id = grant.req_id;
        let producer = grant.replica_id;
        node.apply_bind_decode_target(grant.clone());
        let release = keel_router::wire::ReleaseDecodeTarget {
            req_id,
            prefill_lease: grant.prefill_lease,
            decode_lease: grant.decode_lease,
        };
        node.on_release_decode_target(keel_router::wire::ReleaseDecodeTarget {
            decode_lease: RouterLeaseId(76),
            ..release
        });
        assert!(node.active_prefills[&req_id].release_target.is_none());
        let ticket = start_copy(&mut node, 1);
        node.track_move(
            ticket,
            MoveKind::PreTransfer { req_id, wave: None },
            Some(producer),
        );
        node.active_prefills
            .get_mut(&req_id)
            .unwrap()
            .bound
            .as_mut()
            .unwrap()
            .in_flight_push_tickets = 1;
        node.on_release_decode_target(release);
        node.on_release_decode_target(release);
        assert!(node.active_prefills[&req_id].bound.is_some());
        assert!(router.poll().is_none());
        transfer.done.lock().pop().unwrap().finish(Status::Ok);
        node.poll();
        assert!(node.active_prefills[&req_id].bound.is_none());
        node.apply_bind_decode_target(grant.clone());
        node.finish_bind(grant, Err(CatalogError::Invalidated));
        assert!(node.active_prefills[&req_id].bound.is_none());
        node.on_release_decode_target(release);
        let mut receipts = 0;
        while let Some(Incoming::Message(msg)) = router.poll() {
            if msg.method() == NODE_HEARTBEAT.id() {
                continue;
            }
            assert_eq!(
                msg.take(&keel_router::wire::DECODE_TARGET_RELEASED)
                    .unwrap(),
                release
            );
            receipts += 1;
        }
        assert_eq!(receipts, 2);
    }

    #[test]
    fn bound_pre_transfer_watermark_persists_when_sealed_pages_lags() {
        let (mut node, _router, _transfer) = fixture();
        let grant = initial_grant(&mut node);
        let req_id = grant.req_id;
        let producer = grant.replica_id;
        let p_lease = grant.prefill_lease;
        let d_lease = grant.decode_lease;
        node.apply_bind_decode_target(grant);
        let bound = node.active_prefills[&req_id].bound.as_ref().unwrap();
        assert_eq!(bound.transferred_pages, 0);
        assert_eq!(bound.pre_transfer_up_to, 3);

        // A later watermark update advances monotonically without clobbering the grant.
        node.apply_bind_decode_target(keel_router::wire::BindDecodeTargetCmd {
            striped_kinds: Vec::new(),
            prefill_lease: p_lease,
            req_id,
            replica_id: producer,
            decode_node: NodeId(2),
            decode_replica: ReplicaId(3),
            decode_proc: "decoder".into(),
            decode_ep: "node".into(),
            decode_link_addr: None,
            decode_lease: d_lease,
            skip_pages: 0,
            pre_transfer_up_to: 2,
            page_tables: Vec::new(),
            tail_slots: Vec::new(),
            state_slots: Vec::new(),
            region_exports: Vec::new(),
            peer_addrs: Vec::new(),
        });
        assert_eq!(
            node.active_prefills[&req_id]
                .bound
                .as_ref()
                .unwrap()
                .pre_transfer_up_to,
            3
        );
    }
}
