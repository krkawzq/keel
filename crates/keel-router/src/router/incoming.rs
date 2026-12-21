use super::*;

impl<P: RouterPolicy> RouterEndpoint<P> {
    pub(super) fn handle_incoming(&mut self, ev: Incoming) {
        match ev {
            Incoming::Request(req) => {
                let method = req.method();
                // Chunk workers send their final detach without waiting for a reply.
                if method != crate::chunk_wire::CHUNK_UNREGISTER.id() && req.is_expired() {
                    obs::count("router_expired_local_requests_total", 1);
                    return;
                }
                let from = req.from();
                let session = req.source_session();
                if (from.peer != Peer::LOCAL
                    && (session.is_none() || session != self.link.session(from.peer)))
                    || ((method == GROW_LEASE.id()
                        || method == RESERVE_FRONTIER.id()
                        || method == crate::wire::REPLICA_REATTACHED.id())
                        && !self
                            .sessions
                            .live_source(&self.router.cluster, from, session))
                {
                    req.reject(RejectReason::Dropped);
                    return;
                }
                if self.router.migration_frozen()
                    && (method == REGISTER_NODE.id()
                        || method == NODE_HELLO.id()
                        || method == ADMIN_REPLICA_RESOURCE.id()
                        || method == crate::wire::ADMIN_LOAN.id()
                        || method == ADMIN_REPLICA_ROLE.id()
                        || method == crate::wire::ADMIN_REPLICA_RECOVER.id()
                        || method == crate::wire::MANAGEMENT.id())
                {
                    req.reject(RejectReason::Busy);
                    return;
                }
                // Existing lease RPCs may still be completing at a barrier.
                // Keep admissions and administrative mutations closed through replay.
                if self
                    .worker_handoff
                    .as_ref()
                    .is_some_and(migrate_peers::WorkerHandoff::blocks_dispatch)
                    && (method == CLAIM_GATEWAY.id()
                        || method == SUBMIT_JOB.id()
                        || method == NODE_HELLO.id()
                        || method == REGISTER_NODE.id()
                        || method == TRIM_SALT.id()
                        || method == crate::wire::MANAGEMENT.id()
                        || method == ADMIN_REPLICA_RESOURCE.id()
                        || method == crate::wire::ADMIN_LOAN.id()
                        || method == ADMIN_REPLICA_ROLE.id()
                        || method == crate::wire::ADMIN_REPLICA_RECOVER.id())
                {
                    req.reject(RejectReason::Busy);
                    return;
                }
                if method == CLAIM_GATEWAY.id() {
                    if let Ok((claim, resp)) = req.take(&CLAIM_GATEWAY) {
                        let _ = resp.reply(self.gateways.claim(from, session, claim));
                    }
                } else if method == crate::wire::CHECK_WRITER_SOURCE.id() {
                    if let Ok(((key, name, ep, incarnation), reply)) =
                        req.take(&crate::wire::CHECK_WRITER_SOURCE)
                    {
                        let allowed = self.gateways.accepts(from, session, key.req)
                            && self
                                .router
                                .freezing_writer(key)
                                .is_some_and(|(ingress, owner)| {
                                    let current = self.link.session(owner.peer);
                                    let process = if owner.peer == Peer::LOCAL {
                                        Some(self.link.incarnation())
                                    } else {
                                        current.map(|(_, id)| id)
                                    };
                                    ingress.ep_id == from.ep.0
                                        && self.link.peer_name(from.peer).as_deref()
                                            == Some(ingress.proc_name.as_str())
                                        && owner.ep.0 == ep
                                        && self.link.peer_name(owner.peer).as_deref() == Some(&name)
                                        && process.is_some_and(|id| id.0 == incarnation)
                                        && self.sessions.live_source(
                                            &self.router.cluster,
                                            owner,
                                            current,
                                        )
                                });
                        let _ = reply.reply(allowed);
                    }
                } else if ChunkService::handles(method) {
                    self.router
                        .chunks
                        .handle(&self.link, req, &self.router.cluster);
                } else if method == NODE_HELLO.id() {
                    self.handle_hello(req);
                } else if method == REGISTER_NODE.id() {
                    self.handle_registration(req);
                } else if method == LOCATE_PREPROCESS.id()
                    || method == crate::wire::LOCATE_PREPROCESS_AWAY.id()
                {
                    let location = if method == LOCATE_PREPROCESS.id() {
                        req.take(&LOCATE_PREPROCESS)
                            .map(|(body, resp)| (body, None, resp))
                    } else {
                        req.take(&crate::wire::LOCATE_PREPROCESS_AWAY)
                            .map(|((body, avoid), resp)| (body, Some(avoid), resp))
                    };
                    if let Ok((body, avoid, resp)) = location {
                        match self.router.locate_preprocess_away(&body, avoid.as_deref()) {
                            Some(reply) => {
                                let _ = resp.reply(reply);
                            }
                            None => {
                                let _ = resp.reject(RejectReason::Busy);
                            }
                        }
                    }
                } else if method == SUBMIT_JOB.id() {
                    if let Ok((job, resp)) = req.take(&SUBMIT_JOB) {
                        if !self.gateways.accepts(from, session, job.req_id)
                            || (job.req_id.0 & REGISTERED_REQUEST != 0
                                && (from.ep.0 != job.ingress.ep_id
                                    || self.link.peer_name(from.peer).as_deref()
                                        != Some(job.ingress.proc_name.as_str())))
                        {
                            obs::count("router_invalid_submissions_total", 1);
                            let _ = resp.reject(RejectReason::Dropped);
                            return;
                        }
                        if self.draining_usage {
                            observation::rejection(
                                job.req_id,
                                job.trace_id,
                                "router_draining",
                                self.router.prefill_queue_len(),
                            );
                            let _ = resp.reply(SubmitJobReply {
                                req_id: job.req_id,
                                accepted: false,
                                queue_depth: self.router.prefill_queue_len() as u32,
                                reject_error: Some(ApiError::unavailable(
                                    "router_draining",
                                    "router is shutting down",
                                )),
                            });
                            return;
                        }
                        let reply = self.router.submit_job(job);
                        let _ = resp.reply(reply);
                    }
                } else if method == GROW_LEASE.id() {
                    if let Ok((body, resp)) = req.take(&GROW_LEASE) {
                        let reply = self.router.on_grow_lease(body);
                        let _ = resp.reply(reply);
                    }
                } else if method == RESERVE_FRONTIER.id() {
                    if let Ok((body, resp)) = req.take(&RESERVE_FRONTIER) {
                        if let Some(node_id) = self.sessions.source_node(from, session) {
                            let reply = self.router.on_reserve_frontier(node_id, body);
                            let _ = resp.reply(reply);
                        } else {
                            let _ = resp.reject(RejectReason::Dropped);
                        }
                    }
                } else if method == TRIM_SALT.id() {
                    if let Ok((body, resp)) = req.take(&TRIM_SALT) {
                        let reply = self.router.on_trim_salt(&body);
                        let _ = resp.reply(reply);
                    }
                } else if method == CLUSTER_INFO.id() {
                    if let Ok((_body, resp)) = req.take(&CLUSTER_INFO) {
                        let reply = self.router.cluster_info();
                        let _ = resp.reply(reply);
                    }
                } else if method == ADMIN_CLUSTER_STATUS.id() {
                    if let Ok((_, resp)) = req.take(&ADMIN_CLUSTER_STATUS) {
                        let _ = resp.reply(self.router.admin_cluster_status());
                    }
                } else if method == crate::wire::ADMIN_CLUSTER_SUMMARY.id() {
                    if let Ok((_, resp)) = req.take(&crate::wire::ADMIN_CLUSTER_SUMMARY) {
                        let _ = resp.reply(self.router.cluster_summary());
                    }
                } else if method == crate::wire::MANAGEMENT.id() {
                    if let Ok((body, resp)) = req.take(&crate::wire::MANAGEMENT) {
                        let _ = resp.reply(self.router.manage(body));
                    }
                } else if method == ADMIN_REPLICA_RESOURCE.id() {
                    if let Ok((body, resp)) = req.take(&ADMIN_REPLICA_RESOURCE) {
                        let _ = resp.reply(self.router.handle_admin_replica_resource(body));
                    }
                } else if method == crate::wire::ADMIN_LOAN.id() {
                    if let Ok((body, resp)) = req.take(&crate::wire::ADMIN_LOAN) {
                        let _ = resp.reply(self.router.handle_loan(body));
                    }
                } else if method == ADMIN_REPLICA_ROLE.id() {
                    if let Ok((body, resp)) = req.take(&ADMIN_REPLICA_ROLE) {
                        let _ = resp.reply(self.router.handle_admin_replica_role(body));
                    }
                } else if method == crate::wire::ADMIN_REPLICA_RECOVER.id() {
                    if let Ok((body, resp)) = req.take(&crate::wire::ADMIN_REPLICA_RECOVER) {
                        let _ = resp.reply(self.router.handle_admin_replica_recover(body));
                    }
                } else if method == crate::wire::REPLICA_REATTACHED.id() {
                    if let Ok((body, resp)) = req.take(&crate::wire::REPLICA_REATTACHED) {
                        if self.node_control_addr(body.node_id) == Some(from) {
                            let node = body.node_id;
                            let replica = body.replica_id;
                            let epoch = body.replica_epoch;
                            match self.router.on_replica_reattached(body) {
                                Ok(reply) => {
                                    let _ = resp.reply(reply);
                                }
                                Err(error) => {
                                    obs::Event::new("router", "router.replica_reattach_rejected")
                                        .num("node", node.0.into())
                                        .num("replica", replica.0.into())
                                        .num("epoch", epoch)
                                        .text("reason", &error)
                                        .warn()
                                        .emit();
                                    let _ = resp.reject(RejectReason::App(1));
                                }
                            }
                        } else {
                            let _ = resp.reject(RejectReason::Dropped);
                        }
                    }
                } else {
                    req.reject(RejectReason::UnknownMethod);
                }
            }
            Incoming::Message(env) => {
                let method = env.method();
                let from = env.from();
                let session = env.source_session();
                if from.peer != Peer::LOCAL
                    && (session.is_none() || session != self.link.session(from.peer))
                {
                    return;
                }
                if method == crate::wire::handoff::BIND.id()
                    || method == crate::wire::handoff::RECEIPT.id()
                {
                    self.worker_message(env);
                    return;
                }
                if method == crate::wire::NODE_HOOK_REPORT.id() {
                    if let Ok(report) = env.take(&crate::wire::NODE_HOOK_REPORT)
                        && report.hooks.len() <= 32
                        && report.hooks.iter().all(|h| {
                            h.name.len() <= 64
                                && h.event.len() <= 64
                                && h.mode.len() <= 16
                                && h.last_result.as_ref().is_none_or(|s| s.len() <= 32)
                        })
                        && self.router.cluster.node(report.node_id).is_some_and(|n| {
                            n.control_addr == Some(from)
                                && n.incarnation == report.incarnation
                                && n.assignment_generation == report.generation
                        })
                        && self
                            .sessions
                            .live_source(&self.router.cluster, from, session)
                    {
                        self.hook_reports
                            .retain(|id, _| self.router.cluster.node(*id).is_some());
                        self.hook_reports
                            .insert(report.node_id, (std::time::Instant::now(), report));
                    }
                    return;
                }
                if method == NODE_HEARTBEAT.id() || method == crate::wire::NODE_HEARTBEAT_V1.id() {
                    let heartbeat = if method == NODE_HEARTBEAT.id() {
                        env.take(&NODE_HEARTBEAT)
                    } else {
                        env.take(&crate::wire::NODE_HEARTBEAT_V1).map(Into::into)
                    };
                    if let Ok(hb) = heartbeat {
                        if self.router.cluster.node(hb.node_id).is_some_and(|n| {
                            n.incarnation == hb.incarnation && n.control_addr == Some(from)
                        }) && self
                            .sessions
                            .live_source(&self.router.cluster, from, session)
                        {
                            if self.router.on_heartbeat(&hb, Some(from))
                                == HeartbeatOutcome::Accepted
                                && !self.router.extent_reservations.is_empty()
                            {
                                // A later heartbeat retries a blocked query. Only a
                                // complete receipt can change the directory quota.
                                for load in &hb.replicas {
                                    if let Some(query) = self.router.extent_query(hb.node_id, load)
                                    {
                                        let _ = self.endpoint.send_notify(
                                            from,
                                            &crate::wire::KV_EXTENT_QUERY,
                                            query,
                                            SendOpts {
                                                prio: Prio::Normal,
                                                flush: Flush::Now,
                                            },
                                        );
                                    }
                                }
                            }
                        } else {
                            self.router.actions.push(RouterAction::FenceNode {
                                target_addr: from,
                                msg: FenceNodeMsg {
                                    node_id: hb.node_id,
                                    incarnation: hb.incarnation,
                                    reason: "heartbeat does not own this registration".into(),
                                },
                            });
                        }
                    }
                    return;
                }
                // A forced stop fences the workload before its control session
                // disappears. Physical receipts remain useful during this gap.
                if (method == PREFILL_HANDOFF_SENT.id()
                    || method == crate::wire::FRONTIER_PRODUCER.id()
                    || method == FRONTIER_READ_DONE.id()
                    || method == FRONTIER_WRITTEN.id()
                    || method == crate::wire::PREPARATION_CANCELLED.id()
                    || method == KV_LOADED.id()
                    || method == PREFILL_DONE.id()
                    || method == FINISH_LEASE.id()
                    || method == RECLAIM_DONE.id())
                    && self
                        .sessions
                        .source_node(from, session)
                        .is_some_and(|node| self.router.fence_target(node).is_some())
                {
                    self.retired_receipt(env);
                    return;
                }
                if method != CANCEL_JOB.id()
                    && !self
                        .sessions
                        .live_source(&self.router.cluster, from, session)
                {
                    self.retired_receipt(env);
                    return;
                }
                if method == crate::wire::FABRIC_LISTENING.id() {
                    if let Ok((node, incarnation, generation)) =
                        env.take(&crate::wire::FABRIC_LISTENING)
                        && self.sessions.source_node(from, session) == Some(node)
                    {
                        self.preconnect_fabric(node, incarnation, generation);
                    }
                } else if method == crate::wire::REPLICA_REPORT.id() {
                    if let Ok(report) = env.take(&crate::wire::REPLICA_REPORT)
                        && let Some(node) = self.router.fleet.node(report.replica)
                        && self.node_control_addr(node) == Some(from)
                    {
                        self.router.on_replica_report(report);
                    }
                } else if method == crate::wire::TUNING_ACK.id() {
                    if let Ok(ack) = env.take(&crate::wire::TUNING_ACK)
                        && self.node_control_addr(ack.stamp.node_id) == Some(from)
                    {
                        self.tuning.ack(&self.router.cluster, ack);
                    }
                } else if method == crate::wire::KV_ACCESS_LOST.id() {
                    if let Ok((node, incarnation)) = env.take(&crate::wire::KV_ACCESS_LOST)
                        && self.node_control_addr(node) == Some(from)
                        && self
                            .router
                            .cluster
                            .node(node)
                            .is_some_and(|n| n.incarnation == incarnation)
                    {
                        self.router
                            .retire_nodes(&[node], NodeLossReason::TransportAccessLost);
                    }
                } else if method == HYBRID_PREFILL_DONE.id() {
                    if let Ok(done) = env.take(&HYBRID_PREFILL_DONE)
                        && let Some(rep) = self.router.cluster.replica(done.replica_id)
                        && self.node_control_addr(rep.node_id) == Some(from)
                    {
                        self.router.on_hybrid_prefill_done(done);
                    }
                } else if method == crate::wire::MOVE_RECEIPT.id() {
                    if let Ok(done) = env.take(&crate::wire::MOVE_RECEIPT)
                        && self.node_control_addr(done.key().node) == Some(from)
                    {
                        self.router.on_move_receipt(done);
                    }
                } else if method == crate::wire::KV_EXTENT_EXPANDED.id() {
                    if let Ok(update) = env.take(&crate::wire::KV_EXTENT_EXPANDED)
                        && self.node_control_addr(update.node_id) == Some(from)
                    {
                        self.router.on_kv_extent_expanded(&update);
                    }
                } else if method == REPLICA_ROLE_APPLIED.id() {
                    if let Ok(cmd) = env.take(&REPLICA_ROLE_APPLIED)
                        && self.node_control_addr(cmd.node_id) == Some(from)
                    {
                        self.router.on_replica_role_applied(&cmd);
                    }
                } else if method == crate::wire::REPLICA_REGIONS_INVALIDATED.id() {
                    if let Ok(msg) = env.take(&crate::wire::REPLICA_REGIONS_INVALIDATED)
                        && self.node_control_addr(msg.node_id) == Some(from)
                    {
                        self.router.on_replica_regions_invalidated(msg);
                    }
                } else if method == crate::wire::STOP_READY.id() {
                    if let Ok(msg) = env.take(&crate::wire::STOP_READY)
                        && self.node_control_addr(msg.node_id) == Some(from)
                    {
                        self.router.on_stop_ready(msg);
                    }
                } else if method == crate::wire::DRAIN_REQUEST.id() {
                    if let Ok(msg) = env.take(&crate::wire::DRAIN_REQUEST)
                        && self.node_control_addr(msg.node_id) == Some(from)
                    {
                        self.router.on_drain_request(msg);
                    }
                } else if method == WORKLOAD_STOPPED.id() {
                    if let Ok(msg) = env.take(&WORKLOAD_STOPPED)
                        && self.node_control_addr(msg.node_id) == Some(from)
                    {
                        self.router.on_workload_stopped(msg, Some(from));
                    }
                } else if method == VISION_RESULT.id() {
                    let from = env.from();
                    if let Ok(result) = env.take(&VISION_RESULT)
                        && self
                            .router
                            .vision
                            .get(&result.req_id)
                            .is_some_and(|p| self.node_control_addr(p.node) == Some(from))
                    {
                        self.router.on_vision_result(result);
                    }
                } else if method == CANCEL_JOB.id() {
                    if let Ok(c) = env.take(&CANCEL_JOB)
                        && self.gateways.accepts(from, session, c.req_id)
                    {
                        self.router.cancel_from(c.req_id, "gateway");
                    }
                } else if method == crate::wire::FRONTIER_PRODUCER.id() {
                    if let Ok(report) = env.take(&crate::wire::FRONTIER_PRODUCER)
                        && let Some(node) = self.sessions.source_node(from, session)
                    {
                        self.router.on_frontier_producer(node, report);
                    }
                } else if method == PREFILL_DONE.id() {
                    if let Ok(done) = env.take(&PREFILL_DONE)
                        && self
                            .router
                            .finish_owner(done.handoff.req_id, done.handoff.prefill_lease)
                            == Some(done.handoff.prefill_node)
                        && self.node_control_addr(done.handoff.prefill_node) == Some(from)
                    {
                        self.router.on_prefill_done(done);
                    }
                } else if method == PREFILL_LEAD_TRIGGER.id() {
                    if let Ok(trigger) = env.take(&PREFILL_LEAD_TRIGGER) {
                        self.router.receive_lead(trigger, self.endpoint.pending());
                    }
                } else if method == crate::wire::DECODE_TARGET_RELEASED.id() {
                    if let Ok(msg) = env.take(&crate::wire::DECODE_TARGET_RELEASED)
                        && self
                            .router
                            .release_pending(msg)
                            .and_then(|n| self.node_control_addr(n))
                            == Some(from)
                    {
                        self.router.on_decode_target_released(msg);
                    }
                } else if method == PREFILL_HANDOFF_SENT.id() {
                    if let Ok(sent) = env.take(&PREFILL_HANDOFF_SENT)
                        && self
                            .router
                            .producer_node(sent.req_id)
                            .or_else(|| self.router.finish_owner(sent.req_id, sent.prefill_lease))
                            .and_then(|node| self.node_control_addr(node))
                            == Some(from)
                    {
                        self.router.on_prefill_handoff_sent(sent);
                    }
                } else if method == KV_LOADED.id() {
                    if let Ok(loaded) = env.take(&KV_LOADED)
                        && let Some(node) = self.sessions.source_node(from, session)
                        && self.router.owns_load_receipt(node, &loaded)
                    {
                        self.router.on_kv_loaded(loaded);
                    }
                } else if method == HANDOFF_STATE_LOADED.id() {
                    if let Ok(loaded) = env.take(&HANDOFF_STATE_LOADED)
                        && self
                            .router
                            .seal_owner(loaded.req_id, loaded.lease)
                            .and_then(|n| self.node_control_addr(n))
                            == Some(from)
                    {
                        self.router.on_handoff_state_loaded(loaded);
                    }
                } else if method == SPAN_WRITTEN.id() {
                    if let Ok(msg) = env.take(&SPAN_WRITTEN) {
                        let _ = self.router.cache.commit_span(msg.lease, msg.slot);
                    }
                } else if method == CHECKPOINT_READY.id() {
                    if let Ok(lease) = env.take(&CHECKPOINT_READY) {
                        self.router.cache.checkpoint_ready(lease);
                    }
                } else if method == FRONTIER_WRITTEN.id() {
                    if let Ok(msg) = env.take(&FRONTIER_WRITTEN)
                        && self
                            .router
                            .capture_owner(msg.req_id, msg.lease)
                            .and_then(|n| self.node_control_addr(n))
                            == Some(from)
                    {
                        self.router.on_frontier_written(msg);
                    }
                } else if method == FRONTIER_READ_DONE.id() {
                    if let Ok(msg) = env.take(&FRONTIER_READ_DONE)
                        && self
                            .router
                            .finish_owner(msg.req_id, msg.lease)
                            .and_then(|n| self.node_control_addr(n))
                            == Some(from)
                    {
                        self.router.on_frontier_read_done(msg);
                    }
                } else if method == SEAL_PAGES.id() {
                    if let Ok(seal) = env.take(&SEAL_PAGES) {
                        self.router.on_seal_pages(seal);
                    }
                } else if method == SEAL_RANGE.id() {
                    if let Ok(range) = env.take(&SEAL_RANGE)
                        && let Some(node_id) = self.sessions.source_node(from, session)
                    {
                        if self.router.seal_owner(range.req_id, range.lease) == Some(node_id) {
                            self.router.on_seal_range(range);
                        } else {
                            self.router.actions.push(RouterAction::SealProgress {
                                node_id,
                                msg: SealProgressMsg::unknown(&range),
                            });
                        }
                    }
                } else if method == crate::wire::PREPARATION_CANCELLED.id() {
                    if let Ok((id, lease)) = env.take(&crate::wire::PREPARATION_CANCELLED)
                        && self
                            .router
                            .preparation_owner(id, lease)
                            .and_then(|n| self.node_control_addr(n))
                            == Some(from)
                    {
                        self.router.on_preparation_cancelled(id, lease);
                    }
                } else if method == FINISH_LEASE.id() {
                    if let Ok(fin) = env.take(&FINISH_LEASE)
                        && self
                            .router
                            .finish_owner(fin.req_id, fin.lease)
                            .and_then(|n| self.node_control_addr(n))
                            == Some(from)
                    {
                        self.router.on_finish_lease(fin);
                    }
                } else if method == RECLAIM_DONE.id() {
                    if let Ok(done) = env.take(&RECLAIM_DONE)
                        && let Some(id) = self.sessions.source_node(from, session)
                        && self.router.io_fences.owns_move(id, done.ticket)
                    {
                        self.router.on_reclaim_done(done);
                    }
                } else if method == HANDOFF_OFFLOADED.id()
                    && let Ok(off) = env.take(&HANDOFF_OFFLOADED)
                {
                    self.router.on_handoff_offloaded(off);
                }
            }
            Incoming::Peer(PeerEvent::Down { peer, session, .. }) => {
                self.disconnect_session(peer, session);
            }
            Incoming::SendReady { .. } => self.outbox.retry_ready = true,
            Incoming::Writable(_) => {}
            _ => {}
        }
    }
    pub(super) fn disconnect_session(&mut self, peer: Peer, session: keel_link::SessionId) {
        let ids = self.sessions.disconnect(peer, session);
        self.router
            .retire_nodes(&ids, NodeLossReason::PeerDisconnected);
        self.outbox.retry_ready = true;
        for (first, last, seed) in self.gateways.disconnect(peer, session) {
            for id in self.router.requests_in_range(first, last, seed) {
                self.router.cancel_from(id, "gateway_session_lost");
            }
        }
        self.router.chunks.disconnect(peer, session);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::default_policy;
    use crate::router::handoff_tests::{fixtures::make_job, register};
    use keel_link::{CallOpts, Error, Link};

    #[test]
    fn expired_local_submit_never_enters_router() {
        let link = Link::new(Default::default()).unwrap();
        let endpoint = link.endpoint("router", Default::default()).unwrap();
        let addr = endpoint.addr();
        let mut gateway = link.endpoint("gateway", Default::default()).unwrap();
        let mut node = link.endpoint("p", Default::default()).unwrap();
        let mut router = Router::new(default_policy(), RouterConfig::default());
        let prefill = register(&mut router, "p", ReplicaRole::Prefill);
        register(&mut router, "d", ReplicaRole::Decode);
        let owner = router.cluster.replica(prefill).unwrap().node_id;
        router.cluster.node_mut(owner).unwrap().control_addr = Some(node.addr());
        let mut service = RouterEndpoint::new(router, link.clone(), endpoint);

        // Drive only Link until the caller times out with the request still queued.
        let limit = Instant::now() + Duration::from_secs(2);
        loop {
            assert!(Instant::now() < limit);
            let job = make_job(1, "model", vec![1; 17], vec![17]);
            let opts = CallOpts {
                deadline: Some(Instant::now() + Duration::from_millis(5)),
                ..CallOpts::default()
            };
            let id = gateway.call(addr, &SUBMIT_JOB, job, opts).unwrap();
            while gateway.pending() == 0 {
                assert!(Instant::now() < limit);
                link.poll_wait(Some(limit.saturating_duration_since(Instant::now())));
            }
            assert!(matches!(
                gateway.poll(),
                Some(Incoming::Reply { call, result: Err(Error::Timeout) }) if call == id
            ));
            // A preempted sender can hit its deadline before publication.
            if service.endpoint().pending() != 0 {
                break;
            }
        }

        // The local timeout leaves both the call and its cancellation in the mailbox.
        assert_eq!(service.poll(), 2);
        assert_eq!(service.router().active_count(), 0);
        assert_eq!(service.router().prefill_queue_len(), 0);
        assert_eq!(service.router().decode_queue_len(), 0);
        assert_eq!(service.router().prefill_queue_pinned_pages(), 0);
        assert_eq!(service.router().cache().live_lease_count(), 0);
        assert_eq!(service.pending_actions_len(), 0);
        assert!(node.poll().is_none());
        assert!(gateway.poll().is_none());

        let job = make_job(2, "model", vec![1; 17], vec![17]);
        let id = gateway
            .call(addr, &SUBMIT_JOB, job, CallOpts::default())
            .unwrap();
        assert_eq!(service.poll(), 1);
        let Some(Incoming::Reply { call, result }) = gateway.poll() else {
            panic!("missing submission reply")
        };
        assert_eq!(call, id);
        assert!(result.unwrap().take(&SUBMIT_JOB).unwrap().accepted);
        let Some(Incoming::Message(msg)) = node.poll() else {
            panic!("missing prefill dispatch")
        };
        assert_eq!(msg.take(&RUN_PREFILL).unwrap().job.req_id, ReqId(2));
    }
}
