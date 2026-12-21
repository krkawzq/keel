//! Node events are acknowledgments of a particular execution, never of a bare request ID.
use super::*;

fn map_seal_reject(reject: keel_pages::SealReject) -> SealRejectReason {
    match reject {
        keel_pages::SealReject::UnknownLease => SealRejectReason::UnknownLease,
        keel_pages::SealReject::Broken => SealRejectReason::Broken,
        keel_pages::SealReject::Gap => SealRejectReason::Gap,
        keel_pages::SealReject::PredecessorMismatch => SealRejectReason::PredecessorMismatch,
        keel_pages::SealReject::ReplayConflict => SealRejectReason::ReplayConflict,
        keel_pages::SealReject::NoEntry => SealRejectReason::NoEntry,
        keel_pages::SealReject::CanonicalConflict => SealRejectReason::CanonicalConflict,
        keel_pages::SealReject::ChainMismatch => SealRejectReason::ChainMismatch,
        keel_pages::SealReject::InvalidSlot => SealRejectReason::InvalidSlot,
    }
}

impl SealProgressMsg {
    pub(super) fn unknown(msg: &SealRangeMsg) -> Self {
        Self {
            req_id: msg.req_id,
            lease: msg.lease,
            epoch: msg.epoch,
            sealed_depth: 0,
            sealed_key: None,
            sealed_incarnation: 0,
            rejected: Some((msg.start_depth, SealRejectReason::UnknownLease)),
        }
    }
}

impl<P: RouterPolicy> Router<P> {
    /// Ask P to relinquish an uncommitted push. The reservation remains
    /// live until P acknowledges and D retires its independent prefix work.
    pub(super) fn release_decode_target(&mut self, replica: ReplicaId, id: ReqId) {
        let Some(RequestState::Prefill(p)) = self.active.get(&id) else {
            return;
        };
        let Some(b) = &p.binding else { return };
        if !p.can_release_for_role()
            || (p.p.replica == replica && !self.can_redirect_producer(replica, p))
            || (p.p.replica != replica && b.d.as_ref().is_none_or(|d| d.replica != replica))
        {
            return;
        }
        // Keep the original grant if pulling elsewhere would strand
        // this prompt. A compatible alternative may be temporarily full.
        let Some(src) = self.cluster.replica(p.p.replica) else {
            return;
        };
        if !self
            .cluster
            .decode_replicas_in_tier(&p.job.tier)
            .any(|alt| {
                alt.id != replica
                    && alt.id != src.id
                    && alt.is_transfer_available()
                    && self.decode_capacity(alt) > 0
                    && p.job.compatible(alt)
                    && self.eligible(&p.job, alt)
                    && self.prompt_fits(alt, &p.job)
                    && self.execution_edge(src, alt)
            })
        {
            return;
        }
        let decode_lease = b.lease;
        let Some(RequestState::Prefill(p)) = self.active.get_mut(&id) else {
            return;
        };
        p.release_requested = true;
        self.actions.push(RouterAction::ReleaseDecodeTarget {
            node_id: p.p.node,
            cmd: crate::wire::ReleaseDecodeTarget {
                req_id: id,
                prefill_lease: p.p.lease,
                decode_lease,
            },
        });
    }

    pub(super) fn release_pending(&self, msg: crate::wire::ReleaseDecodeTarget) -> Option<NodeId> {
        let p = match self.active.get(&msg.req_id)? {
            RequestState::Prefill(p) => p,
            RequestState::Cancelling(Fence::Push {
                p,
                d,
                release: resources::PushRelease::Requested,
                ..
            }) if p.lease == msg.prefill_lease && d.lease == msg.decode_lease => {
                return Some(p.node);
            }
            _ => return None,
        };
        let b = p.binding.as_ref()?;
        (p.release_requested
            && p.p.lease == msg.prefill_lease
            && b.lease == msg.decode_lease
            && b.uncommitted()
            && b.finish
                .as_ref()
                .is_none_or(|f| f.error.is_some() && f.outputs == 0))
        .then_some(p.p.node)
    }

    /// P has irrevocably switched to pull for this attempt. D may still be
    /// loading prefix pages. Keep its lease and request identity fenced.
    pub fn on_decode_target_released(&mut self, msg: crate::wire::ReleaseDecodeTarget) {
        if self.release_pending(msg).is_none()
            || self.acknowledge(
                msg.req_id,
                Ack::Released(msg.prefill_lease, msg.decode_lease),
            )
        {
            return;
        }
        let id = msg.req_id;
        let Some(RequestState::Prefill(p)) = self.active.get_mut(&id) else {
            return;
        };
        let b = p.binding.take().expect("checked binding");
        let d = b.d.expect("checked reservation");
        self.bound_decode_leases.remove(&b.lease);
        self.io_fences.pushed(b.lease);
        if obs::enabled() {
            obs::Event::new("router", "router.decode_target_released")
                .req(id.0)
                .num("replica", d.replica.0.into())
                .num("prefill_lease", msg.prefill_lease.0)
                .num("decode_lease", b.lease.0)
                .emit();
        }
        if b.preparation_cancelled || b.finish.is_some() {
            d.release(self, false);
            self.wake_evacuation(id);
        } else {
            self.retire_attempt(id, d);
        }
    }

    pub fn on_prefill_lead_trigger(&mut self, msg: PrefillLeadTriggerMsg) {
        self.receive_lead(msg, 0);
    }

    pub(super) fn receive_lead(&mut self, msg: PrefillLeadTriggerMsg, queued: usize) {
        self.sample_resource_policy(Instant::now());
        if !self.prefill_queue.waits.contains(msg.req_id)
            && let Some(RequestState::Prefill(state)) = self.active.get_mut(&msg.req_id)
            && !state.release_requested
            && state.p.replica == msg.replica_id
            && state.p.lease == msg.prefill_lease
        {
            if state.binding.is_none()
                && (queued > 0
                    || (self.workspace.collecting
                        && !self.pending_lead_binds.is_empty()
                        && (self.pending_lead_binds.contains(&msg.req_id)
                            || std::mem::replace(&mut self.workspace.eager_lead_used, true))))
            {
                // A queued completion or cancellation supersedes speculative
                // work. Coalesce progress without moving the first tail on
                // every report: later traffic must not starve a live producer.
                let after_receive = state
                    .pending_lead
                    .filter(|t| {
                        t.after_receive != 0 && self.pending_lead_binds.contains(&msg.req_id)
                    })
                    .map_or(self.received_events + queued as u64, |t| t.after_receive);
                self.lead_tail = self.lead_tail.max(after_receive);
                state.pending_lead = Some(request::PendingLeadTrigger {
                    after_receive,
                    computed_tokens: msg.computed_tokens,
                    remaining_tokens: msg.remaining_tokens,
                    ready_full_pages: msg.ready_full_pages,
                    remaining_steps_est: msg.remaining_steps_est,
                });
                self.pending_lead_binds.insert(msg.req_id);
                self.lead_changed |= self.lead_cursor.is_some();
                return;
            }
            self.try_lead_bind_decode(
                msg.req_id,
                msg.computed_tokens,
                msg.remaining_tokens,
                msg.ready_full_pages,
                msg.remaining_steps_est,
                &mut DecodeDemand::default(),
            );
        }
    }

    /// Consume a prefill completion only if its lease (and optionally target)
    /// still belongs to this attempt. Stale retries cannot advance a new attempt.
    fn take_producer(
        &mut self,
        id: ReqId,
        lease: LeaseId,
        target: Option<LeaseId>,
    ) -> Option<Prefill> {
        if self.prefill_queue.waits.contains(id)
            || self.acknowledge(id, Ack::Producer(lease, target))
        {
            return None;
        }
        let Some(RequestState::Prefill(state)) = self.active.get(&id) else {
            return None;
        };
        if state.p.lease != lease
            || target.is_some_and(|d| state.binding.as_ref().is_none_or(|b| b.lease != d))
        {
            return None;
        }
        let Some(RequestState::Prefill(state)) = self.active.remove(&id) else {
            unreachable!()
        };
        // Handoff may retain the workspace after compute has finished.
        if let Some(rep) = self.cluster.replica_mut(state.p.replica) {
            rep.prefill_work.remove(&lease);
        }
        if let Some(binding) = &state.binding {
            self.bound_decode_leases.remove(&binding.lease);
        }
        self.pending_lead_binds.remove(&id);
        Some(state)
    }

    pub(super) fn producer_node(&self, id: ReqId) -> Option<NodeId> {
        match self.active.get(&id) {
            Some(RequestState::Prefill(p)) => Some(p.p.node),
            _ => None,
        }
    }

    pub(super) fn activated(
        &mut self,
        replica: ReplicaId,
        id: ReqId,
        transfer: keel_engine_protocol::TransferId,
        digest: [u8; 32],
    ) {
        let Some(RequestState::Prefill(p)) = self.active.get_mut(&id) else {
            return;
        };
        let Some(b) = p.binding.as_mut() else { return };
        if b.lease.0 != transfer.0 || b.d.as_ref().is_none_or(|d| d.replica != replica) {
            return;
        }
        if b.preparation_cancelled || b.activation.is_some_and(|d| d != digest) {
            // A conflicting activation requires an execution fence from D.
            b.preparation_cancelled = false;
            self.fail_binding(id, "conflicting activation manifests");
            return;
        }
        b.activation = Some(digest);
        let sent = b.producer.take();
        if sent.is_none() {
            self.bound_decode_leases.await_peer(b.lease);
        }
        // D cannot activate before its independent prefix copies have completed.
        if let Some(d) = b.d.as_mut()
            && let Some(ticket) = d.load
        {
            d.take_ticket(ticket);
            self.finish_load_ticket(ticket, true);
        }
        if let Some(sent) = sent {
            self.on_prefill_handoff_sent(sent);
        }
    }

    fn fail_binding(&mut self, id: ReqId, detail: &'static str) {
        if let Some(ingress) = self.request_ingress(id).cloned() {
            self.cancel_request(id);
            self.fail_request(
                id,
                ingress,
                ApiError::upstream("prefill_handoff_failed", detail),
            );
        }
    }

    pub(super) fn expire_handoff_receipts(&mut self, now: Instant) {
        // Bound the number of failure notifications produced in one owner tick.
        for _ in 0..64 {
            let Some((id, lease)) = self.bound_decode_leases.pop_expired(now) else {
                break;
            };
            let Some(RequestState::Prefill(p)) = self.active.get(&id) else {
                continue;
            };
            let Some(b) = p.binding.as_ref().filter(|b| b.lease == lease) else {
                continue;
            };
            if obs::enabled() {
                obs::Event::new("router", "router.handoff_receipt_timeout")
                    .req(id.0)
                    .num("prefill_lease", p.p.lease.0)
                    .num("decode_lease", lease.0)
                    .flag("producer", b.producer.is_some())
                    .flag("activation", b.activation.is_some())
                    .flag("finished", b.finish.is_some())
                    .warn()
                    .emit();
            }
            // Stop logical waiting. Outstanding DMA still needs its own fence.
            self.fail_binding(id, "handoff receipt deadline elapsed");
        }
    }

    pub fn on_prefill_handoff_sent(&mut self, mut msg: PrefillHandoffSentMsg) {
        let id = msg.req_id;
        if let Some(RequestState::Prefill(p)) = self.active.get_mut(&id)
            && p.p.lease == msg.prefill_lease
            && let Some(b) = p.binding.as_mut()
            && b.lease == msg.decode_lease
            && b.require_receipt
            && msg.ok
        {
            if b.finish.as_ref().is_some_and(|f| f.error.is_some()) {
                // A final push won the recall race. The terminal decoder
                // cannot be replaced after a possible direct commit.
                msg.ok = false;
                msg.error = Some("decoder failed during handoff".into());
                self.complete_push(msg);
                return;
            }
            if let Some(commit) = msg.relay_commit.take()
                && let Some(d) = &b.d
            {
                if !commit.ok
                    || commit.manifest(msg.prefill_lease) != msg.manifest
                    || commit.sealed_pages != msg.sealed_pages
                    || commit.decode_lease != b.lease
                    || commit.replica_id != d.replica
                    || commit.req_id != id
                {
                    msg.ok = false;
                    msg.error = Some("invalid handoff relay manifest".into());
                    self.complete_push(msg);
                    return;
                }
                if b.may_extend() {
                    self.actions.push(RouterAction::RelayHandoffCommit {
                        node_id: d.node,
                        msg: commit,
                    });
                }
            }
            if b.preparation_cancelled {
                self.complete_push(msg);
                return;
            }
            if b.activation.is_none() {
                if let Some(previous) = &b.producer {
                    if previous.manifest != msg.manifest {
                        self.fail_binding(id, "conflicting producer manifests");
                    }
                    return;
                }
                // P has physically finished even though the logical activation
                // still awaits D. Do not fence a completed write on later P loss.
                self.io_fences.pushed(msg.decode_lease);
                self.io_fences.restored(msg.prefill_lease);
                self.bound_decode_leases.await_peer(b.lease);
                b.producer = Some(msg);
                let lease = p.p.lease;
                if let Some(ticket) = p.p.load {
                    p.p.take_ticket(ticket);
                    self.finish_load_ticket(ticket, true);
                }
                self.finish_prefix_writer(lease);
                return;
            }
            if b.activation != Some(msg.manifest) {
                msg.ok = false;
                msg.error = Some("handoff manifest disagreement".into());
            }
        }
        self.complete_push(msg);
    }

    pub(super) fn seal_owner(&self, id: ReqId, lease: LeaseId) -> Option<NodeId> {
        match self.active.get(&id)? {
            RequestState::Prefill(s) if s.p.lease == lease => Some(s.p.node),
            RequestState::Prefill(s) => s
                .binding
                .as_ref()?
                .d
                .as_ref()
                .filter(|d| d.lease == lease)
                .map(|d| d.node),
            RequestState::Generation(g) if g.d.lease == lease => Some(g.d.node),
            _ => None,
        }
    }

    pub(super) fn finish_owner(&self, id: ReqId, lease: LeaseId) -> Option<NodeId> {
        if let Some(a) = self.retiring.get(&id).filter(|a| a.lease == lease) {
            return Some(a.node);
        }
        match self.active.get(&id)? {
            RequestState::Cancelling(Fence::Push { p, .. }) if p.lease == lease => Some(p.node),
            RequestState::Cancelling(
                Fence::Single(d) | Fence::Push { d, .. } | Fence::Pull { d, .. },
            ) if d.lease == lease => Some(d.node),
            _ => self.seal_owner(id, lease),
        }
    }

    fn apply_seal_range_to_lease(
        &mut self,
        node_id: NodeId,
        seal_epoch: &mut u32,
        msg: SealRangeMsg,
    ) -> SealProgressMsg {
        let valid_extent = (1..=crate::wire::MAX_SEAL_RANGE_PAGES).contains(&msg.pages.len())
            && msg
                .start_depth
                .checked_add(msg.pages.len() as u32)
                .is_some_and(|end| {
                    self.cache.lease_page_tokens(msg.lease).is_some_and(|size| {
                        size > 0 && u64::from(end) * u64::from(size) <= msg.confirmed_tokens
                    })
                });
        let reply = if msg.epoch < *seal_epoch || !valid_extent {
            let cur =
                self.cache
                    .lease_seal_progress(msg.lease)
                    .unwrap_or(keel_pages::SealProgress {
                        depth: 0,
                        key: None,
                        incarnation: 0,
                        rejected_at: None,
                    });
            SealProgressMsg {
                req_id: msg.req_id,
                lease: msg.lease,
                epoch: msg.epoch,
                sealed_depth: cur.depth,
                sealed_key: cur.key,
                sealed_incarnation: cur.incarnation,
                rejected: Some((
                    msg.start_depth,
                    if msg.epoch < *seal_epoch {
                        SealRejectReason::StaleEpoch
                    } else {
                        SealRejectReason::NoEntry
                    },
                )),
            }
        } else {
            if msg.epoch > *seal_epoch {
                *seal_epoch = msg.epoch;
            }
            let progress = self.cache.seal_range(
                msg.lease,
                msg.start_depth,
                msg.predecessor,
                msg.predecessor_incarnation,
                &msg.pages,
                true,
            );
            SealProgressMsg {
                req_id: msg.req_id,
                lease: msg.lease,
                epoch: msg.epoch,
                sealed_depth: progress.depth,
                sealed_key: progress.key,
                sealed_incarnation: progress.incarnation,
                rejected: progress
                    .rejected_at
                    .map(|(idx, r)| (idx, map_seal_reject(r))),
            }
        };
        self.accounting.observe_seal(&reply);
        if msg.epoch == *seal_epoch {
            let keys = match self.active.get(&msg.req_id) {
                Some(RequestState::Prefill(p)) if p.p.lease == msg.lease => {
                    Some(p.job.page_keys.as_slice())
                }
                _ => None,
            };
            self.cache.advance_writer(
                msg.lease,
                reply.sealed_depth,
                keys,
                reply.rejected.is_some(),
            );
            self.wake_prefix_waiters(msg.lease);
        }
        self.actions.push(RouterAction::SealProgress {
            node_id,
            msg: reply,
        });
        reply
    }

    // A terminal decoder cannot acknowledge a second cancellation. The producer
    // has also fenced its writes when its final report arrives.
    pub(super) fn finish_failed_binding(
        &mut self,
        id: ReqId,
        mut d: Allocation,
        decoder_done: bool,
    ) {
        if decoder_done {
            d.release(self, false);
        } else {
            d.cancel(self, id);
            self.wait_fence(id, Fence::Single(d));
        }
    }

    fn complete_push(&mut self, msg: PrefillHandoffSentMsg) {
        let id = msg.req_id;
        let Some(mut state) = self.take_producer(id, msg.prefill_lease, Some(msg.decode_lease))
        else {
            return;
        };
        if obs::enabled() {
            obs::Event::new("router", "router.handoff_push_receipt")
                .req(id.0)
                .trace(state.job.trace_id)
                .num("prefill_lease", msg.prefill_lease.0)
                .num("decode_lease", msg.decode_lease.0)
                .flag("ok", msg.ok)
                .emit();
        }
        self.io_fences.pushed(msg.decode_lease);
        self.io_fences.restored(msg.prefill_lease);
        let mut binding = state.binding.expect("validated target");
        let mut parked_finish = binding.finish;
        if binding.preparation_cancelled
            && let Some(d) = binding.d.take()
        {
            let (node, replica) = (d.node, d.replica);
            state.p.release(self, msg.ok);
            d.release(self, false);
            if msg.ok
                && binding.activation.is_none()
                && parked_finish.is_none()
                && binding.frontier_writes.is_empty()
                && binding.seal_ranges.is_empty()
                && binding.seals.is_empty()
            {
                self.retry_transient_prefill(
                    *state.job,
                    state.queue_wait,
                    node,
                    replica,
                    RecoveryStage::BoundPrefill,
                    ApiError::upstream("replica_unavailable", "decoder declined admission"),
                );
            } else {
                for fw in binding.frontier_writes {
                    let _ = self.cache.abort_frontier_write(
                        &fw.domain,
                        fw.reservation,
                        fw.writer_fenced,
                    );
                }
                self.emit_drop_media(id, &state.job.media_blobs);
                self.fail_request(
                    id,
                    state.job.ingress,
                    ApiError::upstream("prefill_handoff_failed", "inconsistent handoff receipts"),
                );
            }
            return;
        }
        if msg.target_import_failed()
            && binding.require_receipt
            && binding.producer.is_none()
            && binding.activation.is_none()
            && parked_finish.is_none()
            && binding.frontier_writes.is_empty()
            && binding.seal_ranges.is_empty()
            && binding.seals.is_empty()
            && let Some(mut d) = binding.d.take()
        {
            self.unmark_peer_known_regions(state.p.node, d.node);
            let (node, replica) = (d.node, d.replica);
            state.p.release(self, false);
            d.require_preparation_cancel = true;
            self.retire_attempt(id, d);
            let retried = self.retry_transient_prefill(
                *state.job,
                state.queue_wait,
                node,
                replica,
                RecoveryStage::BoundPrefill,
                ApiError::upstream("region_import_failed", "cannot import decode target"),
            );
            if !retried && let Some(d) = self.retiring.remove(&id) {
                self.wait_fence(id, Fence::Single(d));
            }
            return;
        }
        self.emit_drop_media(id, &state.job.media_blobs);
        state.p.finish_load(self, msg.ok);
        let mut promoted_generation = false;
        if msg.ok {
            self.cache.checkpoint_ready(state.p.lease);
            for (key, boundary) in msg.sealed {
                let _ = self.cache.seal(state.p.lease, key, &boundary);
            }
            let p_depth = self.cache.lease_depth(state.p.lease).unwrap_or(0);
            self.accounting.publication_depth(id, p_depth);
            let p_conflicted = self.cache.lease_conflicted(state.p.lease);
            if let Some(mut d) = binding.d {
                // Prefix ownership must be on D before publishing any appended decode pages.
                let _ = self.cache.retain_workspace(d.lease);
                let requested_end = (msg.sealed_pages as usize).min(state.job.page_keys.len());
                let end = requested_end.min(p_depth as usize);
                let start = (binding.matched as usize).min(end);
                if self
                    .cache
                    .commit_pushed_pages(state.p.lease, d.lease, start..end)
                    .is_err()
                {
                    self.finish_failed_binding(id, d, parked_finish.is_some());
                    self.fail_request(
                        id,
                        state.job.ingress,
                        ApiError::upstream("kv_commit_failed", "invalid pushed page length"),
                    );
                    state.p.release(self, false);
                    return;
                }
                let _ = self.cache.seal_verified_pushed_pages(
                    state.p.lease,
                    d.lease,
                    start..requested_end,
                    &state.job.page_keys,
                );
                if p_conflicted {
                    self.cache.mark_lease_conflicted(d.lease);
                }
                for (key, boundary) in binding.seals {
                    let _ = self.cache.seal(d.lease, key, &boundary);
                }
                // Drain queued early D `SealRange` batches before processing any parked finish.
                let d_node = d.node;
                for range in binding.seal_ranges {
                    let reply = self.apply_seal_range_to_lease(d_node, &mut d.seal_epoch, range);
                    if reply.epoch == d.seal_epoch
                        && reply.rejected.is_some()
                        && let Some(fin) = &mut parked_finish
                    {
                        fin.physical_depth = reply.sealed_depth;
                    }
                }
                let parked_frontiers = binding.frontier_writes;
                if let Some(commit) = msg.relay_commit {
                    self.actions.push(RouterAction::RelayHandoffCommit {
                        node_id: d.node,
                        msg: commit,
                    });
                }
                if parked_finish.is_none() {
                    d.activate(self);
                }
                self.active.insert(
                    id,
                    RequestState::Generation(Generation {
                        ingress: state.job.ingress,
                        media: Vec::new(),
                        d,
                        source: None,
                        push_activated: binding.activation.is_some(),
                        pending_job: None,
                        pending_finish: None,
                        frontier_writes: Vec::new(),
                    }),
                );
                self.wake_evacuation(id);
                promoted_generation = true;
                for fw in parked_frontiers {
                    self.join_frontier_write(fw);
                }
            } else {
                self.clear_request_retries(id);
            }
        } else if let Some(d) = binding.d {
            // If P failed to import D's regions or reported a missing region mapping, roll back
            // D's regions from P's known-region cache so the next request re-exports them.
            self.unmark_peer_known_regions(state.p.node, d.node);
            self.finish_failed_binding(id, d, parked_finish.is_some());
            let detail = msg
                .error
                .as_deref()
                .filter(|e| !e.is_empty())
                .unwrap_or("prefill bound handoff failed");
            self.fail_request(
                id,
                state.job.ingress,
                ApiError::upstream("prefill_handoff_failed", detail),
            );
        } else {
            self.clear_request_retries(id);
        }
        state.p.release(self, msg.ok);
        if promoted_generation && let Some(finish) = parked_finish {
            self.on_finish_lease(finish);
        }
    }

    pub fn on_prefill_done(&mut self, msg: PrefillDoneMsg) {
        self.terminal_move(msg.handoff.req_id, msg.handoff.prefill_lease);
        let mut handoff = msg.handoff;
        let id = handoff.req_id;
        if self
            .retiring
            .get(&id)
            .is_some_and(|a| a.lease == handoff.prefill_lease && !a.require_preparation_cancel)
        {
            self.retiring
                .remove(&id)
                .expect("retiring producer")
                .release(self, false);
            self.wake_evacuation(id);
            return;
        }
        if msg.error.is_some() && matches!(self.active.get(&id), Some(RequestState::Generation(_)))
        {
            self.on_finish_lease(FinishLeaseMsg {
                output_keys: Vec::new(),
                outputs: 0,
                req_id: id,
                lease: handoff.prefill_lease,
                error: msg.error.map(|e| e.message),
                physical_depth: 0,
                confirmed_tokens: 0,
            });
            return;
        }
        // An unbound completion attests the same producer fence even if
        // the standalone release receipt was delayed or lost.
        if let Some(RequestState::Prefill(p)) = self.active.get(&id)
            && p.release_requested
            && let Some(b) = &p.binding
        {
            self.on_decode_target_released(crate::wire::ReleaseDecodeTarget {
                req_id: id,
                prefill_lease: handoff.prefill_lease,
                decode_lease: b.lease,
            });
        }
        let Some(mut state) = self.take_producer(id, handoff.prefill_lease, None) else {
            return;
        };
        self.io_fences.restored(handoff.prefill_lease);
        // Link acceptance precedes the remote import. A busy response can
        // also mean that the engine could not resolve a previously sent map.
        if msg.error.as_ref().is_some_and(|e| {
            matches!(
                e.code.as_str(),
                "region_import_failed" | "replica_busy" | "kv_load_failed"
            )
        }) {
            self.node_known_regions.remove(&state.p.node);
        }
        let had_binding = state.binding.is_some();
        // A post-prefill handoff raced ahead of binding. D's queued loads
        // still have a real owner until the cancellation is acknowledged.
        if let Some(binding) = state.binding {
            self.io_fences.pushed(binding.lease);
            if let Some(d) = binding.d {
                if let Some(fin) = binding.finish {
                    // A terminal decoder cannot be replayed through the pull queue.
                    if !d.generation_recorded {
                        self.record_generation(d.replica, Some(&d.tier), fin.outputs);
                    }
                    self.end_accounting(
                        id,
                        Terminal::Completed {
                            outputs: fin.outputs,
                            keys: &fin.output_keys,
                        },
                    );
                    self.emit_drop_media(id, &state.job.media_blobs);
                    self.clear_request_retries(id);
                    d.release(self, false);
                    state.p.release(self, msg.error.is_none());
                    return;
                }
                if binding.activation.is_some() || binding.producer.is_some() {
                    // A conflicting pull report cannot authorize a second decoder
                    // after the original direct handoff may already be streaming.
                    self.finish_failed_binding(id, d, binding.preparation_cancelled);
                    self.emit_drop_media(id, &state.job.media_blobs);
                    state.p.release(self, false);
                    self.fail_request(
                        id,
                        state.job.ingress,
                        ApiError::upstream("prefill_handoff_failed", "conflicting handoff reports"),
                    );
                    return;
                }
                if binding.preparation_cancelled {
                    d.release(self, false);
                } else {
                    self.retire_attempt(id, d);
                }
            } else {
                self.clear_request_retries(id);
                self.emit_drop_media(id, &state.job.media_blobs);
                state.p.release(self, msg.error.is_none());
                return;
            }
        }
        if let Some(error) = msg.error {
            let (failed_node, failed_replica) = (state.p.node, state.p.replica);
            state.p.release(self, false);
            if !had_binding && failure::is_retryable_prefill_error(&error) {
                self.retry_transient_prefill(
                    *state.job,
                    state.queue_wait,
                    failed_node,
                    failed_replica,
                    RecoveryStage::Prefill,
                    error,
                );
                return;
            }
            self.emit_drop_media(id, &state.job.media_blobs);
            self.fail_request(id, state.job.ingress, error);
            return;
        }
        state.p.finish_load(self, true);
        self.cache.checkpoint_ready(state.p.lease);
        state.p.retire(self);
        for (key, boundary) in msg.sealed {
            let _ = self.cache.seal(state.p.lease, key, &boundary);
        }
        let actual_p_depth = self.cache.lease_depth(state.p.lease).unwrap_or(0);
        self.accounting.publication_depth(id, actual_p_depth);
        handoff.sealed_pages = handoff.sealed_pages.min(actual_p_depth);
        handoff.prefill_node = state.p.node;
        handoff.prefill_replica = state.p.replica;
        handoff.prompt_usage = state.usage;
        if had_binding {
            obs::count("router_pull_after_reservation_total", 1);
        }
        self.decode_changed |= !self.decode_sweep.is_empty();
        // Preserve compressed media for a possible retry until the decode placement is committed.
        let limit = self.wait_limit(&state.job, state.queue_wait);
        let enqueued_at = Instant::now();
        if obs::progress(id.0) {
            obs::Event::new("router", "router.decode_queued")
                .req(id.0)
                .trace(state.job.trace_id)
                .label("stage", "decode_queue")
                .num("prefill_lease", handoff.prefill_lease.0)
                .num("sealed_pages", handoff.sealed_pages.into())
                .emit();
        }
        self.decode_queue.push(DecodeQueueEntry {
            job: *state.job,
            handoff,
            location: HandoffLocation::OnPrefillGpu,
            offload_ticket: None,
            staging_grant: None,
            pin: None,
            enqueued_at,
        });
        self.decode_queue
            .waits
            .enter(id, enqueued_at, state.queue_wait, limit);
        self.note_queued_work(id, state.queue_wait);
    }

    pub fn on_kv_loaded(&mut self, msg: KvLoadedMsg) {
        let id = msg.req_id;
        if let Some(transfer) = msg.handoff {
            let valid = match self.active.get(&id) {
                Some(RequestState::Generation(g)) => {
                    g.source.is_some() && g.d.lease.0 == transfer.0
                }
                Some(RequestState::Cancelling(Fence::Pull { d, .. })) => d.lease.0 == transfer.0,
                _ => false,
            };
            if !valid {
                return;
            }
        }
        if let Some(t) = msg.ticket {
            if self.io_fences.retire_late_load(t) {
                let _ = self.cache.finish_load(t, false);
                return;
            }
            if let Some(d) = self.retiring.get_mut(&id)
                && d.take_ticket(t)
            {
                self.finish_load_ticket(t, false);
                return;
            }
            let Some(state) = self.active.get_mut(&id) else {
                return;
            };
            if !state.take_ticket(t) {
                return;
            }
            if !msg.ok
                && let Some(node) = self.io_fences.load_executor(t)
            {
                self.node_known_regions.remove(&node);
            }
            let success = msg.ok && !matches!(state, RequestState::Cancelling(_));
            if obs::enabled() {
                obs::Event::new("router", "router.kv_load_receipt")
                    .req(id.0)
                    .num("ticket", t.0)
                    .flag("ok", msg.ok)
                    .detail()
                    .emit();
            }
            self.finish_load_ticket(t, success);
            if success {
                self.wake_evacuation(id);
            }
        }
        if msg.handoff.is_none() || self.acknowledge(id, Ack::Pulled) {
            return;
        }
        if !matches!(self.active.get(&id),Some(RequestState::Generation(g)) if g.source.is_some()) {
            return;
        }
        let Some(RequestState::Generation(mut g)) = self.active.remove(&id) else {
            unreachable!()
        };
        if obs::progress(id.0) || !msg.ok {
            let event = obs::Event::new("router", "router.handoff_pull_receipt")
                .req(id.0)
                .num("lease", g.d.lease.0)
                .flag("ok", msg.ok);
            if msg.ok {
                event.label("stage", "decode")
            } else {
                event.warn()
            }
            .emit();
        }
        g.d.finish_load(self, msg.ok);
        self.io_fences.pulled(g.d.lease);
        g.source.take().expect("in-flight handoff").release(self);
        if msg.ok {
            g.d.activate(self);
            self.active.insert(id, RequestState::Generation(g));
            self.wake_evacuation(id);
        } else {
            // A handoff pull may have no separate prefix-load ticket.
            self.node_known_regions.remove(&g.d.node);
            g.d.release(self, false);
            let detail = msg
                .error
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or("decode replica failed to load KV/handoff state");
            self.fail_request(
                id,
                g.ingress,
                ApiError::upstream("kv_transfer_failed", detail),
            );
        }
    }

    /// Releases Decode's `Coverage::Handoff` private slot once `SlotOp::LoadState` finishes on D.
    pub fn on_handoff_state_loaded(&mut self, msg: HandoffStateLoadedMsg) {
        let decoder = match self.active.get(&msg.req_id) {
            Some(RequestState::Prefill(p)) => p.binding.as_ref().and_then(|b| b.d.as_ref()),
            Some(RequestState::Generation(g)) => Some(&g.d),
            _ => None,
        };
        if decoder.is_some_and(|d| d.lease == msg.lease)
            && self.cache.release_handoff_slots(msg.lease).unwrap_or(0) > 0
        {
            self.decode_changed |= !self.decode_queue.is_empty();
            self.refresh_replica_free_kv_slots();
        }
    }

    pub fn on_seal_pages(&mut self, msg: SealPagesMsg) {
        if let Some(&id) = self.bound_decode_leases.get(&msg.lease) {
            if let Some(RequestState::Prefill(s)) = self.active.get_mut(&id)
                && let Some(b) = &mut s.binding
                && b.lease == msg.lease
            {
                b.seals.extend(msg.pages);
                return;
            }
            self.bound_decode_leases.remove(&msg.lease);
        }
        for (key, boundary) in msg.pages {
            let _ = self.cache.seal(msg.lease, key, &boundary);
        }
        self.wake_prefix_waiters(msg.lease);
    }

    /// Processes a bounded, idempotent physical seal range from a Node Master.
    ///
    /// Early-bound decode ranges arriving before P's handoff commit are parked under
    /// the binding and drained before any parked finish. Returns `None` while parked,
    /// or `Some(progress)` once applied and emitted as `RouterAction::SealProgress`.
    pub fn on_seal_range(&mut self, msg: SealRangeMsg) -> Option<SealProgressMsg> {
        if let Some(RequestState::Prefill(s)) = self.active.get_mut(&msg.req_id)
            && let Some(b) = &mut s.binding
            && b.lease == msg.lease
            && b.d.is_some()
        {
            if b.seal_ranges.last() != Some(&msg) {
                b.seal_ranges.push(msg);
            }
            return None;
        }
        let req_id = msg.req_id;
        let lease = msg.lease;
        let owner = match self.active.get(&req_id) {
            Some(RequestState::Prefill(s)) if s.p.lease == lease => {
                Some((s.p.node, s.p.seal_epoch, false))
            }
            Some(RequestState::Generation(g)) if g.d.lease == lease => {
                Some((g.d.node, g.d.seal_epoch, true))
            }
            _ => None,
        };
        let Some((node_id, mut seal_epoch, is_gen)) = owner else {
            return Some(SealProgressMsg::unknown(&msg));
        };
        let reply = self.apply_seal_range_to_lease(node_id, &mut seal_epoch, msg);
        let mut ready_finish = None;
        let mut drained_frontiers = Vec::new();
        if let Some(state) = self.active.get_mut(&req_id) {
            match state {
                RequestState::Prefill(s) if !is_gen && s.p.lease == lease => {
                    s.p.seal_epoch = seal_epoch;
                }
                RequestState::Generation(g) if is_gen && g.d.lease == lease => {
                    g.d.seal_epoch = seal_epoch;
                    let conflicted = self.cache.lease_conflicted(lease);
                    if reply.epoch == seal_epoch && !g.frontier_writes.is_empty() {
                        let mut keep = Vec::new();
                        for fw in g.frontier_writes.drain(..) {
                            if reply.sealed_depth >= fw.required_sealed_depth
                                || reply.rejected.is_some()
                                || conflicted
                            {
                                drained_frontiers.push(fw);
                            } else {
                                keep.push(fw);
                            }
                        }
                        g.frontier_writes = keep;
                    }
                    if let Some((fin, _)) = g.pending_finish.as_ref()
                        && reply.epoch == seal_epoch
                        && (reply.sealed_depth >= fin.physical_depth
                            || reply.rejected.is_some()
                            || conflicted)
                    {
                        ready_finish = g.pending_finish.take().map(|(mut fin, _)| {
                            fin.physical_depth = reply.sealed_depth;
                            *fin
                        });
                    }
                }
                _ => {}
            }
        }
        for fw in drained_frontiers {
            self.settle_frontier_written(fw);
        }
        if let Some(fin) = ready_finish {
            self.on_finish_lease(fin);
        }
        Some(reply)
    }

    /// Reserves a host Frontier Group slot for an optional prompt or generation
    /// frontier capture (`RESERVE_FRONTIER`). Never blocks admission or mandatory P/D.
    pub fn on_reserve_frontier(
        &mut self,
        requesting_node: NodeId,
        req: ReserveFrontierWireReq,
    ) -> ReserveFrontierWireReply {
        let detached = self.detached_scope(req.req_id, req.lease);
        let Some(scope) = detached
            .or_else(|| self.checkpoint_scopes.get(&req.req_id).copied())
            .filter(|_| {
                (self.seal_owner(req.req_id, req.lease) == Some(requesting_node)
                    || (detached.is_some()
                        && req.point == keel_pages::FrontierPoint::Prompt
                        && !req.need_src_state_slot
                        && self.capture_owner(req.req_id, req.lease) == Some(requesting_node)))
                    && self
                        .cache
                        .can_reserve_capture(req.lease, &req.domain, req.point)
                    && req.position != 0
                    && (!req.need_src_state_slot || req.point == keel_pages::FrontierPoint::Output)
            })
        else {
            return ReserveFrontierWireReply {
                outcome: ReserveFrontierWireOutcome::Rejected(
                    "inactive or duplicate frontier grant".into(),
                ),
            };
        };
        let f_req = keel_pages::ReserveFrontierReq {
            point: req.point,
            scope,
            format: req.format,
            tp_layout: req.tp_layout,
            position: req.position,
            epoch: req.epoch,
            preferred_tier: req.preferred_tier,
            preferred_node: Some(keel_pages::FrontierNodeId(requesting_node.0)),
            allow_host_pool_fallback: req.allow_host_pool_fallback,
        };
        match self.cache.reserve_frontier(&req.domain, f_req) {
            Ok((
                keel_pages::ReserveFrontierOutcome::Reserved(reservation),
                Some((dst_node, group_bytes, dst_regions)),
            )) => {
                let src_state_slots = if req.need_src_state_slot {
                    match self
                        .cache
                        .alloc_frontier_src_state_slots(&req.domain, req.lease)
                    {
                        Some(slots) => slots,
                        None => {
                            let _ = self
                                .cache
                                .abort_frontier_write(&req.domain, reservation, true);
                            return ReserveFrontierWireReply {
                                outcome: ReserveFrontierWireOutcome::Skipped(
                                    keel_pages::SkipReason::CapacityExhausted,
                                ),
                            };
                        }
                    }
                } else {
                    Vec::new()
                };
                let (region_exports, peer_addrs) = self.collect_missing_region_exports(
                    requesting_node,
                    dst_regions.iter().map(|&(_, r)| r),
                );
                // A timed-out RPC may discard the entire reply, including
                // descriptors. The dispatch path tracks confirmed imports.
                self.unmark_known_regions(requesting_node, &region_exports);
                if !self.cache.track_capture(req.lease, reservation) {
                    let _ = self
                        .cache
                        .abort_frontier_write(&req.domain, reservation, true);
                    return ReserveFrontierWireReply {
                        outcome: ReserveFrontierWireOutcome::Rejected(
                            "inactive frontier lease".into(),
                        ),
                    };
                }
                if requesting_node != dst_node {
                    self.io_fences
                        .track_frontier(req.lease, requesting_node, req.req_id);
                }
                let peer_addr = peer_addrs
                    .into_iter()
                    .find(|&(n, _)| n == dst_node)
                    .map(|(_, addr)| addr);
                ReserveFrontierWireReply {
                    outcome: ReserveFrontierWireOutcome::Reserved(Box::new(
                        ReservedFrontierTarget {
                            scope,
                            reservation,
                            group_bytes,
                            dst_node,
                            dst_regions,
                            region_exports,
                            peer_addr,
                            src_state_slots,
                        },
                    )),
                }
            }
            Ok((keel_pages::ReserveFrontierOutcome::Reserved(reservation), None)) => {
                let _ = self
                    .cache
                    .abort_frontier_write(&req.domain, reservation, true);
                ReserveFrontierWireReply {
                    outcome: ReserveFrontierWireOutcome::Skipped(
                        keel_pages::SkipReason::NoPoolAvailable,
                    ),
                }
            }
            Ok((keel_pages::ReserveFrontierOutcome::Skipped(reason), _)) => {
                ReserveFrontierWireReply {
                    outcome: ReserveFrontierWireOutcome::Skipped(reason),
                }
            }
            Err(err) => ReserveFrontierWireReply {
                outcome: ReserveFrontierWireOutcome::Rejected(err.to_string()),
            },
        }
    }

    /// Processes a `FRONTIER_WRITTEN` notification, joining with confirmed physical
    /// seal progress before making the group searchable.
    pub fn on_frontier_written(&mut self, msg: FrontierWrittenMsg) {
        if !msg.writer_fenced
            || self.capture_owner(msg.req_id, msg.lease).is_none()
            || !self
                .cache
                .receive_capture(msg.lease, &msg.domain, msg.reservation)
        {
            return;
        }
        if msg.aborted
            || (self.seal_owner(msg.req_id, msg.lease).is_none()
                && self.detached_scope(msg.req_id, msg.lease).is_none())
        {
            let _ =
                self.cache
                    .abort_frontier_write(&msg.domain, msg.reservation, msg.writer_fenced);
            return;
        }
        // Early-bound decode frontier writes park under the binding until P's handoff & seals settle.
        if let Some(RequestState::Prefill(s)) = self.active.get_mut(&msg.req_id)
            && let Some(b) = &mut s.binding
            && b.lease == msg.lease
            && b.d.is_some()
        {
            b.frontier_writes.push(msg);
            return;
        }
        self.join_frontier_write(msg);
    }

    // A parked report has already consumed its one fenced reservation receipt.
    fn join_frontier_write(&mut self, msg: FrontierWrittenMsg) {
        let cur_depth = self.cache.lease_depth(msg.lease).unwrap_or(0);
        let conflicted = self.cache.lease_conflicted(msg.lease);
        if !conflicted
            && cur_depth < msg.required_sealed_depth
            && let Some(RequestState::Generation(g)) = self.active.get_mut(&msg.req_id)
            && g.d.lease == msg.lease
        {
            g.frontier_writes.push(msg);
            return;
        }
        self.settle_frontier_written(msg);
    }

    fn settle_frontier_written(&mut self, msg: FrontierWrittenMsg) {
        if msg.aborted {
            let _ =
                self.cache
                    .abort_frontier_write(&msg.domain, msg.reservation, msg.writer_fenced);
            return;
        }
        let Some(commit) = msg.commit else {
            let _ =
                self.cache
                    .abort_frontier_write(&msg.domain, msg.reservation, msg.writer_fenced);
            return;
        };
        if self
            .cache
            .commit_frontier(
                &msg.domain,
                Some(msg.lease),
                msg.reservation,
                commit,
                msg.required_sealed_depth,
            )
            .is_err()
        {
            let _ =
                self.cache
                    .abort_frontier_write(&msg.domain, msg.reservation, msg.writer_fenced);
        } else if let Some(batch) =
            self.cache
                .spill_frontier(&msg.domain, msg.reservation.alloc.pool, &self.cluster)
        {
            let (region_exports, peer_addrs) =
                self.collect_missing_exports(batch.exec_node, &batch.copies);
            self.actions.push(RouterAction::ReclaimMove {
                node_id: batch.exec_node,
                cmd: ReclaimMoveCmd {
                    ticket: batch.ticket,
                    copies: batch.copies,
                    region_exports,
                    peer_addrs,
                },
            });
        }
    }

    /// Processes a `FRONTIER_READ_DONE` report from a prefill/hybrid node, unpinning
    /// the host frontier group (and any sealed-page fork pin) and recording executed
    /// hits only on success.
    pub fn on_frontier_read_done(&mut self, msg: FrontierReadDoneMsg) {
        if self.finish_owner(msg.req_id, msg.lease).is_none() {
            return;
        }
        if self
            .cache
            .complete_frontier_read(msg.lease, msg.ok, msg.payload_bytes)
            && obs::enabled()
        {
            obs::Event::new("router", "router.frontier_read")
                .req(msg.req_id.0)
                .num("lease", msg.lease.0)
                .flag("frontier_hit", msg.ok)
                .num("payload_bytes", msg.payload_bytes)
                .emit();
        }
    }

    pub(super) fn preparation_owner(&self, id: ReqId, lease: LeaseId) -> Option<NodeId> {
        if let Some(d) = self.retiring.get(&id).filter(|d| d.lease == lease) {
            return Some(d.node);
        }
        match self.active.get(&id)? {
            RequestState::Prefill(p) => p
                .binding
                .as_ref()
                .filter(|b| b.require_receipt && b.lease == lease)
                .and_then(|b| b.d.as_ref())
                .map(|d| d.node),
            RequestState::Cancelling(Fence::Single(d) | Fence::Push { d, .. })
                if d.lease == lease =>
            {
                Some(d.node)
            }
            _ => None,
        }
    }

    /// The decoder confirms it cancelled a preparation before execution.
    pub fn on_preparation_cancelled(&mut self, id: ReqId, lease: LeaseId) {
        if let Some(RequestState::Prefill(p)) = self.active.get_mut(&id)
            && let Some(b) = p.binding.as_mut()
            && b.require_receipt
            && b.lease == lease
            && b.d.is_some()
        {
            if b.activation.is_some()
                || b.finish.is_some()
                || b.preparation_cancelled
                || !b.frontier_writes.is_empty()
                || !b.seal_ranges.is_empty()
                || !b.seals.is_empty()
            {
                return;
            }
            b.preparation_cancelled = true;
            if let Some(sent) = b.producer.take() {
                self.complete_push(sent);
            } else {
                self.bound_decode_leases.await_peer(lease);
            }
            return;
        }
        if self.retiring.get(&id).is_some_and(|d| d.lease == lease) {
            self.retiring
                .remove(&id)
                .expect("retiring decoder")
                .release(self, false);
            self.wake_evacuation(id);
        } else {
            self.acknowledge(id, Ack::Lease(lease));
        }
    }

    pub(super) fn expire_seal_finishes(&mut self, now: Instant) {
        if self.next_seal_expiry.is_none_or(|at| at > now) {
            return;
        }
        self.next_seal_expiry = None;
        let mut expired = Vec::new();
        for state in self.active.values_mut() {
            if let RequestState::Generation(g) = state
                && let Some((_, at)) = &g.pending_finish
            {
                if *at <= now {
                    let (mut finish, _) = g.pending_finish.take().unwrap();
                    finish.physical_depth = self.cache.lease_depth(finish.lease).unwrap_or(0);
                    expired.push(*finish);
                } else {
                    self.next_seal_expiry = Some(self.next_seal_expiry.map_or(*at, |d| d.min(*at)));
                }
            }
        }
        for finish in expired {
            if obs::enabled() {
                obs::Event::new("router", "router.seal_timeout")
                    .req(finish.req_id.0)
                    .num("lease", finish.lease.0)
                    .warn()
                    .emit();
            }
            self.on_finish_lease(finish);
        }
    }

    pub fn on_finish_lease(&mut self, msg: FinishLeaseMsg) {
        let id = msg.req_id;
        // A parked producer can consume the decoder finish inside complete_push.
        // Resolve ownership before any terminal path removes that binding.
        if let Some(err) = msg.error.as_deref()
            && (err.contains("import remote regions failed")
                || err.contains("import decode target regions failed")
                || err.contains("no mapping for cache region"))
            && let Some(node) = self.finish_owner(id, msg.lease)
        {
            self.node_known_regions.remove(&node);
        }
        self.terminal_move(id, msg.lease);
        if self.retiring.get(&id).is_some_and(|d| d.lease == msg.lease) {
            let d = self.retiring.remove(&id).expect("retiring allocation");
            // A direct commit can arrive on D before P's final report reaches
            // the master. Any ordinary terminal result precludes replay.
            if d.require_preparation_cancel && self.prefill_queue.get(id).is_some() {
                if let Some(err) = msg.error {
                    self.fail_queued(id, ApiError::upstream("decode_failed", err));
                } else {
                    self.prefill_queue.waits.leave(id);
                    let job = self.pop_prefill(id).expect("queued retry").job;
                    self.emit_drop_media(id, &job.media_blobs);
                    self.clear_request_retries(id);
                    self.record_generation(d.replica, Some(&d.tier), msg.outputs);
                    self.end_accounting(
                        id,
                        Terminal::Completed {
                            outputs: msg.outputs,
                            keys: &msg.output_keys,
                        },
                    );
                }
            }
            d.release(self, false);
            self.wake_evacuation(id);
            return;
        }
        if self.prefill_queue.waits.contains(id)
            || self.acknowledge(id, Ack::Lease(msg.lease))
            || !self
                .active
                .get(&id)
                .is_some_and(|s| s.owns_lease(msg.lease))
        {
            return;
        }
        if matches!(
            self.active.get(&id),
            Some(RequestState::Prefill(p)) if p.binding.as_ref().is_some_and(|b| b.lease == msg.lease)
        ) {
            if msg.error.is_some()
                && msg.outputs == 0
                && let Some(RequestState::Prefill(p)) = self.active.get_mut(&id)
                && p.release_requested
                && let Some(b) = p.binding.as_mut()
                && b.uncommitted()
                && b.finish
                    .as_ref()
                    .is_none_or(|f| f.error.is_some() && f.outputs == 0)
            {
                // A preparation error alone cannot prove P never committed.
                // Wait for an explicit producer fence or its final report.
                if b.finish.is_none() {
                    self.bound_decode_leases.await_peer(b.lease);
                    b.finish = Some(msg);
                }
                return;
            }
            if msg.error.is_none() {
                // Buffer early D completion until P's seals, direct commit, and any
                // parked D `SealRange` batches are resolved, while retiring the live
                // sequence slot charge immediately so cache ownership is decoupled from
                // engine slot ownership.
                let (taken_d, outputs, require_receipt) = if let Some(RequestState::Prefill(p)) =
                    self.active.get_mut(&id)
                    && let Some(b) = p.binding.as_mut()
                {
                    let outputs = msg.outputs;
                    let req_rcpt = b.require_receipt;
                    if b.finish.is_none() {
                        self.bound_decode_leases.await_peer(b.lease);
                        b.finish = Some(msg);
                    }
                    (b.d.take(), outputs, req_rcpt)
                } else {
                    (None, 0, true)
                };
                if let Some(mut d) = taken_d {
                    if !require_receipt && !d.generation_recorded {
                        self.record_generation(d.replica, Some(&d.tier), outputs);
                        d.generation_recorded = true;
                    }
                    d.retire(self);
                    self.decode_changed |= !self.decode_queue.is_empty();
                    if let Some(RequestState::Prefill(p)) = self.active.get_mut(&id)
                        && let Some(b) = p.binding.as_mut()
                    {
                        b.d = Some(d);
                    }
                }
                return;
            }
            if let Some(RequestState::Prefill(p)) = self.active.get_mut(&id)
                && let Some(b) = p.binding.as_mut()
                && b.require_receipt
                && let Some(mut sent) = b.producer.take()
            {
                sent.ok = false;
                sent.error = msg.error.clone();
                b.finish = Some(msg);
                self.complete_push(sent);
                return;
            }
        }
        if msg.error.is_none()
            && msg.physical_depth > 0
            && matches!(self.active.get(&id), Some(RequestState::Generation(g)) if g.d.lease == msg.lease && g.source.is_none())
        {
            let cur_depth = self.cache.lease_depth(msg.lease).unwrap_or(0);
            let settled = cur_depth >= msg.physical_depth || self.cache.lease_conflicted(msg.lease);
            if !settled {
                let mut g = match self.active.remove(&id) {
                    Some(RequestState::Generation(g)) => g,
                    _ => unreachable!(),
                };
                if g.pending_finish.is_none() {
                    g.d.retire(self);
                    self.decode_changed |= !self.decode_queue.is_empty();
                    // The terminal receipt fences execution. Only optional cache
                    // publication may still arrive, so bound its reorder window.
                    let at = Instant::now() + Duration::from_secs(30);
                    if obs::enabled() {
                        obs::Event::new("router", "router.seal_pending")
                            .req(id.0)
                            .num("lease", msg.lease.0)
                            .num("expected_depth", msg.physical_depth.into())
                            .num("current_depth", cur_depth.into())
                            .detail()
                            .emit();
                    }
                    self.next_seal_expiry = Some(self.next_seal_expiry.map_or(at, |d| d.min(at)));
                    g.pending_finish = Some((Box::new(msg), at));
                }
                self.active.insert(id, RequestState::Generation(g));
                return;
            }
        }
        // A bound decoder can finish before its producer acknowledges the
        // handoff. Settle on the validated decode lease in either order.
        let success = msg.error.is_none()
            && match self.active.get(&id) {
                Some(RequestState::Generation(g)) => g.d.lease == msg.lease && g.source.is_none(),
                Some(RequestState::Prefill(p)) => p.p.lease != msg.lease,
                _ => false,
            };
        let terminal = if success {
            Terminal::Completed {
                outputs: msg.outputs,
                keys: &msg.output_keys,
            }
        } else {
            Terminal::Failed
        };
        if let Some(depth) = self.cache.lease_depth(msg.lease) {
            self.accounting.publication_depth(id, depth);
        }
        self.end_accounting(id, terminal);
        match self.active.remove(&id).expect("validated request") {
            RequestState::Generation(mut g) => {
                // Settle any parked frontier writes before releasing the lease.
                for fw in g.frontier_writes.drain(..) {
                    if msg.error.is_none() && g.source.is_none() {
                        self.settle_frontier_written(fw);
                    } else {
                        let _ = self.cache.abort_frontier_write(
                            &fw.domain,
                            fw.reservation,
                            fw.writer_fenced,
                        );
                    }
                }
                self.emit_drop_media(id, &g.media);
                if msg.error.is_none() && g.source.is_none() && !g.d.generation_recorded {
                    self.record_generation(g.d.replica, Some(&g.d.tier), msg.outputs);
                }
                g.d.release(self, msg.error.is_none() && g.source.is_none());
                if let Some(source) = g.source {
                    source.release(self);
                }
                self.clear_request_retries(id);
                if let Some(error) = msg.error {
                    self.fail_request(id, g.ingress, ApiError::upstream("decode_failed", error));
                }
            }
            RequestState::Prefill(mut s) if s.p.lease == msg.lease => {
                s.p.release(self, false);
                let completed = s
                    .binding
                    .as_ref()
                    .is_some_and(|binding| binding.d.is_none());
                if let Some(b) = s.binding.take()
                    && let Some(d) = b.d
                {
                    self.bound_decode_leases.remove(&d.lease);
                    self.io_fences.pushed(d.lease);
                    self.finish_failed_binding(
                        id,
                        d,
                        b.finish.is_some() || b.preparation_cancelled,
                    );
                }
                self.emit_drop_media(id, &s.job.media_blobs);
                self.clear_request_retries(id);
                if !completed && let Some(error) = msg.error {
                    self.fail_request(
                        id,
                        s.job.ingress,
                        ApiError::upstream("prefill_failed", error),
                    );
                }
            }
            RequestState::Prefill(mut s) => {
                let mut d = s
                    .binding
                    .as_mut()
                    .and_then(|b| b.d.take())
                    .expect("validated decode lease");
                self.bound_decode_leases.remove(&d.lease);
                if let Some(error) = msg.error {
                    d.finish_load(self, false);
                    d.retire(self);
                    s.p.cancel(self, id);
                    self.emit_drop_media(id, &s.job.media_blobs);
                    self.fail_request(
                        id,
                        s.job.ingress,
                        ApiError::upstream("decode_failed", error),
                    );
                    self.wait_fence(
                        id,
                        Fence::Push {
                            p: s.p,
                            d,
                            decode_done: true,
                            release: resources::PushRelease::Bound,
                        },
                    );
                } else {
                    // A clean completion requires direct HANDOFF_COMMIT, hence all P writes have drained.
                    self.record_generation(d.replica, Some(&d.tier), msg.outputs);
                    d.release(self, true);
                    self.active.insert(id, RequestState::Prefill(s));
                }
            }
            RequestState::Cancelling(_) => unreachable!(),
        }
    }
}
