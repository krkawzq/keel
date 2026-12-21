use super::*;
use crate::wire::VisionResult;

/// A placement is independent from a KV allocation. Text and cached inputs
/// become admissible immediately. Pending encodes pin only the replica choice.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(super) struct Placement {
    pub(super) node: NodeId,
    pub(super) replica: ReplicaId,
    pub(super) ready: bool,
    pub(super) local: bool,
    pub(super) skip_vision: bool,
    generation: u64,
    pub(super) attempt: u64,
}

pub(super) enum PlacementDecision {
    Wait,
    Prepare(Placement),
    Admit(Placement),
}

impl<P: RouterPolicy> Router<P> {
    pub(super) fn input_covered(
        &self,
        job: &PreprocessedJob,
        rep: &ReplicaState,
        pages: u32,
    ) -> bool {
        let prompt = u32::try_from(job.tokens.len()).unwrap_or(u32::MAX);
        // The terminal token must run even on a full prefix hit to obtain logits.
        let covered = keel_scheduling::kv::prefix_restore_pos(
            &rep.capabilities,
            u64::from(pages) * u64::from(rep.domain.page_tokens),
            u64::from(prompt),
            false,
        ) as u32;
        covered > 0
            && job
                .media_spans
                .iter()
                .all(|span| span.start_token < span.end_token && span.end_token <= covered)
            && self.policy.can_skip_vision(job, rep, covered)
    }

    pub(super) fn placement(
        &self,
        job: &PreprocessedJob,
        rep: &ReplicaState,
        d: &crate::policy::PrefillDispatch,
        local: bool,
    ) -> PlacementDecision {
        if !rep.healthy
            || rep.is_draining()
            || !rep.role.can_prefill()
            || !job.compatible(rep)
            || !self.prompt_fits(rep, job)
            || rep.effective_seqs() >= rep.capabilities.max_seqs
            || self.prefill_queue.waits.overdue(job.req_id, Instant::now())
        {
            return PlacementDecision::Wait;
        }
        if let Some(&placed) = self.vision.get(&job.req_id) {
            if placed.replica != rep.id || placed.generation != rep.role_generation || !placed.ready
            {
                return PlacementDecision::Wait;
            }
            // Vision pins the embedding location. Local Decode eligibility
            // depends on the current tier budget and available remote targets.
            return PlacementDecision::Admit(Placement { local, ..placed });
        }
        let mut candidate = Placement {
            replica: rep.id,
            node: rep.node_id,
            ready: true,
            local,
            skip_vision: false,
            generation: rep.role_generation,
            attempt: 0,
        };
        if job.media_spans.is_empty() {
            return PlacementDecision::Admit(candidate);
        }
        if !rep
            .capabilities
            .has_feature(keel_engine_protocol::VISION_BATCH_V1)
        {
            return PlacementDecision::Wait;
        }
        let (_, local_pages) = self.cache.chain_local_contiguous(
            &rep.domain,
            rep.workspace_pool,
            &job.page_keys,
            d.max_use_pages,
            &d.need_boundary,
        );
        if self.input_covered(job, rep, local_pages) {
            candidate.skip_vision = true;
            return PlacementDecision::Admit(candidate);
        }
        PlacementDecision::Prepare(candidate)
    }

    pub(super) fn prepare_inputs(&mut self, id: ReqId, mut placement: Placement) -> bool {
        let Some(rep) = self.cluster.replica(placement.replica) else {
            return false;
        };
        let Some(e) = self.prefill_queue.get(id) else {
            return false;
        };
        // Recheck after policy projection: a planned KV hit can disappear at admission.
        let Some(demand) = e.vision.as_ref() else {
            return false;
        };
        let Some(attempt) = self.next_vision_attempt.checked_add(1) else {
            self.fail_queued(
                id,
                ApiError::unavailable("vision_unavailable", "vision attempt identifiers exhausted"),
            );
            return false;
        };
        if !self.vision_budget.reserve(rep, demand) {
            if demand.exceeds(rep)
                && !self
                    .cluster
                    .prefill_replicas()
                    .any(|other| !demand.exceeds(other) && self.prefill_candidate(&e.job, other))
            {
                self.fail_queued(
                    id,
                    ApiError::bad_request(
                        "vision_too_large",
                        "vision request exceeds embedding capacity",
                    ),
                );
            } else {
                self.prefill_queue.observe_block(id, QueueBlock::Vision);
            }
            return false;
        }
        self.next_vision_attempt = attempt;
        placement.attempt = attempt;
        let cmd = PrepareVisionCmd {
            attempt,
            trace_id: e.job.trace_id,
            role_generation: placement.generation,
            overlap_gather: self.config.overlap_vision_gather && e.prefix_hit.usable_pages > 0,
            req_id: id,
            replica_id: placement.replica,
            media_blobs: e.job.media_blobs.clone(),
        };
        placement.ready = false;
        placement.skip_vision = false;
        self.vision.insert(id, placement);
        self.actions.push(RouterAction::PrepareVision {
            node_id: placement.node,
            cmd,
        });
        true
    }

    pub(super) fn workspace_capacity(&self, replica: &ReplicaState) -> u32 {
        self.cache.workspace_capacity(replica)
    }

    pub(super) fn prompt_fits(&self, replica: &ReplicaState, job: &PreprocessedJob) -> bool {
        let pages = job
            .tokens
            .len()
            .div_ceil(replica.domain.page_tokens.max(1) as usize);
        pages <= self.workspace_capacity(replica) as usize
            && job.tokens.len().saturating_add(job.max_new_tokens as usize)
                <= replica.capabilities.max_context_tokens() as usize
    }

    pub fn vision_pending_for(&self, id: ReplicaId) -> bool {
        self.vision_budget.pending(id) != 0
    }

    pub fn on_vision_result(&mut self, msg: VisionResult) {
        let Some(p) = self.vision.get_mut(&msg.req_id) else {
            return;
        };
        if p.replica != msg.replica_id || p.attempt != msg.attempt {
            return;
        }
        if let Some(error) = msg.error {
            self.fail_queued(msg.req_id, error);
        } else {
            if !p.ready && obs::enabled() {
                obs::Event::new("router", "router.vision_ready")
                    .req(msg.req_id.0)
                    .label("stage", "prefill_queue")
                    .num("replica", msg.replica_id.0.into())
                    .emit();
            }
            p.ready = true;
        }
    }

    pub(super) fn discard_vision(&mut self, id: ReqId) -> Option<Placement> {
        let placement = self.vision.remove(&id)?;
        self.prefill_queue.recheck_capacity(id);
        self.vision_budget.prepared(placement.replica);
        self.vision_budget.release(placement.replica, id);
        Some(placement)
    }

    pub(super) fn release_vision(&mut self, req_id: ReqId) {
        if let Some(p) = self.discard_vision(req_id) {
            self.actions.push(RouterAction::CancelOnNode {
                node_id: p.node,
                msg: CancelOnNodeMsg {
                    req_id,
                    replica_id: Some(p.replica),
                },
            });
        }
    }

    pub(super) fn fail_queued(&mut self, req_id: ReqId, error: ApiError) {
        let Some(e) = self.prefill_queue.get(req_id) else {
            return;
        };
        let ingress = e.job.ingress.clone();
        self.cancel_request(req_id);
        self.fail_request(req_id, ingress, error);
    }

    pub(super) fn expire_prefill(&mut self, id: ReqId) {
        let Some(ingress) = self.request_ingress(id).cloned() else {
            return;
        };
        self.record_queue_exit(id, true);
        self.cancel_request(id);
        self.fail_request(
            id,
            ingress,
            ApiError::timeout("prefill_queue_timeout", "prefill dispatch timed out"),
        );
    }

    pub(super) fn wait_limit(&self, job: &PreprocessedJob, spent: Duration) -> Option<Duration> {
        let ttl = self.config.queue_timeout;
        let stage = (!ttl.is_zero()).then(|| spent.saturating_add(ttl));
        match (stage, self.policy.queue_budget(job)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    pub(super) fn queue_deadline(&self) -> Option<Instant> {
        self.prefill_queue
            .waits
            .next()
            .into_iter()
            .chain(self.decode_queue.waits.next())
            .chain(self.native_deadline())
            .min()
    }

    pub(super) fn expire_placements(
        &mut self,
        now: Instant,
        prefill: usize,
        decode: usize,
        charge: &mut impl FnMut() -> bool,
    ) -> bool {
        let current = |id, generation| {
            self.cluster
                .replica(id)
                .is_some_and(|r| r.healthy && !r.is_draining() && r.role_generation == generation)
        };
        if !self.vision.is_empty() && !self.vision_budget.pending_current(current) {
            let gone: Vec<_> = self
                .vision
                .iter()
                .filter_map(|(&req_id, p)| (!current(p.replica, p.generation)).then_some(req_id))
                .collect();
            for id in gone {
                self.release_vision(id);
            }
        }
        let previous = self.prefill_expiry_cutoff.take();
        if self.queue_deadline().is_none_or(|at| now < at) {
            return false;
        }
        self.expire_native_work(now, prefill, charge);
        // A timeout burst must leave room for completions and new control
        // messages. Give both stages progress even on a shared budget yield.
        for id in self.prefill_queue.waits.expired_limited(now, prefill) {
            self.expire_prefill(id);
            if charge() {
                break;
            }
        }
        // Freeze the timeout wave. Later expirations cannot keep extending
        // the interval during which live work waits for a new policy pass.
        let cutoff = previous.unwrap_or(now);
        if self
            .prefill_queue
            .waits
            .next()
            .is_some_and(|at| at <= cutoff)
        {
            self.prefill_expiry_cutoff = Some(cutoff);
        }
        for id in self.decode_queue.waits.expired_limited(now, decode) {
            self.expire_decode(id);
            if charge() {
                break;
            }
        }
        self.queue_deadline().is_some_and(|at| at <= now)
    }

    pub(super) fn expire_decode(&mut self, req_id: ReqId) {
        let Some(entry) = self.decode_queue.get(req_id) else {
            return;
        };
        let ingress = entry.job.ingress.clone();
        self.record_queue_exit(req_id, true);
        self.cancel_request(req_id);
        self.fail_request(
            req_id,
            ingress,
            ApiError::timeout("decode_queue_timeout", "decode admission timed out"),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::default_policy;
    use crate::router::handoff_tests::{fixtures, register};

    #[test]
    fn vision_backlog_isolated_by_owner_generation() {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        let a = register(&mut r, "pa", ReplicaRole::Prefill);
        let b = register(&mut r, "pb", ReplicaRole::Prefill);
        for p in [a, b] {
            let caps = &mut r.cluster.replica_mut(p).unwrap().capabilities;
            caps.features
                .push(keel_engine_protocol::VISION_BATCH_V1.into());
            caps.max_seqs = 2048;
        }
        let add = |r: &mut Router<_>, id, replica| {
            let mut job = fixtures::make_job(id, "model", vec![1; 8], vec![]);
            job.trace_id = id as u128;
            job.media_spans.push(crate::MediaSpanInput {
                media_id: [1; 16],
                start_token: 0,
                end_token: 2,
            });
            assert!(r.submit_job(job).accepted);
            let owner = r.cluster.replica(replica).unwrap();
            assert!(r.prepare_inputs(
                ReqId(id),
                Placement {
                    attempt: 0,
                    node: owner.node_id,
                    replica,
                    ready: false,
                    local: false,
                    skip_vision: false,
                    generation: owner.role_generation,
                }
            ));
        };
        for id in 1..=4096 {
            add(&mut r, id, if id % 2 == 0 { a } else { b });
        }
        let now = Instant::now();
        let cutoff = r.prefill_queue.epoch();
        r.prefill_queue
            .observe_saturation(cutoff, |id| r.vision.contains_key(&id), |_| false);
        for _ in 0..128 {
            r.prefill_queue
                .observe_saturation(cutoff, |_| panic!("stable placements"), |_| false);
            assert!(!r.expire_placements(now, 1, 1, &mut || false));
            assert!(r.resource_view().inflight.has_vision(a));
            assert!(!r.resource_view().inflight.has_vision(ReplicaId(12345)));
        }

        r.cluster.replica_mut(a).unwrap().role_generation += 1;
        assert!(!r.expire_placements(now, 1, 1, &mut || false));
        assert_eq!(r.vision.len(), 2048);
        assert!(!r.resource_view().inflight.has_vision(a));
        assert!(r.resource_view().inflight.has_vision(b));
        assert_eq!(r.vision_budget.pending(b), 2048);
        let mut checked = 0;
        r.prefill_queue.observe_saturation(
            cutoff,
            |id| {
                checked += 1;
                assert_eq!(id.0 % 2, 0);
                r.vision.contains_key(&id)
            },
            |_| false,
        );
        assert_eq!(checked, 2048);
        let owner = r.cluster.replica(a).unwrap();
        let generation = owner.role_generation;
        assert!(r.prepare_inputs(
            ReqId(2),
            Placement {
                attempt: 0,
                node: owner.node_id,
                replica: a,
                ready: false,
                local: false,
                skip_vision: false,
                generation,
            }
        ));
        let issued: Vec<_> = r
            .take_actions()
            .into_iter()
            .filter_map(|action| match action {
                RouterAction::PrepareVision { cmd, .. } if cmd.req_id == ReqId(2) => {
                    Some(cmd.role_generation)
                }
                _ => None,
            })
            .collect();
        assert_eq!(issued, [generation]);
        assert!(r.vision_pending_for(a));
        let previous = r.vision[&ReqId(2)].attempt;
        r.cancel_job(ReqId(2));
        add(&mut r, 2, a);
        let current = r.vision[&ReqId(2)].attempt;
        assert_ne!(previous, current);
        for error in [
            None,
            Some(ApiError::unavailable("vision_failed", "late result")),
        ] {
            r.on_vision_result(VisionResult {
                req_id: ReqId(2),
                replica_id: a,
                attempt: previous,
                error,
            });
            assert!(!r.vision[&ReqId(2)].ready);
        }
        r.on_vision_result(VisionResult {
            req_id: ReqId(2),
            replica_id: a,
            attempt: current,
            error: None,
        });
        assert!(r.vision[&ReqId(2)].ready);
    }
}

#[test]
fn queued_media_changes_producer_before_or_after_the_vision_receipt() {
    use crate::policy::defaults::default_policy;
    use crate::router::handoff_tests::{fixtures, register};
    for ready in [false, true] {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        let p = register(&mut r, "p", ReplicaRole::Prefill);
        register(&mut r, "d", ReplicaRole::Decode);
        let enable = |r: &mut Router<_>, rid| {
            r.cluster
                .replica_mut(rid)
                .unwrap()
                .capabilities
                .features
                .push(keel_engine_protocol::VISION_BATCH_V1.into());
        };
        enable(&mut r, p);
        let id = ReqId(2);
        let mut job = fixtures::make_job(id.0, "model", vec![1; 8], vec![]);
        job.media_spans.push(crate::MediaSpanInput {
            media_id: [1; 16],
            start_token: 0,
            end_token: 2,
        });
        job.media_blobs.push(crate::MediaBlobRef {
            worker_proc: "pp".into(),
            worker_ep: "media".into(),
            worker_link_addr: None,
            blob_id: 11,
            media_id: [1; 16],
            compressed_bytes: 1024,
            target_width: 2,
            target_height: 2,
            grid_h: 1,
            grid_w: 1,
        });
        assert!(r.submit_job(job).accepted);
        r.step();
        let actions = r.take_actions();
        let [RouterAction::PrepareVision { cmd: first, .. }] = actions.as_slice() else {
            panic!("expected original preparation")
        };
        if ready {
            r.on_vision_result(VisionResult {
                req_id: id,
                replica_id: p,
                attempt: first.attempt,
                error: None,
            });
        }
        let change = crate::wire::AdminReplicaRoleReq {
            replica_id: p,
            expected_generation: 0,
            restart: false,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
        };
        let backup = register(&mut r, "spare", ReplicaRole::Prefill);
        assert!(r.request_role_change(change.clone()).is_err());
        assert!(r.vision_pending_for(p));
        enable(&mut r, backup);
        r.cluster
            .replica_mut(backup)
            .unwrap()
            .capabilities
            .extensions = serde_json::json!({"vision_cache_tokens": 1});
        assert!(r.request_role_change(change.clone()).is_err());
        assert!(r.vision_pending_for(p));
        assert!(r.take_actions().is_empty());
        r.cluster
            .replica_mut(backup)
            .unwrap()
            .capabilities
            .extensions = serde_json::json!({"vision_cache_tokens": 2});
        r.request_role_change(change).unwrap();
        r.step();
        assert!(!r.vision_pending_for(p));
        let actions = r.take_actions();
        assert!(
            actions
                .iter()
                .any(|a| matches!(a, RouterAction::CancelOnNode { msg, .. }
            if msg.req_id == id && msg.replica_id == Some(p)))
        );
        assert!(
            actions
                .iter()
                .any(|a| matches!(a, RouterAction::SetReplicaRole(c) if c.replica_id == p))
        );
        let next = actions
            .iter()
            .find_map(|a| match a {
                RouterAction::PrepareVision { cmd, .. } => Some(cmd),
                _ => None,
            })
            .expect("missing replacement preparation");
        assert_eq!(next.replica_id, backup);
        assert_ne!(first.attempt, next.attempt);
        assert_eq!(next.media_blobs, first.media_blobs);
        r.on_vision_result(VisionResult {
            req_id: id,
            replica_id: p,
            attempt: first.attempt,
            error: Some(ApiError::unavailable("vision_failed", "old preparation")),
        });
        assert!(!r.vision[&id].ready);
        r.on_vision_result(VisionResult {
            req_id: id,
            replica_id: backup,
            attempt: next.attempt,
            error: None,
        });
        r.step();
        assert!(
            r.take_actions()
                .iter()
                .any(|a| matches!(a, RouterAction::RunPrefill { cmd, .. }
            if cmd.replica_id == backup && cmd.job.req_id == id))
        );
        assert!(!r.vision_pending_for(backup));
    }
}
