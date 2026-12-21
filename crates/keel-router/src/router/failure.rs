//! A single recovery decision covers all failed participants in one request.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryStage {
    Vision,
    AwaitingDispatch,
    Prefill,
    BoundPrefill,
    QueuedHandoff,
    CacheLoad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryAction {
    RetryVision,
    RetryPrefill,
    Fail,
}

/// Decisions are synchronous. A retry remains subject to queue capacity and
/// execution fences, including a bound decoder's non-activation receipt.
pub struct RequestFailureView<'a> {
    pub job: &'a PreprocessedJob,
    pub failed_node: NodeId,
    pub stage: RecoveryStage,
    pub queue_wait: Duration,
    pub retries: u8,
    pub offered: RecoveryAction,
    pub cluster: &'a ClusterState,
}

pub trait RequestRecoveryPolicy: Send {
    fn decide(&mut self, view: &RequestFailureView<'_>) -> RecoveryAction;
}

#[derive(Default)]
pub struct DefaultRequestRecovery;

impl RequestRecoveryPolicy for DefaultRequestRecovery {
    fn decide(&mut self, view: &RequestFailureView<'_>) -> RecoveryAction {
        view.offered
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct RecoveryCounts {
    pub(super) retried: u64,
    pub(super) failed: u64,
    pub(super) cancelled: u64,
}

impl RecoveryCounts {
    fn record(&mut self, retried: bool) {
        if retried {
            self.retried += 1;
        } else {
            self.failed += 1;
        }
    }
}

fn has_media_sources(
    cluster: &ClusterState,
    job: &PreprocessedJob,
    failed: &HashSet<NodeId>,
) -> bool {
    job.media_blobs.iter().all(|blob| {
        !failed.iter().any(|&id| {
            cluster
                .node(id)
                .is_some_and(|node| node.proc_name == blob.worker_proc)
        })
    })
}

struct RetryClock {
    spent: Duration,
    resumed: Instant,
    deadline: Option<Instant>,
}

impl<P: RouterPolicy> Router<P> {
    pub fn set_request_recovery(&mut self, policy: impl RequestRecoveryPolicy + 'static) {
        self.request_recovery = Box::new(policy);
    }

    pub fn with_request_recovery(mut self, policy: impl RequestRecoveryPolicy + 'static) -> Self {
        self.set_request_recovery(policy);
        self
    }

    fn retry_prefill(
        &mut self,
        job: PreprocessedJob,
        clock: RetryClock,
        node: NodeId,
        stage: RecoveryStage,
        failed: &HashSet<NodeId>,
    ) -> bool {
        let id = job.req_id;
        let RetryClock {
            spent,
            resumed,
            deadline,
        } = clock;
        let retries = self.prefill_retries.get(&id).copied().unwrap_or(0);
        let can_retry = retries < self.config.max_prefill_retries
            && has_media_sources(&self.cluster, &job, failed)
            && self
                .cluster
                .prefill_replicas()
                .any(|rep| !failed.contains(&rep.node_id) && self.prefill_candidate(&job, rep));
        let job = if can_retry
            && self.request_recovery.decide(&RequestFailureView {
                job: &job,
                failed_node: node,
                stage,
                queue_wait: spent,
                retries,
                offered: RecoveryAction::RetryPrefill,
                cluster: &self.cluster,
            }) == RecoveryAction::RetryPrefill
        {
            let hit = job
                .cache_domain
                .as_ref()
                .map(|domain| self.cache.query_prefix(domain, &job.page_keys, &[], None))
                .unwrap_or_default();
            let limit = self.wait_limit(&job, spent);
            match self.prefill_queue.try_push(job, hit) {
                Ok(()) => {
                    if let Some(&scope) = self.checkpoint_scopes.get(&id) {
                        self.prefill_queue.authorize_checkpoints(id, scope);
                    }
                    let start = self.prefill_queue.get(id).unwrap().enqueued_at;
                    let spent = spent.saturating_add(start.saturating_duration_since(resumed));
                    // Backpressure and time spent in a queued handoff remain charged.
                    let limit = match deadline {
                        Some(end) => {
                            let remaining =
                                spent.saturating_add(end.saturating_duration_since(start));
                            Some(limit.map_or(remaining, |budget| budget.min(remaining)))
                        }
                        None => limit,
                    };
                    self.prefill_queue.waits.enter(id, start, spent, limit);
                    self.note_queued_work(id, spent);
                    self.prefill_retries.insert(id, retries + 1);
                    if obs::enabled() {
                        obs::count("router_request_retries_total", 1);
                        obs::Event::new("router", "router.retry")
                            .req(id.0)
                            .warn()
                            .label("stage", "prefill_queue")
                            .label(
                                "retry_from",
                                match stage {
                                    RecoveryStage::Vision => "vision",
                                    RecoveryStage::AwaitingDispatch => "dispatch",
                                    RecoveryStage::Prefill => "prefill",
                                    RecoveryStage::BoundPrefill => "bound_prefill",
                                    RecoveryStage::QueuedHandoff => "handoff",
                                    RecoveryStage::CacheLoad => "kv_load",
                                },
                            )
                            .num("failed_node", node.0.into())
                            .num("attempt", u64::from(retries) + 2)
                            .duration("cumulative_wait_us", spent)
                            .emit();
                    }
                    return true;
                }
                Err((_, job)) => *job,
            }
        } else {
            job
        };
        self.emit_drop_media(id, &job.media_blobs);
        self.fail_request(
            id,
            job.ingress,
            ApiError::unavailable(
                "node_unavailable",
                "prefill cannot be replayed after node loss",
            ),
        );
        false
    }

    pub(super) fn recover_node_requests(
        &mut self,
        nodes: &[NodeId],
    ) -> HashMap<NodeId, RecoveryCounts> {
        let failed = nodes.iter().copied().collect::<HashSet<_>>();
        let mut counts: HashMap<NodeId, RecoveryCounts> = HashMap::new();
        self.fail_moving_owners(true, |k| failed.contains(&k.node));
        self.recover_placements(&failed, &mut counts);
        self.recover_handoffs(&failed, &mut counts);
        self.recover_active(&failed, &mut counts);
        counts
    }

    fn recover_placements(
        &mut self,
        failed: &HashSet<NodeId>,
        counts: &mut HashMap<NodeId, RecoveryCounts>,
    ) {
        let placements: Vec<_> = self
            .vision
            .iter()
            .filter(|(_, p)| failed.contains(&p.node))
            .map(|(&id, p)| (id, p.node))
            .collect();
        for (id, node) in placements {
            self.discard_vision(id);
            self.deferred_prefills.remove(&id);
            let Some(e) = self.prefill_queue.get(id) else {
                continue;
            };
            let now = Instant::now();
            if self.prefill_queue.waits.overdue(id, now) {
                self.expire_prefill(id);
                counts.entry(node).or_default().failed += 1;
                continue;
            }
            let retry = has_media_sources(&self.cluster, &e.job, failed)
                && self.request_recovery.decide(&RequestFailureView {
                    job: &e.job,
                    failed_node: node,
                    stage: RecoveryStage::Vision,
                    queue_wait: self
                        .prefill_queue
                        .prior_wait(id)
                        .saturating_add(now.saturating_duration_since(e.enqueued_at)),
                    retries: self.prefill_retries.get(&id).copied().unwrap_or(0),
                    offered: RecoveryAction::RetryVision,
                    cluster: &self.cluster,
                }) == RecoveryAction::RetryVision;
            if retry && obs::enabled() {
                obs::count("router_vision_retries_total", 1);
                obs::Event::new("router", "router.vision_retry")
                    .req(id.0)
                    .warn()
                    .num("failed_node", node.0.into())
                    .label("stage", "prefill_queue")
                    .emit();
            }
            if !retry {
                self.fail_queued(
                    id,
                    ApiError::unavailable("node_unavailable", "vision placement lost"),
                );
            }
            counts.entry(node).or_default().record(retry);
        }
    }

    fn recover_handoffs(
        &mut self,
        failed: &HashSet<NodeId>,
        counts: &mut HashMap<NodeId, RecoveryCounts>,
    ) {
        // A lost decoder cannot attest that the direct handoff never activated.
        let orphans: Vec<_> = self
            .retiring
            .iter()
            .filter(|(_, d)| failed.contains(&d.node))
            .map(|(&id, d)| (id, d.node))
            .collect();
        for (id, node) in orphans {
            if self.clear_retiring(id) {
                counts.entry(node).or_default().failed += 1;
            }
        }

        let queued: Vec<_> = self
            .decode_queue
            .tiers()
            .flat_map(|tier| self.decode_queue.iter_tier(tier))
            .filter(|e| failed.contains(&e.handoff.prefill_node))
            .map(|e| (e.job.req_id, e.handoff.prefill_node))
            .collect();
        for (id, node) in queued {
            let count = counts.entry(node).or_default();
            if self.decode_queue.waits.overdue(id, Instant::now()) {
                self.expire_decode(id);
                self.acknowledge(id, Ack::Node(node));
                count.failed += 1;
                continue;
            }
            let deadline = self.decode_queue.waits.deadline(id);
            let spent = self.decode_queue.prior_wait(id);
            let e = self.decode_queue.remove(id).expect("queued handoff");
            let resumed = Instant::now();
            let clock = RetryClock {
                spent: spent.saturating_add(resumed.saturating_duration_since(e.enqueued_at)),
                resumed,
                deadline,
            };
            let job = self.drop_queued_handoff(e);
            self.acknowledge(id, Ack::Node(node));
            count.record(self.retry_prefill(
                job,
                clock,
                node,
                RecoveryStage::QueuedHandoff,
                failed,
            ));
        }
    }

    // D already sent its terminal receipt. Losing P precludes replay
    // and no second cancellation acknowledgement can arrive from D.
    fn fail_after_retired_decoder(&mut self, id: ReqId, job: PreprocessedJob, d: Allocation) {
        d.release(self, false);
        self.emit_drop_media(id, &job.media_blobs);
        self.fail_request(
            id,
            job.ingress,
            ApiError::upstream("decode_failed", "producer lost after decoder failure"),
        );
    }

    fn recover_active(
        &mut self,
        failed: &HashSet<NodeId>,
        counts: &mut HashMap<NodeId, RecoveryCounts>,
    ) {
        // An execution can depend on both endpoints and additional load sources.
        // Resolve the execution owner first and never enqueue it a second time.
        let active: Vec<_> = self
            .active
            .iter()
            .filter_map(|(&id, state)| {
                let node = match state {
                    RequestState::Prefill(s) => {
                        let decoder = s.binding.as_ref().and_then(|b| b.d.as_ref());
                        if s.binding.is_some() && decoder.is_none() {
                            return failed.contains(&s.p.node).then_some((id, s.p.node));
                        }
                        [Some(s.p.node), decoder.map(|d| d.node)]
                            .into_iter()
                            .flatten()
                            .chain(s.p.load_sources.iter().copied())
                            .chain(
                                decoder
                                    .into_iter()
                                    .flat_map(|d| d.load_sources.iter().copied()),
                            )
                            .find(|n| failed.contains(n))
                    }
                    RequestState::Generation(g) => std::iter::once(g.d.node)
                        .chain(g.source.as_ref().map(PullSource::node))
                        .chain(g.d.load_sources.iter().copied())
                        .find(|n| failed.contains(n)),
                    RequestState::Cancelling(f) => f.failed_owner(failed),
                }?;
                Some((id, node))
            })
            .collect();
        for (id, node) in active {
            let count = counts.entry(node).or_default();
            if let Some(RequestState::Cancelling(f)) = self.active.get(&id) {
                let other = match f {
                    Fence::Push { d, .. } if node != d.node && failed.contains(&d.node) => {
                        Some(d.node)
                    }
                    _ => None,
                };
                self.acknowledge(id, Ack::Node(node));
                if let Some(d) = other {
                    self.acknowledge(id, Ack::Node(d));
                }
                count.cancelled += 1;
                continue;
            }
            if self.prefill_queue.waits.overdue(id, Instant::now()) {
                self.expire_prefill(id);
                count.failed += 1;
                continue;
            }
            let deadline = self.prefill_queue.waits.deadline(id);
            let resumed = Instant::now();
            let pending = self.prefill_queue.waits.leave(id);
            let state = self.active.remove(&id).expect("affected request");
            let (job, spent, stage) = match state {
                RequestState::Prefill(mut s) if s.p.node == node => {
                    s.p.release(self, false);
                    let stage = if let Some(binding) = s.binding.take() {
                        self.bound_decode_leases.remove(&binding.lease);
                        let Some(mut d) = binding.d else {
                            // A successful decoder result preceded the final producer report.
                            self.emit_drop_media(id, &s.job.media_blobs);
                            self.clear_request_retries(id);
                            continue;
                        };
                        if let Some(fin) = binding.finish {
                            if fin.error.is_some() {
                                self.fail_after_retired_decoder(id, *s.job, d);
                                count.failed += 1;
                                continue;
                            }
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
                            d.release(self, true);
                            self.emit_drop_media(id, &s.job.media_blobs);
                            self.clear_request_retries(id);
                            continue;
                        }
                        if failed.contains(&d.node) {
                            d.release(self, false);
                            self.emit_drop_media(id, &s.job.media_blobs);
                            self.fail_request(
                                id,
                                s.job.ingress,
                                ApiError::unavailable(
                                    "node_unavailable",
                                    "both participants in a bound handoff failed",
                                ),
                            );
                            count.failed += 1;
                            continue;
                        }
                        if binding.preparation_cancelled {
                            d.release(self, false);
                        } else {
                            d.require_preparation_cancel = true;
                            self.retire_attempt(id, d);
                        }
                        if binding.require_receipt && !binding.preparation_cancelled {
                            self.emit_drop_media(id, &s.job.media_blobs);
                            self.fail_request(
                                id,
                                s.job.ingress,
                                ApiError::unavailable(
                                    "activation_uncertain",
                                    "producer lost after decoder authorization",
                                ),
                            );
                            count.failed += 1;
                            continue;
                        }
                        RecoveryStage::BoundPrefill
                    } else if pending.is_some() {
                        RecoveryStage::AwaitingDispatch
                    } else {
                        RecoveryStage::Prefill
                    };
                    (*s.job, pending.unwrap_or(s.queue_wait), stage)
                }
                // A recalled D may already own the retiring slot. Cancel
                // the live P independently in the terminal branch below.
                RequestState::Prefill(s)
                    if s.binding.is_none() && !self.retiring.contains_key(&id) =>
                {
                    // A remote load source failed. Cancel the healthy producer
                    // before another admission can reuse its request identity.
                    if pending.is_some() {
                        s.p.release(self, false);
                    } else {
                        self.retire_attempt(id, s.p);
                    }
                    (
                        *s.job,
                        pending.unwrap_or(s.queue_wait),
                        RecoveryStage::CacheLoad,
                    )
                }
                RequestState::Generation(mut g) if g.pending_job.is_some() => {
                    g.d.release(self, false);
                    (
                        *g.pending_job.take().unwrap(),
                        pending.expect("unsent hybrid"),
                        RecoveryStage::AwaitingDispatch,
                    )
                }
                RequestState::Generation(g) if g.d.node == node => {
                    self.emit_drop_media(id, &g.media);
                    if let Some(source) = g.source {
                        self.release_pull(node, id, g.d.lease, source);
                    }
                    g.d.release(self, false);
                    self.fail_request(
                        id,
                        g.ingress,
                        ApiError::unavailable(
                            "node_unavailable",
                            "node failed during decode or transfer",
                        ),
                    );
                    count.failed += 1;
                    continue;
                }
                state => {
                    // A surviving decoder can still be loading other prefixes.
                    let ingress = state.ingress().expect("live execution").clone();
                    self.active.insert(id, state);
                    self.cancel_request(id);
                    self.acknowledge(id, Ack::Node(node));
                    self.fail_request(
                        id,
                        ingress,
                        ApiError::unavailable(
                            "node_unavailable",
                            "node failed during decode or transfer",
                        ),
                    );
                    count.failed += 1;
                    continue;
                }
            };
            let clock = RetryClock {
                spent,
                resumed,
                deadline,
            };
            let retried = self.retry_prefill(job, clock, node, stage, failed);
            if !retried && let Some(d) = self.retiring.remove(&id) {
                self.wait_fence(id, Fence::Single(d));
            }
            count.record(retried);
        }
    }

    /// Handles single-replica transition to unhealthy/quarantined (or partial GPU region
    /// invalidation) while the host node remains alive:
    /// - Transparently retries pre-token requests (`Vision`, `Prefill`, `BoundPrefill` before
    ///   decode activation, `QueuedHandoff` on P GPU, `CacheLoad`) onto healthy sibling
    ///   replicas subject to the poison-pill guard (`max_replica_crash_retries`).
    /// - Immediately cancels remote `BoundPrefill` decode leases and any peer `CacheLoad` /
    ///   handoff pulls targeting or sourcing from the failed replica so peer Decode replicas
    ///   release slots & transfer lanes immediately without stalling.
    /// - Fails streaming `Generation` requests on the failed Decode replica fast and aborts
    ///   pending optional frontier writes.
    pub(super) fn on_replica_unhealthy(
        &mut self,
        replica_id: ReplicaId,
        invalidated_regions: &[RegionId],
    ) {
        self.fail_moving_owners(false, |k| k.replica == replica_id);
        let detail = format!("replica {replica_id:?} is unhealthy or quarantined");
        let failed_node = self
            .cluster
            .replica(replica_id)
            .map(|r| r.node_id)
            .unwrap_or(NodeId(0));
        let mut failed_regions: HashSet<RegionId> = invalidated_regions.iter().copied().collect();
        if let Some(rep) = self.cluster.replica(replica_id) {
            failed_regions.extend(rep.workspace_regions.iter().copied());
        }

        let retiring_ids: Vec<ReqId> = self
            .retiring
            .iter()
            .filter(|(_, a)| a.replica == replica_id)
            .map(|(&id, _)| id)
            .collect();
        for id in retiring_ids {
            self.clear_retiring(id);
        }

        // 1. Vision requests pinned to the failed replica: retry onto healthy sibling if allowed.
        let vision_ids: Vec<ReqId> = self
            .vision
            .iter()
            .filter(|(_, p)| p.replica == replica_id)
            .map(|(&id, _)| id)
            .collect();
        for id in vision_ids {
            self.discard_vision(id);
            self.deferred_prefills.remove(&id);
            let Some(e) = self.prefill_queue.get(id) else {
                continue;
            };
            let now = Instant::now();
            if self.prefill_queue.waits.overdue(id, now) {
                self.expire_prefill(id);
                continue;
            }
            let crash_retries = self.replica_crash_retries.get(&id).copied().unwrap_or(0);
            if crash_retries >= self.config.max_replica_crash_retries {
                let err = if crash_retries > 0 {
                    ApiError::upstream(
                        "replica_crash_poison_guard",
                        format!(
                            "request aborted by poison-pill guard after {crash_retries} replica crash retry(s) ({detail})"
                        ),
                    )
                } else {
                    ApiError::upstream("replica_quarantined", detail.clone())
                };
                self.fail_queued(id, err);
                continue;
            }
            let has_sibling = self
                .cluster
                .prefill_replicas()
                .any(|rep| rep.id != replica_id && self.prefill_candidate(&e.job, rep));
            let retry = has_sibling
                && self.request_recovery.decide(&RequestFailureView {
                    job: &e.job,
                    failed_node,
                    stage: RecoveryStage::Vision,
                    queue_wait: self
                        .prefill_queue
                        .prior_wait(id)
                        .saturating_add(now.saturating_duration_since(e.enqueued_at)),
                    retries: self.prefill_retries.get(&id).copied().unwrap_or(0),
                    offered: RecoveryAction::RetryVision,
                    cluster: &self.cluster,
                }) == RecoveryAction::RetryVision;
            if retry {
                self.replica_crash_retries.insert(id, crash_retries + 1);
                if obs::enabled() {
                    obs::count("router_vision_retries_total", 1);
                    obs::Event::new("router", "router.vision_retry")
                        .req(id.0)
                        .warn()
                        .num("failed_replica", replica_id.0.into())
                        .label("stage", "prefill_queue")
                        .emit();
                }
            } else {
                self.fail_queued(
                    id,
                    ApiError::upstream("replica_quarantined", detail.clone()),
                );
            }
        }

        // 2. Queued handoffs residing on the failed Prefill replica's GPU: retry prefill.
        let queued_handoffs: Vec<ReqId> = self
            .decode_queue
            .tiers()
            .flat_map(|tier| self.decode_queue.iter_tier(tier))
            .filter(|e| {
                e.handoff.prefill_replica == replica_id
                    && e.location == HandoffLocation::OnPrefillGpu
            })
            .map(|e| e.job.req_id)
            .collect();
        for id in queued_handoffs {
            if self.decode_queue.waits.overdue(id, Instant::now()) {
                self.expire_decode(id);
                continue;
            }
            let deadline = self.decode_queue.waits.deadline(id);
            let spent = self.decode_queue.prior_wait(id);
            self.decode_queue.waits.leave(id);
            if let Some(e) = self.decode_queue.remove(id) {
                let resumed = Instant::now();
                let clock = RetryClock {
                    spent: spent.saturating_add(resumed.saturating_duration_since(e.enqueued_at)),
                    resumed,
                    deadline,
                };
                let job = self.drop_queued_handoff(e);
                self.retry_replica_crash_prefill(
                    job,
                    clock,
                    failed_node,
                    replica_id,
                    RecoveryStage::QueuedHandoff,
                    &detail,
                );
            }
        }

        // 3. Active requests owning `replica_id` OR loading KV from `failed_regions`.
        let affected: Vec<ReqId> = self
            .active
            .iter()
            .filter(|(_, state)| {
                state.owns_replica(replica_id) || state.loads_from_any_region(&failed_regions)
            })
            .map(|(&id, _)| id)
            .collect();
        for id in affected {
            if matches!(self.active.get(&id), Some(RequestState::Cancelling(_))) {
                if self
                    .active
                    .get(&id)
                    .is_some_and(|s| s.owns_replica(replica_id))
                {
                    self.acknowledge(id, Ack::Replica(replica_id));
                }
                continue;
            }
            if self.prefill_queue.waits.overdue(id, Instant::now()) {
                self.expire_prefill(id);
                continue;
            }
            let deadline = self.prefill_queue.waits.deadline(id);
            let resumed = Instant::now();
            let pending = self.prefill_queue.waits.leave(id);
            let Some(state) = self.active.remove(&id) else {
                continue;
            };
            match state {
                RequestState::Generation(mut g) if g.pending_job.is_some() => {
                    for fw in g.frontier_writes.drain(..) {
                        let _ = self
                            .cache
                            .abort_frontier_write(&fw.domain, fw.reservation, true);
                    }
                    // A pending hybrid admission has not crossed Link yet.
                    // There is no remote lease owner to acknowledge cancellation.
                    g.d.release(self, false);
                    let job = *g.pending_job.take().unwrap();
                    let clock = RetryClock {
                        spent: pending.unwrap_or(Duration::ZERO),
                        resumed,
                        deadline,
                    };
                    self.retry_replica_crash_prefill(
                        job,
                        clock,
                        failed_node,
                        replica_id,
                        RecoveryStage::AwaitingDispatch,
                        &detail,
                    );
                }
                RequestState::Generation(mut g) if g.d.replica == replica_id => {
                    for fw in g.frontier_writes.drain(..) {
                        let _ = self
                            .cache
                            .abort_frontier_write(&fw.domain, fw.reservation, true);
                    }
                    self.emit_drop_media(id, &g.media);
                    if let Some(source) = g.source {
                        source.release(self);
                    }
                    g.d.release(self, false);
                    self.fail_request(
                        id,
                        g.ingress,
                        ApiError::upstream("replica_quarantined", detail.clone()),
                    );
                }
                RequestState::Generation(g) => {
                    // A surviving decoder can still be reading from a workspace
                    // or staging grant. Keep its pull source until D acknowledges.
                    let ingress = g.ingress.clone();
                    self.active.insert(id, RequestState::Generation(g));
                    self.cancel_request(id);
                    self.fail_request(
                        id,
                        ingress,
                        ApiError::upstream("replica_quarantined", detail.clone()),
                    );
                }
                RequestState::Prefill(mut s) if s.p.replica == replica_id => {
                    s.p.release(self, false);
                    let mut completed = false;
                    let mut stage = if pending.is_some() {
                        RecoveryStage::AwaitingDispatch
                    } else {
                        RecoveryStage::Prefill
                    };
                    if let Some(mut b) = s.binding.take() {
                        self.bound_decode_leases.remove(&b.lease);
                        for fw in b.frontier_writes.drain(..) {
                            let _ =
                                self.cache
                                    .abort_frontier_write(&fw.domain, fw.reservation, true);
                        }
                        if let Some(mut d) = b.d {
                            if let Some(fin) = b.finish {
                                if fin.error.is_some() {
                                    self.fail_after_retired_decoder(id, *s.job, d);
                                    continue;
                                }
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
                                d.release(self, true);
                                completed = true;
                            } else if d.replica == replica_id || b.preparation_cancelled {
                                d.release(self, false);
                                stage = RecoveryStage::BoundPrefill;
                            } else {
                                // Immediately cancel bound remote Decode lease so the peer
                                // Decode replica releases slots & transfer lanes without stalling.
                                d.require_preparation_cancel = true;
                                self.retire_attempt(id, d);
                                if b.require_receipt {
                                    self.emit_drop_media(id, &s.job.media_blobs);
                                    if let Some(d) = self.retiring.remove(&id) {
                                        self.wait_fence(id, Fence::Single(d));
                                    }
                                    self.fail_request(
                                        id,
                                        s.job.ingress,
                                        ApiError::unavailable(
                                            "activation_uncertain",
                                            "prefill replica failed after decoder authorization",
                                        ),
                                    );
                                    continue;
                                }
                                stage = RecoveryStage::BoundPrefill;
                            }
                        } else {
                            completed = true;
                        }
                    }
                    if completed {
                        self.emit_drop_media(id, &s.job.media_blobs);
                        self.clear_request_retries(id);
                    } else {
                        let clock = RetryClock {
                            spent: pending.unwrap_or(s.queue_wait),
                            resumed,
                            deadline,
                        };
                        let retried = self.retry_replica_crash_prefill(
                            *s.job,
                            clock,
                            failed_node,
                            replica_id,
                            stage,
                            &detail,
                        );
                        if !retried && let Some(d) = self.retiring.remove(&id) {
                            self.wait_fence(id, Fence::Single(d));
                        }
                    }
                }
                RequestState::Prefill(s)
                    if s.binding.is_some() || self.retiring.contains_key(&id) =>
                {
                    // A failed D or third-party load source cannot prove that P
                    // stopped writing. Keep both leases on the same push fence.
                    let ingress = s.job.ingress.clone();
                    self.active.insert(id, RequestState::Prefill(s));
                    self.cancel_request(id);
                    self.acknowledge(id, Ack::Replica(replica_id));
                    self.fail_request(
                        id,
                        ingress,
                        ApiError::upstream("replica_quarantined", detail.clone()),
                    );
                }
                RequestState::Prefill(s) => {
                    if pending.is_some() {
                        s.p.release(self, false);
                    } else {
                        self.retire_attempt(id, s.p);
                    }
                    let clock = RetryClock {
                        spent: pending.unwrap_or(s.queue_wait),
                        resumed,
                        deadline,
                    };
                    let retried = self.retry_replica_crash_prefill(
                        *s.job,
                        clock,
                        failed_node,
                        replica_id,
                        RecoveryStage::CacheLoad,
                        &detail,
                    );
                    if !retried && let Some(p) = self.retiring.remove(&id) {
                        self.wait_fence(id, Fence::Single(p));
                    }
                }
                RequestState::Cancelling(_) => unreachable!(),
            }
        }
    }

    fn retry_replica_crash_prefill(
        &mut self,
        job: PreprocessedJob,
        clock: RetryClock,
        failed_node: NodeId,
        failed_replica: ReplicaId,
        stage: RecoveryStage,
        detail: &str,
    ) -> bool {
        let id = job.req_id;
        let RetryClock {
            spent,
            resumed,
            deadline,
        } = clock;
        let crash_retries = self.replica_crash_retries.get(&id).copied().unwrap_or(0);
        if crash_retries >= self.config.max_replica_crash_retries {
            self.emit_drop_media(id, &job.media_blobs);
            let err = if crash_retries > 0 {
                if obs::enabled() {
                    obs::count("router_replica_crash_poison_guard_total", 1);
                    obs::Event::new("router", "router.poison_pill_blocked")
                        .req(id.0)
                        .error()
                        .num("failed_replica", failed_replica.0.into())
                        .num("crash_retries", u64::from(crash_retries))
                        .emit();
                }
                ApiError::upstream(
                    "replica_crash_poison_guard",
                    format!(
                        "request aborted by poison-pill guard after {crash_retries} replica crash retry(s) ({detail})"
                    ),
                )
            } else {
                ApiError::upstream("replica_quarantined", detail.to_owned())
            };
            self.fail_request(id, job.ingress, err);
            return false;
        }
        let prefill_retries = self.prefill_retries.get(&id).copied().unwrap_or(0);
        let has_healthy_sibling = self
            .cluster
            .prefill_replicas()
            .any(|rep| rep.id != failed_replica && self.prefill_candidate(&job, rep));
        let job = if has_healthy_sibling
            && self.request_recovery.decide(&RequestFailureView {
                job: &job,
                failed_node,
                stage,
                queue_wait: spent,
                retries: prefill_retries,
                offered: RecoveryAction::RetryPrefill,
                cluster: &self.cluster,
            }) == RecoveryAction::RetryPrefill
        {
            let hit = job
                .cache_domain
                .as_ref()
                .map(|domain| self.cache.query_prefix(domain, &job.page_keys, &[], None))
                .unwrap_or_default();
            let limit = self.wait_limit(&job, spent);
            match self.prefill_queue.try_push(job, hit) {
                Ok(()) => {
                    if let Some(&scope) = self.checkpoint_scopes.get(&id) {
                        self.prefill_queue.authorize_checkpoints(id, scope);
                    }
                    let start = self.prefill_queue.get(id).unwrap().enqueued_at;
                    let spent = spent.saturating_add(start.saturating_duration_since(resumed));
                    let limit = match deadline {
                        Some(end) => {
                            let remaining =
                                spent.saturating_add(end.saturating_duration_since(start));
                            Some(limit.map_or(remaining, |budget| budget.min(remaining)))
                        }
                        None => limit,
                    };
                    self.prefill_queue.waits.enter(id, start, spent, limit);
                    self.note_queued_work(id, spent);
                    self.replica_crash_retries.insert(id, crash_retries + 1);
                    self.prefill_retries.insert(id, prefill_retries + 1);
                    if obs::enabled() {
                        obs::count("router_request_retries_total", 1);
                        obs::Event::new("router", "router.retry")
                            .req(id.0)
                            .warn()
                            .label("stage", "prefill_queue")
                            .label(
                                "retry_from",
                                match stage {
                                    RecoveryStage::Vision => "vision",
                                    RecoveryStage::AwaitingDispatch => "dispatch",
                                    RecoveryStage::Prefill => "prefill",
                                    RecoveryStage::BoundPrefill => "bound_prefill",
                                    RecoveryStage::QueuedHandoff => "handoff",
                                    RecoveryStage::CacheLoad => "kv_load",
                                },
                            )
                            .num("failed_replica", failed_replica.0.into())
                            .num("attempt", u64::from(crash_retries) + 2)
                            .duration("cumulative_wait_us", spent)
                            .emit();
                    }
                    return true;
                }
                Err((_, job)) => *job,
            }
        } else {
            job
        };
        self.emit_drop_media(id, &job.media_blobs);
        self.fail_request(
            id,
            job.ingress,
            ApiError::upstream("replica_quarantined", detail.to_owned()),
        );
        false
    }

    pub(super) fn fail_unhealthy_replica_requests(&mut self, replica_id: ReplicaId) {
        self.on_replica_unhealthy(replica_id, &[]);
    }

    /// Replan a transient prefill failure. A retiring decoder holds the
    /// queued request until it confirms non-activation.
    pub(super) fn retry_transient_prefill(
        &mut self,
        job: PreprocessedJob,
        queue_wait: Duration,
        failed_node: NodeId,
        failed_replica: ReplicaId,
        stage: RecoveryStage,
        error: ApiError,
    ) -> bool {
        let id = job.req_id;
        let retries = self.prefill_retries.get(&id).copied().unwrap_or(0);
        let bound = stage == RecoveryStage::BoundPrefill;
        let has_healthy_replica = self
            .cluster
            .prefill_replicas()
            .any(|rep| self.prefill_candidate(&job, rep));
        let can_retry = retries < self.config.max_prefill_retries
            && has_healthy_replica
            && self.request_recovery.decide(&RequestFailureView {
                job: &job,
                failed_node,
                stage,
                queue_wait,
                retries,
                offered: RecoveryAction::RetryPrefill,
                cluster: &self.cluster,
            }) == RecoveryAction::RetryPrefill;
        let job = if can_retry {
            let hit = job
                .cache_domain
                .as_ref()
                .map(|domain| self.cache.query_prefix(domain, &job.page_keys, &[], None))
                .unwrap_or_default();
            let limit = self.wait_limit(&job, queue_wait);
            match self.prefill_queue.try_push(job, hit) {
                Ok(()) => {
                    if matches!(
                        error.code.as_str(),
                        "region_import_failed" | "replica_busy" | "kv_load_failed"
                    ) {
                        self.prefill_queue.restrict_to_local_prefix(id);
                    }
                    if let Some(&scope) = self.checkpoint_scopes.get(&id) {
                        self.prefill_queue.authorize_checkpoints(id, scope);
                    }
                    let start = self.prefill_queue.get(id).unwrap().enqueued_at;
                    self.prefill_queue.waits.enter(id, start, queue_wait, limit);
                    self.note_queued_work(id, queue_wait);
                    self.prefill_retries.insert(id, retries + 1);
                    if obs::enabled() {
                        obs::count("router_request_retries_total", 1);
                        obs::Event::new("router", "router.retry")
                            .req(id.0)
                            .warn()
                            .label("stage", "prefill_queue")
                            .label(
                                "retry_from",
                                if bound { "bound_prefill" } else { "prefill" },
                            )
                            .num("failed_node", failed_node.0.into())
                            .num("failed_replica", failed_replica.0.into())
                            .text("reason", &error.code)
                            .num("attempt", u64::from(retries) + 2)
                            .duration("cumulative_wait_us", queue_wait)
                            .emit();
                    }
                    return true;
                }
                Err((_, job)) => *job,
            }
        } else {
            job
        };
        self.emit_drop_media(id, &job.media_blobs);
        self.fail_request(id, job.ingress, error);
        false
    }
}

pub(super) fn is_retryable_prefill_error(error: &ApiError) -> bool {
    matches!(
        error.code.as_str(),
        "replica_busy"
            | "replica_unavailable"
            | "region_import_failed"
            | "replica_not_found"
            | "kv_cache_error"
    )
}
