//! Queue validation, policy selection and KV lease acquisition.
use super::*;
mod domains;
use crate::policy::PrefillShortage;
use domains::Continuation;

// Page keys include their ancestors. Locate the fork without walking a long prompt.
fn common_pages(a: &[PageKey], b: &[PageKey]) -> usize {
    let (mut lo, mut hi) = (0, a.len().min(b.len()));
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if a[mid] == b[mid] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn writer_wait(shared_tokens: usize, limit: Duration) -> Duration {
    // Give short branches a brief publication window. Reserve the full second
    // for at least 64 Ki tokens of common work, regardless of private suffix size.
    let tokens = shared_tokens.min(65536) as u64;
    let cap = Duration::from_micros(1_000_000 * tokens / 65536);
    (limit / 2).min(cap.max(Duration::from_millis(200)))
}

impl<P: RouterPolicy> Router<P> {
    pub(super) fn wake_prefix_waiters(&mut self, lease: LeaseId) {
        if let Some(waiters) = self.prefix_waiters.remove(&lease) {
            // Reopen only this writer's followers within a budgeted sweep.
            for id in waiters {
                self.deferred_prefills.remove(&id);
            }
            if self.prefill_cutoff.is_none() {
                self.prefix_retry_at = Some(Instant::now());
            }
        }
    }

    pub(super) fn finish_prefix_writer(&mut self, lease: LeaseId) {
        self.cache.finish_writer(lease);
        self.wake_prefix_waiters(lease);
    }

    /// Enqueues a fully preprocessed request before Prefill, computing an initial prefix hit
    /// snapshot against the global `ClusterCache`.
    pub fn submit_job(&mut self, job: PreprocessedJob) -> SubmitJobReply {
        let trace = job.trace_id;
        let tokens = job.tokens.len();
        let reply = self.admit_job(job);
        if obs::enabled() {
            self.observe_admission(trace, tokens, &reply);
        }
        reply
    }

    /// Reject constrained requests from preprocessing workers outside the configured pool.
    pub fn set_require_compiled_constraints(&mut self, required: bool) {
        self.require_compiled_constraints = required;
    }

    fn admit_job(&mut self, mut job: PreprocessedJob) -> SubmitJobReply {
        let req_id = job.req_id;
        let trace = job.trace_id;
        if self.contains_request(req_id) {
            return SubmitJobReply {
                req_id,
                accepted: false,
                queue_depth: self.prefill_queue.len() as u32,
                reject_error: Some(ApiError::bad_request(
                    "duplicate_request_id",
                    PrefillQueueError::DuplicateRequest.to_string(),
                )),
            };
        }
        if !self.accepts_model(&job.model_id) {
            return SubmitJobReply {
                req_id,
                accepted: false,
                queue_depth: self.prefill_queue.len() as u32,
                reject_error: Some(ApiError::bad_request(
                    "unknown_model",
                    "no policy serves the requested model",
                )),
            };
        }
        // A worker can precompute one namespace. Never attribute an
        // unlabelled key chain to one of several distinct domains.
        let (first, heterogeneous) = {
            let first = self
                .cluster
                .prefill_replicas()
                .find(|p| self.prefill_candidate(&job, p))
                .or_else(|| {
                    self.cluster
                        .all_replicas()
                        .find(|p| p.role.can_prefill() && self.prefill_candidate(&job, p))
                });
            (
                first,
                first.is_some_and(|p| {
                    self.cluster
                        .prefill_replicas()
                        .any(|q| q.domain != p.domain && self.prefill_candidate(&job, q))
                }),
            )
        };
        if let Some(p) = first
            && job.cache_domain.as_ref() != Some(&p.domain)
            && (!heterogeneous || job.cache_domain.as_ref().is_none_or(|d| d.page_tokens == 0))
        {
            if heterogeneous || job.cache_domain.is_some() || self.registration(p.id).is_some() {
                job.page_keys = Vec::new();
            }
            job.cache_domain = Some(p.domain.clone());
        }
        if job.cache_domain.is_none() {
            job.page_keys = Vec::new();
        }
        let had_program = job.engine_extra.has_compiled_constraint();
        let prepared = self.policy.prepare_job(&mut job);
        job.req_id = req_id;
        job.trace_id = trace;
        let reject = |error| SubmitJobReply {
            req_id,
            accepted: false,
            queue_depth: self.prefill_queue.len() as u32,
            reject_error: Some(error),
        };
        if let Err(error) = prepared {
            return reject(error);
        }
        if (had_program && !job.engine_extra.has_compiled_constraint())
            || (self.require_compiled_constraints
                && job
                    .engine_extra
                    .requirements
                    .as_ref()
                    .is_none_or(|r| r.has_constraint() && !r.has_compiled_constraint()))
        {
            return reject(ApiError::unavailable(
                "constraint_program_required",
                "worker did not supply a required constraint program",
            ));
        }
        // Native permits bypass the managed queue. Only shed work here
        // when every route would need space in that queue.
        if !self.fleet.has_native() {
            if self.prefill_queue.len() >= self.config.max_prefill_queue_requests {
                return self.reject_queued(&job, PrefillQueueError::RequestLimitReached);
            }
            let remaining = self
                .config
                .max_prefill_queue_bytes
                .saturating_sub(self.prefill_queue.total_bytes());
            if job.tokens.capacity() * size_of::<u32>() > remaining {
                return self.reject_queued(&job, PrefillQueueError::MemoryBudgetExceeded);
            }
        }
        let checkpoint_scope = keel_pages::Salt::new(1, &job.tenant).0;
        if let Err(error) =
            job.resolve_page_keys(self.config.physical == crate::PhysicalNamespace::Shared)
        {
            return reject(error);
        }
        if job.page_keys.is_empty()
            && job.cache_domain.as_ref().is_some_and(|d| d.page_tokens > 0)
            && let Err(error) = job.derive_page_keys()
        {
            return reject(error);
        }
        let native = self.choose_native(&job);
        let mut managed_cost = None;
        let mut handoffs = DecodeDemand::default();
        let views = if heterogeneous || (native.is_some() && first.is_some()) {
            let mut views = self.prefill_queue.new_views(&job);
            let vision = crate::vision::VisionDemand::new(req_id, &job.media_spans);
            let selected = self.choose_domain(
                &job,
                &mut views,
                &HashMap::new(),
                &mut handoffs,
                false,
                vision.as_deref(),
            );
            if let Some((rep, _, _, cost)) = selected {
                managed_cost = cost;
                views.select(&mut job, &rep.domain);
            }
            Some(views)
        } else {
            None
        };
        if let Some(choice) = native
            && managed_cost.is_none_or(|cost| choice.cost <= cost)
        {
            return self.start_native(job, choice);
        }
        let page_limit = self.policy.prefill_page_ceiling(&job);
        let exceeds_workspace = {
            let mut candidates = self
                .cluster
                .prefill_replicas()
                .filter(|r| {
                    job.compatible(r)
                        && self.eligible(&job, r)
                        && (job.media_spans.is_empty()
                            || r.capabilities
                                .has_feature(keel_engine_protocol::VISION_BATCH_V1))
                })
                .peekable();
            candidates.peek().is_some()
                && !candidates.any(|r| {
                    if !self.prompt_fits(r, &job) {
                        return false;
                    }
                    let Some(limit) = page_limit else {
                        return true;
                    };
                    if !r.capabilities.has_page_cache() {
                        return limit >= 1;
                    }
                    let pages = job
                        .tokens
                        .len()
                        .div_ceil(r.domain.page_tokens.max(1) as usize)
                        as u32;
                    pages <= limit
                        || self
                            .cache
                            .chain_local_contiguous(
                                &r.domain,
                                r.workspace_pool,
                                &job.page_keys,
                                pages,
                                &[],
                            )
                            .1
                            >= pages - limit
                })
        };
        if exceeds_workspace {
            return SubmitJobReply {
                req_id,
                accepted: false,
                queue_depth: self.prefill_queue.len() as u32,
                reject_error: Some(ApiError::context_length_exceeded(
                    "prompt exceeds workspace or incremental page limits on every compatible prefill replica",
                )),
            };
        }
        let mut waiting_for_recovery = false;
        if self.config.reject_when_no_healthy_replicas {
            let has_prefill = self.cluster.prefill_replicas().any(|r| {
                job.compatible(r)
                    && self.eligible(&job, r)
                    && (job.media_spans.is_empty()
                        || r.capabilities
                            .has_feature(keel_engine_protocol::VISION_BATCH_V1))
            });
            if !has_prefill {
                return SubmitJobReply {
                    req_id,
                    accepted: false,
                    queue_depth: self.prefill_queue.len() as u32,
                    reject_error: Some(ApiError::unavailable(
                        "no_healthy_prefill_replicas",
                        format!(
                            "no healthy Prefill replicas available for model '{}'",
                            job.model_id
                        ),
                    )),
                };
            }
            let mut route = Continuation::Missing;
            for p in self
                .cluster
                .prefill_replicas()
                .filter(|p| job.compatible(p) && self.prefill_candidate(&job, p))
            {
                route = route.min(self.continuation_status(&job, p, &mut handoffs));
                if route == Continuation::Ready {
                    break;
                }
            }
            waiting_for_recovery = route == Continuation::Recovering;
            if route == Continuation::Missing {
                return SubmitJobReply {
                    req_id,
                    accepted: false,
                    queue_depth: self.prefill_queue.len() as u32,
                    reject_error: Some(ApiError::unavailable(
                        "no_healthy_decode_replicas",
                        format!(
                            "no healthy Decode replicas available for model '{}' in tier '{}'",
                            job.model_id,
                            job.tier.as_str()
                        ),
                    )),
                };
            }
        }
        let domain = job.cache_domain.clone();
        let preparing_media = !job.media_spans.is_empty();

        let limit = self.wait_limit(&job, Duration::ZERO);
        match self.prefill_queue.try_push(job, Default::default()) {
            Ok(()) => {
                if let Some(views) = views {
                    self.prefill_queue.bind_views(req_id, views, None);
                }
                self.prefill_queue
                    .authorize_checkpoints(req_id, checkpoint_scope);
                let entry = self.prefill_queue.get(req_id).unwrap();
                let started = entry.enqueued_at;
                // Reject over-budget work before walking a potentially long prefix.
                let hit = domain
                    .as_ref()
                    .map(|dom| {
                        self.cache
                            .query_prefix(dom, &entry.job.page_keys, &[], None)
                    })
                    .unwrap_or_default();
                self.prefill_queue.update_prefix_hit(req_id, hit);
                self.prefill_queue
                    .waits
                    .enter(req_id, started, Duration::ZERO, limit);
                self.note_queued_work(req_id, Duration::ZERO);
                if !preparing_media
                    && !waiting_for_recovery
                    && let Some(dom) = domain
                    && hit.usable_pages > 0
                    && self.config.max_pinned_queue_pages > 0
                {
                    let job = &self.prefill_queue.get(req_id).expect("queued request").job;
                    let page_keys = job.page_keys.as_slice();
                    if self.prefill_queue.can_pin(
                        &job.tier,
                        hit.usable_pages,
                        self.config.max_pinned_queue_pages,
                    ) && let Ok(pin) = self.cache.pin_prefix(&dom, page_keys, hit.usable_pages)
                    {
                        self.prefill_queue
                            .set_pin(req_id, pin, hit.usable_pages, Instant::now());
                    }
                }
                SubmitJobReply {
                    req_id,
                    accepted: true,
                    queue_depth: self.prefill_queue.len() as u32,
                    reject_error: None,
                }
            }
            Err((err, job)) => self.reject_queued(&job, err),
        }
    }

    fn reject_queued(&mut self, job: &PreprocessedJob, err: PrefillQueueError) -> SubmitJobReply {
        let req_id = job.req_id;
        if self.resource_policy.is_some() && err != PrefillQueueError::DuplicateRequest {
            let h = self
                .group_history
                .entry((job.model_id.clone(), job.tier.clone()))
                .or_insert_with(|| capacity::GroupHistory::new(self.accounting_start));
            h.rejected = h.rejected.saturating_add(1);
        }
        let api_err = match err {
            PrefillQueueError::DuplicateRequest => {
                ApiError::bad_request("duplicate_request_id", err.to_string())
            }
            PrefillQueueError::TierRequests => {
                ApiError::overloaded("tier_queue_full", err.to_string())
            }
            PrefillQueueError::TierBytes => {
                ApiError::overloaded("tier_queue_memory_full", err.to_string())
            }
            PrefillQueueError::RequestLimitReached => {
                ApiError::overloaded("prefill_queue_full", err.to_string())
            }
            PrefillQueueError::MemoryBudgetExceeded => {
                ApiError::overloaded("prefill_queue_memory_full", err.to_string())
            }
        };
        SubmitJobReply {
            req_id,
            accepted: false,
            queue_depth: self.prefill_queue.len() as u32,
            reject_error: Some(api_err),
        }
    }

    pub(super) fn drive_prefill(
        &mut self,
        mut limit: usize,
        charge: &mut impl FnMut() -> bool,
    ) -> bool {
        self.drive_resumes(true);
        // A policy needs the entire queue. Avoid rescanning it once per
        // expiry slice while the same burst is being retired.
        if self.prefill_expiry_cutoff.is_some() {
            return true;
        }
        let now = Instant::now();
        if self.prefix_retry_at.is_some_and(|at| at <= now) {
            self.deferred_prefills.clear();
            self.prefill_cutoff = None;
        }
        if self.prefill_cutoff.is_none() {
            self.prefix_retry_at = None;
            self.prefix_waiters.clear();
        }
        if self.prefill_queue.is_empty() || self.cluster.prefill_replicas().next().is_none() {
            self.deferred_prefills.clear();
            self.prefill_cutoff = None;
            self.prefill_changed = false;
            return false;
        }
        // Only a sweep that actually skipped blocked jobs needs a fixed tail.
        // A steady stream of arrivals cannot extend their exclusion indefinitely.
        let epoch = self.prefill_queue.epoch();
        let cutoff = self.prefill_cutoff.unwrap_or(epoch);
        self.prefill_changed |= cutoff != epoch;
        let more_domains = self.refresh_domains(cutoff);
        // Preserve domain cursor progress and wakeups even while all slots
        // are occupied. Capacity is sampled again on the next scheduling turn.
        if !self
            .cluster
            .prefill_replicas()
            .any(|r| self.can_admit_prefill(r, 0))
        {
            // A stale downstream or workspace wait must not hide producer demand.
            self.prefill_queue.observe_saturation(
                cutoff,
                |id| self.vision.contains_key(&id),
                |id| self.retiring.contains_key(&id),
            );
            self.deferred_prefills.clear();
            self.prefill_cutoff = None;
            return std::mem::take(&mut self.prefill_changed) || more_domains;
        }
        self.prefill_queue.resume_placement();
        // Keep full workers in the service ledger. Exclude apparent
        // openings when the registered endpoint has withdrawn its permits.
        let replicas: Vec<_> = self
            .cluster
            .prefill_replicas()
            .filter(|r| {
                r.effective_seqs() >= r.capabilities.max_seqs
                    || self.available_permits(r.id) != Some(0)
            })
            .collect();
        // An aligned queue borrows one interned descriptor through this
        // scheduling round. Rebinding clears uniformity before changing keys.
        let shared_domain = replicas
            .first()
            .map(|r| &r.domain)
            .filter(|d| self.prefill_queue.aligned_with(d));
        // Bound speculative work independently of queue length. The policy
        // still sees the complete snapshot and only attempts consume budget.
        if limit > 0
            && let Some(domain) = replicas.first().map(|r| &r.domain)
            && replicas.iter().all(|r| &r.domain == domain)
            && let Some(view) = self.cache.read_view(domain)
        {
            let epoch = view.epoch;
            let pools: crate::queue::ReplicaPools =
                replicas.iter().map(|r| (r.id, r.workspace_pool)).collect();
            let stale: Vec<_> = self
                .prefill_queue
                .iter_through(cutoff)
                .take(limit.min(256))
                .filter(|e| {
                    let id = e.job.req_id;
                    shared_domain.or(e.job.cache_domain.as_ref()) == Some(domain)
                        && !self.retiring.contains_key(&id)
                        && !self.deferred_prefills.contains(&id)
                        && !self.prefill_queue.waits.overdue(id, now)
                        && self.vision.get(&id).is_none_or(|v| v.ready)
                        && self
                            .prefill_queue
                            .cached_prefix(id, epoch)
                            .is_none_or(|c| c.pools != pools)
                })
                .map(|e| (e.job.req_id, e.job.page_keys.as_slice()))
                .collect();
            if !stale.is_empty() {
                let mut total_work = 0usize;
                let mut max_work = 0usize;
                for &(_, keys) in &stale {
                    // Each entry performs both prefix lookup and replica scan.
                    let work = keys.len().saturating_mul(2);
                    total_work = total_work.saturating_add(work);
                    max_work = max_work.max(work);
                }
                let parallel_work = total_work.saturating_sub(max_work);
                let results = self
                    .query_pool
                    .map_weighted(stale.len(), parallel_work, |i| {
                        let (id, keys) = stale[i];
                        let prefix_hit = view.query_prefix(keys);
                        let usable = (prefix_hit.usable_pages as usize).min(keys.len());
                        let local_hits = if usable > 0 {
                            view.domain_prefixes(&keys[..usable], &pools, true)
                        } else {
                            Vec::new()
                        };
                        (id, prefix_hit, local_hits)
                    });
                for (id, prefix_hit, local_hits) in results {
                    self.prefill_queue.set_cached_prefix(
                        id,
                        crate::queue::CachedPrefillPrefix {
                            epoch,
                            prefix_hit,
                            pools: pools.clone(),
                            local_hits,
                        },
                    );
                }
            }
        }
        let queued_views: Vec<QueuedPrefillView<'_>> = self
            .prefill_queue
            .iter_through(cutoff)
            .filter(|e| {
                e.job.cache_domain.is_some()
                    && !self.retiring.contains_key(&e.job.req_id)
                    && !self.deferred_prefills.contains(&e.job.req_id)
                    && !self.prefill_queue.waits.overdue(e.job.req_id, now)
            })
            .filter(|e| self.vision.get(&e.job.req_id).is_none_or(|v| v.ready))
            .map(|e| QueuedPrefillView {
                req_id: e.work().id(),
                domain: shared_domain.or(e.job.cache_domain.as_ref()),
                placed: self.vision.get(&e.job.req_id).map(|v| v.replica),
                model_id: &e.job.model_id,
                tier: &e.job.tier,
                priority: e.job.priority,
                prompt_tokens: e.job.tokens.len() as u32,
                page_count: e.job.page_keys.len() as u32,
                has_media: !e.job.media_spans.is_empty(),
                prefix_hit: e.prefix_hit,
                wait_time: self
                    .prefill_queue
                    .prior_wait(e.job.req_id)
                    .saturating_add(now.saturating_duration_since(e.enqueued_at)),
                policy_meta: &e.job.policy_meta,
            })
            .collect();
        if queued_views.is_empty() || replicas.is_empty() {
            self.deferred_prefills.clear();
            self.prefill_cutoff = None;
            return std::mem::take(&mut self.prefill_changed) || more_domains;
        }
        let mut tier_ids: BTreeSet<TierId> = self.cluster.decode_tier_ids().cloned().collect();
        for tier in self.decode_queue.tiers() {
            if self.decode_queue.iter_tier(tier).next().is_some() {
                tier_ids.insert(tier.clone());
            }
        }
        tier_ids.extend(queued_views.iter().map(|job| job.tier.clone()));
        let mut handoffs = crate::policy::HandoffView::new(&self.cluster);
        // A vanished large decoder must not leave its pending work
        // charging the window of smaller, incompatible decoders.
        for state in self.active.values() {
            if let RequestState::Prefill(p) = state
                && p.binding.is_none()
                && self.cluster.replica(p.p.replica).is_some_and(|source| {
                    self.cluster.decode_replicas_in_tier(&p.job.tier).any(|d| {
                        d.id != source.id
                            && self.decode_capacity(d) > 0
                            && self.prompt_fits(d, &p.job)
                            && self.execution_edge(source, d)
                            && self.eligible(&p.job, d)
                    })
                })
            {
                handoffs.add_pending(p.p.replica, &p.job, false);
            }
        }
        let mut decode_tiers = Vec::with_capacity(tier_ids.len());
        for tier in tier_ids {
            let mut queued_jobs = 0;
            for e in self.decode_queue.iter_tier(&tier) {
                if self
                    .cluster
                    .decode_replicas_in_tier(&tier)
                    .any(|d| self.decode_capacity(d) > 0 && self.matches_handoff(e, d))
                {
                    queued_jobs += 1;
                    handoffs.add_pending(e.handoff.prefill_replica, &e.job, true);
                }
            }
            let mut healthy_replicas = 0u32;
            let mut active_seqs = 0u32;
            let mut reserved_seqs = 0u32;
            let mut max_seqs = 0u32;
            let mut active_kv_tokens = 0u64;
            let mut reserved_kv_tokens = 0u64;
            let mut total_free_kv_slots = 0u32;
            for rep in self.cluster.decode_replicas_in_tier(&tier) {
                healthy_replicas += 1;
                let resource = self.resources.get(&rep.id);
                let d_active = resource
                    .filter(|_| rep.role == ReplicaRole::Hybrid)
                    .map_or(rep.load.active_seqs, |b| {
                        b.active_decodes.saturating_sub(rep.reserved_seqs)
                    });
                active_seqs = active_seqs.saturating_add(d_active);
                reserved_seqs = reserved_seqs.saturating_add(rep.reserved_seqs);
                let capacity = ReplicaResource::decode_capacity(resource, rep);
                max_seqs = max_seqs.saturating_add(capacity);
                if capacity > 0
                    && let Some(t) = &rep.tier
                {
                    let used = resource.map_or(rep.effective_seqs(), |b| b.active_decodes);
                    let free = capacity.saturating_sub(used).min(
                        rep.capabilities
                            .max_seqs
                            .saturating_sub(rep.effective_seqs()),
                    );
                    handoffs.add_decoder(rep.id, t, free);
                }
                active_kv_tokens = active_kv_tokens.saturating_add(rep.load.active_kv_tokens);
                reserved_kv_tokens = reserved_kv_tokens.saturating_add(rep.reserved_kv_tokens);
                total_free_kv_slots = total_free_kv_slots.saturating_add(rep.load.free_kv_slots);
            }
            decode_tiers.push(DecodeTierPressure {
                tier,
                queued_jobs,
                healthy_replicas,
                active_seqs,
                reserved_seqs,
                max_seqs,
                active_kv_tokens,
                reserved_kv_tokens,
                total_free_kv_slots,
            });
        }
        for tier in self.cluster.decode_tier_ids() {
            for source in self.policy.decode_slot_sources(tier) {
                for rep in self.cluster.decode_replicas_in_tier(&source.owner) {
                    let free = self.guest_seats(rep, source);
                    if free > 0 {
                        handoffs.add_guest_slots(rep.id, tier, free);
                    }
                }
            }
        }
        for pool in handoffs.pools.values_mut() {
            pool.pending
                .sort_unstable_by_key(|p| (std::cmp::Reverse(p.pages), p.producer));
        }
        let view = PrefillSchedView {
            queued: &queued_views,
            replicas: &replicas,
            decode_tiers: &decode_tiers,
        };
        let candidates = queued_views.len();
        let workspace_requests = std::cell::RefCell::new(HashMap::new());
        let record = |req_id: Option<ReqId>, replica, shortage| {
            let (required, quota) = match shortage {
                PrefillShortage::Workspace { required } => (required, None),
                PrefillShortage::Quota {
                    requested,
                    available,
                } => (requested, Some(available)),
            };
            let mut requests = workspace_requests.borrow_mut();
            let target = requests
                .entry((replica, quota.is_some()))
                .or_insert((req_id, required, quota));
            if required > target.1 {
                *target = (req_id, required, quota);
            }
        };
        let report_shortage = |id, replica, shortage| record(Some(id), replica, shortage);
        let dispatches = self.policy.plan_prefill(
            &view,
            &crate::policy::PrefillResources {
                handoffs: &handoffs,
                replicas: &self.resources,
                cluster: &self.cluster,
                cache: &self.cache,
                queue: &self.prefill_queue,
                min_gather_tokens: self.config.min_gather_tokens,
                incremental_prefill_min_pages: self.config.incremental_prefill_min_pages,
                request_workspace: &|replica, required| {
                    record(None, replica, PrefillShortage::Workspace { required })
                },
                report_shortage: &report_shortage,
                pending_vision: &|id| self.vision_budget.pending(id),
                vision: &self.vision_budget,
            },
        );
        // Re-evaluate the policy against fresh capacity after yielding. A
        // failed admission must not starve later candidates in this snapshot.
        let mut more = false;
        let attempted = dispatches.len();
        let mut pending = DecodeDemand::default();
        for crate::policy::PrefillPlacement {
            dispatch: d,
            best_candidate_tokens,
            allow_local,
        } in dispatches
        {
            if limit == 0 {
                more = true;
                break;
            }
            // Failed placements consume budget too. Exclude blocked IDs for the
            // remainder of this finite sweep so a full pool cannot hide its peers.
            limit = if charge() { 0 } else { limit - 1 };
            let Some(rep) = self.cluster.replica(d.replica_id) else {
                continue;
            };
            let Some(entry) = self.prefill_queue.get(d.req_id) else {
                continue;
            };
            if self.retiring.contains_key(&d.req_id) || !self.deferred_prefills.insert(d.req_id) {
                continue;
            }
            if entry.job.cache_domain.as_ref() != Some(&rep.domain)
                || !self.eligible(&entry.job, rep)
            {
                self.prefill_queue
                    .observe_block(d.req_id, QueueBlock::NoRoute);
                continue;
            }
            if (self.registration(rep.id).is_some()
                || self.config.reject_when_no_healthy_replicas
                || self.resource_policy.is_some())
                && !self
                    .cluster
                    .decode_replicas_in_tier(&entry.job.tier)
                    .any(|d| {
                        self.decode_capacity(d) > 0
                            && self.prompt_fits(d, &entry.job)
                            && self.execution_edge(rep, d)
                            && self.eligible(&entry.job, d)
                    })
            {
                self.prefill_queue
                    .observe_block(d.req_id, QueueBlock::DecodeCapacity);
                continue;
            }
            let local = rep.role == ReplicaRole::Hybrid
                && rep.tier.as_ref() == Some(&entry.job.tier)
                && allow_local;
            let placement = match self.placement(&entry.job, rep, &d, local) {
                PlacementDecision::Wait => {
                    self.prefill_queue
                        .observe_block(d.req_id, QueueBlock::Placement);
                    continue;
                }
                PlacementDecision::Prepare(p) => {
                    if self.prepare_inputs(d.req_id, p) {
                        self.deferred_prefills.remove(&d.req_id);
                    }
                    continue;
                }
                PlacementDecision::Admit(p) => p,
            };
            let local = placement.local && self.can_reserve_decode(rep, &mut pending);
            if !local
                && (self.registration(rep.id).is_some()
                    || placement.local
                    || rep.role == ReplicaRole::Hybrid)
                && !self
                    .cluster
                    .decode_candidates(
                        &entry.job.tier,
                        self.policy.decode_slot_sources(&entry.job.tier),
                    )
                    .any(|d| {
                        d.id != rep.id
                            && self.permits_early_decode(d, &entry.job.tier)
                            && self.decode_capacity(d) > 0
                            && (self.registration(rep.id).is_none()
                                || self.can_reserve_decode(d, &mut pending))
                            && self.prompt_fits(d, &entry.job)
                            && self.execution_edge(rep, d)
                            && self.eligible(&entry.job, d)
                    })
            {
                self.prefill_queue
                    .observe_block(d.req_id, QueueBlock::DecodeCapacity);
                continue;
            }
            let pt = rep.capabilities.page_tokens.max(1) as usize;
            let prompt_pages = entry.job.tokens.len().div_ceil(pt) as u32;
            if !self.can_admit_prefill(rep, 0) {
                self.prefill_queue
                    .observe_block(d.req_id, QueueBlock::Capacity);
                continue;
            }
            let workspace_cap = self.workspace_capacity(rep);

            let reusable = entry.checkpoint_scope.is_some()
                && keel_scheduling::kv::can_checkpoint(&rep.capabilities);
            let private_handoff: Vec<(KindId, u32)> = rep
                .domain
                .kinds_with(Coverage::Handoff)
                .filter(|_| !local || reusable)
                .map(|k| (k, 1))
                .collect();

            // A writer must inherit the canonical page chain. Recomputing
            // any existing ancestor makes its entire new suffix private.
            let cached_prefix = if d.need_boundary.is_empty() {
                self.cache
                    .mutation_epoch(&rep.domain)
                    .and_then(|ep| self.prefill_queue.cached_prefix(d.req_id, ep))
            } else {
                None
            };
            let prefix = match cached_prefix {
                Some(c) => c.prefix_hit,
                None => self.cache.query_prefix(
                    &rep.domain,
                    &entry.job.page_keys,
                    &d.need_boundary,
                    None,
                ),
            };
            let gap =
                self.cache
                    .prefix_gap(&rep.domain, &entry.job.page_keys, prefix.deepest_pages);
            if gap == crate::cache::PrefixGap::BranchWriter
                && !entry.local_prefix_only
                && let Some((owner, lease, hybrid)) = self.cache.prefix_writer(
                    &rep.domain,
                    entry.job.page_keys[prefix.deepest_pages as usize],
                )
                && let Some(keys) = match self.active.get(&owner) {
                    Some(RequestState::Prefill(p)) if p.p.lease == lease => {
                        Some(p.job.page_keys.as_slice())
                    }
                    Some(RequestState::Generation(g)) if g.d.lease == lease => hybrid
                        .or_else(|| g.pending_job.as_ref().map(|job| job.page_keys.as_slice())),
                    _ => None,
                }
            {
                let shared = common_pages(keys, &entry.job.page_keys)
                    .saturating_sub(entry.prefix_hit.deepest_pages as usize);
                let limit = self
                    .prefill_queue
                    .waits
                    .deadline(d.req_id)
                    .map_or(Duration::MAX, |end| {
                        end.saturating_duration_since(entry.enqueued_at)
                    });
                let retry = entry.enqueued_at + writer_wait(shared.saturating_mul(pt), limit);
                if now < retry {
                    self.prefix_waiters.entry(lease).or_default().push(d.req_id);
                    self.prefix_retry_at =
                        Some(self.prefix_retry_at.map_or(retry, |t| t.min(retry)));
                    self.prefill_queue
                        .observe_block(d.req_id, QueueBlock::PrefixWriter);
                    continue;
                }
            }
            let mut effective_max_use_pages = d.max_use_pages;
            let resident_cap = d.max_use_pages.min(prefix.usable_pages);
            let resident = match cached_prefix.and_then(|c| {
                if prefix.usable_pages == 0 {
                    Some(0)
                } else {
                    c.resident(rep).map(|pages| pages.min(resident_cap))
                }
            }) {
                Some(r) => r,
                None => {
                    self.cache
                        .chain_local_contiguous(
                            &rep.domain,
                            rep.workspace_pool,
                            &entry.job.page_keys,
                            resident_cap,
                            &d.need_boundary,
                        )
                        .1
                }
            };
            if entry.local_prefix_only {
                effective_max_use_pages = resident;
            }
            // A gathered prefix occupies this workspace too. The optional
            // growth reserve is enforced separately by the physical allocator.
            let charged_pages = if rep.capabilities.has_page_cache() {
                prompt_pages.saturating_sub(resident)
            } else {
                1
            };
            let within_limit = |pages| {
                self.policy
                    .prefill_page_ceiling(&entry.job)
                    .is_none_or(|limit| pages <= limit)
            };
            if !within_limit(charged_pages) || !self.can_admit_prefill(rep, charged_pages) {
                let available = self
                    .resources
                    .get(&rep.id)
                    .and_then(|budget| {
                        budget
                            .limits
                            .prefill_pages
                            .map(|n| n.saturating_sub(budget.active_prefill_pages))
                    })
                    .unwrap_or(u32::MAX)
                    .min(
                        self.policy
                            .prefill_page_ceiling(&entry.job)
                            .unwrap_or(u32::MAX),
                    );
                if available < charged_pages {
                    report_shortage(
                        d.req_id,
                        rep.id,
                        PrefillShortage::Quota {
                            requested: charged_pages,
                            available,
                        },
                    );
                }
                self.prefill_queue
                    .observe_block(d.req_id, QueueBlock::Capacity);
                continue;
            }

            // A boundary snapshot requires the complete page table up front.
            let incremental_min = if d.snapshots.is_some()
                && rep.domain.kinds_with(Coverage::Boundary).next().is_some()
            {
                0
            } else {
                self.config.incremental_prefill_min_pages
            };
            let plan = crate::policy::PrefillPages::plan(
                rep,
                workspace_cap,
                prompt_pages,
                effective_max_use_pages.min(prefix.usable_pages),
                d.extra_pages,
                d.directive.chunk_limit(),
                incremental_min,
            );
            let total_pages = plan.initial;
            let debt = self.cache.prefill_growth_debt(rep);
            let required = debt.saturating_add(plan.committed.saturating_sub(resident));
            if (debt > 0
                || plan.initial < prompt_pages
                || self
                    .workspace
                    .known_deficit(&self.cache, rep, required)
                    .is_some())
                && rep.capabilities.has_page_cache()
                && required
                    > self
                        .cache
                        .pool_available_min(rep.workspace_pool)
                        .unwrap_or(0)
            {
                self.prefill_queue
                    .observe_block(d.req_id, QueueBlock::Workspace);
                report_shortage(d.req_id, rep.id, PrefillShortage::Workspace { required });
                continue;
            }

            let params = AdmitParams {
                domain: &rep.domain,
                workspace: rep.workspace_pool,
                dst_node: rep.node_id,
                keys: &entry.job.page_keys,
                max_use_pages: effective_max_use_pages,
                need_boundary: &d.need_boundary,
                total_pages,
                private_slots: &private_handoff,
                snapshots: d.snapshots,
                accounted_pages: 0,
            };

            let policy = &self.policy;
            let admit = |cache: &mut ClusterCache, p: &AdmitParams<'_>| {
                cache.admit(&self.cluster, p, |dst_node, cands| {
                    policy.select_load_source(dst_node, cands)
                })
            };
            let result = admit(&mut self.cache, &params);
            let result = if local
                && reusable
                && matches!(result, Err(ClusterCacheError::Exhausted { .. }))
            {
                admit(
                    &mut self.cache,
                    &AdmitParams {
                        private_slots: &[],
                        ..params
                    },
                )
            } else {
                result
            };
            let mut admitted = match result {
                Ok(a) => a,
                Err(ClusterCacheError::Exhausted {
                    pool,
                    kind,
                    requested,
                    available,
                }) => {
                    self.prefill_queue
                        .observe_block(d.req_id, QueueBlock::Workspace);
                    let replica = rep.id;
                    let plan = ReclaimPlan {
                        pool,
                        kind,
                        target_free: requested,
                        max_nodes: 64,
                    };
                    self.note_shortage("prefill", d.req_id, replica, plan, available, false);
                    self.request_reclaim(plan);
                    continue;
                }
                Err(ClusterCacheError::NotCached) => {
                    self.prefill_queue
                        .observe_block(d.req_id, QueueBlock::Prefix);
                    continue;
                }
                Err(error) => {
                    self.fail_queued(
                        d.req_id,
                        ApiError::upstream("prefill_admission_failed", error.to_string()),
                    );
                    continue;
                }
            };
            // A required boundary or unavailable route can shorten the match.
            // Recheck before publishing the lease or any load descriptors.
            let charged_pages = if rep.capabilities.has_page_cache()
                && admitted.matched_pages < resident
            {
                let actual = prompt_pages.saturating_sub(admitted.matched_pages);
                let required =
                    debt.saturating_add(plan.committed.saturating_sub(admitted.matched_pages));
                let short = debt.saturating_add(prompt_pages.saturating_sub(total_pages))
                    > self
                        .cache
                        .pool_available_min(rep.workspace_pool)
                        .unwrap_or(0);
                if short || !within_limit(actual) || !self.can_admit_prefill(rep, actual) {
                    if short {
                        report_shortage(d.req_id, rep.id, PrefillShortage::Workspace { required });
                    }
                    if let Some(ticket) = admitted.load_ticket {
                        self.finish_load_ticket(ticket, false);
                    }
                    let _ = self.cache.release(admitted.lease);
                    self.prefill_queue.observe_block(
                        d.req_id,
                        if short {
                            QueueBlock::Workspace
                        } else {
                            QueueBlock::Capacity
                        },
                    );
                    continue;
                }
                actual
            } else {
                charged_pages
            };
            let gather_clamped = admitted.matched_pages < prefix.deepest_pages;
            let reason = if !gather_clamped {
                "none"
            } else if entry.local_prefix_only {
                "retry_local_only"
            } else if d.max_use_pages < prefix.usable_pages {
                "policy_limit"
            } else if prefix.usable_pages < prefix.deepest_pages {
                "boundary"
            } else {
                "unreachable"
            };
            let prompt_full_pages = (entry.job.tokens.len() / pt) as u32;
            self.cache
                .set_lease_prompt_full_pages(admitted.lease, prompt_full_pages);
            let planned_restore = if reusable && !admitted.private_slots.is_empty() {
                self.cache.prepare_session(
                    &self.cluster,
                    rep,
                    &entry.job,
                    entry.checkpoint_scope.expect("authorized"),
                    &mut admitted,
                    !gather_clamped && !entry.local_prefix_only,
                )
            } else {
                None
            };
            let restore_pos = planned_restore.as_ref().map(|p| p.cursor);
            // Admission may clamp the usable prefix or require a boundary.
            // No load has been sent to a node yet, so rollback is synchronous.
            if placement.skip_vision
                && (!self.input_covered(&entry.job, rep, admitted.matched_pages)
                    || !admitted.owned_loads.is_empty()
                    || !admitted.shared_tickets.is_empty())
            {
                if let Some(ticket) = admitted.load_ticket {
                    self.finish_load_ticket(ticket, false);
                }
                let _ = self.cache.release(admitted.lease);
                if self.prepare_inputs(d.req_id, placement) {
                    self.deferred_prefills.remove(&d.req_id);
                }
                continue;
            }
            let generation = rep.role_generation;
            let page_tokens = rep.capabilities.page_tokens;
            let (resume_pos, restore_plan) = if let Some(plan) = planned_restore {
                (plan.cursor, Some(plan))
            } else if !admitted.boundary_slots.is_empty() || rep.capabilities.replay.is_none() {
                let pos = keel_scheduling::kv::prefix_restore_pos(
                    &rep.capabilities,
                    u64::from(admitted.matched_pages) * u64::from(page_tokens),
                    entry.job.tokens.len() as u64,
                    !admitted.boundary_slots.is_empty(),
                );
                (pos, None)
            } else {
                let policy = keel_scheduling::kv::RestorePolicy::from_caps(&rep.capabilities);
                let spans: Vec<(u32, u32)> = entry
                    .job
                    .media_spans
                    .iter()
                    .map(|m| (m.start_token, m.end_token))
                    .collect();
                let plan = keel_scheduling::kv::plan_restore(
                    &policy,
                    entry.job.tokens.len() as u64,
                    u64::from(admitted.matched_pages) * u64::from(page_tokens),
                    &spans,
                    &[],
                );
                (plan.cursor, Some(plan))
            };
            let prepared = self.vision.remove(&d.req_id);
            if let Some(p) = prepared {
                self.vision_budget.prepared(p.replica);
            }
            let mut entry = self.pop_prefill(d.req_id).expect("admitted job");
            let uncached_prefill_tokens = (entry.job.tokens.len() as u64)
                .saturating_sub(resume_pos)
                .max(1);
            let initial_charge = if local {
                Charge::Generating(entry.job.tokens.len() as u64)
            } else {
                Charge::Prefill
            };
            let mut allocation = Allocation::acquire(
                self,
                d.req_id,
                entry.job.tier.clone(),
                placement.node,
                placement.replica,
                &admitted,
                initial_charge,
            );

            let loading = admitted.load_ticket.is_some()
                || !admitted.shared_tickets.is_empty()
                || !admitted.optional_frontier_loads.is_empty();
            let producer = self
                .cluster
                .replica_mut(placement.replica)
                .expect("admitted producer");
            let mut work = crate::cluster::PrefillWork::new(
                entry.job.tokens.len() as u32,
                uncached_prefill_tokens as u32,
            );
            work.group = d.directive.group;
            work.cost = Some(d.directive.cost);
            work.loading = loading;
            // Charge only owned copies. Peers sharing the ticket wait on the
            // same transfer and do not consume another copy of its bandwidth.
            if let Some(first) = admitted.owned_loads.first() {
                let kinds = producer
                    .domain
                    .kinds_with(keel_engine_protocol::Coverage::EveryPage)
                    .count()
                    .max(1);
                work.gather_pages = admitted.owned_loads.len().div_ceil(kinds) as u32;
                work.local_gather = first.src_node == placement.node;
            }
            producer.prefill_work.insert(admitted.lease, work);
            allocation.vision = prepared.is_some();
            allocation.charge_prefill(self, charged_pages, d.directive.group.map(|g| g.id));
            let all_load_regions = admitted
                .owned_loads
                .iter()
                .chain(&admitted.optional_frontier_loads)
                .flat_map(|c| [c.src.region, c.dst.region]);
            let (region_exports, peer_addrs) =
                self.collect_missing_region_exports(placement.node, all_load_regions);
            if admitted.optional_frontier_loads.is_empty()
                && let Some(ref plan) = restore_plan
                && let Some(ref dom) = entry.job.cache_domain
            {
                self.cache
                    .record_plain_restore(dom, plan, admitted.matched_pages);
            }
            // The command can expire in the outbox. Its descriptors only
            // become reusable after successful delivery.
            self.unmark_known_regions(placement.node, &region_exports);
            let mut directive = d.directive;
            if directive.handoff_lead_steps == 0 {
                directive.handoff_lead_steps = self
                    .policy
                    .select_lead_for_prompt(entry.job.tokens.len() as u32);
            }
            let prompt_tokens = entry.job.tokens.len() as u32;
            let facts = crate::DispatchFacts {
                prompt_tokens,
                physical_tokens: admitted
                    .physical_hit_pages
                    .saturating_mul(page_tokens)
                    .min(prompt_tokens),
                best_candidate_tokens: best_candidate_tokens.min(prompt_tokens),
            };
            if let Some(scope) = entry.checkpoint_scope {
                self.checkpoint_scopes.insert(d.req_id, scope);
            }
            if !gather_clamped {
                self.cache.track_prefill(
                    d.req_id,
                    admitted.lease,
                    &entry.job.page_keys,
                    admitted.matched_pages,
                    local,
                );
            }
            self.stage_usage(&mut entry.job, facts, true);
            self.accounting.note_prefix(
                d.req_id,
                prefix,
                admitted.matched_pages,
                reason,
                gap,
                entry.prefix_hit.deepest_pages,
            );
            let usage = PromptUsage {
                prompt_tokens,
                cached_tokens: facts.physical_tokens,
                best_candidate_tokens: facts.best_candidate_tokens,
                physical_hit_pages: admitted.physical_hit_pages,
                ..Default::default()
            };
            if local {
                directive.handoff_lead_steps = 0;
            }
            let (mut job, phase) = if local {
                let state = RequestState::Generation(Generation {
                    ingress: entry.job.ingress.clone(),
                    media: entry.job.media_blobs.clone(),
                    d: allocation,
                    source: None,
                    push_activated: false,
                    pending_job: Some(Box::new(entry.job.clone())),
                    pending_finish: None,
                    frontier_writes: Vec::new(),
                });
                (entry.job, state)
            } else {
                (
                    entry.job.clone(),
                    RequestState::Prefill(Prefill {
                        // Finalized at transport acceptance, before any worker response.
                        queue_wait: Duration::ZERO,
                        job: Box::new(entry.job),
                        p: allocation,
                        matched: admitted.matched_pages,
                        gather_clamped,
                        usage,
                        binding: None,
                        pending_lead: None,
                        release_requested: false,
                    }),
                )
            };
            if placement.skip_vision {
                // Keep the original stash on the request owner for failover and cleanup.
                job.media_blobs.clear();
            }
            let frontier_capture = !gather_clamped
                && job
                    .cache_domain
                    .as_ref()
                    .is_some_and(|d| self.cache.has_frontier_pools(d));
            let cmd = RunPrefillCmd {
                snapshots: d.snapshots,
                restore_pos,
                restore_plan,
                role_generation: generation,
                replica_id: d.replica_id,
                local: local.then_some(usage),
                job,
                lease: admitted.lease,
                matched_pages: admitted.matched_pages,
                page_tables: admitted.page_tables,
                boundary_slots: admitted.boundary_slots,
                private_slots: admitted.private_slots,
                loads: admitted.owned_loads,
                optional_frontier_loads: admitted.optional_frontier_loads,
                optional_frontier_tier: admitted.optional_frontier_tier,
                frontier_capture,
                shared_tickets: admitted.shared_tickets,
                load_ticket: admitted.load_ticket,
                region_exports,
                peer_addrs,
                directive,
            };
            self.active.insert(d.req_id, phase);
            if let Some(group) = cmd.directive.group {
                self.group_tiers
                    .entry((cmd.job.model_id.clone(), group.id))
                    .or_insert_with(|| cmd.job.tier.clone());
            }
            self.actions.push(RouterAction::RunPrefill {
                node_id: placement.node,
                cmd,
            });
        }
        // Projection may block before the physical allocator can signal exhaustion.
        for ((replica, _), (req_id, required, quota)) in workspace_requests.into_inner() {
            self.prefill_shortage(req_id, replica, required, quota);
        }
        more |= !self.deferred_prefills.is_empty() && attempted > 0 && attempted < candidates;
        if more && !self.deferred_prefills.is_empty() {
            self.prefill_cutoff = Some(cutoff);
        } else {
            self.prefill_cutoff = None;
            self.deferred_prefills.clear();
            more |= std::mem::take(&mut self.prefill_changed);
        }
        more || more_domains
    }
}

#[cfg(test)]
mod prefix_writer_tests {
    use super::*;
    use crate::policy::defaults::{DefaultRouterPolicy, default_policy};
    use crate::router::handoff_tests::{fixtures, register};

    #[test]
    fn domain_sweep_revisits_a_new_route_behind_its_cursor() {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        for id in 1..=65 {
            let model = if id == 1 { "model" } else { "absent" };
            assert!(
                r.submit_job(fixtures::make_job(id, model, vec![1; 8], vec![]))
                    .accepted
            );
        }
        let mut caps = fixtures::test_caps("other", 4);
        caps.cache_compat = format!("{:032x}", 0x5678u128);
        let other = crate::wire::ReplicaRegistration::Managed(crate::wire::ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "other".into(),
            capabilities: caps,
            slots_per_kind: vec![32],
            exports: vec![],
        });
        r.register_node(
            fixtures::register_req("other", None, vec![], vec![other]),
            None,
            None,
        )
        .unwrap();
        assert!(r.drive_prefill(1, &mut || false));
        register(&mut r, "p", ReplicaRole::Prefill);
        register(&mut r, "d", ReplicaRole::Decode);
        assert!(r.drive_prefill(1, &mut || false));
        assert!(r.take_actions().is_empty());
        r.drive_prefill(1, &mut || false);
        assert!(matches!(
            r.take_actions().as_slice(),
            [RouterAction::RunPrefill { cmd, .. }] if cmd.job.req_id == ReqId(1)
        ));
        assert!(!r.drive_prefill(1, &mut || false));
    }

    #[test]
    fn a_full_pool_exposes_producer_demand_and_reopens_without_a_new_job() {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        let p = register(&mut r, "p", ReplicaRole::Prefill);
        register(&mut r, "d", ReplicaRole::Decode);
        assert!(
            r.submit_job(fixtures::make_job(1, "model", vec![1; 8], vec![]))
                .accepted
        );
        r.prefill_queue.observe_block(ReqId(1), QueueBlock::Handoff);
        let rep = r.cluster.replica_mut(p).unwrap();
        rep.load.active_seqs = rep.capabilities.max_seqs;
        assert!(!r.drive_prefill(1, &mut || panic!("no admission budget due")));
        assert!(r.prefill_queue.may_wait_for_prefill(ReqId(1)));
        assert!(r.take_actions().is_empty());
        r.cluster.replica_mut(p).unwrap().load.active_seqs -= 1;
        r.drive_prefill(1, &mut || false);
        assert!(matches!(r.take_actions().as_slice(),
            [RouterAction::RunPrefill { cmd, .. }] if cmd.job.req_id == ReqId(1)));
    }

    #[test]
    fn sustained_saturation_only_visits_new_queue_entries() {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        register(&mut r, "p", ReplicaRole::Prefill);
        register(&mut r, "d", ReplicaRole::Decode);
        let submit = |r: &mut Router<DefaultRouterPolicy>, id| {
            assert!(
                r.submit_job(fixtures::make_job(id, "model", vec![1; 8], vec![]))
                    .accepted
            );
        };
        for id in 1..=1024 {
            submit(&mut r, id);
        }
        let visits = |r: &mut Router<DefaultRouterPolicy>, skip| {
            let mut count = 0;
            r.prefill_queue.observe_saturation(
                r.prefill_queue.epoch(),
                |_| false,
                |id| {
                    count += 1;
                    Some(id) == skip
                },
            );
            count
        };
        assert_eq!(visits(&mut r, None), 1024);
        for _ in 0..128 {
            assert_eq!(visits(&mut r, None), 0);
        }
        let id = ReqId(512);
        r.cancel_job(id);
        submit(&mut r, id.0);
        r.prefill_queue.observe_block(id, QueueBlock::Handoff);
        assert_eq!(visits(&mut r, Some(id)), 1);
        assert!(!r.prefill_queue.may_wait_for_prefill(id));
        assert_eq!(visits(&mut r, None), 1);
        assert!(r.prefill_queue.may_wait_for_prefill(id));
        assert_eq!(visits(&mut r, None), 0);
        r.prefill_queue.resume_placement();
        r.prefill_queue.observe_block(id, QueueBlock::Handoff);
        assert_eq!(visits(&mut r, Some(id)), 1024);
        r.cancel_job(id);
        submit(&mut r, id.0);
        assert_eq!(visits(&mut r, None), 1);
        assert!(r.prefill_queue.may_wait_for_prefill(id));
    }

    #[test]
    fn domain_sweep_wakes_for_a_runnable_tail_without_a_periodic_tick() {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        for id in 1..=65 {
            let model = if id == 65 { "model" } else { "absent" };
            assert!(
                r.submit_job(fixtures::make_job(id, model, vec![1; 8], vec![]))
                    .accepted
            );
        }
        register(&mut r, "p", ReplicaRole::Prefill);
        register(&mut r, "d", ReplicaRole::Decode);
        assert!(r.drive_prefill(1, &mut || false));
        assert!(r.take_actions().is_empty());
        assert!(!r.drive_prefill(1, &mut || false));
        assert!(matches!(
            r.take_actions().as_slice(),
            [RouterAction::RunPrefill { cmd, .. }] if cmd.job.req_id == ReqId(65)
        ));
        assert!(!(r.drive_prefill(1, &mut || false) && r.drive_prefill(1, &mut || false)));
    }

    #[test]
    fn wait_scales_with_the_shared_chain_and_respects_the_queue_limit() {
        let a: Vec<_> = (0..4096).map(PageKey).collect();
        let mut b = a.clone();
        b[1024..].fill(PageKey(5000));
        let shared = common_pages(&a, &b) * 64;
        assert_eq!(shared, 65536);
        assert_eq!(writer_wait(shared, Duration::MAX), Duration::from_secs(1));
        assert_eq!(
            writer_wait(shared, Duration::from_millis(80)),
            Duration::from_millis(40)
        );
        b[57..].fill(PageKey(5001));
        assert_eq!(
            writer_wait(common_pages(&a, &b) * 64, Duration::MAX),
            Duration::from_millis(200)
        );
    }

    fn blocked_pair() -> (Router<DefaultRouterPolicy>, RunPrefillCmd) {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        register(&mut r, "p", ReplicaRole::Prefill);
        register(&mut r, "d", ReplicaRole::Decode);
        for id in 1..=2 {
            let mut tokens = vec![1; 33];
            tokens[16] = id as u32;
            assert!(
                r.submit_job(fixtures::make_job(id, "model", tokens, vec![]))
                    .accepted
            );
        }
        r.step();
        let mut actions = r.take_actions();
        let RouterAction::RunPrefill { cmd, .. } = actions.pop().unwrap() else {
            panic!("expected prefill");
        };
        assert!(actions.is_empty());
        assert_eq!(r.prefix_waiters[&cmd.lease], [ReqId(2)]);
        let queued = r.prefill_queue.get(ReqId(2)).unwrap();
        assert_eq!(
            r.prefix_retry_at,
            Some(queued.enqueued_at + Duration::from_millis(200))
        );
        (r, cmd)
    }

    #[test]
    fn queued_prefix_is_bound_to_one_namespace_and_visit() {
        let (mut r, cmd) = blocked_pair();
        let id = ReqId(2);
        let domain = r.cluster.replica(cmd.replica_id).unwrap().domain.clone();
        let epoch = r.cache.mutation_epoch(&domain).unwrap();
        let queue = &mut r.prefill_queue;
        assert!(queue.cached_prefix(id, epoch).is_some());
        let mut alternate = domain.clone();
        alternate.cache_compat ^= 1;
        let views = queue.take_views(id);
        queue.bind_views(id, views, Some((&alternate, Default::default())));
        assert_eq!(
            queue.get(id).unwrap().job.cache_domain.as_ref(),
            Some(&alternate)
        );
        assert!(queue.cached_prefix(id, epoch).is_none());

        let (mut r, cmd) = blocked_pair();
        let domain = &r.cluster.replica(cmd.replica_id).unwrap().domain;
        let epoch = r.cache.mutation_epoch(domain).unwrap();
        assert!(r.prefill_queue.cached_prefix(id, epoch).is_some());
        r.cancel_job(id);
        assert!(r.prefill_queue.get(id).is_none());
        assert!(r.prefill_queue.cached_prefix(id, epoch).is_none());
    }

    #[test]
    fn publication_wakes_the_branch_and_reuses_the_parent() {
        let (mut r, cmd) = blocked_pair();
        let domain = r.cluster.replica(cmd.replica_id).unwrap().domain.clone();
        let before = r.cache.mutation_epoch(&domain).unwrap();
        assert_eq!(
            r.prefill_queue
                .cached_prefix(ReqId(2), before)
                .unwrap()
                .prefix_hit
                .usable_pages,
            0
        );
        let reply = r
            .on_seal_range(SealRangeMsg {
                req_id: cmd.job.req_id,
                lease: cmd.lease,
                epoch: 1,
                start_depth: 0,
                predecessor: None,
                predecessor_incarnation: None,
                pages: vec![(cmd.job.page_keys[0], vec![])],
                confirmed_tokens: 16,
                terminal: false,
            })
            .unwrap();
        assert_eq!(reply.sealed_depth, 1);
        let after = r.cache.mutation_epoch(&domain).unwrap();
        assert_ne!(before, after);
        assert!(r.prefill_queue.cached_prefix(ReqId(2), after).is_none());
        assert!(r.prefix_waiters.is_empty());
        r.step();
        assert!(r.take_actions().iter().any(|a| matches!(a,
            RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(2) && cmd.matched_pages == 1)));
        assert!(r.prefix_retry_at.is_none());
    }

    #[test]
    fn cancellation_reopens_a_deferred_follower_before_the_sweep_ends() {
        let (mut r, cmd) = blocked_pair();
        let mut tokens = vec![1; 33];
        tokens[16] = 3;
        assert!(
            r.submit_job(fixtures::make_job(3, "model", tokens, vec![]))
                .accepted
        );
        assert!(r.drive_prefill(1, &mut || false));
        assert!(r.deferred_prefills.contains(&ReqId(2)));
        r.cancel_job(cmd.job.req_id);
        assert!(r.cache.lease_depth(cmd.lease).is_some());
        assert!(!r.deferred_prefills.contains(&ReqId(2)));
        r.step();
        assert!(r.take_actions().iter().any(|a| matches!(a,
            RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(2))));
    }

    #[test]
    fn terminal_producer_releases_followers_even_while_handoff_holds_the_lease() {
        for failure in [false, true] {
            let (mut r, cmd) = blocked_pair();
            r.on_prefill_done(PrefillDoneMsg {
                handoff: crate::HandoffDesc {
                    req_id: cmd.job.req_id,
                    prefill_node: r.cluster.replica(cmd.replica_id).unwrap().node_id,
                    prefill_replica: cmd.replica_id,
                    prefill_lease: cmd.lease,
                    first_token: 1,
                    first_token_logprob: None,
                    sealed_pages: 0,
                    tail_pages: vec![],
                    state_slots: vec![],
                    prompt_usage: Default::default(),
                },
                sealed: vec![],
                error: failure.then(|| ApiError::upstream("test_failure", "failed")),
            });
            assert_eq!(r.cache.lease_depth(cmd.lease).is_some(), !failure);
            assert!(r.prefix_waiters.is_empty());
            r.step();
            assert!(r.take_actions().iter().any(|a| matches!(a,
                RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(2) && cmd.matched_pages == 0)));
        }
    }
}

#[cfg(test)]
mod incremental_admission_tests {
    use super::*;
    use crate::policy::defaults::default_policy;
    use crate::wire::{GrowLeaseReq, ManagedRegistration, ReplicaRegistration};

    mod fixtures {
        use crate as keel_router;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/mod.rs"
        ));
    }

    #[test]
    fn incremental_chunk_prefill_admits_short_peer_and_guards_long_overcommit() {
        // page_tokens=4, max_batch_tokens=16 -> chunk_pages=4; workspace has 16 pages.
        let mut caps = fixtures::test_caps("model", 8);
        caps.page_tokens = 4;
        caps.max_batch_tokens = 16;
        caps.modes
            .push(keel_engine_protocol::ExecMode::ChunkedPrefill);
        let prefill_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p0".into(),
            capabilities: caps.clone(),
            slots_per_kind: vec![16],
            exports: vec![],
        });
        let decode_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
            ep_name: "d0".into(),
            capabilities: caps,
            slots_per_kind: vec![32],
            exports: vec![],
        });

        let mut router = Router::new(
            default_policy(),
            RouterConfig {
                incremental_prefill_min_pages: 8,
                ..RouterConfig::default()
            },
        );
        router
            .register_node(
                fixtures::register_req("node-0", None, vec![], vec![prefill_reg, decode_reg]),
                None,
                None,
            )
            .unwrap();

        // 1. Long prompt (12 pages = 48 tokens > chunk_pages=4):
        //    Only reserves first chunk (4) + safety margin (2) = 6 physical pages initially.
        let long1 = fixtures::make_job(1, "model", (0..48).collect(), (1u128..=12).collect());
        assert!(router.submit_job(long1).accepted);
        router.step();
        let actions = router.take_actions();
        let cmd1 = actions
            .iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(1) => Some(cmd),
                _ => None,
            })
            .expect("long prompt 1 admitted");
        assert_eq!(
            cmd1.page_tables[0].1.len(),
            6,
            "initial lease should only pin first chunk + safety margin"
        );

        // 2. Short single-chunk prompt (3 pages = 12 tokens) is admitted immediately
        //    into the unpinned workspace pages instead of head-of-line blocking behind long1.
        let short = fixtures::make_job(2, "model", (100..112).collect(), (101u128..=103).collect());
        assert!(router.submit_job(short).accepted);
        router.step();
        let actions = router.take_actions();
        let cmd2 = actions
            .iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(2) => Some(cmd),
                _ => None,
            })
            .expect("short prompt admitted concurrently alongside long prompt");
        assert_eq!(cmd2.page_tables[0].1.len(), 4); // 3 prompt pages + 1 extra_page

        // 3. A second long prompt (12 pages) whose combined full footprint (12 + 12 = 24 > 16)
        //    would risk mutual GROW_LEASE deadlock stays queued on Workspace instead of overcommitting.
        let long2 = fixtures::make_job(3, "model", (200..248).collect(), (201u128..=212).collect());
        assert!(router.submit_job(long2).accepted);
        router.step();
        let actions = router.take_actions();
        assert!(
            !actions.iter().any(
                |a| matches!(a, RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(3))
            ),
            "second long prompt must wait rather than overcommitting workspace"
        );

        // 4. Subsequent GROW_LEASE extends long1 incrementally across remaining chunks.
        let request = GrowLeaseReq {
            req_id: ReqId(1),
            lease: cmd1.lease,
            first_page: cmd1.page_tables[0].1.len() as u32,
            additional_pages: 4,
        };
        let grow = router.on_grow_lease(request.clone());
        assert!(!grow.exhausted);
        assert_eq!(grow.granted[0].1.len(), 4);
        // A lost reply must be replayable even when there is no room for another grant.
        assert_eq!(router.on_grow_lease(request.clone()), grow);
        let deficit = router.on_grow_lease(GrowLeaseReq {
            additional_pages: 1,
            ..request.clone()
        });
        assert_eq!(deficit.granted[0].1, grow.granted[0].1[..1]);
        assert!(
            router
                .on_grow_lease(GrowLeaseReq {
                    first_page: 11,
                    additional_pages: 1,
                    ..request.clone()
                })
                .exhausted
        );

        // 5. Even when long1 enters its final tail chunk (remaining <= chunk_pages),
        //    its full prompt footprint still blocks over-admitting long2 (12 + 12 > 16).
        let p_rep_id = cmd1.replica_id;
        if let Some(rep) = router.cluster.replica_mut(p_rep_id)
            && let Some(work) = rep.prefill_work.get_mut(&cmd1.lease)
        {
            work.remaining = 8; // 2 pages <= chunk_pages (4)
        }
        router.step();
        let actions = router.take_actions();
        assert!(
            !actions.iter().any(
                |a| matches!(a, RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(3))
            ),
            "tail-chunk long1 must still count toward incremental prefill guard"
        );

        // 6. Once long1 finishes Prefill and sits in DecodeQueue as OnPrefillGpu (still
        //    pinning pages on P), long2 must STILL wait instead of overcommitting P's workspace.
        let tail = router.on_grow_lease(GrowLeaseReq {
            first_page: 10,
            additional_pages: 2,
            ..request.clone()
        });
        assert!(!tail.exhausted);
        let overlap = router.on_grow_lease(GrowLeaseReq {
            first_page: 9,
            additional_pages: 3,
            ..request.clone()
        });
        assert_eq!(overlap.granted[0].1[0], grow.granted[0].1[3]);
        assert_eq!(overlap.granted[0].1[1..], tail.granted[0].1);
        assert_eq!(router.on_grow_lease(request), grow);
        router.on_prefill_done(PrefillDoneMsg {
            handoff: crate::HandoffDesc {
                req_id: ReqId(1),
                prefill_node: router.cluster.replica(p_rep_id).unwrap().node_id,
                prefill_replica: p_rep_id,
                prefill_lease: cmd1.lease,
                first_token: 42,
                first_token_logprob: None,
                sealed_pages: 0,
                tail_pages: vec![],
                state_slots: vec![],
                prompt_usage: PromptUsage::default(),
            },
            sealed: vec![],
            error: None,
        });
        let _ = router.take_actions();
        // Verify OnPrefillGpu handoff blocks over-admitting long2 while D hasn't released P.
        let has_on_prefill = router.decode_queue.tiers().any(|t| {
            router
                .decode_queue
                .iter_tier(t)
                .any(|e| e.job.req_id == ReqId(1) && e.location == HandoffLocation::OnPrefillGpu)
        });
        if has_on_prefill {
            router.step();
            let actions = router.take_actions();
            assert!(
                !actions
                    .iter()
                    .any(|a| matches!(a, RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(3))),
                "unreleased OnPrefillGpu handoff must count toward incremental prefill guard"
            );
        }
    }

    #[test]
    fn early_lead_bind_retries_after_synchronous_reclaim_on_warm_decode_workspace() {
        let mut caps = fixtures::test_caps("model", 8);
        caps.page_tokens = 4;
        caps.max_batch_tokens = 16;
        caps.modes = vec![
            keel_engine_protocol::ExecMode::Prefill,
            keel_engine_protocol::ExecMode::ChunkedPrefill,
            keel_engine_protocol::ExecMode::Decode,
        ];
        let prefill_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p0".into(),
            capabilities: caps.clone(),
            slots_per_kind: vec![16],
            exports: vec![],
        });
        let decode_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
            ep_name: "d0".into(),
            capabilities: caps,
            slots_per_kind: vec![8],
            exports: vec![],
        });

        let mut policy = default_policy();
        policy.handoff_lead = crate::LeadStepHandoffPolicy::new(1, 1);
        let mut router = Router::new(policy, RouterConfig::default());
        router
            .register_node(
                fixtures::register_req("node-0", None, vec![], vec![prefill_reg, decode_reg]),
                None,
                None,
            )
            .unwrap();

        // Warm D's workspace completely with sealed, evictable pages from an earlier request.
        let d_id = router
            .cluster
            .decode_replicas_in_tier(&TierId::new("fast"))
            .next()
            .unwrap()
            .id;
        let d_rep = router.cluster.replica(d_id).unwrap().clone();
        let warm_keys: Vec<PageKey> = (1000u128..1008).map(PageKey).collect();
        let warm = router
            .cache
            .admit(
                &router.cluster,
                &AdmitParams {
                    domain: &d_rep.domain,
                    workspace: d_rep.workspace_pool,
                    dst_node: d_rep.node_id,
                    keys: &warm_keys,
                    max_use_pages: 0,
                    need_boundary: &[],
                    total_pages: 8,
                    private_slots: &[],
                    snapshots: None,
                    accounted_pages: 0,
                },
                |_, _| None,
            )
            .expect("fill warm decode cache");
        for &key in &warm_keys {
            let _ = router.cache.seal(warm.lease, key, &[]);
        }
        let _ = router.cache.release(warm.lease);

        // Now submit a fresh 1-step prefill (4 pages = 16 tokens) and fire its early lead trigger.
        let job = fixtures::make_job(42, "model", (0..16).collect(), (2000u128..2004).collect());
        assert!(router.submit_job(job).accepted);
        router.step();
        let actions = router.take_actions();
        let p_cmd = actions
            .iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(42) => Some(cmd),
                _ => None,
            })
            .expect("prefill admitted");

        router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            prefill_lease: p_cmd.lease,
            req_id: ReqId(42),
            replica_id: p_cmd.replica_id,
            computed_tokens: 0,
            remaining_tokens: 16,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        });
        let bind_actions = router.take_actions();
        assert!(
            bind_actions
                .iter()
                .any(|a| matches!(a, RouterAction::BindDecodeTarget { cmd, .. } if cmd.req_id == ReqId(42))),
            "early P->D lead bind must reclaim warm evictable D cache and bind immediately, got: {bind_actions:?}"
        );
    }

    #[test]
    fn early_lead_bind_retries_when_maintenance_reclaim_satisfies_demand() {
        bind_after_maintenance(false);
    }

    #[test]
    fn early_lead_waits_for_an_outstanding_maintenance_move() {
        bind_after_maintenance(true);
    }

    fn bind_after_maintenance(move_in_flight: bool) {
        let mut caps = fixtures::test_caps("model", 8);
        caps.page_tokens = 4;
        caps.max_batch_tokens = 16;
        caps.modes = vec![
            keel_engine_protocol::ExecMode::Prefill,
            keel_engine_protocol::ExecMode::ChunkedPrefill,
            keel_engine_protocol::ExecMode::Decode,
        ];
        let prefill_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p0".into(),
            capabilities: caps.clone(),
            slots_per_kind: vec![32],
            exports: vec![],
        });
        let host_domain = CacheDomain::of(&caps);
        let decode_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
            ep_name: "d0".into(),
            capabilities: caps,
            // 32 slots so maintenance reclaim (100% -> low_water) frees >= 8 pages on its own,
            // satisfying a 4-page prompt before the targeted reclaim_chain runs.
            slots_per_kind: vec![32],
            exports: vec![],
        });

        struct DiscardAfterFirstProbe(std::sync::atomic::AtomicUsize);
        impl keel_pages::EvictionPolicy for DiscardAfterFirstProbe {
            fn decide(&self, _: &keel_pages::EvictionCandidate) -> keel_pages::EvictionAction {
                if self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                    keel_pages::EvictionAction::FollowChain
                } else {
                    keel_pages::EvictionAction::TryDiscard
                }
            }
        }
        let mut policy = default_policy();
        policy.handoff_lead = crate::LeadStepHandoffPolicy::new(1, 1);
        let mut router = Router::new(
            policy,
            RouterConfig {
                // Control whether maintenance claims the first victim before
                // the lead. A pending move must finish before its slots are free.
                reclaim_interval: std::time::Duration::MAX,
                eviction: Some(crate::EvictionFactory::new(|_| {
                    Box::new(DiscardAfterFirstProbe(std::sync::atomic::AtomicUsize::new(
                        0,
                    )))
                })),
                ..RouterConfig::default()
            },
        );
        let host_pool = crate::wire::HostPoolRegistration {
            tier: CacheTier::HostLocal,
            domain: host_domain,
            slots_per_kind: vec![(KindId(0), 32)],
            exports: vec![],
            handoff_staging_slots: 0,
            staging_exports: vec![],
            scope: Default::default(),
        };
        router
            .register_node(
                fixtures::register_req(
                    "node-0",
                    None,
                    vec![host_pool],
                    vec![prefill_reg, decode_reg],
                ),
                None,
                None,
            )
            .unwrap();

        let d_id = router
            .cluster
            .decode_replicas_in_tier(&TierId::new("fast"))
            .next()
            .unwrap()
            .id;
        let d_rep = router.cluster.replica(d_id).unwrap().clone();
        let warm_keys: Vec<PageKey> = (5000u128..5032).map(PageKey).collect();
        let warm = router
            .cache
            .admit(
                &router.cluster,
                &AdmitParams {
                    domain: &d_rep.domain,
                    workspace: d_rep.workspace_pool,
                    dst_node: d_rep.node_id,
                    keys: &warm_keys,
                    max_use_pages: 0,
                    need_boundary: &[],
                    total_pages: 32,
                    private_slots: &[],
                    snapshots: None,
                    accounted_pages: 0,
                },
                |_, _| None,
            )
            .expect("fill 32-page warm decode cache");
        for &key in &warm_keys {
            let _ = router.cache.seal(warm.lease, key, &[]);
        }
        let _ = router.cache.release(warm.lease);

        let job = fixtures::make_job(43, "model", (0..12).collect(), (6000u128..6003).collect());
        assert!(router.submit_job(job).accepted);
        router.workspace.maintenance = move_in_flight;
        router.step();
        let actions = router.take_actions();
        let p_cmd = actions
            .iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(43) => Some(cmd),
                _ => None,
            })
            .expect("prefill admitted");

        router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            prefill_lease: p_cmd.lease,
            req_id: ReqId(43),
            replica_id: p_cmd.replica_id,
            computed_tokens: 0,
            remaining_tokens: 12,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        });
        if move_in_flight {
            assert!(router.take_actions().is_empty());
            let ticket = actions
                .iter()
                .find_map(|action| match action {
                    RouterAction::ReclaimMove { cmd, .. } => Some(cmd.ticket),
                    _ => None,
                })
                .expect("maintenance move");
            router.on_reclaim_done(ReclaimDoneMsg { ticket, ok: true });
            router.step();
        }
        let bind_actions = router.take_actions();
        assert!(
            bind_actions
                .iter()
                .any(|a| matches!(a, RouterAction::BindDecodeTarget { cmd, .. } if cmd.req_id == ReqId(43))),
            "lead bind must retry when cache maintenance frees enough space, got: {bind_actions:?}"
        );
    }

    #[test]
    fn deferred_lead_trigger_binds_on_step_after_decode_capacity_frees() {
        let mut p_caps = fixtures::test_caps("model", 4);
        p_caps.page_tokens = 4;
        p_caps.max_batch_tokens = 16;
        let mut d_caps = p_caps.clone();
        d_caps.max_seqs = 1;
        let prefill_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p0".into(),
            capabilities: p_caps,
            slots_per_kind: vec![32],
            exports: vec![],
        });
        let decode_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
            ep_name: "d0".into(),
            capabilities: d_caps,
            slots_per_kind: vec![32],
            exports: vec![],
        });

        let mut policy = default_policy();
        policy.handoff_lead = crate::LeadStepHandoffPolicy::new(1, 1);
        let mut router = Router::new(policy, RouterConfig::default());
        router
            .register_node(
                fixtures::register_req("node-0", None, vec![], vec![prefill_reg, decode_reg]),
                None,
                None,
            )
            .unwrap();

        // Admit two 1-step prefills concurrently; req 1 claims the sole Decode slot.
        for id in [1u64, 2] {
            let job = fixtures::make_job(
                id,
                "model",
                (0..12).collect(),
                ((id as u128) * 100..(id as u128) * 100 + 3).collect(),
            );
            assert!(router.submit_job(job).accepted);
        }
        router.step();
        let actions = router.take_actions();
        let cmd1 = actions
            .iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(1) => {
                    Some(cmd.clone())
                }
                _ => None,
            })
            .expect("req 1 prefill");
        let cmd2 = actions
            .iter()
            .find_map(|a| match a {
                RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(2) => {
                    Some(cmd.clone())
                }
                _ => None,
            })
            .expect("req 2 prefill");

        router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            prefill_lease: cmd1.lease,
            req_id: ReqId(1),
            replica_id: cmd1.replica_id,
            computed_tokens: 0,
            remaining_tokens: 12,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        });
        let bind1 = router.take_actions();
        let d_lease1 = bind1
            .iter()
            .find_map(|a| match a {
                RouterAction::BindDecodeTarget { cmd, .. } if cmd.req_id == ReqId(1) => {
                    Some(cmd.decode_lease)
                }
                _ => None,
            })
            .expect("req 1 bound");

        // Req 2 triggers while D is full -> recorded for retry instead of lost.
        router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            prefill_lease: cmd2.lease,
            req_id: ReqId(2),
            replica_id: cmd2.replica_id,
            computed_tokens: 0,
            remaining_tokens: 12,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        });
        assert!(router.take_actions().is_empty());

        // Complete req 1's handoff + decode so D frees its sole slot.
        router.on_prefill_handoff_sent(PrefillHandoffSentMsg {
            manifest: [0; 32],
            req_id: ReqId(1),
            prefill_lease: cmd1.lease,
            decode_lease: d_lease1,
            sealed: vec![],
            sealed_pages: 0,
            ok: true,
            error: None,
            relay_commit: None,
        });
        router.on_finish_lease(FinishLeaseMsg {
            output_keys: vec![],
            req_id: ReqId(1),
            lease: d_lease1,
            error: None,
            outputs: 1,
            physical_depth: 0,
            confirmed_tokens: 0,
        });
        let _ = router.take_actions();

        // Next scheduling step binds req 2 without needing a duplicate lead trigger from P.
        router.step();
        let bind2 = router.take_actions();
        assert!(
            bind2
                .iter()
                .any(|a| matches!(a, RouterAction::BindDecodeTarget { cmd, .. } if cmd.req_id == ReqId(2))),
            "pending lead trigger should bind once D capacity opens, got: {bind2:?}"
        );
    }

    #[test]
    fn sync_reclaim_in_drive_prefill_signals_immediate_reschedule() {
        let mut caps = fixtures::test_caps("model", 4);
        caps.page_tokens = 4;
        caps.max_batch_tokens = 16;
        let prefill_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Prefill,
            tier: None,
            ep_name: "p0".into(),
            capabilities: caps.clone(),
            slots_per_kind: vec![8],
            exports: vec![],
        });
        let host_domain = CacheDomain::of(&caps);
        let decode_reg = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("fast")),
            ep_name: "d0".into(),
            capabilities: caps,
            slots_per_kind: vec![16],
            exports: vec![],
        });

        struct DiscardAfterFirstProbe(std::sync::atomic::AtomicUsize);
        impl keel_pages::EvictionPolicy for DiscardAfterFirstProbe {
            fn decide(&self, _: &keel_pages::EvictionCandidate) -> keel_pages::EvictionAction {
                if self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                    keel_pages::EvictionAction::FollowChain
                } else {
                    keel_pages::EvictionAction::TryDiscard
                }
            }
        }
        let mut router = Router::new(
            default_policy(),
            RouterConfig {
                eviction: Some(crate::EvictionFactory::new(|_| {
                    Box::new(DiscardAfterFirstProbe(std::sync::atomic::AtomicUsize::new(
                        0,
                    )))
                })),
                ..RouterConfig::default()
            },
        );
        let host_pool = crate::wire::HostPoolRegistration {
            tier: CacheTier::HostLocal,
            domain: host_domain,
            slots_per_kind: vec![(KindId(0), 8)],
            exports: vec![],
            handoff_staging_slots: 0,
            staging_exports: vec![],
            scope: Default::default(),
        };
        router
            .register_node(
                fixtures::register_req(
                    "node-0",
                    None,
                    vec![host_pool],
                    vec![prefill_reg, decode_reg],
                ),
                None,
                None,
            )
            .unwrap();

        let p_id = router.cluster.prefill_replicas().next().unwrap().id;
        let p_rep = router.cluster.replica(p_id).unwrap().clone();
        let warm_keys: Vec<PageKey> = (9000u128..9008).map(PageKey).collect();
        let warm = router
            .cache
            .admit(
                &router.cluster,
                &AdmitParams {
                    domain: &p_rep.domain,
                    workspace: p_rep.workspace_pool,
                    dst_node: p_rep.node_id,
                    keys: &warm_keys,
                    max_use_pages: 0,
                    need_boundary: &[],
                    total_pages: 8,
                    private_slots: &[],
                    snapshots: None,
                    accounted_pages: 0,
                },
                |_, _| None,
            )
            .expect("fill warm prefill cache");
        for &key in &warm_keys {
            let _ = router.cache.seal(warm.lease, key, &[]);
        }
        let _ = router.cache.release(warm.lease);

        let job = fixtures::make_job(77, "model", (0..12).collect(), (9100u128..9103).collect());
        assert!(router.submit_job(job).accepted);

        // First budgeted tick hits Exhausted and synchronously evicts warm pages, returning more=true.
        let more = router.step_budgeted(16, 16, &mut || false);
        assert!(
            more,
            "synchronous reclaim must request an immediate follow-up tick (avail={:?}, queued={}, actions={:?})",
            router.cache.pool_available_min(p_rep.workspace_pool),
            router.prefill_queue.len(),
            router.actions.len(),
        );
        // Immediate follow-up tick admits the job without waiting for a periodic timer.
        let _ = router.step_budgeted(16, 16, &mut || false);
        let actions = router.take_actions();
        assert!(
            actions.iter().any(
                |a| matches!(a, RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(77))
            ),
            "immediate follow-up tick must admit the reclaimed prefill, got: {actions:?}"
        );
    }
}
