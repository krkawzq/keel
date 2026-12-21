//! Queue projections are estimates. Only lease admission binds a request
//! to physical state. Keep all per-domain keys derived from the same prompt,
//! media and normalized physical tenant.
use super::*;
use crate::cache::PrefixQueryResult;
use crate::queue::PrefixViews;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Continuation {
    Ready,
    Busy,
    Standby,
    Recovering,
    Missing,
}

#[derive(Default)]
pub(super) struct Projection {
    slots: u32,
    tokens: u64,
    spans: Vec<(TierId, u64, u32)>,
}

impl<P: RouterPolicy> Router<P> {
    pub(in crate::router) fn prefill_candidate(
        &self,
        job: &PreprocessedJob,
        p: &ReplicaState,
    ) -> bool {
        p.model_id() == job.model_id
            && self.eligible(job, p)
            && self.prompt_fits(p, job)
            && (job.media_spans.is_empty()
                || p.capabilities
                    .has_feature(keel_engine_protocol::VISION_BATCH_V1))
    }

    pub(super) fn continuation_status(
        &self,
        job: &PreprocessedJob,
        p: &ReplicaState,
        pending: &mut DecodeDemand,
    ) -> Continuation {
        self.best_continuation(job, p, pending, |_| 0).0
    }

    /// A ready consumer always outranks a busy one. Evaluate each edge once
    /// so eligibility and the projected cost refer to the same capacity.
    fn best_continuation(
        &self,
        job: &PreprocessedJob,
        p: &ReplicaState,
        pending: &mut DecodeDemand,
        price: impl Fn(&ReplicaState) -> u64,
    ) -> (Continuation, u64) {
        let can_finish = |d: &ReplicaState| {
            d.domain == p.domain
                && self.execution_edge(p, d)
                && self.eligible(job, d)
                && self.prompt_fits(d, job)
        };
        let mut best = Continuation::Missing;
        let mut cost = u64::MAX;
        for d in self
            .cluster
            .decode_candidates(&job.tier, self.policy.decode_slot_sources(&job.tier))
            .filter(|d| can_finish(d) && self.permits_early_decode(d, &job.tier))
        {
            // Native candidates precede guests. A temporary spare seat must
            // not admit a prompt with no compatible route of its own.
            if best == Continuation::Missing && d.tier.as_ref() != Some(&job.tier) {
                break;
            }
            let status = if self.can_reserve_decode(d, pending) {
                Continuation::Ready
            } else {
                Continuation::Busy
            };
            if status <= best {
                let candidate = price(d);
                cost = if status == best {
                    cost.min(candidate)
                } else {
                    candidate
                };
                best = status;
                if best == Continuation::Ready && cost == 0 {
                    break;
                }
            }
        }
        if best == Continuation::Missing && self.config.reject_when_no_healthy_replicas {
            if self
                .cluster
                .all_replicas()
                .any(|d| self.returnable_tier(d) == Some(&job.tier) && can_finish(d))
                || self.standby_routes().iter().any(|(id, tier)| {
                    *tier == job.tier && self.cluster.replica(*id).is_some_and(can_finish)
                })
            {
                best = Continuation::Standby;
            } else if self.config.queue_during_decode_recovery
                && !self.config.queue_timeout.is_zero()
                && self
                    .cluster
                    .all_replicas()
                    .any(|d| self.recovering_decoder(d, job) && can_finish(d))
            {
                best = Continuation::Recovering;
            }
        }
        (best, cost)
    }

    fn recovering_decoder(&self, d: &ReplicaState, job: &PreprocessedJob) -> bool {
        d.role.can_decode()
            && d.tier.as_ref() == Some(&job.tier)
            && !d.admin_draining
            && d.pending_role.is_none()
            && matches!(d.health_state, crate::ReplicaHealthState::Recovering { .. })
            && self
                .cluster
                .node(d.node_id)
                .is_some_and(|n| n.healthy && n.lifecycle == crate::NodeLifecycle::Active)
    }

    /// Keep the restore cursor and demand of each projected job. Each domain has its own page
    /// granularity, reachable prefix and per-replica restore alignment.
    /// Placement policy still owns admission and chooses within the domain.
    pub(super) fn choose_domain(
        &self,
        job: &PreprocessedJob,
        views: &mut PrefixViews,
        projected: &HashMap<ReplicaId, Projection>,
        handoffs: &mut DecodeDemand,
        local_only: bool,
        vision: Option<&crate::vision::VisionDemand>,
    ) -> Option<(&ReplicaState, PrefixQueryResult, u64, Option<u64>)> {
        let page_limit = self.policy.prefill_page_ceiling(job);
        let routes = self.cache.prefix_routes(&self.cluster);
        let mut best = None;
        for rep in self
            .cluster
            .prefill_replicas()
            .filter(|p| self.prefill_candidate(job, p))
        {
            if !views.can_bind(job, &rep.domain) {
                continue;
            }
            let keys = views.keys(job, &rep.domain);
            let pt = rep.domain.page_tokens;
            let pages = (job.tokens.len() as u32).div_ceil(pt);
            let hit = self.cache.query_prefix(&rep.domain, keys, &[], None);
            let (_, resident) = self.cache.chain_local_contiguous(
                &rep.domain,
                rep.workspace_pool,
                keys,
                hit.usable_pages,
                &[],
            );
            let reachable = if local_only {
                resident
            } else {
                routes.reachable_chain_prefix(
                    &rep.domain,
                    rep.workspace_pool,
                    keys,
                    hit.usable_pages,
                )
            };
            let matched = if reachable.saturating_sub(resident).saturating_mul(pt)
                < self.config.min_gather_tokens
            {
                resident
            } else {
                reachable
            };
            let charge = if rep.capabilities.has_page_cache() {
                pages.saturating_sub(resident)
            } else {
                1
            };
            let room = self
                .cache
                .pool_available_min(rep.workspace_pool)
                .unwrap_or(0);
            let fit = self.can_admit_prefill(rep, charge)
                && (self.has_free_handoff_slot(rep)
                    || (rep.role == ReplicaRole::Hybrid
                        && rep.tier.as_ref() == Some(&job.tier)
                        && self.can_reserve_decode(rep, handoffs)))
                && vision.is_none_or(|v| {
                    self.vision_budget.project(rep).fits(v)
                        || self.input_covered(job, rep, resident)
                });
            let demand = projected.get(&rep.id);
            let reserved = demand.map_or(0, |d| d.slots);
            let available = rep
                .capabilities
                .max_seqs
                .saturating_sub(rep.effective_seqs());
            let cursor = keel_scheduling::kv::prefix_restore_pos(
                &rep.capabilities,
                u64::from(matched) * u64::from(pt),
                job.tokens.len() as u64,
                false,
            );
            let work = (job.tokens.len() as u64).saturating_sub(cursor).max(1);
            let pending = work
                .saturating_add(rep.effective_queued_tokens())
                .saturating_add(demand.map_or(0, |d| d.tokens));
            let (continuation, cost) = self.best_continuation(job, rep, handoffs, |d| {
                self.policy.path_cost(&crate::policy::PathWork {
                    path: crate::policy::ExecutionPath::Managed {
                        source: rep,
                        destination: d,
                        gather_pages: matched.saturating_sub(resident),
                        tier: &job.tier,
                        suffix_rows: work as u32,
                        projected: demand.map_or(&[], |d| d.spans.as_slice()),
                    },
                    prompt_tokens: job.tokens.len() as u32,
                    max_new_tokens: job.max_new_tokens,
                    prefill_tokens: pending,
                    active: rep.effective_seqs().max(d.effective_seqs()),
                })
            });
            let dispatchable = fit
                && room >= charge
                && continuation == Continuation::Ready
                && page_limit.is_none_or(|limit| charge <= limit);
            let score = (
                page_limit.is_some_and(|limit| charge > limit),
                continuation == Continuation::Missing,
                continuation > Continuation::Busy,
                !fit,
                room < charge,
                continuation,
                reserved >= available,
                cost,
                matched.saturating_sub(resident).saturating_mul(pt),
                rep.effective_seqs().saturating_add(reserved),
                job.cache_domain.as_ref() != Some(&rep.domain),
                rep.id,
            );
            if best.as_ref().is_none_or(|(previous, _)| score < *previous) {
                best = Some((score, (rep, hit, work, dispatchable.then_some(cost))));
            }
        }
        best.map(|(_, choice)| choice)
    }

    /// Keep the original FIFO stamp, budget clock, tenant, usage and retry
    /// state. Vision preparation fixes placement until it is retired.
    pub(super) fn refresh_domains(&mut self, cutoff: u64) -> bool {
        let Some(first) = self.cluster.prefill_replicas().next() else {
            return false;
        };
        let single = self
            .cluster
            .prefill_replicas()
            .all(|r| r.domain == first.domain);
        if single && self.prefill_queue.aligned_with(&first.domain) {
            return false;
        }
        let (ids, more) =
            self.prefill_queue
                .projection_slice(cutoff, single.then_some(&first.domain), |e| {
                    !self.vision.contains_key(&e.job.req_id)
                        && !self.retiring.contains_key(&e.job.req_id)
                        && !self.deferred_prefills.contains(&e.job.req_id)
                });
        let mut projected = HashMap::new();
        let mut handoffs = DecodeDemand::default();
        for id in ids {
            let mut views = self.prefill_queue.take_views(id);
            let e = self.prefill_queue.get(id).unwrap();
            let selected = self.choose_domain(
                &e.job,
                &mut views,
                &projected,
                &mut handoffs,
                e.local_prefix_only,
                e.vision.as_deref(),
            );
            let target = selected.map(|(rep, hit, work, _)| {
                let demand = projected.entry(rep.id).or_insert_with(Projection::default);
                demand.slots = demand.slots.saturating_add(1);
                demand.tokens = demand.tokens.saturating_add(work);
                demand.spans.push((
                    e.job.tier.clone(),
                    (e.job.tokens.len() as u64).saturating_sub(work),
                    work as u32,
                ));
                (rep.id, hit)
            });
            let choice =
                target.and_then(|(rep, hit)| self.cluster.replica(rep).map(|r| (&r.domain, hit)));
            if let Some(pin) = self.prefill_queue.bind_views(id, views, choice) {
                let _ = self.cache.unpin_prefix(pin);
            }
        }
        more
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::default_policy;
    use crate::router::handoff_tests::{fixtures, register};
    use crate::wire::{ManagedRegistration, ReplicaRegistration};

    #[test]
    fn projection_reconsiders_ready_handoffs_when_a_slot_opens() {
        let mut router = Router::new(default_policy(), RouterConfig::default());
        let p = register(&mut router, "p", ReplicaRole::Prefill);
        let d = register(&mut router, "d", ReplicaRole::Decode);
        let source = router.cluster.replica(p).unwrap();
        let local = source.domain.clone();
        let producer = source.node_id;
        let mut caps = fixtures::test_caps("model", 4);
        caps.cache_compat = format!("{:032x}", 0xabcd);
        let other = CacheDomain::of(&caps);
        let alt = ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role: ReplicaRole::Hybrid,
            tier: Some(TierId::new("fast")),
            ep_name: "alt".into(),
            capabilities: caps,
            slots_per_kind: vec![32],
            exports: vec![],
        });
        let alt = router
            .register_node(
                fixtures::register_req("alt", None, vec![], vec![alt]),
                None,
                None,
            )
            .unwrap()
            .replicas[0]
            .replica_id;
        router.cluster.replica_mut(alt).unwrap().load.active_seqs = 1;
        for id in 1..=64 {
            let mut job = fixtures::make_job(id, "model", vec![1; 17], vec![]);
            job.cache_domain = Some(local.clone());
            assert!(router.submit_job(job).accepted);
        }
        // Incompatible work in the same tier cannot consume this decoder's slots.
        for id in 100..360 {
            let mut job = fixtures::make_job(id, "model", vec![1; 17], vec![]);
            job.cache_domain = Some(if id < 356 {
                other.clone()
            } else {
                local.clone()
            });
            router.decode_queue.push(DecodeQueueEntry {
                job,
                handoff: crate::HandoffDesc {
                    req_id: ReqId(id),
                    prefill_node: producer,
                    prefill_replica: p,
                    prefill_lease: LeaseId(id),
                    first_token: 1,
                    first_token_logprob: None,
                    sealed_pages: 0,
                    tail_pages: vec![],
                    state_slots: vec![],
                    prompt_usage: Default::default(),
                },
                location: HandoffLocation::OnPrefillGpu,
                offload_ticket: None,
                staging_grant: None,
                pin: None,
                enqueued_at: Instant::now(),
            });
        }
        let cutoff = router.prefill_queue.epoch();
        assert!(!router.refresh_domains(cutoff));
        assert_eq!(
            router
                .prefill_queue
                .get(ReqId(1))
                .unwrap()
                .job
                .cache_domain
                .as_ref(),
            Some(&other)
        );
        router.decode_queue.remove(ReqId(359)).unwrap();
        // A partial scan at two free slots is inconclusive at four.
        // A later reservation must still protect all three compatible jobs.
        let mut demand = DecodeDemand::default();
        for (active, spare) in [(2, false), (0, true), (1, false)] {
            router.cluster.replica_mut(d).unwrap().load.active_seqs = active;
            assert_eq!(
                router.can_reserve_decode(router.cluster.replica(d).unwrap(), &mut demand),
                spare
            );
        }
        router.cluster.replica_mut(d).unwrap().load.active_seqs = 0;
        router.refresh_domains(cutoff);
        assert_eq!(
            router
                .prefill_queue
                .get(ReqId(1))
                .unwrap()
                .job
                .cache_domain
                .as_ref(),
            Some(&local)
        );
    }

    #[test]
    fn saturated_queue_recovers_alignment_after_last_outlier_cancels() {
        let mut r = Router::new(crate::defaults::default_policy(), RouterConfig::default());
        let p = register(&mut r, "p", ReplicaRole::Prefill);
        register(&mut r, "d", ReplicaRole::Decode);
        let domain = r.cluster.replica(p).unwrap().domain.clone();
        let owner = r.cluster.replica_mut(p).unwrap();
        owner.load.active_seqs = owner.capabilities.max_seqs;
        for id in 1..=4096 {
            let model = if id == 2048 { "absent" } else { "model" };
            assert!(
                r.submit_job(fixtures::make_job(id, model, vec![1; 8], vec![]))
                    .accepted
            );
        }
        r.drive_prefill(1, &mut || false);
        assert!(!r.prefill_queue.aligned_with(&domain));
        r.cancel_job(ReqId(2048));
        for _ in 0..128 {
            assert!(!r.drive_prefill(1, &mut || false));
        }

        assert!(r.prefill_queue.aligned_with(&domain));
        assert!(r.take_actions().is_empty());
    }

    #[test]
    fn saturation_revisits_new_domain_bindings_after_a_partial_projection() {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        for id in 1..=129 {
            assert!(
                r.submit_job(fixtures::make_job(id, "model", vec![1; 8], vec![]))
                    .accepted
            );
            r.prefill_queue
                .observe_block(ReqId(id), QueueBlock::Handoff);
        }
        let p = register(&mut r, "p", ReplicaRole::Prefill);
        register(&mut r, "d", ReplicaRole::Decode);
        let owner = r.cluster.replica_mut(p).unwrap();
        owner.load.active_seqs = owner.capabilities.max_seqs;
        let domain = owner.domain.clone();
        for last in [64, 128, 129] {
            assert_eq!(r.drive_prefill(1, &mut || false), last != 129);
            for id in 1..=129 {
                assert_eq!(r.prefill_queue.may_wait_for_prefill(ReqId(id)), id <= last);
            }
            if last != 129 {
                assert!(!r.prefill_queue.aligned_with(&domain));
            }
        }
        r.drive_prefill(1, &mut || false);
        assert!(r.prefill_queue.aligned_with(&domain));
    }
}
