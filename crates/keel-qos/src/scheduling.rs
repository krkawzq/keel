//! Placement policy and projected per-replica work for shared Prefill pools.
mod decode;
mod queue;
mod work;
pub use queue::TierRouting;
use std::time::Duration;

use super::cost::CostConfig;
use keel_router::defaults::{LeadStepHandoffPolicy, LeastLoadedPreprocess, LocalityCachePolicy};
use keel_router::policy::{PrefillPlacement, PrefillResources, PrefillShortage};
use keel_router::queue::QueueBlock;
use keel_router::{
    CachePolicy, CachePoolView, DecodeSelectAction, HandoffLeadPolicy, NodeId, PreTransferAction,
    PrefillDispatch, PrefillPolicy, PrefillProgressView, PrefillSchedView, PreprocessClusterView,
    PreprocessDecision, PreprocessHint, PreprocessPolicy, QueuedPrefillView, ReclaimPlan,
    ReplicaId, ReplicaState, SlotLocation, SlotRef,
};

/// Composable placement policy for shared Prefill and tier-scoped Decode.
#[derive(Debug, Clone)]
pub struct QosPolicy {
    pub qos: Option<TierRouting>,
    pub planning: crate::PlanningPolicy,
    pub prefill: keel_scheduling::PrefillAssemblyConfig,
    pub cost: CostConfig,
    pub cost_model: Option<crate::cost::SharedCostModel>,
    pub media_units: crate::cost::MediaUnits,
    pub preprocess: LeastLoadedPreprocess,
    pub selection: crate::SelectionConfig,
    pub rules: crate::SelectionRules,
    pub cache: LocalityCachePolicy,
    pub handoff_lead: LeadStepHandoffPolicy,
}

impl Default for QosPolicy {
    fn default() -> Self {
        Self {
            qos: None,
            planning: Default::default(),
            prefill: Default::default(),
            cost: CostConfig::default(),
            cost_model: None,
            media_units: crate::cost::media_tokens,
            preprocess: LeastLoadedPreprocess::default(),
            selection: Default::default(),
            rules: Default::default(),
            cache: LocalityCachePolicy::default(),
            handoff_lead: LeadStepHandoffPolicy::default(),
        }
    }
}

impl PreprocessPolicy for QosPolicy {
    fn export_router_state(&self, _now: std::time::Instant) -> Result<Vec<u8>, String> {
        self.export_service()
    }

    fn import_router_state(&mut self, data: &[u8], _now: std::time::Instant) -> Result<(), String> {
        self.import_service(data)
    }

    fn pick_preprocess(
        &mut self,
        hint: &PreprocessHint<'_>,
        view: &PreprocessClusterView<'_>,
    ) -> PreprocessDecision {
        if hint
            .model_id
            .is_some_and(|model| !self.planning.models.contains(model))
        {
            return PreprocessDecision::Unavailable;
        }
        self.preprocess.pick_preprocess(hint, view)
    }
}

impl CachePolicy for QosPolicy {
    fn select_load_source(&self, dst_node: NodeId, candidates: &[SlotLocation]) -> Option<SlotRef> {
        self.cache.select_load_source(dst_node, candidates)
    }

    fn plan_reclaim(&mut self, view: &CachePoolView<'_>) -> Vec<ReclaimPlan> {
        self.cache.plan_reclaim(view)
    }
}

impl HandoffLeadPolicy for QosPolicy {
    fn should_select_decode(&self, view: &PrefillProgressView<'_>) -> DecodeSelectAction {
        self.handoff_lead.should_select_decode(view)
    }

    fn plan_pre_transfer(&self, view: &PrefillProgressView<'_>) -> PreTransferAction {
        self.handoff_lead.plan_pre_transfer(view)
    }

    fn select_lead_steps(&self) -> u32 {
        self.handoff_lead.select_lead_steps()
    }

    fn select_lead_for_prompt(&self, tokens: u32) -> u32 {
        self.handoff_lead.select_lead_for_prompt(tokens)
    }
}

mod projection;

impl QosPolicy {
    pub fn with_cost_model(mut self, model: crate::cost::SharedCostModel) -> Self {
        self.cost_model = Some(model);
        self
    }

    fn estimator(&self) -> crate::cost::Estimator<'_> {
        self.cost.estimator(self.cost_model.as_deref())
    }

    fn plan(
        &mut self,
        view: &PrefillSchedView<'_>,
        resources: Option<&PrefillResources<'_>>,
    ) -> Vec<PrefillPlacement> {
        if view.queued.is_empty() || view.replicas.is_empty() || self.selection.prefill_batch == 0 {
            return Vec::new();
        }
        let mut projection = projection::Projection::new(view, resources, self);
        if !projection.has_prefill_slot() {
            return Vec::new();
        }
        projection.reserve_head(view, self);
        let mut order = queue::Order::new(
            self.qos.as_mut(),
            view,
            &self.cost,
            &self.rules,
            &self.planning.models,
            |q| {
                let eligible = projection.eligible(q);
                if !eligible && let Some(s) = resources {
                    s.queue.observe_block(q.req_id, QueueBlock::Handoff);
                }
                eligible
            },
        );
        let mut out =
            Vec::with_capacity(view.queued.len().min(self.selection.prefill_batch).min(64));
        while out.len() < self.selection.prefill_batch {
            let Some((q, mut directive)) = order.pop(self) else {
                break;
            };
            if (self.qos.is_none() || resources.is_none())
                && q.placed.is_none()
                && view.decode_tiers.iter().any(|d| {
                    d.tier == *q.tier
                        && ((self.qos.is_some() && d.max_seqs == 0)
                            || (d.max_seqs > 0
                                && d.active_seqs.saturating_add(d.reserved_seqs) >= d.max_seqs
                                && d.queued_jobs >= d.healthy_replicas.max(1)))
                })
            {
                if let Some(s) = resources {
                    s.queue.observe_block(q.req_id, QueueBlock::DecodeCapacity);
                }
                continue;
            }
            let diagnostic = resources.is_some_and(|s| s.queue.first_proposal(q.req_id));
            let candidates = diagnostic
                && resources
                    .and_then(|s| s.queue.get(q.req_id))
                    .is_some_and(|e| keel_observability::sampled(e.job.trace_id));
            let decision = projection.place(q, self, candidates);
            if let (Some(qos), Some(group)) = (&mut self.qos, directive.group) {
                let stats = &mut qos.stats[(group.id - 1) as usize];
                match decision {
                    Ok(choice) => {
                        stats.proposed += 1;
                        let interval = qos.config.trace_every;
                        if interval > 0 && stats.proposed.is_multiple_of(interval) {
                            stats.last_sample = Some(projection.sample(q, choice));
                        }
                    }
                    Err(
                        projection::Blocked::Capacity
                        | projection::Blocked::Pages(..)
                        | projection::Blocked::Workspace(..)
                        | projection::Blocked::PageHold
                        | projection::Blocked::Vision,
                    ) => stats.prefill_full += 1,
                    Err(projection::Blocked::Quota | projection::Blocked::GatherBudget) => {
                        stats.quota_blocked += 1
                    }
                    Err(projection::Blocked::Handoff) => stats.handoff_blocked += 1,
                    Err(projection::Blocked::Route) => stats.no_route += 1,
                }
            }
            let choice = match decision {
                Ok(choice) => choice,
                Err(blocked) => {
                    if let Some(s) = resources {
                        s.queue.observe_block(
                            q.req_id,
                            match blocked {
                                projection::Blocked::Route => QueueBlock::NoRoute,
                                projection::Blocked::Capacity => QueueBlock::Capacity,
                                projection::Blocked::Pages(replica, required, available) => {
                                    (s.report_shortage)(
                                        q.req_id,
                                        replica,
                                        PrefillShortage::Quota {
                                            requested: required,
                                            available,
                                        },
                                    );
                                    s.queue
                                        .observe_page_block(q.req_id, replica, required, available);
                                    continue;
                                }
                                projection::Blocked::Workspace(replica, required) => {
                                    (s.report_shortage)(
                                        q.req_id,
                                        replica,
                                        PrefillShortage::Workspace { required },
                                    );
                                    QueueBlock::Workspace
                                }
                                projection::Blocked::PageHold => QueueBlock::PageHold,
                                projection::Blocked::Quota => QueueBlock::Quota,
                                projection::Blocked::GatherBudget => QueueBlock::GatherBudget,
                                projection::Blocked::Vision => QueueBlock::Vision,
                                projection::Blocked::Handoff => QueueBlock::Handoff,
                            },
                        );
                    }
                    continue;
                }
            };
            if resources.is_some_and(|s| s.queue.first_selection(q.req_id)) {
                let sample = projection.sample(q, choice);
                let mut ev = keel_observability::Event::new("qos", "qos.proposal")
                    .req(q.req_id.0)
                    .num("replica", sample.replica.0.into())
                    .num("prefill_candidates", view.replicas.len() as u64)
                    .num("best_candidate_tokens", choice.best_candidate_tokens.into())
                    .num("cumulative_wait_us", sample.wait_us)
                    .num("predicted_queued_work_us", sample.queued_work_us)
                    .num("predicted_insertion_us", sample.insertion_us)
                    .num("predicted_in_flight_us", sample.in_flight_us)
                    .num("predicted_prefill_us", sample.prefill_us)
                    .num("predicted_gather_us", sample.gather_us)
                    .label("predicted_gather_rate", choice.gather_rate)
                    .num("predicted_prefill_rows", choice.remaining.into())
                    .num("predicted_downstream_us", sample.downstream_us)
                    .flag("waits_for_decode", sample.waits_for_decode);
                if let Some(d) = sample.decode {
                    ev = ev.num("decode_replica", d.0.into());
                }
                ev.text("tier", q.tier.as_str()).emit();
            }
            let rep = view.replicas[choice.index];
            let profile = self.cost.profile(rep);
            let timing = rep.load.sched.prefill_timing;
            directive.cost_permille = timing.rate();
            directive.prefill_setup_us = profile.prefill_setup_us;
            // Freeze one additive curve for the lease. Dividing a request
            // into more tickets must not earn it a cheaper service charge.
            directive.cost = profile.step_curve(
                timing,
                choice.remaining.min(rep.capabilities.max_batch_tokens),
            );
            order.project(
                &directive,
                u64::from(q.prompt_tokens.saturating_sub(choice.remaining)),
                choice.remaining,
                rep.capabilities.max_batch_tokens,
            );
            directive.group = choice.group;
            projection.commit(q, choice, self);
            out.push(PrefillPlacement {
                best_candidate_tokens: choice.best_candidate_tokens,
                dispatch: PrefillDispatch {
                    req_id: q.req_id,
                    replica_id: view.replicas[choice.index].id,
                    max_use_pages: choice.max_use_pages,
                    need_boundary: Vec::new(),
                    snapshots: None,
                    extra_pages: self.selection.prefill_extra_pages,
                    directive,
                },
                allow_local: choice.local,
            });
            if !projection.has_prefill_slot() {
                break;
            }
        }
        out
    }
}

impl PrefillPolicy for QosPolicy {
    fn path_cost(&self, work: &keel_router::policy::PathWork<'_>) -> u64 {
        use crate::cost::{DecodeLoad, DecodeWork, HandoffSource, PrefillWork, ProfileKey, Target};
        use keel_router::policy::{ExecutionPath, NativeStage};
        let estimate = self.estimator();
        match work.path {
            ExecutionPath::Managed {
                source,
                destination,
                gather_pages,
                tier,
                suffix_rows,
                projected,
            } => {
                let profile = self.cost.profile(source);
                let share_barrier = self.prefill_share_barrier();
                let group = |t: &keel_router::TierId| {
                    share_barrier
                        .then(|| self.qos.as_ref().and_then(|q| q.config.budget(t.as_str())))
                        .flatten()
                };
                let mut queue = work::Backlog::new(source, self);
                for (t, start, n) in projected {
                    queue.push(group(t), profile.span_ns(source, *start, *n), 0);
                    queue.ready(*n);
                }
                let incoming = profile.span_ns(
                    source,
                    u64::from(work.prompt_tokens.saturating_sub(suffix_rows)),
                    suffix_rows,
                );
                let wait = queue
                    .delay_us(group(tier), incoming, self.prefill.cost_exponent)
                    .max(queue.launch_floor_us(source, profile, suffix_rows));
                let produce = estimate
                    .span_us(source, work.prompt_tokens, suffix_rows, suffix_rows, 0)
                    .saturating_add(u64::from(profile.prefill_setup_us))
                    .saturating_add(wait.max(estimate.gather_us(source, gather_pages)));
                let generate = if source.id == destination.id {
                    estimate.decode_us(destination, work.prompt_tokens, work.max_new_tokens)
                } else {
                    estimate.remote_decode_us(
                        destination,
                        HandoffSource {
                            node: source.node_id,
                            replica: Some(source),
                            location: keel_router::HandoffLocation::OnPrefillGpu,
                        },
                        work.prompt_tokens,
                        work.max_new_tokens,
                        0,
                    )
                };
                produce.saturating_add(generate)
            }
            ExecutionPath::Native {
                source,
                destination,
            } => {
                fn target(stage: NativeStage<'_>) -> Target<'_> {
                    Target {
                        replica: stage.replica,
                        key: ProfileKey {
                            model: &stage.identity.model_id,
                            parallelism: stage.parallelism,
                            device: stage.device,
                            engine: &stage.identity.engine_name,
                            role: stage.role,
                        },
                    }
                }
                let produce = estimate.prefill_work_us(PrefillWork {
                    target: target(source),
                    tokens: work.prefill_tokens,
                    media_units: 0,
                    sharing_streams: source.active,
                    context_tokens: u64::from(work.prompt_tokens)
                        .saturating_sub(work.prefill_tokens),
                    late_rows: 0,
                    draft_rows: 0,
                });
                let step = estimate.decode_step_us(DecodeWork {
                    target: target(destination),
                    load: DecodeLoad {
                        active: destination.active,
                        ..Default::default()
                    },
                    prompt_tokens: work.prompt_tokens,
                });
                let handoff = if source.replica != destination.replica {
                    self.cost.handoff_us
                } else {
                    0
                };
                produce.saturating_add(handoff).saturating_add(
                    step.saturating_mul(u64::from(
                        work.max_new_tokens
                            .saturating_sub(1)
                            .min(self.cost.output_horizon),
                    )),
                )
            }
        }
    }
    fn request_capacity(&self, tier: &keel_router::TierId, offered: u32) -> u32 {
        self.qos.as_ref().map_or(offered, |q| {
            q.config
                .group(tier.as_str())
                .map_or(0, |g| self.planning.request_capacity(g, offered))
        })
    }
    fn accepts_model(&self, model: &str) -> bool {
        self.planning.models.contains(model)
    }

    fn prefill_planning(&self) -> &[keel_router::wire::PrefillPlanning] {
        self.qos.as_ref().map_or(&[], |q| &q.stats)
    }

    fn queue_quotas(&self) -> Vec<(keel_router::TierId, keel_router::queue::QueueQuota)> {
        self.qos
            .iter()
            .flat_map(|q| &q.config.groups)
            .filter(|g| g.queue != Default::default())
            .map(|g| (keel_router::TierId::new(&g.tier), g.queue))
            .collect()
    }

    fn prepare_job(
        &self,
        job: &mut keel_router::PreprocessedJob,
    ) -> Result<(), keel_protocol::ApiError> {
        if !self.accepts_model(&job.model_id) {
            return Err(keel_protocol::ApiError::bad_request(
                "unknown_model",
                "model outside QoS scope",
            ));
        }
        if let Some(qos) = &self.qos {
            qos.prepare(job)?;
        }
        if let Some(check) = &self.rules.admission {
            check(crate::Admission {
                model: &job.model_id,
                tier: &job.tier,
                prompt_tokens: job.tokens.len(),
                max_new_tokens: job.max_new_tokens,
                has_media: !job.media_spans.is_empty(),
            })?;
        }
        Ok(())
    }

    fn prefill_page_ceiling(&self, job: &keel_router::PreprocessedJob) -> Option<u32> {
        let qos = self.qos.as_ref()?;
        let group = qos.group(job.tier.as_str())?;
        qos.config
            .max_admitted_kv_pages
            .into_iter()
            .chain(group.running.max_pages)
            .min()
    }

    fn queue_budget(&self, job: &keel_router::PreprocessedJob) -> Option<Duration> {
        self.qos
            .as_ref()?
            .group(job.tier.as_str())?
            .max_queue_wait_ms
            .map(Duration::from_millis)
    }

    fn prefill_share_barrier(&self) -> bool {
        self.qos
            .as_ref()
            .is_none_or(|q| q.config.prefill_share_barrier)
    }

    fn on_prefill_dispatched(&mut self, cmd: &keel_router::wire::RunPrefillCmd) {
        if let Some(qos) = &mut self.qos {
            qos.dispatched(cmd);
        }
    }

    fn on_prefill_resumed(
        &mut self,
        worker: ReplicaId,
        lease: keel_router::LeaseId,
        prompt: u64,
        cursor: u64,
        directive: keel_router::PrefillRequestDirective,
    ) {
        if let Some(qos) = &mut self.qos {
            qos.resumed(worker, lease, prompt, cursor, directive);
        }
    }

    fn on_prefill_service(&mut self, worker: ReplicaId, group: u32, delta: u64) {
        if let Some(qos) = &mut self.qos {
            qos.record(worker, group, delta);
        }
    }

    fn on_prefill_released(&mut self, worker: ReplicaId, lease: keel_router::LeaseId) {
        if let Some(qos) = &mut self.qos {
            qos.release(worker, lease);
        }
    }

    fn can_skip_vision(
        &self,
        job: &keel_router::PreprocessedJob,
        _replica: &ReplicaState,
        resume: u32,
    ) -> bool {
        job.media_spans.iter().all(|span| span.end_token <= resume)
    }

    fn schedule_prefill(&mut self, view: &PrefillSchedView<'_>) -> Vec<PrefillDispatch> {
        self.plan(view, None)
            .into_iter()
            .map(|p| p.dispatch)
            .collect()
    }

    fn plan_prefill(
        &mut self,
        view: &PrefillSchedView<'_>,
        resources: &PrefillResources<'_>,
    ) -> Vec<PrefillPlacement> {
        self.plan(view, Some(resources))
    }
}
