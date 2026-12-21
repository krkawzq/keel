//! Match queued handoffs to physical sequence slots. Early binding remains
//! synchronous and uses the same ranking for a single request.
use super::QosPolicy;
use keel_router::{
    DecodeDecision, DecodeJobView, DecodePlacement, DecodePolicy, DecodeSchedView, DecodeTierView,
    ReplicaId, ReplicaState, resource::ReplicaResource,
};
use keel_router::{QueuedDecodeView, TierId, policy::DecodeSlotSource};
use std::{cmp::Reverse, collections::HashMap, time::Duration};

/// Context threshold (tokens) above which a request enters the long-context regime.
pub(crate) const LONG_CONTEXT_THRESHOLD: u64 = 32_768;
/// Maximum KV context length (tokens) defining a short-context Decode replica
/// (aligned to the 32K CUDA-graph regime boundary).
pub(crate) const SHORT_REGIME_CEILING: u64 = 32_768;

/// Bidirectional regime isolation: steer long prompts (>= 32K) away from active
/// short-context replicas when a long-context peer is available, and steer short
/// prompts (< 32K) away from active long-context replicas when a short/idle peer
/// is available. Idle replicas (`effective_seqs == 0`) never mismatch.
pub(crate) fn regime_mismatch(
    prompt_tokens: u32,
    rep: &ReplicaState,
    has_long_peer: bool,
    has_short_peer: bool,
) -> bool {
    if rep.effective_seqs() == 0 {
        return false;
    }
    if u64::from(prompt_tokens) >= LONG_CONTEXT_THRESHOLD {
        has_long_peer && rep.effective_max_kv_tokens() < SHORT_REGIME_CEILING
    } else {
        has_short_peer && rep.effective_max_kv_tokens() >= LONG_CONTEXT_THRESHOLD
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Score {
    handoff_exhausted: bool,
    kv_pressure: bool,
    overdue: bool,
    regime_mismatch: bool,
    service_us: u64,
    streams: u32,
    local: Reverse<u32>,
    replica: ReplicaId,
}

struct Slots {
    available: u32,
    claimed: u32,
    guest_slots: u32,
    free_pages: u32,
    largest: u32,
    indices: std::ops::Range<usize>,
}

impl Slots {
    fn reserve(&mut self, pages: u32, guest: bool) {
        if guest {
            self.guest_slots -= 1;
        }
        self.available -= 1;
        self.claimed += 1;
        self.free_pages = self.free_pages.saturating_sub(pages);
    }
}

fn candidates<'a>(
    q: &'a QueuedDecodeView<'_>,
    sources: &'a [DecodeSlotSource],
) -> impl Iterator<Item = (&'a ReplicaState, u32)> {
    q.replicas
        .iter()
        .zip(&q.local_pages)
        .filter_map(|(&r, &(id, pages))| {
            (id == r.id
                && r.model_id() == q.job.model_id
                && (r.tier.as_ref() == Some(q.job.tier)
                    || sources.iter().any(|s| r.tier.as_ref() == Some(&s.owner))))
            .then_some((r, pages))
        })
}

impl QosPolicy {
    fn guest_slots(
        &self,
        tier: &TierId,
        rep: &ReplicaState,
        resources: &HashMap<ReplicaId, ReplicaResource>,
    ) -> u32 {
        self.decode_slot_sources(tier)
            .iter()
            .find(|s| rep.tier.as_ref() == Some(&s.owner))
            .zip(resources.get(&rep.id))
            .map_or(0, |(source, resource)| {
                source.available(rep, resource, None)
            })
    }

    fn decode_demand(&self, job: &DecodeJobView<'_>, rep: &ReplicaState, local: u32) -> u32 {
        job.workspace_demand(rep, local, self.selection.decode_extra_pages)
    }

    pub(crate) fn decode_tpot_slo_violated(
        &self,
        tier: &keel_router::TierId,
        rep: &ReplicaState,
    ) -> bool {
        if rep.load.tpot_us == 0 {
            return false;
        }
        self.qos
            .as_ref()
            .and_then(|q| q.group(tier.as_str()))
            .and_then(|g| g.decode.target_tps)
            .is_some_and(|rate| {
                let target_us = 1_000_000_u64 / u64::from(rate.max(1));
                u64::from(rep.load.tpot_us) > target_us
            })
    }

    fn score_decode(
        &self,
        job: &DecodeJobView<'_>,
        rep: &ReplicaState,
        local: u32,
        has_long_peer: bool,
        has_short_peer: bool,
    ) -> Score {
        let pages = self.decode_demand(job, rep, local);
        let kv_pressure = rep.load.free_kv_slots < pages;
        let overdue = self.estimator().decode_overrun_us(rep) > 0;
        let regime_mismatch =
            regime_mismatch(job.prompt_tokens, rep, has_long_peer, has_short_peer);
        let source = crate::cost::HandoffSource {
            node: job.prefill_node,
            replica: job.prefill_replica,
            location: job.location,
        };
        let mut service_us = self.estimator().remote_decode_us(
            rep,
            source,
            job.prompt_tokens,
            job.max_new_tokens,
            local,
        );
        if !kv_pressure
            && !overdue
            && !self.decode_tpot_slo_violated(job.tier, rep)
            && self
                .estimator()
                .width_penalty_us(rep, rep.effective_seqs().saturating_add(1))
                == 0
        {
            let discount = self.estimator().prefix_affinity_discount_us(
                rep,
                source,
                job.prompt_tokens,
                job.max_new_tokens,
                local,
            );
            service_us = service_us.saturating_sub(discount);
        }
        Score {
            handoff_exhausted: rep.free_handoff_slots == 0,
            kv_pressure,
            overdue,
            regime_mismatch,
            service_us,
            streams: rep.effective_seqs(),
            local: Reverse(local),
            replica: rep.id,
        }
    }

    fn rank_decode(
        &self,
        job: &DecodeJobView<'_>,
        rep: &ReplicaState,
        mut score: Score,
        free_pages: u32,
    ) -> Score {
        if score.streams > rep.effective_seqs() {
            // The first seat already paid for its padding. Later seats can fill it.
            let estimator = self.estimator();
            let first = estimator.width_penalty_us(rep, rep.effective_seqs().saturating_add(1));
            let next = estimator.width_penalty_us(rep, score.streams.saturating_add(1));
            let horizon = u64::from(
                job.max_new_tokens
                    .saturating_sub(1)
                    .min(self.cost.output_horizon),
            );
            let delta = next.abs_diff(first).saturating_mul(horizon);
            score.service_us = if next >= first {
                score.service_us.saturating_add(delta)
            } else {
                score.service_us.saturating_sub(delta)
            };
        }
        if let Some(rule) = &self.rules.placement {
            score.service_us = rule(crate::Candidate {
                phase: crate::Phase::Decode,
                model: job.model_id,
                tier: job.tier,
                prompt_tokens: job.prompt_tokens,
                replica: rep.id,
                node: rep.node_id,
                resident_pages: score.local.0,
                active_sequences: score.streams,
                free_pages,
                service_us: score.service_us,
            });
        }
        score
    }

    fn decode_decision(
        &self,
        job: &DecodeJobView<'_>,
        target: Option<ReplicaId>,
    ) -> DecodeDecision {
        match target {
            Some(replica_id) => DecodeDecision::Dispatch {
                replica_id,
                decode_pages: self.selection.decode_extra_pages,
            },
            None => DecodeDecision::Wait {
                offload_p_to_host: self.offload_after_wait(job.location, job.wait_time),
            },
        }
    }

    fn pick_decode(
        &self,
        job: &DecodeJobView<'_>,
        tier_view: &DecodeTierView<'_>,
        admits: impl Fn(&ReplicaState) -> bool,
    ) -> DecodeDecision {
        let eligible: Vec<&ReplicaState> = tier_view
            .replicas
            .iter()
            .copied()
            .filter(|r| {
                self.planning.models.contains(job.model_id)
                    && tier_view.tier == job.tier
                    && r.healthy
                    && !r.is_draining()
                    && r.role.can_decode()
                    && r.model_id() == job.model_id
                    && r.effective_seqs() < r.capabilities.max_seqs
                    && admits(r)
            })
            .collect();
        let has_long_peer = u64::from(job.prompt_tokens) >= LONG_CONTEXT_THRESHOLD
            && eligible.iter().any(|r| {
                let pages = self.decode_demand(job, r, tier_view.local_prefix_pages(r.id));
                r.free_handoff_slots > 0
                    && r.load.free_kv_slots >= pages
                    && (r.effective_seqs() == 0
                        || r.effective_max_kv_tokens() >= LONG_CONTEXT_THRESHOLD)
                    && !self.decode_tpot_slo_violated(job.tier, r)
                    && self.estimator().decode_overrun_us(r) == 0
            });
        let has_short_peer = u64::from(job.prompt_tokens) < LONG_CONTEXT_THRESHOLD
            && eligible.iter().any(|r| {
                let pages = self.decode_demand(job, r, tier_view.local_prefix_pages(r.id));
                r.free_handoff_slots > 0
                    && r.load.free_kv_slots >= pages
                    && r.effective_max_kv_tokens() < SHORT_REGIME_CEILING
                    && !self.decode_tpot_slo_violated(job.tier, r)
                    && self.estimator().decode_overrun_us(r) == 0
            });
        let best = eligible.into_iter().min_by_key(|r| {
            let score = self.score_decode(
                job,
                r,
                tier_view.local_prefix_pages(r.id),
                has_long_peer,
                has_short_peer,
            );
            self.rank_decode(job, r, score, r.load.free_kv_slots)
        });
        self.decode_decision(job, best.map(|r| r.id))
    }
}

impl DecodePolicy for QosPolicy {
    fn decode_slot_sources(&self, tier: &TierId) -> &[DecodeSlotSource] {
        self.qos
            .as_ref()
            .and_then(|state| state.slot_sources.get(tier.as_str()))
            .map_or(&[], Vec::as_slice)
    }

    fn offload_delay(&self) -> Option<Duration> {
        Some(Duration::from_millis(self.selection.offload_wait_ms))
    }

    fn max_decode_batch(&self) -> usize {
        self.selection.decode_window
    }

    fn plan_decode(&mut self, view: &DecodeSchedView<'_>) -> Vec<DecodePlacement> {
        if let [q] = view.queued {
            return vec![DecodePlacement {
                req_id: q.job.req_id,
                decision: self.schedule_with_resources(&q.job, &q.tier_view(), view.resources),
            }];
        }
        let mut queue: Vec<_> = view
            .queued
            .iter()
            .filter(|q| self.planning.models.contains(q.job.model_id))
            .collect();
        if let Some(rule) = &self.rules.queue {
            queue.sort_by_cached_key(|q| {
                let score = rule(crate::QueueEntry {
                    model: q.job.model_id,
                    tier: q.job.tier,
                    phase: crate::Phase::Decode,
                    prompt_tokens: q.job.prompt_tokens,
                    remaining_tokens: q.job.max_new_tokens.saturating_sub(1),
                    waited: q.cumulative_wait,
                    wait_budget_left: q.remaining_wait,
                });
                (score, Reverse(q.cumulative_wait), q.job.req_id)
            });
        } else {
            queue.sort_by_key(|q| {
                (
                    q.remaining_wait.unwrap_or(Duration::MAX),
                    Reverse(q.cumulative_wait),
                    Reverse(q.job.wait_time),
                )
            });
        }
        let width = queue.len();
        // First match against a conservative KV allowance. Otherwise a
        // flexible short prompt can occupy the only workspace that fits
        // a long prompt, even if that workspace has several sequence slots.
        let mut slots = HashMap::new();
        for q in &queue {
            for (r, local) in candidates(q, self.decode_slot_sources(q.job.tier)) {
                let pool = slots.entry(r.id).or_insert_with(|| Slots {
                    available: view.slots(r).min(r.free_handoff_slots),
                    claimed: 0,
                    guest_slots: 0,
                    free_pages: r.load.free_kv_slots,
                    largest: 1,
                    indices: 0..0,
                });
                if r.tier.as_ref() != Some(q.job.tier) {
                    pool.guest_slots = self.guest_slots(q.job.tier, r, view.resources);
                }
                let pages = self.decode_demand(&q.job, r, local);
                if pages <= pool.free_pages {
                    pool.largest = pool.largest.max(pages);
                }
            }
        }
        let mut seats = Vec::new();
        for (&id, pool) in &mut slots {
            let start = seats.len();
            let n = pool.available.min((pool.free_pages / pool.largest).max(1));
            seats.resize(start + (n as usize).min(width), id);
            pool.indices = start..seats.len();
        }
        let mut choices: Vec<Vec<usize>> = Vec::with_capacity(width);
        let mut ranked = Vec::new();
        for q in &queue {
            let job = &q.job;
            let sources = self.decode_slot_sources(q.job.tier);
            let has_long_peer = u64::from(job.prompt_tokens) >= LONG_CONTEXT_THRESHOLD
                && candidates(q, sources).any(|(r, local)| {
                    slots
                        .get(&r.id)
                        .is_some_and(|pool| !pool.indices.is_empty())
                        && r.free_handoff_slots > 0
                        && r.load.free_kv_slots >= self.decode_demand(job, r, local)
                        && (r.effective_seqs() == 0
                            || r.effective_max_kv_tokens() >= LONG_CONTEXT_THRESHOLD)
                        && !self.decode_tpot_slo_violated(job.tier, r)
                        && self.estimator().decode_overrun_us(r) == 0
                });
            let has_short_peer = u64::from(job.prompt_tokens) < LONG_CONTEXT_THRESHOLD
                && candidates(q, sources).any(|(r, local)| {
                    slots
                        .get(&r.id)
                        .is_some_and(|pool| !pool.indices.is_empty())
                        && r.free_handoff_slots > 0
                        && r.load.free_kv_slots >= self.decode_demand(job, r, local)
                        && r.effective_max_kv_tokens() < SHORT_REGIME_CEILING
                        && !self.decode_tpot_slo_violated(job.tier, r)
                        && self.estimator().decode_overrun_us(r) == 0
                });
            ranked.clear();
            for (r, local) in candidates(q, sources) {
                let Some(pool) = slots.get(&r.id) else {
                    continue;
                };
                // Guest rows may only compete for a bounded prefix of
                // the physical seats. Owner rows can use the entire range.
                let mut range = pool.indices.clone();
                if r.tier.as_ref() != Some(job.tier) {
                    range.end = range
                        .end
                        .min(range.start.saturating_add(pool.guest_slots as usize));
                }
                if range.is_empty() {
                    continue;
                }
                let mut score = self.score_decode(job, r, local, has_long_peer, has_short_peer);
                if score.kv_pressure {
                    continue;
                }

                // Approximate each additional slot with this request's own
                // marginal cost. The live lease checks remain authoritative.
                let marginal = self
                    .estimator()
                    .decode_member_us(r, job.prompt_tokens)
                    .saturating_mul(u64::from(
                        job.max_new_tokens
                            .saturating_sub(1)
                            .min(self.cost.output_horizon),
                    ));
                for seat in range {
                    ranked.push((self.rank_decode(job, r, score, r.load.free_kv_slots), seat));
                    score.streams = score.streams.saturating_add(1);
                    score.service_us = score.service_us.saturating_add(marginal);
                }
            }
            // Other claims can occupy at most width - 1 slots, so retaining
            // the best width distinct edges preserves maximum cardinality.
            if ranked.len() > width {
                ranked.select_nth_unstable(width);
                ranked.truncate(width);
            }
            ranked.sort_unstable();
            choices.push(ranked.iter().map(|&(_, seat)| seat).collect());
        }
        let matches = self.rules.assign(seats.len(), &choices);
        let mut planned = Vec::with_capacity(width);
        let mut probes = Vec::new();
        for (row, (q, &seat)) in queue.iter().zip(&matches).enumerate() {
            if let Some(i) = seat {
                // assign validates each seat against this immutable candidate row.
                let target = seats[i];
                let Some(pool) = slots.get_mut(&target) else {
                    continue;
                };
                let Some((rep, local)) = candidates(q, self.decode_slot_sources(q.job.tier))
                    .find(|(r, _)| r.id == target)
                else {
                    continue;
                };
                pool.reserve(
                    self.decode_demand(&q.job, rep, local),
                    rep.tier.as_ref() != Some(q.job.tier),
                );
                planned.push(DecodePlacement {
                    req_id: q.job.req_id,
                    decision: self.decode_decision(&q.job, Some(target)),
                });
            } else if choices[row].is_empty()
                && q.job.wait_time >= Duration::from_millis(500)
                && let decision @ DecodeDecision::Dispatch { replica_id, .. } =
                    self.schedule_with_resources(&q.job, &q.tier_view(), view.resources)
                && slots
                    .get(&replica_id)
                    .is_some_and(|pool| pool.claimed == 0 && pool.available > 0)
                && !probes.iter().any(|&(id, _)| id == replica_id)
            {
                // Give an aged claim one live allocation or reclaim attempt
                // before younger matches take the last seat. Keep those
                // matches as fallbacks subject to the router's live limits.
                probes.push((replica_id, row));
                planned.push(DecodePlacement {
                    req_id: q.job.req_id,
                    decision,
                });
            }
        }
        // Shorter claims may leave additional room. Backfill in priority
        // order and allow a pressured target to trigger targeted reclaim.
        for (row, (q, seat)) in queue.into_iter().zip(matches).enumerate() {
            if seat.is_some() || probes.iter().any(|&(_, i)| i == row) {
                continue;
            }
            let sources = self.decode_slot_sources(q.job.tier);
            let has_long_peer = u64::from(q.job.prompt_tokens) >= LONG_CONTEXT_THRESHOLD
                && candidates(q, sources).any(|(r, local)| {
                    let Some(pool) = slots.get(&r.id) else {
                        return false;
                    };
                    pool.available > 0
                        && r.free_handoff_slots > 0
                        && pool.free_pages >= self.decode_demand(&q.job, r, local)
                        && (r.effective_seqs() == 0
                            || r.effective_max_kv_tokens() >= LONG_CONTEXT_THRESHOLD)
                        && !self.decode_tpot_slo_violated(q.job.tier, r)
                        && self.estimator().decode_overrun_us(r) == 0
                });
            let has_short_peer = u64::from(q.job.prompt_tokens) < LONG_CONTEXT_THRESHOLD
                && candidates(q, sources).any(|(r, local)| {
                    let Some(pool) = slots.get(&r.id) else {
                        return false;
                    };
                    pool.available > 0
                        && r.free_handoff_slots > 0
                        && pool.free_pages >= self.decode_demand(&q.job, r, local)
                        && r.effective_max_kv_tokens() < SHORT_REGIME_CEILING
                        && !self.decode_tpot_slo_violated(q.job.tier, r)
                        && self.estimator().decode_overrun_us(r) == 0
                });
            let target = candidates(q, sources)
                .filter_map(|(r, local)| {
                    let guest = r.tier.as_ref() != Some(q.job.tier);
                    let pool = slots.get(&r.id).filter(|p| p.available > 0)?;
                    if guest && pool.guest_slots == 0 {
                        return None;
                    }
                    let mut score =
                        self.score_decode(&q.job, r, local, has_long_peer, has_short_peer);
                    let claimed = pool.claimed;
                    score.streams = score.streams.saturating_add(claimed);
                    let horizon = q
                        .job
                        .max_new_tokens
                        .saturating_sub(1)
                        .min(self.cost.output_horizon);
                    let marginal = self.estimator().decode_member_us(r, q.job.prompt_tokens);
                    score.service_us = score.service_us.saturating_add(
                        marginal.saturating_mul(u64::from(claimed) * u64::from(horizon)),
                    );
                    let pages = self.decode_demand(&q.job, r, local);
                    score.kv_pressure = pool.free_pages < pages;
                    Some((
                        self.rank_decode(&q.job, r, score, pool.free_pages),
                        pages,
                        guest,
                    ))
                })
                .min()
                .and_then(|(score, pages, guest)| {
                    slots.get_mut(&score.replica)?.reserve(pages, guest);
                    Some(score.replica)
                });
            planned.push(DecodePlacement {
                req_id: q.job.req_id,
                decision: self.decode_decision(&q.job, target),
            });
        }
        planned
    }

    fn schedule_decode(
        &mut self,
        job: &DecodeJobView<'_>,
        tier_view: &DecodeTierView<'_>,
    ) -> DecodeDecision {
        self.pick_decode(job, tier_view, |r| {
            r.tier.as_ref().is_none_or(|t| t == job.tier)
        })
    }

    fn schedule_with_resources(
        &mut self,
        job: &DecodeJobView<'_>,
        tier_view: &DecodeTierView<'_>,
        resources: &HashMap<ReplicaId, ReplicaResource>,
    ) -> DecodeDecision {
        self.pick_decode(job, tier_view, |r| {
            if r.tier.as_ref() == Some(job.tier) {
                resources
                    .get(&r.id)
                    .is_none_or(ReplicaResource::allows_decode)
            } else {
                self.guest_slots(job.tier, r, resources) > 0
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine_mock::MockConfig;
    use keel_router::{
        CacheDomain, HandoffLocation, NodeId, PoolId, ReplicaRole, ReqId, TierId,
        wire::ReplicaLoadReport,
    };

    fn decoder(id: u32, active: u32) -> ReplicaState {
        let mut caps = MockConfig {
            ranks: 4,
            slot_bytes: 1024,
            max_seqs: 128,
            max_batch_tokens: 1024,
            has_boundary: false,
            ..Default::default()
        }
        .capabilities();
        caps.kv_kinds[0].schema.replicated = true;
        caps.extensions = serde_json::json!({
            "spec_width": 4, "max_spec_tokens": 4,
            "adaptive_spec_widths": [[64, 4], [128, 3]]
        });
        ReplicaState {
            parallelism: Default::default(),
            registration: None,
            device: None,
            role_generation: 0,
            pending_role: None,
            id: ReplicaId(id),
            node_id: NodeId(id),
            proc_name: format!("node-{id}"),
            ep_name: "decode".into(),
            role: ReplicaRole::Decode,
            tier: Some(TierId::new("test")),
            domain: CacheDomain::of(&caps),
            capabilities: caps,
            workspace_pool: PoolId(id),
            workspace_regions: vec![],
            load: ReplicaLoadReport {
                replica_id: ReplicaId(id),
                active_seqs: active,
                free_kv_slots: 1024,
                healthy: true,
                ..Default::default()
            },
            reserved_seqs: 0,
            reserved_kv_tokens: 0,
            prefill_work: Default::default(),
            free_handoff_slots: 32,
            healthy: true,
            draining: false,
            admin_draining: false,
            replica_epoch: 0,
            health_state: Default::default(),
        }
    }

    #[test]
    fn ready_contention_has_a_single_turn_ceiling_and_clears_on_service() {
        use crate::scheduling::work::Backlog;
        let mut r = decoder(1, 0);
        r.role = ReplicaRole::Prefill;
        let mut policy = QosPolicy::default();
        policy.cost.default.prefill_setup_us = 500;
        policy.cost.default.prefill_ns_per_token = 10000;
        let mut w = keel_router::cluster::PrefillWork::new(4096, 4096);
        w.service_age = Some(keel_scheduling::turns::ServiceAge {
            started: true,
            wait_ms: 2000,
        });
        r.prefill_work.insert(keel_router::LeaseId(1), w);
        r.load.sched.prefill_next_rows = 512;
        assert_eq!(Backlog::new(&r, &policy).delay_us(None, 1000, 0.), 5620);
        r.load.sched.prefill_next_rows = 0;
        assert_eq!(Backlog::new(&r, &policy).delay_us(None, 1000, 0.), 1);
    }

    #[test]
    fn overdue_prompt_step_cannot_appear_idle_until_its_receipt() {
        use crate::scheduling::work::Backlog;
        let mut r = decoder(1, 0);
        r.role = ReplicaRole::Prefill;
        let policy = QosPolicy::default();
        let mut w = keel_router::cluster::PrefillWork::new(1024, 1024);
        w.submitted = 1024;
        r.prefill_work.insert(keel_router::LeaseId(1), w);
        let predicted = Backlog::new(&r, &policy).issued;
        assert!(predicted > 1);
        r.load.sched.prefill_in_flight_elapsed_us = predicted as u32 + 500_000;
        assert_eq!(Backlog::new(&r, &policy).issued, 500_000);
        r.prefill_work.clear();
        assert_eq!(Backlog::new(&r, &policy).issued, 0);
    }

    #[test]
    fn step_rates_follow_physical_size_and_keep_the_tail_cursor() {
        use crate::cost::{ComputeProfile, CostConfig, PrefillSteps};
        let mut r = decoder(1, 0);
        r.role = ReplicaRole::Prefill;
        let mut c = CostConfig {
            default: ComputeProfile {
                prefill_ns_per_token: 30000,
                context_ns_per_128k: 1000,
                context_setup_ns_per_token: 10,
                prefill_setup_us: 500,
                prefill_steps: Some(PrefillSteps {
                    small_rows: 256,
                    large_rows: 768,
                    small_ns_per_token: 10000,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        c.validate().unwrap();
        let p = c.default;
        let cold = Default::default();
        assert_eq!(p.step_curve(cold, 256).base_ns, 10000);
        assert_eq!(p.step_curve(cold, 512).base_ns, 20000);
        assert_eq!(p.step_curve(cold, 768).base_ns, 30000);
        let t = keel_scheduling::turns::StepTiming {
            cost_permille: 2000,
            samples: 10,
        };
        r.load.sched.prefill_timing = t;
        assert_eq!(p.step_curve(t, 256).base_ns, 10000);
        assert_eq!(p.step_curve(t, 1024).base_ns, 60000);
        let prior = 131_072;
        let ns = p.step_curve(t, 1024).work_ns(prior, 2048)
            + p.step_curve(t, 128).work_ns(prior + 2048, 128);
        assert_eq!(p.span_ns(&r, prior, 2176), ns);
        let e = c.estimator(None);
        assert_eq!(
            e.span_us(&r, prior as u32 + 2176, 2176, 2176, 0),
            ns.div_ceil(1000) + (prior * 10).div_ceil(1000) + 2 * 500
        );
        for steps in [
            (0, 32, 1),
            (32, 32, 1),
            (33, 32, 1),
            (1, 2, 0),
            (1, 2, 30001),
        ] {
            c.default.prefill_steps = Some(PrefillSteps {
                small_rows: steps.0,
                large_rows: steps.1,
                small_ns_per_token: steps.2,
            });
            assert!(c.validate().is_err());
        }
    }

    #[test]
    fn shared_launch_floor_counts_all_ready_rows_up_to_physical_cap() {
        use crate::scheduling::work::Backlog;
        let r = decoder(1, 0);
        let mut p = crate::cost::ComputeProfile::default();
        let mut b = Backlog::default();
        b.ready(128);
        assert_eq!(b.launch_floor_us(&r, p, 64), 0);
        p.prefill_steps = Some(crate::cost::PrefillSteps {
            small_rows: 512,
            large_rows: 1024,
            small_ns_per_token: 5000,
        });
        assert_eq!(b.launch_floor_us(&r, p, 64), 128 * 5);
        b.ready(896);
        assert_eq!(b.launch_floor_us(&r, p, 64), 1024 * 15 - 64 * 5);
        assert_eq!(b.launch_floor_us(&r, p, 1024), 0);
        b.ready(u32::MAX);
        assert_eq!(b.launch_floor_us(&r, p, 64), 1024 * 15 - 64 * 5);
    }

    #[test]
    fn issued_cost_uses_the_combined_launch_size() {
        use crate::scheduling::work::Backlog;
        let mut r = decoder(1, 0);
        r.role = ReplicaRole::Prefill;
        let mut policy = QosPolicy::default();
        policy.cost.default.prefill_steps = Some(crate::cost::PrefillSteps {
            small_rows: 512,
            large_rows: 1024,
            small_ns_per_token: 5000,
        });
        let mut w = keel_router::cluster::PrefillWork::new(512, 512);
        w.submitted = 512;
        r.prefill_work.insert(keel_router::LeaseId(1), w);
        assert_eq!(Backlog::new(&r, &policy).issued, 512 * 5);
        r.prefill_work.insert(keel_router::LeaseId(2), w);
        assert_eq!(Backlog::new(&r, &policy).issued, 1024 * 15);
    }

    #[test]
    fn placement_prices_only_the_tail_intersection_and_owned_gather() {
        use crate::cost::{ComputeProfile, CostConfig};
        let mut r = decoder(1, 0);
        r.role = ReplicaRole::Prefill;
        r.capabilities.replay = Some(keel_engine_protocol::ReplayRequirements {
            groups: vec![keel_engine_protocol::GroupRule {
                window: 0,
                restart_tail: 140,
            }],
            ..Default::default()
        });
        let cost = CostConfig {
            gather_setup_us: 400,
            gather_bytes_per_us: 1024,
            local_gather_bytes_per_us: 2048,
            default: ComputeProfile {
                late_ns_per_token: 40_000,
                prefill_setup_us: 22_000,
                ..Default::default()
            },
            ..Default::default()
        };
        let e = cost.estimator(None);
        assert_eq!(e.span_us(&r, 2048, 1024, 128, 0), 128 * 15);
        assert_eq!(e.span_us(&r, 2048, 192, 128, 0), 128 * 15 + 76 * 40);
        assert_eq!(e.span_us(&r, 3072, 3072, 2049, 0), 2049 * 15 + 2 * 22_000);
        assert_eq!(e.prefill_us(&r, 2049, 0), 2049 * 15 + 2 * 22_000);
        assert_eq!(e.gather_us(&r, 0), 0);
        assert_eq!(e.gather_us(&r, 10), 410);
        assert_eq!(e.local_gather_us(&r, 10), 405);
        let mut p = cost.default;
        p.context_ns_per_128k = 600;
        assert_eq!(p.curve().work_ns(131_072, 1), 15600);
        assert!(p.curve().work_ns(524_288, 64) > p.curve().work_ns(131_072, 64));
    }

    #[test]
    fn parallel_replicas_charge_one_copy_but_shards_and_private_state_add() {
        let mut r = decoder(1, 0);
        let cost = crate::cost::CostConfig {
            remote_bytes_per_us: 1024,
            local_bytes_per_us: 2048,
            ..Default::default()
        };
        assert_eq!(cost.transfer_bytes(&r, 10, false), 10 * 1024);
        assert_eq!(cost.transfer_bytes(&r, 10, true), 14 * 1024);
        let e = cost.estimator(None);
        let source = |node| crate::cost::HandoffSource {
            node,
            replica: None,
            location: HandoffLocation::OnPrefillGpu,
        };
        assert_eq!(
            e.remote_decode_us(&r, source(NodeId(2)), 48, 1, 2),
            14 + cost.handoff_us
        );
        assert_eq!(
            e.remote_decode_us(&r, source(r.node_id), 48, 1, 2),
            7 + cost.handoff_us
        );
        r.capabilities.kv_kinds[0].schema.replicated = false;
        assert_eq!(cost.transfer_bytes(&r, 10, true), 44 * 1024);
        r.capabilities.kv_kinds[0].schema.rank_groups = vec![vec![0, 1], vec![2, 3]];
        assert_eq!(cost.transfer_bytes(&r, 10, true), 24 * 1024);
    }

    #[test]
    fn decode_prices_padded_seats_and_observed_fifth_proposal() {
        let policy = QosPolicy::default();
        let e = policy.estimator();
        let mut r = decoder(1, 8);
        r.capabilities.features.push("masked_padding".into());
        r.capabilities
            .buckets
            .push(keel_engine_protocol::StepBucket {
                mode: keel_engine_protocol::ExecMode::SpecVerify,
                rows: vec![8, 10, 12, 32, 34, 48, 52],
                contexts: vec![],
            });
        r.capabilities.scheduling = keel_engine_protocol::SpeculationHints {
            promoted_width: 5,
            promotion_max_members: 8,
            ..Default::default()
        };
        r.capabilities.extensions["max_spec_tokens"] = serde_json::json!(5);
        r.load.effective_spec_width = 5;
        assert_eq!(e.width_penalty_us(&r, 8), 0);
        assert_eq!(e.width_penalty_us(&r, 9), 1100);
        r.capabilities.scheduling.promotion_max_members = 12;
        assert_eq!(e.width_penalty_us(&r, 9), 100);
        assert_eq!(e.width_penalty_us(&r, 10), 0);
        let tier = TierId::new("test");
        let job = DecodeJobView {
            req_id: ReqId(1),
            model_id: "mock-model",
            tier: &tier,
            priority: 0,
            prompt_tokens: 0,
            max_new_tokens: 2,
            prefill_replica: None,
            prefill_node: NodeId(9),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::ZERO,
            policy_meta: &[],
        };
        let mut seat = policy.score_decode(&job, &r, 0, false, false);
        let first = seat.service_us;
        seat.streams += 1;
        seat.service_us += e.decode_member_us(&r, 0);
        assert_eq!(policy.rank_decode(&job, &r, seat, 1024).service_us, first);
        r.load.effective_spec_width = 4;
        for (batch, loss) in [(32, 0), (33, 100), (34, 0), (47, 100), (48, 0), (49, 300)] {
            assert_eq!(e.width_penalty_us(&r, batch), loss);
        }
        r.capabilities.extensions = serde_json::json!({"spec_width": 0});
        r.capabilities
            .buckets
            .retain(|b| b.mode != keel_engine_protocol::ExecMode::Decode);
        r.capabilities
            .buckets
            .push(keel_engine_protocol::StepBucket {
                mode: keel_engine_protocol::ExecMode::Decode,
                rows: vec![32, 64],
                contexts: vec![],
            });
        assert_eq!(e.width_penalty_us(&r, 33), 3100);
    }

    #[test]
    fn decode_pricing_respects_draft_limits_and_the_fused_ladder() {
        let policy = QosPolicy::default();
        let e = policy.estimator();
        let mut r = decoder(1, 8);
        let caps = &mut r.capabilities;
        caps.features.push("masked_padding".into());
        caps.features
            .push(keel_engine_protocol::FUSED_SPEC_FAST_FEATURE.into());
        caps.extensions["fused_spec_buckets"] = serde_json::json!([1, 2, 4, 8]);
        caps.extensions["max_spec_tokens"] = 5.into();
        caps.scheduling = keel_engine_protocol::SpeculationHints {
            promoted_width: 5,
            promotion_max_members: 12,
            fused_max_members: 8,
            ..Default::default()
        };
        for (mode, rows) in [
            (
                keel_engine_protocol::ExecMode::SpecVerify,
                vec![5, 8, 10, 12],
            ),
            (keel_engine_protocol::ExecMode::SpecDraft, vec![5, 8, 16]),
            (keel_engine_protocol::ExecMode::Decode, vec![6, 12]),
        ] {
            caps.buckets.push(keel_engine_protocol::StepBucket {
                mode,
                rows,
                contexts: vec![],
            });
        }
        r.load.effective_spec_width = 5;
        assert_eq!(e.width_penalty_us(&r, 5), 300);
        assert_eq!(e.width_penalty_us(&r, 9), 1100);
        r.load.tpot_us = 50_000;
        assert_eq!(e.width_penalty_us(&r, 9), 0);
    }

    #[test]
    fn width_loss_prices_reserved_members_row_limits_and_plain_decode() {
        let policy = QosPolicy::default();
        let e = policy.estimator();
        let mut r = decoder(1, 63);
        assert_eq!(e.width_penalty_us(&r, 64), 0);
        assert_eq!(e.width_penalty_us(&r, 65), 1250);
        assert_eq!(e.projected_width_us(&r, 64), 1250);
        let base = e.decode_us(&r, 0, 17);
        r.reserved_seqs = 1;
        assert_eq!(e.decode_us(&r, 0, 17) - base, (100 + 1250) * 16);
        assert_eq!(e.projected_width_us(&r, 65), 0);
        r.load.tpot_us = 30_000;
        assert_eq!(e.decode_us(&r, 0, 2), 30_100);
        r.load.tpot_us = 0;
        r.capabilities.max_batch_tokens = 320;
        r.capabilities.extensions["adaptive_spec_widths"] = serde_json::json!([[96, 4]]);
        assert_eq!(e.width_penalty_us(&r, 65), 1250);
        assert_eq!(e.width_penalty_us(&r, 97), 20_000);
        r.capabilities.extensions["adaptive_spec_widths"] = serde_json::json!([[64, 4], [32, 3]]);
        assert_eq!(e.width_penalty_us(&r, 65), 0);
        r.capabilities.extensions = serde_json::json!({"spec_width": 4});
        assert_eq!(e.width_penalty_us(&r, 65), 0);
    }

    #[test]
    fn a_paused_generation_head_loses_to_a_healthy_peer_without_losing_its_lease() {
        let mut policy = QosPolicy::default();
        let tier = TierId::new("test");
        let mut slow = decoder(1, 1);
        let peer = decoder(2, 8);
        let job = || DecodeJobView {
            req_id: ReqId(1),
            model_id: "mock-model",
            tier: &tier,
            priority: 0,
            prompt_tokens: 256,
            max_new_tokens: 17,
            prefill_replica: None,
            prefill_node: NodeId(9),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::ZERO,
            policy_meta: &[],
        };
        let choose = |policy: &mut QosPolicy, first: &ReplicaState, sibling: bool| {
            let mut replicas = vec![first];
            let mut local_pages = vec![(first.id, 64)];
            if sibling {
                replicas.push(&peer);
                local_pages.push((peer.id, 0));
            }
            let q = QueuedDecodeView {
                job: job(),
                cumulative_wait: Duration::ZERO,
                remaining_wait: None,
                replicas,
                local_pages,
            };
            match policy.schedule_decode(&q.job, &q.tier_view()) {
                DecodeDecision::Dispatch { replica_id, .. } => replica_id,
                _ => panic!("a usable decoder must remain eligible"),
            }
        };
        slow.load.sched.decode_head_elapsed_us = 10_000;
        assert_eq!(choose(&mut policy, &slow, true), slow.id);
        let normal = policy.estimator().decode_us(&slow, 256, 17);
        slow.load.sched.decode_head_elapsed_us = 2_100_000;
        assert_eq!(
            policy.estimator().decode_us(&slow, 256, 17),
            normal + 2_000_000
        );
        assert_eq!(choose(&mut policy, &slow, true), peer.id);
        assert_eq!(choose(&mut policy, &slow, false), slow.id);
        slow.load.sched.decode_head_elapsed_us = 0;
        assert_eq!(choose(&mut policy, &slow, true), slow.id);
    }

    #[test]
    fn warm_prefix_needs_generation_headroom_in_single_matching_and_backfill() {
        let tier = TierId::new("test");
        let mut warm = decoder(1, 0);
        warm.load.free_kv_slots = 3;
        let cold = decoder(2, 4);
        let request = |id| QueuedDecodeView {
            job: DecodeJobView {
                req_id: ReqId(id),
                model_id: "mock-model",
                tier: &tier,
                priority: 0,
                prompt_tokens: 256,
                max_new_tokens: 17,
                prefill_replica: None,
                prefill_node: NodeId(9),
                location: HandoffLocation::OnPrefillGpu,
                wait_time: Duration::ZERO,
                policy_meta: &[],
            },
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&warm, &cold],
            local_pages: vec![(warm.id, 64), (cold.id, 0)],
        };
        let mut policy = QosPolicy::default().with_placement_score(|c| u64::from(c.replica.0));
        for (n, backfill) in [(1, false), (2, false), (2, true)] {
            if backfill {
                policy = policy.with_decode_matcher(|_, rows| vec![None; rows.len()]);
            }
            let queued: Vec<_> = (0..n).map(request).collect();
            let plan = policy.plan_decode(&DecodeSchedView {
                queued: &queued,
                resources: &HashMap::new(),
            });
            assert_eq!(plan.len(), queued.len());
            assert!(plan.iter().all(|p| matches!(
                p.decision,
                DecodeDecision::Dispatch { replica_id, .. } if replica_id == cold.id
            )));
        }
    }

    #[test]
    fn aged_pressure_gets_a_reclaim_attempt_without_hiding_a_short_fallback() {
        let tier = TierId::new("test");
        let mut d = decoder(1, 0);
        d.free_handoff_slots = 1;
        d.load.free_kv_slots = 16;
        let request = |id, prompt_tokens, wait_time| QueuedDecodeView {
            job: DecodeJobView {
                req_id: ReqId(id),
                model_id: "mock-model",
                tier: &tier,
                priority: 0,
                prompt_tokens,
                max_new_tokens: 17,
                prefill_replica: None,
                prefill_node: NodeId(9),
                location: HandoffLocation::OnPrefillGpu,
                wait_time,
                policy_meta: &[],
            },
            cumulative_wait: wait_time,
            remaining_wait: None,
            replicas: vec![&d],
            local_pages: vec![(d.id, 0)],
        };
        let queued = [
            request(1, 256, Duration::from_secs(1)),
            request(2, 8, Duration::ZERO),
        ];
        let plan = QosPolicy::default().plan_decode(&DecodeSchedView {
            queued: &queued,
            resources: &HashMap::new(),
        });
        assert_eq!(plan.len(), 2);
        assert_eq!((plan[0].req_id, plan[1].req_id), (ReqId(1), ReqId(2)));
        assert!(
            plan.iter()
                .all(|p| matches!(p.decision, DecodeDecision::Dispatch { .. }))
        );
    }

    #[test]
    fn single_and_queued_handoffs_prefer_a_sibling_over_a_width_drop() {
        let mut policy = QosPolicy::default();
        let tier = TierId::new("test");
        let sibling = decoder(2, 63);
        let queue = |id, a| QueuedDecodeView {
            job: DecodeJobView {
                req_id: ReqId(id),
                model_id: "mock-model",
                tier: &tier,
                priority: 0,
                prompt_tokens: 256,
                max_new_tokens: 17,
                prefill_replica: None,
                prefill_node: NodeId(9),
                location: HandoffLocation::OnPrefillGpu,
                wait_time: Duration::ZERO,
                policy_meta: &[],
            },
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![a, &sibling],
            local_pages: vec![(ReplicaId(1), 64), (sibling.id, 0)],
        };
        // A local prefix saves 6.5 ms, more than a marginal seat but less than the cliff.
        policy.cost.remote_bytes_per_us = 10;
        let full = decoder(1, 64);
        let q = queue(1, &full);
        assert!(matches!(
            policy.schedule_decode(&q.job, &q.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(2),
                ..
            }
        ));
        let near = decoder(1, 63);
        let placements = policy.plan_decode(&DecodeSchedView {
            queued: &[queue(2, &near), queue(3, &near)],
            resources: &HashMap::new(),
        });
        assert_eq!(placements.len(), 2);
        for replica in [&near, &sibling] {
            assert!(placements.iter().any(|p| matches!(p.decision,
                DecodeDecision::Dispatch { replica_id, .. } if replica_id == replica.id)));
        }
    }

    #[test]
    fn long_context_decode_isolates_short_regime_replica_when_long_peer_exists() {
        let mut policy = QosPolicy::default();
        let tier = TierId::new("test");
        let mut short_rep = decoder(1, 40);
        short_rep.load.active_kv_tokens = 40 * 2_048;
        short_rep.load.max_kv_tokens = 4_096;
        short_rep.load.free_kv_slots = 65_536;

        let mut long_rep = decoder(2, 42);
        long_rep.load.active_kv_tokens = 42 * 16_000;
        long_rep.load.max_kv_tokens = 65_536;
        long_rep.load.free_kv_slots = 65_536;

        let long_job = DecodeJobView {
            req_id: ReqId(10),
            model_id: "mock-model",
            tier: &tier,
            priority: 0,
            prompt_tokens: 65_536,
            max_new_tokens: 17,
            prefill_replica: None,
            prefill_node: NodeId(9),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::ZERO,
            policy_meta: &[],
        };
        let q = QueuedDecodeView {
            job: long_job,
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&short_rep, &long_rep],
            local_pages: vec![(short_rep.id, 64), (long_rep.id, 0)],
        };
        // Even with fewer streams, fewer total KV tokens, and local pages on short_rep,
        // the 64K request must land on long_rep to avoid dragging 40 short requests into regime=2.
        assert!(matches!(
            policy.schedule_decode(&q.job, &q.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(2),
                ..
            }
        ));

        // Short requests (<32K) still prefer the lighter short_rep normally.
        let mut one = q;
        one.local_pages.clear();
        for (tokens, only) in [(2_048, &long_rep), (65_536, &short_rep)] {
            one.job.prompt_tokens = tokens;
            one.replicas = vec![only];
            assert!(matches!(
                policy.schedule_decode(&one.job, &one.tier_view()),
                DecodeDecision::Dispatch { replica_id, .. } if replica_id == only.id
            ));
        }
        let mut short_job = one.job;
        short_job.prompt_tokens = 2_048;
        let q_short = QueuedDecodeView {
            job: short_job,
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&short_rep, &long_rep],
            local_pages: vec![(short_rep.id, 0), (long_rep.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_short.job, &q_short.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(1),
                ..
            }
        ));
    }

    #[test]
    fn decode_step_us_and_width_capacity_calibrate_for_dynamic_k_and_acceptance() {
        let mut cost = crate::cost::CostConfig::default();
        cost.default.decode_step_us = 2_000;
        cost.default.decode_member_us = 100;
        cost.default.kv_ns_per_token = 10;
        let est = cost.estimator(None);

        let mut r = decoder(1, 16);
        r.load.active_kv_tokens = 16 * 32_768;
        r.load.effective_spec_width = 0;
        let plain = est.decode_us(&r, 32_768, 2);
        r.load.effective_spec_width = 4;
        let k4_unobs = est.decode_us(&r, 32_768, 2);
        r.load.effective_spec_width = 2;
        let k2_unobs = est.decode_us(&r, 32_768, 2);
        assert!(k4_unobs > k2_unobs && k2_unobs > plain);

        // At low acceptance (alpha=0.35), K=2 has strictly lower per-token KV cost than K=4.
        r.load.accept_rate_permille = 350;
        r.load.effective_spec_width = 4;
        let k4_low = est.decode_us(&r, 32_768, 2);
        r.load.effective_spec_width = 2;
        let k2_low = est.decode_us(&r, 32_768, 2);
        assert!(k2_low < k4_low);

        // QoS width_capacity recognizes lower per-request Verify cost when Dynamic-K drops K=4->2.
        let mut group = crate::GroupConfig {
            tier: "std".into(),
            ..Default::default()
        };
        group.decode.preempt_batch = 128;
        group.decode.target_tps = Some(100);
        let mut w = crate::Worker::new(ReplicaId(1), ReplicaRole::Decode, None, 128);
        w.spec_width = 4;
        w.adaptive_spec_widths = vec![(64, 4), (128, 3)];
        w.active = 32;
        w.active_decodes = Some(32);
        w.context_tokens = 32 * 32_768;

        let cap_default = group.capacity(&w, &cost);
        w.effective_spec_width = 4;
        w.accept_rate_permille = 600;
        assert_eq!(group.capacity(&w, &cost).normal, cap_default.normal);
        w.accept_rate_permille = 0;
        assert!(group.capacity(&w, &cost).normal < cap_default.normal);
        w.accept_rate_permille = 600;
        w.effective_spec_width = 2;
        let cap_k2 = group.capacity(&w, &cost);
        assert!(
            cap_k2.normal > cap_default.normal,
            "Dynamic-K downshift K=4->2 should increase sustainable QoS normal capacity: k2={} vs default={}",
            cap_k2.normal,
            cap_default.normal
        );

        // At fixed low alpha=0.35, downshifting K=4->2 increases capacity over staying at K=4.
        w.accept_rate_permille = 350;
        w.effective_spec_width = 4;
        let cap_k4_low = group.capacity(&w, &cost);
        w.effective_spec_width = 2;
        let cap_k2_low = group.capacity(&w, &cost);
        assert!(cap_k2_low.normal > cap_k4_low.normal);
    }

    #[test]
    fn multi_turn_prefix_affinity_keeps_warm_replica_within_slo_and_respects_slo_clamp() {
        let mut qos_cfg = crate::QosConfig::default();
        let mut group = crate::GroupConfig {
            tier: "test".into(),
            ..Default::default()
        };
        group.decode.target_tps = Some(100); // target = 10_000 us
        qos_cfg.groups.push(group);
        let mut policy = QosPolicy::default().with_qos(qos_cfg).unwrap();
        let tier = TierId::new("test");
        let mut warm = decoder(1, 33);
        let mut cold = decoder(2, 30);
        // Set realistic 64-token pages and long-context capacity.
        for r in [&mut warm, &mut cold] {
            r.domain.page_tokens = 64;
            r.capabilities.page_tokens = 64;
            r.load.free_kv_slots = 4_096;
            r.load.max_kv_tokens = 131_072;
            r.load.active_kv_tokens = u64::from(r.load.active_seqs) * 65_536;
            r.load.tpot_us = 8_000; // within 10_000 us SLO
        }
        let make_job = || DecodeJobView {
            req_id: ReqId(100),
            model_id: "mock-model",
            tier: &tier,
            priority: 0,
            prompt_tokens: 131_072, // 2048 pages
            max_new_tokens: 32,
            prefill_replica: None,
            prefill_node: NodeId(9),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::ZERO,
            policy_meta: &[],
        };
        // 1. High prefix hit (1900 / 2048 >= 50%) keeps multi-turn 128K session on warm replica
        // despite +3 active sequences.
        let q_warm = QueuedDecodeView {
            job: make_job(),
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&warm, &cold],
            local_pages: vec![(warm.id, 1_900), (cold.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_warm.job, &q_warm.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(1),
                ..
            }
        ));

        // 2. Low prefix hit (< 50%) does not override load balance.
        let q_low_hit = QueuedDecodeView {
            job: make_job(),
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&warm, &cold],
            local_pages: vec![(warm.id, 512), (cold.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_low_hit.job, &q_low_hit.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(2),
                ..
            }
        ));

        // 3. When warm replica violates TPOT SLO (> 10_000 us), affinity discount is disabled
        // and the session moves to the healthy cold replica.
        warm.load.tpot_us = 12_000;
        let q_slo = QueuedDecodeView {
            job: make_job(),
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&warm, &cold],
            local_pages: vec![(warm.id, 1_900), (cold.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_slo.job, &q_slo.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(2),
                ..
            }
        ));
    }

    #[test]
    fn bidirectional_32k_regime_isolation_steers_short_from_long_without_starvation() {
        assert_eq!(SHORT_REGIME_CEILING, 32_768);
        let mut policy = QosPolicy::default();
        let tier = TierId::new("test");

        // Short replica hosts 24K contexts (< 32K regime boundary) with higher stream count.
        let mut short_rep = decoder(1, 30);
        short_rep.load.max_kv_tokens = 24_576;
        short_rep.load.active_kv_tokens = 30 * 16_384;
        short_rep.load.free_kv_slots = 65_536;

        // Long replica hosts 128K contexts (>= 32K) with fewer streams so without bidirectional
        // isolation it would attract short requests.
        let mut long_rep = decoder(2, 10);
        long_rep.load.max_kv_tokens = 131_072;
        long_rep.load.active_kv_tokens = 10 * 65_536;
        long_rep.load.free_kv_slots = 65_536;

        let make_job = |prompt_tokens: u32| DecodeJobView {
            req_id: ReqId(200),
            model_id: "mock-model",
            tier: &tier,
            priority: 0,
            prompt_tokens,
            max_new_tokens: 17,
            prefill_replica: None,
            prefill_node: NodeId(9),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::ZERO,
            policy_meta: &[],
        };

        // 1. Short request (< 32K) steers to short_rep rather than long_rep.
        let q_short = QueuedDecodeView {
            job: make_job(8_192),
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&short_rep, &long_rep],
            local_pages: vec![(short_rep.id, 0), (long_rep.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_short.job, &q_short.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(1),
                ..
            }
        ));

        // 2. Long request (>= 32K) steers to long_rep rather than active 24K short_rep.
        let q_long = QueuedDecodeView {
            job: make_job(65_536),
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&short_rep, &long_rep],
            local_pages: vec![(short_rep.id, 0), (long_rep.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_long.job, &q_long.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(2),
                ..
            }
        ));

        // 3. Zero starvation: when all available replicas are 128K long replicas, a short
        // request is still dispatched immediately rather than rejected or starved.
        let q_all_long = QueuedDecodeView {
            job: make_job(4_096),
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&long_rep],
            local_pages: vec![(long_rep.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_all_long.job, &q_all_long.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(2),
                ..
            }
        ));
    }

    #[test]
    fn long_context_prefers_idle_peer_and_regime_isolation_spills_on_tpot_slo_violation() {
        let mut qos_cfg = crate::QosConfig::default();
        let mut group = crate::GroupConfig {
            tier: "test".into(),
            ..Default::default()
        };
        group.decode.target_tps = Some(100); // target = 10_000 us
        qos_cfg.groups.push(group);
        let mut policy = QosPolicy::default().with_qos(qos_cfg).unwrap();
        let tier = TierId::new("test");

        let mut short_rep = decoder(1, 20);
        short_rep.domain.page_tokens = 64;
        short_rep.capabilities.page_tokens = 64;
        short_rep.load.max_kv_tokens = 4_096;
        short_rep.load.active_kv_tokens = 20 * 4_096;
        short_rep.load.free_kv_slots = 4_096;
        short_rep.load.tpot_us = 6_000;

        let mut idle_rep = decoder(2, 0);
        idle_rep.domain.page_tokens = 64;
        idle_rep.capabilities.page_tokens = 64;
        idle_rep.load.free_kv_slots = 4_096;

        let make_job = |prompt_tokens: u32| DecodeJobView {
            req_id: ReqId(300),
            model_id: "mock-model",
            tier: &tier,
            priority: 0,
            prompt_tokens,
            max_new_tokens: 32,
            prefill_replica: None,
            prefill_node: NodeId(9),
            location: HandoffLocation::OnPrefillGpu,
            wait_time: Duration::ZERO,
            policy_meta: &[],
        };

        // 1. Long request must choose an idle replica over an active short-context replica
        // even when the short replica holds warm prefix pages.
        let q_idle = QueuedDecodeView {
            job: make_job(65_536),
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&short_rep, &idle_rep],
            local_pages: vec![(short_rep.id, 900), (idle_rep.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_idle.job, &q_idle.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(2),
                ..
            }
        ));

        // 2. When the only long-regime peer violates TPOT SLO (> 10_000 us), a long request
        // spills cleanly to a healthy short-regime peer instead of overloading the long peer.
        let mut overloaded_long = decoder(2, 24);
        overloaded_long.domain.page_tokens = 64;
        overloaded_long.capabilities.page_tokens = 64;
        overloaded_long.load.max_kv_tokens = 65_536;
        overloaded_long.load.active_kv_tokens = 24 * 65_536;
        overloaded_long.load.free_kv_slots = 4_096;
        overloaded_long.load.tpot_us = 25_000;

        short_rep.load.active_seqs = 2;
        short_rep.load.active_kv_tokens = 2 * 4_096;
        short_rep.load.tpot_us = 4_000;

        let q_spill_long = QueuedDecodeView {
            job: make_job(65_536),
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&short_rep, &overloaded_long],
            local_pages: vec![(short_rep.id, 0), (overloaded_long.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_spill_long.job, &q_spill_long.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(1),
                ..
            }
        ));

        // 3. Conversely, when the only short-regime peer violates TPOT SLO, a short request
        // spills to a healthy long-regime peer.
        short_rep.load.active_seqs = 48;
        short_rep.load.tpot_us = 18_000;
        overloaded_long.load.active_seqs = 2;
        overloaded_long.load.active_kv_tokens = 2 * 65_536;
        overloaded_long.load.tpot_us = 6_000;
        let q_spill_short = QueuedDecodeView {
            job: make_job(4_096),
            cumulative_wait: Duration::ZERO,
            remaining_wait: None,
            replicas: vec![&short_rep, &overloaded_long],
            local_pages: vec![(short_rep.id, 0), (overloaded_long.id, 0)],
        };
        assert!(matches!(
            policy.schedule_decode(&q_spill_short.job, &q_spill_short.tier_view()),
            DecodeDecision::Dispatch {
                replica_id: ReplicaId(2),
                ..
            }
        ));
    }
}
