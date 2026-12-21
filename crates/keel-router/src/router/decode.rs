//! Only tier cursors survive a yield. Snapshot compatibility and free slots
//! again for every window so lease changes and cancellations remain visible.
use super::*;
use crate::policy::{DecodePlacement, DecodeSchedView, QueuedDecodeView};

use crate::policy::MAX_DECODE_BATCH;

impl<P: RouterPolicy> Router<P> {
    pub(super) fn guest_seats(
        &self,
        rep: &ReplicaState,
        source: &crate::policy::DecodeSlotSource,
    ) -> u32 {
        // Stop adding guest work while owner handoffs wait. Existing guests
        // drain normally even on disablement or a smaller admission limit.
        if self.decode_queue.tier_len(&source.owner) > 0 {
            return 0;
        }
        self.resources.get(&rep.id).map_or(0, |resource| {
            let permits = self.available_permits(rep.id).unwrap_or(u32::MAX);
            let handoffs = self
                .cache
                .handoff_capacity(rep.workspace_pool)
                .unwrap_or(u32::MAX);
            source.available(rep, resource, Some(permits.min(handoffs)))
        })
    }

    /// Lead reservations must yield spare seats to already queued handoffs
    /// from either tier. Owner reservations never wait behind guests.
    pub(super) fn permits_early_decode(&self, rep: &ReplicaState, tier: &TierId) -> bool {
        rep.tier.as_ref() == Some(tier)
            || self.policy.decode_slot_sources(tier).iter().any(|s| {
                rep.tier.as_ref() == Some(&s.owner)
                    && self.decode_queue.tier_len(tier) < self.guest_seats(rep, s) as usize
            })
    }

    /// Earlier placements in the same matching window may consume the last
    /// authorized guest slot even when physical capacity remains.
    pub(super) fn accepts_decode_tier(&self, rep: &ReplicaState, tier: &TierId) -> bool {
        rep.tier.as_ref() == Some(tier)
            || self
                .policy
                .decode_slot_sources(tier)
                .iter()
                .any(|s| rep.tier.as_ref() == Some(&s.owner) && self.guest_seats(rep, s) > 0)
    }

    fn plan_decode_window(
        &mut self,
        limit: &mut usize,
        charge: &mut impl FnMut() -> bool,
    ) -> Vec<DecodePlacement> {
        let width = self
            .policy
            .max_decode_batch()
            .clamp(1, MAX_DECODE_BATCH)
            .min(*limit)
            .min(self.decode_queue.len());
        let now = Instant::now();

        let mut queued = Vec::with_capacity(width);
        let mut misses = Vec::new();
        for _ in 0..width {
            if *limit == 0 || self.decode_sweep.is_empty() {
                break;
            }
            *limit = if charge() { 0 } else { *limit - 1 };
            if let Some(entry) = self.decode_queue.next_in_sweep(&mut self.decode_sweep)
                && !self.retiring.contains_key(&entry.job.req_id)
                && entry.location != HandoffLocation::Offloading
            {
                let job = &entry.job;
                let req_id = job.req_id;
                let deadline = self.decode_queue.waits.deadline(req_id);
                if deadline.is_some_and(|at| at <= now) {
                    continue;
                }
                let replicas: Vec<_> = self
                    .cluster
                    .decode_candidates(&job.tier, self.policy.decode_slot_sources(&job.tier))
                    .filter(|r| {
                        self.accepts_decode_tier(r, &job.tier)
                            && self.can_admit_decode(r)
                            && self.has_free_handoff_slot(r)
                            && self.matches_handoff(entry, r)
                    })
                    .collect();
                let sealed = (entry.handoff.sealed_pages as usize).min(job.page_keys.len());
                let view = replicas
                    .first()
                    .filter(|first| replicas.iter().all(|r| r.domain == first.domain))
                    .and_then(|r| self.cache.read_view(&r.domain));
                let local_pages = if let Some(view) = view {
                    if let Some(hits) = self
                        .decode_queue
                        .cached_prefix(req_id, view.epoch, sealed, &replicas)
                    {
                        hits.to_vec()
                    } else {
                        let pools: Vec<_> =
                            replicas.iter().map(|r| (r.id, r.workspace_pool)).collect();
                        misses.push((queued.len(), view, &job.page_keys[..sealed], pools));
                        Vec::new()
                    }
                } else {
                    // Mixed and unknown domains need the per-replica fallback,
                    // including explicit zeroes for unregistered workspaces.
                    self.cache
                        .workspace_chain_prefixes(&job.page_keys[..sealed], &replicas)
                };
                let wait_time = now.saturating_duration_since(entry.enqueued_at);
                if entry.location == HandoffLocation::OnPrefillGpu
                    && let Some(delay) = self.policy.offload_delay()
                    && wait_time < delay
                    && let Some(at) = entry.enqueued_at.checked_add(delay)
                {
                    self.next_offload = Some(self.next_offload.map_or(at, |prior| at.min(prior)));
                }
                queued.push(QueuedDecodeView {
                    job: DecodeJobView {
                        req_id,
                        model_id: &job.model_id,
                        tier: &job.tier,
                        priority: job.priority,
                        prompt_tokens: job.tokens.len() as u32,
                        max_new_tokens: job.max_new_tokens,
                        prefill_node: entry.handoff.prefill_node,
                        prefill_replica: self.cluster.replica(entry.handoff.prefill_replica),
                        location: entry.location,
                        wait_time,
                        policy_meta: &job.policy_meta,
                    },
                    cumulative_wait: self
                        .decode_queue
                        .prior_wait(req_id)
                        .saturating_add(wait_time),
                    remaining_wait: deadline.map(|at| at.saturating_duration_since(now)),
                    replicas,
                    local_pages,
                });
            }
        }
        if queued.is_empty() {
            return Vec::new();
        }
        let mut total_work = 0usize;
        let mut max_work = 0usize;
        for &(_, _, keys, _) in &misses {
            let work = keys.len();
            total_work = total_work.saturating_add(work);
            max_work = max_work.max(work);
        }
        let parallel_work = total_work.saturating_sub(max_work);
        let results = self
            .query_pool
            .map_weighted(misses.len(), parallel_work, |i| {
                let (_, view, keys, pools) = &misses[i];
                view.domain_prefixes(keys, pools, true)
            });
        for ((index, ..), hits) in misses.iter().zip(results) {
            queued[*index].local_pages = hits;
        }
        let mut placements = self.policy.plan_decode(&DecodeSchedView {
            queued: &queued,
            resources: &self.resources,
        });
        // A policy may reorder these requests, but cannot import another
        // request, act twice, or target a replica outside the offered set.
        let mut used = [false; MAX_DECODE_BATCH];
        placements.retain(|p| {
            let Some(i) = queued.iter().position(|q| q.job.req_id == p.req_id) else {
                return false;
            };
            if std::mem::replace(&mut used[i], true) {
                return false;
            }
            let q = &queued[i];
            match p.decision {
                DecodeDecision::Dispatch { replica_id, .. } => {
                    q.replicas.iter().any(|r| r.id == replica_id)
                }
                DecodeDecision::Wait { .. } => true,
            }
        });
        // Move the policy's buffers into the cache once it has finished
        // borrowing the queue. Indices still name the original candidates.
        let updates: Vec<_> = misses
            .into_iter()
            .map(|(i, view, keys, pools)| {
                let q = &mut queued[i];
                (
                    q.job.req_id,
                    crate::queue::CachedWorkspacePrefixes {
                        epoch: view.epoch,
                        sealed: keys.len(),
                        pools,
                        local_hits: std::mem::take(&mut q.local_pages),
                    },
                )
            })
            .collect();
        for (id, cached) in updates {
            self.decode_queue.set_cached_prefix(id, cached);
        }
        placements
    }

    pub(super) fn drive_decode(
        &mut self,
        mut limit: usize,
        charge: &mut impl FnMut() -> bool,
    ) -> bool {
        self.drive_resumes(false);
        // Partial sweeps retain timers for entries already visited. A fresh
        // pass consumes due timers and re-arms only future thresholds.
        if self.decode_sweep.is_empty() || self.decode_queue.is_empty() {
            self.next_offload = None;
        }
        if self.decode_queue.is_empty() {
            self.decode_sweep.clear();
            self.decode_changed = false;
            return false;
        }
        if self.decode_sweep.is_empty() {
            // A saturated tier must not consume every poll slice while an
            // independent tier has a runnable handoff. Sample FIFO per tier.
            self.decode_queue.start_sweep(&mut self.decode_sweep);
        }
        while limit > 0 && !self.decode_sweep.is_empty() && !self.decode_queue.is_empty() {
            for DecodePlacement { req_id, decision } in self.plan_decode_window(&mut limit, charge)
            {
                // An earlier match or reclaim in this window may have
                // consumed the last part of the request's wait budget.
                if self.decode_queue.waits.overdue(req_id, Instant::now()) {
                    self.expire_decode(req_id);
                    continue;
                }
                match decision {
                    DecodeDecision::Dispatch {
                        replica_id,
                        decode_pages,
                    } => {
                        if let Some((plan, available)) =
                            self.try_dispatch_decode(req_id, replica_id, decode_pages)
                        {
                            self.decode_queue.waits.blocked(
                                req_id,
                                "decode_queue",
                                QueueBlock::Workspace,
                            );
                            self.note_shortage(
                                "decode", req_id, replica_id, plan, available, false,
                            );
                            self.request_reclaim(plan);
                            if self.decode_queue.get(req_id).is_some_and(|entry| {
                                self.policy
                                    .offload_after_wait(entry.location, entry.enqueued_at.elapsed())
                            }) && self.try_offload_handoff(req_id)
                            {
                                self.workspace.maintenance = true;
                            }
                        }
                    }
                    DecodeDecision::Wait { offload_p_to_host } => {
                        self.decode_queue.waits.blocked(
                            req_id,
                            "decode_queue",
                            QueueBlock::DecodeCapacity,
                        );
                        if offload_p_to_host && self.try_offload_handoff(req_id) {
                            self.workspace.maintenance = true;
                        }
                    }
                }
            }
        }
        if self.decode_queue.is_empty() {
            self.next_offload = None;
            self.decode_sweep.clear();
        }
        !self.decode_sweep.is_empty() || std::mem::take(&mut self.decode_changed)
    }
}

#[cfg(test)]
mod tests;
