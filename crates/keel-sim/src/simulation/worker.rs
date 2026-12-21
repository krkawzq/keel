use super::*;
use keel_qos::cost::{DecodeLoad, DecodeWork, Estimator, PrefillWork};
use keel_scheduling::allocation::{ChunkAllocator, ChunkRequest};
use std::collections::HashMap;

struct Running {
    req: Request,
    p_wait: u64,
    position: u32,
    submitted: u32,
}

#[derive(Default)]
pub(super) struct Replica {
    running: Vec<Running>,
    prefill: ChunkAllocator,
    ready: Vec<ChunkRequest>,
    positions: HashMap<u64, usize>,
    pub pending: Option<AdminReplicaRoleReq>,
    pub finish: Option<u64>,
    started: u64,
}

impl Replica {
    pub fn complete(&mut self, now: u64, w: &mut Worker, lanes: &mut [Lane]) -> bool {
        if self.finish == Some(now) {
            self.finish = None;
            if w.role == ReplicaRole::Decode {
                // All members of an issued step see the same completion time.
                let lane = &mut lanes[self.running[0].req.tier];
                lane.metrics
                    .token_gaps(now - self.started, self.running.len() as u64);
            }
            self.running.retain_mut(|run| {
                let lane = &mut lanes[run.req.tier];
                let rows = std::mem::take(&mut run.submitted);
                run.position += rows;
                if w.role == ReplicaRole::Prefill {
                    lane.metrics.prefill_tokens += u64::from(rows);
                    if run.position == run.req.prompt {
                        lane.handoff(run.req, now, run.p_wait);
                        return false;
                    }
                } else if run.position == run.req.output {
                    lane.done += 1;
                    lane.metrics.completion(now - run.req.arrival);
                    return false;
                }
                true
            });
            self.view(w);
        }
        if self.running.is_empty()
            && let Some(op) = self.pending.take()
        {
            w.role = op.role;
            w.tier = op.tier;
            w.generation += 1;
            w.limits = Default::default();
            w.tpot_us = 0;
            self.prefill = Default::default();
            return true;
        }
        false
    }

    fn view(&self, w: &mut Worker) {
        w.active = self.running.len() as u32;
        w.context_tokens = 0;
        w.queued_tokens = 0;
        for run in &self.running {
            if w.role == ReplicaRole::Decode {
                w.context_tokens += u64::from(run.req.prompt) + u64::from(run.position);
            } else {
                w.context_tokens += u64::from(run.position);
                w.queued_tokens += u64::from(run.req.prompt - run.position);
            }
        }
        if w.active == 0 {
            w.tpot_us = 0;
        }
    }

    fn schedule(&mut self, now: u64, delay: u64) -> Result<(), String> {
        self.started = now;
        self.finish = Some(now.checked_add(delay.max(1)).ok_or("step time overflow")?);
        Ok(())
    }

    pub fn decode(
        &mut self,
        now: u64,
        w: &mut Worker,
        lane: &mut Lane,
        s: &Scenario,
        est: Estimator<'_>,
    ) -> Result<(), String> {
        let slots = decode_limit(w) as usize;
        while self.pending.is_none()
            && self.running.len() < slots
            && let Some(req) = lane.start_decode(s.qos.selection.decode_window, now)
        {
            if req.output == 1 {
                lane.done += 1;
                lane.metrics.completion(now - req.arrival);
            } else {
                self.running.push(Running {
                    req,
                    position: 1,
                    submitted: 0,
                    p_wait: 0,
                });
            }
        }
        self.view(w);
        if self.running.is_empty() || now == s.duration_us {
            return Ok(());
        }
        for run in &mut self.running {
            run.submitted = 1;
        }
        let step = est
            .decode_step_us(DecodeWork {
                target: w.target(w.role),
                prompt_tokens: 0,
                load: DecodeLoad {
                    active: w.active,
                    kv_tokens: w.context_tokens,
                    ..Default::default()
                },
            })
            .max(1);
        w.tpot_us = step.min(u64::from(u32::MAX)) as u32;
        self.schedule(now, step)
    }

    pub fn prefill(
        &mut self,
        w: &mut Worker,
        lanes: &mut [Lane],
        round: &mut Round<'_>,
    ) -> Result<(), String> {
        let s = round.scenario;
        let profile = w.profile(&s.cost);
        let curve = profile.curve();
        let step_ns = curve
            .work_ns(0, w.max_batch_tokens)
            .saturating_add(u64::from(profile.prefill_setup_us) * 1000);
        let slots = w.limits.prefill.unwrap_or(w.max_seqs).min(w.max_seqs);
        if self.pending.is_none()
            && w.active < slots
            && round.remaining > 0
            && round.windows.iter().any(|&n| n != 0)
        {
            let mut free = ActivePrefills {
                requests: slots - w.active,
                pages: w.limits.prefill_pages.unwrap_or(u32::MAX),
            };
            let mut used = vec![ActivePrefills::default(); lanes.len()];
            for run in &self.running {
                let pages = run.req.prompt.div_ceil(s.page_tokens);
                let group = &mut used[run.req.tier];
                group.requests += 1;
                group.pages = group.pages.saturating_add(pages);
                free.pages = free.pages.saturating_sub(pages);
            }
            let mut pool = RunningPool::new(
                free,
                s.qos
                    .groups
                    .iter()
                    .enumerate()
                    .map(|(i, g)| (g.running, used[i], lanes[i].p.len > 0)),
            );
            while round.remaining > 0 && self.running.len() < slots as usize {
                let choice = if s.qos.prefill_share_barrier {
                    lanes
                        .iter()
                        .enumerate()
                        .filter(|(i, l)| round.windows[*i] > 0 && l.p.len > 0)
                        .filter_map(|(i, l)| {
                            l.p.best(&s.qos.groups[i], round.now, curve, step_ns, |n| {
                                pool.allows(i, n.div_ceil(s.page_tokens))
                            })
                            .map(|key| (i, key))
                        })
                        .min_by_key(|&(i, _)| {
                            (
                                round.service.service(i).to_bits(),
                                round.region.fraction((i + 1) as u32) == Some(0),
                                std::cmp::Reverse(s.qos.groups[i].priority),
                            )
                        })
                } else {
                    lanes
                        .iter()
                        .enumerate()
                        .filter(|(i, l)| round.windows[*i] > 0 && l.p.len > 0)
                        .filter_map(|(i, l)| {
                            l.p.best_ranked(&s.qos.groups[i], round.now, curve, step_ns, |n| {
                                pool.allows(i, n.div_ceil(s.page_tokens))
                            })
                            .map(|(key, rank, id)| (i, key, rank, id))
                        })
                        .min_by_key(|&(i, _, rank, id)| {
                            (rank, std::cmp::Reverse(s.qos.groups[i].priority), id)
                        })
                        .map(|(i, key, ..)| (i, key))
                };
                let Some((i, key)) = choice else { break };
                let lane = &mut lanes[i];
                let req = lane.p.pop(key, s.page_tokens);
                pool.charge(i, req.prompt.div_ceil(s.page_tokens));
                lane.demand.unbound_prefills += 1;
                round.windows[i] -= 1;
                round.remaining -= 1;
                if s.qos.prefill_share_barrier {
                    let cap = lane.directive.chunk_limit().min(w.max_batch_tokens);
                    round.service.charge(
                        i,
                        curve.work_ns(u64::from(req.cached), req.remaining().min(cap)),
                    );
                }
                self.running.push(Running {
                    p_wait: round.now - req.arrival,
                    position: req.cached,
                    req,
                    submitted: 0,
                });
            }
        }
        if self.running.is_empty() {
            return Ok(());
        }
        self.view(w);
        self.ready.clear();
        self.positions.clear();
        for (i, r) in self.running.iter().enumerate() {
            self.positions.insert(r.req.id, i);
            self.ready.push(ChunkRequest {
                id: r.req.id,
                start: u64::from(r.position),
                remaining: r.req.prompt - r.position,
                directive: PrefillRequestDirective {
                    cost: curve,
                    group: s
                        .qos
                        .prefill_share_barrier
                        .then(|| {
                            lanes[r.req.tier]
                                .directive
                                .group
                                .map(|g| round.region.local(g))
                        })
                        .flatten(),
                    ..lanes[r.req.tier].directive
                },
            });
        }
        let profile = w.profile(&s.cost);
        let batch = self.prefill.plan_window(
            w.max_batch_tokens,
            w.max_seqs as usize,
            s.page_tokens,
            &self.ready,
            s.prefill,
        );
        let mut total = 0u64;
        let mut context_rows = 0u64;
        for a in &batch {
            let i = self
                .positions
                .remove(&a.id)
                .ok_or("invalid or duplicate allocation")?;
            let r = &mut self.running[i];
            if a.rows == 0 || a.rows > r.req.prompt - r.position {
                return Err("invalid chunk".into());
            }
            r.submitted = a.rows;
            context_rows += u64::from(a.rows) * u64::from(r.position);
            total += u64::from(a.rows);
            round.ledger.record(
                w.id.0,
                r.req.tier,
                curve.work_ns(u64::from(r.position), a.rows),
            );
        }
        if total == 0 || total > u64::from(w.max_batch_tokens) {
            return Err("invalid batch".into());
        }
        self.prefill.submitted(&batch);
        let duration = round.estimator.prefill_work_us(PrefillWork {
            target: w.target(w.role),
            tokens: total,
            media_units: 0,
            sharing_streams: 0,
            context_tokens: context_rows / total,
            late_rows: 0,
            draft_rows: 0,
        });
        self.schedule(
            round.now,
            duration.saturating_add(u64::from(profile.prefill_setup_us)),
        )
    }
}
