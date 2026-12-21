//! Output validation gates release without keeping a sequence runnable.

use super::{ActiveSeq, Phase, RawTokenLogprob, Replica, ReplicaError, Request, StreamFinish};
use keel_render::OutputError;
use keel_stream::Feedback;
use std::time::{Duration, Instant};

const OUTPUT_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(super) enum Validation {
    #[default]
    Open,
    Waiting(Instant),
    Accepted,
    Failed(Box<ReplicaError>),
}

impl Validation {
    pub(super) fn deliver(
        &mut self,
        req: &Request,
        epoch: u32,
        tokens: &[u32],
        scores: &[Option<RawTokenLogprob>],
        finish: Option<StreamFinish>,
    ) -> bool {
        if let Some(reason) = finish
            && reason != StreamFinish::Abort
            && req.output.waits_for_feedback()
        {
            // A rejected append can mean that Retry or Stop is already in flight.
            *self = Self::Waiting(Instant::now() + OUTPUT_TIMEOUT);
            req.output.finish_batch(epoch, tokens, scores, reason)
        } else if !tokens.is_empty() {
            if scores.is_empty() {
                req.output.append(epoch, tokens)
            } else {
                req.output.append_with_logprobs(epoch, tokens, scores)
            }
        } else {
            true
        }
    }
}

impl ActiveSeq {
    pub(super) fn fail_validation(&mut self, error: OutputError) {
        self.fail_after_drain(ReplicaError::Output(error));
    }

    pub(super) fn fail_after_drain(&mut self, error: ReplicaError) {
        if self.phase != Phase::Released {
            self.phase = Phase::Fenced;
        }
        self.failed = true;
        if !self.handoff_saving {
            self.output_frontier = super::OutputFrontierState::Done;
        }
        self.pending_shared_tickets.clear();
        self.pending_retry = None;
        self.pending_finish = None;
        self.validation = Validation::Failed(Box::new(error));
    }

    pub(super) fn expire_validation(&mut self, now: Instant) {
        if matches!(self.validation, Validation::Waiting(deadline) if now >= deadline) {
            keel_observability::Event::new("engine", "engine.validation_timeout")
                .req(self.req.id)
                .num("lease", self.lease.0)
                .num("output_epoch", self.epoch.into())
                .error()
                .emit();
            self.fail_validation(OutputError {
                code: "output_feedback_timeout",
                message: "timed out waiting for output validation",
                internal: true,
            });
        }
    }
}

impl Replica {
    // Local preemption can place the producer back in the queue before stream feedback arrives.
    fn queued_feedback(&mut self, id: u64, fb: Feedback) {
        let Some(index) = self
            .queued
            .iter()
            .position(|q| q.req.id == id && !q.prefill_only && !q.emitted_history.is_empty())
        else {
            return;
        };
        let q = &mut self.queued[index];
        match fb {
            Feedback::Retry { req, epoch, from }
                if req == id
                    && q.epoch.checked_add(1) == Some(epoch)
                    && from <= q.emitted_history.len()
                    && from < q.req.max_new_tokens as usize =>
            {
                let n = q.emitted_history.len() - from;
                q.req.tokens.truncate(q.req.tokens.len() - n);
                q.emitted_history.truncate(from);
                q.req.sampling.seed = super::retry_seed(q.req.sampling.seed, epoch);
                q.epoch = epoch;
                self.retry_stats.retries += 1;
                self.retry_stats.discarded_tokens += n as u64;
            }
            Feedback::Fail { req, error, .. } if req == id => {
                let q = self.queued.remove(index).unwrap();
                self.notices.push(super::Notice::Failed {
                    id,
                    error: ReplicaError::Output(error),
                    usage: q.prior_usage,
                });
            }
            Feedback::Stop { req, at } if req == id && at <= q.emitted_history.len() => {
                let mut q = self.queued.remove(index).unwrap();
                q.emitted_history.truncate(at);
                self.notices.push(super::Notice::Finished {
                    id,
                    reason: StreamFinish::Stop,
                    outputs: at as u32,
                    tokens: q.emitted_history,
                    usage: q.prior_usage,
                    physical_depth: 0,
                    confirmed_tokens: 0,
                });
            }
            _ => return,
        }
        self.cache_notify.notify();
    }

    pub fn next_output_deadline(&self) -> Option<Instant> {
        self.active
            .values()
            .filter_map(|s| match s.validation {
                Validation::Waiting(deadline) => Some(deadline),
                _ => None,
            })
            .min()
    }

    /// Apply feedback before releasing the lease. Only the next epoch can reopen generation.
    pub fn feedback(&mut self, id: u64, fb: Feedback) {
        // Inactive imports do not own this writer. A parser retry from the
        // incumbent invalidates its frozen image before any rewind is staged.
        if let Some(s) = self.active.get(&id)
            && s.held()
        {
            if matches!(s.motion.as_deref(), Some(super::cuts::Motion::Inactive(_))) {
                return;
            }
            if !s.prefill_only
                && (s.live_cut() || matches!(s.validation, Validation::Waiting(_)))
                && matches!(&fb, Feedback::Retry { req, epoch, .. }
                if *req == id && s.epoch.checked_add(1) == Some(*epoch))
            {
                if matches!(s.validation, Validation::Waiting(_)) {
                    // The terminal batch reached the writer before sealing began.
                    self.active.get_mut(&id).unwrap().motion = None;
                } else if let Some(p) = self.pending_cut.as_mut() {
                    p.revoked.push(id);
                } else if self.thaw(id).is_err() {
                    if let Some(seq) = self.active.get_mut(&id) {
                        seq.fail_after_drain(ReplicaError::Invalid("failed to revoke frozen cut"));
                    }
                    return;
                }
            }
        }
        let Some(seq) = self.active.get_mut(&id) else {
            self.queued_feedback(id, fb);
            return;
        };
        if seq.prefill_only
            || (seq.phase == Phase::Released && !seq.preempted)
            || seq.cancelled
            || seq.failed
            || matches!(seq.validation, Validation::Accepted)
        {
            return;
        }
        match fb {
            Feedback::Stop { req, at } if req == id && at <= seq.emitted.len() => {
                if seq.phase != Phase::Released {
                    seq.phase = Phase::Fenced;
                }
                seq.preempted = false;
                seq.pending_retry = None;
                seq.pending_finish = Some(StreamFinish::Stop);
                seq.generated = at as u32;
                seq.emitted.truncate(at);
                seq.validation = Validation::Accepted;
            }
            Feedback::Done { req }
                if req == id && matches!(seq.validation, Validation::Waiting(_)) =>
            {
                seq.validation = Validation::Accepted;
            }
            Feedback::Fail { req, error, .. } if req == id => seq.fail_validation(error),
            Feedback::Retry { req, epoch, from }
                if req == id
                    && seq.epoch.checked_add(1) == Some(epoch)
                    && seq.pending_retry.is_none() =>
            {
                if from > seq.emitted.len() || from >= seq.req.max_new_tokens as usize {
                    seq.fail_validation(OutputError {
                        code: "output_retry_boundary",
                        message: "no valid generation budget at the requested retry boundary",
                        internal: false,
                    });
                    self.cache_notify.notify();
                    return;
                }
                self.retry_stats.retries += 1;
                self.retry_stats.discarded_tokens += (seq.emitted.len() - from) as u64;
                keel_observability::Event::new("engine", "engine.retry_accepted")
                    .req(id)
                    .num("output_epoch", epoch.into())
                    .num("discarded_tokens", (seq.emitted.len() - from) as u64)
                    .emit();
                if seq.phase != Phase::Released {
                    seq.phase = Phase::Fenced;
                }
                seq.cancel_suffix_build();
                seq.epoch = epoch;
                seq.constraint_pending = false;
                seq.constraint_in_self_loop = false;
                seq.generation_clock = Default::default();
                seq.pending_retry = Some((epoch, from));
                seq.pending_finish = None;
                seq.validation = Validation::Open;
                self.constraint_async.drop_queued_prepare(id);
                self.constraint_async.cancel_in_flight_prepare(
                    id,
                    keel_engine_protocol::CancelReason::ValidationStop,
                );
                if let Some(client) = self.client.as_mut()
                    && let Err(lost) = self.constraint_async.flush_cancels(client)
                {
                    self.handle_dead(lost);
                    return;
                }
            }
            _ => return,
        }
        // The owner can deliver feedback after this poll's last step submission.
        self.cache_notify.notify();
    }
}

impl ActiveSeq {
    pub(super) fn retry_in_place(&self) -> bool {
        self.external_cache || (self.replayed_emitted_len == 0 && !self.preempted)
    }

    /// A retained sample is pending input. An empty suffix may require replay
    /// of the last shared prompt page into a private mapping.
    fn retry_cut(&self, keep: usize, page: usize) -> (usize, bool) {
        let prompt = self.req.tokens.len();
        let swap = keep == 0
            && prompt.is_multiple_of(page)
            && (self.has_handoff_resume || self.queued_seal_pages >= prompt / page);
        let cursor = if swap {
            prompt - page
        } else {
            prompt + keep - 1
        };
        (cursor, swap)
    }
}

impl Replica {
    /// Check before acknowledging the retry so the stream can report its
    /// original validation error without rewinding the execution ledger.
    pub fn supports_output_retry(&self, id: u64, keep: usize) -> bool {
        let (Some(seq), Some(adapter), Some(client)) =
            (self.active.get(&id), &self.replay, &self.client)
        else {
            return true;
        };
        if !seq.retry_in_place() || seq.req.tokens.is_empty() || keep > seq.emitted.len() {
            return true;
        }
        let (cursor, _) = seq.retry_cut(keep, self.caps.page_tokens as usize);
        adapter.supports_retry(client.extensions(), &seq.req.media, cursor as u64)
    }

    /// Rewind only after the last old-epoch ticket has drained. Keep the lease and
    /// physical page grants, including when the handoff token finished before Acquire.
    pub(super) fn advance_output_validation(&mut self, can_resume: bool) {
        use crate::planning::SlotOp;

        let page = self.caps.page_tokens as usize;
        let now = Instant::now();
        let mut rewound_ids = Vec::new();
        for seq in self.active.values_mut() {
            seq.expire_validation(now);
            if !can_resume
                || seq.held()
                || seq.phase != Phase::Fenced
                || seq.in_flight != 0
                || seq.handoff_saving
                || !seq.retry_in_place()
                || !seq.pending_seals.is_empty()
                || !seq.own_prefix_done
                || !seq.handoff_load_done
                || !seq.optional_frontier_done
                || !seq.pending_shared_tickets.is_empty()
            {
                continue;
            }
            let Some((epoch, keep)) = seq.pending_retry.take() else {
                continue;
            };
            if !seq.has_sampled || keep > seq.emitted.len() || seq.req.tokens.is_empty() {
                seq.fail_validation(OutputError {
                    code: "output_retry_boundary",
                    message: "cannot restore output boundary",
                    internal: true,
                });
                continue;
            }

            let slot = seq.slot;
            let (cursor, swapped_prompt_page) = seq.retry_cut(keep, page);
            if let (Some(adapter), Some(client)) = (&self.replay, &self.client)
                && !adapter.supports_retry(client.extensions(), &seq.req.media, cursor as u64)
            {
                seq.fail_validation(OutputError {
                    code: "output_retry_boundary",
                    message: "engine cannot restore the requested retry window",
                    internal: false,
                });
                continue;
            }
            seq.req.sampling.seed = super::retry_seed(seq.req.sampling.seed, epoch);
            seq.publication_rejected = false;
            seq.emitted.truncate(keep);
            seq.generated = keep as u32;
            seq.has_sampled = keep != 0;
            if keep == 0 && seq.seal_conflicted && seq.queued_seal_pages == 0 {
                // Imported pages are private. A rewind can overwrite the last
                // prompt page once the old protected watermark is lowered.
                seq.matched_pages = seq.matched_pages.min(cursor / page);
            }
            seq.drafted = false;
            seq.drafted_width = 0;
            seq.draft_queued = false;
            seq.verify_in_flight = false;
            seq.draft_tokens.clear();
            seq.suffix_stream = None;
            seq.suffix_gate = Default::default();
            seq.suffix = None;
            seq.constraint_pending = false;
            seq.constraint_in_self_loop = false;
            seq.last_prefill_chunk = 0;
            seq.pending_finish = None;
            seq.validation = Validation::Open;
            seq.restore_plan = None;
            rewound_ids.push(seq.req.id);

            let position = cursor as u64;
            let (prev_tokens, prev_count) = if keep == 0 {
                seq.pending_logprob = None;
                // A complete prompt page may already be shared with other leases. Replay
                // it into a private decode page, requesting growth if no spare is present.
                if swapped_prompt_page && !seq.detached_prompt_page {
                    seq.matched_pages = seq.matched_pages.min(cursor / page);
                    let last = cursor / page;
                    seq.detached_prompt_page =
                        seq.page_tables.first().is_some_and(|t| t.len() > last);
                    for table in &mut seq.page_tables {
                        if table.len() > last {
                            table.swap_remove(last);
                        }
                    }
                    // Swapping out a shared prompt slot shifts local table indices relative
                    // to the directory lease; keep subsequent generated pages private.
                    seq.seal_conflicted = true;
                }
                seq.prefill_ready_at = Some(std::time::Instant::now());
                seq.last_prefill_done = None;
                seq.phase = Phase::Prefill { next: position };
                super::tail_prev_tokens(&seq.req.tokens[..cursor], &[])
            } else {
                seq.phase = Phase::Running;
                super::tail_prev_tokens(&seq.req.tokens, &seq.emitted)
            };
            seq.committed = position;
            seq.upper = position;
            let keep_pages = (position as usize) / page;
            seq.pending_decode_spans.retain(|&(_, p), _| p < keep_pages);

            // A discarded handoff or swapped shared prompt page needs fresh private mappings
            // and a reset protected watermark before replay.
            let reacquire = keep == 0 && (seq.has_handoff_resume || swapped_prompt_page);
            if !seq.acquired_on_engine || reacquire {
                seq.read_only_pages = seq.shared_prefix();
                seq.staged_ops.clear();
                if seq.acquired_on_engine && reacquire {
                    // A detached page can be borrowed before replay gets KV.
                    // Release the old generation ahead of all member maps.
                    self.pending_slot_releases.push(slot);
                    seq.acquired_on_engine = false;
                }
                seq.staged_ops.push(SlotOp::Acquire {
                    slot,
                    sampling: seq.req.sampling.clone(),
                    max_new_tokens: seq.req.max_new_tokens,
                    extra: seq.req.extra.clone(),
                });
                for (ki, &kind) in self.every_kinds.iter().enumerate() {
                    let pages = &seq.page_tables[ki];
                    seq.sent_pages[ki] = pages.len();
                    if pages.len() != 0 {
                        pages.install(
                            &mut seq.staged_ops,
                            slot,
                            kind,
                            self.kv_pool.engine_pool_id(kind),
                            0,
                            seq.read_only_pages,
                        );
                    }
                }
            }
            seq.staged_ops.push(SlotOp::Truncate {
                slot,
                position,
                prev_tokens,
                prev_count,
                rng_stream: seq.req.sampling.seed,
            });
        }
        for id in rewound_ids {
            self.constraint_async.drop_queued_prepare(id);
            self.constraint_async
                .cancel_in_flight_prepare(id, keel_engine_protocol::CancelReason::ValidationStop);
        }
        if let Some(client) = self.client.as_mut()
            && let Err(lost) = self.constraint_async.flush_cancels(client)
        {
            self.handle_dead(lost);
        }
    }
}
