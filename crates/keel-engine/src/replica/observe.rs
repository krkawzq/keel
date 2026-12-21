//! Physical execution at the host completion boundary. A mixed ticket has
//! one latency sample regardless of how many sequences share it.
use super::{ActiveSeq, Advance, ExecMode, InFlightTicket, Phase, SeqEnd};
use keel_observability::{self as obs, Event};
use std::time::{Duration, Instant};

/// One probe ends at a policy veto, a successful publish, or an abandoned assembly.
#[derive(Default)]
pub(super) struct Depth2Attempt(bool);

impl Depth2Attempt {
    pub(super) fn start(&mut self) {
        obs::count("keel_engine_depth2_attempted_total", 1);
        self.0 = true;
    }

    pub(super) fn reject(&mut self, reason: &'static str) -> bool {
        if std::mem::take(&mut self.0) {
            obs::count(reason, 1);
        }
        false
    }

    pub(super) fn launched(&mut self) {
        self.0 = false;
        obs::count("keel_engine_depth2_launched_total", 1);
        obs::count("keel_engine_depth2_submitted_total", 1);
    }
}

impl Drop for Depth2Attempt {
    fn drop(&mut self) {
        if self.0 {
            self.reject("keel_engine_depth2_reject_assembly_total");
        }
    }
}

const WORK_HEARTBEAT: Duration = Duration::from_secs(10);

/// Attribute work to the proposal consumed by Verify, even when a neural
/// Draft was already issued. Publish once per ticket, outside the member loop.
#[derive(Default)]
pub(super) struct ProposalTotals {
    pub(super) members: u64,
    pub(super) tested: u64,
    pub(super) accepted: u64,
}

impl ProposalTotals {
    pub(super) fn record(&mut self, tested: u16, accepted: u64) {
        self.members += 1;
        self.tested += u64::from(tested);
        self.accepted += accepted;
    }

    pub(super) fn publish(&self, names: [&'static str; 3]) {
        if self.members != 0 {
            obs::count(names[0], self.members);
            obs::count(names[1], self.tested);
            obs::count(names[2], self.accepted);
        }
    }
}

#[derive(Default)]
pub(super) struct Activity {
    last_report: Option<Instant>,
    last_heartbeat: Option<Instant>,
    prefill_chunks: u64,
    ticket_time: Duration,
    first_submit: Option<Instant>,
    wait: Duration,
    max_gap: Duration,
    first_service: Option<Duration>,
    completed: Option<Instant>,
    steps: u64,
    prefill_rows: u64,
    drafts: u64,
    verified: u64,
    last_ticket: u64,
    peak_batch: usize,
}

impl Activity {
    fn advance(&mut self, now: Instant, advance: Advance, accepted: u16) -> bool {
        self.steps += 1;
        match advance {
            Advance::Prefill { rows, .. } => self.prefill_rows += u64::from(rows),
            Advance::SpecDraft { width } => self.drafts += u64::from(width),
            Advance::SpecVerify { .. } => self.verified += u64::from(accepted),
            Advance::Decode { .. } => {}
        }
        // Avoid a clock comparison per member of every decode batch.
        if (self.steps == 1 || self.steps.is_multiple_of(8))
            && self
                .last_report
                .is_none_or(|last| now.saturating_duration_since(last) >= Duration::from_secs(1))
        {
            self.last_report = Some(now);
            return true;
        }
        false
    }
}

/// Each dependency stops its own clock, including when another gate stays closed.
#[derive(Default)]
pub(super) struct LoadWaits {
    pub transfer: Option<Instant>,
    pub transfer_failed: bool,
    pub shared: bool,
    pub constraint: bool,
}

impl ActiveSeq {
    fn event(&self, name: &'static str) -> Event {
        Event::new("engine", name)
            .req(self.req.id)
            .num("lease", self.lease.0)
            .num("slot", self.slot.into())
            .num("output_epoch", self.epoch.into())
    }

    pub(super) fn observe_admit(&self) {
        if !obs::detail_for(self.req.id) {
            return;
        }
        let stage = match self.phase {
            Phase::Loading if self.load_waits.transfer.is_some() => "kv_load",
            Phase::Loading if self.load_waits.shared || self.load_failed => "waiting_shared",
            Phase::Loading => "waiting_constraint",
            Phase::Prefill { .. } => "prefill",
            _ => "decode",
        };
        self.event("engine.admitted")
            .label("stage", stage)
            .num("matched_pages", self.matched_pages as u64)
            .flag("handoff_resume", self.has_handoff_resume)
            .flag("prefill_only", self.prefill_only)
            .detail()
            .emit();
    }

    pub(super) fn observe_transfer(&mut self, now: Instant) {
        if self.own_prefix_done
            && self.handoff_load_done
            && self.optional_frontier_done
            && let Some(start) = self.load_waits.transfer.take()
        {
            let d = now.saturating_duration_since(start);
            obs::observe("keel_engine_kv_load_seconds", d.as_secs_f64());
            let event = self.event("engine.kv_load").duration("duration_us", d);
            if self.load_waits.transfer_failed || self.own_prefix_failed {
                event
                    .label("error_code", "kv_load_failed")
                    .label("error_stage", "kv_load")
                    .error()
                    .emit();
            } else {
                event
                    .label(
                        "stage",
                        if self.has_handoff_resume {
                            "decode"
                        } else {
                            "prefill"
                        },
                    )
                    .label("outcome", "success")
                    .emit();
            }
        }
    }

    pub(super) fn observe_dependencies(&mut self, now: Instant, shared_done: bool, failed: bool) {
        let d = now.saturating_duration_since(self.loading_since);
        if self.load_waits.shared && (shared_done || failed) {
            self.load_waits.shared = false;
            obs::observe("keel_engine_waiting_shared_seconds", d.as_secs_f64());
            self.event("engine.waiting_shared")
                .duration("duration_us", d)
                .flag("completed", shared_done)
                .emit();
        }
        if self.load_waits.constraint && (self.constraint_compile_done || failed) {
            self.load_waits.constraint = false;
            obs::observe("keel_engine_waiting_constraint_seconds", d.as_secs_f64());
            self.event("engine.waiting_constraint")
                .duration("duration_us", d)
                .flag("completed", self.constraint_compile_done)
                .flag("compile_failed", self.constraint_compile_failed)
                .emit();
        }
    }

    pub(super) fn observe_member(
        &mut self,
        now: Instant,
        submitted_at: Option<Instant>,
        ticket: u64,
        batch: usize,
        advance: Advance,
        accepted: u16,
    ) {
        self.activity.last_ticket = ticket;
        self.activity.peak_batch = self.activity.peak_batch.max(batch);
        let detail_due = self.activity.advance(now, advance, accepted)
            && (self.activity.steps > 1 && obs::indexed() || obs::detail_for(self.req.id));
        if matches!(advance, Advance::Prefill { .. })
            && let Some(start) = submitted_at
        {
            let a = &mut self.activity;
            if a.first_submit.is_none() {
                a.first_service = self
                    .prefill_ready_at
                    .map(|ready| start.saturating_duration_since(ready));
            }
            a.first_submit.get_or_insert(start);
            a.prefill_chunks += 1;
            a.ticket_time += now.saturating_duration_since(start);
            if let Some(last) = a.completed {
                let gap = start.saturating_duration_since(last);
                a.wait += gap;
                a.max_gap = a.max_gap.max(gap);
            }
            a.completed = Some(now);
        }
        // Only completed work advances the heartbeat. Delivery has a separate clock.
        let heartbeat = obs::enabled()
            && now.saturating_duration_since(
                self.activity.last_heartbeat.unwrap_or(self.loading_since),
            ) >= WORK_HEARTBEAT;
        if heartbeat {
            self.activity.last_heartbeat = Some(now);
            self.event("engine.progress")
                .num("ticket", ticket)
                .num("batch_size", batch as u64)
                .num("committed", self.committed)
                .num("generated_tokens", self.generated.into())
                .label(
                    "stage",
                    if matches!(advance, Advance::Prefill { .. }) {
                        "prefill"
                    } else {
                        "decode"
                    },
                )
                .emit();
        } else if detail_due {
            self.event("engine.progress")
                .num("ticket", ticket)
                .num("batch_size", batch as u64)
                .num("committed", self.committed)
                .num("generated_tokens", self.generated.into())
                .label(
                    "stage",
                    if matches!(advance, Advance::Prefill { .. }) {
                        "prefill"
                    } else {
                        "decode"
                    },
                )
                .detail()
                .emit();
        }
    }

    pub(super) fn observe_prefill_grow_starved(&self, now: Instant) {
        obs::count("keel_engine_prefill_grow_starved_total", 1);
        self.event("engine.prefill_grow_starved")
            .num("committed", self.committed)
            .num("prompt_tokens", self.req.tokens.len() as u64)
            .num("missing_pages", self.grow_deficit.into())
            .num("grow_failures", self.grow_exhausted_count.into())
            .num("grow_grants", self.prefill_grow_grants.into())
            .duration(
                "no_progress_us",
                now.saturating_duration_since(self.prefill_progress_at()),
            )
            .warn()
            .emit();
    }

    pub(super) fn observe_release(&self, end: SeqEnd) {
        if !obs::enabled() {
            return;
        }
        let a = &self.activity;
        let mut event = self
            .event("engine.sequence_ended")
            .duration("duration_us", self.loading_since.elapsed())
            .num("steps", a.steps)
            .num("last_ticket", a.last_ticket)
            .num("peak_batch_size", a.peak_batch as u64)
            .num("prefill_rows", a.prefill_rows)
            .num("draft_rows", a.drafts)
            .num("accepted_drafts", a.verified)
            .num("generated_tokens", self.generated.into());
        if let (Some(first), Some(last)) = (a.first_submit, a.completed) {
            event = event
                .num("prefill_chunks", a.prefill_chunks)
                .duration(
                    "prefill_first_submit_us",
                    first.saturating_duration_since(self.loading_since),
                )
                .duration("prefill_after_step_us", last.elapsed())
                .duration("prefill_ticket_us", a.ticket_time)
                .duration("prefill_max_service_gap_us", a.max_gap)
                .duration("prefill_wait_us", a.wait);
            if let Some(wait) = a.first_service {
                event = event.duration("prefill_first_service_wait_us", wait);
            }
        }
        if let Some(build) = option_env!("KEEL_BUILD_REVISION") {
            event = event.text("engine_build", build);
        }
        if let Some(tpot) = self.generation_clock.tpot_us() {
            event = event.num("generation_tpot_us", tpot.into());
        }
        match end {
            SeqEnd::Finished(_) => event.label("outcome", "finished"),
            SeqEnd::Failed => event.label("outcome", "failed").warn(),
            SeqEnd::Cancelled => event.label("outcome", "cancelled"),
            SeqEnd::Preempted => event.label("outcome", "preempted"),
            SeqEnd::Handoff => event.label("outcome", "handoff"),
        }
        .emit();
    }
}

/// Ragged Verify includes one sample row even for members assigned zero proposals.
#[derive(Default)]
pub(super) struct VerifyWidths {
    rows: u64,
    members: u64,
    invalid: bool,
}

impl VerifyWidths {
    pub(super) fn record(&mut self, selected: u16, width: u16, accepted: u16) {
        self.invalid |= !(accepted..=width).contains(&selected);
        self.rows += 1 + u64::from(selected);
        self.members += 1;
    }

    pub(super) fn report(&self) -> u16 {
        if self.invalid || self.members == 0 {
            return 0;
        }
        obs::gauge(
            "keel_engine_adaptive_vw_used",
            self.rows as f64 / self.members as f64,
        );
        obs::count("keel_engine_adaptive_verify_rows_total", self.rows);
        obs::count("keel_engine_adaptive_verify_members_total", self.members);
        ((self.rows + self.members / 2) / self.members).min(u64::from(u16::MAX)) as u16
    }
}

impl InFlightTicket {
    pub(super) fn observe_completed(&self, now: Instant, replica: &super::Replica) {
        let Some(start) = self.submitted_at else {
            return;
        };
        let elapsed = now.saturating_duration_since(start);
        obs::observe("keel_engine_step_duration_seconds", elapsed.as_secs_f64());
        obs::count("keel_engine_batch_members_total", self.members.len() as u64);
        let slow = elapsed >= Duration::from_secs(1);
        let first = self
            .members
            .iter()
            .find(|m| matches!(m.advance, Advance::Prefill { .. }));
        let representative = first.or_else(|| {
            self.members
                .first()
                .filter(|_| self.ticket.0.is_multiple_of(128))
        });
        if slow || representative.is_some_and(|m| obs::detail_for(m.req_id)) {
            let tail = keel_scheduling::kv::effective_late_tail(&replica.caps);
            let mut rows = 0u64;
            let mut late = 0u64;
            for member in &self.members {
                if let Advance::Prefill { rows: n, .. } = member.advance {
                    rows += u64::from(n);
                    if let Some(seq) = replica.active.get(&member.req_id) {
                        late += keel_scheduling::kv::prefill_late_rows(
                            member.prev_upper,
                            n as usize,
                            seq.req.tokens.len() as u64,
                            tail,
                        ) as u64;
                    }
                }
            }
            let name = if slow {
                "engine.slow_step"
            } else if first.is_none() {
                "engine.decode_step"
            } else {
                "engine.prefill_step"
            };
            let mut event = Event::new("engine", name);
            if let Some(member) = representative.or_else(|| self.members.first()) {
                event = event.req(member.req_id);
            }
            let batch = self.members.len();
            let bucket = self.mode.map_or(batch, |mode| {
                if mode == ExecMode::Decode && self.target_vw > 1 {
                    keel_scheduling::speculative::fused_bucket(&replica.caps, batch)
                } else {
                    crate::sched::graph_bucket(&replica.caps, mode, batch)
                }
            });
            let draft_k = self.members.first().map_or(0, |m| match m.advance {
                Advance::SpecDraft { width } => u32::from(width),
                Advance::SpecVerify { max_rows } | Advance::Decode { max_rows } => {
                    max_rows.saturating_sub(1)
                }
                _ => 0,
            });
            let mut event = event
                .num("actual_B", batch as u64)
                .num("bucket_B", bucket as u64)
                .num("draft_K", draft_k.into())
                .num("target_VW", self.target_vw.into())
                .num("ticket", self.ticket.0)
                .num("batch_size", self.members.len() as u64)
                .num("tickets_ahead", self.ahead as u64)
                .flag("auxiliary_ops", self.auxiliary_ops)
                .num("prefill_rows", rows)
                .num("late_rows", late)
                .duration("duration_us", elapsed)
                .label(
                    "mode",
                    match self.mode {
                        Some(ExecMode::Prefill) => "prefill",
                        Some(ExecMode::ChunkedPrefill) => "chunked_prefill",
                        Some(ExecMode::Decode) => "decode",
                        Some(ExecMode::Mixed) => "mixed",
                        Some(ExecMode::SpecDraft) => "spec_draft",
                        Some(ExecMode::SpecVerify) => "spec_verify",
                        None => "ops",
                    },
                );
            if slow {
                if !self.independent {
                    // A pipelined pair can have the same submit-to-complete
                    // latency even when only the head stopped making progress.
                    event = event.duration(
                        "ordered_head_us",
                        now.saturating_duration_since(start.max(replica.progress_since)),
                    );
                }
                event.warn().emit();
            } else {
                event.detail().emit();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_members_preserve_physical_work_without_logging_each_token() {
        let t = Instant::now();
        let mut a = Activity::default();
        assert!(a.advance(
            t,
            Advance::Prefill {
                rows: 337,
                sample: true
            },
            0
        ));
        for _ in 0..15 {
            assert!(!a.advance(t, Advance::SpecDraft { width: 3 }, 0));
            assert!(!a.advance(t, Advance::SpecVerify { max_rows: 4 }, 2));
        }
        assert_eq!(
            (a.steps, a.prefill_rows, a.drafts, a.verified),
            (31, 337, 45, 30)
        );
        assert!(a.advance(
            t + Duration::from_secs(1),
            Advance::Decode { max_rows: 1 },
            0
        ));
        assert!(!a.advance(
            t + Duration::from_secs(1),
            Advance::Decode { max_rows: 1 },
            0
        ));
    }
}
