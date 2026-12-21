//! Local and router-owned grants converge after validation and transfer submission.
//! Activation must be infallible once a copy can be writing into the granted slots.
use super::*;

pub(super) enum Owner {
    Local {
        waiting_shared: bool,
        frontier_tier: Option<keel_pages::FrontierTier>,
    },
    External {
        first_token: Option<u32>,
        first_token_logprob: Option<TokenLogprob>,
        pending: HashSet<TicketId>,
        failed: bool,
    },
}

#[derive(Default)]
pub(super) struct PrivateSlots {
    pub state: HashMap<KindId, SlotRef>,
    boundary: HashMap<KindId, VecDeque<SlotRef>>,
}

pub(super) struct Grant {
    pub cut_import: bool,
    pub transfer_start: Instant,
    pub owner: Owner,
    pub lease: LeaseId,
    pub salt: KeySalt,
    pub keys: Vec<Key>,
    pub matched: usize,
    pub protected_pages: usize,
    pub page_tables: Vec<PageTable>,
    pub private: PrivateSlots,
    pub boundary_grant: Option<BoundaryGrant>,
    pub boundary: Vec<(KindId, SlotRef)>,
    pub restore_pos: Option<u64>,
    pub plan: keel_scheduling::kv::RestorePlan,
    pub load_ticket: Option<TicketId>,
    pub own_prefix_done: bool,
    pub handoff_load_done: bool,
    pub optional_frontier_done: bool,
    pub frontier_capture: bool,
    pub defer_page_tables: bool,
}

impl PendingReq {
    pub(super) fn new(
        req: Request,
        prefill_only: bool,
        handoff: Option<Handoff>,
        epoch: u32,
    ) -> Self {
        Self {
            bypassed: false,
            req,
            prefill_only,
            handoff,
            epoch,
            prior_usage: Usage::default(),
            emitted_history: Vec::new(),
            enqueued_at: Instant::now(),
            prefill_directive: PrefillRequestDirective::default(),
        }
    }
}

impl Replica {
    pub(super) fn check_request(&self, req: &Request) -> Result<(), ReplicaError> {
        if self.profile_change_pending()
            || self.needs_profile_restore()
            || self.kv_pool.extent_mutating()
        {
            return Err(ReplicaError::Busy("profile activation"));
        }
        if self.draining || self.stalled() || self.recovery.in_progress() {
            return Err(ReplicaError::Draining);
        }
        if self.kv_pool.binding_fenced() {
            return Err(ReplicaError::Busy("KV workspace has unconfirmed DMA"));
        }
        if let Some(lost) = &self.dead {
            return Err(ReplicaError::Dead(lost.clone()));
        }
        if req.tokens.is_empty() {
            return Err(ReplicaError::Invalid("request prompt cannot be empty"));
        }
        if req.tokens.len().saturating_add(req.max_new_tokens as usize)
            > self.caps.max_context_tokens() as usize
        {
            return Err(ReplicaError::Invalid("request exceeds context capacity"));
        }
        if self.active.contains_key(&req.id) || self.queued.iter().any(|q| q.req.id == req.id) {
            return Err(ReplicaError::Duplicate(req.id));
        }
        Ok(())
    }

    pub(super) fn private_slots(&self, slots: &[(KindId, SlotRef)]) -> PrivateSlots {
        let mut private = PrivateSlots::default();
        for &(kind, slot) in slots {
            if self.boundary_kinds.contains(&kind) {
                private.boundary.entry(kind).or_default().push_back(slot);
            } else {
                private.state.entry(kind).or_insert(slot);
            }
        }
        private
    }

    pub(super) fn activate(&mut self, slot: u32, pending: PendingReq, grant: Grant) {
        let req = pending.req;
        let req_id = req.id;
        let replayed_emitted_len = pending.emitted_history.len();
        let mut pending_shared_tickets = HashSet::new();
        let mut load_failed = false;
        let mut local_frontier_tier = None;
        let mut external_first_token = None;
        let mut first_token_logprob = None;
        let external_cache = matches!(&grant.owner, Owner::External { .. });
        let waiting_shared = match grant.owner {
            Owner::Local {
                waiting_shared,
                frontier_tier,
            } => {
                let original_prompt = req.tokens.len().saturating_sub(replayed_emitted_len);
                self.cache.set_lease_prompt_full_pages(
                    grant.lease,
                    (original_prompt / self.caps.page_tokens as usize) as u32,
                );
                local_frontier_tier = frontier_tier;
                waiting_shared
            }
            Owner::External {
                first_token,
                first_token_logprob: lp,
                pending,
                failed,
            } => {
                external_first_token = first_token;
                first_token_logprob = lp;
                pending_shared_tickets = pending;
                load_failed = failed;
                failed || !pending_shared_tickets.is_empty()
            }
        };

        let handoff_token = pending
            .handoff
            .as_ref()
            .map(|h| h.first_token)
            .or(external_first_token);
        let has_handoff_resume = handoff_token.is_some();
        let snapshot = self.hybrid_snapshot(
            &grant.private.state,
            &req,
            pending.prefill_only,
            has_handoff_resume,
            grant.frontier_capture,
        );
        let mut staged_ops =
            Vec::with_capacity(2 + grant.page_tables.len() + self.handoff_kinds.len());
        staged_ops.push(SlotOp::Acquire {
            slot,
            sampling: req.sampling.clone(),
            max_new_tokens: req.max_new_tokens,
            extra: req.extra.clone(),
        });
        let mut sent_pages = Vec::with_capacity(grant.page_tables.len());
        if grant.defer_page_tables {
            sent_pages.resize(grant.page_tables.len(), 0);
        } else {
            for (&kind, table) in self.every_kinds.iter().zip(&grant.page_tables) {
                if table.len() != 0 {
                    table.install(
                        &mut staged_ops,
                        slot,
                        kind,
                        self.kv_pool.engine_pool_id(kind),
                        0,
                        grant.protected_pages,
                    );
                }
                sent_pages.push(table.len());
            }
        }

        let plan = grant.plan;
        let mut seq = ActiveSeq {
            motion: None,
            activity: Default::default(),
            generation_clock: Default::default(),
            req,
            prefill_only: pending.prefill_only,
            external_cache,
            slot,
            epoch: pending.epoch,
            phase: Phase::Admitting,
            lease: grant.lease,
            salt: grant.salt,
            matched_pages: grant.protected_pages,
            read_only_pages: grant.protected_pages,
            sealed_pages: grant.matched,
            queued_seal_pages: grant.matched,
            flushed_key: grant.matched.checked_sub(1).map(|i| grant.keys[i]),
            page_keys: grant.keys,
            sealed_incarnation: None,
            seal_conflicted: grant.protected_pages > grant.matched,
            terminal_confirmed_tokens: 0,
            pending_decode_spans: HashMap::new(),
            page_tables: grant.page_tables,
            detached_prompt_page: false,
            sent_pages,
            state_slots: grant.private.state,
            boundary_pool: grant.private.boundary,
            boundary_grant: grant.boundary_grant,
            pending_seals: VecDeque::new(),
            committed: 0,
            upper: 0,
            in_flight: 0,
            has_sampled: false,
            drafted: false,
            drafted_width: 0,
            draft_queued: false,
            verify_in_flight: false,
            last_prefill_chunk: 0,
            draft_tokens: Vec::new(),
            suffix_stream: None,
            suffix_gate: Default::default(),
            suffix: None,
            suffix_cancel: None,
            generated: replayed_emitted_len as u32,
            emitted: pending.emitted_history,
            replayed_emitted_len,
            prior_usage: pending.prior_usage,
            staged_ops,
            incoming_handoff: pending.handoff,
            external_first_token,
            pending_logprob: first_token_logprob,
            has_handoff_resume,
            own_load_ticket: grant.load_ticket,
            own_prefix_done: grant.own_prefix_done,
            own_prefix_failed: false,
            prefix_loaded_watermark: if grant.own_prefix_done {
                grant.matched as u32
            } else {
                0
            },
            pending_shared_tickets,
            handoff_load_done: grant.handoff_load_done,
            optional_frontier_done: grant.optional_frontier_done,
            optional_timeout: false,
            frontier_capture: grant.frontier_capture,
            local_frontier_tier,
            terminal_pages_published: false,
            output_frontier: OutputFrontierState::Idle,
            replan_boundary_slots: grant.boundary,
            loading_since: Instant::now(),
            load_waits: Default::default(),
            prefill_ready_at: None,
            last_prefill_done: None,
            load_failed,
            acquired_on_engine: false,
            kv_loaded_emitted: false,
            handoff_saving: false,
            snapshot,
            grow_in_flight: false,
            grow_exhausted: false,
            grow_retry_after: None,
            grow_retry_count: 0,
            grow_deficit: 0,
            grow_exhausted_count: 0,
            prefill_grow_grants: 0,
            preempted: false,
            cancelled: false,
            failed: false,
            pending_finish: None,
            validation: Validation::Open,
            publication_rejected: false,
            pending_retry: None,
            enqueued_at: pending.enqueued_at,
            prefill_directive: pending.prefill_directive,
            restore_plan: None,
            lead_progress: None,
            constrained: false,
            constraint_compile_done: true,
            constraint_compile_failed: false,
            constraint_host_cursor: false,
            constraint_in_self_loop: false,
            constraint_pending: false,
            constraint_prepare_start: None,
            slow_constraint: false,
        };

        if let Some(position) = handoff_token
            .map(|_| seq.req.tokens.len() as u64)
            .or(grant.restore_pos)
        {
            self.stage_frontier_loads(
                Resume {
                    slot,
                    prefix: &seq.req.tokens[..position as usize],
                    first_token: handoff_token,
                    rng_stream: seq.req.sampling.seed,
                },
                &seq.state_slots,
                &mut seq.staged_ops,
            );
            seq.committed = position;
            seq.upper = position;
            seq.restore_plan = Some(plan);
        } else {
            seq.stage_prefix_restore(&mut *self.policy, &self.kv_pool, &self.caps, plan);
        }
        // Import restores the matcher and cursor as one transaction.
        let compile = if grant.cut_import {
            keel_constraints::runtime::ActivateCompileStatus::NoCompile
        } else {
            self.constraint_async
                .activate_compile(req_id, &seq.req.extra, handoff_token.as_slice())
        };
        let waiting_constraint = match compile {
            keel_constraints::runtime::ActivateCompileStatus::NoCompile => {
                seq.constrained = !self.constraint_async.supports_async_compile()
                    && !seq.req.extra.is_empty()
                    && keel_engine_protocol::generation::GenerationOptions::decode(&seq.req.extra)
                        .is_ok_and(|opts| opts.constraint.is_some());
                false
            }
            keel_constraints::runtime::ActivateCompileStatus::Ready {
                ok,
                host_cursor,
                in_self_loop,
            } => {
                seq.constrained = true;
                seq.constraint_compile_done = true;
                seq.constraint_compile_failed = !ok;
                seq.constraint_host_cursor = host_cursor;
                seq.constraint_in_self_loop = ok && host_cursor && in_self_loop;
                false
            }
            keel_constraints::runtime::ActivateCompileStatus::Waiting => {
                seq.constrained = true;
                seq.constraint_compile_done = false;
                true
            }
        };
        if waiting_shared
            || !grant.own_prefix_done
            || !grant.handoff_load_done
            || !grant.optional_frontier_done
            || waiting_constraint
            || seq.constraint_compile_failed
        {
            seq.phase = Phase::Loading;
            seq.load_waits = observe::LoadWaits {
                transfer: (!grant.own_prefix_done
                    || !grant.handoff_load_done
                    || !grant.optional_frontier_done)
                    .then_some(grant.transfer_start),
                shared: waiting_shared && !load_failed,
                constraint: waiting_constraint,
                ..Default::default()
            };
        } else {
            seq.loads_ready(&mut self.notices);
        }
        seq.observe_admit();
        self.maybe_start_async_suffix_build(&mut seq);
        self.slot_to_req.insert(slot, req_id);
        self.active.insert(req_id, seq);
    }
}

impl ActiveSeq {
    pub(super) fn lease_cursor(&self, mapped_pages: usize) -> u32 {
        mapped_pages as u32 + u32::from(self.detached_prompt_page)
    }

    #[inline]
    pub(super) fn service_age(&self, at: Instant) -> keel_scheduling::turns::ServiceAge {
        let since = self.prefill_progress_at();
        keel_scheduling::turns::ServiceAge {
            started: self.last_prefill_done.is_some(),
            wait_ms: if self.in_flight == 0 {
                at.saturating_duration_since(since)
                    .as_millis()
                    .min(u128::from(u32::MAX)) as u32
            } else {
                0
            },
        }
    }

    pub(super) fn can_chain_draft(&self) -> bool {
        // The producer consumes at least one token. A speculative successor
        // needs room for a proposal and its anchor.
        self.verify_in_flight
            && self.in_flight == 1
            && self.phase == Phase::Running
            && self.req.max_new_tokens.saturating_sub(self.generated) > 2
            && !self.cancelled
            && !self.failed
            && !self.constraint_pending
            && !self.constraint_host_cursor
            && !self.suffix.as_ref().is_some_and(|d| d.pending)
    }

    pub(super) fn view(&self, at: Instant, chain_wave: bool, host_draft: bool) -> SeqView<'_> {
        SeqView {
            id: self.req.id,
            slot: self.slot,
            phase: self.phase,
            committed: self.committed,
            upper: self.upper,
            in_flight: self.in_flight,
            can_chain_draft: chain_wave && self.can_chain_draft(),
            drafted: !self.verify_in_flight && (self.drafted || (self.draft_queued && !host_draft)),
            drafted_width: self.drafted_width,
            has_sampled: self.has_sampled,
            generated: self.generated,
            max_new_tokens: self.req.max_new_tokens,
            tokens: &self.req.tokens,
            media: &self.req.media,
            prompt_len: self.req.tokens.len() as u64,
            priority: self.req.priority,
            prefill_only: self.prefill_only,
            service_age: self.service_age(at),
            wait_ms: at
                .saturating_duration_since(self.enqueued_at)
                .as_millis()
                .min(u128::from(u64::MAX)) as u64,
            prefill_directive: self.prefill_directive,
            constraint_pending: self.constraint_pending,
            constraint_host_cursor: self.constraint_host_cursor,
            constraint_in_self_loop: self.constraint_in_self_loop,
        }
    }

    /// Resume only after every required write into the granted slots has completed.
    /// Shared prefix credits can be acknowledged independently before this point.
    pub(super) fn loads_ready(&mut self, notices: &mut Vec<Notice>) {
        let waited = self.phase == Phase::Loading;
        let ticket = self.own_load_ticket.take();
        if !self.kv_loaded_emitted
            && (waited || self.has_handoff_resume || (self.external_cache && ticket.is_some()))
        {
            notices.push(Notice::KvLoaded {
                req_id: self.req.id,
                ticket,
                handoff_pulled: self.has_handoff_resume,
                ok: true,
            });
        }
        self.kv_loaded_emitted = true;

        let (first, lp) = match self.incoming_handoff.take() {
            Some(mut h) => (Some(h.first_token), h.first_token_logprob.take()),
            None => (
                self.external_first_token.take(),
                self.pending_logprob.take(),
            ),
        };
        let Some(first) = first else {
            debug_assert!(self.committed < self.req.tokens.len() as u64);
            self.prefill_ready_at = Some(Instant::now());
            self.phase = Phase::Prefill {
                next: self.committed,
            };
            return;
        };
        if self.generated >= self.req.max_new_tokens {
            self.phase = Phase::Fenced;
            self.pending_finish = Some(StreamFinish::Length);
            return;
        }
        self.emitted.push(first);
        self.generated += 1;
        self.has_sampled = true;
        let reason = handoff_first_token_finish(
            &self.req.sampling,
            first,
            self.generated,
            self.req.max_new_tokens,
        );
        self.publication_rejected |= !self.validation.deliver(
            &self.req,
            self.epoch,
            &[first],
            &[lp.as_ref().map(to_raw_logprob)],
            reason,
        );
        self.pending_logprob = lp;
        self.phase = if let Some(reason) = reason {
            self.pending_finish = Some(reason);
            Phase::Fenced
        } else {
            Phase::Running
        };
    }

    /// Rebuild the logical plan when policy reduces the cursor. The physical
    /// write fence still covers all matched pages, including replayed rows.
    pub(super) fn stage_prefix_restore(
        &mut self,
        policy: &mut dyn BatchPolicy,
        pool: &KvPool,
        caps: &Capabilities,
        mut plan: keel_scheduling::kv::RestorePlan,
    ) {
        self.committed = 0;
        self.upper = 0;
        let mut cursor = if caps.replay.is_some() {
            plan.cursor
        } else {
            0
        };
        if !self.replan_boundary_slots.is_empty() {
            let cut = keel_scheduling::kv::prefix_restore_pos(
                caps,
                plan.protected_end,
                plan.prompt_len,
                true,
            );
            let aligned = caps
                .replay
                .as_ref()
                .is_none_or(|p| cut.is_multiple_of(p.alignment.max(1)));
            if aligned
                && !self
                    .req
                    .media
                    .iter()
                    .any(|m| u64::from(m.span.0) < cut && cut < u64::from(m.span.1))
            {
                cursor = cut;
            }
        }
        if cursor > 0 {
            let hit = PrefixHit {
                position: cursor,
                without_snapshot: if caps.replay.is_some() {
                    plan.cursor
                } else {
                    0
                },
                snapshots: if cursor == plan.protected_end {
                    &self.replan_boundary_slots
                } else {
                    &[]
                },
            };
            let view = self.view(self.loading_since, false, false);
            let decision = match policy.resume(&view, &hit) {
                RestorePlan::Snapshot(_) | RestorePlan::AllSnapshots
                    if hit.snapshots.is_empty() =>
                {
                    RestorePlan::Fresh
                }
                decision => decision,
            };
            if decision == RestorePlan::Truncate {
                cursor = hit.without_snapshot;
            }
            if cursor > 0 && !self.stage_decision(pool, decision, cursor) {
                cursor = 0;
            }
        }
        if cursor != plan.cursor {
            plan = keel_scheduling::kv::RestorePolicy::from_caps(caps).prefix_only(
                plan.prompt_len,
                plan.protected_end,
                cursor,
            );
        }
        self.committed = cursor;
        self.upper = cursor;
        self.restore_plan = Some(plan);
    }

    fn stage_decision(&mut self, pool: &KvPool, decision: RestorePlan, cursor: u64) -> bool {
        let resume = Resume {
            slot: self.slot,
            prefix: &self.req.tokens[..cursor as usize],
            first_token: None,
            rng_stream: self.req.sampling.seed,
        };
        match decision {
            RestorePlan::Fresh => return false,
            RestorePlan::Truncate => {
                let (prev_tokens, prev_count) = tail_prev_tokens(resume.prefix, &[]);
                self.staged_ops.push(SlotOp::Truncate {
                    slot: resume.slot,
                    position: cursor,
                    prev_tokens,
                    prev_count,
                    rng_stream: resume.rng_stream,
                });
            }
            RestorePlan::Snapshot(kind) => {
                let Some(&(_, src)) = self.replan_boundary_slots.iter().find(|&&(k, _)| k == kind)
                else {
                    return false;
                };
                self.staged_ops
                    .push(resume.load(kind, pool.engine_pool_id(kind), src, false));
            }
            RestorePlan::AllSnapshots => {
                for &(kind, src) in &self.replan_boundary_slots {
                    self.staged_ops
                        .push(resume.load(kind, pool.engine_pool_id(kind), src, false));
                }
            }
        }
        true
    }
}
