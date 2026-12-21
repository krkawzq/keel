//! Native scheduling. One published stream lives through its decision and
//! terminal receipt, even when publication to the output has already closed.
use crate::{EngineSession, Notice, Output, runtime::*};
use ipc::codec;
use keel_engine_protocol::*;
use keel_render::FinishReason as Finish;
use keel_stream::{Feedback, RawTokenLogprob};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    os::fd::BorrowedFd,
    time::Instant,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Queued,
    Published,
    Accepted,
}
struct Stream {
    queued_at: Instant,
    last_progress: Option<Instant>,
    role: ExecutionRole,
    transfer: Option<TransferId>,
    template: Option<RequestStart>,
    history: Vec<u32>,
    retry: Option<usize>,
    ended: Option<(RequestOutcome, RequestUsage)>,
    initial: u32,
    start_size: usize,
    credited: u32,
    ledger: Ledger,
    phase: Phase,
    sequence: u64,
    count: u32,
    bytes: u64,
    limit: Credit,
    budget: u32,
    score: bool,
    auto: bool,
    cancel: Option<CancelReason>,
    cancel_by: Option<Instant>,
    terminal: bool,
    unconsumed: VecDeque<(u32, u64)>,
}
impl Stream {
    fn report_failure(&self, f: &StructuredFailure) {
        let attempt = self.ledger.attempt;
        let mut ev = keel_observability::Event::new("engine", "engine.native_failure")
            .req(attempt.request_id as u64)
            .num("attempt", attempt.dispatch_gen.into())
            .num("output_epoch", attempt.output_epoch.into())
            .num("fault_code", f.code.into())
            .num("fault_domain", f.domain.to_wire().into())
            .num("fault_scope", f.scope.to_wire().into())
            .flag("retryable", f.retryable);
        if let Some(rank) = f.rank {
            ev = ev.num("rank", rank.into());
        }
        ev.error().emit();
    }

    fn terminal(&mut self, result: RequestOutcome, usage: RequestUsage, out: &mut Vec<Notice>) {
        if self.terminal {
            return;
        }
        self.terminal = true;
        let attempt = self.ledger.attempt;
        match result {
            RequestOutcome::Cancelled | RequestOutcome::Error => {
                self.ledger.abort_epoch(self.ledger.current().output_epoch)
            }
            RequestOutcome::ProducedCut => {}
            _ => {
                self.ledger.finish(
                    attempt.output_epoch,
                    match result {
                        RequestOutcome::Eos => Finish::Eos,
                        RequestOutcome::Length => Finish::Length,
                        _ => Finish::Stop,
                    },
                );
            }
        }
        out.push(Notice::Terminal {
            attempt,
            outcome: result,
            usage,
        });
    }
    fn consume(&mut self, retained: u32, committed: u32) -> Result<Option<Credit>, RejectReason> {
        if !self.ledger.consume(retained, committed) {
            return Err(RejectReason::Invalid);
        }
        let mut changed = false;
        while let Some(&(end, bytes)) = self.unconsumed.front() {
            if end > retained {
                break;
            }
            self.unconsumed.pop_front();
            self.limit.cumulative_tokens = self
                .limit
                .cumulative_tokens
                .checked_add(u64::from(end) - self.sequence_base())
                .ok_or(RejectReason::Invalid)?;
            self.limit.cumulative_bytes = self
                .limit
                .cumulative_bytes
                .checked_add(bytes)
                .ok_or(RejectReason::Invalid)?;
            self.credited = end;
            changed = true;
        }
        Ok(changed.then_some(self.limit))
    }
    fn sequence_base(&self) -> u64 {
        self.credited.into()
    }
}

pub struct RequestReplica {
    session: Option<EngineSession>,
    registration: Registration,
    shutdown: Shutdown,
    wake: Wake,
    streams: BTreeMap<StreamId, Stream>,
    by_id: HashMap<u128, StreamId>,
    starts: VecDeque<RingCommand>,
    priority: VecDeque<RingCommand>,
    side: Sideband,
    retiring: Vec<(AttemptId, StreamId, Option<TransferId>)>,
    draining: bool,
    lost: bool,
    token_window: u64,
    byte_window: u64,
    queued_bytes: usize,
    send_first: bool,
}
impl RequestReplica {
    pub fn new(session: EngineSession) -> Result<Self, OpenError> {
        let ExecutionSpec::Request(spec) = &session.client.plan.execution else {
            return Err(OpenError::Unsupported("expected request scheduler".into()));
        };
        let limits = session.client.effective_limits();
        let token_window = limits
            .max_unconsumed_tokens
            .min(256)
            .max(u64::from(spec.max_delta_tokens));
        let byte_window = limits.max_unconsumed_bytes.min(1 << 20);
        if spec.max_delta_tokens == 0
            || token_window > limits.max_unconsumed_tokens
            || byte_window
                < 64 + u64::from(spec.max_delta_tokens)
                    * (24 + 8 * u64::from(session.client.plan.generation.max_top_logprobs))
        {
            return Err(OpenError::Invalid("insufficient startup credit".into()));
        }
        let wake = Wake::new(session.client.wait_fd())?;
        Ok(Self {
            registration: session.client.registration().clone(),
            session: Some(session),
            shutdown: Shutdown::default(),
            wake,
            streams: BTreeMap::new(),
            by_id: HashMap::new(),
            starts: VecDeque::new(),
            priority: VecDeque::new(),
            side: Sideband::default(),
            retiring: vec![],
            draining: false,
            lost: false,
            token_window,
            byte_window,
            queued_bytes: 0,
            send_first: false,
        })
    }
    pub fn session(&self) -> Option<&EngineSession> {
        self.session.as_ref()
    }
    fn lookup(&self, a: AttemptId) -> Result<StreamId, RejectReason> {
        self.by_id
            .get(&a.request_id)
            .copied()
            .filter(|id| self.streams.get(id).is_some_and(|s| s.ledger.attempt == a))
            .ok_or(RejectReason::Invalid)
    }
    fn admit(&mut self, a: &Admission) -> Result<(), RejectReason> {
        use RejectReason::*;
        if self.draining {
            return Err(Busy);
        }
        let spec = check_admission(a, &self.session.as_ref().unwrap().client)?.spec;
        let registration = self.registration();
        let ExecutionSpec::Request(execution) = &registration.execution else {
            return Err(Unsupported);
        };
        let exact = execution.resume == ResumeSupport::ExactContinuation
            && registration.generation.exact_resume;
        if (a.request.output.waits_for_feedback() || a.continuation.is_some()) && !exact {
            return Err(Unsupported);
        }
        if a.request.output.waits_for_feedback()
            && registration.generation.rng_algo != "counter-by-output-index-v1"
        {
            return Err(Unsupported);
        }
        if self
            .retiring
            .iter()
            .any(|(id, _, _)| id.request_id == a.attempt.request_id)
            || self.by_id.contains_key(&a.attempt.request_id)
        {
            return Err(Invalid);
        }
        if self.streams.len() + self.retiring.len()
            >= execution
                .max_active
                .saturating_add(execution.max_queued)
                .min(registration.limits.max_active_requests) as usize
        {
            return Err(Busy);
        }
        let r = &a.request;
        let adapter_id = registration
            .identity
            .active_adapter
            .clone()
            .unwrap_or_default();
        let cache_scope = hex_encode(&r.tenant);
        let max_bytes = registration.limits.max_unconsumed_bytes;
        let transfer_reservation = match &a.grant {
            ResourceGrant::Leased { transfer, .. } => transfer.clone(),
            _ => None,
        };
        if a.role != ExecutionRole::Generate && transfer_reservation.is_none() {
            return Err(Invalid);
        }
        let auto = matches!(a.grant, ResourceGrant::Local);
        let count = if let Some(c) = &a.continuation {
            if c.validate().is_err()
                || c.attempt != a.attempt
                || c.prompt_len != r.tokens.len() as u64
                || c.original_budget != r.max_new_tokens
                || c.rng_algo != registration.generation.rng_algo
            {
                return Err(Invalid);
            }
            c.generated_g
        } else {
            0
        };
        if a.role == ExecutionRole::Consume && a.continuation.is_none() {
            return Err(Invalid);
        }
        if let Some(cut) = &a.continuation {
            let mut bytes = vec![];
            codec::encode_generation_spec_into(&spec, &mut bytes).map_err(|_| Invalid)?;
            if cut.policy_digest != sha256(&bytes)
                || cut.seed != spec.seed
                || cut
                    .pending_token
                    .is_some_and(|tok| tok >= registration.identity.vocab_size)
                || (a.role == ExecutionRole::Consume
                    && (cut.generated_g != 1
                        || cut.pending_logprob.is_some() != r.top_logprobs.is_some()))
            {
                return Err(Invalid);
            }
        }
        let stream_id = self
            .session
            .as_mut()
            .unwrap()
            .client
            .wire
            .next_stream_id()
            .map_err(|_| Lost)?;
        let limit = Credit {
            stream_id,
            cumulative_tokens: self.token_window,
            cumulative_bytes: self.byte_window,
        };
        let mut artifact_spans = vec![];
        for m in &r.media {
            if m.span.0 >= m.span.1 || m.span.1 as usize > r.tokens.len() {
                return Err(Invalid);
            }
            artifact_spans.push(ArtifactSpan {
                artifact_id: m.digest,
                token_offset: m.span.0,
                token_len: m.span.1 - m.span.0,
                row_offset: 0,
                row_len: m.span.1 - m.span.0,
            });
        }
        let transfer = transfer_reservation.as_ref().map(|t| t.transfer_id);
        let start = RingCommand::RequestStart(RequestStart {
            stream_id,
            attempt: a.attempt,
            role: a.role,
            adapter_id,
            cache_scope,
            tokens: TokenInput::Inline(r.tokens.clone()),
            artifact_spans,
            spec,
            continuation: a.continuation.clone(),
            transfer_reservation,
            priority: r.priority,
            remaining_budget_ms: u64::MAX,
            initial_credit_tokens: limit.cumulative_tokens,
            initial_credit_bytes: limit.cumulative_bytes,
            ext: vec![],
        });
        let size = codec::encode_command(&start).map_err(|_| Invalid)?.1.len();
        if size > max_bytes as usize
            || size > self.session.as_ref().unwrap().client.command_capacity()
        {
            return Err(Invalid);
        }
        if self.queued_bytes + size > max_bytes as usize {
            return Err(Busy);
        }
        let template = if exact && let RingCommand::RequestStart(s) = &start {
            Some(s.clone())
        } else {
            None
        };
        let history = match &a.continuation {
            Some(c) => match &c.history {
                RetainedHistory::Inline(h)
                    if h.len() == count as usize && h.last() == c.pending_token.as_ref() =>
                {
                    h.clone()
                }
                _ => return Err(Invalid),
            },
            None => vec![],
        };
        self.queued_bytes += size;
        self.starts.push_back(start);
        self.streams.insert(
            stream_id,
            Stream {
                queued_at: Instant::now(),
                last_progress: None,
                role: a.role,
                transfer,
                template,
                history,
                retry: None,
                ended: None,
                ledger: Ledger::new(a),
                phase: Phase::Queued,
                sequence: 0,
                count,
                bytes: 0,
                limit,
                budget: r.max_new_tokens,
                score: r.top_logprobs.is_some(),
                auto,
                cancel: None,
                cancel_by: None,
                terminal: false,
                unconsumed: VecDeque::new(),
                credited: count,
                start_size: size,
                initial: count,
            },
        );
        self.by_id.insert(a.attempt.request_id, stream_id);
        Ok(())
    }
    fn retire(&mut self, id: StreamId) {
        let s = self.streams.remove(&id).unwrap();
        let a = s.ledger.attempt;
        if s.retry.is_some() {
            self.queued_bytes -= s.start_size;
        }
        self.by_id.remove(&a.request_id);
        self.priority.retain(|c| {
            !matches!(c,RingCommand::Credit(v) if v.stream_id==id)
                && !matches!(c,RingCommand::RequestCancel(v) if v.stream_id==id)
        });
        if self.side.transfers.holds(id, s.transfer) {
            self.retiring.push((a, id, s.transfer))
        } else {
            self.side.notices.push(Notice::Retired(a));
        }
    }
    fn cancel(&mut self, id: StreamId, reason: CancelReason) {
        let Some(s) = self.streams.get_mut(&id) else {
            return;
        };
        if s.cancel.is_some() {
            return;
        }
        s.cancel = Some(reason);
        s.ledger.deadline = None;
        s.terminal(
            RequestOutcome::Cancelled,
            s.ledger.usage(None),
            &mut self.side.notices,
        );
        if s.ended.is_some() {
            self.retire(id)
        } else if s.phase == Phase::Queued {
            self.queued_bytes -= s.start_size;
            self.starts
                .retain(|c| !matches!(c,RingCommand::RequestStart(v) if v.stream_id==id));
            self.retire(id)
        } else {
            self.queue_cancel(id, reason);
        }
    }
    fn queue_cancel(&mut self, id: StreamId, reason: CancelReason) {
        let stream = self.streams.get_mut(&id).expect("active request");
        // Include command backpressure in the retirement budget. Validation
        // retries and duplicate cancellation cannot extend the original bound.
        if stream.cancel_by.is_none() {
            let now = Instant::now();
            let timeout = self.session.as_ref().unwrap().client.control_timeout();
            stream.cancel_by = Some(now.checked_add(timeout).unwrap_or(now));
            self.priority
                .push_front(RingCommand::RequestCancel(RequestCancel {
                    stream_id: id,
                    reason,
                }));
        }
    }
    fn retry_start(
        s: &Stream,
        epoch: u32,
        from: usize,
        rng_algo: &str,
    ) -> Result<RequestStart, RejectReason> {
        let mut start = s.template.clone().ok_or(RejectReason::Unsupported)?;
        let retained = &s.history[..from];
        start.attempt.output_epoch = epoch;
        start.spec.seed = crate::retry_seed(start.spec.seed, epoch);
        let mut policy = vec![];
        codec::encode_generation_spec_into(&start.spec, &mut policy)
            .map_err(|_| RejectReason::Invalid)?;
        let prompt = start.spec.prompt_len;
        start.continuation = Some(Continuation {
            attempt: start.attempt,
            prompt_len: prompt,
            generated_g: from as u32,
            cursor_c: if from == 0 {
                0
            } else {
                prompt + from as u64 - 1
            },
            protected_r: 0,
            original_budget: start.spec.max_new_tokens,
            pending_token: retained.last().copied(),
            pending_logprob: None,
            seed: start.spec.seed,
            rng_algo: rng_algo.to_owned(),
            rng_state: from as u64,
            policy_digest: sha256(&policy),
            lookback_includes_pending: false,
            snapshots: vec![],
            history: RetainedHistory::Inline(retained.to_vec()),
            ext: vec![],
        });
        Ok(start)
    }

    fn restart(&mut self, id: StreamId) -> Result<(), RejectReason> {
        // Counter-based resume is valid only when the negotiated algorithm defines
        // an exact draw mapping. Stateful samplers require a portable checkpoint.
        let next = self
            .session
            .as_mut()
            .unwrap()
            .client
            .wire
            .next_stream_id()
            .map_err(|_| RejectReason::Lost)?;
        let mut s = self.streams.remove(&id).expect("drained stream");
        let from = s.retry.take().expect("pending retry");
        let mut start = s.template.take().expect("validated retry");
        s.history.truncate(from);
        start.stream_id = next;
        s.ledger.attempt = start.attempt;
        s.phase = Phase::Queued;
        s.queued_at = Instant::now();
        s.last_progress = None;
        s.cancel_by = None;
        s.ended = None;
        s.count = from as u32;
        s.initial = s.count;
        s.credited = s.count;
        s.sequence = 0;
        s.bytes = 0;
        s.unconsumed.clear();
        s.limit = Credit {
            stream_id: next,
            cumulative_tokens: self.token_window,
            cumulative_bytes: self.byte_window,
        };
        s.template = Some(start.clone());
        self.by_id.insert(start.attempt.request_id, next);
        self.priority.retain(|c| {
            !matches!(c,RingCommand::Credit(v) if v.stream_id==id)
                && !matches!(c,RingCommand::RequestCancel(v) if v.stream_id==id)
        });
        self.starts.push_back(RingCommand::RequestStart(start));
        self.streams.insert(next, s);
        Ok(())
    }
    fn credit(&mut self, c: Credit) {
        if let Some(RingCommand::Credit(old)) = self
            .priority
            .iter_mut()
            .find(|q| matches!(q,RingCommand::Credit(v) if v.stream_id==c.stream_id))
        {
            *old = c
        } else {
            self.priority.push_back(RingCommand::Credit(c))
        }
    }
    fn accept(&mut self, c: &Command) -> Result<(), RejectReason> {
        if self.lost || self.shutdown.started() {
            return Err(RejectReason::Lost);
        }
        match c {
            Command::Admit(a) => self.admit(a)?,
            Command::Cancel { attempt, reason } => self.cancel(self.lookup(*attempt)?, *reason),
            Command::Consumed {
                attempt,
                retained,
                committed,
            } => {
                let id = self.lookup(*attempt)?;
                if let Some(c) = self
                    .streams
                    .get_mut(&id)
                    .unwrap()
                    .consume(*retained, *committed)?
                {
                    self.credit(c)
                }
            }
            Command::Feedback { attempt, feedback } => {
                let id = self.lookup(*attempt)?;
                let req = match feedback {
                    Feedback::Retry { req, .. }
                    | Feedback::Stop { req, .. }
                    | Feedback::Fail { req, .. }
                    | Feedback::Done { req } => *req,
                };
                if u128::from(req) != attempt.request_id {
                    return Err(RejectReason::Invalid);
                }
                match feedback {
                    Feedback::Stop { .. } | Feedback::Fail { .. } => {
                        self.cancel(id, CancelReason::ValidationStop)
                    }
                    Feedback::Done { .. } => {
                        let s = self.streams.get_mut(&id).unwrap();
                        let (outcome, usage) = s.ended.take().ok_or(RejectReason::Invalid)?;
                        self.side.notices.push(Notice::Terminal {
                            attempt: *attempt,
                            outcome,
                            usage,
                        });
                        self.retire(id);
                    }
                    Feedback::Retry { epoch, from, .. } => {
                        let s = self.streams.get_mut(&id).unwrap();
                        if s.template.is_none()
                            || self.registration.generation.rng_algo != "counter-by-output-index-v1"
                        {
                            return Err(RejectReason::Unsupported);
                        }
                        if s.retry.is_some()
                            || s.terminal
                            || s.phase != Phase::Accepted
                            || *from >= s.budget as usize
                            || *from > s.history.len()
                        {
                            return Err(RejectReason::Invalid);
                        }
                        // Reserve the encoded continuation before closing the old epoch.
                        // Its wire stream ID is assigned only after the old End arrives.
                        let next = Self::retry_start(
                            s,
                            *epoch,
                            *from,
                            &self.registration.generation.rng_algo,
                        )?;
                        let size = codec::encode_request_start(&next)
                            .map_err(|_| RejectReason::Invalid)?
                            .len();
                        let capacity = self.session.as_ref().unwrap().client.command_capacity();
                        let limit = self.registration.limits.max_unconsumed_bytes as usize;
                        if size > capacity.min(limit) {
                            return Err(RejectReason::Invalid);
                        }
                        if self.queued_bytes > limit - size {
                            return Err(RejectReason::Busy);
                        }
                        if !s.ledger.rewind(*epoch, *from) {
                            return Err(RejectReason::Invalid);
                        }
                        self.queued_bytes += size;
                        s.start_size = size;
                        s.template = Some(next);
                        s.retry = Some(*from);
                        if s.ended.is_some() {
                            self.restart(id)?
                        } else {
                            self.queue_cancel(id, CancelReason::ValidationStop);
                        }
                    }
                }
            }
            Command::Drain | Command::Shutdown => {
                self.draining = true;
                self.side
                    .notices
                    .push(Notice::Lifecycle(Lifecycle::Draining));
                if matches!(c, Command::Shutdown) {
                    self.shutdown.requested = true;
                    for id in self.streams.keys().copied().collect::<Vec<_>>() {
                        self.cancel(id, CancelReason::Drain)
                    }
                }
            }
            _ => self
                .side
                .accept(c, &mut self.session.as_mut().unwrap().client)?,
        }
        Ok(())
    }

    fn event(&mut self, e: RingEvent, size: usize) -> Result<(), &'static str> {
        match e {
            RingEvent::RequestDecision(d) => {
                let s = self
                    .streams
                    .get_mut(&d.stream_id)
                    .ok_or("unknown decision")?;
                if s.phase != Phase::Published {
                    return Err("duplicate decision");
                }
                let attempt = s.ledger.attempt;
                if let Some(failure) = &d.failure {
                    s.report_failure(failure);
                }
                let event = keel_observability::Event::new("engine", "engine.request_decision")
                    .req(attempt.request_id as u64)
                    .num("output_epoch", attempt.output_epoch.into())
                    .num("stream", d.stream_id.0)
                    .num("attempt", attempt.dispatch_gen.into())
                    .duration("duration_us", s.queued_at.elapsed())
                    .flag("accepted", d.accepted);
                if d.accepted {
                    event.label("stage", "native_execution").detail().emit();
                } else {
                    event.warn().emit();
                }
                if !d.accepted {
                    s.terminal(
                        RequestOutcome::Error,
                        s.ledger.usage(None),
                        &mut self.side.notices,
                    );
                    self.retire(d.stream_id)
                } else {
                    s.phase = Phase::Accepted;
                    if s.role == ExecutionRole::Consume && !s.terminal {
                        let cut = s
                            .template
                            .as_ref()
                            .and_then(|v| v.continuation.as_ref())
                            .ok_or("missing imported cut")?;
                        if !s.ledger.publish_pending(
                            cut.pending_token.ok_or("missing first sample")?,
                            cut.pending_logprob,
                        ) {
                            self.cancel(d.stream_id, CancelReason::ValidationStop);
                        }
                    }
                }
            }
            RingEvent::RequestDelta(d) => {
                let ExecutionSpec::Request(spec) = &self.registration.execution else {
                    unreachable!()
                };
                let s = self.streams.get_mut(&d.stream_id).ok_or("unknown delta")?;
                let end = s
                    .count
                    .checked_add(d.tokens.len() as u32)
                    .ok_or("count overflow")?;
                let size = size as u64;
                let bytes = s.bytes.checked_add(size).ok_or("credit overflow")?;
                if d.scores.iter().any(|score| {
                    score.top_scores.len() > self.registration.generation.max_top_logprobs as usize
                        || score
                            .top_scores
                            .iter()
                            .any(|(token, _)| *token >= self.registration.identity.vocab_size)
                }) {
                    return Err("out of bounds score");
                }
                if s.role == ExecutionRole::Produce
                    || s.ended.is_some()
                    || s.phase != Phase::Accepted
                    || s.sequence != d.sequence
                    || s.count != d.first_index
                    || end > s.budget
                    || u64::from(end - s.initial) > s.limit.cumulative_tokens
                    || bytes > s.limit.cumulative_bytes
                    || d.tokens.len() > spec.max_delta_tokens as usize
                    || s.score != (d.scores.len() == d.tokens.len())
                    || d.prompt_progress > s.ledger.prompt
                    || d.tokens
                        .iter()
                        .any(|&t| t >= self.registration.identity.vocab_size)
                {
                    return Err("invalid delta or credit overrun");
                }
                s.count = end;
                s.bytes = bytes;
                s.sequence = s.sequence.checked_add(1).ok_or("sequence overflow")?;
                if s.terminal || s.retry.is_some() {
                    return Ok(());
                }
                if s.template.is_some() {
                    s.history.extend_from_slice(&d.tokens);
                }
                let scores: Vec<_> = d
                    .scores
                    .into_iter()
                    .map(|v| {
                        Some(RawTokenLogprob {
                            logprob: v.chosen_logprob,
                            top_logprobs: v.top_scores,
                        })
                    })
                    .collect();
                let attempt = s.ledger.attempt;
                if !s
                    .ledger
                    .append_with_logprobs(attempt.output_epoch, &d.tokens, &scores)
                {
                    self.cancel(d.stream_id, CancelReason::ValidationStop);
                    return Ok(());
                }
                if keel_observability::enabled() {
                    if !d.tokens.is_empty() {
                        keel_observability::count(
                            "keel_engine_generated_tokens_total",
                            d.tokens.len() as u64,
                        );
                    }
                    if !d.tokens.is_empty() && d.first_index == s.initial {
                        let now = Instant::now();
                        s.last_progress = Some(now);
                        keel_observability::Event::new("engine", "engine.first_delta")
                            .req(attempt.request_id as u64)
                            .num("stream", d.stream_id.0)
                            .num("output_epoch", attempt.output_epoch.into())
                            .duration("first_delta_us", now.saturating_duration_since(s.queued_at))
                            .label("stage", "decode")
                            .emit();
                    } else if s.sequence.is_multiple_of(8)
                        && s.last_progress.is_none_or(|t| t.elapsed().as_secs() >= 1)
                    {
                        s.last_progress = Some(Instant::now());
                        keel_observability::Event::new("engine", "engine.native_progress")
                            .req(attempt.request_id as u64)
                            .num("stream", d.stream_id.0)
                            .num("output_epoch", attempt.output_epoch.into())
                            .num("generated_tokens", end.into())
                            .num("prompt_progress", d.prompt_progress)
                            .detail()
                            .emit();
                    }
                }
                self.side.notices.push(Notice::Progress {
                    attempt,
                    produced: end,
                });
                s.unconsumed.push_back((end, size));
                if s.auto
                    && let Some(credit) = s
                        .consume(
                            end,
                            if s.ledger.waits_for_feedback() {
                                0
                            } else {
                                end
                            },
                        )
                        .map_err(|_| "invalid credit")?
                {
                    self.credit(credit)
                }
            }
            RingEvent::RequestEnd(d) => {
                let s = self.streams.get_mut(&d.stream_id).ok_or("unknown end")?;
                if d.outcome == RequestOutcome::ProducedCut {
                    let cut = d.cut.as_ref().ok_or("missing producer cut")?;
                    if s.role != ExecutionRole::Produce
                        || s.count != 0
                        || cut.generated_g != 1
                        || cut.prompt_len != s.ledger.prompt
                        || cut.original_budget != s.budget
                        || cut.cursor_c != cut.prompt_len
                        || cut.pending_token.is_none()
                        || s.score != cut.pending_logprob.is_some()
                    {
                        return Err("invalid producer cut");
                    }
                    s.count = 1;
                } else if d.cut.is_some() {
                    return Err("unexpected cut");
                }
                if s.ended.is_some()
                    || s.phase != Phase::Accepted
                    || s.sequence != d.next_sequence
                    || s.count != d.final_count
                    || d.usage.prompt_tokens != s.ledger.prompt
                    || d.usage.generated_tokens != u64::from(d.final_count)
                {
                    return Err("invalid end");
                }
                if d.outcome == RequestOutcome::ProducedCut {
                    keel_observability::count("keel_engine_generated_tokens_total", 1);
                }
                if let Some(failure) = &d.failure {
                    s.report_failure(failure);
                }
                let elapsed = s.queued_at.elapsed();
                keel_observability::observe(
                    "keel_engine_native_duration_seconds",
                    elapsed.as_secs_f64(),
                );
                keel_observability::Event::new("engine", "engine.request_end")
                    .req(s.ledger.attempt.request_id as u64)
                    .num("stream", d.stream_id.0)
                    .num("output_epoch", s.ledger.attempt.output_epoch.into())
                    .num("generated_tokens", d.usage.generated_tokens)
                    .flag("retry", s.retry.is_some())
                    .duration("duration_us", elapsed)
                    .detail()
                    .emit();
                if s.retry.is_some() && !s.terminal {
                    return self.restart(d.stream_id).map_err(|_| "retry failed");
                }
                if s.ledger.waits_for_feedback()
                    && !s.terminal
                    && matches!(
                        d.outcome,
                        RequestOutcome::Eos | RequestOutcome::Stop | RequestOutcome::Length
                    )
                {
                    s.ledger.finish(
                        s.ledger.attempt.output_epoch,
                        match d.outcome {
                            RequestOutcome::Eos => Finish::Eos,
                            RequestOutcome::Stop => Finish::Stop,
                            _ => Finish::Length,
                        },
                    );
                    s.ended = Some((d.outcome, d.usage));
                    return Ok(());
                }
                if let Some(c) = d.cut
                    && !s.terminal
                {
                    if c.attempt != s.ledger.attempt || c.validate().is_err() {
                        return Err("invalid cut");
                    }
                    self.side.notices.push(Notice::Cut(c))
                }
                s.terminal(d.outcome, d.usage, &mut self.side.notices);
                self.retire(d.stream_id);
            }
            other => self.side.event(other)?,
        }
        Ok(())
    }
    fn publish_one(&mut self) -> Result<usize, SubmitError> {
        let d = &mut self.session.as_mut().unwrap().client;
        let queue = if !self.priority.is_empty() {
            &mut self.priority
        } else if !self.side.queue.is_empty() {
            return self.side.publish(d);
        } else {
            &mut self.starts
        };
        let Some(cmd) = queue.front_mut() else {
            return Ok(0);
        };
        let start = if let RingCommand::RequestStart(r) = cmd {
            let stream = self
                .streams
                .get_mut(&r.stream_id)
                .ok_or_else(|| SubmitError::Invalid("start without a live stream".into()))?;
            if let Some(t) = stream.ledger.deadline {
                r.remaining_budget_ms = t
                    .saturating_duration_since(Instant::now())
                    .as_millis()
                    .clamp(1, u128::from(u64::MAX)) as u64;
            }
            Some(stream)
        } else {
            None
        };
        d.wire.submit_command(cmd)?;
        let size = if let Some(s) = start {
            s.phase = Phase::Published;
            self.queued_bytes -= s.start_size;
            // Stream ID and remaining budget are fixed-width on the wire.
            s.start_size
        } else {
            codec::encode_command(cmd).map_or(0, |v| v.1.len())
        };
        queue.pop_front();
        Ok(size)
    }

    fn fail(&mut self) {
        if self.lost {
            return;
        }
        if let Some(session) = &self.session {
            self.wake.detach(session.client.wait_fd());
        }
        self.lost = true;
        for s in self.streams.values_mut() {
            s.terminal(
                RequestOutcome::Error,
                s.ledger.usage(None),
                &mut self.side.notices,
            )
        }
        if self.registration.cache.authority == CacheAuthority::Private && self.side.idle() {
            // Private requests carry inline tokens and have no external KV
            // leases. Close the session before giving up ownership of IDs.
            self.by_id.clear();
            self.priority.clear();
            self.starts.clear();
            self.queued_bytes = 0;
            for (_, stream) in std::mem::take(&mut self.streams) {
                self.side
                    .notices
                    .push(Notice::Retired(stream.ledger.attempt));
            }
            if let Some(session) = self.session.take() {
                // Dropping the engine kills and reaps the supervised process
                // group. A stalled child must not hold the serving reactor.
                let _ = std::thread::Builder::new()
                    .name("keel-native-reap".into())
                    .spawn(move || drop(session));
            }
        }
        self.side.notices.push(Notice::Lifecycle(Lifecycle::Lost));
    }
}
impl ReplicaRuntime for RequestReplica {
    fn registration(&self) -> &Registration {
        &self.registration
    }
    fn is_quiescent(&self) -> bool {
        self.streams.is_empty()
            && self.retiring.is_empty()
            && self.side.idle()
            && (!self.lost || self.registration.cache.authority == CacheAuthority::Private)
    }
    fn can_rebind(&self) -> bool {
        !self.lost && !self.draining && self.side.transfers.tracked() == 0
    }
    fn snapshot(&self) -> RuntimeSnapshot {
        RuntimeSnapshot {
            ready: !self.draining && !self.lost,
            reservations: self.streams.len() + self.retiring.len(),
            pressure: self.side.pressure.clone(),
            queued_tokens: self.side.pressure.as_ref().map(|p| p.queued_tokens),
            ..Default::default()
        }
    }
    fn wait_fd(&self) -> BorrowedFd<'_> {
        self.wake.fd()
    }
    fn next_deadline(&self) -> Option<Instant> {
        if self.lost {
            return None;
        }
        self.streams
            .values()
            .flat_map(|s| [s.ledger.deadline, s.cancel_by].into_iter().flatten())
            .chain(
                self.session
                    .as_ref()
                    .and_then(|s| s.client.control_deadline()),
            )
            .min()
    }
    fn try_accept(&mut self, c: Command) -> Result<(), Rejected> {
        self.accept(&c)
            .map_err(|reason| Rejected { command: c, reason })?;
        self.wake.signal.notify();
        Ok(())
    }
    fn poll(&mut self, b: PollBudget, out: &mut Vec<Notice>) -> PollState {
        if self.shutdown.started() {
            return self.shutdown.poll(&self.wake, out);
        }
        if b.bytes == 0 || b.records == 0 || b.elapsed.is_zero() {
            return PollState::ReadyAgain;
        }
        self.wake.signal.drain();
        let start = Instant::now();
        let mut expired = Vec::new();
        let mut stalled = false;
        for (&id, s) in &self.streams {
            if s.cancel_by.is_some_and(|deadline| deadline <= start) {
                stalled = true;
                break;
            }
            if s.ledger.deadline.is_some_and(|deadline| deadline <= start) {
                expired.push(id);
            }
        }
        if stalled {
            self.fail();
        } else if !self.lost {
            for id in expired {
                self.cancel(id, CancelReason::DeadlineExceeded)
            }
        }
        let (mut records, mut bytes) = (0, 0);
        let mut more = true;
        // At a one-record budget a constant event feed must leave a turn
        // for cancellation and credit. Always recheck input after a full push.
        if !self.lost && std::mem::take(&mut self.send_first) {
            match self.publish_one() {
                Ok(size) if size != 0 => {
                    records += 1;
                    bytes += size;
                }
                Ok(_) | Err(SubmitError::Full) => {}
                Err(_) => self.fail(),
            }
        }
        let mut events = Vec::new();
        while !self.lost
            && records < b.records
            && bytes < b.bytes
            && (records == 0 || start.elapsed() < b.elapsed)
        {
            let res = self
                .session
                .as_mut()
                .unwrap()
                .client
                .wire
                .poll_events(&mut events, 1);
            if let Some(e) = events.pop() {
                let Ok((_, payload)) = codec::encode_event(&e) else {
                    self.fail();
                    break;
                };
                let size = payload.len();
                bytes += size;
                records += 1;
                if self.event(e, size).is_err() {
                    self.fail();
                    break;
                }
            }
            if res.is_err() {
                self.fail();
                break;
            }
            if records >= b.records || bytes >= b.bytes {
                self.send_first = true;
                more = true;
                break;
            }
            more = res.unwrap();
            match self.publish_one() {
                Ok(size) if size != 0 => {
                    records += 1;
                    bytes += size;
                    more = true;
                }
                Ok(_) | Err(SubmitError::Full) => {}
                Err(_) => {
                    self.fail();
                    break;
                }
            }
            if !more {
                break;
            }
        }
        out.append(&mut self.side.notices);
        if !self.lost {
            self.retiring.retain(|&(attempt, stream, transfer)| {
                if self.side.transfers.holds(stream, transfer) {
                    return true;
                }
                out.push(Notice::Retired(attempt));
                false
            });
        }
        if self.shutdown.requested && !self.lost && self.streams.is_empty() && self.side.idle() {
            let session = self.session.take().unwrap();
            self.shutdown.start(session.client, &self.wake);
            return PollState::Waiting;
        }
        if self.lost || self.draining && self.streams.is_empty() && self.side.idle() {
            PollState::Stopped
        } else if more {
            PollState::ReadyAgain
        } else {
            PollState::Waiting
        }
    }
}
