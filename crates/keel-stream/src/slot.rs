use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use keel_multithread::Group;
use keel_render::{CheckpointError, FinishReason, OutputError, ParseRecovery, Usage};
use parking_lot::Mutex;

use crate::parse::{Batch, Outcome, ParseState, Published};
use crate::{
    ChunkSink, Feedback, RawTokenLogprob, RequestId, StreamConfig, StreamEvent, StreamInit,
    StreamSignals,
};

#[derive(serde::Serialize, serde::Deserialize, Default, Clone)]
struct Tokens {
    ids: Vec<u32>,
    scores: Vec<Option<RawTokenLogprob>>,
}

struct TokenLog {
    pending: Tokens,
    finish: Option<FinishReason>,
    producer_done: bool,
    // Keep the original diagnostic until the producer starts the requested epoch.
    retry_error: Option<OutputError>,
    epoch: u32,
    published: bool,
    first_input: Option<Instant>,
    last_parse: Instant,
    parse_batches: u64,
    worker_us: u64,
    claimed: bool,
    cut_held: bool,
    terminal: bool,
}

impl Tokens {
    fn append(&mut self, tokens: &[u32], logprobs: &[Option<RawTokenLogprob>]) {
        let scored = &logprobs[..tokens.len().min(logprobs.len())];
        if !self.scores.is_empty() || scored.iter().any(Option::is_some) {
            self.scores.resize(self.ids.len(), None);
            self.scores.extend_from_slice(scored);
            self.scores.resize(self.ids.len() + tokens.len(), None);
        }
        self.ids.extend_from_slice(tokens);
    }

    fn extend(&mut self, other: &mut Self) {
        if !self.scores.is_empty() || !other.scores.is_empty() {
            self.scores.resize(self.ids.len(), None);
            self.scores.append(&mut other.scores);
            self.scores.resize(self.ids.len() + other.ids.len(), None);
        }
        self.ids.append(&mut other.ids);
    }

    fn discard_prefix(&mut self, n: usize) {
        self.ids.drain(..n);
        if !self.scores.is_empty() {
            self.scores.drain(..n);
        }
    }

    fn clear(&mut self) {
        self.ids.clear();
        self.scores.clear();
    }
}

impl TokenLog {
    fn ready(&self, config: StreamConfig, now: Option<Instant>) -> bool {
        if self.claimed || self.cut_held || self.terminal {
            return false;
        }
        let pending = self.pending.ids.len();
        self.finish.is_some()
            || (pending != 0
                && (pending >= config.min_tokens
                    || (config.first_token_immediate && !self.published)
                    || now.is_some_and(|now| now.duration_since(self.last_parse) >= config.flush)))
    }

    fn flush_deadline(&self, config: StreamConfig) -> Option<Instant> {
        if self.claimed || self.cut_held || self.terminal || self.pending.ids.is_empty() {
            return None;
        }
        self.last_parse.checked_add(config.flush)
    }
}

struct Parsing {
    submitted: Option<ParseState>,
    submitted_usage: Usage,
    head: ParseState,
    recoveries: Vec<ParseRecovery>,
    withheld: Batch,
    // Only an unvalidated atomic unit may need replay across worker turns.
    history: Tokens,
    reported: Option<Instant>,
    retry_start: Option<Instant>,
    published_pos: usize,
    holding: bool,
}

struct DispatchGuard {
    slot: Option<Weak<StreamSlot>>,
}

impl Drop for DispatchGuard {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.as_ref().and_then(Weak::upgrade) {
            slot.fail(OutputError {
                code: "output_worker_stopped",
                message: "the output worker stopped before parsing completed",
                internal: true,
            });
        }
    }
}

pub struct StreamSlot {
    diagnostic_codes: &'static [&'static str],
    recovery_codes: &'static [&'static str],
    pub(super) req: RequestId,
    generation: u64,
    group: Group,
    config: StreamConfig,
    sink: Arc<dyn ChunkSink>,
    signals: Arc<Mutex<StreamSignals>>,
    retired: AtomicBool,
    last_publish: std::sync::atomic::AtomicU64,
    log: Mutex<TokenLog>,
    parsing: Mutex<Parsing>,
}

impl StreamSlot {
    pub(crate) fn new(
        req: RequestId,
        generation: u64,
        group: Group,
        init: StreamInit,
        config: StreamConfig,
        sink: Arc<dyn ChunkSink>,
        signals: Arc<Mutex<StreamSignals>>,
    ) -> Self {
        // Optional diagnostics run on the owner thread, outside the parsing worker.
        let diagnostic_codes =
            panic::catch_unwind(AssertUnwindSafe(|| init.parser.diagnostic_codes())).unwrap_or(&[]);
        let recovery_codes =
            panic::catch_unwind(AssertUnwindSafe(|| init.parser.recovery_codes())).unwrap_or(&[]);
        let head = ParseState::new(init);
        Self {
            diagnostic_codes,
            recovery_codes,
            req,
            generation,
            group,
            config,
            sink,
            signals,
            retired: AtomicBool::new(false),
            last_publish: Default::default(),
            log: Mutex::new(TokenLog {
                pending: Tokens::default(),
                finish: None,
                producer_done: false,
                retry_error: None,
                epoch: 0,
                published: false,
                first_input: None,
                last_parse: Instant::now(),
                parse_batches: 0,
                worker_us: 0,
                claimed: false,
                cut_held: false,
                terminal: false,
            }),
            parsing: Mutex::new(Parsing {
                submitted: None,
                submitted_usage: Usage::default(),
                head,
                recoveries: Vec::new(),
                withheld: Batch::default(),
                history: Tokens::default(),
                reported: None,
                retry_start: None,
                published_pos: 0,
                holding: false,
            }),
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Marks this slot retired when a request ID is re-admitted before terminal drain,
    /// suppressing further sink publishes and feedback from any in-flight worker turn.
    pub(crate) fn retire(&self) {
        self.retired.store(true, Ordering::Release);
        let mut log = self.log.lock();
        log.terminal = true;
        log.finish = Some(FinishReason::Abort);
    }

    pub fn epoch(&self) -> u32 {
        self.log.lock().epoch
    }

    pub(crate) fn awaiting_retry(&self, epoch: u32) -> bool {
        let log = self.log.lock();
        !log.terminal && !log.producer_done && log.epoch == epoch && log.retry_error.is_some()
    }

    /// Freeze publication at a settled parser boundary. Only the owner may
    /// request this after retiring every engine ticket that appends to the log.
    pub fn hold_output(&self, epoch: u32, generated: u32) -> Result<u32, CheckpointError> {
        let mut log = self.log.try_lock().ok_or(CheckpointError::Busy)?;
        if log.claimed {
            return Err(CheckpointError::Busy);
        }
        if log.terminal || log.finish.is_some() || log.epoch != epoch || log.retry_error.is_some() {
            return Err(CheckpointError::Fenced);
        }
        let state = self.parsing.try_lock().ok_or(CheckpointError::Busy)?;
        if state.head.pos.checked_add(log.pending.ids.len()) != Some(generated as usize)
            || state.published_pos > generated as usize
        {
            return Err(CheckpointError::Invalid);
        }
        log.cut_held = true;
        Ok(state.published_pos as u32)
    }

    pub fn thaw_output(&self, epoch: u32) {
        let mut log = self.log.lock();
        if log.epoch == epoch && std::mem::take(&mut log.cut_held) {
            drop(log);
            self.wake_owner();
        }
    }

    pub fn retries_enabled(&self) -> bool {
        self.config.max_retries != 0
    }

    /// Publish the final tokens and the epoch seal as one scheduling decision.
    /// A checkpoint must not advance past EOS before finish-time validation.
    pub fn finish_batch(
        &self,
        epoch: u32,
        tokens: &[u32],
        scores: &[Option<RawTokenLogprob>],
        reason: FinishReason,
    ) -> bool {
        let wake = {
            let mut log = self.log.lock();
            if log.epoch != epoch || log.cut_held || log.terminal || log.finish.is_some() {
                return false;
            }
            log.retry_error = None;
            if log.first_input.is_none() && !tokens.is_empty() {
                log.first_input = Some(Instant::now());
            }
            log.pending.append(tokens, scores);
            log.finish = Some(reason);
            !log.claimed
        };
        if wake {
            self.wake_owner();
        }
        true
    }

    /// Append without waiting for a parser or sink. A finished or stale epoch rejects input.
    pub fn append(&self, epoch: u32, tokens: &[u32]) -> bool {
        self.append_with_logprobs(epoch, tokens, &[])
    }

    /// Append committed tokens together with optional parallel per-token log-probabilities.
    pub fn append_with_logprobs(
        &self,
        epoch: u32,
        tokens: &[u32],
        logprobs: &[Option<RawTokenLogprob>],
    ) -> bool {
        self.enqueue(epoch, tokens, logprobs, None)
    }

    /// Queue the first parse directly from a replica without waiting for
    /// the node's other replicas to finish polling. Parsing stays on the lane.
    pub fn append_from_replica(
        self: &Arc<Self>,
        epoch: u32,
        tokens: &[u32],
        logprobs: &[Option<RawTokenLogprob>],
    ) -> bool {
        self.enqueue(epoch, tokens, logprobs, Some(self))
    }

    fn enqueue(
        &self,
        epoch: u32,
        tokens: &[u32],
        logprobs: &[Option<RawTokenLogprob>],
        direct: Option<&Arc<Self>>,
    ) -> bool {
        let wake = {
            let mut log = self.log.lock();
            if log.epoch != epoch || log.cut_held || log.terminal || log.finish.is_some() {
                return false;
            }
            let pending = log.pending.ids.len();
            if !tokens.is_empty() {
                log.first_input.get_or_insert_with(Instant::now);
                log.retry_error = None;
            }
            log.pending.append(tokens, logprobs);
            if let Some(slot) = direct
                && self.config.first_token_immediate
                && !log.published
                && !log.claimed
                && !tokens.is_empty()
            {
                log.claimed = true;
                drop(log);
                slot.dispatch();
                return true;
            }
            !log.claimed
                && !tokens.is_empty()
                && (pending == 0
                    || (pending < self.config.min_tokens
                        && pending + tokens.len() >= self.config.min_tokens))
        };
        if wake {
            self.wake_owner();
        }
        true
    }

    /// Seal this epoch's token log and schedule finalization on the next eligible pass.
    pub fn finish(&self, epoch: u32, reason: FinishReason) -> bool {
        self.seal(Some(epoch), reason, false)
    }

    /// The producer is releasing the request and cannot serve another retry.
    /// If its last epoch lost a race with Retry, fail with the original parser error.
    pub fn finish_final(&self, epoch: u32, reason: FinishReason) -> bool {
        self.seal(Some(epoch), reason, true)
    }

    /// Cancel the current epoch atomically, including an unobserved retry.
    pub fn abort(&self) -> bool {
        self.seal(None, FinishReason::Abort, true)
    }

    fn seal(&self, epoch: Option<u32>, reason: FinishReason, producer_done: bool) -> bool {
        let wake = {
            let mut log = self.log.lock();
            if log.terminal || log.producer_done || (log.cut_held && epoch.is_some()) {
                return false;
            }
            // An owner can make an already sealed epoch final while its parser is queued.
            if let Some(sealed) = log.finish
                && !(producer_done
                    && (epoch.is_none() || (epoch == Some(log.epoch) && sealed == reason)))
            {
                return false;
            }
            let late = epoch.is_some_and(|e| e != log.epoch);
            if late
                && !(producer_done
                    && epoch == log.epoch.checked_sub(1)
                    && log.retry_error.is_some())
            {
                return false;
            }
            if !late || reason == FinishReason::Abort {
                log.retry_error = None;
            }
            log.cut_held = false;
            log.producer_done = producer_done;
            log.finish = Some(reason);
            !log.claimed
        };
        if wake {
            self.wake_owner();
        }
        true
    }

    pub(crate) fn next_deadline(&self) -> Option<Instant> {
        self.log.lock().flush_deadline(self.config)
    }

    fn wake_owner(&self) {
        let waker = {
            let mut signals = self.signals.lock();
            if self.retired.load(Ordering::Acquire) {
                return;
            }
            // schedule() swaps the entire queue under this same lock.
            let was_empty = signals.changed.is_empty();
            signals.changed.push((self.req, self.generation));
            if was_empty {
                signals.waker.clone()
            } else {
                None
            }
        };
        StreamSignals::wake(waker);
    }

    fn post_feedback(&self, items: impl IntoIterator<Item = Feedback>) {
        if self.retired.load(Ordering::Acquire) {
            return;
        }
        let waker = {
            let mut signals = self.signals.lock();
            if self.retired.load(Ordering::Acquire) {
                return;
            }
            let was_empty = signals.feedback.is_empty();
            signals
                .feedback
                .extend(items.into_iter().map(|item| (self.generation, item)));
            if was_empty {
                signals.waker.clone()
            } else {
                None
            }
        };
        StreamSignals::wake(waker);
    }

    pub(crate) fn schedule(self: &Arc<Self>, now: Instant) -> Option<Instant> {
        {
            let mut log = self.log.lock();
            if !log.ready(self.config, Some(now)) {
                return log.flush_deadline(self.config);
            }
            log.claimed = true;
        }
        self.dispatch();
        None
    }

    fn dispatch(self: &Arc<Self>) {
        let guard = DispatchGuard {
            slot: Some(Arc::downgrade(self)),
        };
        self.group
            .spawn(move || {
                let mut guard = guard;
                if let Some(slot) = guard.slot.take().and_then(|weak| weak.upgrade())
                    && panic::catch_unwind(AssertUnwindSafe(|| slot.run())).is_err()
                {
                    slot.fail(OutputError {
                        code: "output_worker_panic",
                        message: "the output worker panicked",
                        internal: true,
                    });
                }
            })
            .detach();
    }

    fn run(self: &Arc<Self>) {
        let (mut input, finish, can_retry, epoch, batches, worker_us, first_input) = {
            let mut log = self.log.lock();
            if log.terminal {
                return;
            }
            if log.producer_done
                && let Some(error) = log.retry_error.clone()
            {
                drop(log);
                self.fail(error);
                return;
            }
            // The worker owns the batch. Appends continue in a fresh buffer without
            // copying scored tokens or keeping the producer lock during replay.
            let can_retry = !log.producer_done && log.epoch < u32::from(self.config.max_retries);
            (
                std::mem::take(&mut log.pending),
                log.finish,
                can_retry,
                log.epoch,
                log.parse_batches.saturating_add(1),
                log.worker_us,
                log.first_input,
            )
        };
        if batches == 1
            && let Some(t) = first_input
            && !self.retired.load(Ordering::Acquire)
            && keel_observability::enabled()
        {
            keel_observability::Event::new("stream", "stream.first_parse")
                .req(self.req)
                .duration("parse_queue_us", t.elapsed())
                .num("input_tokens", input.ids.len() as u64)
                .emit();
        }
        let start = keel_observability::detail_for(self.req).then(Instant::now);
        // A panicking model component must not leave the request claimed forever.
        let parsed = panic::catch_unwind(AssertUnwindSafe(|| {
            self.parse(&mut input, finish, can_retry, epoch)
        }))
        .unwrap_or_else(|_| {
            self.fail(OutputError {
                code: "parser_panic",
                message: "the output parser panicked",
                internal: true,
            });
            None
        });
        let worker_us = worker_us.saturating_add(
            start.map_or(0, |t| t.elapsed().as_micros().min(u64::MAX as u128) as u64),
        );
        if start.is_some()
            && !self.retired.load(Ordering::Acquire)
            && (batches == 1 || parsed.is_none())
        {
            keel_observability::Event::new("stream", "stream.parse")
                .req(self.req)
                .num("output_epoch", epoch.into())
                .num("parse_batches", batches)
                .num("worker_us", worker_us)
                .flag("terminal", parsed.is_none())
                .detail()
                .emit();
        }
        let Some(published) = parsed else {
            return;
        };

        input.clear();
        let (dispatch, rearm) = {
            let mut log = self.log.lock();
            if log.pending.ids.is_empty() {
                log.pending = input;
            }
            log.parse_batches = batches;
            log.worker_us = worker_us;
            log.published |= published;
            log.last_parse = Instant::now();
            log.claimed = false;
            log.claimed = log.ready(self.config, None);
            (log.claimed, log.flush_deadline(self.config).is_some())
        };
        if dispatch {
            self.dispatch();
        } else if rearm {
            // Appends during a claim leave the worker responsible for the next flush.
            self.wake_owner();
        }
    }

    fn parse(
        &self,
        input: &mut Tokens,
        finish: Option<FinishReason>,
        can_retry: bool,
        epoch: u32,
    ) -> Option<bool> {
        let mut state = self.parsing.lock();
        if finish == Some(FinishReason::Abort) {
            self.complete(
                Published::default(),
                state.head.parser.usage(),
                FinishReason::Abort,
                None,
                None,
            );
            return None;
        }

        // Snapshot only on the worker, where model panics fail this request in isolation.
        let Parsing {
            head,
            recoveries,
            submitted,
            submitted_usage,
            withheld,
            history,
            reported,
            retry_start,
            published_pos,
            holding: was_holding,
        } = &mut *state;
        let retryable = head.parser.may_retry();
        let can_retry = can_retry && retryable;
        // Once the retry budget is spent, abort needs only the last published usage.
        if head.pos == 0 {
            *submitted_usage = head.parser.usage();
        }
        if !can_retry {
            *submitted = None;
            history.clear();
        } else if submitted.is_none() {
            *submitted = Some(head.clone());
        }
        let offset = history.ids.len();
        let base = head.pos - offset;
        if offset != 0 {
            history.extend(input);
            std::mem::swap(history, input);
        }
        let mut batch = std::mem::take(withheld);
        let outcome = batch.parse(
            head,
            &input.ids[offset..],
            input.scores.get(offset..).unwrap_or_default(),
            finish,
        );
        // Drain before checkpointing so a retry cannot re-emit earlier diagnostics.
        head.parser.drain_recoveries(recoveries);
        for recovery in recoveries.drain(..) {
            if recovery.count > 0 && !self.retired.load(Ordering::Acquire) {
                keel_observability::Event::new("stream", "stream.parse_recovered")
                    .req(self.req)
                    .num("output_epoch", epoch.into())
                    .label(
                        "recovery_code",
                        crate::declared_code(recovery.code, self.recovery_codes),
                    )
                    .num("count", recovery.count.into())
                    .emit();
            }
        }
        if let Err(error) = &outcome
            && !self.retired.load(Ordering::Acquire)
        {
            // Take this position before a retry restores the committed checkpoint.
            keel_observability::Event::new("stream", "stream.parse_rejected")
                .req(self.req)
                .num("output_epoch", epoch.into())
                .num("parsed_tokens", head.pos as u64)
                .label(
                    "parser_code",
                    crate::parser_code(error.code, self.diagnostic_codes),
                )
                .label(
                    "parser_phase",
                    if finish.is_some() && head.pos == base + input.ids.len() {
                        "finish"
                    } else {
                        "push"
                    },
                )
                .flag("retry_eligible", can_retry && !error.internal)
                .num(
                    "retry_budget_remaining",
                    u64::from(self.config.max_retries).saturating_sub(epoch.into()),
                )
                .flag(
                    "at_finish",
                    finish.is_some() && head.pos == base + input.ids.len(),
                )
                .warn()
                .emit();
        }
        let holding = matches!(outcome, Ok(Outcome::More)) && head.parser.holding();
        // The engine reads this position to seal output, even with telemetry disabled.
        let silent = !holding && matches!(outcome, Ok(Outcome::More)) && !batch.has_output();
        if !holding && !silent && outcome.is_ok() {
            *published_pos = head.pos;
        } else if let Some(boundary) = &batch.boundary {
            *published_pos = boundary.pos;
        }
        if keel_observability::enabled() && !self.retired.load(Ordering::Acquire) {
            let now = Instant::now();
            if let Some(start) = retry_start.take() {
                keel_observability::Event::new("stream", "stream.retry_settled")
                    .req(self.req)
                    .duration("retry_cost_us", now.duration_since(start))
                    .num("output_epoch", epoch.into())
                    .emit();
            }
            if can_retry && outcome.as_ref().is_err_and(|e| !e.internal) {
                *retry_start = Some(now);
            }
            if reported.is_none_or(|at| now.duration_since(at).as_secs() >= 2)
                || *was_holding != holding
                || !matches!(outcome, Ok(Outcome::More))
            {
                let mut e = keel_observability::Event::new("stream", "stream.progress")
                    .req(self.req)
                    .num("output_epoch", epoch.into())
                    .num("parsed_tokens", head.pos as u64)
                    .num(
                        "withheld_tokens",
                        head.pos.saturating_sub(*published_pos) as u64,
                    )
                    .label(
                        "hold_reason",
                        if holding {
                            "parser"
                        } else if outcome.is_err() {
                            "validation"
                        } else if silent && head.pos > *published_pos {
                            "no_delta"
                        } else {
                            "none"
                        },
                    );
                if let Some(reason) = head.alignment_reason() {
                    e = e.label("alignment_reason", reason);
                }
                e.emit();
                *reported = Some(now);
                *was_holding = holding;
            }
        }
        if (holding || matches!(&outcome, Err(error) if !error.internal))
            && let Some(boundary) = &batch.boundary
        {
            *submitted_usage = boundary.usage;
            if let Some(snapshot) = submitted
                && boundary.pos != snapshot.pos
            {
                debug_assert_eq!(snapshot.pos, base);
                let n = boundary.pos - base;
                let scores = input.scores.get(..n).unwrap_or_default();
                if let Err(error) = snapshot.replay(&input.ids[..n], scores) {
                    self.fail(error);
                    return None;
                }
                // Replay rebuilds state for an already observed prefix.
                snapshot.parser.drain_recoveries(recoveries);
                recoveries.clear();
            }
        }
        match outcome {
            Ok(Outcome::More) => {
                let events = if holding {
                    let committed = batch.take_committed();
                    *withheld = batch;
                    if let Some(snapshot) = submitted {
                        input.discard_prefix(snapshot.pos - base);
                        std::mem::swap(history, input);
                    }
                    committed
                } else {
                    *submitted_usage = head.parser.usage();
                    // The committed checkpoint owns independent cursors. Reuse its
                    // queue storage while replacing the immutable score references.
                    if let Some(snapshot) = submitted {
                        snapshot.clone_from(head);
                    }
                    batch.into_events()
                };
                let published = !events.events.is_empty();
                self.publish(events).then_some(published)
            }
            Ok(outcome) => {
                let (reason, at, stop_seq) = match outcome {
                    Outcome::Finish(reason) => (reason, None, None),
                    Outcome::Stop(seq) => (FinishReason::Stop, Some(head.pos), seq),
                    Outcome::More => unreachable!(),
                };
                self.complete(
                    batch.into_events(),
                    head.parser.usage(),
                    reason,
                    at,
                    stop_seq,
                );
                None
            }
            Err(error) if error.internal || !retryable => {
                self.fail(error);
                None
            }
            Err(error) => {
                if let Some(snapshot) = submitted.take() {
                    *head = snapshot;
                }
                self.retry(&mut state, batch.take_committed(), error)
            }
        }
    }

    fn retry(&self, state: &mut Parsing, events: Published, error: OutputError) -> Option<bool> {
        let from = state.head.pos;
        let exhausted;
        let epoch = {
            let mut log = self.log.lock();
            exhausted = log.producer_done || log.epoch >= u32::from(self.config.max_retries);
            if log.finish == Some(FinishReason::Abort) {
                None
            } else {
                log.pending.clear();
                log.finish = None;
                log.epoch += 1;
                log.terminal = exhausted;
                if !exhausted {
                    log.retry_error = Some(error.clone());
                }
                Some(log.epoch)
            }
        };
        let Some(epoch) = epoch else {
            self.complete(
                events,
                state.submitted_usage,
                FinishReason::Abort,
                None,
                None,
            );
            return None;
        };
        if exhausted {
            self.fail_after(events, error);
            return None;
        }
        let published = !events.events.is_empty();
        if !self.publish(events) {
            return None;
        }
        self.post_feedback([Feedback::Retry {
            req: self.req,
            epoch,
            from,
        }]);
        Some(published)
    }

    fn complete(
        &self,
        mut published: Published,
        usage: Usage,
        reason: FinishReason,
        at: Option<usize>,
        stop_sequence: Option<String>,
    ) {
        {
            let mut log = self.log.lock();
            log.terminal = true;
            if at.is_some() {
                log.pending.clear();
                log.finish = Some(FinishReason::Stop);
            }
        }
        published.events.push(StreamEvent::Usage(usage));
        if let Some(seq) = stop_sequence {
            published.events.push(StreamEvent::StopSequence(seq));
        }
        published.events.push(StreamEvent::Finish(reason));
        published
            .generated
            .resize(published.events.len(), usage.completion_tokens as u32);
        if !self.publish(published) {
            return;
        }
        self.post_feedback(
            at.map(|at| Feedback::Stop { req: self.req, at })
                .into_iter()
                .chain([Feedback::Done { req: self.req }]),
        );
    }

    fn fail(&self, error: OutputError) {
        {
            let mut log = self.log.lock();
            log.terminal = true;
            log.claimed = false;
            log.finish = Some(FinishReason::Abort);
        }
        self.fail_after(Published::default(), error);
    }

    fn fail_after(&self, mut published: Published, error: OutputError) {
        published.events.push(StreamEvent::Error(error.clone()));
        if !self.publish(published) {
            return;
        }
        self.post_feedback([Feedback::Fail {
            req: self.req,
            category: crate::parser_code(error.code, self.diagnostic_codes),
            error,
        }]);
    }

    /// Publishes `events` to the sink. Returns `false` if the sink panicked (in which case the
    /// slot is already marked terminal and `Feedback::Fail` has been posted).
    fn publish(&self, published: Published) -> bool {
        if published.events.is_empty() || self.retired.load(Ordering::Acquire) {
            return true;
        }
        let visible = keel_observability::enabled()
            && published
                .events
                .iter()
                .any(|e| matches!(e, StreamEvent::Output(_)));
        if panic::catch_unwind(AssertUnwindSafe(|| {
            self.sink.send_progress(
                self.req,
                published.events,
                &published.counts,
                &published.generated,
            )
        }))
        .is_err()
        {
            {
                let mut log = self.log.lock();
                log.terminal = true;
                log.claimed = false;
                log.finish = Some(FinishReason::Abort);
            }
            self.post_feedback([Feedback::Fail {
                req: self.req,
                category: "other",
                error: OutputError {
                    code: "output_sink_panic",
                    message: "the output sink panicked",
                    internal: true,
                },
            }]);
            return false;
        }
        if visible {
            let ts = keel_observability::now_us();
            let prev = self.last_publish.load(Ordering::Relaxed);
            if prev == 0 || ts.saturating_sub(prev) >= 2_000_000 {
                self.last_publish.store(ts, Ordering::Relaxed);
                let mut e = keel_observability::Event::new("stream", "stream.published")
                    .req(self.req)
                    .num("last_publish_us", ts);
                if prev == 0 {
                    e = e.num("first_publish_us", ts);
                }
                e.emit();
            }
        }
        true
    }
}

/// Only a Retry can be outstanding at a live cut. Stop, Done and Fail
/// belong to a terminal producer and must settle on its original owner.
#[derive(serde::Serialize, serde::Deserialize)]
struct RetryState {
    code: String,
    message: String,
    pending_feedback: bool,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct StreamCheckpoint {
    req: RequestId,
    config: StreamConfig,
    epoch: u32,
    pending: Tokens,
    finish: Option<FinishReason>,
    producer_done: bool,
    retry: Option<RetryState>,
    published: bool,
    first_input_age: Option<Duration>,
    flush_delay: Duration,
    parse_batches: u64,
    worker_us: u64,
    submitted: Option<crate::parse::ParseCheckpoint>,
    submitted_usage: Usage,
    head: crate::parse::ParseCheckpoint,
    withheld: Batch,
    history: Tokens,
    published_pos: usize,
    holding: bool,
    reported_age: Option<Duration>,
    retry_age: Option<Duration>,
    last_publish_age_us: Option<u64>,
}

/// All fallible factory work precedes writer activation.
pub struct PreparedStream {
    req: RequestId,
    init: StreamInit,
    config: StreamConfig,
    log: TokenLog,
    parsing: Parsing,
    feedback: Option<Feedback>,
    flush_elapsed: Duration,
    last_publish_age_us: Option<u64>,
}

impl StreamCheckpoint {
    pub fn stop_patterns(&self) -> &[String] {
        self.head.stop.as_ref().map_or(&[], |s| s.patterns())
    }

    pub const MAX_BYTES: usize = 32 << 20;

    pub fn request_id(&self) -> RequestId {
        self.req
    }

    pub fn retries_enabled(&self) -> bool {
        self.config.max_retries != 0
    }

    pub fn has_pending_retry(&self) -> bool {
        self.retry.as_ref().is_some_and(|r| r.pending_feedback)
    }

    pub fn positions(&self) -> (usize, usize, usize) {
        (
            self.submitted.as_ref().map_or(self.head.pos, |s| s.pos),
            self.head.pos,
            self.head.pos.saturating_add(self.pending.ids.len()),
        )
    }

    pub fn prepare(self, init: StreamInit) -> Result<PreparedStream, CheckpointError> {
        let (base, parsed, retained) = self.positions();
        let valid = |t: &Tokens| t.scores.is_empty() || t.scores.len() == t.ids.len();
        if !valid(&self.history)
            || !valid(&self.pending)
            || !self.withheld.valid_cut(parsed)
            || base.checked_add(self.history.ids.len()) != Some(parsed)
            || retained > u32::MAX as usize
            || self.parse_batches == u64::MAX
            || self.epoch > u32::from(self.config.max_retries)
            || (self.producer_done && self.finish.is_none())
            || Instant::now().checked_add(self.config.flush).is_none()
            || self.flush_delay > self.config.flush
            || self.published_pos > base
            || self.finish == Some(FinishReason::Abort)
        {
            return Err(CheckpointError::Invalid);
        }
        let mut head = ParseState::new(StreamInit {
            parser: init.parser.snapshot(),
            detokenizer: init.detokenizer.clone(),
            stop: init.stop.clone(),
        });
        let submitted = if let Some(saved) = self.submitted {
            let mut state = head.clone();
            state.restore(saved)?;
            Some(state)
        } else {
            None
        };
        head.restore(self.head)?;
        if (!head.parser.holding() && (self.withheld.has_output() || parsed != base))
            || (head.parser.holding()
                && head.parser.may_retry()
                && self.epoch < u32::from(self.config.max_retries)
                && parsed != 0
                && submitted.is_none()
                && !self.producer_done)
            || submitted
                .as_ref()
                .is_some_and(|s| s.parser.usage() != self.submitted_usage)
        {
            return Err(CheckpointError::Invalid);
        }
        let mut feedback = None;
        let retry_error = if let Some(retry) = self.retry {
            if self.epoch == 0
                || self.producer_done
                || self.finish.is_some()
                || submitted.is_some()
                || !self.pending.ids.is_empty()
            {
                return Err(CheckpointError::Invalid);
            }
            let code = head
                .parser
                .diagnostic_codes()
                .iter()
                .copied()
                .find(|s| *s == retry.code)
                .ok_or(CheckpointError::Unsupported)?;
            let message = head
                .parser
                .retry_messages()
                .iter()
                .copied()
                .find(|s| *s == retry.message)
                .ok_or(CheckpointError::Unsupported)?;
            if retry.pending_feedback {
                feedback = Some(Feedback::Retry {
                    req: self.req,
                    epoch: self.epoch,
                    from: parsed,
                });
            }
            Some(OutputError {
                code,
                message,
                internal: false,
            })
        } else {
            None
        };
        let now = Instant::now();
        let elapsed = |age| now.checked_sub(age).unwrap_or(now);
        Ok(PreparedStream {
            req: self.req,
            init,
            config: self.config,
            feedback,
            flush_elapsed: self.config.flush - self.flush_delay,
            last_publish_age_us: self.last_publish_age_us,
            log: TokenLog {
                pending: self.pending,
                finish: self.finish,
                producer_done: self.producer_done,
                retry_error,
                epoch: self.epoch,
                published: self.published,
                first_input: self.first_input_age.map(elapsed),
                last_parse: now,
                parse_batches: self.parse_batches,
                worker_us: self.worker_us,
                claimed: false,
                cut_held: false,
                terminal: false,
            },
            parsing: Parsing {
                submitted,
                submitted_usage: self.submitted_usage,
                head,
                recoveries: Vec::new(),
                withheld: self.withheld,
                history: self.history,
                reported: self.reported_age.map(elapsed),
                retry_start: self.retry_age.map(elapsed),
                published_pos: self.published_pos,
                holding: self.holding,
            },
        })
    }
}

impl crate::StreamTable {
    /// The owner serializes feedback drain and frame intake with this cut.
    /// A claimed turn is retried on another reactor pass. No waiting for a worker.
    pub fn suspend<T>(
        &mut self,
        req: RequestId,
        sink: &Arc<dyn ChunkSink>,
        capture: impl FnOnce(StreamCheckpoint) -> Result<T, CheckpointError>,
    ) -> Result<T, CheckpointError> {
        let slot = self.get(req).cloned().ok_or(CheckpointError::Fenced)?;
        if !Arc::ptr_eq(&slot.sink, sink) {
            return Err(CheckpointError::Fenced);
        }
        let mut log = slot.log.try_lock().ok_or(CheckpointError::Busy)?;
        if log.terminal
            || log.finish == Some(FinishReason::Abort)
            || (log.producer_done && log.retry_error.is_some())
        {
            return Err(CheckpointError::Terminal);
        }
        if log.claimed {
            return Err(CheckpointError::Busy);
        }
        let state = slot.parsing.try_lock().ok_or(CheckpointError::Busy)?;
        let retry = if let Some(error) = &log.retry_error {
            if !slot.diagnostic_codes.contains(&error.code)
                || !state.head.parser.retry_messages().contains(&error.message)
            {
                return Err(CheckpointError::Unsupported);
            }
            let signals = slot.signals.try_lock().ok_or(CheckpointError::Busy)?;
            Some(RetryState {
                code: error.code.into(),
                message: error.message.into(),
                pending_feedback: signals.feedback.iter().any(|(g, f)| {
                    *g == slot.generation
                        && matches!(f, Feedback::Retry { epoch, .. } if *epoch == log.epoch)
                }),
            })
        } else {
            None
        };
        let now = Instant::now();
        let age = |at| now.saturating_duration_since(at);
        let last = slot.last_publish.load(Ordering::Relaxed);
        // Refuse an oversized scored batch before cloning its nested vectors.
        keel_render::check_checkpoint_size(
            &(&log.pending, &state.history, &state.withheld),
            StreamCheckpoint::MAX_BYTES,
        )?;
        let snapshot = StreamCheckpoint {
            req,
            config: slot.config,
            epoch: log.epoch,
            pending: log.pending.clone(),
            finish: log.finish,
            producer_done: log.producer_done,
            retry,
            published: log.published,
            first_input_age: log.first_input.map(age),
            flush_delay: slot.config.flush.saturating_sub(age(log.last_parse)),
            parse_batches: log.parse_batches,
            worker_us: log.worker_us,
            // A committed head can recreate its retry copy lazily on the next worker turn.
            // An open unit still needs its independent pre-validation cursor.
            submitted: state
                .submitted
                .as_ref()
                .filter(|s| s.pos != state.head.pos || state.head.parser.holding())
                .map(ParseState::export)
                .transpose()?,
            submitted_usage: state.submitted_usage,
            head: state.head.export()?,
            withheld: state.withheld.clone(),
            history: state.history.clone(),
            reported_age: state.reported.map(age),
            retry_age: state.retry_start.map(age),
            published_pos: state.published_pos,
            holding: state.holding,
            last_publish_age_us: (last != 0)
                .then(|| keel_observability::now_us().saturating_sub(last)),
        };
        drop(state);
        keel_render::checkpoint_json(&snapshot, StreamCheckpoint::MAX_BYTES)?;
        let result = capture(snapshot)?;
        log.terminal = true;
        drop(log);
        self.retire(req);
        let mut signals = self.signals.lock();
        signals.feedback.retain(|(g, _)| *g != slot.generation);
        signals.changed.retain(|&(_, g)| g != slot.generation);
        Ok(result)
    }

    pub fn install(
        &mut self,
        mut prepared: PreparedStream,
        sink: Arc<dyn ChunkSink>,
    ) -> Result<Arc<StreamSlot>, CheckpointError> {
        if self.get(prepared.req).is_some() {
            return Err(CheckpointError::Busy);
        }
        // Preparation can precede authorization by an arbitrary parked interval.
        let now = Instant::now();
        prepared.log.last_parse = now.checked_sub(prepared.flush_elapsed).unwrap_or(now);
        let slot = self.admit(prepared.req, prepared.init, prepared.config, sink);
        *slot.parsing.lock() = prepared.parsing;
        *slot.log.lock() = prepared.log;
        if let Some(age) = prepared.last_publish_age_us {
            slot.last_publish.store(
                keel_observability::now_us().saturating_sub(age).max(1),
                Ordering::Relaxed,
            );
        }
        if let Some(feedback) = prepared.feedback {
            slot.post_feedback([feedback]);
        }
        slot.wake_owner();
        Ok(slot)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use keel_multithread::{LaneConfig, Pool, PoolConfig};
    use keel_render::{FinishReason, OutputError, OutputEvent, OutputParser, Usage};
    use keel_tokenize::{TokenRole, Tokenizer};

    use crate::{
        ChunkSink, Feedback, RequestId, StreamConfig, StreamEvent, StreamInit, StreamTable,
    };

    #[derive(Clone)]
    struct EchoParser;

    impl OutputParser for EchoParser {
        fn push(
            &mut self,
            _token: u32,
            text: &str,
            events: &mut Vec<OutputEvent>,
        ) -> Result<(), OutputError> {
            if !text.is_empty() {
                events.push(OutputEvent::Content(text.to_owned()));
            }
            Ok(())
        }

        fn finish(
            &mut self,
            _reason: FinishReason,
            _events: &mut Vec<OutputEvent>,
        ) -> Result<(), OutputError> {
            Ok(())
        }

        fn snapshot(&self) -> Box<dyn OutputParser> {
            Box::new(EchoParser)
        }

        fn holding(&self) -> bool {
            false
        }

        fn usage(&self) -> Usage {
            Usage::default()
        }
    }

    #[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
    struct AtomicParser {
        seen: Vec<u32>,
    }

    impl OutputParser for AtomicParser {
        fn push(
            &mut self,
            token: u32,
            _: &str,
            events: &mut Vec<OutputEvent>,
        ) -> Result<(), OutputError> {
            if token == 27 {
                assert_eq!(self.seen, (1..=26).collect::<Vec<_>>());
                return Err(OutputError {
                    code: "invalid",
                    message: "bad call",
                    internal: false,
                });
            }
            self.seen.push(token);
            if self.holding() {
                events.push(OutputEvent::ToolCallDelta {
                    index: 0,
                    delta: token.to_string(),
                });
            } else {
                events.push(OutputEvent::Content("x".into()));
            }
            Ok(())
        }

        fn finish(&mut self, _: FinishReason, _: &mut Vec<OutputEvent>) -> Result<(), OutputError> {
            Ok(())
        }

        fn holding(&self) -> bool {
            self.seen.contains(&18)
        }
        fn snapshot(&self) -> Box<dyn OutputParser> {
            Box::new(self.clone())
        }
        fn usage(&self) -> Usage {
            Usage {
                completion_tokens: self.seen.len(),
                reasoning_tokens: 0,
            }
        }
        fn diagnostic_codes(&self) -> &'static [&'static str] {
            &["invalid"]
        }
        fn retry_messages(&self) -> &'static [&'static str] {
            &["bad call"]
        }

        fn export_portable(
            &self,
        ) -> Result<keel_render::PortableParserState, keel_render::CheckpointError> {
            keel_render::PortableParserState::encode("test.atomic", 1, self)
        }

        fn import_portable(
            &mut self,
            state: &keel_render::PortableParserState,
        ) -> Result<(), keel_render::CheckpointError> {
            *self = state.decode("test.atomic", 1)?;
            Ok(())
        }
    }

    #[derive(Default)]
    struct Capture(parking_lot::Mutex<Vec<StreamEvent>>);

    impl ChunkSink for Capture {
        fn send(&self, _: u64, events: Vec<StreamEvent>) {
            self.0.lock().extend(events);
        }
    }

    fn init(parser: Box<dyn OutputParser>) -> StreamInit {
        let tokenizer =
            Tokenizer::from_json(&keel_tokenize::mock_tokenizer(&[]).to_string()).unwrap();
        StreamInit {
            parser,
            detokenizer: tokenizer.detokenizer(|_| TokenRole::Text).unwrap(),
            stop: vec!["STOP".into()],
        }
    }

    fn table() -> StreamTable {
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("output")],
            ..PoolConfig::default()
        })
        .unwrap();
        StreamTable::new(&pool, pool.lane("output").unwrap())
    }

    fn run(slot: &std::sync::Arc<super::StreamSlot>) {
        slot.log.lock().claimed = true;
        slot.run();
    }

    #[test]
    fn atomic_cut_17_25_27_preserves_history_feedback_and_retry_budget() {
        use std::sync::Arc;
        let make = || init(Box::<AtomicParser>::default());
        let mut table = table();
        let capture = Arc::new(Capture::default());
        let sink: Arc<dyn ChunkSink> = capture.clone();
        let config = StreamConfig {
            max_retries: 1,
            ..StreamConfig::standard()
        };
        let old = table.admit(9, make(), config, sink.clone());
        assert!(old.append(0, &(1..=25).collect::<Vec<_>>()));
        run(&old);
        let score = crate::RawTokenLogprob {
            logprob: -0.0,
            top_logprobs: vec![(7, f32::NEG_INFINITY)],
        };
        assert!(old.append_with_logprobs(0, &[26, 27], &[Some(score.clone())]));
        old.log.lock().claimed = true;
        assert!(matches!(
            table.suspend(9, &sink, Ok),
            Err(keel_render::CheckpointError::Busy)
        ));
        old.log.lock().claimed = false;
        let saved = table.suspend(9, &sink, Ok).unwrap();
        assert!(!old.append(0, &[28]));
        assert_eq!(saved.positions(), (17, 25, 27));
        assert_eq!(saved.history.ids, (18..=25).collect::<Vec<_>>());
        assert_eq!(saved.pending.ids, [26, 27]);
        assert_eq!(saved.submitted_usage.completion_tokens, 17);
        assert!(saved.withheld.has_output());
        let bytes = serde_json::to_vec(&saved).unwrap();
        let saved: crate::StreamCheckpoint = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            saved.pending.scores[0].as_ref().unwrap().logprob.to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(saved.pending.scores, [Some(score), None]);
        let moved = table
            .install(saved.prepare(make()).unwrap(), sink.clone())
            .unwrap();
        assert_eq!(moved.epoch(), 0);
        run(&moved);
        assert_eq!(moved.epoch(), 1);
        assert_eq!(moved.parsing.lock().head.pos, 17);
        let refused = table.suspend(9, &sink, |saved| {
            assert!(saved.has_pending_retry());
            Err::<(), _>(keel_render::CheckpointError::Busy)
        });
        assert_eq!(refused, Err(keel_render::CheckpointError::Busy));
        assert!(Arc::ptr_eq(table.get(9).unwrap(), &moved));
        let saved = table.suspend(9, &sink, Ok).unwrap();
        assert!(saved.has_pending_retry());
        let moved = table.install(saved.prepare(make()).unwrap(), sink).unwrap();
        let mut feedback = Vec::new();
        table.drain_feedback(|f| feedback.push(f));
        assert_eq!(
            feedback,
            [Feedback::Retry {
                req: 9,
                epoch: 1,
                from: 17
            }]
        );
        assert_eq!(
            *capture.0.lock(),
            [StreamEvent::Output(OutputEvent::Content("x".repeat(17)))]
        );
        assert!(moved.append(1, &(18..=27).collect::<Vec<_>>()));
        run(&moved);
        table.drain_feedback(|f| feedback.push(f));
        assert!(matches!(
            &feedback[..],
            [Feedback::Retry { .. }, Feedback::Fail { .. }]
        ));
        assert_eq!(capture.0.lock().len(), 2);
        assert!(matches!(
            capture.0.lock().last(),
            Some(StreamEvent::Error(_))
        ));
    }

    #[test]
    fn late_producer_release_keeps_retry_failure_on_the_source() {
        use std::sync::Arc;
        let mut table = table();
        let sink: Arc<dyn ChunkSink> = Arc::new(Capture::default());
        let slot = table.admit(
            9,
            init(Box::<AtomicParser>::default()),
            Default::default(),
            sink.clone(),
        );
        assert!(slot.append(0, &(1..=27).collect::<Vec<_>>()));
        run(&slot);
        assert_eq!(slot.epoch(), 1);
        assert!(slot.finish_final(0, FinishReason::Eos));
        assert!(matches!(
            table.suspend(9, &sink, Ok),
            Err(keel_render::CheckpointError::Terminal)
        ));
        run(&slot);
        let mut feedback = Vec::new();
        table.drain_feedback(|f| feedback.push(f));
        assert!(matches!(&feedback[..], [Feedback::Fail { req: 9, .. }]));
    }

    #[test]
    fn publication_fence_preserves_the_cut_and_rejects_stale_finishes() {
        use std::sync::Arc;
        let mut table = table();
        let sink: Arc<dyn ChunkSink> = Arc::new(Capture::default());
        let make = || init(Box::new(keel_render::TextOutput::new(Vec::new())));
        let slot = table.admit(3, make(), StreamConfig::standard(), sink.clone());
        let tok = Tokenizer::from_json(&keel_tokenize::mock_tokenizer(&[]).to_string()).unwrap();
        assert!(slot.append(0, &tok.encode("ok").unwrap()));
        run(&slot);
        assert!(slot.append(0, &tok.encode("ST").unwrap()));
        run(&slot);
        assert_eq!(slot.hold_output(0, 4), Ok(2));
        assert!(!slot.finish(0, FinishReason::Eos));
        assert!(!slot.finish_final(0, FinishReason::Length));
        assert!(!slot.append(0, &[1]));
        let saved = table.suspend(3, &sink, Ok).unwrap();
        let mut malformed = serde_json::to_value(&saved).unwrap();
        malformed["head"]["unscored_stop"] = serde_json::json!(usize::MAX);
        let malformed: crate::StreamCheckpoint = serde_json::from_value(malformed).unwrap();
        assert!(malformed.prepare(make()).is_err());
        let restored = table.install(saved.prepare(make()).unwrap(), sink).unwrap();
        assert_eq!(restored.hold_output(0, 4), Ok(2));
        assert!(restored.abort());
        assert!(!slot.abort());
    }

    #[test]
    fn committed_text_cut_size_is_independent_of_history() {
        use std::sync::Arc;
        struct Discard;
        impl ChunkSink for Discard {
            fn send(&self, _: u64, _: Vec<StreamEvent>) {}
        }
        let mut table = table();
        let sink: Arc<dyn ChunkSink> = Arc::new(Discard);
        let tok = Tokenizer::from_json(&keel_tokenize::mock_tokenizer(&[]).to_string()).unwrap();
        let make = || StreamInit {
            parser: Box::new(keel_render::TextOutput::new(Vec::new())),
            detokenizer: tok.detokenizer(|_| TokenRole::Text).unwrap(),
            stop: vec!["STOP".into()],
        };
        let token = tok.encode("x").unwrap()[0];
        let mut slot = table.admit(3, make(), StreamConfig::standard(), sink.clone());
        let mut last = 0;
        for n in [16384, 65536, 131072] {
            let start = Instant::now();
            for _ in last..n {
                assert!(slot.append(0, &[token]));
                run(&slot);
            }
            let parse = start.elapsed();
            let start = Instant::now();
            let mut bytes = 0;
            for _ in 0..64 {
                let saved = table.suspend(3, &sink, Ok).unwrap();
                assert_eq!(saved.positions(), (n, n, n));
                assert!(saved.history.ids.is_empty() && saved.submitted.is_none());
                let wire = serde_json::to_vec(&saved).unwrap();
                bytes = wire.len();
                assert!(bytes < 4096);
                let saved: crate::StreamCheckpoint = serde_json::from_slice(&wire).unwrap();
                slot = table
                    .install(saved.prepare(make()).unwrap(), sink.clone())
                    .unwrap();
            }
            eprintln!(
                "text n={n} added={} parse={parse:?} bytes={bytes} 64 moves={:?}",
                n - last,
                start.elapsed()
            );
            last = n;
        }
    }

    #[test]
    fn portable_split_utf8_stop_and_scores_match_uninterrupted_batches() {
        use std::sync::Arc;
        let make = || init(Box::new(keel_render::TextOutput::new(Vec::new())));
        let tokenize =
            Tokenizer::from_json(&keel_tokenize::mock_tokenizer(&[]).to_string()).unwrap();
        let tokens = tokenize.encode("€okSTOP").unwrap();
        assert_eq!(tokens.len(), 9);
        let execute = |cuts: bool| {
            let mut table = table();
            let capture = Arc::new(Capture::default());
            let sink: Arc<dyn ChunkSink> = capture.clone();
            let mut slot = table.admit(3, make(), StreamConfig::standard(), sink.clone());
            for (i, &id) in tokens.iter().enumerate() {
                let score = crate::RawTokenLogprob {
                    logprob: -(i as f32),
                    top_logprobs: vec![(id, -0.125)],
                };
                assert!(slot.append_with_logprobs(0, &[id], &[Some(score)]));
                run(&slot);
                if cuts && i + 1 < tokens.len() {
                    let saved = table.suspend(3, &sink, Ok).unwrap();
                    slot = table
                        .install(saved.prepare(make()).unwrap(), sink.clone())
                        .unwrap();
                }
            }
            let mut feedback = Vec::new();
            table.drain_feedback(|f| feedback.push(f));
            assert_eq!(
                feedback,
                [Feedback::Stop { req: 3, at: 9 }, Feedback::Done { req: 3 }]
            );
            capture.0.lock().clone()
        };
        let baseline = execute(false);
        assert_eq!(execute(true), baseline);
        assert!(baseline.contains(&StreamEvent::StopSequence("STOP".into())));
    }

    struct PanicOnFinishSink;

    impl ChunkSink for PanicOnFinishSink {
        fn send(&self, _req: RequestId, events: Vec<StreamEvent>) {
            if events.iter().any(|ev| matches!(ev, StreamEvent::Finish(_))) {
                panic!("sink panicked on complete");
            }
        }
    }

    #[test]
    fn complete_sink_panic_posts_only_fail_without_done() {
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("output")],
            ..PoolConfig::default()
        })
        .unwrap();
        let lane = pool.lane("output").unwrap();
        let mut table = StreamTable::new(&pool, lane);

        let json = serde_json::json!({
            "version": "1.0",
            "model": {"type": "WordLevel", "unk_token": "hi", "vocab": {"hi": 0}},
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            }
        });
        let detok = Tokenizer::from_json(&json.to_string())
            .unwrap()
            .detokenizer(|_| TokenRole::Text)
            .unwrap();

        let slot = table.admit(
            9,
            StreamInit {
                parser: Box::new(EchoParser),
                detokenizer: detok,
                stop: vec![],
            },
            StreamConfig {
                min_tokens: 1,
                ..StreamConfig::default()
            },
            std::sync::Arc::new(PanicOnFinishSink),
        );
        assert!(slot.append(0, &[0]));
        assert!(slot.finish(0, FinishReason::Eos));
        table.schedule();

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let stats = pool.stats();
            let lane_stats = stats.lane("output").unwrap();
            if lane_stats.running == 0 && lane_stats.queued == 0 {
                break;
            }
            assert!(Instant::now() < deadline, "stream worker did not settle");
            std::thread::yield_now();
        }

        let mut feedback = Vec::new();
        table.drain_feedback(|fb| feedback.push(fb));
        assert_eq!(feedback.len(), 1, "expected single Fail, got {feedback:?}");
        let [Feedback::Fail { req: 9, error, .. }] = feedback.as_slice() else {
            panic!("unexpected feedback: {feedback:?}");
        };
        assert_eq!(error.code, "output_sink_panic");
        assert!(error.internal);
        assert!(table.is_empty());
    }
}
