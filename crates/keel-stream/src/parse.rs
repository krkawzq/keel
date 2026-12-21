use std::{collections::VecDeque, sync::Arc};

use keel_render::{FinishReason, OutputError, OutputEvent, OutputParser, StopMatcher, Usage};
use keel_tokenize::{Detokenizer, TokenRole};

use crate::{RawTokenLogprob, StreamEvent, StreamInit, TokenLogprobInfo, TopLogprob};

#[derive(Default)]
pub(crate) struct Published {
    pub(crate) events: Vec<StreamEvent>,
    pub(crate) counts: Vec<Option<u32>>,
    pub(crate) generated: Vec<u32>,
}

#[derive(serde::Serialize, serde::Deserialize, Default, Clone)]
pub(crate) struct Batch {
    events: Vec<StreamEvent>,
    counts: Vec<Option<u32>>,
    pub(crate) generated: Vec<u32>,
    // Scores belong to the current contiguous run of content.
    logprobs: Vec<TokenLogprobInfo>,
    pub(crate) boundary: Option<Boundary>,
}

/// State immediately before the token that opened a withheld unit.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct Boundary {
    pub(crate) pos: usize,
    pub(crate) usage: Usage,
    events: usize,
}

pub(crate) enum Outcome {
    More,
    Finish(FinishReason),
    Stop(Option<String>),
}

impl Batch {
    pub(crate) fn valid_cut(&self, parsed: usize) -> bool {
        self.boundary.is_none()
            && self.generated.len() == self.events.len()
            && self.generated.is_sorted()
            && self.generated.last().is_none_or(|&n| n as usize <= parsed)
            && self.counts.len() == self.events.len()
            && (self.logprobs.is_empty()
                || matches!(
                    self.events.last(),
                    Some(StreamEvent::Output(OutputEvent::Content(_)))
                ))
            && self.events.iter().enumerate().all(|(i, e)| match e {
                StreamEvent::Output(_) => true,
                StreamEvent::Logprobs(_) => {
                    i > 0
                        && matches!(
                            self.events[i - 1],
                            StreamEvent::Output(OutputEvent::Content(_))
                        )
                }
                _ => false,
            })
    }

    pub(crate) fn has_output(&self) -> bool {
        !self.events.is_empty()
    }

    fn seal_content(&mut self) {
        if !self.logprobs.is_empty() {
            self.counts.push(Some(0));
            self.generated
                .push(self.generated.last().copied().unwrap_or(0));
            self.events
                .push(StreamEvent::Logprobs(std::mem::take(&mut self.logprobs)));
        }
    }

    fn emit(&mut self, event: OutputEvent, tokens: Option<u32>) {
        let start = self.boundary.as_ref().map_or(0, |b| b.events);
        match (self.events[start..].last_mut(), &event) {
            (
                Some(StreamEvent::Output(OutputEvent::Content(previous))),
                OutputEvent::Content(text),
            )
            | (
                Some(StreamEvent::Output(OutputEvent::Reasoning(previous))),
                OutputEvent::Reasoning(text),
            ) => previous.push_str(text),
            (
                Some(StreamEvent::Output(OutputEvent::ToolCallDelta {
                    index: previous,
                    delta,
                })),
                OutputEvent::ToolCallDelta { index, delta: text },
            ) if previous == index => delta.push_str(text),
            _ => {
                self.events.push(StreamEvent::Output(event));
                self.counts.push(tokens);
                return;
            }
        }
        let last = self.counts.last_mut().expect("merged output");
        *last = last.zip(tokens).and_then(|(a, b)| a.checked_add(b));
    }

    pub(crate) fn into_events(mut self) -> Published {
        self.seal_content();
        Published {
            events: self.events,
            counts: self.counts,
            generated: self.generated,
        }
    }

    /// A retry may replay the entire withheld unit, including the opening token.
    pub(crate) fn take_committed(&mut self) -> Published {
        let Some(Boundary { events: count, .. }) = self.boundary.take() else {
            return Published::default();
        };
        if count == 0 {
            return Published::default();
        }
        let withheld = self.events.split_off(count);
        let counts = self.counts.split_off(count);
        let generated = self.generated.split_off(count);
        Published {
            events: std::mem::replace(&mut self.events, withheld),
            counts: std::mem::replace(&mut self.counts, counts),
            generated: std::mem::replace(&mut self.generated, generated),
        }
    }

    // Let a parser append directly to the unscored text run. Stop matching
    // and scored streams always receive independent deltas.
    fn push_unscored(
        &mut self,
        work: &mut ParseState,
        token: u32,
        raw: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        let (previous, wrap): (&mut String, fn(String) -> OutputEvent) = match self
            .events
            .last_mut()
        {
            Some(StreamEvent::Output(OutputEvent::Content(text))) => (text, OutputEvent::Content),
            Some(StreamEvent::Output(OutputEvent::Reasoning(text))) => {
                (text, OutputEvent::Reasoning)
            }
            _ => return work.push(token, None, raw),
        };
        let prefix = previous.len();
        raw.push(wrap(std::mem::take(previous)));
        let result = work.push(token, None, raw);
        let Some(OutputEvent::Content(text) | OutputEvent::Reasoning(text)) = raw.first_mut()
        else {
            return Err(checkpoint_error());
        };
        if !text.is_char_boundary(prefix) {
            return Err(checkpoint_error());
        }
        std::mem::swap(previous, text);
        if result.is_err() {
            previous.truncate(prefix);
        } else if previous.len() > prefix {
            if work.parser.holding() {
                // The opening token belongs entirely to the withheld unit.
                *text = previous.split_off(prefix);
                return Ok(());
            }
            let added = work
                .visible
                .count_text(&work.detokenizer, &previous.as_bytes()[prefix..]);
            let count = self.counts.last_mut().ok_or_else(checkpoint_error)?;
            *count = count.zip(added).and_then(|(a, b)| a.checked_add(b));
            *self.generated.last_mut().ok_or_else(checkpoint_error)? =
                u32::try_from(work.parser.usage().completion_tokens)
                    .map_err(|_| checkpoint_error())?;
        }
        raw.remove(0);
        result
    }

    pub(crate) fn parse(
        &mut self,
        work: &mut ParseState,
        tokens: &[u32],
        raw_logprobs: &[Option<RawTokenLogprob>],
        finish: Option<FinishReason>,
    ) -> Result<Outcome, OutputError> {
        let mut raw = Vec::new();
        let batch_text = work.stop.is_none() && !work.track_pieces && raw_logprobs.is_empty();
        for (i, &token) in tokens.iter().enumerate() {
            let before = work.pos;
            let usage = work.parser.usage();
            let holding = work.parser.holding();
            let raw_lp = raw_logprobs.get(i).and_then(Option::as_ref);
            let result = if batch_text && !holding && self.boundary.is_none() {
                self.push_unscored(work, token, &mut raw)
            } else {
                work.push(token, raw_lp, &mut raw)
            };
            let opening = !holding && work.parser.holding();
            if opening {
                self.seal_content();
                self.boundary = Some(Boundary {
                    pos: before,
                    usage,
                    events: self.events.len(),
                });
            }
            result?;
            if !raw.is_empty() && work.filter(&mut raw, self) {
                let matched = work.matched_stop().map(ToOwned::to_owned);
                work.parser.finish(FinishReason::Stop, &mut raw)?;
                return Ok(Outcome::Stop(matched));
            }
        }
        let Some(reason) = finish else {
            return Ok(Outcome::More);
        };
        // An unfinished UTF-8 suffix cannot contribute to the completion.
        work.detokenizer.finish();
        work.parser.finish(reason, &mut raw)?;
        if work.filter(&mut raw, self) {
            let matched = work.matched_stop().map(ToOwned::to_owned);
            return Ok(Outcome::Stop(matched));
        }
        work.flush(self);
        Ok(Outcome::Finish(reason))
    }
}

fn resolve_token_logprob(
    detok: &Detokenizer,
    token_id: u32,
    decoded: Option<String>,
    raw: &RawTokenLogprob,
) -> TokenLogprobInfo {
    let bytes = detok.token_bytes(token_id).unwrap_or_default();
    // The chosen token owns the characters completed on this decoder step.
    // Alternatives have no decoder context. Preserve their exact vocabulary bytes.
    let token =
        decoded.unwrap_or_else(|| std::str::from_utf8(bytes).unwrap_or_default().to_owned());
    let top_logprobs = raw
        .top_logprobs
        .iter()
        .map(|&(cand_id, cand_lp)| {
            let cand_bytes = detok.token_bytes(cand_id).unwrap_or_default();
            let cand_text = if cand_id == token_id {
                token.clone()
            } else {
                cand_bytes
                    .utf8_chunks()
                    .map(|chunk| chunk.valid())
                    .collect()
            };
            TopLogprob {
                token: cand_text,
                logprob: cand_lp,
                bytes: cand_bytes.to_vec(),
            }
        })
        .collect();
    TokenLogprobInfo {
        token,
        logprob: raw.logprob,
        bytes: bytes.to_vec(),
        top_logprobs,
    }
}

// Only the byte cursor is mutable. Top-k strings and byte arrays can be
// shared by a live parser, its retry checkpoint and a pending stop suffix.
type ScorePiece = (usize, Option<Arc<TokenLogprobInfo>>);

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct HeldToken {
    token: u32,
    offset: usize,
    lp: Option<Arc<TokenLogprobInfo>>,
}

impl HeldToken {
    fn bytes<'a>(&self, detok: &'a Detokenizer) -> &'a [u8] {
        detok.token_bytes(self.token).unwrap_or_default()
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct StopHeldPiece {
    bytes: usize,
    lp: Option<Arc<TokenLogprobInfo>>,
}

type AlignmentReason = &'static str;

/// Text may span several vocabulary pieces or wait inside a stop matcher.
/// Match full source tokens only, never infer their count from text length.
#[derive(serde::Serialize, serde::Deserialize, Clone, Default)]
struct VisiblePieces {
    tokens: VecDeque<u32>,
    overflowed: bool,
    #[serde(deserialize_with = "alignment")]
    reason: Option<AlignmentReason>,
}

fn alignment<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<&'static str>, D::Error> {
    let name: Option<String> = serde::Deserialize::deserialize(d)?;
    name.map(|name| {
        [
            "non_text",
            "buffer_limit",
            "missing_piece",
            "piece_boundary",
        ]
        .into_iter()
        .find(|s| *s == name)
        .ok_or_else(|| serde::de::Error::custom("invalid alignment"))
    })
    .transpose()
}

impl VisiblePieces {
    fn push(&mut self, id: u32, detok: &Detokenizer) {
        if detok.role(id) != TokenRole::Text || self.overflowed {
            return;
        }
        // Tool parsers may buffer a whole document before emitting anything.
        if self.tokens.len() == 256 {
            self.overflowed = true;
            self.tokens.clear();
        } else {
            self.tokens.push_back(id);
        }
    }

    fn count(&mut self, detok: &Detokenizer, event: &OutputEvent) -> Option<u32> {
        let text = match event {
            OutputEvent::Content(t) | OutputEvent::Reasoning(t) => t.as_bytes(),
            _ => {
                self.reason.get_or_insert("non_text");
                self.tokens.clear();
                self.overflowed = false;
                return None;
            }
        };
        self.count_text(detok, text)
    }

    fn count_text(&mut self, detok: &Detokenizer, text: &[u8]) -> Option<u32> {
        if text.is_empty() {
            return Some(0);
        }
        if std::mem::take(&mut self.overflowed) {
            self.reason.get_or_insert("buffer_limit");
            return None;
        }
        let mut remaining = text;
        let mut count = 0;
        while !remaining.is_empty() {
            let Some(piece) = self.tokens.pop_front().and_then(|id| detok.token_bytes(id)) else {
                self.reason.get_or_insert("missing_piece");
                return None;
            };
            let Some(rest) = remaining.strip_prefix(piece) else {
                self.reason.get_or_insert("piece_boundary");
                self.tokens.clear();
                return None;
            };
            if !piece.is_empty() {
                count += 1;
            }
            remaining = rest;
        }
        Some(count)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct ParseCheckpoint {
    visible: VisiblePieces,
    pub(crate) pos: usize,
    parser: keel_render::PortableParserState,
    detokenizer: keel_tokenize::DetokenizerState,
    pub(crate) stop: Option<keel_render::StopState>,
    track_pieces: bool,
    unscored_parser: usize,
    unscored_stop: usize,
    parser_held: VecDeque<HeldToken>,
    stop_held: VecDeque<StopHeldPiece>,
}

pub(crate) struct ParseState {
    visible: VisiblePieces,
    pub(crate) pos: usize,
    pub(crate) parser: Box<dyn OutputParser>,
    detokenizer: Detokenizer,
    stop: Option<StopMatcher>,
    track_pieces: bool,
    // Leading unscored text may still be pending when the first logprob arrives.
    unscored_parser: usize,
    unscored_stop: usize,
    /// Text tokens buffered in `detokenizer` or `parser` awaiting content emission.
    parser_held: VecDeque<HeldToken>,
    /// Byte spans currently held in `stop`'s pending suffix buffer.
    stop_held: VecDeque<StopHeldPiece>,
}

impl Clone for ParseState {
    fn clone(&self) -> Self {
        Self {
            visible: self.visible.clone(),
            pos: self.pos,
            parser: self.parser.snapshot(),
            detokenizer: self.detokenizer.clone(),
            stop: self.stop.clone(),
            track_pieces: self.track_pieces,
            unscored_parser: self.unscored_parser,
            unscored_stop: self.unscored_stop,
            parser_held: self.parser_held.clone(),
            stop_held: self.stop_held.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.parser = source.parser.snapshot();
        self.detokenizer.clone_from(&source.detokenizer);
        self.stop.clone_from(&source.stop);
        self.visible.tokens.clone_from(&source.visible.tokens);
        self.visible.reason = source.visible.reason;
        self.visible.overflowed = source.visible.overflowed;
        self.pos = source.pos;
        self.track_pieces = source.track_pieces;
        self.unscored_parser = source.unscored_parser;
        self.unscored_stop = source.unscored_stop;
        self.parser_held.clone_from(&source.parser_held);
        self.stop_held.clone_from(&source.stop_held);
    }
}

impl ParseState {
    pub(crate) fn export(&self) -> Result<ParseCheckpoint, keel_render::CheckpointError> {
        let parser = self.parser.export_portable()?;
        if parser.payload.len() > keel_render::PortableParserState::MAX_BYTES {
            return Err(keel_render::CheckpointError::TooLarge);
        }
        keel_render::check_checkpoint_size(
            &(&self.parser_held, &self.stop_held),
            crate::StreamCheckpoint::MAX_BYTES,
        )?;
        Ok(ParseCheckpoint {
            visible: self.visible.clone(),
            pos: self.pos,
            parser,
            detokenizer: self.detokenizer.export_portable(),
            stop: self.stop.as_ref().map(StopMatcher::export_portable),
            track_pieces: self.track_pieces,
            unscored_parser: self.unscored_parser,
            unscored_stop: self.unscored_stop,
            parser_held: self.parser_held.clone(),
            stop_held: self.stop_held.clone(),
        })
    }

    pub(crate) fn restore(
        &mut self,
        saved: ParseCheckpoint,
    ) -> Result<(), keel_render::CheckpointError> {
        use keel_render::CheckpointError;
        if saved.parser.payload.len() > keel_render::PortableParserState::MAX_BYTES {
            return Err(CheckpointError::TooLarge);
        }
        if saved.visible.tokens.len() > 256
            || saved.pos > u32::MAX as usize
            || saved.unscored_parser > crate::StreamCheckpoint::MAX_BYTES
            || (!saved.track_pieces
                && (!saved.parser_held.is_empty() || !saved.stop_held.is_empty()))
            || saved.parser_held.len() > saved.pos
            || saved
                .parser_held
                .iter()
                .any(|p| p.offset >= p.bytes(&self.detokenizer).len())
        {
            return Err(CheckpointError::Invalid);
        }
        self.detokenizer
            .import_portable(saved.detokenizer)
            .map_err(|_| CheckpointError::Incompatible)?;
        match (&mut self.stop, saved.stop) {
            (Some(stop), Some(cursor)) => stop.import_portable(cursor)?,
            (None, None) => {}
            _ => return Err(CheckpointError::Incompatible),
        }
        let pending = self.stop.as_ref().map_or(0, StopMatcher::pending_bytes);
        let accounted = saved
            .stop_held
            .iter()
            .try_fold(saved.unscored_stop, |n, piece| n.checked_add(piece.bytes));
        if self.stop.as_ref().is_some_and(StopMatcher::is_stopped)
            || accounted.is_none_or(|n| n > pending)
        {
            return Err(CheckpointError::Invalid);
        }
        self.parser.import_portable(&saved.parser)?;
        let usage = self.parser.usage();
        if usage.completion_tokens > saved.pos
            || usage.reasoning_tokens > usage.completion_tokens
            || self.parser.export_portable()? != saved.parser
        {
            return Err(CheckpointError::Invalid);
        }
        self.visible = saved.visible;
        self.pos = saved.pos;
        self.track_pieces = saved.track_pieces;
        self.unscored_parser = saved.unscored_parser;
        self.unscored_stop = saved.unscored_stop;
        self.parser_held = saved.parser_held;
        self.stop_held = saved.stop_held;
        Ok(())
    }

    pub(crate) fn alignment_reason(&self) -> Option<&'static str> {
        self.visible.reason
    }
    pub(crate) fn new(init: StreamInit) -> Self {
        let stop = init
            .stop
            .iter()
            .any(|stop| !stop.is_empty())
            .then(|| StopMatcher::new(&init.stop));
        Self {
            visible: VisiblePieces::default(),
            pos: 0,
            parser: init.parser,
            detokenizer: init.detokenizer,
            stop,
            track_pieces: false,
            unscored_parser: 0,
            unscored_stop: 0,
            parser_held: VecDeque::new(),
            stop_held: VecDeque::new(),
        }
    }

    fn push(
        &mut self,
        token: u32,
        raw_lp: Option<&RawTokenLogprob>,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        let split = raw_lp.is_some()
            && self
                .detokenizer
                .token_bytes(token)
                .is_some_and(|bytes| std::str::from_utf8(bytes).is_err());
        let decoded = self.detokenizer.push(token);
        self.parser.push(token, decoded, events)?;
        let split_text = split.then(|| decoded.to_owned());
        self.visible.push(token, &self.detokenizer);
        self.pos += 1;
        if events.is_empty() && !self.parser.may_emit_held_content() {
            self.parser_held.clear();
            self.unscored_parser = 0;
            return Ok(());
        }
        // A non-content event discards parser-held scores. Avoid resolving top-k for
        // reasoning and tool deltas that cannot reach the content stream.
        if matches!(events.first(), Some(event) if !matches!(event, OutputEvent::Content(_))) {
            return Ok(());
        }
        if (raw_lp.is_some() || self.track_pieces || self.stop.is_some())
            && self.detokenizer.role(token) == TokenRole::Text
        {
            let bytes = self.detokenizer.token_bytes(token).unwrap_or_default();
            // Incomplete UTF-8 may turn into a replacement character on a later push.
            // Retain its raw span even if scoring only starts with that later token.
            if !self.track_pieces && raw_lp.is_none() && std::str::from_utf8(bytes).is_ok() {
                self.unscored_parser += bytes.len();
            } else if !bytes.is_empty() {
                self.track_pieces = true;
                let lp = raw_lp.map(|lp| {
                    Arc::new(resolve_token_logprob(
                        &self.detokenizer,
                        token,
                        split_text,
                        lp,
                    ))
                });
                self.parser_held.push_back(HeldToken {
                    token,
                    offset: 0,
                    lp,
                });
            }
        }
        Ok(())
    }

    fn emit(&mut self, batch: &mut Batch, event: OutputEvent) {
        let tokens = self.visible.count(&self.detokenizer, &event);
        batch.emit(event, tokens);
        // One parser push can emit several events or extend an existing delta.
        let total = self.parser.usage().completion_tokens as u32;
        batch.generated.resize(batch.events.len(), total);
        *batch.generated.last_mut().expect("emitted event") = total;
    }

    fn filter(&mut self, raw: &mut Vec<OutputEvent>, batch: &mut Batch) -> bool {
        for event in raw.drain(..) {
            match event {
                OutputEvent::Content(text) => {
                    let prefix = self.unscored_parser.min(text.len());
                    self.unscored_parser -= prefix;
                    if prefix == 0
                        && let Some(front) = self.parser_held.front()
                        && &front.bytes(&self.detokenizer)[front.offset..] == text.as_bytes()
                    {
                        let lp = self.parser_held.pop_front().and_then(|held| held.lp);
                        if self.stop.is_some() {
                            self.stop_held.push_back(StopHeldPiece {
                                bytes: text.len(),
                                lp,
                            });
                        } else {
                            if let Some(lp) = lp {
                                batch.logprobs.push(Arc::unwrap_or_clone(lp));
                            }
                            self.emit(batch, OutputEvent::Content(text));
                            continue;
                        }
                    } else if self.track_pieces {
                        let pieces = self.take_content_logprobs(&text.as_bytes()[prefix..]);
                        if self.stop.is_some() {
                            self.stop_held.extend(
                                pieces
                                    .into_iter()
                                    .map(|(bytes, lp)| StopHeldPiece { bytes, lp }),
                            );
                        } else {
                            batch.logprobs.extend(
                                pieces
                                    .into_iter()
                                    .filter_map(|(_, lp)| lp.map(Arc::unwrap_or_clone)),
                            );
                        }
                    }
                    if let Some(stop) = &mut self.stop {
                        let empty = text.is_empty();
                        let safe = stop.push_owned(text);
                        let matched = stop.is_stopped();
                        self.unscored_stop += prefix;
                        let released = self.unscored_stop.min(safe.len());
                        self.unscored_stop -= released;
                        self.consume_stop_held(safe.len() - released, &mut batch.logprobs);
                        if !safe.is_empty() || (empty && !matched) {
                            self.emit(batch, OutputEvent::Content(safe));
                        }
                        if matched {
                            self.stop_held.clear();
                            self.parser_held.clear();
                            return true;
                        }
                    } else {
                        self.emit(batch, OutputEvent::Content(text));
                    }
                }
                event => {
                    self.flush_stop(batch);
                    self.unscored_parser = 0;
                    self.unscored_stop = 0;
                    self.parser_held.clear();
                    self.track_pieces = false;
                    batch.seal_content();
                    self.emit(batch, event);
                }
            }
        }
        false
    }

    fn flush_stop(&mut self, batch: &mut Batch) {
        if let Some(stop) = &mut self.stop {
            let mut text = String::new();
            stop.flush(&mut text);
            if !text.is_empty() {
                self.emit(batch, OutputEvent::Content(text));
            }
            self.drain_stop_held(&mut batch.logprobs);
        }
    }

    fn flush(&mut self, batch: &mut Batch) {
        self.flush_stop(batch);
        self.parser_held.clear();
    }

    pub(crate) fn matched_stop(&self) -> Option<&str> {
        self.stop.as_ref().and_then(StopMatcher::matched_stop)
    }

    /// Advance a snapshot to a boundary whose tokens have already been validated.
    pub(crate) fn replay(
        &mut self,
        tokens: &[u32],
        raw_logprobs: &[Option<RawTokenLogprob>],
    ) -> Result<(), OutputError> {
        let mut raw = Vec::new();
        let mut discarded = Batch::default();
        for (i, &token) in tokens.iter().enumerate() {
            let raw_lp = raw_logprobs.get(i).and_then(Option::as_ref);
            self.push(token, raw_lp, &mut raw)
                .map_err(|_| checkpoint_error())?;
            if self.filter(&mut raw, &mut discarded) {
                return Err(checkpoint_error());
            }
            discarded.events.clear();
            discarded.counts.clear();
            discarded.generated.clear();
            discarded.logprobs.clear();
        }
        Ok(())
    }

    fn parser_held_starts_with(&self, mut target: &[u8]) -> bool {
        for held in &self.parser_held {
            let rem = &held.bytes(&self.detokenizer)[held.offset..];
            if rem.len() >= target.len() {
                return rem.starts_with(target);
            }
            if !target.starts_with(rem) {
                return false;
            }
            target = &target[rem.len()..];
        }
        target.is_empty()
    }

    fn discard_parser_held(&mut self, mut skip: usize) {
        while skip > 0 {
            let Some(front) = self.parser_held.front_mut() else {
                break;
            };
            let avail = front.bytes(&self.detokenizer).len() - front.offset;
            if avail <= skip {
                skip -= avail;
                self.parser_held.pop_front();
            } else {
                front.offset += skip;
                skip = 0;
            }
        }
    }

    // Hidden markup and the visible suffix can both be long, repetitive runs.
    // KMP keeps the search linear without concatenating the source queue.
    fn find_held(&self, target: &[u8]) -> Option<usize> {
        let mut failure = vec![0; target.len()];
        let mut matched = 0;
        for i in 1..target.len() {
            while matched > 0 && target[matched] != target[i] {
                matched = failure[matched - 1];
            }
            matched += usize::from(target[matched] == target[i]);
            failure[i] = matched;
        }
        matched = 0;
        let bytes = self
            .parser_held
            .iter()
            .flat_map(|h| &h.bytes(&self.detokenizer)[h.offset..]);
        for (i, &byte) in bytes.enumerate() {
            while matched > 0 && target[matched] != byte {
                matched = failure[matched - 1];
            }
            matched += usize::from(target[matched] == byte);
            if matched == target.len() {
                return Some(i + 1 - matched);
            }
        }
        None
    }

    fn consume_parser_held(&mut self, mut len: usize) -> Vec<ScorePiece> {
        let mut out = Vec::new();
        while len > 0 {
            let Some(front) = self.parser_held.front_mut() else {
                break;
            };
            let avail = front.bytes(&self.detokenizer).len() - front.offset;
            if avail == 0 {
                self.parser_held.pop_front();
                continue;
            }
            let take = avail.min(len);
            let lp = front.lp.take();
            out.push((take, lp));
            len -= take;
            if take == avail {
                self.parser_held.pop_front();
            } else {
                front.offset += take;
            }
        }
        out
    }

    /// Matches emitted content bytes against buffered text tokens, discarding any preceding
    /// non-content markup tokens (e.g. closing tags) and returning byte-aligned `(len, lp)`
    /// pieces whose lengths sum to the target length.
    fn take_content_logprobs(&mut self, target: &[u8]) -> Vec<ScorePiece> {
        if target.is_empty() {
            return Vec::new();
        }
        let match_start = if self.parser_held_starts_with(target) {
            Some(0)
        } else {
            if target.windows(3).any(|w| w == "�".as_bytes()) {
                let flat: Vec<u8> = self
                    .parser_held
                    .iter()
                    .flat_map(|h| h.bytes(&self.detokenizer)[h.offset..].iter().copied())
                    .collect();
                if let Some(pieces) = self.take_lossy_prefix(&flat, target) {
                    return pieces;
                }
            }
            self.find_held(target)
        };
        if let Some(skip) = match_start {
            self.discard_parser_held(skip);
            return self.consume_parser_held(target.len());
        }

        // Fallback when a parser synthesizes content bytes that differ from raw token bytes.
        let mut pieces = Vec::new();
        let mut remaining = target.len();
        while let Some(mut held) = self.parser_held.pop_front() {
            if let Some(lp) = held.lp.take() {
                let span = if self.parser_held.is_empty() {
                    remaining
                } else {
                    let take = remaining.min(1);
                    remaining -= take;
                    take
                };
                pieces.push((span, Some(lp)));
            }
        }
        if pieces.is_empty() {
            pieces.push((target.len(), None));
        } else {
            let sum: usize = pieces.iter().map(|(n, _)| *n).sum();
            if sum < target.len()
                && let Some(last) = pieces.last_mut()
            {
                last.0 += target.len() - sum;
            }
        }
        pieces
    }

    /// Match the detokenizer's UTF-8 replacement policy. StopMatcher counts decoded
    /// bytes, so charge the extra bytes of each U+FFFD to the last contributing token.
    fn take_lossy_prefix(&mut self, raw: &[u8], mut text: &[u8]) -> Option<Vec<ScorePiece>> {
        let mut spans = Vec::new();
        for chunk in raw.utf8_chunks() {
            let valid = chunk.valid().as_bytes();
            let n = valid.len().min(text.len());
            text = text.strip_prefix(&valid[..n])?;
            if text.is_empty() {
                spans.push((n, 0));
                break;
            }
            if chunk.invalid().is_empty() {
                return None;
            }
            text = text.strip_prefix("�".as_bytes())?;
            let len = chunk.invalid().len();
            spans.push((n + len, char::REPLACEMENT_CHARACTER.len_utf8() - len));
            if text.is_empty() {
                break;
            }
        }
        if !text.is_empty() {
            return None;
        }
        let mut pieces = Vec::new();
        for (len, extra) in spans {
            pieces.extend(self.consume_parser_held(len));
            if let Some(last) = pieces.last_mut() {
                last.0 += extra;
            }
        }
        Some(pieces)
    }

    fn consume_stop_held(&mut self, mut bytes: usize, logprobs: &mut Vec<TokenLogprobInfo>) {
        if bytes == 0 {
            return;
        }
        while bytes > 0 {
            let Some(front) = self.stop_held.front_mut() else {
                break;
            };
            if let Some(lp) = front.lp.take() {
                logprobs.push(Arc::unwrap_or_clone(lp));
            }
            if front.bytes <= bytes {
                bytes -= front.bytes;
                self.stop_held.pop_front();
            } else {
                front.bytes -= bytes;
                bytes = 0;
            }
        }
    }

    fn drain_stop_held(&mut self, logprobs: &mut Vec<TokenLogprobInfo>) {
        for piece in self.stop_held.drain(..) {
            if let Some(lp) = piece.lp {
                logprobs.push(Arc::unwrap_or_clone(lp));
            }
        }
    }
}

fn checkpoint_error() -> OutputError {
    OutputError {
        code: "stream_checkpoint",
        message: "the parser snapshot could not replay a validated token",
        internal: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_render::Usage;
    use keel_tokenize::Tokenizer;

    /// Synthetic parser that buffers `<think>...</think>` tags (marking `holding() == true` while
    /// inside an unclosed `<think>` tag) and emits `Reasoning` inside `<think>` and `Content`
    /// outside, so logprob alignment can be verified across tag buffering and stop truncation.
    #[derive(Clone, Default)]
    struct TagParser {
        in_think: bool,
        buf: String,
    }

    impl OutputParser for TagParser {
        fn push(
            &mut self,
            _token: u32,
            text: &str,
            events: &mut Vec<OutputEvent>,
        ) -> Result<(), OutputError> {
            self.buf.push_str(text);
            loop {
                if self.in_think {
                    if let Some(pos) = self.buf.find("</think>") {
                        if pos > 0 {
                            events.push(OutputEvent::Reasoning(self.buf[..pos].to_owned()));
                        }
                        self.buf.drain(..pos + "</think>".len());
                        self.in_think = false;
                    } else if !"</think>".starts_with(&self.buf) {
                        let flushed = std::mem::take(&mut self.buf);
                        events.push(OutputEvent::Reasoning(flushed));
                        break;
                    } else {
                        break;
                    }
                } else if let Some(pos) = self.buf.find("<think>") {
                    if pos > 0 {
                        events.push(OutputEvent::Content(self.buf[..pos].to_owned()));
                    }
                    self.buf.drain(..pos + "<think>".len());
                    self.in_think = true;
                } else if "<think>".starts_with(&self.buf) && !self.buf.is_empty() {
                    break;
                } else {
                    if !self.buf.is_empty() {
                        let flushed = std::mem::take(&mut self.buf);
                        events.push(OutputEvent::Content(flushed));
                    }
                    break;
                }
            }
            Ok(())
        }

        fn finish(
            &mut self,
            _reason: FinishReason,
            events: &mut Vec<OutputEvent>,
        ) -> Result<(), OutputError> {
            if !self.buf.is_empty() {
                let rem = std::mem::take(&mut self.buf);
                if self.in_think {
                    events.push(OutputEvent::Reasoning(rem));
                } else {
                    events.push(OutputEvent::Content(rem));
                }
            }
            Ok(())
        }

        fn snapshot(&self) -> Box<dyn OutputParser> {
            Box::new(self.clone())
        }

        fn holding(&self) -> bool {
            self.in_think || (!self.buf.is_empty() && "<think>".starts_with(&self.buf))
        }

        fn usage(&self) -> Usage {
            Usage::default()
        }
    }

    fn test_detok(pieces: &[&str]) -> Detokenizer {
        let vocab: serde_json::Map<_, _> = pieces
            .iter()
            .enumerate()
            .map(|(id, piece)| ((*piece).to_owned(), serde_json::json!(id)))
            .collect();
        let json = serde_json::json!({
            "version": "1.0",
            "model": {"type": "WordLevel", "unk_token": pieces[0], "vocab": vocab},
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            }
        });
        let tok = Tokenizer::from_json(&json.to_string()).unwrap();
        tok.detokenizer(|_| TokenRole::Text).unwrap()
    }

    fn mk_lp(v: f32) -> Option<RawTokenLogprob> {
        Some(RawTokenLogprob {
            logprob: v,
            top_logprobs: vec![],
        })
    }

    #[test]
    fn parser_rewriting_a_utf8_boundary_returns_an_error() {
        #[derive(Clone)]
        struct Replacing;
        impl OutputParser for Replacing {
            fn push(
                &mut self,
                _: u32,
                text: &str,
                events: &mut Vec<OutputEvent>,
            ) -> Result<(), OutputError> {
                events.clear();
                events.push(OutputEvent::Content(text.into()));
                Ok(())
            }
            fn finish(
                &mut self,
                _: FinishReason,
                _: &mut Vec<OutputEvent>,
            ) -> Result<(), OutputError> {
                Ok(())
            }
            fn snapshot(&self) -> Box<dyn OutputParser> {
                Box::new(self.clone())
            }
            fn holding(&self) -> bool {
                false
            }
            fn usage(&self) -> Usage {
                Usage::default()
            }
        }
        let mut state = ParseState::new(StreamInit {
            parser: Box::new(Replacing),
            detokenizer: test_detok(&["x", "中"]),
            stop: vec![],
        });
        let mut batch = Batch::default();
        let error = batch.parse(&mut state, &[0, 1], &[], None).err().unwrap();
        assert_eq!(error.code, "stream_checkpoint");
    }

    #[test]
    fn appended_text_is_split_at_the_opening_token() {
        #[derive(Clone, Default)]
        struct Appending(usize);
        impl OutputParser for Appending {
            fn push(
                &mut self,
                _: u32,
                text: &str,
                events: &mut Vec<OutputEvent>,
            ) -> Result<(), OutputError> {
                self.0 += 1;
                if let Some(OutputEvent::Content(run)) = events.last_mut() {
                    run.push_str(text);
                } else {
                    events.push(OutputEvent::Content(text.into()));
                }
                Ok(())
            }
            fn finish(
                &mut self,
                _: FinishReason,
                _: &mut Vec<OutputEvent>,
            ) -> Result<(), OutputError> {
                Ok(())
            }
            fn snapshot(&self) -> Box<dyn OutputParser> {
                Box::new(self.clone())
            }
            fn holding(&self) -> bool {
                self.0 == 3
            }
            fn usage(&self) -> Usage {
                Usage {
                    completion_tokens: self.0,
                    ..Usage::default()
                }
            }
        }
        let mut state = ParseState::new(StreamInit {
            parser: Box::new(Appending::default()),
            detokenizer: test_detok(&["first", "second", "held"]),
            stop: vec![],
        });
        let mut batch = Batch::default();
        batch.parse(&mut state, &[0, 1, 2], &[], None).unwrap();
        let committed = batch.take_committed();
        assert_eq!(
            committed.events,
            [StreamEvent::Output(OutputEvent::Content(
                "firstsecond".into()
            ))]
        );
        assert_eq!(committed.counts, [Some(2)]);
        assert_eq!(committed.generated, [2]);
        let withheld = batch.into_events();
        assert_eq!(
            withheld.events,
            [StreamEvent::Output(OutputEvent::Content("held".into()))]
        );
        assert_eq!(withheld.counts, [Some(1)]);
        assert_eq!(withheld.generated, [3]);
    }

    #[test]
    fn token_counts_follow_coalescing_and_withheld_output_boundaries() {
        let mut state = ParseState::new(StreamInit {
            parser: Box::new(TagParser::default()),
            detokenizer: test_detok(&["long", "a", "<", "think", ">"]),
            stop: vec![],
        });
        let mut batch = Batch::default();
        batch.parse(&mut state, &[0, 1, 2], &[], None).unwrap();
        let committed = batch.take_committed();
        assert_eq!(
            committed.events,
            [StreamEvent::Output(OutputEvent::Content("longa".into()))]
        );
        assert_eq!(committed.counts, [Some(2)]);
        batch.parse(&mut state, &[0], &[], None).unwrap();
        assert_eq!(batch.into_events().counts, [Some(2)]);
    }

    #[test]
    fn held_think_tag_and_reasoning_do_not_leak_logprobs() {
        // 0: "<", 1: "think", 2: ">", 3: "plan", 4: "</", 5: "think>", 6: "ok", 7: "foo"
        let detok = test_detok(&["<", "think", ">", "plan", "</", "think>", "ok", "foo"]);
        let mut state = ParseState::new(StreamInit {
            parser: Box::new(TagParser::default()),
            detokenizer: detok,
            stop: vec![],
        });
        let tokens = [0, 1, 2, 3, 4, 5, 6];
        let lps: Vec<_> = (0..tokens.len()).map(|i| mk_lp(-(i as f32))).collect();
        let mut batch = Batch::default();
        let outcome = batch
            .parse(&mut state, &tokens, &lps, Some(FinishReason::Eos))
            .unwrap();
        assert!(matches!(outcome, Outcome::Finish(FinishReason::Eos)));
        let lp_tokens: Vec<&str> = batch.logprobs.iter().map(|l| l.token.as_str()).collect();
        assert_eq!(lp_tokens, vec!["ok"]);
        assert!((batch.logprobs[0].logprob - (-6.0)).abs() < 1e-6);
    }

    #[test]
    fn false_alarm_tag_prefix_preserves_held_content_logprobs() {
        // 0: "<", 1: "foo" -> "<" was held as potential "<think>", then flushed as Content("<foo").
        let detok = test_detok(&["<", "foo"]);
        let mut state = ParseState::new(StreamInit {
            parser: Box::new(TagParser::default()),
            detokenizer: detok,
            stop: vec![],
        });
        let tokens = [0, 1];
        let lps = vec![mk_lp(-0.5), mk_lp(-1.5)];
        let mut batch = Batch::default();
        let outcome = batch
            .parse(&mut state, &tokens, &lps, Some(FinishReason::Eos))
            .unwrap();
        assert!(matches!(outcome, Outcome::Finish(FinishReason::Eos)));
        let lp_tokens: Vec<&str> = batch.logprobs.iter().map(|l| l.token.as_str()).collect();
        assert_eq!(lp_tokens, vec!["<", "foo"]);
    }

    #[test]
    fn identical_content_fragments_keep_the_score_on_the_later_fragment() {
        let mut state = ParseState::new(StreamInit {
            parser: Box::new(TagParser::default()),
            detokenizer: test_detok(&["<", "x"]),
            stop: vec!["<x".into()],
        });
        let mut batch = Batch::default();
        batch.parse(&mut state, &[0], &[], None).unwrap();
        let mut raw = Vec::new();
        state.push(0, mk_lp(-0.5).as_ref(), &mut raw).unwrap();
        assert_eq!(raw, [OutputEvent::Content("<<".into())]);
        // A parser may emit the held prefix and the current token separately.
        raw = vec![OutputEvent::Content("<".into()); 2];
        assert!(!state.filter(&mut raw, &mut batch));
        assert_eq!(
            batch.events,
            [StreamEvent::Output(OutputEvent::Content("<".into()))]
        );
        assert!(batch.logprobs.is_empty());
        let outcome = batch.parse(&mut state, &[1], &[mk_lp(-0.8)], None).unwrap();
        assert!(matches!(outcome, Outcome::Stop(Some(ref s)) if s == "<x"));
        assert!(batch.logprobs.is_empty());
    }

    #[test]
    fn checkpoint_shares_scores_but_advances_stop_cursors_independently() {
        let mut state = ParseState::new(StreamInit {
            parser: Box::new(TagParser::default()),
            detokenizer: test_detok(&["S", "TOP", "afe"]),
            stop: vec!["STOP".into()],
        });
        let mut batch = Batch::default();
        batch.parse(&mut state, &[0], &[mk_lp(-0.1)], None).unwrap();
        let mut snapshot = state.clone();
        let score = |s: &ParseState| s.stop_held[0].lp.as_ref().unwrap().clone();
        assert!(Arc::ptr_eq(&score(&state), &score(&snapshot)));
        assert!(matches!(
            batch.parse(&mut state, &[1], &[mk_lp(-0.2)], None).unwrap(),
            Outcome::Stop(_)
        ));
        assert!(batch.logprobs.is_empty());
        let mut resumed = Batch::default();
        resumed
            .parse(&mut snapshot, &[2], &[mk_lp(-0.3)], Some(FinishReason::Eos))
            .unwrap();
        assert_eq!(
            resumed
                .logprobs
                .iter()
                .map(|p| p.logprob)
                .collect::<Vec<_>>(),
            [-0.1, -0.3]
        );
        assert_eq!(resumed.counts, [Some(2)]);
    }

    #[test]
    fn multi_token_stop_discards_buffered_suffix_logprobs() {
        // 0: "hi", 1: "S", 2: "T", 3: "OP", 4: "AR"
        let detok = test_detok(&["hi", "S", "T", "OP", "AR"]);
        let mut state = ParseState::new(StreamInit {
            parser: Box::new(TagParser::default()),
            detokenizer: detok.clone(),
            stop: vec!["STOP".into()],
        });
        let mut batch = Batch::default();
        let outcome = batch
            .parse(
                &mut state,
                &[0, 1, 2, 3],
                &[mk_lp(-0.1), mk_lp(-0.2), mk_lp(-0.3), mk_lp(-0.4)],
                Some(FinishReason::Eos),
            )
            .unwrap();
        assert!(matches!(outcome, Outcome::Stop(Some(ref s)) if s == "STOP"));
        let lp_tokens: Vec<&str> = batch.logprobs.iter().map(|l| l.token.as_str()).collect();
        assert_eq!(lp_tokens, vec!["hi"]);
        assert_eq!(batch.counts, [Some(1)]);

        // False alarm ("STAR") releases held "S" and "T" logprobs in order.
        let mut state2 = ParseState::new(StreamInit {
            parser: Box::new(TagParser::default()),
            detokenizer: detok,
            stop: vec!["STOP".into()],
        });
        let mut batch2 = Batch::default();
        let outcome2 = batch2
            .parse(
                &mut state2,
                &[0, 1, 2, 4],
                &[mk_lp(-0.1), mk_lp(-0.2), mk_lp(-0.3), mk_lp(-0.5)],
                Some(FinishReason::Eos),
            )
            .unwrap();
        assert!(matches!(outcome2, Outcome::Finish(FinishReason::Eos)));
        let lp_tokens2: Vec<&str> = batch2.logprobs.iter().map(|l| l.token.as_str()).collect();
        assert_eq!(lp_tokens2, vec!["hi", "S", "T", "AR"]);
    }
}
