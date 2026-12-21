//! Unified stateful [`ResponseEncoder`] driving streaming SSE or buffered JSON responses
//! with deferred HTTP status selection and idempotent terminal error handling.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use keel_protocol::{ApiError, Surface, ToolType};
use keel_render::{FinishReason, OutputEvent, ToolPayload, Usage};
use keel_stream::{StreamEvent, TokenLogprobInfo};

use crate::anthropic::{self, AnthropicStreamState};
use crate::chat::{self, ChatStreamState};
use crate::error::{encode_error_json, output_error_to_api};
use crate::responses::{self, ResponsesStreamState};
use crate::types::{
    CONTENT_TYPE_JSON, CONTENT_TYPE_SSE, ResponseFrame, ResponseHeadMeta, ResponseTarget,
};

// An index determines the public call ID. A closed index cannot be reused.
#[derive(Default)]
struct Calls(HashMap<usize, Option<ToolType>>);

// Sort only when moving. Live tool validation stays a hash lookup.
impl serde::Serialize for Calls {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let ordered: std::collections::BTreeMap<_, _> = self
            .0
            .iter()
            .map(|(&index, &kind)| {
                (
                    index,
                    kind.map(keel_render::codec::SerializedToolType::from),
                )
            })
            .collect();
        s.collect_seq(ordered)
    }
}

impl<'de> serde::Deserialize<'de> for Calls {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let entries: Vec<(usize, Option<keel_render::codec::SerializedToolType>)> =
            serde::Deserialize::deserialize(d)?;
        Ok(Self(
            entries
                .into_iter()
                .map(|(i, k)| (i, k.map(Into::into)))
                .collect(),
        ))
    }
}

impl Calls {
    fn accept(&mut self, event: &StreamEvent) -> bool {
        match event {
            StreamEvent::Output(output) => self.accept_output(output),
            StreamEvent::Finish(FinishReason::Eos | FinishReason::Stop) => {
                self.0.values().all(Option::is_none)
            }
            _ => true,
        }
    }

    fn accept_output(&mut self, event: &OutputEvent) -> bool {
        match event {
            OutputEvent::ToolCallStart { index, tool } => {
                self.0.insert(*index, Some(tool.kind)).is_none()
            }
            OutputEvent::ToolCallDelta { index, .. } => {
                self.0.get(index).is_some_and(Option::is_some)
            }
            OutputEvent::ToolCallEnd { index } => {
                self.0.get_mut(index).and_then(Option::take).is_some()
            }
            OutputEvent::ToolCall {
                index,
                tool,
                payload,
            } => {
                matches!(
                    (tool.kind, payload),
                    (ToolType::Function, ToolPayload::Function(_))
                        | (ToolType::Custom, ToolPayload::Custom(_))
                ) && self.0.insert(*index, None).is_none()
            }
            _ => true,
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Default)]
struct MessagesStream {
    state: AnthropicStreamState,
    custom: Option<(usize, String)>,
}

impl MessagesStream {
    fn push(
        &mut self,
        target: &ResponseTarget,
        event: &StreamEvent,
        emit: &mut impl FnMut(Vec<u8>, bool),
    ) -> Option<ApiError> {
        // A custom tool can emit arbitrary text. Messages requires a JSON
        // object, so select the same representation as buffered output once
        // the input is known. Function arguments can stream directly.
        match event {
            StreamEvent::Output(OutputEvent::ToolCallStart { index, tool })
                if tool.kind == ToolType::Custom =>
            {
                self.custom = Some((*index, String::new()));
            }
            StreamEvent::Output(OutputEvent::ToolCallDelta { index, delta }) => {
                if let Some((open, raw)) = &mut self.custom
                    && *open == *index
                {
                    raw.push_str(delta);
                    return None;
                }
            }
            StreamEvent::Output(OutputEvent::ToolCallEnd { .. })
            | StreamEvent::Finish(FinishReason::Length | FinishReason::Abort) => {
                if let Some((index, raw)) = self.custom.take() {
                    let delta = if matches!(
                        keel_render::JsonPrefix::decode(&raw),
                        Some(serde_json::Value::Object(_))
                    ) {
                        raw
                    } else {
                        serde_json::json!({"raw": raw}).to_string()
                    };
                    let input = StreamEvent::Output(OutputEvent::ToolCallDelta { index, delta });
                    if let Some(error) = self.state.push(target, &input, emit) {
                        return Some(error);
                    }
                }
            }
            _ => {}
        }
        self.state.push(target, event, emit)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
enum ModeState {
    Finished,
    ChatStream(ChatStreamState),
    AnthropicStream(MessagesStream),
    ResponsesStream(ResponsesStreamState),
    Buffered {
        events: Vec<OutputEvent>,
        logprobs: Vec<TokenLogprobInfo>,
        message_starts: Vec<usize>,
        last_usage: Usage,
        stop_sequence: Option<String>,
    },
}

/// Stateful encoder transforming `keel-stream::StreamEvent`s (and out-of-band [`ApiError`]s)
/// into protocol-compliant [`ResponseFrame`]s for OpenAI Chat, OpenAI Responses, or
/// Anthropic Messages.
///
/// The first emitted [`ResponseFrame`] always carries [`ResponseHeadMeta`], deferring the
/// HTTP status code and content type until either the first streaming chunk is emitted or
/// the buffered response / error is finalized.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ResponseEncoder {
    target: ResponseTarget,
    created: u64,
    calls: Calls,
    frames: FrameState,
    mode: ModeState,
}

#[derive(serde::Serialize, serde::Deserialize, Default)]
struct FrameState {
    seq: u64,
    generated_tokens: u32,
    head_emitted: bool,
    finished: bool,
}

impl ResponseEncoder {
    pub fn new(target: ResponseTarget) -> Self {
        let created = target.created_at.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        });
        let mode = if !target.stream {
            ModeState::Buffered {
                events: Vec::new(),
                logprobs: Vec::new(),
                message_starts: Vec::new(),
                last_usage: Usage::default(),
                stop_sequence: None,
            }
        } else {
            match target.envelope.surface {
                Surface::Chat => ModeState::ChatStream(ChatStreamState::default()),
                Surface::Messages | Surface::CountTokens => {
                    ModeState::AnthropicStream(MessagesStream::default())
                }
                Surface::Responses => ModeState::ResponsesStream(ResponsesStreamState::default()),
            }
        };
        Self {
            target,
            created,
            calls: Calls::default(),
            frames: FrameState::default(),
            mode,
        }
    }

    /// Fence a detached producer through the same idempotent finished state
    /// used by terminal encoding, without adding a frame.
    pub fn retire(&mut self) {
        self.frames.finished = true;
        self.release_buffers();
    }

    pub fn request_id(&self) -> u64 {
        self.target.req_id
    }

    pub fn last_encoded_seq(&self) -> u64 {
        self.frames.seq
    }

    pub(crate) fn generated_tokens(&self) -> u32 {
        self.frames.generated_tokens
    }

    pub fn export_portable(&self) -> Result<String, keel_render::CheckpointError> {
        crate::handover::bounded_json(&("keel.response", 1u16, self.target.completion_id(), self))
    }

    pub fn import_portable(data: &str) -> Result<Self, keel_render::CheckpointError> {
        use keel_render::CheckpointError;
        keel_render::check_checkpoint_json(data, crate::handover::MAX_OUTPUT_BYTES)?;
        let (codec, version, id, saved): (String, u16, String, Self) =
            serde_json::from_str(data).map_err(|_| CheckpointError::Invalid)?;
        let mode_ok = match &saved.mode {
            ModeState::Finished => saved.frames.finished,
            ModeState::Buffered {
                message_starts,
                logprobs,
                events,
                ..
            } => {
                let mut calls = Calls::default();
                !saved.target.stream
                    && saved.frames.seq == 0
                    && events.iter().all(|event| calls.accept_output(event))
                    && calls.0 == saved.calls.0
                    && message_starts.is_sorted()
                    && message_starts.len()
                        == if saved.surface() == Surface::Responses {
                            events
                                .iter()
                                .filter(|e| matches!(e, OutputEvent::Content(_)))
                                .count()
                        } else {
                            0
                        }
                    && message_starts.last().is_none_or(|&n| n <= logprobs.len())
            }
            ModeState::ChatStream(s) => {
                saved.target.stream
                    && saved.surface() == Surface::Chat
                    && s.has_tool_calls == !saved.calls.0.is_empty()
                    && s.started == saved.frames.head_emitted
                    && s.valid_id(&id)
            }
            ModeState::ResponsesStream(s) => {
                saved.target.stream
                    && saved.surface() == Surface::Responses
                    && s.started == saved.frames.head_emitted
                    && s.valid_cursor(&saved.target, &saved.calls.0, saved.frames.seq)
            }
            ModeState::AnthropicStream(s) => {
                let mut open = saved
                    .calls
                    .0
                    .iter()
                    .filter_map(|(&i, kind)| kind.map(|k| (i, k)));
                let call = open.next();
                saved.target.stream
                    && s.state.valid_cursor(saved.frames.seq)
                    && s.state.has_tool_calls == !saved.calls.0.is_empty()
                    && open.next().is_none()
                    && s.state.open_call() == call.map(|(i, _)| i)
                    && s.custom.as_ref().map(|(i, _)| *i)
                        == call.and_then(|(i, k)| (k == ToolType::Custom).then_some(i))
                    && matches!(saved.surface(), Surface::Messages | Surface::CountTokens)
            }
        };
        if codec != "keel.response"
            || version != 1
            || !mode_ok
            || saved.frames.finished != matches!(&saved.mode, ModeState::Finished)
            || saved.frames.head_emitted != (saved.frames.seq != 0)
            || saved.frames.seq > u64::MAX / 32
            || id != saved.target.completion_id()
            || saved.target.created_at.is_some_and(|t| t != saved.created)
        {
            return Err(CheckpointError::Invalid);
        }
        keel_render::check_checkpoint_encoding(&("keel.response", 1u16, id, &saved), data)?;
        Ok(saved)
    }

    pub fn surface(&self) -> Surface {
        self.target.envelope.surface
    }

    pub fn is_stream(&self) -> bool {
        self.target.stream
    }

    /// Returns `true` once HTTP response headers have been committed on an emitted frame.
    pub fn has_started(&self) -> bool {
        self.frames.head_emitted
    }

    /// Returns `true` once a terminal frame (completion or error) has been emitted.
    pub fn is_finished(&self) -> bool {
        self.frames.finished
    }

    /// Consumes a batch of [`StreamEvent`]s and returns zero or more encoded [`ResponseFrame`]s.
    pub fn push(&mut self, events: &[StreamEvent]) -> Vec<ResponseFrame> {
        self.push_counted(events, &[])
    }

    /// Annotate emitted frames only. Hidden reasoning and withheld parser
    /// output must not contribute to measured gateway delivery.
    pub fn push_counted(
        &mut self,
        events: &[StreamEvent],
        counts: &[Option<u32>],
    ) -> Vec<ResponseFrame> {
        self.push_progress(events, counts, &[])
    }

    /// Preserve generation progress independently of visible text alignment.
    pub fn push_progress(
        &mut self,
        events: &[StreamEvent],
        counts: &[Option<u32>],
        generated: &[u32],
    ) -> Vec<ResponseFrame> {
        if self.frames.finished {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut idx = 0;
        while idx < events.len() {
            if self.frames.finished {
                break;
            }
            let ev = &events[idx];
            idx += 1;
            if !self.calls.accept(ev) {
                keel_observability::Event::new("response", "response.invalid_tool_sequence")
                    .req(self.target.req_id)
                    .label("error_stage", "output_encode")
                    .label("error_code", "invalid_tool_sequence")
                    .error()
                    .emit();
                out.extend(self.fail(&crate::types::invalid_tool_sequence()));
                break;
            }
            // A direct encoder caller may supply usage without per-event progress.
            // Publish those totals only on the successful terminal frame.
            if matches!(ev, StreamEvent::Finish(_)) {
                let usage = match &self.mode {
                    ModeState::Finished => break,
                    ModeState::Buffered { last_usage, .. } => last_usage,
                    ModeState::ChatStream(s) => &s.last_usage,
                    ModeState::ResponsesStream(s) => &s.last_usage,
                    ModeState::AnthropicStream(s) => &s.state.last_usage,
                };
                self.frames.generated_tokens = self
                    .frames
                    .generated_tokens
                    .max(u32::try_from(usage.completion_tokens).unwrap_or(u32::MAX));
            }
            match &mut self.mode {
                ModeState::Finished => break,
                ModeState::Buffered {
                    events: buffered,
                    logprobs,
                    message_starts,
                    last_usage,
                    stop_sequence,
                } => match ev {
                    StreamEvent::Output(o) => match (buffered.last_mut(), o) {
                        (_, OutputEvent::Reasoning(text))
                            if text.is_empty() || self.target.exclude_reasoning() => {}
                        (_, OutputEvent::Content(text)) if text.is_empty() => {}
                        (Some(OutputEvent::Content(prev)), OutputEvent::Content(text))
                        | (Some(OutputEvent::Reasoning(prev)), OutputEvent::Reasoning(text)) => {
                            prev.push_str(text)
                        }
                        (
                            Some(OutputEvent::ToolCallDelta { index, delta }),
                            OutputEvent::ToolCallDelta {
                                index: next,
                                delta: text,
                            },
                        ) if index == next => delta.push_str(text),
                        (_, OutputEvent::Content(_)) => {
                            if self.target.envelope.surface == Surface::Responses {
                                message_starts.push(logprobs.len());
                            }
                            buffered.push(o.clone());
                        }
                        _ => buffered.push(o.clone()),
                    },
                    StreamEvent::Logprobs(entries) => {
                        if matches!(
                            self.target.envelope.surface,
                            Surface::Chat | Surface::Responses
                        ) {
                            logprobs.extend_from_slice(entries);
                        }
                    }
                    StreamEvent::Usage(u) => *last_usage = *u,
                    StreamEvent::StopSequence(seq) => *stop_sequence = Some(seq.clone()),
                    StreamEvent::Finish(reason) => {
                        let raw_events = std::mem::take(buffered);
                        let collected_logprobs = std::mem::take(logprobs);
                        let usage = *last_usage;
                        let matched_stop = stop_sequence.take();
                        let payload = match self.target.envelope.surface {
                            Surface::Chat => chat::encode_buffered(
                                &self.target,
                                self.created,
                                raw_events,
                                &collected_logprobs,
                                *reason,
                                usage,
                            ),
                            Surface::Messages | Surface::CountTokens => anthropic::encode_buffered(
                                &self.target,
                                raw_events,
                                *reason,
                                usage,
                                matched_stop.as_deref(),
                            ),
                            Surface::Responses => responses::encode_buffered(
                                &self.target,
                                self.created,
                                raw_events,
                                &collected_logprobs,
                                message_starts,
                                *reason,
                                usage,
                            ),
                        };
                        out.push(self.frames.make_frame(
                            Some(ResponseHeadMeta {
                                status: 200,
                                content_type: CONTENT_TYPE_JSON,
                                is_stream: false,
                            }),
                            payload,
                            true,
                        ));
                    }
                    StreamEvent::Error(err) => {
                        let api_err = output_error_to_api(err);
                        if let Some(frame) = self.fail(&api_err) {
                            out.push(frame);
                        }
                    }
                },
                ModeState::ChatStream(_)
                | ModeState::AnthropicStream(_)
                | ModeState::ResponsesStream(_) => {
                    let total = generated.get(idx - 1).copied().unwrap_or_default();
                    let output_tokens = match ev {
                        StreamEvent::Output(
                            OutputEvent::Content(t) | OutputEvent::Reasoning(t),
                        ) if !t.is_empty() => counts.get(idx - 1).copied().flatten(),
                        StreamEvent::Output(
                            OutputEvent::ToolCallStart { .. }
                            | OutputEvent::ToolCallDelta { .. }
                            | OutputEvent::ToolCall { .. },
                        ) => None,
                        _ => Some(0),
                    };
                    let paired_logprobs =
                        if matches!(ev, StreamEvent::Output(OutputEvent::Content(_)))
                            && let Some(StreamEvent::Logprobs(lps)) = events.get(idx)
                        {
                            idx += 1;
                            Some(lps.as_slice())
                        } else {
                            None
                        };
                    let mut emit = |payload, is_final| {
                        let head = (!self.frames.head_emitted).then_some(ResponseHeadMeta {
                            status: 200,
                            content_type: CONTENT_TYPE_SSE,
                            is_stream: true,
                        });
                        // An out-of-band terminal error has no new parser usage.
                        self.frames.generated_tokens = self.frames.generated_tokens.max(total);
                        let mut frame = self.frames.make_frame(head, payload, is_final);
                        frame.output_tokens = output_tokens;
                        frame.failed = matches!(ev, StreamEvent::Finish(FinishReason::Abort));
                        out.push(frame);
                    };
                    let err_opt = match &mut self.mode {
                        ModeState::ChatStream(s) => s.push(
                            &self.target,
                            self.created,
                            ev,
                            paired_logprobs,
                            &self.calls.0,
                            &mut emit,
                        ),
                        ModeState::AnthropicStream(s) => s.push(&self.target, ev, &mut emit),
                        ModeState::ResponsesStream(s) => {
                            s.push(&self.target, self.created, ev, paired_logprobs, &mut emit)
                        }
                        ModeState::Buffered { .. } | ModeState::Finished => unreachable!(),
                    };
                    if let Some(api_err) = err_opt
                        && let Some(frame) = self.fail(&api_err)
                    {
                        out.push(frame);
                    }
                }
            }
        }
        if self.frames.finished {
            self.release_buffers();
        }
        out
    }

    fn release_buffers(&mut self) {
        self.mode = ModeState::Finished;
        self.calls = Calls::default();
    }

    /// Terminates the response with an [`ApiError`].
    ///
    /// - If no frame has been emitted yet (including all non-streaming requests and streaming
    ///   requests that fail before the first SSE chunk), emits a single final frame carrying
    ///   the real HTTP error status and `application/json` body (`is_stream: false`).
    /// - If streaming has already begun, emits the surface-specific terminal SSE error event
    ///   (`data: {"error":...}\n\ndata: [DONE]\n\n`, Anthropic `event: error`, or Responses
    ///   `event: response.failed`).
    /// - Idempotent: returns `None` if the encoder has already emitted a terminal frame.
    pub fn fail(&mut self, error: &ApiError) -> Option<ResponseFrame> {
        if self.frames.finished {
            return None;
        }
        keel_observability::Event::new("response", "response.error_encoded")
            .req(self.target.req_id)
            .label("error_stage", "output_encode")
            .label("error_kind", error.kind.default_code())
            .flag("after_first_frame", self.frames.head_emitted)
            .detail()
            .emit();
        if !self.frames.head_emitted {
            self.release_buffers();
            let (status, payload) = encode_error_json(self.target.envelope.surface, error);
            return Some(self.frames.make_frame(
                Some(ResponseHeadMeta {
                    status,
                    content_type: CONTENT_TYPE_JSON,
                    is_stream: false,
                }),
                payload,
                true,
            ));
        }
        let payload = match &mut self.mode {
            ModeState::ChatStream(s) => s.fail_after_start(error),
            ModeState::AnthropicStream(s) => s.state.fail_after_start(error),
            ModeState::ResponsesStream(s) => s.fail_after_start(&self.target, self.created, error),
            ModeState::Buffered { .. } | ModeState::Finished => unreachable!(),
        };
        self.release_buffers();
        let mut frame = self.frames.make_frame(None, payload, true);
        frame.failed = true;
        Some(frame)
    }
}

impl FrameState {
    fn make_frame(
        &mut self,
        head: Option<ResponseHeadMeta>,
        payload: Vec<u8>,
        is_final: bool,
    ) -> ResponseFrame {
        self.seq += 1;
        if head.is_some() {
            self.head_emitted = true;
        }
        if is_final {
            self.finished = true;
        }
        ResponseFrame {
            head,
            seq: self.seq,
            failed: head.is_some_and(|h| h.status >= 400),
            output_tokens: Some(0),
            generated_tokens: self.generated_tokens,
            payload,
            is_final,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_protocol::{Envelope, ErrorKind, Surface, ToolType};
    use keel_render::{FinishReason, OutputError, ToolIdentity, ToolPayload};

    fn test_envelope(surface: Surface) -> Envelope {
        Envelope {
            surface,
            anthropic_version: None,
            anthropic_beta: None,
            include: None,
            reasoning_summary: None,
            reasoning_exclude: None,
            thinking_display: None,
            context_window_capped: false,
        }
    }

    fn test_target(surface: Surface, stream: bool) -> ResponseTarget {
        ResponseTarget {
            req_id: 7,
            model: "test-model".into(),
            envelope: test_envelope(surface),
            stream,
            include_usage: true,
            prompt_usage: crate::PromptUsage {
                prompt_tokens: 12,
                cached_tokens: 4,
            },
            created_at: Some(1_700_000_000),
        }
    }

    #[test]
    fn moving_an_open_call_requires_matching_surface_state() {
        for surface in [Surface::Chat, Surface::Messages, Surface::Responses] {
            let mut encoder = ResponseEncoder::new(test_target(surface, true));
            encoder.push(&[StreamEvent::Output(OutputEvent::ToolCallStart {
                index: 4,
                tool: ToolIdentity {
                    kind: ToolType::Custom,
                    name: "test".into(),
                    namespace: None,
                },
            })]);
            let wire = encoder.export_portable().unwrap();
            assert!(ResponseEncoder::import_portable(&wire).is_ok());
            assert!(ResponseEncoder::import_portable(&wire[..wire.len() - 1]).is_err());
            encoder.calls.0.clear();
            assert!(ResponseEncoder::import_portable(&encoder.export_portable().unwrap()).is_err());
        }
    }

    #[test]
    fn finish_counts_generated_tokens_after_restore_without_progress_hints() {
        let usage = Usage {
            completion_tokens: 42,
            reasoning_tokens: 2,
        };
        for surface in [Surface::Chat, Surface::Messages, Surface::Responses] {
            for stream in [false, true] {
                let mut encoder = ResponseEncoder::new(test_target(surface, stream));
                encoder.push(&[StreamEvent::Usage(usage)]);
                let mut moved =
                    ResponseEncoder::import_portable(&encoder.export_portable().unwrap()).unwrap();
                let frames = moved.push(&[StreamEvent::Finish(FinishReason::Length)]);
                assert_eq!(frames[0].generated_tokens, 42);
            }
        }
    }

    #[test]
    fn checkpoint_preserves_wall_clock_and_nan_payloads() {
        let mut target = test_target(Surface::Chat, false);
        target.created_at = None;
        let mut encoder = ResponseEncoder::new(target);
        encoder.created = 123456;
        encoder.push(&[StreamEvent::Logprobs(vec![TokenLogprobInfo {
            token: "x".into(),
            bytes: vec![120],
            logprob: f32::from_bits(0x7fc0_1234),
            top_logprobs: vec![keel_stream::TopLogprob {
                token: "y".into(),
                bytes: vec![121],
                logprob: -0.0,
            }],
        }])]);
        let saved = encoder.export_portable().unwrap();
        let restored = ResponseEncoder::import_portable(&saved).unwrap();
        assert_eq!(restored.created, 123456);
        let ModeState::Buffered { logprobs, .. } = restored.mode else {
            panic!("buffered")
        };
        assert_eq!(logprobs[0].logprob.to_bits(), 0x7fc0_1234);
        assert_eq!(
            logprobs[0].top_logprobs[0].logprob.to_bits(),
            (-0.0f32).to_bits()
        );
    }

    #[test]
    fn every_surface_keeps_exact_frames_at_every_event_boundary() {
        use StreamEvent::{Finish, Output};
        let tool = ToolIdentity {
            kind: ToolType::Function,
            name: "find".into(),
            namespace: None,
        };
        let batches = [
            vec![Output(OutputEvent::Reasoning("think".into()))],
            vec![Output(OutputEvent::Reasoning(" more".into()))],
            vec![
                Output(OutputEvent::Content("€".into())),
                StreamEvent::Logprobs(vec![TokenLogprobInfo {
                    token: "€".into(),
                    logprob: -0.1,
                    bytes: "€".as_bytes().to_vec(),
                    top_logprobs: vec![keel_stream::TopLogprob {
                        token: "a".into(),
                        bytes: vec![97],
                        logprob: -1.5,
                    }],
                }]),
            ],
            vec![Output(OutputEvent::ToolCallStart {
                index: 0,
                tool: tool.clone(),
            })],
            vec![Output(OutputEvent::ToolCallDelta {
                index: 0,
                delta: "{\"x\":".into(),
            })],
            vec![Output(OutputEvent::ToolCallDelta {
                index: 0,
                delta: "1}".into(),
            })],
            vec![Output(OutputEvent::ToolCallEnd { index: 0 })],
            vec![Output(OutputEvent::ToolCall {
                index: 1,
                tool,
                payload: ToolPayload::Function("{}".into()),
            })],
            vec![StreamEvent::Usage(Usage {
                completion_tokens: 12,
                reasoning_tokens: 2,
            })],
            vec![Finish(FinishReason::Eos)],
        ];
        for surface in [Surface::Chat, Surface::Responses, Surface::Messages] {
            for stream in [false, true] {
                let run = |moving| {
                    let mut encoder = ResponseEncoder::new(test_target(surface, stream));
                    let mut frames = Vec::new();
                    for (i, events) in batches.iter().enumerate() {
                        if moving {
                            let saved = encoder.export_portable().unwrap();
                            encoder = ResponseEncoder::import_portable(&saved).unwrap();
                        }
                        frames.extend(encoder.push_progress(events, &[Some(1)], &[i as u32]));
                    }
                    assert!(encoder.is_finished());
                    let mut done =
                        ResponseEncoder::import_portable(&encoder.export_portable().unwrap())
                            .unwrap();
                    assert!(done.push(&[Finish(FinishReason::Eos)]).is_empty());
                    frames
                };
                let expected = run(false);
                assert_eq!(run(true), expected);
                assert_eq!(expected.iter().filter(|f| f.is_final).count(), 1);
                assert_eq!(expected.iter().filter(|f| f.head.is_some()).count(), 1);
                assert!(
                    expected
                        .iter()
                        .enumerate()
                        .all(|(i, f)| !f.failed && f.seq == i as u64 + 1)
                );
                if stream && surface == Surface::Chat {
                    let bytes: Vec<_> = expected.into_iter().flat_map(|f| f.payload).collect();
                    assert_eq!(
                        String::from_utf8(bytes).unwrap().matches("[DONE]").count(),
                        1
                    );
                }
            }
        }
    }

    #[test]
    fn error_json_maps_kind_to_openai_and_anthropic_types() {
        let err = ApiError::overloaded("queue_full", "prefill queue is full");
        let (st_oa, body_oa) = encode_error_json(Surface::Chat, &err);
        assert_eq!(st_oa, 503);
        let v_oa: serde_json::Value = serde_json::from_slice(&body_oa).unwrap();
        assert_eq!(v_oa["error"]["type"], "server_error");
        assert_eq!(v_oa["error"]["code"], "queue_full");
        assert!(v_oa["error"]["param"].is_null());

        let (st_an, body_an) = encode_error_json(Surface::Messages, &err);
        assert_eq!(st_an, 503);
        let v_an: serde_json::Value = serde_json::from_slice(&body_an).unwrap();
        assert_eq!(v_an["type"], "error");
        assert_eq!(v_an["error"]["type"], "overloaded_error");
        assert_eq!(v_an["error"]["message"], "prefill queue is full");

        let bad =
            ApiError::bad_request("invalid_task", "unknown task").with_param("messages[0].task");
        let (st_bad, body_bad) = encode_error_json(Surface::Responses, &bad);
        assert_eq!(st_bad, 400);
        let v_bad: serde_json::Value = serde_json::from_slice(&body_bad).unwrap();
        assert_eq!(v_bad["error"]["type"], "invalid_request_error");
        assert_eq!(v_bad["error"]["param"], "messages[0].task");
    }

    #[test]
    fn non_stream_error_commits_real_http_500_status() {
        let mut enc = ResponseEncoder::new(test_target(Surface::Chat, false));
        let frames = enc.push(&[
            StreamEvent::Output(OutputEvent::Content("partial".into())),
            StreamEvent::Error(OutputError {
                code: "invalid_tool_call",
                message: "malformed json",
                internal: false,
            }),
        ]);
        assert_eq!(frames.len(), 1);
        let head = frames[0].head.expect("head must be set on error frame");
        assert_eq!(head.status, 500);
        assert_eq!(head.content_type, CONTENT_TYPE_JSON);
        assert!(!head.is_stream);
        assert!(frames[0].is_final);
        let v: serde_json::Value = serde_json::from_slice(&frames[0].payload).unwrap();
        assert_eq!(v["error"]["type"], "server_error");
        assert_eq!(v["error"]["code"], "invalid_tool_call");
        // Subsequent fail() is idempotent.
        assert!(enc.fail(&ApiError::internal("dup", "dup")).is_none());
    }

    #[test]
    fn terminal_errors_preserve_published_progress_on_all_surfaces() {
        for surface in [Surface::Chat, Surface::Messages, Surface::Responses] {
            for parser_error in [true, false] {
                let mut encoder = ResponseEncoder::new(test_target(surface, true));
                let frames = encoder.push_progress(
                    &[StreamEvent::Output(OutputEvent::Content("ok".into()))],
                    &[Some(1)],
                    &[19],
                );
                assert_eq!(frames.last().unwrap().generated_tokens, 19);
                let error = if parser_error {
                    encoder
                        .push(&[StreamEvent::Error(OutputError {
                            code: "unexpected_control",
                            message: "unexpected control marker",
                            internal: false,
                        })])
                        .pop()
                        .unwrap()
                } else {
                    encoder
                        .fail(&ApiError::internal("engine", "failed"))
                        .unwrap()
                };
                assert!(error.is_final && error.failed && error.head.is_none());
                assert_eq!(error.output_tokens, Some(0));
                assert_eq!(error.generated_tokens, 19);
                assert!(
                    encoder
                        .push(&[StreamEvent::Finish(FinishReason::Eos)])
                        .is_empty()
                );
            }
        }
    }

    #[test]
    fn stream_error_before_first_chunk_downgrades_to_http_json_error() {
        let mut enc = ResponseEncoder::new(test_target(Surface::Chat, true));
        let frame = enc
            .fail(&ApiError::unavailable("replica_dead", "engine crashed"))
            .expect("error frame");
        let head = frame.head.expect("head");
        assert_eq!(head.status, 503);
        assert_eq!(head.content_type, CONTENT_TYPE_JSON);
        assert!(!head.is_stream);
        assert!(frame.is_final);
    }

    #[test]
    fn surface_filtering_excludes_hidden_reasoning_and_delimiters_from_timing() {
        for surface in [Surface::Chat, Surface::Messages, Surface::Responses] {
            let mut target = test_target(surface, true);
            target.envelope.reasoning_exclude = Some(true);
            let mut encoder = ResponseEncoder::new(target);
            let output = encoder.push_counted(
                &[
                    StreamEvent::Output(OutputEvent::Reasoning("private".into())),
                    StreamEvent::Output(OutputEvent::Content("hello".into())),
                    StreamEvent::Finish(FinishReason::Eos),
                ],
                &[Some(12), Some(1)],
            );
            assert_eq!(
                output.iter().map(|f| f.output_tokens).collect::<Vec<_>>(),
                [Some(1), Some(0)]
            );
            assert!(!output.last().unwrap().failed);
        }
    }

    #[test]
    fn stream_error_after_start_emits_surface_specific_sse_error() {
        // OpenAI Responses emits `response.failed` with accumulated output.
        let mut enc = ResponseEncoder::new(test_target(Surface::Responses, true));
        let first = enc.push(&[StreamEvent::Output(OutputEvent::Content("hello".into()))]);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].head.unwrap().status, 200);
        assert!(first[0].head.unwrap().is_stream);

        let err_frame = enc
            .fail(&ApiError::new(
                ErrorKind::UpstreamError,
                "engine_fault",
                "step fault 7",
            ))
            .expect("terminal SSE error");
        assert!(err_frame.head.is_none());
        assert!(err_frame.is_final);
        let text = String::from_utf8(err_frame.payload).unwrap();
        assert!(text.contains("event: response.failed"));
        assert!(text.contains("\"status\":\"failed\""));
        assert!(text.contains("\"code\":\"engine_fault\""));
    }

    #[test]
    fn responses_stream_includes_sequence_numbers_and_completed_output() {
        let mut enc = ResponseEncoder::new(test_target(Surface::Responses, true));
        let frames = enc.push(&[
            StreamEvent::Output(OutputEvent::Content("hi".into())),
            StreamEvent::Output(OutputEvent::ToolCall {
                index: 0,
                tool: ToolIdentity {
                    kind: ToolType::Custom,
                    name: "shell".into(),
                    namespace: None,
                },
                payload: ToolPayload::Custom("ls -la".into()),
            }),
            StreamEvent::Usage(Usage {
                completion_tokens: 5,
                reasoning_tokens: 0,
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let joined: String = frames
            .iter()
            .map(|f| std::str::from_utf8(&f.payload).unwrap())
            .collect();
        assert!(joined.contains("event: response.created"));
        assert!(joined.contains("event: response.in_progress"));
        assert!(joined.contains("\"sequence_number\":0"));
        assert!(joined.contains("\"type\":\"custom_tool_call\""));
        assert!(joined.contains("event: response.completed"));
        assert!(joined.contains("\"output\":["));
    }

    #[test]
    fn anthropic_echoes_matched_stop_sequence_in_stream_and_buffered_modes() {
        let events = [
            StreamEvent::Output(OutputEvent::Content("done".into())),
            StreamEvent::Usage(Usage {
                completion_tokens: 2,
                reasoning_tokens: 0,
            }),
            StreamEvent::StopSequence("END".into()),
            StreamEvent::Finish(FinishReason::Stop),
        ];

        // Streaming Anthropic
        let mut sse = ResponseEncoder::new(test_target(Surface::Messages, true));
        let frames = sse.push(&events);
        let text: String = frames
            .iter()
            .map(|f| std::str::from_utf8(&f.payload).unwrap())
            .collect();
        assert!(text.contains("\"stop_reason\":\"stop_sequence\""), "{text}");
        assert!(text.contains("\"stop_sequence\":\"END\""), "{text}");

        // Non-streaming Anthropic
        let mut json_enc = ResponseEncoder::new(test_target(Surface::Messages, false));
        let frames = json_enc.push(&events);
        assert_eq!(frames.len(), 1);
        let v: serde_json::Value = serde_json::from_slice(&frames[0].payload).unwrap();
        assert_eq!(v["stop_reason"], "stop_sequence");
        assert_eq!(v["stop_sequence"], "END");
    }

    #[test]
    fn responses_emits_stable_item_ids_namespace_atomic_added_and_roundtrips_reasoning() {
        let mut enc = ResponseEncoder::new(test_target(Surface::Responses, true));
        let frames = enc.push(&[
            StreamEvent::Output(OutputEvent::Reasoning("plan carefully".into())),
            StreamEvent::Output(OutputEvent::Content("answer".into())),
            StreamEvent::Output(OutputEvent::ToolCall {
                index: 0,
                tool: ToolIdentity {
                    kind: ToolType::Function,
                    name: "read".into(),
                    namespace: Some("fs".into()),
                },
                payload: ToolPayload::Function(r#"{"path":"a.rs"}"#.into()),
            }),
            StreamEvent::Usage(Usage {
                completion_tokens: 9,
                reasoning_tokens: 3,
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let joined: String = frames
            .iter()
            .map(|f| std::str::from_utf8(&f.payload).unwrap())
            .collect();

        // Stable item_id on deltas and items.
        assert!(joined.contains("\"id\":\"rs_7_0\""), "{joined}");
        assert!(joined.contains("\"item_id\":\"rs_7_0\""), "{joined}");
        assert!(joined.contains("\"id\":\"msg_7_1\""), "{joined}");
        assert!(joined.contains("\"item_id\":\"msg_7_1\""), "{joined}");
        assert!(joined.contains("\"id\":\"fc_7_2\""), "{joined}");
        assert!(joined.contains("\"item_id\":\"fc_7_2\""), "{joined}");
        assert!(joined.contains("\"namespace\":\"fs\""), "{joined}");
        assert!(joined.contains("\"name\":\"read\""), "{joined}");

        // Atomic ToolCall emits output_item.added before output_item.done for output_index=2.
        let mut fc_added_idx = None;
        let mut fc_done_idx = None;
        for (i, block) in joined.split("\n\n").enumerate() {
            if let Some(data_line) = block.lines().find_map(|l| l.strip_prefix("data: ")) {
                let ev: serde_json::Value = serde_json::from_str(data_line).unwrap();
                if ev["output_index"] == 2 && ev["item"]["id"] == "fc_7_2" {
                    if ev["type"] == "response.output_item.added" {
                        fc_added_idx = Some(i);
                    } else if ev["type"] == "response.output_item.done" {
                        fc_done_idx = Some(i);
                    }
                }
            }
        }
        assert!(
            fc_added_idx.is_some() && fc_done_idx.is_some() && fc_added_idx < fc_done_idx,
            "expected output_item.added before output_item.done for atomic tool call: {joined}"
        );

        // Non-streaming output round-trips back through keel_protocol::convert.
        let mut json_enc = ResponseEncoder::new(test_target(Surface::Responses, false));
        let json_frames = json_enc.push(&[
            StreamEvent::Output(OutputEvent::Reasoning("plan carefully".into())),
            StreamEvent::Output(OutputEvent::Content("answer".into())),
            StreamEvent::Output(OutputEvent::ToolCall {
                index: 0,
                tool: ToolIdentity {
                    kind: ToolType::Function,
                    name: "read".into(),
                    namespace: Some("fs".into()),
                },
                payload: ToolPayload::Function(r#"{"path":"a.rs"}"#.into()),
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let v: serde_json::Value = serde_json::from_slice(&json_frames[0].payload).unwrap();
        assert_eq!(v["output"][0]["id"], "rs_7_0");
        assert_eq!(v["output"][1]["id"], "msg_7_1");
        assert_eq!(v["output"][2]["id"], "fc_7_2");
        assert_eq!(v["output"][2]["namespace"], "fs");
        assert_eq!(v["output"][2]["name"], "read");

        let next_turn = serde_json::json!({
            "input": v["output"],
            "tools": [{
                "type": "namespace",
                "name": "fs",
                "tools": [{"type": "function", "name": "read"}]
            }]
        });
        let parsed =
            keel_protocol::convert(Surface::Responses, next_turn.to_string().as_bytes(), &[])
                .unwrap();
        assert_eq!(
            parsed.request.messages[0].reasoning_content.as_deref(),
            Some("plan carefully")
        );
        assert_eq!(parsed.request.messages[0].tool_calls.len(), 1);
        match &parsed.request.messages[0].tool_calls[0].kind {
            keel_protocol::ToolCallKind::Function { function } => {
                assert_eq!(function.name, "fs__read");
            }
            other => panic!("expected function call, got {other:?}"),
        }
    }

    #[test]
    fn responses_skips_reasoning_when_reasoning_summary_is_none() {
        let mut target = test_target(Surface::Responses, false);
        target.envelope.reasoning_summary = Some("none".into());
        let mut enc = ResponseEncoder::new(target);
        let frames = enc.push(&[
            StreamEvent::Output(OutputEvent::Reasoning("secret".into())),
            StreamEvent::Output(OutputEvent::Content("public".into())),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let v: serde_json::Value = serde_json::from_slice(&frames[0].payload).unwrap();
        let output = v["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["type"], "message");
    }

    #[test]
    fn anthropic_input_tokens_excludes_cached_read_tokens() {
        // prompt_tokens = 12, cached_tokens = 4 => input_tokens = 8, cache_read_input_tokens = 4.
        let mut json_enc = ResponseEncoder::new(test_target(Surface::Messages, false));
        let frames = json_enc.push(&[
            StreamEvent::Output(OutputEvent::Content("ok".into())),
            StreamEvent::Usage(Usage {
                completion_tokens: 3,
                reasoning_tokens: 0,
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let v: serde_json::Value = serde_json::from_slice(&frames[0].payload).unwrap();
        assert_eq!(v["usage"]["input_tokens"], 8);
        assert_eq!(v["usage"]["cache_read_input_tokens"], 4);
        assert_eq!(v["usage"]["output_tokens"], 3);

        let mut sse_enc = ResponseEncoder::new(test_target(Surface::Messages, true));
        let sse_frames = sse_enc.push(&[
            StreamEvent::Output(OutputEvent::Content("ok".into())),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let text: String = sse_frames
            .iter()
            .map(|f| std::str::from_utf8(&f.payload).unwrap())
            .collect();
        assert!(text.contains("\"input_tokens\":8"), "{text}");
        assert!(text.contains("\"cache_read_input_tokens\":4"), "{text}");
    }

    #[test]
    fn chat_stream_preserves_exact_sse_bytes() {
        let mut enc = ResponseEncoder::new(test_target(Surface::Chat, true));
        let frames = enc.push(&[
            StreamEvent::Output(OutputEvent::Reasoning("plan\n".into())),
            StreamEvent::Output(OutputEvent::Content("a\"b".into())),
            StreamEvent::Logprobs(vec![TokenLogprobInfo {
                bytes: vec![97],
                token: "a".into(),
                logprob: -0.1,
                top_logprobs: vec![keel_stream::TopLogprob {
                    bytes: vec![98],
                    token: "b".into(),
                    logprob: -0.17,
                }],
            }]),
            StreamEvent::Output(OutputEvent::ToolCallStart {
                index: 0,
                tool: ToolIdentity {
                    kind: ToolType::Function,
                    name: "read".into(),
                    namespace: Some("fs".into()),
                },
            }),
            StreamEvent::Output(OutputEvent::ToolCallDelta {
                index: 0,
                delta: "{}".into(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallEnd { index: 0 }),
            StreamEvent::Output(OutputEvent::ToolCall {
                index: 1,
                tool: ToolIdentity {
                    kind: ToolType::Custom,
                    name: "patch".into(),
                    namespace: None,
                },
                payload: ToolPayload::Custom("diff".into()),
            }),
            StreamEvent::Usage(Usage {
                completion_tokens: 7,
                reasoning_tokens: 1,
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let choice = |value: &str| {
            format!(
                "data: {{\"choices\":[{value}],\"created\":1700000000,\"id\":\"chatcmpl-7\",\"model\":\"test-model\",\"object\":\"chat.completion.chunk\"}}\n\n"
            )
        };
        let expected = [
            choice(
                r#"{"delta":{"reasoning_content":"plan\n","role":"assistant"},"finish_reason":null,"index":0}"#,
            ),
            choice(
                r#"{"delta":{"content":"a\"b"},"finish_reason":null,"index":0,"logprobs":{"content":[{"bytes":[97],"logprob":-0.1,"token":"a","top_logprobs":[{"bytes":[98],"logprob":-0.17,"token":"b"}]}]}}"#,
            ),
            choice(
                r#"{"delta":{"tool_calls":[{"function":{"arguments":"","name":"fs::read"},"id":"call_7_0","index":0,"type":"function"}]},"finish_reason":null,"index":0}"#,
            ),
            choice(
                r#"{"delta":{"tool_calls":[{"function":{"arguments":"{}"},"index":0}]},"finish_reason":null,"index":0}"#,
            ),
            choice(
                r#"{"delta":{"tool_calls":[{"custom":{"input":"diff","name":"patch"},"id":"call_7_1","index":1,"type":"custom"}]},"finish_reason":null,"index":0}"#,
            ),
            choice(r#"{"delta":{},"finish_reason":"tool_calls","index":0}"#)
                + r#"data: {"choices":[],"created":1700000000,"id":"chatcmpl-7","model":"test-model","object":"chat.completion.chunk","usage":{"completion_tokens":7,"completion_tokens_details":{"reasoning_tokens":1},"prompt_tokens":12,"prompt_tokens_details":{"cached_tokens":4},"total_tokens":19}}"#
                + "\n\ndata: [DONE]\n\n",
        ];
        assert_eq!(frames.len(), expected.len());
        for (frame, wire) in frames.iter().zip(expected) {
            assert_eq!(frame.payload, wire.as_bytes());
        }

        let mut target = test_target(Surface::Chat, true);
        target.include_usage = false;
        let mut enc = ResponseEncoder::new(target);
        let frames = enc.push(&[StreamEvent::Finish(FinishReason::Length)]);
        let empty =
            choice(r#"{"delta":{"content":"","role":"assistant"},"finish_reason":null,"index":0}"#)
                + &choice(r#"{"delta":{},"finish_reason":"length","index":0}"#)
                + "data: [DONE]\n\n";
        assert_eq!(frames[0].payload, empty.as_bytes());
    }

    #[test]
    fn responses_stream_preserves_delta_bytes_and_sequence() {
        let mut enc = ResponseEncoder::new(test_target(Surface::Responses, true));
        let frames = enc.push(&[
            StreamEvent::Output(OutputEvent::Content("hi".into())),
            StreamEvent::Output(OutputEvent::Content("世界".into())),
        ]);
        let expected = concat!(
            "event: response.output_text.delta\n",
            r#"data: {"content_index":0,"delta":"世界","item_id":"msg_7_0","output_index":0,"sequence_number":5,"type":"response.output_text.delta"}"#,
            "\n\n"
        );
        assert_eq!(frames[1].payload, expected.as_bytes());
    }

    #[test]
    fn chat_encodes_custom_tool_calls_and_empty_finish_role() {
        let custom_tool = ToolIdentity {
            kind: ToolType::Custom,
            name: "patch".into(),
            namespace: None,
        };
        let mut sse_enc = ResponseEncoder::new(test_target(Surface::Chat, true));
        let sse_frames = sse_enc.push(&[
            StreamEvent::Output(OutputEvent::ToolCallStart {
                index: 0,
                tool: custom_tool.clone(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallDelta {
                index: 0,
                delta: "@@ -1 +1 @@".into(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallEnd { index: 0 }),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let sse_text: String = sse_frames
            .iter()
            .map(|f| std::str::from_utf8(&f.payload).unwrap())
            .collect();
        assert!(sse_text.contains("\"type\":\"custom\""), "{sse_text}");
        assert!(
            sse_text.contains("\"custom\":{\"input\":\"\",\"name\":\"patch\"}")
                || sse_text.contains("\"custom\":{\"name\":\"patch\",\"input\":\"\"}"),
            "{sse_text}"
        );
        assert!(
            sse_text.contains("\"custom\":{\"input\":\"@@ -1 +1 @@\"}"),
            "{sse_text}"
        );

        let mut json_enc = ResponseEncoder::new(test_target(Surface::Chat, false));
        let json_frames = json_enc.push(&[
            StreamEvent::Output(OutputEvent::ToolCall {
                index: 0,
                tool: custom_tool,
                payload: ToolPayload::Custom("diff".into()),
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let v: serde_json::Value = serde_json::from_slice(&json_frames[0].payload).unwrap();
        let tc = &v["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["type"], "custom");
        assert_eq!(tc["custom"]["name"], "patch");
        assert_eq!(tc["custom"]["input"], "diff");

        // Empty output (or excluded reasoning) still emits role=assistant before finish_reason.
        let mut empty_target = test_target(Surface::Chat, true);
        empty_target.envelope.reasoning_exclude = Some(true);
        let mut empty_enc = ResponseEncoder::new(empty_target);
        let empty_frames = empty_enc.push(&[
            StreamEvent::Output(OutputEvent::Reasoning("hidden".into())),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let empty_text: String = empty_frames
            .iter()
            .map(|f| std::str::from_utf8(&f.payload).unwrap())
            .collect();
        assert!(
            empty_text.contains("\"role\":\"assistant\""),
            "{empty_text}"
        );
        assert!(
            empty_text.contains("\"finish_reason\":\"stop\""),
            "{empty_text}"
        );
    }

    #[test]
    fn chat_and_responses_encode_logprobs_in_stream_and_buffered_modes() {
        let lp_entries = vec![keel_stream::TokenLogprobInfo {
            token: "hi".into(),
            logprob: -0.25,
            bytes: b"hi".to_vec(),
            top_logprobs: vec![
                keel_stream::TopLogprob {
                    token: "hi".into(),
                    logprob: -0.25,
                    bytes: b"hi".to_vec(),
                },
                keel_stream::TopLogprob {
                    token: "hey".into(),
                    logprob: -1.5,
                    bytes: b"hey".to_vec(),
                },
            ],
        }];
        let events = [
            StreamEvent::Output(OutputEvent::Content("hi".into())),
            StreamEvent::Logprobs(lp_entries.clone()),
            StreamEvent::Usage(Usage {
                completion_tokens: 1,
                reasoning_tokens: 0,
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ];

        // 1. Chat SSE pairs content delta and logprobs in one chunk.
        let mut chat_sse = ResponseEncoder::new(test_target(Surface::Chat, true));
        let frames = chat_sse.push(&events);
        let first_line = std::str::from_utf8(&frames[0].payload)
            .unwrap()
            .strip_prefix("data: ")
            .unwrap()
            .trim();
        let chunk_v: serde_json::Value = serde_json::from_str(first_line).unwrap();
        assert_eq!(chunk_v["choices"][0]["delta"]["content"], "hi");
        assert_eq!(
            chunk_v["choices"][0]["logprobs"]["content"][0]["token"],
            "hi"
        );
        assert_eq!(
            chunk_v["choices"][0]["logprobs"]["content"][0]["top_logprobs"][1]["token"],
            "hey"
        );

        // 2. Chat buffered JSON attaches choices[0].logprobs.content.
        let mut chat_json = ResponseEncoder::new(test_target(Surface::Chat, false));
        let json_frames = chat_json.push(&events);
        let chat_v: serde_json::Value = serde_json::from_slice(&json_frames[0].payload).unwrap();
        assert_eq!(
            chat_v["choices"][0]["logprobs"]["content"][0]["token"],
            "hi"
        );
        assert_eq!(
            chat_v["choices"][0]["logprobs"]["content"][0]["bytes"],
            serde_json::json!([104, 105])
        );

        // 3. Responses SSE attaches logprobs on output_text.delta and output_text.done / output_item.done.
        let mut resp_sse = ResponseEncoder::new(test_target(Surface::Responses, true));
        let r_frames = resp_sse.push(&events);
        let r_text: String = r_frames
            .iter()
            .map(|f| std::str::from_utf8(&f.payload).unwrap())
            .collect();
        assert!(
            r_text.contains("\"type\":\"response.output_text.delta\""),
            "{r_text}"
        );
        assert!(
            r_text.contains("\"logprobs\":[{\"bytes\":[104,105]"),
            "{r_text}"
        );

        // 4. Responses buffered JSON attaches logprobs on output_text content part.
        let mut resp_json = ResponseEncoder::new(test_target(Surface::Responses, false));
        let rj_frames = resp_json.push(&events);
        let resp_v: serde_json::Value = serde_json::from_slice(&rj_frames[0].payload).unwrap();
        assert_eq!(
            resp_v["output"][0]["content"][0]["logprobs"][0]["token"],
            "hi"
        );
        assert_eq!(
            resp_v["output"][0]["content"][0]["logprobs"][0]["top_logprobs"][1]["token"],
            "hey"
        );
    }

    #[test]
    fn non_stream_preserves_length_truncated_tool_call_and_interleaved_block_order() {
        let tool = ToolIdentity {
            kind: ToolType::Function,
            name: "search".into(),
            namespace: None,
        };

        // 1. Length truncation mid-tool-call retains the partial call on all three surfaces.
        let truncated_events = [
            StreamEvent::Output(OutputEvent::Content("checking...".into())),
            StreamEvent::Output(OutputEvent::ToolCallStart {
                index: 0,
                tool: tool.clone(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallDelta {
                index: 0,
                delta: r#"{"query":"par"#.into(),
            }),
            StreamEvent::Finish(FinishReason::Length),
        ];

        // Chat
        let mut chat_enc = ResponseEncoder::new(test_target(Surface::Chat, false));
        let chat_frames = chat_enc.push(&truncated_events);
        let chat_v: serde_json::Value = serde_json::from_slice(&chat_frames[0].payload).unwrap();
        assert_eq!(chat_v["choices"][0]["finish_reason"], "length");
        assert_eq!(
            chat_v["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "search"
        );
        assert_eq!(
            chat_v["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            r#"{"query":"par"#
        );

        // Anthropic
        let mut anth_enc = ResponseEncoder::new(test_target(Surface::Messages, false));
        let anth_frames = anth_enc.push(&truncated_events);
        let anth_v: serde_json::Value = serde_json::from_slice(&anth_frames[0].payload).unwrap();
        assert_eq!(anth_v["stop_reason"], "max_tokens");
        assert_eq!(anth_v["content"][0]["type"], "text");
        assert_eq!(anth_v["content"][0]["text"], "checking...");
        assert_eq!(anth_v["content"][1]["type"], "tool_use");
        assert_eq!(anth_v["content"][1]["name"], "search");
        assert_eq!(
            anth_v["content"][1]["input"],
            serde_json::json!({"raw": r#"{"query":"par"#})
        );

        // Responses
        let mut resp_enc = ResponseEncoder::new(test_target(Surface::Responses, false));
        let resp_frames = resp_enc.push(&truncated_events);
        let resp_v: serde_json::Value = serde_json::from_slice(&resp_frames[0].payload).unwrap();
        assert_eq!(resp_v["status"], "incomplete");
        assert_eq!(resp_v["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(resp_v["output"][0]["type"], "message");
        assert_eq!(resp_v["output"][0]["status"], "completed");
        assert_eq!(resp_v["output"][1]["type"], "function_call");
        assert_eq!(resp_v["output"][1]["status"], "incomplete");
        assert_eq!(resp_v["output"][1]["arguments"], r#"{"query":"par"#);

        // 2. Interleaved [Content, ToolCall, Content] preserves exact appearance order.
        let interleaved = [
            StreamEvent::Output(OutputEvent::Content("step 1".into())),
            StreamEvent::Output(OutputEvent::ToolCall {
                index: 0,
                tool: tool.clone(),
                payload: ToolPayload::Function(r#"{"q":"rust"}"#.into()),
            }),
            StreamEvent::Output(OutputEvent::Content("step 2".into())),
            StreamEvent::Finish(FinishReason::Eos),
        ];

        let mut anth_ord = ResponseEncoder::new(test_target(Surface::Messages, false));
        let anth_ord_v: serde_json::Value =
            serde_json::from_slice(&anth_ord.push(&interleaved)[0].payload).unwrap();
        let anth_types: Vec<&str> = anth_ord_v["content"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(anth_types, vec!["text", "tool_use", "text"]);
        assert_eq!(anth_ord_v["content"][0]["text"], "step 1");
        assert_eq!(anth_ord_v["content"][2]["text"], "step 2");

        let mut resp_ord = ResponseEncoder::new(test_target(Surface::Responses, false));
        let resp_ord_v: serde_json::Value =
            serde_json::from_slice(&resp_ord.push(&interleaved)[0].payload).unwrap();
        let resp_types: Vec<&str> = resp_ord_v["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(resp_types, vec!["message", "function_call", "message"]);
        assert_eq!(resp_ord_v["output"][0]["content"][0]["text"], "step 1");
        assert_eq!(resp_ord_v["output"][2]["content"][0]["text"], "step 2");
    }

    #[test]
    fn mismatched_tool_events_fail_once_without_committing_a_different_call() {
        for surface in [Surface::Messages, Surface::Responses, Surface::Chat] {
            let mut enc = ResponseEncoder::new(test_target(surface, true));
            let frames = enc.push(&[
                StreamEvent::Output(OutputEvent::ToolCallStart {
                    index: 0,
                    tool: ToolIdentity {
                        kind: ToolType::Function,
                        name: "echo".into(),
                        namespace: None,
                    },
                }),
                StreamEvent::Output(OutputEvent::ToolCallEnd { index: 1 }),
                StreamEvent::Finish(FinishReason::Eos),
            ]);
            assert_eq!(frames.len(), 2);
            assert!(frames[1].is_final);
            assert!(frames[1].head.is_none());
            let wire = std::str::from_utf8(&frames[1].payload).unwrap();
            assert!(wire.contains("inconsistent tool call events"));
        }
    }

    #[test]
    fn malformed_and_abandoned_calls_are_terminal_on_all_surfaces() {
        let tool = ToolIdentity {
            kind: ToolType::Function,
            name: "f".into(),
            namespace: None,
        };
        let start = StreamEvent::Output(OutputEvent::ToolCallStart {
            index: 0,
            tool: tool.clone(),
        });
        let end = StreamEvent::Output(OutputEvent::ToolCallEnd { index: 0 });
        let wrong = StreamEvent::Output(OutputEvent::ToolCall {
            index: 0,
            tool,
            payload: ToolPayload::Custom("body".into()),
        });
        for surface in [Surface::Chat, Surface::Messages, Surface::Responses] {
            for stream in [true, false] {
                for mut events in [
                    vec![end.clone()],
                    vec![start.clone()],
                    vec![wrong.clone()],
                    vec![start.clone(), end.clone(), start.clone()],
                ] {
                    events.push(StreamEvent::Finish(FinishReason::Eos));
                    let mut encoder = ResponseEncoder::new(test_target(surface, stream));
                    let frames = encoder.push(&events);
                    assert_eq!(frames.iter().filter(|f| f.is_final).count(), 1);
                    let last = frames.last().unwrap();
                    assert!(
                        std::str::from_utf8(&last.payload)
                            .unwrap()
                            .contains("inconsistent tool call events")
                    );
                    if !stream {
                        assert_eq!(last.head.unwrap().status, 500);
                    }
                    assert!(encoder.push(&events).is_empty());
                }
            }
        }
    }

    #[test]
    fn responses_sse_terminal_matches_buffered_with_reasoning_tools_and_scores() {
        let events = [
            StreamEvent::Output(OutputEvent::Reasoning("plan".into())),
            StreamEvent::Output(OutputEvent::Content("ok".into())),
            StreamEvent::Logprobs(vec![TokenLogprobInfo {
                token: "ok".into(),
                bytes: b"ok".to_vec(),
                logprob: -0.5,
                top_logprobs: vec![],
            }]),
            StreamEvent::Output(OutputEvent::ToolCall {
                index: 0,
                tool: ToolIdentity {
                    kind: ToolType::Function,
                    name: "echo".into(),
                    namespace: None,
                },
                payload: ToolPayload::Function("{}".into()),
            }),
            StreamEvent::Usage(Usage {
                completion_tokens: 6,
                reasoning_tokens: 2,
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ];
        let mut buffered = ResponseEncoder::new(test_target(Surface::Responses, false));
        let body: serde_json::Value =
            serde_json::from_slice(&buffered.push(&events)[0].payload).unwrap();
        let mut encoder = ResponseEncoder::new(test_target(Surface::Responses, true));
        let frames = encoder.push(&events);
        let parsed: Vec<serde_json::Value> = frames
            .iter()
            .flat_map(|f| {
                std::str::from_utf8(&f.payload)
                    .unwrap()
                    .lines()
                    .filter_map(|s| s.strip_prefix("data: "))
                    .map(|s| serde_json::from_str(s).unwrap())
            })
            .collect();
        for (seq, ev) in parsed.iter().enumerate() {
            assert_eq!(ev["sequence_number"], seq);
        }
        let summary: Vec<_> = parsed
            .iter()
            .filter_map(|ev| ev["type"].as_str())
            .filter(|kind| kind.contains("reasoning_summary"))
            .collect();
        assert_eq!(
            summary,
            [
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
            ]
        );
        assert!(parsed.iter().any(
            |ev| ev["type"] == "response.function_call_arguments.delta" && ev["delta"] == "{}"
        ));
        assert_eq!(parsed.last().unwrap()["response"], body);
    }

    #[test]
    fn responses_attribute_scores_to_their_content_even_with_unscored_text() {
        let mut enc = ResponseEncoder::new(test_target(Surface::Responses, false));
        let score = |byte| TokenLogprobInfo {
            token: String::from_utf8_lossy(&[byte]).into_owned(),
            logprob: -1.0,
            bytes: vec![byte],
            top_logprobs: Vec::new(),
        };
        enc.push(&[
            StreamEvent::Output(OutputEvent::Content("unscored".into())),
            StreamEvent::Output(OutputEvent::Reasoning("reason".into())),
            StreamEvent::Output(OutputEvent::Content("€".into())),
            StreamEvent::Logprobs("€".bytes().map(score).collect()),
        ]);
        let frames = enc.push(&[
            StreamEvent::Output(OutputEvent::Reasoning("more".into())),
            StreamEvent::Output(OutputEvent::Content("!".into())),
            StreamEvent::Logprobs(vec![score(b'!')]),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let body: serde_json::Value = serde_json::from_slice(&frames[0].payload).unwrap();
        let items = &body["output"];
        assert!(items[0]["content"][0].get("logprobs").is_none());
        assert_eq!(
            items[2]["content"][0]["logprobs"].as_array().unwrap().len(),
            3
        );
        assert_eq!(items[4]["content"][0]["logprobs"][0]["token"], "!");
    }

    #[test]
    fn messages_nested_tool_inputs_keep_their_json_shape() {
        let raw = format!("{{\"x\":{}1{}}}", "[".repeat(255), "]".repeat(255));
        let events = [
            StreamEvent::Output(OutputEvent::ToolCall {
                index: 0,
                tool: ToolIdentity {
                    kind: ToolType::Function,
                    name: "eval".into(),
                    namespace: None,
                },
                payload: ToolPayload::Function(raw.clone()),
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ];
        let mut stream = ResponseEncoder::new(test_target(Surface::Messages, true));
        let wire = stream
            .push(&events)
            .into_iter()
            .map(|frame| String::from_utf8(frame.payload).unwrap())
            .collect::<String>();
        let input = wire
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str::<serde_json::Value>(data).unwrap())
            .filter_map(|event| event["delta"]["partial_json"].as_str().map(str::to_owned))
            .collect::<String>();
        assert_eq!(input, raw);
        let mut buffered = ResponseEncoder::new(test_target(Surface::Messages, false));
        let body = String::from_utf8(buffered.push(&events).remove(0).payload).unwrap();
        assert!(body.contains(&format!("\"input\":{raw}")));
    }

    #[test]
    fn messages_custom_input_deltas_match_buffered_objects() {
        for raw in ["", "字\n\"🦀", "{\"x\":3}", "[1,"] {
            for reason in [FinishReason::Eos, FinishReason::Length] {
                let mut events = vec![StreamEvent::Output(OutputEvent::ToolCallStart {
                    index: 0,
                    tool: ToolIdentity {
                        kind: ToolType::Custom,
                        name: "raw".into(),
                        namespace: None,
                    },
                })];
                events.extend(raw.chars().map(|ch| {
                    StreamEvent::Output(OutputEvent::ToolCallDelta {
                        index: 0,
                        delta: ch.to_string(),
                    })
                }));
                if reason == FinishReason::Eos {
                    events.push(StreamEvent::Output(OutputEvent::ToolCallEnd { index: 0 }));
                }
                events.push(StreamEvent::Finish(reason));
                let mut stream = ResponseEncoder::new(test_target(Surface::Messages, true));
                let wire = events
                    .chunks(1)
                    .flat_map(|batch| stream.push(batch))
                    .map(|frame| String::from_utf8(frame.payload).unwrap())
                    .collect::<String>();
                assert!(wire.contains("event: message_stop"));
                let input = wire
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .map(|data| serde_json::from_str::<serde_json::Value>(data).unwrap())
                    .filter_map(|event| event["delta"]["partial_json"].as_str().map(str::to_owned))
                    .collect::<String>();
                let value: serde_json::Value = serde_json::from_str(&input).unwrap();
                assert!(value.is_object());
                let mut buffered = ResponseEncoder::new(test_target(Surface::Messages, false));
                let body: serde_json::Value =
                    serde_json::from_slice(&buffered.push(&events)[0].payload).unwrap();
                assert_eq!(value, body["content"][0]["input"]);
            }
        }
    }

    #[test]
    fn anthropic_tool_use_input_enforces_json_object_schema() {
        let tool = ToolIdentity {
            kind: ToolType::Function,
            name: "eval".into(),
            namespace: None,
        };
        for raw in ["42", "[1,2,3]", "\"plain\"", "null", "true", "{broken"] {
            let mut stream = ResponseEncoder::new(test_target(Surface::Messages, true));
            let frames = stream.push(&[StreamEvent::Output(OutputEvent::ToolCall {
                index: 0,
                tool: tool.clone(),
                payload: ToolPayload::Function(raw.into()),
            })]);
            let wire = std::str::from_utf8(&frames[0].payload).unwrap();
            let delta = wire
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .find(|event| event["type"] == "content_block_delta")
                .unwrap();
            let input: serde_json::Value =
                serde_json::from_str(delta["delta"]["partial_json"].as_str().unwrap()).unwrap();
            assert_eq!(input, serde_json::json!({"raw":raw}));
            let mut enc = ResponseEncoder::new(test_target(Surface::Messages, false));
            let frames = enc.push(&[
                StreamEvent::Output(OutputEvent::ToolCall {
                    index: 0,
                    tool: tool.clone(),
                    payload: ToolPayload::Function(raw.into()),
                }),
                StreamEvent::Finish(FinishReason::Eos),
            ]);
            let v: serde_json::Value = serde_json::from_slice(&frames[0].payload).unwrap();
            assert_eq!(
                v["content"][0]["input"],
                serde_json::json!({ "raw": raw }),
                "non-object payload {raw} must be wrapped in object"
            );
        }

        // Valid JSON object passes through directly.
        let mut ok_enc = ResponseEncoder::new(test_target(Surface::Messages, false));
        let ok_frames = ok_enc.push(&[
            StreamEvent::Output(OutputEvent::ToolCall {
                index: 0,
                tool,
                payload: ToolPayload::Function(r#"{"k":1}"#.into()),
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ]);
        let ok_v: serde_json::Value = serde_json::from_slice(&ok_frames[0].payload).unwrap();
        assert_eq!(ok_v["content"][0]["input"], serde_json::json!({"k": 1}));
    }

    #[test]
    fn responses_stream_emits_content_part_events_and_incomplete_details() {
        let mut enc = ResponseEncoder::new(test_target(Surface::Responses, true));
        let frames = enc.push(&[
            StreamEvent::Output(OutputEvent::Content("hello ".into())),
            StreamEvent::Output(OutputEvent::Content("world".into())),
            StreamEvent::Finish(FinishReason::Length),
        ]);
        let joined: String = frames
            .iter()
            .map(|f| std::str::from_utf8(&f.payload).unwrap())
            .collect();
        let events: Vec<serde_json::Value> = joined
            .split("\n\n")
            .filter_map(|block| {
                block
                    .lines()
                    .find_map(|l| l.strip_prefix("data: "))
                    .map(|line| serde_json::from_str(line).unwrap())
            })
            .collect();
        let types: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            types,
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.incomplete",
            ]
        );
        // Unclosed message item at Length truncation is marked incomplete, and response carries incomplete_details.
        let item_done = &events[8];
        assert_eq!(item_done["item"]["status"], "incomplete");
        let final_ev = &events[9];
        assert_eq!(final_ev["response"]["status"], "incomplete");
        assert_eq!(
            final_ev["response"]["incomplete_details"]["reason"],
            "max_output_tokens"
        );
        assert_eq!(final_ev["response"]["output"][0]["status"], "incomplete");

        // Abort uses reason = "cancelled" in both streaming and buffered modes.
        let mut abort_enc = ResponseEncoder::new(test_target(Surface::Responses, false));
        let abort_frames = abort_enc.push(&[
            StreamEvent::Output(OutputEvent::Content("cut".into())),
            StreamEvent::Finish(FinishReason::Abort),
        ]);
        let abort_v: serde_json::Value = serde_json::from_slice(&abort_frames[0].payload).unwrap();
        assert_eq!(abort_v["status"], "incomplete");
        assert_eq!(abort_v["incomplete_details"]["reason"], "cancelled");
        assert_eq!(abort_v["output"][0]["status"], "incomplete");
    }

    #[test]
    fn context_window_capped_maps_anthropic_stop_reason_and_preserves_other_surfaces() {
        for (capped, expected_anthropic) in [
            (false, "max_tokens"),
            (true, "model_context_window_exceeded"),
        ] {
            // Anthropic buffered
            let mut target = test_target(Surface::Messages, false);
            target.envelope.context_window_capped = capped;
            let mut enc = ResponseEncoder::new(target);
            let frames = enc.push(&[
                StreamEvent::Output(OutputEvent::Content("cut".into())),
                StreamEvent::Finish(FinishReason::Length),
            ]);
            let body: serde_json::Value = serde_json::from_slice(&frames[0].payload).unwrap();
            assert_eq!(body["stop_reason"], expected_anthropic);

            // Anthropic streaming
            let mut stream_target = test_target(Surface::Messages, true);
            stream_target.envelope.context_window_capped = capped;
            let mut stream_enc = ResponseEncoder::new(stream_target);
            let stream_frames = stream_enc.push(&[
                StreamEvent::Output(OutputEvent::Content("cut".into())),
                StreamEvent::Finish(FinishReason::Length),
            ]);
            let wire: String = stream_frames
                .iter()
                .map(|f| std::str::from_utf8(&f.payload).unwrap())
                .collect();
            let events = parse_named_sse(&wire);
            let delta = events
                .iter()
                .find(|(ev, _)| ev == "message_delta")
                .map(|(_, data)| data)
                .unwrap();
            assert_eq!(delta["delta"]["stop_reason"], expected_anthropic);

            // Natural EOS ignores context_window_capped
            let mut eos_target = test_target(Surface::Messages, false);
            eos_target.envelope.context_window_capped = capped;
            let mut eos_enc = ResponseEncoder::new(eos_target);
            let eos_frames = eos_enc.push(&[
                StreamEvent::Output(OutputEvent::Content("done".into())),
                StreamEvent::Finish(FinishReason::Eos),
            ]);
            let eos_body: serde_json::Value =
                serde_json::from_slice(&eos_frames[0].payload).unwrap();
            assert_eq!(eos_body["stop_reason"], "end_turn");

            // OpenAI Chat still uses "length"
            let mut chat_target = test_target(Surface::Chat, false);
            chat_target.envelope.context_window_capped = capped;
            let mut chat_enc = ResponseEncoder::new(chat_target);
            let chat_frames = chat_enc.push(&[
                StreamEvent::Output(OutputEvent::Content("cut".into())),
                StreamEvent::Finish(FinishReason::Length),
            ]);
            let chat_body: serde_json::Value =
                serde_json::from_slice(&chat_frames[0].payload).unwrap();
            assert_eq!(chat_body["choices"][0]["finish_reason"], "length");
        }
    }

    fn parse_named_sse(wire: &str) -> Vec<(String, serde_json::Value)> {
        wire.split("\n\n")
            .filter(|block| !block.trim().is_empty())
            .map(|block| {
                let mut event = None;
                let mut data = None;
                for line in block.lines() {
                    if let Some(ev) = line.strip_prefix("event: ") {
                        event = Some(ev.to_owned());
                    } else if let Some(d) = line.strip_prefix("data: ") {
                        data = Some(serde_json::from_str::<serde_json::Value>(d).unwrap());
                    }
                }
                (
                    event.expect("missing event header"),
                    data.expect("missing data line"),
                )
            })
            .collect()
    }

    #[test]
    fn anthropic_stream_and_buffered_enforce_strict_schema_invariants() {
        let tool = ToolIdentity {
            kind: ToolType::Function,
            name: "read".into(),
            namespace: None,
        };
        let events = [
            StreamEvent::Output(OutputEvent::Reasoning("plan".into())),
            StreamEvent::Output(OutputEvent::Content("checking".into())),
            StreamEvent::Output(OutputEvent::ToolCallStart {
                index: 0,
                tool: tool.clone(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallDelta {
                index: 0,
                delta: String::new(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallDelta {
                index: 0,
                delta: r#"{"path":"a.rs"}"#.into(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallEnd { index: 0 }),
            StreamEvent::Output(OutputEvent::ToolCallStart {
                index: 1,
                tool: ToolIdentity {
                    kind: ToolType::Function,
                    name: "noop".into(),
                    namespace: None,
                },
            }),
            StreamEvent::Output(OutputEvent::ToolCallEnd { index: 1 }),
            StreamEvent::Usage(Usage {
                completion_tokens: 11,
                reasoning_tokens: 3,
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ];

        let mut sse = ResponseEncoder::new(test_target(Surface::Messages, true));
        let wire: String = sse
            .push(&events)
            .into_iter()
            .map(|f| String::from_utf8(f.payload).unwrap())
            .collect();
        let parsed = parse_named_sse(&wire);
        for (ev_name, data) in &parsed {
            assert_eq!(data["type"], ev_name.as_str(), "SSE event/type mismatch");
        }

        // message_start carries full message object including numeric usage fields.
        let (name, start) = &parsed[0];
        assert_eq!(name, "message_start");
        let msg = start["message"].as_object().expect("message object");
        assert_eq!(msg["type"], "message");
        assert_eq!(msg["role"], "assistant");
        assert_eq!(msg["model"], "test-model");
        assert_eq!(msg["content"], serde_json::json!([]));
        assert!(msg["stop_reason"].is_null());
        assert!(msg["stop_sequence"].is_null());
        let start_usage = msg["usage"]
            .as_object()
            .expect("message_start.message.usage object");
        assert_eq!(start_usage["input_tokens"], 8);
        assert_eq!(start_usage["cache_creation_input_tokens"], 0);
        assert_eq!(start_usage["cache_read_input_tokens"], 4);
        assert_eq!(start_usage["output_tokens"], 0);

        // Blocks open/close strictly in sequential 0-based order without empty deltas.
        let mut open_idx: Option<u64> = None;
        let mut next_idx = 0u64;
        for (_, data) in &parsed {
            match data["type"].as_str().unwrap() {
                "content_block_start" => {
                    assert!(open_idx.is_none(), "previous block must close first");
                    let idx = data["index"].as_u64().unwrap();
                    assert_eq!(idx, next_idx);
                    next_idx += 1;
                    open_idx = Some(idx);
                    let cb = &data["content_block"];
                    match cb["type"].as_str().unwrap() {
                        "thinking" => {
                            assert_eq!(cb["thinking"], "");
                            assert_eq!(cb["signature"], "");
                        }
                        "text" => assert_eq!(cb["text"], ""),
                        "tool_use" => {
                            assert!(cb["id"].as_str().is_some_and(|s| !s.is_empty()));
                            assert!(cb["name"].as_str().is_some_and(|s| !s.is_empty()));
                            assert_eq!(cb["input"], serde_json::json!({}));
                        }
                        other => panic!("unexpected content block type: {other}"),
                    }
                }
                "content_block_delta" => {
                    assert_eq!(open_idx, data["index"].as_u64());
                    if data["delta"]["type"] == "input_json_delta" {
                        assert!(!data["delta"]["partial_json"].as_str().unwrap().is_empty());
                    }
                }
                "content_block_stop" => {
                    assert_eq!(open_idx.take(), data["index"].as_u64());
                }
                "message_delta" => {
                    assert!(
                        open_idx.is_none(),
                        "all blocks must close before message_delta"
                    );
                    assert_eq!(data["delta"]["stop_reason"], "tool_use");
                    assert!(data["delta"]["stop_sequence"].is_null());
                    let delta_usage = data["usage"]
                        .as_object()
                        .expect("message_delta.usage object");
                    assert_eq!(delta_usage["input_tokens"], 8);
                    assert_eq!(delta_usage["cache_creation_input_tokens"], 0);
                    assert_eq!(delta_usage["cache_read_input_tokens"], 4);
                    assert_eq!(delta_usage["output_tokens"], 11);
                }
                _ => {}
            }
        }
        assert_eq!(next_idx, 4);
        assert_eq!(parsed.last().unwrap().0, "message_stop");

        // Immediate EOS (0 generated tokens) still emits message_start with usage object, message_delta, message_stop.
        let mut empty_sse = ResponseEncoder::new(test_target(Surface::Messages, true));
        let empty_wire: String = empty_sse
            .push(&[StreamEvent::Finish(FinishReason::Eos)])
            .into_iter()
            .map(|f| String::from_utf8(f.payload).unwrap())
            .collect();
        let empty_parsed = parse_named_sse(&empty_wire);
        let empty_types: Vec<&str> = empty_parsed.iter().map(|(e, _)| e.as_str()).collect();
        assert_eq!(
            empty_types,
            vec!["message_start", "message_delta", "message_stop"]
        );
        assert!(empty_parsed[0].1["message"]["usage"].is_object());
        assert_eq!(empty_parsed[1].1["delta"]["stop_reason"], "end_turn");
        assert!(empty_parsed[1].1["usage"].is_object());

        // Non-streaming response keeps signature on thinking and empty object on no-arg function tool.
        let mut buffered = ResponseEncoder::new(test_target(Surface::Messages, false));
        let body: serde_json::Value =
            serde_json::from_slice(&buffered.push(&events)[0].payload).unwrap();
        assert_eq!(body["content"][0]["type"], "thinking");
        assert_eq!(body["content"][0]["signature"], "");
        assert_eq!(body["content"][3]["type"], "tool_use");
        assert_eq!(body["content"][3]["name"], "noop");
        assert_eq!(body["content"][3]["input"], serde_json::json!({}));
        assert_eq!(body["usage"]["cache_creation_input_tokens"], 0);
        assert_eq!(body["usage"]["output_tokens"], 11);
    }

    #[test]
    fn chat_and_responses_strict_schema_invariants() {
        let tool = ToolIdentity {
            kind: ToolType::Function,
            name: "ping".into(),
            namespace: None,
        };
        let events = [
            StreamEvent::Output(OutputEvent::ToolCallStart {
                index: 0,
                tool: tool.clone(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallDelta {
                index: 0,
                delta: String::new(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallDelta {
                index: 0,
                delta: "{}".into(),
            }),
            StreamEvent::Output(OutputEvent::ToolCallEnd { index: 0 }),
            StreamEvent::Usage(Usage {
                completion_tokens: 4,
                reasoning_tokens: 0,
            }),
            StreamEvent::Finish(FinishReason::Eos),
        ];

        // Non-streaming Chat includes required nullable `logprobs` and `refusal` fields.
        let mut chat_json = ResponseEncoder::new(test_target(Surface::Chat, false));
        let chat_v: serde_json::Value =
            serde_json::from_slice(&chat_json.push(&events)[0].payload).unwrap();
        assert!(
            chat_v["choices"][0]
                .get("logprobs")
                .is_some_and(serde_json::Value::is_null)
        );
        assert!(
            chat_v["choices"][0]["message"]
                .get("refusal")
                .is_some_and(serde_json::Value::is_null)
        );
        assert_eq!(chat_v["choices"][0]["finish_reason"], "tool_calls");
        assert!(chat_v["choices"][0]["message"]["content"].is_null());

        // Streaming Chat skips empty ToolCallDelta chunks.
        let mut chat_sse = ResponseEncoder::new(test_target(Surface::Chat, true));
        let chat_frames = chat_sse.push(&events);
        assert_eq!(chat_frames.len(), 3); // start, non-empty delta, finish+usage+DONE

        // Streaming Responses: contiguous sequence numbers, nullable fields on response objects, name on arguments.done.
        let mut resp_sse = ResponseEncoder::new(test_target(Surface::Responses, true));
        let resp_wire: String = resp_sse
            .push(&events)
            .into_iter()
            .map(|f| String::from_utf8(f.payload).unwrap())
            .collect();
        let resp_events = parse_named_sse(&resp_wire);
        for (seq, (ev_name, data)) in resp_events.iter().enumerate() {
            assert_eq!(data["type"], ev_name.as_str());
            assert_eq!(data["sequence_number"], seq);
        }
        let created_resp = &resp_events[0].1["response"];
        assert!(
            created_resp
                .get("error")
                .is_some_and(serde_json::Value::is_null)
        );
        assert!(
            created_resp
                .get("incomplete_details")
                .is_some_and(serde_json::Value::is_null)
        );
        assert!(
            created_resp
                .get("usage")
                .is_some_and(serde_json::Value::is_null)
        );
        let args_done = resp_events
            .iter()
            .find(|(e, _)| e == "response.function_call_arguments.done")
            .unwrap();
        assert_eq!(args_done.1["name"], "ping");
        assert_eq!(args_done.1["arguments"], "{}");
        let completed_resp = &resp_events.last().unwrap().1["response"];
        assert!(
            completed_resp
                .get("error")
                .is_some_and(serde_json::Value::is_null)
        );
        assert!(
            completed_resp
                .get("incomplete_details")
                .is_some_and(serde_json::Value::is_null)
        );
        assert!(completed_resp["usage"].is_object());

        // Gateway-synthesized Responses SSE error carries sequence_number.
        let err_wire = String::from_utf8(crate::encode_error_sse(
            Surface::Responses,
            &ApiError::upstream("decode_disconnected", "peer lost"),
        ))
        .unwrap();
        let err_parsed = parse_named_sse(&err_wire);
        assert_eq!(err_parsed.len(), 1);
        assert_eq!(err_parsed[0].0, "error");
        assert_eq!(err_parsed[0].1["sequence_number"], 0);
        assert_eq!(err_parsed[0].1["code"], "decode_disconnected");

        // Immediate EOS on Responses still produces created -> in_progress -> completed with usage object.
        let mut empty_resp = ResponseEncoder::new(test_target(Surface::Responses, true));
        let empty_wire: String = empty_resp
            .push(&[StreamEvent::Finish(FinishReason::Eos)])
            .into_iter()
            .map(|f| String::from_utf8(f.payload).unwrap())
            .collect();
        let empty_parsed = parse_named_sse(&empty_wire);
        let types: Vec<&str> = empty_parsed.iter().map(|(e, _)| e.as_str()).collect();
        assert_eq!(
            types,
            vec![
                "response.created",
                "response.in_progress",
                "response.completed"
            ]
        );
        assert_eq!(
            empty_parsed[2].1["response"]["output"],
            serde_json::json!([])
        );
        assert!(empty_parsed[2].1["response"]["usage"].is_object());
    }
}
