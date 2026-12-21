//! Core data types and wire-formatting helpers shared by surface response encoders.

use keel_protocol::{ApiError, Envelope, Surface};
use keel_render::{FinishReason, OutputEvent, ToolIdentity, ToolPayload, Usage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const CONTENT_TYPE_JSON: &str = "application/json";
pub const CONTENT_TYPE_SSE: &str = "text/event-stream; charset=utf-8";

/// Prompt-side token accounting attached to a generation response.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptUsage {
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
}

/// Target protocol surface and formatting configuration for one generation request.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct ResponseTarget {
    pub req_id: u64,
    pub model: String,
    pub envelope: Envelope,
    pub stream: bool,
    pub include_usage: bool,
    pub prompt_usage: PromptUsage,
    /// Optional fixed unix timestamp (seconds) for deterministic output; defaults to wall clock.
    pub created_at: Option<u64>,
}

impl ResponseTarget {
    pub fn exclude_reasoning(&self) -> bool {
        self.envelope.reasoning_exclude.unwrap_or(false)
            || self
                .envelope
                .thinking_display
                .as_deref()
                .is_some_and(|d| d == "omitted")
            || self
                .envelope
                .reasoning_summary
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("none"))
    }

    pub fn completion_id(&self) -> String {
        match self.envelope.surface {
            Surface::Chat => format!("chatcmpl-{}", self.req_id),
            Surface::Messages | Surface::CountTokens => format!("msg_{}", self.req_id),
            Surface::Responses => format!("resp_{}", self.req_id),
        }
    }

    pub fn tool_call_id(&self, index: usize) -> String {
        match self.envelope.surface {
            Surface::Messages | Surface::CountTokens => {
                format!("toolu_{}_{}", self.req_id, index)
            }
            Surface::Chat | Surface::Responses => {
                format!("call_{}_{}", self.req_id, index)
            }
        }
    }

    pub(crate) fn chat_usage(&self, completion: Usage) -> ChatUsage {
        let prompt_tokens = self.prompt_usage.prompt_tokens as usize;
        ChatUsage {
            completion_tokens: completion.completion_tokens,
            completion_tokens_details: CompletionDetails {
                reasoning_tokens: completion.reasoning_tokens,
            },
            prompt_tokens,
            prompt_tokens_details: PromptDetails {
                cached_tokens: self.prompt_usage.cached_tokens,
            },
            total_tokens: prompt_tokens.saturating_add(completion.completion_tokens),
        }
    }

    pub fn chat_usage_json(&self, completion: Usage) -> Value {
        json!(self.chat_usage(completion))
    }

    pub fn responses_usage_json(&self, completion: Usage) -> Value {
        let input = self.prompt_usage.prompt_tokens as usize;
        let output = completion.completion_tokens;
        json!({
            "input_tokens": input,
            "output_tokens": output,
            "total_tokens": input.saturating_add(output),
            "input_tokens_details": {
                "cached_tokens": self.prompt_usage.cached_tokens
            },
            "output_tokens_details": {
                "reasoning_tokens": completion.reasoning_tokens
            }
        })
    }

    pub fn anthropic_usage_json(&self, completion: Usage) -> Value {
        let input_tokens = self
            .prompt_usage
            .prompt_tokens
            .saturating_sub(self.prompt_usage.cached_tokens);
        json!({
            "input_tokens": input_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": self.prompt_usage.cached_tokens,
            "output_tokens": completion.completion_tokens
        })
    }
}

type ContentType = &'static str;

/// HTTP response header metadata committed on the first emitted [`ResponseFrame`].
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResponseHeadMeta {
    pub status: u16,
    #[serde(deserialize_with = "content_type")]
    pub content_type: ContentType,
    pub is_stream: bool,
}

fn content_type<'de, D: serde::Deserializer<'de>>(d: D) -> Result<&'static str, D::Error> {
    match String::deserialize(d)?.as_str() {
        CONTENT_TYPE_JSON => Ok(CONTENT_TYPE_JSON),
        CONTENT_TYPE_SSE => Ok(CONTENT_TYPE_SSE),
        _ => Err(serde::de::Error::custom("invalid response content type")),
    }
}

/// One wire frame produced by [`crate::ResponseEncoder`].
///
/// `head` is populated on the very first frame only, allowing the encoder to defer
/// HTTP status selection until either streaming starts or a buffered response / early error
/// is finalized.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ResponseFrame {
    pub head: Option<ResponseHeadMeta>,
    pub seq: u64,
    pub payload: Vec<u8>,
    pub is_final: bool,
    /// Exact visible text tokens, zero for control frames, None for unaligned output.
    pub output_tokens: Option<u32>,
    /// Cumulative generated tokens at this frame, including non-text output.
    pub generated_tokens: u32,
    /// Includes terminal SSE errors delivered after a successful HTTP header.
    pub failed: bool,
}

pub(crate) fn sse_data(val: &Value) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut out, val).expect("JSON value in memory");
    out.extend_from_slice(b"\n\n");
    out
}

pub(crate) fn sse_event(event: &str, val: &Value) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    write_sse_event(&mut out, event, val);
    out
}

pub(crate) fn write_sse_event(out: &mut Vec<u8>, event: &str, val: &impl Serialize) {
    if out.is_empty() {
        out.reserve(256);
    }
    out.extend_from_slice(b"event: ");
    out.extend_from_slice(event.as_bytes());
    out.extend_from_slice(b"\ndata: ");
    serde_json::to_writer(&mut *out, val).expect("JSON value in memory");
    out.extend_from_slice(b"\n\n");
}

pub(crate) fn invalid_tool_sequence() -> ApiError {
    ApiError::internal("invalid_tool_sequence", "inconsistent tool call events")
}

/// Messages and Responses emit one open block at a time. A mismatched
/// delta or end must never complete a different tool's arguments.
pub(crate) fn check_block_event(open: Option<usize>, event: &OutputEvent) -> Option<ApiError> {
    let valid = match event {
        OutputEvent::ToolCallDelta { index, .. } | OutputEvent::ToolCallEnd { index } => {
            open == Some(*index)
        }
        _ => open.is_none(),
    };
    (!valid).then(invalid_tool_sequence)
}

pub(crate) fn format_tool_name(tool: &ToolIdentity) -> String {
    match &tool.namespace {
        Some(ns) if !ns.is_empty() => format!("{ns}::{}", tool.name),
        _ => tool.name.clone(),
    }
}

pub(crate) fn tool_payload_str(payload: &ToolPayload) -> &str {
    match payload {
        ToolPayload::Function(s) | ToolPayload::Custom(s) => s.as_str(),
    }
}

pub(crate) fn chat_finish_reason(reason: FinishReason, has_tools: bool) -> &'static str {
    if has_tools && matches!(reason, FinishReason::Eos | FinishReason::Stop) {
        return "tool_calls";
    }
    match reason {
        FinishReason::Eos | FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Abort => "stop",
    }
}

pub(crate) fn anthropic_stop_reason(
    reason: FinishReason,
    has_tools: bool,
    context_window_capped: bool,
) -> &'static str {
    if has_tools && matches!(reason, FinishReason::Eos) {
        return "tool_use";
    }
    match reason {
        FinishReason::Eos => "end_turn",
        FinishReason::Stop => "stop_sequence",
        FinishReason::Length if context_window_capped => "model_context_window_exceeded",
        FinishReason::Length => "max_tokens",
        FinishReason::Abort => "end_turn",
    }
}

#[derive(Serialize)]
pub(crate) struct ChatUsage {
    completion_tokens: usize,
    completion_tokens_details: CompletionDetails,
    prompt_tokens: usize,
    prompt_tokens_details: PromptDetails,
    total_tokens: usize,
}

#[derive(Serialize)]
struct CompletionDetails {
    reasoning_tokens: usize,
}

#[derive(Serialize)]
struct PromptDetails {
    cached_tokens: u32,
}

pub(crate) struct Logprobs<'a>(pub &'a [keel_stream::TokenLogprobInfo]);

impl Serialize for Logprobs<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Entry<'a> {
            bytes: &'a [u8],
            logprob: f32,
            token: &'a str,
            top_logprobs: Top<'a>,
        }
        struct Top<'a>(&'a [keel_stream::TopLogprob]);
        impl Serialize for Top<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                #[derive(Serialize)]
                struct Candidate<'a> {
                    bytes: &'a [u8],
                    logprob: f32,
                    token: &'a str,
                }
                serializer.collect_seq(self.0.iter().map(|t| Candidate {
                    bytes: &t.bytes,
                    logprob: t.logprob,
                    token: &t.token,
                }))
            }
        }
        serializer.collect_seq(self.0.iter().map(|entry| Entry {
            bytes: &entry.bytes,
            logprob: entry.logprob,
            token: &entry.token,
            top_logprobs: Top(&entry.top_logprobs),
        }))
    }
}
