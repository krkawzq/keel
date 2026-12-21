//! OpenAI Chat Completions (`/v1/chat/completions`) streaming and buffered JSON encoding.

use std::collections::HashMap;

use keel_protocol::{ApiError, ToolType};
use keel_render::{FinishReason, OutputEvent, ToolIdentity, Usage};
use keel_stream::{StreamEvent, TokenLogprobInfo};
use serde::Serialize;
use serde_json::{Value, json};

use crate::error::{encode_error_sse, output_error_to_api};
use crate::types::{
    ChatUsage, Logprobs, ResponseTarget, chat_finish_reason, format_tool_name,
    invalid_tool_sequence, tool_payload_str,
};

#[derive(serde::Serialize, serde::Deserialize, Default)]
pub(crate) struct ChatStreamState {
    pub started: bool,
    pub has_tool_calls: bool,
    pub last_usage: Usage,
    id: Option<String>,
}

// Field order matches the sorted JSON objects on the wire.
#[derive(Serialize)]
struct Chunk<'a> {
    choices: &'a [Choice<'a>],
    created: u64,
    id: &'a str,
    model: &'a str,
    object: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<ChatUsage>,
}

#[derive(Serialize, Default)]
struct Choice<'a> {
    delta: Delta<'a>,
    finish_reason: Option<&'static str>,
    index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChoiceLogprobs<'a>>,
}

#[derive(Serialize)]
struct ChoiceLogprobs<'a> {
    content: Logprobs<'a>,
}

#[derive(Serialize, Default)]
struct Delta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<[ToolCall<'a>; 1]>,
}

#[derive(Serialize)]
struct ToolCall<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    custom: Option<Custom<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    function: Option<Function<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    r#type: Option<&'static str>,
}

#[derive(Serialize)]
struct Custom<'a> {
    input: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

#[derive(Serialize)]
struct Function<'a> {
    arguments: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

impl<'a> ToolCall<'a> {
    fn new(
        index: usize,
        kind: ToolType,
        body: &'a str,
        id: Option<String>,
        name: Option<String>,
    ) -> Self {
        let (custom, function, kind) = match kind {
            ToolType::Function => (
                None,
                Some(Function {
                    arguments: body,
                    name,
                }),
                "function",
            ),
            ToolType::Custom => (Some(Custom { input: body, name }), None, "custom"),
        };
        Self {
            custom,
            function,
            r#type: id.is_some().then_some(kind),
            id,
            index: Some(index),
        }
    }

    fn named(target: &ResponseTarget, index: usize, tool: &ToolIdentity, body: &'a str) -> Self {
        Self::new(
            index,
            tool.kind,
            body,
            Some(target.tool_call_id(index)),
            Some(format_tool_name(tool)),
        )
    }
}

impl ChatStreamState {
    pub(crate) fn valid_id(&self, id: &str) -> bool {
        self.id
            .as_deref()
            .map_or(!self.started, |saved| saved == id)
    }

    pub fn push(
        &mut self,
        target: &ResponseTarget,
        created: u64,
        ev: &StreamEvent,
        paired_logprobs: Option<&[TokenLogprobInfo]>,
        calls: &HashMap<usize, Option<ToolType>>,
        emit: &mut impl FnMut(Vec<u8>, bool),
    ) -> Option<ApiError> {
        let id = self.id.get_or_insert_with(|| target.completion_id());
        let mut payload = Vec::new();
        let mut write = |choices: &[Choice<'_>], usage| {
            if payload.is_empty() {
                payload.reserve(if matches!(ev, StreamEvent::Finish(_)) {
                    768
                } else {
                    256
                });
            }
            payload.extend_from_slice(b"data: ");
            serde_json::to_writer(
                &mut payload,
                &Chunk {
                    choices,
                    created,
                    id,
                    model: &target.model,
                    object: "chat.completion.chunk",
                    usage,
                },
            )
            .expect("chat JSON in memory");
            payload.extend_from_slice(b"\n\n");
        };
        let mut delta = Delta {
            role: (!self.started).then_some("assistant"),
            ..Delta::default()
        };
        let scores = match ev {
            StreamEvent::Output(output) => {
                match output {
                    OutputEvent::Reasoning(text) => {
                        if target.exclude_reasoning() || text.is_empty() {
                            return None;
                        }
                        delta.reasoning_content = Some(text);
                    }
                    OutputEvent::Content(text) => {
                        if text.is_empty()
                            && paired_logprobs.is_none_or(<[TokenLogprobInfo]>::is_empty)
                        {
                            return None;
                        }
                        delta.content = (!text.is_empty()).then_some(text);
                    }
                    OutputEvent::ToolCallStart { index, tool } => {
                        delta.tool_calls = Some([ToolCall::named(target, *index, tool, "")]);
                    }
                    OutputEvent::ToolCallDelta { index, delta: args } => {
                        let Some(&Some(kind)) = calls.get(index) else {
                            return Some(invalid_tool_sequence());
                        };
                        if args.is_empty() {
                            return None;
                        }
                        delta.tool_calls = Some([ToolCall::new(*index, kind, args, None, None)]);
                    }
                    OutputEvent::ToolCallEnd { .. } => return None,
                    OutputEvent::ToolCall {
                        index,
                        tool,
                        payload,
                    } => {
                        delta.tool_calls = Some([ToolCall::named(
                            target,
                            *index,
                            tool,
                            tool_payload_str(payload),
                        )]);
                    }
                }
                self.has_tool_calls |= delta.tool_calls.is_some();
                paired_logprobs.filter(|entries| !entries.is_empty())
            }
            StreamEvent::Logprobs(entries) => {
                if entries.is_empty() {
                    return None;
                }
                Some(entries.as_slice())
            }
            StreamEvent::Usage(u) => {
                self.last_usage = *u;
                return None;
            }
            StreamEvent::StopSequence(_) => return None,
            StreamEvent::Finish(reason) => {
                if !self.started {
                    self.started = true;
                    delta.content = Some("");
                    write(
                        &[Choice {
                            delta,
                            ..Choice::default()
                        }],
                        None,
                    );
                }
                write(
                    &[Choice {
                        finish_reason: Some(chat_finish_reason(*reason, self.has_tool_calls)),
                        ..Choice::default()
                    }],
                    None,
                );
                if target.include_usage {
                    write(&[], Some(target.chat_usage(self.last_usage)));
                }
                payload.extend_from_slice(b"data: [DONE]\n\n");
                emit(payload, true);
                return None;
            }
            StreamEvent::Error(err) => return Some(output_error_to_api(err)),
        };
        self.started = true;
        write(
            &[Choice {
                delta,
                logprobs: scores.map(|entries| ChoiceLogprobs {
                    content: Logprobs(entries),
                }),
                ..Choice::default()
            }],
            None,
        );
        emit(payload, false);
        None
    }

    pub fn fail_after_start(&mut self, err: &ApiError) -> Vec<u8> {
        encode_error_sse(keel_protocol::Surface::Chat, err)
    }
}

/// Builds a complete non-streaming OpenAI Chat Completions JSON response body.
pub fn encode_non_stream(
    target: &ResponseTarget,
    created: u64,
    events: &[OutputEvent],
    logprobs: &[TokenLogprobInfo],
    reason: FinishReason,
    completion_usage: Usage,
) -> Vec<u8> {
    encode_buffered(
        target,
        created,
        events.iter().cloned(),
        logprobs,
        reason,
        completion_usage,
    )
}

pub(crate) fn encode_buffered(
    target: &ResponseTarget,
    created: u64,
    events: impl IntoIterator<Item = OutputEvent>,
    logprobs: &[TokenLogprobInfo],
    reason: FinishReason,
    completion_usage: Usage,
) -> Vec<u8> {
    let blocks = keel_render::assemble_for_finish(events, reason);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for block in &blocks {
        match &block.event {
            OutputEvent::Reasoning(t) if !target.exclude_reasoning() => reasoning.push_str(t),
            OutputEvent::Content(t) => content.push_str(t),
            OutputEvent::ToolCall {
                index,
                tool,
                payload,
            } => tool_calls.push((*index, tool, payload)),
            _ => {}
        }
    }
    let has_tools = !tool_calls.is_empty();
    let mut msg = serde_json::Map::new();
    msg.insert("role".into(), json!("assistant"));
    msg.insert(
        "content".into(),
        if content.is_empty() && has_tools {
            Value::Null
        } else {
            json!(content)
        },
    );
    msg.insert("refusal".into(), Value::Null);
    if !reasoning.is_empty() {
        msg.insert("reasoning_content".into(), json!(reasoning));
    }
    if has_tools {
        let tc: Vec<Value> = tool_calls
            .iter()
            .map(|(idx, tool, payload)| {
                let mut call = ToolCall::named(target, *idx, tool, tool_payload_str(payload));
                call.index = None;
                json!(call)
            })
            .collect();
        msg.insert("tool_calls".into(), Value::Array(tc));
    }
    let mut choice = serde_json::Map::new();
    choice.insert("index".into(), json!(0));
    choice.insert("message".into(), Value::Object(msg));
    choice.insert(
        "logprobs".into(),
        if logprobs.is_empty() {
            Value::Null
        } else {
            json!({ "content": Logprobs(logprobs) })
        },
    );
    choice.insert(
        "finish_reason".into(),
        json!(chat_finish_reason(reason, has_tools)),
    );
    let body = json!({
        "id": target.completion_id(),
        "object": "chat.completion",
        "created": created,
        "model": target.model,
        "choices": [Value::Object(choice)],
        "usage": target.chat_usage_json(completion_usage)
    });
    serde_json::to_vec(&body).unwrap_or_default()
}
