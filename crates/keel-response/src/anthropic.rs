//! Anthropic Messages (`/v1/messages`) streaming and buffered JSON encoding.

use keel_protocol::{ApiError, Surface};
use keel_render::{
    FinishReason, OutputEvent, ToolIdentity, ToolPayload, Usage, assemble_for_finish,
};
use keel_stream::StreamEvent;
use serde_json::{Value, json};

use crate::error::{encode_error_sse, output_error_to_api};
use crate::types::{
    ResponseTarget, anthropic_stop_reason, check_block_event, format_tool_name, tool_payload_str,
    write_sse_event,
};

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, PartialEq, Eq)]
enum AnthropicBlock {
    Thinking,
    Text,
    ToolUse(usize),
}

#[derive(serde::Serialize, serde::Deserialize, Default)]
pub(crate) struct AnthropicStreamState {
    pub started: bool,
    pub has_tool_calls: bool,
    pub last_usage: Usage,
    open_block: Option<(usize, AnthropicBlock)>,
    next_block_index: usize,
    stop_sequence: Option<String>,
}

impl AnthropicStreamState {
    pub(crate) fn open_call(&self) -> Option<usize> {
        match self.open_block {
            Some((_, AnthropicBlock::ToolUse(index))) => Some(index),
            _ => None,
        }
    }

    pub(crate) fn valid_cursor(&self, frames: u64) -> bool {
        self.started == (frames != 0)
            && self.next_block_index as u64 <= frames
            && self
                .open_block
                .is_none_or(|(idx, _)| idx.checked_add(1) == Some(self.next_block_index))
    }

    fn ensure_started(&mut self, target: &ResponseTarget, buf: &mut Vec<u8>) {
        if self.started {
            return;
        }
        self.started = true;
        let msg = json!({
            "type": "message_start",
            "message": {
                "id": target.completion_id(),
                "type": "message",
                "role": "assistant",
                "model": target.model,
                "content": [],
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": target.anthropic_usage_json(Usage::default())
            }
        });
        write_sse_event(buf, "message_start", &msg);
    }

    fn close_block(&mut self, buf: &mut Vec<u8>) {
        if let Some((idx, _)) = self.open_block.take() {
            let stop = json!({
                "type": "content_block_stop",
                "index": idx
            });
            write_sse_event(buf, "content_block_stop", &stop);
        }
    }

    pub fn push(
        &mut self,
        target: &ResponseTarget,
        ev: &StreamEvent,
        emit: &mut impl FnMut(Vec<u8>, bool),
    ) -> Option<ApiError> {
        let mut buf = Vec::new();
        match ev {
            StreamEvent::Output(output) => {
                if let Some(error) = check_block_event(self.open_call(), output) {
                    return Some(error);
                }
                match output {
                    OutputEvent::Reasoning(text) => {
                        if target.exclude_reasoning() || text.is_empty() {
                            return None;
                        }
                        self.ensure_started(target, &mut buf);
                        let idx = match self.open_block {
                            Some((idx, AnthropicBlock::Thinking)) => idx,
                            _ => {
                                self.close_block(&mut buf);
                                let idx = self.next_block_index;
                                self.next_block_index += 1;
                                self.open_block = Some((idx, AnthropicBlock::Thinking));
                                write_sse_event(
                                    &mut buf,
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {
                                            "type": "thinking",
                                            "thinking": "",
                                            "signature": ""
                                        }
                                    }),
                                );
                                idx
                            }
                        };
                        write_sse_event(
                            &mut buf,
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "thinking_delta", "thinking": text }
                            }),
                        );
                    }
                    OutputEvent::Content(text) => {
                        if text.is_empty() {
                            return None;
                        }
                        self.ensure_started(target, &mut buf);
                        let idx = match self.open_block {
                            Some((idx, AnthropicBlock::Text)) => idx,
                            _ => {
                                self.close_block(&mut buf);
                                let idx = self.next_block_index;
                                self.next_block_index += 1;
                                self.open_block = Some((idx, AnthropicBlock::Text));
                                write_sse_event(
                                    &mut buf,
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": { "type": "text", "text": "" }
                                    }),
                                );
                                idx
                            }
                        };
                        write_sse_event(
                            &mut buf,
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "text_delta", "text": text }
                            }),
                        );
                    }
                    OutputEvent::ToolCallStart { index, tool } => {
                        self.has_tool_calls = true;
                        self.ensure_started(target, &mut buf);
                        self.close_block(&mut buf);
                        let blk_idx = self.next_block_index;
                        self.next_block_index += 1;
                        self.open_block = Some((blk_idx, AnthropicBlock::ToolUse(*index)));
                        write_sse_event(
                            &mut buf,
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": blk_idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": target.tool_call_id(*index),
                                    "name": format_tool_name(tool),
                                    "input": {}
                                }
                            }),
                        );
                    }
                    OutputEvent::ToolCallDelta { index, delta } => {
                        self.has_tool_calls = true;
                        if delta.is_empty() {
                            return None;
                        }
                        if let Some((blk_idx, AnthropicBlock::ToolUse(i))) = self.open_block
                            && i == *index
                        {
                            write_sse_event(
                                &mut buf,
                                "content_block_delta",
                                &json!({
                                    "type": "content_block_delta",
                                    "index": blk_idx,
                                    "delta": { "type": "input_json_delta", "partial_json": delta }
                                }),
                            );
                        }
                    }
                    OutputEvent::ToolCallEnd { .. } => {
                        self.close_block(&mut buf);
                    }
                    OutputEvent::ToolCall {
                        index,
                        tool,
                        payload,
                    } => {
                        self.has_tool_calls = true;
                        self.ensure_started(target, &mut buf);
                        self.close_block(&mut buf);
                        let blk_idx = self.next_block_index;
                        self.next_block_index += 1;
                        let raw = tool_payload_str(payload);
                        let wrapped;
                        let args = if matches!(payload, ToolPayload::Function(s) if s.is_empty())
                            || matches!(
                                keel_render::JsonPrefix::decode(raw),
                                Some(Value::Object(_))
                            ) {
                            raw
                        } else {
                            wrapped = json!({ "raw": raw }).to_string();
                            &wrapped
                        };
                        write_sse_event(
                            &mut buf,
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": blk_idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": target.tool_call_id(*index),
                                    "name": format_tool_name(tool),
                                    "input": {}
                                }
                            }),
                        );
                        if !args.is_empty() {
                            write_sse_event(
                                &mut buf,
                                "content_block_delta",
                                &json!({
                                    "type": "content_block_delta",
                                    "index": blk_idx,
                                    "delta": { "type": "input_json_delta", "partial_json": args }
                                }),
                            );
                        }
                        write_sse_event(
                            &mut buf,
                            "content_block_stop",
                            &json!({
                                "type": "content_block_stop",
                                "index": blk_idx
                            }),
                        );
                    }
                }
                if !buf.is_empty() {
                    emit(buf, false);
                }
                None
            }
            StreamEvent::Logprobs(_) => None,
            StreamEvent::Usage(u) => {
                self.last_usage = *u;
                None
            }
            StreamEvent::StopSequence(seq) => {
                self.stop_sequence = Some(seq.clone());
                None
            }
            StreamEvent::Finish(reason) => {
                self.ensure_started(target, &mut buf);
                self.close_block(&mut buf);
                write_sse_event(
                    &mut buf,
                    "message_delta",
                    &json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": anthropic_stop_reason(
                                *reason,
                                self.has_tool_calls,
                                target.envelope.context_window_capped,
                            ),
                            "stop_sequence": self.stop_sequence
                        },
                        "usage": target.anthropic_usage_json(self.last_usage)
                    }),
                );
                write_sse_event(&mut buf, "message_stop", &json!({ "type": "message_stop" }));
                emit(buf, true);
                None
            }
            StreamEvent::Error(err) => Some(output_error_to_api(err)),
        }
    }

    pub fn fail_after_start(&mut self, err: &ApiError) -> Vec<u8> {
        let mut buf = Vec::with_capacity(256);
        self.close_block(&mut buf);
        buf.extend_from_slice(&encode_error_sse(Surface::Messages, err));
        buf
    }
}

/// Builds a complete non-streaming Anthropic Messages JSON response body.
pub fn encode_non_stream(
    target: &ResponseTarget,
    events: &[OutputEvent],
    reason: FinishReason,
    completion_usage: Usage,
    stop_sequence: Option<&str>,
) -> Vec<u8> {
    encode_buffered(
        target,
        events.iter().cloned(),
        reason,
        completion_usage,
        stop_sequence,
    )
}

pub(crate) fn encode_buffered(
    target: &ResponseTarget,
    events: impl IntoIterator<Item = OutputEvent>,
    reason: FinishReason,
    completion_usage: Usage,
    stop_sequence: Option<&str>,
) -> Vec<u8> {
    enum OrderedBlock {
        Thinking(String),
        Text(String),
        ToolUse {
            index: usize,
            tool: ToolIdentity,
            payload: ToolPayload,
        },
    }

    let assembled = assemble_for_finish(events, reason);
    let mut ordered: Vec<OrderedBlock> = Vec::new();
    let mut has_tools = false;
    for block in assembled {
        match block.event {
            OutputEvent::Reasoning(t) => {
                if target.exclude_reasoning() || t.is_empty() {
                    continue;
                }
                if let Some(OrderedBlock::Thinking(prev)) = ordered.last_mut() {
                    prev.push_str(&t);
                } else {
                    ordered.push(OrderedBlock::Thinking(t));
                }
            }
            OutputEvent::Content(t) => {
                if t.is_empty() {
                    continue;
                }
                if let Some(OrderedBlock::Text(prev)) = ordered.last_mut() {
                    prev.push_str(&t);
                } else {
                    ordered.push(OrderedBlock::Text(t));
                }
            }
            OutputEvent::ToolCall {
                index,
                tool,
                payload,
            } => {
                has_tools = true;
                ordered.push(OrderedBlock::ToolUse {
                    index,
                    tool,
                    payload,
                });
            }
            _ => {}
        }
    }

    let mut blocks = Vec::with_capacity(ordered.len());
    for item in ordered {
        match item {
            OrderedBlock::Thinking(thinking) => {
                blocks.push(json!({
                    "type": "thinking",
                    "thinking": thinking,
                    "signature": ""
                }));
            }
            OrderedBlock::Text(text) => {
                blocks.push(json!({ "type": "text", "text": text }));
            }
            OrderedBlock::ToolUse {
                index,
                tool,
                payload,
            } => {
                let raw = tool_payload_str(&payload);
                // Anthropic's `tool_use.input` schema requires a JSON object.
                let input = if matches!(payload, ToolPayload::Function(ref s) if s.is_empty()) {
                    json!({})
                } else {
                    match keel_render::JsonPrefix::decode(raw) {
                        Some(val @ Value::Object(_)) => val,
                        _ => json!({ "raw": raw }),
                    }
                };
                blocks.push(json!({
                    "type": "tool_use",
                    "id": target.tool_call_id(index),
                    "name": format_tool_name(&tool),
                    "input": input
                }));
            }
        }
    }
    let body = json!({
        "id": target.completion_id(),
        "type": "message",
        "role": "assistant",
        "model": target.model,
        "content": blocks,
        "stop_reason": anthropic_stop_reason(reason, has_tools, target.envelope.context_window_capped),
        "stop_sequence": stop_sequence,
        "usage": target.anthropic_usage_json(completion_usage)
    });
    serde_json::to_vec(&body).unwrap_or_default()
}
