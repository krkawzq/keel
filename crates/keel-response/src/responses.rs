//! OpenAI Responses (`/v1/responses`) streaming and buffered JSON encoding.

use keel_protocol::{ApiError, ToolType};
use keel_render::{
    FinishReason, OutputEvent, ToolIdentity, ToolPayload, Usage, assemble_for_finish,
};
use keel_stream::{StreamEvent, TokenLogprobInfo};
use serde::Serialize;
use serde_json::{Value, json};

use crate::error::output_error_to_api;
use crate::types::{Logprobs, ResponseTarget, check_block_event, write_sse_event};

// Final SSE events repeat the same text and scores at several levels.
// Serialize borrowed fields directly, keeping a single owned copy for output.
#[derive(Serialize)]
#[serde(tag = "type")]
enum Done<'a> {
    #[serde(rename = "response.output_text.done")]
    Text {
        sequence_number: u64,
        item_id: &'a str,
        output_index: usize,
        content_index: usize,
        text: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        logprobs: Option<&'a Value>,
    },
    #[serde(rename = "response.content_part.done")]
    Part {
        sequence_number: u64,
        item_id: &'a str,
        output_index: usize,
        content_index: usize,
        part: &'a Value,
    },
    #[serde(rename = "response.output_item.done")]
    Item {
        sequence_number: u64,
        output_index: usize,
        item: &'a Value,
    },
}

#[derive(Serialize)]
struct TerminalEvent<'a> {
    r#type: &'static str,
    sequence_number: u64,
    response: &'a Value,
}

// Keep the same field order as the sorted objects used for buffered JSON.
#[derive(Serialize)]
struct Delta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    content_index: Option<usize>,
    delta: &'a str,
    item_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<Logprobs<'a>>,
    output_index: usize,
    sequence_number: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary_index: Option<usize>,
    r#type: &'static str,
}

impl Delta<'_> {
    fn write(&self, buf: &mut Vec<u8>) {
        write_sse_event(buf, self.r#type, self);
    }
}

fn message_item(id: &str, status: &str, part: Value) -> Value {
    let mut item = json!({"id": id, "type": "message", "role": "assistant", "status": status});
    item["content"] = Value::Array(vec![part]);
    item
}

#[derive(serde::Serialize, serde::Deserialize)]
enum OpenItem {
    Reasoning {
        output_index: usize,
        item_id: String,
        text: String,
    },
    Message {
        output_index: usize,
        item_id: String,
        text: String,
        logprobs: Vec<TokenLogprobInfo>,
    },
    ToolCall {
        output_index: usize,
        item_id: String,
        call_index: usize,
        call_id: String,
        #[serde(with = "keel_render::tool_kind")]
        kind: ToolType,
        name: String,
        namespace: Option<String>,
        payload: String,
    },
}

fn reasoning_item_id(req_id: u64, output_index: usize) -> String {
    format!("rs_{req_id}_{output_index}")
}

fn message_item_id(req_id: u64, output_index: usize) -> String {
    format!("msg_{req_id}_{output_index}")
}

fn tool_call_item_id(req_id: u64, output_index: usize, kind: ToolType) -> String {
    match kind {
        ToolType::Function => format!("fc_{req_id}_{output_index}"),
        ToolType::Custom => format!("ctc_{req_id}_{output_index}"),
    }
}

fn incomplete_details(reason: FinishReason) -> Option<Value> {
    match reason {
        FinishReason::Length => Some(json!({ "reason": "max_output_tokens" })),
        FinishReason::Abort => Some(json!({ "reason": "cancelled" })),
        FinishReason::Eos | FinishReason::Stop => None,
    }
}

fn non_empty_namespace(ns: Option<&str>) -> Option<&str> {
    ns.filter(|s| !s.is_empty())
}

fn build_tool_call_item(
    item_id: &str,
    call_id: &str,
    kind: ToolType,
    name: &str,
    namespace: Option<&str>,
    payload: &str,
    status: &str,
) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("id".into(), json!(item_id));
    match kind {
        ToolType::Function => {
            obj.insert("type".into(), json!("function_call"));
            obj.insert("call_id".into(), json!(call_id));
            if let Some(ns) = non_empty_namespace(namespace) {
                obj.insert("namespace".into(), json!(ns));
            }
            obj.insert("name".into(), json!(name));
            obj.insert("arguments".into(), json!(payload));
        }
        ToolType::Custom => {
            obj.insert("type".into(), json!("custom_tool_call"));
            obj.insert("call_id".into(), json!(call_id));
            if let Some(ns) = non_empty_namespace(namespace) {
                obj.insert("namespace".into(), json!(ns));
            }
            obj.insert("name".into(), json!(name));
            obj.insert("input".into(), json!(payload));
        }
    }
    obj.insert("status".into(), json!(status));
    Value::Object(obj)
}

#[derive(serde::Serialize, serde::Deserialize, Default)]
pub(crate) struct ResponsesStreamState {
    pub started: bool,
    pub last_usage: Usage,
    seq_num: u64,
    next_output_index: usize,
    open_item: Option<OpenItem>,
    completed_items: Vec<Value>,
}

impl ResponsesStreamState {
    pub(crate) fn valid_cursor(
        &self,
        target: &ResponseTarget,
        calls: &std::collections::HashMap<usize, Option<ToolType>>,
        frames: u64,
    ) -> bool {
        let index = self.completed_items.len();
        if self.next_output_index != index + usize::from(self.open_item.is_some())
            || self.next_output_index as u64 > frames
            || self.seq_num < frames
            || self.seq_num > frames.saturating_mul(16)
            || calls.values().filter(|kind| kind.is_some()).count()
                != usize::from(matches!(self.open_item, Some(OpenItem::ToolCall { .. })))
            || self.started != (self.seq_num != 0)
        {
            return false;
        }
        let req = target.req_id;
        let open = match &self.open_item {
            Some(OpenItem::Reasoning {
                output_index,
                item_id,
                ..
            }) => *output_index == index && *item_id == reasoning_item_id(req, index),
            Some(OpenItem::Message {
                output_index,
                item_id,
                ..
            }) => *output_index == index && *item_id == message_item_id(req, index),
            Some(OpenItem::ToolCall {
                output_index,
                item_id,
                call_index,
                call_id,
                kind,
                ..
            }) => {
                *output_index == index
                    && *item_id == tool_call_item_id(req, index, *kind)
                    && *call_id == target.tool_call_id(*call_index)
                    && calls.get(call_index) == Some(&Some(*kind))
            }
            None => true,
        };
        let mut closed = std::collections::HashSet::new();
        let valid = open
            && self.completed_items.iter().enumerate().all(|(idx, item)| {
                let expected = match item["type"].as_str() {
                    Some("reasoning") => reasoning_item_id(req, idx),
                    Some("message") => message_item_id(req, idx),
                    Some(kind @ ("function_call" | "custom_tool_call")) => {
                        let Some(id) = item["call_id"].as_str() else {
                            return false;
                        };
                        if !closed.insert(id) {
                            return false;
                        }
                        let ty = if kind == "function_call" {
                            ToolType::Function
                        } else {
                            ToolType::Custom
                        };
                        tool_call_item_id(req, idx, ty)
                    }
                    _ => return false,
                };
                item["id"].as_str() == Some(expected.as_str())
            });
        valid
            && calls.len()
                == closed.len()
                    + usize::from(matches!(self.open_item, Some(OpenItem::ToolCall { .. })))
            && calls.iter().all(|(&i, kind)| {
                kind.is_some() || closed.contains(target.tool_call_id(i).as_str())
            })
    }

    fn next_seq(&mut self) -> u64 {
        let n = self.seq_num;
        self.seq_num += 1;
        n
    }

    fn ensure_started(&mut self, target: &ResponseTarget, created: u64, buf: &mut Vec<u8>) {
        if self.started {
            return;
        }
        self.started = true;
        let base_response = json!({
            "id": target.completion_id(),
            "object": "response",
            "created_at": created,
            "status": "in_progress",
            "error": Value::Null,
            "incomplete_details": Value::Null,
            "model": target.model,
            "output": [],
            "usage": Value::Null
        });
        let seq = self.next_seq();
        write_sse_event(
            buf,
            "response.created",
            &json!({
                "type": "response.created",
                "sequence_number": seq,
                "response": base_response
            }),
        );
        let seq = self.next_seq();
        write_sse_event(
            buf,
            "response.in_progress",
            &json!({
                "type": "response.in_progress",
                "sequence_number": seq,
                "response": base_response
            }),
        );
    }

    fn open_message_item(&mut self, target: &ResponseTarget, buf: &mut Vec<u8>) {
        self.close_item("completed", buf);
        let idx = self.next_output_index;
        self.next_output_index += 1;
        let item_id = message_item_id(target.req_id, idx);
        self.open_item = Some(OpenItem::Message {
            output_index: idx,
            item_id: item_id.clone(),
            text: String::new(),
            logprobs: Vec::new(),
        });
        let seq = self.next_seq();
        write_sse_event(
            buf,
            "response.output_item.added",
            &json!({
                "type": "response.output_item.added",
                "sequence_number": seq,
                "output_index": idx,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": []
                }
            }),
        );
        let seq = self.next_seq();
        write_sse_event(
            buf,
            "response.content_part.added",
            &json!({
                "type": "response.content_part.added",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": idx,
                "content_index": 0,
                "part": {
                    "type": "output_text",
                    "text": "",
                    "annotations": []
                }
            }),
        );
    }

    fn close_item(&mut self, status: &str, buf: &mut Vec<u8>) {
        let Some(open) = self.open_item.take() else {
            return;
        };
        let (output_index, item) = match open {
            OpenItem::Reasoning {
                output_index,
                item_id,
                text,
            } => {
                let seq = self.next_seq();
                write_sse_event(
                    buf,
                    "response.reasoning_summary_text.done",
                    &json!({
                        "type": "response.reasoning_summary_text.done",
                        "sequence_number": seq,
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "text": text
                    }),
                );
                write_sse_event(
                    buf,
                    "response.reasoning_summary_part.done",
                    &json!({
                        "type": "response.reasoning_summary_part.done",
                        "sequence_number": self.next_seq(),
                        "item_id": item_id, "output_index": output_index, "summary_index": 0,
                        "part": {"type": "summary_text", "text": text}
                    }),
                );
                let item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": status,
                    "summary": [{ "type": "summary_text", "text": text }]
                });
                (output_index, item)
            }
            OpenItem::Message {
                output_index,
                item_id,
                text,
                logprobs,
            } => {
                let scores = (!logprobs.is_empty()).then(|| json!(Logprobs(&logprobs)));
                write_sse_event(
                    buf,
                    "response.output_text.done",
                    &Done::Text {
                        sequence_number: self.next_seq(),
                        item_id: &item_id,
                        output_index,
                        content_index: 0,
                        text: &text,
                        logprobs: scores.as_ref(),
                    },
                );
                let mut part = json!({"type": "output_text", "annotations": []});
                part["text"] = Value::String(text);
                if let Some(scores) = scores {
                    part["logprobs"] = scores;
                }
                write_sse_event(
                    buf,
                    "response.content_part.done",
                    &Done::Part {
                        sequence_number: self.next_seq(),
                        item_id: &item_id,
                        output_index,
                        content_index: 0,
                        part: &part,
                    },
                );
                let item = message_item(&item_id, status, part);
                (output_index, item)
            }
            OpenItem::ToolCall {
                output_index,
                item_id,
                call_id,
                kind,
                name,
                namespace,
                payload,
                ..
            } => {
                match kind {
                    ToolType::Function => {
                        let seq = self.next_seq();
                        write_sse_event(
                            buf,
                            "response.function_call_arguments.done",
                            &json!({
                                "type": "response.function_call_arguments.done",
                                "sequence_number": seq,
                                "item_id": item_id,
                                "output_index": output_index,
                                "name": name,
                                "arguments": payload
                            }),
                        );
                    }
                    ToolType::Custom => {
                        let seq = self.next_seq();
                        write_sse_event(
                            buf,
                            "response.custom_tool_call_input.done",
                            &json!({
                                "type": "response.custom_tool_call_input.done",
                                "sequence_number": seq,
                                "item_id": item_id,
                                "output_index": output_index,
                                "input": payload
                            }),
                        );
                    }
                }
                let item = build_tool_call_item(
                    &item_id,
                    &call_id,
                    kind,
                    &name,
                    namespace.as_deref(),
                    &payload,
                    status,
                );
                (output_index, item)
            }
        };
        self.complete_item(buf, output_index, item);
    }

    fn complete_item(&mut self, buf: &mut Vec<u8>, output_index: usize, item: Value) {
        write_sse_event(
            buf,
            "response.output_item.done",
            &Done::Item {
                sequence_number: self.next_seq(),
                output_index,
                item: &item,
            },
        );
        self.completed_items.push(item);
    }

    pub fn push(
        &mut self,
        target: &ResponseTarget,
        created: u64,
        ev: &StreamEvent,
        paired_logprobs: Option<&[TokenLogprobInfo]>,
        emit: &mut impl FnMut(Vec<u8>, bool),
    ) -> Option<ApiError> {
        let mut buf = Vec::new();
        match ev {
            StreamEvent::Output(output) => {
                let open = match self.open_item.as_ref() {
                    Some(OpenItem::ToolCall { call_index, .. }) => Some(*call_index),
                    _ => None,
                };
                if let Some(error) = check_block_event(open, output) {
                    return Some(error);
                }
                match output {
                    OutputEvent::Reasoning(text) => {
                        if target.exclude_reasoning() || text.is_empty() {
                            return None;
                        }
                        self.ensure_started(target, created, &mut buf);
                        let need_new = !matches!(self.open_item, Some(OpenItem::Reasoning { .. }));
                        if need_new {
                            self.close_item("completed", &mut buf);
                            let idx = self.next_output_index;
                            self.next_output_index += 1;
                            let item_id = reasoning_item_id(target.req_id, idx);
                            self.open_item = Some(OpenItem::Reasoning {
                                output_index: idx,
                                item_id: item_id.clone(),
                                text: String::new(),
                            });
                            let seq = self.next_seq();
                            write_sse_event(
                                &mut buf,
                                "response.output_item.added",
                                &json!({
                                    "type": "response.output_item.added",
                                    "sequence_number": seq,
                                    "output_index": idx,
                                    "item": {
                                        "id": item_id,
                                        "type": "reasoning",
                                        "status": "in_progress",
                                        "summary": []
                                    }
                                }),
                            );
                            write_sse_event(
                                &mut buf,
                                "response.reasoning_summary_part.added",
                                &json!({
                                    "type": "response.reasoning_summary_part.added",
                                    "sequence_number": self.next_seq(),
                                    "item_id": item_id, "output_index": idx, "summary_index": 0,
                                    "part": {"type": "summary_text", "text": ""}
                                }),
                            );
                        }
                        let sequence_number = self.next_seq();
                        let Some(OpenItem::Reasoning {
                            output_index,
                            item_id,
                            text: acc,
                        }) = self.open_item.as_mut()
                        else {
                            return None;
                        };
                        acc.push_str(text);
                        Delta {
                            r#type: "response.reasoning_summary_text.delta",
                            sequence_number,
                            item_id,
                            output_index: *output_index,
                            delta: text,
                            summary_index: Some(0),
                            content_index: None,
                            logprobs: None,
                        }
                        .write(&mut buf);
                    }
                    OutputEvent::Content(text) => {
                        if text.is_empty()
                            && paired_logprobs.is_none_or(<[TokenLogprobInfo]>::is_empty)
                        {
                            return None;
                        }
                        self.ensure_started(target, created, &mut buf);
                        let need_new = !matches!(self.open_item, Some(OpenItem::Message { .. }));
                        if need_new {
                            self.open_message_item(target, &mut buf);
                        }
                        let sequence_number = self.next_seq();
                        let Some(OpenItem::Message {
                            output_index,
                            item_id,
                            text: acc,
                            logprobs: acc_lps,
                        }) = self.open_item.as_mut()
                        else {
                            return None;
                        };
                        acc.push_str(text);
                        let scores = paired_logprobs.filter(|entries| !entries.is_empty());
                        if let Some(lps) = scores {
                            acc_lps.extend_from_slice(lps);
                        }
                        Delta {
                            r#type: "response.output_text.delta",
                            sequence_number,
                            item_id,
                            output_index: *output_index,
                            delta: text,
                            summary_index: None,
                            content_index: Some(0),
                            logprobs: scores.map(Logprobs),
                        }
                        .write(&mut buf);
                    }
                    OutputEvent::ToolCallStart { index, tool } => {
                        self.ensure_started(target, created, &mut buf);
                        self.close_item("completed", &mut buf);
                        let idx = self.next_output_index;
                        self.next_output_index += 1;
                        let item_id = tool_call_item_id(target.req_id, idx, tool.kind);
                        let call_id = target.tool_call_id(*index);
                        let namespace =
                            non_empty_namespace(tool.namespace.as_deref()).map(str::to_owned);
                        let added_item = build_tool_call_item(
                            &item_id,
                            &call_id,
                            tool.kind,
                            &tool.name,
                            namespace.as_deref(),
                            "",
                            "in_progress",
                        );
                        self.open_item = Some(OpenItem::ToolCall {
                            output_index: idx,
                            item_id,
                            call_index: *index,
                            call_id,
                            kind: tool.kind,
                            name: tool.name.clone(),
                            namespace,
                            payload: String::new(),
                        });
                        let seq = self.next_seq();
                        write_sse_event(
                            &mut buf,
                            "response.output_item.added",
                            &json!({
                                "type": "response.output_item.added",
                                "sequence_number": seq,
                                "output_index": idx,
                                "item": added_item
                            }),
                        );
                    }
                    OutputEvent::ToolCallDelta { delta, .. } => {
                        if delta.is_empty() {
                            return None;
                        }
                        if matches!(self.open_item, Some(OpenItem::ToolCall { .. })) {
                            let sequence_number = self.next_seq();
                            if let Some(OpenItem::ToolCall {
                                output_index,
                                item_id,
                                kind,
                                payload,
                                ..
                            }) = self.open_item.as_mut()
                            {
                                payload.push_str(delta);
                                Delta {
                                    r#type: match kind {
                                        ToolType::Function => {
                                            "response.function_call_arguments.delta"
                                        }
                                        ToolType::Custom => "response.custom_tool_call_input.delta",
                                    },
                                    sequence_number,
                                    item_id,
                                    output_index: *output_index,
                                    delta,
                                    summary_index: None,
                                    content_index: None,
                                    logprobs: None,
                                }
                                .write(&mut buf);
                            }
                        }
                    }
                    OutputEvent::ToolCallEnd { .. } => {
                        self.close_item("completed", &mut buf);
                    }
                    OutputEvent::ToolCall {
                        index,
                        tool,
                        payload,
                    } => {
                        self.ensure_started(target, created, &mut buf);
                        self.close_item("completed", &mut buf);
                        let idx = self.next_output_index;
                        self.next_output_index += 1;
                        let item_id = tool_call_item_id(target.req_id, idx, tool.kind);
                        let call_id = target.tool_call_id(*index);
                        let namespace = non_empty_namespace(tool.namespace.as_deref());
                        let added_item = build_tool_call_item(
                            &item_id,
                            &call_id,
                            tool.kind,
                            &tool.name,
                            namespace,
                            "",
                            "in_progress",
                        );
                        let seq = self.next_seq();
                        write_sse_event(
                            &mut buf,
                            "response.output_item.added",
                            &json!({
                                "type": "response.output_item.added",
                                "sequence_number": seq,
                                "output_index": idx,
                                "item": added_item
                            }),
                        );
                        let (event, delta) = match payload {
                            ToolPayload::Function(args) => {
                                ("response.function_call_arguments.delta", args)
                            }
                            ToolPayload::Custom(input) => {
                                ("response.custom_tool_call_input.delta", input)
                            }
                        };
                        if !delta.is_empty() {
                            Delta {
                                r#type: event,
                                sequence_number: self.next_seq(),
                                item_id: &item_id,
                                output_index: idx,
                                delta,
                                summary_index: None,
                                content_index: None,
                                logprobs: None,
                            }
                            .write(&mut buf);
                        }
                        match payload {
                            ToolPayload::Function(args) => {
                                let seq = self.next_seq();
                                write_sse_event(
                                    &mut buf,
                                    "response.function_call_arguments.done",
                                    &json!({
                                        "type": "response.function_call_arguments.done",
                                        "sequence_number": seq,
                                        "item_id": item_id,
                                        "output_index": idx,
                                        "name": tool.name,
                                        "arguments": args
                                    }),
                                );
                            }
                            ToolPayload::Custom(input) => {
                                let seq = self.next_seq();
                                write_sse_event(
                                    &mut buf,
                                    "response.custom_tool_call_input.done",
                                    &json!({
                                        "type": "response.custom_tool_call_input.done",
                                        "sequence_number": seq,
                                        "item_id": item_id,
                                        "output_index": idx,
                                        "input": input
                                    }),
                                );
                            }
                        }
                        let item = tool_call_item(target, idx, *index, tool, payload, "completed");
                        self.complete_item(&mut buf, idx, item);
                    }
                }
                if !buf.is_empty() {
                    emit(buf, false);
                }
                None
            }
            StreamEvent::Logprobs(entries) => {
                if entries.is_empty() {
                    return None;
                }
                self.ensure_started(target, created, &mut buf);
                if matches!(self.open_item, Some(OpenItem::ToolCall { .. })) {
                    return Some(crate::types::invalid_tool_sequence());
                }
                let need_new = !matches!(self.open_item, Some(OpenItem::Message { .. }));
                if need_new {
                    self.open_message_item(target, &mut buf);
                }
                let sequence_number = self.next_seq();
                if let Some(OpenItem::Message {
                    output_index,
                    item_id,
                    logprobs: acc_lps,
                    ..
                }) = self.open_item.as_mut()
                {
                    acc_lps.extend_from_slice(entries);
                    Delta {
                        r#type: "response.output_text.delta",
                        sequence_number,
                        item_id,
                        output_index: *output_index,
                        delta: "",
                        summary_index: None,
                        content_index: Some(0),
                        logprobs: Some(Logprobs(entries)),
                    }
                    .write(&mut buf);
                }
                if !buf.is_empty() {
                    emit(buf, false);
                }
                None
            }
            StreamEvent::Usage(u) => {
                self.last_usage = *u;
                None
            }
            StreamEvent::StopSequence(_) => None,
            StreamEvent::Finish(reason) => {
                self.ensure_started(target, created, &mut buf);
                let details = incomplete_details(*reason);
                let item_status = if details.is_some() {
                    "incomplete"
                } else {
                    "completed"
                };
                self.close_item(item_status, &mut buf);
                let (event_name, status) = if details.is_some() {
                    ("response.incomplete", "incomplete")
                } else {
                    ("response.completed", "completed")
                };
                let mut resp = serde_json::Map::new();
                resp.insert("id".into(), json!(target.completion_id()));
                resp.insert("object".into(), json!("response"));
                resp.insert("created_at".into(), json!(created));
                resp.insert("status".into(), json!(status));
                resp.insert("error".into(), Value::Null);
                resp.insert("incomplete_details".into(), details.unwrap_or(Value::Null));
                resp.insert("model".into(), json!(target.model));
                resp.insert(
                    "output".into(),
                    Value::Array(std::mem::take(&mut self.completed_items)),
                );
                resp.insert("usage".into(), target.responses_usage_json(self.last_usage));
                write_sse_event(
                    &mut buf,
                    event_name,
                    &TerminalEvent {
                        r#type: event_name,
                        sequence_number: self.next_seq(),
                        response: &Value::Object(resp),
                    },
                );
                emit(buf, true);
                None
            }
            StreamEvent::Error(err) => Some(output_error_to_api(err)),
        }
    }

    pub fn fail_after_start(
        &mut self,
        target: &ResponseTarget,
        created: u64,
        err: &ApiError,
    ) -> Vec<u8> {
        let mut buf = Vec::with_capacity(256);
        self.close_item("incomplete", &mut buf);
        let mut response = json!({
            "id": target.completion_id(),
            "object": "response",
            "created_at": created,
            "status": "failed",
            "error": { "code": err.code, "message": err.message },
            "incomplete_details": Value::Null,
            "model": target.model,
            "usage": target.responses_usage_json(self.last_usage)
        });
        response["output"] = Value::Array(std::mem::take(&mut self.completed_items));
        write_sse_event(
            &mut buf,
            "response.failed",
            &TerminalEvent {
                r#type: "response.failed",
                sequence_number: self.next_seq(),
                response: &response,
            },
        );
        buf
    }
}

fn tool_call_item(
    target: &ResponseTarget,
    output_index: usize,
    call_index: usize,
    tool: &ToolIdentity,
    payload: &ToolPayload,
    status: &str,
) -> Value {
    let (kind, body) = match payload {
        ToolPayload::Function(args) => (ToolType::Function, args.as_str()),
        ToolPayload::Custom(input) => (ToolType::Custom, input.as_str()),
    };
    let item_id = tool_call_item_id(target.req_id, output_index, kind);
    let call_id = target.tool_call_id(call_index);
    build_tool_call_item(
        &item_id,
        &call_id,
        kind,
        &tool.name,
        tool.namespace.as_deref(),
        body,
        status,
    )
}

/// Builds a complete non-streaming OpenAI Responses JSON response body.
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
        &[],
        reason,
        completion_usage,
    )
}

pub(crate) fn encode_buffered(
    target: &ResponseTarget,
    created: u64,
    events: impl IntoIterator<Item = OutputEvent>,
    logprobs: &[TokenLogprobInfo],
    message_starts: &[usize],
    reason: FinishReason,
    completion_usage: Usage,
) -> Vec<u8> {
    enum OrderedItem {
        Reasoning {
            text: String,
            incomplete: bool,
        },
        Message {
            text: String,
            incomplete: bool,
        },
        ToolCall {
            index: usize,
            tool: ToolIdentity,
            payload: ToolPayload,
            incomplete: bool,
        },
    }

    let assembled = assemble_for_finish(events, reason);
    let mut ordered: Vec<OrderedItem> = Vec::new();
    let mut message_count = 0usize;
    for block in assembled {
        match block.event {
            OutputEvent::Reasoning(t) => {
                if target.exclude_reasoning() || t.is_empty() {
                    continue;
                }
                if let Some(OrderedItem::Reasoning { text, incomplete }) = ordered.last_mut() {
                    text.push_str(&t);
                    *incomplete |= block.incomplete;
                } else {
                    ordered.push(OrderedItem::Reasoning {
                        text: t,
                        incomplete: block.incomplete,
                    });
                }
            }
            OutputEvent::Content(t) => {
                if t.is_empty() {
                    continue;
                }
                if let Some(OrderedItem::Message { text, incomplete }) = ordered.last_mut() {
                    text.push_str(&t);
                    *incomplete |= block.incomplete;
                } else {
                    message_count += 1;
                    ordered.push(OrderedItem::Message {
                        text: t,
                        incomplete: block.incomplete,
                    });
                }
            }
            OutputEvent::ToolCall {
                index,
                tool,
                payload,
            } => {
                ordered.push(OrderedItem::ToolCall {
                    index,
                    tool,
                    payload,
                    incomplete: block.incomplete,
                });
            }
            _ => {}
        }
    }

    let details = incomplete_details(reason);
    if message_count == 0 && !logprobs.is_empty() {
        message_count = 1;
        ordered.push(OrderedItem::Message {
            text: String::new(),
            incomplete: details.is_some(),
        });
    }

    let mut items = Vec::with_capacity(ordered.len());
    let mut lp_cursor = 0usize;
    let mut seen_messages = 0usize;
    for item in ordered {
        let output_index = items.len();
        match item {
            OrderedItem::Reasoning { text, incomplete } => {
                items.push(json!({
                    "id": reasoning_item_id(target.req_id, output_index),
                    "type": "reasoning",
                    "status": if incomplete { "incomplete" } else { "completed" },
                    "summary": [{ "type": "summary_text", "text": text }]
                }));
            }
            OrderedItem::Message { text, incomplete } => {
                seen_messages += 1;
                // A token's lossy display string may span more bytes than the
                // token itself. Use exact event boundaries when available.
                let slice = if message_starts.len() == message_count
                    && message_starts.first() == Some(&0)
                {
                    let end = message_starts
                        .get(seen_messages)
                        .copied()
                        .unwrap_or(logprobs.len());
                    &logprobs[message_starts[seen_messages - 1]..end]
                } else if lp_cursor < logprobs.len() {
                    if seen_messages == message_count {
                        let s = &logprobs[lp_cursor..];
                        lp_cursor = logprobs.len();
                        s
                    } else {
                        let start = lp_cursor;
                        let mut acc_bytes = 0usize;
                        while lp_cursor < logprobs.len() && acc_bytes < text.len() {
                            let entry = &logprobs[lp_cursor];
                            acc_bytes += if entry.bytes.is_empty() {
                                entry.token.len()
                            } else {
                                entry.bytes.len()
                            };
                            lp_cursor += 1;
                        }
                        &logprobs[start..lp_cursor]
                    }
                } else {
                    &[]
                };
                let mut content_part = serde_json::Map::new();
                content_part.insert("type".into(), json!("output_text"));
                content_part.insert("text".into(), Value::String(text));
                content_part.insert("annotations".into(), json!([]));
                if !slice.is_empty() {
                    content_part.insert("logprobs".into(), json!(Logprobs(slice)));
                }
                items.push(message_item(
                    &message_item_id(target.req_id, output_index),
                    if incomplete {
                        "incomplete"
                    } else {
                        "completed"
                    },
                    Value::Object(content_part),
                ));
            }
            OrderedItem::ToolCall {
                index,
                tool,
                payload,
                incomplete,
            } => {
                let status = if incomplete {
                    "incomplete"
                } else {
                    "completed"
                };
                items.push(tool_call_item(
                    target,
                    output_index,
                    index,
                    &tool,
                    &payload,
                    status,
                ));
            }
        }
    }

    let status = if details.is_some() {
        "incomplete"
    } else {
        "completed"
    };
    let mut body = serde_json::Map::new();
    body.insert("id".into(), json!(target.completion_id()));
    body.insert("object".into(), json!("response"));
    body.insert("created_at".into(), json!(created));
    body.insert("status".into(), json!(status));
    body.insert("error".into(), Value::Null);
    body.insert("incomplete_details".into(), details.unwrap_or(Value::Null));
    body.insert("model".into(), json!(target.model));
    body.insert("output".into(), Value::Array(items));
    body.insert(
        "usage".into(),
        target.responses_usage_json(completion_usage),
    );
    serde_json::to_vec(&Value::Object(body)).unwrap_or_default()
}
