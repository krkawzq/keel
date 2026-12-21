use crate::ToolTable;
use crate::dialogue::{self, Dialogue, Target};
use crate::input::{Input, Object};
use crate::parts::{assistant_thought, blocks, push_part};
use crate::tools;
use crate::{Envelope, Message, Part, PartKind, Request, Role, ToolCallKind, ToolType};

pub(crate) fn convert(
    body: &Object,
    names: &ToolTable<'_>,
    envelope: &mut Envelope,
    request: &mut Request,
) -> Result<(), crate::Error> {
    request.max_completion_tokens = body
        .int("max_completion_tokens")
        .or_else(|| body.int("max_tokens"))
        .or_else(|| body.int("max_output_tokens"));
    request.top_k = body.int("top_k");
    request.min_p = body.float("min_p");
    request.frequency_penalty = body.float("frequency_penalty");
    request.presence_penalty = body.float("presence_penalty");
    request.repetition_penalty = body.float("repetition_penalty");
    request.logit_bias = body.object("logit_bias").map(|bias| {
        bias.iter()
            .filter_map(|(key, value)| Some((key.to_owned(), value.float()?)))
            .collect()
    });
    request.seed = body.int("seed");
    request.n = body.int("n");
    request.stop = body.stop("stop");
    request.logprobs = body.boolean("logprobs");
    request.top_logprobs = body.int("top_logprobs");
    request.response_format = body
        .object("response_format")
        .and_then(tools::response_format);
    request.verbosity = body.text("verbosity");
    request.modalities = body.strings("modalities");
    request.audio = body.object("audio").map(Object::owned);
    request.prediction = body.object("prediction").map(Object::owned);
    request.reasoning_effort = body.effort("reasoning_effort");
    request.thinking = body.object("thinking").and_then(crate::thinking);
    request.thinking_token_budget = body.int("thinking_token_budget");
    if let Some(reasoning) = body.object("reasoning") {
        request.reasoning_effort = request
            .reasoning_effort
            .take()
            .or_else(|| reasoning.effort("effort"));
        request.thinking_token_budget = request
            .thinking_token_budget
            .or_else(|| reasoning.int("max_tokens"));
        if request.thinking.is_none() && reasoning.boolean("enabled") == Some(false) {
            request.thinking = Some(crate::thinking_flag(false));
        }
        envelope.reasoning_exclude = reasoning.boolean("exclude");
    }
    request.parallel_tool_calls = body.boolean("parallel_tool_calls");
    request.stream_options = crate::stream_options(body);
    request.prompt_cache_key = body.text("prompt_cache_key");
    request.prompt_cache_retention = body.text("prompt_cache_retention");
    request.cache_control = body.object("cache_control").map(Object::owned);
    request.store = body.boolean("store");
    request.metadata = body.object("metadata").map(Object::owned);
    request.service_tier = body.text("service_tier");
    request.user = body.text("user").or_else(|| body.text("user_id"));
    request.safety_identifier = body.text("safety_identifier");

    if request.tool_choice.is_none() {
        request.tool_choice = body
            .get("function_call")
            .and_then(|value| tools::tool_choice(value, names, &Default::default()));
    }

    let mut dialogue = Dialogue::default();
    for spec in body.array("messages").iter().filter_map(Input::as_object) {
        if spec.string("role") == Some("function") {
            dialogue.result(
                dialogue::result(spec, "tool_call_id", "content"),
                Target::NamedFunction(tools::resolve_call_name(
                    names,
                    ToolType::Function,
                    None,
                    spec.string("name").unwrap_or_default(),
                )),
            );
            continue;
        }
        match dialogue::role(spec) {
            Role::Tool => dialogue.result(
                dialogue::result(spec, "tool_call_id", "content"),
                Target::Any,
            ),
            Role::User => dialogue.user(spec, |_| {})?,
            role => {
                let message = if role == Role::Assistant {
                    assistant(spec, names)
                } else {
                    dialogue::message(spec, role)
                };
                if let Some(message) = dialogue::keep_message(message, spec.get("content")) {
                    dialogue.push(message);
                }
            }
        }
    }
    request.messages = dialogue.finish();
    Ok(())
}

pub(crate) fn assistant(spec: &Object, names: &ToolTable<'_>) -> Message {
    let mut message = Message::new(Role::Assistant, Vec::new());
    message.name = spec.text("name");
    message.cache_control = spec.object("cache_control").map(Object::owned);
    let canonical = spec.string("reasoning_content");
    let explicit = canonical
        .filter(|text| !text.is_empty())
        .or_else(|| spec.string("reasoning"))
        .or(canonical);
    let encrypted = spec.strings("reasoning_encrypted");
    let take_encrypted_details = encrypted.is_none();
    message.reasoning_encrypted = encrypted.unwrap_or_default();
    message
        .tool_calls
        .extend(spec.array("tool_calls").iter().filter_map(|value| {
            let call = value.as_object()?;
            Some(dialogue::call(tools::chat_call(call, names)?, call, "id"))
        }));
    let modern_ids: std::collections::HashSet<_> = message
        .tool_calls
        .iter()
        .filter(|call| !call.id.is_empty())
        .map(|call| call.id.clone())
        .collect();
    for value in blocks(spec.get("content")) {
        if let Some(block) = value.as_object() {
            if assistant_thought(block, &mut message) {
                continue;
            }
            if let Some(call) = tools::block_call(block, names) {
                if !modern_ids.contains(&call.id) {
                    message.tool_calls.push(call);
                }
                continue;
            }
        }
        push_part(&mut message.content, value);
    }
    if let Some(text) = explicit.filter(|text| !text.is_empty()) {
        message.reasoning_content = Some(text.to_owned());
    }
    let take_text_details = message.reasoning_content.is_none();
    for detail in spec
        .array("reasoning_details")
        .iter()
        .filter_map(Input::as_object)
    {
        match detail.string("type") {
            Some("reasoning.text" | "text") if take_text_details => {
                if let Some(text) = detail.string("text") {
                    message.append_reasoning(text);
                }
            }
            Some("reasoning.encrypted" | "encrypted") if take_encrypted_details => {
                message.reasoning_encrypted.extend(detail.text("data"));
            }
            _ => {}
        }
    }
    message
        .reasoning_encrypted
        .retain(|value| !value.is_empty());
    if message.reasoning_content.is_none() && explicit.is_some() {
        message.reasoning_content = Some(String::new());
    }
    if let Some(refusal) = spec.text("refusal") {
        message.content.push(Part {
            kind: PartKind::Refusal { refusal },
            cache_control: None,
        });
    }
    if let Some(call) = spec.object("function_call")
        && let Some(kind) = tools::function_call(call, "arguments")
    {
        let kind = tools::resolve_call(kind, call, call, names);
        if !has_function(&message.tool_calls, &kind) {
            message.tool_calls.push(crate::ToolCall {
                id: String::new(),
                kind,
            });
        }
    }
    message
}

fn has_function(calls: &[crate::ToolCall], legacy: &ToolCallKind) -> bool {
    let ToolCallKind::Function { function: legacy } = legacy else {
        return false;
    };
    let mut parsed = None;
    calls.iter().any(|call| {
        let ToolCallKind::Function { function } = &call.kind else {
            return false;
        };
        if function.name != legacy.name {
            return false;
        }
        if function.arguments == legacy.arguments {
            return true;
        }
        let expected = parsed.get_or_insert_with(|| {
            serde_json::from_str::<serde_json::Value>(&legacy.arguments).ok()
        });
        expected.as_ref().is_some_and(|expected| {
            serde_json::from_str::<serde_json::Value>(&function.arguments)
                .is_ok_and(|value| &value == expected)
        })
    })
}
