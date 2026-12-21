use crate::ToolTable;
use crate::dialogue::{self, Dialogue, Target};
use crate::input::{Input, Object};
use crate::parts::{assistant_thought, blocks, content, push_part};
use crate::tools;
use crate::{Envelope, Message, Part, PartKind, Request, ResponseFormat, Role};

pub(crate) fn convert(
    body: &Object,
    names: &ToolTable<'_>,
    headers: &[(&str, &str)],
    envelope: &mut Envelope,
    request: &mut Request,
) -> Result<(), crate::Error> {
    for &(name, value) in headers {
        if name.eq_ignore_ascii_case("anthropic-version") {
            envelope.anthropic_version = Some(value.to_owned());
        } else if name.eq_ignore_ascii_case("anthropic-beta") {
            let beta = envelope.anthropic_beta.get_or_insert_with(String::new);
            if !beta.is_empty() {
                beta.push(',');
            }
            beta.push_str(value);
        }
    }

    request.max_completion_tokens = body
        .int("max_tokens")
        .or_else(|| body.int("max_completion_tokens"))
        .or_else(|| body.int("max_output_tokens"));
    request.stop = body.stop("stop_sequences");
    request.top_k = body.int("top_k");
    request.cache_control = body.object("cache_control").map(Object::owned);
    request.user = body
        .object("metadata")
        .and_then(|metadata| metadata.text("user_id"));
    if let Some(thinking) = body.object("thinking") {
        request.thinking = crate::thinking(thinking);
        request.thinking_token_budget = thinking.int("budget_tokens");
        envelope.thinking_display = thinking.text("display");
    }
    if let Some(config) = body.object("output_config") {
        request.reasoning_effort = config.effort("effort");
        request.response_format = config.object("format").and_then(output_format);
    }
    if request.reasoning_effort.is_none() {
        request.reasoning_effort = body.effort("reasoning_effort");
    }
    if request.response_format.is_none() {
        request.response_format = body.object("output_format").and_then(output_format);
    }
    if let Some(choice) = body.object("tool_choice")
        && (request.tool_choice.is_some() || choice.get("type").is_none())
        && choice.boolean("disable_parallel_tool_use") == Some(true)
    {
        request.parallel_tool_calls = Some(false);
    }

    let mut dialogue = Dialogue::default();
    let mut system_content = content(body.get("system"));
    remove_attribution(&mut system_content);
    if !system_content.iter().all(Part::is_empty_text) {
        dialogue.push(Message::new(Role::System, system_content));
    }
    for spec in body.array("messages").iter().filter_map(Input::as_object) {
        match dialogue::role(spec) {
            Role::Assistant => {
                if let Some(message) =
                    dialogue::keep_message(assistant(spec, names), spec.get("content"))
                {
                    dialogue.push(message);
                }
            }
            Role::User => dialogue.user(spec, |_| {})?,
            Role::Tool => dialogue.result(
                dialogue::result(spec, "tool_call_id", "content"),
                Target::Function,
            ),
            role => {
                let mut message = dialogue::message(spec, role);
                if role == Role::System {
                    remove_attribution(&mut message.content);
                }
                if let Some(message) = dialogue::keep_message(message, spec.get("content")) {
                    dialogue.push(message);
                }
            }
        }
    }
    request.messages = dialogue.finish();
    Ok(())
}

fn output_format(spec: &Object) -> Option<ResponseFormat> {
    match tools::response_format(spec) {
        schema @ Some(ResponseFormat::JsonSchema { .. }) => schema,
        _ => None,
    }
}

fn assistant(spec: &Object, names: &ToolTable<'_>) -> Message {
    let mut message = Message::new(Role::Assistant, Vec::new());
    message.name = spec.text("name");
    message.cache_control = spec.object("cache_control").map(Object::owned);
    for value in blocks(spec.get("content")) {
        match value.as_object() {
            Some(block) if assistant_thought(block, &mut message) => {}
            Some(block) if block.string("type") == Some("tool_use") => {
                message.tool_calls.extend(tools::block_call(block, names));
            }
            _ => push_part(&mut message.content, value),
        }
    }
    message
}

fn remove_attribution(parts: &mut Vec<Part>) {
    parts.retain(|part| {
        !matches!(&part.kind, PartKind::Text { text } if text.starts_with("x-anthropic-billing-header"))
    });
}
