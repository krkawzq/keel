use crate::ToolTable;
use crate::dialogue::{self, Dialogue, Target};
use crate::input::{Input, Object};
use crate::parts::{blocks, content};
use crate::tools;
use crate::{Envelope, Message, Request, Role};

pub(crate) fn convert(
    body: &Object,
    names: &ToolTable<'_>,
    envelope: &mut Envelope,
    request: &mut Request,
) -> Result<(), crate::Error> {
    request.max_completion_tokens = body
        .int("max_output_tokens")
        .or_else(|| body.int("max_completion_tokens"))
        .or_else(|| body.int("max_tokens"));
    request.parallel_tool_calls = body.boolean("parallel_tool_calls");
    request.stream_options = crate::stream_options(body);
    request.metadata = body.object("metadata").map(Object::owned);
    request.service_tier = body.text("service_tier");
    request.user = body.text("user");
    request.safety_identifier = body.text("safety_identifier");
    request.prompt_cache_key = body.text("prompt_cache_key");
    request.prompt_cache_retention = body.text("prompt_cache_retention");
    if let Some(reasoning) = body.object("reasoning") {
        request.reasoning_effort = reasoning.effort("effort");
        envelope.reasoning_summary = reasoning
            .text("summary")
            .or_else(|| reasoning.text("generate_summary"));
    }
    if let Some(text) = body.object("text") {
        request.response_format = text.object("format").and_then(tools::response_format);
        request.verbosity = text.text("verbosity");
    }
    envelope.include = body.strings("include");
    request.top_logprobs = body.int("top_logprobs");
    if request.top_logprobs.is_some_and(|n| n > 0)
        || envelope.include.as_ref().is_some_and(|include| {
            include
                .iter()
                .any(|item| item == "message.output_text.logprobs")
        })
    {
        request.logprobs = Some(true);
    }
    let mut dialogue = Dialogue::default();
    let instructions = content(body.get("instructions"));
    if !instructions.iter().all(crate::Part::is_empty_text) {
        dialogue.push(Message::new(Role::System, instructions));
    }
    if let Some(value @ Input::String(_)) = body.get("input") {
        dialogue.push(Message::new(Role::User, content(Some(value))));
    } else {
        let mut assistant = None;
        for entry in blocks(body.get("input")) {
            if let Input::String(_) = entry {
                flush(&mut dialogue, &mut assistant);
                dialogue.push(Message::new(Role::User, content(Some(entry))));
                continue;
            }
            let Some(item) = entry.as_object() else {
                continue;
            };
            match item.string("type") {
                Some("message") => push_message(&mut dialogue, &mut assistant, item, names)?,
                None if item.string("role").is_some() => {
                    push_message(&mut dialogue, &mut assistant, item, names)?
                }
                Some("reasoning") => add_reasoning(&mut dialogue, &mut assistant, item),
                Some("function_call" | "custom_tool_call") => add_call(&mut assistant, item, names),
                Some("function_call_output" | "custom_tool_call_output") => {
                    let result = dialogue::result(item, "call_id", "output");
                    flush(&mut dialogue, &mut assistant);
                    let target = if item.string("type") == Some("function_call_output") {
                        Target::Function
                    } else {
                        Target::Custom
                    };
                    dialogue.result(result, target);
                }
                _ => {}
            }
        }
        flush(&mut dialogue, &mut assistant);
    }
    request.messages = dialogue.finish();
    Ok(())
}

fn flush(dialogue: &mut Dialogue, assistant: &mut Option<Message>) {
    if let Some(message) = assistant.take() {
        dialogue.push(message);
    }
}

fn turn(assistant: &mut Option<Message>) -> &mut Message {
    assistant.get_or_insert_with(|| Message::new(Role::Assistant, Vec::new()))
}

fn push_message(
    dialogue: &mut Dialogue,
    assistant: &mut Option<Message>,
    item: &Object,
    names: &ToolTable<'_>,
) -> Result<(), crate::Error> {
    match dialogue::role(item) {
        Role::Assistant => {
            let Some(next) =
                dialogue::keep_message(crate::chat::assistant(item, names), item.get("content"))
            else {
                return Ok(());
            };
            if assistant.as_ref().is_some_and(Message::has_body)
                && (next
                    .reasoning_content
                    .as_deref()
                    .is_some_and(|text| !text.is_empty())
                    || !next.reasoning_encrypted.is_empty())
            {
                flush(dialogue, assistant);
            }
            let current = turn(assistant);
            current.content.extend(next.content);
            current.tool_calls.extend(next.tool_calls);
            if let Some(text) = next.reasoning_content.as_deref() {
                current.append_reasoning(text);
            }
            current.reasoning_encrypted.extend(next.reasoning_encrypted);
            current.name = current.name.take().or(next.name);
            current.cache_control = next.cache_control.or(current.cache_control.take());
        }
        Role::Tool => {
            flush(dialogue, assistant);
            dialogue.result(
                dialogue::result(item, "tool_call_id", "content"),
                Target::Any,
            );
        }
        Role::User => dialogue.user(item, |dialogue| flush(dialogue, assistant))?,
        role => {
            if let Some(message) =
                dialogue::keep_message(dialogue::message(item, role), item.get("content"))
            {
                flush(dialogue, assistant);
                dialogue.push(message);
            }
        }
    }
    Ok(())
}

fn add_reasoning(dialogue: &mut Dialogue, assistant: &mut Option<Message>, item: &Object) {
    let mut texts: Vec<&str> = item
        .array("content")
        .iter()
        .filter_map(|value| {
            let block = value.as_object()?;
            (block.string("type") == Some("reasoning_text"))
                .then(|| block.string("text"))
                .flatten()
                .filter(|text| !text.is_empty())
        })
        .collect();
    // Fall back to `summary_text` blocks when raw `reasoning_text` content is absent
    // so multi-turn `/v1/responses` conversations preserve reasoning emitted as summary.
    if texts.is_empty() {
        texts.extend(item.array("summary").iter().filter_map(|value| {
            let block = value.as_object()?;
            (block.string("type") == Some("summary_text"))
                .then(|| block.string("text"))
                .flatten()
                .filter(|text| !text.is_empty())
        }));
    }
    let encrypted = item
        .text("encrypted_content")
        .filter(|data| !data.is_empty());
    if texts.is_empty() && encrypted.is_none() {
        return;
    }
    if assistant.as_ref().is_some_and(Message::has_body) {
        flush(dialogue, assistant);
    }
    let current = turn(assistant);
    for text in texts {
        current.append_reasoning(text);
    }
    current.reasoning_encrypted.extend(encrypted);
}

fn add_call(assistant: &mut Option<Message>, item: &Object, names: &ToolTable<'_>) {
    let kind = match item.string("type") {
        Some("custom_tool_call") => tools::custom_call(item),
        _ => tools::function_call(item, "arguments"),
    };
    if let Some(kind) = kind {
        let kind = tools::resolve_call(kind, item, item, names);
        turn(assistant)
            .tool_calls
            .push(dialogue::call(kind, item, "call_id"));
    }
}
