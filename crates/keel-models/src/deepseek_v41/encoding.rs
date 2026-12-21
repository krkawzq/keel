use std::{borrow::Cow, collections::HashMap, fmt::Write};

use keel_render::{
    ChunkClass, LiteralSet, PromptBuilder, RenderError, Rendered,
    pyjson::{PyJson, PyMap, PyValue},
};

use super::tokens::{ASSISTANT, BOS, END_THINK, EOS, REMINDER, SYSTEM, TASKS, THINK, USER};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    System,
    User,
    Assistant,
    Tool,
    #[allow(
        dead_code,
        reason = "the checkpoint encoder also accepts reminder messages"
    )]
    Reminder,
}

pub(super) enum Block<'a> {
    Text(&'a str),
    Image(usize),
    ToolResult {
        id: &'a str,
        content: Vec<Block<'a>>,
    },
    #[allow(
        dead_code,
        reason = "the checkpoint encoder also accepts arbitrary content blocks"
    )]
    Unsupported(&'a str),
}

pub(super) struct Call<'a> {
    pub id: &'a str,
    pub name: Cow<'a, str>,
    pub arguments: PyMap,
}

pub(super) struct Message<'a> {
    pub role: Role,
    pub content: Vec<Block<'a>>,
    pub reasoning: &'a str,
    pub calls: Vec<Call<'a>>,
    pub tools: Vec<PyValue>,
    pub format: Option<PyValue>,
    pub result_id: &'a str,
    pub task: Option<&'a str>,
    pub wo_eos: bool,
    pub continue_reasoning: bool,
}

impl<'a> Message<'a> {
    pub fn new(role: Role, content: Vec<Block<'a>>) -> Self {
        Self {
            role,
            content,
            reasoning: "",
            calls: Vec::new(),
            tools: Vec::new(),
            format: None,
            result_id: "",
            task: None,
            wo_eos: false,
            continue_reasoning: false,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Options {
    pub thinking: bool,
    pub effort: u8,
    pub drop_thinking: bool,
    pub prefill_tool_calls: Option<&'static str>,
}

pub(super) struct Encoded {
    pub prompt: Rendered,
    pub starts_in_reasoning: bool,
    pub starts_in_tool_calls: bool,
}

pub(super) fn encode(
    literals: &LiteralSet,
    assistant_literals: &LiteralSet,
    context: Vec<Message<'_>>,
    messages: Vec<Message<'_>>,
    options: Options,
) -> Result<Encoded, RenderError> {
    let mut messages_before = merge(context);
    let first = messages_before.len();
    messages_before.extend(merge(messages));
    let messages = messages_before;
    let drop = options.drop_thinking && !messages.iter().any(|m| !m.tools.is_empty());
    let last_user = messages
        .iter()
        .enumerate()
        .rfind(|&(index, msg)| {
            (msg.role == Role::User || (msg.role == Role::System && index > 0))
                && (msg.content.is_empty()
                    || msg
                        .content
                        .iter()
                        .any(|part| matches!(part, Block::Text(_) | Block::Image(_))))
        })
        .map(|(index, _)| index);
    let last_body = messages
        .iter()
        .rposition(|msg| msg.role != Role::Reminder || msg.task.is_some());
    let budget = messages[first..]
        .iter()
        .map(|msg| content_len(&msg.content) + msg.reasoning.len())
        .sum();
    let mut prompt = PromptBuilder::with_capacity(literals, budget);
    if first == 0 {
        prompt.cut(ChunkClass::Shared);
        prompt.markup(BOS);
    }
    let mut has_header = false;
    let mut terminal_header = false;
    let mut order = HashMap::new();
    let mut in_reasoning = false;
    for (index, msg) in messages.iter().enumerate() {
        if index >= first {
            if index == 0 && (options.thinking || msg.role == Role::System) {
                prompt.markup(SYSTEM);
            }
            if index == 0 && options.thinking {
                write!(prompt, "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n", options.effort)
                    .expect("in-memory prompt write");
            }
            if !has_header && !terminal_header && (index != 0 || msg.role != Role::System) {
                prompt.cut(ChunkClass::Session);
            }
            has_header = false;
            match msg.role {
                Role::System => {
                    if index > 0 {
                        prompt.markup(SYSTEM);
                    }
                    render_content(&mut prompt, &msg.content, false);
                    render_tools(&mut prompt, &msg.tools);
                    if let Some(format) = msg.format.as_ref().filter(|v| truthy(v)) {
                        prompt.markup("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                        prompt.json(format, &PyJson::DEFAULT);
                    }
                }
                Role::User => {
                    render_user(&mut prompt, &msg.content, &order);
                }
                Role::Assistant => {
                    let after_task = index
                        .checked_sub(1)
                        .is_some_and(|i| messages[i].task.is_some());
                    if options.thinking
                        && !after_task
                        && (!drop || last_user.is_none_or(|i| index > i))
                    {
                        prompt.with_literals(assistant_literals, |prompt| {
                            prompt.text(msg.reasoning);
                        });
                        if !msg.continue_reasoning || !in_reasoning {
                            prompt.markup(END_THINK);
                            in_reasoning = false;
                        }
                    }
                    prompt.with_literals(assistant_literals, |prompt| {
                        render_content(prompt, &msg.content, false);
                    });
                    render_calls(&mut prompt, &msg.calls, assistant_literals);
                    if !msg.wo_eos {
                        prompt.markup(EOS);
                        in_reasoning = false;
                    }
                }
                Role::Reminder => {
                    prompt.markup(REMINDER);
                    render_content(&mut prompt, &msg.content, false);
                }
                Role::Tool => unreachable!("tool messages are merged before encoding"),
            }
            let next = messages.get(index + 1);
            let opens_turn = msg.role == Role::User || (msg.role == Role::System && index > 0);
            if (opens_turn || msg.task.is_some())
                && next.is_none_or(|msg| matches!(msg.role, Role::Assistant | Role::Reminder))
            {
                // Attach the head to the message it opens. A trailing reminder
                // can extend the generation prompt without closing that turn.
                terminal_header = next.is_none() || last_body == Some(index);
                prompt.cut(if terminal_header {
                    ChunkClass::Volatile
                } else {
                    ChunkClass::Session
                });
                has_header = true;
                if let Some(task) = msg.task {
                    let token = TASKS
                        .iter()
                        .find_map(|&(name, token)| (name == task).then_some(token))
                        .ok_or_else(|| {
                            RenderError::new(
                                "invalid_task",
                                Some(format!("messages[{index}].task")),
                                "unknown DeepSeek task",
                            )
                        })?;
                    if task == "action" {
                        header(&mut prompt, options.thinking);
                    }
                    prompt.markup(token);
                    in_reasoning = task == "action" && options.thinking;
                } else {
                    in_reasoning =
                        options.thinking && (!drop || last_user.is_none_or(|i| index >= i));
                    header(&mut prompt, in_reasoning);
                }
            }
        }
        if msg.role == Role::Assistant && !msg.calls.is_empty() {
            order.clear();
            for (i, call) in msg
                .calls
                .iter()
                .enumerate()
                .filter(|(_, call)| !call.id.is_empty())
            {
                order.insert(call.id, i);
            }
        }
    }
    // Leave the invocation to the grammar even for a single forced name.
    let wrapper = options.prefill_tool_calls.filter(|_| !in_reasoning);
    if let Some(wrapper) = wrapper {
        prompt.markup(wrapper);
    }
    Ok(Encoded {
        prompt: prompt.finish(),
        starts_in_reasoning: in_reasoning,
        starts_in_tool_calls: wrapper.is_some(),
    })
}

fn header(prompt: &mut PromptBuilder<'_>, thinking: bool) {
    prompt.markup(ASSISTANT);
    prompt.markup(if thinking { THINK } else { END_THINK });
}

fn content_len(blocks: &[Block<'_>]) -> usize {
    blocks
        .iter()
        .map(|block| match block {
            Block::Text(text) => text.len(),
            Block::ToolResult { content, .. } => content_len(content),
            Block::Image(_) | Block::Unsupported(_) => 0,
        })
        .sum()
}

fn truthy(value: &PyValue) -> bool {
    match value {
        PyValue::Null => false,
        PyValue::Bool(value) => *value,
        PyValue::Int(value) => value.as_str() != "0",
        PyValue::Float(value) => *value != 0.0,
        PyValue::Str(value) => !value.is_empty(),
        PyValue::Array(values) => !values.is_empty(),
        PyValue::Object(fields) => !fields.is_empty(),
    }
}

fn merge<'a>(messages: Vec<Message<'a>>) -> Vec<Message<'a>> {
    let mut merged: Vec<Message<'a>> = Vec::with_capacity(messages.len());
    for mut msg in messages {
        let last = merged.last_mut().filter(|msg| msg.role == Role::User);
        if msg.role == Role::Tool {
            let result = Block::ToolResult {
                id: msg.result_id,
                content: msg.content,
            };
            if let Some(last) = last {
                last.content.push(result);
            } else {
                merged.push(Message::new(Role::User, vec![result]));
            }
        } else if msg.role == Role::User
            && let Some(last) = last.filter(|last| last.task.is_none())
        {
            last.content.append(&mut msg.content);
        } else {
            merged.push(msg);
        }
    }
    merged
}

fn render_content(prompt: &mut PromptBuilder<'_>, content: &[Block<'_>], user: bool) {
    let parts = content
        .iter()
        .filter(|part| user || matches!(part, Block::Text(_) | Block::Image(_)));
    for (index, part) in parts.enumerate() {
        if index > 0 {
            prompt.markup("\n\n");
        }
        render_block(prompt, part);
    }
}

fn render_block(prompt: &mut PromptBuilder<'_>, part: &Block<'_>) {
    match part {
        Block::Text(text) => prompt.text(text),
        Block::Image(index) => prompt.media(*index),
        Block::ToolResult { content, .. } => {
            prompt.markup("<tool_result>");
            render_content(prompt, content, true);
            prompt.markup("</tool_result>");
        }
        Block::Unsupported(kind) => {
            prompt.markup("[Unsupported ");
            prompt.text(kind);
            prompt.markup("]");
        }
    }
}

fn render_user(
    prompt: &mut PromptBuilder<'_>,
    content: &[Block<'_>],
    order: &HashMap<&str, usize>,
) {
    prompt.markup(USER);
    if order.is_empty() {
        render_content(prompt, content, true);
        return;
    }
    let mut results: Vec<_> = content
        .iter()
        .filter_map(|part| match part {
            Block::ToolResult { id, .. } => Some((order.get(id).copied().unwrap_or(0), part)),
            _ => None,
        })
        .collect();
    results.sort_by_key(|&(index, _)| index);
    let mut results = results.into_iter();
    for (index, part) in content.iter().enumerate() {
        if index > 0 {
            prompt.markup("\n\n");
        }
        let part = if matches!(part, Block::ToolResult { .. }) {
            results.next().expect("one entry per tool result").1
        } else {
            part
        };
        render_block(prompt, part);
    }
}

fn render_tools(prompt: &mut PromptBuilder<'_>, tools: &[PyValue]) {
    if tools.is_empty() {
        return;
    }
    let (before, after) = include_str!("tools.txt")
        .split_once("@@TOOL_SCHEMAS@@")
        .expect("tool schema insertion point");
    prompt.markup("\n\n");
    prompt.markup(before);
    for (index, tool) in tools.iter().enumerate() {
        if index > 0 {
            prompt.markup("\n");
        }
        prompt.json(tool, &PyJson::DEFAULT);
    }
    prompt.markup(after);
}

fn render_calls<'a>(
    prompt: &mut PromptBuilder<'a>,
    calls: &[Call<'_>],
    assistant_literals: &'a LiteralSet,
) {
    if calls.is_empty() {
        return;
    }
    prompt.markup(super::output::CALLS);
    for (index, call) in calls.iter().enumerate() {
        if index > 0 {
            prompt.markup("\n");
        }
        prompt.markup("<｜DSML｜ invoke name=\"");
        prompt.text(&call.name);
        prompt.markup("\">\n");
        for (index, (key, value)) in call.arguments.iter().enumerate() {
            if index > 0 {
                prompt.markup("\n");
            }
            prompt.markup("<｜DSML｜ parameter name=\"");
            prompt.with_literals(assistant_literals, |prompt| {
                prompt.text(key);
                match value {
                    PyValue::Str(text) => {
                        prompt.markup("\" string=\"true\">");
                        prompt.text(text);
                    }
                    other => {
                        prompt.markup("\" string=\"false\">");
                        prompt.json(other, &PyJson::DEFAULT);
                    }
                }
            });
            prompt.markup("</｜DSML｜ parameter>");
        }
        prompt.markup("\n</｜DSML｜ invoke>");
    }
    prompt.markup("\n</｜DSML｜ calls>");
}

pub(super) fn name<'a>(name: &'a str, namespace: Option<&str>) -> Cow<'a, str> {
    match (name.split_once("::"), namespace) {
        (None, Some(ns)) if !ns.is_empty() && !ns.contains("::") => {
            Cow::Owned(format!("{ns}::{name}"))
        }
        _ => Cow::Borrowed(name),
    }
}

pub(super) fn qualify_tool(fields: &mut PyMap, namespace: Option<PyValue>) {
    let namespace = namespace.or_else(|| fields.shift_remove("namespace"));
    let Some(namespace) = namespace else {
        return;
    };
    fields.shift_remove("namespace");
    let (prefix, description) = match &namespace {
        PyValue::Str(ns) => (Some(ns.as_str()), None),
        PyValue::Object(ns) => (text(ns.get("name")), text(ns.get("description"))),
        _ => (None, None),
    };
    if let Some(PyValue::Str(original)) = fields.get_mut("name") {
        let qualified = name(original, prefix);
        if let Cow::Owned(qualified) = qualified {
            *original = qualified;
        }
    }
    if let Some(prefix) = description.filter(|s| !s.is_empty()) {
        let description = text(fields.get("description")).unwrap_or("");
        fields.insert(
            "description".into(),
            PyValue::Str(format!("{prefix}\n{description}")),
        );
    }
}

fn text(value: Option<&PyValue>) -> Option<&str> {
    match value {
        Some(PyValue::Str(text)) => Some(text),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(messages: Vec<Message<'_>>) -> Rendered {
        let literals = LiteralSet::new([], super::super::tokens::IMAGE).unwrap();
        encode(
            &literals,
            &literals,
            Vec::new(),
            messages,
            Options {
                thinking: true,
                effort: 75,
                drop_thinking: true,
                prefill_tool_calls: None,
            },
        )
        .unwrap()
        .prompt
    }

    fn message(role: Role, text: &str) -> Message<'_> {
        Message::new(role, vec![Block::Text(text)])
    }

    fn segments(prompt: &Rendered) -> Vec<(ChunkClass, &str)> {
        let ends = prompt
            .cuts
            .iter()
            .skip(1)
            .map(|cut| cut.offset)
            .chain([prompt.text.len()]);
        prompt
            .cuts
            .iter()
            .zip(ends)
            .map(|(cut, end)| (cut.class, &prompt.text[cut.offset..end]))
            .collect()
    }

    #[test]
    fn task_and_mid_conversation_system_attach_their_generation_heads() {
        let mut task = message(Role::User, "Dispatch task");
        task.task = Some("action");
        let prompt = render(vec![
            message(Role::System, "Initial instructions"),
            task,
            message(Role::Assistant, "Task answer"),
            message(Role::System, "Updated instructions"),
            message(Role::Assistant, "Acknowledged"),
            message(Role::User, "Next question"),
        ]);
        let chunks = segments(&prompt);
        assert_eq!(chunks[0].0, ChunkClass::Shared);
        assert!(chunks[0].1.starts_with(BOS));
        assert!(chunks[0].1.ends_with("Initial instructions"));
        assert_eq!(
            &chunks[1..],
            &[
                (ChunkClass::Session, "<｜User｜>Dispatch task"),
                (
                    ChunkClass::Session,
                    "<｜Assistant｜><think><｜action｜>Task answer<｜end▁of▁sentence｜>"
                ),
                (ChunkClass::Session, "<｜System｜>Updated instructions"),
                (
                    ChunkClass::Session,
                    "<｜Assistant｜></think>Acknowledged<｜end▁of▁sentence｜>"
                ),
                (ChunkClass::Session, "<｜User｜>Next question"),
                (ChunkClass::Volatile, "<｜Assistant｜><think>"),
            ]
        );
    }

    #[test]
    fn trailing_reminders_extend_the_terminal_generation_head() {
        let prompt = render(vec![
            message(Role::User, "Question"),
            message(Role::Reminder, "First reminder"),
            message(Role::Reminder, "Second reminder"),
        ]);
        let chunks = segments(&prompt);
        assert_eq!(chunks[0].0, ChunkClass::Shared);
        assert!(
            chunks[0]
                .1
                .starts_with("<｜begin▁of▁sentence｜><｜System｜>")
        );
        assert_eq!(
            &chunks[1..],
            &[
                (ChunkClass::Session, "<｜User｜>Question"),
                (
                    ChunkClass::Volatile,
                    "<｜Assistant｜><think><｜latest_reminder｜>First reminder<｜latest_reminder｜>Second reminder"
                ),
            ]
        );
    }
}
