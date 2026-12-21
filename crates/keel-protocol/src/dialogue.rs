use crate::input::{Input, Object};
use std::collections::{HashMap, HashSet, VecDeque};

use crate::parts::{blocks, content, push_part};
use crate::{Message, Part, Role, ToolCall, ToolCallKind};

pub(crate) enum Target {
    Any,
    Function,
    Custom,
    NamedFunction(String),
}

#[derive(Default)]
pub(crate) struct Dialogue {
    messages: Vec<Message>,
    targets: HashMap<usize, Target>,
}

impl Dialogue {
    fn mark_last_since(&mut self, start: usize, mark: &Object) {
        if let Some(message) = self.messages[start..].last_mut()
            && message.cache_control.is_none()
        {
            message.cache_control = Some(mark.owned());
        }
    }

    pub(crate) fn push(&mut self, message: Message) {
        self.messages.push(message);
    }

    pub(crate) fn result(&mut self, message: Message, target: Target) {
        self.targets.insert(self.messages.len(), target);
        self.push(message);
    }

    pub(crate) fn user(
        &mut self,
        spec: &Object,
        before: impl FnOnce(&mut Self),
    ) -> Result<(), crate::Error> {
        let content = spec.get("content");
        let blocks = blocks(content);
        if blocks.is_empty() {
            before(self);
            self.push(message(spec, Role::User));
            return Ok(());
        }
        // Each tool result can split off another named user message.
        if spec.string("name").is_some_and(|s| s.len() > 1024)
            && blocks
                .iter()
                .any(|b| b.as_object().and_then(|o| o.string("type")) == Some("tool_result"))
        {
            return Err(crate::Error::TooLarge("split message name"));
        }
        let start = self.messages.len();
        let mut before = Some(before);
        let mut emit = |message, target| {
            if let Some(before) = before.take() {
                before(self);
            }
            if let Some(target) = target {
                self.result(message, target);
            } else {
                self.push(message);
            }
        };
        let user = |parts: &mut Vec<Part>| {
            let mut message = Message::new(Role::User, std::mem::take(parts));
            message.name = spec.text("name");
            message
        };
        let mut parts = Vec::new();
        for block in blocks {
            if let Some(tool) = block
                .as_object()
                .filter(|block| block.string("type") == Some("tool_result"))
            {
                if !parts.is_empty() {
                    emit(user(&mut parts), None);
                }
                emit(
                    result(tool, "tool_use_id", "content"),
                    Some(Target::Function),
                );
            } else {
                push_part(&mut parts, block);
            }
        }
        if !parts.is_empty() {
            emit(user(&mut parts), None);
        }
        if let Some(mark) = spec.object("cache_control") {
            self.mark_last_since(start, mark);
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Vec<Message> {
        while self
            .messages
            .last()
            .is_some_and(Message::is_assistant_placeholder)
        {
            self.messages.pop();
        }
        assign_call_ids(&mut self.messages);
        if !self.targets.is_empty() {
            let (claimed, conflicts) = claim_explicit(&self.messages, &self.targets);
            let mut calls = Calls::default();
            let mut call_index = 0;
            for (index, message) in self.messages.iter_mut().enumerate() {
                if message.role == Role::User && !message.content.is_empty() {
                    calls = Calls::default();
                }
                for call in &message.tool_calls {
                    if !claimed.contains(&call_index) {
                        calls.insert(call);
                    }
                    call_index += 1;
                }
                if conflicts.contains(&index) {
                    message.tool_call_id = None;
                } else if message.tool_call_id.is_none()
                    && let Some(target) = self.targets.remove(&index)
                {
                    message.tool_call_id = calls.match_target(target);
                }
            }
        }
        self.messages
    }
}

fn assign_call_ids(messages: &mut [Message]) {
    if !messages
        .iter()
        .flat_map(|message| &message.tool_calls)
        .any(|call| call.id.is_empty())
    {
        return;
    }
    let mut reserved: HashSet<String> = messages
        .iter()
        .flat_map(|message| {
            message
                .tool_calls
                .iter()
                .map(|call| &call.id)
                .chain(message.tool_call_id.iter())
        })
        .filter(|id| !id.is_empty())
        .cloned()
        .collect();
    let mut serial = 1;
    for call in messages
        .iter_mut()
        .flat_map(|message| &mut message.tool_calls)
    {
        if call.id.is_empty() {
            loop {
                let id = format!("call_{serial}");
                serial += 1;
                if reserved.insert(id.clone()) {
                    call.id = id;
                    break;
                }
            }
        }
    }
}

impl Target {
    fn matches(&self, kind: &ToolCallKind) -> bool {
        match (self, kind) {
            (Self::Any, _)
            | (Self::Custom, ToolCallKind::Custom { .. })
            | (Self::Function, ToolCallKind::Function { .. }) => true,
            (Self::NamedFunction(name), ToolCallKind::Function { function }) => {
                *name == function.name
            }
            _ => false,
        }
    }
}

fn claim_explicit(
    messages: &[Message],
    targets: &HashMap<usize, Target>,
) -> (HashSet<usize>, HashSet<usize>) {
    let mut available: HashMap<&str, ExplicitCalls<'_>> = HashMap::new();
    let mut claimed = HashSet::new();
    let mut conflicts = HashSet::new();
    let mut call_index = 0;
    for (index, message) in messages.iter().enumerate() {
        for call in &message.tool_calls {
            available
                .entry(&call.id)
                .or_default()
                .calls
                .push((Some(call_index), &call.kind));
            call_index += 1;
        }
        if let Some(id) = message.tool_call_id.as_deref()
            && let Some(calls) = available.get_mut(id)
            && let Some(target) = targets.get(&index)
        {
            if let Some(call) = calls.claim(target) {
                claimed.insert(call);
            } else if calls.has_pending()
                || !calls.calls.iter().any(|(_, kind)| target.matches(kind))
            {
                conflicts.insert(index);
            }
        }
    }
    (claimed, conflicts)
}

#[derive(Default)]
struct ExplicitCalls<'a> {
    calls: Vec<(Option<usize>, &'a ToolCallKind)>,
    first_pending: usize,
}

impl ExplicitCalls<'_> {
    fn claim(&mut self, target: &Target) -> Option<usize> {
        let (index, _) = self.calls[self.first_pending..]
            .iter_mut()
            .find(|(index, kind)| index.is_some() && target.matches(kind))?;
        let call = index.take();
        while self.has_pending() && self.calls[self.first_pending].0.is_none() {
            self.first_pending += 1;
        }
        call
    }

    fn has_pending(&self) -> bool {
        self.first_pending < self.calls.len()
    }
}

#[derive(Default)]
struct Calls {
    pending: Vec<Option<String>>,
    all: VecDeque<usize>,
    functions: VecDeque<usize>,
    customs: VecDeque<usize>,
    by_function_name: HashMap<String, VecDeque<usize>>,
}

impl Calls {
    fn insert(&mut self, call: &ToolCall) {
        let index = self.pending.len();
        self.pending.push(Some(call.id.clone()));
        self.all.push_back(index);
        match &call.kind {
            ToolCallKind::Function { function } => {
                self.functions.push_back(index);
                self.by_function_name
                    .entry(function.name.clone())
                    .or_default()
                    .push_back(index);
            }
            ToolCallKind::Custom { .. } => self.customs.push_back(index),
        }
    }

    fn match_target(&mut self, target: Target) -> Option<String> {
        let queue = match target {
            Target::Any => &mut self.all,
            Target::Function => &mut self.functions,
            Target::Custom => &mut self.customs,
            Target::NamedFunction(name) => self.by_function_name.get_mut(&name)?,
        };
        take_first(&mut self.pending, queue)
    }
}

fn take_first(pending: &mut [Option<String>], queue: &mut VecDeque<usize>) -> Option<String> {
    while let Some(index) = queue.pop_front() {
        if let Some(id) = pending[index].take() {
            return Some(id);
        }
    }
    None
}

pub(crate) fn role(spec: &Object) -> Role {
    match spec.string("role").map(str::trim) {
        Some(role) if role.eq_ignore_ascii_case("system") => Role::System,
        Some(role) if role.eq_ignore_ascii_case("developer") => Role::Developer,
        Some(role) if role.eq_ignore_ascii_case("assistant") => Role::Assistant,
        Some(role) if role.eq_ignore_ascii_case("tool") => Role::Tool,
        _ => Role::User,
    }
}

pub(crate) fn message(spec: &Object, role: Role) -> Message {
    let mut message = Message::new(role, content(spec.get("content")));
    message.cache_control = spec.object("cache_control").map(Object::owned);
    if role != Role::Tool {
        message.name = spec.text("name");
    }
    message
}

pub(crate) fn call(kind: ToolCallKind, spec: &Object, id_key: &str) -> ToolCall {
    ToolCall {
        kind,
        id: spec.text(id_key).unwrap_or_default(),
    }
}

pub(crate) fn result(spec: &Object, id_key: &str, content_key: &str) -> Message {
    let mut message = Message::new(Role::Tool, content(spec.get(content_key)));
    message.tool_call_id = spec.text(id_key).filter(|id| !id.is_empty());
    message.is_error = spec.boolean("is_error");
    message.cache_control = spec.object("cache_control").map(Object::owned);
    message
}

pub(crate) fn keep_message(message: Message, content: Option<&Input<'_>>) -> Option<Message> {
    (message.has_body()
        || message
            .reasoning_content
            .as_deref()
            .is_some_and(|text| !text.is_empty())
        || !message.reasoning_encrypted.is_empty()
        || !has_input_parts(content))
    .then_some(message)
}

pub(crate) fn has_input_parts(content: Option<&Input<'_>>) -> bool {
    match content {
        None | Some(Input::Null) => false,
        Some(Input::Array(parts)) => !parts.is_empty(),
        Some(Input::String(text)) => !text.is_empty(),
        Some(_) => true,
    }
}
