mod calls;
use crate::custom::output::{JsonPrefix, held_suffix, marker};

use std::sync::Arc;

use keel_render::{
    FinishReason, OutputError, OutputEvent, OutputParser, OutputSpec, ParsePolicy, ParseRecovery,
    PublishMode, ToolChoiceSpec, Usage,
};

use super::tokens::{BOS, Controls, DSML, END_THINK, EOS, THINK};
use calls::Calls;

pub(super) const CALLS: &str = "\n\n<｜DSML｜ calls>\n";
pub(super) const CALLS_END: &str = "</｜DSML｜ calls>";
pub(super) const TOOL_CALLS: &str = "\n\n<｜DSML｜ tool_calls>\n";
pub(super) const TOOL_CALLS_END: &str = "</｜DSML｜ tool_calls>";
pub(super) const INVOKE: &str = "<｜DSML｜ invoke";
pub(super) const INVOKE_END: &str = "</｜DSML｜ invoke>\n";
pub(super) const PARAM: &str = "<｜DSML｜ parameter name=\"";
pub(super) const PARAM_STOP: &str = "/｜DSML｜ parameter";
pub(super) const PARAM_STRING: &str = "\" string=\"true\">";
pub(super) const PARAM_JSON: &str = "\" string=\"false\">";

const RESERVED: [&str; 5] = [THINK, END_THINK, DSML, BOS, EOS];
const BODY: [&str; 7] = [CALLS, TOOL_CALLS, THINK, END_THINK, DSML, BOS, EOS];

const CALLS_PREFIX: &str = "<｜DSML｜";
const COMPAT_PLAIN: &[&str] = &[CALLS_PREFIX, END_THINK, DSML];

// Ordinary U+FF5C is escaped before parsing. A textual wrapper is
// provisional until EOS proves it occupies the complete response suffix.
const TEXT_CALLS: &str = "<\0bDSML\0b calls>\n";
const COMPAT_TOOLS: &[&str] = &[CALLS_PREFIX, END_THINK, DSML, TEXT_CALLS];
const TEXT_GROUP: &str = "text_dsml_group";
const TEXT_REJECTED: &str = "text_dsml_rejected";

const OPEN: &str = "relaxed_calls_open";
const EXTRA_END: &str = "extra_thinking_end";
const AFTER: &str = "trailing_after_calls";
const SYNTAX: &str = "relaxed_dsml_syntax";
const JSON_ARG: &str = "non_strict_json_arg";
const TOOL_MISMATCH: &str = "tool_choice_mismatch";
const UNCLOSED_THINK: &str = "unclosed_thinking_at_eos";
const UNCLOSED_CALL: &str = "unclosed_tool_call_at_eos";
const SKIPPED: &str = "unexpected_control_skipped";

#[derive(Clone, Default)]
struct Recoveries(Vec<ParseRecovery>);

impl Recoveries {
    fn record(&mut self, code: &'static str) {
        if let Some(item) = self.0.iter_mut().find(|item| item.code == code) {
            item.count = item.count.saturating_add(1);
        } else {
            self.0.push(ParseRecovery { code, count: 1 });
        }
    }
}

const INVALID_DSML: &str = "invalid_dsml";
const MISSING_THINK_END: &str = "missing_thinking_end";
const MISMATCH: &str = "token_text_mismatch";
const CHOICE: &str = "tool_choice_violation";
const TRAILING: &str = "trailing_output";
const CONTROL: &str = "unexpected_control";
const SCHEMA: &str = "tool_schema_violation";
const RESPONSE_SCHEMA: &str = "response_schema_violation";
const INVALID_RESPONSE: &str = "generated response violates the response schema";

/// DSML closes a quoted attribute before whitespace introducing the next
/// attribute. Even trailing whitespace can truncate an invocation name.
pub(super) fn attribute_end(text: &str) -> Option<usize> {
    text.match_indices('"')
        .find(|(at, _)| text[at + 1..].starts_with(char::is_whitespace))
        .map(|(at, _)| at)
}

fn error(code: &'static str, message: &'static str) -> OutputError {
    OutputError {
        code,
        message,
        internal: code == MISMATCH,
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    TextCalls,
    Calls,
    AfterCalls,
    End,
}

/// A quoted protocol example must stay prose even if generation ends
/// inside its code fence. Track delimiters across tokenizer boundaries.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Default)]
struct TextContext {
    seen: bool,
    visible: bool,
    fence: u8,
    last: u8,
    run: u8,
}

impl TextContext {
    fn observe(&mut self, text: &str) {
        self.seen |= !text.is_empty();
        if !self.visible {
            self.visible = !text.trim().is_empty();
        }
        for byte in text.bytes() {
            if !matches!(byte, b'`' | b'~') {
                self.run = 0;
                continue;
            }
            self.run = if self.last == byte {
                self.run.saturating_add(1)
            } else {
                1
            };
            self.last = byte;
            if self.run == 3 {
                if self.fence == 0 {
                    self.fence = byte;
                } else if self.fence == byte {
                    self.fence = 0;
                }
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct CompletionStream {
    controls: Controls,
    spec: Arc<OutputSpec>,
    state: State,
    pending: String,
    ordinary: String,
    group: Option<Arc<Calls>>,
    published_calls: bool,
    had_reasoning: bool,
    content: TextContext,
    response: Option<Box<CheckedResponse>>,
    finished: bool,
    skipped_tail: bool,
    recoveries: Recoveries,
    error: Option<OutputError>,
    usage: Usage,
}

#[derive(Clone)]
struct CheckedResponse {
    validate: super::schema::ResponseCheck,
    text: String,
}

impl CompletionStream {
    pub(super) fn new(controls: Controls, mut spec: OutputSpec) -> Self {
        // This private copy is indexed only by model name. Stable ordering keeps
        // the first declaration authoritative when names compare equal.
        spec.effective_tools
            .sort_by(|a, b| a.model_name.cmp(&b.model_name));
        let state = if spec.starts_in_tool_calls {
            State::Calls
        } else if spec.starts_in_reasoning {
            State::Reasoning
        } else {
            State::Content
        };
        Self {
            controls,
            response: super::schema::response_check(&spec).map(|validate| {
                Box::new(CheckedResponse {
                    validate,
                    text: String::new(),
                })
            }),
            spec: Arc::new(spec),
            state,
            pending: String::new(),
            ordinary: String::new(),
            group: (state == State::Calls).then(|| Arc::new(Calls::new(CALLS_END))),
            recoveries: Recoveries::default(),
            skipped_tail: false,
            published_calls: false,
            had_reasoning: false,
            content: TextContext::default(),
            finished: false,
            error: None,
            usage: Usage::default(),
        }
    }

    fn compat(&self) -> bool {
        self.spec.parse_policy == ParsePolicy::Compat
    }

    fn skip_tail(&mut self) {
        if !self.skipped_tail {
            self.recoveries.record(AFTER);
            self.skipped_tail = true;
        }
    }

    // Escape ordinary token spellings before the grammar sees them.
    fn ordinary(&mut self, text: &str, flush: bool) {
        if self.ordinary.is_empty() {
            let consumed = escape_ordinary(text, flush, &mut self.pending);
            self.ordinary.push_str(&text[consumed..]);
        } else {
            self.ordinary.push_str(text);
            let consumed = escape_ordinary(&self.ordinary, flush, &mut self.pending);
            self.ordinary.drain(..consumed);
        }
    }

    fn feed(&mut self, events: &mut Vec<OutputEvent>, flush: bool) -> Result<(), OutputError> {
        while !self.pending.is_empty() {
            let progress = match self.state {
                State::Reasoning | State::Content => self.plain(events, flush)?,
                State::TextCalls => false,
                State::Calls => self.calls(events)?,
                State::AfterCalls if self.compat() => {
                    self.skip_tail();
                    self.pending.clear();
                    false
                }
                State::AfterCalls => {
                    if self.pending.starts_with(EOS) {
                        self.consume(EOS.len());
                        self.state = State::End;
                        true
                    } else if EOS.starts_with(&self.pending) {
                        false
                    } else {
                        return Err(error(INVALID_DSML, "expected EOS after tool calls"));
                    }
                }
                State::End => return Err(error(TRAILING, "content after the completion")),
            };
            if !progress {
                break;
            }
        }
        Ok(())
    }

    fn consume(&mut self, bytes: usize) {
        self.pending.drain(..bytes);
    }

    fn plain(&mut self, events: &mut Vec<OutputEvent>, flush: bool) -> Result<bool, OutputError> {
        let markers = if self.compat()
            && self.state == State::Content
            && self.spec.tool_choice == ToolChoiceSpec::Auto
            && self.spec.tools_enabled()
        {
            COMPAT_TOOLS
        } else if self.compat() {
            COMPAT_PLAIN
        } else if self.state == State::Reasoning {
            &RESERVED[..]
        } else {
            &BODY[..]
        };
        let multiline = !self.compat() && self.state == State::Content;
        let possible = self
            .pending
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'<' | 0xef) || (multiline && b == b'\n'));
        let (safe, next) = if possible {
            let safe = self.pending.len() - held_suffix(&self.pending, markers);
            (
                safe,
                marker(&self.pending, markers).filter(|(at, _)| *at < safe),
            )
        } else {
            (self.pending.len(), None)
        };
        // Keep the separator with a possible calls opener, including across CRLF splits.
        let before_separator = |mut end: usize| {
            for _ in 0..2 {
                let prefix = &self.pending[..end];
                if prefix.ends_with("\r\n") {
                    end -= 2;
                } else if prefix.ends_with('\n') {
                    end -= 1;
                } else {
                    break;
                }
            }
            end
        };
        let Some((at, found)) = next else {
            let safe = if self.compat() {
                before_separator(safe - usize::from(self.pending[..safe].ends_with('\r')))
            } else {
                safe
            };
            if safe != 0 && safe == self.pending.len() && !self.pending.contains('\0') {
                let text = std::mem::take(&mut self.pending);
                self.publish_plain(text, events);
            } else {
                self.emit_plain(safe, events);
                self.consume(safe);
            }
            return Ok(false);
        };
        if found == TEXT_CALLS {
            let start = before_separator(at);
            let mut context = self.content;
            context.observe(&self.pending[..start]);
            if context.fence == 0
                && (!context.seen || matches!(&self.pending[start..at], "\n\n" | "\r\n\r\n"))
            {
                self.emit_plain(start, events);
                self.consume(start);
                self.state = State::TextCalls;
                return Ok(false);
            }
            self.emit_plain(at + found.len(), events);
            self.consume(at + found.len());
            return Ok(true);
        }
        // Automatic decoding commits on the native DSML ID, even if the
        // preceding token omitted '<'. Only reserve the short wrapper prefix
        // so a stray control cannot swallow the following ordinary text.
        let bare = if found == DSML
            && self.compat()
            && self.state == State::Content
            && self.spec.tool_choice == ToolChoiceSpec::Auto
            && self.spec.tools_enabled()
        {
            let tail = &self.pending[at + DSML.len()..];
            const WRAPPER: &str = " calls>";
            if !flush && tail.len() < WRAPPER.len() && WRAPPER.starts_with(tail) {
                let start = before_separator(at);
                self.emit_plain(start, events);
                self.consume(start);
                return Ok(false);
            }
            tail.starts_with(WRAPPER)
        } else {
            false
        };
        if found == CALLS_PREFIX || bare {
            let start = before_separator(at);
            let reasoning = self.state == State::Reasoning;
            let relaxed = bare || reasoning || &self.pending[start..at] != "\n\n";
            if relaxed {
                self.recoveries.record(OPEN);
            }
            self.emit_plain(start, events);
            if reasoning && !self.had_reasoning {
                events.push(OutputEvent::Reasoning(String::new()));
            }
            // Account for the transition on the native token. The next ordinary
            // bytes determine whether this is a wrapper or a bare invocation.
            self.consume(at);
            if bare {
                self.pending.insert(0, '<');
            }
            self.group = Some(Arc::new(Calls::opening(relaxed)));
            self.state = State::Calls;
            return Ok(true);
        }
        self.emit_plain(at, events);
        match (self.state, found) {
            (State::Reasoning, END_THINK) => {
                if !self.had_reasoning {
                    events.push(OutputEvent::Reasoning(String::new()));
                }
                self.state = State::Content;
            }
            (State::Reasoning, EOS) => {
                return Err(error(
                    MISSING_THINK_END,
                    "thinking output is missing its closing marker",
                ));
            }
            (State::Content, CALLS | TOOL_CALLS) => {
                if !self.spec.tools_enabled() {
                    return Err(error(CHOICE, "tool output is disabled"));
                }
                let end = if found == CALLS {
                    CALLS_END
                } else {
                    TOOL_CALLS_END
                };
                self.group = Some(Arc::new(Calls::new(end)));
                self.state = State::Calls;
            }
            (State::Content, EOS) => self.state = State::End,
            (State::Content, END_THINK) if self.compat() => self.recoveries.record(EXTRA_END),
            _ if self.compat() => self.recoveries.record(SKIPPED),
            _ => {
                return Err(error(
                    CONTROL,
                    "unexpected control marker outside tool parameters",
                ));
            }
        }
        self.consume(at + found.len());
        Ok(true)
    }

    fn emit_plain(&mut self, bytes: usize, events: &mut Vec<OutputEvent>) {
        if bytes == 0 {
            return;
        }
        self.publish_plain(restore(&self.pending[..bytes]), events);
    }

    fn publish_plain(&mut self, text: String, events: &mut Vec<OutputEvent>) {
        if self.state == State::Reasoning {
            self.had_reasoning = true;
            events.push(OutputEvent::Reasoning(text));
        } else {
            self.content.observe(&text);
            if let Some(response) = &mut self.response {
                response.text.push_str(&text);
            } else {
                events.push(OutputEvent::Content(text));
            }
        }
    }

    fn calls(&mut self, events: &mut Vec<OutputEvent>) -> Result<bool, OutputError> {
        let group = Arc::make_mut(self.group.as_mut().expect("open tool group"));
        let mut unread = self.pending.as_str();
        let done = group.feed(&mut unread, &self.spec, events, &mut self.recoveries)?;
        let consumed = self.pending.len() - unread.len();
        // A long header can span many pushes. Release its allocation once
        // the cursor has advanced past it, keeping small token buffers hot.
        if self.pending.capacity() > 64 * 1024 && unread.len() < self.pending.capacity() / 4 {
            self.pending = unread.to_owned();
        } else if consumed != 0 {
            self.pending.drain(..consumed);
        }
        if !done {
            return Ok(false);
        }
        self.published_calls = group.has_calls();
        self.group = None;
        self.state = State::AfterCalls;
        Ok(true)
    }

    fn push_inner(
        &mut self,
        token: u32,
        text: &str,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if self.finished && self.compat() {
            self.skip_tail();
            return Ok(());
        }
        if self.finished {
            return Err(error(TRAILING, "content after the completion"));
        }
        if let Some(control) = self.controls.marker(token) {
            let prefix = match keel_render::control_prefix(text, control) {
                Some(prefix) => prefix,
                None if self.compat() => {
                    // The native ID still identifies the transition. The decoder
                    // supplied no reliable boundary for preceding ordinary text.
                    self.recoveries.record(MISMATCH);
                    ""
                }
                None => {
                    return Err(error(
                        MISMATCH,
                        "decoded token does not end in its control spelling",
                    ));
                }
            };
            // The tool grammar permits literal reasoning tags in argument data.
            // Only a parameter close ends the value.
            if matches!(control, THINK | END_THINK)
                && self.group.as_deref().is_some_and(Calls::in_value)
            {
                self.ordinary(prefix, true);
                self.pending.push_str(control);
                return self.feed(events, false);
            }
            if self.compat()
                && (matches!(control, BOS | THINK)
                    || (control == END_THINK && self.state == State::Calls))
            {
                self.ordinary(prefix, false);
                self.recoveries.record(SKIPPED);
                return self.feed(events, false);
            }
            if !self.compat()
                && self.state == State::Calls
                && matches!(control, BOS | THINK | END_THINK)
            {
                return Err(error(
                    CONTROL,
                    "unexpected control marker inside tool calls",
                ));
            }
            self.ordinary(prefix, true);
            if self.compat() && control == EOS {
                return self.finish_inner(FinishReason::Eos, events);
            }
            if control == EOS && self.state == State::Calls {
                self.feed(events, true)?;
                if self.state == State::Calls {
                    return Err(error(
                        INVALID_DSML,
                        "incomplete tool call at the end of completion",
                    ));
                }
            }
            self.pending.push_str(control);
        } else if token == self.controls.image {
            if !self.compat() {
                return Err(error(CONTROL, "unexpected image token"));
            }
            self.ordinary(
                text.strip_suffix(super::tokens::IMAGE).unwrap_or_default(),
                false,
            );
            self.recoveries.record(SKIPPED);
        } else if self.pending.is_empty()
            && self.ordinary.is_empty()
            && matches!(self.state, State::Content | State::Reasoning)
            && !text.contains('<')
            && !text.ends_with(['\n', '\r'])
        {
            // Ordinary tokens cannot introduce control IDs. Only '<' and
            // a trailing newline can begin a spelling that spans tokens.
            if !text.is_empty() {
                if self.state == State::Reasoning {
                    self.had_reasoning = true;
                    if let Some(OutputEvent::Reasoning(previous)) = events.last_mut() {
                        previous.push_str(text);
                    } else {
                        events.push(OutputEvent::Reasoning(text.to_owned()));
                    }
                } else {
                    self.content.observe(text);
                    if let Some(response) = &mut self.response {
                        response.text.push_str(text);
                    } else if let Some(OutputEvent::Content(previous)) = events.last_mut() {
                        previous.push_str(text);
                    } else {
                        events.push(OutputEvent::Content(text.to_owned()));
                    }
                }
            }
            return Ok(());
        } else {
            self.ordinary(text, false);
        }
        self.feed(events, false)
    }

    fn finish_inner(
        &mut self,
        reason: FinishReason,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if self.finished {
            return Ok(());
        }
        let incomplete = matches!(reason, FinishReason::Length | FinishReason::Abort);
        self.ordinary("", true);
        self.feed(events, true)?;
        match self.state {
            State::TextCalls => {
                let body = self
                    .pending
                    .trim_start_matches(['\n', '\r'])
                    .strip_prefix(TEXT_CALLS)
                    .expect("held textual wrapper");
                // Decode only DSML spellings. Other escapes still belong to
                // the argument parser, including literal NULs in raw strings.
                let decoded = body.replace("\0bDSML\0b", DSML);
                let mut tail = decoded.as_str();
                let mut staged = Vec::new();
                let parsed = reason == FinishReason::Eos
                    && Calls::read_text(&mut tail, &self.spec, &mut staged);
                if parsed && tail.trim().is_empty() {
                    self.published_calls = true;
                    self.recoveries.record(TEXT_GROUP);
                    events.append(&mut staged);
                } else if parsed && tail.trim_start().starts_with(INVOKE) {
                    // Repeated orphan invocations are ambiguous retries.
                    // Never publish a prefix of that batch as a tool action.
                    self.recoveries.record(TEXT_REJECTED);
                    if !self.content.visible {
                        self.emit_plain(self.pending.len(), events);
                    }
                } else {
                    self.emit_plain(self.pending.len(), events);
                }
            }
            State::Content | State::Reasoning if self.compat() => {
                self.emit_plain(self.pending.len(), events);
                if self.state == State::Reasoning && reason == FinishReason::Eos {
                    self.recoveries.record(UNCLOSED_THINK);
                }
            }
            State::Calls if self.compat() => {
                let group = Arc::make_mut(self.group.as_mut().expect("open tool group"));
                if reason == FinishReason::Eos {
                    self.recoveries.record(UNCLOSED_CALL);
                }
                group.finish(
                    &self.pending,
                    &self.spec,
                    reason,
                    events,
                    &mut self.recoveries,
                )?;
                self.published_calls = group.has_calls();
            }
            State::Reasoning if !incomplete => {
                return Err(error(
                    MISSING_THINK_END,
                    "thinking output is missing its closing marker",
                ));
            }
            State::Reasoning | State::Content => {
                let partial_calls = self.state == State::Content
                    && self.pending.starts_with("\n\n<｜")
                    && (CALLS.starts_with(&self.pending) || TOOL_CALLS.starts_with(&self.pending));
                if partial_calls && !incomplete {
                    return Err(error(INVALID_DSML, "incomplete tool call group"));
                }
                if !partial_calls {
                    if marker(&self.pending, &RESERVED).is_some() {
                        return Err(error(CONTROL, "unexpected control marker in completion"));
                    }
                    self.emit_plain(self.pending.len(), events);
                }
            }
            State::AfterCalls | State::End if !incomplete && !self.pending.is_empty() => {
                return Err(error(TRAILING, "unexpected content after tool calls"));
            }
            State::AfterCalls | State::End => {}
            _ if !incomplete => {
                return Err(error(
                    INVALID_DSML,
                    "incomplete tool call at the end of completion",
                ));
            }
            _ => {}
        }
        if !incomplete && let Err(err) = self.spec.check_tool_choice(self.published_calls) {
            if !self.compat() {
                return Err(err);
            }
            self.recoveries.record(TOOL_MISMATCH);
        }
        if let Some(response) = &mut self.response {
            if !incomplete && !(response.validate)(&response.text) {
                return Err(error(RESPONSE_SCHEMA, INVALID_RESPONSE));
            }
            if !response.text.is_empty() {
                events.push(OutputEvent::Content(std::mem::take(&mut response.text)));
            }
        }
        self.group = None;
        self.pending.clear();
        self.state = State::End;
        self.finished = true;
        Ok(())
    }
}

const FACTORY: &str = "keel.deepseek_v41.completion";

#[derive(serde::Serialize, serde::Deserialize)]
struct Cursor<S = String, G = Calls> {
    binding: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    response: Option<S>,
    state: State,
    pending: S,
    ordinary: S,
    group: Option<G>,
    published_calls: bool,
    had_reasoning: bool,
    content: TextContext,
    finished: bool,
    skipped_tail: bool,
    recoveries: Vec<(String, u32)>,
    usage: Usage,
}

impl CompletionStream {
    // Validators are rebuilt from the request's bound OutputInit on the target.
    fn binding(&self) -> Result<String, keel_render::CheckpointError> {
        let c = self.controls;
        let spec = &self.spec;
        let tools: Vec<_> = spec
            .effective_tools
            .iter()
            .map(|t| {
                let keys = t.closed_keys.as_ref().map(|set| {
                    let mut keys: Vec<_> = set.iter().collect();
                    keys.sort_unstable();
                    keys
                });
                (&t.model_name, &t.identity, t.validator.is_some(), keys)
            })
            .collect();
        let mut binding = keel_render::checkpoint_json(
            &(
                [
                    c.bos,
                    c.eos,
                    c.thinking_start,
                    c.thinking_end,
                    c.dsml,
                    c.image,
                ],
                spec.thinking,
                spec.starts_in_reasoning,
                spec.starts_in_tool_calls,
                spec.parse_policy,
                spec.tool_choice,
                spec.parallel_tool_calls,
                spec.publish,
                tools,
            ),
            keel_render::PortableParserState::MAX_BYTES,
        )?;
        if self.response.is_some() {
            use sha2::{Digest, Sha256};
            let Some(keel_render::ResponseFormatSpec::JsonSchema { schema, .. }) =
                &spec.response_format
            else {
                return Err(keel_render::CheckpointError::Invalid);
            };
            let encoded =
                serde_json::to_vec(schema).map_err(|_| keel_render::CheckpointError::Invalid)?;
            binding.push_str(&format!("/{:x}", Sha256::digest(&encoded)));
        }
        Ok(binding)
    }
}

impl OutputParser for CompletionStream {
    fn export_portable(
        &self,
    ) -> Result<keel_render::PortableParserState, keel_render::CheckpointError> {
        if self.error.is_some() {
            return Err(keel_render::CheckpointError::Terminal);
        }
        keel_render::PortableParserState::encode(
            FACTORY,
            1,
            &Cursor {
                binding: self.binding()?,
                response: self.response.as_ref().map(|r| &r.text),
                state: self.state,
                pending: &self.pending,
                ordinary: &self.ordinary,
                group: self.group.as_deref(),
                published_calls: self.published_calls,
                had_reasoning: self.had_reasoning,
                content: self.content,
                finished: self.finished,
                skipped_tail: self.skipped_tail,
                recoveries: self
                    .recoveries
                    .0
                    .iter()
                    .map(|r| (r.code.into(), r.count))
                    .collect(),
                usage: self.usage,
            },
        )
    }

    fn import_portable(
        &mut self,
        state: &keel_render::PortableParserState,
    ) -> Result<(), keel_render::CheckpointError> {
        use keel_render::CheckpointError;
        let saved: Cursor = state.decode(FACTORY, 1)?;
        if saved.binding != self.binding()? {
            return Err(CheckpointError::Incompatible);
        }
        if saved.response.is_some() != self.response.is_some()
            || (saved.finished && saved.response.as_ref().is_some_and(|s| !s.is_empty()))
            || (saved.state == State::Calls) != saved.group.is_some()
            || saved
                .group
                .as_ref()
                .is_some_and(|g| !g.valid_cursor(&saved.pending, &self.spec))
            || (saved.state == State::TextCalls
                && (!self.compat()
                    || self.spec.tool_choice != ToolChoiceSpec::Auto
                    || !self.spec.tools_enabled()
                    || !saved
                        .pending
                        .trim_start_matches(['\n', '\r'])
                        .starts_with(TEXT_CALLS)))
            || saved.usage.reasoning_tokens > saved.usage.completion_tokens
            || saved.usage.completion_tokens > u32::MAX as usize
            || (saved.finished
                && (!matches!(saved.state, State::End)
                    || !saved.pending.is_empty()
                    || !saved.ordinary.is_empty()))
            || (!saved.ordinary.is_empty()
                && ![THINK, END_THINK].iter().any(|tag| {
                    tag.len() > saved.ordinary.len() && tag.starts_with(&saved.ordinary)
                }))
            || saved.recoveries.len() > self.recovery_codes().len()
        {
            return Err(CheckpointError::Invalid);
        }
        let mut recoveries = Recoveries::default();
        for (label, count) in saved.recoveries {
            let code = self
                .recovery_codes()
                .iter()
                .copied()
                .find(|s| *s == label)
                .ok_or(CheckpointError::Invalid)?;
            if count == 0 || recoveries.0.iter().any(|r| r.code == code) {
                return Err(CheckpointError::Invalid);
            }
            recoveries.0.push(ParseRecovery { code, count });
        }
        self.state = saved.state;
        if let (Some(response), Some(text)) = (&mut self.response, saved.response) {
            response.text = text;
        }
        self.pending = saved.pending;
        self.ordinary = saved.ordinary;
        self.group = saved.group.map(Arc::new);
        self.published_calls = saved.published_calls;
        self.had_reasoning = saved.had_reasoning;
        self.content = saved.content;
        self.finished = saved.finished;
        self.skipped_tail = saved.skipped_tail;
        self.recoveries = recoveries;
        self.usage = saved.usage;
        self.error = None;
        Ok(())
    }

    fn retry_messages(&self) -> &'static [&'static str] {
        &[
            "content after the completion",
            "custom tool requires a single string input parameter",
            "decoded token does not end in its control spelling",
            "duplicate tool parameter",
            "empty calls block",
            "expected EOS after tool calls",
            "expected invocation header",
            "expected invocation header or group end",
            "expected parameter or invocation terminator",
            "generated arguments violate the tool schema",
            INVALID_RESPONSE,
            "generated tool is outside the permitted tool choice",
            "incomplete tool call at the end of completion",
            "incomplete tool call group",
            "invalid JSON tool arguments",
            "invalid JSON tool parameter",
            "invalid invocation header",
            "invalid parameter header",
            "invalid parameter name",
            "invalid parameter terminator",
            "parallel tool calls are disabled",
            "required tool call was not generated",
            "thinking output is missing its closing marker",
            "tool output is disabled",
            "unexpected content after tool calls",
            "unexpected control marker in completion",
            "unexpected control marker inside tool calls",
            "unexpected control marker outside tool parameters",
            "unexpected image token",
        ]
    }

    fn recovery_codes(&self) -> &'static [&'static str] {
        &[
            TEXT_GROUP,
            TEXT_REJECTED,
            OPEN,
            EXTRA_END,
            AFTER,
            SYNTAX,
            JSON_ARG,
            TOOL_MISMATCH,
            UNCLOSED_THINK,
            UNCLOSED_CALL,
            SKIPPED,
            MISMATCH,
        ]
    }

    fn drain_recoveries(&mut self, out: &mut Vec<ParseRecovery>) {
        out.append(&mut self.recoveries.0);
    }

    fn diagnostic_codes(&self) -> &'static [&'static str] {
        &[
            INVALID_DSML,
            MISSING_THINK_END,
            MISMATCH,
            CHOICE,
            TRAILING,
            CONTROL,
            SCHEMA,
            RESPONSE_SCHEMA,
        ]
    }

    fn push(
        &mut self,
        token: u32,
        text: &str,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if let Some(err) = &self.error {
            return Err(err.clone());
        }
        let result =
            keel_render::emit_checked(events, |events| self.push_inner(token, text, events));
        if let Err(err) = &result {
            self.error = Some(err.clone());
        } else if token != self.controls.eos {
            // EOS can flush held text before finish. Its usage travels with that delta.
            self.usage.completion_tokens = self.usage.completion_tokens.saturating_add(1);
            if self.state == State::Reasoning {
                self.usage.reasoning_tokens = self.usage.reasoning_tokens.saturating_add(1);
            }
        }
        result
    }

    fn finish(
        &mut self,
        reason: FinishReason,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if let Some(err) = &self.error {
            return Err(err.clone());
        }
        let result = keel_render::emit_checked(events, |events| self.finish_inner(reason, events));
        if let Err(err) = &result {
            self.error = Some(err.clone());
        }
        result
    }

    fn snapshot(&self) -> Box<dyn OutputParser> {
        Box::new(self.clone())
    }

    fn may_retry(&self) -> bool {
        self.response.is_some() || !self.compat()
    }

    fn may_emit_held_content(&self) -> bool {
        matches!(self.state, State::Content | State::TextCalls)
    }

    fn holding(&self) -> bool {
        self.response.as_ref().is_some_and(|r| !r.text.is_empty())
            || self.state == State::TextCalls
            || (self.spec.publish == PublishMode::Atomic && self.group.is_some())
    }

    fn usage(&self) -> Usage {
        self.usage
    }
}

// Copy UTF-8 runs verbatim. Only ASCII delimiters and the leading byte of
// the fullwidth bar can start an escape. Retain a split thinking tag verbatim.
fn escape_ordinary(text: &str, flush: bool, out: &mut String) -> usize {
    let bytes = text.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let (width, code) = match bytes[i] {
            0 => (1, "\0z"),
            0xef if text[i..].starts_with('｜') => ('｜'.len_utf8(), "\0b"),
            b'<' if text[i..].starts_with(THINK) => (THINK.len(), "\0o"),
            b'<' if text[i..].starts_with(END_THINK) => (END_THINK.len(), "\0c"),
            b'<' if !flush
                && (THINK.starts_with(&text[i..]) || END_THINK.starts_with(&text[i..])) =>
            {
                break;
            }
            _ => {
                i += 1;
                continue;
            }
        };
        out.push_str(&text[start..i]);
        out.push_str(code);
        i += width;
        start = i;
    }
    out.push_str(&text[start..i]);
    i
}

fn restore(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pieces = text.split('\0');
    out.push_str(pieces.next().unwrap_or_default());
    for piece in pieces {
        let (unquoted, tail) = match piece.as_bytes().first() {
            Some(b'b') => ("｜", &piece[1..]),
            Some(b'o') => (THINK, &piece[1..]),
            Some(b'c') => (END_THINK, &piece[1..]),
            Some(b'z') => ("\0", &piece[1..]),
            _ => ("\0", piece),
        };
        out.push_str(unquoted);
        out.push_str(tail);
    }
    out
}

#[cfg(test)]
mod portable_tests {
    use super::*;
    use keel_protocol::ToolType;
    use keel_render::{OutputTool, ToolIdentity};

    fn parser(publish: PublishMode, policy: ParsePolicy) -> CompletionStream {
        CompletionStream::new(
            Controls {
                bos: 1,
                eos: 2,
                thinking_start: 3,
                thinking_end: 4,
                dsml: 5,
                image: 6,
            },
            OutputSpec {
                thinking: true,
                starts_in_reasoning: true,
                tool_choice: ToolChoiceSpec::Auto,
                effective_tools: vec![OutputTool {
                    model_name: "lookup".into(),
                    identity: ToolIdentity {
                        kind: ToolType::Function,
                        name: "lookup".into(),
                        namespace: None,
                    },
                    validator: None,
                    closed_keys: None,
                }],
                parse_policy: policy,
                publish,
                ..OutputSpec::default()
            },
        )
    }

    #[test]
    fn strict_string_bounds_hold_only_json_and_bind_the_checkpoint() {
        let make = |min, policy| {
            let controls = parser(PublishMode::Incremental, policy).controls;
            CompletionStream::new(
                controls,
                OutputSpec {
                    starts_in_reasoning: true,
                    thinking: true,
                    parse_policy: policy,
                    response_format: Some(keel_render::ResponseFormatSpec::JsonSchema {
                        schema: serde_json::from_value(serde_json::json!({
                            "type":"array","items":{"$ref":"#/$defs/name"},
                            "$defs":{"name":{"type":"string","minLength":min}}
                        }))
                        .unwrap(),
                        strict: true,
                    }),
                    ..OutputSpec::default()
                },
            )
        };
        for policy in [ParsePolicy::Strict, ParsePolicy::Compat] {
            let mut p = make(2, policy);
            let mut events = Vec::new();
            p.push(0, "analysis", &mut events).unwrap();
            p.push(4, END_THINK, &mut events).unwrap();
            assert_eq!(events, [OutputEvent::Reasoning("analysis".into())]);
            events.clear();
            p.push(0, r#"["<"]"#, &mut events).unwrap();
            assert!(events.is_empty() && p.holding());
            let state = p.export_portable().unwrap();
            assert!(make(1, policy).import_portable(&state).is_err());
            assert_eq!(
                p.finish(FinishReason::Stop, &mut events).unwrap_err().code,
                RESPONSE_SCHEMA
            );
            assert!(events.is_empty());
            let mut unbounded = make(0, policy);
            unbounded.push(4, END_THINK, &mut events).unwrap();
            events.clear();
            unbounded.push(0, "[]", &mut events).unwrap();
            assert!(!unbounded.holding());
            assert_eq!(events, [OutputEvent::Content("[]".into())]);
        }
    }

    #[test]
    fn invalid_group_and_json_cursors_are_rejected_before_resume() {
        let make = || parser(PublishMode::Incremental, ParsePolicy::Strict);
        let mut p = make();
        for (id, text) in [
            (4, END_THINK),
            (0, "\n\n<"),
            (5, DSML),
            (0, " calls>\n<"),
            (5, DSML),
            (0, " invoke name=\"lookup\">\n"),
        ] {
            p.push(id, text, &mut Vec::new()).unwrap();
        }
        let corrupt = |p: &CompletionStream, path: &str, value: serde_json::Value| {
            let mut wire = p.export_portable().unwrap();
            let mut json: serde_json::Value = serde_json::from_str(&wire.payload).unwrap();
            *json.pointer_mut(path).unwrap() = value;
            wire.payload = json.to_string();
            let mut fresh = make();
            let before = fresh.export_portable().unwrap();
            assert!(fresh.import_portable(&wire).is_err(), "{path}");
            assert_eq!(fresh.export_portable().unwrap(), before);
        };
        corrupt(&p, "/group/call", serde_json::Value::Null);
        corrupt(&p, "/group/call/publisher/index", 1.into());
        for (id, text) in [
            (0, "<"),
            (5, DSML),
            (0, " parameter name=\"data\" string=\"false\">\"\\uD"),
        ] {
            p.push(id, text, &mut Vec::new()).unwrap();
        }
        corrupt(
            &p,
            "/group/call/parameter/value/Json/prefix/lex/String/Hex/digits",
            255.into(),
        );
        let mut wire = p.export_portable().unwrap();
        wire.payload.pop();
        assert!(make().import_portable(&wire).is_err());
    }

    #[test]
    #[ignore = "CPU microbenchmark for a wave of movable Responses writers"]
    fn responses_writer_wave() {
        use keel_gateway::ResponseTarget;
        use keel_multithread::{LaneConfig, Pool, PoolConfig};
        use keel_node::stream_bridge::{ChunkQueue, EncodingChunkSink, PreparedWriter, handover};
        use keel_protocol::{Envelope, Surface};
        use keel_stream::{StreamConfig, StreamInit, StreamTable};
        use keel_tokenize::{TokenRole, Tokenizer};
        use std::time::{Duration, Instant};

        let pool = Pool::new(PoolConfig {
            threads: 2,
            lanes: vec![LaneConfig::new("output")],
            ..Default::default()
        })
        .unwrap();
        let tok = Tokenizer::from_json(&keel_tokenize::mock_tokenizer(&[]).to_string()).unwrap();
        let id = tok.encode("x").unwrap()[0];
        let init = || {
            let mut p = parser(PublishMode::Incremental, ParsePolicy::Compat);
            p.state = State::Content;
            Arc::make_mut(&mut p.spec).starts_in_reasoning = false;
            StreamInit {
                parser: Box::new(p),
                detokenizer: tok.detokenizer(|_| TokenRole::Text).unwrap(),
                stop: vec![],
            }
        };
        for n in [16384, 65536] {
            let mut table = StreamTable::new(&pool, pool.lane("output").unwrap());
            let queue = Arc::new(ChunkQueue::new());
            let ids = vec![id; n];
            let mut writers = Vec::new();
            for req_id in 1..=64 {
                let target = ResponseTarget {
                    req_id,
                    model: "demo".into(),
                    stream: true,
                    include_usage: true,
                    prompt_usage: Default::default(),
                    created_at: Some(123),
                    envelope: Envelope {
                        surface: Surface::Responses,
                        anthropic_version: None,
                        anthropic_beta: None,
                        include: None,
                        reasoning_summary: None,
                        reasoning_exclude: None,
                        thinking_display: None,
                        context_window_capped: false,
                    },
                };
                let sink = Arc::new(EncodingChunkSink::new(target, queue.clone()));
                let slot = table.admit(req_id, init(), StreamConfig::standard(), sink.clone());
                assert!(slot.append(0, &ids));
                writers.push((req_id, slot, sink));
            }
            table.schedule();
            let deadline = Instant::now() + Duration::from_secs(60);
            for (_, slot, _) in &writers {
                while slot.hold_output(0, n as u32) == Err(keel_render::CheckpointError::Busy) {
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }
                assert_eq!(slot.hold_output(0, n as u32), Ok(n as u32));
            }
            assert_eq!(queue.drain().len(), 64);
            let start = Instant::now();
            let mut saved = Vec::new();
            for (req_id, _, sink) in writers {
                let cut = sink
                    .begin_seal(&mut table, 1, [1; 32], 1, &mut Default::default())
                    .unwrap();
                let ack = handover::WriterSealed {
                    req_id,
                    owner_epoch: 1,
                    accepted_seq: 1,
                    terminal_accepted: false,
                };
                saved.push(cut.seal_and_export(ack).unwrap().to_bytes().unwrap());
            }
            let export = start.elapsed();
            let bytes = saved.iter().map(Vec::len).sum::<usize>();
            let start = Instant::now();
            let prepared: Vec<_> = saved
                .into_iter()
                .map(|bytes| {
                    let saved = handover::OutputCheckpoint::from_bytes(&bytes).unwrap();
                    PreparedWriter::restore(saved, [1; 32], init(), 2).unwrap()
                })
                .collect();
            eprintln!(
                "Responses n={n} writers={} bytes={bytes} export={export:?} prepare={:?}",
                prepared.len(),
                start.elapsed()
            );
        }
    }

    #[test]
    fn growing_json_checkpoint_scales_with_unfinished_input() {
        use std::time::Instant;
        let make = || parser(PublishMode::Incremental, ParsePolicy::Compat);
        let mut p = make();
        let mut events = Vec::new();
        for (id, text) in [
            (4, END_THINK),
            (0, "\n\n<"),
            (5, DSML),
            (0, " calls>\n<"),
            (5, DSML),
            (0, " invoke name=\"lookup\">\n<"),
            (5, DSML),
            (0, " parameter name=\"data\" string=\"false\">[\""),
        ] {
            p.push(id, text, &mut events).unwrap();
        }
        let mut last = 0;
        for n in [16384, 65536, 131072] {
            let start = Instant::now();
            for _ in last..n {
                p.push(0, "x", &mut events).unwrap();
            }
            let parse = start.elapsed();
            let start = Instant::now();
            let mut bytes = 0;
            for _ in 0..4 {
                let saved = p.export_portable().unwrap();
                bytes = saved.payload.len();
                assert!((n..n + 4096).contains(&bytes));
                p = make();
                p.import_portable(&saved).unwrap();
            }
            eprintln!(
                "JSON n={n} added={} parse={parse:?} bytes={bytes} 4 moves={:?}",
                n - last,
                start.elapsed()
            );
            last = n;
        }
        for (id, text) in [
            (0, "\"]</"),
            (5, DSML),
            (0, " parameter>\n</"),
            (5, DSML),
            (0, " invoke>\n</"),
            (5, DSML),
            (0, " calls>"),
        ] {
            p.push(id, text, &mut events).unwrap();
        }
        p.finish(FinishReason::Eos, &mut events).unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, OutputEvent::ToolCallDelta { delta, .. }
            if delta.len() == last + 4))
        );
    }

    #[test]
    fn every_token_cut_preserves_sse_bytes_and_accounting() {
        use keel_gateway::{ResponseEncoder, ResponseFrame, ResponseTarget};
        use keel_multithread::{LaneConfig, Pool, PoolConfig};
        use keel_node::stream_bridge::handover::{OutputCheckpoint, WriterSealed};
        use keel_protocol::{Envelope, Surface};
        use keel_stream::{
            ChunkSink, Feedback, RawTokenLogprob, StreamConfig, StreamEvent, StreamInit,
            StreamTable,
        };
        use keel_tokenize::{TokenRole, Tokenizer};
        use parking_lot::Mutex;
        use std::time::{Duration, Instant};

        struct Sink(Mutex<(ResponseEncoder, Vec<ResponseFrame>)>);
        impl ChunkSink for Sink {
            fn send(&self, _: u64, _: Vec<StreamEvent>) {
                unreachable!()
            }
            fn send_progress(
                &self,
                _: u64,
                events: Vec<StreamEvent>,
                counts: &[Option<u32>],
                generated: &[u32],
            ) {
                let mut state = self.0.lock();
                let (encoder, frames) = &mut *state;
                frames.extend(encoder.push_progress(&events, counts, generated));
            }
        }

        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("cuts")],
            ..Default::default()
        })
        .unwrap();
        let tok = Tokenizer::from_json(
            &keel_tokenize::mock_tokenizer(&[
                BOS,
                EOS,
                THINK,
                END_THINK,
                DSML,
                super::super::tokens::IMAGE,
            ])
            .to_string(),
        )
        .unwrap();
        let plain = Tokenizer::from_json(&keel_tokenize::mock_tokenizer(&[]).to_string()).unwrap();
        // Literal spellings are byte tokens. Native transitions are indivisible controls.
        let mut prefix = plain.encode("é推🦀<think>例</think>").unwrap();
        prefix.push(259);
        prefix.extend(plain.encode("答é🦀STOx").unwrap());
        let invocation = format!(
            "{INVOKE} name=\"lookup\">\n{PARAM}data{PARAM_JSON}{}</{DSML} parameter>\n{INVOKE_END}",
            r#"{"key":["中🦀",true,null,-1.2e3,"\uD83D\uDE00"]}"#
        );
        let tools = tok
            .encode(&format!("{CALLS}{invocation}{invocation}{CALLS_END}"))
            .unwrap();
        let stop = plain.encode("终STOP").unwrap();
        for surface in [Surface::Chat, Surface::Messages, Surface::Responses] {
            for (policy, mode, stopping) in [
                (ParsePolicy::Compat, PublishMode::Incremental, false),
                (ParsePolicy::Strict, PublishMode::Incremental, false),
                (ParsePolicy::Strict, PublishMode::Atomic, false),
                (ParsePolicy::Compat, PublishMode::Incremental, true),
            ] {
                let mut ids = prefix.clone();
                ids.extend(if stopping { &stop } else { &tools });
                let init = || {
                    let mut p = parser(mode, policy);
                    Arc::make_mut(&mut p.spec).parallel_tool_calls = true;
                    p.controls = Controls {
                        bos: 256,
                        eos: 257,
                        thinking_start: 258,
                        thinking_end: 259,
                        dsml: 260,
                        image: 261,
                    };
                    StreamInit {
                        parser: Box::new(p),
                        detokenizer: tok
                            .detokenizer(|id| {
                                if id >= 256 {
                                    TokenRole::Control
                                } else {
                                    TokenRole::Text
                                }
                            })
                            .unwrap(),
                        stop: vec!["STOP".into(), "终STOP".into(), "终STOMP".into()],
                    }
                };
                let execute = |moving: bool| {
                    let mut table = StreamTable::new(&pool, pool.lane("cuts").unwrap());
                    let target = ResponseTarget {
                        req_id: 7,
                        model: "demo".into(),
                        stream: true,
                        include_usage: true,
                        prompt_usage: Default::default(),
                        created_at: Some(123),
                        envelope: Envelope {
                            surface,
                            anthropic_version: None,
                            anthropic_beta: None,
                            include: None,
                            reasoning_summary: None,
                            reasoning_exclude: None,
                            thinking_display: None,
                            context_window_capped: false,
                        },
                    };
                    let mut sink =
                        Arc::new(Sink(Mutex::new((ResponseEncoder::new(target), Vec::new()))));
                    let mut slot = table.admit(
                        7,
                        init(),
                        StreamConfig {
                            min_tokens: 1,
                            ..Default::default()
                        },
                        sink.clone(),
                    );
                    let mut wire = Vec::new();
                    let deadline = Instant::now() + Duration::from_secs(30);
                    for k in 0..=ids.len() {
                        // At a real stop the final token is transferred in the pending log.
                        // Once parsed, the terminal writer can no longer move.
                        let terminal = stopping && k == ids.len();
                        if k > 0 {
                            let id = ids[k - 1];
                            assert!(slot.append_with_logprobs(
                                0,
                                &[id],
                                &[Some(RawTokenLogprob {
                                    logprob: -(k as f32),
                                    top_logprobs: vec![(id, -0.5)],
                                })]
                            ));
                            if !terminal {
                                table.schedule();
                            }
                        }
                        loop {
                            match slot.hold_output(0, k as u32) {
                                Ok(_) => break,
                                Err(keel_render::CheckpointError::Busy) => {
                                    assert!(Instant::now() < deadline);
                                    std::thread::yield_now();
                                }
                                Err(err) => panic!("cut {k}: {err:?}"),
                            }
                        }
                        if !moving {
                            slot.thaw_output(0);
                            continue;
                        }
                        let owner: Arc<dyn ChunkSink> = sink.clone();
                        let mut state = sink.0.lock();
                        let (encoder, replay) = &mut *state;
                        let sealed = WriterSealed {
                            req_id: 7,
                            owner_epoch: k as u64 + 1,
                            accepted_seq: wire.len() as u64,
                            terminal_accepted: false,
                        };
                        let saved = table
                            .suspend(7, &owner, |stream| {
                                assert_eq!(stream.positions().1, k - usize::from(terminal));
                                OutputCheckpoint::capture(
                                    [7; 32],
                                    sealed,
                                    stream,
                                    encoder,
                                    replay.clone(),
                                )
                            })
                            .unwrap();
                        assert!(!slot.append(0, &[1]));
                        let skip = replay.len().saturating_sub(1);
                        wire.extend(replay.drain(..skip));
                        let saved = saved
                            .confirm(WriterSealed {
                                accepted_seq: wire.len() as u64,
                                ..sealed
                            })
                            .unwrap();
                        drop(state);
                        let bytes = saved.to_bytes().unwrap();
                        if k == 1 {
                            assert!(
                                OutputCheckpoint::from_bytes(&bytes[..bytes.len() - 1]).is_err()
                            );
                            let mut corrupt = bytes.clone();
                            let offset = corrupt
                                .windows(11)
                                .position(|s| s == b"keel.output")
                                .unwrap();
                            corrupt[offset] ^= 1;
                            assert!(OutputCheckpoint::from_bytes(&corrupt).is_err());
                            assert!(saved.restore([8; 32]).is_err());
                        }
                        let restored = OutputCheckpoint::from_bytes(&bytes)
                            .unwrap()
                            .restore([7; 32])
                            .unwrap();
                        assert_eq!(restored.sealed.accepted_seq, wire.len() as u64);
                        sink = Arc::new(Sink(Mutex::new((restored.encoder, restored.replay))));
                        slot = table
                            .install(restored.stream.prepare(init()).unwrap(), sink.clone())
                            .unwrap();
                    }
                    if !stopping {
                        assert!(slot.finish(0, FinishReason::Eos));
                    }
                    table.schedule();
                    let mut feedback = Vec::new();
                    while !feedback.iter().any(|f| matches!(f, Feedback::Done { .. })) {
                        table.drain_feedback(|f| feedback.push(f));
                        assert!(
                            Instant::now() < deadline && feedback.len() <= 2,
                            "{feedback:?}"
                        );
                        std::thread::yield_now();
                    }
                    if stopping {
                        assert_eq!(
                            feedback[0],
                            Feedback::Stop {
                                req: 7,
                                at: ids.len()
                            }
                        );
                    }
                    wire.append(&mut sink.0.lock().1);
                    wire
                };
                let reference = execute(false);
                assert_eq!(execute(true), reference, "{surface:?} {mode:?} {policy:?}");
                assert_eq!(reference.iter().filter(|f| f.head.is_some()).count(), 1);
                assert_eq!(reference.iter().filter(|f| f.is_final).count(), 1);
                assert!(
                    reference
                        .iter()
                        .enumerate()
                        .all(|(i, f)| !f.failed && f.seq == i as u64 + 1)
                );
                assert_eq!(
                    reference.last().unwrap().generated_tokens as usize,
                    ids.len()
                );
                let sse =
                    String::from_utf8(reference.into_iter().flat_map(|f| f.payload).collect())
                        .unwrap();
                assert!(!sse.contains('�') && sse.contains("🦀") && sse.contains('答'));
                if surface == Surface::Chat {
                    let mut content = String::new();
                    let mut reasoning = String::new();
                    let mut scored = Vec::new();
                    let mut args = [String::new(), String::new()];
                    let mut reasons = Vec::new();
                    let mut totals = Vec::new();
                    for data in sse
                        .lines()
                        .filter_map(|line| line.strip_prefix("data: "))
                        .filter(|s| *s != "[DONE]")
                    {
                        let chunk: serde_json::Value = serde_json::from_str(data).unwrap();
                        let choice = &chunk["choices"][0];
                        let delta = &choice["delta"];
                        content.push_str(delta["content"].as_str().unwrap_or_default());
                        reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
                        if let Some(entries) = choice["logprobs"]["content"].as_array() {
                            for entry in entries {
                                scored.extend(
                                    serde_json::from_value::<Vec<u8>>(entry["bytes"].clone())
                                        .unwrap(),
                                );
                            }
                        }
                        if let Some(tool) = delta["tool_calls"]
                            .as_array()
                            .and_then(|calls| calls.first())
                        {
                            args[tool["index"].as_u64().unwrap() as usize]
                                .push_str(tool["function"]["arguments"].as_str().unwrap());
                        }
                        if let Some(reason) = choice["finish_reason"].as_str() {
                            reasons.push(reason.to_owned());
                        }
                        if let Some(n) = chunk["usage"]["completion_tokens"].as_u64() {
                            totals.push(n);
                        }
                    }
                    assert_eq!(reasoning, "é推🦀<think>例</think>");
                    assert_eq!(content, "答é🦀STOx");
                    assert_eq!(scored, content.as_bytes());
                    assert_eq!(totals, [ids.len() as u64]);
                    assert_eq!(reasons, [if stopping { "stop" } else { "tool_calls" }]);
                    if !stopping {
                        for arg in args {
                            let value: serde_json::Value = serde_json::from_str(&arg).unwrap();
                            assert_eq!(value["data"]["key"][0], "中🦀");
                            assert_eq!(value["data"]["key"][4], "😀");
                        }
                    }
                }
                if stopping {
                    assert!(!sse.contains("lookup"));
                    assert_eq!(sse.contains("终STOP"), surface == Surface::Messages);
                } else {
                    let id = if surface == Surface::Messages {
                        "toolu"
                    } else {
                        "call"
                    };
                    assert!(
                        sse.contains(&format!("{id}_7_0")) && sse.contains(&format!("{id}_7_1"))
                    );
                }
            }
        }
    }

    #[test]
    fn reasoning_and_native_call_cursors_round_trip_at_every_fragment() {
        let tokens = [
            (0, "thought"),
            (0, "<thi"),
            (0, "nk>quoted"),
            (4, END_THINK),
            (0, "answer\n\n<"),
            (5, DSML),
            (0, " calls>\n<"),
            (5, DSML),
            (0, " invoke name=\"loo"),
            (0, "kup\">\n<"),
            (5, DSML),
            (0, " parameter name=\"ena"),
            (0, "bled\" string=\"false\">tr"),
            (0, "ue</"),
            (5, DSML),
            (0, " parameter>"),
            (0, "\n</"),
            (5, DSML),
            (0, " invoke>\n</"),
            (5, DSML),
            (0, " calls>"),
        ];
        for mode in [PublishMode::Atomic, PublishMode::Incremental] {
            let execute = |moving| {
                let mut p = parser(mode, ParsePolicy::Strict);
                let mut events = Vec::new();
                let mut held = Vec::new();
                for (id, text) in tokens {
                    p.push(id, text, &mut events).unwrap();
                    held.push(p.holding());
                    if moving {
                        let saved = p.export_portable().unwrap();
                        p = parser(mode, ParsePolicy::Strict);
                        p.import_portable(&saved).unwrap();
                        assert_eq!(p.export_portable().unwrap(), saved);
                    }
                }
                p.finish(FinishReason::Eos, &mut events).unwrap();
                (events, held, p.usage())
            };
            let expected = execute(false);
            assert_eq!(execute(true), expected);
            assert_eq!(expected.1.contains(&true), mode == PublishMode::Atomic);
            assert!(keel_render::assemble(expected.0).iter().any(|e| matches!(e,
                OutputEvent::ToolCall { index: 0, payload: keel_render::ToolPayload::Function(v), .. }
                    if v == r#"{"enabled": true}"#)));
        }
    }

    #[test]
    fn strict_atomic_resume_binds_open_and_withheld_tools() {
        let make = || parser(PublishMode::Atomic, ParsePolicy::Strict);
        let mut source = make();
        let check = |p: &CompletionStream, path: &str| {
            let mut wire = p.export_portable().unwrap();
            make().import_portable(&wire).unwrap();
            let mut json: serde_json::Value = serde_json::from_str(&wire.payload).unwrap();
            *json.pointer_mut(path).unwrap() = "unbound".into();
            wire.payload = json.to_string();
            assert!(make().import_portable(&wire).is_err());
        };
        for (id, text) in [
            (4, END_THINK),
            (0, "\n\n<"),
            (5, DSML),
            (0, " calls>\n<"),
            (5, DSML),
            (0, " invoke name=\"lookup\">\n"),
        ] {
            source.push(id, text, &mut Vec::new()).unwrap();
        }
        check(&source, "/group/call/publisher/payload/0/name");
        for (id, text) in [(0, "</"), (5, DSML), (0, " invoke>\n")] {
            source.push(id, text, &mut Vec::new()).unwrap();
        }
        check(&source, "/group/withheld/0/ToolCall/tool/name");
    }

    #[test]
    fn strict_validation_uses_arguments_captured_before_the_move() {
        let make = || {
            let mut p = parser(PublishMode::Atomic, ParsePolicy::Strict);
            let schema = serde_json::json!({
                "type": "object", "properties": { "enabled": { "type": "boolean" } }
            });
            Arc::make_mut(&mut p.spec).effective_tools[0].validator = Some(Arc::new(
                keel_render::codec::compile_local_schema(&schema).unwrap(),
            ));
            p
        };
        let mut source = make();
        let mut events = Vec::new();
        for (id, text) in [
            (4, END_THINK),
            (0, "\n\n<"),
            (5, DSML),
            (0, " calls>\n<"),
            (5, DSML),
            (0, " invoke name=\"lookup\">\n<"),
            (5, DSML),
            (0, " parameter name=\"enabled\" string=\"false\">42</"),
            (5, DSML),
            (0, " parameter>\n</"),
            (5, DSML),
        ] {
            source.push(id, text, &mut events).unwrap();
        }
        assert!(source.holding());
        let mut target = make();
        target
            .import_portable(&source.export_portable().unwrap())
            .unwrap();
        let before = events.clone();
        let err = target.push(0, " invoke>\n", &mut events).unwrap_err();
        assert_eq!(err.code, SCHEMA);
        assert_eq!(events, before);
    }

    #[test]
    fn http_tool_response_survives_a_seal_between_two_link_producers() {
        use keel_gateway::{
            CancelGuard, GatewayHandler, GatewayResponse, HttpApiRequest, HttpConfig, HttpServer,
            ResponseStreamMux, ResponseTarget, ResponseWaiter, RouterBridge,
        };
        use keel_link::{CallOpts, Incoming, Link, LinkConfig, StreamOpts};
        use keel_multithread::{LaneConfig, Pool, PoolConfig};
        use keel_node::stream_bridge::{
            ATTACH_WRITER, AttachedWriter, ChunkQueue, EncodingChunkSink, PreparedWriter,
            SEAL_WRITER, WRITER_ATTACHED, handover,
        };
        use keel_protocol::Surface;
        use keel_router::{EncodedChunk, ReqId, ResponseHead, wire::RESPONSE_STREAM};
        use keel_runtime::{LoopConfig, Runtime, sync::oneshot};
        use keel_stream::{StreamConfig, StreamInit, StreamTable};
        use keel_tokenize::{TokenRole, Tokenizer};
        use std::io::{Read, Write};
        use std::time::{Duration, Instant};

        struct Handler(parking_lot::Mutex<Option<(ResponseWaiter, CancelGuard)>>);
        impl GatewayHandler for Handler {
            fn models(&self) -> Vec<String> {
                vec!["demo".into()]
            }
            fn handle<'a>(
                &'a self,
                _: HttpApiRequest,
            ) -> keel_gateway::BoxFuture<'a, GatewayResponse> {
                let (waiter, guard) = self.0.lock().take().unwrap();
                Box::pin(waiter.wait(guard))
            }
        }

        let tok = Tokenizer::from_json(
            &keel_tokenize::mock_tokenizer(&[
                BOS,
                EOS,
                THINK,
                END_THINK,
                DSML,
                super::super::tokens::IMAGE,
            ])
            .to_string(),
        )
        .unwrap();
        let init = || {
            let mut p = parser(PublishMode::Atomic, ParsePolicy::Strict);
            p.controls = Controls {
                bos: 256,
                eos: 257,
                thinking_start: 258,
                thinking_end: 259,
                dsml: 260,
                image: 261,
            };
            StreamInit {
                parser: Box::new(p),
                detokenizer: tok
                    .detokenizer(|id| {
                        if id >= 256 {
                            TokenRole::Control
                        } else {
                            TokenRole::Text
                        }
                    })
                    .unwrap(),
                stop: vec![],
            }
        };
        let prefix = tok.encode(&format!(
            "thought{END_THINK}hello{CALLS}{INVOKE} name=\"lookup\">\n{PARAM}enabled{PARAM_JSON}tr"
        )).unwrap();
        let suffix = tok
            .encode(&format!("ue</{DSML} parameter>\n{INVOKE_END}{CALLS_END}"))
            .unwrap();
        let target = ResponseTarget {
            req_id: 55,
            model: "demo".into(),
            envelope: keel_protocol::Envelope {
                surface: Surface::Chat,
                anthropic_version: None,
                anthropic_beta: None,
                include: None,
                reasoning_summary: None,
                reasoning_exclude: None,
                thinking_display: None,
                context_window_capped: false,
            },
            stream: true,
            include_usage: true,
            prompt_usage: Default::default(),
            created_at: Some(1_700_000_010),
        };
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("output")],
            ..Default::default()
        })
        .unwrap();
        let table = || StreamTable::new(&pool, pool.lane("output").unwrap());
        let wait = || {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let stats = pool.stats();
                let lane = stats.lane("output").unwrap();
                if lane.queued == 0 && lane.running == 0 {
                    break;
                }
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
        };
        let start = |streams: &mut StreamTable| {
            let queue = Arc::new(ChunkQueue::new());
            let sink = Arc::new(EncodingChunkSink::new(target.clone(), queue.clone()));
            let slot = streams.admit(55, init(), StreamConfig::standard(), sink.clone());
            assert!(slot.append(0, &prefix));
            streams.schedule();
            wait();
            (slot, queue, sink)
        };
        let mut continuous = table();
        let (reference, baseline, _) = start(&mut continuous);
        assert!(reference.finish_batch(0, &suffix, &[], FinishReason::Eos));
        continuous.schedule();
        wait();
        let expected = baseline.drain();
        assert_eq!(expected.iter().filter(|(_, f)| f.is_final).count(), 1);
        assert!(expected.iter().all(|(_, f)| !f.failed));

        let link = Link::new(LinkConfig {
            name: "http-test".into(),
            force_encode: true,
            ..Default::default()
        })
        .unwrap();
        let ingress = link.endpoint("gateway", Default::default()).unwrap();
        let addr = ingress.addr();
        let mut old = link.endpoint("old", Default::default()).unwrap();
        let mut new = link.endpoint("new", Default::default()).unwrap();
        let (mux, mut source) = ResponseStreamMux::new(link, ingress);
        let req = ReqId(55);
        let waiter = mux.register(req, Surface::Chat, true);
        mux.enable_movable(req, 3, old.addr(), Duration::from_secs(30), None)
            .unwrap();
        let guard = CancelGuard::new(
            req,
            Arc::new(RouterBridge::new(
                mux.clone(),
                old.addr(),
                Duration::from_secs(10),
            )),
        );
        guard.mark_submitted();
        let handler = Arc::new(Handler(parking_lot::Mutex::new(Some((waiter, guard)))));
        let rt = Runtime::builder()
            .add_loop(LoopConfig::thread("movable-http"))
            .build()
            .unwrap();
        let server = HttpServer::bind(HttpConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            ..Default::default()
        })
        .unwrap();
        let socket = server.local_addr();
        let (stop, stopped) = oneshot::channel::<()>();
        let task = rt.loops().next().unwrap().spawn_local(move || async move {
            server
                .serve(
                    handler,
                    Box::pin(async move {
                        let _ = stopped.await;
                    }),
                )
                .await
                .unwrap();
        });
        let mut client = std::net::TcpStream::connect(socket).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let body = r#"{"model":"demo","stream":true,"messages":[{"role":"user","content":"q"}]}"#;
        write!(client, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();

        let mut streams = table();
        let (old_slot, queue, sink) = start(&mut streams);
        let mut retained: std::collections::VecDeque<_> =
            queue.drain().into_iter().map(|(_, f)| f).collect();
        let first = retained.pop_front().unwrap();
        let h = first.head.unwrap();
        let mut tx = old
            .open_stream(
                addr,
                &RESPONSE_STREAM,
                ResponseHead {
                    req_id: req,
                    status_code: h.status,
                    content_type: h.content_type.into(),
                    is_stream: h.is_stream,
                },
                StreamOpts::default(),
            )
            .unwrap();
        tx.send(EncodedChunk {
            seq: first.seq,
            payload: first.payload.clone(),
            is_final: first.is_final,
            output_tokens: first.output_tokens,
            generated_tokens: first.generated_tokens,
            failed: first.failed,
        })
        .unwrap();
        source.poll();
        let mut wire = Vec::new();
        while !wire
            .windows(first.payload.len())
            .any(|w| w == first.payload)
        {
            let mut buf = [0; 1024];
            let n = client.read(&mut buf).unwrap();
            assert_ne!(n, 0);
            wire.extend_from_slice(&buf[..n]);
        }

        let factory = handover::factory_digest("demo", b"atomic-lookup");
        let pending = sink
            .begin_seal(&mut streams, 3, factory, 1, &mut retained)
            .unwrap();
        assert!(!old_slot.append(0, &suffix));
        let call = old
            .call(addr, &SEAL_WRITER, pending.request(), CallOpts::default())
            .unwrap();
        source.poll();
        let receipt = std::iter::from_fn(|| old.poll())
            .find_map(|incoming| match incoming {
                Incoming::Reply { call: id, result } if id == call => {
                    Some(result.unwrap().take(&SEAL_WRITER).unwrap().unwrap())
                }
                _ => None,
            })
            .unwrap();
        assert_eq!(receipt.accepted_seq, 1);
        drop(tx);
        let bytes = pending
            .seal_and_export(receipt)
            .unwrap()
            .to_bytes()
            .unwrap();
        let saved = handover::OutputCheckpoint::from_bytes(&bytes).unwrap();
        let prepared = PreparedWriter::restore(saved, factory, init(), 4).unwrap();
        mux.authorize_writer(req, 4, new.addr()).unwrap();
        let replacement = new
            .open_stream(
                addr,
                &ATTACH_WRITER,
                prepared.binding(),
                StreamOpts {
                    credit: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        source.poll();
        let ack = std::iter::from_fn(|| new.poll())
            .find_map(|incoming| match incoming {
                Incoming::Message(env) => Some(env.take(&WRITER_ATTACHED).unwrap()),
                _ => None,
            })
            .unwrap();
        let mut destination = table();
        let mut writer =
            AttachedWriter::attach(prepared, ack, replacement, &mut destination, queue).unwrap();
        assert!(writer.slot.finish_batch(0, &suffix, &[], FinishReason::Eos));
        destination.schedule();
        wait();
        let mut sent = 1;
        while !writer.is_closed() {
            assert_eq!(writer.flush(64, 1 << 20).unwrap(), 1);
            source.poll();
            sent += 1;
            assert!(sent <= expected.len());
        }
        assert_eq!(sent, expected.len());
        client.read_to_end(&mut wire).unwrap();
        let mut body = &wire[wire.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4..];
        for (_, frame) in expected {
            let size = body.windows(2).position(|w| w == b"\r\n").unwrap();
            let len =
                usize::from_str_radix(std::str::from_utf8(&body[..size]).unwrap(), 16).unwrap();
            body = &body[size + 2..];
            assert_eq!(&body[..len], frame.payload.as_slice());
            body = &body[len + 2..];
        }
        assert_eq!(body, b"0\r\n\r\n");
        let text = String::from_utf8(wire).unwrap();
        assert_eq!(text.matches("HTTP/1.1 200").count(), 1);
        assert_eq!(text.matches("[DONE]").count(), 1);
        assert!(text.contains("call_55_0"));
        assert!(text.ends_with("0\r\n\r\n"));
        let _ = stop.send(());
        drop(task);
        rt.shutdown();
    }

    #[test]
    fn import_keeps_undrained_recovery_and_rejects_wrong_policy() {
        let mut p = parser(PublishMode::Atomic, ParsePolicy::Compat);
        p.push(3, THINK, &mut Vec::new()).unwrap();
        let saved = p.export_portable().unwrap();
        let mut wrong = parser(PublishMode::Atomic, ParsePolicy::Strict);
        assert!(wrong.import_portable(&saved).is_err());
        let mut restored = parser(PublishMode::Atomic, ParsePolicy::Compat);
        restored.import_portable(&saved).unwrap();
        let mut diagnostics = Vec::new();
        restored.drain_recoveries(&mut diagnostics);
        restored.drain_recoveries(&mut diagnostics);
        assert_eq!(
            diagnostics,
            [ParseRecovery {
                code: SKIPPED,
                count: 1
            }]
        );
    }
}
