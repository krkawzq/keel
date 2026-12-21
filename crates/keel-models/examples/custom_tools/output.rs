//! ByteLevel markers may straddle tokens. Inside JSON, only the JSON grammar
//! can identify the end of a value, even when a string contains a closing tag.
#[path = "output/call.rs"]
mod call;
#[cfg(test)]
#[path = "output/tests.rs"]
mod tests;

use std::sync::Arc;

use keel_models::custom::output::{JsonPrefix, held_suffix, marker};
use keel_render::{
    FinishReason, OutputError, OutputEvent, OutputParser, OutputSpec, PublishMode,
    ResponseFormatSpec, Usage, codec::compile_local_schema,
};

const THINK: &str = "<think>";
const END_THINK: &str = "</think>";
const CALL: &str = "<tool_call>";
const END_CALL: &str = "</tool_call>";
const CHOICE: &str = "tool_choice_violation";
const INVALID: &str = "invalid_tool_call";

fn error(code: &'static str, message: &'static str) -> OutputError {
    OutputError {
        code,
        message,
        internal: false,
    }
}

use keel_render::codec::valid;

pub(super) fn parser(spec: &OutputSpec, eos: u32) -> Box<dyn OutputParser> {
    Box::new(Parser {
        spec: Arc::new(spec.clone()),
        eos,
        state: if spec.starts_in_reasoning {
            State::Reasoning
        } else {
            State::Start
        },
        pending: String::new(),
        calls: 0,
        withheld: Vec::new(),
        terminal: false,
        finished: false,
        usage: Usage::default(),
    })
}

#[derive(Clone)]
enum State {
    Start,
    Reasoning,
    Content,
    Json(JsonPrefix, String),
    Call(call::Call),
    AfterCall,
}

#[derive(Clone)]
struct Parser {
    spec: Arc<OutputSpec>,
    eos: u32,
    state: State,
    pending: String,
    calls: usize,
    withheld: Vec<OutputEvent>,
    terminal: bool,
    finished: bool,
    usage: Usage,
}

impl Parser {
    fn feed(&mut self, piece: &str, events: &mut Vec<OutputEvent>) -> Result<(), OutputError> {
        let mut joined = std::mem::take(&mut self.pending);
        let mut text = if joined.is_empty() {
            piece
        } else {
            joined.push_str(piece);
            &joined
        };
        while !text.is_empty() {
            match &mut self.state {
                State::Call(call) => {
                    if !call.feed(
                        &mut text,
                        &self.spec,
                        self.calls,
                        events,
                        &mut self.withheld,
                    )? {
                        break;
                    }
                    self.calls += 1;
                    self.state = State::AfterCall;
                    continue;
                }
                State::Json(prefix, body) => {
                    if !prefix.feed(text) {
                        return Err(error("invalid_json", "invalid structured response"));
                    }
                    body.push_str(text);
                    return Ok(());
                }
                State::AfterCall => text = text.trim_start(),
                State::Start | State::Content if self.spec.response_format.is_some() => {
                    text = text.trim_start();
                    if !text.is_empty() && !text.starts_with('<') {
                        self.state = State::Json(JsonPrefix::default(), String::new());
                        continue;
                    }
                }
                _ => {}
            }

            let markers: &[&str] = if matches!(self.state, State::Reasoning) {
                &[END_THINK]
            } else {
                &[THINK, END_THINK, CALL, END_CALL]
            };
            let next = marker(text, markers);
            let len = next.map_or_else(|| text.len() - held_suffix(text, markers), |(at, _)| at);
            if len > 0 {
                let plain = text[..len].to_owned();
                match self.state {
                    State::Reasoning => events.push(OutputEvent::Reasoning(plain)),
                    State::AfterCall => {
                        return Err(error(INVALID, "unexpected text after tool call"));
                    }
                    _ if self.spec.response_format.is_some() => {
                        return Err(error("invalid_json", "expected a structured response"));
                    }
                    _ => {
                        events.push(OutputEvent::Content(plain));
                        self.state = State::Content;
                    }
                }
                text = &text[len..];
            }
            let Some((_, tag)) = next else { break };
            text = &text[tag.len()..];
            self.state = match tag {
                THINK if matches!(self.state, State::Start) && self.spec.thinking => {
                    State::Reasoning
                }
                END_THINK if matches!(self.state, State::Reasoning) => State::Content,
                CALL => {
                    if !self.spec.tools_enabled() {
                        return Err(error(CHOICE, "tool output is disabled"));
                    }
                    if self.calls > 0 && !self.spec.parallel_tool_calls {
                        return Err(error(CHOICE, "parallel tool calls are disabled"));
                    }
                    State::Call(call::Call::default())
                }
                _ => return Err(error("unexpected_control", "unexpected output marker")),
            };
        }
        self.pending.push_str(text);
        Ok(())
    }

    fn complete(
        &mut self,
        reason: FinishReason,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if reason == FinishReason::Abort {
            return Ok(());
        }
        let complete = reason == FinishReason::Eos || self.terminal;
        if complete {
            self.spec.check_tool_choice(self.calls > 0)?;
        }
        match &mut self.state {
            State::Call(_) if complete => return Err(error(INVALID, "incomplete tool call")),
            State::Reasoning if complete => {
                return Err(error("missing_thinking_end", "unterminated reasoning"));
            }
            State::AfterCall if self.pending.is_empty() => events.append(&mut self.withheld),
            State::AfterCall if complete => {
                return Err(error(INVALID, "incomplete trailing tool marker"));
            }
            State::Json(prefix, body) if complete || prefix.is_complete() => {
                validate_response(self.spec.response_format.as_ref().unwrap(), body)?;
                events.push(OutputEvent::Content(std::mem::take(body)));
            }
            State::Start | State::Content if self.spec.response_format.is_some() && complete => {
                return Err(error("invalid_json", "missing structured response"));
            }
            State::Start | State::Content if !self.pending.is_empty() => {
                // A lone less-than sign can be ordinary prose. Longer suffixes
                // are reserved marker prefixes, including at a length limit.
                if self.pending == "<" {
                    events.push(OutputEvent::Content(std::mem::take(&mut self.pending)));
                } else if complete {
                    return Err(error("unexpected_control", "incomplete output marker"));
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn validate_response(format: &ResponseFormatSpec, body: &str) -> Result<(), OutputError> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|_| error("invalid_json", "incomplete structured response"))?;
    let matches = match format {
        ResponseFormatSpec::JsonObject => value.is_object(),
        ResponseFormatSpec::JsonSchema { schema, .. } => {
            let validator = serde_json::to_value(schema)
                .ok()
                .and_then(|schema| compile_local_schema(&schema).ok())
                .ok_or_else(|| error("invalid_schema", "cannot compile response schema"))?;
            valid(&validator, &value)
        }
    };
    if !matches {
        return Err(error(
            "response_format_violation",
            "response violates the requested format",
        ));
    }
    Ok(())
}

impl OutputParser for Parser {
    fn diagnostic_codes(&self) -> &'static [&'static str] {
        &[
            "unexpected_control",
            "missing_thinking_end",
            "token_text_mismatch",
            "trailing_output",
            "invalid_schema",
            "invalid_json",
        ]
    }

    fn push(
        &mut self,
        token: u32,
        text: &str,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if self.finished || self.terminal {
            return Err(error(
                "trailing_output",
                "unexpected output after completion",
            ));
        }
        self.terminal = token == self.eos;
        let piece = if self.terminal {
            keel_render::control_prefix(text, "<end>").ok_or(OutputError {
                code: "token_text_mismatch",
                message: "expected terminal token spelling",
                internal: true,
            })?
        } else {
            text
        };
        let before = events.len();
        keel_render::emit_checked(events, |events| self.feed(piece, events))?;
        if !self.terminal {
            self.usage.completion_tokens += 1;
            let reasoning = matches!(self.state, State::Reasoning)
                || events[before..]
                    .iter()
                    .any(|e| matches!(e, OutputEvent::Reasoning(_)));
            self.usage.reasoning_tokens += usize::from(reasoning);
        }
        Ok(())
    }

    fn finish(
        &mut self,
        reason: FinishReason,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if !self.finished {
            self.complete(reason, events)?;
            self.finished = true;
        }
        Ok(())
    }

    fn snapshot(&self) -> Box<dyn OutputParser> {
        Box::new(self.clone())
    }

    fn holding(&self) -> bool {
        !self.finished
            && self.spec.publish == PublishMode::Atomic
            && (matches!(
                self.state,
                State::Call(_) | State::AfterCall | State::Json(..)
            ) || (!self.pending.is_empty()
                && CALL.starts_with(&self.pending)
                && !matches!(self.state, State::Reasoning)))
    }

    fn usage(&self) -> Usage {
        self.usage
    }
}
