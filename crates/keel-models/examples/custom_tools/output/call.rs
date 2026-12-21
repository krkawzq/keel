//! The template puts the name first so the parser can resolve the tool before
//! publishing any part of its argument object.
use super::{
    CHOICE, END_CALL, INVALID, JsonPrefix, OutputError, OutputEvent, OutputSpec, PublishMode,
    error, valid,
};
use keel_render::ToolPublisher;

enum Part {
    Literal(&'static str),
    Name,
    Arguments,
}

use Part::*;
const FORM: &[Part] = &[
    Literal("{"),
    Literal("\"name\""),
    Literal(":"),
    Name,
    Literal(","),
    Literal("\"arguments\""),
    Literal(":"),
    Arguments,
    Literal("}"),
    Literal(END_CALL),
];

#[derive(Clone, Default)]
pub(super) struct Call {
    part: usize,
    tool: usize,
    prefix: JsonPrefix,
    raw: String,
    publisher: Option<ToolPublisher>,
}

impl Call {
    /// Leaves a split literal in the caller's marker buffer. JSON values are
    /// consumed incrementally so each byte of a long argument is scanned once.
    pub(super) fn feed(
        &mut self,
        input: &mut &str,
        spec: &OutputSpec,
        index: usize,
        events: &mut Vec<OutputEvent>,
        withheld: &mut Vec<OutputEvent>,
    ) -> Result<bool, OutputError> {
        let incremental = spec.publish == PublishMode::Incremental;
        while let Some(part) = FORM.get(self.part) {
            if self.raw.is_empty() || matches!(part, Literal(_)) {
                *input = input.trim_start_matches([' ', '\t', '\r', '\n']);
            }
            if input.is_empty() {
                return Ok(false);
            }
            if let Literal(token) = part {
                let Some(rest) = input.strip_prefix(*token) else {
                    if token.starts_with(*input) {
                        return Ok(false);
                    }
                    return Err(error(
                        INVALID,
                        "expected name followed by arguments and closing tag",
                    ));
                };
                *input = rest;
            } else {
                let start = if matches!(part, Name) { '"' } else { '{' };
                if self.raw.is_empty() && !input.starts_with(start) {
                    return Err(error(INVALID, "expected string name and object arguments"));
                }

                let mut n = 0;
                for ch in input.chars() {
                    let end = n + ch.len_utf8();
                    if !self.prefix.feed(&input[n..end]) {
                        return Err(error(INVALID, "invalid JSON in tool call"));
                    }
                    n = end;
                    if self.prefix.is_complete() {
                        break;
                    }
                }
                let (delta, rest) = input.split_at(n);
                *input = rest;
                self.raw.push_str(delta);
                if incremental && matches!(part, Arguments) {
                    self.publisher
                        .as_mut()
                        .expect("name before arguments")
                        .delta(events, |out| out.push_str(delta));
                }
                if !self.prefix.is_complete() {
                    return Ok(false);
                }
                self.prefix = JsonPrefix::default();
                if matches!(part, Name) {
                    let name: String = serde_json::from_str(&self.raw)
                        .map_err(|_| error(INVALID, "invalid tool name"))?;
                    self.raw.clear();
                    self.tool = spec
                        .effective_tools
                        .iter()
                        .position(|t| t.model_name == name)
                        .ok_or_else(|| error(CHOICE, "tool name outside the allowed set"))?;
                    self.publisher = Some(ToolPublisher::new(
                        index,
                        &spec.effective_tools[self.tool].identity,
                        spec.publish,
                        events,
                    ));
                } else {
                    let value = serde_json::from_str(&self.raw)
                        .map_err(|_| error(INVALID, "invalid tool arguments"))?;
                    if let Some(schema) = &spec.effective_tools[self.tool].validator
                        && !valid(schema, &value)
                    {
                        return Err(error(
                            "tool_schema_violation",
                            "arguments violate the tool schema",
                        ));
                    }
                }
            }
            self.part += 1;
        }
        let mut publisher = self.publisher.take().expect("complete tool call");
        if !incremental {
            publisher.delta(events, |out| *out = std::mem::take(&mut self.raw));
        }
        if let Some(call) = publisher.finish(events) {
            withheld.push(call);
        }
        Ok(true)
    }
}
