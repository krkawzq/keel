use std::{borrow::Cow, collections::HashSet};

use keel_protocol::ToolType;
use keel_render::{
    FinishReason, OutputError, OutputEvent, OutputSpec, ParsePolicy, PublishMode, ToolIdentity,
    ToolPayload, ToolPublisher, pyjson,
};
use serde_json::{Map, Value};

use super::{
    CALLS_END, CHOICE, INVALID_DSML, INVOKE, INVOKE_END, JSON_ARG, JsonPrefix, OPEN, PARAM,
    PARAM_JSON, PARAM_STOP, PARAM_STRING, Recoveries, SCHEMA, SYNTAX, TOOL_CALLS_END,
    TOOL_MISMATCH, error, held_suffix, marker, restore,
};

const NAME_END: &str = "\">\n";
const PARAM_TAG: &str = "<｜DSML｜ parameter";
const PARAM_CLOSE: &str = "</｜DSML｜ parameter>";
const FUNCTION_CALLS_END: &str = "</｜DSML｜ function_calls>";

fn tool_index(spec: &OutputSpec, name: &str) -> Option<usize> {
    let tools = &spec.effective_tools;
    let index = tools.partition_point(|tool| tool.model_name.as_str() < name);
    tools
        .get(index)
        .filter(|tool| tool.model_name == name)
        .map(|_| index)
}

enum TagProgress {
    NeedMore,
    Consumed,
    GroupEnd,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy)]
enum Phase {
    BetweenCalls,
    InvokeName,
    AfterName,
    BetweenParameters,
    ParameterName,
    Value,
    ValueEnd { quoted: bool },
}

type GroupDelimiter = &'static str;

#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub(super) struct Calls {
    #[serde(deserialize_with = "group_end")]
    end: GroupDelimiter,
    phase: Phase,
    header_checked: usize,
    textual: bool,
    index: usize,
    call: Option<Call>,
    opening: Option<bool>,
    newline: bool,
    skipping: bool,
    withheld: Vec<OutputEvent>,
}

fn group_end<'de, D: serde::Deserializer<'de>>(d: D) -> Result<&'static str, D::Error> {
    let spelling: String = serde::Deserialize::deserialize(d)?;
    [CALLS_END, TOOL_CALLS_END, FUNCTION_CALLS_END]
        .into_iter()
        .find(|end| *end == spelling)
        .ok_or_else(|| serde::de::Error::custom("invalid group delimiter"))
}

fn sorted_names<S: serde::Serializer>(names: &HashSet<String>, s: S) -> Result<S::Ok, S::Error> {
    let mut keys: Vec<_> = names.iter().collect();
    keys.sort_unstable();
    s.collect_seq(keys)
}

impl Calls {
    pub(super) fn valid_cursor(&self, pending: &str, spec: &OutputSpec) -> bool {
        let in_value = matches!(self.phase, Phase::Value | Phase::ValueEnd { .. });
        let parameter = self.call.as_ref().and_then(|call| call.parameter.as_ref());
        let compat = spec.parse_policy == ParsePolicy::Compat;
        let atomic = spec.publish == PublishMode::Atomic;
        if self.textual
            || !pending.is_char_boundary(self.header_checked)
            || self.index == usize::MAX
            || in_value != parameter.is_some()
            || self.withheld.len() != if atomic { self.index } else { 0 }
        {
            return false;
        }
        if compat {
            if matches!(
                self.phase,
                Phase::InvokeName | Phase::AfterName | Phase::ParameterName
            ) || (self.header_checked != 0 && (self.newline || in_value))
            {
                return false;
            }
        } else if self.call.is_none()
            != matches!(self.phase, Phase::BetweenCalls | Phase::InvokeName)
            || (self.header_checked != 0
                && !matches!(self.phase, Phase::InvokeName | Phase::ParameterName))
            || (!spec.parallel_tool_calls && self.index + usize::from(self.call.is_some()) > 1)
        {
            return false;
        }
        for (i, event) in self.withheld.iter().enumerate() {
            let OutputEvent::ToolCall {
                index,
                tool,
                payload,
            } = event
            else {
                return false;
            };
            if *index != i
                || !matches!(
                    (tool.kind, payload),
                    (ToolType::Function, ToolPayload::Function(_))
                        | (ToolType::Custom, ToolPayload::Custom(_))
                )
                || (!compat && !spec.effective_tools.iter().any(|t| t.identity == *tool))
            {
                return false;
            }
        }
        self.call.as_ref().is_none_or(|c| {
            let declared = c.tool.and_then(|i| spec.effective_tools.get(i));
            let valid = match declared {
                Some(t) => {
                    t.identity.kind == c.kind
                        && c.arguments.is_some()
                            == (c.kind == ToolType::Function && t.validator.is_some())
                }
                None => {
                    compat
                        && c.tool.is_none()
                        && c.kind == ToolType::Function
                        && c.arguments.is_none()
                }
            };
            valid
                && c.publisher.matches_call(
                    self.index,
                    spec.publish,
                    c.kind,
                    declared.map(|t| &t.identity),
                )
        })
    }

    pub(super) fn new(end: &'static str) -> Self {
        Self {
            end,
            phase: Phase::BetweenCalls,
            header_checked: 0,
            textual: false,
            index: 0,
            call: None,
            opening: None,
            newline: false,
            skipping: false,
            withheld: Vec::new(),
        }
    }

    pub(super) fn opening(relaxed: bool) -> Self {
        Self {
            opening: Some(relaxed),
            ..Self::new(CALLS_END)
        }
    }

    pub(super) fn read_text(
        pending: &mut &str,
        spec: &OutputSpec,
        events: &mut Vec<OutputEvent>,
    ) -> bool {
        // Reuse strict name, schema, parallelism and parameter checks.
        // A caller may discard all staged events even after the group closes.
        let mut strict = spec.clone();
        strict.parse_policy = ParsePolicy::Strict;
        let mut group = Self::new(CALLS_END);
        group.textual = true;
        matches!(
            group.feed(pending, &strict, events, &mut Recoveries::default()),
            Ok(true)
        )
    }

    pub(super) fn has_calls(&self) -> bool {
        self.index != 0
    }

    pub(super) fn in_value(&self) -> bool {
        matches!(self.phase, Phase::Value | Phase::ValueEnd { quoted: true })
    }

    fn close_call(
        &mut self,
        spec: &OutputSpec,
        events: &mut Vec<OutputEvent>,
        recovered: &mut Recoveries,
    ) -> Result<(), OutputError> {
        if let Some(call) = self.call.take() {
            if let Some(event) = call.finish(spec, events, recovered)? {
                self.withheld.push(event);
            }
            self.index = self.index.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn finish(
        &mut self,
        pending: &str,
        spec: &OutputSpec,
        reason: FinishReason,
        events: &mut Vec<OutputEvent>,
        recovered: &mut Recoveries,
    ) -> Result<(), OutputError> {
        if spec.publish == PublishMode::Atomic && reason != FinishReason::Eos {
            return Ok(());
        }
        let truncated = matches!(reason, FinishReason::Length | FinishReason::Abort);
        if let Some(call) = &mut self.call {
            if matches!(self.phase, Phase::Value | Phase::ValueEnd { .. }) {
                match self.phase {
                    Phase::Value => call.value(pending, events)?,
                    // The tag inside a JSON string needs the following line
                    // break to distinguish a delimiter from literal data.
                    Phase::ValueEnd { quoted: true } => call.value(PARAM_CLOSE, events)?,
                    _ => {}
                }
                call.end_parameter(events, recovered)?;
            }
            // Repair the JSON envelope without marking a truncated call complete.
            if truncated && call.kind == ToolType::Function {
                call.publisher.delta(events, |out| out.push('}'));
            }
        }
        if !truncated {
            self.close_call(spec, events, recovered)?;
            events.append(&mut self.withheld);
        }
        Ok(())
    }

    // Resynchronize only between parameters. Inside a value even a complete calls
    // terminator is user data. The DSML bars in these tags must be native tokens.
    fn header_end(&mut self, pending: &mut &str, recovered: &mut Recoveries) -> Option<usize> {
        if self.newline {
            self.newline = false;
            if pending.starts_with('\n') {
                *pending = &pending[1..];
            } else {
                recovered.record(SYNTAX);
                self.skipping = true;
            }
        }
        let starts = ["<｜DSML｜ ", "</｜DSML｜ "];
        let start = if self.header_checked > 0 {
            0
        } else {
            marker(pending, &starts).map_or_else(
                || pending.len() - held_suffix(pending, &starts),
                |(at, _)| at,
            )
        };
        if start != 0 {
            if !self.skipping {
                recovered.record(SYNTAX);
                self.skipping = true;
            }
            *pending = &pending[start..];
        }
        if !starts.iter().any(|tag| pending.starts_with(tag)) {
            return None;
        }
        self.skipping = false;
        // Scan each header once even when its name arrives a byte at a time.
        let from = self.header_checked.max(1);
        for (offset, ch) in pending[from..].match_indices(['<', '>']) {
            let at = from + offset;
            if ch == "<" {
                let rest = &pending[at..];
                if starts
                    .iter()
                    .any(|tag| tag.starts_with(rest) && *tag != rest)
                {
                    self.header_checked = at;
                    return None;
                }
                if !starts.iter().any(|tag| rest.starts_with(tag)) {
                    continue;
                }
            } else if (pending.starts_with(INVOKE) || pending.starts_with(PARAM_TAG))
                && !pending[..at].trim_end().ends_with(['"', '/'])
            {
                continue;
            }
            self.header_checked = 0;
            return Some(at);
        }
        self.header_checked = pending.len();
        None
    }

    fn compat_tag(
        &mut self,
        pending: &mut &str,
        spec: &OutputSpec,
        events: &mut Vec<OutputEvent>,
        recovered: &mut Recoveries,
    ) -> Result<TagProgress, OutputError> {
        let Some(at) = self.header_end(pending, recovered) else {
            return Ok(TagProgress::NeedMore);
        };
        // Even a malformed invocation starts a new argument scope.
        if pending.starts_with(INVOKE) && self.call.is_some() {
            recovered.record(SYNTAX);
            self.close_call(spec, events, recovered)?;
        }
        if pending.as_bytes()[at] == b'<' {
            recovered.record(SYNTAX);
            *pending = &pending[at..];
            return Ok(TagProgress::Consumed);
        }
        let tag = &pending[..=at];
        let body = &pending[..at];
        let empty = body.ends_with('/');
        let body = body.strip_suffix('/').unwrap_or(body).trim_end();
        self.newline = true;
        if let Some(relaxed) = self.opening.take() {
            let end = match tag {
                "<｜DSML｜ calls>" => Some(CALLS_END),
                "<｜DSML｜ tool_calls>" => Some(TOOL_CALLS_END),
                "<｜DSML｜ function_calls>" => {
                    recovered.record(SYNTAX);
                    Some(FUNCTION_CALLS_END)
                }
                _ => None,
            };
            if let Some(end) = end {
                self.end = end;
                *pending = &pending[at + 1..];
                return Ok(TagProgress::Consumed);
            }
            if !relaxed {
                recovered.record(OPEN);
            }
        }
        if matches!(tag, CALLS_END | TOOL_CALLS_END | FUNCTION_CALLS_END) {
            if self.call.is_some() {
                recovered.record(SYNTAX);
                self.close_call(spec, events, recovered)?;
            }
            if tag != self.end || self.index == 0 {
                recovered.record(SYNTAX);
            }
            events.append(&mut self.withheld);
            *pending = &pending[at + 1..];
            return Ok(TagProgress::GroupEnd);
        } else if tag == "</｜DSML｜ invoke>" {
            if self.call.is_none() {
                recovered.record(SYNTAX);
            }
            self.close_call(spec, events, recovered)?;
        } else if let Some((name, _)) = attributes(body, INVOKE, recovered) {
            if name.trim().is_empty() {
                recovered.record(SYNTAX);
                *pending = &pending[at + 1..];
                return Ok(TagProgress::Consumed);
            }
            let name = restored(name);
            let tool = tool_index(spec, &name);
            if tool.is_none() || !spec.tools_enabled() {
                recovered.record(TOOL_MISMATCH);
            }
            if self.index != 0 && !spec.parallel_tool_calls {
                recovered.record(TOOL_MISMATCH);
            }
            self.call = Some(Call::new(self.index, tool, &name, spec, events));
            if empty {
                recovered.record(SYNTAX);
                self.close_call(spec, events, recovered)?;
            }
        } else if let Some((key, string)) = attributes(body, PARAM_TAG, recovered)
            && let Some(call) = &mut self.call
        {
            if string.is_none() || key.is_empty() {
                recovered.record(SYNTAX);
            }
            call.begin_parameter(key, string, spec, events, recovered)?;
            if empty {
                recovered.record(SYNTAX);
                call.end_parameter(events, recovered)?;
            } else {
                self.phase = Phase::Value;
                self.newline = false;
            }
        } else {
            recovered.record(SYNTAX);
        }
        *pending = &pending[at + 1..];
        Ok(TagProgress::Consumed)
    }

    pub(super) fn feed(
        &mut self,
        pending: &mut &str,
        spec: &OutputSpec,
        events: &mut Vec<OutputEvent>,
        recovered: &mut Recoveries,
    ) -> Result<bool, OutputError> {
        let compat = spec.parse_policy == ParsePolicy::Compat;
        while !pending.is_empty() {
            if compat && !matches!(self.phase, Phase::Value | Phase::ValueEnd { .. }) {
                match self.compat_tag(pending, spec, events, recovered)? {
                    TagProgress::NeedMore => return Ok(false),
                    TagProgress::GroupEnd => return Ok(true),
                    TagProgress::Consumed => continue,
                }
            }
            let advance = match self.phase {
                Phase::BetweenCalls => {
                    if pending.starts_with(self.end) {
                        if self.index == 0 {
                            return Err(error(INVALID_DSML, "empty calls block"));
                        }
                        *pending = &pending[self.end.len()..];
                        events.append(&mut self.withheld);
                        return Ok(true);
                    }
                    let bare = self.textual && pending.starts_with(&INVOKE[1..]);
                    if bare || pending.starts_with(INVOKE) {
                        if !spec.tools_enabled() {
                            return Err(error(CHOICE, "tool output is disabled"));
                        }
                        if self.index != 0 && !spec.parallel_tool_calls {
                            return Err(error(CHOICE, "parallel tool calls are disabled"));
                        }
                        self.phase = Phase::InvokeName;
                        INVOKE.len() - usize::from(bare)
                    } else if self.end.starts_with(*pending) || INVOKE.starts_with(*pending) {
                        return Ok(false);
                    } else {
                        return Err(error(
                            INVALID_DSML,
                            "expected invocation header or group end",
                        ));
                    }
                }
                Phase::InvokeName => {
                    let Some((at, found)) = self.header(pending, &[NAME_END, self.end]) else {
                        return Ok(false);
                    };
                    if found != NAME_END {
                        return Err(error(INVALID_DSML, "expected invocation header"));
                    }
                    let name = pending[..at]
                        .strip_prefix(char::is_whitespace)
                        .and_then(|rest| rest.trim_start().strip_prefix("name=\""))
                        .filter(|name| {
                            !name.trim().is_empty()
                                && super::attribute_end(name).is_none()
                                && name.matches("::").count() <= 1
                        })
                        .ok_or_else(|| error(INVALID_DSML, "invalid invocation header"))?;
                    let name = restored(name);
                    let tool = tool_index(spec, &name).ok_or_else(|| {
                        error(
                            CHOICE,
                            "generated tool is outside the permitted tool choice",
                        )
                    })?;
                    self.call = Some(Call::new(self.index, Some(tool), &name, spec, events));
                    self.phase = Phase::AfterName;
                    at + NAME_END.len()
                }
                Phase::AfterName => {
                    self.phase = Phase::BetweenParameters;
                    usize::from(pending.starts_with('\n'))
                }
                Phase::BetweenParameters => {
                    if pending.starts_with(INVOKE_END) {
                        self.close_call(spec, events, recovered)?;
                        self.phase = Phase::BetweenCalls;
                        INVOKE_END.len()
                    } else if pending.starts_with(PARAM)
                        || self.textual && pending.starts_with(&PARAM[1..])
                    {
                        self.phase = Phase::ParameterName;
                        PARAM.len() - usize::from(!pending.starts_with('<'))
                    } else if INVOKE_END.starts_with(*pending) || PARAM.starts_with(*pending) {
                        return Ok(false);
                    } else {
                        return Err(error(
                            INVALID_DSML,
                            "expected parameter or invocation terminator",
                        ));
                    }
                }
                Phase::ParameterName => {
                    const UNTYPED: &str = "\">";
                    let headers = [PARAM_STRING, PARAM_JSON, PARAM_STOP, UNTYPED];
                    let count = if self.textual { 4 } else { 3 };
                    let Some((at, found)) = self.header(pending, &headers[..count]) else {
                        return Ok(false);
                    };
                    if found == PARAM_STOP {
                        return Err(error(INVALID_DSML, "invalid parameter header"));
                    }
                    if at == 0 || super::attribute_end(&pending[..at]).is_some() {
                        return Err(error(INVALID_DSML, "invalid parameter name"));
                    }
                    let call = self.call.as_mut().expect("open invocation");
                    call.begin_parameter(
                        &pending[..at],
                        (found != UNTYPED).then_some(found == PARAM_STRING),
                        spec,
                        events,
                        recovered,
                    )?;
                    self.phase = Phase::Value;
                    at + found.len()
                }
                Phase::Value => {
                    // The group terminator is literal data inside a parameter.
                    // Only a parameter close can return to the invocation grammar.
                    let found = pending.find(PARAM_CLOSE);
                    let ready = found
                        .unwrap_or_else(|| pending.len() - held_suffix(pending, &[PARAM_CLOSE]));
                    let call = self.call.as_mut().expect("open invocation");
                    call.value(&pending[..ready], events)?;
                    if found.is_none() {
                        *pending = &pending[ready..];
                        return Ok(false);
                    }
                    let end = ready + PARAM_CLOSE.len();
                    let quoted = !pending[end..].starts_with(['\n', '\r']) && call.quoted_close();
                    if compat && !quoted {
                        call.end_parameter(events, recovered)?;
                        self.phase = Phase::BetweenParameters;
                        self.newline = true;
                    } else {
                        self.phase = Phase::ValueEnd { quoted };
                    }
                    end
                }
                Phase::ValueEnd { quoted } => {
                    let call = self.call.as_mut().expect("open invocation");
                    if pending.starts_with('\n') {
                        call.end_parameter(events, recovered)?;
                        self.phase = Phase::BetweenParameters;
                        1
                    } else if quoted && !pending.starts_with('\r') {
                        // A literal newline cannot occur inside a JSON string.
                        // Without one, the tag can be part of a key or value.
                        call.value(PARAM_CLOSE, events)?;
                        self.phase = Phase::Value;
                        0
                    } else if compat {
                        call.end_parameter(events, recovered)?;
                        self.phase = Phase::BetweenParameters;
                        self.newline = true;
                        0
                    } else {
                        return Err(error(INVALID_DSML, "invalid parameter terminator"));
                    }
                }
            };
            *pending = &pending[advance..];
        }
        Ok(false)
    }

    fn header(&mut self, pending: &str, markers: &[&'static str]) -> Option<(usize, &'static str)> {
        let tail = &pending[self.header_checked..];
        if let Some((at, mark)) = marker(tail, markers) {
            let offset = self.header_checked + at;
            self.header_checked = 0;
            Some((offset, mark))
        } else {
            self.header_checked = pending.len() - held_suffix(tail, markers);
            None
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct Call {
    tool: Option<usize>,
    #[serde(serialize_with = "sorted_names")]
    names: HashSet<String>,
    publisher: ToolPublisher,
    // The strict validator needs the decoded object at invoke end.
    arguments: Option<Result<Map<String, Value>, ()>>,
    parameter: Option<Parameter>,
    #[serde(with = "keel_render::tool_kind")]
    kind: ToolType,
}

impl Call {
    fn new(
        index: usize,
        tool: Option<usize>,
        name: &str,
        spec: &OutputSpec,
        events: &mut Vec<OutputEvent>,
    ) -> Self {
        let output_tool = tool.map(|id| &spec.effective_tools[id]);
        let unknown;
        let identity = if let Some(tool) = output_tool {
            &tool.identity
        } else {
            unknown = ToolIdentity {
                kind: ToolType::Function,
                name: name.to_owned(),
                namespace: None,
            };
            &unknown
        };
        let mut call = Self {
            tool,
            names: HashSet::new(),
            publisher: ToolPublisher::new(index, identity, spec.publish, events),
            arguments: (identity.kind == ToolType::Function
                && output_tool.is_some_and(|tool| tool.validator.is_some()))
            .then(|| Ok(Map::new())),
            parameter: None,
            kind: identity.kind,
        };
        if call.kind == ToolType::Function {
            call.publisher.delta(events, |out| out.push('{'));
        }
        call
    }

    fn begin_parameter(
        &mut self,
        key: &str,
        string: Option<bool>,
        spec: &OutputSpec,
        events: &mut Vec<OutputEvent>,
        recovered: &mut Recoveries,
    ) -> Result<(), OutputError> {
        let key = restored(key);
        let compat = spec.parse_policy == ParsePolicy::Compat;
        if self.names.contains(key.as_ref()) {
            if !compat {
                return Err(error(INVALID_DSML, "duplicate tool parameter"));
            }
            recovered.record(SYNTAX);
            // A published member cannot be retracted. Keep the first occurrence
            // so clients and schema validation agree on its value.
            self.parameter = Some(Parameter {
                key: None,
                value: ParameterValue::Discard((string != Some(true)).then(JsonPrefix::default)),
            });
            return Ok(());
        }
        if self.kind == ToolType::Custom
            && (key != "input" || string != Some(true) || !self.names.is_empty())
        {
            if !compat {
                return Err(error(
                    INVALID_DSML,
                    "custom tool requires a single string input parameter",
                ));
            }
            recovered.record(SYNTAX);
        }
        if !compat
            && self.kind == ToolType::Function
            && let Some(tool) = self.tool.map(|id| &spec.effective_tools[id])
            && tool.validator.is_some()
            && tool
                .closed_keys
                .as_ref()
                .is_some_and(|keys| !keys.contains(key.as_ref()))
        {
            return Err(error(SCHEMA, "generated arguments violate the tool schema"));
        }
        let strict = self.arguments.as_ref().is_some_and(Result::is_ok);
        if self.kind == ToolType::Function {
            let separate = !self.names.is_empty();
            self.publisher.delta(events, |out| {
                if separate {
                    out.push_str(", ");
                }
                out.push('"');
                pyjson::dump_string_content(&key, out);
                out.push_str("\": ");
                if string == Some(true) {
                    out.push('"');
                }
            });
        }
        self.parameter = Some(Parameter {
            key: strict.then(|| key.to_string()),
            value: if string == Some(true) || self.kind == ToolType::Custom {
                ParameterValue::Text {
                    decoded: strict.then(String::new),
                    repaired: false,
                }
            } else if compat || string.is_none() {
                // The value may need quoting. Once a raw prefix is on the wire
                // there is no way to repair an invalid or truncated JSON atom.
                ParameterValue::Buffered {
                    raw: String::new(),
                    infer: string.is_none(),
                    prefix: JsonPrefix::object_member(),
                }
            } else {
                ParameterValue::Json {
                    prefix: JsonPrefix::object_member(),
                    raw: strict.then(String::new),
                }
            },
        });
        self.names.insert(key.into_owned());
        Ok(())
    }

    fn quoted_close(&mut self) -> bool {
        let prefix = match &mut self.parameter.as_mut().expect("open parameter").value {
            ParameterValue::Json { prefix, .. } | ParameterValue::Discard(Some(prefix)) => prefix,
            ParameterValue::Buffered { prefix, .. } => prefix,
            _ => return false,
        };
        prefix.clone().feed(PARAM_CLOSE)
    }

    fn value(&mut self, text: &str, events: &mut Vec<OutputEvent>) -> Result<(), OutputError> {
        if text.is_empty() {
            return Ok(());
        }
        let text = restored(text);
        let parameter = self.parameter.as_mut().expect("open parameter");
        let escape = match &mut parameter.value {
            ParameterValue::Discard(prefix) => {
                // Ignore duplicate values but still recognize quoted tags
                // without buffering a second copy of the argument.
                if let Some(prefix) = prefix {
                    prefix.feed(&text);
                }
                return Ok(());
            }
            ParameterValue::Text { decoded, .. } => {
                if let Some(decoded) = decoded {
                    decoded.push_str(&text);
                }
                self.kind == ToolType::Function
            }
            ParameterValue::Buffered { raw, prefix, infer } => {
                raw.push_str(&text);
                // A rejected JSON prefix cannot become valid by appending bytes.
                // Commit the opening quote now and stream escapes from here on.
                if !prefix.feed(&text) {
                    self.publisher.delta(events, |out| {
                        out.push('"');
                        pyjson::dump_string_content(raw, out);
                    });
                    parameter.value = ParameterValue::Text {
                        decoded: parameter.key.as_ref().map(|_| std::mem::take(raw)),
                        repaired: !*infer,
                    };
                }
                return Ok(());
            }
            ParameterValue::Json { prefix, raw } => {
                if !prefix.feed(&text) {
                    return Err(error(INVALID_DSML, "invalid JSON tool parameter"));
                }
                if let Some(raw) = raw {
                    raw.push_str(&text);
                }
                false
            }
        };
        self.publisher.delta(events, |out| {
            if escape {
                pyjson::dump_string_content(&text, out);
            } else {
                out.push_str(&text);
            }
        });
        Ok(())
    }

    fn end_parameter(
        &mut self,
        events: &mut Vec<OutputEvent>,
        recovered: &mut Recoveries,
    ) -> Result<(), OutputError> {
        let Parameter { key, value } = self.parameter.take().expect("open parameter");
        let value = match value {
            ParameterValue::Discard(_) => return Ok(()),
            ParameterValue::Text { decoded, repaired } => {
                if repaired {
                    recovered.record(JSON_ARG);
                }
                if self.kind == ToolType::Function {
                    self.publisher.delta(events, |out| out.push('"'));
                }
                decoded.map(Value::String).map(Ok)
            }
            ParameterValue::Buffered { raw, infer, prefix } => {
                if prefix.is_complete() {
                    self.publisher.delta(events, |out| out.push_str(&raw));
                    key.as_ref().map(|_| JsonPrefix::decode(&raw).ok_or(()))
                } else {
                    if !infer {
                        recovered.record(JSON_ARG);
                    }
                    self.publisher.delta(events, |out| {
                        out.push('"');
                        pyjson::dump_string_content(&raw, out);
                        out.push('"');
                    });
                    key.as_ref().map(|_| Ok(Value::String(raw)))
                }
            }
            ParameterValue::Json { raw, prefix } => {
                if !prefix.is_complete() {
                    return Err(error(INVALID_DSML, "invalid JSON tool parameter"));
                }
                raw.map(|text| JsonPrefix::decode(&text).ok_or(()))
            }
        };
        if let (Some(key), Some(value), Some(arguments)) = (key, value, &mut self.arguments) {
            match (arguments.as_mut(), value) {
                (Ok(arguments), Ok(value)) => {
                    arguments.insert(key, value);
                }
                _ => *arguments = Err(()),
            }
        }
        Ok(())
    }

    fn finish(
        mut self,
        spec: &OutputSpec,
        events: &mut Vec<OutputEvent>,
        recovered: &mut Recoveries,
    ) -> Result<Option<OutputEvent>, OutputError> {
        if self.kind == ToolType::Custom && self.names.is_empty() {
            if spec.parse_policy == ParsePolicy::Strict {
                return Err(error(
                    INVALID_DSML,
                    "custom tool requires a single string input parameter",
                ));
            }
            recovered.record(SYNTAX);
        }
        if let Some(validator) = self
            .tool
            .and_then(|id| spec.effective_tools[id].validator.as_ref())
            && let Some(arguments) = self.arguments.take()
        {
            let result = arguments
                .map_err(|()| error(INVALID_DSML, "invalid JSON tool arguments"))
                .and_then(|args| {
                    keel_render::codec::valid(validator, &Value::Object(args))
                        .then_some(())
                        .ok_or_else(|| error(SCHEMA, "generated arguments violate the tool schema"))
                });
            if let Err(err) = result {
                if spec.parse_policy == ParsePolicy::Strict {
                    return Err(err);
                }
                recovered.record(TOOL_MISMATCH);
            }
        }
        if self.kind == ToolType::Function {
            self.publisher.delta(events, |out| out.push('}'));
        }
        Ok(self.publisher.finish(events))
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct Parameter {
    key: Option<String>,
    value: ParameterValue,
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
enum ParameterValue {
    Discard(Option<JsonPrefix>),
    Text {
        decoded: Option<String>,
        repaired: bool,
    },
    Json {
        prefix: JsonPrefix,
        raw: Option<String>,
    },
    Buffered {
        raw: String,
        infer: bool,
        prefix: JsonPrefix,
    },
}

fn attributes<'a>(
    body: &'a str,
    tag: &str,
    recovered: &mut Recoveries,
) -> Option<(&'a str, Option<bool>)> {
    let header = body.strip_prefix(tag)?.strip_suffix('"')?;
    if !header.starts_with(char::is_whitespace) && !header.starts_with("name=\"") {
        return None;
    }
    let mut attrs = header.trim_start();
    let mut name = None;
    let mut string = None;
    let mut relaxed = !header.starts_with(" name=\"");
    while !attrs.is_empty() {
        let (attr, rest) = split_attributes(attrs);
        attrs = rest;
        if let Some(value) = attr.strip_prefix("name=\"")
            && name.is_none()
        {
            name = Some(value);
        } else if tag == PARAM_TAG && string.is_none() && attr == "string=\"true" {
            string = Some(true);
        } else if tag == PARAM_TAG && string.is_none() && attr == "string=\"false" {
            string = Some(false);
        } else {
            relaxed = true;
        }
    }
    let name = name?;
    if relaxed {
        recovered.record(SYNTAX);
    }
    Some((name, string))
}

fn split_attributes(header: &str) -> (&str, &str) {
    if let Some(at) = super::attribute_end(header) {
        return (&header[..at], header[at + 1..].trim_start());
    }
    (header, "")
}

fn restored(text: &str) -> Cow<'_, str> {
    if text.contains('\0') {
        Cow::Owned(restore(text))
    } else {
        Cow::Borrowed(text)
    }
}
