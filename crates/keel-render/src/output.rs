mod json_prefix;
mod parse;
pub use json_prefix::JsonPrefix;
pub use parse::{TextOutput, ToolPublisher, control_prefix, emit_checked, held_suffix, marker};

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use keel_protocol::{Json, ToolType};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormatSpec {
    JsonObject,
    JsonSchema { schema: Json, strict: bool },
}

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolChoiceSpec {
    #[default]
    None,
    Auto,
    Required,
}

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ToolIdentity {
    #[serde(with = "tool_kind")]
    pub kind: ToolType,
    pub name: String,
    pub namespace: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OutputTool {
    pub model_name: String,
    pub identity: ToolIdentity,
    pub validator: Option<Arc<jsonschema::Validator>>,
    /// Keys permitted by the strict schema's top-level closed object, when known.
    pub closed_keys: Option<Arc<HashSet<String>>>,
}

impl PartialEq for OutputTool {
    fn eq(&self, other: &Self) -> bool {
        self.model_name == other.model_name
            && self.identity == other.identity
            && self.closed_keys == other.closed_keys
            && match (&self.validator, &other.validator) {
                (None, None) => true,
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                _ => false,
            }
    }
}

/// How validated tool calls are published.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PublishMode {
    /// Tool calls stream as `ToolCallStart` / `ToolCallDelta` / `ToolCallEnd` as soon as each
    /// prefix validates; checks that need the whole call run when the call closes.
    #[default]
    Incremental,
    /// A tool call group is withheld until it closes and validates, then published as
    /// `ToolCall` events.
    Atomic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParsePolicy {
    /// Recover from malformed model output and report diagnostics without interrupting delivery.
    #[default]
    Compat,
    /// Reject malformed output with an OutputError.
    Strict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseRecovery {
    pub code: &'static str,
    pub count: u32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct OutputSpec {
    pub thinking: bool,
    pub starts_in_reasoning: bool,
    pub starts_in_tool_calls: bool,
    pub parse_policy: ParsePolicy,
    pub tool_choice: ToolChoiceSpec,
    pub response_format: Option<ResponseFormatSpec>,
    pub effective_tools: Vec<OutputTool>,
    pub parallel_tool_calls: bool,
    pub publish: PublishMode,
}

impl OutputSpec {
    /// Call only at a complete response boundary. A length cutoff may still be mid-call.
    pub fn check_tool_choice(&self, generated_call: bool) -> Result<(), OutputError> {
        if !generated_call && self.tool_choice == ToolChoiceSpec::Required {
            return Err(OutputError {
                code: "tool_choice_violation",
                message: "required tool call was not generated",
                internal: false,
            });
        }
        Ok(())
    }

    pub fn tools_enabled(&self) -> bool {
        self.tool_choice != ToolChoiceSpec::None && !self.effective_tools.is_empty()
    }
}

pub mod tool_kind {
    use super::*;
    use crate::codec::SerializedToolType;

    pub fn serialize<S: serde::Serializer>(kind: &ToolType, s: S) -> Result<S::Ok, S::Error> {
        SerializedToolType::from(*kind).serialize(s)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<ToolType, D::Error> {
        SerializedToolType::deserialize(d).map(Into::into)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CheckpointError {
    #[error("component does not support portable output")]
    Unsupported,
    #[error("incompatible output factory or codec")]
    Incompatible,
    #[error("invalid output checkpoint")]
    Invalid,
    #[error("output checkpoint exceeds its byte budget")]
    TooLarge,
    #[error("output producer or feedback is still active")]
    Busy,
    #[error("output has already terminated")]
    Terminal,
    #[error("stale output writer")]
    Fenced,
}

fn write_checkpoint<W: std::io::Write>(
    value: &impl Serialize,
    writer: W,
    limit: usize,
) -> Result<W, CheckpointError> {
    struct Budget<W>(W, usize);
    impl<W: std::io::Write> std::io::Write for Budget<W> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.1 = self
                .1
                .checked_sub(bytes.len())
                .ok_or_else(|| std::io::Error::other("checkpoint size"))?;
            self.0.write_all(bytes)?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.0.flush()
        }
    }
    let mut out = Budget(writer, limit);
    serde_json::to_writer(&mut out, value).map_err(|e| {
        if e.is_io() {
            CheckpointError::TooLarge
        } else {
            CheckpointError::Invalid
        }
    })?;
    Ok(out.0)
}

/// Preflight byte budgets before cloning large queues. The enclosing JSON
/// layer enforces structural limits on the complete record.
pub fn check_checkpoint_size(value: &impl Serialize, limit: usize) -> Result<(), CheckpointError> {
    write_checkpoint(value, std::io::sink(), limit).map(drop)
}

/// Compare canonical bytes without materializing a second wire image.
pub fn check_checkpoint_encoding(
    value: &impl Serialize,
    expected: &str,
) -> Result<(), CheckpointError> {
    struct Compare<'a>(&'a [u8]);
    impl std::io::Write for Compare<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .strip_prefix(bytes)
                .ok_or_else(|| std::io::Error::other("noncanonical checkpoint"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut cursor = Compare(expected.as_bytes());
    serde_json::to_writer(&mut cursor, value).map_err(|_| CheckpointError::Invalid)?;
    if cursor.0.is_empty() {
        Ok(())
    } else {
        Err(CheckpointError::Invalid)
    }
}

/// Bound the serialized payload while writing, including JSON escaping.
pub fn checkpoint_json(value: &impl Serialize, limit: usize) -> Result<String, CheckpointError> {
    let bytes = write_checkpoint(value, Vec::new(), limit)?;
    let json = String::from_utf8(bytes).map_err(|_| CheckpointError::Invalid)?;
    check_checkpoint_json(&json, limit)?;
    Ok(json)
}

/// Bound dense arrays and nested maps before serde allocates a tree. Escaped
/// inner codecs have their own limits when decoded. Serde checks syntax.
pub fn check_checkpoint_json(json: &str, limit: usize) -> Result<(), CheckpointError> {
    if json.len() > limit {
        return Err(CheckpointError::TooLarge);
    }
    let mut quoted = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut entries = 0usize;
    for byte in json.bytes() {
        if escaped {
            escaped = false;
        } else if byte == b'"' {
            quoted = !quoted;
        } else if quoted {
            escaped = byte == b'\\';
        } else {
            match byte {
                b'[' | b'{' => {
                    depth += 1;
                    entries += 1;
                }
                b']' | b'}' => depth = depth.saturating_sub(1),
                b',' => entries += 1,
                _ => {}
            }
            if depth >= 128 || entries > 1 << 20 {
                return Err(CheckpointError::TooLarge);
            }
        }
    }
    Ok(())
}

/// The installed factory owns the version and canonical payload.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PortableParserState {
    pub factory: String,
    pub version: u16,
    #[serde(deserialize_with = "parser_payload")]
    pub payload: String,
}

fn parser_payload<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    struct Payload;
    impl<'de> serde::de::Visitor<'de> for Payload {
        type Value = String;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a bounded output parser payload")
        }
        fn visit_str<E: serde::de::Error>(self, s: &str) -> Result<String, E> {
            if s.len() > PortableParserState::MAX_BYTES {
                return Err(E::custom(CheckpointError::TooLarge));
            }
            Ok(s.to_owned())
        }
    }
    d.deserialize_str(Payload)
}

impl PortableParserState {
    pub const MAX_BYTES: usize = 8 << 20;

    pub fn encode(
        factory: &str,
        version: u16,
        value: &impl Serialize,
    ) -> Result<Self, CheckpointError> {
        let payload = checkpoint_json(value, Self::MAX_BYTES)?;
        Ok(Self {
            factory: factory.into(),
            version,
            payload,
        })
    }

    pub fn decode<T: serde::de::DeserializeOwned>(
        &self,
        factory: &str,
        version: u16,
    ) -> Result<T, CheckpointError> {
        if self.factory != factory || self.version != version {
            return Err(CheckpointError::Incompatible);
        }
        check_checkpoint_json(&self.payload, Self::MAX_BYTES)?;
        serde_json::from_str(&self.payload).map_err(|_| CheckpointError::Invalid)
    }
}

pub trait OutputParser: Send {
    /// Export only at a quiescent cut. Local retry continues to use snapshot().
    fn export_portable(&self) -> Result<PortableParserState, CheckpointError> {
        Err(CheckpointError::Unsupported)
    }

    /// Import into a fresh parser built from the same request specification.
    fn import_portable(&mut self, _state: &PortableParserState) -> Result<(), CheckpointError> {
        Err(CheckpointError::Unsupported)
    }

    /// Resolve a pending retry against local static diagnostics without
    /// leaking untrusted strings into process-lifetime storage.
    fn retry_messages(&self) -> &'static [&'static str] {
        &[]
    }

    /// Bind the request policy before the first token for parsers constructed
    /// without an OutputSpec. Parsers built from the spec already have it.
    fn set_parse_policy(&mut self, _policy: ParsePolicy) {}

    /// Drain low-cardinality recovery diagnostics recorded since the last drain.
    fn drain_recoveries(&mut self, _out: &mut Vec<ParseRecovery>) {}

    /// Static recovery labels permitted in operational telemetry.
    fn recovery_codes(&self) -> &'static [&'static str] {
        &[]
    }

    /// Static, low-cardinality error labels permitted in operational telemetry.
    /// All instances of a parser must declare the same vocabulary.
    fn diagnostic_codes(&self) -> &'static [&'static str] {
        &[]
    }

    fn push(
        &mut self,
        token: u32,
        text: &str,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError>;
    fn finish(
        &mut self,
        reason: FinishReason,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError>;
    /// An independent copy of the current state. Continuing one copy does not affect the other.
    fn snapshot(&self) -> Box<dyn OutputParser>;
    /// False when this parser recovers all model errors locally for the entire request.
    /// A non-retryable parser needs no rollback copy, even while holding an atomic unit.
    fn may_retry(&self) -> bool {
        true
    }
    /// Can the source bytes of a silent push still appear in a later content event?
    /// Parsers in a dedicated tool or reasoning phase can release their score queue.
    fn may_emit_held_content(&self) -> bool {
        true
    }
    /// Whether output is being withheld until a complete unit validates.
    fn holding(&self) -> bool;
    /// Tokens counted so far under the model's rules; final after `finish`.
    fn usage(&self) -> Usage;
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub completion_tokens: usize,
    pub reasoning_tokens: usize,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Eos,
    Stop,
    Length,
    Abort,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub enum OutputEvent {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        tool: ToolIdentity,
        payload: ToolPayload,
    },
    /// The tool name closed and is permitted.
    ToolCallStart {
        index: usize,
        tool: ToolIdentity,
    },
    /// The next piece of the payload. Concatenated deltas equal the `ToolPayload` text that
    /// [`PublishMode::Atomic`] would publish for the same call.
    ToolCallDelta {
        index: usize,
        delta: String,
    },
    /// The call closed and passed whole-call validation.
    ToolCallEnd {
        index: usize,
    },
}

/// Merge adjacent text events and fold incremental tool events into `ToolCall`, giving the
/// form [`PublishMode::Atomic`] publishes. Unterminated incremental calls are dropped.
pub fn assemble(events: impl IntoIterator<Item = OutputEvent>) -> Vec<OutputEvent> {
    assemble_for_finish(events, FinishReason::Eos)
        .into_iter()
        .map(|block| block.event)
        .collect()
}

/// One finalized output block produced by [`assemble_for_finish`], paired with whether the
/// block was still open (unterminated) when generation ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssembledBlock {
    pub event: OutputEvent,
    pub incomplete: bool,
}

/// Merge adjacent text events and fold incremental tool events into `ToolCall`, preserving
/// the original output block order.
///
/// When `reason` is [`FinishReason::Length`] or [`FinishReason::Abort`], unterminated
/// incremental tool calls (`ToolCallStart` + `ToolCallDelta` without `ToolCallEnd`) are
/// retained at their starting position and marked `incomplete = true`, and an unclosed
/// trailing `Reasoning` or `Content` block is also marked `incomplete = true`.
pub fn assemble_for_finish(
    events: impl IntoIterator<Item = OutputEvent>,
    reason: FinishReason,
) -> Vec<AssembledBlock> {
    let mut blocks: Vec<AssembledBlock> = Vec::new();
    // Index only open calls. A delta must never scan the entire response history.
    let mut open = HashMap::new();
    for event in events {
        let mut incomplete = false;
        let event = match event {
            OutputEvent::ToolCallStart { index, tool } => {
                let std::collections::hash_map::Entry::Vacant(slot) = open.entry(index) else {
                    continue;
                };
                slot.insert(blocks.len());
                incomplete = true;
                let payload = match tool.kind {
                    ToolType::Function => ToolPayload::Function(String::new()),
                    ToolType::Custom => ToolPayload::Custom(String::new()),
                };
                OutputEvent::ToolCall {
                    index,
                    tool,
                    payload,
                }
            }
            OutputEvent::ToolCallDelta { index, delta } => {
                if let Some(&pos) = open.get(&index)
                    && let OutputEvent::ToolCall { payload, .. } = &mut blocks[pos].event
                {
                    let (ToolPayload::Function(text) | ToolPayload::Custom(text)) = payload;
                    text.push_str(&delta);
                }
                continue;
            }
            OutputEvent::ToolCallEnd { index } => {
                if let Some(pos) = open.remove(&index) {
                    blocks[pos].incomplete = false;
                }
                continue;
            }
            event => event,
        };
        match (blocks.last_mut().map(|b| &mut b.event), event) {
            (Some(OutputEvent::Content(prev)), OutputEvent::Content(text))
            | (Some(OutputEvent::Reasoning(prev)), OutputEvent::Reasoning(text)) => {
                prev.push_str(&text)
            }
            (_, event) => blocks.push(AssembledBlock { event, incomplete }),
        }
    }
    if matches!(reason, FinishReason::Length | FinishReason::Abort) {
        if let Some(last) = blocks.last_mut()
            && matches!(
                last.event,
                OutputEvent::Reasoning(_) | OutputEvent::Content(_)
            )
        {
            last.incomplete = true;
        }
    } else if !open.is_empty() {
        blocks.retain(|block| !block.incomplete);
    }
    blocks
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub enum ToolPayload {
    /// A complete JSON object in model-generated key order.
    Function(String),
    Custom(String),
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{code}: {message}")]
pub struct OutputError {
    pub code: &'static str,
    pub message: &'static str,
    /// The input contradicts itself (for example decoded text that does not match its token)
    /// rather than the model generating invalid output; regenerating cannot fix it.
    pub internal: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fn_tool(name: &str) -> ToolIdentity {
        ToolIdentity {
            kind: ToolType::Function,
            name: name.into(),
            namespace: None,
        }
    }

    #[test]
    fn interleaved_tools_keep_start_order_and_independent_completion() {
        let mut events = vec![
            OutputEvent::ToolCallStart {
                index: 5,
                tool: fn_tool("first"),
            },
            OutputEvent::ToolCallStart {
                index: 7,
                tool: fn_tool("second"),
            },
            OutputEvent::ToolCallDelta {
                index: 7,
                delta: "{}".into(),
            },
            OutputEvent::ToolCallEnd { index: 7 },
            OutputEvent::ToolCallDelta {
                index: 5,
                delta: "{".into(),
            },
        ];
        let partial = assemble_for_finish(events.clone(), FinishReason::Length);
        assert!(partial[0].incomplete);
        assert!(!partial[1].incomplete);
        assert_eq!(assemble(events.clone()), [partial[1].event.clone()]);
        events.push(OutputEvent::ToolCallDelta {
            index: 5,
            delta: "}".into(),
        });
        events.push(OutputEvent::ToolCallEnd { index: 5 });
        let complete = assemble(events);
        assert_eq!(
            complete[0],
            OutputEvent::ToolCall {
                index: 5,
                tool: fn_tool("first"),
                payload: ToolPayload::Function("{}".into())
            }
        );
        assert_eq!(complete[1], partial[1].event);
    }

    #[test]
    fn assemble_for_finish_preserves_truncated_tool_call_and_interleaved_order() {
        let events = vec![
            OutputEvent::Content("before ".into()),
            OutputEvent::Content("call".into()),
            OutputEvent::ToolCallStart {
                index: 0,
                tool: fn_tool("lookup"),
            },
            OutputEvent::ToolCallDelta {
                index: 0,
                delta: "{\"q\":".into(),
            },
            OutputEvent::ToolCallDelta {
                index: 0,
                delta: "\"par".into(),
            },
        ];

        // Length truncation retains the partial tool call and marks only the unclosed call incomplete.
        let blocks = assemble_for_finish(events.clone(), FinishReason::Length);
        assert_eq!(
            blocks,
            vec![
                AssembledBlock {
                    event: OutputEvent::Content("before call".into()),
                    incomplete: false,
                },
                AssembledBlock {
                    event: OutputEvent::ToolCall {
                        index: 0,
                        tool: fn_tool("lookup"),
                        payload: ToolPayload::Function("{\"q\":\"par".into()),
                    },
                    incomplete: true,
                },
            ]
        );

        // Interleaved [Content, ToolCall, Content] keeps exact appearance order.
        let interleaved = vec![
            OutputEvent::Content("first".into()),
            OutputEvent::ToolCallStart {
                index: 0,
                tool: fn_tool("ping"),
            },
            OutputEvent::ToolCallDelta {
                index: 0,
                delta: "{}".into(),
            },
            OutputEvent::ToolCallEnd { index: 0 },
            OutputEvent::Content("second".into()),
        ];
        let ordered = assemble_for_finish(interleaved, FinishReason::Eos);
        assert_eq!(
            ordered,
            vec![
                AssembledBlock {
                    event: OutputEvent::Content("first".into()),
                    incomplete: false,
                },
                AssembledBlock {
                    event: OutputEvent::ToolCall {
                        index: 0,
                        tool: fn_tool("ping"),
                        payload: ToolPayload::Function("{}".into()),
                    },
                    incomplete: false,
                },
                AssembledBlock {
                    event: OutputEvent::Content("second".into()),
                    incomplete: false,
                },
            ]
        );
    }
}
