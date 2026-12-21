//! Incremental output building blocks.
use crate::{
    FinishReason, OutputError, OutputEvent, OutputParser, ParsePolicy, ParseRecovery, PublishMode,
    ToolIdentity, ToolPayload, Usage,
};
use keel_protocol::ToolType;

/// A decoder can flush a pending UTF-8 sequence immediately before a control.
pub fn control_prefix<'a>(text: &'a str, spelling: &str) -> Option<&'a str> {
    if text.is_empty() {
        Some("")
    } else {
        text.strip_suffix(spelling)
    }
}

/// Only publish a complete atomic call after validation of its enclosing group.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct ToolPublisher {
    index: usize,
    payload: Option<(ToolIdentity, String)>,
}

impl ToolPublisher {
    pub fn new(
        index: usize,
        tool: &ToolIdentity,
        mode: PublishMode,
        events: &mut Vec<OutputEvent>,
    ) -> Self {
        if mode == PublishMode::Incremental {
            events.push(OutputEvent::ToolCallStart {
                index,
                tool: tool.clone(),
            });
        }
        Self {
            index,
            payload: (mode == PublishMode::Atomic).then(|| (tool.clone(), String::new())),
        }
    }

    /// Check the publication cursor against the parser's bound call.
    /// A compatible parser can accept a model-supplied name for an unknown tool.
    pub fn matches_call(
        &self,
        index: usize,
        mode: PublishMode,
        kind: ToolType,
        declared: Option<&ToolIdentity>,
    ) -> bool {
        self.index == index
            && match (&self.payload, mode) {
                (None, PublishMode::Incremental) => true,
                (Some((tool, _)), PublishMode::Atomic) => {
                    tool.kind == kind && declared.is_none_or(|identity| identity == tool)
                }
                _ => false,
            }
    }

    pub fn delta(&mut self, events: &mut Vec<OutputEvent>, append: impl FnOnce(&mut String)) {
        if let Some((_, payload)) = &mut self.payload {
            append(payload);
        } else {
            let mut delta = String::new();
            append(&mut delta);
            events.push(OutputEvent::ToolCallDelta {
                index: self.index,
                delta,
            });
        }
    }

    /// Return an atomic event to the caller for group commit, or close the incremental stream.
    pub fn finish(self, events: &mut Vec<OutputEvent>) -> Option<OutputEvent> {
        if let Some((tool, payload)) = self.payload {
            let payload = match tool.kind {
                ToolType::Function => ToolPayload::Function(payload),
                ToolType::Custom => ToolPayload::Custom(payload),
            };
            Some(OutputEvent::ToolCall {
                index: self.index,
                tool,
                payload,
            })
        } else {
            events.push(OutputEvent::ToolCallEnd { index: self.index });
            None
        }
    }
}

/// Roll back only this operation's output if incremental parsing fails.
pub fn emit_checked<T>(
    events: &mut Vec<OutputEvent>,
    op: impl FnOnce(&mut Vec<OutputEvent>) -> Result<T, OutputError>,
) -> Result<T, OutputError> {
    let checkpoint = events.len();
    op(events).inspect_err(|_| events.truncate(checkpoint))
}

/// Longest suffix which is a proper prefix of a marker. A matching prefix
/// starts at a UTF-8 boundary because the marker starts with a leading byte.
pub fn held_suffix(text: &str, markers: &[&str]) -> usize {
    let mut held = 0;
    let bytes = text.as_bytes();
    for mark in markers {
        let max = bytes.len().min(mark.len().saturating_sub(1));
        for len in (held + 1..=max).rev() {
            if bytes[bytes.len() - len..] == mark.as_bytes()[..len] {
                held = len;
                break;
            }
        }
    }
    held
}

/// First complete marker with longest-match priority at a shared offset.
pub fn marker<'a>(text: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    markers
        .iter()
        .filter_map(|&marker| text.find(marker).map(|offset| (offset, marker)))
        .min_by_key(|&(offset, marker)| (offset, std::cmp::Reverse(marker.len())))
}

/// Plain text with one or more terminal control tokens. A decoder may flush
/// buffered UTF-8 before the terminal spelling in the same push.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct TextOutput {
    ends: std::sync::Arc<[(u32, String)]>,
    usage: Usage,
    finished: bool,
    policy: ParsePolicy,
    trailing: u32,
}
impl TextOutput {
    pub fn new(ends: impl Into<std::sync::Arc<[(u32, String)]>>) -> Self {
        Self {
            ends: ends.into(),
            usage: Usage::default(),
            finished: false,
            policy: ParsePolicy::default(),
            trailing: 0,
        }
    }
}
impl OutputParser for TextOutput {
    fn export_portable(&self) -> Result<crate::PortableParserState, crate::CheckpointError> {
        crate::PortableParserState::encode("keel.text", 1, self)
    }

    fn import_portable(
        &mut self,
        state: &crate::PortableParserState,
    ) -> Result<(), crate::CheckpointError> {
        let saved: Self = state.decode("keel.text", 1)?;
        if saved.ends != self.ends || saved.policy != self.policy {
            return Err(crate::CheckpointError::Incompatible);
        }
        if saved.usage.reasoning_tokens != 0
            || saved.usage.completion_tokens > u32::MAX as usize
            || (saved.trailing != 0 && (!saved.finished || saved.policy != ParsePolicy::Compat))
        {
            return Err(crate::CheckpointError::Invalid);
        }
        *self = saved;
        Ok(())
    }

    fn retry_messages(&self) -> &'static [&'static str] {
        &["content after completion"]
    }

    fn set_parse_policy(&mut self, policy: ParsePolicy) {
        self.policy = policy;
    }

    fn recovery_codes(&self) -> &'static [&'static str] {
        &["trailing_output"]
    }

    fn drain_recoveries(&mut self, out: &mut Vec<ParseRecovery>) {
        if self.trailing != 0 {
            out.push(ParseRecovery {
                code: "trailing_output",
                count: std::mem::take(&mut self.trailing),
            });
        }
    }

    fn diagnostic_codes(&self) -> &'static [&'static str] {
        &["trailing_output", "token_text_mismatch"]
    }

    fn push(
        &mut self,
        token: u32,
        text: &str,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if self.finished {
            if self.policy == ParsePolicy::Compat {
                self.trailing = self.trailing.saturating_add(1);
                return Ok(());
            }
            return Err(OutputError {
                code: "trailing_output",
                message: "content after completion",
                internal: false,
            });
        }
        let body = if let Some((_, end)) = self.ends.iter().find(|(id, _)| *id == token) {
            let prefix = control_prefix(text, end).ok_or(OutputError {
                code: "token_text_mismatch",
                message: "unexpected terminal token spelling",
                internal: true,
            })?;
            self.finished = true;
            prefix
        } else {
            self.usage.completion_tokens = self.usage.completion_tokens.saturating_add(1);
            text
        };
        if !body.is_empty() {
            events.push(OutputEvent::Content(body.to_owned()));
        }
        Ok(())
    }
    fn finish(&mut self, _: FinishReason, _: &mut Vec<OutputEvent>) -> Result<(), OutputError> {
        self.finished = true;
        Ok(())
    }
    fn snapshot(&self) -> Box<dyn OutputParser> {
        Box::new(self.clone())
    }
    fn may_retry(&self) -> bool {
        self.policy == ParsePolicy::Strict
    }
    fn holding(&self) -> bool {
        false
    }
    fn usage(&self) -> Usage {
        self.usage
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_utf8_markers_and_overlaps() {
        let marks = ["<｜a>", "<｜a>b", "abc", "ab"];
        for mark in marks {
            for (i, _) in mark.char_indices() {
                let input = format!("…{}", &mark[..i]);
                assert_eq!(held_suffix(&input, &marks), i);
            }
        }
        assert_eq!(marker("…abc", &marks), Some((3, "abc")));
    }
    #[test]
    fn terminal_trailing_text_respects_policy_and_drains_once() {
        let mut stream = TextOutput::new(vec![(1, "!".into())]);
        let mut strict = stream.snapshot();
        strict.set_parse_policy(ParsePolicy::Strict);
        let mut events = Vec::new();
        stream.push(1, "!", &mut events).unwrap();
        strict.push(1, "!", &mut events).unwrap();
        assert!(!strict.push(2, "extra", &mut events).unwrap_err().internal);
        stream.push(2, "extra", &mut events).unwrap();
        stream.push(3, "text", &mut events).unwrap();
        assert!(events.is_empty());
        let mut notices = Vec::new();
        stream.drain_recoveries(&mut notices);
        stream.drain_recoveries(&mut notices);
        assert_eq!(
            notices,
            [ParseRecovery {
                code: "trailing_output",
                count: 2
            }]
        );
    }

    #[test]
    fn checkpoint_limit_counts_escaped_bytes() {
        assert_eq!(crate::checkpoint_json(&"\n", 4).unwrap(), "\"\\n\"");
        assert_eq!(
            crate::checkpoint_json(&"\n", 3),
            Err(crate::CheckpointError::TooLarge)
        );
        let deep = "[".repeat(128);
        assert_eq!(
            crate::check_checkpoint_json(&deep, 128),
            Err(crate::CheckpointError::TooLarge)
        );
        assert!(crate::checkpoint_json(&deep, 130).is_ok());
        let dense = format!("[{}0]", "0,".repeat(1 << 20));
        assert_eq!(
            crate::check_checkpoint_json(&dense, dense.len()),
            Err(crate::CheckpointError::TooLarge)
        );
    }

    #[test]
    fn portable_text_carries_diagnostics_and_checks_factory() {
        let make = || TextOutput::new(vec![(1, "!".into())]);
        let mut p = make();
        p.push(1, "done!", &mut Vec::new()).unwrap();
        p.push(2, "ignored", &mut Vec::new()).unwrap();
        let mut saved = p.export_portable().unwrap();
        let mut q = make();
        q.import_portable(&saved).unwrap();
        let mut notices = Vec::new();
        q.drain_recoveries(&mut notices);
        assert_eq!(
            notices,
            [ParseRecovery {
                code: "trailing_output",
                count: 1
            }]
        );
        saved.version += 1;
        assert_eq!(
            q.import_portable(&saved),
            Err(crate::CheckpointError::Incompatible)
        );
    }

    #[test]
    fn text_snapshot_and_terminal_flush() {
        let mut stream = TextOutput::new(vec![(1, "<end>".to_string()), (2, "!".to_string())]);
        let mut events = Vec::new();
        stream.push(9, "", &mut events).unwrap();
        let mut snapshot = stream.snapshot();
        stream.push(1, "…<end>", &mut events).unwrap();
        assert_eq!(events, [OutputEvent::Content("…".into())]);
        assert_eq!(stream.usage().completion_tokens, 1);
        snapshot.push(2, "", &mut events).unwrap();
        assert_eq!(events.len(), 1);
    }
}
