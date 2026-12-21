use std::{borrow::Cow, collections::HashSet};

use keel_protocol::{Message as RequestMessage, ToolCallKind};
use keel_render::{
    compat::{arguments, pairing::Pairing},
    pyjson::{PyMap, PyValue},
};

use super::super::encoding::{Call, Message, Role};

#[derive(Default)]
pub(super) struct Calls<'a> {
    pairing: Pairing<'a>,
    seen: Option<HashSet<&'a str>>,
}

impl<'a> Calls<'a> {
    pub(super) fn has_call(&self, id: &str) -> bool {
        self.pairing.has_call(id)
    }

    pub(super) fn consume_result(&mut self, id: Option<&'a str>) -> &'a str {
        self.pairing.result(id).unwrap_or("")
    }

    pub(super) fn adapt(&mut self, message: &'a RequestMessage, adapted: &mut Message<'a>) {
        if adapted.role == Role::Tool {
            adapted.result_id = self.consume_result(message.tool_call_id.as_deref());
        }
        if adapted.role != Role::Assistant {
            return;
        }
        adapted.reasoning = message.reasoning_content.as_deref().unwrap_or("");
        let mut seen = (message.tool_calls.len() > 1).then(|| {
            let seen = self.seen.get_or_insert_with(HashSet::new);
            seen.clear();
            seen
        });
        adapted.calls = message
            .tool_calls
            .iter()
            .map(|call| {
                let id = call.id.as_str();
                self.pairing.call(id);
                // Give the encoder only the first position per id while pairing every occurrence.
                let id = if !id.is_empty() && seen.as_mut().is_some_and(|seen| !seen.insert(id)) {
                    ""
                } else {
                    id
                };
                let (name, arguments) = match &call.kind {
                    ToolCallKind::Function { function } => {
                        let raw = &function.arguments;
                        let arguments = arguments::decode(raw).unwrap_or_else(|| {
                            PyMap::from([("arguments".into(), PyValue::Str(raw.clone()))])
                        });
                        (function.name.as_str(), arguments)
                    }
                    ToolCallKind::Custom { custom } => (
                        custom.name.as_str(),
                        PyMap::from([("input".into(), PyValue::Str(custom.input.clone()))]),
                    ),
                };
                Call {
                    id,
                    name: Cow::Borrowed(name),
                    arguments,
                }
            })
            .collect();
    }
}

#[cfg(test)]
mod tests {
    use keel_protocol::{Surface, convert};

    use super::*;

    #[test]
    fn renders_non_object_history_as_the_original_json_text() {
        let request = convert(
            Surface::Responses,
            br#"{"input":[
                {"type":"function_call","call_id":"array","name":"echo","arguments":[1E+2,false]},
                {"type":"function_call","call_id":"number","name":"echo","arguments":-0},
                {"type":"function_call","call_id":"boolean","name":"echo","arguments":true}
            ]}"#,
            &[],
        )
        .unwrap()
        .request;
        let mut assistant = Message::new(Role::Assistant, Vec::new());
        Calls::default().adapt(&request.messages[0], &mut assistant);
        assert_eq!(assistant.calls.len(), 3);
        for (call, (id, raw)) in assistant.calls.iter().zip([
            ("array", "[1E+2,false]"),
            ("number", "-0"),
            ("boolean", "true"),
        ]) {
            assert_eq!(call.id, id);
            assert_eq!(
                call.arguments,
                PyMap::from([("arguments".into(), PyValue::Str(raw.into()))])
            );
        }
    }

    #[test]
    fn adapts_call_arguments_and_keeps_duplicate_ids_available_for_pairing() {
        let request = convert(
            Surface::Chat,
            br#"{"messages":[
                {"role":"assistant","reasoning_content":"think","tool_calls":[
                    {"id":"same","type":"function","function":{"name":"lookup","arguments":"bad"}},
                    {"id":"same","type":"custom","custom":{"name":"write","input":"raw"}}
                ]},
                {"role":"tool","tool_call_id":"same","content":"first"},
                {"role":"tool","tool_call_id":"same","content":"second"},
                {"role":"tool","tool_call_id":"same","content":"unpaired"}
            ]}"#,
            &[],
        )
        .unwrap()
        .request;
        let mut calls = Calls::default();
        let mut assistant = Message::new(Role::Assistant, Vec::new());
        calls.adapt(&request.messages[0], &mut assistant);
        assert_eq!(assistant.reasoning, "think");
        assert_eq!(assistant.calls[0].id, "same");
        assert_eq!(
            assistant.calls[0].arguments["arguments"],
            PyValue::Str("bad".into())
        );
        assert_eq!(assistant.calls[1].id, "");
        assert_eq!(
            assistant.calls[1].arguments["input"],
            PyValue::Str("raw".into())
        );
        for (message, expected) in request.messages[1..].iter().zip(["same", "same", ""]) {
            let mut tool = Message::new(Role::Tool, Vec::new());
            calls.adapt(message, &mut tool);
            assert_eq!(tool.result_id, expected);
        }
    }
}
