use std::collections::{HashMap, HashSet};

use keel_protocol::{Message as Input, PartKind, Role as InputRole};
use keel_render::RenderError;

use super::super::encoding::{Block, Message, Role};
use super::{calls::Calls, content, roles};

const INTERRUPTED: &str = "[interrupted]";
const MAX_INSERTIONS: usize = 1024;

/// The template transmits result positions, without call IDs. Resolve a group
/// before emitting any of its results so a missing slot cannot shift later ones.
#[derive(Default)]
struct History<'a> {
    calls: Calls<'a>,
    slots: HashMap<&'a str, Option<usize>>,
    late: Option<HashSet<usize>>,
    inserted: usize,
}

pub(super) fn adapt(input: &[Input], media_count: usize) -> Result<Vec<Message<'_>>, RenderError> {
    let mut history = History::default();
    let mut messages: Vec<Message<'_>> = Vec::with_capacity(input.len() + 1);
    let mut index = 0;
    while index < input.len() {
        let message = &input[index];
        if message.role == InputRole::Tool && history.result_id(message).is_none() {
            index += 1;
            continue;
        }
        // An opaque-only suffix gives this model no assistant prefix to continue.
        if index + 1 == input.len()
            && opaque_only(message)
            && messages
                .last()
                .is_some_and(|m| matches!(m.role, Role::User | Role::Tool))
        {
            break;
        }
        history.push(input, index, media_count, &mut messages)?;
        index += 1;
        if message.role != InputRole::Assistant || message.tool_calls.is_empty() {
            continue;
        }
        let end = index
            + input[index..]
                .iter()
                .take_while(|m| m.role == InputRole::Tool)
                .count();
        let calls = &message.tool_calls;
        if end - index == calls.len()
            && calls
                .iter()
                .zip(&input[index..end])
                .all(|(call, result)| result.tool_call_id.as_deref() == Some(call.id.as_str()))
        {
            continue;
        }
        if history.resolve(input, index - 1, end)? {
            for call in calls {
                if let Some(result) = history.slots[call.id.as_str()] {
                    history.push(input, result, media_count, &mut messages)?;
                } else {
                    let mut slot = Message::new(Role::Tool, vec![Block::Text(INTERRUPTED)]);
                    slot.result_id = history.calls.consume_result(Some(&call.id));
                    messages.push(slot);
                }
            }
            index = end;
        }
    }
    Ok(messages)
}

impl<'a> History<'a> {
    fn result_id(&self, message: &'a Input) -> Option<&'a str> {
        message
            .tool_call_id
            .as_deref()
            .filter(|id| self.calls.has_call(id))
    }

    fn push(
        &mut self,
        input: &'a [Input],
        index: usize,
        media_count: usize,
        messages: &mut Vec<Message<'a>>,
    ) -> Result<(), RenderError> {
        let message = &input[index];
        let role = roles::adapt(message.role, input.len() == 1);
        let content = content::adapt(&message.content, role, index, media_count)?;
        let mut adapted = Message::new(role, content);
        self.calls.adapt(message, &mut adapted);
        messages.push(adapted);
        Ok(())
    }

    /// Leave ambiguous groups in input order. Never move results through
    /// another user instruction, system message or assistant decision.
    fn resolve(
        &mut self,
        input: &'a [Input],
        group: usize,
        end: usize,
    ) -> Result<bool, RenderError> {
        let calls = &input[group].tool_calls;
        // Clearing a large table for each subsequent small group costs O(capacity).
        if self.slots.capacity() > calls.len().saturating_mul(8) {
            self.slots = HashMap::new();
        } else {
            self.slots.clear();
        }
        for call in calls {
            if call.id.is_empty() || self.slots.insert(&call.id, None).is_some() {
                return Ok(false);
            }
        }
        let mut missing = calls.len();
        for index in group + 1..end {
            let result = &input[index];
            let Some(id) = self.result_id(result) else {
                continue;
            };
            let Some(slot) = self.slots.get_mut(id) else {
                return Ok(false);
            };
            match *slot {
                None => {
                    *slot = Some(index);
                    missing -= 1;
                }
                Some(prev) if input[prev] == *result => {}
                Some(prev) if placeholder(&input[prev]) && readable(result) => *slot = Some(index),
                Some(prev) if placeholder(result) && readable(&input[prev]) => {}
                Some(_) => return Ok(false),
            }
        }
        if missing == 0 {
            return Ok(true);
        }
        if missing == calls.len()
            && !input
                .get(end)
                .is_some_and(|m| m.role == InputRole::User && readable(m))
        {
            return Ok(false);
        }
        if end < input.len()
            && self
                .late
                .get_or_insert_with(|| late_groups(input))
                .contains(&group)
        {
            return Ok(false);
        }
        self.inserted += missing;
        if self.inserted > MAX_INSERTIONS {
            return Err(RenderError::new(
                "too_many_missing_tool_results",
                Some("messages".into()),
                "too many missing tool results to render",
            ));
        }
        Ok(true)
    }
}

/// Search only when a group has a gap. Each call bounds the search for an
/// earlier occurrence of its ID, so later reuse does not mask a missing result.
fn late_groups(input: &[Input]) -> HashSet<usize> {
    let mut late = HashSet::new();
    let mut next = HashMap::new();
    let mut boundary = input.len();
    for (index, message) in input.iter().enumerate().rev() {
        if message.role == InputRole::Tool {
            if let Some(id) = message.tool_call_id.as_deref() {
                next.insert(id, index);
            }
            continue;
        }
        for call in &message.tool_calls {
            if next.remove(call.id.as_str()).is_some_and(|i| i >= boundary) {
                late.insert(index);
            }
        }
        boundary = index;
    }
    late
}

fn opaque_only(message: &Input) -> bool {
    message.role == InputRole::Assistant
        && !message.reasoning_encrypted.is_empty()
        && message
            .reasoning_content
            .as_deref()
            .is_none_or(str::is_empty)
        && message.tool_calls.is_empty()
        && message
            .content
            .iter()
            .all(|p| matches!(&p.kind, PartKind::Text { text } if text.is_empty()))
}

fn placeholder(message: &Input) -> bool {
    message.is_error != Some(false)
        && matches!(message.content.as_slice(), [part] if matches!(&part.kind, PartKind::Text { text } if text == INTERRUPTED))
}

fn readable(message: &Input) -> bool {
    message.content.iter().any(|part| match &part.kind {
        PartKind::Text { text } => {
            !text.is_empty() && (message.role != InputRole::Tool || text != INTERRUPTED)
        }
        PartKind::Image { .. } => true,
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use keel_protocol::{Surface, convert};
    use keel_render::LiteralSet;
    use serde_json::{Value, json};

    use super::*;
    use crate::deepseek_v41::{boundary, encoding, tokens};

    fn render(surface: Surface, body: Value) -> encoding::Encoded {
        let body = serde_json::to_vec(&body).unwrap();
        let request = convert(surface, &body, &[]).unwrap().request;
        let mut messages =
            super::super::adapt(&request, 0, &crate::custom::tools::SchemaLimits::default())
                .unwrap()
                .messages;
        if boundary::plan(&mut messages, true).unwrap() {
            messages.last_mut().unwrap().continue_reasoning = true;
        }
        let literals = LiteralSet::new([tokens::USER], tokens::IMAGE).unwrap();
        encoding::encode(
            &literals,
            &literals,
            vec![],
            messages,
            encoding::Options {
                thinking: true,
                effort: 75,
                drop_thinking: true,
                prefill_tool_calls: None,
            },
        )
        .unwrap()
    }

    fn call(id: &str) -> Value {
        json!({"id":id,"function":{"name":"lookup","arguments":"{}"}})
    }

    fn result(id: &str, text: &str) -> Value {
        json!({"role":"tool","tool_call_id":id,"content":text})
    }

    fn chat(messages: Value) -> String {
        render(Surface::Chat, json!({"messages":messages}))
            .prompt
            .text
    }

    #[test]
    fn parallel_gaps_and_duplicate_replays_render_as_complete_history() {
        let user = json!({"role":"user","content":"Q"});
        let group = json!({"role":"assistant","tool_calls":[call("a"),call("b"),call("c")]});
        let expected = chat(json!([
            user,
            group,
            result("a", INTERRUPTED),
            result("b", "B"),
            result("c", INTERRUPTED)
        ]));
        assert!(expected.contains("<tool_result>[interrupted]</tool_result>\n\n<tool_result>B</tool_result>\n\n<tool_result>[interrupted]</tool_result>"));
        for results in [
            vec![result("b", "B")],
            vec![result("b", INTERRUPTED), result("b", "B"), result("b", "B")],
            vec![
                result("orphan", "noise"),
                result("b", "B"),
                result("b", INTERRUPTED),
            ],
        ] {
            let mut messages = vec![user.clone(), group.clone()];
            messages.extend(results);
            assert_eq!(chat(Value::Array(messages)), expected);
        }
    }

    #[test]
    fn messages_and_count_tokens_share_result_slots_and_unsigned_thoughts() {
        let input = json!({"messages":[
            {"role":"user","content":"Q"},
            {"role":"assistant","content":[
                {"type":"thinking","thinking":"plan","signature":""},
                {"type":"tool_use","id":"a","name":"one","input":{}},
                {"type":"tool_use","id":"b","name":"two","input":{}}
            ]},
            {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"b","content":"B"},
                {"type":"tool_result","tool_use_id":"b","content":"B"}
            ]}
        ]});
        let prompt = render(Surface::Messages, input.clone()).prompt.text;
        assert!(prompt.contains("<think>plan</think>"));
        assert!(prompt.ends_with("<tool_result>[interrupted]</tool_result>\n\n<tool_result>B</tool_result><｜Assistant｜><think>"));
        assert_eq!(render(Surface::CountTokens, input).prompt.text, prompt);
    }

    #[test]
    fn responses_keep_custom_results_and_readable_continuations() {
        let rendered = render(
            Surface::Responses,
            json!({"input":[
                {"role":"user","content":"Q"},
                {"type":"function_call","name":"f","call_id":"a","arguments":"{}"},
                {"type":"custom_tool_call","name":"g","call_id":"b","input":"hi"},
                {"type":"function_call_output","call_id":"b","output":"wrong kind"},
                {"type":"custom_tool_call_output","call_id":"b","output":"B"},
                {"type":"reasoning","encrypted_content":"opaque"}
            ]}),
        );
        assert!(rendered.starts_in_reasoning);
        assert!(!rendered.prompt.text.contains("wrong kind"));
        assert!(rendered.prompt.text.ends_with("<tool_result>[interrupted]</tool_result>\n\n<tool_result>B</tool_result><｜Assistant｜><think>"));
        for (item, suffix, thinking) in [
            (
                json!({"type":"reasoning","encrypted_content":"opaque","summary":[]}),
                "<think>",
                true,
            ),
            (
                json!({"type":"reasoning","summary":[{"type":"summary_text","text":"plan"}]}),
                "<think>plan",
                true,
            ),
            (
                json!({"role":"assistant","content":"prefix"}),
                "</think>prefix",
                false,
            ),
        ] {
            let rendered = render(
                Surface::Responses,
                json!({"input":[{"role":"user","content":"Q"}, item]}),
            );
            assert_eq!(rendered.starts_in_reasoning, thinking);
            assert!(rendered.prompt.text.ends_with(suffix));
        }
    }

    #[test]
    fn later_results_stay_after_instructions_and_reused_ids_start_new_groups() {
        let group = json!({"role":"assistant","tool_calls":[call("a")]});
        let user = json!({"role":"user","content":"next"});
        let late = chat(json!([group, user, result("a", "late")]));
        assert!(late.contains("next\n\n<tool_result>late</tool_result>"));
        assert!(!late.contains(INTERRUPTED));
        let reused = chat(json!([
            group,
            user,
            group,
            result("a", "second"),
            user,
            group,
            result("a", "third")
        ]));
        assert_eq!(reused.matches(INTERRUPTED).count(), 1);
        assert!(reused.contains("<tool_result>[interrupted]</tool_result>\n\nnext"));
        assert!(reused.contains("<tool_result>second</tool_result>"));
        assert!(reused.contains("<tool_result>third</tool_result>"));
        let tail = chat(json!([user, group]));
        assert!(tail.contains("<｜DSML｜ invoke"));
        assert!(!tail.contains(INTERRUPTED));
    }

    #[test]
    fn ambiguous_groups_keep_distinct_evidence() {
        for calls in [vec![call("a")], vec![call("a"), call("a")]] {
            let text = chat(json!([
                {"role":"assistant","tool_calls":calls},
                result("a","first"),result("a","second")
            ]));
            assert!(
                text.contains(
                    "<tool_result>first</tool_result>\n\n<tool_result>second</tool_result>"
                )
            );
        }
    }

    #[test]
    fn explicit_success_and_mixed_content_are_not_placeholders() {
        let group = json!({"role":"assistant","tool_calls":[call("a")]});
        let mut success = result("a", INTERRUPTED);
        success["is_error"] = json!(false);
        let mixed = json!({"role":"tool","tool_call_id":"a","content":[
            {"type":"text","text":INTERRUPTED},{"type":"text","text":"details"}
        ]});
        for prior in [success, mixed] {
            let text = chat(json!([group, prior, result("a", "second")]));
            assert_eq!(text.matches("<tool_result>").count(), 2);
            assert!(text.contains(INTERRUPTED));
            assert!(text.contains("second"));
        }
    }

    #[test]
    fn image_result_keeps_its_media_index_when_filling_an_earlier_slot() {
        let raw = br#"{"messages":[
            {"role":"assistant","tool_calls":[
                {"id":"a","function":{"name":"a"}},
                {"id":"b","function":{"name":"b"}}
            ]},
            {"role":"tool","tool_call_id":"b","content":"[interrupted]"},
            {"role":"tool","tool_call_id":"b","content":[{"type":"image_url","image_url":"image"}]}
        ]}"#;
        let mut request = convert(Surface::Chat, raw, &[]).unwrap().request;
        request.messages[2].content[0].kind = PartKind::Image { media: 3 };
        let messages = adapt(&request.messages, 4).unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1].result_id, "a");
        assert!(matches!(
            &messages[1].content[..],
            [Block::Text(INTERRUPTED)]
        ));
        assert_eq!(messages[2].result_id, "b");
        assert!(matches!(&messages[2].content[..], [Block::Image(3)]));
    }

    #[test]
    fn interruption_budget_is_shared_by_all_groups() {
        let calls: Vec<_> = (0..MAX_INSERTIONS)
            .map(|id| call(&id.to_string()))
            .collect();
        let mut messages = vec![
            json!({"role":"assistant","tool_calls":calls}),
            json!({"role":"user","content":"next"}),
        ];
        assert_eq!(
            chat(json!(messages)).matches(INTERRUPTED).count(),
            MAX_INSERTIONS
        );
        messages.push(json!({"role":"assistant","tool_calls":[call("extra")]}));
        messages.push(json!({"role":"user","content":"next"}));
        let raw = serde_json::to_vec(&json!({"messages":messages})).unwrap();
        let request = convert(Surface::Chat, &raw, &[]).unwrap().request;
        assert_eq!(
            adapt(&request.messages, 0).err().unwrap().code,
            "too_many_missing_tool_results"
        );
    }

    #[test]
    fn orphans_cannot_create_a_generation_boundary() {
        let request = convert(
            Surface::Chat,
            br#"{"messages":[{"role":"tool","tool_call_id":"unknown","content":"x"}]}"#,
            &[],
        )
        .unwrap()
        .request;
        let mut messages = adapt(&request.messages, 0).unwrap();
        assert_eq!(
            boundary::plan(&mut messages, true).unwrap_err().code,
            "invalid_generation_boundary"
        );
    }
}
