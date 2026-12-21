use super::*;
use keel_protocol::ToolType;
use keel_render::{OutputTool, ToolChoiceSpec, ToolIdentity, ToolPayload, assemble};
use serde_json::json;

fn spec(publish: PublishMode) -> OutputSpec {
    let schema = json!({
        "type": "object", "required": ["text"], "additionalProperties": false,
        "properties": {"text": {"type": "string"}}
    });
    OutputSpec {
        thinking: true,
        tool_choice: ToolChoiceSpec::Auto,
        effective_tools: vec![OutputTool {
            model_name: "echo".into(),
            identity: ToolIdentity {
                kind: ToolType::Function,
                name: "echo".into(),
                namespace: None,
            },
            validator: Some(Arc::new(compile_local_schema(&schema).unwrap())),
            closed_keys: None,
        }],
        parallel_tool_calls: true,
        publish,
        ..Default::default()
    }
}

#[test]
fn every_marker_split_and_json_escapes_have_the_same_assembled_events() {
    let arguments = r#"{"text":"nested \"</tool_call>\" 和 <think>"}"#;
    let call =
        format!(r#"<tool_call> {{ "name" : "echo", "arguments" : {arguments} }} </tool_call>"#);
    let completion = format!("<think>answer</think>{call}\n{call}");
    for mode in [PublishMode::Atomic, PublishMode::Incremental] {
        let spec = spec(mode);
        let tool = |index| OutputEvent::ToolCall {
            index,
            tool: spec.effective_tools[0].identity.clone(),
            payload: ToolPayload::Function(arguments.to_owned()),
        };
        for (split, _) in completion.char_indices() {
            let mut p = parser(&spec, 0);
            let mut events = Vec::new();
            for text in [&completion[..split], &completion[split..]] {
                p.push(1, text, &mut events).unwrap();
            }
            assert_eq!(p.holding(), mode == PublishMode::Atomic);
            p.push(0, "<end>", &mut events).unwrap();
            p.finish(FinishReason::Eos, &mut events).unwrap();
            assert!(!p.holding());
            assert_eq!(p.usage().completion_tokens, 2);
            assert_eq!(
                assemble(events),
                [OutputEvent::Reasoning("answer".into()), tool(0), tool(1)]
            );
        }
    }
}

#[test]
fn incremental_arguments_stream_and_snapshot_independently() {
    let mut p = parser(&spec(PublishMode::Incremental), 0);
    let mut events = Vec::new();
    p.push(
        1,
        r#"<tool_call>{"name":"echo","arguments":{"text":"a"#,
        &mut events,
    )
    .unwrap();
    assert!(matches!(&events[..], [
        OutputEvent::ToolCallStart {index: 0, ..},
        OutputEvent::ToolCallDelta {index: 0, delta}
    ] if delta == r#"{"text":"a"#));
    let mut retry = p.snapshot();
    let err = p
        .push(2, r#"","extra":1}}</tool_call>"#, &mut events)
        .unwrap_err();
    assert_eq!(err.code, "tool_schema_violation");
    retry.push(3, r#"b"}}</tool_call>"#, &mut events).unwrap();
    retry.finish(FinishReason::Eos, &mut events).unwrap();
    assert!(matches!(&assemble(events)[..], [OutputEvent::ToolCall {
        payload: ToolPayload::Function(args), ..
    }] if args == r#"{"text":"ab"}"#));
}

#[test]
fn invalid_second_call_cannot_publish_an_atomic_group() {
    let call = r#"<tool_call>{"name":"echo","arguments":{"text":"x"}}</tool_call>"#;
    let mut spec = spec(PublishMode::Atomic);
    for (parallel, second, code) in [
        (false, call.to_owned(), CHOICE),
        (true, call.replace("echo", "other"), CHOICE),
        (
            true,
            call.replace("\"x\"", "false"),
            "tool_schema_violation",
        ),
        (true, call.replace("\"x\"", "}"), INVALID),
    ] {
        spec.parallel_tool_calls = parallel;
        let mut p = parser(&spec, 0);
        let mut events = Vec::new();
        for ch in call.chars() {
            p.push(1, &ch.to_string(), &mut events).unwrap();
            assert!(p.holding());
        }
        assert_eq!(p.push(1, &second, &mut events).unwrap_err().code, code);
        assert!(events.is_empty());
    }
}

#[test]
fn reasoning_continuation_usage_and_tool_choice() {
    let mut spec = spec(PublishMode::Atomic);
    spec.starts_in_reasoning = true;
    spec.tool_choice = ToolChoiceSpec::Required;
    let mut p = parser(&spec, 0);
    let mut events = Vec::new();
    p.push(1, "guess", &mut events).unwrap();
    p.push(2, "</think>", &mut events).unwrap();
    assert_eq!(events, [OutputEvent::Reasoning("guess".into())]);
    assert_eq!(
        p.usage(),
        Usage {
            completion_tokens: 2,
            reasoning_tokens: 1
        }
    );
    assert_eq!(
        p.finish(FinishReason::Eos, &mut events).unwrap_err().code,
        CHOICE
    );
    spec.starts_in_reasoning = false;
    spec.tool_choice = ToolChoiceSpec::None;
    let mut p = parser(&spec, 0);
    assert_eq!(p.push(1, CALL, &mut events).unwrap_err().code, CHOICE);
}

#[test]
fn structured_output_validates_before_publication() {
    let mut spec = spec(PublishMode::Atomic);
    spec.response_format = Some(ResponseFormatSpec::JsonSchema {
        schema: serde_json::from_value(json!({"type":"array", "items":{"type":"string"}})).unwrap(),
        strict: true,
    });
    for (body, valid) in [(r#"["<tool_call>"]"#, true), ("[42]", false), ("[", false)] {
        let mut p = parser(&spec, 0);
        let mut events = Vec::new();
        for ch in body.chars() {
            p.push(1, &ch.to_string(), &mut events).unwrap();
        }
        assert!(events.is_empty());
        assert_eq!(p.finish(FinishReason::Eos, &mut events).is_ok(), valid);
        assert_eq!(events.len(), usize::from(valid));
    }
}

#[test]
fn truncated_structured_output_is_withheld() {
    let mut spec = spec(PublishMode::Atomic);
    spec.response_format = Some(ResponseFormatSpec::JsonObject);
    let mut parser = parser(&spec, 0);
    let mut events = Vec::new();
    parser
        .push(1, r#"{"text":"unfinished"#, &mut events)
        .unwrap();
    parser.finish(FinishReason::Length, &mut events).unwrap();
    assert!(events.is_empty());
}

#[test]
fn length_does_not_publish_partial_atomic_calls_or_control_markers() {
    let spec = spec(PublishMode::Atomic);
    for body in [
        "<tool_cal",
        r#"<tool_call>{"name":"echo","arguments":{"text":"cut"#,
    ] {
        let mut p = parser(&spec, 0);
        let mut events = Vec::new();
        p.push(1, body, &mut events).unwrap();
        assert!(p.holding());
        p.finish(FinishReason::Length, &mut events).unwrap();
        assert!(!p.holding());
        assert!(events.is_empty());
    }
}

#[test]
fn complete_structured_value_survives_exact_token_budget() {
    let mut spec = spec(PublishMode::Atomic);
    spec.response_format = Some(ResponseFormatSpec::JsonObject);
    let mut p = parser(&spec, 0);
    let mut events = Vec::new();
    p.push(1, "{}", &mut events).unwrap();
    p.finish(FinishReason::Length, &mut events).unwrap();
    assert_eq!(events, [OutputEvent::Content("{}".into())]);
}
