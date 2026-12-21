//! Synthetic workloads. Build each conversation from indices and fixed
//! vocabulary so test inputs never depend on a captured request.
use keel_protocol::{PartKind, Request, Role, Surface, ToolCallKind, convert};
use serde_json::{Value, json};

fn normalized(surface: Surface, body: Value) -> Request {
    let encoded = serde_json::to_vec(&body).unwrap();
    let request = convert(surface, &encoded, &[]).unwrap().request;
    assert_eq!(request.stream, Some(true));
    let replay: Request = serde_json::from_slice(&serde_json::to_vec(&request).unwrap()).unwrap();
    assert_eq!(replay, request);
    replay
}

#[test]
fn chat_parallel_results_stay_paired_across_long_reasoning_history() {
    let mut messages = vec![json!({"role":"system","content":"Sort the tiles."})];
    let mut calls = 0;
    for turn in 0..467 {
        let width = match turn {
            0..18 => 11,
            18 => 9,
            _ => 1,
        };
        let group = (calls..calls + width)
            .map(|i| {
                json!({
                    "type":"function","id":format!("turn_{i}"),
                    "function":{"name":"paint","arguments":json!({"tile":i}).to_string()}
                })
            })
            .collect::<Vec<_>>();
        messages.push(json!({"role":"user","content":format!("Row {turn}")}));
        messages.push(json!({
            "role":"assistant","reasoning_content":format!("Plan {turn}"),
            "content":if turn % 2 == 0 { Value::Null } else { json!("") }, "tool_calls":group
        }));
        // A slow first call need not be the first result.
        for i in (calls..calls + width).rev() {
            messages.push(json!({
                "role":"tool","tool_call_id":format!("turn_{i}"),
                "content":format!("Tile {i} {}", "blue ".repeat(512))
            }));
        }
        calls += width;
    }
    let request = normalized(
        Surface::Chat,
        json!({
            "messages":messages, "stream":true, "max_completion_tokens":4096,
            "parallel_tool_calls":true, "reasoning_effort":"high",
            "tools":[{"type":"function","function":{"name":"paint"}}]
        }),
    );
    assert_eq!(request.messages.len(), 1590);
    assert_eq!(request.parallel_tool_calls, Some(true));
    assert_eq!(request.max_completion_tokens, Some(4096));
    let mut history = request.messages[1..].iter();
    let mut index = 0;
    for turn in 0..467 {
        assert_eq!(history.next().unwrap().role, Role::User);
        let msg = history.next().unwrap();
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(
            msg.reasoning_content.as_ref().unwrap(),
            &format!("Plan {turn}")
        );
        for (offset, call) in msg.tool_calls.iter().enumerate().rev() {
            let i = index + offset;
            assert_eq!(call.id, format!("turn_{i}"));
            let ToolCallKind::Function { function } = &call.kind else {
                panic!()
            };
            assert_eq!(function.arguments, json!({"tile":i}).to_string());
            let output = history.next().unwrap();
            assert_eq!(output.tool_call_id.as_ref(), Some(&call.id));
            assert!(
                matches!(&output.content[0].kind,PartKind::Text{text} if text.starts_with(&format!("Tile {i} ")))
            );
        }
        index += msg.tool_calls.len();
    }
    assert_eq!(index, 655);
    assert!(history.next().is_none());
}

#[test]
fn responses_groups_summary_text_and_call_without_crossing_turns() {
    let mut input = vec![json!({"role":"developer","content":"Measure tiles."})];
    for i in 0..118 {
        input.extend([
            json!({"role":"user","content":[{"type":"input_text","text":format!("Row {i}")}]}),
            json!({"type":"reasoning","summary":[{"type":"summary_text","text":format!("Plan {i}")}]}),
            json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":format!("Measure {i}")}]}),
            json!({"type":"function_call","call_id":format!("tile_{i}"),"name":"measure","arguments":"{}"}),
            json!({"type":"function_call_output","call_id":format!("tile_{i}"),"output":format!("Size {i}")}),
        ]);
    }
    input.push(json!({"role":"user","content":"Next row"}));
    let request = normalized(
        Surface::Responses,
        json!({
            "instructions":"Use the grid.", "input":input, "stream":true,
            "max_output_tokens":2048, "tools":[{"type":"function","name":"measure"}]
        }),
    );
    assert_eq!(request.max_completion_tokens, Some(2048));
    assert_eq!(request.messages[0].role, Role::System);
    assert_eq!(request.messages[1].role, Role::Developer);
    assert_eq!(request.messages.len(), 2 + 118 * 3 + 1);
    for (i, turn) in request.messages[2..].chunks_exact(3).enumerate() {
        assert_eq!(turn[0].role, Role::User);
        assert_eq!(
            turn[1].reasoning_content.as_ref().unwrap(),
            &format!("Plan {i}")
        );
        assert!(
            matches!(&turn[1].content[0].kind,PartKind::Text{text} if *text==format!("Measure {i}"))
        );
        assert_eq!(turn[1].tool_calls.len(), 1);
        let call = &turn[1].tool_calls[0];
        assert_eq!(call.id, format!("tile_{i}"));
        assert_eq!(turn[2].role, Role::Tool);
        assert_eq!(turn[2].tool_call_id.as_ref(), Some(&call.id));
    }
    assert_eq!(request.messages.last().unwrap().role, Role::User);
}

#[test]
fn interleaved_images_keep_order_and_follow_the_tool_result_on_both_surfaces() {
    let mut chat = vec![];
    let mut responses = vec![];
    for i in 0..13 {
        if i % 2 == 0 {
            let line = format!("Frame {i}");
            chat.push(json!({"type":"text","text":line}));
            responses.push(json!({"type":"input_text","text":line}));
        } else {
            let src = format!("https://example.invalid/frame-{i}.png");
            chat.push(json!({"type":"image_url","image_url":{"url":src,"detail":"low"}}));
            responses.push(json!({"type":"input_image","image_url":src,"detail":"low"}));
        }
    }
    let a = normalized(
        Surface::Chat,
        json!({"stream":true,"messages":[
            {"role":"user","content":"Start"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"box","type":"function","function":{"name":"measure","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"box","content":"Done"},
            {"role":"user","content":chat}
        ]}),
    );
    let b = normalized(
        Surface::Responses,
        json!({"stream":true,"input":[
            {"role":"user","content":"Start"},
            {"type":"function_call","call_id":"box","name":"measure","arguments":"{}"},
            {"type":"function_call_output","call_id":"box","output":"Done"},
            {"role":"user","content":responses}
        ]}),
    );
    assert_eq!(a.messages, b.messages);
    assert_eq!(a.messages[2].tool_call_id.as_deref(), Some("box"));
    assert_eq!(a.messages[3].content.len(), 13);
    for (i, block) in a.messages[3].content.iter().enumerate() {
        if i % 2 == 0 {
            assert!(matches!(&block.kind, PartKind::Text{text} if *text==format!("Frame {i}")));
        } else {
            let PartKind::ImageUrl { image_url } = &block.kind else {
                panic!()
            };
            assert_eq!(
                image_url.url.as_ref().unwrap(),
                &format!("https://example.invalid/frame-{i}.png")
            );
            assert_eq!(image_url.detail.as_deref(), Some("low"));
        }
    }
}
