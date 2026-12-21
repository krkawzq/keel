//! Construct independent, synthetic tool tables. A wide prompt and a
//! constrained generation plan have different resource costs.
use super::{DeepseekV41, Policy, remove_dir_quiet, write_synthetic_deepseek_v41_checkpoint};
use keel_protocol::{Request, Surface, convert};
use keel_render::{Constraint, Model};
use serde_json::{Value, json};

fn model() -> DeepseekV41 {
    let dir = write_synthetic_deepseek_v41_checkpoint();
    let model = DeepseekV41::load(&dir, Policy::default()).unwrap();
    remove_dir_quiet(&dir);
    model
}

fn declaration(i: usize) -> Value {
    json!({
        "name":format!("tile_{i:03}"),
        "description":"Paint a square in the grid. ".repeat(36),
        "parameters":{
            "type":"object",
            "properties":{
                "row":{"type":"integer","minimum":0,"maximum":128},
                "colors":{"type":"array","items":{"type":"string","enum":["blue","green","yellow"]}},
                "tag":{"type":"string","pattern":"^[a-z]{1,8}$"}
            },
            "required":["row"],"additionalProperties":false
        }
    })
}

fn request(surface: Surface, n: usize) -> Request {
    let mut body = json!({"stream":true});
    let mut tools = Vec::with_capacity(n);
    for i in 0..n {
        let function = declaration(i);
        tools.push(if surface == Surface::Chat {
            json!({"type":"function","function":function})
        } else {
            let mut flat = function;
            flat["type"] = json!("function");
            flat
        });
    }
    body["tools"] = Value::Array(tools);
    if surface == Surface::Chat {
        let mut messages = vec![json!({"role":"user","content":"Paint a wall."})];
        for i in 0..32 {
            let name = if i == 0 {
                "retired_palette".to_owned()
            } else {
                format!("tile_{i:03}")
            };
            messages.push(json!({
                "role":"assistant","content":null,"reasoning_content":format!("Planning row {i}"),
                "tool_calls":[{"id":format!("job_{i}"),"type":"function",
                    "function":{"name":name,"arguments":json!({"row":i}).to_string()}}]
            }));
            messages.push(json!({"role":"tool","tool_call_id":format!("job_{i}"),"content":format!("Painted row {i}")}));
        }
        body["messages"] = Value::Array(messages);
    } else {
        body["input"] = json!([{"role":"user","content":"Paint a wall."}]);
    }
    let req = convert(surface, &serde_json::to_vec(&body).unwrap(), &[])
        .unwrap()
        .request;
    assert_eq!(req.tools.as_ref().unwrap().len(), n);
    req
}

#[test]
fn count_limit_is_enforced_before_plan_creation_and_does_not_poison_following_requests() {
    let model = model();
    for n in [511, 513, 600, 512] {
        let req = request(Surface::Chat, n);
        let result = model.prepare(&req, &[]);
        if n > 512 {
            let err = result.expect_err("a wide declaration must fail admission");
            assert_eq!(err.code, "invalid_request");
            assert_eq!(err.path.as_deref(), Some("tools"));
            assert!(err.message.contains("tool count"));
            continue;
        }
        let prepared = result.unwrap();
        assert!(prepared.prompt.text.contains("Painted row 31"));
        assert!(prepared.prompt.text.contains("retired_palette"));
        let Some(Constraint::Custom {
            payload,
            trigger_token_ids,
            ..
        }) = prepared.generation.constraint
        else {
            panic!("missing DSML plan")
        };
        assert_eq!(trigger_token_ids, [model.controls().dsml]);
        let plan: Value = serde_json::from_str(&payload).unwrap();
        let tools = plan["tools"].as_array().unwrap();
        assert_eq!(tools.len(), n);
        for (i, tool) in tools.iter().enumerate() {
            assert_eq!(tool["name"], format!("tile_{i:03}"));
            assert_eq!(tool["schema"], Value::Null);
        }
    }

    // Raising schema_limits.max_tools via live policy allows up to 1024 tools.
    let mut raised = Policy::default();
    raised.schema_limits.max_tools = 1024;
    let req600 = request(Surface::Chat, 600);
    let prepared = model.prepare_with(&raised, &req600, &[]).unwrap();
    assert_eq!(prepared.output.effective_tools.len(), 600);
}

#[test]
fn equivalent_tools_share_a_plan_across_surfaces_and_history_but_not_parallel_modes() {
    let model = model();
    let plan = |request: &Request| {
        let prepared = model.prepare(request, &[]).unwrap();
        let Some(Constraint::Custom {
            digest, payload, ..
        }) = prepared.generation.constraint
        else {
            panic!("missing DSML plan")
        };
        (digest, serde_json::from_str::<Value>(&payload).unwrap())
    };
    let chat = request(Surface::Chat, 126);
    let mut responses = request(Surface::Responses, 126);
    responses.tools.as_mut().unwrap().reverse();
    let common = plan(&chat);
    assert_eq!(plan(&responses), common);
    assert_eq!(common.1["parallel"], true);
    responses.parallel_tool_calls = Some(false);
    let serial = plan(&responses);
    assert_ne!(serial.0, common.0);
    assert_eq!(serial.1["parallel"], false);
    assert_eq!(serial.1["tools"], common.1["tools"]);
}

#[test]
fn responses_disabled_tools_leave_the_response_schema_in_charge() {
    let model = model();
    let tools = (0..126)
        .map(|i| {
            let mut d = declaration(i);
            d["type"] = json!("function");
            d
        })
        .collect::<Vec<_>>();
    let body = json!({
        "input":"Choose a color.", "stream":true,"tools":tools,"tool_choice":"none",
        "text":{"format":{"type":"json_schema","name":"color","strict":true,"schema":{
            "type":"object", "additionalProperties":false, "required":["color"],
            "properties":{"color":{"type":"string","enum":["blue","green"]}}
        }}}
    });
    let req = convert(Surface::Responses, &serde_json::to_vec(&body).unwrap(), &[])
        .unwrap()
        .request;
    let prepared = model.prepare(&req, &[]).unwrap();
    assert!(!prepared.output.tools_enabled());
    assert!(
        prepared
            .generation
            .banned_tokens
            .contains(&model.controls().dsml)
    );
    let Some(Constraint::JsonSchema(schema)) = prepared.generation.constraint else {
        panic!("expected JSON Schema")
    };
    let shape = serde_json::to_value(schema).unwrap();
    assert_eq!(
        shape["properties"]["color"]["enum"],
        json!(["blue", "green"])
    );
}

#[test]
fn strict_union_catalog_is_bounded_while_non_strict_declarations_skip_expansion() {
    let model = model();
    let choices = (0..16).map(|i| json!({"const":i})).collect::<Vec<_>>();
    let palette = (0..41).map(|i| format!("color_{i}")).collect::<Vec<_>>();
    let mut tools = (0..120)
        .map(|i| json!({"type":"function","function":declaration(i)}))
        .collect::<Vec<_>>();
    let variants = (0..12)
        .map(|i| json!({"type":"integer","minimum":i}))
        .collect::<Vec<_>>();
    let params = &mut tools[119]["function"]["parameters"];
    params["$defs"] = json!({"color":{"enum":palette}});
    params["properties"]["colors"]["items"] = json!({"$ref":"#/$defs/color"});
    params["properties"]["size"] = json!({"oneOf":choices});
    params["properties"]["offset"] = json!({"anyOf":variants});
    let prepare = |tools: &[Value]| {
        let body = json!({"messages":[{"role":"user","content":"Choose a tile."}],"stream":true,"tools":tools,"tool_choice":"auto"});
        let req = convert(Surface::Chat, &serde_json::to_vec(&body).unwrap(), &[])
            .unwrap()
            .request;
        model.prepare(&req, &[])
    };
    let valid = prepare(&tools).unwrap();
    assert_eq!(valid.output.effective_tools.len(), 120);
    // A single intersection can multiply the work on a strict tool even when
    // each union and the rest of the catalog would fit independently.
    tools[119]["function"]["parameters"]["properties"]["offset"] = json!({
        "allOf":vec![json!({"anyOf":variants});5]
    });
    // Non-strict tool parameters enter prompt rendering only, not schema compilation.
    assert_eq!(prepare(&tools).unwrap().output.effective_tools.len(), 120);
    tools[119]["function"]["strict"] = json!(true);
    let err = prepare(&tools).expect_err("strict expansion must be bounded");
    assert_eq!(err.path.as_deref(), Some("tools"));
    assert!(err.message.contains("expansion"));
    assert_eq!(
        prepare(&tools[..119]).unwrap().output.effective_tools.len(),
        119
    );
}
