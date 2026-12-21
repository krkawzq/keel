use keel_protocol::{Error, Incoming, Json, Request, Surface, convert};
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};

#[test]
fn normalization_limits_shared_names_and_dense_values_without_limiting_tool_count() {
    let declarations: Vec<_> = (0..338)
        .map(|i| {
            json!({
                "type":"function", "name":format!("read_{i}"), "input_schema":{"type":"object"}
            })
        })
        .collect();
    for surface in [
        Surface::Chat,
        Surface::Messages,
        Surface::Responses,
        Surface::CountTokens,
    ] {
        let mut body = json!({
            "messages":[{"role":"user","content":"hello"}], "input":"hello",
            "tools":[{"type":"namespace","name":"files","tools":declarations}],
            "temperature":"NaN", "top_p":"1e999", "max_tokens":0, "opaque":{"extra":true}
        });
        let parse = |body: &Value| convert(surface, &serde_json::to_vec(body).unwrap(), &[]);
        let request = parse(&body).unwrap().request;
        assert_eq!(request.max_completion_tokens, Some(0));
        assert_eq!((request.temperature, request.top_p), (None, None));
        let tools = request.tools.unwrap();
        assert_eq!(tools.len(), 338);
        assert_eq!(tools[337].name(), "files__read_337");
        body["tools"][0]["name"] = json!("x".repeat(1025));
        assert_eq!(
            keel_protocol::ApiError::from(parse(&body).unwrap_err()).http_status(),
            413
        );
        let split = json!({"role":"user","name":"x".repeat(1025),
            "content":["a",{"type":"tool_result","content":"b"},"c"]});
        assert!(matches!(
            parse(&json!({"messages":[split],"input":[split]})),
            Err(Error::TooLarge(_))
        ));
        assert!(matches!(
            convert(surface, b"{\"input\":\"\xff\"}", &[]),
            Err(Error::InvalidJson { .. })
        ));
    }
    let dense = format!(r#"{{"input":"ok","other":[{}0]}}"#, "0,".repeat(1 << 20));
    assert!(matches!(
        convert(Surface::Responses, dense.as_bytes(), &[]),
        Err(Error::TooLarge(_))
    ));
}

#[test]
fn normalizes_cache_salt_by_string_shape_on_every_surface() {
    for surface in [
        Surface::Chat,
        Surface::Messages,
        Surface::CountTokens,
        Surface::Responses,
    ] {
        let body = if surface == Surface::Responses {
            json!({"input":"Hi"})
        } else {
            json!({"messages":[{"role":"user","content":"Hi"}]})
        };
        assert!(
            normalized(surface, body.clone())
                .get("cache_salt")
                .is_none()
        );
        for salt in [
            json!(" \tisolated 🔐\n "),
            json!(""),
            json!(42),
            json!(null),
            json!({}),
        ] {
            let mut body = body.clone();
            body["cache_salt"] = salt.clone();
            let request = normalized(surface, body);
            assert_eq!(request.get("cache_salt"), salt.is_string().then_some(&salt));
            let decoded: Request = serde_json::from_value(request).unwrap();
            assert_eq!(decoded.cache_salt.as_deref(), salt.as_str());
        }
    }
}

#[test]
fn chat_normalizes_exact_integers_and_saturates_finite_overflow() {
    for (text, expected) in [
        ("42", Some(42)),
        ("-12", Some(-12)),
        ("9007199254740993", Some(9_007_199_254_740_993)),
        ("9007199254740993.0", Some(9_007_199_254_740_993)),
        ("9223372036854775806.00", Some(i64::MAX - 1)),
        ("-9223372036854775807.0", Some(i64::MIN + 1)),
        ("9223372036854775808", Some(i64::MAX)),
        ("-9223372036854775809", Some(i64::MIN)),
        ("1e30", Some(i64::MAX)),
        ("-1e30", Some(i64::MIN)),
        ("1e3", Some(1000)),
        ("8192.0", Some(8192)),
        ("0.0020e3", Some(2)),
        ("1000e-3", Some(1)),
        ("0e-400", Some(0)),
        ("1.5", None),
        ("9007199254740993.1", None),
        ("92233720368547758080.1", None),
        ("1001e-3", None),
        ("1e-400", None),
        ("1e400", None),
        ("-1e400", None),
    ] {
        for value in [text.to_owned(), format!("\" {text} \"")] {
            let raw = format!(
                r#"{{"messages":[{{"role":"user","content":"Hi"}}],"max_tokens":{value}}}"#
            );
            let request = convert(Surface::Chat, raw.as_bytes(), &[]).unwrap().request;
            assert_eq!(request.max_completion_tokens, expected, "{value}");
        }
    }
    for text in ["NaN", "Infinity", "1e", ".", "1.2.3"] {
        let request = normalized(
            Surface::Chat,
            json!({"messages":[{"role":"user","content":"Hi"}],"max_tokens":text}),
        );
        assert!(request.get("max_completion_tokens").is_none(), "{text}");
    }
}

#[test]
fn chat_normalizes_effort_from_direct_and_nested_parameters() {
    for (raw, expected) in [
        (
            br#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":50,"reasoning":{"effort":"HIGH"}}"#.as_slice(),
            "50",
        ),
        (
            br#"{"messages":[{"role":"user","content":"Hi"}],"reasoning":{"effort":50}}"#,
            "50",
        ),
        (
            br#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":false,"reasoning":{"effort":"HIGH"}}"#,
            "high",
        ),
    ] {
        let request = convert(Surface::Chat, raw, &[]).unwrap().request;
        assert_eq!(request.reasoning_effort.as_deref(), Some(expected));
    }
}

#[test]
fn responses_preserves_numeric_effort_text() {
    let raw = br#"{"input":"Hi","reasoning":{"effort":5.00E+1}}"#;
    let request = convert(Surface::Responses, raw, &[]).unwrap().request;
    assert_eq!(request.reasoning_effort.as_deref(), Some("5.00e+1"));
}

#[test]
fn anthropic_preserves_numeric_effort_text() {
    let raw = br#"{"messages":[{"role":"user","content":"Hi"}],"output_config":{"effort":50}}"#;
    let request = convert(Surface::Messages, raw, &[]).unwrap().request;
    assert_eq!(request.reasoning_effort.as_deref(), Some("50"));
}

#[test]
fn anthropic_keeps_thinking_budget_when_disabled() {
    let request = normalized(
        Surface::Messages,
        json!({
            "messages":[{"role":"user","content":"Hi"}],
            "thinking":{"type":"disabled","budget_tokens":2048}
        }),
    );
    assert_eq!(request["thinking"], json!({"type":"disabled"}));
    assert_eq!(request["thinking_token_budget"], 2048);
}

#[derive(Deserialize)]
struct Fixture {
    body: Box<RawValue>,
    request: Value,
}

fn fixture(surface: Surface, source: &str, headers: &[(&str, &str)]) -> Incoming {
    let fixture: Fixture = serde_json::from_str(source).unwrap();
    let incoming = convert(surface, fixture.body.get().as_bytes(), headers).unwrap();
    let serialized = serde_json::to_string(&incoming.request).unwrap();
    let value: Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(value, fixture.request);
    assert_eq!(incoming.envelope.surface, surface);
    assert_eq!(
        serde_json::from_str::<Request>(&serialized).unwrap(),
        incoming.request
    );
    incoming
}

#[test]
fn chat_normalizes_standard_fields_and_legacy_calls() {
    fixture(
        Surface::Chat,
        include_str!("fixtures/chat.json"),
        &[("anthropic-version", "ignored")],
    );
}

#[test]
fn anthropic_normalizes_content_and_splits_tool_outputs() {
    for surface in [Surface::Messages, Surface::CountTokens] {
        let incoming = fixture(
            surface,
            include_str!("fixtures/messages.json"),
            &[
                ("Anthropic-Version", "2023-06-01"),
                ("anthropic-beta", "alpha"),
                ("Anthropic-Beta", "beta"),
            ],
        );
        assert_eq!(
            incoming.envelope.anthropic_version.as_deref(),
            Some("2023-06-01")
        );
        assert_eq!(
            incoming.envelope.anthropic_beta.as_deref(),
            Some("alpha,beta")
        );
        assert_eq!(
            incoming.envelope.thinking_display.as_deref(),
            Some("summarized")
        );
    }
}

#[test]
fn responses_groups_items_and_preserves_response_options() {
    let incoming = fixture(
        Surface::Responses,
        include_str!("fixtures/responses.json"),
        &[],
    );
    assert_eq!(
        incoming.envelope.include.unwrap(),
        [
            "reasoning.encrypted_content",
            "message.output_text.logprobs"
        ]
    );
    assert_eq!(
        incoming.envelope.reasoning_summary.as_deref(),
        Some("concise")
    );
}

fn normalized(surface: Surface, body: Value) -> Value {
    let incoming = convert(surface, body.to_string().as_bytes(), &[]).unwrap();
    serde_json::to_value(incoming.request).unwrap()
}

#[test]
fn resolved_image_is_reserved_for_the_standard_request() {
    let body = json!({"messages":[{"role":"user","content":[
        {"type":"text","text":"hello"}, {"type":"image","media":0}
    ]}]});
    let request: Request = serde_json::from_str(&body.to_string()).unwrap();
    assert_eq!(serde_json::to_value(request).unwrap(), body);
    assert_eq!(
        normalized(Surface::Chat, body)["messages"][0]["content"],
        json!([{"type":"text","text":"hello"}])
    );
}

#[test]
fn chat_accepts_legacy_fallbacks_and_string_stop() {
    let base = json!({
        "messages":[{"role":"user","content":"hello"}],
        "max_tokens":"64","stop":"FIN","user_id":"legacy-user"
    });
    for (choice, expected) in [
        (json!("auto"), json!("auto")),
        (json!("none"), json!("none")),
        (
            json!({"name":"old"}),
            json!({"type":"function","function":{"name":"old"}}),
        ),
    ] {
        let mut body = base.clone();
        body["function_call"] = choice;
        let request = normalized(Surface::Chat, body);
        assert_eq!(request["max_completion_tokens"], 64);
        assert_eq!(request["stop"], json!(["FIN"]));
        assert_eq!(request["user"], "legacy-user");
        assert_eq!(request["tool_choice"], expected);
    }
}

#[test]
fn anthropic_handles_other_thinking_and_choice_modes() {
    for (thinking, canonical) in [
        ("disabled", "disabled"),
        ("between_tools", "disabled"),
        ("adaptive", "adaptive"),
    ] {
        for (choice, canonical_choice) in [("auto", "auto"), ("none", "none"), ("any", "required")]
        {
            let request = normalized(
                Surface::Messages,
                json!({
                    "system":"root",
                    "messages":[{"role":"user","content":{"type":"tool_result","content":"unmatched"}}],
                    "thinking":{"type":thinking,"budget_tokens":1},
                    "tool_choice":{"type":choice,"disable_parallel_tool_use":false},
                    "output_format":{"type":"json_schema","schema":{"type":"string"}}
                }),
            );
            assert_eq!(
                request["messages"],
                json!([
                    {"role":"system","content":[{"type":"text","text":"root"}]},
                    {"role":"tool","content":[{"type":"text","text":"unmatched"}]}
                ])
            );
            assert_eq!(request["thinking"], json!({"type":canonical}));
            assert_eq!(request["tool_choice"], canonical_choice);
            assert_eq!(
                request["response_format"],
                json!({"type":"json_schema","json_schema":{"schema":{"type":"string"}}})
            );
            assert_eq!(request["thinking_token_budget"], 1);
            assert!(request.get("parallel_tool_calls").is_none());
        }
    }
}

#[test]
fn responses_handles_string_input_formats_and_positive_logprobs() {
    for format in ["text", "json_object", "unrecognized"] {
        let request = normalized(
            Surface::Responses,
            json!({
                "input":"hello","top_logprobs":2,
                "text":{"format":{"type":format}},
                "tool_choice":{"type":"mcp","server_label":"ignored"}
            }),
        );
        assert_eq!(
            request["messages"],
            json!([{"role":"user","content":[{"type":"text","text":"hello"}]}])
        );
        assert_eq!(request["top_logprobs"], 2);
        assert_eq!(request["logprobs"], true);
        assert!(request.get("tool_choice").is_none());
        if format == "unrecognized" {
            assert!(request.get("response_format").is_none());
        } else {
            assert_eq!(request["response_format"], json!({"type":format}));
        }
    }
}

#[test]
fn json_objects_keep_source_order_last_duplicate_values_and_full_numbers() {
    let body = br#"{
        "temperature":"0.12345678901234567",
        "messages":[{"role":"assistant","content":[{
          "type":"tool_use","name":"opaque","input":{"z":0,"a":[1.234567890123456789e+05,5e-324],"z":-123456789012345678901234567890}
        }]}],
        "tools":[{"name":"opaque","input_schema":{"z":false,"a":18446744073709551616,"z":true}}],
        "output_format":{"type":"json_schema","schema":{"z":null,"a":0.10,"z":{"y":9999999999999999999999,"b":-0}}}
    }"#;
    let incoming = convert(Surface::Messages, body, &[]).unwrap();
    let request = incoming.request;
    let serialized = serde_json::to_string(&request).unwrap();
    assert!(serialized.contains(r#""parameters":{"z":true,"a":18446744073709551616}"#));
    assert!(serialized.contains(r#""schema":{"z":{"y":9999999999999999999999,"b":-0},"a":0.10}"#));
    let calls = &request.messages[0].tool_calls;
    let keel_protocol::ToolCallKind::Function { function } = &calls[0].kind else {
        panic!("expected function")
    };
    assert_eq!(
        function.arguments,
        r#"{"z":-123456789012345678901234567890,"a":[1.234567890123456789e+05,5e-324]}"#
    );

    let reread: Request = serde_json::from_str(&serialized).unwrap();
    assert_eq!(reread, request);
    let json: Json = serde_json::from_str(&function.arguments).unwrap();
    let keys: Vec<_> = json
        .as_object()
        .unwrap()
        .iter()
        .map(|(key, _)| key)
        .collect();
    assert_eq!(keys, ["z", "a"]);
}

#[test]
fn diagnoses_invalid_json_and_missing_messages() {
    for invalid in [
        b"[".as_slice(),
        b"{} true",
        b"{\"x\":}",
        b"{\"x\":00}",
        b"{\"x\":\"\xff\"}",
        b"{\"x\":\"\x01\"}",
    ] {
        assert!(matches!(
            convert(Surface::Chat, invalid, &[]),
            Err(Error::InvalidJson { .. })
        ));
    }
    for invalid in [b"[]".as_slice(), b"null", b"1", b"\"text\""] {
        assert_eq!(
            convert(Surface::Chat, invalid, &[]),
            Err(Error::InvalidBody)
        );
    }
    for (surface, body) in [
        (Surface::Chat, "{}"),
        (
            Surface::Chat,
            r#"{"messages":[{"role":"assistant","content":null},{"role":"assistant","content":""}]}"#,
        ),
        (
            Surface::Messages,
            r#"{"messages":[{"role":"user","content":[{"type":"mcp_tool_result"}]}]}"#,
        ),
        (Surface::CountTokens, r#"{"messages":[]}"#),
        (
            Surface::Responses,
            r#"{"input":[{"type":"item_reference","id":"unexpanded"},{"type":"reasoning","summary":[{"type":"unknown","text":"unrecognized"}]}]}"#,
        ),
    ] {
        assert_eq!(
            convert(surface, body.as_bytes(), &[]),
            Err(Error::NoMessages)
        );
    }
}

#[test]
fn function_tools_keep_order_extensions_and_deferral() {
    let cases = [
        (
            Surface::Chat,
            r#"{"messages":[{"content":"hi"}],"tools":[{"type":"function","defer_loading":true,"function":{"z":null,"description":"doc","parameters":{"$schema":"example","y":0,"x":1},"name":"find","strict":"false","a":7}}]}"#,
            r#""function":{"z":null,"description":"doc","parameters":{"$schema":"example","y":0,"x":1},"name":"find","strict":false,"a":7},"defer_loading":true"#,
            "find",
            true,
        ),
        (
            Surface::Messages,
            r#"{"messages":[{"content":"hi"}],"tools":[{"defer_loading":false,"input_examples":[],"input_schema":{"type":"object"},"strict":true,"description":"doc","name":"find","cache_control":{"type":"ephemeral"}}]}"#,
            r#""function":{"input_examples":[],"parameters":{"type":"object"},"strict":true,"description":"doc","name":"find"},"defer_loading":false,"cache_control":{"type":"ephemeral"}"#,
            "find",
            false,
        ),
        (
            Surface::Responses,
            r#"{"input":"hi","tools":[{"type":"namespace","name":"fs","tools":[{"z":1,"description":"doc","type":"function","defer_loading":true,"strict":false,"parameters":{"type":"object"},"name":"find","a":2}]}]}"#,
            r#""function":{"z":1,"description":"doc","strict":false,"parameters":{"type":"object"},"name":"fs__find","a":2},"defer_loading":true"#,
            "fs__find",
            true,
        ),
    ];
    for (surface, body, expected, name, defer_loading) in cases {
        let request = convert(surface, body.as_bytes(), &[]).unwrap().request;
        let tool = &request.tools.as_ref().unwrap()[0];
        let keel_protocol::ToolKind::Function { function } = &tool.kind else {
            panic!("expected function");
        };
        assert_eq!(function.name(), name);
        assert_eq!(function.description(), Some("doc"));
        assert!(function.parameters().is_some());
        assert_eq!(function.strict(), Some(!defer_loading));
        assert_eq!(function.defer_loading, Some(defer_loading));
        assert!(function.as_object().get("name").is_some());
        let serialized = serde_json::to_string(&request).unwrap();
        assert!(serialized.contains(expected), "{serialized}");
        assert_eq!(
            serde_json::from_str::<Request>(&serialized).unwrap(),
            request
        );
    }
}

#[test]
fn normalizes_harness_requests() {
    let responses = fixture(
        Surface::Responses,
        include_str!("fixtures/harness/responses-namespaces.json"),
        &[],
    );
    assert_eq!(
        responses.envelope.include.as_deref(),
        Some(&["reasoning.encrypted_content".to_owned()][..])
    );
    assert_eq!(
        responses.envelope.reasoning_summary.as_deref(),
        Some("concise")
    );
    fixture(
        Surface::Messages,
        include_str!("fixtures/harness/messages-cache-control.json"),
        &[
            ("anthropic-version", "2023-06-01"),
            ("anthropic-beta", "synthetic"),
        ],
    );
    fixture(
        Surface::Chat,
        include_str!("fixtures/harness/chat-template-options.json"),
        &[],
    );
    fixture(
        Surface::Chat,
        include_str!("fixtures/harness/chat-parallel-tools.json"),
        &[],
    );
    let chat = fixture(
        Surface::Chat,
        include_str!("fixtures/harness/chat-reasoning.json"),
        &[],
    );
    assert_eq!(chat.envelope.reasoning_exclude, Some(true));
}

#[test]
fn replays_normalized_request_with_media_index_and_opaque_tool_fields() {
    let source = r#"{"messages":[{"role":"user","content":[{"type":"image","media":2},{"type":"image_url","image_url":{}}]}],"tools":[{"type":"function","function":{"vendor":null,"name":"read","parameters":{"z":1e400,"a":-0}},"defer_loading":false}]}"#;
    let request: Request = serde_json::from_str(source).unwrap();
    assert_eq!(serde_json::to_string(&request).unwrap(), source);
}

#[test]
fn prefers_standard_thinking_and_summary_fields() {
    let chat = convert(Surface::Chat, br#"{"messages":[{"content":[]}],"thinking":{"type":"adaptive"},"thinking_token_budget":42,"reasoning":{"enabled":false},"enable_thinking":false,"thinking_budget":128}"#, &[]).unwrap();
    assert_eq!(
        chat.request.thinking.unwrap().kind,
        keel_protocol::ThinkingKind::Adaptive
    );
    assert_eq!(chat.request.thinking_token_budget, Some(42));
    let responses = convert(
        Surface::Responses,
        br#"{"input":"hi","reasoning":{"summary":"auto","generate_summary":"detailed"}}"#,
        &[],
    )
    .unwrap();
    assert_eq!(
        responses.envelope.reasoning_summary.as_deref(),
        Some("auto")
    );
}

#[test]
fn colliding_tool_names_prefer_the_original_identity() {
    let request = normalized(
        Surface::Responses,
        json!({
            "input":[{"type":"function_call","name":"fs__read","call_id":"first","arguments":"{}"},
                     {"type":"function_call","namespace":"fs","name":"read","call_id":"second","arguments":"{}"}],
            "tools":[
                {"type":"namespace","name":"fs","tools":[{"type":"function","name":"read","description":"first"}]},
                {"type":"function","name":"fs__read","description":"second"}
            ],
            "tool_choice":{"type":"function","name":"fs__read"}
        }),
    );
    assert_eq!(request["tools"][0]["function"]["name"], "fs__read");
    assert_eq!(request["tools"][1]["function"]["name"], "fs__read__2");
    assert_eq!(request["tool_choice"]["function"]["name"], "fs__read__2");
    assert_eq!(
        request["tools"][0]["origin"],
        json!({"name":"read","namespace":"fs"})
    );
    assert_eq!(request["tools"][1]["origin"], json!({"name":"fs__read"}));
    let calls = &request["messages"][0]["tool_calls"];
    assert_eq!(calls[0]["function"]["name"], "fs__read__2");
    assert_eq!(calls[1]["function"]["name"], "fs__read");
}

#[test]
fn parser_keeps_number_lexemes_and_reports_the_depth_boundary() {
    let accepted = format!(
        r#"{{"messages":[{{"content":"hi"}}],"extra":{}0{}}}"#,
        "[".repeat(126),
        "]".repeat(126)
    );
    assert!(convert(Surface::Chat, accepted.as_bytes(), &[]).is_ok());
    let too_deep = format!(
        r#"{{"messages":[{{"content":"hi"}}],"extra":{}0{}}}"#,
        "[".repeat(127),
        "]".repeat(127)
    );
    assert!(matches!(
        convert(Surface::Chat, too_deep.as_bytes(), &[]),
        Err(Error::InvalidJson {
            reason: "JSON nesting limit exceeded",
            ..
        })
    ));
    let body = br#"{"messages":[{"content":"\ud83d\ude42"}],"temperature":1e400,"metadata":{"exponent":1e400,"zero":-0}}"#;
    let request = convert(Surface::Chat, body, &[]).unwrap().request;
    assert!(request.temperature.is_none());
    let serialized = serde_json::to_string(&request).unwrap();
    assert!(serialized.contains(r#""exponent":1e400,"zero":-0"#));
    assert!(serialized.contains("🙂"));
}

#[test]
fn recognizes_thinking_and_tool_results_across_surfaces() {
    let history = json!([
        {"role":"user","content":"start"},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":"a","text":"ignored","signature":"opaque"},
            {"type":"reasoning","reasoning":"b"},
            {"type":"reasoning_content","content":[{"text":"c"},{"text":"d"}],"encrypted_content":"ciphertext"},
            {"type":"redacted_thinking","data":"redacted"},
            {"type":"text","text":"answer"}
        ]},
        {"role":"user","content":[
            {"type":"text","text":"before"},
            {"type":"tool_result","tool_use_id":"call_1","content":"result","is_error":true},
            {"type":"input_text","text":null},
            {"type":"text","text":"after"}
        ]},
        {"role":"user","content":[{"type":"text","text":null}]},
        {"role":"user","content":[]}
    ]);
    for (surface, key) in [
        (Surface::Chat, "messages"),
        (Surface::Messages, "messages"),
        (Surface::CountTokens, "messages"),
        (Surface::Responses, "input"),
    ] {
        let body = serde_json::to_vec(&json!({key: history})).unwrap();
        let request = convert(surface, &body, &[]).unwrap().request;
        let messages = serde_json::to_value(request.messages).unwrap();
        assert_eq!(
            messages,
            json!([
                {"role":"user","content":[{"type":"text","text":"start"}]},
                {"role":"assistant","reasoning_content":"abcd","reasoning_encrypted":["opaque","ciphertext","redacted"],
                    "content":[{"type":"text","text":"answer"}]},
                {"role":"user","content":[{"type":"text","text":"before"}]},
                {"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"result"}],"is_error":true},
                {"role":"user","content":[{"type":"text","text":"after"}]},
                {"role":"user","content":[]}
            ]),
            "{surface:?}"
        );
    }
}

#[test]
fn chat_thinking_blocks_respect_explicit_reasoning() {
    let request = convert(Surface::Chat, br#"{
        "messages":[
            {"role":"assistant","reasoning_content":"explicit","content":[{"type":"thinking","thinking":"from part","signature":"opaque"}]},
            {"role":"assistant","reasoning_content":"","content":[{"type":"thinking","thinking":"fallback"}]},
            {"role":"user","content":"next"}
        ]
    }"#, &[]).unwrap().request;
    assert_eq!(
        request.messages[0].reasoning_content.as_deref(),
        Some("explicit")
    );
    assert_eq!(request.messages[0].reasoning_encrypted, ["opaque"]);
    assert_eq!(
        request.messages[1].reasoning_content.as_deref(),
        Some("fallback")
    );
    assert!(request.messages[1].content.is_empty());
}

#[test]
fn flat_functions_keep_client_order_across_surfaces() {
    let tools = r#"[{"description":"details","type":"function","parameters":{"type":"object"},"defer_loading":true,"x-client-ext":4,"name":"lookup","strict":true,"cache_control":{"type":"ephemeral"}}]"#;
    for (surface, input) in [
        (
            Surface::Chat,
            r#""messages":[{"role":"user","content":"q"}]"#,
        ),
        (Surface::Responses, r#""input":"q""#),
    ] {
        let body = format!(r#"{{{input},"tools":{tools}}}"#);
        let request = convert(surface, body.as_bytes(), &[]).unwrap().request;
        let tools = request.tools.unwrap();
        let keel_protocol::ToolKind::Function { function } = &tools[0].kind else {
            panic!("expected function");
        };
        let keys: Vec<_> = function.as_object().iter().map(|(key, _)| key).collect();
        assert_eq!(
            keys,
            [
                "description",
                "parameters",
                "x-client-ext",
                "name",
                "strict"
            ],
            "{surface:?}"
        );
        assert_eq!(function.defer_loading, Some(true));
        assert!(
            tools[0]
                .cache_control
                .as_ref()
                .is_some_and(
                    |control| control.get("type").and_then(Json::as_str) == Some("ephemeral")
                )
        );
    }
}

#[test]
fn hosted_tools_are_dropped_with_their_history_and_choice() {
    for kind in [
        "web_search_call",
        "file_search_call",
        "code_interpreter_call",
        "image_generation_call",
        "mcp_call",
        "computer_call",
        "local_shell_call",
        "shell_call",
        "apply_patch_call",
        "tool_search_call",
    ] {
        let request = normalized(
            Surface::Responses,
            json!({
                "input":[
                    {"role":"user","content":"run"},
                    {"type":kind,"call_id":"hosted"},
                    {"type":"function_call","call_id":"local","name":"local","arguments":"{}"},
                    {"type":format!("{kind}_output"),"call_id":"hosted","output":"hidden"},
                    {"type":"function_call_output","call_id":"local","output":"visible"}
                ],
                "tools":[{"type":"function","name":"local"},{"type":"web_search_preview"}],
                "tool_choice":{"type":"web_search_preview"}
            }),
        );
        assert!(request.get("tool_choice").is_none());
        assert_eq!(
            request["tools"],
            json!([{"type":"function","function":{"name":"local"}}])
        );
        assert_eq!(
            request["messages"][1]["tool_calls"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(request["messages"].as_array().unwrap().len(), 3);
        assert_eq!(request["messages"][2]["tool_call_id"], "local");
    }

    for surface in [Surface::Messages, Surface::CountTokens] {
        let request = normalized(
            surface,
            json!({
                "mcp_servers":[{"name":"mcp"}],
                "tools":[{"type":"web_search_20250305","name":"search"},{"name":"local"}],
                "tool_choice":{"type":"tool","name":"search","disable_parallel_tool_use":true},
                "messages":[
                    {"role":"user","content":"run"},
                    {"role":"assistant","content":[
                        {"type":"server_tool_use","id":"hosted","name":"search","input":{}},
                        {"type":"mcp_tool_use","id":"mcp","name":"remote","input":{}},
                        {"type":"tool_use","id":"local","name":"local","input":{}}
                    ]},
                    {"role":"user","content":[
                        {"type":"mcp_tool_result","tool_use_id":"mcp","content":"hidden"},
                        {"type":"web_search_tool_result","tool_use_id":"hosted","content":"hidden"},
                        {"type":"tool_result","tool_use_id":"local","content":[
                            {"type":"tool_reference","tool_name":"raw name"},
                            {"type":"tool_reference","name":"unrecognized"}
                        ]}
                    ]}
                ]
            }),
        );
        assert!(request.get("mcp_servers").is_none());
        assert!(request.get("tool_choice").is_none());
        assert!(request.get("parallel_tool_calls").is_none());
        assert_eq!(request["tools"].as_array().unwrap().len(), 1);
        assert_eq!(
            request["messages"][1]["tool_calls"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(request["messages"].as_array().unwrap().len(), 3);
        assert_eq!(
            request["messages"][2],
            json!({
                "role":"tool","tool_call_id":"local","content":[{"type":"text","text":"raw name"}]
            })
        );
    }
}

#[test]
fn tool_table_resolves_by_kind_and_native_chat_namespace() {
    use keel_protocol::{ToolTable, ToolType};

    let body = br#"{
        "messages":[{"role":"user","content":"run"}],
        "tools":[
            {"type":"function","function":{"name":"echo","namespace":"box"}},
            {"type":"function","function":{"name":"echo","namespace":"box","description":"duplicate"}},
            {"type":"custom","custom":{"name":"echo"}}
        ],
        "tool_choice":{"type":"allowed_tools","mode":"required","tools":[
            {"type":"function","name":"echo"},
            {"type":"custom","name":"echo"},
            {"type":"custom","name":"echo","namespace":"box"},
            {"type":"function","name":"box::echo"}
        ]}
    }"#;
    let request = convert(Surface::Chat, body, &[]).unwrap().request;
    let tools = ToolTable::new(request.tools.as_deref().unwrap());
    assert_eq!(tools.tools().len(), 2);
    assert_eq!(tools.by_model("box::echo"), Some(0));
    assert_eq!(
        tools.by_origin(ToolType::Function, Some("box"), "echo"),
        Some(0)
    );
    assert_eq!(tools.by_origin(ToolType::Custom, None, "echo"), Some(1));
    assert_eq!(tools.resolve(ToolType::Custom, None, "box::echo"), None);
    let request = serde_json::to_value(request).unwrap();
    assert_eq!(
        request["tool_choice"]["allowed_tools"]["tools"],
        json!([
            {"type":"function","function":{"name":"box::echo"}},
            {"type":"custom","custom":{"name":"echo"}},
            {"type":"custom","custom":{"name":"echo","namespace":"box"}},
            {"type":"function","function":{"name":"box::echo"}}
        ])
    );
}

#[test]
fn idless_tool_results_stay_in_the_latest_user_turn() {
    let request = normalized(
        Surface::Chat,
        json!({"messages":[
            {"role":"user","content":"first"},
            {"role":"assistant","tool_calls":[{"id":"old","function":{"name":"check"}}]},
            {"role":"user","content":"second"},
            {"role":"assistant","tool_calls":[{"id":"new","function":{"name":"check"}}]},
            {"role":"tool","content":"paired within this turn"},
            {"role":"tool","content":"no latest candidate"},
            {"role":"tool","tool_call_id":"old","content":"explicit across turns"}
        ]}),
    );
    let messages = request["messages"].as_array().unwrap();
    assert_eq!(messages[4]["tool_call_id"], "new");
    assert!(messages[5].get("tool_call_id").is_none());
    assert_eq!(messages[6]["tool_call_id"], "old");
}

#[test]
fn explicit_tool_results_claim_only_matching_calls_before_idless_results() {
    let request = normalized(
        Surface::Responses,
        json!({"input":[
            {"type":"custom_tool_call","call_id":"custom","name":"echo","input":"hi"},
            {"type":"function_call","call_id":"function","name":"echo","arguments":"{}"},
            {"type":"function_call_output","call_id":"custom","output":"wrong type"},
            {"type":"function_call_output","output":"idless function"},
            {"type":"custom_tool_call_output","output":"idless custom"},
            {"type":"function_call_output","call_id":"function","output":"explicit function"},
            {"type":"custom_tool_call_output","call_id":"function","output":"wrong type after claim"}
        ]}),
    );
    let messages = request["messages"].as_array().unwrap();
    assert!(messages[1].get("tool_call_id").is_none());
    assert!(messages[2].get("tool_call_id").is_none());
    assert_eq!(messages[3]["tool_call_id"], "custom");
    assert_eq!(messages[4]["tool_call_id"], "function");
    assert!(messages[5].get("tool_call_id").is_none());

    let request = normalized(
        Surface::Chat,
        json!({"messages":[
            {"role":"assistant","tool_calls":[{"id":"lookup","function":{"name":"lookup"}}]},
            {"role":"function","name":"write","tool_call_id":"lookup","content":"wrong name"},
            {"role":"function","name":"lookup","content":"matched"}
        ]}),
    );
    assert!(request["messages"][1].get("tool_call_id").is_none());
    assert_eq!(request["messages"][2]["tool_call_id"], "lookup");
}

#[test]
fn recognized_tool_result_envelopes_survive_empty_content() {
    for (surface, key, message) in [
        (
            Surface::Responses,
            "input",
            json!({"type":"function_call_output","call_id":"known","output":[{"type":"unknown"}]}),
        ),
        (
            Surface::Chat,
            "messages",
            json!({"role":"tool","tool_call_id":"known","content":[{"type":"unknown"}]}),
        ),
        (
            Surface::Chat,
            "messages",
            json!({"role":"function","name":"echo","content":[{"type":"unknown"}]}),
        ),
        (
            Surface::Messages,
            "messages",
            json!({"role":"user","content":[{"type":"tool_result","tool_use_id":"known","content":[{"type":"unknown"}]}]}),
        ),
    ] {
        let assistant = if surface == Surface::Messages {
            json!({"role":"assistant","content":[{"type":"tool_use","id":"known","name":"echo","input":{}}]})
        } else {
            json!({"role":"assistant","tool_calls":[{"id":"known","function":{"name":"echo"}}]})
        };
        let request = normalized(surface, json!({key: [assistant, message]}));
        assert_eq!(
            request["messages"][1],
            json!({"role":"tool","tool_call_id":"known","content":[]})
        );
    }
}

#[test]
fn chat_and_responses_recognize_tool_use_blocks_and_merge_by_id() {
    for (surface, key) in [(Surface::Chat, "messages"), (Surface::Responses, "input")] {
        let raw = format!(
            r#"{{"{key}":[
            {{"role":"assistant","content":[
                {{"type":"tool_use","id":"embedded","name":"echo","input":{{"z":-0,"a":1E+4}}}},
                {{"type":"tool_use","id":"both","name":"ignored","input":{{}}}}
            ],"tool_calls":[{{"id":"both","function":{{"name":"modern"}}}}]}},
            {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"embedded","content":"ok"}}]}}
        ]}}"#
        );
        let request = convert(surface, raw.as_bytes(), &[]).unwrap().request;
        let messages = serde_json::to_value(request.messages).unwrap();
        assert_eq!(
            messages[0]["tool_calls"],
            json!([
                {"type":"function","id":"both","function":{"name":"modern","arguments":"{}"}},
                {"type":"function","id":"embedded","function":{"name":"echo","arguments":"{\"z\":-0,\"a\":1E+4}"}}
            ])
        );
        assert_eq!(messages[1]["tool_call_id"], "embedded");
    }
}

#[test]
fn structured_non_object_arguments_keep_the_call_and_result() {
    for (surface, raw) in [
        (Surface::Chat, br#"{"messages":[
            {"role":"assistant","tool_calls":[
                {"id":"array","function":{"name":"echo","arguments":[1E+2, {"z":1,"a":true}]}},
                {"id":"numeric","function":{"name":"echo","arguments":-0}},
                {"id":"boolean","function":{"name":"echo","arguments":false}},
                {"id":"null","function":{"name":"echo","arguments":null}},
                {"id":"missing","function":{"name":"echo"}}
            ]},
            {"role":"tool","tool_call_id":"array","content":"ok"}
        ]}"#.as_slice()),
        (Surface::Responses, br#"{"input":[
            {"type":"function_call","call_id":"array","name":"echo","arguments":[1E+2, {"z":1,"a":true}]},
            {"type":"function_call","call_id":"numeric","name":"echo","arguments":-0},
            {"type":"function_call","call_id":"boolean","name":"echo","arguments":false},
            {"type":"function_call","call_id":"null","name":"echo","arguments":null},
            {"type":"function_call","call_id":"missing","name":"echo"},
            {"type":"function_call_output","call_id":"array","output":"ok"}
        ]}"#),
        (Surface::Messages, br#"{"messages":[
            {"role":"assistant","content":[
                {"type":"tool_use","id":"array","name":"echo","input":[1E+2, {"z":1,"a":true}]},
                {"type":"tool_use","id":"numeric","name":"echo","input":-0},
                {"type":"tool_use","id":"boolean","name":"echo","input":false},
                {"type":"tool_use","id":"null","name":"echo","input":null},
                {"type":"tool_use","id":"missing","name":"echo"}
            ]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"array","content":"ok"}]}
        ]}"#),
    ] {
        let request = convert(surface, raw, &[]).unwrap().request;
        let messages = serde_json::to_value(request.messages).unwrap();
        let calls = messages[0]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 5);
        for (call, (id, arguments)) in calls.iter().zip([
            ("array", r#"[1E+2,{"z":1,"a":true}]"#),
            ("numeric", "-0"),
            ("boolean", "false"),
            ("null", "{}"),
            ("missing", "{}"),
        ]) {
            assert_eq!(call["id"], id);
            assert_eq!(call["function"]["arguments"], arguments);
        }
        assert_eq!(messages[1]["tool_call_id"], "array");
    }
}

#[test]
fn duplicate_legacy_function_calls_compare_json_or_fall_back_to_text() {
    for (modern, legacy, expected) in [
        ("{\"z\":true,\"x\":1}", "{ \"x\": 1, \"z\":true }", 1),
        ("misformatted", "misformatted", 1),
        ("misformatted", "other text", 2),
        (
            "{\"n\":1000000000000000000000000000001}",
            "{\"n\":1000000000000000000000000000002}",
            2,
        ),
    ] {
        let request = normalized(
            Surface::Chat,
            json!({"messages":[
                {"role":"assistant","tool_calls":[{"id":"modern","function":{"name":"echo","arguments":modern}}],
                    "function_call":{"name":"echo","arguments":legacy}},
                {"role":"function","name":"echo","content":"result"}
            ]}),
        );
        assert_eq!(
            request["messages"][0]["tool_calls"]
                .as_array()
                .unwrap()
                .len(),
            expected
        );
        assert_eq!(request["messages"][0]["tool_calls"][0]["id"], "modern");
        assert_eq!(request["messages"][1]["tool_call_id"], "modern");
    }
}

#[test]
fn nested_tool_metadata_moves_to_the_tool_with_outer_precedence() {
    let request = normalized(
        Surface::Chat,
        json!({
            "messages":[{"role":"user","content":"hi"}],
            "tools":[
                {"type":"function","cache_control":{"type":"outer"},"defer_loading":false,
                    "function":{"name":"echo","cache_control":{"type":"inner"},"defer_loading":true}},
                {"type":"function","function":{"name":"inner","cache_control":{"type":"inner"},"defer_loading":true}}
            ]
        }),
    );
    assert_eq!(
        request["tools"],
        json!([
            {"type":"function","function":{"name":"echo"},"cache_control":{"type":"outer"},"defer_loading":false},
            {"type":"function","function":{"name":"inner"},"cache_control":{"type":"inner"},"defer_loading":true}
        ])
    );
}

#[test]
fn anthropic_custom_declarations_are_functions_without_default_parameters() {
    for surface in [Surface::Messages, Surface::CountTokens] {
        let request = normalized(
            surface,
            json!({
                "messages":[{"role":"user","content":"hi"}],
                "tools":[{"type":"custom","name":"echo"},{"type":"custom","name":"schema","input_schema":false}]
            }),
        );
        assert_eq!(
            request["tools"],
            json!([
                {"type":"function","function":{"name":"echo"}},
                {"type":"function","function":{"name":"schema","parameters":false}}
            ])
        );
    }
}

#[test]
fn replayed_native_namespace_has_the_same_tool_identity() {
    use keel_protocol::{ToolTable, ToolType};

    let request: Request = serde_json::from_str(r#"{"messages":[{"role":"user"}],
        "tools":[{"type":"function","function":{"name":"lookup","namespace":{"name":"box","description":"Box utilities"}}}]}"#).unwrap();
    let table = ToolTable::new(request.tools.as_deref().unwrap());
    assert_eq!(table.by_model("box::lookup"), Some(0));
    assert_eq!(
        table.by_origin(ToolType::Function, Some("box"), "lookup"),
        Some(0)
    );
}

#[test]
fn responses_parses_reasoning_summary_text_when_content_is_absent() {
    let request = normalized(
        Surface::Responses,
        json!({
            "input": [
                {"role": "user", "content": "explain"},
                {
                    "type": "reasoning",
                    "id": "rs_1_0",
                    "status": "completed",
                    "summary": [
                        {"type": "summary_text", "text": "step 1. "},
                        {"type": "summary_text", "text": "step 2."}
                    ]
                },
                {
                    "type": "message",
                    "id": "msg_1_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "done"}]
                }
            ]
        }),
    );
    assert_eq!(
        request["messages"][1]["reasoning_content"],
        json!("step 1. step 2.")
    );
    assert_eq!(
        request["messages"][1]["content"],
        json!([{"type": "text", "text": "done"}])
    );
}

#[test]
fn tool_table_resolve_accepts_namespace_variants() {
    use keel_protocol::{ToolTable, ToolType};

    let body = json!({
        "input": "hi",
        "tools": [
            {
                "type": "namespace",
                "name": "math",
                "tools": [{"type": "function", "name": "add"}]
            },
            {
                "type": "function",
                "function": {"name": "echo", "namespace": "box"}
            }
        ]
    });
    let request = convert(Surface::Responses, body.to_string().as_bytes(), &[])
        .unwrap()
        .request;
    let table = ToolTable::new(request.tools.as_deref().unwrap());

    // Group-namespaced tool (`math__add`) resolves via all three spellings.
    assert_eq!(
        table.resolve(ToolType::Function, Some("math"), "add"),
        Some(0)
    );
    assert_eq!(
        table.resolve(ToolType::Function, None, "math::add"),
        Some(0)
    );
    assert_eq!(
        table.resolve(ToolType::Function, None, "math__add"),
        Some(0)
    );

    // Native-namespaced tool (`box::echo`) resolves via all three spellings.
    assert_eq!(
        table.resolve(ToolType::Function, Some("box"), "echo"),
        Some(1)
    );
    assert_eq!(
        table.resolve(ToolType::Function, None, "box::echo"),
        Some(1)
    );
    assert_eq!(
        table.resolve(ToolType::Function, None, "box__echo"),
        Some(1)
    );
}

#[test]
fn namespace_aliases_allow_overlapping_separator_characters() {
    let request = normalized(
        Surface::Chat,
        json!({
            "tools":[{"type":"function","function":{"name":"lookup","namespace":"box_"}}],
            "tool_choice":{"type":"function","function":{"name":"box___lookup"}},
            "messages":[{"role":"assistant","tool_calls":[
                {"function":{"name":"box___lookup","arguments":"{}"}}
            ]}]
        }),
    );
    assert_eq!(request["tool_choice"]["function"]["name"], "box_::lookup");
    assert_eq!(
        request["messages"][0]["tool_calls"][0]["function"]["name"],
        "box_::lookup"
    );
}

#[test]
fn duplicate_keys_preserve_order_across_object_sizes() {
    let raw = br#"{"messages":[{"content":"hello"}],"metadata":{"a":0,"b":1,"a":2,"c":3,"d":4,"e":5,"f":6,"g":7,"h":8,"\u0062":9,"i":10,"a":11}}"#;
    let request = convert(Surface::Chat, raw, &[]).unwrap().request;
    assert_eq!(
        serde_json::to_string(&request.metadata).unwrap(),
        r#"{"a":11,"b":9,"c":3,"d":4,"e":5,"f":6,"g":7,"h":8,"i":10}"#
    );
}

#[test]
fn compat_tolerates_null_unknown_bom_and_cross_surface_optional_fields() {
    // 1. All optional fields set to null + unknown extra fields succeed cleanly on all surfaces.
    for (surface, conversation_key, conversation_val) in [
        (
            Surface::Chat,
            "messages",
            json!([{"role": "user", "content": "hi"}]),
        ),
        (
            Surface::Messages,
            "messages",
            json!([{"role": "user", "content": "hi"}]),
        ),
        (Surface::Responses, "input", json!("hi")),
    ] {
        let mut map = serde_json::Map::new();
        for key in [
            "model",
            "system",
            "instructions",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "stop",
            "stop_sequences",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "stream",
            "stream_options",
            "reasoning_effort",
            "reasoning",
            "thinking",
            "output_config",
            "output_format",
            "response_format",
            "metadata",
            "cache_control",
            "service_tier",
            "user",
            "seed",
            "n",
            "logprobs",
            "top_logprobs",
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "prompt_cache_key",
            "safety_identifier",
        ] {
            map.insert(key.into(), Value::Null);
        }
        map.insert("best_of".into(), json!(3));
        map.insert("betas".into(), json!(["interleaved-thinking-2025-05-14"]));
        map.insert("vendor_future_flag".into(), json!({"nested": [1, 2, 3]}));
        map.insert(conversation_key.into(), conversation_val);
        let body = Value::Object(map);
        let req = convert(surface, body.to_string().as_bytes(), &[])
            .unwrap()
            .request;
        assert_eq!(req.messages.len(), 1, "{surface:?}");
        assert!(req.max_completion_tokens.is_none());
        assert!(req.tools.is_none());
        assert!(req.tool_choice.is_none());
    }

    // 2. Leading UTF-8 BOM is accepted; invalid JSON after BOM still reports exact byte offset.
    let bom_body = "\u{FEFF}{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    let bom_req = convert(Surface::Chat, bom_body.as_bytes(), &[])
        .unwrap()
        .request;
    assert_eq!(bom_req.messages.len(), 1);
    assert!(matches!(
        convert(Surface::Chat, "\u{FEFF}{bad}".as_bytes(), &[]),
        Err(Error::InvalidJson { offset: 4, .. })
    ));

    // 3. Case-insensitive roles, tool_choice modes, thinking types, shorthands, and nested input_schema.
    let req = normalized(
        Surface::Messages,
        json!({
            "system": "",
            "messages": [
                {"role": "SYSTEM", "content": "sys"},
                {"role": "User", "content": "hi"},
                {"role": "Assistant", "content": [
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thought"}]},
                    {"type": "text", "text": "ok"}
                ]},
                {"role": "USER", "content": "next"}
            ],
            "max_completion_tokens": 256,
            "reasoning_effort": "HIGH",
            "thinking": "ENABLED",
            "stream": false,
            "stream_options": {"include_usage": true},
            "tools": [
                {"type": "function", "function": {"name": "read", "input_schema": {"type": "object"}}}
            ],
            "tool_choice": {"type": "ANY"}
        }),
    );
    assert_eq!(req["messages"][0]["role"], "system");
    assert_eq!(req["messages"][1]["role"], "user");
    assert_eq!(req["messages"][2]["role"], "assistant");
    assert_eq!(req["messages"][2]["reasoning_content"], "thought");
    assert_eq!(req["max_completion_tokens"], 256);
    assert_eq!(req["reasoning_effort"], "high");
    assert_eq!(req["thinking"], json!({"type": "enabled"}));
    assert_eq!(req["tool_choice"], "required");
    assert_eq!(
        req["tools"][0]["function"]["parameters"],
        json!({"type": "object"})
    );

    // 4. Boolean shorthand `thinking: false`, empty `tools: []` with `tool_choice: "AUTO"`, and
    //    `max_output_tokens` fallback on Chat.
    let chat = normalized(
        Surface::Chat,
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": false,
            "max_output_tokens": 128,
            "tools": [],
            "tool_choice": "AUTO",
            "stream": false,
            "stream_options": {"include_usage": true}
        }),
    );
    assert_eq!(chat["thinking"], json!({"type": "disabled"}));
    assert_eq!(chat["max_completion_tokens"], 128);
    assert_eq!(chat["tools"], json!([]));
    assert_eq!(chat["tool_choice"], "auto");

    // 5. Responses accepts single-object `input`, bare strings inside `input` array, and `max_tokens` fallback.
    let single_obj = normalized(
        Surface::Responses,
        json!({
            "input": {"role": "user", "content": "one"},
            "max_tokens": 99
        }),
    );
    assert_eq!(
        single_obj["messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "one"}]}])
    );
    assert_eq!(single_obj["max_completion_tokens"], 99);

    let mixed_arr = normalized(
        Surface::Responses,
        json!({
            "input": ["first", {"role": "assistant", "content": "reply"}, "second"]
        }),
    );
    assert_eq!(
        mixed_arr["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "first"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
            {"role": "user", "content": [{"type": "text", "text": "second"}]}
        ])
    );
}

#[test]
fn assistant_reasoning_uses_one_readable_source() {
    for (surface, key) in [(Surface::Chat, "messages"), (Surface::Responses, "input")] {
        for (fields, expected) in [
            (
                json!({"reasoning_content":"main","reasoning":"alias"}),
                "main",
            ),
            (json!({"reasoning_content":"","reasoning":"alias"}), "alias"),
            (
                json!({"reasoning_content":null,"reasoning":"alias"}),
                "alias",
            ),
            (json!({"reasoning_content":42,"reasoning":"alias"}), "alias"),
            (
                json!({"reasoning_content":"","reasoning_details":[
                    {"type":"reasoning.text","text":"a"},{"type":"reasoning.text","text":"b"}
                ]}),
                "ab",
            ),
            (
                json!({"reasoning_content":"","reasoning":"alias","reasoning_details":[
                    {"type":"reasoning.text","text":"alias"}
                ]}),
                "alias",
            ),
        ] {
            let mut assistant = fields;
            assistant["role"] = json!("assistant");
            assistant["content"] = json!("answer");
            let request = normalized(
                surface,
                json!({key:[assistant,{"role":"user","content":"next"}]}),
            );
            assert_eq!(
                request["messages"][0]["reasoning_content"], expected,
                "{surface:?}"
            );
        }
    }
}
