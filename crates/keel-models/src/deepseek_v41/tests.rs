use std::{fs, path::PathBuf};

use keel_protocol::{Json, JsonObject, Surface, ToolType, convert};
use keel_render::{
    FinishReason, Model, OutputEvent, OutputParser, OutputSpec, OutputTool, ParsePolicy,
    PublishMode, ToolChoiceSpec, ToolIdentity, ToolPayload, Usage, assemble,
    compat::arguments,
    pyjson::{self, PyMap, PyValue},
};

use super::{
    DeepseekV41, Policy,
    encoding::{self, Block, Call, Message, Role},
    output, tokens,
};

#[test]
fn checkpoint_encoder_fixtures() {
    let Some(root) = std::env::var_os("KEEL_DEEPSEEK_V41_MODEL").map(PathBuf::from) else {
        return;
    };
    let model = DeepseekV41::load(&root, Policy::default()).unwrap();
    let root = root.join("encoding/tests");
    for i in 1..=5 {
        let raw = fs::read(root.join(format!("test_input_{i}.json"))).unwrap();
        let case: Json = serde_json::from_slice(&raw).unwrap();
        let mut images = 0;
        let mut messages = fixture_messages(
            items(case.as_object(), "messages")
                .or_else(|| case.as_array())
                .unwrap(),
            &mut images,
        );
        let mut context_images = 0;
        let context = fixture_messages(
            items(case.as_object(), "context").unwrap_or_default(),
            &mut context_images,
        );
        if let Some(tools) = items(case.as_object(), "tools") {
            messages[0].tools = tools.iter().map(fixture_tool).collect();
        }
        let thinking = case
            .as_object()
            .and_then(|case| text(case, "thinking_mode"))
            == Some("thinking");
        let effort = match case
            .as_object()
            .and_then(|case| case.get("reasoning_effort"))
        {
            Some(Json::String(effort)) if effort == "max" => 100,
            Some(Json::String(effort)) if effort == "low" => 50,
            Some(Json::Number(effort)) => effort.as_str().parse().unwrap(),
            _ => 75,
        };
        let encoded = encoding::encode(
            &model.config.tokens.literals,
            &model.config.tokens.assistant_literals,
            context,
            messages,
            encoding::Options {
                thinking,
                effort,
                drop_thinking: true,
                prefill_tool_calls: None,
            },
        )
        .unwrap();
        let expected = fs::read_to_string(root.join(format!("test_output_{i}.txt"))).unwrap();
        let offset =
            keel_render::golden::first_difference(encoded.prompt.text.bytes(), expected.bytes());
        if let Some(at) = offset {
            let excerpt = |text: &str| {
                String::from_utf8_lossy(
                    &text.as_bytes()[at.saturating_sub(40)..text.len().min(at + 80)],
                )
                .into_owned()
            };
            panic!(
                "checkpoint fixture {i} byte {at}: {:?} vs {:?}",
                excerpt(&encoded.prompt.text),
                excerpt(&expected)
            );
        }
        assert_eq!(encoded.prompt.media.len(), images, "checkpoint fixture {i}");
    }
}

fn items<'a>(object: Option<&'a JsonObject>, key: &str) -> Option<&'a [Json]> {
    object?.get(key)?.as_array()
}

fn text<'a>(object: &'a JsonObject, key: &str) -> Option<&'a str> {
    object.get(key)?.as_str()
}

fn fixture_messages<'a>(values: &'a [Json], images: &mut usize) -> Vec<Message<'a>> {
    values
        .iter()
        .map(|value| {
            let value = value.as_object().unwrap();
            let role = match text(value, "role").unwrap() {
                "user" => Role::User,
                "assistant" => Role::Assistant,
                "system" => Role::System,
                "tool" => Role::Tool,
                "latest_reminder" => Role::Reminder,
                _ => panic!("unsupported fixture role"),
            };
            let content = fixture_blocks(
                value.get("content_blocks").or_else(|| value.get("content")),
                images,
            );
            let mut result = Message::new(role, content);
            result.reasoning = text(value, "reasoning_content").unwrap_or("");
            result.task = text(value, "task");
            result.wo_eos = matches!(value.get("wo_eos"), Some(Json::Bool(true)));
            result.result_id = text(value, "tool_call_id").unwrap_or("");
            result.format = value.get("response_format").map(pyjson::from_protocol);
            result.tools = items(Some(value), "tools")
                .unwrap_or_default()
                .iter()
                .map(fixture_tool)
                .collect();
            result.calls = items(Some(value), "tool_calls")
                .unwrap_or_default()
                .iter()
                .map(|call| {
                    let call = call.as_object().unwrap();
                    let function = call.get("function").unwrap().as_object().unwrap();
                    Call {
                        id: text(call, "id")
                            .or_else(|| text(function, "id"))
                            .unwrap_or(""),
                        name: encoding::name(
                            text(function, "name").unwrap(),
                            text(call, "namespace").or_else(|| text(function, "namespace")),
                        ),
                        arguments: call_arguments(function),
                    }
                })
                .collect();
            result
        })
        .collect()
}

fn call_arguments(function: &JsonObject) -> PyMap {
    let raw = function
        .get("arguments")
        .map_or_else(|| PyValue::Object(PyMap::new()), pyjson::from_protocol);
    match raw {
        PyValue::Object(fields) => fields,
        PyValue::Str(ref text) if !matches!(text.trim(), "" | "null") => {
            arguments::decode(text).unwrap_or_else(|| PyMap::from([("arguments".into(), raw)]))
        }
        value => PyMap::from([("arguments".into(), value)]),
    }
}

fn fixture_blocks<'a>(value: Option<&'a Json>, images: &mut usize) -> Vec<Block<'a>> {
    match value {
        Some(Json::String(text)) => vec![Block::Text(text)],
        Some(Json::Array(parts)) => parts
            .iter()
            .map(|part| {
                let part = part.as_object().unwrap();
                match text(part, "type").unwrap() {
                    "text" => Block::Text(text(part, "text").unwrap_or("")),
                    "image" | "image_url" => {
                        let index = *images;
                        *images += 1;
                        Block::Image(index)
                    }
                    "tool_result" => Block::ToolResult {
                        id: text(part, "tool_use_id").unwrap_or(""),
                        content: fixture_blocks(part.get("content"), images),
                    },
                    kind => Block::Unsupported(kind),
                }
            })
            .collect(),
        _ => vec![Block::Text("")],
    }
}

fn fixture_tool(value: &Json) -> PyValue {
    let value = value.as_object().unwrap();
    let PyValue::Object(mut fields) = pyjson::from_protocol(value.get("function").unwrap()) else {
        panic!("checkpoint tool function")
    };
    encoding::qualify_tool(
        &mut fields,
        value.get("namespace").map(pyjson::from_protocol),
    );
    PyValue::Object(fields)
}

#[test]
fn internal_namespace_and_tool_declarations() {
    for (name, namespace, expected) in [
        ("lookup", r#""catalog""#, "catalog::lookup"),
        ("catalog::lookup", "null", "catalog::lookup"),
        ("catalog::lookup", r#""other""#, "catalog::lookup"),
    ] {
        let mut fields = PyMap::from([("name".into(), PyValue::Str(name.into()))]);
        encoding::qualify_tool(&mut fields, Some(pyjson::loads(namespace).unwrap()));
        assert_eq!(fields["name"], PyValue::Str(expected.into()));
    }
    let first = Message::new(Role::User, vec![Block::Text("First")]);
    let mut assistant = Message::new(Role::Assistant, vec![Block::Text("Answer")]);
    assistant.reasoning = "Kept because a system declares tools.";
    let mut system = Message::new(Role::System, vec![Block::Text("Mid")]);
    system.tools = vec![pyjson::loads(r#"{"name":"lookup"}"#).unwrap()];
    let mut last = Message::new(Role::User, vec![Block::Text("Task")]);
    last.task = Some("action");
    let literals = keel_render::LiteralSet::new([tokens::IMAGE], tokens::IMAGE).unwrap();
    let encoded = encoding::encode(
        &literals,
        &literals,
        vec![],
        vec![first, assistant, system, last],
        encoding::Options {
            thinking: true,
            effort: 75,
            drop_thinking: true,
            prefill_tool_calls: None,
        },
    )
    .unwrap();
    assert!(
        encoded
            .prompt
            .text
            .contains("Kept because a system declares tools.</think>Answer")
    );
    assert!(encoded.prompt.text.contains("<｜System｜>Mid\n\n## Tools"));
    assert!(
        encoded
            .prompt
            .text
            .ends_with("<｜Assistant｜><think><｜action｜>")
    );
    assert!(encoded.starts_in_reasoning);
}

#[test]
fn parameter_policy_resolves_thinking_and_ranges() {
    use super::params::Params;
    let body = br#"{"messages":[{"role":"user","content":"q"}],"thinking":{"type":"adaptive"},"reasoning_effort":"none","temperature":0.7,"top_p":0.1,"max_tokens":2,"thinking_token_budget":4096,"top_logprobs":90,"stop":["","done"]}"#;
    let mut request = convert(Surface::Chat, body, &[]).unwrap().request;
    let params = Params::new(&request, &Policy::default(), std::sync::Arc::from([])).unwrap();
    assert!(params.thinking);
    assert_eq!(params.effort_budget, 75);
    assert_eq!(params.generation.temperature, 1.0);
    assert_eq!(params.generation.top_p, 0.95);
    assert_eq!(params.generation.max_tokens, 2);
    assert_eq!(params.generation.thinking_budget, Some(1));
    assert_eq!(params.generation.logprobs, Some(20));
    assert_eq!(params.generation.stop, ["done"]);
    request.logprobs = Some(false);
    let params = Params::new(&request, &Policy::default(), std::sync::Arc::from([])).unwrap();
    assert_eq!(params.generation.logprobs, None);

    // Non-thinking mode respects user top_p clamped to (0, 1], defaulting to 1.0.
    let chat_body = br#"{"messages":[{"role":"user","content":"q"}],"thinking":{"type":"disabled"},"temperature":0.4,"top_p":0.65,"n":1,"seed":42}"#;
    let chat_req = convert(Surface::Chat, chat_body, &[]).unwrap().request;
    let chat_params = Params::new(&chat_req, &Policy::default(), std::sync::Arc::from([])).unwrap();
    assert!(!chat_params.thinking);
    assert_eq!(chat_params.generation.temperature, 0.4);
    assert_eq!(chat_params.generation.top_p, 0.65);
    assert_eq!(chat_params.generation.seed, Some(42));

    let zero_top_p = br#"{"messages":[{"role":"user","content":"q"}],"thinking":{"type":"disabled"},"top_p":0.0}"#;
    let zero_req = convert(Surface::Chat, zero_top_p, &[]).unwrap().request;
    let zero_params = Params::new(&zero_req, &Policy::default(), std::sync::Arc::from([])).unwrap();
    assert_eq!(zero_params.generation.top_p, f32::MIN_POSITIVE);

    // Reject n <= 0, n > 1, and negative seed with structured parameter errors.
    for (bad_body, expected_code, expected_param) in [
        (
            br#"{"messages":[{"role":"user","content":"q"}],"n":0}"#.as_slice(),
            "invalid_n",
            "n",
        ),
        (
            br#"{"messages":[{"role":"user","content":"q"}],"n":2}"#.as_slice(),
            "unsupported_n",
            "n",
        ),
        (
            br#"{"messages":[{"role":"user","content":"q"}],"seed":-7}"#.as_slice(),
            "invalid_seed",
            "seed",
        ),
    ] {
        let req = convert(Surface::Chat, bad_body, &[]).unwrap().request;
        let err = Params::new(&req, &Policy::default(), std::sync::Arc::from([]))
            .err()
            .expect("expected validation error");
        assert_eq!(err.code, expected_code);
        assert_eq!(err.path.as_deref(), Some(expected_param));
    }
}

const CONTROLS: tokens::Controls = tokens::Controls {
    bos: 1,
    eos: 2,
    thinking_start: 3,
    thinking_end: 4,
    dsml: 5,
    image: 6,
};

fn parser(thinking: bool, choice: ToolChoiceSpec) -> output::CompletionStream {
    output::CompletionStream::new(CONTROLS, parser_spec(thinking, choice))
}

fn parser_spec(thinking: bool, choice: ToolChoiceSpec) -> OutputSpec {
    OutputSpec {
        thinking,
        starts_in_reasoning: thinking,
        tool_choice: choice,
        effective_tools: [
            ("lookup", "lookup", None, ToolType::Function),
            (
                "catalog::lookup",
                "lookup",
                Some("catalog"),
                ToolType::Function,
            ),
            ("now", "now", None, ToolType::Function),
            ("raw", "raw", None, ToolType::Custom),
        ]
        .map(|(model_name, name, namespace, kind)| OutputTool {
            model_name: model_name.into(),
            identity: ToolIdentity {
                kind,
                ..identity(name, namespace)
            },
            validator: None,
            closed_keys: None,
        })
        .to_vec(),
        parallel_tool_calls: true,
        publish: PublishMode::Atomic,
        ..OutputSpec::default()
    }
}

fn identity(name: &str, namespace: Option<&str>) -> ToolIdentity {
    ToolIdentity {
        kind: ToolType::Function,
        name: name.into(),
        namespace: namespace.map(str::to_owned),
    }
}

fn feed(
    parser: &mut dyn OutputParser,
    text: &str,
    size: usize,
    events: &mut Vec<OutputEvent>,
) -> Result<(), keel_render::OutputError> {
    for (id, chunk) in output_tokens(text, || size) {
        parser.push(id, chunk, events)?;
    }
    Ok(())
}

fn output_tokens(mut rest: &str, mut chunk_size: impl FnMut() -> usize) -> Vec<(u32, &str)> {
    let mut result = Vec::new();
    while !rest.is_empty() {
        let native = [
            (tokens::END_THINK, CONTROLS.thinking_end),
            (tokens::THINK, CONTROLS.thinking_start),
            (tokens::DSML, CONTROLS.dsml),
            (tokens::EOS, CONTROLS.eos),
            (tokens::BOS, CONTROLS.bos),
        ];
        if let Some((marker, id)) = native
            .iter()
            .copied()
            .find(|(marker, _)| rest.starts_with(marker))
        {
            result.push((id, marker));
            rest = &rest[marker.len()..];
        } else {
            let boundary = native
                .iter()
                .filter_map(|(marker, _)| rest.find(marker))
                .min()
                .unwrap_or(rest.len());
            let chunk = &rest[..boundary];
            let take = chunk
                .char_indices()
                .nth(chunk_size())
                .map_or(chunk.len(), |(offset, _)| offset);
            result.push((99, &rest[..take]));
            rest = &rest[take..];
        }
    }
    result
}

fn coalesced(events: Vec<OutputEvent>) -> Vec<OutputEvent> {
    let mut result = Vec::new();
    for event in events {
        match (result.last_mut(), event) {
            (Some(OutputEvent::Reasoning(prev)), OutputEvent::Reasoning(text))
            | (Some(OutputEvent::Content(prev)), OutputEvent::Content(text)) => {
                prev.push_str(&text)
            }
            (_, event) => result.push(event),
        }
    }
    result
}

#[test]
fn streaming_both_calls_wrappers_and_empty_invocation() {
    for (open, close) in [
        (output::CALLS, output::CALLS_END),
        (output::TOOL_CALLS, output::TOOL_CALLS_END),
    ] {
        let text = format!(
            "reason</think>summary{open}<｜DSML｜ invoke\tname=\"catalog::lookup\">\n<｜DSML｜ parameter name=\"q\\\"Λ\" string=\"true\">q\" \\ x\n</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">[1,2]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"now\">\n\n</｜DSML｜ invoke>\n{close}{}",
            tokens::EOS
        );
        for chunk in 1..=24 {
            let mut parser = parser(true, ToolChoiceSpec::Auto);
            let mut events = Vec::new();
            feed(&mut parser, &text, chunk, &mut events).unwrap();
            parser.finish(FinishReason::Eos, &mut events).unwrap();
            let events = coalesced(events);
            assert_eq!(
                events,
                [
                    OutputEvent::Reasoning("reason".into()),
                    OutputEvent::Content("summary".into()),
                    OutputEvent::ToolCall {
                        index: 0,
                        tool: identity("lookup", Some("catalog")),
                        payload: ToolPayload::Function(
                            "{\"q\\\\\\\"Λ\": \"q\\\" \\\\ x\\n\", \"n\": [1,2]}".into()
                        ),
                    },
                    OutputEvent::ToolCall {
                        index: 1,
                        tool: identity("now", None),
                        payload: ToolPayload::Function("{}".into()),
                    },
                ],
                "chunk size {chunk}"
            );

            let spec = OutputSpec {
                publish: PublishMode::Incremental,
                ..parser_spec(true, ToolChoiceSpec::Auto)
            };
            let mut incremental = super::output_parser(CONTROLS, &spec);
            let mut deltas = Vec::new();
            feed(&mut *incremental, &text, chunk, &mut deltas).unwrap();
            incremental.finish(FinishReason::Eos, &mut deltas).unwrap();
            assert_eq!(assemble(deltas), events, "chunk size {chunk}");
        }
    }
}

#[test]
fn ordinary_controls_do_not_change_parser_state() {
    let mut parser = parser(true, ToolChoiceSpec::None);
    let mut events = Vec::new();
    for text in ["literal <", "/th", "ink> and ｜DSML", "｜ then \0"] {
        parser.push(99, text, &mut events).unwrap();
    }
    parser
        .push(CONTROLS.thinking_end, tokens::END_THINK, &mut events)
        .unwrap();
    parser
        .push(99, "<｜end▁of▁sentence｜>", &mut events)
        .unwrap();
    parser.push(CONTROLS.eos, "", &mut events).unwrap();
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    assert_eq!(
        coalesced(events),
        [
            OutputEvent::Reasoning("literal </think> and ｜DSML｜ then \0".into()),
            OutputEvent::Content("<｜end▁of▁sentence｜>".into()),
        ]
    );
}

#[test]
fn malformed_generations_and_incomplete_values() {
    let begin = format!(
        "{}<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"a\" string=\"",
        output::CALLS
    );
    let wrong_wrap = format!(
        "{}<｜DSML｜ invoke name=\"lookup\">\n\n</｜DSML｜ invoke>\n{}",
        output::CALLS,
        output::TOOL_CALLS_END
    );
    let invalid_json = format!("{begin}false\">NaN{}", "</｜DSML｜ parameter>\n");
    let empty = format!("{}{}", output::CALLS, output::CALLS_END);
    let trailing = format!("answer{}extra", tokens::EOS);
    for (text, thinking, choice, code) in [
        (
            &trailing[..],
            false,
            ToolChoiceSpec::Auto,
            "trailing_output",
        ),
        (
            tokens::EOS,
            true,
            ToolChoiceSpec::Auto,
            "missing_thinking_end",
        ),
        (
            tokens::THINK,
            false,
            ToolChoiceSpec::Auto,
            "unexpected_control",
        ),
        (&wrong_wrap, false, ToolChoiceSpec::Auto, "invalid_dsml"),
        (&invalid_json, false, ToolChoiceSpec::Auto, "invalid_dsml"),
        (&empty, false, ToolChoiceSpec::Auto, "invalid_dsml"),
        (&empty, false, ToolChoiceSpec::None, "tool_choice_violation"),
        (
            "answer",
            false,
            ToolChoiceSpec::Required,
            "tool_choice_violation",
        ),
    ] {
        for chunk in 1..=16 {
            let mut parser = output::CompletionStream::new(
                CONTROLS,
                OutputSpec {
                    parse_policy: ParsePolicy::Strict,
                    ..parser_spec(thinking, choice)
                },
            );
            let mut events = Vec::new();
            let err = feed(&mut parser, text, chunk, &mut events)
                .and_then(|_| parser.finish(FinishReason::Eos, &mut events))
                .unwrap_err();
            assert_eq!(err.code, code, "{text:?} at chunk size {chunk}");
        }
    }
    for reason in [
        FinishReason::Length,
        FinishReason::Abort,
        FinishReason::Stop,
    ] {
        for partial in [
            "true\">partial text",
            "false\">[3,",
            "false\">null</｜DSML｜ parameter>\n",
        ] {
            let mut parser = parser(false, ToolChoiceSpec::Required);
            let mut events = Vec::new();
            feed(
                &mut parser,
                &format!("answer{begin}{partial}"),
                1,
                &mut events,
            )
            .unwrap();
            parser.finish(reason, &mut events).unwrap();
            assert_eq!(coalesced(events), [OutputEvent::Content("answer".into())]);
        }
    }
}

fn invoke(name: &str, parameters: &[(&str, bool, &str)]) -> String {
    use std::fmt::Write;

    let mut text = format!("{} name=\"{name}\">\n", output::INVOKE);
    for (key, string, value) in parameters {
        writeln!(
            text,
            "{}{key}\" string=\"{string}\">{value}<{}>",
            output::PARAM,
            output::PARAM_STOP,
        )
        .unwrap();
    }
    text.push_str(output::INVOKE_END);
    text
}

fn sample(seed: &mut u64, upper: usize) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed as usize % upper
}

fn run_tokens(parser: &mut dyn OutputParser, tokens: &[(u32, &str)], out: &mut Vec<OutputEvent>) {
    for &(id, text) in tokens {
        parser.push(id, text, out).unwrap();
    }
}

#[test]
fn randomized_tool_completions_match_across_modes_chunks_and_snapshots() {
    let mut seed = 0xab13_d39e_fcee_0781;
    let strings = [
        "a", "€", "｜", "\\", "\"", "\n", "\r", "\t", "\x01", "\0", "<", "/", "🙂",
    ];
    let atoms = [
        "null",
        "false",
        "-0",
        "1.20E-3",
        "18446744073709551617",
        "1e999",
        r#""\uD83D\uDE42 \n \" / \\ ｜""#,
        r#"{"dup":1,"dup": 2,"raw":"Hello 👋","array":[true,-3.0,{}]}"#,
    ];
    for case in 0..160 {
        let thinking = case % 3 != 0;
        let (open, close) = if case % 2 == 0 {
            (output::CALLS, output::CALLS_END)
        } else {
            (output::TOOL_CALLS, output::TOOL_CALLS_END)
        };
        let text = (0..sample(&mut seed, 70))
            .map(|_| strings[sample(&mut seed, strings.len())])
            .collect::<String>();
        let json = format!(
            " [ {},\t{} ]\r\n",
            atoms[sample(&mut seed, atoms.len())],
            atoms[sample(&mut seed, atoms.len())]
        );
        let mut raw = String::new();
        if thinking {
            raw.push_str("think about it\n</think>");
        }
        raw.push_str("reply Hello 👋");
        raw.push_str(open);
        let mut expected = vec![OutputEvent::Content("reply Hello 👋".into())];
        if thinking {
            expected.insert(0, OutputEvent::Reasoning("think about it\n".into()));
        }
        for index in 0..1 + sample(&mut seed, 5) {
            let (kind, name, namespace, text) = match sample(&mut seed, 3) {
                0 => {
                    raw.push_str(&invoke("raw", &[("input", true, &text)]));
                    (
                        ToolType::Custom,
                        "raw",
                        None,
                        ToolPayload::Custom(text.clone()),
                    )
                }
                1 => {
                    raw.push_str(&invoke(
                        "catalog::lookup",
                        &[("q\"\\｜", true, &text), ("j", false, &json)],
                    ));
                    let mut argument = "{\"q\\\"\\\\｜\": ".to_owned();
                    pyjson::dumps(
                        &PyValue::Str(text.clone()),
                        &pyjson::PyJson::DEFAULT,
                        &mut argument,
                    );
                    argument.push_str(", \"j\": ");
                    argument.push_str(&json);
                    argument.push('}');
                    (
                        ToolType::Function,
                        "lookup",
                        Some("catalog"),
                        ToolPayload::Function(argument),
                    )
                }
                _ => {
                    raw.push_str(&invoke("now", &[]));
                    (
                        ToolType::Function,
                        "now",
                        None,
                        ToolPayload::Function("{}".into()),
                    )
                }
            };
            expected.push(OutputEvent::ToolCall {
                index,
                tool: ToolIdentity {
                    kind,
                    ..identity(name, namespace)
                },
                payload: text,
            });
        }
        raw.push_str(close);
        raw.push_str(tokens::EOS);

        let mut spec = parser_spec(thinking, ToolChoiceSpec::Required);
        let mut parser = super::output_parser(CONTROLS, &spec);
        let mut whole = Vec::new();
        // All ordinary text between native controls can be submitted in a single push.
        feed(&mut *parser, &raw, usize::MAX, &mut whole).unwrap();
        parser.finish(FinishReason::Eos, &mut whole).unwrap();
        assert_eq!(coalesced(whole), expected, "case {case}");

        let tokens = output_tokens(&raw, || 1 + sample(&mut seed, 19));
        let split = sample(&mut seed, tokens.len() + 1);
        for mode in [PublishMode::Atomic, PublishMode::Incremental] {
            spec.publish = mode;
            let mut head = super::output_parser(CONTROLS, &spec);
            let mut events = Vec::new();
            run_tokens(&mut *head, &tokens[..split], &mut events);
            let mut snapshot = head.snapshot();
            let mut replay = events.clone();
            run_tokens(&mut *head, &tokens[split..], &mut events);
            head.finish(FinishReason::Eos, &mut events).unwrap();
            run_tokens(&mut *snapshot, &tokens[split..], &mut replay);
            snapshot.finish(FinishReason::Eos, &mut replay).unwrap();
            assert_eq!(head.usage(), snapshot.usage());
            assert_eq!(replay, events, "case {case} {mode:?}");
            assert_eq!(assemble(events), expected, "case {case} {mode:?}");
        }
    }
}

fn compat_result(
    spec: &OutputSpec,
    text: &str,
    chunk_size: impl FnMut() -> usize,
) -> (
    Vec<OutputEvent>,
    std::collections::BTreeMap<&'static str, u32>,
) {
    let mut parser = super::output_parser(CONTROLS, spec);
    let mut events = Vec::new();
    let mut counts = std::collections::BTreeMap::new();
    let mut diagnostics = Vec::new();
    for (token, text) in output_tokens(text, chunk_size) {
        parser.push(token, text, &mut events).unwrap();
        parser.drain_recoveries(&mut diagnostics);
    }
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    parser.drain_recoveries(&mut diagnostics);
    for item in diagnostics.drain(..) {
        assert!(parser.recovery_codes().contains(&item.code));
        assert!(item.count > 0);
        *counts.entry(item.code).or_default() += item.count;
    }
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    parser.drain_recoveries(&mut diagnostics);
    assert!(diagnostics.is_empty());
    assert!(!parser.holding());
    (assemble(events), counts)
}

#[test]
fn compat_recoveries_are_chunk_and_publication_invariant() {
    let mut seed = 0x5b98_0eab_51d1_cafe;
    let group = format!(
        "{}{}{}",
        output::CALLS,
        invoke("now", &[]),
        output::CALLS_END
    );
    let malformed = concat!(
        "推理🦀<｜DSML｜ calls>\r\njunk<｜DSML｜ invoke name=\"unknown\">",
        "<｜DSML｜ parameter name=\"empty\" string=\"true\"/>\n\n",
        "<｜DSML｜ parameter name=\"count\">42</｜DSML｜ parameter>\r\n",
        "<｜DSML｜ parameter name=\"s\">汉字👋</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"bad\" string=\"false\">NaN</｜DSML｜ parameter>",
        "<｜DSML｜ parameter name=\"tag\" string=\"true\">🦀</｜DSML｜ calls>字</｜DSML｜ parameter>\n",
        "<｜DSML｜ invoke name=\"now\">\n</｜DSML｜ calls>\nextra"
    );
    for (text, thinking, codes) in [
        (group.clone(), false, &[][..]),
        (group[1..].into(), false, &["relaxed_calls_open"]),
        (group[2..].into(), false, &["relaxed_calls_open"]),
        (
            format!("{}{}", invoke("now", &[]), output::CALLS_END),
            false,
            &["relaxed_calls_open"],
        ),
        (
            format!("</think></think>{group}\n尾巴"),
            true,
            &["extra_thinking_end", "trailing_after_calls"],
        ),
        (
            format!("答{}{}ignored", tokens::BOS, tokens::EOS),
            false,
            &[
                "unexpected_control_skipped",
                "tool_choice_mismatch",
                "trailing_after_calls",
            ],
        ),
        (
            format!("想🙂{}", tokens::EOS),
            true,
            &["unclosed_thinking_at_eos", "tool_choice_mismatch"],
        ),
        (format!("{group}{}", tokens::EOS), false, &[]),
        (
            malformed.to_owned(),
            true,
            &[
                "relaxed_calls_open",
                "relaxed_dsml_syntax",
                "tool_choice_mismatch",
                "non_strict_json_arg",
                "trailing_after_calls",
            ],
        ),
    ] {
        let mut spec = parser_spec(thinking, ToolChoiceSpec::Required);
        spec.parallel_tool_calls = false;
        let expected = compat_result(&spec, &text, || usize::MAX);
        assert_eq!(expected.1.len(), codes.len(), "{text}: {:?}", expected.1);
        for code in codes {
            assert!(expected.1.contains_key(code), "{text}: {code}");
        }
        if text == malformed {
            let [
                OutputEvent::Reasoning(reason),
                OutputEvent::ToolCall {
                    index: 0,
                    tool,
                    payload: ToolPayload::Function(args),
                },
                OutputEvent::ToolCall {
                    index: 1,
                    payload: ToolPayload::Function(empty),
                    ..
                },
            ] = expected.0.as_slice()
            else {
                panic!("{:?}", expected.0);
            };
            assert_eq!(reason, "推理🦀");
            assert_eq!(tool.name, "unknown");
            assert_eq!(empty, "{}");
            assert_eq!(expected.1["tool_choice_mismatch"], 2);
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(args).unwrap(),
                serde_json::json!({
                    "empty": "", "count": 42, "s": "汉字👋", "bad": "NaN", "tag": "🦀</｜DSML｜ calls>字"
                })
            );
        }
        for mode in [PublishMode::Incremental, PublishMode::Atomic] {
            spec.publish = mode;
            assert_eq!(compat_result(&spec, &text, || 1), expected, "{text}");
            for _ in 0..12 {
                assert_eq!(
                    compat_result(&spec, &text, || sample(&mut seed, 17) + 1),
                    expected,
                    "{text}"
                );
            }
        }
    }
}

#[test]
fn compat_recovers_schema_mismatch_without_losing_the_call() {
    let mut spec = parser_spec(false, ToolChoiceSpec::Auto);
    let schema = serde_json::json!({"type": "object", "required": ["x"]});
    spec.effective_tools[0].validator = Some(std::sync::Arc::new(
        keel_render::codec::compile_local_schema(&schema).unwrap(),
    ));
    let text = format!(
        "{}{}{}",
        output::CALLS,
        invoke("lookup", &[]),
        output::CALLS_END
    );
    let (events, counts) = compat_result(&spec, &text, || 1);
    assert_eq!(counts["tool_choice_mismatch"], 1);
    assert!(matches!(
        events.as_slice(),
        [OutputEvent::ToolCall { index: 0, .. }]
    ));
}

#[test]
fn compat_reasoning_stops_at_the_dsml_token() {
    let mut parser = parser(true, ToolChoiceSpec::Auto);
    let mut events = vec![];
    parser.push(99, "想<", &mut events).unwrap();
    parser
        .push(CONTROLS.dsml, tokens::DSML, &mut events)
        .unwrap();
    assert!(parser.holding());
    parser.push(99, " calls>\n", &mut events).unwrap();
    assert_eq!(parser.usage().reasoning_tokens, 1);
    assert_eq!(events, [OutputEvent::Reasoning("想".to_owned())]);
}

#[test]
fn prefilled_invocations_and_eos_close_once() {
    for mode in [PublishMode::Incremental, PublishMode::Atomic] {
        let spec = OutputSpec {
            starts_in_tool_calls: true,
            publish: mode,
            ..parser_spec(false, ToolChoiceSpec::Required)
        };
        let valid = format!("{}{}", invoke("now", &[]), output::CALLS_END);
        let (events, counts) = compat_result(&spec, &valid, || 1);
        assert!(counts.is_empty());
        assert_eq!(
            events,
            [OutputEvent::ToolCall {
                index: 0,
                tool: identity("now", None),
                payload: ToolPayload::Function("{}".into())
            }]
        );
        for (string, value, expected) in [
            (true, "引号\"🦀<", serde_json::json!("引号\"🦀<")),
            (false, "[42,", serde_json::json!("[42,")),
            (false, "123", serde_json::json!(123)),
        ] {
            let raw = format!(
                "{} name=\"lookup\">\n{}x\" string=\"{string}\">{value}",
                output::INVOKE,
                output::PARAM
            );
            let (events, counts) = compat_result(&spec, &raw, || 1);
            assert_eq!(counts["unclosed_tool_call_at_eos"], 1);
            assert_eq!(
                compat_result(&spec, &format!("{raw}{}", tokens::EOS), || usize::MAX),
                (events.clone(), counts)
            );
            let [
                OutputEvent::ToolCall {
                    payload: ToolPayload::Function(args),
                    ..
                },
            ] = events.as_slice()
            else {
                panic!("{events:?}")
            };
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(args).unwrap()["x"],
                expected
            );
        }
    }
}

#[test]
fn compat_parallel_call_indices_and_drain_counts() {
    let mut spec = parser_spec(false, ToolChoiceSpec::Auto);
    spec.parallel_tool_calls = false;
    spec.publish = PublishMode::Incremental;
    let mut parser = super::output_parser(CONTROLS, &spec);
    let mut events = vec![];
    let text = format!(
        "{}{}{}",
        output::CALLS,
        invoke("now", &[]).repeat(1214),
        output::CALLS_END
    );
    feed(&mut *parser, &text, 8, &mut events).unwrap();
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    let mut diagnostics = vec![];
    parser.drain_recoveries(&mut diagnostics);
    assert_eq!(
        diagnostics,
        [keel_render::ParseRecovery {
            code: "tool_choice_mismatch",
            count: 1213
        }]
    );
    let events = assemble(events);
    assert_eq!(events.len(), 1214);
    for (index, call) in events.iter().enumerate() {
        assert_eq!(
            call,
            &OutputEvent::ToolCall {
                index,
                tool: identity("now", None),
                payload: ToolPayload::Function("{}".into())
            }
        );
    }
}

#[test]
fn compat_ordinary_lookalikes_respect_reasoning_and_content_boundaries() {
    let mut parser = parser(true, ToolChoiceSpec::Auto);
    let mut events = Vec::new();
    parser.push(99, "字</thi", &mut events).unwrap();
    parser.push(CONTROLS.bos, tokens::BOS, &mut events).unwrap();
    parser.push(99, "nk>", &mut events).unwrap();
    let literal = format!(
        "{}{}{}",
        output::CALLS,
        invoke("now", &[]),
        output::CALLS_END
    );
    for ch in literal.chars() {
        parser.push(99, &ch.to_string(), &mut events).unwrap();
    }
    parser
        .push(CONTROLS.thinking_end, "�</think>", &mut events)
        .unwrap();
    parser.push(99, &literal, &mut events).unwrap();
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    assert_eq!(
        assemble(events),
        [
            OutputEvent::Reasoning(format!("字</think>{literal}�")),
            OutputEvent::ToolCall {
                index: 0,
                tool: identity("now", None),
                payload: ToolPayload::Function("{}".into())
            }
        ]
    );
}

#[test]
fn compat_function_calls_end_at_the_native_close_even_when_prefilled() {
    let invoke = invoke("lookup", &[("a<字>", true, "🦀")]);
    for prefilled in [false, true] {
        for thinking in [false, true] {
            for separator in ["", "\n", "\n\n", "\n\n\n", "\r\n\r\n"] {
                let prefix = if prefilled {
                    String::new()
                } else {
                    format!("字{separator}<｜DSML｜ function_calls>\n")
                };
                let group = format!("{prefix}{invoke}</｜DSML｜ function_calls>");
                for publish in [PublishMode::Atomic, PublishMode::Incremental] {
                    let spec = OutputSpec {
                        starts_in_tool_calls: prefilled,
                        publish,
                        ..parser_spec(thinking, ToolChoiceSpec::Required)
                    };
                    let mut parser = super::output_parser(CONTROLS, &spec);
                    let mut events = vec![];
                    feed(&mut *parser, &group, 1, &mut events).unwrap();
                    assert!(!parser.holding());
                    let before_tail = events.clone();
                    feed(&mut *parser, &invoke, 1, &mut events).unwrap();
                    parser.finish(FinishReason::Eos, &mut events).unwrap();
                    assert_eq!(events, before_tail);
                    let mut expected = vec![];
                    if !prefilled {
                        let plain = if separator == "\n\n\n" {
                            "字\n"
                        } else {
                            "字"
                        };
                        expected.push(if thinking {
                            OutputEvent::Reasoning(plain.into())
                        } else {
                            OutputEvent::Content(plain.into())
                        });
                    }
                    expected.push(OutputEvent::ToolCall {
                        index: 0,
                        tool: identity("lookup", None),
                        payload: ToolPayload::Function("{\"a<字>\": \"🦀\"}".into()),
                    });
                    assert_eq!(assemble(events), expected);
                    let mut diagnostics = vec![];
                    parser.drain_recoveries(&mut diagnostics);
                    assert!(
                        diagnostics
                            .iter()
                            .any(|r| r.code == "trailing_after_calls" && r.count == 1)
                    );
                    assert!(
                        !diagnostics
                            .iter()
                            .any(|r| r.code == "unclosed_tool_call_at_eos")
                    );
                }
            }
        }
    }
}

#[test]
fn compat_header_recovery_keeps_one_value_per_key_and_reports_choice() {
    let malformed = concat!(
        "<｜DSML｜ invoke name=\"\">\n</｜DSML｜ invoke>\n",
        "<｜DSML｜ invoke unknown=\"x\" name=\"now\">\n",
        "<｜DSML｜ parameter name=\"q\" extra=\"y\" string=\"true\">1<think>2</think>3</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"q\" string=\"false\">NaN</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter extra=\"z\" string=\"false\" name=\"n\">47</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    for choice in [ToolChoiceSpec::None, ToolChoiceSpec::Required] {
        for publish in [PublishMode::Atomic, PublishMode::Incremental] {
            let mut spec = OutputSpec {
                starts_in_tool_calls: true,
                publish,
                ..parser_spec(false, choice)
            };
            // A named choice restricts the effective table to the chosen tool.
            spec.effective_tools.truncate(1);
            let (events, counts) = compat_result(&spec, malformed, || 1);
            assert_eq!(counts["tool_choice_mismatch"], 1);
            assert!(!counts.contains_key("unexpected_control_skipped"));
            assert_eq!(counts["relaxed_dsml_syntax"], 6);
            assert_eq!(
                events,
                [OutputEvent::ToolCall {
                    index: 0,
                    tool: identity("now", None),
                    payload: ToolPayload::Function(
                        "{\"q\": \"1<think>2</think>3\", \"n\": 47}".into()
                    ),
                }]
            );
            let (empty, counts) = compat_result(&spec, output::CALLS_END, || 1);
            assert!(empty.is_empty());
            assert_eq!(counts["relaxed_dsml_syntax"], 1);
            assert_eq!(
                counts.contains_key("tool_choice_mismatch"),
                choice == ToolChoiceSpec::Required
            );
        }
    }
}

#[test]
fn parameter_markers_inside_data_survive_chunking_and_checkpoints() {
    let text = "字</｜DSML｜ parameters>/｜DSML｜ parameter></｜DSML｜ parameter";
    let json = r#"{"</｜DSML｜ parameter>":"</｜DSML｜ parameter></think>🦀"}"#;
    let head = format!(
        "{}{} name=\"lookup\">\n{}q{}",
        output::CALLS,
        output::INVOKE,
        output::PARAM,
        output::PARAM_STRING
    );
    for parse_policy in [ParsePolicy::Strict, ParsePolicy::Compat] {
        for publish in [PublishMode::Atomic, PublishMode::Incremental] {
            let mut spec = OutputSpec {
                parse_policy,
                publish,
                ..parser_spec(false, ToolChoiceSpec::Required)
            };
            let mut duplicate = spec.effective_tools[0].clone();
            duplicate.identity.name = "shadow".into();
            spec.effective_tools.push(duplicate);
            let mut source = super::output_parser(CONTROLS, &spec);
            let mut initial = Vec::new();
            feed(&mut *source, &head, 1, &mut initial).unwrap();
            let mut replay = source.snapshot();
            for (parser, value, chunk) in
                [(&mut source, text, 1), (&mut replay, "另一条", usize::MAX)]
            {
                let mut events = initial.clone();
                let tail = format!(
                    "{value}</｜DSML｜ parameter>\n{}j{}{json}</｜DSML｜ parameter>\n{}{}",
                    output::PARAM,
                    output::PARAM_JSON,
                    output::INVOKE_END,
                    output::CALLS_END
                );
                feed(&mut **parser, &tail, chunk, &mut events).unwrap();
                parser.finish(FinishReason::Eos, &mut events).unwrap();
                assert_eq!(
                    assemble(events),
                    [OutputEvent::ToolCall {
                        index: 0,
                        tool: identity("lookup", None),
                        payload: ToolPayload::Function(format!(
                            r#"{{"q": "{value}", "j": {json}}}"#
                        )),
                    }]
                );
            }
        }
    }
}

#[test]
fn strict_rejects_unexpected_attributes_and_native_controls() {
    let valid = invoke("lookup", &[("key", true, "value")]);
    for bad in [
        valid.replace("invoke name", "invokename"),
        valid.replace("lookup\"", "lookup\" extra=\"x\""),
        valid.replace("key\"", "key\" extra=\"x\""),
        valid.replace("key", ""),
        valid.replace(output::PARAM, &format!("<think>{}", output::PARAM)),
        valid.replace(output::PARAM, &format!("</think>{}", output::PARAM)),
        valid.replace("lookup", "now"),
    ] {
        for size in [1, usize::MAX] {
            let mut spec = parser_spec(false, ToolChoiceSpec::Required);
            spec.parse_policy = ParsePolicy::Strict;
            spec.effective_tools.truncate(1);
            let mut parser = super::output_parser(CONTROLS, &spec);
            let mut events = vec![];
            let text = format!("{}{bad}{}", output::CALLS, output::CALLS_END);
            let err = feed(&mut *parser, &text, size, &mut events)
                .and_then(|_| parser.finish(FinishReason::Eos, &mut events))
                .unwrap_err();
            assert!(!err.internal);
            assert!(events.is_empty());
            assert_eq!(
                parser.finish(FinishReason::Eos, &mut events).unwrap_err(),
                err
            );
        }
    }
}

#[test]
fn strict_stop_validates_required_calls_and_open_groups() {
    let spec = OutputSpec {
        parse_policy: ParsePolicy::Strict,
        publish: PublishMode::Incremental,
        ..parser_spec(false, ToolChoiceSpec::Required)
    };
    for (text, code) in [
        ("plain".to_owned(), "tool_choice_violation"),
        (
            format!("{}{} name=\"now\">\n", output::CALLS, output::INVOKE),
            "invalid_dsml",
        ),
    ] {
        let mut parser = super::output_parser(CONTROLS, &spec);
        let mut events = vec![];
        feed(&mut *parser, &text, 1, &mut events).unwrap();
        assert_eq!(
            parser
                .finish(FinishReason::Stop, &mut events)
                .unwrap_err()
                .code,
            code
        );
    }
}

#[test]
fn compat_every_token_cut_preserves_json_and_incomplete_status() {
    let spec = OutputSpec {
        publish: PublishMode::Incremental,
        ..parser_spec(false, ToolChoiceSpec::Required)
    };
    let body = format!(
        "{}{}{}",
        output::CALLS,
        invoke(
            "lookup",
            &[
                ("str", true, "\"🦀\\\n</think>"),
                ("obj", false, r#"{"a":[true,1,"字"]}"#),
                ("bad", false, "[1,"),
            ]
        ),
        output::CALLS_END
    );
    let mut parser = super::output_parser(CONTROLS, &spec);
    let mut events = vec![];
    for (id, text) in output_tokens(&body, || 1) {
        parser.push(id, text, &mut events).unwrap();
        let ended = events
            .iter()
            .any(|e| matches!(e, OutputEvent::ToolCallEnd { .. }));
        for reason in [FinishReason::Length, FinishReason::Eos, FinishReason::Stop] {
            let mut snapshot = parser.snapshot();
            let mut partial = events.clone();
            snapshot.finish(reason, &mut partial).unwrap();
            let started = partial
                .iter()
                .any(|e| matches!(e, OutputEvent::ToolCallStart { .. }));
            let blocks: Vec<_> = keel_render::assemble_for_finish(partial, reason)
                .into_iter()
                .filter(|block| matches!(block.event, OutputEvent::ToolCall { .. }))
                .collect();
            assert_eq!(blocks.len(), usize::from(started));
            if let Some(block) = blocks.first() {
                assert_eq!(block.incomplete, !ended && reason == FinishReason::Length);
                let OutputEvent::ToolCall {
                    index: 0,
                    payload: ToolPayload::Function(raw),
                    ..
                } = &block.event
                else {
                    panic!("{block:?}");
                };
                assert!(
                    serde_json::from_str::<serde_json::Value>(raw)
                        .unwrap()
                        .is_object()
                );
            }
        }
    }
}

#[test]
fn nested_arguments_keep_their_type_through_the_depth_limit() {
    let spec = schema_spec(
        true,
        serde_json::json!({
            "properties":{"x":{"type":["array","object"]}}
        }),
    );
    for publish in [PublishMode::Atomic, PublishMode::Incremental] {
        for parse_policy in [ParsePolicy::Strict, ParsePolicy::Compat] {
            let spec = OutputSpec {
                publish,
                parse_policy,
                ..spec.clone()
            };
            for depth in [126, 127, 128, 135, 255] {
                for (open, close) in [("[", "]"), ("{\"k\":", "}")] {
                    let value = format!("{}1{}", open.repeat(depth), close.repeat(depth));
                    let text = format!(
                        "{}{}{}",
                        output::CALLS,
                        invoke("lookup", &[("x", false, &value)]),
                        output::CALLS_END
                    );
                    let (events, counts) = compat_result(&spec, &text, || 23);
                    assert!(counts.is_empty(), "{counts:?}");
                    assert_eq!(
                        events,
                        [OutputEvent::ToolCall {
                            index: 0,
                            tool: identity("lookup", None),
                            payload: ToolPayload::Function(format!("{{\"x\": {value}}}")),
                        }]
                    );
                }
            }
        }
    }
}

#[test]
fn recursive_tool_schema_validates_deep_values() {
    let spec = schema_spec(
        true,
        serde_json::json!({
            "properties":{"x":{"$ref":"#/$defs/node"}},
            "$defs":{"node":{"anyOf":[
                {"type":"integer"},
                {"type":"array","items":{"$ref":"#/$defs/node"}}
            ]}}
        }),
    );
    assert!(spec.effective_tools[0].validator.is_some());
    let value = format!("{}1{}", "[".repeat(255), "]".repeat(255));
    let text = format!(
        "{}{}{}",
        output::CALLS,
        invoke("lookup", &[("x", false, &value)]),
        output::CALLS_END
    );
    let (events, counts) = compat_result(&spec, &text, || 64);
    assert!(counts.is_empty(), "{counts:?}");
    assert_eq!(events.len(), 1);
}

#[test]
fn oversized_json_arguments_follow_the_parse_policy() {
    let deep = format!("{}{}", "[".repeat(256), "]".repeat(256));
    let text = format!(
        "{}{}{}",
        output::CALLS,
        invoke("lookup", &[("x", false, &deep)]),
        output::CALLS_END
    );
    for publish in [PublishMode::Atomic, PublishMode::Incremental] {
        let spec = OutputSpec {
            publish,
            ..parser_spec(false, ToolChoiceSpec::Auto)
        };
        let mut strict = spec.clone();
        strict.parse_policy = ParsePolicy::Strict;
        let mut parser = super::output_parser(CONTROLS, &strict);
        assert_eq!(
            feed(&mut *parser, &text, 1, &mut Vec::new())
                .unwrap_err()
                .code,
            "invalid_dsml"
        );
        let (events, counts) = compat_result(&spec, &text, || 1);
        assert_eq!(counts["non_strict_json_arg"], 1);
        let [
            OutputEvent::ToolCall {
                payload: ToolPayload::Function(raw),
                ..
            },
        ] = events.as_slice()
        else {
            panic!("{events:?}");
        };
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(raw).unwrap()["x"],
            deep
        );
    }
}

#[test]
fn compat_control_ids_take_precedence_over_inconsistent_spelling() {
    let mut p = parser(true, ToolChoiceSpec::None);
    let mut events = vec![];
    p.push(CONTROLS.thinking_end, "bad", &mut events).unwrap();
    p.push(99, "answer", &mut events).unwrap();
    p.push(CONTROLS.eos, "bad", &mut events).unwrap();
    p.finish(FinishReason::Eos, &mut events).unwrap();
    let mut recovered = vec![];
    p.drain_recoveries(&mut recovered);
    assert_eq!(
        recovered,
        [keel_render::ParseRecovery {
            code: "token_text_mismatch",
            count: 2
        }]
    );
    assert_eq!(
        events,
        [
            OutputEvent::Reasoning(String::new()),
            OutputEvent::Content("answer".into())
        ]
    );
}

#[test]
fn compat_arbitrary_tokens_never_interrupt_or_leave_an_open_call_at_eos() {
    let mut seed = 0xe589_41ca_7fb3_21ef;
    let fragments = [
        (CONTROLS.bos, tokens::BOS),
        (CONTROLS.eos, tokens::EOS),
        (CONTROLS.thinking_start, tokens::THINK),
        (CONTROLS.thinking_end, tokens::END_THINK),
        (CONTROLS.image, tokens::IMAGE),
        (CONTROLS.dsml, tokens::DSML),
        (CONTROLS.dsml, "�｜DSML｜"),
        (99, "\0"),
        (99, "中文😀"),
        (99, "\r\n"),
        (99, "\n\n<"),
        (99, "</"),
        (99, " calls>"),
        (99, " invoke name=\"now\">"),
        (99, " parameter name=\"x\" string=\"false\">"),
        (99, " parameter>"),
        (99, "</think>"),
        (99, "｜DSML｜"),
        (99, "[1,"),
        (99, "<"),
        (99, "\">"),
        (99, "🦀"),
        (99, "x"),
        (99, ""),
        (99, "\"/>"),
    ];
    for case in 0..12_000 {
        let mut spec = parser_spec(case % 3 == 0, ToolChoiceSpec::Required);
        spec.publish = if case % 2 == 0 {
            PublishMode::Incremental
        } else {
            PublishMode::Atomic
        };
        spec.starts_in_tool_calls = case % 3 == 1;
        spec.parallel_tool_calls = sample(&mut seed, 2) != 0;
        let mut parser = super::output_parser(CONTROLS, &spec);
        let mut events = Vec::new();
        if case % 4 < 2 {
            let prefix = format!(
                "{}{} name=\"lookup\">\n{}x\" string=\"{}\">",
                if spec.starts_in_tool_calls {
                    ""
                } else {
                    output::CALLS
                },
                output::INVOKE,
                output::PARAM,
                case % 5 < 2
            );
            feed(&mut *parser, &prefix, 7, &mut events).unwrap();
        }
        for _ in 0..sample(&mut seed, 65) {
            let (id, text) = fragments[sample(&mut seed, fragments.len())];
            parser.push(id, text, &mut events).unwrap();
        }
        let reason = [
            FinishReason::Eos,
            FinishReason::Length,
            FinishReason::Stop,
            FinishReason::Abort,
        ][sample(&mut seed, 4)];
        parser.finish(reason, &mut events).unwrap();
        assert!(!parser.holding());
        for block in keel_render::assemble_for_finish(events.clone(), reason) {
            if let OutputEvent::ToolCall {
                payload: ToolPayload::Function(args),
                ..
            } = block.event
            {
                assert!(
                    serde_json::from_str::<serde_json::Value>(&args)
                        .unwrap()
                        .is_object(),
                    "case {case}"
                );
            }
        }
        let mut open = None;
        let mut next = 0;
        for event in events {
            match event {
                OutputEvent::ToolCallStart { index, .. } => {
                    assert_eq!(index, next);
                    assert!(open.replace(index).is_none());
                }
                OutputEvent::ToolCallDelta { index, .. } => assert_eq!(open, Some(index)),
                OutputEvent::ToolCallEnd { index } => {
                    assert_eq!(open.take(), Some(index));
                    next += 1;
                }
                OutputEvent::ToolCall { index, .. } => {
                    assert_eq!(index, next);
                    next += 1;
                }
                _ => assert!(open.is_none()),
            }
        }
        if matches!(reason, FinishReason::Eos | FinishReason::Stop) {
            assert!(open.is_none(), "case {case}");
        }
    }
}

fn rejects_at(spec: &OutputSpec, prefix: &str, token: &str, code: &str) {
    for publish in [PublishMode::Atomic, PublishMode::Incremental] {
        let spec = OutputSpec {
            parse_policy: ParsePolicy::Strict,
            publish,
            ..spec.clone()
        };
        let mut parser = super::output_parser(CONTROLS, &spec);
        let mut events = Vec::new();
        feed(&mut *parser, prefix, 1, &mut events).unwrap();
        let committed = events.clone();
        let usage = parser.usage();
        let err = parser.push(99, token, &mut events).unwrap_err();
        assert_eq!(err.code, code, "{prefix:?} + {token:?} {publish:?}");
        assert!(!err.internal);
        assert_eq!(events, committed);
        assert_eq!(parser.usage(), usage);
    }
}

#[test]
fn tool_prefix_violations_fail_on_the_deciding_token() {
    use output::{CALLS, CALLS_END, INVOKE, INVOKE_END, PARAM, PARAM_JSON, PARAM_STRING};

    let spec = parser_spec(false, ToolChoiceSpec::Auto);
    let disabled = OutputSpec {
        tool_choice: ToolChoiceSpec::None,
        ..spec.clone()
    };
    rejects_at(
        &disabled,
        CALLS.strip_suffix('\n').unwrap(),
        "\n",
        "tool_choice_violation",
    );
    rejects_at(
        &spec,
        &format!("{CALLS}{INVOKE} name=\"missing\">"),
        "\n",
        "tool_choice_violation",
    );
    for name in ["", "a::b::c"] {
        rejects_at(
            &spec,
            &format!("{CALLS}{INVOKE} name=\"{name}\">"),
            "\n",
            "invalid_dsml",
        );
    }
    let single = OutputSpec {
        parallel_tool_calls: false,
        ..spec.clone()
    };
    rejects_at(
        &single,
        &format!(
            "{CALLS}{}{}",
            invoke("lookup", &[]),
            INVOKE.strip_suffix('e').unwrap()
        ),
        "e",
        "tool_choice_violation",
    );

    let lookup = format!("{CALLS}{INVOKE} name=\"lookup\">\n");
    let raw = format!("{CALLS}{INVOKE} name=\"raw\">\n");
    let string_header = PARAM_STRING.strip_suffix('>').unwrap();
    let json_header = PARAM_JSON.strip_suffix('>').unwrap();
    rejects_at(
        &spec,
        &format!("{lookup}{PARAM}a{PARAM_STRING}one</｜DSML｜ parameter>\n{PARAM}a{string_header}"),
        ">",
        "invalid_dsml",
    );
    rejects_at(
        &spec,
        &format!("{raw}{PARAM}wrong{string_header}"),
        ">",
        "invalid_dsml",
    );
    rejects_at(
        &spec,
        &format!("{raw}{PARAM}input{json_header}"),
        ">",
        "invalid_dsml",
    );
    rejects_at(
        &spec,
        &format!("{raw}{}", INVOKE_END.strip_suffix('\n').unwrap()),
        "\n",
        "invalid_dsml",
    );
    rejects_at(
        &spec,
        &format!(
            "{raw}{PARAM}input{PARAM_STRING}one</｜DSML｜ parameter>\n{PARAM}input{string_header}"
        ),
        ">",
        "invalid_dsml",
    );
    rejects_at(
        &spec,
        &format!("{CALLS}{}", CALLS_END.strip_suffix('>').unwrap()),
        ">",
        "invalid_dsml",
    );
    let value = format!("{lookup}{PARAM}a{PARAM_JSON}");
    for (prefix, bad) in [
        ("", "N"),
        ("", "I"),
        ("-", "I"),
        ("", "\x0b"),
        ("0", "1"),
        ("-1.", "e"),
        ("1e+", " "),
        ("tru", "x"),
        ("true ", "f"),
        ("[1,", "]"),
        ("{\"n\"", ","),
        ("{\"n\":true", "]"),
        ("{\"n\":1,", "}"),
        ("\"", "\n"),
        (r#""\"#, "x"),
        (r#""\uAA"#, "x"),
        (r#""\uD"#, "C"),
        (r#""\uD800"#, "\""),
        (r#""\uD800\uD"#, "B"),
    ] {
        rejects_at(&spec, &format!("{value}{prefix}"), bad, "invalid_dsml");
    }
    rejects_at(
        &spec,
        &format!("{value}[1</｜DSML｜ parameter>"),
        "\n",
        "invalid_dsml",
    );
}

fn schema_spec(strict: bool, schema: serde_json::Value) -> OutputSpec {
    let request = serde_json::json!({
        "messages": [{"role":"user","content":"q"}],
        "tools": [{"type":"function","name":"lookup","strict":strict,"parameters":schema}],
    });
    let request = convert(Surface::Chat, request.to_string().as_bytes(), &[])
        .unwrap()
        .request;
    let tools = super::adapt::adapt(&request, 0, &crate::custom::tools::SchemaLimits::default())
        .unwrap()
        .tools;
    OutputSpec {
        parse_policy: ParsePolicy::Strict,
        effective_tools: tools.effective_tools,
        ..parser_spec(false, ToolChoiceSpec::Auto)
    }
}

#[test]
fn schema_checks_distinguish_closed_keys_and_whole_arguments() {
    use output::{CALLS, CALLS_END, INVOKE, INVOKE_END, PARAM, PARAM_JSON};
    use serde_json::json;

    let closed = json!({
        "properties":{"a":{"type":"integer"}},
        "required":["a"],
        "additionalProperties":false
    });
    let strict = schema_spec(true, closed.clone());
    let name = format!("{CALLS}{INVOKE} name=\"lookup\">\n");
    let header = PARAM_JSON.strip_suffix('>').unwrap();
    rejects_at(
        &strict,
        &format!("{name}{PARAM}b{header}"),
        ">",
        "tool_schema_violation",
    );

    let call = invoke("lookup", &[("a", false, "false")]);
    rejects_at(
        &strict,
        &format!("{CALLS}{}", call.strip_suffix('\n').unwrap()),
        "\n",
        "tool_schema_violation",
    );
    let call = invoke("lookup", &[("a", false, "1e999")]);
    rejects_at(
        &strict,
        &format!("{CALLS}{}", call.strip_suffix('\n').unwrap()),
        "\n",
        "tool_schema_violation",
    );
    let deep = format!("{}{}", "[".repeat(128), "]".repeat(128));
    let call = invoke("lookup", &[("a", false, &deep)]);
    rejects_at(
        &strict,
        &format!("{CALLS}{}", call.strip_suffix('\n').unwrap()),
        "\n",
        "tool_schema_violation",
    );
    rejects_at(
        &strict,
        &format!("{name}{}", INVOKE_END.strip_suffix('\n').unwrap()),
        "\n",
        "tool_schema_violation",
    );
    for (enabled, schema) in [
        (false, closed),
        (
            true,
            json!({"additionalProperties":false,"$ref":"https://example.invalid/schema"}),
        ),
        (true, json!({"properties":{"a":{"type":"integer"}}})),
        (true, json!({"additionalProperties":{"type":"integer"}})),
        (
            true,
            json!({"patternProperties":{"^b":{}},"additionalProperties":false}),
        ),
        (
            true,
            json!({
                "$schema":"http://json-schema.org/draft-07/schema#",
                "$ref":"#/definitions/open",
                "definitions":{"open":{"type":"object"}},
                "additionalProperties":false
            }),
        ),
    ] {
        let spec = schema_spec(enabled, schema.clone());
        let text = format!(
            "{CALLS}{}{CALLS_END}",
            invoke("lookup", &[("b", false, "2")])
        );
        for publish in [PublishMode::Atomic, PublishMode::Incremental] {
            let spec = OutputSpec {
                publish,
                ..spec.clone()
            };
            let mut parser = super::output_parser(CONTROLS, &spec);
            let mut events = Vec::new();
            feed(&mut *parser, &text, 1, &mut events)
                .unwrap_or_else(|err| panic!("{publish:?} strict={enabled} {schema}: {err}"));
            parser.finish(FinishReason::Eos, &mut events).unwrap();
            assert_eq!(
                assemble(events),
                [OutputEvent::ToolCall {
                    index: 0,
                    tool: identity("lookup", None),
                    payload: ToolPayload::Function("{\"b\": 2}".into()),
                }]
            );
        }
    }
    let strict = schema_spec(
        true,
        json!({"patternProperties":{},"additionalProperties":false}),
    );
    let call = invoke("lookup", &[("b", true, "ignored until invoke end")]);
    rejects_at(
        &strict,
        &format!("{CALLS}{}", call.strip_suffix('\n').unwrap()),
        "\n",
        "tool_schema_violation",
    );
    let strict = schema_spec(
        true,
        json!({
            "$ref":"#/$defs/open",
            "$defs":{"open":{"type":"object"}},
            "additionalProperties":false,
        }),
    );
    rejects_at(
        &strict,
        &format!("{name}{PARAM}b{header}"),
        ">",
        "tool_schema_violation",
    );
}

#[test]
fn holding_and_usage_follow_successful_tokens() {
    let spec = OutputSpec {
        parse_policy: ParsePolicy::Strict,
        ..parser_spec(true, ToolChoiceSpec::Auto)
    };
    for publish in [PublishMode::Atomic, PublishMode::Incremental] {
        let spec = OutputSpec {
            publish,
            ..spec.clone()
        };
        let mut parser = super::output_parser(CONTROLS, &spec);
        let mut events = Vec::new();
        let call = invoke("raw", &[("input", true, "abc")]);
        for (id, text) in [
            (99, "a"),
            (99, "b<"),
            (CONTROLS.thinking_end, tokens::END_THINK),
            (CONTROLS.dsml, "\n\n<｜DSML｜"),
            (99, " calls>"),
        ] {
            parser.push(id, text, &mut events).unwrap();
            assert!(!parser.holding());
        }
        assert_eq!(
            parser.usage(),
            Usage {
                completion_tokens: 5,
                reasoning_tokens: 2
            }
        );
        parser.push(99, "\n", &mut events).unwrap();
        assert_eq!(parser.holding(), publish == PublishMode::Atomic);
        feed(&mut *parser, &call, 8, &mut events).unwrap();
        assert_eq!(parser.holding(), publish == PublishMode::Atomic);
        feed(&mut *parser, output::CALLS_END, 8, &mut events).unwrap();
        assert!(!parser.holding());

        let before_eos = parser.usage();
        parser.push(CONTROLS.eos, "", &mut events).unwrap();
        assert_eq!(parser.usage(), before_eos);
        for _ in 0..2 {
            parser.finish(FinishReason::Eos, &mut events).unwrap();
            assert_eq!(parser.usage(), before_eos);
        }
    }
    let mut parser = super::output_parser(CONTROLS, &spec);
    let error = parser
        .push(CONTROLS.eos, "wrong", &mut Vec::new())
        .unwrap_err();
    assert_eq!(error.code, "token_text_mismatch");
    assert!(error.internal);
    assert_eq!(parser.usage(), Usage::default());
}

#[test]
fn incompatible_json_prefix_streams_escaped_text_before_close() {
    let spec = OutputSpec {
        publish: PublishMode::Incremental,
        parse_policy: ParsePolicy::Compat,
        ..parser_spec(false, ToolChoiceSpec::Auto)
    };
    let head = format!(
        "{}{} name=\"lookup\">\n{}x{}",
        output::CALLS,
        output::INVOKE,
        output::PARAM,
        output::PARAM_JSON
    );
    let mut parser = super::output_parser(CONTROLS, &spec);
    let mut events = Vec::new();
    feed(&mut *parser, &head, 1, &mut events).unwrap();
    events.clear();
    parser.push(99, "[1,", &mut events).unwrap();
    assert!(events.is_empty());
    let mut valid = parser.snapshot();
    parser.push(99, "oops", &mut events).unwrap();
    assert!(matches!(&events[..], [OutputEvent::ToolCallDelta {delta,..}] if delta == "\"[1,oops"));
    events.clear();
    parser.push(99, "字\"\n", &mut events).unwrap();
    assert!(matches!(&events[..], [OutputEvent::ToolCallDelta {delta,..}] if delta == "字\\\"\\n"));
    events.clear();
    valid.push(99, "2]", &mut events).unwrap();
    assert!(events.is_empty());
    let close = format!("<{}>\n", output::PARAM_STOP);
    feed(&mut *valid, &close, 1, &mut events).unwrap();
    assert!(matches!(&events[..], [OutputEvent::ToolCallDelta {delta,..}] if delta == "[1,2]"));
    feed(&mut *parser, &close, 1, &mut events).unwrap();
    let mut diagnostics = Vec::new();
    parser.drain_recoveries(&mut diagnostics);
    assert_eq!(
        diagnostics
            .iter()
            .filter(|d| d.code == "non_strict_json_arg")
            .map(|d| d.count)
            .sum::<u32>(),
        1
    );
}

#[test]
fn incremental_values_publish_without_splitting_escaped_or_ambiguous_bytes() {
    let spec = OutputSpec {
        publish: PublishMode::Incremental,
        ..parser_spec(false, ToolChoiceSpec::Auto)
    };
    for (name, key, early, resumed) in [
        ("lookup", "q", r#"a\"\\\u0000｜"#, r#"<x"#),
        ("raw", "input", "a\"\\\0｜", "<x"),
    ] {
        let head = format!(
            "{}{} name=\"{name}\">\n{}{key}{}",
            output::CALLS,
            output::INVOKE,
            output::PARAM,
            output::PARAM_STRING
        );
        let mut parser = super::output_parser(CONTROLS, &spec);
        let mut events = Vec::new();
        feed(&mut *parser, &head, 1, &mut events).unwrap();
        events.clear();
        parser.push(99, "a\"\\\0｜<", &mut events).unwrap();
        assert_eq!(
            events,
            [OutputEvent::ToolCallDelta {
                index: 0,
                delta: early.into()
            }]
        );

        let mut replay = parser.snapshot();
        events.clear();
        parser.push(99, "x", &mut events).unwrap();
        assert_eq!(
            events,
            [OutputEvent::ToolCallDelta {
                index: 0,
                delta: resumed.into()
            }]
        );
        events.clear();
        feed(&mut *replay, "/｜DSML｜ parameter>\n", 1, &mut events).unwrap();
        let expected = (name == "lookup")
            .then(|| OutputEvent::ToolCallDelta {
                index: 0,
                delta: "\"".into(),
            })
            .into_iter()
            .collect::<Vec<_>>();
        assert_eq!(events, expected);
    }
}

#[test]
fn usage_counts_terminal_eos_and_reencodes_only_reasoning() {
    let count = super::usage::reasoning_token_count(
        "reason</think>response<｜DSML｜ calls>",
        true,
        |reasoning| {
            assert_eq!(reasoning, "reason");
            Ok::<_, ()>(3)
        },
    );
    assert_eq!(count, Ok(3));
    assert_eq!(
        super::usage::output_token_count(&[CONTROLS.eos, 8, CONTROLS.eos], CONTROLS),
        2
    );
}

#[test]
fn duplicate_history_ids_keep_the_first_sort_position() {
    let raw = br#"{"messages":[
        {"role":"user","content":"Run tools."},
        {"role":"assistant","tool_calls":[
            {"id":"a","function":{"name":"one","arguments":"{}"}},
            {"id":"b","function":{"name":"two","arguments":"{}"}},
            {"id":"a","function":{"name":"three","arguments":"{}"}},
            {"function":{"name":"four","arguments":"{}"}}
        ]},
        {"role":"tool","tool_call_id":"b","content":"two"},
        {"role":"tool","tool_call_id":"a","content":"one"},
        {"role":"tool","tool_call_id":"a","content":"three"}
    ]}"#;
    let request = convert(Surface::Chat, raw, &[]).unwrap().request;
    assert_eq!(request.messages[1].tool_calls[3].id, "call_1");
    let mut adapted =
        super::adapt::adapt(&request, 0, &crate::custom::tools::SchemaLimits::default()).unwrap();
    let thinking = true;
    assert!(!super::boundary::plan(&mut adapted.messages, thinking).unwrap());
    let literals = keel_render::LiteralSet::new([tokens::IMAGE], tokens::IMAGE).unwrap();
    let encoded = encoding::encode(
        &literals,
        &literals,
        Vec::new(),
        adapted.messages,
        encoding::Options {
            thinking,
            effort: 75,
            drop_thinking: true,
            prefill_tool_calls: None,
        },
    )
    .unwrap();
    assert!(encoded.prompt.text.ends_with(
        "<｜User｜><tool_result>one</tool_result>\n\n<tool_result>three</tool_result>\n\n<tool_result>two</tool_result><｜Assistant｜><think>"
    ));
}

#[test]
fn assistant_grounding_markers_stay_control_tokens_while_other_roles_stay_literal() {
    let protected = [
        tokens::BOS,
        tokens::EOS,
        tokens::SYSTEM,
        tokens::USER,
        tokens::ASSISTANT,
        tokens::THINK,
        tokens::END_THINK,
        tokens::DSML,
        tokens::IMAGE,
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
        "<｜ref｜>",
        "<｜/ref｜>",
    ];
    let literals = keel_render::LiteralSet::new(protected, tokens::IMAGE).unwrap();
    let assistant_literals = keel_render::LiteralSet::new(
        protected.into_iter().filter(|t| {
            !matches!(
                *t,
                "<｜box｜>"
                    | "<｜/box｜>"
                    | "<｜point｜>"
                    | "<｜/point｜>"
                    | "<｜polygon｜>"
                    | "<｜/polygon｜>"
                    | "<｜ref｜>"
                    | "<｜/ref｜>"
            )
        }),
        tokens::IMAGE,
    )
    .unwrap();

    let mut assistant = Message::new(
        Role::Assistant,
        vec![Block::Text(
            "<｜box｜>1,2<｜/box｜> <think> ｜DSML｜ <｜deepseek_image｜>",
        )],
    );
    assistant.reasoning = "<｜point｜>3,4<｜/point｜> <｜User｜>";
    let mut args = PyMap::new();
    args.insert(
        "<｜ref｜>k<｜/ref｜>".into(),
        PyValue::Str("<｜polygon｜>5,6<｜/polygon｜> <think>".into()),
    );
    args.insert(
        "nested".into(),
        pyjson::loads(r#"{"tag":"<｜ref｜>v<｜/ref｜>","bad":"｜DSML｜"}"#).unwrap(),
    );
    assistant.calls.push(encoding::Call {
        id: "c1",
        name: std::borrow::Cow::Borrowed("lookup_<｜box｜>"),
        arguments: args,
    });
    let mut tool = Message::new(
        Role::Tool,
        vec![Block::Text("<｜ref｜>tool<｜/ref｜> <think>")],
    );
    tool.result_id = "c1";

    let encoded = encoding::encode(
        &literals,
        &assistant_literals,
        Vec::new(),
        vec![
            Message::new(Role::System, vec![Block::Text("<｜box｜>sys<｜/box｜>")]),
            Message::new(Role::User, vec![Block::Text("<｜ref｜>usr<｜/ref｜>")]),
            assistant,
            tool,
        ],
        encoding::Options {
            thinking: true,
            effort: 75,
            drop_thinking: false,
            prefill_tool_calls: None,
        },
    )
    .unwrap();

    let literal_texts: Vec<&str> = encoded
        .prompt
        .literals
        .iter()
        .map(|span| &encoded.prompt.text[span.clone()])
        .collect();
    // System, user, tool call name, and tool result force grounding markers literal;
    // assistant reasoning, content, and tool parameter keys/values leave grounding as control tokens
    // while still forcing non-grounding control spellings literal.
    assert_eq!(
        literal_texts,
        [
            "<｜box｜>",
            "<｜/box｜>",
            "<｜ref｜>",
            "<｜/ref｜>",
            "<｜User｜>",
            "<think>",
            "｜DSML｜",
            "<｜deepseek_image｜>",
            "<｜box｜>",
            "<think>",
            "｜DSML｜",
            "<｜ref｜>",
            "<｜/ref｜>",
            "<think>",
        ]
    );
}

#[test]
fn prepare_renders_native_and_text_array_arguments_as_strings() {
    let Some(root) = std::env::var_os("KEEL_DEEPSEEK_V41_MODEL").map(PathBuf::from) else {
        return;
    };
    let model = DeepseekV41::load(&root, Policy::default()).unwrap();
    let raw = br#"{"messages":[
        {"role":"user","content":"Run tools."},
        {"role":"assistant","tool_calls":[
            {"id":"native","function":{"name":"lookup","arguments":[1E+2, {"z":1,"a":true}]}},
            {"id":"text","function":{"name":"lookup","arguments":"[1E+2,{\"z\":1,\"a\":true}]"}}
        ]},
        {"role":"tool","tool_call_id":"text","content":"text result"},
        {"role":"tool","tool_call_id":"native","content":"native result"}
    ]}"#;
    let request = convert(Surface::Chat, raw, &[]).unwrap().request;
    let prepared = model.prepare(&request, &[]).unwrap();
    assert_eq!(
        prepared
            .prompt
            .text
            .matches(concat!(
                r#"<｜DSML｜ parameter name="arguments" string="true">"#,
                r#"[1E+2,{"z":1,"a":true}]</｜DSML｜ parameter>"#
            ))
            .count(),
        2
    );
    assert!(prepared.prompt.text.contains(
        "<tool_result>native result</tool_result>\n\n<tool_result>text result</tool_result>"
    ));
}

#[test]
fn prepare_renders_numeric_wire_effort() {
    let Some(root) = std::env::var_os("KEEL_DEEPSEEK_V41_MODEL").map(PathBuf::from) else {
        return;
    };
    let model = DeepseekV41::load(&root, Policy::default()).unwrap();
    let raw = br#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":50,"stop":["","DONE",""]}"#;
    let request = convert(Surface::Chat, raw, &[]).unwrap().request;
    let prepared = model.prepare(&request, &[]).unwrap();
    assert!(prepared.prompt.text.contains("Reasoning Effort: 50 ("));
    assert_eq!(prepared.generation.stop, ["DONE"]);
}

#[test]
fn reasoning_continuation_preserves_empty_text_separators() {
    let Some(root) = std::env::var_os("KEEL_DEEPSEEK_V41_MODEL").map(PathBuf::from) else {
        return;
    };
    let model = DeepseekV41::load(&root, Policy::default()).unwrap();
    let raw = br#"{"messages":[
        {"role":"user","content":"Hi"},
        {"role":"assistant","reasoning_content":"Thinking aloud.","content":[
            {"type":"text","text":""},{"type":"text","text":""}
        ]}
    ]}"#;
    let request = convert(Surface::Chat, raw, &[]).unwrap().request;
    let prepared = model.prepare(&request, &[]).unwrap();
    assert!(prepared.prompt.text.ends_with("Thinking aloud.\n\n"));
    assert!(!prepared.prompt.text.contains(tokens::END_THINK));
    assert!(prepared.output.starts_in_reasoning);
}

#[test]
#[ignore = "CPU microbenchmark"]
fn batched_parser_timings() {
    use std::{hint::black_box, time::Instant};
    for (case, pieces) in [
        ("plain", [" language", " model", " text", "."]),
        ("mixed", [" a", "\n", "<th", "is>"]),
        ("escaped", ["<th", "ink>", "｜", "\0"]),
    ] {
        let mut samples = Vec::new();
        for _ in 0..21 {
            let mut parser = output::CompletionStream::new(CONTROLS, OutputSpec::default());
            let mut events = Vec::new();
            let start = Instant::now();
            for i in 0..8192 {
                parser
                    .push(7, black_box(pieces[i % 4]), &mut events)
                    .unwrap();
                black_box(&events);
            }
            samples.push(start.elapsed().as_nanos() / 8192);
            parser.finish(FinishReason::Length, &mut events).unwrap();
            assert_eq!(
                assemble(events),
                [OutputEvent::Content(pieces.concat().repeat(2048))]
            );
        }
        samples.sort_unstable();
        println!("{case} median {} ns/token", samples[10]);
    }
}

#[test]
fn text_group_is_validated_before_either_publication_mode() {
    let example = concat!(
        "retry\n\n<｜DSML｜ calls>\n",
        "｜DSML｜ invoke name=\"lookup\">\n",
        "｜DSML｜ parameter name=\"q\">示例</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"n\">12</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );
    for publish in [PublishMode::Atomic, PublishMode::Incremental] {
        for split in (0..=example.len()).filter(|&i| example.is_char_boundary(i)) {
            let mut spec = parser_spec(false, ToolChoiceSpec::Auto);
            spec.publish = publish;
            let mut parser = super::output_parser(CONTROLS, &spec);
            let mut events = vec![];
            parser.push(99, &example[..split], &mut events).unwrap();
            let mut next = parser.snapshot();
            next.push(99, &example[split..], &mut events).unwrap();
            assert!(next.holding(), "split {split}");
            assert_eq!(
                assemble(events.clone()),
                [OutputEvent::Content("retry".into())]
            );
            next.push(CONTROLS.eos, tokens::EOS, &mut events).unwrap();
            next.finish(FinishReason::Eos, &mut events).unwrap();
            assert_eq!(
                assemble(events),
                [
                    OutputEvent::Content("retry".into()),
                    OutputEvent::ToolCall {
                        index: 0,
                        tool: identity("lookup", None),
                        payload: ToolPayload::Function(r#"{"q": "示例", "n": 12}"#.into()),
                    }
                ]
            );
        }
    }
}

#[test]
fn text_group_does_not_publish_ambiguous_or_undeclared_actions() {
    let spec = parser_spec(false, ToolChoiceSpec::Auto);
    let call = invoke("lookup", &[("q", true, "literal")]);
    let group = format!("{}{}{}", output::CALLS, call, output::CALLS_END);
    let run = |spec: &OutputSpec, text: &str, finish| {
        let mut parser = super::output_parser(CONTROLS, spec);
        let mut events = vec![];
        for ch in text.chars() {
            parser.push(99, &ch.to_string(), &mut events).unwrap();
        }
        parser.finish(finish, &mut events).unwrap();
        assemble(events)
    };
    for text in [
        group.replace("lookup", "unknown"),
        group.replace("string=\"true\"", "string=\"false\""),
        group.replace(
            "literal",
            "one</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"q\" string=\"true\">two",
        ),
        format!("example:{group}\nend"),
        format!("```text{group}\n```"),
        format!("```text{group}"),
        format!("inline {}", group.trim_start()),
    ] {
        assert_eq!(
            run(&spec, &text, FinishReason::Eos),
            [OutputEvent::Content(text)]
        );
    }
    for reason in [FinishReason::Length, FinishReason::Abort] {
        assert_eq!(
            run(&spec, &group, reason),
            [OutputEvent::Content(group.clone())]
        );
    }
    for other in [
        parser_spec(false, ToolChoiceSpec::None),
        OutputSpec {
            parse_policy: ParsePolicy::Strict,
            ..spec.clone()
        },
    ] {
        assert_eq!(
            run(&other, &group, FinishReason::Eos),
            [OutputEvent::Content(group.clone())]
        );
    }
    let echo = format!("{group}\n\n{call}{}", output::CALLS_END);
    assert_eq!(
        run(&spec, &echo, FinishReason::Eos),
        [OutputEvent::Content(echo.clone())]
    );
    let retries = format!("retry{echo}");
    assert_eq!(
        run(&spec, &retries, FinishReason::Eos),
        [OutputEvent::Content("retry".into())]
    );
}
