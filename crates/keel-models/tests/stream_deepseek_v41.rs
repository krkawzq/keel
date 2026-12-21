//! Exercise the DSML parser through the same stream driver used for scheduling and retry tests.
#[path = "../../keel-stream/tests/common/mod.rs"]
mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{MODES, MockHost, drain, hold_boundary, observed, once, pool, setup, tool_spec};
use keel_models::custom::tokenize::mock_tokenizer;
use keel_models::deepseek_v41::{
    output_parser,
    tokens::{self, Controls},
};
use keel_multithread::{Group, Pool};
use keel_render::{FinishReason, OutputEvent, OutputSpec, ParsePolicy, PublishMode, ToolPayload};
use keel_stream::{Feedback, StreamConfig, StreamEvent, StreamInit};
use keel_tokenize::{Detokenizer, TokenRole, Tokenizer};

struct Fixture {
    controls: Controls,
    decoder: Detokenizer,
}

impl Fixture {
    fn new(tokenizer: &Tokenizer) -> Self {
        let id = |text| tokenizer.special_id(text).unwrap();
        let controls = Controls {
            bos: id(tokens::BOS),
            eos: id(tokens::EOS),
            thinking_start: id(tokens::THINK),
            thinking_end: id(tokens::END_THINK),
            dsml: id(tokens::DSML),
            image: id(tokens::IMAGE),
        };
        let control_ids = [
            controls.bos,
            controls.eos,
            controls.thinking_start,
            controls.thinking_end,
            controls.dsml,
        ];
        let decoder = tokenizer
            .detokenizer(move |id| {
                if control_ids.contains(&id) {
                    TokenRole::Control
                } else {
                    TokenRole::Text
                }
            })
            .unwrap();
        Self { controls, decoder }
    }

    fn init(&self, spec: &OutputSpec, stop: &[&str]) -> StreamInit {
        StreamInit {
            parser: output_parser(self.controls, spec),
            detokenizer: self.decoder.clone(),
            stop: stop.iter().map(|stop| (*stop).to_owned()).collect(),
        }
    }
}

fn checkpoint() -> Option<(Tokenizer, Fixture)> {
    let path = PathBuf::from(std::env::var_os("KEEL_DEEPSEEK_V41_MODEL")?);
    let tokenizer =
        Tokenizer::from_json(&std::fs::read_to_string(path.join("tokenizer.json")).unwrap())
            .unwrap();
    let fixture = Fixture::new(&tokenizer);
    Some((tokenizer, fixture))
}

const TEXT_CALL: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"value\" string=\"true\">STOP</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

fn synthetic() -> (Tokenizer, Fixture) {
    let json = mock_tokenizer(&[
        tokens::BOS,
        tokens::EOS,
        tokens::THINK,
        tokens::END_THINK,
        tokens::DSML,
        tokens::IMAGE,
    ]);
    let tokenizer = Tokenizer::from_json(&json.to_string()).unwrap();
    let fixture = Fixture::new(&tokenizer);
    (tokenizer, fixture)
}

#[test]
fn auto_trigger_never_publishes_the_calls_wrapper_as_content() {
    let mut fixtures = vec![synthetic()];
    fixtures.extend(checkpoint());
    for (tokenizer, fixture) in fixtures {
        for mode in MODES {
            let spec = tool_spec(mode);
            let expected = once(
                fixture.init(&spec, &[]),
                &tokenizer.encode(&format!("字🦀{TEXT_CALL}")).unwrap(),
                FinishReason::Eos,
            )
            .0;
            for separator in ["", "\n\n", "\r\n\r\n"] {
                let bare = TEXT_CALL.strip_prefix("\n\n<").unwrap();
                let text = format!("字🦀{separator}{bare}");
                let ids = tokenizer.encode(&text).unwrap();
                let (events, _) = once(fixture.init(&spec, &[]), &ids, FinishReason::Eos);
                assert_eq!(events, expected);
            }
            for suffix in ["", " call", " called 🦀"] {
                let text = format!("字\n\n｜DSML｜{suffix}");
                let ids = tokenizer.encode(&text).unwrap();
                let (events, _) = once(fixture.init(&spec, &[]), &ids, FinishReason::Eos);
                assert_eq!(events, [OutputEvent::Content(format!("字\n\n{suffix}"))]);
            }
        }
    }
}

#[test]
fn nested_tool_arrays_round_trip_after_tokenization() {
    let value = format!("{}1{}", "[".repeat(255), "]".repeat(255));
    let expected = format!("{{\"value\": {value}}}");
    let text = TEXT_CALL.replace("true", "false").replace("STOP", &value);
    for (tokenizer, fixture) in std::iter::once(synthetic()).chain(checkpoint()) {
        let ids = tokenizer.encode(&text).unwrap();
        for mode in MODES {
            for parse_policy in [ParsePolicy::Strict, ParsePolicy::Compat] {
                let spec = OutputSpec {
                    parse_policy,
                    ..tool_spec(mode)
                };
                let (events, _) = once(fixture.init(&spec, &[]), &ids, FinishReason::Eos);
                assert!(matches!(events.as_slice(), [OutputEvent::ToolCall {
                    payload: ToolPayload::Function(args), ..
                }] if args == &expected));
            }
        }
    }
}

#[test]
fn discarded_and_inferred_json_fields_respect_quoted_delimiters() {
    let (tokenizer, fixture) = synthetic();
    let tag = "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    for (field, expected) in [
        (
            r#"name="value" string="false""#,
            serde_json::json!({"value":"first","tail":"last"}),
        ),
        (
            r#"name="other""#,
            serde_json::json!({"value":"first","other":{"tag":tag},"tail":"last"}),
        ),
    ] {
        let text = TEXT_CALL.replace("STOP", &format!(
            "first</｜DSML｜ parameter>\n<｜DSML｜ parameter {field}>{{\"tag\":\"{tag}\"}}</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"tail\" string=\"true\">last"
        ));
        let ids = tokenizer.encode(&text).unwrap();
        for mode in MODES {
            let (events, _) = once(fixture.init(&tool_spec(mode), &[]), &ids, FinishReason::Eos);
            let [
                OutputEvent::ToolCall {
                    payload: ToolPayload::Function(args),
                    ..
                },
            ] = events.as_slice()
            else {
                panic!("{events:?}");
            };
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(args).unwrap(),
                expected
            );
        }
    }
}

#[test]
fn cutoff_during_a_json_string_preserves_a_pending_native_close() {
    let (tokenizer, fixture) = synthetic();
    let head = TEXT_CALL
        .split_once("STOP")
        .unwrap()
        .0
        .replace("\"true\"", "\"false\"");
    let value = "\"🦀</｜DSML｜ parameter>";
    let ids = tokenizer.encode(&format!("{head}{value}")).unwrap();
    for reason in [FinishReason::Length, FinishReason::Eos] {
        let mut init = fixture.init(&tool_spec(PublishMode::Incremental), &[]);
        let mut events = Vec::new();
        for &id in &ids {
            init.parser
                .push(id, init.detokenizer.push(id), &mut events)
                .unwrap();
        }
        init.parser.finish(reason, &mut events).unwrap();
        let blocks = keel_render::assemble_for_finish(events, reason);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].incomplete, reason == FinishReason::Length);
        assert!(matches!(&blocks[0].event, OutputEvent::ToolCall {
            payload: ToolPayload::Function(args), ..
        } if serde_json::from_str::<serde_json::Value>(args).unwrap()["value"] == value));
    }
}

#[test]
fn parameter_text_can_quote_the_enclosing_calls_tag() {
    let mut fixtures = vec![synthetic()];
    fixtures.extend(checkpoint());
    for (tokenizer, fixture) in fixtures {
        for mode in MODES {
            let spec = tool_spec(mode);
            for wrapper in ["calls", "tool_calls", "function_calls"] {
                let quoted = format!("使用 </｜DSML｜ {wrapper}> as a literal");
                for string in [true, false] {
                    let value = if string {
                        quoted.clone()
                    } else {
                        serde_json::json!([quoted]).to_string()
                    };
                    let text = TEXT_CALL
                        .replace(" calls>", &format!(" {wrapper}>"))
                        .replace("string=\"true\"", &format!("string=\"{string}\""))
                        .replace("STOP", &value);
                    let ids = tokenizer.encode(&text).unwrap();
                    let (events, _) = once(fixture.init(&spec, &[]), &ids, FinishReason::Eos);
                    let [
                        OutputEvent::ToolCall {
                            payload: ToolPayload::Function(args),
                            ..
                        },
                    ] = events.as_slice()
                    else {
                        panic!("expected exactly one validated call");
                    };
                    let expected = if string {
                        serde_json::json!(quoted)
                    } else {
                        serde_json::json!([quoted])
                    };
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(args).unwrap()["value"],
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn checkpoint_merged_flag_keeps_ordinary_parameter_close_literal() {
    let Some((tokenizer, fixture)) = checkpoint() else {
        return;
    };
    let (prefix, suffix) = TEXT_CALL.split_once("STOP").unwrap();
    let mut ids = tokenizer
        .encode(prefix.strip_suffix("\">").unwrap())
        .unwrap();
    ids.extend([11387, 28217, 10525, 7398, 28217]);
    ids.extend(
        tokenizer
            .encode(&format!(" parameter>literal{suffix}"))
            .unwrap(),
    );
    assert_eq!(fixture.controls.dsml, 128825);
    for mode in MODES {
        for parse_policy in [ParsePolicy::Strict, ParsePolicy::Compat] {
            let spec = OutputSpec {
                parse_policy,
                ..tool_spec(mode)
            };
            let (events, _) = once(fixture.init(&spec, &[]), &ids, FinishReason::Eos);
            assert!(matches!(events.as_slice(), [OutputEvent::ToolCall {
                payload: ToolPayload::Function(args), ..
            }] if serde_json::from_str::<serde_json::Value>(args).unwrap()["value"] == "</｜DSML｜ parameter>literal"));
        }
    }
}

#[test]
fn strict_native_eos_inside_a_parameter_is_rejected_before_publication() {
    let (tokenizer, fixture) = synthetic();
    let ids = tokenizer
        .encode(TEXT_CALL.split_once("STOP").unwrap().0)
        .unwrap();
    for mode in MODES {
        let mut init = fixture.init(
            &OutputSpec {
                parse_policy: ParsePolicy::Strict,
                ..tool_spec(mode)
            },
            &[],
        );
        let mut events = vec![];
        for &id in &ids {
            init.parser
                .push(id, init.detokenizer.push(id), &mut events)
                .unwrap();
        }
        events.clear();
        let eos = fixture.controls.eos;
        let err = init
            .parser
            .push(eos, init.detokenizer.push(eos), &mut events)
            .unwrap_err();
        assert_eq!(err.code, "invalid_dsml");
        assert!(events.is_empty());
    }
}

#[test]
fn eos_flushing_held_text_does_not_overcount_progress() {
    let (tokenizer, fixture) = synthetic();
    for text in ["answer\n", "answer</thi", "answer\n\n<"] {
        let ids = tokenizer.encode(text).unwrap();
        let mut init = fixture.init(&OutputSpec::default(), &[]);
        let mut events = Vec::new();
        for &id in &ids {
            init.parser
                .push(id, init.detokenizer.push(id), &mut events)
                .unwrap();
        }
        let eos = fixture.controls.eos;
        let n = events.len();
        init.parser
            .push(eos, init.detokenizer.push(eos), &mut events)
            .unwrap();
        assert!(events.len() > n);
        assert_eq!(init.parser.usage().completion_tokens, ids.len());
        init.parser.finish(FinishReason::Eos, &mut events).unwrap();
        assert_eq!(init.parser.usage().completion_tokens, ids.len());
        assert_eq!(
            keel_render::assemble(events),
            [OutputEvent::Content(text.into())]
        );
    }
}

#[test]
fn invalid_or_unclosed_dsml_calls_never_publish_atomic_output() {
    let (tokenizer, fixture) = synthetic();
    let pool = pool(1, None);
    let spec = OutputSpec {
        parse_policy: ParsePolicy::Strict,
        ..tool_spec(PublishMode::Atomic)
    };
    let (unclosed, _) = TEXT_CALL.rsplit_once("</").unwrap();
    for (call, code) in [
        (
            TEXT_CALL.replace(r#"name="f""#, r#"name="missing""#),
            "tool_choice_violation",
        ),
        (unclosed.into(), "invalid_dsml"),
    ] {
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&spec, &[]),
            StreamConfig {
                max_retries: 0,
                ..Default::default()
            },
        );
        let tokens = tokenizer.encode(&format!("Hello{call}")).unwrap();
        assert!(slot.append(0, &tokens));
        assert!(slot.finish(0, FinishReason::Eos));
        table.schedule();
        assert!(matches!(drain(&mut table, &pool).as_slice(),
            [Feedback::Fail { error, .. }] if !error.internal && error.code == code));
        assert!(matches!(sink.take(7).as_slice(), [
            StreamEvent::Output(OutputEvent::Content(text)), StreamEvent::Error(error)
        ] if text == "Hello" && error.code == code));
    }
}

#[test]
fn dsml_retries_bad_arguments_from_the_publication_boundary() {
    let (tokenizer, fixture) = synthetic();
    let pool = pool(2, None);
    let call = TEXT_CALL.replace(r#"string="true""#, r#"string="false""#);
    let (header, tail) = call.split_once("STOP").unwrap();
    let prefix = tokenizer.encode(&format!("Hello{header}")).unwrap();
    let mut valid = prefix.clone();
    valid.extend(
        tokenizer
            .encode(&format!("42{tail}{}", tokens::EOS))
            .unwrap(),
    );

    for mode in MODES {
        let spec = OutputSpec {
            parse_policy: ParsePolicy::Strict,
            ..tool_spec(mode)
        };
        let expected = once(fixture.init(&spec, &[]), &valid, FinishReason::Eos);
        assert!(matches!(expected.0.as_slice(), [
            OutputEvent::Content(text),
            OutputEvent::ToolCall { payload: ToolPayload::Function(args), .. }
        ] if text == "Hello" && serde_json::from_str::<serde_json::Value>(args).unwrap()["value"] == 42));
        let from = match mode {
            PublishMode::Atomic => hold_boundary(fixture.init(&spec, &[]), &valid),
            PublishMode::Incremental => prefix.len(),
        };
        let (mut table, slot, sink) = setup(
            &pool,
            fixture.init(&spec, &[]),
            StreamConfig {
                min_tokens: 1,
                ..Default::default()
            },
        );
        assert!(slot.append(0, &prefix));
        table.schedule();
        assert!(drain(&mut table, &pool).is_empty());
        let mut events = sink.take(7);
        let opened = events
            .iter()
            .any(|e| matches!(e, StreamEvent::Output(OutputEvent::ToolCallStart { .. })));
        assert_eq!(opened, mode == PublishMode::Incremental);
        assert!(slot.append(0, &tokenizer.encode("}").unwrap()));
        assert!(slot.finish(0, FinishReason::Eos));
        table.schedule();
        assert_eq!(
            drain(&mut table, &pool),
            [Feedback::Retry {
                req: 7,
                epoch: 1,
                from
            }]
        );
        assert!(slot.append(1, &valid[from..]));
        assert!(slot.finish(1, FinishReason::Eos));
        table.schedule();
        assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 7 }]);
        events.extend(sink.take(7));
        assert_eq!(observed(events, FinishReason::Eos), expected);
    }
}

#[test]
fn compat_stream_batches_never_retry_recovered_calls() {
    let (tokenizer, fixture) = synthetic();
    let pool = pool(1, None);
    let malformed = TEXT_CALL
        .replace("STOP", "字🙂</｜DSML｜ calls>")
        .replace("name=\"f\"", "name=\"unknown\"")
        .replace(" calls>\n", " calls>\r\n")
        .replace(
            "</｜DSML｜ invoke>\n",
            "<｜DSML｜ parameter name=\"empty\" string=\"true\"/>",
        );
    for mode in MODES {
        let spec = tool_spec(mode);
        for body in [TEXT_CALL, &malformed] {
            let ids = tokenizer
                .encode(&format!("前言🙂{body}尾巴{}", tokens::EOS))
                .unwrap();
            let expected = once(fixture.init(&spec, &[]), &ids, FinishReason::Eos);
            assert!(matches!(
                expected.0.as_slice(),
                [OutputEvent::Content(_), OutputEvent::ToolCall { .. }]
            ));
            for split in [1, 0, ids.len()] {
                let (mut table, slot, sink) = setup(
                    &pool,
                    fixture.init(&spec, &[]),
                    StreamConfig {
                        min_tokens: 1,
                        ..Default::default()
                    },
                );
                let mut remaining = ids.as_slice();
                let mut seed = 0xdec1_54d8u32;
                while !remaining.is_empty() {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let width = if split == 0 {
                        (seed % 19 + 1) as usize
                    } else {
                        split
                    };
                    let (batch, rest) = remaining.split_at(remaining.len().min(width));
                    assert!(slot.append(0, batch));
                    table.schedule();
                    assert!(drain(&mut table, &pool).is_empty());
                    remaining = rest;
                }
                assert!(slot.finish(0, FinishReason::Eos));
                table.schedule();
                assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: 7 }]);
                assert_eq!(observed(sink.take(7), FinishReason::Eos), expected);
            }
        }
    }
}

#[test]
fn compat_slot_reports_only_static_recovery_codes_at_batch_and_finish() {
    use keel_observability::{Config, Query};
    const REQ: u64 = 410_005;
    let guard = keel_observability::start(
        Config {
            stderr: false,
            sample_ratio: 1.0,
            ..Default::default()
        },
        "test",
        None,
    )
    .unwrap();
    let (tokenizer, fixture) = synthetic();
    let pool = pool(1, None);
    let mut table = keel_stream::StreamTable::new(&pool, pool.lane("output").unwrap());
    let sink = Arc::new(common::Collected::default());
    let spec = tool_spec(PublishMode::Incremental);
    let slot = table.admit(
        REQ,
        fixture.init(&spec, &[]),
        StreamConfig::default(),
        sink.clone(),
    );
    let ids = tokenizer
        .encode(concat!(
            "</think></think>\n\n<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"private_tool\">\n",
            "<｜DSML｜ parameter name=\"arg\" string=\"false\">private_value"
        ))
        .unwrap();
    assert!(slot.append(0, &ids));
    table.schedule();
    assert!(drain(&mut table, &pool).is_empty());
    assert!(slot.finish(0, FinishReason::Eos));
    table.schedule();
    assert_eq!(drain(&mut table, &pool), [Feedback::Done { req: REQ }]);
    let events = sink.take(REQ);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, StreamEvent::Error(_)))
    );
    guard.flush();
    let records = keel_observability::query(Query {
        event: "stream.parse_recovered".into(),
        limit: 256,
        ..Default::default()
    })
    .unwrap()
    .records;
    let mut counts = std::collections::BTreeMap::new();
    let req_id = REQ.to_string();
    for record in records.iter().filter(|record| record.req_id == req_id) {
        assert_eq!(record.fields["output_epoch"], 0);
        let code = record.fields["recovery_code"].as_str().unwrap();
        assert!(
            counts
                .insert(code, record.fields["count"].as_u64().unwrap())
                .is_none()
        );
        assert!(!serde_json::to_string(record).unwrap().contains("private_"));
    }
    assert_eq!(
        counts,
        std::collections::BTreeMap::from([
            ("extra_thinking_end", 2),
            ("tool_choice_mismatch", 1),
            ("non_strict_json_arg", 1),
            ("unclosed_tool_call_at_eos", 1),
        ])
    );
}

#[test]
fn incomplete_utf8_before_native_controls_is_flushed_once() {
    let (tokenizer, fixture) = synthetic();
    let lead = tokenizer.encode("🦀").unwrap()[0];
    for (id, reason) in [
        (fixture.controls.thinking_end, true),
        (fixture.controls.dsml, false),
        (fixture.controls.eos, false),
        (fixture.controls.bos, false),
        (fixture.controls.thinking_start, false),
    ] {
        let mut decoder = fixture.decoder.clone();
        let mut parser = output_parser(
            fixture.controls,
            &OutputSpec {
                starts_in_reasoning: reason,
                ..Default::default()
            },
        );
        let mut events = vec![];
        for token in [lead, id] {
            parser
                .push(token, decoder.push(token), &mut events)
                .unwrap();
        }
        parser.finish(FinishReason::Eos, &mut events).unwrap();
        let expected = if reason {
            OutputEvent::Reasoning("�".into())
        } else {
            OutputEvent::Content("�".into())
        };
        assert_eq!(keel_render::assemble(events), [expected]);
    }
}

#[test]
fn prefilled_and_recovered_tool_calls_close_all_sse_surfaces() {
    use keel_gateway::{PromptUsage, ResponseEncoder, ResponseTarget};
    use keel_protocol::{Envelope, Surface};
    use serde_json::Value;

    let (tokenizer, fixture) = synthetic();
    let first = "<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n";
    for (prefilled, reason, mode, string, value) in [
        (
            true,
            FinishReason::Eos,
            PublishMode::Incremental,
            true,
            "字🦀",
        ),
        (
            false,
            FinishReason::Eos,
            PublishMode::Incremental,
            false,
            "[1,",
        ),
        (true, FinishReason::Eos, PublishMode::Atomic, false, "NaN"),
        (
            true,
            FinishReason::Length,
            PublishMode::Incremental,
            true,
            "字🦀",
        ),
        (
            true,
            FinishReason::Length,
            PublishMode::Incremental,
            false,
            "[1,",
        ),
        (
            false,
            FinishReason::Stop,
            PublishMode::Incremental,
            false,
            "bad\"\\",
        ),
    ] {
        let second = format!(
            "<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"{string}\">{value}"
        );
        let mut spec = tool_spec(mode);
        spec.starts_in_tool_calls = prefilled;
        spec.starts_in_reasoning = !prefilled;
        let prefix = if prefilled {
            ""
        } else {
            "</think>\n\n<｜DSML｜ function_calls>\n"
        };
        let suffix = if reason == FinishReason::Eos {
            tokens::EOS
        } else {
            ""
        };
        let ids = tokenizer
            .encode(&format!("{prefix}{first}{second}{suffix}"))
            .unwrap();
        let mut parser = output_parser(fixture.controls, &spec);
        let mut decoder = fixture.decoder.clone();
        let mut raw = vec![];
        for id in ids {
            parser.push(id, decoder.push(id), &mut raw).unwrap();
        }
        parser.finish(reason, &mut raw).unwrap();
        let mut events: Vec<_> = raw.into_iter().map(StreamEvent::Output).collect();
        events.push(StreamEvent::Usage(parser.usage()));
        events.push(StreamEvent::Finish(reason));
        let truncated = reason == FinishReason::Length;
        let expected = [
            "{}".to_owned(),
            format!("{{\"q\": {}}}", serde_json::to_string(value).unwrap()),
        ];
        for surface in [Surface::Chat, Surface::Messages, Surface::Responses] {
            let mut encoder = ResponseEncoder::new(ResponseTarget {
                req_id: 7,
                model: "deepseek_v41".into(),
                stream: true,
                include_usage: true,
                created_at: Some(42),
                prompt_usage: PromptUsage {
                    prompt_tokens: 8,
                    cached_tokens: 0,
                },
                envelope: Envelope {
                    surface,
                    anthropic_version: None,
                    anthropic_beta: None,
                    include: None,
                    reasoning_summary: None,
                    reasoning_exclude: None,
                    thinking_display: None,
                    context_window_capped: false,
                },
            });
            let frames: Vec<_> = events
                .chunks(1)
                .flat_map(|part| encoder.push(part))
                .collect();
            assert!(encoder.is_finished());
            assert_eq!(frames[0].head.unwrap().status, 200);
            assert!(frames.iter().all(|frame| !frame.failed));
            assert_eq!(frames.iter().filter(|frame| frame.is_final).count(), 1);
            assert!(frames.last().unwrap().is_final);
            let wire = frames
                .iter()
                .map(|frame| std::str::from_utf8(&frame.payload).unwrap())
                .collect::<String>();
            let data: Vec<Value> = wire
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|line| *line != "[DONE]")
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            let mut args = [String::new(), String::new()];
            let mut indices = Vec::new();
            match surface {
                Surface::Chat => {
                    assert!(wire.ends_with("data: [DONE]\n\n"));
                    let mut finish = None;
                    for chunk in &data {
                        let choice = &chunk["choices"][0];
                        let call = &choice["delta"]["tool_calls"][0];
                        if let Some(index) = call["index"].as_u64() {
                            indices.push(index);
                            args[index as usize]
                                .push_str(call["function"]["arguments"].as_str().unwrap());
                        }
                        finish = choice["finish_reason"].as_str().or(finish);
                    }
                    assert_eq!(
                        finish,
                        Some(if truncated { "length" } else { "tool_calls" })
                    );
                }
                Surface::Messages => {
                    let mut blocks = vec![];
                    for event in &data {
                        match event["type"].as_str().unwrap() {
                            "content_block_start" | "content_block_stop" => {
                                blocks.push(event["index"].as_u64().unwrap())
                            }
                            "content_block_delta" => {
                                let index = event["index"].as_u64().unwrap();
                                indices.push(index);
                                args[index as usize]
                                    .push_str(event["delta"]["partial_json"].as_str().unwrap());
                            }
                            "message_delta" => assert_eq!(
                                event["delta"]["stop_reason"],
                                match reason {
                                    FinishReason::Length => "max_tokens",
                                    FinishReason::Stop => "stop_sequence",
                                    _ => "tool_use",
                                }
                            ),
                            _ => {}
                        }
                    }
                    assert_eq!(blocks, [0, 0, 1, 1]);
                    assert_eq!(data.last().unwrap()["type"], "message_stop");
                }
                Surface::Responses => {
                    for event in &data {
                        if event["type"] == "response.function_call_arguments.delta" {
                            let index = event["output_index"].as_u64().unwrap();
                            indices.push(index);
                            args[index as usize].push_str(event["delta"].as_str().unwrap());
                        }
                    }
                    let terminal = data.last().unwrap();
                    assert_eq!(
                        terminal["type"],
                        if truncated {
                            "response.incomplete"
                        } else {
                            "response.completed"
                        }
                    );
                    let output = terminal["response"]["output"].as_array().unwrap();
                    assert_eq!(output.len(), 2);
                    assert_ne!(output[0]["call_id"], output[1]["call_id"]);
                    assert_eq!(output[0]["status"], "completed");
                    assert_eq!(
                        output[1]["status"],
                        if truncated { "incomplete" } else { "completed" }
                    );
                    for (i, item) in output.iter().enumerate() {
                        assert_eq!(args[i], item["arguments"].as_str().unwrap());
                    }
                }
                Surface::CountTokens => unreachable!(),
            }
            indices.dedup();
            assert_eq!(indices, [0, 1]);
            assert_eq!(args, expected, "{surface:?} {reason:?} {mode:?}");
        }
    }
}

#[test]
fn checkpoint_tokens_match_one_pass_in_both_modes() {
    let Some((tokenizer, fixture)) = checkpoint() else {
        eprintln!("skipping checkpoint stream test: set KEEL_DEEPSEEK_V41_MODEL");
        return;
    };
    let pool = pool(4, None);
    let mut host = MockHost::new(&pool);
    let completion = format!(
        "Reasoning 🦀 STOP</think>Content can include multibyte characters like € and …{TEXT_CALL}{}",
        tokens::EOS
    );
    let script: Arc<[u32]> = tokenizer.encode(&completion).unwrap().into();
    let mut expected = Vec::new();
    for mode in MODES {
        let mut spec = tool_spec(mode);
        spec.starts_in_reasoning = true;
        expected.push(once(fixture.init(&spec, &[]), &script, FinishReason::Eos));
        host.admit(
            fixture.init(&spec, &["STOP"]),
            StreamConfig {
                min_tokens: 2,
                flush: Duration::from_micros(1),
                ..StreamConfig::default()
            },
            vec![script.clone()],
            FinishReason::Eos,
        );
    }
    host.run(888, 5);
    for (req, expected) in expected.into_iter().enumerate() {
        assert_eq!(
            observed(host.sink.take(req as u64), FinishReason::Eos),
            expected
        );
    }
    assert_eq!(host.feedback.len(), MODES.len());
}

const BENCH_SAMPLES: usize = 5;

struct BenchSample {
    wall: Duration,
    worker_ns: u64,
    sends: usize,
}

struct StreamBench {
    fixture: Fixture,
    script: Arc<[u32]>,
    cpu: usize,
    pool: Pool,
    sampler: Group,
}

impl StreamBench {
    fn new() -> Self {
        let (tokenizer, fixture) = checkpoint().expect("set KEEL_DEEPSEEK_V41_MODEL");
        let cpu: usize = std::env::var("STREAM_CPUS")
            .unwrap()
            .split(',')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let pool = pool(1, Some(vec![cpu]));
        let sampler = pool.group(&pool.lane("output").unwrap());
        let reasoning = "Check the requested fields and confirm the exact parameters. ".repeat(101);
        let content = "Here is the result based on the available information. ".repeat(101);
        let completion = format!("{reasoning}</think>{content}{TEXT_CALL}{}", tokens::EOS);
        let script: Arc<[u32]> = tokenizer.encode(&completion).unwrap().into();
        assert!(
            (1_800..=2_300).contains(&script.len()),
            "{} tokens",
            script.len()
        );
        Self {
            fixture,
            script,
            cpu,
            pool,
            sampler,
        }
    }

    fn worker_cpu_ns(&self) -> u64 {
        self.sampler
            .spawn(|| {
                std::fs::read_to_string("/proc/thread-self/schedstat")
                    .unwrap()
                    .split_whitespace()
                    .next()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap()
            })
            .join()
            .unwrap()
    }

    fn sample(
        &self,
        spec: &OutputSpec,
        requests: usize,
        min_tokens: usize,
        seed: u64,
        step_interval: Option<Duration>,
    ) -> BenchSample {
        let mut host = MockHost::new(&self.pool);
        for _ in 0..requests {
            host.admit(
                self.fixture.init(spec, &[]),
                StreamConfig {
                    min_tokens,
                    ..StreamConfig::default()
                },
                vec![self.script.clone()],
                FinishReason::Eos,
            );
        }
        let cpu_before = self.worker_cpu_ns();
        let start = Instant::now();
        host.run_steps(seed, 0, step_interval);
        let wall = start.elapsed();
        let worker_ns = self.worker_cpu_ns() - cpu_before;
        assert!(worker_ns > 0);
        assert_eq!(host.feedback.len(), requests);
        assert!(
            host.feedback
                .iter()
                .all(|item| matches!(item, Feedback::Done { .. }))
        );
        BenchSample {
            wall,
            worker_ns,
            sends: host.sink.sends(),
        }
    }
}

#[test]
#[ignore = "single-core throughput benchmark with the checkpoint tokenizer"]
fn single_core_throughput() {
    let bench = StreamBench::new();
    let requests = 64;
    let tokens = bench.script.len() * requests;
    println!(
        "worker_cpu={}, requests={requests}, tokens/request={}, samples={BENCH_SAMPLES}",
        bench.cpu,
        bench.script.len()
    );
    println!(
        "mode\tmin_tokens\twall_token/s\tworker_cpu_ns/token\tworker_cpu_token/s\tcores@10k\tcores@50k"
    );
    for mode in MODES {
        let mut spec = tool_spec(mode);
        spec.starts_in_reasoning = true;
        for min_tokens in [1, 16, 64] {
            let mut samples: Vec<_> = (0..BENCH_SAMPLES)
                .map(|seed| bench.sample(&spec, requests, min_tokens, seed as u64, None))
                .collect();
            samples.sort_unstable_by_key(|sample| sample.wall);
            let sample = &samples[BENCH_SAMPLES / 2];
            let cpu_per_token = sample.worker_ns as f64 / tokens as f64;
            println!(
                "{mode:?}\t{min_tokens}\t{:.0}\t{cpu_per_token:.1}\t{:.0}\t{:.4}\t{:.4}",
                tokens as f64 / sample.wall.as_secs_f64(),
                1e9 / cpu_per_token,
                10_000.0 * cpu_per_token / 1e9,
                50_000.0 * cpu_per_token / 1e9,
            );
        }
    }
    println!("worker cores = GPU output token/s × worker CPU ns/token ÷ 1e9");
}

#[test]
#[ignore = "paced single-core benchmark with the checkpoint tokenizer"]
fn single_core_paced() {
    let bench = StreamBench::new();
    let requests = 256;
    let tokens = bench.script.len() * requests;
    let step = Duration::from_millis(2);
    println!(
        "paced: worker_cpu={}, requests={requests}, tokens/request={}, samples={BENCH_SAMPLES}, step_sleep_ms={}, flush_ms={}",
        bench.cpu,
        bench.script.len(),
        step.as_millis(),
        StreamConfig::default().flush.as_millis(),
    );
    println!(
        "mode\tmin_tokens\tworker_cpu_ns/token\tapprox_tokens/send\tworker_limit_token/s\twall_token/s\tsend_calls\tmin_cpu_ns/token\tmax_cpu_ns/token"
    );
    let mut cases: Vec<_> = [1, 4, 16, 64]
        .into_iter()
        .flat_map(|min_tokens| {
            MODES.map(|mode| (mode, min_tokens, Vec::with_capacity(BENCH_SAMPLES)))
        })
        .collect();
    let count = cases.len();
    // Rotate the starting case to distribute time-dependent changes across configurations.
    for seed in 0..BENCH_SAMPLES {
        for offset in 0..count {
            let (mode, min_tokens, samples) = &mut cases[(offset + seed) % count];
            let mut spec = tool_spec(*mode);
            spec.starts_in_reasoning = true;
            samples.push(bench.sample(&spec, requests, *min_tokens, seed as u64, Some(step)));
        }
    }
    for (mode, min_tokens, mut samples) in cases {
        samples.sort_unstable_by_key(|sample| sample.worker_ns);
        let sample = &samples[BENCH_SAMPLES / 2];
        let cpu_per_token = |sample: &BenchSample| sample.worker_ns as f64 / tokens as f64;
        let median_cpu = cpu_per_token(sample);
        let tokens_per_send = tokens as f64 / sample.sends as f64;
        println!(
            "{mode:?}\t{min_tokens}\t{median_cpu:.1}\t{tokens_per_send:.2}\t{:.0}\t{:.0}\t{}\t{:.1}\t{:.1}",
            1e9 / median_cpu,
            tokens as f64 / sample.wall.as_secs_f64(),
            sample.sends,
            cpu_per_token(&samples[0]),
            cpu_per_token(&samples[BENCH_SAMPLES - 1]),
        );
    }
    println!("approximate batch size = input tokens / sink sends");
}

#[test]
fn checkpoint_text_tool_group_matches_native_events_without_rewriting_prompt_tokens() {
    let Some((tokenizer, fixture)) = checkpoint() else {
        return;
    };
    let text = format!("retry{TEXT_CALL}");
    let native = tokenizer.encode(&text).unwrap();
    let spelling = [28217, 10525, 7398, 28217];
    let mut ordinary = Vec::new();
    for &token in &native {
        if token == fixture.controls.dsml {
            ordinary.extend(spelling);
        } else {
            ordinary.push(token);
        }
    }
    assert!(ordinary.len() > native.len());
    for mode in MODES {
        let spec = tool_spec(mode);
        let (expected, _) = once(fixture.init(&spec, &[]), &native, FinishReason::Eos);
        let (actual, usage) = once(fixture.init(&spec, &[]), &ordinary, FinishReason::Eos);
        assert_eq!(actual, expected);
        assert_eq!(usage.completion_tokens, ordinary.len());
        let strict = OutputSpec {
            parse_policy: ParsePolicy::Strict,
            ..spec
        };
        let (literal, _) = once(fixture.init(&strict, &[]), &ordinary, FinishReason::Eos);
        assert_eq!(literal, [OutputEvent::Content(text.clone())]);
    }
}
