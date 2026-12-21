use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    env, fs,
    hint::black_box,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use keel_media::{Fetched, Limits, MediaItem, media_pass};
use keel_models::deepseek_v41::{DeepseekV41, Policy, tokens::IMAGE};
use keel_multithread::{Group, LaneConfig, Pool, PoolConfig};
use keel_protocol::{PartKind, Request, Surface, convert};
use keel_render::{
    Constraint, Model, ParsePolicy, Rendered,
    golden::{self, Case, Expected},
};
use keel_tokenize::{MediaExpander, Parts, tokenize};
use serde::Deserialize;
use sha2::{Digest, Sha256};

fn checkpoint() -> Option<PathBuf> {
    env::var_os("KEEL_DEEPSEEK_V41_MODEL").map(PathBuf::from)
}

fn load_model(checkpoint: &Path) -> DeepseekV41 {
    DeepseekV41::load(checkpoint, Policy::default()).unwrap()
}

fn request_pool() -> Pool {
    Pool::new(PoolConfig {
        threads: 4,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap()
}

fn inputs(model: &DeepseekV41, raw: &[u8]) -> Result<(Request, Vec<MediaItem>), &'static str> {
    let mut request = convert(Surface::Chat, raw, &[])
        .map_err(|_| "protocol")?
        .request;
    let media = media_pass(
        &mut request,
        &Fetched::default(),
        model.planner().unwrap(),
        &Limits::default(),
    )
    .map_err(|_| "media_pass")?;
    Ok((request, media))
}

fn source_images(request: &Request) -> Vec<usize> {
    request
        .messages
        .iter()
        .flat_map(|msg| &msg.content)
        .filter_map(|part| match part.kind {
            PartKind::Image { media } => Some(media),
            _ => None,
        })
        .collect()
}

struct Placeholder(u32);

impl MediaExpander for Placeholder {
    fn expand(&self, _: usize, out: &mut Vec<u32>) -> keel_tokenize::Result<()> {
        out.push(self.0);
        Ok(())
    }
}

fn encode(
    model: &DeepseekV41,
    group: &Group,
    prompt: &Rendered,
    media: &dyn MediaExpander,
) -> Result<Vec<u32>, keel_tokenize::Error> {
    let component = model.tokenization();
    let parts = Parts {
        tokenizer: component.tokenizer(),
        policy: component.policy(),
        store: None,
        inflight: None,
        encode_per_kib: None,
    };
    tokenize(prompt, &parts, media, group).map(|tokens| tokens.ids)
}

fn expand_images(ids: &[u32], id: u32, counts: &[u32]) -> Vec<u32> {
    let mut tokens = Vec::new();
    let mut counts = counts.iter();
    for &token in ids {
        tokens.push(token);
        if token == id {
            let count = counts.next().expect("an image token needs its plan");
            tokens.extend(std::iter::repeat_n(id, (*count - 1) as usize));
        }
    }
    assert!(counts.next().is_none());
    tokens
}

#[test]
fn synthetic_render_and_token_ids() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    let model = load_model(&checkpoint);
    let pool = request_pool();
    let group = pool.group(&pool.lane("request").unwrap());
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/deepseek_v41");
    let cases: Vec<Case> = golden::load(&root.join("cases.json")).unwrap();
    let expected: HashMap<String, Expected> = golden::load(&root.join("expected.json")).unwrap();
    assert_eq!(expected.len(), cases.len());
    let mut same = 0;
    let mut differences = 0;
    let mut mismatches = Vec::new();
    for case in cases {
        let (request, media) = inputs(&model, case.request.get().as_bytes())
            .unwrap_or_else(|phase| panic!("{}: {phase}", case.name));
        let output = model.prepare(&request, &media);
        if case.name == "tools_no_system" {
            assert!(
                output.as_ref().is_ok_and(|prepared| {
                    prepared.prompt.text.contains(
                        r#"{"name": "read_file", "description": "Read a file.", "parameters":"#,
                    )
                }),
                "flat function fields follow the client's order"
            );
        }
        let expected = &expected[&case.name];
        if let Some(check) = intentional(&case.name) {
            let prepared = output.unwrap_or_else(|err| panic!("{}: {err}", case.name));
            assert!(
                check(&prepared.prompt),
                "intentional behavior: {}",
                case.name
            );
            let ids = encode(
                &model,
                &group,
                &prepared.prompt,
                &Placeholder(model.controls().image),
            )
            .unwrap();
            assert!(!ids.is_empty(), "intentional behavior: {}", case.name);
            eprintln!("{}: documented difference", case.name);
            differences += 1;
            continue;
        }
        match (output, expected) {
            (Err(err), Expected::Error { .. }) if case.name == "system_only" => {
                assert_eq!(err.code, "invalid_generation_boundary");
                same += 1;
            }
            (
                Ok(prepared),
                Expected::Rendered {
                    text,
                    ids,
                    literal_spans,
                    image_order,
                    image_tokens,
                },
            ) => {
                let source_images = source_images(&request);
                let expected_media: Vec<_> = image_order
                    .iter()
                    .map(|&index| source_images[index])
                    .collect();
                if let Err(diff) =
                    golden::compare(&prepared.prompt, text, literal_spans, &expected_media)
                {
                    mismatches.push(format!("{}: {diff}", case.name));
                    continue;
                }
                let actual = encode(
                    &model,
                    &group,
                    &prepared.prompt,
                    &Placeholder(model.controls().image),
                )
                .unwrap();
                if let Some(index) = golden::first_difference(&actual, ids) {
                    mismatches.push(format!("{}: token id differs at {index}", case.name));
                    continue;
                }
                let planned: Vec<_> = prepared
                    .prompt
                    .media
                    .iter()
                    .map(|slot| media[slot.item].plan.tokens)
                    .collect();
                assert_eq!(&planned, image_tokens, "{} image placement", case.name);
                let image_id = model.controls().image;
                assert_eq!(
                    encode(
                        &model,
                        &group,
                        &prepared.prompt,
                        model.tokenization().media_expander(&media).as_ref(),
                    )
                    .unwrap(),
                    expand_images(ids, image_id, image_tokens),
                    "{} expanded image IDs",
                    case.name
                );
                same += 1;
            }
            (Ok(_), Expected::Error { error }) => {
                mismatches.push(format!("{}: online {error}, Rust rendered", case.name))
            }
            (Err(err), _) => mismatches.push(format!("{}: Rust {err}", case.name)),
        }
    }
    eprintln!(
        "synthetic: {same} matching; {differences} documented differences; {} mismatches",
        mismatches.len()
    );
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

type Intentional = fn(&Rendered) -> bool;

fn intentional(name: &str) -> Option<Intentional> {
    Some(match name {
        "tools_choice_none" => {
            |prompt| !prompt.text.contains("## Tools") && prompt.text.ends_with("<think>")
        }
        "latest_reminder_final" | "latest_reminder_mid" | "reminder_task" => |prompt| {
            !prompt.text.contains("<｜latest_reminder｜>")
                && prompt.text.ends_with("<｜Assistant｜><think>")
        },
        "err_tool_result_without_call" => {
            |prompt| prompt.text.ends_with("<｜User｜>x<｜Assistant｜><think>")
        }
        "err_missing_tool_result" => |prompt| {
            prompt.text.contains("<｜DSML｜ invoke")
                && prompt.text.ends_with(
                    "<tool_result>[interrupted]</tool_result>\n\nnext<｜Assistant｜><think>",
                )
        },
        "err_bad_arguments" => |prompt| {
            prompt
                .text
                .contains("parameter name=\"arguments\" string=\"true\"")
        },
        "err_double_encoded_args" => |prompt| {
            prompt
                .text
                .contains("parameter name=\"city\" string=\"true\"")
        },
        "err_unknown_role" => {
            |prompt| prompt.text.contains("<｜User｜>") && prompt.text.ends_with("<think>")
        }
        "err_image_token_in_text" => |prompt| {
            prompt.media.is_empty()
                && prompt.literals.len() == 1
                && &prompt.text[prompt.literals[0].clone()] == IMAGE
        },
        "err_bad_effort" => |prompt| prompt.text.contains("Reasoning Effort: 75"),
        "content_parts_variants" => |prompt| {
            prompt
                .text
                .ends_with("bare string\n\ninput\n\ntypeless<｜Assistant｜><think>")
        },
        "literal_call_id_sort" => |prompt| {
            prompt
                .text
                .contains("<tool_result>first</tool_result>\n\n<tool_result>second</tool_result>")
        },
        "namespace_conflict" => |prompt| prompt.text.contains("\"name\": \"catalog::lookup\""),
        "mid_system_tools" => |prompt| {
            !prompt.text.contains("## Tools") && prompt.text.contains("<｜System｜>Added tools.")
        },
        // Full loading makes defer_loading metadata irrelevant to the model.
        "tool_defer_loading_top" | "tool_defer_loading_inner" | "tool_defer_loading_precedence" => {
            |prompt| {
                prompt.text.contains("\"name\": \"lookup\"")
                    && !prompt.text.contains("defer_loading")
            }
        }
        // Named choice selects the top-level identity and renders its disambiguated model name.
        "tool_choice_original_identity" => |prompt| {
            prompt.text.contains("\"name\": \"fs__read__2\"")
                && prompt.text.contains("Top-level read")
                && !prompt.text.contains("Namespaced read")
        },
        // The free-text shim carries custom history and its matching result.
        "custom_tool_history" => |prompt| {
            prompt.text.contains("\"name\": \"raw\"")
                && prompt
                    .text
                    .contains("name=\"input\" string=\"true\">line one\nline two")
                && prompt.text.contains("<tool_result>Accepted.</tool_result>")
        },
        // Removing hosted history leaves only the local call and result.
        "hosted_tool_history_and_choice" => |prompt| {
            prompt.text.contains("\"name\": \"echo\"")
                && prompt
                    .text
                    .contains("<tool_result>Visible local result.</tool_result>")
                && !prompt.text.contains("web_search")
                && !prompt.text.contains("Omit this.")
        },
        // A client-side tool reference contributes its name to the result text.
        "tool_reference_with_tool_name" => {
            |prompt| prompt.text.contains("<tool_result>lookup</tool_result>")
        }
        "namespace_outer" => |prompt| prompt.text.contains("\"name\": \"lookup\""),
        "tool_reference_part" => |prompt| prompt.text.contains("Use this:<｜Assistant｜>"),
        "task_action" | "task_query" | "task_authority" | "task_domain" | "task_title"
        | "task_read_url" => |prompt| {
            prompt
                .text
                .ends_with("Complete the task.<｜Assistant｜><think>")
        },
        _ => return None,
    })
}

#[derive(Deserialize)]
struct Manifest {
    samples: PathBuf,
}

#[derive(Deserialize)]
struct PrivateExpected {
    text_sha256: String,
    ids_count: usize,
    image_order_sha256: String,
}

fn read_private<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, &'static str> {
    serde_json::from_slice(&fs::read(path).map_err(|_| "read")?).map_err(|_| "decode")
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn private_render_and_token_ids() {
    let Some(golden) = env::var_os("KEEL_GOLDEN_PRIVATE").map(PathBuf::from) else {
        return;
    };
    let checkpoint =
        checkpoint().expect("KEEL_DEEPSEEK_V41_MODEL is required for private comparison");
    let model = load_model(&checkpoint);
    let pool = request_pool();
    let group = pool.group(&pool.lane("request").unwrap());
    let manifest: Manifest =
        read_private(&golden.join("manifest.json")).expect("read private manifest");
    let paths: BTreeMap<_, _> = fs::read_dir(manifest.samples)
        .expect("open private samples")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .map(|path| (path.file_stem().unwrap().to_owned(), path))
        .collect();
    assert_eq!(paths.len(), 10, "private fixture count");
    let mut all_match = true;
    let mut timings = Vec::new();
    for (i, (stem, path)) in paths.into_iter().enumerate() {
        let report = |category| eprintln!("private #{:02}: mismatch category={category}", i + 1);
        let compare = || {
            let record: PrivateExpected = read_private(&golden.join(&stem).with_extension("json"))?;
            let ids = fs::read(golden.join(&stem).with_extension("ids")).map_err(|_| "ids_read")?;
            let expected_ids = ids
                .chunks_exact(4)
                .map(|id| u32::from_le_bytes(id.try_into().unwrap()));
            if ids.len() != record.ids_count * 4 {
                return Err("ids_size");
            }

            let raw = fs::read(path).map_err(|_| "sample_read")?;
            let (request, media) = inputs(&model, &raw)?;
            let start = Instant::now();
            let prepared = model.prepare(&request, &media).map_err(|err| err.code)?;
            let elapsed = start.elapsed();
            let actual = encode(
                &model,
                &group,
                &prepared.prompt,
                &Placeholder(model.controls().image),
            )
            .map_err(|_| "tokenize")?;
            let token_offset = golden::first_difference(actual.iter().copied(), expected_ids);
            let text_match = digest(prepared.prompt.text.as_bytes()) == record.text_sha256;
            let mut ordinals = HashMap::<usize, VecDeque<usize>>::new();
            for (index, media) in source_images(&request).into_iter().enumerate() {
                ordinals.entry(media).or_default().push_back(index);
            }
            let order: Option<Vec<_>> = prepared
                .prompt
                .media
                .iter()
                .map(|slot| ordinals.get_mut(&slot.item)?.pop_front())
                .collect();
            let image_match = order.is_some_and(|order| {
                let text = format!(
                    "[{}]",
                    order
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                digest(text.as_bytes()) == record.image_order_sha256
            });
            if !text_match {
                let reference = golden
                    .parent()
                    .and_then(|root| {
                        fs::read(
                            root.join("tokenize-golden")
                                .join(format!("{:02}.txt", i + 1)),
                        )
                        .ok()
                    })
                    .filter(|bytes| digest(bytes) == record.text_sha256);
                if let Some(offset) = reference
                    .and_then(|bytes| golden::first_difference(prepared.prompt.text.bytes(), bytes))
                {
                    eprintln!(
                        "private #{:02}: mismatch category=text first_byte_offset={offset}",
                        i + 1
                    );
                } else {
                    report("text_digest");
                }
            }
            if !image_match {
                report("image_order");
            }
            if let Some(position) = token_offset {
                eprintln!(
                    "private #{:02}: mismatch category=token_ids first_token_offset={position}",
                    i + 1
                );
            }
            Ok((text_match && image_match && token_offset.is_none()).then_some(elapsed))
        };
        match compare() {
            Ok(Some(elapsed)) => {
                eprintln!("private #{:02}: match", i + 1);
                timings.push(elapsed);
            }
            Ok(None) => all_match = false,
            Err(category) => {
                all_match = false;
                report(category);
            }
        }
    }
    if env::var_os("KEEL_RENDER_BENCH").is_some() && !timings.is_empty() {
        summarize("private prepare", &mut timings);
    }
    assert!(all_match, "private comparisons failed");
}

fn summarize(label: &str, timings: &mut [Duration]) {
    timings.sort_unstable();
    let millis = |duration: Duration| duration.as_secs_f64() * 1e3;
    eprintln!(
        "{label}: n={} median={:.3}ms min={:.3}ms max={:.3}ms",
        timings.len(),
        millis(timings[timings.len() / 2]),
        millis(timings[0]),
        millis(timings[timings.len() - 1])
    );
}

#[test]
fn render_latency() {
    if env::var_os("KEEL_RENDER_BENCH").is_none() {
        return;
    }
    let model = load_model(
        &checkpoint().expect("KEEL_DEEPSEEK_V41_MODEL is required for render benchmark"),
    );
    for (label, repetitions, iters) in [
        ("typical prepare", 64, 500),
        ("multi-MB prepare", 175_000, 30),
    ] {
        let content = "Content. Hello…\n".repeat(repetitions);
        let raw = serde_json::to_vec(&serde_json::json!({
            "messages": [{"role":"system","content":"Please respond."},{"role":"user","content":content}],
            "tools": [{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
        })).unwrap();
        let (request, media) = inputs(&model, &raw).unwrap();
        eprintln!("{label}: input_bytes={}", raw.len());
        black_box(model.prepare(&request, &media).unwrap());
        let mut timings: Vec<_> = (0..iters)
            .map(|_| {
                let start = Instant::now();
                let output = model
                    .prepare(black_box(&request), black_box(&media))
                    .unwrap();
                let elapsed = start.elapsed();
                black_box(output);
                elapsed
            })
            .collect();
        summarize(label, &mut timings);
    }
}

#[test]
fn native_token_gate_and_auto_trigger_share_checkpoint_ids() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    let model = load_model(&checkpoint);
    let encoder = model.tokenization().tokenizer();
    let request = br#"{"messages":[{"role":"user","content":"q"}],"tools":[{"type":"function","function":{"name":"echo"}}]}"#;
    let (request, media) = inputs(&model, request).unwrap();
    let prepared = model.prepare(&request, &media).unwrap();
    let ids = model.controls();
    let gate = prepared.generation.control_gate.as_ref().unwrap();
    assert_eq!(gate.initial_state, 0);
    assert_eq!(
        gate.token_ids,
        [ids.eos, ids.thinking_end, ids.dsml, ids.thinking_start]
    );
    assert_eq!(gate.state_ban_masks, [0b1101, 0b1010, 0]);
    assert_eq!(gate.transitions, [(0, 1, 1), (1, 2, 2)]);
    let Some(Constraint::Custom {
        trigger_token_ids,
        bound_token_id: None,
        ..
    }) = &prepared.generation.constraint
    else {
        panic!("expected an automatically triggered tool plan");
    };
    assert_eq!(trigger_token_ids, &[ids.dsml]);
    assert!(prepared.generation.banned_tokens.contains(&ids.bos));
    assert!(
        !prepared
            .generation
            .banned_tokens
            .contains(&ids.thinking_start)
    );
    assert!(!prepared.generation.banned_tokens.contains(&ids.eos));
    let grounding = encoder.encode("<｜box｜>").unwrap();
    assert_eq!(grounding.len(), 1);
    assert!(!prepared.generation.banned_tokens.contains(&grounding[0]));
}

fn feed_checkpoint(
    encoder: &keel_tokenize::Tokenizer,
    parser: &mut dyn keel_render::OutputParser,
    text: &str,
    events: &mut Vec<keel_render::OutputEvent>,
) -> Result<(), keel_render::OutputError> {
    let ids = encoder.encode(text).unwrap();
    let mut decoded = String::new();
    for id in ids {
        let token = encoder.decode(&[id]).unwrap();
        parser.push(id, &token, events)?;
        decoded.push_str(&token);
    }
    assert_eq!(decoded, text);
    Ok(())
}

fn invocation(name: &str, parameters: &[(&str, bool, &str)]) -> String {
    use std::fmt::Write;
    let mut text = format!("<｜DSML｜ invoke name=\"{name}\">\n");
    for (key, string, value) in parameters {
        writeln!(
            text,
            "<｜DSML｜ parameter name=\"{key}\" string=\"{string}\">{value}</｜DSML｜ parameter>"
        )
        .unwrap();
    }
    text.push_str("</｜DSML｜ invoke>\n");
    text
}

#[test]
fn checkpoint_tool_groups_publish_only_verified_calls() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    use keel_protocol::ToolType;
    use keel_render::{
        FinishReason, OutputEvent, PublishMode, ToolIdentity, ToolPayload, assemble,
    };

    let model = load_model(&checkpoint);
    let encoder = model.tokenization().tokenizer();
    let request = convert(Surface::Responses, br#"{
        "input":"q","reasoning":{"effort":"none"},
        "tools":[
            {"type":"namespace","name":"box","tools":[
                {"type":"function","name":"echo","strict":true,"parameters":{
                    "$schema":"http://json-schema.org/draft-07/schema#","type":"object",
                    "required":["n"],"properties":{"n":{"type":"integer"}}
                }}
            ]},
            {"type":"custom","name":"raw","format":{"type":"grammar","syntax":"regex","definition":"abc"}},
            {"type":"function","name":"outside"}
        ],
        "tool_choice":{"type":"allowed_tools","mode":"required","tools":[
            {"type":"custom","name":"raw"},
            {"type":"function","namespace":"box","name":"echo"}
        ]}
    }"#, &[]).unwrap().request;
    let prepared = model.prepare(&request, &[]).unwrap();
    assert!(prepared.prompt.text.contains("box__echo"));
    assert!(prepared.prompt.text.contains("\"name\": \"raw\""));
    assert!(!prepared.prompt.text.contains("outside"));
    assert!(prepared.output.effective_tools[0].validator.is_some());
    assert!(prepared.output.starts_in_tool_calls);
    assert!(prepared.prompt.text.ends_with("\n\n<｜DSML｜ calls>\n"));
    let close = "</｜DSML｜ calls>";
    let echo = invocation("box__echo", &[("n", false, "2")]);
    let raw = invocation("raw", &[("input", true, "xyz\nraw text")]);
    let mut spec = prepared.output;
    spec.parse_policy = ParsePolicy::Strict;
    spec.publish = PublishMode::Atomic;
    let mut parser = model.output(&spec);
    let mut events = Vec::new();
    feed_checkpoint(encoder, &mut *parser, &format!("{echo}{raw}"), &mut events).unwrap();
    assert!(events.is_empty());
    assert!(parser.holding());
    feed_checkpoint(encoder, &mut *parser, close, &mut events).unwrap();
    assert_eq!(
        &events[..],
        [
            OutputEvent::ToolCall {
                index: 0,
                tool: ToolIdentity {
                    kind: ToolType::Function,
                    name: "echo".into(),
                    namespace: Some("box".into())
                },
                payload: ToolPayload::Function("{\"n\": 2}".into()),
            },
            OutputEvent::ToolCall {
                index: 1,
                tool: ToolIdentity {
                    kind: ToolType::Custom,
                    name: "raw".into(),
                    namespace: None
                },
                payload: ToolPayload::Custom("xyz\nraw text".into()),
            }
        ]
    );
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    let expected = events;
    spec.publish = PublishMode::Incremental;
    let mut parser = model.output(&spec);
    let mut events = Vec::new();
    feed_checkpoint(encoder, &mut *parser, &format!("{echo}{raw}"), &mut events).unwrap();
    assert!(!parser.holding());
    assert_eq!(assemble(events.clone()), expected);
    feed_checkpoint(encoder, &mut *parser, close, &mut events).unwrap();
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    assert_eq!(assemble(events), expected);

    for (call, code) in [
        (
            invocation("box__echo", &[("n", false, "false")]),
            "tool_schema_violation",
        ),
        (invocation("outside", &[]), "tool_choice_violation"),
        (invocation("raw", &[]), "invalid_dsml"),
        (
            invocation("raw", &[("input", false, "\"xyz\"")]),
            "invalid_dsml",
        ),
        (invocation("raw", &[("wrong", true, "xyz")]), "invalid_dsml"),
        (
            invocation("raw", &[("input", true, "x"), ("input", true, "y")]),
            "invalid_dsml",
        ),
        (
            invocation("box__echo", &[("n", false, "NaN")]),
            "invalid_dsml",
        ),
    ] {
        for publish in [PublishMode::Atomic, PublishMode::Incremental] {
            spec.publish = publish;
            let mut parser = model.output(&spec);
            let mut events = Vec::new();
            assert_eq!(
                feed_checkpoint(encoder, &mut *parser, &format!("{echo}{call}"), &mut events)
                    .unwrap_err()
                    .code,
                code
            );
            let committed = usize::from(publish == PublishMode::Incremental);
            assert_eq!(assemble(events), expected[..committed]);
        }
    }

    for (reason, code) in [
        (FinishReason::Length, None),
        (FinishReason::Abort, None),
        (FinishReason::Stop, Some("invalid_dsml")),
        (FinishReason::Eos, Some("invalid_dsml")),
    ] {
        for publish in [PublishMode::Atomic, PublishMode::Incremental] {
            spec.publish = publish;
            let mut parser = model.output(&spec);
            let mut events = Vec::new();
            feed_checkpoint(
                encoder,
                &mut *parser,
                &format!("{echo}{raw}</｜DSML｜ cal"),
                &mut events,
            )
            .unwrap();
            let actual = parser.finish(reason, &mut events).err().map(|err| err.code);
            assert_eq!(actual, code, "{reason:?} {publish:?}");
            let committed = if publish == PublishMode::Atomic {
                0
            } else {
                expected.len()
            };
            assert_eq!(assemble(events), expected[..committed]);
        }
    }
}

#[test]
fn checkpoint_parallel_false_blocks_second_invoke_and_accepts_wrapper_end() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    use keel_render::{FinishReason, OutputEvent, PublishMode, assemble};

    let model = load_model(&checkpoint);
    let encoder = model.tokenization().tokenizer();
    let request = br#"{"messages":[{"role":"user","content":"q"}],"reasoning_effort":"none",
        "tools":[{"type":"function","name":"echo"}],"parallel_tool_calls":false}"#;
    let (request, _) = inputs(&model, request).unwrap();
    let prepared = model.prepare(&request, &[]).unwrap();
    let Some(Constraint::Custom { payload, .. }) = &prepared.generation.constraint else {
        panic!()
    };
    let plan: serde_json::Value = serde_json::from_str(payload).unwrap();
    assert_eq!(plan["parallel"], false);
    let mut spec = prepared.output;
    spec.parse_policy = ParsePolicy::Strict;
    let echo = invocation("echo", &[]);
    for wrapper in ["calls", "tool_calls"] {
        let prefix = format!("\n\n<｜DSML｜ {wrapper}>\n{echo}");
        let second = format!("{prefix}{echo}");
        let close = format!("</｜DSML｜ {wrapper}>");
        let complete = format!("{prefix}{close}");
        spec.publish = PublishMode::Atomic;
        let mut parser = model.output(&spec);
        let mut events = Vec::new();
        feed_checkpoint(encoder, &mut *parser, &complete, &mut events).unwrap();
        parser.finish(FinishReason::Eos, &mut events).unwrap();
        assert!(matches!(
            &events[..],
            [OutputEvent::ToolCall { index: 0, .. }]
        ));

        let expected = events;
        spec.publish = PublishMode::Incremental;
        let mut parser = model.output(&spec);
        let mut events = Vec::new();
        feed_checkpoint(encoder, &mut *parser, &complete, &mut events).unwrap();
        parser.finish(FinishReason::Eos, &mut events).unwrap();
        assert_eq!(assemble(events), expected);

        for publish in [PublishMode::Atomic, PublishMode::Incremental] {
            spec.publish = publish;
            let mut parser = model.output(&spec);
            let mut events = Vec::new();
            let err = feed_checkpoint(
                encoder,
                &mut *parser,
                &format!("{second}{close}"),
                &mut events,
            )
            .unwrap_err();
            assert_eq!(err.code, "tool_choice_violation");
            if publish == PublishMode::Atomic {
                assert!(events.is_empty());
            } else {
                assert_eq!(assemble(events), expected);
            }
        }
    }
}

#[test]
fn historical_arguments_and_checkpoint_output_apply_distinct_json_rules() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    use keel_render::{FinishReason, OutputEvent, PublishMode, ToolPayload, assemble};
    use serde_json::json;

    let model = load_model(&checkpoint);
    let encoder = model.tokenization().tokenizer();
    let long = "long_name".repeat(32);
    let quoted = "quo\"ted";
    let request = json!({
        "messages":[
            {"role":"user","content":"q"},
            {"role":"assistant","tool_calls":[
                {"id":"empty","function":{"name":""}},
                {"id":"history","function":{"name":quoted,"arguments":"{\"big\":18446744073709551617,\"nan\":NaN,\"zero\":-0,\"nil\":null}"}}
            ]},
            {"role":"tool","tool_call_id":"history","content":"result"}
        ],
        "reasoning_effort":"none",
        "tools":[{"type":"function","name":""},{"type":"function","name":long},{"type":"function","name":quoted}]
    });
    let (request, _) = inputs(&model, request.to_string().as_bytes()).unwrap();
    assert_eq!(request.messages[1].tool_calls.len(), 1);
    let prepared = model.prepare(&request, &[]).unwrap();
    assert_eq!(
        prepared
            .output
            .effective_tools
            .iter()
            .map(|tool| tool.model_name.as_str())
            .collect::<Vec<_>>(),
        [&*long, quoted]
    );
    for needle in [
        "name=\"quo\"ted\"",
        ">18446744073709551617</",
        ">NaN</",
        ">0</",
        ">null</",
    ] {
        assert!(prepared.prompt.text.contains(needle), "{needle}");
    }
    let call = invocation(
        quoted,
        &[
            ("big", false, "18446744073709551617"),
            ("zero", false, "-0"),
            ("nil", false, "null"),
        ],
    );
    let generated = format!("\n\n<｜DSML｜ calls>\n{call}</｜DSML｜ calls>");
    let mut spec = prepared.output;
    spec.parse_policy = ParsePolicy::Strict;
    spec.publish = PublishMode::Atomic;
    let mut parser = model.output(&spec);
    let mut events = Vec::new();
    feed_checkpoint(encoder, &mut *parser, &generated, &mut events).unwrap();
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    assert!(matches!(&events[..], [
        OutputEvent::ToolCall { tool, payload: ToolPayload::Function(text), .. }
    ] if tool.name == quoted && text == "{\"big\": 18446744073709551617, \"zero\": -0, \"nil\": null}"));
    spec.publish = PublishMode::Incremental;
    let mut parser = model.output(&spec);
    let mut deltas = Vec::new();
    feed_checkpoint(encoder, &mut *parser, &generated, &mut deltas).unwrap();
    parser.finish(FinishReason::Eos, &mut deltas).unwrap();
    assert_eq!(assemble(deltas), events);
}

#[test]
fn empty_allowed_auto_leaves_only_body_and_keeps_history_calls() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    use keel_render::{FinishReason, OutputEvent, ToolChoiceSpec};

    let model = load_model(&checkpoint);
    let encoder = model.tokenization().tokenizer();
    let request = br#"{"messages":[
        {"role":"user","content":"q"},
        {"role":"assistant","tool_calls":[{"id":"old","function":{"name":"echo"}}]},
        {"role":"tool","tool_call_id":"old","content":"result"}
    ],"reasoning_effort":"none","tools":[{"type":"function","name":"echo"}],
    "tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"other"}]}}"#;
    let (request, _) = inputs(&model, request).unwrap();
    let prepared = model.prepare(&request, &[]).unwrap();
    assert!(prepared.prompt.text.contains("invoke name=\"echo\""));
    assert!(!prepared.prompt.text.contains("## Tools"));
    assert_eq!(prepared.output.tool_choice, ToolChoiceSpec::None);
    assert!(prepared.output.effective_tools.is_empty());

    assert!(
        prepared
            .generation
            .banned_tokens
            .contains(&model.controls().dsml)
    );
    let gate = prepared.generation.control_gate.as_ref().unwrap();
    assert_eq!(gate.initial_state, 1);
    assert_eq!(gate.state_ban_masks, [0b101, 0b110]);
    assert_eq!(gate.transitions, [(0, 1, 1)]);

    let mut parser = model.output(&prepared.output);
    let mut events = Vec::new();
    feed_checkpoint(encoder, &mut *parser, "Answer", &mut events).unwrap();
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    assert_eq!(events, [OutputEvent::Content("Answer".into())]);
}

#[test]
fn grounding_tokens_are_preserved_only_in_assistant_content_and_arguments() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    let model = load_model(&checkpoint);
    let pool = request_pool();
    let group = pool.group(&pool.lane("request").unwrap());
    let encoder = model.tokenization().tokenizer();

    let grounding = [
        "<｜/polygon｜>",
        "<｜polygon｜>",
        "<｜/point｜>",
        "<｜point｜>",
        "<｜/box｜>",
        "<｜box｜>",
        "<｜/ref｜>",
        "<｜ref｜>",
    ];
    let grounding_ids: Vec<u32> = grounding
        .iter()
        .map(|s| encoder.special_id(s).expect("grounding token id"))
        .collect();
    let think_id = model.controls().thinking_start;
    let dsml_id = model.controls().dsml;

    let text = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜";
    let raw = serde_json::to_vec(&serde_json::json!({
        "reasoning_effort": "none",
        "messages": [
            {"role": "user", "content": text},
            {
                "role": "assistant",
                "content": "<｜box｜>1,2<｜/box｜> <｜point｜>3,4<｜/point｜>",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": serde_json::json!({
                                "target": text,
                                "shape": {"poly": "<｜polygon｜>5,6<｜/polygon｜> <think>"}
                            }).to_string()
                        }
                    }
                ]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": text}
        ]
    }))
    .unwrap();
    let (request, media) = inputs(&model, &raw).unwrap();
    let prepared = model.prepare(&request, &media).unwrap();
    let ids = encode(
        &model,
        &group,
        &prepared.prompt,
        &Placeholder(model.controls().image),
    )
    .unwrap();

    // Every one of the 8 grounding tokens appears once as a control token (from assistant content/args),
    // while user and tool-result occurrences stay literal text.
    for (&spelling, &id) in grounding.iter().zip(&grounding_ids) {
        assert_eq!(
            ids.iter().filter(|&&t| t == id).count(),
            1,
            "expected exactly one control token for {spelling} ({id})"
        );
    }
    assert!(
        !ids.contains(&think_id),
        "<think> in user/tool/assistant text must remain literal in chat mode"
    );
    assert!(
        ids.contains(&dsml_id),
        "generated DSML markup remains control tokens"
    );
    assert_eq!(encoder.decode(&ids).unwrap(), prepared.prompt.text);
}

#[test]
fn required_calls_use_the_native_trigger_or_a_prefilled_wrapper() {
    let Some(checkpoint) = checkpoint() else {
        return;
    };
    let model = load_model(&checkpoint);
    let pool = request_pool();
    let group = pool.group(&pool.lane("request").unwrap());
    let ids = model.controls();
    let tokenizer = model.tokenization().tokenizer();
    for thinking in [true, false] {
        let body = serde_json::json!({
            "messages":[{"role":"user","content":"q"}],
            "thinking":{"type":if thinking {"enabled"} else {"disabled"}},
            "tools":[{"type":"function","function":{"name":"echo"}},{"type":"function","function":{"name":"other"}}],
            "tool_choice":{"type":"function","function":{"name":"echo"}}
        });
        let (req, _) = inputs(&model, body.to_string().as_bytes()).unwrap();
        let prepared = model.prepare(&req, &[]).unwrap();
        assert_eq!(prepared.output.parse_policy, ParsePolicy::Compat);
        assert_eq!(prepared.output.starts_in_tool_calls, !thinking);
        let gate = prepared.generation.control_gate.as_ref().unwrap();
        assert_eq!(gate.initial_state, if thinking { 0 } else { 2 });
        let Some(Constraint::Custom {
            payload,
            trigger_token_ids,
            bound_token_id,
            ..
        }) = &prepared.generation.constraint
        else {
            panic!()
        };
        let plan: serde_json::Value = serde_json::from_str(payload).unwrap();
        assert_eq!(
            plan["tools"],
            serde_json::json!([{"name":"echo","custom":false,"schema":null}])
        );
        assert_eq!(plan["parallel"], true);
        assert_eq!(plan["prefilled"], !thinking);
        if thinking {
            assert!(prepared.prompt.text.ends_with("<think>"));
            assert_eq!(*bound_token_id, Some(ids.thinking_end));
            assert_eq!(
                trigger_token_ids,
                &tokenizer.encode("\n\n<｜DSML｜").unwrap()
            );
            assert_eq!(trigger_token_ids.last(), Some(&ids.dsml));
        } else {
            assert_eq!(*bound_token_id, None);
            assert!(trigger_token_ids.is_empty());
            assert!(
                prepared
                    .prompt
                    .text
                    .ends_with("</think>\n\n<｜DSML｜ calls>\n")
            );
            let tokens = encode(&model, &group, &prepared.prompt, &Placeholder(ids.image)).unwrap();
            let end = tokens
                .iter()
                .rposition(|&id| id == ids.thinking_end)
                .unwrap();
            assert_eq!(
                tokens[end + 1..]
                    .iter()
                    .filter(|&&id| id == ids.dsml)
                    .count(),
                1
            );
        }
    }
}
