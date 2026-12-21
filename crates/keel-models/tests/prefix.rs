use std::{
    collections::HashSet,
    env,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use keel_media::{Fetched, Limits, MediaItem, media_pass};
use keel_models::deepseek_v41::{DeepseekV41, Policy, tokens};
use keel_multithread::{LaneConfig, Pool, PoolConfig};
use keel_protocol::{Surface, convert};
use keel_render::{ChunkClass, Cut, Model, Rendered};
use keel_tokenize::{ChunkEntry, ChunkKey, ChunkStore, MapStore, Parts, tokenize};
use serde_json::{Value, json};

const IMAGE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEUlEQVR4nGM4ISeHFTEMLQkAkL9BAbKfPiIAAAAASUVORK5CYII=";

#[derive(Default)]
struct ObservedStore {
    map: MapStore,
    hits: Mutex<HashSet<ChunkKey>>,
}

impl ChunkStore for ObservedStore {
    fn get(&self, keys: &[ChunkKey], out: &mut Vec<Option<Arc<ChunkEntry>>>) {
        let start = out.len();
        self.map.get(keys, out);
        self.hits.lock().unwrap().extend(
            keys.iter()
                .zip(&out[start..])
                .filter_map(|(key, entry)| entry.as_ref().map(|_| *key)),
        );
    }

    fn put(&self, entries: &[(ChunkKey, Arc<ChunkEntry>)]) {
        self.map.put(entries);
    }
}

fn request_pool() -> Pool {
    Pool::new(PoolConfig {
        threads: 4,
        lanes: vec![LaneConfig::new("request")],
        ..PoolConfig::default()
    })
    .unwrap()
}

fn model() -> Option<DeepseekV41> {
    let root = PathBuf::from(env::var_os("KEEL_DEEPSEEK_V41_MODEL")?);
    Some(DeepseekV41::load(&root, Policy::default()).unwrap())
}

fn prepare(model: &DeepseekV41, raw: &Value) -> (Rendered, Vec<MediaItem>) {
    let raw = serde_json::to_vec(raw).unwrap();
    let mut request = convert(Surface::Chat, &raw, &[]).unwrap().request;
    let media = media_pass(
        &mut request,
        &Fetched::default(),
        model.planner().unwrap(),
        &Limits::default(),
    )
    .unwrap();
    (model.prepare(&request, &media).unwrap().prompt, media)
}

fn plain_messages(with_image: bool, with_system: bool) -> Vec<Value> {
    let mut messages = Vec::new();
    if with_system {
        messages
            .push(json!({"role":"system", "content":"Joint project instructions. ".repeat(48)}));
    }
    let text = "Initial evidence, paragraph one.\n".repeat(48);
    let content = if with_image {
        json!([{"type":"image_url", "image_url":{"url":IMAGE}}, {"type":"text", "text":text}])
    } else {
        json!(text)
    };
    messages.extend([
        json!({"role":"user", "content":content}),
        json!({"role":"assistant", "reasoning_content":"Earlier thoughts.",
               "content":"Initial response, section two.\n".repeat(48)}),
        json!({"role":"user", "content":"Current question, section three.\n".repeat(48)}),
    ]);
    messages
}

fn tool_messages() -> Vec<Value> {
    vec![
        json!({"role":"user","content":"Collect source data.\n".repeat(90)}),
        json!({"role":"assistant","reasoning_content":"I will gather both sources.", "tool_calls":[
            {"id":"a","type":"function","function":{"name":"lookup","arguments":"{\"input\":\"a\"}"}},
            {"id":"b","type":"function","function":{"name":"lookup","arguments":"{\"input\":\"b\"}"}}
        ]}),
        json!({"role":"tool","tool_call_id":"b","content":"Second source record.\n".repeat(55)}),
        json!({"role":"tool","tool_call_id":"a","content":"First source record.\n".repeat(55)}),
        json!({"role":"assistant","reasoning_content":"I will verify the aggregate.", "tool_calls":[
            {"id":"c","type":"function","function":{"name":"lookup","arguments":"{\"input\":\"c\"}"}},
            {"id":"d","type":"function","function":{"name":"lookup","arguments":"{\"input\":\"d\"}"}}
        ]}),
        json!({"role":"tool","tool_call_id":"d","content":"Fourth source record.\n".repeat(55)}),
        json!({"role":"tool","tool_call_id":"c","content":"Third source record.\n".repeat(55)}),
    ]
}

#[test]
fn next_turn_reuses_sealed_prefix_chunks() {
    let Some(model) = model() else { return };
    let pool = request_pool();
    let group = pool.group(&pool.lane("request").unwrap());
    let component = model.tokenization();
    for (label, thinking, messages) in [
        (
            "thinking without system",
            true,
            plain_messages(false, false),
        ),
        ("plain with image", false, plain_messages(true, true)),
        ("tool steps", true, tool_messages()),
    ] {
        let mut raw = json!({
            "messages": messages,
            "thinking":{"type": if thinking { "enabled" } else { "disabled" }}
        });
        if label == "tool steps" {
            raw["tools"] = json!([{"type":"function", "function":{
                "name":"lookup","parameters":{"type":"object","properties":{"input":{"type":"string"}}}
            }}]);
        }
        let (previous, previous_media) = prepare(&model, &raw);
        let messages = raw["messages"].as_array_mut().unwrap();
        messages.extend([
            json!({"role":"assistant", "reasoning_content":"Closing thoughts.",
                   "content":"The additional response.\n".repeat(48)}),
            json!({"role":"user", "content":"Next question.\n".repeat(48)}),
        ]);
        let (next, next_media) = prepare(&model, &raw);

        let start = previous.cuts.last().unwrap();
        assert_eq!(
            previous.cuts[0],
            Cut {
                offset: 0,
                class: ChunkClass::Shared
            },
            "{label}"
        );
        assert_eq!(start.class, ChunkClass::Volatile, "{label}");
        assert!(
            previous.text[start.offset..].starts_with(tokens::ASSISTANT),
            "{label}"
        );
        assert_eq!(
            previous.text[..start.offset],
            next.text[..start.offset],
            "{label}"
        );
        let next_head = next
            .cuts
            .iter()
            .position(|cut| cut.offset == start.offset)
            .unwrap();
        assert_eq!(next.cuts[next_head].class, ChunkClass::Session, "{label}");
        let owner = &next.text[start.offset..next.cuts[next_head + 1].offset];
        assert!(
            owner.starts_with(tokens::ASSISTANT) && owner.contains("The additional response."),
            "{label}"
        );

        let cache = ObservedStore::default();
        let parts = Parts {
            tokenizer: component.tokenizer(),
            policy: component.policy(),
            store: Some(&cache),
            inflight: None,
            encode_per_kib: None,
        };
        let previous_tokens = tokenize(
            &previous,
            &parts,
            component.media_expander(&previous_media).as_ref(),
            &group,
        )
        .unwrap();
        let next_expander = component.media_expander(&next_media);
        let next_tokens = tokenize(&next, &parts, next_expander.as_ref(), &group).unwrap();
        let uncached = tokenize(
            &next,
            &Parts {
                store: None,
                ..parts
            },
            next_expander.as_ref(),
            &group,
        )
        .unwrap();
        assert_eq!(next_tokens.ids, uncached.ids, "{label}");
        assert_eq!(next_tokens.media, uncached.media, "{label}");

        let stable: Vec<_> = previous_tokens
            .chunks
            .iter()
            .filter(|chunk| chunk.bytes.end <= start.offset && chunk.key.is_some())
            .collect();
        assert!(stable.len() >= 2, "{label}");
        assert!(
            stable
                .last()
                .is_some_and(|chunk| chunk.bytes.end == start.offset),
            "{label}"
        );
        let hits = cache.hits.lock().unwrap();
        for old in &stable {
            assert!(hits.contains(&old.key.unwrap()), "{label}");
            assert!(
                next_tokens
                    .chunks
                    .iter()
                    .any(|new| new.bytes == old.bytes && new.key == old.key),
                "{label}"
            );
        }
        assert!(next_tokens.stats.hits >= stable.len(), "{label}");
    }
}

#[test]
fn open_reasoning_continuation_keeps_its_head_in_session() {
    let Some(model) = model() else { return };
    let raw = json!({"messages":[
        {"role":"user","content":"Start a thought."},
        {"role":"assistant","reasoning_content":"Continuing the thought.","content":[
            {"type":"text","text":""},{"type":"text","text":""}
        ]}
    ]});
    let (prompt, _) = prepare(&model, &raw);
    let tail = prompt.cuts.last().unwrap();
    assert_eq!(tail.class, ChunkClass::Session);
    assert_eq!(
        &prompt.text[tail.offset..],
        "<｜Assistant｜><think>Continuing the thought.\n\n"
    );
    assert!(prompt.cuts.iter().all(|cut| cut.offset < prompt.text.len()));
}

#[test]
fn continuing_the_same_answer_reuses_sealed_open_chunks() {
    let Some(model) = model() else { return };
    let pool = request_pool();
    let group = pool.group(&pool.lane("request").unwrap());
    let component = model.tokenization();
    let make_text = |range: std::ops::Range<usize>| {
        range
            .map(|line| format!("Paragraph {line:04}: Previously generated text…\n"))
            .collect::<String>()
    };
    let target = 64 << 10;
    for (label, thinking, in_reasoning, end) in [
        ("body", true, false, 3_600),
        ("reasoning", true, true, 3_600),
        ("short body", false, false, 12),
    ] {
        let previous_text = make_text(0..end);
        let extension = make_text(end..end + if end < 100 { 12 } else { 1_800 });
        let mut raw = json!({
            "thinking": {"type": if thinking { "enabled" } else { "disabled" }},
            "messages": [
                {"role":"user","content":"Review the observations.\n".repeat(70)},
                {"role":"assistant","reasoning_content":"A fixed plan.","content":""}
            ]
        });
        let field = if in_reasoning {
            "reasoning_content"
        } else {
            "content"
        };
        raw["messages"][1][field] = json!(previous_text);
        let (previous, _) = prepare(&model, &raw);
        let continued = raw["messages"][1][field].as_str().unwrap().to_owned() + &extension;
        raw["messages"][1][field] = json!(continued);
        let (next, _) = prepare(&model, &raw);

        let start = previous.cuts.last().unwrap();
        assert_eq!(start.class, ChunkClass::Session, "{label}");
        assert_eq!(next.cuts.last(), Some(start), "{label}");
        assert!(
            previous
                .cuts
                .iter()
                .all(|cut| cut.class != ChunkClass::Volatile),
            "{label}"
        );
        assert!(
            previous.text[start.offset..].starts_with(tokens::ASSISTANT),
            "{label}"
        );
        assert!(next.text.starts_with(&previous.text), "{label}");
        if in_reasoning {
            assert!(!next.text.contains(tokens::END_THINK));
        }

        let cache = ObservedStore::default();
        let parts = Parts {
            tokenizer: component.tokenizer(),
            policy: component.policy(),
            store: Some(&cache),
            inflight: None,
            encode_per_kib: None,
        };
        let media = component.media_expander(&[]);
        let previous_tokens = tokenize(&previous, &parts, media.as_ref(), &group).unwrap();
        let next_tokens = tokenize(&next, &parts, media.as_ref(), &group).unwrap();
        assert_eq!(
            next_tokens.ids,
            component.tokenizer().encode(&next.text).unwrap(),
            "{label}"
        );

        let open_chunks: Vec<_> = previous_tokens
            .chunks
            .iter()
            .filter(|chunk| chunk.bytes.start >= start.offset)
            .collect();
        let (tail, sealed) = open_chunks.split_last().unwrap();
        assert_eq!(tail.class, ChunkClass::Volatile, "{label}");
        assert_eq!(tail.key, None, "{label}");
        assert_eq!(tail.bytes.end, previous.text.len(), "{label}");
        if end < 100 {
            assert!(sealed.is_empty(), "{label}");
            assert_eq!(tail.bytes.start, start.offset, "{label}");
            let next_tail = next_tokens.chunks.last().unwrap();
            assert_eq!(next_tail.bytes.start, start.offset, "{label}");
            assert_eq!(next_tail.key, None, "{label}");
        } else {
            assert!(
                (2 * target..256 << 10).contains(&(previous.text.len() - start.offset)),
                "{label}"
            );
            assert!(sealed.len() >= 2, "{label}");
            for chunk in sealed {
                assert_eq!(chunk.class, ChunkClass::Session, "{label}");
                assert!(
                    chunk.bytes.len() >= target && chunk.bytes.end < previous.text.len(),
                    "{label}"
                );
            }
        }
        let hits = cache.hits.lock().unwrap();
        for chunk in previous_tokens
            .chunks
            .iter()
            .filter(|chunk| chunk.key.is_some())
        {
            assert!(hits.contains(&chunk.key.unwrap()), "{label}");
            assert!(
                next_tokens
                    .chunks
                    .iter()
                    .any(|candidate| candidate.bytes == chunk.bytes && candidate.key == chunk.key),
                "{label}"
            );
        }
    }
}

#[test]
fn open_tail_waits_for_the_character_after_a_line_break() {
    let Some(model) = model() else { return };
    let component = model.tokenization();
    let render = |body: &str| {
        prepare(
            &model,
            &json!({
                "thinking": {"type":"disabled"},
                "messages": [
                    {"role":"user","content":"Explain the observation."},
                    {"role":"assistant","content":body}
                ]
            }),
        )
        .0
    };
    let mut body = "word ".repeat(14_000);
    body.truncate((64 << 10) - tokens::ASSISTANT.len() - tokens::END_THINK.len() - 1);
    body.push('\n');
    let before = render(&body);
    let before_end = before.text.len();
    let start = before.cuts.last().unwrap().offset;
    assert_eq!(before_end - start, 64 << 10);

    let chunks = |prompt: &Rendered| {
        let scan = component.tokenizer().scan(prompt).unwrap();
        let mut chunks = Vec::new();
        component.policy().chunks(prompt, &scan, &mut chunks);
        chunks
    };
    let before_chunks = chunks(&before);
    let tail = before_chunks.last().unwrap();
    assert_eq!(tail.range, start..before_end);
    assert_eq!(tail.class, ChunkClass::Volatile);
    let suffix = "continued ".repeat(64);
    let after_space = chunks(&render(&format!("{body} {suffix}")));
    assert_eq!(after_space.last().unwrap().range.start, start);

    body.push_str(&suffix);
    let after_text = chunks(&render(&body));
    let sealed = &after_text[after_text.len() - 2];
    assert_eq!(sealed.range.end, before_end);
    assert_eq!(sealed.class, ChunkClass::Session);
    assert_eq!(after_text.last().unwrap().range.start, before_end);
}
