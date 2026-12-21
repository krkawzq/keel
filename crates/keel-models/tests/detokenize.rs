use std::{
    collections::HashMap,
    env, fs,
    path::{Path, PathBuf},
};

use keel_models::deepseek_v41::{DeepseekV41, Policy, tokens};
use keel_render::{
    FinishReason, Model, OutputEvent, OutputSpec,
    golden::{self, Expected},
};
use keel_tokenize::{TokenRole, Tokenizer};

fn compare(model: &DeepseekV41, reference: &Tokenizer, ids: &[u32]) {
    let mut decoder = model.tokenization().detokenizer().unwrap();
    let visible: Vec<_> = ids
        .iter()
        .copied()
        .filter(|&id| decoder.role(id) != TokenRole::Hidden)
        .collect();
    let mut incremental = String::new();
    for &id in ids {
        incremental.push_str(decoder.push(id));
    }
    incremental.push_str(&decoder.finish());
    assert_eq!(incremental, reference.decode(&visible).unwrap());
}

#[test]
fn checkpoint_incremental_decode_matches_byte_level() {
    let Some(checkpoint) = env::var_os("KEEL_DEEPSEEK_V41_MODEL").map(PathBuf::from) else {
        return;
    };
    let model = DeepseekV41::load(&checkpoint, Policy::default()).unwrap();
    let tokenizer = model.tokenization().tokenizer();
    let mut decoder = model.tokenization().detokenizer().unwrap();
    for spelling in [
        tokens::THINK,
        tokens::END_THINK,
        tokens::DSML,
        tokens::BOS,
        tokens::EOS,
    ] {
        let id = tokenizer.special_id(spelling).unwrap();
        assert_eq!(decoder.role(id), TokenRole::Control);
        assert_eq!(decoder.push(id), spelling);
    }
    let grounding = tokenizer.special_id("<｜box｜>").unwrap();
    assert_eq!(decoder.role(grounding), TokenRole::Text);
    assert_eq!(decoder.push(grounding), "<｜box｜>");
    assert_eq!(decoder.role(u32::MAX), TokenRole::Hidden);

    let mut parser = model.output(&OutputSpec {
        thinking: true,
        starts_in_reasoning: true,
        ..OutputSpec::default()
    });
    let mut events = Vec::new();
    for id in tokenizer
        .encode(&format!(
            "Hello 👋{}World 🌎{}",
            tokens::END_THINK,
            tokens::EOS
        ))
        .unwrap()
    {
        parser.push(id, decoder.push(id), &mut events).unwrap();
    }
    assert!(decoder.finish().is_empty());
    parser.finish(FinishReason::Eos, &mut events).unwrap();
    let mut reasoning = String::new();
    let mut content = String::new();
    for event in events {
        match event {
            OutputEvent::Reasoning(text) => reasoning.push_str(&text),
            OutputEvent::Content(text) => content.push_str(&text),
            _ => panic!("unexpected tool event"),
        }
    }
    assert_eq!(reasoning, "Hello 👋");
    assert_eq!(content, "World 🌎");

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/deepseek_v41");
    let expected: HashMap<String, Expected> = golden::load(&root.join("expected.json")).unwrap();
    for value in expected.into_values() {
        if let Expected::Rendered { ids, .. } = value {
            compare(&model, tokenizer, &ids);
        }
    }
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(checkpoint.join("config.json")).unwrap()).unwrap();
    let size = config["text_config"]["vocab_size"].as_u64().unwrap() as u32;
    let mut state = 20261204u32;
    for count in 0..256 {
        let ids: Vec<_> = (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 4) % size
            })
            .collect();
        compare(&model, tokenizer, &ids);
    }
}
