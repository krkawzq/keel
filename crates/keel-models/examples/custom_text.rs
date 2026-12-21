//! A CPU mock service with a ByteLevel checkpoint and a plain-text chat template.
#[path = "common/plain_text.rs"]
mod plain_text;
use keel_serving::{
    config::{Empty, Profile},
    serving::{self, Deployment},
    text::TextModel,
};
use keel_tokenize::{Tokenizer, mock_tokenizer};
use plain_text::render;
use std::{fs, path::Path};

#[derive(Default, Debug, Clone)]
struct Chat;
impl Profile for Chat {
    const MODEL_ID: &'static str = "custom-text";
    fn uses_cuda(_: &Empty) -> bool {
        false
    }
    type Hardware = Empty;
    type ModelOptions = Empty;
    type ReplicaOptions = Empty;
}

impl Deployment for Chat {
    type Model = TextModel<Self>;
    const COMMAND: &'static str = "custom_text";
    fn load(dir: &Path, id: &str, _: &Empty) -> Result<Self::Model, String> {
        let json = fs::read_to_string(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let tokenizer = Tokenizer::from_json(&json).map_err(|e| e.to_string())?;
        TextModel::new(id, tokenizer, 4096, &["<end>"], render)
    }
    fn generation_defaults(model: Option<&Self::Model>) -> Option<serde_json::Value> {
        Some(serde_json::json!(
            model.map(|m| m.sampling.clone()).unwrap_or_default()
        ))
    }
    fn prepare_generation(
        model: Option<std::sync::Arc<Self::Model>>,
        settings: serde_json::Value,
    ) -> Result<Option<std::sync::Arc<keel_preprocess::PrepareRequest>>, String> {
        keel_serving::generation::prepare(
            model,
            settings,
            keel_render::generation::Sampling::validate,
            Self::Model::prepare_with,
        )
    }
    fn write_mock(dir: &Path) -> Result<(), String> {
        fs::write(
            dir.join("tokenizer.json"),
            mock_tokenizer(&["<end>"]).to_string(),
        )
        .map_err(|e| e.to_string())
    }
    fn initial_domain(_model: &Self::Model, page_tokens: u32) -> keel_engine::Domain {
        let mock = keel_engine_mock::MockConfig {
            page_tokens: page_tokens.max(4),
            has_boundary: false,
            ..Default::default()
        };
        keel_engine::Domain::of(&mock.capabilities())
    }
}

fn main() {
    serving::run::<Chat>()
}
