use super::model::{ChatModel, END, load_tokenizer};
use keel_engine_mock::MockConfig;
use keel_models::custom::{
    config::{Empty, Profile},
    serving::{BackendOptions, Deployment, ReplicaPlan},
    tokenize::mock_tokenizer,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::Path, sync::Arc};

#[derive(Clone, Debug, Default)]
pub struct Chat;

#[derive(Debug, Default, PartialEq, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    reply: Reply,
}

#[derive(Debug, Default, PartialEq, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Reply {
    #[default]
    Text,
    Reasoning,
    Tool,
    Json,
}

impl Profile for Chat {
    const MODEL_ID: &'static str = "custom-tools";
    const ASSIGNMENT_OPTIONS: &'static [&'static str] = &["reply"];
    type ModelOptions = Options;
    type ReplicaOptions = Empty;
    type Hardware = Empty;

    fn uses_cuda(_: &Options) -> bool {
        false
    }
}

impl Deployment for Chat {
    type Model = ChatModel;
    const COMMAND: &'static str = "custom_tools";

    fn extra_usage() -> &'static str {
        "    --reply <text|reasoning|tool|json>    Mock completion (default text)"
    }

    fn parse_option(
        options: &mut BackendOptions<Self>,
        flag: &str,
        args: &mut std::vec::IntoIter<String>,
    ) -> Result<(), String> {
        if flag != "--reply" {
            return Err(format!("unknown option {flag}"));
        }
        let reply = args.next().ok_or("missing value for --reply")?;
        options.model.reply =
            serde_json::from_value(Value::String(reply)).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn load(dir: &Path, id: &str, _: &Options) -> Result<ChatModel, String> {
        ChatModel::load(dir, id)
    }

    fn write_mock(dir: &Path) -> Result<(), String> {
        fs::write(
            dir.join("tokenizer.json"),
            mock_tokenizer(&[END]).to_string(),
        )
        .map_err(|e| e.to_string())
    }

    fn initial_domain(_: &ChatModel, page_tokens: u32) -> keel_engine::Domain {
        let mock = MockConfig {
            page_tokens: page_tokens.max(4),
            has_boundary: false,
            ..Default::default()
        };
        keel_engine::Domain::of(&mock.capabilities())
    }

    fn validate_plan(plan: &ReplicaPlan<Self>) -> Result<(), String> {
        if !plan.mock || plan.max_configured_spec_width() > 0 {
            return Err("custom_tools requires --mock without speculative decoding".into());
        }
        Ok(())
    }

    fn configure_mock(plan: &ReplicaPlan<Self>, mock: &mut MockConfig) -> Result<(), String> {
        let text = match plan.backend.model.reply {
            Reply::Text => "Hello from Keel.",
            Reply::Reasoning => "<think>Compute 6 times 7.</think>42",
            Reply::Tool => {
                r#"<think>Use echo.</think><tool_call>{"name":"echo","arguments":{"text":"hello"}}</tool_call>"#
            }
            Reply::Json => r#"{"answer":42}"#,
        };
        let (tokenizer, eos) = load_tokenizer(&plan.checkpoint)?;
        let mut tokens = tokenizer.encode_plain(text).map_err(|e| e.to_string())?;
        tokens.push(eos);
        mock.vocab_size = eos + 1;
        mock.scripted_tokens = Some(tokens);
        Ok(())
    }

    fn generation_defaults(model: Option<&Self::Model>) -> Option<Value> {
        Some(serde_json::json!(
            model.map(|m| m.sampling.clone()).unwrap_or_default()
        ))
    }

    fn prepare_generation(
        model: Option<Arc<Self::Model>>,
        settings: Value,
    ) -> Result<Option<Arc<keel_preprocess::PrepareRequest>>, String> {
        keel_serving::generation::prepare(
            model,
            settings,
            keel_render::generation::Sampling::validate,
            Self::Model::prepare_with,
        )
    }
}
