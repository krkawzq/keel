//! Text and CLI conventions shared by the two native examples.
use keel_protocol::{PartKind, Request, Role};
use keel_render::{ChunkClass, PromptBuilder, RenderError};
use keel_serving::{Deployment, Profile, text::TextModel};
use keel_tokenize::Tokenizer;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, str::FromStr};

#[path = "../common/plain_text.rs"]
mod plain_text;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextOptions<T: Default> {
    pub native: T,
    pub terminal_tokens: Vec<String>,
}

impl<T: Default> Default for TextOptions<T> {
    fn default() -> Self {
        Self {
            native: T::default(),
            terminal_tokens: vec!["<|endoftext|>".into()],
        }
    }
}

pub fn option(
    flag: &str,
    args: &mut std::vec::IntoIter<String>,
) -> Result<(String, String), String> {
    if flag != "--model-option" {
        return Err(format!("unknown argument '{flag}'"));
    }
    let item = args.next().ok_or("expected --model-option KEY=VALUE")?;
    let (key, value) = item
        .split_once('=')
        .ok_or("expected --model-option KEY=VALUE")?;
    if key.is_empty() || value.trim().is_empty() {
        return Err(format!("empty key or value for {key}"));
    }
    Ok((key.into(), value.into()))
}

pub fn parse<T: FromStr>(key: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid {key} value {value:?}"))
}

pub fn terminals(value: &str) -> Result<Vec<String>, String> {
    let tokens: Vec<String> = if value.starts_with('[') {
        serde_json::from_str(value).map_err(|e| format!("invalid terminal_tokens: {e}"))?
    } else {
        value.split(',').map(|s| s.trim().to_owned()).collect()
    };
    if tokens.is_empty() || tokens.iter().any(String::is_empty) {
        return Err("expected nonempty terminal tokens".into());
    }
    Ok(tokens)
}

fn chatml(request: &Request, prompt: &mut PromptBuilder<'_>) -> Result<(), RenderError> {
    let unsupported = || {
        RenderError::new(
            "unsupported_message",
            Some("messages".into()),
            "expected text without ChatML control markers",
        )
    };
    for message in &request.messages {
        if !message.tool_calls.is_empty() || message.reasoning_content.is_some() {
            return Err(unsupported());
        }
        prompt.markup(match message.role {
            Role::System | Role::Developer => "<|im_start|>system\n",
            Role::User => "<|im_start|>user\n",
            Role::Assistant => "<|im_start|>assistant\n",
            Role::Tool => return Err(unsupported()),
        });
        let mut body = String::new();
        for part in &message.content {
            let PartKind::Text { text } = &part.kind else {
                return Err(unsupported());
            };
            body.push_str(text);
        }
        if body.contains("<|im_start|>") || body.contains("<|im_end|>") {
            return Err(unsupported());
        }
        prompt.text(&body);
        prompt.markup("<|im_end|>\n");
        prompt.cut(ChunkClass::Session);
    }
    prompt.markup("<|im_start|>assistant\n");
    Ok(())
}

pub fn load<D: Profile>(
    dir: &Path,
    id: &str,
    context: u32,
    tokens: &[String],
) -> Result<TextModel<D>, String> {
    let json = fs::read_to_string(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let tokenizer = Tokenizer::from_json(&json).map_err(|e| e.to_string())?;
    let terminals: Vec<_> = tokens.iter().map(String::as_str).collect();
    let render =
        if terminals.contains(&"<|im_end|>") && tokenizer.special_id("<|im_start|>").is_some() {
            chatml
        } else {
            plain_text::render
        };
    TextModel::new(id, tokenizer, context, &terminals, render)
}

pub fn run<D: Deployment>() {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "all-in-one") && !args.iter().any(|s| s == "--role") {
        args.splice(1..1, ["--role".to_owned(), "hybrid".to_owned()]);
    }
    keel_serving::run_with_args::<D>(args)
}
