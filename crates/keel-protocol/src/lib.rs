//! Convert API request bodies into a common representation for model adaptation.

mod anthropic;
mod chat;
mod dialogue;
mod error;
mod input;
mod json;
mod lenient;
mod parts;
mod request;
mod responses;
mod salt;
mod tool_names;
mod tools;

use input::{Input, Object};

pub use error::{ApiError, ErrorKind};
pub use json::{Json, JsonNumber, JsonObject};
pub use request::*;
pub use salt::{SaltConfig, SaltIds, SaltSource};
pub use tool_names::{ToolTable, ToolType};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Surface {
    Chat,
    Messages,
    CountTokens,
    Responses,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Envelope {
    pub surface: Surface,
    pub anthropic_version: Option<String>,
    pub anthropic_beta: Option<String>,
    pub include: Option<Vec<String>>,
    pub reasoning_summary: Option<String>,
    pub reasoning_exclude: Option<bool>,
    pub thinking_display: Option<String>,
    #[serde(default)]
    pub context_window_capped: bool,
}

impl Envelope {
    fn new(surface: Surface) -> Self {
        Self {
            surface,
            anthropic_version: None,
            anthropic_beta: None,
            include: None,
            reasoning_summary: None,
            reasoning_exclude: None,
            thinking_display: None,
            context_window_capped: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Incoming {
    pub envelope: Envelope,
    pub request: Request,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("request body must be a JSON object")]
    InvalidBody,
    #[error("invalid JSON at byte {offset}: {reason}")]
    InvalidJson { offset: usize, reason: &'static str },
    #[error("request contains no messages")]
    NoMessages,
    #[error("request exceeds the {0} limit")]
    TooLarge(&'static str),
}

/// Normalize a JSON request body. Header names are matched case-insensitively.
pub fn convert(surface: Surface, body: &[u8], headers: &[(&str, &str)]) -> Result<Incoming, Error> {
    let Input::Object(body) = input::parse(body)? else {
        return Err(Error::InvalidBody);
    };
    let mut envelope = Envelope::new(surface);
    let mut request = Request {
        model: body.text("model"),
        temperature: body.float("temperature"),
        top_p: body.float("top_p"),
        stream: body.boolean("stream"),
        cache_salt: body.text("cache_salt"),
        // Preserve an invalid supplied identity separately from absence.
        billing_salt: body
            .get("billing-salt")
            .map(|v| v.as_str().unwrap_or_default().to_owned()),
        ..Request::default()
    };
    let (declarations, removed_hosted) = tools::request_tools(&body, surface)?;
    let names = ToolTable::new(declarations.as_deref().unwrap_or_default());
    request.tool_choice = body
        .get("tool_choice")
        .and_then(|value| tools::tool_choice(value, &names, &removed_hosted));
    match surface {
        Surface::Chat => chat::convert(&body, &names, &mut envelope, &mut request)?,
        Surface::Messages | Surface::CountTokens => {
            anthropic::convert(&body, &names, headers, &mut envelope, &mut request)?;
        }
        Surface::Responses => responses::convert(&body, &names, &mut envelope, &mut request)?,
    }
    request.tools = declarations;
    apply_thinking_aliases(&body, &mut request);
    if request.messages.is_empty() {
        return Err(Error::NoMessages);
    }
    Ok(Incoming { envelope, request })
}

fn stream_options(body: &Object) -> Option<StreamOptions> {
    let options = body.object("stream_options")?;
    Some(StreamOptions {
        include_usage: options.boolean("include_usage"),
        include_obfuscation: options.boolean("include_obfuscation"),
    })
}

fn thinking(spec: &Object) -> Option<Thinking> {
    thinking_type(spec.string("type")?)
}

fn thinking_type(value: &str) -> Option<Thinking> {
    let value = value.trim();
    let kind = if value.eq_ignore_ascii_case("enabled") {
        ThinkingKind::Enabled
    } else if value.eq_ignore_ascii_case("disabled") || value.eq_ignore_ascii_case("between_tools")
    {
        ThinkingKind::Disabled
    } else if value.eq_ignore_ascii_case("adaptive") {
        ThinkingKind::Adaptive
    } else {
        return None;
    };
    Some(Thinking { kind })
}

fn apply_thinking_aliases(body: &Object<'_>, request: &mut Request) {
    if request.thinking.is_none() {
        let template = body.object("chat_template_kwargs");
        request.thinking = body
            .object("thinking")
            .and_then(thinking)
            .or_else(|| body.string("thinking").and_then(thinking_type))
            .or_else(|| body.boolean("thinking").map(thinking_flag))
            .or_else(|| {
                body.boolean("enable_thinking")
                    .or_else(|| template.and_then(|spec| spec.boolean("enable_thinking")))
                    .or_else(|| template.and_then(|spec| spec.boolean("thinking")))
                    .map(thinking_flag)
                    .or_else(|| template?.string("thinking").and_then(thinking_type))
                    .or_else(|| template?.object("thinking").and_then(thinking))
            });
    }
    if request.thinking_token_budget.is_none() {
        request.thinking_token_budget = body
            .int("thinking_token_budget")
            .or_else(|| body.int("thinking_budget"));
    }
}

fn thinking_flag(enabled: bool) -> Thinking {
    Thinking {
        kind: if enabled {
            ThinkingKind::Enabled
        } else {
            ThinkingKind::Disabled
        },
    }
}
