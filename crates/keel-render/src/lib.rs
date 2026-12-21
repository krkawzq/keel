//! Synchronous model preparation and generation output interfaces.

pub mod codec;
pub mod compat;
pub mod generation;
pub mod golden;
pub mod output;
mod prompt;
pub mod pyjson;
mod stop;
pub mod tokenize;
pub mod tools;

use std::{collections::HashMap, sync::Arc};

use keel_media::{MediaItem, Planner};
use keel_protocol::Request;
use keel_tokenize::{ChunkPolicy, Detokenizer, MediaExpander, Tokenizer};

pub use keel_tokenize::{ChunkClass, Cut, MediaSlot, Rendered};

pub use output::*;
pub use prompt::{LiteralSet, PromptBuilder};
pub use stop::{StopMatcher, StopState};

pub trait Model: Send + Sync {
    fn id(&self) -> &str;
    fn prepare(&self, request: &Request, media: &[MediaItem]) -> Result<Prepared, RenderError>;
    fn output(&self, spec: &OutputSpec) -> Box<dyn OutputParser>;
    fn planner(&self) -> Option<&dyn Planner>;
    fn tokenization(&self) -> &dyn Tokenization;
}

pub trait Tokenization: Send + Sync {
    fn tokenizer(&self) -> &Tokenizer;
    fn policy(&self) -> &dyn ChunkPolicy;
    fn media_expander<'a>(&self, media: &'a [MediaItem]) -> Box<dyn MediaExpander + 'a>;
    fn detokenizer(&self) -> keel_tokenize::Result<Detokenizer>;
}

#[derive(Debug)]
pub struct Prepared {
    pub prompt: Rendered,
    pub generation: Generation,
    pub output: OutputSpec,
}

#[derive(Debug)]
pub struct Generation {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub logprobs: Option<u8>,
    pub thinking_budget: Option<u32>,
    pub banned_tokens: Arc<[u32]>,
    pub constraint: Option<Constraint>,
    pub control_gate: Option<ControlGate>,
}

pub use keel_constraints::{Constraint, ControlGate};

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{code}: {message}")]
pub struct RenderError {
    pub code: &'static str,
    pub path: Option<String>,
    pub message: String,
}

impl RenderError {
    pub fn new(code: &'static str, path: Option<String>, message: impl Into<String>) -> Self {
        Self {
            code,
            path,
            message: message.into(),
        }
    }
}

#[derive(Default)]
pub struct Models {
    canonical: HashMap<String, Arc<dyn Model>>,
    aliases: HashMap<String, String>,
    prefixes: Vec<(String, String)>,
}

impl Models {
    pub fn register(&mut self, model: Arc<dyn Model>, aliases: &[&str]) {
        let id = model.id().to_owned();
        self.aliases.extend(
            aliases
                .iter()
                .map(|alias| ((*alias).to_owned(), id.clone())),
        );
        self.canonical.insert(id, model);
    }

    /// Map a configured name family to a canonical name. The most specific prefix wins.
    pub fn alias_prefix(&mut self, prefix: &str, canonical: &str) {
        self.prefixes.retain(|(registered, _)| registered != prefix);
        self.prefixes
            .push((prefix.to_owned(), canonical.to_owned()));
        self.prefixes
            .sort_by_key(|(prefix, _)| std::cmp::Reverse(prefix.len()));
    }

    pub fn resolve(&self, requested: &str) -> Option<Arc<dyn Model>> {
        self.canonical
            .get(requested)
            .or_else(|| {
                self.aliases
                    .get(requested)
                    .and_then(|id| self.canonical.get(id))
            })
            .or_else(|| {
                self.prefixes.iter().find_map(|(prefix, id)| {
                    requested
                        .starts_with(prefix)
                        .then(|| self.canonical.get(id))
                        .flatten()
                })
            })
            .or_else(|| {
                (self.canonical.len() == 1)
                    .then(|| self.canonical.values().next())
                    .flatten()
            })
            .cloned()
    }
}
