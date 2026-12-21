use std::collections::{HashMap, HashSet};

use keel_render::LiteralSet;
use serde::Deserialize;

use super::config::LoadError;

pub const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM: &str = "<｜System｜>";
pub const USER: &str = "<｜User｜>";
pub const ASSISTANT: &str = "<｜Assistant｜>";
pub const THINK: &str = "<think>";
pub const END_THINK: &str = "</think>";
pub const DSML: &str = "｜DSML｜";
pub const IMAGE: &str = "<｜deepseek_image｜>";
pub const REMINDER: &str = "<｜latest_reminder｜>";

pub(super) const TASKS: [(&str, &str); 6] = [
    ("action", "<｜action｜>"),
    ("query", "<｜query｜>"),
    ("authority", "<｜authority｜>"),
    ("domain", "<｜domain｜>"),
    ("title", "<｜title｜>"),
    ("read_url", "<｜read_url｜>"),
];

const GROUNDING: [&str; 8] = [
    "<｜box｜>",
    "<｜/box｜>",
    "<｜point｜>",
    "<｜/point｜>",
    "<｜polygon｜>",
    "<｜/polygon｜>",
    "<｜ref｜>",
    "<｜/ref｜>",
];

#[derive(Deserialize)]
pub(super) struct TokenizerFile {
    pub added_tokens: Vec<Added>,
    pub model: Vocabulary,
}

#[derive(Deserialize)]
pub(super) struct Added {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
pub(super) struct Vocabulary {
    pub vocab: HashMap<String, u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Controls {
    pub bos: u32,
    pub eos: u32,
    pub thinking_start: u32,
    pub thinking_end: u32,
    pub dsml: u32,
    pub image: u32,
}

impl Controls {
    pub(super) fn marker(self, id: u32) -> Option<&'static str> {
        if id == self.bos {
            Some(BOS)
        } else if id == self.eos {
            Some(EOS)
        } else if id == self.thinking_start {
            Some(THINK)
        } else if id == self.thinking_end {
            Some(END_THINK)
        } else if id == self.dsml {
            Some(DSML)
        } else {
            None
        }
    }
}

pub(super) struct Tokens {
    pub controls: Controls,
    pub literals: LiteralSet,
    pub assistant_literals: LiteralSet,
    pub banned: std::sync::Arc<[u32]>,
}

impl Tokens {
    pub fn load(added: &[Added]) -> Result<Self, LoadError> {
        let ids: HashMap<_, _> = added
            .iter()
            .map(|token| (token.content.as_str(), token.id))
            .collect();
        let by_id: HashSet<_> = added.iter().map(|token| token.id).collect();
        if ids.len() != added.len() || by_id.len() != added.len() {
            return Err(LoadError::Invalid("duplicate added token spelling or id"));
        }
        let id = |token| {
            ids.get(token)
                .copied()
                .ok_or(LoadError::MissingToken(token))
        };
        let controls = Controls {
            bos: id(BOS)?,
            eos: id(EOS)?,
            thinking_start: id(THINK)?,
            thinking_end: id(END_THINK)?,
            dsml: id(DSML)?,
            image: id(IMAGE)?,
        };
        for token in [SYSTEM, USER, ASSISTANT, REMINDER]
            .into_iter()
            .chain(TASKS.map(|(_, token)| token))
        {
            id(token)?;
        }
        let protected: Vec<&str> = ids
            .keys()
            .copied()
            .filter(|token| token.starts_with('<') || token.contains('｜'))
            .collect();
        let literals = LiteralSet::new(protected.iter().copied(), IMAGE)?;
        let assistant_literals = LiteralSet::new(
            protected
                .iter()
                .copied()
                .filter(|token| !GROUNDING.contains(token)),
            IMAGE,
        )?;
        let mut banned: Vec<_> = ids
            .iter()
            .filter_map(|(&token, &id)| {
                (!matches!(token, DSML | END_THINK | EOS) && !GROUNDING.contains(&token))
                    .then_some(id)
            })
            .collect();
        banned.sort_unstable();
        Ok(Self {
            controls,
            literals,
            assistant_literals,
            banned: banned.into(),
        })
    }
}

impl Added {
    pub(super) fn id(&self) -> u32 {
        self.id
    }
}

/// Returns the exact number of model-default banned control token IDs defined by
/// `<checkpoint>/tokenizer.json`, or `None` if the file is absent or invalid.
pub fn checkpoint_banned_token_count(checkpoint: &std::path::Path) -> Option<usize> {
    #[derive(Deserialize)]
    struct AddedOnly {
        added_tokens: Vec<Added>,
    }
    if checkpoint.as_os_str().is_empty() {
        return None;
    }
    let raw = std::fs::read(checkpoint.join("tokenizer.json")).ok()?;
    let file: AddedOnly = serde_json::from_slice(&raw).ok()?;
    let tokens = Tokens::load(&file.added_tokens).ok()?;
    Some(tokens.banned.len())
}
