//! Which `tokenizer.json` pipelines can be encoded chunk by chunk.
//!
//! `tokenizers` encodes a sequence by (1) extracting added tokens whose
//! `normalized` flag is false from the raw text, (2) normalizing each remaining
//! piece on its own and extracting `normalized` added tokens from it, then
//! (3) pre-tokenizing and (4) running the model on each resulting piece.
//! Pieces never influence each other after step 1/2, so encoding the text
//! between two extracted tokens on its own yields the same ids, provided that:
//!
//! - added tokens carry no `lstrip`, `rstrip` or `single_word` (these look at
//!   neighbouring text, so the extraction would depend on context);
//! - when `normalized` added tokens exist, the normalizer acts character by
//!   character (identity or lowercase), so normalizing a sub-piece equals the
//!   corresponding slice of the normalized piece;
//! - no pre-tokenizer depends on the piece's position in the whole input
//!   (`Metaspace` with `prepend_scheme: "first"`);
//! - the model is deterministic (no BPE dropout);
//! - the post-processor adds nothing when special tokens are not requested.
//!
//! Some pre-tokenizers also allow cutting plain text inside a piece (see
//! [`Profile::soft_cuts`] and [`crate::cuts`]): for the known byte-level regex
//! profiles below, the position after a line break followed by a non-space,
//! and the position after a run of numerals, are pre-token boundaries whatever
//! the surrounding text.

use serde_json::Value;
use tokenizers::AddedToken;

/// The facts about a pipeline that segmentation and encoding rely on.
#[derive(Clone, Debug)]
pub struct Profile {
    /// Reasons segmentation is unsafe; empty when it is safe.
    pub issues: Vec<String>,
    /// The normalizer is the identity.
    pub identity_normalizer: bool,
    /// Incremental decoding can reproduce the ByteLevel decoder.
    pub byte_level_decoder: bool,
    /// Plain text may be cut at the positions [`crate::cuts`] finds and the
    /// parts encoded independently.
    pub soft_cuts: bool,
}

impl Profile {
    pub fn eligible(&self) -> bool {
        self.issues.is_empty()
    }

    /// Inspect the pipeline of `spec` (a parsed `tokenizer.json`); `added` are
    /// the added tokens as the loaded tokenizer holds them.
    pub fn inspect<'a>(spec: &Value, added: impl IntoIterator<Item = &'a AddedToken>) -> Profile {
        Self::inspect_with_splits(spec, added, &[])
    }

    pub(crate) fn inspect_with_splits<'a>(
        spec: &Value,
        added: impl IntoIterator<Item = &'a AddedToken>,
        certified: &[&[&str]],
    ) -> Profile {
        let mut issues = Vec::new();
        let model = &spec["model"];
        match model["type"].as_str() {
            Some("BPE") => {
                let dropout = model["dropout"].as_f64().unwrap_or(0.0);
                if dropout != 0.0 {
                    issues.push("BPE dropout makes encoding nondeterministic".into());
                }
            }
            Some("WordPiece" | "WordLevel" | "Unigram") => {}
            other => issues.push(format!("unsupported model type {other:?}")),
        }

        let mut any_normalized = false;
        let mut newline_in_token = false;
        for token in added {
            let content = &token.content;
            if content.is_empty() {
                issues.push("an added token is empty".into());
            }
            for (flag, set) in [
                ("lstrip", token.lstrip),
                ("rstrip", token.rstrip),
                ("single_word", token.single_word),
            ] {
                if set {
                    issues.push(format!("added token {content:?} sets {flag}"));
                }
            }
            any_normalized |= token.normalized;
            newline_in_token |= content.contains(['\r', '\n']);
        }

        let identity_normalizer = is_identity_normalizer(&spec["normalizer"]);
        if any_normalized && !identity_normalizer && !is_per_char_normalizer(&spec["normalizer"]) {
            issues.push(
                "normalized added tokens need an identity or per-character normalizer".into(),
            );
        }
        if let Some(reason) = position_dependent(&spec["pre_tokenizer"]) {
            issues.push(reason);
        }
        let plain_post_processor = is_plain_post_processor(&spec["post_processor"]);
        if !plain_post_processor {
            issues.push("unsupported post-processor".into());
        }
        let soft_cuts = issues.is_empty()
            && identity_normalizer
            && !newline_in_token
            && is_cut_resetting(&spec["pre_tokenizer"], certified);
        Profile {
            issues,
            identity_normalizer,
            byte_level_decoder: spec["decoder"]["type"].as_str() == Some("ByteLevel"),
            soft_cuts,
        }
    }
}

/// A known regex profile followed by a regex-free byte-level stage. In each,
/// the only alternatives that can contain a line break end with a greedy run
/// of line breaks or whitespace, so a pre-token holding a line break ends at
/// the first following non-whitespace character. Numerals are matched only by
/// `\p{N}{1,3}` (or `\p{N}`), in groups from the start of their run, so a
/// run's end closes a pre-token, and no lookahead reads past a numeral.
/// Either position is therefore a pre-token boundary in every stage.
fn is_cut_resetting(p: &Value, certified: &[&[&str]]) -> bool {
    let Some(stages) = (p["type"].as_str() == Some("Sequence"))
        .then(|| p["pretokenizers"].as_array())
        .flatten()
    else {
        return false;
    };
    let Some((last, splits)) = stages.split_last() else {
        return false;
    };
    let byte_level = last["type"].as_str() == Some("ByteLevel")
        && last["add_prefix_space"].as_bool() == Some(false)
        && last["use_regex"].as_bool() == Some(false);
    let patterns: Option<Vec<&str>> = splits
        .iter()
        .map(|s| {
            (s["type"].as_str() == Some("Split")
                && s["behavior"].as_str() == Some("Isolated")
                && s["invert"].as_bool() == Some(false))
            .then(|| s["pattern"]["Regex"].as_str())
            .flatten()
        })
        .collect();
    byte_level && patterns.is_some_and(|p| !p.is_empty() && certified.contains(&p.as_slice()))
}

fn is_identity_normalizer(n: &Value) -> bool {
    match n {
        Value::Null => true,
        Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("Sequence") => o
            .get("normalizers")
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().all(is_identity_normalizer)),
        _ => false,
    }
}

fn is_per_char_normalizer(n: &Value) -> bool {
    if is_identity_normalizer(n) {
        return true;
    }
    match n["type"].as_str() {
        Some("Lowercase") => true,
        Some("Sequence") => n["normalizers"]
            .as_array()
            .is_some_and(|items| items.iter().all(is_per_char_normalizer)),
        _ => false,
    }
}

fn position_dependent(p: &Value) -> Option<String> {
    match p["type"].as_str() {
        Some("Metaspace") if p["prepend_scheme"].as_str() == Some("first") => {
            Some("Metaspace prepend_scheme \"first\" depends on the piece position".into())
        }
        Some("Sequence") => p["pretokenizers"]
            .as_array()
            .and_then(|items| items.iter().find_map(position_dependent)),
        _ => None,
    }
}

fn is_plain_post_processor(p: &Value) -> bool {
    match p {
        Value::Null => true,
        _ => match p["type"].as_str() {
            Some("ByteLevel" | "BertProcessing" | "RobertaProcessing") => true,
            Some("TemplateProcessing") => p["single"].as_array().is_some_and(|items| {
                let mut sequences = items.iter().filter(|piece| piece.get("Sequence").is_some());
                sequences
                    .next()
                    .is_some_and(|piece| piece["Sequence"]["id"] == "A")
                    && sequences.next().is_none()
            }),
            Some("Sequence") => p["processors"]
                .as_array()
                .is_some_and(|items| items.iter().all(is_plain_post_processor)),
            _ => false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base() -> Value {
        json!({
            "model": {"type": "BPE", "dropout": null},
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel"},
            "post_processor": {"type": "ByteLevel"},
        })
    }

    fn token() -> AddedToken {
        AddedToken::from("<s>", true).normalized(false)
    }

    #[test]
    fn accepts_plain_byte_level() {
        assert!(Profile::inspect(&base(), &[token()]).eligible());
    }

    #[test]
    fn rejects_context_dependent_tokens() {
        for t in [
            token().lstrip(true),
            token().rstrip(true),
            token().single_word(true),
        ] {
            assert!(!Profile::inspect(&base(), &[t]).eligible());
        }
    }

    #[test]
    fn normalizer_matters_only_with_normalized_tokens() {
        let mut spec = base();
        spec["normalizer"] = json!({"type": "NFC"});
        assert!(Profile::inspect(&spec, &[token()]).eligible());
        let normalized = [token().normalized(true)];
        assert!(!Profile::inspect(&spec, &normalized).eligible());
        spec["normalizer"] = json!({"type": "Sequence", "normalizers": [{"type": "Lowercase"}]});
        assert!(Profile::inspect(&spec, &normalized).eligible());
    }

    #[test]
    fn rejects_dropout_and_first_only_prefix() {
        let mut spec = base();
        spec["model"]["dropout"] = json!(0.1);
        assert!(!Profile::inspect(&spec, &[]).eligible());
        let mut spec = base();
        spec["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [
            {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": true}
        ]});
        assert!(!Profile::inspect(&spec, &[]).eligible());
    }
}
