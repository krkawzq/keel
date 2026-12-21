use std::sync::{Arc, OnceLock};

use aho_corasick::{AhoCorasick, MatchKind};

#[derive(Clone)]
pub struct StopMatcher {
    patterns: Arc<Patterns>,
    progress: Vec<usize>,
    // The longest retained suffix is a prefix of this pattern.
    pending: Option<usize>,
    matched: Option<usize>,
}

struct Patterns {
    entries: Vec<Pattern>,
    max_len: usize,
    bulk: OnceLock<Option<AhoCorasick>>,
}

impl Patterns {
    fn bulk(&self) -> Option<&AhoCorasick> {
        self.bulk
            .get_or_init(|| {
                AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(self.entries.iter().map(|p| &p.text))
                    .ok()
            })
            .as_ref()
    }
}

struct Pattern {
    text: String,
    fallback: Vec<usize>,
}

impl Pattern {
    fn new(text: &str) -> Self {
        let bytes = text.as_bytes();
        let mut fallback = vec![0; bytes.len()];
        let mut n = 0;
        for i in 1..bytes.len() {
            while n > 0 && bytes[n] != bytes[i] {
                n = fallback[n - 1];
            }
            if bytes[n] == bytes[i] {
                n += 1;
            }
            fallback[i] = n;
        }
        Self {
            text: text.to_owned(),
            fallback,
        }
    }

    /// Advance KMP from a retained prefix, stopping at the first complete match.
    fn advance(&self, progress: &mut usize, text: &str) -> Option<usize> {
        let bytes = self.text.as_bytes();
        for (i, byte) in text.bytes().enumerate() {
            while *progress > 0 && bytes[*progress] != byte {
                *progress = self.fallback[*progress - 1];
            }
            if bytes[*progress] == byte {
                *progress += 1;
                if *progress == bytes.len() {
                    return Some(i + 1);
                }
            }
        }
        None
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct StopState {
    patterns: Vec<String>,
    suffix: String,
    matched: Option<usize>,
}

impl StopState {
    pub fn patterns(&self) -> &[String] {
        &self.patterns
    }
}

impl StopMatcher {
    pub fn export_portable(&self) -> StopState {
        StopState {
            patterns: self
                .patterns
                .entries
                .iter()
                .map(|p| p.text.clone())
                .collect(),
            suffix: self.pending.map_or_else(String::new, |i| {
                self.patterns.entries[i].text[..self.progress[i]].to_owned()
            }),
            matched: self.matched,
        }
    }

    pub fn import_portable(&mut self, state: StopState) -> Result<(), crate::CheckpointError> {
        if self
            .patterns
            .entries
            .iter()
            .map(|p| &p.text)
            .ne(&state.patterns)
        {
            return Err(crate::CheckpointError::Incompatible);
        }
        let mut restored = self.clone();
        restored.progress.fill(0);
        restored.pending = None;
        restored.matched = None;
        let mut out = String::new();
        if restored.push(&state.suffix, &mut out)
            || !out.is_empty()
            || state
                .matched
                .is_some_and(|i| i >= state.patterns.len() || !state.suffix.is_empty())
        {
            return Err(crate::CheckpointError::Invalid);
        }
        restored.matched = state.matched;
        *self = restored;
        Ok(())
    }

    pub fn new(stops: &[String]) -> Self {
        let entries: Vec<_> = stops
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| Pattern::new(s))
            .collect();
        Self {
            progress: vec![0; entries.len()],
            patterns: Arc::new(Patterns {
                max_len: entries.iter().map(|p| p.text.len()).max().unwrap_or(0),
                entries,
                bulk: OnceLock::new(),
            }),
            pending: None,
            matched: None,
        }
    }

    /// Append safe content to `out`. A complete match ends the stream at its starting byte.
    /// Among complete matches available in this push, the earliest start wins, then the longest.
    pub fn push(&mut self, text: &str, out: &mut String) -> bool {
        let (prefix, released) = self.advance(text);
        out.push_str(prefix);
        out.push_str(released);
        self.is_stopped()
    }

    /// Reuse the incoming allocation when no previous suffix needs prepending.
    pub fn push_owned(&mut self, mut text: String) -> String {
        let (prefix, released) = self.advance(&text);
        let len = released.len();
        text.truncate(len);
        if !prefix.is_empty() {
            text.insert_str(0, prefix);
        }
        text
    }

    fn advance<'a, 'b>(&'a mut self, input: &'b str) -> (&'a str, &'b str) {
        if self.is_stopped() {
            return ("", "");
        }
        if self.patterns.max_len == 0 {
            return ("", input);
        }
        // Scan a large independent chunk once. Only its last max_len - 1
        // bytes can contribute to a match that crosses into the next chunk.
        let mut text = input;
        if text.len() >= 128
            && self.pending.is_none()
            && self.patterns.max_len <= text.len() / 2
            && let Some(bulk) = self.patterns.bulk()
        {
            if let Some(m) = bulk.find(text) {
                self.matched = Some(m.pattern().as_usize());
                return ("", &input[..m.start()]);
            }
            let safe = text.ceil_char_boundary(text.len() - (self.patterns.max_len - 1));
            text = &text[safe..];
        }

        let retained = self
            .pending
            .take()
            .map_or("", |i| &self.patterns.entries[i].text[..self.progress[i]]);
        let mut safe = retained.len() + text.len();
        let mut longest = 0;
        let mut best = 0;
        for (i, pattern) in self.patterns.entries.iter().enumerate() {
            let progress = &mut self.progress[i];
            if let Some(end) = pattern.advance(progress, text) {
                let start = retained.len() + end - pattern.text.len();
                if start < safe || (start == safe && pattern.text.len() > best) {
                    safe = start;
                    best = pattern.text.len();
                    self.matched = Some(i);
                }
            } else if *progress > longest {
                longest = *progress;
                self.pending = Some(i);
            }
        }
        if self.is_stopped() {
            self.pending = None;
        } else {
            safe -= longest;
        }
        // Both inputs and all patterns are valid UTF-8, so every matched prefix
        // ending at a fragment boundary also starts on a character boundary.
        let released = input.len() - text.len() + safe.saturating_sub(retained.len());
        (&retained[..safe.min(retained.len())], &input[..released])
    }

    /// Release the retained suffix when the current content segment ends.
    pub fn flush(&mut self, out: &mut String) {
        if let Some(i) = self.pending.take() {
            out.push_str(&self.patterns.entries[i].text[..self.progress[i]]);
            self.progress.fill(0);
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.matched.is_some()
    }

    /// UTF-8 bytes currently withheld from the content stream.
    pub fn pending_bytes(&self) -> usize {
        self.pending.map_or(0, |i| self.progress[i])
    }

    /// Returns the exact stop string that terminated the stream, if any.
    pub fn matched_stop(&self) -> Option<&str> {
        self.matched.map(|i| self.patterns.entries[i].text.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher(stops: &[&str]) -> StopMatcher {
        StopMatcher::new(
            &stops
                .iter()
                .map(|stop| (*stop).to_owned())
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn matches_across_fragments_and_stays_stopped() {
        let mut matcher = matcher(&["STOP", "STOMP"]);
        let mut out = String::new();
        assert!(!matcher.push("keep S", &mut out));
        assert!(!matcher.push("TO", &mut out));
        assert_eq!(out, "keep ");
        let mut snapshot = super::StopMatcher::new(&["STOP".into(), "STOMP".into()]);
        snapshot.import_portable(matcher.export_portable()).unwrap();
        assert!(matcher.push("P discard", &mut out));
        assert!(matcher.is_stopped());
        assert!(matcher.push("discard too", &mut out));
        matcher.flush(&mut out);
        assert_eq!(out, "keep ");
        assert!(!snapshot.push("ne", &mut out));
        assert_eq!(out, "keep STOne");
    }

    #[test]
    fn overlapping_matches_use_the_leftmost_start() {
        let mut matcher = matcher(&["bc", "abcd", "abc"]);
        let mut out = String::new();
        assert!(!matcher.push("prefix a", &mut out));
        assert!(matcher.push("bcd", &mut out));
        assert_eq!(matcher.matched_stop(), Some("abcd"));
        assert_eq!(out, "prefix ");
    }

    #[test]
    fn bulk_search_keeps_the_unicode_suffix_and_uses_the_longest_complete_match() {
        let mut matcher = matcher(&["🦀★", "🦀★!", "★!"]);
        let prefix = "a".repeat(1024);
        let mut out = String::new();
        assert!(!matcher.push(&format!("{prefix}🦀"), &mut out));
        assert_eq!(out, prefix);
        let mut snapshot = matcher.clone();
        assert!(matcher.push("★!", &mut out));
        assert_eq!(matcher.matched_stop(), Some("🦀★!"));
        snapshot.flush(&mut out);
        assert!(snapshot.push(&format!("{prefix}🦀★!"), &mut out));
        assert_eq!(snapshot.matched_stop(), Some("🦀★!"));
        assert_eq!(out, format!("{prefix}🦀{prefix}"));
    }

    #[test]
    fn overlapping_prefix_falls_back_without_losing_retained_text() {
        let mut matcher = matcher(&["abababx", "ababy"]);
        let mut out = String::new();
        for part in ["abab", "ab", "aba", "b"] {
            assert!(!matcher.push(part, &mut out));
        }
        assert_eq!(out, "abab");
        assert!(matcher.push("y!", &mut out));
        assert_eq!(matcher.matched_stop(), Some("ababy"));
        assert_eq!(out, "ababab");
    }

    #[test]
    fn unicode_suffixes_survive_only_within_one_content_segment() {
        let mut matcher = matcher(&["€5", "🦀★"]);
        let mut out = String::new();
        assert!(!matcher.push("€", &mut out));
        assert!(out.is_empty());
        matcher.flush(&mut out);
        assert!(!matcher.push("5🦀", &mut out));
        assert_eq!(out, "€5");
        assert!(matcher.push("★tail", &mut out));
        assert_eq!(out, "€5");
    }

    #[test]
    fn non_matches_and_empty_configuration_preserve_input() {
        for stops in [&["", "abc", "€5"][..], &[""][..], &[][..]] {
            let mut matcher = matcher(stops);
            let parts = ["€", "paid a", "b", "🦀", "€"];
            let mut out = String::new();
            for part in parts {
                assert!(!matcher.push(part, &mut out));
            }
            matcher.flush(&mut out);
            assert_eq!(out, parts.concat());
        }
    }
}
