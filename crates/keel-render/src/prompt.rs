use std::fmt::{self, Write};

use aho_corasick::{AhoCorasick, BuildError, MatchKind};

use crate::{
    ChunkClass, Cut, MediaSlot, Rendered,
    pyjson::{self, PyJson, PyValue},
};

pub struct LiteralSet {
    matcher: AhoCorasick,
    media: String,
}

impl LiteralSet {
    pub fn new<'a>(
        spellings: impl IntoIterator<Item = &'a str>,
        media_spelling: impl Into<String>,
    ) -> Result<Self, BuildError> {
        let matcher = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(spellings.into_iter().filter(|s| !s.is_empty()))?;
        Ok(Self {
            matcher,
            media: media_spelling.into(),
        })
    }
}

pub struct PromptBuilder<'a> {
    literals: &'a LiteralSet,
    rendered: Rendered,
    text_start: Option<usize>,
}

impl<'a> PromptBuilder<'a> {
    pub fn new(literals: &'a LiteralSet) -> Self {
        Self::with_capacity(literals, 0)
    }

    pub fn with_capacity(literals: &'a LiteralSet, capacity: usize) -> Self {
        Self {
            literals,
            text_start: None,
            rendered: Rendered {
                text: String::with_capacity(capacity),
                ..Rendered::default()
            },
        }
    }

    pub fn markup(&mut self, value: &str) {
        if !value.is_empty() {
            self.flush_text();
            self.rendered.text.push_str(value);
        }
    }

    pub fn text(&mut self, value: &str) {
        self.text_start.get_or_insert(self.rendered.text.len());
        self.rendered.text.push_str(value);
    }

    // A control spelling can span consecutive client fragments, even across a cut.
    fn flush_text(&mut self) {
        let Some(offset) = self.text_start.take() else {
            return;
        };
        let value = &self.rendered.text[offset..];
        self.rendered.literals.extend(
            self.literals
                .matcher
                .find_iter(value)
                .map(|m| offset + m.start()..offset + m.end()),
        );
    }

    pub fn media(&mut self, item: usize) {
        self.rendered.media.push(MediaSlot {
            offset: self.len(),
            len: self.literals.media.len(),
            item,
        });
        self.markup(&self.literals.media);
    }

    pub fn cut(&mut self, class: ChunkClass) {
        let offset = self.len();
        if let Some(previous) = self.rendered.cuts.last_mut()
            && previous.offset == offset
        {
            previous.class = class;
        } else {
            self.rendered.cuts.push(Cut { offset, class });
        }
    }

    /// Temporarily switch the literal matcher used for client text and JSON
    /// strings, flushing any buffered text at both scope boundaries so spans
    /// from different policies cannot merge.
    pub fn with_literals(&mut self, literals: &'a LiteralSet, f: impl FnOnce(&mut Self)) {
        self.flush_text();
        let previous = std::mem::replace(&mut self.literals, literals);
        f(self);
        self.flush_text();
        self.literals = previous;
    }

    pub fn json(&mut self, value: &PyValue, style: &PyJson) {
        pyjson::write(value, style, self);
    }

    pub fn len(&self) -> usize {
        self.rendered.text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rendered.text.is_empty()
    }

    pub fn ends_with(&self, suffix: &str) -> bool {
        self.rendered.text.ends_with(suffix)
    }

    /// Round the byte limit down to a UTF-8 boundary and discard incomplete metadata.
    pub fn truncate_to(&mut self, len: usize) {
        if len >= self.len() {
            return;
        }
        let len = self.rendered.text.floor_char_boundary(len);
        self.rendered.text.truncate(len);
        self.text_start = self.text_start.filter(|&start| start < len);
        self.rendered.literals.retain(|span| span.end <= len);
        self.rendered
            .media
            .retain(|slot| slot.offset + slot.len <= len);
        self.rendered.cuts.retain(|cut| cut.offset < len);
    }

    pub fn finish(mut self) -> Rendered {
        self.flush_text();
        let mut spans = self.rendered.literals.iter().peekable();
        self.rendered.cuts.retain(|cut| {
            let offset = cut.offset;
            while spans.peek().is_some_and(|span| span.end <= offset) {
                spans.next();
            }
            offset < self.rendered.text.len()
                && !spans
                    .peek()
                    .is_some_and(|span| span.start < offset && offset < span.end)
        });
        self.rendered
    }
}

impl Write for PromptBuilder<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.markup(s);
        Ok(())
    }
}

impl pyjson::Sink for PromptBuilder<'_> {
    fn string_content(&mut self, value: &str) {
        self.text(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_limit_inside_a_character_removes_incomplete_metadata() {
        let literals = LiteralSet::new(["中"], "📷").unwrap();
        let mut p = PromptBuilder::new(&literals);
        p.text("中");
        p.media(0);
        p.truncate_to(5);
        let r = p.finish();
        assert_eq!(r.text, "中");
        assert_eq!(r.literals, [0..3]);
        assert!(r.media.is_empty());
    }

    #[test]
    fn client_fragments_share_literal_matching_but_markup_is_separate() {
        let literals = LiteralSet::new(["<x", "<x>"], "<pic>").unwrap();
        let mut p = PromptBuilder::new(&literals);
        p.text("<x");
        p.cut(ChunkClass::Shared);
        p.text(">");
        p.markup("<x>");
        p.text("<x>");
        p.truncate_to(8);
        let r = p.finish();
        assert_eq!(r.literals, [0..3, 6..8]);
        assert!(r.cuts.is_empty());
    }

    #[test]
    fn leftmost_longest_with_edit_and_media() {
        let literals = LiteralSet::new(["<€", "<€>", "<pic>"], "<pic>").unwrap();
        let mut p = PromptBuilder::new(&literals);
        p.markup("<€>");
        p.cut(ChunkClass::Shared);
        p.cut(ChunkClass::Session);
        p.text("x<€><€");
        p.media(7);
        let keep = p.len();
        p.cut(ChunkClass::Volatile);
        p.text("<pic>");
        p.media(9);
        p.truncate_to(keep + 1);
        let r = p.finish();
        assert_eq!(r.text, "<€>x<€><€<pic><");
        assert_eq!(r.literals, [6..11, 11..15]);
        assert_eq!(
            r.media,
            [MediaSlot {
                offset: 15,
                len: 5,
                item: 7
            }]
        );
        assert_eq!(
            r.cuts,
            [
                Cut {
                    offset: 5,
                    class: ChunkClass::Session
                },
                Cut {
                    offset: keep,
                    class: ChunkClass::Volatile
                }
            ]
        );
    }

    #[test]
    fn with_literals_switches_policy_for_text_and_json_without_merging_boundaries() {
        let strict = LiteralSet::new(["<g>", "<x>"], "<pic>").unwrap();
        let relaxed = LiteralSet::new(["<x>"], "<pic>").unwrap();
        let mut p = PromptBuilder::new(&strict);
        p.text("<g><x>");
        p.with_literals(&relaxed, |p| {
            p.text("<g><x>");
            p.json(
                &crate::pyjson::loads(r#"{"<g>": "<x><g>"}"#).unwrap(),
                &PyJson::DEFAULT,
            );
        });
        p.text("<g>");
        let r = p.finish();
        let spans: Vec<&str> = r
            .literals
            .iter()
            .map(|span| &r.text[span.clone()])
            .collect();
        assert_eq!(spans, ["<g>", "<x>", "<x>", "<x>", "<g>"]);
    }
}
