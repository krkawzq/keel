//! Two-pass added-token extraction, with literal and media ranges isolated
//! before either pass.

use std::{collections::HashSet, ops::Range};

use aho_corasick::{AhoCorasick, MatchKind};
use tokenizers::normalizer::Range as Offsets;
use tokenizers::{NormalizedString, Normalizer, NormalizerWrapper, Tokenizer};

use crate::{Error, Profile, Rendered, Result, cuts};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceKind {
    Text,
    Special(u32),
    Literal,
    /// Index into `Rendered::media`.
    Media(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub kind: PieceKind,
    pub range: Range<usize>,
}

pub struct Scan {
    pieces: Vec<Piece>,
    soft_cuts: bool,
    open_lookahead: usize,
}

impl Scan {
    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// Check an offset in the prompt text used to build this scan.
    pub fn is_safe_boundary(&self, text: &str, offset: usize) -> bool {
        if offset == 0 || offset == text.len() {
            return true;
        }
        let next = self.pieces.partition_point(|p| p.range.end <= offset);
        self.pieces.get(next).is_some_and(|p| {
            p.range.start == offset
                || (self.soft_cuts && p.kind == PieceKind::Text && cuts::is_cut(text, offset))
        })
    }

    pub(crate) fn overlapping(&self, range: Range<usize>) -> &[Piece] {
        let first = self.pieces.partition_point(|p| p.range.end <= range.start);
        let count = self.pieces[first..].partition_point(|p| p.range.start < range.end);
        &self.pieces[first..first + count]
    }

    /// Find safe splits spaced at least `target` bytes apart.
    pub fn splits(&self, text: &str, range: Range<usize>, target: usize) -> Vec<usize> {
        self.split_boundaries(text, range, target, true)
    }

    /// Use only soft cuts with enough following text to settle token matching.
    pub(crate) fn open_splits(
        &self,
        text: &str,
        mut range: Range<usize>,
        target: usize,
    ) -> Vec<usize> {
        if !self.soft_cuts {
            return Vec::new();
        }
        range.end = range
            .end
            .saturating_sub(self.open_lookahead.saturating_sub(1));
        self.split_boundaries(text, range, target, false)
    }

    fn split_boundaries(
        &self,
        text: &str,
        range: Range<usize>,
        target: usize,
        hard_boundaries: bool,
    ) -> Vec<usize> {
        let target = target.max(1);
        let mut cuts = Vec::new();
        let mut next = range.start.saturating_add(target);
        if next >= range.end {
            return cuts;
        }
        for piece in self.overlapping(range.clone()) {
            let end = piece.range.end.min(range.end);
            if self.soft_cuts && piece.kind == PieceKind::Text {
                // An isolated piece may have no admissible boundary in an open tail.
                next = next.max(piece.range.start);
                while next < end {
                    if cuts::is_cut(text, next) {
                        cuts.push(next);
                        next = next.saturating_add(target);
                    } else {
                        next += 1;
                    }
                }
            }
            if next <= end && end < range.end && (hard_boundaries || cuts::is_cut(text, end)) {
                cuts.push(end);
                next = end.saturating_add(target);
            }
        }
        cuts
    }
}

struct Patterns {
    automaton: AhoCorasick,
    ids: Vec<u32>,
}

impl Patterns {
    fn build(mut pairs: Vec<(String, u32)>) -> Result<Option<Self>> {
        pairs.sort_unstable_by_key(|(_, id)| *id);
        let mut seen = HashSet::new();
        pairs.retain(|(pattern, _)| seen.insert(pattern.clone()));
        if pairs.is_empty() {
            return Ok(None);
        }
        let automaton = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(pairs.iter().map(|(pattern, _)| pattern))
            .map_err(|e| Error::Tokenizer(e.to_string()))?;
        Ok(Some(Self {
            automaton,
            ids: pairs.into_iter().map(|(_, id)| id).collect(),
        }))
    }
}

pub(crate) struct Matcher {
    raw: Option<Patterns>,
    normalized: Option<Patterns>,
    normalizer: Option<NormalizerWrapper>,
    open_lookahead: usize,
}

impl Matcher {
    pub(crate) fn new(tokenizer: &Tokenizer, profile: &Profile) -> Result<Self> {
        if !profile.eligible() {
            return Ok(Self {
                raw: None,
                normalized: None,
                normalizer: None,
                open_lookahead: 0,
            });
        }
        let normalizer = tokenizer
            .get_normalizer()
            .filter(|_| !profile.identity_normalizer)
            .cloned();
        let mut raw = Vec::new();
        let mut normalized = Vec::new();
        for (id, token) in tokenizer.get_added_tokens_decoder() {
            if token.normalized {
                let pattern = match &normalizer {
                    Some(normalizer) => {
                        let mut spelling = NormalizedString::from(token.content.as_str());
                        normalizer.normalize(&mut spelling)?;
                        spelling.get().to_owned()
                    }
                    None => token.content,
                };
                normalized.push((pattern, id));
            } else {
                raw.push((token.content, id));
            }
        }
        let raw = Patterns::build(raw)?;
        let normalized = Patterns::build(normalized)?;
        let longest = |patterns: Option<&Patterns>| {
            patterns.map_or(0, |patterns| patterns.automaton.max_pattern_len())
        };
        let raw_bytes = longest(raw.as_ref());
        let normalized_bytes = longest(normalized.as_ref());
        // Protected spellings can affect the raw pass, which can in turn affect
        // normalized matches. Leave enough following bytes for all three passes.
        let open_lookahead = raw_bytes + normalized_bytes + raw_bytes.max(normalized_bytes);
        Ok(Self {
            raw,
            normalized,
            normalizer,
            open_lookahead,
        })
    }

    pub(crate) fn scan(&self, rendered: &Rendered, profile: &Profile) -> Result<Scan> {
        let text = &rendered.text;
        let mut pieces = Vec::new();
        let mut literals = rendered.literals.iter().peekable();
        let mut media = rendered.media.iter().enumerate().peekable();
        let mut cursor = 0;
        while literals.peek().is_some() || media.peek().is_some() {
            let (kind, range) = if literals.peek().is_some_and(|literal| {
                media
                    .peek()
                    .is_none_or(|(_, slot)| literal.start <= slot.offset)
            }) {
                (PieceKind::Literal, literals.next().unwrap().clone())
            } else {
                let (index, slot) = media.next().unwrap();
                (
                    PieceKind::Media(index),
                    slot.offset..slot.offset.saturating_add(slot.len),
                )
            };
            if range.start < cursor
                || range.is_empty()
                || !text.is_char_boundary(range.start)
                || !text.is_char_boundary(range.end)
            {
                return Err(Error::Range(format!("invalid {kind:?} at {range:?}")));
            }
            self.scan_regular(text, cursor..range.start, &mut pieces)?;
            cursor = range.end;
            pieces.push(Piece { kind, range });
        }
        self.scan_regular(text, cursor..text.len(), &mut pieces)?;
        Ok(Scan {
            pieces,
            soft_cuts: profile.soft_cuts,
            open_lookahead: self.open_lookahead,
        })
    }

    fn scan_regular(&self, text: &str, range: Range<usize>, out: &mut Vec<Piece>) -> Result<()> {
        let Some(raw) = &self.raw else {
            return self.scan_normalized(text, range, out);
        };
        let mut cursor = range.start;
        for found in raw.automaton.find_iter(&text[range.clone()]) {
            let start = range.start + found.start();
            let end = range.start + found.end();
            self.scan_normalized(text, cursor..start, out)?;
            out.push(Piece {
                kind: PieceKind::Special(raw.ids[found.pattern().as_usize()]),
                range: start..end,
            });
            cursor = end;
        }
        self.scan_normalized(text, cursor..range.end, out)
    }

    fn scan_normalized(&self, text: &str, range: Range<usize>, out: &mut Vec<Piece>) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let Some(patterns) = &self.normalized else {
            push_text(out, range);
            return Ok(());
        };
        let gap = &text[range.clone()];
        let mut normalized = None;
        if let Some(normalizer) = &self.normalizer {
            let mut value = NormalizedString::from(gap);
            normalizer.normalize(&mut value)?;
            normalized = Some(value);
        }
        let normalized_gap = normalized.as_ref().map_or(gap, NormalizedString::get);
        let mut cursor = range.start;
        let first = out.len();
        for found in patterns.automaton.find_iter(normalized_gap) {
            let matched = found.start()..found.end();
            let original = if let Some(value) = &normalized {
                let original = value.convert_offsets(Offsets::Normalized(matched.clone()));
                let Some(original) = original.filter(|original| {
                    value.convert_offsets(Offsets::Original(original.clone())) == Some(matched)
                }) else {
                    // An added token may match inside an expanded Unicode character.
                    // Keep the normalized gap intact if it cannot be sliced in the input.
                    out.truncate(first);
                    push_text(out, range);
                    return Ok(());
                };
                original
            } else {
                matched
            };
            let (start, end) = (range.start + original.start, range.start + original.end);
            push_text(out, cursor..start);
            out.push(Piece {
                kind: PieceKind::Special(patterns.ids[found.pattern().as_usize()]),
                range: start..end,
            });
            cursor = end;
        }
        push_text(out, cursor..range.end);
        Ok(())
    }
}

fn push_text(out: &mut Vec<Piece>, range: Range<usize>) {
    if !range.is_empty() {
        out.push(Piece {
            kind: PieceKind::Text,
            range,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_splits_skip_soft_cuts_inside_isolated_pieces() {
        let text = "a\nbc\ndef";
        let scan = Scan {
            pieces: vec![
                Piece {
                    kind: PieceKind::Literal,
                    range: 0..4,
                },
                Piece {
                    kind: PieceKind::Text,
                    range: 4..text.len(),
                },
            ],
            soft_cuts: true,
            open_lookahead: 0,
        };
        assert_eq!(scan.open_splits(text, 0..text.len(), 2), vec![5]);
    }
}
