//! Soft cut points inside plain text, for profiles with [`crate::Profile::soft_cuts`].
//!
//! Two kinds of positions are pre-token boundaries in every stage of those
//! profiles regardless of the surrounding text:
//! - right after a `\r` or `\n` that is followed by a non-whitespace character
//!   (pre-tokens holding a line break end at the first non-whitespace);
//! - right after the last character of a run of numerals (`\p{N}`), whose
//!   pre-tokens are numeral groups counted from the start of the run.

/// Characters treated as whitespace after a line break: Unicode `White_Space`
/// plus the ASCII separators U+001C..U+001F, which some definitions include.
/// Erring towards whitespace only drops cuts.
fn spacing(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Whether byte offset `q` is a soft cut in a text piece.
pub fn is_cut(text: &str, q: usize) -> bool {
    if q == 0 || q >= text.len() {
        return false;
    }
    let prev = text.as_bytes()[q - 1];
    if !matches!(prev, b'\n' | b'\r' | b'0'..=b'9') {
        return false;
    }
    // The preceding ASCII byte ensures q is a character boundary.
    let next = text[q..].chars().next().unwrap();
    match prev {
        b'\n' | b'\r' => !spacing(next),
        b'0'..=b'9' => !next.is_numeric(),
        _ => false,
    }
}

/// Soft cut positions in `start..end`, at least `target` bytes apart (so the
/// pieces between them are roughly `target` bytes long), avoiding `avoid`:
/// sorted, disjoint byte ranges that must stay whole (added-token matches).
pub fn soft_cuts(
    text: &str,
    start: usize,
    end: usize,
    target: usize,
    avoid: &[(usize, usize)],
) -> Vec<usize> {
    let end = end.min(text.len());
    let bytes = text.as_bytes();
    let target = target.max(1);
    let mut cuts = Vec::new();
    let mut avoid = avoid.iter().peekable();
    let mut q = start.saturating_add(target);
    while q < end {
        let prev = bytes[q - 1];
        if matches!(prev, b'\n' | b'\r' | b'0'..=b'9') && is_cut(text, q) {
            while avoid.peek().is_some_and(|&&(_, e)| e <= q) {
                avoid.next();
            }
            if avoid.peek().is_none_or(|&&(s, _)| s >= q) {
                cuts.push(q);
                q = q.saturating_add(target);
                continue;
            }
        }
        q += 1;
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::soft_cuts;

    #[test]
    fn cuts_after_line_breaks_before_non_space() {
        let text = "aaaa\nbbbb\n cccc\r\ndddd\n\neeee";
        assert_eq!(soft_cuts(text, 0, text.len(), 1, &[]), vec![5, 17, 23]);
    }

    #[test]
    fn cuts_after_numeral_runs_only() {
        let text = "ab12,345x7²y";
        // After "12" and "345"; "7" is followed by another numeral.
        assert_eq!(soft_cuts(text, 0, text.len(), 1, &[]), vec![4, 8]);
    }

    #[test]
    fn oversize_ranges_stop_at_the_utf8_text_end() {
        assert_eq!(soft_cuts("雪1雨", 0, usize::MAX, 1, &[]), vec![4]);
        assert!(soft_cuts("雪", usize::MAX, usize::MAX, 1, &[]).is_empty());
    }

    #[test]
    fn respects_spacing_bounds_and_protected_ranges() {
        let text = "x\n".repeat(100);
        let cuts = soft_cuts(&text, 10, 150, 20, &[]);
        assert!(cuts.iter().all(|&c| c > 10 && c < 150));
        assert!(cuts.windows(2).all(|w| w[1] - w[0] >= 20));
        assert!(soft_cuts(&text, 0, 10, 20, &[]).is_empty());
        let all = soft_cuts(&text, 0, text.len(), 1, &[(3, 9)]);
        assert!(all.iter().all(|&c| !(3 < c && c < 9)));
        assert!(all.contains(&10));
    }
}
