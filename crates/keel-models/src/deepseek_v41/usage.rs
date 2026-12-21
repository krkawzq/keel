//! Usage accounting over generated tokens and decoded reasoning text.

use super::tokens::{Controls, END_THINK, EOS, THINK};

pub fn output_token_count(tokens: &[u32], controls: Controls) -> usize {
    tokens.len() - usize::from(tokens.last() == Some(&controls.eos))
}

pub fn reasoning_token_count<E>(
    text: &str,
    starts_in_reasoning: bool,
    encode_count: impl FnOnce(&str) -> Result<usize, E>,
) -> Result<usize, E> {
    let mut reasoning = String::new();
    let mut active = starts_in_reasoning;
    let mut text = text;
    loop {
        let marker = [THINK, END_THINK, "<｜DSML｜", EOS]
            .iter()
            .filter_map(|&marker| text.find(marker).map(|offset| (offset, marker)))
            .min_by_key(|&(offset, _)| offset);
        let Some((offset, marker)) = marker else {
            if active {
                reasoning.push_str(text);
            }
            break;
        };
        if active {
            reasoning.push_str(&text[..offset]);
        }
        if matches!(marker, "<｜DSML｜" | EOS) {
            break;
        }
        active = marker == THINK;
        text = &text[offset + marker.len()..];
    }
    encode_count(&reasoning)
}
