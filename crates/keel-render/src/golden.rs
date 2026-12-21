//! Comparison helpers for synthetic render fixtures.

use std::{fs::File, io::BufReader, ops::Range, path::Path};

use serde::Deserialize;
use serde_json::value::RawValue;

use crate::Rendered;

#[derive(Deserialize)]
pub struct Case {
    pub name: String,
    pub request: Box<RawValue>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum Expected {
    Rendered {
        text: String,
        ids: Vec<u32>,
        image_order: Vec<usize>,
        #[serde(default)]
        image_tokens: Vec<u32>,
        #[serde(default)]
        literal_spans: Vec<[usize; 2]>,
    },
    Error {
        error: String,
    },
}

pub fn load<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, Box<dyn std::error::Error>> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

pub fn byte_spans(text: &str, spans: &[[usize; 2]]) -> Option<Vec<Range<usize>>> {
    let mut offsets = text
        .char_indices()
        .map(|(offset, _)| offset)
        .chain([text.len()])
        .enumerate()
        .peekable();
    let mut offset_at = |index: usize| {
        while offsets
            .peek()
            .is_some_and(|(position, _)| *position < index)
        {
            offsets.next();
        }
        offsets
            .peek()
            .filter(|(position, _)| *position == index)
            .map(|(_, offset)| *offset)
    };
    let mut result = Vec::with_capacity(spans.len());
    for &[start, end] in spans {
        if start >= end {
            return None;
        }
        result.push(offset_at(start)?..offset_at(end)?);
    }
    Some(result)
}

#[derive(Debug, thiserror::Error)]
pub enum Difference {
    #[error("text differs at byte {offset}: actual {actual:?}, expected {expected:?}")]
    Text {
        offset: usize,
        actual: String,
        expected: String,
    },
    #[error("invalid expected literal spans")]
    InvalidSpans,
    #[error("literal spans differ at entry {index}")]
    Literals { index: usize },
    #[error("image order differs at entry {index}")]
    Images { index: usize },
}

pub fn first_difference<T: Eq>(
    actual: impl IntoIterator<Item = T>,
    expected: impl IntoIterator<Item = T>,
) -> Option<usize> {
    let mut actual = actual.into_iter();
    let mut expected = expected.into_iter();
    let mut index = 0;
    loop {
        match (actual.next(), expected.next()) {
            (Some(a), Some(b)) if a == b => index += 1,
            (None, None) => return None,
            _ => return Some(index),
        }
    }
}

pub fn compare(
    actual: &Rendered,
    text: &str,
    literal_spans: &[[usize; 2]],
    image_order: &[usize],
) -> Result<(), Difference> {
    if let Some(offset) = first_difference(actual.text.bytes(), text.bytes()) {
        let context = |text: &str| {
            let lo = offset.saturating_sub(32).min(text.len());
            let hi = offset.saturating_add(32).min(text.len());
            String::from_utf8_lossy(&text.as_bytes()[lo..hi]).into_owned()
        };
        return Err(Difference::Text {
            offset,
            actual: context(&actual.text),
            expected: context(text),
        });
    }
    let expected = byte_spans(text, literal_spans).ok_or(Difference::InvalidSpans)?;
    if let Some(index) = first_difference(&actual.literals, &expected) {
        return Err(Difference::Literals { index });
    }
    if let Some(index) = first_difference(
        actual.media.iter().map(|slot| slot.item),
        image_order.iter().copied(),
    ) {
        return Err(Difference::Images { index });
    }
    Ok(())
}
