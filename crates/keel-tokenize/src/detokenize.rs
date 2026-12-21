use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use tokenizers::Model;

use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenRole {
    Text,
    /// The token decodes to its full UTF-8 control spelling.
    Control,
    Hidden,
}

/// Invert one GPT-2 ByteLevel character. Unknown characters have no byte mapping.
pub fn byte_level_value(ch: char) -> Option<u8> {
    const ALPHABET: [Option<u8>; 324] = {
        let mut table = [None; 324];
        let mut byte = 0usize;
        let mut extra = 256;
        while byte < 256 {
            let index = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte
            } else {
                extra += 1;
                extra - 1
            };
            table[index] = Some(byte as u8);
            byte += 1;
        }
        table
    };
    ALPHABET.get(ch as usize).copied().flatten()
}

pub(crate) struct ByteTable {
    dense: Vec<Option<Box<[u8]>>>,
    sparse: BTreeMap<u32, Box<[u8]>>,
}

impl ByteTable {
    pub(crate) fn new(tokenizer: &tokenizers::Tokenizer) -> Result<Self> {
        let bytes = |spelling: String| {
            let mapped: Option<Vec<u8>> = spelling.chars().map(byte_level_value).collect();
            mapped
                .unwrap_or_else(|| spelling.into_bytes())
                .into_boxed_slice()
        };
        let model = tokenizer.get_model();
        let vocab_size = model.get_vocab_size();
        let vocab = model.get_vocab();
        let added = tokenizer.get_added_tokens_decoder();
        // A sparse vocabulary can use the full u32 ID space with very few entries.
        let len = vocab_size
            .checked_add(added.len())
            .ok_or_else(|| Error::Spec("ByteLevel vocabulary exceeds address space".into()))?;
        let mut dense = Vec::new();
        dense
            .try_reserve_exact(len)
            .map_err(|_| Error::Spec("cannot allocate ByteLevel vocabulary".into()))?;
        dense.resize_with(len, || None);
        let mut sparse = BTreeMap::new();
        let mut insert = |id: u32, spelling| {
            if let Some(slot) = dense.get_mut(id as usize) {
                *slot = Some(bytes(spelling));
            } else {
                sparse.insert(id, bytes(spelling));
            }
        };
        let extra = vocab.into_values().filter(|&id| id as usize >= vocab_size);
        for id in (0..vocab_size).map(|id| id as u32).chain(extra) {
            if let Some(spelling) = model.id_to_token(id) {
                insert(id, spelling);
            }
        }
        let added_vocab = tokenizer.get_added_vocabulary();
        for id in added.into_keys() {
            if let Some(spelling) = added_vocab.simple_id_to_token(id) {
                insert(id, spelling);
            }
        }
        Ok(Self { dense, sparse })
    }

    fn get(&self, id: u32) -> Option<&[u8]> {
        match self.dense.get(id as usize) {
            Some(slot) => slot.as_deref(),
            None => self.sparse.get(&id).map(AsRef::as_ref),
        }
    }

    fn entries(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.dense
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| Some((id as u32, slot.as_deref()?)))
            .chain(self.sparse.iter().map(|(&id, bytes)| (id, bytes.as_ref())))
    }
}

/// The identity binds every decodable ID to its bytes and role.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DetokenizerState {
    identity: [u8; 32],
    pending: Vec<u8>,
    text: String,
}

#[derive(Clone)]
pub struct Detokenizer {
    bytes: Arc<ByteTable>,
    identity: Arc<OnceLock<[u8; 32]>>,
    role: Arc<dyn Fn(u32) -> TokenRole + Send + Sync>,
    pending: Vec<u8>,
    text: String,
}

impl Detokenizer {
    pub(crate) fn new(
        bytes: Arc<ByteTable>,
        role: impl Fn(u32) -> TokenRole + Send + Sync + 'static,
    ) -> Self {
        Self {
            bytes,
            role: Arc::new(role),
            identity: Arc::default(),
            pending: Vec::new(),
            text: String::new(),
        }
    }

    fn identity(&self) -> [u8; 32] {
        *self.identity.get_or_init(|| self.compute_identity())
    }

    fn compute_identity(&self) -> [u8; 32] {
        let mut hash = blake3::Hasher::new();
        hash.update(b"keel.byte-level.v1");
        for (id, bytes) in self.bytes.entries() {
            hash.update(&(id as u64).to_le_bytes());
            hash.update(&[match (self.role)(id) {
                TokenRole::Text => 1,
                TokenRole::Control => 2,
                TokenRole::Hidden => 3,
            }]);
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
        *hash.finalize().as_bytes()
    }

    pub fn export_portable(&self) -> DetokenizerState {
        DetokenizerState {
            identity: self.identity(),
            pending: self.pending.clone(),
            text: self.text.clone(),
        }
    }

    pub fn import_portable(&mut self, state: DetokenizerState) -> Result<()> {
        if state.identity != self.identity()
            || state.pending.len() > 3
            || (!state.pending.is_empty()
                && !std::str::from_utf8(&state.pending)
                    .is_err_and(|e| e.valid_up_to() == 0 && e.error_len().is_none()))
        {
            return Err(Error::Spec("incompatible detokenizer state".into()));
        }
        self.pending = state.pending;
        self.text = state.text;
        Ok(())
    }

    pub fn role(&self, id: u32) -> TokenRole {
        if self.bytes.get(id).is_some() {
            (self.role)(id)
        } else {
            TokenRole::Hidden
        }
    }

    /// Raw vocabulary bytes of `id`, if present in the tokenizer's byte table.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id)
    }

    /// Emit all complete characters and retain at most three unfinished UTF-8 bytes.
    pub fn push(&mut self, id: u32) -> &str {
        self.text.clear();
        if let Some(bytes) = self.bytes.get(id)
            && (self.role)(id) != TokenRole::Hidden
        {
            self.pending.extend_from_slice(bytes);
            let mut remaining = self.pending.as_slice();
            while !remaining.is_empty() {
                match std::str::from_utf8(remaining) {
                    Ok(text) => {
                        self.text.push_str(text);
                        remaining = &[];
                    }
                    Err(error) => {
                        let (valid, rest) = remaining.split_at(error.valid_up_to());
                        self.text.push_str(std::str::from_utf8(valid).unwrap());
                        if let Some(len) = error.error_len() {
                            self.text.push(char::REPLACEMENT_CHARACTER);
                            remaining = &rest[len..];
                        } else {
                            remaining = rest;
                            break;
                        }
                    }
                }
            }
            let consumed = self.pending.len() - remaining.len();
            self.pending.drain(..consumed);
        }
        &self.text
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        self.pending.clear();
        char::REPLACEMENT_CHARACTER.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table_from(dense: Vec<Option<Box<[u8]>>>) -> ByteTable {
        ByteTable {
            dense,
            sparse: BTreeMap::new(),
        }
    }

    #[test]
    fn portable_identity_scans_once_per_role_mapping_and_matches_v1() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut table = table_from(vec![Some(Box::from(&b"x"[..])); 129_280]);
        table.dense[1] = None;
        table.sparse.insert(129_281, Box::from(&b"xyz"[..]));
        let table = Arc::new(table);
        let visits = Arc::new(AtomicUsize::new(0));
        let counter = visits.clone();
        let template = Detokenizer::new(table.clone(), move |id| {
            counter.fetch_add(1, Ordering::Relaxed);
            match id % 3 {
                0 => TokenRole::Text,
                1 => TokenRole::Control,
                _ => TokenRole::Hidden,
            }
        });
        let mut reference = blake3::Hasher::new();
        reference.update(b"keel.byte-level.v1");
        for id in 0..=129_281u32 {
            let Some(bytes) = table.get(id) else { continue };
            reference.update(&u64::from(id).to_le_bytes());
            reference.update(&[(id % 3 + 1) as u8]);
            reference.update(&(bytes.len() as u64).to_le_bytes());
            reference.update(bytes);
        }
        let expected = *reference.finalize().as_bytes();
        let mut receiver = template.clone();
        for _ in 0..64 {
            let state = template.clone().export_portable();
            assert_eq!(state.identity, expected);
            receiver.import_portable(state).unwrap();
        }
        assert_eq!(visits.load(Ordering::Relaxed), 129_280);
    }

    #[test]
    fn sparse_ids_do_not_size_the_byte_table() {
        let json = serde_json::json!({
            "version": "1.0",
            "model": {"type":"WordLevel","unk_token":"<unk>","vocab":{"<unk>":0,"x":u32::MAX}},
            "decoder": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}
        });
        let tokenizer = crate::Tokenizer::from_json(&json.to_string()).unwrap();
        let mut decoder = tokenizer.detokenizer(|_| TokenRole::Text).unwrap();
        assert_eq!(decoder.bytes.dense.len(), 2);
        assert_eq!(decoder.push(u32::MAX), "x");
        assert_eq!(decoder.role(1), TokenRole::Hidden);
    }

    #[test]
    fn portable_utf8_requires_the_same_byte_and_role_mapping() {
        let table = Arc::new(table_from(vec![
            Some(b"a\xe2".as_slice().into()),
            Some(b"\x82\xac".as_slice().into()),
        ]));
        let mut source = Detokenizer::new(table.clone(), |_| TokenRole::Text);
        assert_eq!(source.push(0), "a");
        let saved = source.export_portable();
        let mut wrong = Detokenizer::new(table.clone(), |_| TokenRole::Control);
        assert!(wrong.import_portable(saved.clone()).is_err());
        let mut target = Detokenizer::new(table, |_| TokenRole::Text);
        target.import_portable(saved).unwrap();
        assert_eq!(target.push(1), "€");
    }

    #[test]
    fn uses_normalized_added_spelling() {
        let json = serde_json::json!({
            "version": "1.0",
            "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": {"<unk>": 0, "ABC": 1}},
            "normalizer": {"type": "Lowercase"},
            "added_tokens": [
                {"id": 1, "content": "ABC", "special": false, "normalized": true,
                 "single_word": false, "lstrip": false, "rstrip": false}
            ],
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        });
        let tokenizer = crate::Tokenizer::from_json(&json.to_string()).unwrap();
        let mut decoder = tokenizer.detokenizer(|_| TokenRole::Text).unwrap();
        let expected = tokenizer.decode(&[1]).unwrap();
        fn require_owned<T: Send + 'static>(_: &T) {}
        require_owned(&decoder);
        drop(tokenizer);
        assert_eq!(expected, "abc");
        assert_eq!(decoder.push(1), expected);
    }

    #[test]
    fn cloning_retains_an_independent_partial_utf8_character() {
        let table = Arc::new(table_from(
            [b"prefix\xe2".as_slice(), b"\x82", b"\xac", b"!"]
                .map(|bytes| Some(bytes.into()))
                .into(),
        ));
        let mut original = Detokenizer::new(table, |_| TokenRole::Text);
        assert_eq!(original.push(0), "prefix");
        let mut snapshot = original.clone();

        let first = original.push(1).to_owned();
        let second = original.push(2).to_owned();
        let third = original.push(3).to_owned();
        assert_eq!((&*first, &*second, &*third), ("", "€", "!"));
        assert!(original.finish().is_empty());

        assert_eq!(snapshot.push(1), first);
        assert_eq!(snapshot.push(2), second);
        assert_eq!(snapshot.push(3), third);
        assert!(snapshot.finish().is_empty());
    }

    #[test]
    fn byte_splits_match_utf8_lossy_with_hidden_and_control_roles() {
        let symbols = [b"\xe2", b"\x82", b"\xac", b"\xff", b"\x80", b"\xf0"];
        let mut bytes: Vec<_> = symbols
            .iter()
            .map(|bytes| Some(Box::<[u8]>::from(bytes.as_slice())))
            .collect();
        bytes.push(Some(b"</think>".as_slice().into()));
        bytes.push(None);
        let table = Arc::new(table_from(bytes));
        let roles = |id| match id {
            3 => TokenRole::Hidden,
            6 => TokenRole::Control,
            _ => TokenRole::Text,
        };
        let mut decoder = Detokenizer::new(table.clone(), roles);
        assert_eq!(decoder.push(0), "");
        assert_eq!(decoder.push(3), "");
        assert_eq!(decoder.push(1), "");
        assert_eq!(decoder.push(2), "€");
        assert_eq!(decoder.push(5), "");
        assert_eq!(decoder.push(6), "�</think>");
        assert_eq!(decoder.push(0), "");
        assert_eq!(decoder.finish(), "�");
        assert_eq!(decoder.finish(), "");

        let mut state = 7u32;
        for count in 0..100 {
            let mut expected_bytes = Vec::new();
            let mut actual = String::new();
            for _ in 0..count {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let id = (state >> 16) % 9;
                if roles(id) != TokenRole::Hidden
                    && let Some(bytes) = table.get(id)
                {
                    expected_bytes.extend_from_slice(bytes);
                }
                actual.push_str(decoder.push(id));
            }
            actual.push_str(&decoder.finish());
            assert_eq!(actual, String::from_utf8_lossy(&expected_bytes));
        }
    }
}
