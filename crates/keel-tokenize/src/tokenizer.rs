use std::{collections::HashMap, sync::Arc};

use serde_json::Value;
use tokenizers::{AddedToken, Tokenizer as HfTokenizer};

use crate::detokenize::ByteTable;
use crate::scan::Matcher;
use crate::{Detokenizer, Error, Profile, Rendered, Result, Scan, TokenRole};

pub struct Tokenizer {
    regular: HfTokenizer,
    plain: HfTokenizer,
    profile: Profile,
    matcher: Matcher,
    special: HashMap<String, u32>,
    fingerprint: [u8; 16],
    bytes: Option<Arc<ByteTable>>,
}

impl Tokenizer {
    pub fn from_json(json: &str) -> Result<Self> {
        Self::from_json_with_splits(json, &[])
    }

    /// Each entry must be a complete, ordered sequence of isolated regex
    /// splits proven to reset at the boundaries in [`crate::cuts`]. Unmatched
    /// pipelines keep only structural cuts. Matching happens once at load time.
    pub fn from_json_with_splits(json: &str, certified: &[&[&str]]) -> Result<Self> {
        let spec: Value = serde_json::from_str(json).map_err(|e| Error::Spec(e.to_string()))?;
        let mut regular: HfTokenizer = json
            .parse()
            .map_err(|e: tokenizers::Error| Error::Spec(e.to_string()))?;
        regular.with_truncation(None)?;
        regular.with_padding(None);
        regular.set_encode_special_tokens(false);
        let added = regular.get_added_tokens_decoder();
        let profile = Profile::inspect_with_splits(&spec, added.values(), certified);
        let matcher = Matcher::new(&regular, &profile)?;
        let special = added
            .values()
            .filter_map(|token| {
                regular
                    .token_to_id(&token.content)
                    .map(|id| (token.content.clone(), id))
            })
            .collect();
        let mut plain = regular.clone();
        plain.add_special_tokens(
            added
                .values()
                .map(|t| AddedToken::from(t.content.clone(), true).normalized(false)),
        )?;
        plain.set_encode_special_tokens(true);

        let mut hash = blake3::Hasher::new();
        hash.update(crate::IMPL_VERSION.as_bytes());
        hash.update(crate::TOKENIZERS_VERSION.as_bytes());
        hash.update(json.as_bytes());
        let fingerprint = hash.finalize().as_bytes()[..16].try_into().unwrap();
        let bytes = profile
            .byte_level_decoder
            .then(|| ByteTable::new(&regular).map(Arc::new))
            .transpose()?;
        Ok(Self {
            regular,
            plain,
            profile,
            matcher,
            special,
            fingerprint,
            bytes,
        })
    }

    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    pub fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }

    pub fn special_id(&self, spelling: &str) -> Option<u32> {
        self.special.get(spelling).copied()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.regular.encode_fast(text, false)?.get_ids().to_vec())
    }

    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.plain.encode_fast(text, false)?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(self.regular.decode(ids, false)?)
    }

    pub fn scan(&self, rendered: &Rendered) -> Result<Scan> {
        self.matcher.scan(rendered, &self.profile)
    }

    /// The role mapping must be stable. Clone the returned decoder to share
    /// the lazy portable identity across independent requests.
    pub fn detokenizer(
        &self,
        role: impl Fn(u32) -> TokenRole + Send + Sync + 'static,
    ) -> Result<Detokenizer> {
        let bytes = self.bytes.as_ref().ok_or(Error::Decoder)?;
        Ok(Detokenizer::new(bytes.clone(), role))
    }
}
