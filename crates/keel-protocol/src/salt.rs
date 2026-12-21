use std::borrow::Cow;

use twox_hash::XxHash3_128;

use crate::{Json, Request};

/// A source of bytes for deriving a cache salt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaltSource {
    /// The request's `cache_salt` string.
    CacheSalt,
    /// The request's `user` string.
    User,
    /// The request's `safety_identifier` string.
    SafetyIdentifier,
    /// The request's `prompt_cache_key` string.
    PromptCacheKey,
    /// The value under the named key in the request's `metadata` object.
    Metadata(String),
    /// The caller-supplied bytes for the named extra value.
    Extra(String),
}

/// Ordered sources for the independently derived physical and billing salts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaltConfig {
    /// Sources for the physical salt. Defaults to `[SaltSource::CacheSalt]`.
    pub physical: Vec<SaltSource>,
    /// Sources for the billing salt. Defaults to an empty list.
    pub billing: Vec<SaltSource>,
}

impl Default for SaltConfig {
    fn default() -> Self {
        Self {
            physical: vec![SaltSource::CacheSalt],
            billing: Vec::new(),
        }
    }
}

/// Identifiers for the caller to attach to a cache request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaltIds {
    /// Optional tenant bytes to incorporate into the physical page-key salt.
    pub physical: Option<[u8; 16]>,
    /// Optional identifier for billing coverage.
    pub billing: Option<u128>,
}

impl SaltConfig {
    /// Derives both IDs from a normalized request and caller-supplied bytes.
    /// Extra names are matched exactly, using the first occurrence of each name.
    pub fn derive(&self, request: &Request, extra: &[(&str, &[u8])]) -> SaltIds {
        SaltIds {
            physical: derive_id(
                b"keel:request-salt:physical:v1\0",
                &self.physical,
                request,
                extra,
            )
            .map(u128::to_le_bytes),
            billing: derive_id(
                b"keel:request-salt:billing:v1\0",
                &self.billing,
                request,
                extra,
            ),
        }
    }
}

fn derive_id(
    domain: &[u8],
    sources: &[SaltSource],
    request: &Request,
    extra: &[(&str, &[u8])],
) -> Option<u128> {
    if sources.is_empty() {
        return None;
    }

    let mut hasher = XxHash3_128::new();
    hasher.write(domain);
    let mut present = false;
    for source in sources {
        let (tag, name, value) = match source {
            SaltSource::CacheSalt => (0, None, request.cache_salt.as_deref().map(text_bytes)),
            SaltSource::User => (1, None, request.user.as_deref().map(text_bytes)),
            SaltSource::SafetyIdentifier => (
                2,
                None,
                request.safety_identifier.as_deref().map(text_bytes),
            ),
            SaltSource::PromptCacheKey => {
                (3, None, request.prompt_cache_key.as_deref().map(text_bytes))
            }
            SaltSource::Metadata(name) => {
                let value = request.metadata.as_ref().and_then(|data| data.get(name));
                (4, Some(name.as_str()), value.map(metadata_bytes))
            }
            SaltSource::Extra(name) => {
                let value = extra
                    .iter()
                    .find(|(key, _)| *key == name.as_str())
                    .map(|(_, value)| Cow::Borrowed(*value));
                (5, Some(name.as_str()), value)
            }
        };
        hasher.write(&[tag]);
        if let Some(name) = name {
            write_bytes(&mut hasher, name.as_bytes());
        }
        present |= value.is_some();
        hasher.write(&[u8::from(value.is_some())]);
        write_bytes(&mut hasher, value.as_deref().unwrap_or_default());
    }
    present.then(|| hasher.finish_128())
}

fn write_bytes(hasher: &mut XxHash3_128, bytes: &[u8]) {
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

fn text_bytes(text: &str) -> Cow<'_, [u8]> {
    Cow::Borrowed(text.as_bytes())
}

fn metadata_bytes(value: &Json) -> Cow<'_, [u8]> {
    match value {
        Json::String(text) => text_bytes(text),
        value => Cow::Owned(serde_json::to_vec(value).expect("JSON values serialize to JSON")),
    }
}
