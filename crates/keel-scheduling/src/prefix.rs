//! Identical prefix identity for prompt processing, distributed placement and local sealing.
pub use keel_engine_protocol::{CacheKindSchema, CacheStorage, Route, ShardingSpec};
use keel_engine_protocol::{Capabilities, Coverage, KindId, OpenError};
use keel_pages::{PageKey, Salt, chain};
use serde::{Deserialize, Serialize};
use twox_hash::XxHash3_128;

/// A compact content identity. Physical reachability is resolved separately.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CacheDomain {
    pub cache_compat: u128,
    pub page_tokens: u32,
    pub kinds: Vec<(String, Coverage)>,
}

impl CacheDomain {
    pub fn of(caps: &Capabilities) -> Self {
        Self::from_capabilities(caps)
    }

    pub fn from_capabilities(caps: &Capabilities) -> Self {
        Self {
            cache_compat: caps.prefix_tag().unwrap_or(0),
            page_tokens: caps.page_tokens,
            kinds: caps
                .kv_kinds
                .iter()
                .map(|k| (k.name.clone(), k.coverage))
                .collect(),
        }
    }

    pub fn kinds_with(&self, coverage: Coverage) -> impl Iterator<Item = KindId> + '_ {
        self.kinds
            .iter()
            .enumerate()
            .filter(move |(_, (_, c))| *c == coverage)
            .map(|(i, _)| KindId(i as u16))
    }
}

/// Compiled registration metadata. Kinds are dense and masks are disjoint
/// except that reusable snapshots are a subset of request state.
#[derive(Debug, Clone)]
pub struct CacheSchema {
    pub domain: CacheDomain,
    pub kinds: Vec<CacheKindSchema>,
    pub every_page: u64,
    pub boundary: u64,
    pub request: u64,
    pub reusable: u64,
    pub independent: u64,
}

impl CacheSchema {
    pub fn compile(caps: &Capabilities) -> Result<Self, OpenError> {
        caps.validate()?;
        let mut schema = Self {
            domain: CacheDomain::of(caps),
            kinds: caps.cache_schema()?,
            every_page: 0,
            boundary: 0,
            request: 0,
            reusable: 0,
            independent: 0,
        };
        for (kind, spec) in caps.kv_kinds.iter().zip(&schema.kinds) {
            let bit = 1u64 << kind.id.0;
            match kind.coverage {
                Coverage::EveryPage => schema.every_page |= bit,
                Coverage::Boundary => schema.boundary |= bit,
                Coverage::Handoff => schema.request |= bit,
            }
            if spec.reusable {
                schema.reusable |= bit;
            }
            if spec.independent {
                schema.independent |= bit;
            }
        }
        Ok(schema)
    }

    /// Each span region must admit a complete write. Allocation descriptors
    /// limit concurrent objects independently of the actual backing bytes.
    pub fn validate_capacity(&self, slots: &[u32]) -> Result<(), OpenError> {
        if slots.len() != self.kinds.len() {
            return Err(OpenError::Invalid("invalid workspace kind count".into()));
        }
        for (&slots, k) in slots.iter().zip(&self.kinds) {
            if k.storage == CacheStorage::Span {
                let max = k
                    .max_object_bytes
                    .checked_next_multiple_of(k.align)
                    .and_then(|n| n.checked_mul(u64::from(slots)))
                    .ok_or_else(|| OpenError::Invalid("span capacity overflow".into()))?;
                if k.arena_bytes.is_some_and(|bytes| bytes > max) {
                    return Err(OpenError::Invalid(
                        "span arena exceeds descriptor capacity".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// A multimodal span and content digest folded into page prefix keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaInput {
    pub span: (u32, u32),
    pub digest: [u8; 16],
}

const KEY_VERSION: u64 = 1;

/// Prefix key seed for one cache domain and tenant.
#[derive(Debug, Clone, Copy)]
pub struct KeySalt {
    salt: Salt,
    page_tokens: usize,
}

impl KeySalt {
    /// Includes the engine compatibility tag and page size in the tenant salt.
    pub fn new(domain: &CacheDomain, tenant: &[u8]) -> Self {
        let mut bytes = Vec::with_capacity(20 + tenant.len());
        bytes.extend_from_slice(&domain.cache_compat.to_le_bytes());
        bytes.extend_from_slice(&domain.page_tokens.to_le_bytes());
        bytes.extend_from_slice(tenant);
        Self {
            salt: Salt::new(KEY_VERSION, &bytes),
            page_tokens: domain.page_tokens as usize,
        }
    }

    /// Number of tokens per full physical page in this cache domain.
    pub fn page_tokens(&self) -> usize {
        self.page_tokens
    }
}

pub fn media_digest(start: usize, end: usize, media: &[MediaInput]) -> Option<[u8; 16]> {
    let mut matching: Vec<_> = media
        .iter()
        .filter(|m| (m.span.0 as usize) < end && (m.span.1 as usize) > start)
        .collect();
    if matching.is_empty() {
        return None;
    }
    matching.sort_by_key(|m| m.span);
    let mut bytes = Vec::with_capacity(40 * matching.len());
    for m in matching {
        bytes.extend_from_slice(&m.span.0.to_le_bytes());
        bytes.extend_from_slice(&m.span.1.to_le_bytes());
        bytes.extend_from_slice(&m.digest);
    }
    Some(XxHash3_128::oneshot(&bytes).to_le_bytes())
}

/// Replaces the output with the chained keys of all full pages.
pub fn page_keys(salt: &KeySalt, tokens: &[u32], media: &[MediaInput], out: &mut Vec<PageKey>) {
    let t = salt.page_tokens;
    chain(
        salt.salt,
        tokens,
        t,
        &|i| media_digest(i * t, (i + 1) * t, media),
        out,
    );
}

/// Computes the next full-page key from its predecessor and optional media digest.
pub fn next_key(
    prev: Option<PageKey>,
    salt: &KeySalt,
    tokens: &[u32],
    extra: Option<[u8; 16]>,
) -> PageKey {
    match prev {
        Some(prev) => prev.next(tokens, extra.as_ref()),
        None => PageKey::first(salt.salt, tokens, extra.as_ref()),
    }
}

/// Derives consecutive physical page keys from `prompt || consumed_output` starting at
/// 0-based page index `start_page`, given `prev` (the key of page `start_page - 1`, or `None`
/// when `start_page == 0`), up to `(prompt.len() + consumed_output.len()) / page_tokens`.
///
/// Uses the exact same `KeySalt`, `next_key`, and `media_digest` rules as [`page_keys`],
/// including any prompt `media` intersecting the first mixed (straddling prompt+decode) page.
/// Appends derived keys to `out` and returns the last derived key (or `prev` if none).
pub fn extend_page_keys_split(
    salt: &KeySalt,
    mut prev: Option<PageKey>,
    start_page: usize,
    prompt: &[u32],
    consumed_output: &[u32],
    media: &[MediaInput],
    out: &mut Vec<PageKey>,
) -> Option<PageKey> {
    let pt = salt.page_tokens;
    if pt == 0 {
        return prev;
    }
    let total = prompt.len().saturating_add(consumed_output.len());
    let end_page = total / pt;
    if start_page >= end_page {
        return prev;
    }
    out.reserve(end_page - start_page);
    let mut mixed_buf = Vec::new();
    for page_idx in start_page..end_page {
        let start = page_idx * pt;
        let end = start + pt;
        let page_tokens: &[u32] = if end <= prompt.len() {
            &prompt[start..end]
        } else if start >= prompt.len() {
            let out_start = start - prompt.len();
            &consumed_output[out_start..out_start + pt]
        } else {
            mixed_buf.clear();
            mixed_buf.extend_from_slice(&prompt[start..]);
            let need = end - prompt.len();
            mixed_buf.extend_from_slice(&consumed_output[..need]);
            &mixed_buf
        };
        let extra = media_digest(start, end, media);
        let key = next_key(prev, salt, page_tokens, extra);
        out.push(key);
        prev = Some(key);
    }
    prev
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_sealing_matches_prompt_keys_across_image_and_page_boundaries() {
        let domain = CacheDomain {
            cache_compat: 19,
            page_tokens: 4,
            kinds: vec![("kv".into(), Coverage::EveryPage)],
        };
        let tokens: Vec<_> = (0..14).collect();
        let image = MediaInput {
            span: (6, 10),
            digest: [23; 16],
        };
        let media = [image];
        let mut keys = Vec::new();
        let salt = KeySalt::new(&domain, b"a");
        page_keys(&salt, &tokens, &media, &mut keys);
        let mut prev = None;
        assert_eq!(keys.len(), 3);
        for (i, page) in tokens.chunks_exact(4).enumerate() {
            let key = next_key(prev, &salt, page, media_digest(i * 4, (i + 1) * 4, &media));
            assert_eq!(keys[i], key);
            prev = Some(key);
        }
        let mut text = Vec::new();
        page_keys(&salt, &tokens, &[], &mut text);
        assert_eq!(text[0], keys[0]);
        assert_ne!(text[1], keys[1]);
        page_keys(&KeySalt::new(&domain, b"b"), &tokens, &media, &mut text);
        assert_ne!(text[0], keys[0]);
    }

    #[test]
    fn extend_page_keys_split_matches_full_prompt_across_mixed_media_page() {
        let domain = CacheDomain {
            cache_compat: 42,
            page_tokens: 4,
            kinds: vec![("kv".into(), Coverage::EveryPage)],
        };
        let salt = KeySalt::new(&domain, b"tenant-x");
        // Prompt has 6 tokens (1 full page [0..4) + 2 tail tokens [4..6)),
        // media overlaps the straddling prompt+decode mixed page [4..8)!
        let prompt: Vec<u32> = vec![10, 11, 12, 13, 14, 15];
        let consumed_output: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26];
        let media = [MediaInput {
            span: (5, 6),
            digest: [99; 16],
        }];

        let mut full_tokens = prompt.clone();
        full_tokens.extend_from_slice(&consumed_output);
        let mut expected = Vec::new();
        page_keys(&salt, &full_tokens, &media, &mut expected);
        assert_eq!(expected.len(), 3);

        // Start from depth 1 (after prompt page 0 was already sealed).
        let mut prompt_keys = Vec::new();
        page_keys(&salt, &prompt, &media, &mut prompt_keys);
        assert_eq!(prompt_keys.len(), 1);
        assert_eq!(prompt_keys[0], expected[0]);

        let mut ext = Vec::new();
        let last = extend_page_keys_split(
            &salt,
            Some(prompt_keys[0]),
            1,
            &prompt,
            &consumed_output,
            &media,
            &mut ext,
        );
        assert_eq!(ext, expected[1..]);
        assert_eq!(last, expected.last().copied());

        // Also test starting from depth 0 when prompt < page_tokens (mixed page is page 0).
        let short_prompt = vec![1, 2, 3];
        let short_out = vec![4, 5, 6, 7, 8];
        let short_media = [MediaInput {
            span: (1, 3),
            digest: [7; 16],
        }];
        let mut short_full = short_prompt.clone();
        short_full.extend_from_slice(&short_out);
        let mut short_expected = Vec::new();
        page_keys(&salt, &short_full, &short_media, &mut short_expected);
        let mut short_ext = Vec::new();
        let short_last = extend_page_keys_split(
            &salt,
            None,
            0,
            &short_prompt,
            &short_out,
            &short_media,
            &mut short_ext,
        );
        assert_eq!(short_ext, short_expected);
        assert_eq!(short_last, short_expected.last().copied());
    }
}
