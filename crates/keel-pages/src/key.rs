use std::hash::{Hash, Hasher};

use smallvec::SmallVec;
use twox_hash::XxHash3_128;

/// A logical page identified by its full chained 128-bit hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
#[repr(transparent)]
pub struct PageKey(pub u128);

impl Hash for PageKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash64());
    }
}

impl PageKey {
    /// Canonical input to the negotiated page observation digest.
    pub const fn observation_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    pub(crate) const fn hash64(self) -> u64 {
        self.0 as u64
    }

    /// Computes the first page's key using a layout and tenant salt.
    pub fn first(salt: Salt, tokens: &[u32], extra: Option<&[u8; 16]>) -> Self {
        Self(salt.0).next(tokens, extra)
    }

    /// Extends this key by a full page of tokens and an optional content digest.
    pub fn next(self, tokens: &[u32], extra: Option<&[u8; 16]>) -> Self {
        let mut buffer = SmallVec::<[u8; 320]>::new();
        buffer.resize(16 + std::mem::size_of_val(tokens) + 17, 0);
        encode(self, tokens, extra, &mut buffer)
    }
}

/// Seed for a chain of page keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Salt(pub u128);

impl Salt {
    /// Hashes the little-endian layout version followed by the tenant salt.
    pub fn new(layout_version: u64, tenant: &[u8]) -> Self {
        let mut buffer = SmallVec::<[u8; 256]>::new();
        buffer.extend_from_slice(&layout_version.to_le_bytes());
        buffer.extend_from_slice(tenant);
        Self(XxHash3_128::oneshot(&buffer))
    }
}

#[inline]
fn encode(prev: PageKey, tokens: &[u32], extra: Option<&[u8; 16]>, buf: &mut [u8]) -> PageKey {
    let end = 16 + std::mem::size_of_val(tokens);
    buf[..16].copy_from_slice(&prev.0.to_le_bytes());
    for (dst, token) in buf[16..end].chunks_exact_mut(4).zip(tokens) {
        dst.copy_from_slice(&token.to_le_bytes());
    }
    let len = if let Some(digest) = extra {
        buf[end] = 1;
        buf[end + 1..end + 17].copy_from_slice(digest);
        end + 17
    } else {
        end
    };
    PageKey(XxHash3_128::oneshot(&buf[..len]))
}

/// Replaces `out` with the keys of all full pages, omitting any partial tail.
/// `extras` is called once per full page with its zero-based index.
///
/// A zero page width yields no keys and clears any previous output.
pub fn chain(
    salt: Salt,
    tokens: &[u32],
    page_tokens: usize,
    extras: &dyn Fn(usize) -> Option<[u8; 16]>,
    out: &mut Vec<PageKey>,
) {
    out.clear();
    if page_tokens == 0 {
        return;
    }
    let chunks = tokens.chunks_exact(page_tokens);
    out.reserve(chunks.len());
    if chunks.len() == 0 {
        return;
    }
    let mut buf = SmallVec::<[u8; 320]>::new();
    buf.resize(16 + page_tokens * 4 + 17, 0);
    let mut prev = PageKey(salt.0);
    for (i, page) in chunks.enumerate() {
        prev = encode(prev, page, extras(i).as_ref(), &mut buf);
        out.push(prev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_width_has_no_complete_pages() {
        let mut keys = vec![PageKey(1)];
        chain(
            Salt::new(1, b""),
            &[1, 2],
            0,
            &|_| panic!("no page"),
            &mut keys,
        );
        assert!(keys.is_empty());
    }

    #[test]
    fn little_endian_chain_with_optional_content_digest() {
        let salt = Salt::new(4, b"tenant");
        assert_eq!(
            salt.0,
            XxHash3_128::oneshot(&[4, 0, 0, 0, 0, 0, 0, 0, b't', b'e', b'n', b'a', b'n', b't'])
        );
        let mut keys = vec![PageKey(0); 4];
        let extra = [3; 16];
        let tokens = [0x10203040, 2, 3, 4, 5];
        chain(salt, &tokens, 2, &|i| (i == 1).then_some(extra), &mut keys);
        let mut bytes = salt.0.to_le_bytes().to_vec();
        bytes.extend([0x40, 0x30, 0x20, 0x10, 2, 0, 0, 0]);
        let first = PageKey(XxHash3_128::oneshot(&bytes));
        assert_eq!(keys[0], first);
        assert_eq!(keys[0], PageKey::first(salt, &tokens[..2], None));
        bytes = first.0.to_le_bytes().to_vec();
        bytes.extend([3, 0, 0, 0, 4, 0, 0, 0, 1]);
        bytes.extend(extra);
        assert_eq!(keys, [first, PageKey(XxHash3_128::oneshot(&bytes))]);
        assert_eq!(keys[1], first.next(&tokens[2..4], Some(&extra)));
    }
}
