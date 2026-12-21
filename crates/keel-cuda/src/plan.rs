//! Paged layouts and their compact device descriptors.
//!
//! A [`Paged`] tensor is `pages.len()` pages of `page_len` bytes at
//! `base + page * stride`, read in page-list order. A list of them forms one
//! logical byte stream, the tensors back to back: the same shape as the
//! transport's `Loc::Paged`, one entry per tensor. The kernels walk that
//! stream from a descriptor of a few words per tensor plus the page numbers,
//! so the host never expands it into per-page copy records.

use std::collections::HashMap;

use crate::error::{Result, invalid};

/// Pages of one tensor (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Paged<'a> {
    /// Device address of page 0.
    pub base: u64,
    /// Distance between consecutive pages.
    pub stride: u64,
    /// Bytes moved from each page, starting at its first byte.
    pub page_len: u64,
    /// Page numbers in stream order. Scattering to the same bytes twice in
    /// one transfer (a repeated page, or `page_len > stride`) leaves either
    /// value.
    pub pages: &'a [u32],
}

impl Paged<'_> {
    /// Logical length: `pages.len() * page_len`, saturated at `u64::MAX`.
    pub fn len(&self) -> u64 {
        (self.pages.len() as u64).saturating_mul(self.page_len)
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }
}

/// One tensor as the kernels read it; must match `TensorDesc` in
/// `kernels/paged.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TensorDesc {
    pub base: u64,
    pub stride: u64,
    pub page_len: u64,
    pub piece_len: u64,
    pub byte_start: u64,
    pub item_start: u64,
    pub item_end: u64,
    pub pages_off: u32,
    pub pieces_per_page: u32,
}

const DESC_SIZE: usize = std::mem::size_of::<TensorDesc>();
const _: () = assert!(DESC_SIZE == 64);

/// A list of [`Paged`] tensors prepared for the kernels: tensor descriptors
/// followed by the page numbers, with identical page lists stored once.
///
/// Work is divided into items of at most `piece_len` bytes (a whole page when
/// pages are smaller), numbered in stream order.
#[derive(Clone, Debug)]
pub struct PagedPlan {
    tensors: Vec<TensorDesc>,
    pages: Vec<u32>,
    len: u64,
    items: u64,
}

impl PagedPlan {
    /// Prepares `parts`, splitting pages larger than `piece_len` bytes into
    /// pieces. Empty tensors are dropped.
    pub fn new(parts: &[Paged<'_>], piece_len: u64) -> Result<PagedPlan> {
        if piece_len == 0 {
            return invalid("piece length must be positive");
        }
        let mut tensors = Vec::with_capacity(parts.len());
        let mut pages = Vec::new();
        // Shared page slices need one scan, even across many layers. Each
        // tensor still checks its own base, stride and page length.
        let mut lists: HashMap<(usize, usize), (u32, u64)> = HashMap::new();
        let (mut len, mut items) = (0u64, 0u64);
        for (i, p) in parts.iter().enumerate() {
            if p.pages.is_empty() {
                continue;
            }
            if p.page_len == 0 {
                return invalid(format!("tensor {i}: page length is zero"));
            }
            let key = (p.pages.as_ptr() as usize, p.pages.len());
            let (pages_off, max) = match lists.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let offset = pages.len();
                    if p.pages.len() > u32::MAX as usize - offset {
                        return invalid("more than 2^32 page numbers");
                    }
                    let max = *p.pages.iter().max().unwrap() as u64;
                    pages.extend_from_slice(p.pages);
                    *e.insert((offset as u32, max))
                }
            };
            let end = max
                .checked_mul(p.stride)
                .and_then(|o| o.checked_add(p.page_len))
                .and_then(|o| o.checked_add(p.base));
            if end.is_none() {
                return invalid(format!(
                    "tensor {i}: page {max} at stride {} overflows the address space",
                    p.stride
                ));
            }
            let pieces = p.page_len.div_ceil(piece_len);
            let piece = p.page_len.div_ceil(pieces);
            let Ok(pieces) = u32::try_from(pieces) else {
                return invalid(format!(
                    "tensor {i}: page length {} needs too many pieces",
                    p.page_len
                ));
            };
            let Some(n_items) = (p.pages.len() as u64).checked_mul(u64::from(pieces)) else {
                return invalid(format!("tensor {i}: item count overflows"));
            };
            let Some(item_end) = items.checked_add(n_items) else {
                return invalid("total item count overflows");
            };
            let Some(part_len) = (p.pages.len() as u64).checked_mul(p.page_len) else {
                return invalid(format!("tensor {i}: logical length overflows"));
            };
            let Some(next_len) = len.checked_add(part_len) else {
                return invalid("total length overflows");
            };
            tensors.push(TensorDesc {
                base: p.base,
                stride: p.stride,
                page_len: p.page_len,
                piece_len: piece,
                byte_start: len,
                item_start: items,
                item_end,
                pages_off,
                pieces_per_page: pieces,
            });
            len = next_len;
            items = item_end;
        }
        if u32::try_from(pages.len()).is_err() || u32::try_from(tensors.len()).is_err() {
            return invalid("plan too large");
        }
        Ok(PagedPlan {
            tensors,
            pages,
            len,
            items,
        })
    }

    /// Length of the logical stream.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of work items.
    pub fn items(&self) -> u64 {
        self.items
    }

    /// Tensors that the kernels see (empty ones dropped).
    pub fn tensor_count(&self) -> u32 {
        self.tensors.len() as u32
    }

    /// Bytes of the device descriptor written by [`PagedPlan::write_desc`].
    pub fn desc_len(&self) -> usize {
        self.pages_offset() + self.pages.len() * 4
    }

    /// Offset of the page numbers within the descriptor.
    pub fn pages_offset(&self) -> usize {
        self.tensors.len() * DESC_SIZE
    }

    /// Writes the descriptor to `out[..desc_len()]`. Its device copy must be
    /// 8-byte aligned.
    ///
    /// # Panics
    /// If `out` is shorter than [`PagedPlan::desc_len`].
    pub fn write_desc(&self, out: &mut [u8]) {
        let out = &mut out[..self.desc_len()];
        let (t, p) = out.split_at_mut(self.pages_offset());
        for (chunk, d) in t.chunks_exact_mut(DESC_SIZE).zip(&self.tensors) {
            let words = [
                d.base,
                d.stride,
                d.page_len,
                d.piece_len,
                d.byte_start,
                d.item_start,
                d.item_end,
            ];
            for (w, v) in chunk.chunks_exact_mut(8).zip(words) {
                w.copy_from_slice(&v.to_ne_bytes());
            }
            chunk[56..60].copy_from_slice(&d.pages_off.to_ne_bytes());
            chunk[60..64].copy_from_slice(&d.pieces_per_page.to_ne_bytes());
        }
        for (w, v) in p.chunks_exact_mut(4).zip(&self.pages) {
            w.copy_from_slice(&v.to_ne_bytes());
        }
    }

    /// Items that overlap the stream range `lo..hi` (`lo < hi <= len`).
    pub(crate) fn item_range(&self, lo: u64, hi: u64) -> (u64, u64) {
        debug_assert!(lo < hi && hi <= self.len);
        (self.item_at(lo), self.item_at(hi - 1) + 1)
    }

    fn item_at(&self, pos: u64) -> u64 {
        let t = &self.tensors[self.tensors.partition_point(|t| t.byte_start <= pos) - 1];
        let off = pos - t.byte_start;
        let page = off / t.page_len;
        t.item_start + page * t.pieces_per_page as u64 + (off % t.page_len) / t.piece_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel's per-item arithmetic in Rust: the (paged address, stream
    /// offset, length) runs one launch over `lo..hi` copies.
    fn kernel_runs(plan: &PagedPlan, lo: u64, hi: u64) -> Vec<(u64, u64, u64)> {
        let (ilo, ihi) = plan.item_range(lo, hi);
        let mut out = Vec::new();
        for g in ilo..ihi {
            let t = plan
                .tensors
                .iter()
                .rev()
                .find(|t| t.item_start <= g)
                .unwrap();
            assert!(g < t.item_end);
            let k = g - t.item_start;
            let page_idx = k / t.pieces_per_page as u64;
            let within = (k % t.pieces_per_page as u64) * t.piece_len;
            let len = t.piece_len.min(t.page_len - within);
            let pos = t.byte_start + page_idx * t.page_len + within;
            let (s, e) = (pos.max(lo), (pos + len).min(hi));
            if s < e {
                let page = plan.pages[t.pages_off as usize + page_idx as usize] as u64;
                out.push((t.base + page * t.stride + within + (s - pos), s, e - s));
            }
        }
        out
    }

    /// Reference: every byte of the stream and its paged address.
    fn reference(parts: &[Paged<'_>]) -> Vec<u64> {
        let mut out = Vec::new();
        for p in parts {
            for &pg in p.pages {
                for b in 0..p.page_len {
                    out.push(p.base + pg as u64 * p.stride + b);
                }
            }
        }
        out
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn chunked_launches_cover_the_stream_exactly() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for round in 0..200 {
            let ntensors = 1 + rng.below(5) as usize;
            let shared: Vec<u32> = (0..1 + rng.below(20))
                .map(|_| rng.below(64) as u32)
                .collect();
            let mut lists = Vec::new();
            for _ in 0..ntensors {
                let n = rng.below(12);
                lists.push((0..n).map(|_| rng.below(64) as u32).collect::<Vec<u32>>());
            }
            let mut parts = Vec::new();
            for (i, list) in lists.iter().enumerate() {
                let page_len = 1 + rng.below(300);
                let pages: &[u32] = if rng.below(3) == 0 { &shared } else { list };
                parts.push(Paged {
                    base: (i as u64 + 1) << 32,
                    stride: page_len + rng.below(64),
                    page_len,
                    pages,
                });
            }
            let piece = 1 + rng.below(128);
            let plan = PagedPlan::new(&parts, piece).unwrap();
            let want = reference(&parts);
            assert_eq!(plan.len(), want.len() as u64, "round {round}");
            if plan.is_empty() {
                continue;
            }
            let chunk = 1 + rng.below(plan.len() + 50);
            let mut got = vec![u64::MAX; want.len()];
            let mut lo = 0;
            while lo < plan.len() {
                let hi = (lo + chunk).min(plan.len());
                for (addr, pos, len) in kernel_runs(&plan, lo, hi) {
                    assert!(pos >= lo && pos + len <= hi);
                    for b in 0..len {
                        let slot = &mut got[(pos + b) as usize];
                        assert_eq!(*slot, u64::MAX, "byte {} written twice", pos + b);
                        *slot = addr + b;
                    }
                }
                lo = hi;
            }
            assert_eq!(got, want, "round {round}");
        }
    }

    #[test]
    fn rejects_logical_and_item_count_overflow() {
        let pages = [0, 1];
        let page_len = u64::MAX / 2 + 1;
        let part = Paged {
            base: 0,
            stride: 0,
            page_len,
            pages: &pages,
        };
        assert_eq!(part.len(), u64::MAX);
        assert!(PagedPlan::new(&[part], page_len).is_err());
    }

    #[test]
    fn identical_page_lists_are_stored_once() {
        let pages = [3u32, 1, 4, 1, 5];
        let other = [9u32, 2];
        let parts = [
            Paged {
                base: 0,
                stride: 64,
                page_len: 64,
                pages: &pages,
            },
            Paged {
                base: 1 << 20,
                stride: 64,
                page_len: 32,
                pages: &pages,
            },
            Paged {
                base: 2 << 20,
                stride: 64,
                page_len: 64,
                pages: &other,
            },
        ];
        let mut overflow = parts;
        overflow[1].stride = u64::MAX;
        assert!(PagedPlan::new(&overflow, 4096).is_err());
        let plan = PagedPlan::new(&parts, 4096).unwrap();
        assert_eq!(plan.pages.len(), pages.len() + other.len());
        assert_eq!(plan.desc_len(), 3 * 64 + 7 * 4);
        let mut buf = vec![0u8; plan.desc_len()];
        plan.write_desc(&mut buf);
        let word = |o: usize| u64::from_ne_bytes(buf[o..o + 8].try_into().unwrap());
        let half = |o: usize| u32::from_ne_bytes(buf[o..o + 4].try_into().unwrap());
        // Second tensor: base, byte_start after the first, shares page list 0.
        assert_eq!(word(64), 1 << 20);
        assert_eq!(word(64 + 32), 5 * 64);
        assert_eq!(half(64 + 56), 0);
        assert_eq!(half(128 + 56), 5);
        assert_eq!(half(plan.pages_offset() + 5 * 4), 9);
    }

    #[test]
    fn large_pages_split_into_even_pieces() {
        let pages = [0u32, 1];
        let plan = PagedPlan::new(
            &[Paged {
                base: 0,
                stride: 100_000,
                page_len: 100_000,
                pages: &pages,
            }],
            16 << 10,
        )
        .unwrap();
        let t = plan.tensors[0];
        assert_eq!(t.pieces_per_page, 7);
        assert_eq!(t.piece_len, 14_286);
        assert_eq!(plan.items(), 14);
    }

    #[test]
    fn malformed_layouts_are_rejected() {
        let pages = [1u32];
        assert!(
            PagedPlan::new(
                &[Paged {
                    base: 0,
                    stride: 8,
                    page_len: 0,
                    pages: &pages
                }],
                64
            )
            .is_err()
        );
        assert!(
            PagedPlan::new(
                &[Paged {
                    base: 0,
                    stride: 8,
                    page_len: 8,
                    pages: &pages
                }],
                0
            )
            .is_err()
        );
        let far = [u32::MAX];
        assert!(
            PagedPlan::new(
                &[Paged {
                    base: u64::MAX - (1 << 40),
                    stride: 1 << 20,
                    page_len: 8,
                    pages: &far
                }],
                64
            )
            .is_err()
        );
        // Empty tensors are allowed and dropped, zero page length included.
        let plan = PagedPlan::new(
            &[Paged {
                base: 0,
                stride: 0,
                page_len: 0,
                pages: &[],
            }],
            64,
        )
        .unwrap();
        assert!(plan.is_empty());
        assert_eq!(plan.tensor_count(), 0);
    }
}
