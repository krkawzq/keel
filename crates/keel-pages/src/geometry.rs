//! Where each page's bytes live inside a region.

use std::sync::Arc;

use keel_transport::{Ids, Loc, Piece, RegionRef};

use crate::{Error, Result};

/// One part of every page: page `i`'s copy is `[base + i * stride, + len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Part {
    /// Offset of page 0's copy of this part.
    pub base: u64,
    /// Distance between consecutive pages' copies.
    pub stride: u64,
    /// Bytes per page in this part; may be smaller than `stride`.
    pub len: u64,
}

/// Where page `i` lives in a region, as one or more [`Part`]s sharing the ids.
///
/// The byte stream of a set of pages is part-major: part 0 of every page in id
/// order, then part 1 of every page, and so on. Two [`compatible`](Self::compatible)
/// geometries therefore describe streams that correspond byte for byte, so a
/// move between two tiers with different layouts is one transfer between the
/// two streams of the same ids.
///
/// Geometries are built and held by the caller; neither the pool nor the
/// transport keeps them.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Geometry {
    parts: Vec<Part>,
}

impl Geometry {
    /// A geometry with the given parts, in stream order.
    pub fn new(parts: Vec<Part>) -> Geometry {
        Geometry { parts }
    }

    /// A geometry whose pages are one part each.
    pub fn single(base: u64, stride: u64, len: u64) -> Geometry {
        Geometry::new(vec![Part { base, stride, len }])
    }

    /// The parts of a page stored back to back, each starting on a multiple of
    /// `align` from the page start, with pages one aligned page size apart.
    ///
    /// Page `i` starts at `base + i * stride`, so parts are aligned in absolute
    /// terms when `base` is. An `align` of 0 or 1 packs the parts tightly. Host
    /// pools and files use this so a page is one contiguous range there.
    /// Arithmetic that exceeds `u64` saturates; call `extent` to validate the
    /// resulting layout against its region.
    pub fn packed(lens: &[u64], base: u64, align: u64) -> Geometry {
        let align = align.max(1);
        let mut end = 0u64;
        let offsets: Vec<u64> = lens
            .iter()
            .map(|&len| {
                let off = align_up(end, align);
                end = off.saturating_add(len);
                off
            })
            .collect();
        let stride = align_up(end, align);
        Geometry::new(
            offsets
                .into_iter()
                .zip(lens)
                .map(|(off, &len)| Part {
                    base: base.saturating_add(off),
                    stride,
                    len,
                })
                .collect(),
        )
    }

    /// The parts, in stream order.
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// Stream bytes per page: the sum of the parts' lengths, saturated at u64::MAX.
    pub fn page_bytes(&self) -> u64 {
        self.parts
            .iter()
            .fold(0u64, |total, part| total.saturating_add(part.len))
    }

    /// Whether `other` has the same number of parts with the same lengths, so
    /// the two streams of any id list correspond byte for byte.
    pub fn compatible(&self, other: &Geometry) -> bool {
        self.parts.len() == other.parts.len()
            && self
                .parts
                .iter()
                .zip(&other.parts)
                .all(|(a, b)| a.len == b.len)
    }

    /// Checks that every id below `capacity` lies within a region of
    /// `region_len` bytes. Zero-length parts touch no bytes and always pass.
    pub fn extent(&self, region_len: u64, capacity: u32) -> Result<()> {
        let Some(last) = capacity.checked_sub(1) else {
            return Ok(());
        };
        for (k, p) in self.parts.iter().enumerate() {
            if p.len == 0 {
                continue;
            }
            let end =
                u128::from(p.base) + u128::from(last) * u128::from(p.stride) + u128::from(p.len);
            if end > u128::from(region_len) {
                return Err(Error::OutOfBounds {
                    part: k,
                    end: u64::try_from(end).unwrap_or(u64::MAX),
                    region_len,
                });
            }
        }
        Ok(())
    }

    /// The `(base, stride, len)` of each piece of a stream, in stream order: one
    /// page-indexed piece per part, every piece taking the same ids. Zero-length
    /// parts contribute no bytes and are left out; compatible geometries leave
    /// out the same parts, so their streams still correspond.
    pub(crate) fn pieces(&self) -> impl Iterator<Item = Part> + '_ {
        self.parts.iter().copied().filter(|p| p.len > 0)
    }

    /// The stream of pages `ids` in `region`: one `Pages` piece per part,
    /// all sharing `ids` without copying them.
    pub fn loc(&self, region: impl Into<RegionRef>, ids: &Arc<[u32]>) -> Loc {
        self.loc_with(region, Ids::List(ids.clone()))
    }

    /// The stream of pages `first .. first + count` in `region`.
    pub fn loc_range(&self, region: impl Into<RegionRef>, first: u32, count: u32) -> Loc {
        self.loc_with(region, Ids::Range { first, count })
    }

    fn loc_with(&self, region: impl Into<RegionRef>, ids: Ids) -> Loc {
        let pieces: Vec<Piece> = self
            .pieces()
            .map(|p| Piece::Pages {
                base: p.base,
                stride: p.stride,
                len: p.len,
                ids: ids.clone(),
            })
            .collect();
        Loc::new(region, pieces)
    }
}

fn align_up(value: u64, align: u64) -> u64 {
    let remainder = value % align;
    if remainder == 0 {
        value
    } else {
        value.saturating_add(align - remainder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stream of `ids` expanded to byte ranges by walking the pieces, the
    /// way the transport walks a `Pages` piece per id.
    fn stream(g: &Geometry, ids: &[u32]) -> Vec<(u64, u64)> {
        g.pieces()
            .flat_map(|p| {
                ids.iter()
                    .map(move |&i| (p.base + u64::from(i) * p.stride, p.len))
            })
            .collect()
    }

    #[test]
    fn packed_aligns_each_part_and_the_page() {
        let g = Geometry::packed(&[100, 30, 7], 4096, 64);
        assert_eq!(
            g.parts(),
            [
                Part {
                    base: 4096,
                    stride: 256,
                    len: 100
                },
                Part {
                    base: 4096 + 128,
                    stride: 256,
                    len: 30
                },
                Part {
                    base: 4096 + 192,
                    stride: 256,
                    len: 7
                },
            ]
        );
        assert_eq!(g.page_bytes(), 137);

        let tight = Geometry::packed(&[100, 30, 7], 10, 0);
        assert_eq!(tight, Geometry::packed(&[100, 30, 7], 10, 1));
        let bases: Vec<u64> = tight.parts().iter().map(|p| p.base).collect();
        assert_eq!(bases, [10, 110, 140]);
        assert!(tight.parts().iter().all(|p| p.stride == 137));

        // An already aligned part adds no padding.
        let exact = Geometry::packed(&[4096, 4096], 0, 4096);
        assert_eq!(exact.parts()[1].base, 4096);
        assert_eq!(exact.parts()[1].stride, 8192);
    }

    #[test]
    fn compatibility_is_part_count_and_lengths() {
        let packed = Geometry::packed(&[64, 16], 0, 512);
        let split = Geometry::new(vec![
            Part {
                base: 0,
                stride: 64,
                len: 64,
            },
            Part {
                base: 1 << 20,
                stride: 32,
                len: 16,
            },
        ]);
        assert!(packed.compatible(&split));
        assert!(!packed.compatible(&Geometry::single(0, 80, 80)));
        assert!(!packed.compatible(&Geometry::packed(&[16, 64], 0, 512)));
        assert!(!packed.compatible(&Geometry::packed(&[64, 16, 8], 0, 512)));
    }

    #[test]
    fn stream_matches_per_page_layout() {
        // A device-style layout: each part in its own array, one slot per id.
        let cap = 16u64;
        let lens = [96u64, 24, 40];
        let mut arrays = Vec::new();
        let mut at = 0;
        for &len in &lens {
            arrays.push(Part {
                base: at,
                stride: len,
                len,
            });
            at += cap * len;
        }
        let device = Geometry::new(arrays);
        let host = Geometry::packed(&lens, 1000, 64);
        assert!(device.compatible(&host));

        let ids = [7u32, 0, 15, 7, 3];
        // Hand computation, page by page within each part.
        let mut want_device = Vec::new();
        let mut want_host = Vec::new();
        // Host page: 96 bytes, pad to 128, 24 bytes to 152, pad to 192,
        // 40 bytes to 232, pad to a 256-byte page.
        let host_offsets = [0u64, 128, 192];
        for (k, &len) in lens.iter().enumerate() {
            let array_start: u64 = lens[..k].iter().map(|l| cap * l).sum();
            for &i in &ids {
                want_device.push((array_start + u64::from(i) * len, len));
                want_host.push((1000 + u64::from(i) * 256 + host_offsets[k], len));
            }
        }
        assert_eq!(stream(&device, &ids), want_device);
        assert_eq!(stream(&host, &ids), want_host);

        // Same total length and the same piece boundaries on both sides.
        let lens_of = |s: Vec<(u64, u64)>| s.into_iter().map(|(_, l)| l).collect::<Vec<_>>();
        assert_eq!(lens_of(stream(&device, &ids)), lens_of(stream(&host, &ids)));
        let total: u64 = stream(&host, &ids).iter().map(|r| r.1).sum();
        assert_eq!(total, host.page_bytes() * ids.len() as u64);
    }

    #[test]
    fn zero_length_parts_are_not_pieces() {
        let g = Geometry::new(vec![
            Part {
                base: 0,
                stride: 8,
                len: 8,
            },
            Part {
                base: 1 << 40,
                stride: 0,
                len: 0,
            },
            Part {
                base: 64,
                stride: 4,
                len: 4,
            },
        ]);
        assert_eq!(stream(&g, &[1, 2]), [(8, 8), (16, 8), (68, 4), (72, 4)]);
        assert_eq!(g.page_bytes(), 12);
        assert_eq!(g.extent(96, 8), Ok(()));
    }

    #[test]
    fn extent_checks_the_highest_id() {
        let g = Geometry::new(vec![
            Part {
                base: 0,
                stride: 100,
                len: 60,
            },
            Part {
                base: 60,
                stride: 100,
                len: 40,
            },
        ]);
        // Highest id 9: part 1 ends at 60 + 900 + 40 = 1000.
        assert_eq!(g.extent(1000, 10), Ok(()));
        assert_eq!(
            g.extent(999, 10),
            Err(Error::OutOfBounds {
                part: 1,
                end: 1000,
                region_len: 999
            })
        );
        assert_eq!(g.extent(0, 0), Ok(()));

        let huge = Geometry::single(u64::MAX - 10, 1 << 40, 8);
        assert_eq!(
            huge.extent(u64::MAX, 2),
            Err(Error::OutOfBounds {
                part: 0,
                end: u64::MAX,
                region_len: u64::MAX
            })
        );
    }

    #[test]
    fn packed_and_page_bytes_saturate_on_overflow() {
        let packed = Geometry::packed(&[u64::MAX, 1], 0, 4096);
        assert_eq!(packed.page_bytes(), u64::MAX);
        assert!(packed.extent(u64::MAX, 1).is_err());

        let parts = Geometry::new(vec![
            Part {
                base: 0,
                stride: 0,
                len: u64::MAX,
            },
            Part {
                base: 0,
                stride: 0,
                len: 1,
            },
        ]);
        assert_eq!(parts.page_bytes(), u64::MAX);
    }
}
