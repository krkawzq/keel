//! Locations: a region plus a list of pieces forming one logical byte
//! stream, the sources and transfers built from them, and [`Shape`], the
//! validated form the executor cuts into chunks.

use std::ops::Range;
use std::sync::Arc;

use crate::region::RegionRef;
use crate::{Error, Result};

/// Largest [`Source::Inline`] payload.
pub const INLINE_MAX: usize = 1 << 20;

/// Page numbers of a [`Piece::Pages`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ids {
    /// Explicit numbers in stream order; may repeat. One list can be shared
    /// by several pieces without copying.
    List(Arc<[u32]>),
    /// `first, first + 1, ..., first + count - 1`: a strided 2-D access.
    Range { first: u32, count: u32 },
}

impl Ids {
    pub fn len(&self) -> usize {
        match self {
            Ids::List(l) => l.len(),
            Ids::Range { count, .. } => *count as usize,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The `i`-th number.
    pub fn get(&self, i: usize) -> u32 {
        match self {
            Ids::List(l) => l[i],
            Ids::Range { first, .. } => first + i as u32,
        }
    }
}

impl From<Arc<[u32]>> for Ids {
    fn from(l: Arc<[u32]>) -> Ids {
        Ids::List(l)
    }
}

impl From<&Arc<[u32]>> for Ids {
    fn from(l: &Arc<[u32]>) -> Ids {
        Ids::List(l.clone())
    }
}

impl From<Vec<u32>> for Ids {
    fn from(l: Vec<u32>) -> Ids {
        Ids::List(l.into())
    }
}

impl From<&[u32]> for Ids {
    fn from(l: &[u32]) -> Ids {
        Ids::List(l.into())
    }
}

impl From<Range<u32>> for Ids {
    fn from(r: Range<u32>) -> Ids {
        Ids::Range {
            first: r.start,
            count: r.end.saturating_sub(r.start),
        }
    }
}

/// One segment of a location's byte stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    /// `len` contiguous bytes at `offset`.
    Span { offset: u64, len: u64 },
    /// For each number `i` of `ids`, the `len` bytes at `base + i * stride`.
    /// `len` may be smaller than `stride`.
    Pages {
        base: u64,
        stride: u64,
        len: u64,
        ids: Ids,
    },
    /// Each `(offset, len)` in turn.
    Extents(Arc<[(u64, u64)]>),
}

impl Piece {
    /// Logical length, `None` on overflow.
    fn checked_len(&self) -> Option<u64> {
        match self {
            Piece::Span { len, .. } => Some(*len),
            Piece::Pages { len, ids, .. } => (ids.len() as u64).checked_mul(*len),
            Piece::Extents(list) => list.iter().try_fold(0u64, |a, &(_, l)| a.checked_add(l)),
        }
    }

    /// Logical length (saturating; an overflowing piece fails at submit).
    pub fn len(&self) -> u64 {
        self.checked_len().unwrap_or(u64::MAX)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A logical byte stream on one region: its pieces back to back, seen
/// through a window. Cloning and slicing never copy pieces or page numbers.
#[derive(Clone, Debug)]
pub struct Loc {
    pub(crate) version: Option<(u64, u64)>,
    region: RegionRef,
    pieces: Arc<[Piece]>,
    start: u64,
    len: u64,
}

impl Loc {
    /// The stream of `pieces` on `region`, whole.
    pub fn new(region: impl Into<RegionRef>, pieces: impl Into<Arc<[Piece]>>) -> Loc {
        let pieces = pieces.into();
        let len = pieces.iter().fold(0u64, |a, p| a.saturating_add(p.len()));
        Loc {
            region: region.into(),
            pieces,
            start: 0,
            len,
            version: None,
        }
    }

    /// `len` contiguous bytes at `offset`.
    pub fn span(region: impl Into<RegionRef>, offset: u64, len: u64) -> Loc {
        Loc::new(region, vec![Piece::Span { offset, len }])
    }

    /// A versioned RemoteCopy source on a peer's guarded host registration.
    /// The peer checks the exact span before it submits the copy.
    pub fn guarded_span(
        region: &crate::RemoteRegion,
        offset: u64,
        len: u64,
        arena_epoch: u64,
        generation: u64,
    ) -> Loc {
        let mut loc = Self::span(region, offset, len);
        loc.version = Some((arena_epoch, generation));
        loc
    }

    /// Pages `ids` of `len` bytes, page `i` at `base + i * stride`.
    pub fn pages(
        region: impl Into<RegionRef>,
        base: u64,
        stride: u64,
        len: u64,
        ids: impl Into<Ids>,
    ) -> Loc {
        Loc::new(
            region,
            vec![Piece::Pages {
                base,
                stride,
                len,
                ids: ids.into(),
            }],
        )
    }

    /// The listed `(offset, len)` ranges in turn.
    pub fn extents(region: impl Into<RegionRef>, list: impl Into<Arc<[(u64, u64)]>>) -> Loc {
        Loc::new(region, vec![Piece::Extents(list.into())])
    }

    /// Length of the window.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Logical bytes `[start, start + len)` of this location. Only the window
    /// is recorded; a window past the end fails when submitted.
    pub fn slice(&self, start: u64, len: u64) -> Loc {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            // Keep deferred validation, including across further slicing
            // and wire translation, without exposing bytes outside this view.
            return Loc {
                pieces: Arc::from([]),
                start: u64::MAX,
                len,
                ..self.clone()
            };
        }
        Loc {
            start: self.start.saturating_add(start),
            len,
            ..self.clone()
        }
    }

    pub fn region(&self) -> &RegionRef {
        &self.region
    }

    pub fn pieces(&self) -> &Arc<[Piece]> {
        &self.pieces
    }

    /// `(start, len)` of the window within the whole stream of the pieces.
    pub fn window(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The same bytes, addressed through another handle of the region.
    pub(crate) fn with_region(&self, region: RegionRef) -> Loc {
        Loc {
            region,
            pieces: self.pieces.clone(),
            start: self.start,
            len: self.len,
            version: self.version,
        }
    }

    pub(crate) fn from_parts(region: RegionRef, pieces: Arc<[Piece]>, start: u64, len: u64) -> Loc {
        Loc {
            region,
            pieces,
            start,
            len,
            version: None,
        }
    }
}

/// Where a transfer's bytes come from.
#[derive(Clone, Debug)]
pub enum Source {
    Loc(Loc),
    /// At most [`INLINE_MAX`] bytes carried with the request; no
    /// registration needed.
    Inline(Arc<[u8]>),
    /// `len` copies of `byte`.
    Fill {
        byte: u8,
        len: u64,
    },
}

impl Source {
    pub fn len(&self) -> u64 {
        match self {
            Source::Loc(l) => l.len(),
            Source::Inline(b) => b.len() as u64,
            Source::Fill { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The location, for a `Loc` source.
    pub fn loc(&self) -> Option<&Loc> {
        match self {
            Source::Loc(l) => Some(l),
            _ => None,
        }
    }
}

impl From<Loc> for Source {
    fn from(l: Loc) -> Source {
        Source::Loc(l)
    }
}

/// Copies one source to one or more destinations (fan-out). Every
/// destination has the source's length.
#[derive(Clone, Debug)]
pub struct Transfer {
    pub src: Source,
    pub dsts: Vec<Loc>,
}

impl Transfer {
    pub fn new(src: Loc, dst: Loc) -> Transfer {
        Transfer {
            src: Source::Loc(src),
            dsts: vec![dst],
        }
    }

    /// Called at the serving peer after translation, before the transfer can
    /// reach any backend. The local registration is authoritative for access.
    pub(crate) fn pin_source(self, hold: &mut Vec<crate::Owner>) -> Result<Self> {
        for dst in &self.dsts {
            if dst.version.is_some()
                || matches!(dst.region(), RegionRef::Local(r) if r.read_guard().is_some())
            {
                return Err(Error::RegistrationInvalid(
                    "guarded export is read-only".into(),
                ));
            }
        }
        if let Some(src) = self.src.loc()
            && let RegionRef::Local(r) = src.region()
        {
            match (r.read_guard(), src.version) {
                (None, None) => {}
                (Some(guard), Some((epoch, generation))) => {
                    let [Piece::Span { offset, len }] = src.pieces.as_ref() else {
                        return Err(Error::invalid("guarded reads require a single span"));
                    };
                    if src.window() != (0, *len)
                        || offset.checked_add(*len).is_none_or(|end| end > r.len())
                    {
                        return Err(Error::invalid(
                            "guarded read must cover an exact in-bounds span",
                        ));
                    }
                    let owner = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        guard(*offset, *len, epoch, generation)
                    }))
                    .map_err(|_| Error::Io("remote read guard panicked".into()))?
                    .ok_or(Error::StaleRead)?;
                    hold.push(owner);
                }
                _ => {
                    return Err(Error::RegistrationInvalid(
                        "missing or unexpected read version".into(),
                    ));
                }
            }
        }
        Ok(self)
    }

    /// The same bytes to every destination.
    pub fn fanout(src: Loc, dsts: Vec<Loc>) -> Transfer {
        Transfer {
            src: Source::Loc(src),
            dsts,
        }
    }

    /// Writes `bytes` to `dst`.
    pub fn inline(bytes: impl Into<Arc<[u8]>>, dst: Loc) -> Transfer {
        Transfer {
            src: Source::Inline(bytes.into()),
            dsts: vec![dst],
        }
    }

    /// Fills `dst` with `byte`.
    pub fn fill(byte: u8, dst: Loc) -> Transfer {
        let len = dst.len();
        Transfer {
            src: Source::Fill { byte, len },
            dsts: vec![dst],
        }
    }
}

/// A location's geometry, validated: lookups of the region ranges behind any
/// logical range of the window.
#[derive(Debug)]
pub(crate) struct Shape {
    pieces: Arc<[Piece]>,
    /// End of each piece in the whole stream.
    ends: Vec<u64>,
    /// Per `Extents` piece, the stream offset where each extent ends.
    ext_ends: Vec<Option<Vec<u64>>>,
    start: u64,
    len: u64,
}

/// A device-side part of a logical range: one contiguous range, or whole
/// pages kept as numbers (GPU kernels take page lists, never expanded).
/// Only the CUDA backend splits ranges this way.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DevPart {
    Bytes {
        offset: u64,
        len: u64,
    },
    Pages {
        base: u64,
        stride: u64,
        len: u64,
        ids: IdsSlice,
    },
}

/// Consecutive numbers of an [`Ids`].
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum IdsSlice {
    List(Arc<[u32]>, Range<usize>),
    Range { first: u32, count: u32 },
}

impl Shape {
    /// Validates the window of `loc` against its pieces (no region checks).
    pub fn of(loc: &Loc) -> Result<Shape> {
        Shape::new(&loc.pieces, loc.start, loc.len)
    }

    pub fn new(pieces: &Arc<[Piece]>, start: u64, len: u64) -> Result<Shape> {
        let mut ends = Vec::with_capacity(pieces.len());
        let mut ext_ends = Vec::with_capacity(pieces.len());
        let mut total = 0u64;
        for p in pieces.iter() {
            if let Piece::Pages {
                ids: Ids::Range { first, count },
                ..
            } = p
                && *first as u64 + *count as u64 > 1 << 32
            {
                return Err(Error::invalid(format!(
                    "page numbers {first} + {count} exceed 32 bits"
                )));
            }
            let n = p
                .checked_len()
                .ok_or_else(|| Error::invalid("a piece's length overflows"))?;
            let end = total
                .checked_add(n)
                .ok_or_else(|| Error::invalid("the location's length overflows"))?;
            ext_ends.push(match p {
                Piece::Extents(list) => {
                    let mut at = total;
                    Some(
                        list.iter()
                            .map(|&(_, l)| {
                                at += l;
                                at
                            })
                            .collect(),
                    )
                }
                _ => None,
            });
            total = end;
            ends.push(total);
        }
        match start.checked_add(len) {
            Some(end) if end <= total => {}
            _ => {
                return Err(Error::invalid(format!(
                    "window [{start}, +{len}) exceeds the location's {total} bytes"
                )));
            }
        }
        Ok(Shape {
            pieces: pieces.clone(),
            ends,
            ext_ends,
            start,
            len,
        })
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    /// Checks that every byte of the window lies within `region_len` bytes,
    /// and with `align`, that every range starts and ends on that boundary.
    pub fn check(&self, region_len: u64, align: Option<u64>) -> Result<()> {
        let mut err = None;
        self.visit_abs(self.start, self.len, align.is_none(), |off, n| {
            match off.checked_add(n) {
                Some(end) if end <= region_len => {}
                _ => {
                    err = Some(Error::invalid(format!(
                        "range [{off}, +{n}) exceeds the region's {region_len} bytes"
                    )));
                    return false;
                }
            }
            if let Some(a) = align
                && (!off.is_multiple_of(a) || !n.is_multiple_of(a))
            {
                err = Some(Error::invalid(format!(
                    "range [{off}, +{n}) is not aligned to the file region's {a} bytes"
                )));
                return false;
            }
            true
        });
        err.map_or(Ok(()), Err)
    }

    /// Index of the piece holding window offset `pos` (absolute stream
    /// offset `self.start + pos`).
    fn piece_at(&self, abs: u64) -> usize {
        self.ends.partition_point(|&e| e <= abs)
    }

    /// Calls `f(region offset, len)` for the region ranges of logical
    /// `[start, start + len)` of the window, in stream order (adjacent ranges
    /// of a dense page range are merged; empty ranges skipped). Stops when `f` returns
    /// false. Offsets saturate rather than wrap (bounds catch them).
    pub fn visit(&self, start: u64, len: u64, f: impl FnMut(u64, u64) -> bool) {
        self.visit_abs(self.start + start, len, true, f)
    }

    /// [`visit`](Self::visit) at stream offset `abs` of the whole pieces.
    fn visit_abs(&self, mut abs: u64, len: u64, dense: bool, mut f: impl FnMut(u64, u64) -> bool) {
        if len == 0 {
            return;
        }
        let end = abs + len;
        let mut i = self.piece_at(abs);
        while abs < end && i < self.pieces.len() {
            let pstart = if i == 0 { 0 } else { self.ends[i - 1] };
            let pend = self.ends[i];
            if pend == abs {
                i += 1;
                continue;
            }
            let stop = end.min(pend);
            let mut pos = abs - pstart;
            let lim = stop - pstart;
            match &self.pieces[i] {
                Piece::Span { offset, .. } => {
                    if !f(offset.saturating_add(pos), lim - pos) {
                        return;
                    }
                }
                Piece::Pages {
                    base,
                    stride,
                    len: pl,
                    ids: Ids::Range { first, .. },
                } if dense && stride == pl => {
                    let off = (*first as u64)
                        .saturating_mul(*stride)
                        .saturating_add(*base)
                        .saturating_add(pos);
                    if !f(off, lim - pos) {
                        return;
                    }
                }
                Piece::Pages {
                    base,
                    stride,
                    len: pl,
                    ids,
                } => {
                    while pos < lim {
                        let (k, within) = ((pos / pl) as usize, pos % pl);
                        let n = (pl - within).min(lim - pos);
                        let off = (ids.get(k) as u64)
                            .saturating_mul(*stride)
                            .saturating_add(*base)
                            .saturating_add(within);
                        if !f(off, n) {
                            return;
                        }
                        pos += n;
                    }
                }
                Piece::Extents(list) => {
                    let ee = self.ext_ends[i].as_ref().expect("extents piece");
                    let mut k = ee.partition_point(|&e| e <= abs);
                    while pos < lim && k < list.len() {
                        let estart = ee[k] - list[k].1 - pstart;
                        let within = pos - estart;
                        let n = (list[k].1 - within).min(lim - pos);
                        if n > 0 && !f(list[k].0.saturating_add(within), n) {
                            return;
                        }
                        pos += n;
                        k += 1;
                    }
                }
            }
            abs = stop;
            i += 1;
        }
    }

    /// Region ranges `(offset, len)` covering logical `[start, start + len)`
    /// of the window, adjacent ranges merged.
    pub fn extents(&self, start: u64, len: u64) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        self.visit(start, len, |off, n| {
            match out.last_mut() {
                Some(last) if last.0 + last.1 == off => last.1 += n,
                _ => out.push((off, n)),
            }
            true
        });
        out
    }

    /// Count coalesced physical ranges over logical `[start, start + len)` without
    /// allocating, stopping early with `None` once the count exceeds `cap`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn coalesced_extent_count_capped(&self, start: u64, len: u64, cap: u64) -> Option<u64> {
        let mut n = 0u64;
        let mut prev_end: Option<u64> = None;
        let mut exceeded = false;
        self.visit(start, len, |off, seg_len| {
            if prev_end != Some(off) {
                n += 1;
                if n > cap {
                    exceeded = true;
                    return false;
                }
            }
            prev_end = Some(off.saturating_add(seg_len));
            true
        });
        (!exceeded).then_some(n)
    }

    pub fn is_span(&self) -> bool {
        matches!(&*self.pieces, [Piece::Span { .. }])
    }

    /// Number of coalesced physical ranges across the window.
    pub fn extent_count(&self) -> u64 {
        self.coalesced_extent_count_capped(0, self.len, u64::MAX)
            .unwrap_or(u64::MAX)
    }

    /// The device parts of logical `[start, start + len)`: each run of whole
    /// pages of one `Pages` piece stays a page list; partial pages, spans
    /// and extents become byte ranges.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn dev_parts(&self, start: u64, len: u64) -> Vec<DevPart> {
        let mut out = Vec::new();
        if len == 0 {
            return out;
        }
        let mut abs = self.start + start;
        let end = abs + len;
        let mut i = self.piece_at(abs);
        while abs < end && i < self.pieces.len() {
            let pstart = if i == 0 { 0 } else { self.ends[i - 1] };
            let stop = end.min(self.ends[i]);
            let (a, b) = (abs - pstart, stop - pstart);
            match &self.pieces[i] {
                _ if a == b => {}
                Piece::Pages {
                    base,
                    stride,
                    len,
                    ids: Ids::Range { first, .. },
                } if stride == len => {
                    out.push(DevPart::Bytes {
                        offset: base + *first as u64 * stride + a,
                        len: b - a,
                    });
                }
                Piece::Pages {
                    base,
                    stride,
                    len: pl,
                    ids,
                } if *pl > 0 => {
                    let pl = *pl;
                    let mut pos = a;
                    let at =
                        |k: u64, within: u64| ids.get(k as usize) as u64 * stride + base + within;
                    if pos % pl != 0 {
                        let n = (pl - pos % pl).min(b - pos);
                        out.push(DevPart::Bytes {
                            offset: at(pos / pl, pos % pl),
                            len: n,
                        });
                        pos += n;
                    }
                    let whole = (b - pos) / pl;
                    if whole > 0 {
                        let k = (pos / pl) as usize;
                        let w = whole as usize;
                        out.push(match ids {
                            Ids::Range { first, .. } => DevPart::Pages {
                                base: *base,
                                stride: *stride,
                                len: pl,
                                ids: IdsSlice::Range {
                                    first: first + k as u32,
                                    count: w as u32,
                                },
                            },
                            Ids::List(l) if w == 1 => DevPart::Bytes {
                                offset: l[k] as u64 * stride + base,
                                len: pl,
                            },
                            Ids::List(l) => DevPart::Pages {
                                base: *base,
                                stride: *stride,
                                len: pl,
                                ids: IdsSlice::List(l.clone(), k..k + w),
                            },
                        });
                        pos += whole * pl;
                    }
                    if pos < b {
                        out.push(DevPart::Bytes {
                            offset: at(pos / pl, 0),
                            len: b - pos,
                        });
                    }
                }
                _ => {
                    self.visit_abs(abs, stop - abs, true, |off, n| {
                        out.push(DevPart::Bytes {
                            offset: off,
                            len: n,
                        });
                        true
                    });
                }
            }
            abs = stop;
            i += 1;
        }
        out
    }

    /// Smallest unit the device side of a chunk is described in: the
    /// shortest page or extent (a page costs 4 descriptor bytes, a byte
    /// range a 64-byte tensor descriptor, about 16 pages).
    pub fn dev_unit(&self) -> u64 {
        let mut unit = u64::MAX;
        for p in self.pieces.iter() {
            match p {
                Piece::Pages {
                    len,
                    stride,
                    ids: Ids::Range { .. },
                    ..
                } if len == stride => {}
                Piece::Pages { len, ids, .. } if !ids.is_empty() && *len > 0 => {
                    unit = unit.min(*len)
                }
                Piece::Extents(list) => {
                    for &(_, l) in list.iter().filter(|e| e.1 > 0) {
                        unit = unit.min((l / 17).max(1));
                    }
                }
                _ => {}
            }
        }
        unit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pieces with a window, as a location would carry them.
    struct L(Arc<[Piece]>, u64, u64);

    impl L {
        fn len(&self) -> u64 {
            self.2
        }
        fn slice(&self, s: u64, n: u64) -> L {
            L(self.0.clone(), self.1.saturating_add(s), n)
        }
    }

    fn loc(pieces: Vec<Piece>) -> L {
        let n = pieces
            .iter()
            .map(|p| p.len())
            .fold(0u64, |a, b| a.saturating_add(b));
        L(pieces.into(), 0, n)
    }

    fn shape(l: &L) -> Result<Shape> {
        Shape::new(&l.0, l.1, l.2)
    }

    /// Region offset of every logical byte, by brute force.
    fn bytes(pieces: &[Piece]) -> Vec<u64> {
        let mut out = Vec::new();
        for p in pieces {
            match p {
                Piece::Span { offset, len } => out.extend(*offset..offset + len),
                Piece::Pages {
                    base,
                    stride,
                    len,
                    ids,
                } => {
                    for k in 0..ids.len() {
                        let s = base + ids.get(k) as u64 * stride;
                        out.extend(s..s + len);
                    }
                }
                Piece::Extents(l) => {
                    for &(o, n) in l.iter() {
                        out.extend(o..o + n);
                    }
                }
            }
        }
        out
    }

    fn sample() -> Vec<Piece> {
        let shared: Arc<[u32]> = vec![7, 2, 9, 0].into();
        vec![
            Piece::Span {
                offset: 1000,
                len: 5,
            },
            Piece::Pages {
                base: 3,
                stride: 16,
                len: 10,
                ids: Ids::List(shared.clone()),
            },
            Piece::Extents(vec![(500, 3), (600, 0), (700, 6)].into()),
            Piece::Pages {
                base: 200,
                stride: 8,
                len: 8,
                ids: Ids::Range { first: 2, count: 3 },
            },
            Piece::Pages {
                base: 300,
                stride: 20,
                len: 4,
                ids: Ids::List(shared),
            },
        ]
    }

    #[test]
    fn extents_and_device_parts_cover_any_window() {
        let pieces = sample();
        let all = bytes(&pieces);
        let l = loc(pieces);
        assert_eq!(l.len(), all.len() as u64);
        let n = all.len() as u64;
        for ws in [0, 3, 17] {
            for wl in [n - ws, (n - ws) / 2] {
                let w = l.slice(ws, wl);
                let sh = shape(&w).unwrap();
                let win = &all[ws as usize..(ws + wl) as usize];
                for start in 0..wl {
                    for len in [0, 1, 7, 13, wl - start] {
                        let len = len.min(wl - start);
                        let want = &win[start as usize..(start + len) as usize];
                        let got: Vec<u64> = sh
                            .extents(start, len)
                            .into_iter()
                            .flat_map(|(o, n)| o..o + n)
                            .collect();
                        assert_eq!(
                            got, want,
                            "extents window {ws}+{wl} start {start} len {len}"
                        );
                        let dev: Vec<u64> = sh
                            .dev_parts(start, len)
                            .into_iter()
                            .flat_map(|p| match p {
                                DevPart::Bytes { offset, len } => {
                                    (offset..offset + len).collect::<Vec<_>>()
                                }
                                DevPart::Pages {
                                    base,
                                    stride,
                                    len,
                                    ids,
                                } => {
                                    let ids: Vec<u32> = match ids {
                                        IdsSlice::List(l, r) => l[r].to_vec(),
                                        IdsSlice::Range { first, count } => {
                                            (first..first + count).collect()
                                        }
                                    };
                                    ids.iter()
                                        .flat_map(|&i| {
                                            base + i as u64 * stride..base + i as u64 * stride + len
                                        })
                                        .collect()
                                }
                            })
                            .collect();
                        assert_eq!(dev, want, "device window {ws}+{wl} start {start} len {len}");
                    }
                }
            }
        }
    }

    #[test]
    fn windows_and_bounds_are_checked() {
        let l = loc(sample());
        let n = l.len();
        assert!(shape(&l.slice(n, 0)).is_ok());
        assert!(shape(&l.slice(1, n)).is_err());
        assert!(shape(&l.slice(u64::MAX, 2)).is_err());
        let sh = shape(&l).unwrap();
        assert!(sh.check(1006, None).is_ok());
        assert!(sh.check(1004, None).is_err());
        let big = loc(vec![Piece::Pages {
            base: 0,
            stride: u64::MAX / 2,
            len: 1,
            ids: Ids::List(vec![3].into()),
        }]);
        assert!(shape(&big).unwrap().check(u64::MAX, None).is_err());
        let over = loc(vec![
            Piece::Span {
                offset: 0,
                len: u64::MAX,
            },
            Piece::Span { offset: 0, len: 1 },
        ]);
        assert!(shape(&over).is_err());
        let over = loc(vec![
            Piece::Span {
                offset: 0,
                len: u64::MAX,
            },
            Piece::Extents(vec![(0, 1)].into()),
        ]);
        assert!(shape(&over).is_err());
        let aligned = loc(vec![Piece::Pages {
            base: 4096,
            stride: 8192,
            len: 4096,
            ids: Ids::Range { first: 0, count: 4 },
        }]);
        let sh = shape(&aligned).unwrap();
        assert!(sh.check(1 << 20, Some(4096)).is_ok());
        assert!(
            shape(&aligned.slice(512, 4096))
                .unwrap()
                .check(1 << 20, Some(4096))
                .is_err()
        );
        assert!(sh.check(1 << 20, Some(8192)).is_err());
    }
}
