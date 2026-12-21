//! Lower a model's rank slices to one ordered scatter/gather stream per rank
//! pair. The source and destination streams may cross different part boundaries.
use super::{
    LayoutError, Loc, LogicalAnchor, LogicalCopy, RankPayload, RankPlace, RankSlice,
    RegionTopology, SlotRef, Transfer, TransferPlanner, copy_planar_tail, span_len,
};
use std::collections::BTreeMap;

struct Streams {
    src: Vec<(u64, u64)>,
    dst: Vec<(u64, u64)>,
}

fn append(
    extents: &mut Vec<(u64, u64)>,
    rank: &RankPlace,
    slot: SlotRef,
    physical: u32,
    mut offset: u64,
    mut len: u64,
) -> Result<(), LayoutError> {
    // check_bounds proves the full slot is addressable before the planner runs.
    if let Some(span) = slot.span {
        extents.push((span.offset + offset, len));
        return Ok(());
    }
    for part in rank.geometry.parts() {
        if offset >= part.len {
            offset -= part.len;
            continue;
        }
        let take = len.min(part.len - offset);
        let start = part.base + u64::from(physical) * part.stride + offset;
        extents.push((start, take));
        len -= take;
        if len == 0 {
            return Ok(());
        }
        offset = 0;
    }
    Err(LayoutError::InvalidPlan("slice exceeds rank payload"))
}

/// Compute the required participants once per logical item, independently
/// of the slice list. Reuse this storage across all grants of the same pair.
struct Participants<'a> {
    topology: &'a RegionTopology,
    ranks: Vec<(&'a RankPlace, u64)>,
}

impl<'a> Participants<'a> {
    fn new(topology: &'a RegionTopology) -> Self {
        Self {
            topology,
            ranks: Vec::new(),
        }
    }

    fn select(
        &mut self,
        planner: &dyn TransferPlanner,
        item: &LogicalCopy,
        index: u32,
    ) -> Result<(), LayoutError> {
        self.ranks.clear();
        let topology = self.topology;
        let group = topology.rank_group(index)?;
        let replicated = topology.sharding()?.replicated;
        let subset = group.is_none() && !replicated;
        let mut add = |rank: &'a RankPlace| -> Result<(), LayoutError> {
            let bytes = item
                .src
                .span
                .map_or_else(|| rank.geometry.page_bytes(), span_len);
            let len = match planner.rank_payload(item, topology, rank)? {
                RankPayload::Whole => bytes,
                RankPayload::Inactive if subset => return Ok(()),
                RankPayload::TailPrefix(n)
                    if matches!(item.anchor, LogicalAnchor::Tail { .. })
                        && item.src.span.is_none()
                        && rank.planar_tail.is_none()
                        && n > 0
                        && n <= bytes =>
                {
                    n
                }
                _ => return Err(LayoutError::InvalidPlan("invalid rank payload")),
            };
            if replicated && self.ranks.first().is_some_and(|(_, first)| *first != len) {
                return Err(LayoutError::InvalidPlan("inconsistent replicated payload"));
            }
            self.ranks.push((rank, len));
            Ok(())
        };
        if let Some(group) = group {
            for &id in group {
                add(topology.rank(id)?)?;
            }
            self.ranks.sort_unstable_by_key(|(r, _)| r.rank);
        } else {
            for rank in &topology.ranks {
                add(rank)?;
            }
        }
        Ok(())
    }

    fn get(&self, index: u32, id: u32) -> Result<(&'a RankPlace, u64), LayoutError> {
        if let Some(&pair) = self.ranks.get(id as usize)
            && pair.0.rank == id
        {
            return Ok(pair);
        }
        self.ranks
            .binary_search_by_key(&id, |(r, _)| r.rank)
            .map(|i| self.ranks[i])
            .map_err(|_| LayoutError::InactiveRank(self.topology.id, index, id))
    }
}

pub(super) fn remap(
    planner: &dyn TransferPlanner,
    items: &[&LogicalCopy],
    src: &RegionTopology,
    dst: &RegionTopology,
    mut slices: Vec<RankSlice>,
    out: &mut Vec<Transfer>,
) -> Result<(), LayoutError> {
    slices.sort_unstable_by_key(|s| (s.item, s.dst_rank, s.dst_offset));
    let mut sources = Participants::new(src);
    let mut targets = Participants::new(dst);
    let mut cursor = 0;
    let mut moves = BTreeMap::<(u32, u32), Streams>::new();
    // Limit speculative capacity across all pairs to the number of slices.
    // Sparse routes can touch different pairs for each logical page.
    let mut remaining = slices.len();
    for (index, item) in items.iter().enumerate() {
        if slices.get(cursor).is_none_or(|s| s.item != index) {
            return Err(LayoutError::InvalidPlan("missing rank assignment"));
        }
        let src_index = src.physical_index(item.src.index)?;
        let dst_index = dst.physical_index(item.dst.index)?;
        sources.select(planner, item, item.src.index)?;
        targets.select(planner, item, item.dst.index)?;
        let mut participants = 0;
        while let Some(first) = slices.get(cursor).filter(|s| s.item == index) {
            let (b, target) = targets.get(item.dst.index, first.dst_rank)?;
            participants += 1;
            let mut covered = 0u64;
            while let Some(s) = slices
                .get(cursor)
                .filter(|s| s.item == index && s.dst_rank == b.rank)
            {
                let (a, source) = sources.get(item.src.index, s.src_rank)?;
                if s.len == 0
                    || s.dst_offset != covered
                    || s.src_offset
                        .checked_add(s.len)
                        .is_none_or(|end| end > source)
                    || s.dst_offset
                        .checked_add(s.len)
                        .is_none_or(|end| end > target)
                {
                    return Err(LayoutError::InvalidPlan(
                        "invalid or overlapping rank slice",
                    ));
                }
                if let LogicalAnchor::Tail { valid_tokens, .. } = item.anchor
                    && (a.planar_tail.is_some() || b.planar_tail.is_some())
                {
                    // A byte shard can straddle several data and scale planes.
                    // Only a whole rank mapping proves the same plane offsets.
                    if s.src_offset != 0 || covered != 0 || s.len != source || s.len != target {
                        return Err(LayoutError::InvalidPlan(
                            "partial planar rank needs a plane-aware transfer",
                        ));
                    }
                    copy_planar_tail(a, b, src_index, dst_index, valid_tokens, out)?;
                } else {
                    let pair = moves.entry((a.rank, b.rank)).or_insert_with(|| {
                        let reserve = items.len().min(remaining);
                        remaining -= reserve;
                        Streams {
                            src: Vec::with_capacity(reserve),
                            dst: Vec::with_capacity(reserve),
                        }
                    });
                    append(&mut pair.src, a, item.src, src_index, s.src_offset, s.len)?;
                    append(&mut pair.dst, b, item.dst, dst_index, s.dst_offset, s.len)?;
                }
                covered += s.len;
                cursor += 1;
            }
            if covered != target {
                return Err(LayoutError::InvalidPlan("partial rank coverage"));
            }
        }
        if participants != targets.ranks.len() {
            return Err(LayoutError::InvalidPlan(
                "incomplete destination rank group",
            ));
        }
    }
    if cursor != slices.len() {
        return Err(LayoutError::InvalidPlan("invalid copy index"));
    }
    for ((a, b), pair) in moves {
        out.push(Transfer::new(
            Loc::extents(src.rank(a)?.region.clone(), pair.src),
            Loc::extents(dst.rank(b)?.region.clone(), pair.dst),
        ));
    }
    Ok(())
}
