//! Logical KV copies, planning against a snapshot of rank mappings, and
//! completion after every reader and writer has drained.

mod estimate;
mod remap;
mod sharding;
pub use estimate::TransferEstimate;
use remap::remap;
pub use sharding::ContiguousShards;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
};

use keel_engine_protocol::profile::{ShardingRef, TransferPath};
use keel_transport::{
    Batch, Fabric, Loc, Notifier, Op, Peer, Piece, Priority, RegionKind, RegionRef, Status,
    SubmitOpts, Ticket, Transfer,
};

use crate::{
    KindId, LayoutError, Layouts, RankPlace, RegionId, RegionTopology, SlotRef, TopologyRegistry,
};

pub use keel_scheduling::kv::LogicalAnchor;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalCopy {
    pub kind: KindId,
    pub anchor: LogicalAnchor,
    pub src: SlotRef,
    pub dst: SlotRef,
}

/// One byte range in the rank's logical (padding-free) component stream.
/// Each active destination rank of each item must be covered exactly once.
/// Layouts with inactive ranks omit those ranks from the list.
#[derive(Clone, Copy, Debug)]
pub struct RankSlice {
    pub item: usize,
    pub src_rank: u32,
    pub src_offset: u64,
    pub dst_rank: u32,
    pub dst_offset: u64,
    pub len: u64,
}

/// Meaningful bytes in a model-sharded rank. A plain tail prefix is
/// expressed in the rank's padding-free stream. Packed multi-plane tails
/// use the registered packing and a complete rank mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankPayload {
    Whole,
    Inactive,
    TailPrefix(u64),
}

/// Independent work on a disjoint set of destination allocations.
pub enum TransferStep {
    Direct,
    Slices(Vec<RankSlice>),
    Custom(Box<dyn CustomTransferOp>),
}

/// The registry calls one planner for each directed (kind, source, destination)
/// group. Planning must be side-effect free. All groups are validated before
/// submission, including the handoff group of a replica admission.
pub trait TransferPlanner: Send + Sync {
    fn name(&self) -> &str;
    fn can_transfer(&self, kind: KindId, src: &RegionTopology, dst: &RegionTopology) -> bool;
    /// Select valid rank bytes independently from the emitted slices. All
    /// declared destinations must be filled, including every active shard.
    /// Called only for sliced routes, after resolving grant ownership.
    fn rank_payload(
        &self,
        _copy: &LogicalCopy,
        _topology: &RegionTopology,
        _rank: &RankPlace,
    ) -> Result<RankPayload, LayoutError> {
        Ok(RankPayload::Whole)
    }
    fn plan(
        &self,
        items: &[&LogicalCopy],
        src: &RegionTopology,
        dst: &RegionTopology,
    ) -> Result<TransferStep, LayoutError>;
}

/// The rank partition is preserved. SlotMajor and LayerMajor strides may differ.
#[derive(Debug, Default)]
pub struct DirectCopyPlanner;

impl TransferPlanner for DirectCopyPlanner {
    fn name(&self) -> &str {
        "direct"
    }

    fn can_transfer(&self, _: KindId, src: &RegionTopology, dst: &RegionTopology) -> bool {
        let (Ok(from), Ok(to)) = (src.sharding(), dst.sharding()) else {
            return false;
        };
        if from.replicated != to.replicated {
            return false;
        }
        if from.replicated {
            return from.rank_groups.is_empty()
                && to.rank_groups.is_empty()
                && src
                    .ranks
                    .first()
                    .zip(dst.ranks.first())
                    .is_some_and(|(a, b)| a.geometry.compatible(&b.geometry));
        }
        from.rank_groups == to.rank_groups
            && src.ranks.len() == dst.ranks.len()
            && src
                .ranks
                .iter()
                .zip(&dst.ranks)
                .all(|(a, b)| a.rank == b.rank)
    }

    fn plan(
        &self,
        _: &[&LogicalCopy],
        _: &RegionTopology,
        _: &RegionTopology,
    ) -> Result<TransferStep, LayoutError> {
        Ok(TransferStep::Direct)
    }
}

/// A complete, validated, single-use batch. The registration snapshots keep
/// in-flight copies bound to their original backing across region retirement.
#[derive(Default)]
pub struct TransferPlan {
    ops: Vec<Op>,
    custom: Vec<Box<dyn CustomTransferOp>>,
    mappings: TopologyRegistry,
}

impl TransferPlan {
    #[cfg(test)]
    pub(crate) fn custom_for_test(op: Box<dyn CustomTransferOp>) -> Self {
        Self {
            custom: vec![op],
            ..Self::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty() && self.custom.is_empty()
    }

    /// Fabric portion, in submission order. Custom operations are independent.
    pub fn fabric_ops(&self) -> &[Op] {
        &self.ops
    }
}

/// One ordered wave of a chunked prefix transfer.
pub struct TransferWave {
    /// Exclusive upper logical page index covered through this wave.
    pub end_page: u32,
    /// Number of distinct logical pages carried by this wave.
    pub pages: u32,
    /// Validated single-use batch for this wave.
    pub plan: TransferPlan,
}

/// Ordered sequence of validated prefix transfer waves built from a single
/// consistent `TopologyRegistry` snapshot after whole-batch aliasing checks.
#[derive(Default)]
pub struct ChunkedTransferPlan {
    pub waves: VecDeque<TransferWave>,
    /// True when any source rank in the plan reads from file-backed (NVMe/CFS)
    /// or host memory rather than GPU device memory.
    pub cold_source: bool,
    /// Total distinct logical pages covered across all waves.
    pub total_pages: u32,
}

impl ChunkedTransferPlan {
    pub fn is_empty(&self) -> bool {
        self.waves.is_empty()
    }
}

/// Counts distinct non-noop logical pages (`LogicalAnchor::Page`) in a copy list.
pub(crate) fn distinct_page_copies(items: &[LogicalCopy]) -> u32 {
    let mut pages = HashSet::new();
    for item in items {
        if item.src != item.dst
            && let LogicalAnchor::Page { index } = item.anchor
        {
            pages.insert(index);
        }
    }
    pages.len().min(u32::MAX as usize) as u32
}

fn is_cold_region(region: &RegionRef) -> bool {
    match region {
        RegionRef::Local(r) => matches!(r.kind(), RegionKind::File | RegionKind::Host),
        RegionRef::Remote(r) => matches!(r.desc().kind, RegionKind::File | RegionKind::Host),
    }
}

/// Detect write/write and read/write conflicts before operations may run in
/// parallel. A variable descriptor's payload range also needs checking because
/// descriptor indices have no arithmetic relationship to byte addresses.
fn check_accesses(items: &[LogicalCopy]) -> Result<(), LayoutError> {
    // Fixed-slot copies between distinct regions cannot alias a source.
    // A unique set of low bits proves unique destination indices even when
    // the allocator returns a fragmented batch. Collisions are inconclusive
    // and take the exact path below. Long runs use strict monotonicity.
    if let Some(first) = items.first()
        && first.src.region != first.dst.region
    {
        let fixed = |c: &LogicalCopy| {
            c.src.region == first.src.region
                && c.dst.region == first.dst.region
                && c.src.span.is_none()
                && c.dst.span.is_none()
                && !matches!(
                    c.anchor,
                    LogicalAnchor::Tail {
                        valid_tokens: 0,
                        ..
                    }
                )
        };
        if items.len() <= 256 {
            let mut seen = [0u64; 4];
            if items.iter().all(|c| {
                let i = c.dst.index;
                let word = &mut seen[((i >> 6) & 3) as usize];
                let bit = 1u64 << (i & 63);
                let fresh = (*word & bit) == 0;
                *word |= bit;
                fresh && fixed(c)
            }) {
                return Ok(());
            }
        } else {
            let ascending = items
                .last()
                .is_some_and(|last| last.dst.index > first.dst.index);
            if items.iter().all(fixed)
                && items.windows(2).all(|pair| {
                    if ascending {
                        pair[0].dst.index < pair[1].dst.index
                    } else {
                        pair[0].dst.index > pair[1].dst.index
                    }
                })
            {
                return Ok(());
            }
        }
    }
    let mut writes = HashSet::with_capacity(items.len());
    let mut spans = Vec::new();
    for item in items {
        if let LogicalAnchor::Tail {
            valid_tokens: 0, ..
        } = item.anchor
        {
            return Err(LayoutError::InvalidPlan("empty partial page"));
        }
        if item.src == item.dst {
            continue;
        }
        if !writes.insert((item.dst.region, item.dst.index)) {
            return Err(LayoutError::InvalidPlan("duplicate destination"));
        }
        match (item.src.span, item.dst.span) {
            (Some(src), Some(dst)) => {
                let writable_tail = matches!(item.anchor, LogicalAnchor::Tail { .. })
                    && src.capacity > 0
                    && src.capacity == dst.capacity;
                if (src.len == 0 && !writable_tail)
                    || src.len > src.capacity
                    || src.len > dst.capacity
                    || dst.len > dst.capacity
                {
                    return Err(LayoutError::InvalidPlan("invalid span length or capacity"));
                }
                for (region, span, write) in
                    [(item.src.region, src, false), (item.dst.region, dst, true)]
                {
                    let end = span
                        .offset
                        .checked_add(span.capacity)
                        .ok_or(LayoutError::InvalidPlan("span end overflow"))?;
                    spans.push((region, span.offset, end, write));
                }
            }
            (None, None) => {}
            _ => return Err(LayoutError::InvalidPlan("mismatched storage classes")),
        }
    }
    if items
        .iter()
        .any(|c| writes.contains(&(c.src.region, c.src.index)))
    {
        return Err(LayoutError::InvalidPlan(
            "overlapping source and destination",
        ));
    }
    spans.sort_unstable();
    let (mut previous, mut read_end, mut write_end) = (None, 0, 0);
    for (id, start, end, write) in spans {
        if previous != Some(id) {
            (previous, read_end, write_end) = (Some(id), 0, 0);
        }
        if start < write_end || (write && start < read_end) {
            return Err(LayoutError::InvalidPlan("overlapping byte ranges"));
        }
        if write {
            write_end = end;
        } else {
            read_end = read_end.max(end);
        }
    }
    Ok(())
}

// Direct I/O checks each physical extent, even when their concatenation
// is aligned. A model planner can introduce new boundaries via Loc::slice.
fn validate_file_extents(loc: &Loc) -> Result<(), LayoutError> {
    let align = match loc.region() {
        RegionRef::Local(region) if region.kind() == RegionKind::File => region.align(),
        RegionRef::Remote(region) if region.desc().kind == RegionKind::File => region.desc().align,
        _ => return Ok(()),
    };
    check_alignment(loc, align)
}

fn check_alignment(loc: &Loc, align: u32) -> Result<(), LayoutError> {
    let aligned = |n: u64| n.is_multiple_of(u64::from(align));
    let (start, len) = loc.window();
    if !aligned(start)
        || !aligned(len)
        || !loc.pieces().iter().all(|p| match p {
            Piece::Pages {
                base, stride, len, ..
            } => aligned(*base) && aligned(*stride) && aligned(*len),
            Piece::Span { offset, len } => aligned(*offset) && aligned(*len),
            Piece::Extents(entries) => entries
                .iter()
                .all(|&(off, len)| aligned(off) && aligned(len)),
        })
    {
        return Err(LayoutError::InvalidPlan("unaligned file copy extent"));
    }
    Ok(())
}

/// All direct groups can share a single Fabric move. Remote files require
/// execution on the file-owning peer, grouped by that peer's identity.
fn route(transfers: Vec<Transfer>) -> Result<Vec<Op>, LayoutError> {
    let mut direct = Vec::new();
    let mut files = BTreeMap::<String, (Peer, Vec<Transfer>)>::new();
    for transfer in transfers {
        let mut peer = None;
        for loc in transfer.src.loc().into_iter().chain(&transfer.dsts) {
            validate_file_extents(loc)?;
            if let RegionRef::Remote(r) = loc.region()
                && r.desc().kind == RegionKind::File
            {
                peer = Some(r.peer().clone());
            }
        }
        if let Some(peer) = peer {
            files
                .entry(peer.name().to_owned())
                .or_insert_with(|| (peer, Vec::new()))
                .1
                .push(transfer);
        } else {
            direct.push(transfer);
        }
    }
    let mut ops = Vec::with_capacity(usize::from(!direct.is_empty()) + files.len());
    if !direct.is_empty() {
        ops.push(Op::moves(direct));
    }
    ops.extend(
        files
            .into_values()
            .map(|(peer, group)| Op::remote_copy(peer, group)),
    );
    Ok(ops)
}

/// A negotiated direction between immutable registrations. Bounds and
/// dynamic model constraints are checked for the actual grant at planning.
pub enum TransferRoute {
    Direct,
    Model(Arc<dyn TransferPlanner>),
}

impl Layouts {
    /// Resolve the same directed plugin used for execution. Model callbacks
    /// run without registry locks, even when a mapping is retired concurrently.
    pub fn probe(
        &self,
        kind: KindId,
        src: &RegionTopology,
        dst: &RegionTopology,
    ) -> Result<TransferRoute, LayoutError> {
        if !src.is_active() || !dst.is_active() {
            return Err(LayoutError::InvalidPlan("inactive transfer endpoint"));
        }
        self.resolve_route(kind, src, dst)
    }

    fn resolve_route(
        &self,
        kind: KindId,
        src: &RegionTopology,
        dst: &RegionTopology,
    ) -> Result<TransferRoute, LayoutError> {
        let from = src.sharding()?;
        let to = dst.sharding()?;
        let incompatible = || LayoutError::Incompatible(src.id, dst.id);
        let path = ShardingRef::from(from)
            .path_to(ShardingRef::from(to), || {
                sharding::width(src).zip(sharding::width(dst))
            })
            .ok_or_else(incompatible)?;
        let TransferPath::Planned(name) = path else {
            return DirectCopyPlanner
                .can_transfer(kind, src, dst)
                .then_some(TransferRoute::Direct)
                .ok_or_else(incompatible);
        };
        let planner = self
            .planners
            .read()
            .get(name)
            .cloned()
            .ok_or_else(|| LayoutError::MissingPlanner(name.to_owned()))?;
        if !planner.can_transfer(kind, src, dst) {
            return Err(incompatible());
        }
        Ok(TransferRoute::Model(planner))
    }

    pub fn plan(&self, items: &[LogicalCopy]) -> Result<TransferPlan, LayoutError> {
        self.plan_push(items, &[])
    }

    /// A striped push is valid only under a matching Decode fanout grant.
    /// Keep ordinary writes fully replicated, including tail pages and state.
    pub fn plan_push(
        &self,
        items: &[LogicalCopy],
        striped_kinds: &[KindId],
    ) -> Result<TransferPlan, LayoutError> {
        if items.is_empty() {
            return Ok(TransferPlan::default());
        }
        check_accesses(items)?;
        let active: Vec<&LogicalCopy> = items.iter().filter(|item| item.src != item.dst).collect();
        if active.is_empty() {
            return Ok(TransferPlan::default());
        }
        // Take one consistent view, then release the lock before entering model code.
        let snapshot = self.snapshot(active.iter().flat_map(|c| [c.src.region, c.dst.region]))?;
        let mut classes = BTreeMap::new();
        self.plan_with_snapshot(&active, striped_kinds, &snapshot, &mut classes)
    }

    /// Splits a prefix load into ascending logical-page waves of at most
    /// `wave_pages` distinct pages while validating whole-batch aliasing,
    /// bounds, sharding, and file alignment against a single `TopologyRegistry`
    /// snapshot before any DMA is submitted.
    pub fn plan_chunked(
        &self,
        items: &[LogicalCopy],
        wave_pages: u32,
    ) -> Result<ChunkedTransferPlan, LayoutError> {
        if items.is_empty() {
            return Ok(ChunkedTransferPlan::default());
        }
        check_accesses(items)?;
        let mut page_items: Vec<(u32, &LogicalCopy)> = Vec::new();
        let mut non_page_items: Vec<&LogicalCopy> = Vec::new();
        let mut region_ids = Vec::with_capacity(items.len() * 2);
        let mut src_regions = HashSet::new();
        for item in items {
            if item.src == item.dst {
                continue;
            }
            region_ids.push(item.src.region);
            region_ids.push(item.dst.region);
            src_regions.insert(item.src.region);
            match item.anchor {
                LogicalAnchor::Page { index } => page_items.push((index, item)),
                LogicalAnchor::Tail { .. } | LogicalAnchor::State { .. } => {
                    non_page_items.push(item);
                }
            }
        }
        if page_items.is_empty() && non_page_items.is_empty() {
            return Ok(ChunkedTransferPlan::default());
        }

        // Preserve relative order within the same logical page while enforcing
        // strictly non-decreasing logical page order across waves.
        page_items.sort_by_key(|&(page, _)| page);

        let snapshot = self.snapshot(region_ids)?;
        let mut cold_source = false;
        for src_id in src_regions {
            let topo = snapshot.get(src_id)?;
            if topo.ranks.iter().any(|r| is_cold_region(&r.region)) {
                cold_source = true;
                break;
            }
        }

        let wave_cap = if wave_pages == 0 {
            usize::MAX
        } else {
            wave_pages as usize
        };

        let mut raw_waves: Vec<(u32, u32, Vec<&LogicalCopy>)> = Vec::new();
        let mut total_pages: u32 = 0;
        let mut idx = 0usize;
        while idx < page_items.len() {
            let mut wave_copies = Vec::new();
            let mut distinct = 0usize;
            let mut last_page = 0u32;
            while idx < page_items.len() {
                let page = page_items[idx].0;
                if distinct == wave_cap {
                    break;
                }
                // Keep all EveryPage/Boundary copies belonging to `page` in one wave.
                while idx < page_items.len() && page_items[idx].0 == page {
                    wave_copies.push(page_items[idx].1);
                    idx += 1;
                }
                distinct += 1;
                last_page = page;
            }
            let pages_u32 = distinct as u32;
            total_pages = total_pages.saturating_add(pages_u32);
            raw_waves.push((last_page.saturating_add(1), pages_u32, wave_copies));
        }
        if !non_page_items.is_empty() {
            if let Some(last) = raw_waves.last_mut() {
                last.2.extend(non_page_items);
            } else {
                raw_waves.push((0, 0, non_page_items));
            }
        }

        let mut classes = BTreeMap::new();
        let mut waves = VecDeque::with_capacity(raw_waves.len());
        for (end_page, pages, copies) in raw_waves {
            let plan = self.plan_with_snapshot(&copies, &[], &snapshot, &mut classes)?;
            if !plan.is_empty() {
                waves.push_back(TransferWave {
                    end_page,
                    pages,
                    plan,
                });
            }
        }
        Ok(ChunkedTransferPlan {
            waves,
            cold_source,
            total_pages,
        })
    }

    fn plan_with_snapshot(
        &self,
        items: &[&LogicalCopy],
        striped_kinds: &[KindId],
        snapshot: &TopologyRegistry,
        classes: &mut BTreeMap<RegionId, (KindId, bool)>,
    ) -> Result<TransferPlan, LayoutError> {
        let mut groups = BTreeMap::new();
        for &item in items {
            if item.src != item.dst {
                groups
                    .entry((item.kind, item.src.region, item.dst.region))
                    .or_insert_with(Vec::new)
                    .push(item);
            }
        }
        if groups.is_empty() {
            return Ok(TransferPlan::default());
        }

        let mut moves = Vec::new();
        let mut stripes = Stripes::default();
        let mut custom = Vec::new();
        for ((kind, src_id, dst_id), copies) in groups {
            let src = snapshot.get(src_id)?;
            let dst = snapshot.get(dst_id)?;
            for id in [src_id, dst_id] {
                let class = (kind, copies[0].src.span.is_some());
                if classes.insert(id, class).is_some_and(|old| old != class) {
                    return Err(LayoutError::InvalidPlan(
                        "mixed component kinds or storage in one region",
                    ));
                }
            }
            let from = src.sharding()?;
            let to = dst.sharding()?;
            let grouped = !from.rank_groups.is_empty() || !to.rank_groups.is_empty();
            if grouped
                && copies
                    .iter()
                    .any(|c| matches!(c.anchor, LogicalAnchor::State { .. }))
            {
                return Err(LayoutError::InvalidPlan(
                    "rank groups require page or tail copies",
                ));
            }
            check_bounds(src, copies.iter().map(|c| c.src))?;
            check_bounds(dst, copies.iter().map(|c| c.dst))?;
            let striped = striped_kinds.contains(&kind);
            if let TransferRoute::Model(planner) = self.resolve_route(kind, src, dst)? {
                if striped {
                    return Err(LayoutError::InvalidPlan(
                        "striping requires a direct layout",
                    ));
                }
                match planner.plan(&copies, src, dst)? {
                    TransferStep::Direct => {
                        if !DirectCopyPlanner.can_transfer(kind, src, dst) {
                            return Err(LayoutError::Incompatible(src_id, dst_id));
                        }
                    }
                    TransferStep::Slices(slices) => {
                        remap(planner.as_ref(), &copies, src, dst, slices, &mut moves)?;
                        continue;
                    }
                    TransferStep::Custom(_) if grouped => {
                        return Err(LayoutError::InvalidPlan(
                            "grouped transfers require explicit rank mappings",
                        ));
                    }
                    TransferStep::Custom(op) => {
                        custom.push(op);
                        continue;
                    }
                }
            }
            let mut ordinary = copies;
            if striped {
                let (pages, rest): (Vec<_>, Vec<_>) = ordinary
                    .into_iter()
                    .partition(|c| matches!(c.anchor, LogicalAnchor::Page { .. }));
                if !pages.is_empty() {
                    stripe_push(src, dst, &pages, &mut moves)?;
                }
                if rest.is_empty() {
                    continue;
                }
                ordinary = rest;
            }
            direct(
                &ordinary,
                src,
                dst,
                &mut moves,
                &mut stripes,
                self.p2p.get().map(Vec::as_slice).unwrap_or_default(),
            )?;
        }
        let mut ops = route(moves)?;
        if !stripes.reads.is_empty() {
            let dependency = ops.len() as u32;
            ops.push(Op::moves(stripes.reads));
            ops.push(Op::moves(stripes.broadcasts).after(&[dependency]));
        }
        Ok(TransferPlan {
            ops,
            custom,
            mappings: snapshot.clone(),
        })
    }
}

/// The absolute logical page selects the same rail across independently
/// submitted grants, even when physical slot allocation is fragmented.
fn stripe_push(
    src: &RegionTopology,
    dst: &RegionTopology,
    pages: &[&LogicalCopy],
    moves: &mut Vec<Transfer>,
) -> Result<(), LayoutError> {
    let tp = dst.ranks.len();
    if tp < 2
        || !src.sharding()?.replicated
        || !dst.sharding()?.replicated
        || src.ranks.len() != tp
        || !src.ranks.iter().zip(&dst.ranks).all(|(a, b)| {
            a.rank == b.rank
                && a.geometry.compatible(&b.geometry)
                && matches!(
                    (&a.region, &b.region),
                    (RegionRef::Local(_), RegionRef::Remote(_))
                )
        })
    {
        return Err(LayoutError::Incompatible(src.id, dst.id));
    }
    let mut rails = vec![(Vec::new(), Vec::new()); tp];
    for page in pages {
        let LogicalAnchor::Page { index } = page.anchor else {
            unreachable!()
        };
        if page.src.span.is_some() {
            return Err(LayoutError::InvalidPlan("striping requires fixed pages"));
        }
        let (from, to) = &mut rails[index as usize % tp];
        from.push(page.src.index);
        to.push(page.dst.index);
    }
    for ((a, b), (from, to)) in src.ranks.iter().zip(&dst.ranks).zip(rails) {
        if !from.is_empty() && a.geometry.page_bytes() != 0 {
            moves.push(Transfer::new(
                a.geometry.loc(a.region.clone(), &Arc::from(from)),
                b.geometry.loc(b.region.clone(), &Arc::from(to)),
            ));
        }
    }
    Ok(())
}

impl Layouts {
    /// Complete a committed push using local copies only. The caller holds
    /// the destination lease until this entire batch has drained.
    pub fn plan_fanout(&self, pages: &[(u32, SlotRef)]) -> Result<TransferPlan, LayoutError> {
        let mappings = self.snapshot(pages.iter().map(|(_, slot)| slot.region))?;
        let mut groups = BTreeMap::new();
        let mut seen = HashSet::new();
        for &(index, slot) in pages {
            if slot.span.is_some() || !seen.insert((slot.region, slot.index)) {
                return Err(LayoutError::InvalidPlan("invalid fanout slot"));
            }
            groups
                .entry(slot.region)
                .or_insert_with(Vec::new)
                .push((index, slot));
        }
        let mut moves = Vec::new();
        for (id, slots) in groups {
            let dst = mappings.get(id)?;
            let tp = dst.ranks.len();
            if tp < 2
                || !dst.sharding()?.replicated
                || !dst
                    .ranks
                    .iter()
                    .all(|r| matches!(r.region, RegionRef::Local(_)))
            {
                return Err(LayoutError::InvalidPlan("expected local replicated target"));
            }
            check_bounds(dst, slots.iter().map(|&(_, s)| s))?;
            let mut rails = vec![Vec::new(); tp];
            for (index, slot) in slots {
                rails[index as usize % tp].push(slot.index);
            }
            for (owner, slots) in dst.ranks.iter().zip(rails) {
                if slots.is_empty() || owner.geometry.page_bytes() == 0 {
                    continue;
                }
                let slots = Arc::from(slots);
                let local = |r: &RankPlace| r.geometry.loc(r.region.clone(), &slots);
                moves.push(Transfer::fanout(
                    local(owner),
                    dst.ranks
                        .iter()
                        .filter(|r| r.rank != owner.rank)
                        .map(local)
                        .collect(),
                ));
            }
        }
        Ok(TransferPlan {
            ops: route(moves)?,
            mappings,
            custom: Vec::new(),
        })
    }
}

fn check_bounds(
    topology: &RegionTopology,
    slots: impl Iterator<Item = SlotRef>,
) -> Result<(), LayoutError> {
    let groups = &topology.sharding()?.rank_groups;
    if !groups.is_empty() {
        // Each rank only needs space for its own group. A high virtual slot
        // on one group does not constrain the capacity of a different group.
        let mut largest = vec![None; groups.len()];
        for slot in slots {
            if slot.span.is_some() {
                return Err(LayoutError::InvalidPlan("rank groups require fixed slots"));
            }
            let entry = &mut largest[slot.index as usize % groups.len()];
            if entry.is_none_or(|s: SlotRef| s.index < slot.index) {
                *entry = Some(slot);
            }
        }
        for (group, slot) in groups.iter().zip(largest) {
            let Some(slot) = slot else {
                continue;
            };
            let physical = topology.physical_index(slot.index)?;
            for &id in group {
                let rank = topology.rank(id)?;
                if rank.geometry.parts().is_empty()
                    || physical
                        .checked_add(1)
                        .is_none_or(|n| rank.geometry.extent(rank.backing_bytes(), n).is_err())
                {
                    return Err(LayoutError::OutOfBounds(slot, rank.rank));
                }
            }
        }
        return Ok(());
    }
    let mut largest = None;
    let mut limit = 0;
    for slot in slots {
        let end = slot
            .span
            .map_or(u64::from(slot.index) + 1, |s| s.offset + s.capacity);
        if largest.is_some_and(|s: SlotRef| s.span.is_some() != slot.span.is_some()) {
            return Err(LayoutError::InvalidPlan("mixed storage in one region"));
        }
        if end > limit {
            largest = Some(slot);
            limit = end;
        }
    }
    if let Some(slot) = largest {
        for rank in &topology.ranks {
            let fits = if slot.span.is_some() {
                limit <= rank.backing_bytes()
            } else {
                u32::try_from(limit).is_ok_and(|n| {
                    !rank.geometry.parts().is_empty()
                        && rank.geometry.extent(rank.backing_bytes(), n).is_ok()
                })
            };
            if !fits {
                return Err(LayoutError::OutOfBounds(slot, rank.rank));
            }
        }
    }
    Ok(())
}

// Imported rank descriptors carry geometry and sharding. The local
// endpoint supplies the negotiated packing for the same cache domain.
fn copy_planar_tail(
    a: &RankPlace,
    b: &RankPlace,
    src_slot: u32,
    dst_slot: u32,
    valid_tokens: u32,
    out: &mut Vec<Transfer>,
) -> Result<bool, LayoutError> {
    let fmt = match (a.planar_tail.as_ref(), b.planar_tail.as_ref()) {
        (None, None) => return Ok(false),
        (Some(x), Some(y)) if x != y => {
            return Err(LayoutError::InvalidPlan("inconsistent tail packing"));
        }
        (Some(fmt), _) | (_, Some(fmt)) => fmt,
    };
    if valid_tokens >= fmt.page_tokens || !a.geometry.compatible(&b.geometry) {
        return Err(LayoutError::InvalidPlan("invalid planar tail extent"));
    }
    let (src, dst) = fmt
        .tail_extents(&a.geometry, src_slot, &b.geometry, dst_slot, valid_tokens)
        .ok_or(LayoutError::InvalidPlan("invalid planar page geometry"))?;
    if !src.is_empty() {
        out.push(Transfer::new(
            Loc::extents(a.region.clone(), Arc::from(src)),
            Loc::extents(b.region.clone(), Arc::from(dst)),
        ));
    }
    Ok(true)
}

fn copy_planar_tail_fanout(
    src_rank: &RankPlace,
    dst_ranks: &[RankPlace],
    src_slot: u32,
    dst_slot: u32,
    valid_tokens: u32,
    out: &mut Vec<Transfer>,
) -> Result<(), LayoutError> {
    if dst_ranks.is_empty() {
        return Err(LayoutError::InvalidPlan("missing destination ranks"));
    }
    let mut fmt = src_rank.planar_tail.as_ref();
    for b in dst_ranks {
        match (src_rank.planar_tail.as_ref(), b.planar_tail.as_ref()) {
            (None, None) => {
                return Err(LayoutError::InvalidPlan("missing rank tail packing"));
            }
            (Some(x), Some(y)) if x != y => {
                return Err(LayoutError::InvalidPlan("inconsistent tail packing"));
            }
            (Some(f), _) | (_, Some(f)) => {
                if fmt.replace(f).is_some_and(|prev| prev != f) {
                    return Err(LayoutError::InvalidPlan("inconsistent tail packing"));
                }
            }
        }
    }
    let fmt = fmt.ok_or(LayoutError::InvalidPlan("missing rank tail packing"))?;
    if valid_tokens >= fmt.page_tokens {
        return Err(LayoutError::InvalidPlan("invalid planar tail extent"));
    }
    for b in dst_ranks {
        if !src_rank.geometry.compatible(&b.geometry) {
            return Err(LayoutError::InvalidPlan("invalid planar tail extent"));
        }
    }
    let mut src_extents: Option<Arc<[(u64, u64)]>> = None;
    let mut dst_locs = Vec::with_capacity(dst_ranks.len());
    for b in dst_ranks {
        let (s_ext, d_ext) = fmt
            .tail_extents(
                &src_rank.geometry,
                src_slot,
                &b.geometry,
                dst_slot,
                valid_tokens,
            )
            .ok_or(LayoutError::InvalidPlan("invalid planar page geometry"))?;
        if s_ext.is_empty() {
            return Ok(());
        }
        if src_extents.is_none() {
            src_extents = Some(Arc::from(s_ext));
        }
        dst_locs.push(Loc::extents(b.region.clone(), Arc::from(d_ext)));
    }
    if let Some(s_ext) = src_extents {
        let src_loc = Loc::extents(src_rank.region.clone(), s_ext);
        if dst_locs.len() == 1 {
            out.push(Transfer::new(src_loc, dst_locs.pop().unwrap()));
        } else {
            out.push(Transfer::fanout(src_loc, dst_locs));
        }
    }
    Ok(())
}

#[derive(Default)]
struct Stripes {
    reads: Vec<Transfer>,
    broadcasts: Vec<Transfer>,
}

// The consumer owns the fan-out. A push cannot issue local copies on its peer.
fn can_stripe(src: &RegionTopology, dst: &RegionTopology, p2p: &[Vec<bool>]) -> bool {
    use keel_transport::RegionInfo;
    let mut devices = Vec::new();
    for (a, b) in src.ranks.iter().zip(&dst.ranks) {
        let (RegionRef::Remote(remote), RegionRef::Local(local)) = (&a.region, &b.region) else {
            return false;
        };
        match (remote.desc().kind, local.info()) {
            (RegionKind::Host, RegionInfo::Host { .. }) => (),
            (RegionKind::Device, RegionInfo::Device { gpu, .. }) => devices.push(gpu as usize),
            _ => return false,
        }
    }
    devices.is_empty()
        || (devices.len() == dst.ranks.len()
            && devices.iter().all(|&a| {
                devices
                    .iter()
                    .all(|&b| a == b || p2p.get(a).and_then(|row| row.get(b)) == Some(&true))
            }))
}

impl Stripes {
    fn pages(
        &mut self,
        src: &RegionTopology,
        dst: &RegionTopology,
        sources: &[u32],
        targets: &[u32],
    ) -> Result<(), LayoutError> {
        let tp = dst.ranks.len();
        let mut first = HashMap::with_capacity(sources.len());
        let mut rails = vec![(Vec::new(), Vec::new()); tp];
        for (&source, &target) in sources.iter().zip(targets) {
            let rail = first.len() % tp;
            match first.entry(source) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert((rail, target));
                    rails[rail].0.push(source);
                    rails[rail].1.push(target);
                }
                std::collections::hash_map::Entry::Occupied(entry) => {
                    // Read only the primary copy produced by the remote phase.
                    let &(owner, primary) = entry.get();
                    let rank = &dst.ranks[owner];
                    if rank.geometry.page_bytes() != 0 {
                        let target = Arc::from([target]);
                        self.broadcasts.push(Transfer::fanout(
                            rank.geometry
                                .loc(rank.region.clone(), &Arc::from([primary])),
                            dst.ranks
                                .iter()
                                .map(|r| r.geometry.loc(r.region.clone(), &target))
                                .collect(),
                        ));
                    }
                }
            }
        }
        for (r, (a, b)) in src.ranks.iter().zip(&dst.ranks).enumerate() {
            if !a.geometry.compatible(&b.geometry) {
                return Err(LayoutError::Incompatible(src.id, dst.id));
            }
            let (sources, targets) = std::mem::take(&mut rails[r]);
            if a.geometry.page_bytes() == 0 || sources.is_empty() {
                continue;
            }
            let targets = Arc::from(targets);
            let local = |rank: &RankPlace| rank.geometry.loc(rank.region.clone(), &targets);
            self.reads.push(Transfer::new(
                a.geometry.loc(a.region.clone(), &Arc::from(sources)),
                local(b),
            ));
            self.broadcasts.push(Transfer::fanout(
                local(b),
                dst.ranks
                    .iter()
                    .filter(|other| other.rank != b.rank)
                    .map(local)
                    .collect(),
            ));
        }
        Ok(())
    }
}

fn direct(
    items: &[&LogicalCopy],
    src: &RegionTopology,
    dst: &RegionTopology,
    out: &mut Vec<Transfer>,
    stripes: &mut Stripes,
    p2p: &[Vec<bool>],
) -> Result<(), LayoutError> {
    let from = src.sharding()?;
    let to = dst.sharding()?;
    let groups = &from.rank_groups;
    if !groups.is_empty() {
        let mut batches = BTreeMap::<_, (Vec<u32>, Vec<u32>)>::new();
        for item in items {
            let key = (
                item.src.index as usize % groups.len(),
                item.dst.index as usize % groups.len(),
            );
            if let LogicalAnchor::Tail { valid_tokens, .. } = item.anchor {
                let mut handled = None;
                for (&a, &b) in groups[key.0].iter().zip(&groups[key.1]) {
                    let planar = copy_planar_tail(
                        src.rank(a)?,
                        dst.rank(b)?,
                        src.physical_index(item.src.index)?,
                        dst.physical_index(item.dst.index)?,
                        valid_tokens,
                        out,
                    )?;
                    if handled.replace(planar).is_some_and(|prev| prev != planar) {
                        return Err(LayoutError::InvalidPlan(
                            "mixed tail packing in a rank group",
                        ));
                    }
                }
                if handled == Some(true) {
                    continue;
                }
            }
            let (sources, destinations) = batches.entry(key).or_default();
            sources.push(src.physical_index(item.src.index)?);
            destinations.push(dst.physical_index(item.dst.index)?);
        }
        for ((from, to), (sources, destinations)) in batches {
            let sources = Arc::from(sources);
            let destinations = Arc::from(destinations);
            for (&a, &b) in groups[from].iter().zip(&groups[to]) {
                let (source, target) = (src.rank(a)?, dst.rank(b)?);
                if !source.geometry.compatible(&target.geometry) {
                    return Err(LayoutError::Incompatible(src.id, dst.id));
                }
                if source.geometry.page_bytes() != 0 {
                    out.push(Transfer::new(
                        source.geometry.loc(source.region.clone(), &sources),
                        target.geometry.loc(target.region.clone(), &destinations),
                    ));
                }
            }
        }
    } else if items[0].src.span.is_some() {
        if from.replicated || to.replicated {
            return Err(LayoutError::InvalidPlan("replication requires fixed pages"));
        }
        let mut sources = Vec::with_capacity(items.len());
        let mut destinations = Vec::with_capacity(items.len());
        for item in items {
            let (s, d) = (item.src.span.unwrap(), item.dst.span.unwrap());
            let len = span_len(s);
            sources.push((s.offset, len));
            destinations.push((d.offset, len));
        }
        let sources: Arc<[_]> = sources.into();
        let destinations: Arc<[_]> = destinations.into();
        let location = |rank: &RankPlace, ranges: &Arc<[(u64, u64)]>| {
            if let [(offset, len)] = **ranges {
                Loc::span(rank.region.clone(), offset, len)
            } else {
                Loc::extents(rank.region.clone(), ranges.clone())
            }
        };
        for (a, b) in src.ranks.iter().zip(&dst.ranks) {
            out.push(Transfer::new(
                location(a, &sources),
                location(b, &destinations),
            ));
        }
    } else {
        let replicated = from.replicated && to.replicated;
        let same_ranks = src.ranks.len() == dst.ranks.len()
            && src
                .ranks
                .iter()
                .zip(&dst.ranks)
                .all(|(a, b)| a.rank == b.rank);
        let mut sources = Vec::with_capacity(items.len());
        let mut destinations = Vec::with_capacity(items.len());
        let has_planar = src
            .ranks
            .iter()
            .chain(&dst.ranks)
            .any(|rank| rank.planar_tail.is_some());
        for item in items {
            if has_planar && let LogicalAnchor::Tail { valid_tokens, .. } = item.anchor {
                if replicated && !same_ranks {
                    copy_planar_tail_fanout(
                        &src.ranks[0],
                        &dst.ranks,
                        item.src.index,
                        item.dst.index,
                        valid_tokens,
                        out,
                    )?;
                } else {
                    for (a, b) in src.ranks.iter().zip(&dst.ranks) {
                        if !copy_planar_tail(
                            a,
                            b,
                            item.src.index,
                            item.dst.index,
                            valid_tokens,
                            out,
                        )? {
                            return Err(LayoutError::InvalidPlan("missing rank tail packing"));
                        }
                    }
                }
            } else {
                sources.push(item.src.index);
                destinations.push(item.dst.index);
            }
        }
        if replicated
            && same_ranks
            && src.ranks.len() > 1
            && sources.len() >= src.ranks.len()
            && can_stripe(src, dst, p2p)
        {
            return stripes.pages(src, dst, &sources, &destinations);
        }
        if !sources.is_empty() {
            let sources: Arc<[u32]> = sources.into();
            let destinations: Arc<[u32]> = destinations.into();
            if replicated && !same_ranks {
                let src_rank = &src.ranks[0];
                for b in &dst.ranks {
                    if !src_rank.geometry.compatible(&b.geometry) {
                        return Err(LayoutError::Incompatible(src.id, dst.id));
                    }
                }
                if src_rank.geometry.page_bytes() != 0 {
                    let src_loc = src_rank.geometry.loc(src_rank.region.clone(), &sources);
                    let mut dst_locs: Vec<Loc> = dst
                        .ranks
                        .iter()
                        .map(|b| b.geometry.loc(b.region.clone(), &destinations))
                        .collect();
                    if dst_locs.len() == 1 {
                        out.push(Transfer::new(src_loc, dst_locs.pop().unwrap()));
                    } else {
                        out.push(Transfer::fanout(src_loc, dst_locs));
                    }
                }
            } else {
                for (a, b) in src.ranks.iter().zip(&dst.ranks) {
                    if !a.geometry.compatible(&b.geometry) {
                        return Err(LayoutError::Incompatible(src.id, dst.id));
                    }
                    if a.geometry.page_bytes() != 0 {
                        out.push(Transfer::new(
                            a.geometry.loc(a.region.clone(), &sources),
                            b.geometry.loc(b.region.clone(), &destinations),
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

// An unsealed tail moves as a whole initialized reservation. Only Tail
// copies with matching capacities can pass check_accesses with zero length.
fn span_len(span: keel_pages::pool::Span) -> u64 {
    if span.len == 0 {
        span.capacity
    } else {
        span.len
    }
}

/// A plugin owns its submission through the last device or network access.
/// Report even immediate submission failures with `done.finish(Status::Failed)`.
/// Partial submission requires draining the submitted portion first. The
/// operation must retain its scratch buffers and handle concurrent cancellation.
pub trait CustomTransferOp: Send + Sync {
    /// Includes the model's temporary allocations, transforms and staging.
    fn estimate(&self) -> Option<TransferEstimate> {
        None
    }

    fn submit(self: Arc<Self>, fabric: Arc<Fabric>, priority: Priority, done: CompletionHandle);
    /// Request cancellation. Completion remains mandatory.
    fn cancel(&self);
}

/// A single-use terminal signal. A lost signal cannot permit reuse of a buffer.
#[must_use]
pub struct CompletionHandle {
    result: Arc<OnceLock<Status>>,
    notify: Notifier,
    // A worker can outlive the task that initiated the copy.
    hold: TopologyRegistry,
}

impl CompletionHandle {
    pub fn finish(self, status: Status) {
        let _ = self.result.set(status);
        self.notify.signal();
    }
}

impl Drop for CompletionHandle {
    fn drop(&mut self) {
        if self.result.get().is_none() {
            // Withhold completion. Only the owner can fence a peer whose
            // custom transform failed to provide its terminal acknowledgement.
            self.hold.quarantine();
            self.notify.signal();
        }
    }
}

struct CustomTicket {
    op: Arc<dyn CustomTransferOp>,
    result: Arc<OnceLock<Status>>,
}

/// A single terminal result for all work on a logical ticket.
#[must_use]
pub struct TransferTicket {
    mappings: TopologyRegistry,
    fabric: Option<Ticket>,
    custom: Vec<CustomTicket>,
    writes_local: bool,
    cancelled: AtomicBool,
    result: OnceLock<Status>,
}

impl TransferTicket {
    pub fn cancel(&self) {
        if self.result.get().is_some() || self.cancelled.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(ticket) = &self.fabric {
            ticket.cancel();
        }
        for ticket in &self.custom {
            if ticket.result.get().is_none()
                && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ticket.op.cancel()))
                    .is_err()
            {
                self.mappings.quarantine();
            }
        }
    }

    pub fn try_get(&self) -> Option<Status> {
        if let Some(&status) = self.result.get() {
            return Some(status);
        }
        let mut status = match &self.fabric {
            None => Status::Ok,
            Some(ticket) => {
                let status = ticket.try_get()?.status;
                if ticket.dma_unconfirmed() {
                    self.mappings.quarantine();
                    Status::Failed
                } else {
                    status
                }
            }
        };
        for ticket in &self.custom {
            let outcome = *ticket.result.get()?;
            if status == Status::Ok {
                status = outcome;
            }
        }
        Some(*self.result.get_or_init(|| {
            let active = self.mappings.is_active();
            if self.cancelled.load(Ordering::Acquire) {
                Status::Cancelled
            } else if !active {
                Status::Failed
            } else {
                status
            }
        }))
    }

    /// A failed transfer can leave a local registration exposed to remote
    /// DMA. Invalidate these regions before acknowledging failure to a pool.
    pub fn quarantined_regions(&self) -> impl Iterator<Item = RegionId> + '_ {
        self.mappings.quarantined_regions()
    }

    pub(crate) fn has_remote(&self) -> bool {
        self.mappings.has_remote()
    }

    pub fn touches(&self, regions: &[RegionId]) -> bool {
        self.mappings.touches(regions)
    }

    /// Whether any operation in this ticket writes into a local memory region.
    /// Outbound-only pushes only read local memory and cannot corrupt local KV
    /// slots if a remote peer stops responding.
    pub fn writes_local(&self) -> bool {
        self.writes_local
    }
}

/// Submission cannot partially fail at the caller boundary. Even an immediate
/// backend error follows the same completion path as asynchronously failed I/O.
pub struct TransferExecutor;

impl TransferExecutor {
    pub fn submit(
        fabric: &Arc<Fabric>,
        plan: TransferPlan,
        priority: Priority,
        notify: &Notifier,
    ) -> TransferTicket {
        let TransferPlan {
            ops,
            custom,
            mappings,
        } = plan;
        let writes_local = !custom.is_empty()
            || ops.iter().any(|op| match &op.kind {
                keel_transport::OpKind::Move(transfers)
                | keel_transport::OpKind::RemoteCopy { transfers, .. } => {
                    transfers.iter().any(|t| {
                        t.dsts
                            .iter()
                            .any(|loc| matches!(loc.region(), keel_transport::RegionRef::Local(_)))
                    })
                }
                keel_transport::OpKind::Notify { .. } => false,
            });
        let mut ticket = TransferTicket {
            fabric: None,
            mappings,
            custom: Vec::with_capacity(custom.len()),
            writes_local,
            cancelled: AtomicBool::new(false),
            result: OnceLock::new(),
        };
        if !ticket.mappings.is_active() {
            let _ = ticket.result.set(Status::Failed);
            notify.signal();
            return ticket;
        }
        if !ops.is_empty() {
            ticket.fabric = Some(fabric.submit(
                Batch::new(ops),
                SubmitOpts {
                    priority,
                    notify: Some(notify.clone()),
                    ..SubmitOpts::default()
                },
            ));
        }
        for op in custom {
            let op: Arc<dyn CustomTransferOp> = op.into();
            let result = Arc::new(OnceLock::new());
            let done = CompletionHandle {
                result: result.clone(),
                notify: notify.clone(),
                hold: ticket.mappings.clone(),
            };
            let submitted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                op.clone().submit(fabric.clone(), priority, done);
            }));
            ticket.custom.push(CustomTicket { op, result });
            if submitted.is_err() || !ticket.mappings.is_active() {
                // Preserve the outstanding ticket through partial submission.
                ticket.cancel();
                break;
            }
        }
        if ticket.fabric.is_none() && ticket.custom.is_empty() {
            let _ = ticket.result.set(Status::Ok);
            notify.signal();
        }
        ticket
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_alignment_applies_to_the_window_and_each_piece() {
        let fabric = Fabric::new(Default::default()).unwrap();
        let host = fabric
            .alloc_host(
                8192,
                keel_transport::HostOpts {
                    lock: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let part = Loc::span(&host, 0, 8192).slice(2048, 4096);
        assert!(validate_file_extents(&part).is_ok());
        assert!(check_alignment(&part, 4096).is_err());
        let shape = Loc::extents(&host, vec![(0, 2048), (4096, 2048)]);
        assert!(check_alignment(&shape, 4096).is_err());
        assert!(check_alignment(&Loc::span(&host, 4096, 4096), 4096).is_ok());
    }

    #[test]
    fn plan_chunked_orders_pages_groups_kinds_and_rejects_cross_wave_aliasing() {
        use keel_pages::{Geometry, Part};
        use keel_transport::HostOpts;

        let fabric = Fabric::new(Default::default()).unwrap();
        let layouts = Layouts::default();
        let geom = Geometry::new(vec![Part {
            base: 0,
            stride: 64,
            len: 64,
        }]);
        let make_region = |id: u32, pages: usize| {
            let mem = fabric
                .alloc_host(
                    (pages * 64) as u64,
                    HostOpts {
                        lock: false,
                        ..Default::default()
                    },
                )
                .unwrap();
            layouts.insert(RegionId(id), vec![RankPlace::local(0, mem, geom.clone())]);
            RegionId(id)
        };
        let src_k0 = make_region(10, 10);
        let dst_k0 = make_region(11, 10);
        let src_k1 = make_region(12, 10);
        let dst_k1 = make_region(13, 10);

        // Provide copies in descending page order across two EveryPage kinds.
        let mut items = Vec::new();
        for p in (0..7u32).rev() {
            items.push(LogicalCopy {
                kind: KindId(0),
                anchor: LogicalAnchor::Page { index: p },
                src: SlotRef {
                    region: src_k0,
                    index: p,
                    span: None,
                },
                dst: SlotRef {
                    region: dst_k0,
                    index: p,
                    span: None,
                },
            });
            items.push(LogicalCopy {
                kind: KindId(1),
                anchor: LogicalAnchor::Page { index: p },
                src: SlotRef {
                    region: src_k1,
                    index: p,
                    span: None,
                },
                dst: SlotRef {
                    region: dst_k1,
                    index: p,
                    span: None,
                },
            });
        }
        // Add a no-op copy that must be ignored.
        items.push(LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 9 },
            src: SlotRef {
                region: dst_k0,
                index: 9,
                span: None,
            },
            dst: SlotRef {
                region: dst_k0,
                index: 9,
                span: None,
            },
        });

        assert_eq!(distinct_page_copies(&items), 7);
        let plan = layouts.plan_chunked(&items, 3).unwrap();
        assert!(plan.cold_source);
        assert_eq!(plan.total_pages, 7);
        assert_eq!(plan.waves.len(), 3);
        assert_eq!(plan.waves[0].pages, 3);
        assert_eq!(plan.waves[0].end_page, 3);
        assert_eq!(plan.waves[0].plan.payload_bytes(), 3 * 2 * 64);
        assert_eq!(plan.waves[1].pages, 3);
        assert_eq!(plan.waves[1].end_page, 6);
        assert_eq!(plan.waves[1].plan.payload_bytes(), 3 * 2 * 64);
        assert_eq!(plan.waves[2].pages, 1);
        assert_eq!(plan.waves[2].end_page, 7);
        assert_eq!(plan.waves[2].plan.payload_bytes(), 2 * 64);

        // Duplicate destination across distinct logical pages (which would land in
        // different waves) must still fail whole-batch validation up front.
        let mut aliased = items;
        aliased.push(LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 8 },
            src: SlotRef {
                region: src_k0,
                index: 8,
                span: None,
            },
            dst: SlotRef {
                region: dst_k0,
                index: 0,
                span: None,
            },
        });
        assert!(layouts.plan_chunked(&aliased, 3).is_err());
    }
}
