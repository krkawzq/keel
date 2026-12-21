use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

use keel_engine::{
    CompletionHandle, CustomTransferOp, KindId, KvMover, LayoutError, Layouts, LogicalAnchor,
    LogicalCopy, RankPayload, RankPlace, RankSlice, RegionCatalog, RegionId, RegionTopology,
    SlotRef, TransferExecutor, TransferPlanner, TransferStep,
};
use keel_pages::{Geometry, Part, pool::Span};
use keel_scheduling::prefix::{Route, ShardingSpec};
use keel_transport::{Fabric, FabricConfig, HostOpts, Notifier, Priority, Region, Status};
use parking_lot::Mutex;

fn place(
    fabric: &Fabric,
    rank: u32,
    geometry: Geometry,
    layout: &str,
    planner: &str,
) -> (RankPlace, Region) {
    let region = fabric.alloc_host(64, HostOpts::default()).unwrap();
    // SAFETY: freshly allocated host registration owned by this function.
    unsafe { region.host_ptr().unwrap().write_bytes(0xef, 64) };
    let mut spec = ShardingSpec::default();
    if !layout.is_empty() {
        spec.layout = layout.to_owned();
        spec.routes.push(Route {
            from: "prefill".into(),
            to: "decode".into(),
            planner: planner.into(),
        });
    }
    (
        RankPlace::local(rank, region.clone(), geometry).with_sharding(spec.encode()),
        region,
    )
}

fn read(region: &Region) -> &[u8] {
    // SAFETY: the callers hold the host registration and have drained outstanding operations.
    unsafe { std::slice::from_raw_parts(region.host_ptr().unwrap(), region.len() as usize) }
}

fn item(page: u32, src: u32, dst: u32) -> LogicalCopy {
    LogicalCopy {
        kind: KindId(2),
        anchor: LogicalAnchor::Page { index: page },
        src: SlotRef {
            region: RegionId(1),
            index: src,
            span: None,
        },
        dst: SlotRef {
            region: RegionId(2),
            index: dst,
            span: None,
        },
    }
}

fn run(fabric: &Arc<Fabric>, layouts: &Layouts, items: &[LogicalCopy]) {
    let plan = layouts.plan(items).unwrap();
    assert!(!plan.is_empty());
    let notify = Notifier::new().unwrap();
    let ticket = TransferExecutor::submit(fabric, plan, Priority::Expedited, &notify);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = ticket.try_get() {
            assert_eq!(status, Status::Ok);
            return;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
}

#[test]
fn imported_frontier_tail_only_copies_the_common_rows_of_each_plane() {
    let name = format!("tail-src-{}", std::process::id());
    let source = Fabric::new(FabricConfig {
        name: name.clone(),
        ..Default::default()
    })
    .unwrap();
    let target = Fabric::new(FabricConfig::default()).unwrap();
    let source_layouts = Arc::new(Layouts::default());
    let geometry = Geometry::single(0, 544, 544);
    let region = source.alloc_host(544, HostOpts::default()).unwrap();
    // SAFETY: the complete source is initialized before exporting its registration.
    unsafe { region.host_ptr().unwrap().write_bytes(0x42, 544) };
    let fmt = Some(keel_engine::PlanarTailFormat::new(8, [64, 4]).unwrap());
    source_layouts.insert(
        RegionId(1),
        vec![RankPlace::local(0, region, geometry.clone()).with_planar_tail(fmt.clone())],
    );
    let export = RegionCatalog::new(source, source_layouts);
    let specs = export.export_versioned(7, RegionId(1), 2, 3).unwrap();
    let layouts = Arc::new(Layouts::default());
    let importer = RegionCatalog::new(target.clone(), layouts.clone());
    importer
        .ensure_imported(&[(7, format!("loopback:{name}"))], &specs)
        .unwrap();
    let dest = target.alloc_host(544, HostOpts::default()).unwrap();
    // SAFETY: initialize the private destination before submitting any transfers.
    unsafe { dest.host_ptr().unwrap().write_bytes(0xef, 544) };
    layouts.insert(
        RegionId(2),
        vec![RankPlace::local(0, dest.clone(), geometry).with_planar_tail(fmt)],
    );
    let mut copy = item(0, 0, 0);
    copy.anchor = LogicalAnchor::Tail {
        index: 0,
        valid_tokens: 3,
    };
    run(&target, &layouts, &[copy]);
    let bytes = read(&dest);
    assert_eq!(&bytes[..192], &[0x42; 192]);
    assert_eq!(&bytes[192..512], &[0xef; 320]);
    assert_eq!(&bytes[512..524], &[0x42; 12]);
    assert_eq!(&bytes[524..], &[0xef; 20]);
    copy.anchor = LogicalAnchor::Tail {
        index: 0,
        valid_tokens: 9,
    };
    assert!(layouts.plan(&[copy]).is_err());
}

#[test]
fn remapped_planar_tail_preserves_the_suffix_in_each_plane() {
    let fabric = Arc::new(Fabric::new(FabricConfig::default()).unwrap());
    let layouts = Layouts::default();
    layouts
        .register_planner(Arc::new(keel_engine::transfer::ContiguousShards))
        .unwrap();
    let fmt = keel_engine::PlanarTailFormat::new(4, [3, 1]).unwrap();
    let (a, src) = place(
        &fabric,
        0,
        Geometry::single(0, 16, 16),
        "prefill",
        "contiguous_shards",
    );
    let (b, dst) = place(
        &fabric,
        0,
        Geometry::single(0, 16, 16),
        "decode",
        "contiguous_shards",
    );
    // SAFETY: the host region is private before submission.
    unsafe { src.host_ptr().unwrap().write_bytes(0x42, 16) };
    layouts.insert(RegionId(1), vec![a.with_planar_tail(Some(fmt.clone()))]);
    layouts.insert(RegionId(2), vec![b.with_planar_tail(Some(fmt))]);
    let mut tail = item(0, 0, 0);
    tail.anchor = LogicalAnchor::Tail {
        index: 0,
        valid_tokens: 1,
    };
    run(&fabric, &layouts, &[tail]);
    assert_eq!(&read(&dst)[..3], &[0x42; 3]);
    assert_eq!(&read(&dst)[3..12], &[0xef; 9]);
    assert_eq!(read(&dst)[12], 0x42);
    assert_eq!(&read(&dst)[13..16], &[0xef; 3]);
}

struct Striped;

impl TransferPlanner for Striped {
    fn name(&self) -> &str {
        "stripe"
    }
    fn can_transfer(&self, kind: KindId, src: &RegionTopology, dst: &RegionTopology) -> bool {
        kind == KindId(2) && matches!((src.ranks.len(), dst.ranks.len()), (4, 4) | (4, 2) | (2, 4))
    }
    fn rank_payload(
        &self,
        copy: &LogicalCopy,
        topology: &RegionTopology,
        rank: &RankPlace,
    ) -> Result<RankPayload, LayoutError> {
        let spec = topology.sharding()?;
        if spec.layout == "decode" && spec.rank_groups.is_empty() {
            let index = match copy.anchor {
                LogicalAnchor::Page { index } | LogicalAnchor::Tail { index, .. } => index,
                LogicalAnchor::State { .. } => {
                    return Err(LayoutError::InvalidPlan("state not striped"));
                }
            };
            if rank.rank / 2 != index % (topology.ranks.len() as u32 / 2) {
                return Ok(RankPayload::Inactive);
            }
        }
        Ok(RankPayload::Whole)
    }
    fn plan(
        &self,
        copies: &[&LogicalCopy],
        src: &RegionTopology,
        dst: &RegionTopology,
    ) -> Result<TransferStep, LayoutError> {
        let inverse = src.sharding()?.layout == "decode";
        let striped = if inverse { src } else { dst };
        let mut slices = Vec::new();
        for (item, copy) in copies.iter().enumerate() {
            let index = match copy.anchor {
                LogicalAnchor::Page { index } | LogicalAnchor::Tail { index, .. } => index,
                LogicalAnchor::State { .. } => {
                    return Err(LayoutError::InvalidPlan("state not striped"));
                }
            };
            let group = index % (striped.ranks.len() as u32 / 2);
            for rank in 0..4 {
                let mut slice = RankSlice {
                    item,
                    src_rank: rank,
                    src_offset: 0,
                    dst_rank: group * 2 + rank / 2,
                    dst_offset: u64::from(rank % 2) * 4,
                    len: 4,
                };
                if inverse {
                    std::mem::swap(&mut slice.src_rank, &mut slice.dst_rank);
                    std::mem::swap(&mut slice.src_offset, &mut slice.dst_offset);
                }
                slices.push(slice);
            }
        }
        Ok(TransferStep::Slices(slices))
    }
}

#[test]
fn four_remote_ranks_repartition_by_logical_page_with_padding_and_nonparticipants() {
    let name = format!("striped-src-{}", std::process::id());
    let sender = Fabric::new(FabricConfig {
        name: name.clone(),
        ..Default::default()
    })
    .unwrap();
    let receiver = Fabric::new(FabricConfig::default()).unwrap();
    let src = Arc::new(Layouts::default());
    let mut ranks = Vec::new();
    for rank in 0..4 {
        let geometry = Geometry::new(vec![
            Part {
                base: 0,
                stride: 8,
                len: 2,
            },
            Part {
                base: 32,
                stride: 8,
                len: 2,
            },
        ]);
        let (placement, handle) = place(&sender, rank, geometry, "prefill", "stripe");
        for slot in 0..4 {
            for part in 0..2 {
                let offset = part * 32 + slot * 8;
                // SAFETY: offsets up to 57 in 64 writable bytes before export.
                unsafe {
                    handle
                        .host_ptr()
                        .unwrap()
                        .add(offset)
                        .write_bytes(rank as u8 * 16 + slot as u8 * 2 + part as u8, 2)
                };
            }
        }
        ranks.push(placement);
    }
    src.insert(RegionId(1), ranks);
    let exporter = RegionCatalog::new(sender, src);
    let specs = exporter.export_versioned(7, RegionId(1), 2, 3).unwrap();
    let dst = Arc::new(Layouts::default());
    let importer = RegionCatalog::new(receiver.clone(), dst.clone());
    importer
        .ensure_imported(&[(7, format!("loopback:{name}"))], &specs)
        .unwrap();
    let mut stale = specs[0].clone();
    stale.generation -= 1;
    assert!(importer.ensure_imported(&[], &[stale.clone()]).is_err());
    stale.incarnation -= 1;
    stale.generation = 4;
    assert!(importer.ensure_imported(&[], &[stale]).is_err());
    let mut changed = specs[0].clone();
    changed.sharding.clear();
    assert!(importer.ensure_imported(&[], &[changed]).is_err());

    // Odd logical page in even slot, even logical tail in odd slot.
    let mut tail = item(6, 1, 3);
    tail.anchor = LogicalAnchor::Tail {
        index: 6,
        valid_tokens: 5,
    };
    let copies = [item(9, 2, 0), tail];
    for rank_count in [4, 2] {
        let (places, handles): (Vec<_>, Vec<_>) = (0..rank_count)
            .map(|rank| {
                place(
                    &receiver,
                    rank,
                    Geometry::single(0, 16, 8),
                    "decode",
                    "stripe",
                )
            })
            .unzip();
        dst.insert(RegionId(2), places);
        if rank_count == 4 {
            assert!(matches!(
                dst.plan(&copies),
                Err(LayoutError::MissingPlanner(_))
            ));
            dst.register_planner(Arc::new(Striped)).unwrap();
        }
        run(&receiver, &dst, &copies);
        for (rank, handle) in handles.iter().enumerate() {
            let mut expected = [0xef; 64];
            for (page, source, target) in [(9, 2, 0), (6, 1, 3)] {
                if rank_count == 4 && rank / 2 != page % 2 {
                    continue;
                }
                for lane in 0..8 {
                    expected[target * 16 + lane] =
                        ((rank % 2 * 2 + lane / 4) * 16 + source * 2 + lane % 4 / 2) as u8;
                }
            }
            assert_eq!(read(handle), expected);
        }
    }
    let reverse = copies.map(|mut c| {
        std::mem::swap(&mut c.src, &mut c.dst);
        c
    });
    assert!(matches!(
        dst.plan(&reverse),
        Err(LayoutError::Incompatible(_, _))
    ));

    // Both endpoints must advertise the reverse direction explicitly.
    let mut handles = Vec::new();
    let restored = Layouts::default();
    restored.register_planner(Arc::new(Striped)).unwrap();
    for id in [RegionId(1), RegionId(2)] {
        let mut ranks = dst.ranks(id).unwrap();
        for rank in &mut ranks {
            let mut spec = ShardingSpec::decode(&rank.sharding).unwrap();
            spec.routes.push(Route {
                from: "decode".into(),
                to: "prefill".into(),
                planner: "stripe".into(),
            });
            if id == RegionId(1) {
                let (new_handle, memory) =
                    place(&receiver, rank.rank, rank.geometry.clone(), "", "");
                *rank = new_handle;
                handles.push(memory);
            }
            rank.sharding = spec.encode().into();
        }
        restored.insert(id, ranks);
    }
    run(&receiver, &restored, &reverse);
    for (rank, handle) in handles.iter().enumerate() {
        let mut expected = [0xef; 64];
        for slot in [1, 2] {
            for part in 0..2 {
                let start = part * 32 + slot * 8;
                expected[start..start + 2].fill((rank * 16 + slot * 2 + part) as u8);
            }
        }
        assert_eq!(read(handle), expected);
    }
    assert_eq!(handles.len(), 4);
}

#[test]
fn span_payloads_copy_only_committed_bytes_and_fail_before_writes_on_overlap() {
    let fabric = Fabric::new(FabricConfig::default()).unwrap();
    let layouts = Layouts::default();
    let (a, source) = place(&fabric, 0, Geometry::single(0, 64, 64), "", "");
    let (b, target) = place(&fabric, 0, Geometry::single(0, 64, 64), "", "");
    // SAFETY: sole writer before any operations have started.
    unsafe {
        source.host_ptr().unwrap().write_bytes(0x77, 64);
    }
    layouts.insert(RegionId(1), vec![a]);
    layouts.insert(RegionId(2), vec![b]);
    let mut first = item(4, 37, 99);
    first.src.span = Some(Span {
        generation: 0,
        offset: 0,
        capacity: 16,
        len: 11,
    });
    first.dst.span = Some(Span {
        generation: 0,
        offset: 32,
        capacity: 16,
        len: 0,
    });
    let mut second = item(5, 38, 100);
    second.src.span = Some(Span {
        generation: 0,
        offset: 16,
        capacity: 16,
        len: 4,
    });
    second.dst.span = Some(Span {
        generation: 0,
        offset: 40,
        capacity: 16,
        len: 0,
    });
    assert!(layouts.plan(&[first, second]).is_err());
    second.dst.span.as_mut().unwrap().offset = u64::MAX;
    assert!(layouts.plan(&[second]).is_err());
    second.dst.span.as_mut().unwrap().offset = 57;
    assert!(matches!(
        layouts.plan(&[second]),
        Err(LayoutError::OutOfBounds(_, _))
    ));
    second.dst.span.as_mut().unwrap().offset = 0;
    run(&fabric, &layouts, &[first, second]);
    let mut expected = [0xef; 64];
    expected[32..43].fill(0x77);
    expected[0..4].fill(0x77);
    assert_eq!(read(&target), expected);

    first.src.span.as_mut().unwrap().len = 0;
    assert!(layouts.plan(&[first]).is_err());
    first.anchor = LogicalAnchor::Tail {
        index: 4,
        valid_tokens: 5,
    };
    run(&fabric, &layouts, &[first]);
    expected[43..48].fill(0x77);
    assert_eq!(read(&target), expected);
}

#[derive(Clone, Default)]
struct Delayed {
    cost: Option<keel_engine::TransferEstimate>,
    panic_after_submit: bool,
    done: Arc<Mutex<Vec<CompletionHandle>>>,
    cancelled: Arc<AtomicUsize>,
}

impl TransferPlanner for Delayed {
    fn name(&self) -> &str {
        "delayed"
    }
    fn can_transfer(&self, _: KindId, _: &RegionTopology, _: &RegionTopology) -> bool {
        true
    }
    fn plan(
        &self,
        _: &[&LogicalCopy],
        _: &RegionTopology,
        _: &RegionTopology,
    ) -> Result<TransferStep, LayoutError> {
        Ok(TransferStep::Custom(Box::new(self.clone())))
    }
}

impl CustomTransferOp for Delayed {
    fn estimate(&self) -> Option<keel_engine::TransferEstimate> {
        self.cost
    }
    fn submit(self: Arc<Self>, _: Arc<Fabric>, priority: Priority, done: CompletionHandle) {
        assert_eq!(priority, Priority::Background);
        self.done.lock().push(done);
        assert!(
            !self.panic_after_submit,
            "injected partial submission panic"
        );
    }
    fn cancel(&self) {
        self.cancelled.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn cancellation_and_mapping_reuse_cannot_finish_custom_work_early() {
    let fabric = Fabric::new(FabricConfig::default()).unwrap();
    let layouts = Arc::new(Layouts::default());
    let plugin = Arc::new(Delayed::default());
    layouts.register_planner(plugin.clone()).unwrap();
    let (a, _) = place(&fabric, 0, Geometry::single(0, 8, 8), "prefill", "delayed");
    let (b, _) = place(&fabric, 0, Geometry::single(0, 8, 8), "decode", "delayed");
    layouts.insert(RegionId(1), vec![a]);
    layouts.insert(RegionId(2), vec![b.clone()]);
    let mut mover = KvMover::new(fabric.clone(), layouts.clone()).unwrap();
    assert!(
        !mover
            .submit(1, &[item(5, 0, 1)], Priority::Background)
            .unwrap()
    );
    mover.cancel_regions(&[RegionId(2)]);
    mover.cancel_regions(&[RegionId(2)]);
    assert_eq!(plugin.cancelled.load(Ordering::Relaxed), 1);
    assert!(mover.poll().is_empty());
    plugin.done.lock().pop().unwrap().finish(Status::Ok);
    let mut ready = libc::pollfd {
        fd: mover.wait_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: a single live pollfd on a registered event descriptor.
    assert_eq!(unsafe { libc::poll(&mut ready, 1, 0) }, 1);
    assert_eq!(mover.poll(), vec![(1, false)]);
    assert!(mover.poll().is_empty());

    assert!(
        !mover
            .submit(2, &[item(6, 2, 3)], Priority::Background)
            .unwrap()
    );
    layouts.insert(RegionId(2), vec![b]);
    assert!(mover.poll().is_empty());
    plugin.done.lock().pop().unwrap().finish(Status::Ok);
    assert_eq!(mover.poll(), vec![(2, false)]);

    // One failing operation must not return the other operation's reservations.
    let (c, _) = place(&fabric, 0, Geometry::single(0, 8, 8), "decode", "delayed");
    layouts.insert(RegionId(3), vec![c]);
    let mut another = item(8, 3, 0);
    another.dst.region = RegionId(3);
    assert!(
        !mover
            .submit(3, &[item(7, 1, 2), another], Priority::Background)
            .unwrap()
    );
    assert!(
        mover
            .submit(3, &[item(11, 4, 4)], Priority::Background)
            .is_err()
    );
    plugin.done.lock().pop().unwrap().finish(Status::Failed);
    assert!(mover.poll().is_empty());
    plugin.done.lock().pop().unwrap().finish(Status::Ok);
    assert_eq!(mover.poll(), vec![(3, false)]);
}

#[test]
fn direct_copies_map_each_virtual_slot_to_its_ordered_rank_group() {
    let fabric = Fabric::new(FabricConfig::default()).unwrap();
    let layouts = Layouts::default();
    let mut spec = ShardingSpec {
        layout: "sparse-rank-ids".into(),
        rank_groups: vec![vec![7, 3], vec![4, 9]],
        ..ShardingSpec::default()
    };
    let mut sources = Vec::new();
    let mut targets = Vec::new();
    let mut memories = Vec::new();
    for rank in [3, 4, 7, 9] {
        let (a, data) = place(&fabric, rank, Geometry::single(0, 16, 8), "", "");
        let (b, dest) = place(&fabric, rank, Geometry::single(4, 16, 8), "", "");
        for slot in 0..4 {
            // SAFETY: four exclusive pre-submit writes, each within the 64-byte mapping.
            unsafe {
                data.host_ptr()
                    .unwrap()
                    .add(slot * 16)
                    .write_bytes(rank as u8 * 10 + slot as u8, 8);
            }
        }
        sources.push(a.with_sharding(spec.encode()));
        targets.push(b.with_sharding(spec.encode()));
        memories.push((rank, dest));
    }
    layouts.insert(RegionId(1), sources);
    layouts.insert(RegionId(2), targets.clone());
    // Four slots per physical rank represent eight logical allocations. Both
    // groups can write their own slot 3 without sharing any bytes.
    run(
        &fabric,
        &layouts,
        &[item(2, 6, 7), item(4, 1, 6), item(7, 0, 3)],
    );
    for (rank, memory) in memories {
        let mut expected = [0xef; 64];
        let source = match rank {
            3 => 9,
            4 => 7,
            7 => 4,
            9 => 3,
            _ => unreachable!(),
        };
        if rank == 4 || rank == 9 {
            expected[52..60].fill(source * 10 + 3);
            expected[20..28].fill(source * 10);
        } else {
            expected[52..60].fill(source * 10);
        }
        assert_eq!(read(&memory), expected);
    }
    for bad in [item(8, 8, 0), item(9, 0, 9)] {
        assert!(matches!(
            layouts.plan(&[bad]),
            Err(LayoutError::OutOfBounds(_, _))
        ));
    }
    spec.rank_groups[0].reverse();
    for target in &mut targets {
        target.sharding = spec.encode().into();
    }
    layouts.insert(RegionId(2), targets.clone());
    assert!(matches!(
        layouts.plan(&[item(1, 2, 3)]),
        Err(LayoutError::Incompatible(_, _))
    ));
    spec.rank_groups[0][0] = 88;
    for target in &mut targets {
        target.sharding = spec.encode().into();
    }
    layouts.insert(RegionId(2), targets);
    assert!(matches!(
        layouts.plan(&[item(1, 2, 3)]),
        Err(LayoutError::InvalidTopology(_))
    ));
}

#[test]
fn slice_routes_cannot_read_or_write_an_inactive_rank() {
    let fabric = Fabric::new(FabricConfig::default()).unwrap();
    let layouts = Layouts::default();
    layouts.register_planner(Arc::new(Striped)).unwrap();
    let mut sources = Vec::new();
    let mut targets = Vec::new();
    let mut memories = Vec::new();
    for rank in 0..4 {
        let (mut src, data) = place(
            &fabric,
            rank,
            Geometry::single(0, 16, 4),
            "prefill",
            "stripe",
        );
        let (mut dst, dest) = place(
            &fabric,
            rank,
            Geometry::single(0, 16, 8),
            "decode",
            "stripe",
        );
        for place in [&mut src, &mut dst] {
            let mut spec = ShardingSpec::decode(&place.sharding).unwrap();
            spec.routes.push(Route {
                from: "decode".into(),
                to: "prefill".into(),
                planner: "stripe".into(),
            });
            if spec.layout == "decode" {
                spec.rank_groups = vec![vec![0, 1], vec![2, 3]];
            }
            place.sharding = spec.encode().into();
        }
        // SAFETY: first four bytes of the writable host buffer before any transfer.
        unsafe {
            data.host_ptr().unwrap().write_bytes(10 + rank as u8, 4);
        }
        sources.push(src);
        targets.push(dst);
        memories.push(dest);
    }
    layouts.insert(RegionId(1), sources);
    layouts.insert(RegionId(2), targets.clone());
    // The plugin stripes by page parity. Its selected group must agree with
    // the actual virtual slot grant, in either transfer direction.
    let mut wrong = item(2, 0, 7);
    for _ in 0..2 {
        assert!(matches!(
            layouts.plan(&[wrong]),
            Err(LayoutError::InactiveRank(RegionId(2), 7, _))
        ));
        std::mem::swap(&mut wrong.src, &mut wrong.dst);
    }
    run(&fabric, &layouts, &[item(3, 0, 7)]);
    for (rank, handle) in memories.iter().enumerate() {
        let mut expected = [0xef; 64];
        if rank >= 2 {
            expected[48..52].fill(10 + (rank as u8 - 2) * 2);
            expected[52..56].fill(11 + (rank as u8 - 2) * 2);
        }
        assert_eq!(read(handle), expected);
    }
    for target in &mut targets {
        let mut spec = ShardingSpec::decode(&target.sharding).unwrap();
        spec.rank_groups = vec![vec![0, 1, 2, 3]];
        target.sharding = spec.encode().into();
    }
    layouts.insert(RegionId(2), targets);
    assert!(matches!(
        layouts.plan(&[item(3, 0, 1)]),
        Err(LayoutError::InvalidPlan(
            "incomplete destination rank group"
        ))
    ));
}

#[test]
fn replicated_four_way_transfers_planar_tails_and_remote_import() {
    use keel_engine::PlanarTailFormat;
    use keel_engine_protocol::PartSpec;

    // Both formats have three half-rate parts and one full-rate part.
    let mla_lens = [9_216u64, 9_216, 9_216, 18_432];
    let idx_lens = [2_176u64, 2_176, 2_176, 4_352];
    let mk_parts = |lens: &[u64]| -> Vec<PartSpec> {
        let mut off = 0;
        lens.iter()
            .map(|&len| {
                let p = PartSpec { offset: off, len };
                off += len;
                p
            })
            .collect()
    };
    let mla_parts = mk_parts(&mla_lens);
    let idx_parts = mk_parts(&idx_lens);
    let mla_fmt = PlanarTailFormat::new(64, [256, 32]).unwrap();
    let idx_fmt = PlanarTailFormat::new(64, [64, 4]).unwrap();
    let rep_sharding = ShardingSpec {
        replicated: true,
        ..ShardingSpec::default()
    }
    .encode();

    let fabric_a = Fabric::new(FabricConfig {
        name: format!("rep-peer-a-{}", std::process::id()),
        ..Default::default()
    })
    .unwrap();
    let fabric_b = Fabric::new(FabricConfig {
        name: format!("rep-peer-b-{}", std::process::id()),
        ..Default::default()
    })
    .unwrap();
    let layouts_a = Arc::new(Layouts::default());
    let layouts_b = Arc::new(Layouts::default());

    let gpu_slots = 4u32;
    let host_slots = 8u32;

    // Build a 4-rank LayerMajor "GPU" region (backed by host memory in CPU test).
    let mk_layer_major_region = |fabric: &Fabric,
                                 parts: &[PartSpec],
                                 fmt: &PlanarTailFormat,
                                 ranks: u32,
                                 slots: u32,
                                 sharding: &[u8]|
     -> (Vec<RankPlace>, Vec<Region>, Geometry) {
        let (geom, _, total) = keel_engine::planar_geometry(parts, 64, slots).unwrap();
        let mut places = Vec::new();
        let mut bufs = Vec::new();
        for r in 0..ranks {
            let reg = fabric.alloc_host(total, HostOpts::default()).unwrap();
            places.push(
                RankPlace::local(r, reg.clone(), geom.clone())
                    .with_sharding(sharding.to_vec())
                    .with_planar_tail(Some(fmt.clone())),
            );
            bufs.push(reg);
        }
        (places, bufs, geom)
    };

    // Build a 1-rank packed Host region (same geometry as HostPool uses for LayerMajor kinds).
    let mk_packed_host_region = |fabric: &Fabric,
                                 lens: &[u64],
                                 fmt: &PlanarTailFormat,
                                 slots: u32,
                                 sharding: &[u8]|
     -> (Vec<RankPlace>, Region, Geometry) {
        let geom = Geometry::packed(lens, 0, 64);
        let stride = geom.parts()[0].stride;
        let total = stride * u64::from(slots);
        let reg = fabric.alloc_host(total, HostOpts::default()).unwrap();
        let place = RankPlace::local(0, reg.clone(), geom.clone())
            .with_sharding(sharding.to_vec())
            .with_planar_tail(Some(fmt.clone()));
        (vec![place], reg, geom)
    };

    let (gpu_src_mla_places, gpu_src_mla_bufs, gpu_mla_geom) =
        mk_layer_major_region(&fabric_a, &mla_parts, &mla_fmt, 4, gpu_slots, &rep_sharding);
    let (gpu_src_idx_places, gpu_src_idx_bufs, gpu_idx_geom) =
        mk_layer_major_region(&fabric_a, &idx_parts, &idx_fmt, 4, gpu_slots, &rep_sharding);
    let (host_a_mla_places, host_a_mla_buf, host_mla_geom) =
        mk_packed_host_region(&fabric_a, &mla_lens, &mla_fmt, host_slots, &rep_sharding);
    let (host_a_idx_places, host_a_idx_buf, host_idx_geom) =
        mk_packed_host_region(&fabric_a, &idx_lens, &idx_fmt, host_slots, &rep_sharding);
    let (host_a2_mla_places, host_a2_mla_buf, _) =
        mk_packed_host_region(&fabric_a, &mla_lens, &mla_fmt, host_slots, &rep_sharding);
    let (gpu_dst_mla_places, gpu_dst_mla_bufs, _) =
        mk_layer_major_region(&fabric_a, &mla_parts, &mla_fmt, 4, gpu_slots, &rep_sharding);
    let (gpu_dst_idx_places, gpu_dst_idx_bufs, _) =
        mk_layer_major_region(&fabric_a, &idx_parts, &idx_fmt, 4, gpu_slots, &rep_sharding);

    let r_gpu_src_mla = RegionId(10);
    let r_gpu_src_idx = RegionId(11);
    let r_host_a_mla = RegionId(20);
    let r_host_a_idx = RegionId(21);
    let r_host_a2_mla = RegionId(22);
    let r_gpu_dst_mla = RegionId(30);
    let r_gpu_dst_idx = RegionId(31);

    layouts_a.insert(r_gpu_src_mla, gpu_src_mla_places);
    layouts_a.insert(r_gpu_src_idx, gpu_src_idx_places);
    layouts_a.insert(r_host_a_mla, host_a_mla_places);
    layouts_a.insert(r_host_a_idx, host_a_idx_places);
    layouts_a.insert(r_host_a2_mla, host_a2_mla_places);
    layouts_a.insert(r_gpu_dst_mla, gpu_dst_mla_places);
    layouts_a.insert(r_gpu_dst_idx, gpu_dst_idx_places);

    // Populate unique byte pattern in slot 1 of ALL 4 GPU source ranks (identical across ranks).
    let fill_planar_slot = |buf: &Region, geom: &Geometry, slot: u32, seed: u8| {
        // SAFETY: test owns the host region exclusively before submission.
        let mem =
            unsafe { std::slice::from_raw_parts_mut(buf.host_ptr().unwrap(), buf.len() as usize) };
        for (pi, part) in geom.parts().iter().enumerate() {
            let start = (part.base + u64::from(slot) * part.stride) as usize;
            let len = part.len as usize;
            for i in 0..len {
                mem[start + i] = seed
                    .wrapping_add((pi as u8).wrapping_mul(31))
                    .wrapping_add((i % 251) as u8);
            }
        }
    };
    for buf in &gpu_src_mla_bufs {
        fill_planar_slot(buf, &gpu_mla_geom, 1, 0x21);
    }
    for buf in &gpu_src_idx_bufs {
        fill_planar_slot(buf, &gpu_idx_geom, 1, 0x57);
    }
    // Poison GPU rank 1..3 in slot 2 so we prove GPU(4)->Host(1) reads ONLY rank 0!
    fill_planar_slot(&gpu_src_mla_bufs[0], &gpu_mla_geom, 2, 0x44);
    for buf in &gpu_src_mla_bufs[1..] {
        fill_planar_slot(buf, &gpu_mla_geom, 2, 0xFF);
    }

    // 1. GPU(4) -> Host(1) (seal/spill): copies ONLY rank 0 -> rank 0 (4x less traffic!).
    let gpu_to_host = [
        LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 1 },
            src: SlotRef {
                region: r_gpu_src_mla,
                index: 1,
                span: None,
            },
            dst: SlotRef {
                region: r_host_a_mla,
                index: 5,
                span: None,
            },
        },
        LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 2 },
            src: SlotRef {
                region: r_gpu_src_mla,
                index: 2,
                span: None,
            },
            dst: SlotRef {
                region: r_host_a_mla,
                index: 6,
                span: None,
            },
        },
        LogicalCopy {
            kind: KindId(1),
            anchor: LogicalAnchor::Page { index: 1 },
            src: SlotRef {
                region: r_gpu_src_idx,
                index: 1,
                span: None,
            },
            dst: SlotRef {
                region: r_host_a_idx,
                index: 5,
                span: None,
            },
        },
    ];
    let plan_g2h = layouts_a.plan(&gpu_to_host).unwrap();
    // Exact 1x deduplicated payload: 2 * 46,080 + 1 * 10,880 = 103,040 B (not 4x = 412,160 B).
    assert_eq!(plan_g2h.payload_bytes(), 2 * 46_080 + 10_880);
    run(&fabric_a, &layouts_a, &gpu_to_host);

    // 2. Host(1) -> Host(1) (promotion/eviction): 1-to-1 copy.
    let h2h = [LogicalCopy {
        kind: KindId(0),
        anchor: LogicalAnchor::Page { index: 1 },
        src: SlotRef {
            region: r_host_a_mla,
            index: 5,
            span: None,
        },
        dst: SlotRef {
            region: r_host_a2_mla,
            index: 3,
            span: None,
        },
    }];
    let plan_h2h = layouts_a.plan(&h2h).unwrap();
    assert_eq!(plan_h2h.payload_bytes(), 46_080);
    run(&fabric_a, &layouts_a, &h2h);
    let read_slot_parts = |buf: &Region, geom: &Geometry, slot: u32| -> Vec<Vec<u8>> {
        let mem = read(buf);
        geom.parts()
            .iter()
            .map(|p| {
                let start = (p.base + u64::from(slot) * p.stride) as usize;
                mem[start..start + p.len as usize].to_vec()
            })
            .collect()
    };
    let expected_mla_slot1 = read_slot_parts(&gpu_src_mla_bufs[0], &gpu_mla_geom, 1);
    let expected_mla_slot2 = read_slot_parts(&gpu_src_mla_bufs[0], &gpu_mla_geom, 2);
    let expected_idx_slot1 = read_slot_parts(&gpu_src_idx_bufs[0], &gpu_idx_geom, 1);
    assert_eq!(
        read_slot_parts(&host_a_mla_buf, &host_mla_geom, 5),
        expected_mla_slot1
    );
    assert_eq!(
        read_slot_parts(&host_a_mla_buf, &host_mla_geom, 6),
        expected_mla_slot2
    );
    assert_eq!(
        read_slot_parts(&host_a2_mla_buf, &host_mla_geom, 3),
        expected_mla_slot1
    );
    assert_eq!(
        read_slot_parts(&host_a_idx_buf, &host_idx_geom, 5),
        expected_idx_slot1
    );

    // 3. Host(1) -> GPU(4) (full page fan-out): all 4 GPU ranks receive bit-identical bytes.
    let h2g = [
        LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 1 },
            src: SlotRef {
                region: r_host_a2_mla,
                index: 3,
                span: None,
            },
            dst: SlotRef {
                region: r_gpu_dst_mla,
                index: 2,
                span: None,
            },
        },
        LogicalCopy {
            kind: KindId(1),
            anchor: LogicalAnchor::Page { index: 1 },
            src: SlotRef {
                region: r_host_a_idx,
                index: 5,
                span: None,
            },
            dst: SlotRef {
                region: r_gpu_dst_idx,
                index: 2,
                span: None,
            },
        },
    ];
    let plan_h2g = layouts_a.plan(&h2g).unwrap();
    // Source read payload is counted once (fanout to 4 dsts).
    assert_eq!(plan_h2g.payload_bytes(), 46_080 + 10_880);
    let cost = plan_h2g.estimate().unwrap();
    assert_eq!(cost.read_bytes, plan_h2g.payload_bytes());
    assert_eq!(cost.write_bytes, cost.read_bytes * 4);
    run(&fabric_a, &layouts_a, &h2g);
    for r in 0..4 {
        assert_eq!(
            read_slot_parts(&gpu_dst_mla_bufs[r], &gpu_mla_geom, 2),
            expected_mla_slot1,
            "GPU rank {r} MLA full page mismatch after Host(1)->GPU(4) fanout"
        );
        assert_eq!(
            read_slot_parts(&gpu_dst_idx_bufs[r], &gpu_idx_geom, 2),
            expected_idx_slot1,
            "GPU rank {r} Index full page mismatch after Host(1)->GPU(4) fanout"
        );
    }

    // 4. Host(1) -> GPU(4) PlanarTailFormat partial-page tail fan-out (valid_tokens = 19):
    //    C2 parts (q=32, cr=2): rows = 19 / 2 = 9 rows
    //    C1 part  (q=64, cr=1): rows = 19 / 1 = 19 rows
    //    Sentinel 0xEE in unused bytes of all 4 GPU ranks MUST remain untouched!
    let sentinel = 0xEEu8;
    for buf in gpu_dst_mla_bufs.iter().chain(&gpu_dst_idx_bufs) {
        // SAFETY: exclusively owned test buffers before submission.
        unsafe {
            buf.host_ptr()
                .unwrap()
                .write_bytes(sentinel, buf.len() as usize)
        };
    }
    let valid_tokens = 19u32;
    let tail_h2g = [
        LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Tail {
                index: 0,
                valid_tokens,
            },
            src: SlotRef {
                region: r_host_a_mla,
                index: 5,
                span: None,
            },
            dst: SlotRef {
                region: r_gpu_dst_mla,
                index: 3,
                span: None,
            },
        },
        LogicalCopy {
            kind: KindId(1),
            anchor: LogicalAnchor::Tail {
                index: 0,
                valid_tokens,
            },
            src: SlotRef {
                region: r_host_a_idx,
                index: 5,
                span: None,
            },
            dst: SlotRef {
                region: r_gpu_dst_idx,
                index: 3,
                span: None,
            },
        },
    ];
    run(&fabric_a, &layouts_a, &tail_h2g);
    let verify_planar_tail = |bufs: &[Region],
                              geom: &Geometry,
                              slot: u32,
                              expected_full: &[Vec<u8>],
                              fmt: &PlanarTailFormat| {
        let row_bytes = fmt.row_bytes() as usize;
        let d_row = fmt.plane_widths()[0] as usize;
        let s_row = fmt.plane_widths()[1] as usize;
        for (rank, buf) in bufs.iter().enumerate() {
            let actual_parts = read_slot_parts(buf, geom, slot);
            for (pi, (actual, full)) in actual_parts.iter().zip(expected_full).enumerate() {
                let q = full.len() / row_bytes;
                let cr = (fmt.page_tokens as usize) / q;
                let rows = (valid_tokens as usize) / cr;
                let scale_base = q * d_row;
                assert_eq!(
                    &actual[..rows * d_row],
                    &full[..rows * d_row],
                    "rank {rank} part {pi} data plane prefix mismatch"
                );
                assert!(
                    actual[rows * d_row..scale_base]
                        .iter()
                        .all(|&b| b == sentinel),
                    "rank {rank} part {pi} unused data plane clobbered"
                );
                assert_eq!(
                    &actual[scale_base..scale_base + rows * s_row],
                    &full[scale_base..scale_base + rows * s_row],
                    "rank {rank} part {pi} scale plane prefix mismatch"
                );
                assert!(
                    actual[scale_base + rows * s_row..]
                        .iter()
                        .all(|&b| b == sentinel),
                    "rank {rank} part {pi} unused scale plane clobbered"
                );
            }
        }
    };
    verify_planar_tail(
        &gpu_dst_mla_bufs,
        &gpu_mla_geom,
        3,
        &expected_mla_slot1,
        &mla_fmt,
    );
    verify_planar_tail(
        &gpu_dst_idx_bufs,
        &gpu_idx_geom,
        3,
        &expected_idx_slot1,
        &idx_fmt,
    );

    // 4b. GPU(4) -> Host(1) partial planar tail (non-zero slots, poisoned ranks 1..3):
    //     proves ONLY rank 0's valid data+scale prefix is written to Host slot 4.
    // SAFETY: exclusively owned host buffer before submission.
    unsafe {
        host_a_mla_buf
            .host_ptr()
            .unwrap()
            .write_bytes(sentinel, host_a_mla_buf.len() as usize);
    }
    let tail_g2h = [LogicalCopy {
        kind: KindId(0),
        anchor: LogicalAnchor::Tail {
            index: 0,
            valid_tokens,
        },
        src: SlotRef {
            region: r_gpu_src_mla,
            index: 2,
            span: None,
        },
        dst: SlotRef {
            region: r_host_a_mla,
            index: 4,
            span: None,
        },
    }];
    let plan_tail_g2h = layouts_a.plan(&tail_g2h).unwrap();
    // 3 * 9 rows (C2) + 19 rows (C1) = 46 rows * 288 B = 13,248 B (1x, rank 0 only!)
    assert_eq!(plan_tail_g2h.payload_bytes(), 46 * 288);
    run(&fabric_a, &layouts_a, &tail_g2h);
    verify_planar_tail(
        std::slice::from_ref(&host_a_mla_buf),
        &host_mla_geom,
        4,
        &expected_mla_slot2,
        &mla_fmt,
    );
    // Restore Host slot 5 & 6 for subsequent remote import assertions.
    run(&fabric_a, &layouts_a, &gpu_to_host);

    // 4c. valid_tokens = 1: C2 parts (cr=2) have 0 rows (untouched), C1 part (cr=1) copies 1 row!
    //     And an all-C2 region with valid_tokens = 1 emits 0 transfers (empty plan).
    for buf in &gpu_dst_mla_bufs {
        // SAFETY: exclusively owned test buffers before submission.
        unsafe {
            buf.host_ptr()
                .unwrap()
                .write_bytes(sentinel, buf.len() as usize)
        };
    }
    let tail_1tok = [LogicalCopy {
        kind: KindId(0),
        anchor: LogicalAnchor::Tail {
            index: 0,
            valid_tokens: 1,
        },
        src: SlotRef {
            region: r_host_a_mla,
            index: 5,
            span: None,
        },
        dst: SlotRef {
            region: r_gpu_dst_mla,
            index: 3,
            span: None,
        },
    }];
    let plan_1tok = layouts_a.plan(&tail_1tok).unwrap();
    assert_eq!(plan_1tok.payload_bytes(), 288); // 1 C1 row = 256 data + 32 scale
    run(&fabric_a, &layouts_a, &tail_1tok);
    for (r, buf) in gpu_dst_mla_bufs.iter().enumerate() {
        let actual_parts = read_slot_parts(buf, &gpu_mla_geom, 3);
        // Parts 0..3 are C2 (32 rows): 1 / 2 == 0 rows -> 100% untouched sentinel!
        for (pi, part) in actual_parts[..3].iter().enumerate() {
            assert!(
                part.iter().all(|&b| b == sentinel),
                "rank {r} C2 part {pi} should stay untouched for valid_tokens=1"
            );
        }
        // Part 3 is C1 (64 rows): 1 / 1 == 1 row -> 256 B data + 32 B scale copied!
        let c1_actual = &actual_parts[3];
        let c1_full = &expected_mla_slot1[3];
        assert_eq!(&c1_actual[..256], &c1_full[..256]);
        assert!(c1_actual[256..64 * 256].iter().all(|&b| b == sentinel));
        assert_eq!(
            &c1_actual[64 * 256..64 * 256 + 32],
            &c1_full[64 * 256..64 * 256 + 32]
        );
        assert!(c1_actual[64 * 256 + 32..].iter().all(|&b| b == sentinel));
    }

    let c2_only_parts = mk_parts(&[9_216u64]);
    let (c2_host_places, _, _) =
        mk_packed_host_region(&fabric_a, &[9_216u64], &mla_fmt, 2, &rep_sharding);
    let (c2_gpu_places, _, _) =
        mk_layer_major_region(&fabric_a, &c2_only_parts, &mla_fmt, 4, 2, &rep_sharding);
    layouts_a.insert(RegionId(70), c2_host_places);
    layouts_a.insert(RegionId(71), c2_gpu_places);
    let plan_zero_rows = layouts_a
        .plan(&[LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Tail {
                index: 0,
                valid_tokens: 1,
            },
            src: SlotRef {
                region: RegionId(70),
                index: 0,
                span: None,
            },
            dst: SlotRef {
                region: RegionId(71),
                index: 0,
                span: None,
            },
        }])
        .unwrap();
    assert!(plan_zero_rows.is_empty());

    // 5. GPU(4) -> GPU(4) (P->D handoff): 4-to-4 parallel copy (all 4 ranks independently).
    let g2g = [LogicalCopy {
        kind: KindId(0),
        anchor: LogicalAnchor::Page { index: 1 },
        src: SlotRef {
            region: r_gpu_src_mla,
            index: 1,
            span: None,
        },
        dst: SlotRef {
            region: r_gpu_dst_mla,
            index: 0,
            span: None,
        },
    }];
    let plan_g2g = layouts_a.plan(&g2g).unwrap();
    assert_eq!(plan_g2g.payload_bytes(), 4 * 46_080);
    run(&fabric_a, &layouts_a, &g2g);
    assert_eq!(gpu_dst_mla_bufs.len(), 4);
    for buf in &gpu_dst_mla_bufs {
        assert_eq!(read_slot_parts(buf, &gpu_mla_geom, 0), expected_mla_slot1);
    }

    // 6. Cross-node remote import: export 1-rank Host from peer A, import into peer B,
    //    fan out RemoteHost(1) -> LocalGPU(4) (both full page AND PlanarTailFormat tail),
    //    and write back LocalGPU(4) -> RemoteHost(1)!
    let catalog_a = RegionCatalog::new(fabric_a.clone(), layouts_a.clone());
    let specs_mla = catalog_a.export_versioned(1, r_host_a_mla, 1, 1).unwrap();
    assert_eq!(specs_mla.len(), 1, "replicated host region exports 1 rank");
    let catalog_b = RegionCatalog::new(fabric_b.clone(), layouts_b.clone());
    catalog_b
        .ensure_imported(
            &[(1, format!("loopback:rep-peer-a-{}", std::process::id()))],
            &specs_mla,
        )
        .unwrap();

    let (gpu_b_mla_places, gpu_b_mla_bufs, _) =
        mk_layer_major_region(&fabric_b, &mla_parts, &mla_fmt, 4, gpu_slots, &rep_sharding);
    for buf in &gpu_b_mla_bufs {
        // SAFETY: exclusively owned test buffers before submission.
        unsafe {
            buf.host_ptr()
                .unwrap()
                .write_bytes(sentinel, buf.len() as usize)
        };
    }
    let r_gpu_b_mla = RegionId(40);
    layouts_b.insert(r_gpu_b_mla, gpu_b_mla_places);

    // RemoteHost(1) -> LocalGPU(4) full page + partial planar tail in one batch!
    let remote_loads = [
        LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 1 },
            src: SlotRef {
                region: r_host_a_mla,
                index: 5,
                span: None,
            },
            dst: SlotRef {
                region: r_gpu_b_mla,
                index: 0,
                span: None,
            },
        },
        LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Tail {
                index: 0,
                valid_tokens,
            },
            src: SlotRef {
                region: r_host_a_mla,
                index: 5,
                span: None,
            },
            dst: SlotRef {
                region: r_gpu_b_mla,
                index: 1,
                span: None,
            },
        },
    ];
    run(&fabric_b, &layouts_b, &remote_loads);
    assert_eq!(gpu_b_mla_bufs.len(), 4);
    for buf in &gpu_b_mla_bufs {
        assert_eq!(read_slot_parts(buf, &gpu_mla_geom, 0), expected_mla_slot1);
    }
    verify_planar_tail(
        &gpu_b_mla_bufs,
        &gpu_mla_geom,
        1,
        &expected_mla_slot1,
        &mla_fmt,
    );

    // LocalGPU(4) -> RemoteHost(1) write-back!
    fill_planar_slot(&gpu_b_mla_bufs[0], &gpu_mla_geom, 2, 0x99);
    let expected_wb = read_slot_parts(&gpu_b_mla_bufs[0], &gpu_mla_geom, 2);
    let remote_store = [LogicalCopy {
        kind: KindId(0),
        anchor: LogicalAnchor::Page { index: 2 },
        src: SlotRef {
            region: r_gpu_b_mla,
            index: 2,
            span: None,
        },
        dst: SlotRef {
            region: r_host_a_mla,
            index: 7,
            span: None,
        },
    }];
    run(&fabric_b, &layouts_b, &remote_store);
    assert_eq!(
        read_slot_parts(&host_a_mla_buf, &host_mla_geom, 7),
        expected_wb
    );

    // 7. Replicated <-> non-replicated mismatch is rejected cleanly.
    let (sharded_places, _, _) =
        mk_layer_major_region(&fabric_a, &mla_parts, &mla_fmt, 4, gpu_slots, &[]);
    let r_sharded = RegionId(99);
    layouts_a.insert(r_sharded, sharded_places);
    assert!(matches!(
        layouts_a.plan(&[LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: 0 },
            src: SlotRef { region: r_host_a_mla, index: 0, span: None },
            dst: SlotRef { region: r_sharded, index: 0, span: None },
        }]),
        Err(LayoutError::Incompatible(r1, r2)) if r1 == r_host_a_mla && r2 == r_sharded
    ));
}

#[test]
fn push_grants_use_absolute_pages_and_only_replicate_locally_after_commit() {
    let name = format!("tp4-push-{}", std::process::id());
    let sender = Fabric::new(FabricConfig::default()).unwrap();
    let receiver = Fabric::new(FabricConfig {
        name: name.clone(),
        ..Default::default()
    })
    .unwrap();
    let src = Arc::new(Layouts::default());
    let dst = Arc::new(Layouts::default());
    let exporter = RegionCatalog::new(receiver.clone(), dst.clone());
    let importer = RegionCatalog::new(sender.clone(), src.clone());
    let spec = ShardingSpec {
        replicated: true,
        ..Default::default()
    }
    .encode();
    let mut targets = Vec::new();
    let mut source = Vec::new();
    let mut target = Vec::new();
    for rank in 0..4 {
        let (a, from) = place(&sender, rank, Geometry::single(0, 4, 4), "", "");
        let (b, to) = place(&receiver, rank, Geometry::single(0, 4, 4), "", "");
        for page in 0..16 {
            // SAFETY: isolated host allocation, before any transfer.
            unsafe {
                from.host_ptr()
                    .unwrap()
                    .add(page * 4)
                    .write_bytes(page as u8, 4)
            };
        }
        targets.push(to);
        source.push(a.with_sharding(spec.clone()));
        target.push(b.with_sharding(spec.clone()));
    }
    src.insert(RegionId(1), source);
    dst.insert(RegionId(2), target);
    let exports = exporter.export_local_region(7, RegionId(2)).unwrap();
    importer
        .ensure_imported(&[(7, format!("loopback:{name}"))], &exports)
        .unwrap();

    let copies: Vec<_> = (3..13).map(|i| item(i, i, 15 - i)).collect();
    let pages: Vec<_> = copies
        .iter()
        .enumerate()
        .map(|(i, c)| (i as u32 + 3, c.dst))
        .collect();
    assert_eq!(src.plan(&copies).unwrap().payload_bytes(), 160);
    let mut tail = item(13, 13, 2);
    tail.anchor = LogicalAnchor::Tail {
        index: 13,
        valid_tokens: 1,
    };
    let ordinary_tail = src.plan(&[tail]).unwrap().payload_bytes();
    assert_eq!(
        src.plan_push(&[copies[0], tail], &[KindId(2)])
            .unwrap()
            .payload_bytes(),
        4 + ordinary_tail,
    );
    let mut mover = KvMover::new(sender, src.clone()).unwrap();
    let drain = |mover: &mut KvMover| {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(result) = mover.poll().pop() {
                assert_eq!(result, (1, true));
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
    };
    for grant in copies.chunks(3) {
        let push = src.plan_push(grant, &[KindId(2)]).unwrap();
        assert_eq!(push.payload_bytes(), 4 * grant.len() as u64);
        assert!(!mover.submit_plan(1, push, Priority::Expedited).unwrap());
        drain(&mut mover);
    }
    for (rank, target) in targets.iter().enumerate() {
        for &(logical, slot) in &pages {
            let value = if logical as usize % 4 == rank {
                logical as u8
            } else {
                0xef
            };
            let offset = slot.index as usize * 4;
            assert_eq!(&read(target)[offset..offset + 4], &[value; 4]);
        }
    }
    assert!(dst.plan_fanout(&[pages[0], pages[0]]).is_err());
    assert!(src.plan_fanout(&pages).is_err());
    let mut local = KvMover::new(receiver, dst.clone()).unwrap();
    assert!(
        !local
            .submit_plan(1, dst.plan_fanout(&pages).unwrap(), Priority::Expedited)
            .unwrap()
    );
    drain(&mut local);
    for target in &targets {
        for &(logical, slot) in &pages {
            let offset = slot.index as usize * 4;
            assert_eq!(&read(target)[offset..offset + 4], &[logical as u8; 4]);
        }
        assert_eq!(&read(target)[..4], &[0xef; 4]);
    }
}

#[test]
fn remote_replicas_stripe_pages_and_join_before_publication() {
    use keel_transport::{Batch, Loc, OpKind, RegionRef, Transfer};
    let name = format!("tp4-replicated-{}", std::process::id());
    let sender = Fabric::new(FabricConfig {
        name: name.clone(),
        ..Default::default()
    })
    .unwrap();
    let receiver = Fabric::new(FabricConfig::default()).unwrap();
    let src = Arc::new(Layouts::default());
    let dst = Arc::new(Layouts::default());
    let exporter = RegionCatalog::new(sender.clone(), src.clone());
    let importer = RegionCatalog::new(receiver.clone(), dst.clone());
    let mut destinations = Vec::new();
    for (id, replicated) in [(1, true), (3, false)] {
        let spec = ShardingSpec {
            replicated,
            ..Default::default()
        }
        .encode();
        let mut from = Vec::new();
        let mut to = Vec::new();
        for rank in 0..4 {
            let (a, region) = place(&sender, rank, Geometry::single(0, 4, 4), "", "");
            for page in 0..16 {
                let value = page as u8 + if replicated { 0 } else { 16 * rank as u8 };
                // SAFETY: each initialized page is within the private host registration.
                unsafe {
                    region
                        .host_ptr()
                        .unwrap()
                        .add(page * 4)
                        .write_bytes(value, 4)
                };
            }
            let (b, target) = place(&receiver, rank, Geometry::single(0, 4, 4), "", "");
            destinations.push(target);
            from.push(a.with_sharding(spec.clone()));
            to.push(b.with_sharding(spec.clone()));
        }
        src.insert(RegionId(id), from);
        dst.insert(RegionId(id + 1), to);
        let specs = exporter.export_versioned(7, RegionId(id), 2, 3).unwrap();
        importer
            .ensure_imported(&[(7, format!("loopback:{name}"))], &specs)
            .unwrap();
    }
    let repeated = [item(0, 7, 0), item(1, 7, 1), item(2, 9, 2), item(3, 7, 3)];
    let plan = dst.plan(&repeated).unwrap();
    let OpKind::Move(reads) = &plan.fabric_ops()[0].kind else {
        panic!()
    };
    assert_eq!(reads.len(), 2);
    assert_eq!(plan.fabric_ops()[1].after, [0]);
    run(&receiver, &dst, &repeated);
    for target in &destinations[..4] {
        for (page, value) in [7, 7, 9, 7].into_iter().enumerate() {
            assert_eq!(&read(target)[page * 4..page * 4 + 4], &[value; 4]);
        }
    }
    assert!(dst.plan(&[repeated[0], item(1, 9, 0)]).is_err());

    for n in [1, 3, 5, 13, 16] {
        let mut copies = Vec::new();
        for page in 0..n {
            let mut copy = item(page, page, 15 - page);
            copies.push(copy);
            copy.kind = KindId(3);
            copy.src.region = RegionId(3);
            copy.dst.region = RegionId(4);
            copies.push(copy);
        }
        let plan = dst.plan(&copies).unwrap();
        let ops = plan.fabric_ops();
        let mut network = 0;
        for op in ops {
            let OpKind::Move(ts) = &op.kind else { panic!() };
            for t in ts {
                let loc = t.src.loc().unwrap();
                if matches!(loc.region(), RegionRef::Remote(_)) {
                    network += loc.len();
                } else {
                    assert_eq!(t.dsts.len(), 3);
                }
            }
        }
        let full = u64::from(n) * 4;
        assert_eq!(network, full * 4 + if n >= 4 { full } else { full * 4 });
        let cost = plan.estimate().unwrap();
        assert_eq!(cost.remote_read_bytes, network);
        assert_eq!(cost.remote_write_bytes, 0);
        assert_eq!(cost.write_bytes, full * 8);
        if n >= 4 {
            assert_eq!(ops[2].after, [1]);
            let OpKind::Move(reads) = &ops[1].kind else {
                panic!()
            };
            assert_eq!(reads.len(), 4);
            for (r, t) in reads.iter().enumerate() {
                assert_eq!(
                    t.src.loc().unwrap().len(),
                    ((n as usize + 3 - r) / 4 * 4) as u64
                );
            }
        }
        for target in &destinations {
            // SAFETY: all prior tickets have drained.
            unsafe { target.host_ptr().unwrap().write_bytes(0xef, 64) };
        }
        run(&receiver, &dst, &copies);
        for (rank, target) in destinations.iter().enumerate() {
            for page in 0..n as usize {
                let start = (15 - page) * 4;
                let expected = page as u8 + if rank < 4 { 0 } else { 16 * (rank as u8 - 4) };
                assert_eq!(&read(target)[start..start + 4], &[expected; 4]);
            }
        }
        if n == 5 {
            for phase in [1, 2] {
                for target in &destinations {
                    // SAFETY: no pending reader or writer owns these local destinations.
                    unsafe { target.host_ptr().unwrap().write_bytes(0xef, 64) };
                }
                let mut broken = ops.to_vec();
                let OpKind::Move(ts) = &mut broken[phase].kind else {
                    panic!()
                };
                ts.push(Transfer::fill(
                    0,
                    Loc::span(RegionRef::Local(destinations[0].clone()), 64, 1),
                ));
                let ticket = receiver.submit(Batch::new(broken), Default::default());
                let result = ticket.wait_timeout(Duration::from_secs(5)).unwrap();
                assert!(matches!(result.status, Status::Partial | Status::Failed));
                assert_eq!(ticket.op_done(2), Some(false));
                assert_eq!(ticket.op_done(1), Some(phase == 2));
                if phase == 1 {
                    // Rank 1 cannot receive rank 0's first page after a failed read operation.
                    assert_eq!(&read(&destinations[1])[60..64], &[0xef; 4]);
                }
            }
        }
        if n == 16 {
            let mut mover = KvMover::new(receiver.clone(), dst.clone()).unwrap();
            for ticket in 1..=2 {
                assert!(!mover.submit(ticket, &copies, Priority::Expedited).unwrap());
                if ticket == 1 {
                    mover.cancel(ticket);
                } else {
                    dst.remove(RegionId(2));
                }
                assert!(!mover.quiescent(&[RegionId(2)]));
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    if let Some(done) = mover.poll().first() {
                        assert_eq!(*done, (ticket, false));
                        break;
                    }
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }
                assert!(mover.quiescent(&[RegionId(2)]));
            }
        }
    }
}

/// A model with 16 one-byte rows per page. P keeps four identical copies,
/// D stripes positions across eight ranks. The slot number never selects a row owner.
struct Interleaved {
    omit_last: bool,
}

impl TransferPlanner for Interleaved {
    fn name(&self) -> &str {
        "interleaved"
    }
    fn can_transfer(&self, kind: KindId, src: &RegionTopology, dst: &RegionTopology) -> bool {
        kind == KindId(2)
            && [src, dst].iter().all(|t| {
                let (count, bytes) = if t.sharding().unwrap().replicated {
                    (4, 16)
                } else {
                    (8, 2)
                };
                t.ranks.len() == count && t.ranks.iter().all(|r| r.geometry.page_bytes() == bytes)
            })
    }
    fn rank_payload(
        &self,
        copy: &LogicalCopy,
        topology: &RegionTopology,
        rank: &RankPlace,
    ) -> Result<RankPayload, LayoutError> {
        let LogicalAnchor::Tail { valid_tokens, .. } = copy.anchor else {
            return Ok(RankPayload::Whole);
        };
        let rows = if topology.sharding()?.replicated {
            valid_tokens
        } else {
            valid_tokens.saturating_sub(rank.rank).div_ceil(8)
        };
        Ok(if rows == 0 {
            RankPayload::Inactive
        } else {
            RankPayload::TailPrefix(rows.into())
        })
    }
    fn plan(
        &self,
        copies: &[&LogicalCopy],
        src: &RegionTopology,
        _: &RegionTopology,
    ) -> Result<TransferStep, LayoutError> {
        let scatter = src.sharding()?.replicated;
        let mut slices = Vec::new();
        for (item, copy) in copies.iter().enumerate() {
            let rows = match copy.anchor {
                LogicalAnchor::Page { .. } => 16,
                LogicalAnchor::Tail { valid_tokens, .. } if valid_tokens < 16 => valid_tokens,
                _ => return Err(LayoutError::InvalidPlan("invalid interleaved page")),
            };
            for row in 0..rows {
                for replica in 0..if scatter { 1 } else { 4 } {
                    let mut s = RankSlice {
                        item,
                        src_rank: replica,
                        src_offset: row.into(),
                        dst_rank: row % 8,
                        dst_offset: (row / 8).into(),
                        len: 1,
                    };
                    if !scatter {
                        std::mem::swap(&mut s.src_rank, &mut s.dst_rank);
                        std::mem::swap(&mut s.src_offset, &mut s.dst_offset);
                    }
                    if !self.omit_last || s.dst_rank != 7 {
                        slices.push(s);
                    }
                }
            }
        }
        Ok(TransferStep::Slices(slices))
    }
}

#[test]
fn interleaved_scatter_and_gather_use_only_the_valid_rows_of_each_tail() {
    let fabric = Fabric::new(Default::default()).unwrap();
    let make = |count, layout: &str, bytes| {
        let spec = ShardingSpec {
            layout: layout.into(),
            replicated: count == 4,
            routes: [("p", "d"), ("d", "p")]
                .into_iter()
                .map(|(from, to)| Route {
                    from: from.into(),
                    to: to.into(),
                    planner: "interleaved".into(),
                })
                .collect(),
            ..Default::default()
        };
        spec.validate().unwrap();
        (0..count)
            .map(|rank| {
                let (place, region) =
                    place(&fabric, rank, Geometry::single(0, bytes, bytes), "", "");
                (place.with_sharding(spec.encode()), region)
            })
            .unzip::<_, _, Vec<_>, Vec<_>>()
    };
    let (sources, data) = make(4, "p", 16);
    let (targets, shards) = make(8, "d", 2);
    let (recovered, replicas) = make(4, "p", 16);
    for region in &data {
        for offset in 0..64 {
            // SAFETY: all ranks are private, 64-byte registrations prior to publication.
            unsafe { region.host_ptr().unwrap().add(offset).write(offset as u8) };
        }
    }
    let layouts = Layouts::default();
    layouts.insert(RegionId(1), sources.clone());
    layouts.insert(RegionId(2), targets.clone());
    layouts.insert(RegionId(3), recovered);
    let mut partial = item(19, 3, 6);
    partial.anchor = LogicalAnchor::Tail {
        index: 19,
        valid_tokens: 11,
    };
    let mut short = item(22, 1, 5);
    short.anchor = LogicalAnchor::Tail {
        index: 22,
        valid_tokens: 3,
    };
    let copies = [item(9, 2, 3), partial, short];
    let src = layouts.topology(RegionId(1)).unwrap();
    let dst = layouts.topology(RegionId(2)).unwrap();
    assert!(matches!(
        layouts.probe(KindId(2), &src, &dst),
        Err(LayoutError::MissingPlanner(_))
    ));
    layouts
        .register_planner(Arc::new(Interleaved { omit_last: false }))
        .unwrap();
    assert!(matches!(
        layouts.probe(KindId(2), &src, &dst),
        Ok(keel_engine::TransferRoute::Model(_))
    ));
    assert!(layouts.probe(KindId(4), &src, &dst).is_err());
    assert!(layouts.plan_push(&copies, &[KindId(2)]).is_err());
    let cost = layouts.plan(&copies).unwrap().estimate().unwrap();
    assert_eq!(cost.read_bytes, 30);
    assert_eq!(cost.write_bytes, 30);
    assert_eq!(cost.operations, 8);
    run(&fabric, &layouts, &copies);
    for (rank, region) in shards.iter().enumerate() {
        let mut expected = [0xef; 64];
        expected[6] = 32 + rank as u8;
        expected[7] = 40 + rank as u8;
        expected[12] = 48 + rank as u8;
        if rank < 3 {
            expected[10] = 16 + rank as u8;
            expected[13] = 56 + rank as u8;
        }
        assert_eq!(read(region), expected);
    }
    let reverse = copies.map(|mut copy| {
        std::mem::swap(&mut copy.src, &mut copy.dst);
        copy.dst.region = RegionId(3);
        copy
    });
    let cost = layouts.plan(&reverse).unwrap().estimate().unwrap();
    assert_eq!(cost.write_bytes, 4 * 30);
    run(&fabric, &layouts, &reverse);
    for region in &replicas {
        let mut expected = [0xef; 64];
        expected[16..19].copy_from_slice(&read(&data[0])[16..19]);
        expected[32..59].copy_from_slice(&read(&data[0])[32..59]);
        assert_eq!(read(region), expected);
    }
    let broken = Layouts::default();
    broken
        .register_planner(Arc::new(Interleaved { omit_last: true }))
        .unwrap();
    broken.insert(RegionId(1), sources);
    broken.insert(RegionId(2), targets);
    assert!(matches!(
        broken.plan(&copies),
        Err(LayoutError::InvalidPlan(
            "incomplete destination rank group"
        ))
    ));
    let plan = layouts.plan(&copies).unwrap();
    layouts.remove(RegionId(1));
    assert!(layouts.probe(KindId(2), &src, &dst).is_err());
    let ticket =
        TransferExecutor::submit(&fabric, plan, Priority::Normal, &Notifier::new().unwrap());
    assert_eq!(ticket.try_get(), Some(Status::Failed));
}

#[test]
fn abandoned_custom_operation_fences_both_ends_without_claiming_completion() {
    let fabric = Fabric::new(Default::default()).unwrap();
    let layouts = Layouts::default();
    let plugin = Arc::new(Delayed::default());
    layouts.register_planner(plugin.clone()).unwrap();
    let (a, src) = place(&fabric, 0, Geometry::single(0, 8, 8), "prefill", "delayed");
    let (b, dst) = place(&fabric, 0, Geometry::single(0, 8, 8), "decode", "delayed");
    layouts.insert(RegionId(1), vec![a]);
    layouts.insert(RegionId(2), vec![b]);
    let notify = Notifier::new().unwrap();
    let plan = layouts.plan(&[item(2, 2, 2)]).unwrap();
    assert_eq!(plan.estimate(), None);
    let ticket = TransferExecutor::submit(&fabric, plan, Priority::Background, &notify);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| ticket.cancel());
        }
    });
    assert_eq!(plugin.cancelled.load(Ordering::Relaxed), 1);
    assert!(!layouts.access_lost());
    drop(plugin.done.lock().pop().unwrap());
    assert!(src.is_quarantined() && dst.is_quarantined());
    assert!(layouts.access_lost());
    assert_eq!(ticket.try_get(), None);
    assert!(layouts.plan(&[item(3, 3, 3)]).is_err());
}

#[test]
fn partial_transform_submission_preserves_the_pending_completion_and_costs() {
    let fabric = Fabric::new(Default::default()).unwrap();
    let layouts = Layouts::default();
    let plugin = Arc::new(Delayed {
        panic_after_submit: true,
        cost: Some(keel_engine::TransferEstimate {
            read_bytes: 8,
            write_bytes: 4,
            host_scratch_bytes: 128,
            device_scratch_bytes: 256,
            compute_ns: 10,
            operations: 1,
            ..Default::default()
        }),
        ..Default::default()
    });
    layouts.register_planner(plugin.clone()).unwrap();
    let (src, _) = place(&fabric, 0, Geometry::single(0, 8, 8), "prefill", "delayed");
    layouts.insert(RegionId(1), vec![src]);
    for id in [2, 3] {
        let (dst, _) = place(&fabric, 0, Geometry::single(0, 4, 4), "decode", "delayed");
        layouts.insert(RegionId(id), vec![dst]);
    }
    let mut other = item(0, 0, 1);
    other.dst.region = RegionId(3);
    let plan = layouts.plan(&[item(0, 0, 1), other]).unwrap();
    let cost = plan.estimate().unwrap();
    assert_eq!((cost.read_bytes, cost.write_bytes), (16, 8));
    assert_eq!(
        (cost.host_scratch_bytes, cost.device_scratch_bytes),
        (256, 512)
    );
    assert_eq!((cost.compute_ns, cost.operations), (20, 2));
    assert!(plugin.done.lock().is_empty());
    let notify = Notifier::new().unwrap();
    let ticket = TransferExecutor::submit(&fabric, plan, Priority::Background, &notify);
    assert_eq!(plugin.cancelled.load(Ordering::Relaxed), 1);
    assert_eq!(plugin.done.lock().len(), 1);
    assert_eq!(ticket.try_get(), None);
    plugin.done.lock().pop().unwrap().finish(Status::Ok);
    assert_eq!(ticket.try_get(), Some(Status::Cancelled));
    assert!(!layouts.access_lost());
}

#[test]
fn fixed_slot_runs_prove_disjointness_before_any_write() {
    let fabric = Fabric::new(Default::default()).unwrap();
    let layouts = Layouts::default();
    for id in [1, 2] {
        let (rank, _) = place(&fabric, 0, Geometry::single(0, 8, 8), "", "");
        layouts.insert(RegionId(id), vec![rank]);
    }
    for permutation in [[0, 1, 2], [4, 2, 0], [2, 1, 3]] {
        let copies = permutation.map(|dst| item(0, 1, dst));
        assert!(layouts.plan(&copies).is_ok());
    }
    let mut copies = [item(0, 1, 0), item(1, 2, 3), item(2, 5, 0)];
    assert!(layouts.plan(&copies).is_err());
    copies[2] = item(2, 0, 4);
    copies[2].src.region = RegionId(2);
    assert!(layouts.plan(&copies).is_err());
    copies[2] = item(2, 1, 4);
    copies[2].anchor = LogicalAnchor::Tail {
        index: 2,
        valid_tokens: 0,
    };
    assert!(layouts.plan(&copies).is_err());
}
