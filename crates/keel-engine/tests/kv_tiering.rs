use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_engine::{
    BatchPolicy, BoundaryGrant, CacheControl, DefaultPolicy, Domain, HostPool, HostPoolConfig,
    KvMover, KvPool, KvPoolSpec, Layouts, LocalCache, LogicalAnchor, LogicalCopy, Notice, Output,
    PrefixHit, RankPlace, ReclaimReq, RegionCatalog, RegionId, Replica, ReplicaConfig, Request,
    RestorePlan, SchedView, SeqView, SlotRef, StepPlan, packed_geometry, planar_geometry,
};
use keel_engine_mock::{MockConfig, mock_binary_path};
use keel_engine_protocol::{Capabilities, KindId, PartSpec, SamplingParams};
use keel_render::FinishReason;
use keel_transport::{Fabric, FabricConfig, FileOpts, HostOpts, OpKind, Priority};
use parking_lot::Mutex;

#[derive(Default)]
struct CaptureOutput {
    state: Mutex<CaptureState>,
}

#[derive(Default)]
struct CaptureState {
    tokens: Vec<u32>,
    finish: Option<FinishReason>,
}

impl Output for CaptureOutput {
    fn append(&self, _epoch: u32, tokens: &[u32]) -> bool {
        self.state.lock().tokens.extend_from_slice(tokens);
        true
    }

    fn finish(&self, _epoch: u32, reason: FinishReason) -> bool {
        self.state.lock().finish = Some(reason);
        true
    }
}

fn page_copy(index: u32, source: (u32, u32), target: (u32, u32)) -> LogicalCopy {
    LogicalCopy {
        kind: KindId(0),
        anchor: LogicalAnchor::Page { index },
        src: SlotRef {
            region: RegionId(source.0),
            index: source.1,
            span: None,
        },
        dst: SlotRef {
            region: RegionId(target.0),
            index: target.1,
            span: None,
        },
    }
}

fn wait_ready(fd: i32, timeout: Duration) {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
    // SAFETY: pfd points to a live pollfd.
    let _ = unsafe { libc::poll(&mut pfd, 1, ms) };
}

fn drive_until<T>(
    replica: &mut Replica,
    timeout: Duration,
    mut check: impl FnMut(&mut Replica, Vec<Notice>) -> Option<T>,
) -> T {
    let start = Instant::now();
    loop {
        replica.poll();
        let notices = replica.take_notices();
        if let Some(val) = check(replica, notices) {
            return val;
        }
        assert!(
            start.elapsed() < timeout,
            "replica timed out waiting for event"
        );
        wait_ready(replica.wait_fd().as_raw_fd(), Duration::from_millis(10));
    }
}

fn drive_mover_to_completion(mover: &mut KvMover, cache: &LocalCache) -> usize {
    let start = Instant::now();
    let mut done_count = 0usize;
    while mover.in_flight() > 0 {
        for (ticket, ok) in mover.poll_local(cache) {
            assert!(ok, "KvMover transfer failed for ticket {ticket}");
            cache
                .moved(keel_engine::TicketId(ticket), ok)
                .expect("ack moved");
            done_count += 1;
        }
        if mover.in_flight() > 0 {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "KvMover timed out"
            );
            wait_ready(mover.wait_fd(), Duration::from_millis(5));
        }
    }
    done_count
}

fn make_request(
    id: u64,
    tokens: Vec<u32>,
    max_new: u32,
    priority: i32,
) -> (Request, Arc<CaptureOutput>) {
    let out = Arc::new(CaptureOutput::default());
    let req = Request {
        id,
        tokens,
        media: Vec::new(),
        sampling: SamplingParams {
            seed: 100 + id,
            ..SamplingParams::default()
        },
        max_new_tokens: max_new,
        priority,
        tenant: b"tenant-tiering".to_vec(),
        extra: Vec::new(),
        top_logprobs: None,
        output: out.clone(),
    };
    (req, out)
}

#[test]
fn single_node_gpu_to_host_eviction_and_h2d_prefix_hit_with_kv_mover() {
    for (variable, grouped) in [(false, false), (true, false), (false, true)] {
        exercise_tiering(variable, grouped);
    }
}

fn exercise_tiering(variable: bool, grouped: bool) {
    let cfg = MockConfig {
        page_tokens: 4,
        variable_pages: variable,
        ranks: if grouped { 4 } else { 1 },
        page_groups: if grouped {
            vec![vec![2, 0], vec![1, 3]]
        } else {
            vec![]
        },
        slot_bytes: 128,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: false,
        ..MockConfig::default()
    };
    let mut client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock"))
            .unwrap();
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());

    let host_pool = HostPool::alloc_with_config(
        &fabric,
        cache.as_ref(),
        &layouts,
        client.capabilities(),
        &HostPoolConfig {
            slots: 16,
            handoff_staging_slots: 4,
            opts: HostOpts::default(),
            align: 64,
            next_pool: None,
        },
    )
    .expect("alloc HostPool");
    assert_eq!(host_pool.staging_regions().len(), 1);

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 6,
            boundary_slots: 0,
            handoff_slots: 0,
            align: 64,
            next_pool: Some(host_pool.pool()),
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc tight KvPool chained to HostPool");
    if grouped {
        let layout = layouts.topology(kv_pool.workspace().regions[0]).unwrap();
        assert_eq!(kv_pool.every_page_slots(), 6);
        for rank in &layout.ranks {
            let keel_transport::RegionRef::Local(r) = &rank.region else {
                panic!()
            };
            assert_eq!(r.len(), 3 * 128);
        }
    }
    let gpu_pool_id = kv_pool.workspace().pool;

    let mut replica = Replica::open(
        client,
        kv_pool,
        cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy::default()),
        ReplicaConfig {
            decode_pages: 1,
            grant_pages: 1,
            grow_watermark: 1,
            next_pool: Some(host_pool.pool()),
        },
    )
    .expect("open replica");

    let mut mover = KvMover::new(fabric, layouts).expect("KvMover");

    // Request 1: 8 prompt tokens (2 full pages), seals into GPU workspace.
    let prompt_a = vec![10, 11, 12, 13, 14, 15, 16, 17];
    let (req1, _) = make_request(1, prompt_a.clone(), 2, 0);
    replica.submit(req1).unwrap();
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });

    // Reclaim GPU workspace into HostPool via KvMover at Priority::Background.
    let rec = cache.reclaim(&ReclaimReq {
        pool: gpu_pool_id,
        kind: KindId(0),
        target_free: 6,
        max_nodes: 16,
    });
    assert!(!rec.moves.is_empty(), "expected GPU -> Host eviction moves");
    if variable {
        for m in &rec.moves {
            let span = m.src.span.unwrap();
            assert!(span.len > 0 && span.len < 128);
            assert_eq!(m.dst.span.unwrap().len, span.len);
        }
    }
    let mut by_ticket: std::collections::BTreeMap<u64, Vec<LogicalCopy>> =
        std::collections::BTreeMap::new();
    for m in &rec.moves {
        by_ticket.entry(m.ticket.0).or_default().push(LogicalCopy {
            kind: m.kind,
            anchor: LogicalAnchor::Page { index: m.page },
            src: m.src,
            dst: m.dst,
        });
    }
    for (tid, pairs) in by_ticket {
        let immediate = mover
            .submit(tid, &pairs, Priority::Background)
            .expect("submit eviction move");
        if immediate {
            cache.moved(keel_engine::TicketId(tid), true).unwrap();
        }
    }
    drive_mover_to_completion(&mut mover, &cache);

    // GPU workspace should now be empty while HostPool holds the 2 pages.
    let gpu_stats = cache.pool_stats(gpu_pool_id);
    let host_stats = cache.pool_stats(host_pool.pool());
    assert_eq!(gpu_stats.used, 0);
    assert!(host_stats.used >= 2);

    // Request 2 shares prompt_a + 2 new tokens -> must load from HostPool back to GPU (H2D)!
    let mut prompt_a2 = prompt_a;
    prompt_a2.extend_from_slice(&[18, 19]);
    let (req2, out2) = make_request(2, prompt_a2, 3, 0);
    replica.submit(req2).unwrap();

    let mut saw_kv_loaded = false;
    let usage2 = drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        let mut finished = None;
        for n in notices {
            match n {
                Notice::KvLoaded {
                    req_id: 2,
                    ok: true,
                    ..
                } => saw_kv_loaded = true,
                Notice::Finished { id: 2, usage, .. } => finished = Some(usage),
                Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
                _ => {}
            }
        }
        finished
    });
    assert!(
        saw_kv_loaded,
        "expected async H2D Notice::KvLoaded for req 2"
    );
    assert!(
        usage2.hit >= 2,
        "expected >= 2 physical prefix hits loaded from HostPool, got {:?}",
        usage2
    );
    assert_eq!(out2.state.lock().tokens.len(), 3);
}

/// Policy enabling periodic Boundary (SWA) snapshots on every full prompt page.
struct BoundaryPolicy {
    inner: DefaultPolicy,
    boundary_kind: KindId,
    saw_snapshot_restore: Arc<Mutex<bool>>,
}

impl BatchPolicy for BoundaryPolicy {
    fn plan(&mut self, view: &SchedView<'_>) -> Option<StepPlan> {
        self.inner.plan(view)
    }

    fn resume(&mut self, _seq: &SeqView<'_>, hit: &PrefixHit<'_>) -> RestorePlan {
        if hit.snapshots.iter().any(|&(k, _)| k == self.boundary_kind) {
            *self.saw_snapshot_restore.lock() = true;
            RestorePlan::Snapshot(self.boundary_kind)
        } else {
            RestorePlan::Truncate
        }
    }

    fn required_boundary(&self, _caps: &Capabilities) -> Vec<KindId> {
        vec![self.boundary_kind]
    }

    fn boundary_grant(&self, _caps: &Capabilities, prompt_pages: u32) -> Option<BoundaryGrant> {
        if prompt_pages == 0 {
            None
        } else {
            Some(BoundaryGrant {
                every: 1,
                last: true,
                max_full: prompt_pages,
            })
        }
    }
}

#[test]
fn boundary_swa_snapshot_save_ordered_seal_and_load_state_restore() {
    let cfg = MockConfig {
        page_tokens: 4,
        max_queue_depth: 2,
        has_boundary: true,
        has_handoff: false,
        ..MockConfig::default()
    };
    let mut client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock"))
            .unwrap();
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());

    let host_pool = HostPool::alloc(
        &fabric,
        cache.as_ref(),
        &layouts,
        client.capabilities(),
        16,
        HostOpts::default(),
        64,
    )
    .expect("alloc HostPool with Boundary kind");

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 8,
            boundary_slots: 8,
            handoff_slots: 0,
            align: 64,
            next_pool: Some(host_pool.pool()),
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc KvPool");
    let gpu_pool_id = kv_pool.workspace().pool;

    let saw_snapshot_restore = Arc::new(Mutex::new(false));
    let mut replica = Replica::open(
        client,
        kv_pool,
        cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(BoundaryPolicy {
            inner: DefaultPolicy {
                lookahead: false,
                ..DefaultPolicy::default()
            },
            boundary_kind: KindId(1),
            saw_snapshot_restore: saw_snapshot_restore.clone(),
        }),
        ReplicaConfig {
            decode_pages: 1,
            grant_pages: 1,
            grow_watermark: 1,
            next_pool: Some(host_pool.pool()),
        },
    )
    .expect("open replica");
    let mut mover = KvMover::new(fabric, layouts).expect("KvMover");

    // Request 1: 8-token prompt (2 full pages), seals both pages with Boundary SaveState.
    let prompt = vec![31, 32, 33, 34, 35, 36, 37, 38];
    let (req1, out1) = make_request(1, prompt.clone(), 3, 0);
    replica.submit(req1).unwrap();
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(out1.state.lock().tokens.len(), 3);

    // Evict GPU (EveryPage + Boundary) -> HostPool via KvMover.
    let rec = cache.reclaim(&ReclaimReq {
        pool: gpu_pool_id,
        kind: KindId(0),
        target_free: 8,
        max_nodes: 16,
    });
    assert!(!rec.moves.is_empty());
    // Must move both EveryPage (KindId(0)) and Boundary (KindId(1)) slots!
    assert!(
        rec.moves.len() >= 4,
        "expected both EveryPage and Boundary moves, got {}",
        rec.moves.len()
    );
    let mut by_ticket: std::collections::BTreeMap<u64, Vec<LogicalCopy>> =
        std::collections::BTreeMap::new();
    for m in &rec.moves {
        by_ticket.entry(m.ticket.0).or_default().push(LogicalCopy {
            kind: m.kind,
            anchor: LogicalAnchor::Page { index: m.page },
            src: m.src,
            dst: m.dst,
        });
    }
    for (tid, pairs) in by_ticket {
        if mover.submit(tid, &pairs, Priority::Background).unwrap() {
            cache.moved(keel_engine::TicketId(tid), true).unwrap();
        }
    }
    drive_mover_to_completion(&mut mover, &cache);

    // Request 2 shares the 8-token prefix + 2 new tokens -> restores Boundary via LoadState!
    let mut prompt2 = prompt;
    prompt2.extend_from_slice(&[39, 40]);
    let (req2, out2) = make_request(2, prompt2, 3, 0);
    replica.submit(req2).unwrap();
    let usage2 = drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 2, usage, .. } => Some(usage),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });
    assert!(
        *saw_snapshot_restore.lock(),
        "expected RestorePlan::Snapshot to trigger LoadState"
    );
    assert!(
        usage2.hit >= 2,
        "expected >= 2 physical prefix hits with Boundary snapshot, got {:?}",
        usage2
    );
    assert_eq!(out2.state.lock().tokens.len(), 3);
}

#[test]
fn grow_exhaustion_triggers_pressure_and_preemption_recovery() {
    let cfg = MockConfig {
        page_tokens: 4,
        max_queue_depth: 1,
        has_boundary: false,
        has_handoff: false,
        ..MockConfig::default()
    };
    let mut client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock"))
            .unwrap();
    let fabric = Fabric::new(FabricConfig::default()).expect("fabric");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());

    // Only 4 EveryPage slots total (16 tokens max across all active sequences!).
    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 4,
            boundary_slots: 0,
            handoff_slots: 0,
            align: 64,
            next_pool: None,
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc tight 4-slot KvPool");

    let mut replica = Replica::open(
        client,
        kv_pool,
        cache,
        fabric,
        layouts,
        Box::new(DefaultPolicy {
            lookahead: false,
            ..DefaultPolicy::default()
        }),
        ReplicaConfig {
            decode_pages: 0,
            grant_pages: 1,
            grow_watermark: 0,
            next_pool: None,
        },
    )
    .expect("open replica");

    // Two concurrent requests each start with 2 prompt pages (8 tokens) -> 4/4 GPU slots consumed!
    // Generating 6 tokens each requires growing to 4 pages -> forces WorkspacePressure + preemption.
    let (req_low, out_low) = make_request(1, vec![1, 2, 3, 4, 5, 6, 7, 8], 6, 1);
    let (req_high, out_high) = make_request(2, vec![11, 12, 13, 14, 15, 16, 17, 18], 6, 10);
    replica.submit(req_low).unwrap();
    replica.submit(req_high).unwrap();

    let mut saw_pressure = false;
    let mut finish_order = Vec::new();
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        for n in notices {
            match n {
                Notice::WorkspacePressure => saw_pressure = true,
                Notice::Finished { id, outputs, .. } => {
                    assert_eq!(outputs, 6);
                    finish_order.push(id);
                }
                Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
                _ => {}
            }
        }
        (finish_order.len() == 2).then_some(())
    });

    assert!(
        saw_pressure,
        "expected Notice::WorkspacePressure on tight workspace"
    );
    assert_eq!(
        finish_order,
        vec![2, 1],
        "higher-priority req 2 should finish first after preempting req 1"
    );
    assert_eq!(out_high.state.lock().tokens.len(), 6);
    assert_eq!(out_low.state.lock().tokens.len(), 6);
}

#[test]
fn cross_fabric_loopback_region_catalog_and_cross_layout_rdma() {
    let f_src = Fabric::new(FabricConfig {
        name: "loop-src-node".into(),
        ..FabricConfig::default()
    })
    .expect("src fabric");
    let f_dst = Fabric::new(FabricConfig {
        name: "loop-dst-node".into(),
        ..FabricConfig::default()
    })
    .expect("dst fabric");

    let parts = [
        PartSpec { offset: 0, len: 48 },
        PartSpec {
            offset: 64,
            len: 80,
        },
    ];
    let slots = 4u32;
    let (planar_g, planar_pl, planar_len) = planar_geometry(&parts, 64, slots).unwrap();
    let (packed_g, packed_len) = packed_geometry(&parts, 144, 64, slots).unwrap();

    let src_reg = f_src.alloc_host(planar_len, HostOpts::default()).unwrap();
    let dst_reg = f_dst.alloc_host(packed_len, HostOpts::default()).unwrap();

    // Fill source planar slots with deterministic bytes.
    // SAFETY: host region is writable for its allocated length.
    unsafe {
        let buf = std::slice::from_raw_parts_mut(src_reg.host_ptr().unwrap(), planar_len as usize);
        for slot in 0..slots {
            for (p_idx, pl) in planar_pl.iter().enumerate() {
                let start = (pl.base + u64::from(slot) * pl.stride) as usize;
                buf[start..start + pl.len as usize].fill(((slot as u8) << 4) | ((p_idx as u8) + 1));
            }
        }
    }

    let src_layouts = Arc::new(Layouts::default());
    src_layouts.insert(RegionId(10), vec![RankPlace::local(0, src_reg, planar_g)]);
    let src_catalog = RegionCatalog::new(f_src, src_layouts);
    let specs = src_catalog
        .export_local_region(1, RegionId(10))
        .expect("export local region");

    let dst_layouts = Arc::new(Layouts::default());
    dst_layouts.insert(
        RegionId(20),
        vec![RankPlace::local(0, dst_reg.clone(), packed_g.clone())],
    );
    let dst_catalog = RegionCatalog::new(f_dst.clone(), dst_layouts.clone());
    let mut bad = specs[0].clone();
    bad.region = RegionId(11);
    bad.transport_desc.clear();
    assert!(
        dst_catalog
            .ensure_imported(
                &[(1, "loopback:loop-src-node".into())],
                &[specs[0].clone(), bad]
            )
            .is_err()
    );
    assert!(!dst_catalog.is_imported(RegionId(10)));
    assert!(dst_layouts.ranks(RegionId(10)).is_none());
    dst_catalog
        .ensure_imported(&[(1, "loopback:loop-src-node".into())], &specs)
        .expect("import remote region");
    assert!(dst_catalog.is_imported(RegionId(10)));

    // Execute remote RDMA READ (src=Remote planar -> dst=Local packed) via KvMover.
    let mut mover = KvMover::new(f_dst, dst_layouts.clone()).unwrap();
    let pairs = [
        page_copy(0, (10, 2), (20, 1)),
        page_copy(1, (10, 3), (20, 0)),
    ];
    let immediate = mover
        .submit(99, &pairs, Priority::Expedited)
        .expect("submit RDMA read");
    assert!(!immediate);
    let start = Instant::now();
    loop {
        let done = mover.poll();
        if !done.is_empty() {
            assert_eq!(done, vec![(99, true)]);
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        wait_ready(mover.wait_fd(), Duration::from_millis(5));
    }

    // Verify copied bytes on destination packed layout.
    // SAFETY: transfer completed and dst_reg is host-accessible.
    unsafe {
        let dst = std::slice::from_raw_parts(dst_reg.host_ptr().unwrap(), packed_len as usize);
        for &(src_slot, dst_slot) in &[(2u32, 1u32), (3u32, 0u32)] {
            for (p_idx, part) in packed_g.parts().iter().enumerate() {
                let start = (part.base + u64::from(dst_slot) * part.stride) as usize;
                let expected = ((src_slot as u8) << 4) | ((p_idx as u8) + 1);
                assert!(
                    dst[start..start + part.len as usize]
                        .iter()
                        .all(|&b| b == expected)
                );
            }
        }
    }

    // Invalidating a peer and a region must commute even during imports.
    std::thread::scope(|scope| {
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
        for op in 0..3 {
            let catalog = &dst_catalog;
            let barrier = barrier.clone();
            let specs = &specs;
            scope.spawn(move || {
                barrier.wait();
                for _ in 0..256 {
                    match op {
                        0 => catalog.remove_peer(1),
                        1 => catalog.remove_regions(&[RegionId(10)]),
                        _ => match catalog
                            .ensure_imported(&[(1, "loopback:loop-src-node".into())], specs)
                        {
                            Ok(()) | Err(keel_engine::CatalogError::Invalidated) => {}
                            Err(err) => panic!("{err}"),
                        },
                    }
                }
            });
        }
    });
    assert_eq!(
        dst_catalog.is_imported(RegionId(10)),
        dst_layouts.ranks(RegionId(10)).is_some()
    );
    dst_catalog.remove_peer(1);
    assert!(!dst_catalog.is_imported(RegionId(10)));
    assert!(dst_layouts.ranks(RegionId(10)).is_none());
}

#[test]
fn cross_fabric_remote_file_storage_uses_remote_copy() {
    struct TempDir(std::path::PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let base_dir = std::env::var_os("KEEL_TEST_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
    let dir = TempDir(base_dir.join(format!("keel-remote-file-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).expect("create O_DIRECT test dir");

    let storage_a_name = format!("loop-storage-a-{}", std::process::id());
    let storage_b_name = format!("loop-storage-b-{}", std::process::id());
    let compute_name = format!("loop-compute-{}", std::process::id());

    let f_a = Fabric::new(FabricConfig {
        name: storage_a_name.clone(),
        ..FabricConfig::default()
    })
    .expect("storage A fabric");
    let f_b = Fabric::new(FabricConfig {
        name: storage_b_name.clone(),
        ..FabricConfig::default()
    })
    .expect("storage B fabric");
    let f_compute = Fabric::new(FabricConfig {
        name: compute_name,
        ..FabricConfig::default()
    })
    .expect("compute fabric");

    let parts = [
        PartSpec {
            offset: 0,
            len: 4096,
        },
        PartSpec {
            offset: 4096,
            len: 4096,
        },
    ];
    let slots = 4u32;
    let align = 4096u64;
    let (file_g, file_len) = packed_geometry(&parts, 8192, align, slots).unwrap();
    let (host_g, host_len) = packed_geometry(&parts, 8192, align, slots).unwrap();

    let file_a = f_a
        .open_file(&dir.0.join("peer_a.kv"), file_len, FileOpts::default())
        .expect("open peer A O_DIRECT file");
    let file_b = f_b
        .open_file(&dir.0.join("peer_b.kv"), file_len, FileOpts::default())
        .expect("open peer B O_DIRECT file");

    let layouts_a = Arc::new(Layouts::default());
    layouts_a.insert(
        RegionId(101),
        vec![RankPlace::local(0, file_a, file_g.clone())],
    );
    let cat_a = RegionCatalog::new(f_a, layouts_a);
    let specs_a = cat_a
        .export_local_region(11, RegionId(101))
        .expect("export file A");

    let layouts_b = Arc::new(Layouts::default());
    layouts_b.insert(RegionId(102), vec![RankPlace::local(0, file_b, file_g)]);
    let cat_b = RegionCatalog::new(f_b, layouts_b);
    let specs_b = cat_b
        .export_local_region(12, RegionId(102))
        .expect("export file B");

    let src_host = f_compute.alloc_host(host_len, HostOpts::default()).unwrap();
    let dst_host = f_compute.alloc_host(host_len, HostOpts::default()).unwrap();
    // SAFETY: host region is exclusively owned and writable before submission.
    unsafe {
        let src = std::slice::from_raw_parts_mut(src_host.host_ptr().unwrap(), host_len as usize);
        for slot in 0..slots {
            for (p_idx, part) in host_g.parts().iter().enumerate() {
                let start = (part.base + u64::from(slot) * part.stride) as usize;
                let fill = 0x20u8 + ((slot as u8) << 3) + (p_idx as u8);
                src[start..start + part.len as usize].fill(fill);
            }
        }
    }

    let layouts = Arc::new(Layouts::default());
    layouts.insert(
        RegionId(201),
        vec![RankPlace::local(0, src_host, host_g.clone())],
    );
    layouts.insert(
        RegionId(202),
        vec![RankPlace::local(0, dst_host.clone(), host_g.clone())],
    );
    let catalog = RegionCatalog::new(f_compute.clone(), layouts.clone());
    let mut all_specs = specs_a;
    all_specs.extend(specs_b);
    catalog
        .ensure_imported(
            &[
                (11, format!("loopback:{storage_a_name}")),
                (12, format!("loopback:{storage_b_name}")),
            ],
            &all_specs,
        )
        .expect("import remote file regions");

    let write_pairs = [
        page_copy(0, (201, 0), (202, 3)),
        page_copy(1, (201, 1), (101, 2)),
        page_copy(2, (201, 2), (102, 1)),
    ];

    let plan = layouts.plan(&write_pairs).expect("build mixed ops");
    let ops = plan.fabric_ops();
    assert_eq!(ops.len(), 3);
    assert!(matches!(ops[0].kind, OpKind::Move(ref t) if t.len() == 1));
    assert!(matches!(
        ops[1].kind,
        OpKind::RemoteCopy { ref peer, ref transfers }
            if peer.name() == storage_a_name && transfers.len() == 1
    ));
    assert!(matches!(
        ops[2].kind,
        OpKind::RemoteCopy { ref peer, ref transfers }
            if peer.name() == storage_b_name && transfers.len() == 1
    ));

    let mut mover = KvMover::new(f_compute, layouts.clone()).unwrap();
    let immediate = mover
        .submit(1, &write_pairs, Priority::Background)
        .expect("submit remote file eviction");
    assert!(!immediate);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let done = mover.poll();
        if !done.is_empty() {
            assert_eq!(done, vec![(1, true)]);
            break;
        }
        assert!(Instant::now() < deadline);
        wait_ready(mover.wait_fd(), Duration::from_millis(5));
    }

    // Read slots back from both remote storage files into local host slots 0 and 1.
    let read_pairs = [
        page_copy(0, (101, 2), (202, 0)),
        page_copy(1, (102, 1), (202, 1)),
    ];
    let plan = layouts.plan(&read_pairs).expect("build read ops");
    let read_ops = plan.fabric_ops();
    assert_eq!(read_ops.len(), 2);
    assert!(
        read_ops
            .iter()
            .all(|op| matches!(op.kind, OpKind::RemoteCopy { .. }))
    );

    let immediate = mover
        .submit(2, &read_pairs, Priority::Expedited)
        .expect("submit remote file read");
    assert!(!immediate);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let done = mover.poll();
        if !done.is_empty() {
            assert_eq!(done, vec![(2, true)]);
            break;
        }
        assert!(Instant::now() < deadline);
        wait_ready(mover.wait_fd(), Duration::from_millis(5));
    }

    // Verify local direct copy (slot 0 -> dst 3) and remote file round-trips (1 -> dst 0, 2 -> dst 1).
    // SAFETY: all Fabric batches completed.
    unsafe {
        let dst = std::slice::from_raw_parts(dst_host.host_ptr().unwrap(), host_len as usize);
        for &(src_slot, dst_slot) in &[(0u32, 3u32), (1u32, 0u32), (2u32, 1u32)] {
            for (p_idx, part) in host_g.parts().iter().enumerate() {
                let start = (part.base + u64::from(dst_slot) * part.stride) as usize;
                let expected = 0x20u8 + ((src_slot as u8) << 3) + (p_idx as u8);
                assert!(
                    dst[start..start + part.len as usize]
                        .iter()
                        .all(|&b| b == expected),
                    "mismatch for src_slot={src_slot} dst_slot={dst_slot} part={p_idx}"
                );
            }
        }
    }
}

#[test]
fn shared_fill_survives_original_request_release() {
    use keel_engine::{AdmitReq, Key, LoadStatus, PageGrant, Use, WorkspaceSpec};
    let cache = LocalCache::new(Domain {
        cache_compat: 123,
        page_tokens: 4,
        kinds: vec![("kv".into(), keel_engine_protocol::Coverage::EveryPage)],
    });
    let workspace = || {
        cache
            .add_workspace(&WorkspaceSpec {
                kinds: vec![4],
                next: None,
            })
            .unwrap()
            .pool
    };
    let src = workspace();
    let dst = workspace();
    let keys = [Key(41)];
    let grant = |pool, n| {
        cache
            .admit(&AdmitReq {
                workspace: pool,
                keys: &keys,
                use_pages: Use::Exactly(n),
                need: &[],
                new_pages: PageGrant::Total(1),
                private: &[],
                snapshots: None,
                checkpoint: None,
                accounted: 0,
            })
            .unwrap()
    };
    let producer = grant(src, 0);
    cache.seal(producer.lease, keys[0], &[]).unwrap();
    cache.release(producer.lease).unwrap();
    let a = grant(dst, 1);
    let b = grant(dst, 1);
    assert!(b.ticket.is_none());
    cache.release(a.lease).unwrap();
    assert_eq!(cache.load_status(b.lease), LoadStatus::Waiting);
    cache.loaded(a.ticket.unwrap(), true).unwrap();
    assert_eq!(cache.load_status(b.lease), LoadStatus::Ready);
    cache.release(b.lease).unwrap();
    cache.check_invariants().unwrap();
}

#[test]
fn local_policy_discards_without_a_transfer() {
    use keel_engine::{AdmitReq, Key, PageGrant, PoolClass, PoolSpec, Use, WorkspaceSpec};
    struct OnePage;
    impl keel_pages::EvictionPolicy for OnePage {
        fn decide(&self, c: &keel_pages::EvictionCandidate) -> keel_pages::EvictionAction {
            assert_eq!(c.pages, 1);
            keel_pages::EvictionAction::TryDiscard
        }
    }
    let cache = LocalCache::new(Domain {
        cache_compat: 123,
        page_tokens: 4,
        kinds: vec![("kv".into(), keel_engine_protocol::Coverage::EveryPage)],
    })
    .with_eviction_policy(Box::new(OnePage));
    let region = cache.add_region(KindId(0), 1).unwrap();
    let host = cache
        .add_pool(&PoolSpec {
            class: PoolClass::Persistent,
            quotas: vec![(region, 1)],
            next: None,
        })
        .unwrap();
    let pool = cache
        .add_workspace(&WorkspaceSpec {
            kinds: vec![1],
            next: Some(host),
        })
        .unwrap()
        .pool;
    let grant = cache
        .admit(&AdmitReq {
            workspace: pool,
            keys: &[Key(41)],
            use_pages: Use::Exactly(0),
            need: &[],
            new_pages: PageGrant::Total(1),
            private: &[],
            snapshots: None,
            checkpoint: None,
            accounted: 0,
        })
        .unwrap();
    cache.seal(grant.lease, Key(41), &[]).unwrap();
    cache.release(grant.lease).unwrap();
    let out = cache.reclaim(&ReclaimReq {
        pool,
        kind: KindId(0),
        target_free: 1,
        max_nodes: 1,
    });
    assert_eq!((out.freed, out.pages_removed), (1, 1));
    assert!(out.moves.is_empty() && out.blocked.is_none());
    assert_eq!(cache.pool_stats(host).used, 0);
    assert_eq!(cache.eviction_stats(pool).discard_leaves, 1);
    cache.check_invariants().unwrap();
}
