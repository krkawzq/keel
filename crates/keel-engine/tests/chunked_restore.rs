use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_engine::{
    CacheControl, ChunkedRestoreConfig, DefaultPolicy, Domain, ExternalAdmit, HostPool,
    HostPoolConfig, KvMover, KvPool, KvPoolSpec, Layouts, LeaseId, LocalCache, LogicalAnchor,
    LogicalCopy, Notice, Output, RankPlace, ReclaimReq, RegionId, Replica, ReplicaConfig, Request,
    SlotRef, TicketId,
};
use keel_engine_mock::{MockConfig, mock_binary_path};
use keel_engine_protocol::{KindId, SamplingParams};
use keel_render::FinishReason;
use keel_transport::{
    Batch, Fabric, FabricConfig, FileOpts, HostOpts, Loc, Op, Priority, QosConfig, RegionRef,
    SubmitOpts, Transfer,
};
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

struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "keel_chunked_restore_{tag}_{}_{nanos}.kv",
            std::process::id()
        ));
        Self { path }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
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
        let wait = replica
            .next_deadline()
            .map(|d| {
                d.saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(10))
            })
            .unwrap_or(Duration::from_millis(10));
        wait_ready(
            replica.wait_fd().as_raw_fd(),
            wait.max(Duration::from_millis(1)),
        );
    }
}

fn drive_mover_to_completion(mover: &mut KvMover, cache: &LocalCache) -> usize {
    let start = Instant::now();
    let mut done_count = 0usize;
    while mover.in_flight() > 0 {
        for (ticket, ok) in mover.poll_local(cache) {
            assert!(ok, "KvMover transfer failed for ticket {ticket}");
            cache.moved(TicketId(ticket), ok).expect("ack moved");
            done_count += 1;
        }
        if mover.in_flight() > 0 {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "KvMover timed out"
            );
            wait_ready(mover.wait_fd(), Duration::from_millis(5));
        }
    }
    done_count
}

fn make_request(id: u64, tokens: Vec<u32>, max_new: u32) -> (Request, Arc<CaptureOutput>) {
    let out = Arc::new(CaptureOutput::default());
    let req = Request {
        id,
        tokens,
        media: Vec::new(),
        sampling: SamplingParams {
            seed: 42,
            ..SamplingParams::default()
        },
        max_new_tokens: max_new,
        priority: 0,
        tenant: b"tenant-chunked".to_vec(),
        extra: Vec::new(),
        top_logprobs: None,
        output: out.clone(),
    };
    (req, out)
}

fn slots_in(region: RegionId, ids: &[u32]) -> Vec<SlotRef> {
    ids.iter()
        .map(|&index| SlotRef {
            region,
            index,
            span: None,
        })
        .collect()
}

fn open_file_backing(
    fabric: &Fabric,
    layouts: &Layouts,
    workspace_region: RegionId,
    file_region_id: RegionId,
    file_path: &std::path::Path,
    slot_count: u32,
) -> keel_transport::Region {
    let dst_ranks = layouts.ranks(workspace_region).expect("workspace ranks");
    assert_eq!(dst_ranks.len(), 1);
    let page_bytes = dst_ranks[0].geometry.page_bytes();
    let total_bytes = page_bytes * u64::from(slot_count);
    let opts = FileOpts {
        create: true,
        preallocate: false,
        direct: false,
        align: Some(1),
        ..FileOpts::default()
    };
    let file_reg = fabric
        .open_file(file_path, total_bytes, opts)
        .expect("open file region");
    layouts.insert(
        file_region_id,
        vec![RankPlace::local(
            0,
            file_reg.clone(),
            dst_ranks[0].geometry.clone(),
        )],
    );
    file_reg
}

fn copy_workspace_pages_to_file(
    fabric: &Fabric,
    layouts: &Layouts,
    workspace_region: RegionId,
    file_reg: &keel_transport::Region,
    pages: u32,
) {
    let ws_ranks = layouts.ranks(workspace_region).expect("workspace ranks");
    let RegionRef::Local(ws_reg) = &ws_ranks[0].region else {
        panic!("expected local workspace region");
    };
    let page_bytes = ws_ranks[0].geometry.page_bytes();
    let total = page_bytes * u64::from(pages);
    let batch = Batch::new(vec![Op::moves(vec![Transfer::new(
        Loc::span(ws_reg, 0, total),
        Loc::span(file_reg, 0, total),
    )])]);
    let comp = fabric.submit(batch, SubmitOpts::default()).wait();
    assert!(
        comp.is_ok(),
        "copy workspace to file failed: {:?}",
        comp.failed
    );
}

#[test]
fn file_backed_large_prefix_chunked_restore_matches_uncached_baseline() {
    let page_tokens = 4u32;
    let prefix_pages = 256u32;
    let suffix_tokens = 4usize;
    let prompt_tokens: Vec<u32> = (0..(prefix_pages as usize * page_tokens as usize
        + suffix_tokens))
        .map(|i| 10 + (i as u32 % 97))
        .collect();

    let cfg = MockConfig {
        page_tokens,
        slot_bytes: 4096,
        max_seqs: 4,
        max_batch_tokens: 256,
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

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 600,
            boundary_slots: 0,
            handoff_slots: 0,
            align: 64,
            next_pool: None,
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc KvPool");
    let ws_region = kv_pool.workspace().regions[0];

    let mut replica = Replica::builder(
        client,
        kv_pool,
        cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy::default()),
        ReplicaConfig::default(),
    )
    .chunked_restore(ChunkedRestoreConfig {
        threshold_pages: 64,
        wave_pages: 32,
        max_inflight_waves: 2,
        max_replica_inflight_waves: 4,
        wave_priority: Priority::Normal,
        decode_active_priority: Some(Priority::Background),
        max_bytes_per_sec: None,
    })
    .build()
    .expect("open replica");
    let initial_free = replica.free_seq_slots();

    // 1. Run uncached baseline to populate workspace pages 0..256 and record expected output.
    let (base_req, base_out) = make_request(1, prompt_tokens.clone(), 4);
    let base_slots: Vec<u32> = (0..(prefix_pages + 4)).collect();
    replica
        .submit_admitted(
            base_req,
            false,
            ExternalAdmit {
                lease: LeaseId(1),
                matched_pages: 0,
                page_tables: vec![(KindId(0), slots_in(ws_region, &base_slots))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                restore_pos: None,
                restore_plan: None,
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit baseline");
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("baseline failed for {id}: {error}"),
            _ => None,
        })
    });
    let expected_tokens = base_out.state.lock().tokens.clone();
    assert_eq!(expected_tokens.len(), 4);

    // 2. Copy pages 0..256 to a cold file-backed region.
    let file_guard = TempFile::new("baseline");
    let file_region = RegionId(700);
    let file_reg = open_file_backing(
        &fabric,
        &layouts,
        ws_region,
        file_region,
        &file_guard.path,
        prefix_pages,
    );
    copy_workspace_pages_to_file(&fabric, &layouts, ws_region, &file_reg, prefix_pages);

    // 3. Submit a second request restoring all 256 pages into disjoint slots (300..556)
    // in descending page order (matching directory leaf-to-root emission).
    let dst_base = 300u32;
    let mut loads = Vec::with_capacity(prefix_pages as usize);
    for p in (0..prefix_pages).rev() {
        loads.push(LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: p },
            src: SlotRef {
                region: file_region,
                index: p,
                span: None,
            },
            dst: SlotRef {
                region: ws_region,
                index: dst_base + p,
                span: None,
            },
        });
    }
    let dst_slots: Vec<u32> = (dst_base..(dst_base + prefix_pages + 4)).collect();
    let (req2, out2) = make_request(2, prompt_tokens, 4);
    replica
        .submit_admitted(
            req2,
            false,
            ExternalAdmit {
                lease: LeaseId(2),
                matched_pages: prefix_pages,
                page_tables: vec![(KindId(0), slots_in(ws_region, &dst_slots))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads,
                handoff_loads: Vec::new(),
                restore_pos: None,
                restore_plan: None,
                load_ticket: Some(TicketId(42)),
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit chunked restore");

    let mut saw_kv_loaded = false;
    drive_until(&mut replica, Duration::from_secs(10), |r, notices| {
        for n in notices {
            match n {
                Notice::KvLoaded {
                    req_id: 2,
                    ticket: Some(TicketId(42)),
                    handoff_pulled: false,
                    ok: true,
                } => {
                    saw_kv_loaded = true;
                    assert_eq!(r.prefix_loaded_watermark(2), Some(prefix_pages));
                }
                Notice::Finished { id: 2, reason, .. } => {
                    assert_eq!(reason, FinishReason::Length);
                    return Some(());
                }
                Notice::Failed { id, error, .. } => {
                    panic!("chunked restore failed for {id}: {error}")
                }
                _ => {}
            }
        }
        None
    });

    assert!(saw_kv_loaded, "expected KvLoaded(ok=true) for chunked load");
    assert_eq!(out2.state.lock().tokens, expected_tokens);
    assert_eq!(replica.free_seq_slots(), initial_free);
    assert!(!replica.has_pending_loads());
    let stats = replica.chunked_restore_stats();
    assert_eq!(stats.restores_started, 1);
    assert_eq!(stats.restores_completed, 1);
    assert_eq!(stats.waves_submitted, 8);
    assert_eq!(stats.waves_completed, 8);
    assert_eq!(stats.waves_cancelled, 0);
    assert_eq!(stats.pages_restored, u64::from(prefix_pages));
    assert_eq!(stats.bytes_restored, u64::from(prefix_pages) * 4096);
    replica.shutdown(false);
}

#[test]
fn local_cache_host_eviction_and_chunked_restore_zero_leaks() {
    let page_tokens = 4u32;
    let prefix_pages = 128u32;
    let prompt_a: Vec<u32> = (0..(prefix_pages as usize * page_tokens as usize))
        .map(|i| 20 + (i as u32 % 89))
        .collect();

    let cfg = MockConfig {
        page_tokens,
        slot_bytes: 512,
        max_seqs: 4,
        max_batch_tokens: 256,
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
            slots: 256,
            handoff_staging_slots: 4,
            opts: HostOpts {
                lock: false,
                ..HostOpts::default()
            },
            align: 64,
            next_pool: None,
        },
    )
    .expect("alloc HostPool");

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 160,
            boundary_slots: 0,
            handoff_slots: 0,
            align: 64,
            next_pool: Some(host_pool.pool()),
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc KvPool");
    let gpu_pool = kv_pool.workspace().pool;

    let mut replica = Replica::builder(
        client,
        kv_pool,
        cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy::default()),
        ReplicaConfig {
            decode_pages: 1,
            grant_pages: 4,
            grow_watermark: 1,
            next_pool: Some(host_pool.pool()),
        },
    )
    .chunked_restore(ChunkedRestoreConfig {
        threshold_pages: 32,
        wave_pages: 16,
        max_inflight_waves: 2,
        max_replica_inflight_waves: 4,
        wave_priority: Priority::Normal,
        decode_active_priority: Some(Priority::Background),
        max_bytes_per_sec: None,
    })
    .build()
    .expect("open replica");
    let mut mover = KvMover::new(fabric, layouts).expect("mover");
    let initial_free = replica.free_seq_slots();

    // 1. Seed 128 full pages into GPU workspace.
    let (req1, _) = make_request(1, prompt_a.clone(), 2);
    replica.submit(req1).unwrap();
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });

    // 2. Evict all 128 pages from GPU workspace to HostPool via KvMover.
    let rec = cache.reclaim(&ReclaimReq {
        pool: gpu_pool,
        kind: KindId(0),
        target_free: 160,
        max_nodes: 256,
    });
    assert!(!rec.moves.is_empty());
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
            .expect("submit reclaim move");
        if immediate {
            cache.moved(TicketId(tid), true).unwrap();
        }
    }
    drive_mover_to_completion(&mut mover, cache.as_ref());
    assert_eq!(cache.pool_stats(gpu_pool).used, 0);

    // 3. Submit a request with the same 128-page prefix + 4 new tokens -> triggers chunked H2D restore!
    let mut prompt_b = prompt_a;
    prompt_b.extend_from_slice(&[901, 902, 903, 904]);
    let (req2, out2) = make_request(2, prompt_b, 3);
    replica.submit(req2).unwrap();
    let mut saw_kv_loaded = false;
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        for n in notices {
            match n {
                Notice::KvLoaded {
                    req_id: 2,
                    ok: true,
                    ..
                } => saw_kv_loaded = true,
                Notice::Finished { id: 2, reason, .. } => {
                    assert_eq!(reason, FinishReason::Length);
                    return Some(());
                }
                Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
                _ => {}
            }
        }
        None
    });

    assert!(saw_kv_loaded);
    assert_eq!(out2.state.lock().tokens.len(), 3);
    assert_eq!(replica.free_seq_slots(), initial_free);
    assert!(!replica.has_pending_loads());
    let stats = replica.chunked_restore_stats();
    assert_eq!(stats.restores_completed, 1);
    assert_eq!(stats.waves_submitted, 8);
    assert_eq!(stats.waves_completed, 8);
    assert_eq!(stats.pages_restored, u64::from(prefix_pages));
    replica.shutdown(false);
}

#[test]
fn chunked_restore_mid_flight_cancel_stops_unsubmitted_waves_zero_leaks() {
    let page_tokens = 4u32;
    let prefix_pages = 256u32;
    let slot_bytes = 4096u64;
    let prompt_tokens: Vec<u32> = (0..(prefix_pages as usize * page_tokens as usize + 4))
        .map(|i| 5 + (i as u32 % 73))
        .collect();

    let cfg = MockConfig {
        page_tokens,
        slot_bytes,
        max_seqs: 4,
        max_batch_tokens: 256,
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

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 300,
            boundary_slots: 0,
            handoff_slots: 0,
            align: 64,
            next_pool: None,
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc KvPool");
    let ws_region = kv_pool.workspace().regions[0];

    let file_guard = TempFile::new("cancel");
    let file_region = RegionId(701);
    let _file_reg = open_file_backing(
        &fabric,
        &layouts,
        ws_region,
        file_region,
        &file_guard.path,
        prefix_pages,
    );

    // Low byte-rate cap ensures only the initial wave launches while waves 1..15 stay queued.
    let mut replica = Replica::builder(
        client,
        kv_pool,
        cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy::default()),
        ReplicaConfig::default(),
    )
    .chunked_restore(ChunkedRestoreConfig {
        threshold_pages: 32,
        wave_pages: 16,
        max_inflight_waves: 2,
        max_replica_inflight_waves: 4,
        wave_priority: Priority::Normal,
        decode_active_priority: Some(Priority::Background),
        max_bytes_per_sec: Some(64 * 1024),
    })
    .build()
    .expect("open replica");
    let initial_free = replica.free_seq_slots();

    let loads: Vec<LogicalCopy> = (0..prefix_pages)
        .map(|p| LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: p },
            src: SlotRef {
                region: file_region,
                index: p,
                span: None,
            },
            dst: SlotRef {
                region: ws_region,
                index: p,
                span: None,
            },
        })
        .collect();
    let slots: Vec<u32> = (0..(prefix_pages + 4)).collect();
    let (req1, _) = make_request(10, prompt_tokens, 4);
    replica
        .submit_admitted(
            req1,
            false,
            ExternalAdmit {
                lease: LeaseId(10),
                matched_pages: prefix_pages,
                page_tables: vec![(KindId(0), slots_in(ws_region, &slots))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads,
                handoff_loads: Vec::new(),
                restore_pos: None,
                restore_plan: None,
                // Private unshared prefix load (no shared directory ticket): cancel aborts immediately.
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit paced chunked restore");

    let before_cancel = replica.chunked_restore_stats();
    assert!(
        before_cancel.waves_submitted >= 1 && before_cancel.waves_submitted < 16,
        "expected partial initial wave dispatch, got {before_cancel:?}"
    );
    assert_eq!(replica.free_seq_slots(), initial_free - 1);

    // Cancel immediately while remaining waves are queued.
    replica.cancel(10);
    assert!(!replica.stalled(), "user cancel must not stall replica");

    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        for n in notices {
            match n {
                Notice::Finished { id: 10, reason, .. } => {
                    assert_eq!(reason, FinishReason::Abort);
                    return Some(());
                }
                Notice::Failed { id, error, .. } => {
                    panic!("unexpected failure for cancelled req {id}: {error}")
                }
                _ => {}
            }
        }
        None
    });

    assert_eq!(replica.free_seq_slots(), initial_free);
    assert!(!replica.has_pending_loads());
    assert!(!replica.stalled());

    let stats = replica.chunked_restore_stats();
    assert_eq!(stats.restores_aborted, 1);
    assert!(
        stats.waves_cancelled >= 14,
        "expected unsubmitted waves to be discarded without IO, got {stats:?}"
    );
    assert_eq!(stats.waves_submitted + stats.waves_cancelled, 16);

    // A fresh request on the same replica must succeed with zero leftover state.
    let (req_after, out_after) = make_request(11, vec![1, 2, 3, 4, 5, 6], 2);
    replica
        .submit_admitted(
            req_after,
            false,
            ExternalAdmit {
                lease: LeaseId(11),
                matched_pages: 0,
                page_tables: vec![(KindId(0), slots_in(ws_region, &[0, 1, 2]))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                restore_pos: None,
                restore_plan: None,
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit follow-up request");
    drive_until(&mut replica, Duration::from_secs(5), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 11, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("follow-up req {id} failed: {error}"),
            _ => None,
        })
    });
    assert_eq!(out_after.state.lock().tokens.len(), 2);
    assert_eq!(replica.free_seq_slots(), initial_free);
    replica.shutdown(false);
}

#[test]
fn short_expedited_gather_and_active_decode_not_starved_by_cold_chunked_restore() {
    let page_tokens = 4u32;
    let slot_bytes = 64 * 1024u64; // 64 KiB/page -> 128 pages = 8 MiB cold restore
    let cold_pages = 128u32;
    let short_pages = 4u32;

    let cfg = MockConfig {
        page_tokens,
        slot_bytes,
        max_seqs: 4,
        max_batch_tokens: 256,
        max_queue_depth: 2,
        has_boundary: false,
        has_handoff: false,
        ..MockConfig::default()
    };
    let mut client =
        keel_engine::SessionDriver::step(cfg.spawn(mock_binary_path()).expect("spawn mock"))
            .unwrap();

    // Throttle Background file/copy traffic to 8 MiB/s so cold chunked waves demoted
    // while Decode is active take ~1s, while Expedited short gathers run unthrottled.
    let fabric_cfg = FabricConfig {
        qos: QosConfig {
            file: Some(8 << 20),
            copy: Some(8 << 20),
            ..QosConfig::default()
        },
        ..FabricConfig::default()
    };
    let fabric = Fabric::new(fabric_cfg).expect("fabric with qos");
    let cache = Arc::new(LocalCache::new(Domain::of(client.capabilities())));
    let layouts = Arc::new(Layouts::default());

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 200,
            boundary_slots: 0,
            handoff_slots: 0,
            align: 64,
            next_pool: None,
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc KvPool");
    let ws_region = kv_pool.workspace().regions[0];

    let file_guard = TempFile::new("qos_interleave");
    let file_region = RegionId(702);
    let _file_reg = open_file_backing(
        &fabric,
        &layouts,
        ws_region,
        file_region,
        &file_guard.path,
        cold_pages + short_pages,
    );

    let mut replica = Replica::builder(
        client,
        kv_pool,
        cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy::default()),
        ReplicaConfig::default(),
    )
    .chunked_restore(ChunkedRestoreConfig {
        threshold_pages: 32,
        wave_pages: 16,
        max_inflight_waves: 2,
        max_replica_inflight_waves: 4,
        wave_priority: Priority::Normal,
        decode_active_priority: Some(Priority::Background),
        max_bytes_per_sec: None,
    })
    .build()
    .expect("open replica");
    let initial_free = replica.free_seq_slots();

    // 1. Start an online Decode sequence (`req 1`) and advance it into `Phase::Running`.
    let decode_slots: Vec<u32> = (0..16).collect();
    let (dec_req, dec_out) = make_request(1, vec![1, 2, 3, 4], 40);
    replica
        .submit_admitted(
            dec_req,
            false,
            ExternalAdmit {
                lease: LeaseId(1),
                matched_pages: 0,
                page_tables: vec![(KindId(0), slots_in(ws_region, &decode_slots))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: Vec::new(),
                handoff_loads: Vec::new(),
                restore_pos: None,
                restore_plan: None,
                load_ticket: None,
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit active decode");
    drive_until(&mut replica, Duration::from_secs(5), |_, _| {
        (!dec_out.state.lock().tokens.is_empty()).then_some(())
    });

    // 2. Submit a large 128-page (8 MiB, 8 waves) cold file restore (`req 2`).
    let cold_prompt: Vec<u32> = (0..(cold_pages as usize * page_tokens as usize + 4))
        .map(|i| 30 + (i as u32 % 61))
        .collect();
    let cold_dst_base = 20u32;
    let cold_loads: Vec<LogicalCopy> = (0..cold_pages)
        .map(|p| LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: p },
            src: SlotRef {
                region: file_region,
                index: p,
                span: None,
            },
            dst: SlotRef {
                region: ws_region,
                index: cold_dst_base + p,
                span: None,
            },
        })
        .collect();
    let cold_slots: Vec<u32> = (cold_dst_base..(cold_dst_base + cold_pages + 4)).collect();
    let (cold_req, cold_out) = make_request(2, cold_prompt, 2);
    replica
        .submit_admitted(
            cold_req,
            false,
            ExternalAdmit {
                lease: LeaseId(2),
                matched_pages: cold_pages,
                page_tables: vec![(KindId(0), slots_in(ws_region, &cold_slots))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: cold_loads,
                handoff_loads: Vec::new(),
                restore_pos: None,
                restore_plan: None,
                load_ticket: Some(TicketId(202)),
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit large cold restore");

    // 3. Submit a short 4-page Expedited prefix gather (`req 3`) from the SAME file region.
    let short_prompt: Vec<u32> = (0..(short_pages as usize * page_tokens as usize + 4))
        .map(|i| 70 + (i as u32 % 53))
        .collect();
    let short_dst_base = 170u32;
    let short_loads: Vec<LogicalCopy> = (0..short_pages)
        .map(|p| LogicalCopy {
            kind: KindId(0),
            anchor: LogicalAnchor::Page { index: p },
            src: SlotRef {
                region: file_region,
                index: cold_pages + p,
                span: None,
            },
            dst: SlotRef {
                region: ws_region,
                index: short_dst_base + p,
                span: None,
            },
        })
        .collect();
    let short_slots: Vec<u32> = (short_dst_base..(short_dst_base + short_pages + 4)).collect();
    let (short_req, short_out) = make_request(3, short_prompt, 2);
    let short_submitted_at = Instant::now();
    replica
        .submit_admitted(
            short_req,
            false,
            ExternalAdmit {
                lease: LeaseId(3),
                matched_pages: short_pages,
                page_tables: vec![(KindId(0), slots_in(ws_region, &short_slots))],
                boundary_slots: Vec::new(),
                private_slots: Vec::new(),
                loads: short_loads,
                handoff_loads: Vec::new(),
                restore_pos: None,
                restore_plan: None,
                load_ticket: Some(TicketId(203)),
                shared_tickets: Vec::new(),
                first_token: None,
                first_token_logprob: None,
                snapshots: None,
            },
        )
        .expect("submit short expedited gather");

    let mut short_done_at: Option<Instant> = None;
    let mut cold_loaded_at: Option<Instant> = None;
    let mut dec_done = false;
    let mut cold_done = false;
    drive_until(&mut replica, Duration::from_secs(15), |_, notices| {
        for n in notices {
            match n {
                Notice::KvLoaded {
                    req_id: 2,
                    ok: true,
                    ..
                } => cold_loaded_at = Some(Instant::now()),
                Notice::Finished { id: 1, .. } => dec_done = true,
                Notice::Finished { id: 2, .. } => cold_done = true,
                Notice::Finished { id: 3, .. } => short_done_at = Some(Instant::now()),
                Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
                _ => {}
            }
        }
        (dec_done && cold_done && short_done_at.is_some()).then_some(())
    });

    let short_done_at = short_done_at.expect("short request finished");
    let cold_loaded_at = cold_loaded_at.expect("cold restore finished loading");
    assert!(
        short_done_at < cold_loaded_at,
        "short Expedited gather must complete ({:?}) before throttled 8-wave cold restore finishes loading ({:?})",
        short_done_at.duration_since(short_submitted_at),
        cold_loaded_at.duration_since(short_submitted_at),
    );
    assert_eq!(dec_out.state.lock().tokens.len(), 40);
    assert_eq!(short_out.state.lock().tokens.len(), 2);
    assert_eq!(cold_out.state.lock().tokens.len(), 2);
    assert_eq!(replica.free_seq_slots(), initial_free);
    assert!(!replica.has_pending_loads());
    let stats = replica.chunked_restore_stats();
    assert_eq!(stats.restores_completed, 1);
    assert_eq!(stats.waves_completed, 8);
    replica.shutdown(false);
}

#[test]
fn local_cache_chunked_restore_cancel_releases_all_pages_and_pins() {
    let page_tokens = 4u32;
    let prefix_pages = 128u32;
    let prompt_a: Vec<u32> = (0..(prefix_pages as usize * page_tokens as usize))
        .map(|i| 40 + (i as u32 % 83))
        .collect();

    let cfg = MockConfig {
        page_tokens,
        slot_bytes: 4096,
        max_seqs: 4,
        max_batch_tokens: 256,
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
            slots: 256,
            handoff_staging_slots: 4,
            opts: HostOpts {
                lock: false,
                ..HostOpts::default()
            },
            align: 64,
            next_pool: None,
        },
    )
    .expect("alloc HostPool");

    let kv_pool = KvPool::alloc_and_attach(
        &fabric,
        cache.as_ref(),
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 160,
            boundary_slots: 0,
            handoff_slots: 0,
            align: 64,
            next_pool: Some(host_pool.pool()),
            ..KvPoolSpec::default()
        },
    )
    .expect("alloc KvPool");
    let gpu_pool = kv_pool.workspace().pool;

    let mut replica = Replica::builder(
        client,
        kv_pool,
        cache.clone(),
        fabric.clone(),
        layouts.clone(),
        Box::new(DefaultPolicy::default()),
        ReplicaConfig {
            decode_pages: 1,
            grant_pages: 4,
            grow_watermark: 1,
            next_pool: Some(host_pool.pool()),
        },
    )
    .chunked_restore(ChunkedRestoreConfig {
        threshold_pages: 16,
        wave_pages: 16,
        max_inflight_waves: 1,
        max_replica_inflight_waves: 4,
        wave_priority: Priority::Normal,
        decode_active_priority: Some(Priority::Background),
        max_bytes_per_sec: Some(2 << 20),
    })
    .build()
    .expect("open replica");
    let mut mover = KvMover::new(fabric, layouts).expect("mover");
    let initial_free = replica.free_seq_slots();

    // Seed 128 pages and move them all to HostPool.
    let (req1, _) = make_request(1, prompt_a.clone(), 2);
    replica.submit(req1).unwrap();
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        notices.into_iter().find_map(|n| match n {
            Notice::Finished { id: 1, .. } => Some(()),
            Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
            _ => None,
        })
    });

    let rec = cache.reclaim(&ReclaimReq {
        pool: gpu_pool,
        kind: KindId(0),
        target_free: 160,
        max_nodes: 256,
    });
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
            .expect("submit reclaim move");
        if immediate {
            cache.moved(TicketId(tid), true).unwrap();
        }
    }
    drive_mover_to_completion(&mut mover, cache.as_ref());
    assert_eq!(cache.pool_stats(gpu_pool).used, 0);

    // Submit a hitting producer (`req 2`) and a peer waiter (`req 3`) sharing the same local
    // prefix ticket, then cancel the producer mid-restore: the shared prefix must still finish
    // so the peer waiter succeeds, after which all pages and pins release cleanly.
    let mut prompt_b = prompt_a.clone();
    prompt_b.extend_from_slice(&[701, 702, 703, 704]);
    let (req2, _) = make_request(2, prompt_b, 2);
    let mut prompt_c = prompt_a;
    prompt_c.extend_from_slice(&[801, 802, 803, 804]);
    let (req3, out3) = make_request(3, prompt_c, 2);
    replica.submit(req2).unwrap();
    replica.submit(req3).unwrap();
    drive_until(&mut replica, Duration::from_secs(5), |r, _| {
        (r.chunked_restore_stats().waves_submitted >= 1).then_some(())
    });

    replica.cancel(2);
    let mut req2_aborted = false;
    let mut req3_finished = false;
    drive_until(&mut replica, Duration::from_secs(10), |_, notices| {
        for n in notices {
            match n {
                Notice::Finished { id: 2, reason, .. } => {
                    assert_eq!(reason, FinishReason::Abort);
                    req2_aborted = true;
                }
                Notice::Finished { id: 3, reason, .. } => {
                    assert_eq!(reason, FinishReason::Length);
                    req3_finished = true;
                }
                Notice::Failed { id, error, .. } => panic!("req {id} failed: {error}"),
                _ => {}
            }
        }
        (req2_aborted && req3_finished).then_some(())
    });

    assert_eq!(out3.state.lock().tokens.len(), 2);
    assert_eq!(replica.free_seq_slots(), initial_free);
    assert!(!replica.has_pending_loads());
    assert!(!replica.stalled());
    let stats = replica.chunked_restore_stats();
    assert_eq!(stats.restores_completed, 1);
    assert_eq!(stats.restores_aborted, 0);
    // Reclaim GPU workspace pages back out and verify zero leaked pins on HostPool.
    let gpu_rec = cache.reclaim(&ReclaimReq {
        pool: gpu_pool,
        kind: KindId(0),
        target_free: 160,
        max_nodes: 256,
    });
    let mut by_ticket: std::collections::BTreeMap<u64, Vec<LogicalCopy>> =
        std::collections::BTreeMap::new();
    for m in &gpu_rec.moves {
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
            .expect("submit final gpu reclaim");
        if immediate {
            cache.moved(TicketId(tid), true).unwrap();
        }
    }
    drive_mover_to_completion(&mut mover, cache.as_ref());
    assert_eq!(cache.pool_stats(gpu_pool).used, 0);
    let host_rec = cache.reclaim(&ReclaimReq {
        pool: host_pool.pool(),
        kind: KindId(0),
        target_free: 256,
        max_nodes: 256,
    });
    assert!(host_rec.moves.is_empty());
    assert_eq!(cache.pool_stats(host_pool.pool()).used, 0);
    replica.shutdown(false);
}
