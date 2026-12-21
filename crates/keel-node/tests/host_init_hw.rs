//! Hardware acceptance test for full-scale Host KV, Frontier, multi-rail RDMA,
//! CUDA, and L3 storage initialization.
//!
//! Marked `#[ignore]` so normal CI runs skip it; run explicitly on a
//! high-memory GPU pod:
//! `cargo test -p keel-node --test host_init_hw -- --ignored --nocapture`

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use keel_engine::{
    Domain, Layouts, LocalCache, LogicalAnchor, LogicalCopy, PersistentCapacity, SlotRef,
};
use keel_engine_protocol::{
    Capabilities, Coverage, KindId, KvKindSpec, KvLayout, KvRankSpec, PartSpec,
};
use keel_link::{DialSpec, EndpointOpts, Link, LinkAddr, LinkConfig, Retry};
use keel_node::{FrontierBudgetConfig, FrontierTierPlan, HostTierPlan, PoolBuilder};
use keel_router::StorageScope;
use keel_transport::{Batch, Fabric, FabricConfig, Loc, Op, RdmaConfig, RegionRef, Transfer};

fn tp4_sub_4k_kv_caps() -> Capabilities {
    let mk_ranks = |slot_bytes: u64, lens: &[u64]| -> Vec<KvRankSpec> {
        let mut off = 0u64;
        let parts: Vec<PartSpec> = lens
            .iter()
            .map(|&len| {
                let p = PartSpec { offset: off, len };
                off += len;
                p
            })
            .collect();
        (0..4u32)
            .map(|rank| KvRankSpec {
                rank,
                gpu_uuid: None,
                gpu_ordinal: Some(rank),
                numa: Some((rank / 2) as u16),
                slot_bytes,
                parts: parts.clone(),
                part_ids: (0..lens.len()).map(|i| format!("p{i}")).collect(),
                dtype: "uint8".into(),
                packing: "dense".into(),
                layout: KvLayout::LayerMajor,
            })
            .collect()
    };

    let mut caps = keel_engine_mock::MockConfig {
        ranks: 4,
        has_boundary: false,
        has_handoff: false,
        ..Default::default()
    }
    .capabilities();
    caps.page_tokens = 64;
    caps.kv_kinds = vec![
        KvKindSpec {
            id: KindId(0),
            name: "kv0".into(),
            coverage: Coverage::EveryPage,
            schema: Default::default(),
            ranks: mk_ranks(32_000, &[6_400, 6_400, 6_400, 12_800]),
        },
        KvKindSpec {
            id: KindId(1),
            name: "kv1".into(),
            coverage: Coverage::EveryPage,
            schema: Default::default(),
            ranks: mk_ranks(9_600, &[1_920, 1_920, 1_920, 3_840]),
        },
        KvKindSpec {
            id: KindId(2),
            name: "handoff_state".into(),
            coverage: Coverage::Handoff,
            schema: Default::default(),
            ranks: mk_ranks(1_048_576, &[1_048_576]),
        },
    ];
    caps.validate().unwrap();
    caps
}

#[test]
#[ignore = "requires CUDA, RDMA and two scratch storage tiers"]
fn host_frontier_rdma_cuda_and_l3_storage_init() {
    let gpu = std::env::var("KEEL_TEST_GPU").map_or(0, |s| s.parse().unwrap());
    let capacity = |name: &str| {
        std::env::var(name)
            .map_or(1024, |s| s.parse::<u64>().unwrap())
            .checked_mul(1 << 20)
            .unwrap()
    };
    let first_dir = ScratchDir::tier("KEEL_TEST_STORAGE_A");
    let second_dir = ScratchDir::tier("KEEL_TEST_STORAGE_B");
    let caps = tp4_sub_4k_kv_caps();

    // 1. Start a live keel-link TCP session with the strict 3s default timeout
    //    and continuously verify it never disconnects throughout init.
    let srv_link = Link::new_runtime(LinkConfig {
        name: "hw-verify-master".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        heartbeat: Duration::from_millis(250),
        session_timeout: Duration::from_secs(3),
        ..LinkConfig::default()
    })
    .expect("create server link");
    let srv_addr = srv_link.local_addr().expect("server local_addr");
    let _srv_ep = srv_link
        .endpoint("router", EndpointOpts::default())
        .unwrap();

    let cli_link = Link::new_runtime(LinkConfig {
        name: "hw-verify-node".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        heartbeat: Duration::from_millis(250),
        session_timeout: Duration::from_secs(3),
        ..LinkConfig::default()
    })
    .expect("create client link");
    let master_peer = cli_link
        .dial(DialSpec {
            name: "hw-verify-master".into(),
            addr: srv_addr,
            retry: Retry::Backoff {
                initial: Duration::from_millis(50),
                max: Duration::from_millis(200),
                attempts: Some(20),
            },
        })
        .expect("dial server link");

    let stop_link = Arc::new(AtomicBool::new(false));
    let link_dropped = Arc::new(AtomicBool::new(false));
    let max_poll_ms = Arc::new(std::sync::atomic::AtomicU64::new(0));

    let stop_s = stop_link.clone();
    let srv_l = srv_link.clone();
    let srv_th = std::thread::spawn(move || {
        while !stop_s.load(Ordering::Acquire) {
            srv_l.poll_wait(Some(Duration::from_millis(20)));
        }
    });

    // Wait for initial session establishment.
    let t_conn = Instant::now();
    let initial_session = loop {
        cli_link.poll_wait(Some(Duration::from_millis(10)));
        if let Some(sess) = cli_link.session(master_peer) {
            break sess;
        }
        assert!(
            t_conn.elapsed() < Duration::from_secs(5),
            "link did not connect"
        );
    };

    let stop_c = stop_link.clone();
    let dropped_c = link_dropped.clone();
    let max_ms_c = max_poll_ms.clone();
    let cli_l = cli_link.clone();
    let cli_th = std::thread::spawn(move || {
        while !stop_c.load(Ordering::Acquire) {
            let t0 = Instant::now();
            cli_l.poll_wait(Some(Duration::from_millis(20)));
            let elapsed_ms = t0.elapsed().as_millis() as u64;
            max_ms_c.fetch_max(elapsed_ms, Ordering::Relaxed);
            if cli_l.session(master_peer) != Some(initial_session) {
                dropped_c.store(true, Ordering::Release);
            }
        }
    });

    // 2. Build Fabric with RDMA + CUDA and warm the selected GPU (simulating post-replica state).
    let nics: Vec<String> = std::env::var("KEEL_TEST_NICS")
        .unwrap_or_default()
        .split(',')
        .filter(|n| !n.is_empty())
        .map(str::to_owned)
        .collect();
    let rails = nics.len();
    let fabric = Fabric::new(FabricConfig {
        name: format!("hw-init-{}", std::process::id()),
        rdma: Some(RdmaConfig {
            nics,
            gpudirect: std::env::var("KEEL_TEST_GPUDIRECT").map_or(false, |s| s.parse().unwrap()),
            ..RdmaConfig::default()
        }),
        ..FabricConfig::default()
    })
    .expect("create Fabric");

    let fcaps = fabric.capabilities();
    eprintln!(
        "[hw-verify] Fabric caps: cuda_gpus={} rdma_rails={} unavailable={:?}",
        fcaps.cuda.as_ref().map_or(0, |c| c.gpus.len()),
        fcaps.rdma.as_ref().map_or(0, |n| n.nics.len()),
        fcaps.unavailable
    );
    assert!(fcaps.cuda.is_some(), "CUDA must be available");
    let active = fcaps.rdma.as_ref().expect("RDMA unavailable").nics.len();
    assert!(active > 0 && (rails == 0 || active == rails));
    fabric.warm_gpu(gpu).expect("warm the selected GPU");

    let cache = LocalCache::new(Domain::of(&caps));
    let layouts = Layouts::default();
    let pools = PoolBuilder {
        fabric: &fabric,
        cache: &cache,
        layouts: &layouts,
        caps: &caps,
    };

    // 3. Allocate host KV, frontier and storage tiers.
    let t_total = Instant::now();

    let t_host = Instant::now();
    let host_pools = pools
        .host_tiers(HostTierPlan {
            local: PersistentCapacity::Bytes(capacity("KEEL_TEST_LOCAL_MIB")),
            pooled: PersistentCapacity::Bytes(capacity("KEEL_TEST_POOLED_MIB")),
            handoff_staging_slots: std::env::var("KEEL_TEST_STAGING_SLOTS")
                .map_or(4, |s| s.parse().unwrap()),
            prefer_locked: true,
        })
        .expect("allocate HostPool + HostLocal");
    let dur_host = t_host.elapsed();
    eprintln!("[hw-verify] host_tiers: {:.2}s", dur_host.as_secs_f64());

    let t_fr = Instant::now();
    let frontier_pools = pools
        .frontier_tiers(FrontierTierPlan::from_budget(
            FrontierBudgetConfig::new(
                capacity("KEEL_TEST_FRONTIER_LOCAL_MIB"),
                capacity("KEEL_TEST_FRONTIER_POOLED_MIB"),
            ),
            true,
        ))
        .expect("allocate HostFrontier tiers");
    let dur_fr = t_fr.elapsed();
    eprintln!("[hw-verify] frontier_tiers: {:.2}s", dur_fr.as_secs_f64());

    let t_st = Instant::now();
    let (first_pool, first_slots) = pools
        .storage(
            &first_dir.0,
            0,
            capacity("KEEL_TEST_STORAGE_A_MIB"),
            StorageScope::Local,
        )
        .expect("open tier A storage");
    let (second_pool, second_slots) = pools
        .storage(
            &second_dir.0,
            1,
            capacity("KEEL_TEST_STORAGE_B_MIB"),
            StorageScope::Local,
        )
        .expect("open tier B storage");
    let dur_st = t_st.elapsed();
    let dur_total = t_total.elapsed();
    eprintln!(
        "[hw-verify] storage (tier A={first_slots} slots, tier B={second_slots} slots): {:.3}s",
        dur_st.as_secs_f64()
    );
    eprintln!(
        "[hw-verify] Total initialization = {:.2}s (link_dropped={} max_link_poll={}ms)",
        dur_total.as_secs_f64(),
        link_dropped.load(Ordering::Acquire),
        max_poll_ms.load(Ordering::Relaxed),
    );

    assert!(
        !link_dropped.load(Ordering::Acquire),
        "keel-link 3s session MUST NOT time out during init"
    );
    assert_eq!(host_pools.len(), 2);
    assert_eq!(frontier_pools.len(), 2);

    // 4. Verify RDMA metadata export, pinned GPU H2D/D2H DMA, and L3 tier A + tier B round-trip!
    let local_k0 = host_pools[0].pool.regions()[0].1;
    let local_k1 = host_pools[0].pool.regions()[1].1;
    let pool_k0 = host_pools[1].pool.regions()[0].1;
    let pool_k1 = host_pools[1].pool.regions()[1].1;
    let first_k0 = first_pool.regions[0].1;
    let first_k1 = first_pool.regions[1].1;
    let second_k0 = second_pool.regions[0].1;
    let second_k1 = second_pool.regions[1].1;

    // 4a. Check RDMA registration metadata export on both HostLocal and HostPool regions.
    let snap = layouts
        .snapshot([local_k0, local_k1, pool_k0, pool_k1])
        .unwrap();
    for rid in [local_k0, pool_k0] {
        for rp in &snap.get(rid).unwrap().ranks {
            let RegionRef::Local(r) = &rp.region else {
                unreachable!()
            };
            let desc = fabric.export(r).expect("export host region");
            assert_eq!(desc.len, r.len());
        }
    }

    // 4b. Verify real H2D + D2H CUDA DMA on BOTH HostPool (THP) and HostLocal (4KiB tail)!
    let driver = keel_cuda::Driver::load(None).unwrap();
    let device = keel_cuda::Device::open(&driver, gpu).unwrap();
    let buffer = Arc::new(device.alloc(4 << 20).unwrap());
    // SAFETY: every registration and outstanding DMA holds the device allocation.
    let gpu_region =
        unsafe { fabric.register_device(gpu, buffer.ptr(), buffer.len(), Some(buffer)) }
            .expect("register GPU buffer");

    for (label, rid, seed) in [
        ("HostPool", pool_k0, 0xA5u8),
        ("HostLocal", local_k0, 0x5Au8),
    ] {
        let rp = &snap.get(rid).unwrap().ranks[0];
        let RegionRef::Local(host_r) = &rp.region else {
            unreachable!()
        };
        assert!(host_r.len() >= 4 << 20);
        let ptr = host_r.host_ptr().unwrap();
        // Write 2 MiB pattern at start of region, DMA H2D -> GPU -> D2H at +2 MiB, verify!
        // SAFETY: test owns this unserved host region exclusively.
        unsafe {
            std::slice::from_raw_parts_mut(ptr, 2 << 20).fill(seed);
            std::slice::from_raw_parts_mut(ptr.add(2 << 20), 2 << 20).fill(0);
        }
        let h2d = Batch::new(vec![Op::moves(vec![Transfer::new(
            Loc::span(host_r, 0, 2 << 20),
            Loc::span(&gpu_region, 0, 2 << 20),
        )])]);
        assert!(
            fabric.submit(h2d, Default::default()).wait().is_ok(),
            "{label} H2D failed"
        );
        let d2h = Batch::new(vec![Op::moves(vec![Transfer::new(
            Loc::span(&gpu_region, 0, 2 << 20),
            Loc::span(host_r, 2 << 20, 2 << 20),
        )])]);
        assert!(
            fabric.submit(d2h, Default::default()).wait().is_ok(),
            "{label} D2H failed"
        );
        // SAFETY: transfer completed.
        let dst = unsafe { std::slice::from_raw_parts(ptr.add(2 << 20), 2 << 20) };
        assert!(
            dst.iter().all(|&b| b == seed),
            "{label} H2D/D2H byte mismatch"
        );
    }
    eprintln!("[hw-verify] CUDA H2D/D2H round-trip verified on HostPool + HostLocal!");

    // 4c. Verify L3 tier A + tier B round-trip for sub-4KiB KV parts (kv0 + kv1).
    for (rid, seed) in [(local_k0, 0x42u8), (local_k1, 0x99u8)] {
        for rp in &snap.get(rid).unwrap().ranks {
            let RegionRef::Local(r) = &rp.region else {
                unreachable!()
            };
            let ptr = r.host_ptr().unwrap();
            for (pi, part) in rp.geometry.parts().iter().enumerate() {
                // SAFETY: exclusive test buffer.
                let s = unsafe {
                    std::slice::from_raw_parts_mut(ptr.add(part.base as usize), part.len as usize)
                };
                s.fill(seed.wrapping_add(pi as u8).wrapping_add(rp.rank as u8));
            }
        }
    }
    for (src_k0, src_k1, dst_k0, dst_k1) in [
        (local_k0, local_k1, first_k0, first_k1),
        (first_k0, first_k1, second_k0, second_k1),
        (second_k0, second_k1, pool_k0, pool_k1),
    ] {
        let plan = layouts
            .plan(&[
                LogicalCopy {
                    kind: KindId(0),
                    anchor: LogicalAnchor::Page { index: 0 },
                    src: SlotRef {
                        region: src_k0,
                        index: 0,
                        span: None,
                    },
                    dst: SlotRef {
                        region: dst_k0,
                        index: 0,
                        span: None,
                    },
                },
                LogicalCopy {
                    kind: KindId(1),
                    anchor: LogicalAnchor::Page { index: 0 },
                    src: SlotRef {
                        region: src_k1,
                        index: 0,
                        span: None,
                    },
                    dst: SlotRef {
                        region: dst_k1,
                        index: 0,
                        span: None,
                    },
                },
            ])
            .expect("plan L3 roundtrip");
        let b = Batch::new(plan.fabric_ops().to_vec());
        assert!(fabric.submit(b, Default::default()).wait().is_ok());
    }
    for (rid, seed) in [(pool_k0, 0x42u8), (pool_k1, 0x99u8)] {
        for rp in &snap.get(rid).unwrap().ranks {
            let RegionRef::Local(r) = &rp.region else {
                unreachable!()
            };
            let ptr = r.host_ptr().unwrap();
            for (pi, part) in rp.geometry.parts().iter().enumerate() {
                let expected = seed.wrapping_add(pi as u8).wrapping_add(rp.rank as u8);
                // SAFETY: completed transfer.
                let s = unsafe {
                    std::slice::from_raw_parts(ptr.add(part.base as usize), part.len as usize)
                };
                assert!(
                    s.iter().all(|&b| b == expected),
                    "L3 tier A -> tier B roundtrip mismatch"
                );
            }
        }
    }
    eprintln!("[hw-verify] L3 tier A + tier B round-trip verified byte-for-byte!");

    stop_link.store(true, Ordering::Release);
    let _ = srv_th.join();
    let _ = cli_th.join();
    srv_link.close();
    cli_link.close();

    drop(gpu_region);
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn tier(name: &str) -> Self {
        let Ok(mount) = std::env::var(name) else {
            let base = std::env::temp_dir().join(name);
            std::fs::create_dir_all(&base).unwrap();
            return Self::create(&base).unwrap();
        };
        let mount = mount.as_str();
        assert!(
            std::process::Command::new("mountpoint")
                .args(["-q", "--", mount])
                .status()
                .unwrap()
                .success(),
            "missing test mount {mount}"
        );
        let base = PathBuf::from(mount).join("keel-kv");
        assert!(!base.is_symlink());
        std::fs::create_dir_all(&base).unwrap();
        Self::create(&base).unwrap()
    }

    fn create(base: &std::path::Path) -> std::io::Result<Self> {
        let dir = base.join(format!(".hw-verify-{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            eprintln!("cleanup {}: {e}", self.0.display());
        }
    }
}

#[test]
fn scratch_directory_never_reuses_an_existing_run() {
    let base = std::env::temp_dir();
    let dir = ScratchDir::create(&base).unwrap();
    let path = dir.0.clone();
    std::fs::write(path.join("sample"), b"ok").unwrap();
    assert!(ScratchDir::create(&base).is_err());
    assert_eq!(std::fs::read(path.join("sample")).unwrap(), b"ok");
    drop(dir);
    assert!(!path.exists());
}
