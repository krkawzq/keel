//! GPU paths of the fabric: host ↔ GPU, file ↔ GPU and GPU ↔ GPU against
//! byte models, ordering against engine streams, and error reporting.
//!
//! Skipped without a driver, a GPU or the kernels, unless
//! `KEEL_CUDA_REQUIRE_GPU` is set. Tests that need two GPUs skip with one.
#![cfg(feature = "cuda")]

mod common;

use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use common::*;
use keel_cuda as kc;
use keel_transport::*;

/// The driver, when `n` GPUs and the kernels are usable.
fn gpus(n: u32) -> Option<Arc<kc::Driver>> {
    let skip = |why: String| {
        if std::env::var_os("KEEL_CUDA_REQUIRE_GPU").is_some() && n == 1 {
            panic!("GPU required: {why}");
        }
        eprintln!("skipping GPU test: {why}");
        None
    };
    if !kc::kernel_build().available() {
        // A build choice, not a missing GPU.
        eprintln!("skipping GPU test: built without kernels");
        return None;
    }
    match kc::Driver::load(None) {
        Ok(d) if d.device_count().unwrap_or(0) >= n => Some(d),
        Ok(_) => skip(format!("fewer than {n} visible GPUs")),
        Err(e) => skip(e.to_string()),
    }
}

fn gpu_fabric(prefix: &str, cuda: CudaConfig) -> Arc<Fabric> {
    gpu_fabric_with(prefix, cuda, CHUNK)
}

fn gpu_fabric_with(prefix: &str, cuda: CudaConfig, chunk: u64) -> Arc<Fabric> {
    static N: AtomicU64 = AtomicU64::new(0);
    let name = format!(
        "{prefix}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    );
    let mut cfg = config(&name);
    cfg.staging = StagingConfig {
        host_bytes_per_numa: 8 * chunk,
        device_bytes_per_gpu: 0,
        chunk_bytes: chunk,
    };
    let f = Fabric::new(FabricConfig {
        cuda: Some(cuda),
        ..cfg
    })
    .unwrap();
    assert!(f.capabilities().cuda.is_some());
    f
}

/// Device memory registered as a region, with a model of its bytes.
struct Gpu {
    // Declared first: dropped before the memory it names.
    region: Region,
    buf: kc::DeviceBuffer,
    model: Vec<u8>,
}

impl Gpu {
    fn new(f: &Fabric, dev: &kc::Device, len: u64, rng: &mut Rng) -> Gpu {
        let buf = dev.alloc(len).unwrap();
        let mut model = vec![0u8; len as usize];
        rng.fill(&mut model);
        buf.write(0, &model).unwrap();
        // SAFETY: `buf` outlives the region (see the field order).
        let region = unsafe { f.register_device(dev.ordinal(), buf.ptr(), len, None) }.unwrap();
        assert_eq!(region.kind(), RegionKind::Device);
        Gpu { buf, region, model }
    }

    fn check(&self, what: &str) {
        let mut got = vec![0u8; self.model.len()];
        self.buf.read(0, &mut got).unwrap();
        if let Some(i) = got.iter().zip(&self.model).position(|(a, b)| a != b) {
            panic!(
                "{what}: device byte {i} is {:#x}, expected {:#x}",
                got[i], self.model[i]
            );
        }
    }
}

/// A transfer's direction in the random tests.
#[derive(Clone, Copy)]
enum Dir {
    ToGpu,
    FromGpu,
}

/// Random batches between host regions (registered with the driver or not)
/// and several device regions, segments and pages on both ends, from empty
/// to many chunks, checked byte for byte against models of every region.
#[test]
fn random_host_gpu_transfers_match_a_model() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric("h2g", CudaConfig::default());
    let mut rng = Rng::new(40);
    let size: u64 = 3 << 20;
    // Locked host memory made before the first GPU registration is pinned
    // when the GPU opens; the other is pinned on creation.
    let early = f.alloc_host(size, HostOpts::default()).unwrap();
    let mut gpus: Vec<Gpu> = [size, size / 2 + 77]
        .iter()
        .map(|&n| Gpu::new(&f, &dev, n, &mut rng))
        .collect();
    let late = f.alloc_host(size, HostOpts::default()).unwrap();
    let plain = f
        .alloc_host(
            size,
            HostOpts {
                lock: false,
                ..HostOpts::default()
            },
        )
        .unwrap();
    let hosts = [early, late, plain];
    for h in &hosts {
        rng.fill(bytes(h));
    }
    let mut hmodels: Vec<Vec<u8>> = hosts.iter().map(|h| bytes(h).to_vec()).collect();
    for round in 0..80u64 {
        let dir = if round % 2 == 0 {
            Dir::ToGpu
        } else {
            Dir::FromGpu
        };
        let hi = rng.range(0, 2) as usize;
        let gi = rng.range(0, gpus.len() as u64 - 1) as usize;
        let (href, gref) = (
            RegionRef::from(&hosts[hi]),
            RegionRef::from(&gpus[gi].region),
        );
        let (glen, hlen) = (gpus[gi].region.len(), size);
        let k = rng.range(1, 5);
        let window = match dir {
            Dir::ToGpu => glen / k,
            Dir::FromGpu => hlen / k,
        };
        let mut transfers = Vec::new();
        for t in 0..k {
            let len = match rng.range(0, 3) {
                0 => rng.range(0, 64),
                1 => rng.range(1, 64 << 10),
                _ => rng.range(64 << 10, 700 << 10),
            }
            .min(window);
            let (lo, hi_) = (t * window, (t + 1) * window);
            let tr = match dir {
                Dir::ToGpu => Transfer::new(
                    random_src(&mut rng, &href, hlen, len, 1),
                    random_dst(&mut rng, &gref, lo, hi_, len, 1),
                ),
                Dir::FromGpu => Transfer::new(
                    random_src(&mut rng, &gref, glen, len, 1),
                    random_dst(&mut rng, &href, lo, hi_, len, 1),
                ),
            };
            transfers.push(tr);
        }
        let c = run(&f, moves(transfers.clone(), round));
        assert_ok(&c);
        for t in &transfers {
            match dir {
                Dir::ToGpu => {
                    let data = gather(&hmodels[hi], &t.src);
                    scatter(&mut gpus[gi].model, &t.dsts[0], &data);
                }
                Dir::FromGpu => {
                    let data = gather(&gpus[gi].model, &t.src);
                    scatter(&mut hmodels[hi], &t.dsts[0], &data);
                }
            }
        }
        match dir {
            Dir::ToGpu => gpus[gi].check(&format!("round {round}")),
            Dir::FromGpu => assert!(
                bytes(&hosts[hi]) == hmodels[hi].as_slice(),
                "round {round}: host {hi}"
            ),
        }
    }
    let m: std::collections::HashMap<String, f64> = f.metrics().into_iter().collect();
    assert!(
        m["cuda.h2d.bytes"] > 0.0 && m["cuda.d2h.bytes"] > 0.0,
        "{m:?}"
    );
    // Unregistered and finely paged host ends went through staging.
    assert!(m["copy.bytes"] > 0.0, "{m:?}");
}

/// Many small transfers of one batch (one per tensor, as KV layers are)
/// are merged into few GPU calls and land byte-exact.
#[test]
fn many_small_transfers_merge_into_few_calls() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric("merge", CudaConfig::default());
    let mut rng = Rng::new(41);
    let (tensors, blocks, page) = (29u64, 64u64, 4032u64);
    let mut kv: Vec<Gpu> = (0..tensors)
        .map(|_| Gpu::new(&f, &dev, page * 4 * blocks, &mut rng))
        .collect();
    let host = f
        .alloc_host(tensors * blocks * page, HostOpts::default())
        .unwrap();
    rng.fill(bytes(&host));
    let mut ids: Vec<u32> = (0..4 * blocks as u32).collect();
    rng.shuffle(&mut ids);
    let ids: Arc<[u32]> = ids[..blocks as usize].to_vec().into();
    let calls0 = metric(&f, "cuda.calls");
    let transfers: Vec<Transfer> = (0..tensors)
        .map(|t| {
            Transfer::new(
                Loc::span(&host, t * blocks * page, blocks * page),
                Loc::pages(&kv[t as usize].region, 0, page, page, ids.clone()),
            )
        })
        .collect();
    assert_ok(&run(&f, moves(transfers.clone(), 0)));
    let calls = metric(&f, "cuda.calls") - calls0;
    assert!(
        calls < tensors as f64 / 2.0,
        "{calls} calls for {tensors} transfers"
    );
    for (t, tr) in transfers.iter().enumerate() {
        let data = gather(bytes(&host), &tr.src);
        scatter(&mut kv[t].model, &tr.dsts[0], &data);
        kv[t].check(&format!("tensor {t}"));
    }
}

#[test]
fn matching_page_runs_copy_directly_across_devices() {
    let Some(drv) = gpus(2) else { return };
    let f = gpu_fabric_with("paired", CudaConfig::default(), 8 << 20);
    let dev = kc::Device::open(&drv, 0).unwrap();
    let peer = kc::Device::open(&drv, 1).unwrap();
    let mut rng = Rng::new(941);
    let mut src = Gpu::new(&f, &dev, 16 << 20, &mut rng);
    let mut dst = Gpu::new(&f, &peer, 16 << 20, &mut rng);
    let p2p = &f.capabilities().cuda.unwrap().p2p;
    for round in 0..12 {
        let mut transfers = Vec::new();
        for layer in 0..24 {
            let page = [3, 4032, 4096, 16387][layer % 4];
            let base = (layer as u64) << 19;
            let mut ids: Vec<u32> = (0..24).collect();
            rng.shuffle(&mut ids);
            let a = Loc::pages(&src.region, base + 3, page + 11, page, ids);
            let b = Loc::pages(&dst.region, base + 8, page + 23, page, 1..25);
            scatter(&mut dst.model, &b, &gather(&src.model, &a));
            transfers.push(Transfer::new(a, b));
        }
        let before = metric(&f, "cuda.paired_calls");
        assert_ok(&run(&f, moves(transfers, round)));
        if p2p[0][1] || p2p[1][0] {
            assert_eq!(metric(&f, "cuda.paired_calls") - before, 1.0);
        }
        dst.check("paired copies including padding");
        std::mem::swap(&mut src, &mut dst);
    }
}

#[test]
fn copy_engine_batch_preserves_disjoint_and_repeated_writes() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric_with("engine-merge", CudaConfig::default(), 1 << 20);
    let mut rng = Rng::new(621);
    let mut gpu = Gpu::new(&f, &dev, 1 << 20, &mut rng);
    let host = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    rng.fill(bytes(&host));
    for reverse in [false, true] {
        let mut ts = Vec::new();
        for i in 0..29 {
            let h = Loc::span(&host, i * 4096, 4032);
            let d = Loc::span(&gpu.region, (28 - i) * 4096, 4032);
            if reverse {
                scatter(bytes(&host), &h, &gather(&gpu.model, &d));
                ts.push(Transfer::new(d, h));
            } else {
                scatter(&mut gpu.model, &d, &gather(bytes(&host), &h));
                ts.push(Transfer::new(h, d));
            }
        }
        let expected = bytes(&host).to_vec();
        if reverse {
            bytes(&host).fill(0);
        }
        let before = metric(&f, "cuda.engine_batches");
        assert_ok(&run(&f, moves(ts, 0)));
        // A driver call accepts at most 16 copy descriptors. Verify the
        // full batch and the 13 remaining disjoint writes in both directions.
        assert_eq!(metric(&f, "cuda.engine_batches") - before, 2.0);
        gpu.check("engine");
        for i in 0..29 {
            let r = i * 4096..i * 4096 + 4032;
            assert_eq!(&bytes(&host)[r.clone()], &expected[r]);
        }
    }
    bytes(&host)[..8192].fill(0x89);
    let repeated = Loc::pages(&gpu.region, 0, 4096, 4096, vec![5, 5]);
    assert_ok(&run(&f, single(Loc::span(&host, 0, 8192), repeated)));
    gpu.model[5 * 4096..6 * 4096].fill(0x89);
    gpu.check("repeated destination");
}

fn metric(f: &Fabric, name: &str) -> f64 {
    f.metrics().into_iter().find(|(k, _)| k == name).unwrap().1
}

/// File → GPU pages and GPU pages → file go through host staging; contents
/// survive the round trip and match a model.
#[test]
fn random_file_gpu_transfers_match_a_model() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let dir = TempDir::new();
    let f = gpu_fabric("f2g", CudaConfig::default());
    let size: u64 = 2 << 20;
    let file = open_file(&f, &dir.file("kv.bin"), size);
    let host = f.alloc_host(size, HostOpts::default()).unwrap();
    let mut rng = Rng::new(42);
    rng.fill(bytes(&host));
    assert_ok(&run(
        &f,
        single(Loc::span(&host, 0, size), Loc::span(&file, 0, size)),
    ));
    let mut mfile = bytes(&host).to_vec();
    let mut g = Gpu::new(&f, &dev, size + 3000, &mut rng);
    let (fref, gref) = (RegionRef::from(&file), RegionRef::from(&g.region));
    const ALIGN: u64 = 4096;
    for round in 0..40u64 {
        let to_gpu = round % 2 == 0;
        let k = rng.range(1, 4);
        let mut transfers = Vec::new();
        for t in 0..k {
            let len = (rng.range(0, 2) * 64 + rng.range(0, 60)).min(size / k / ALIGN) * ALIGN;
            let tr = if to_gpu {
                let w = g.region.len() / k;
                Transfer::new(
                    random_src(&mut rng, &fref, size, len, ALIGN),
                    random_dst(&mut rng, &gref, t * w, (t + 1) * w, len, 1),
                )
            } else {
                let w = size / k / ALIGN * ALIGN;
                Transfer::new(
                    random_src(&mut rng, &gref, g.region.len(), len, 1),
                    random_dst(&mut rng, &fref, t * w, (t + 1) * w, len, ALIGN),
                )
            };
            transfers.push(tr);
        }
        assert_ok(&run(&f, moves(transfers.clone(), round)));
        for t in &transfers {
            if to_gpu {
                let data = gather(&mfile, &t.src);
                scatter(&mut g.model, &t.dsts[0], &data);
            } else {
                let data = gather(&g.model, &t.src);
                scatter(&mut mfile, &t.dsts[0], &data);
            }
        }
        if to_gpu {
            g.check(&format!("round {round}"));
        } else if round % 5 == 1 {
            assert_ok(&run(
                &f,
                single(Loc::span(&file, 0, size), Loc::span(&host, 0, size)),
            ));
            assert!(bytes(&host) == mfile.as_slice(), "round {round}: file");
        }
    }
}

/// GPU ↔ GPU on one device (pages ↔ pages through a GPU staging chunk,
/// segments on either side through one kernel) against a model.
#[test]
fn random_transfers_within_a_gpu_match_a_model() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric("g2g", CudaConfig::default());
    let mut rng = Rng::new(43);
    let mut gs: Vec<Gpu> = [2u64 << 20, (2 << 20) + 5]
        .iter()
        .map(|&n| Gpu::new(&f, &dev, n, &mut rng))
        .collect();
    random_gpu_rounds(&f, &mut gs, &mut rng, 50);
}

/// Copies across two GPUs: directly with peer access, and through host
/// staging without it.
#[test]
fn transfers_across_gpus_match_a_model() {
    let Some(drv) = gpus(2) else { return };
    let (d0, d1) = (
        kc::Device::open(&drv, 0).unwrap(),
        kc::Device::open(&drv, 1).unwrap(),
    );
    for peer_access in [true, false] {
        let f = gpu_fabric(
            if peer_access { "p2p" } else { "nop2p" },
            CudaConfig {
                peer_access,
                ..CudaConfig::default()
            },
        );
        let mut rng = Rng::new(44);
        let mut gs = vec![
            Gpu::new(&f, &d0, 2 << 20, &mut rng),
            Gpu::new(&f, &d1, (2 << 20) + 11, &mut rng),
        ];
        random_gpu_rounds(&f, &mut gs, &mut rng, 40);
        // Copies through host staging show up as host <-> GPU traffic.
        let staged = metric(&f, "cuda.h2d.bytes") > 0.0;
        assert_eq!(
            staged,
            !peer_access || !f.capabilities().cuda.unwrap().p2p[1][0]
        );
    }
}

fn random_gpu_rounds(f: &Fabric, gs: &mut [Gpu], rng: &mut Rng, rounds: u64) {
    for round in 0..rounds {
        let s = rng.range(0, gs.len() as u64 - 1) as usize;
        let d = rng.range(0, gs.len() as u64 - 1) as usize;
        let (sref, dref) = (
            RegionRef::from(&gs[s].region),
            RegionRef::from(&gs[d].region),
        );
        let (slen, dlen) = (gs[s].region.len(), gs[d].region.len());
        let k = rng.range(1, 4);
        // Within one region, sources and destinations must not overlap:
        // sources from the lower half, destinations in the upper half.
        let (src_hi, dst_lo) = if s == d {
            (slen / 2, dlen / 2)
        } else {
            (slen, 0)
        };
        let window = (dlen - dst_lo) / k;
        let mut transfers = Vec::new();
        for t in 0..k {
            let len = match rng.range(0, 2) {
                0 => rng.range(0, 5000),
                _ => rng.range(5000, 300 << 10),
            }
            .min(window)
            .min(src_hi);
            let lo = dst_lo + t * window;
            transfers.push(Transfer::new(
                random_src(rng, &sref, src_hi, len, 1),
                random_dst(rng, &dref, lo, lo + window, len, 1),
            ));
        }
        assert_ok(&run(f, moves(transfers.clone(), round)));
        for t in &transfers {
            let data = gather(&gs[s].model, &t.src);
            scatter(&mut gs[d].model, &t.dsts[0], &data);
        }
        gs[d].check(&format!("round {round}: GPU region {s} -> {d}"));
    }
}

/// Uploads a plan's descriptor for kernels launched on caller streams.
fn upload(dev: &kc::Device, plan: &kc::PagedPlan) -> kc::DeviceBuffer {
    let mut b = vec![0u8; plan.desc_len()];
    plan.write_desc(&mut b);
    let buf = dev.alloc(b.len() as u64).unwrap();
    buf.write(0, &b).unwrap();
    buf
}

/// About 100 ms of one thread spinning on a current data-center GPU clock.
const SPIN_CYCLES: u64 = 200_000_000;

#[test]
fn h2d_signals_the_batch_notifier() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric("notifier", CudaConfig::default());
    let notifier = Notifier::new().unwrap();
    let host = f.alloc_host(CHUNK, HostOpts::default()).unwrap();
    let mut rng = Rng::new(74);
    let gpu = Gpu::new(&f, &dev, CHUNK, &mut rng);
    rng.fill(bytes(&host));
    assert!(!readable(notifier.fd(), 0));
    let batch = single(Loc::span(&host, 0, CHUNK), Loc::span(&gpu.region, 0, CHUNK));
    let opts = SubmitOpts {
        notify: Some(notifier.clone()),
        ..SubmitOpts::default()
    };
    let ticket = f.submit(batch, opts);
    assert!(readable(notifier.fd(), 5000));
    assert_eq!(notifier.clear(), 1);
    assert!(!readable(notifier.fd(), 0));
    assert_ok(&ticket.try_get().expect("signal follows result publication"));
    let mut got = vec![0; CHUNK as usize];
    gpu.buf.read(0, &mut got).unwrap();
    assert_eq!(got, bytes(&host));
}

/// `Ticket::try_enqueue_wait`: an engine kernel enqueued right after it
/// sees the batch's data although the batch is still held back on the GPU
/// (by a busy stream given as `SubmitOpts::gpu_after`), on the direct path
/// and on the staged one. The batch fits the GPU queues' in-flight window, so its
/// GPU work is enqueued without waiting for the blocker.
#[test]
fn engine_kernels_wait_for_the_batch_after_enqueue_wait() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric_with("ew", CudaConfig::default(), 1 << 20);
    let mut rng = Rng::new(45);
    let pages = 600u64;
    let page = 4096u64;
    let g = Gpu::new(&f, &dev, pages * 2 * page, &mut rng);
    let ids: Vec<u32> = {
        let mut v: Vec<u32> = (0..2 * pages as u32).collect();
        rng.shuffle(&mut v);
        v.truncate(pages as usize);
        v
    };
    let plan_pages = ids.clone();
    let plan = kc::PagedPlan::new(
        &[kc::Paged {
            base: g.buf.ptr(),
            stride: page,
            page_len: page,
            pages: &plan_pages,
        }],
        16 << 10,
    )
    .unwrap();
    let desc = upload(&dev, &plan);
    let out = dev.alloc(pages * page).unwrap();
    let (engine, blocker) = (
        dev.stream(kc::StreamPriority::Normal).unwrap(),
        dev.stream(kc::StreamPriority::Normal).unwrap(),
    );
    for lock in [true, false] {
        let host = f
            .alloc_host(
                pages * page,
                HostOpts {
                    lock,
                    ..HostOpts::default()
                },
            )
            .unwrap();
        // The first transfer builds the GPU pipeline, whose allocations may
        // wait for the device; do it before the blocker runs.
        assert_ok(&run(
            &f,
            single(Loc::span(&host, 0, page), Loc::span(&g.region, 0, page)),
        ));
        rng.fill(bytes(&host));
        // Nothing between the spin and the check below may block the host
        // on the GPU (allocations can).
        dev.launch_spin(blocker.handle(), SPIN_CYCLES).unwrap();
        let batch = single(
            Loc::span(&host, 0, pages * page),
            Loc::pages(&g.region, 0, page, page, ids.clone()),
        );
        let t = f.submit(
            batch,
            SubmitOpts {
                gpu_after: Some(GpuWait::Stream(blocker.handle())),
                ..SubmitOpts::default()
            },
        );
        // Without blocking: poll until every GPU step is enqueued.
        let until = Instant::now() + Duration::from_secs(10);
        while !t.try_enqueue_wait(engine.handle(), None).unwrap() {
            assert_eq!(t.gpu_state(None), GpuState::Pending);
            assert!(Instant::now() < until, "GPU work never enqueued");
            std::thread::yield_now();
        }
        assert_eq!(t.gpu_state(None), GpuState::Enqueued);
        unsafe {
            dev.launch_gather(
                engine.handle(),
                &plan,
                kc::DeviceDesc { ptr: desc.ptr() },
                0..pages * page,
                out.ptr(),
                16,
            )
        }
        .unwrap();
        assert!(
            t.try_get().is_none(),
            "the batch finished before the blocker; the test proves nothing"
        );
        engine.synchronize().unwrap();
        assert_ok(&t.wait());
        let mut got = vec![0u8; (pages * page) as usize];
        out.read(0, &mut got).unwrap();
        assert!(
            got == bytes(&host),
            "engine gather after enqueue_wait (lock {lock})"
        );
        // A completed batch adds no wait.
        t.enqueue_wait(engine.handle(), None).unwrap();
    }
}

/// `gpu_after` on reads: a batch submitted while the engine is still
/// writing the pages reads the finished data, whether the stream is given
/// for the batch or for the operation.
#[test]
fn reads_wait_for_engine_writes_given_as_stream() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric("rd", CudaConfig::default());
    let mut rng = Rng::new(46);
    let (pages, page) = (500u64, 4032u64);
    let g = Gpu::new(&f, &dev, pages * 2 * page, &mut rng);
    let ids: Vec<u32> = (0..pages as u32).map(|i| i * 2 + 1).collect();
    let plan = kc::PagedPlan::new(
        &[kc::Paged {
            base: g.buf.ptr(),
            stride: page,
            page_len: page,
            pages: &ids,
        }],
        16 << 10,
    )
    .unwrap();
    let desc = upload(&dev, &plan);
    let mut fresh = vec![0u8; (pages * page) as usize];
    rng.fill(&mut fresh);
    let staged = dev.alloc(pages * page).unwrap();
    staged.write(0, &fresh).unwrap();
    let engine = dev.stream(kc::StreamPriority::Normal).unwrap();
    for lock in [true, false] {
        let host = f
            .alloc_host(
                pages * page,
                HostOpts {
                    lock,
                    ..HostOpts::default()
                },
            )
            .unwrap();
        let written = dev.event(false).unwrap();
        dev.launch_spin(engine.handle(), SPIN_CYCLES).unwrap();
        unsafe {
            dev.launch_scatter(
                engine.handle(),
                &plan,
                kc::DeviceDesc { ptr: desc.ptr() },
                0..pages * page,
                staged.ptr(),
                16,
            )
        }
        .unwrap();
        written.record(engine.handle()).unwrap();
        let read = Transfer::new(
            Loc::pages(&g.region, 0, page, page, ids.clone()),
            Loc::span(&host, 0, pages * page),
        );
        let wait = GpuWait::Stream(engine.handle());
        let t = if lock {
            f.submit(
                moves(vec![read], 0),
                SubmitOpts {
                    gpu_after: Some(wait),
                    ..SubmitOpts::default()
                },
            )
        } else {
            f.submit(
                Batch::new(vec![Op::moves(vec![read]).gpu_after(wait)]),
                SubmitOpts::default(),
            )
        };
        assert!(
            !written.query().unwrap(),
            "the engine finished before the batch was submitted; the test proves nothing"
        );
        assert_ok(&t.wait());
        assert!(
            bytes(&host) == fresh.as_slice(),
            "read after the engine's writes (lock {lock})"
        );
        fresh.reverse();
        staged.write(0, &fresh).unwrap();
    }
}

/// Bounds, registration checks and batch control on GPU paths.
#[test]
fn gpu_requests_are_checked_and_controlled() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric("err", CudaConfig::default());
    let mut rng = Rng::new(47);
    let g = Gpu::new(&f, &dev, 1 << 20, &mut rng);
    let host = f.alloc_host(4 << 20, HostOpts::default()).unwrap();
    // Registration: the whole range must be memory of the named GPU.
    assert!(matches!(
        unsafe { f.register_device(0, g.buf.ptr(), 1 << 40, None) },
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        unsafe { f.register_device(0, host.host_ptr().unwrap() as u64, 4096, None) },
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        unsafe { f.register_device(0, 0, 4096, None) },
        Err(Error::Invalid(_))
    ));
    // Bounds are checked by the fabric, not left to the kernels.
    let over = single(
        Loc::span(&host, 0, 8192),
        Loc::pages(&g.region, 0, 4096, 4096, vec![0u32, 256]),
    );
    let c = run(&f, over);
    assert_eq!(c.status, Status::Failed);
    assert!(matches!(c.failed[0].error, Error::Invalid(_)), "{c:?}");
    let over = single(
        Loc::span(&g.region, (1 << 20) - 10, 20),
        Loc::span(&host, 0, 20),
    );
    assert!(matches!(run(&f, over).failed[0].error, Error::Invalid(_)));
    // Deadlines and cancellation apply to GPU steps.
    let big = || {
        single(
            Loc::span(&host, 0, 1 << 20),
            Loc::span(&g.region, 0, 1 << 20),
        )
    };
    let past = SubmitOpts {
        deadline: Some(Instant::now() - Duration::from_millis(1)),
        ..SubmitOpts::default()
    };
    assert_eq!(f.submit(big(), past).wait().status, Status::TimedOut);
    let t = f.submit(big(), SubmitOpts::default());
    t.cancel();
    assert!(matches!(t.wait().status, Status::Cancelled | Status::Ok));
    // Expedited and background batches run on their pipelines.
    for priority in [Priority::Expedited, Priority::Background] {
        assert_ok(
            &f.submit(
                big(),
                SubmitOpts {
                    priority,
                    ..SubmitOpts::default()
                },
            )
            .wait(),
        );
    }
    let info = g.region.info();
    assert_eq!(
        info,
        RegionInfo::Device {
            gpu: 0,
            addr: g.buf.ptr(),
            len: 1 << 20
        }
    );
    assert_eq!(g.region.numa(), dev.numa_node());
}

/// Fan-out from host memory to several GPUs and to host memory; inline and
/// fill sources into GPU memory.
#[test]
fn fan_out_and_plain_sources_reach_gpus() {
    let n = if gpus(2).is_some() { 2 } else { 1 };
    let Some(drv) = gpus(1) else { return };
    let f = gpu_fabric("gfan", CudaConfig::default());
    let mut rng = Rng::new(49);
    let devs: Vec<kc::Device> = (0..n).map(|i| kc::Device::open(&drv, i).unwrap()).collect();
    let len: u64 = 3 << 20;
    let mut gs: Vec<Gpu> = devs
        .iter()
        .map(|d| Gpu::new(&f, d, len + 65536, &mut rng))
        .collect();
    let src = f.alloc_host(len, HostOpts::default()).unwrap();
    let out = f.alloc_host(len, HostOpts::default()).unwrap();
    rng.fill(bytes(&src));
    let ids: Arc<[u32]> = (0..(len / 16384) as u32).rev().collect::<Vec<_>>().into();
    let mut dsts: Vec<Loc> = gs
        .iter()
        .map(|g| Loc::pages(&g.region, 65536, 16384, 16384, ids.clone()))
        .collect();
    dsts.push(Loc::span(&out, 0, len));
    let t = Transfer::fanout(Loc::span(&src, 0, len), dsts);
    let mut payload = vec![0u8; 5000];
    rng.fill(&mut payload);
    let mut transfers = vec![
        t.clone(),
        Transfer::inline(payload, Loc::span(&gs[0].region, 0, 5000)),
    ];
    transfers.push(Transfer::fill(
        0xEE,
        Loc::pages(&gs[n as usize - 1].region, 8192, 1024, 512, vec![2, 0]),
    ));
    assert_ok(&run(&f, moves(transfers.clone(), 0)));
    for tr in &transfers {
        let data = gather(bytes(&src), &tr.src);
        for d in &tr.dsts {
            if let Some(g) = gs.iter_mut().find(|g| g.region.id() == region_id(d)) {
                scatter(&mut g.model, d, &data);
            }
        }
    }
    for (i, g) in gs.iter().enumerate() {
        g.check(&format!("GPU {i}"));
    }
    assert!(bytes(&out) == bytes(&src));
}

/// `gpu_after` as a CUDA event: a batch submitted while the engine is still
/// writing the pages reads the finished data, for the batch's event and for
/// an operation's own, on the direct and the staged path, although the
/// caller records the event again (on an idle stream) right after
/// submitting. Host-only work does not wait for the event.
#[test]
fn reads_wait_for_engine_writes_given_as_event() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric("rdev", CudaConfig::default());
    let mut rng = Rng::new(51);
    let (pages, page) = (500u64, 4032u64);
    let g = Gpu::new(&f, &dev, pages * 2 * page, &mut rng);
    let ids: Vec<u32> = (0..pages as u32).map(|i| i * 2).collect();
    let plan = kc::PagedPlan::new(
        &[kc::Paged {
            base: g.buf.ptr(),
            stride: page,
            page_len: page,
            pages: &ids,
        }],
        16 << 10,
    )
    .unwrap();
    let desc = upload(&dev, &plan);
    let mut fresh = vec![0u8; (pages * page) as usize];
    rng.fill(&mut fresh);
    let staged = dev.alloc(pages * page).unwrap();
    staged.write(0, &fresh).unwrap();
    let (engine, idle) = (
        dev.stream(kc::StreamPriority::Normal).unwrap(),
        dev.stream(kc::StreamPriority::Normal).unwrap(),
    );
    let ev = dev.event(false).unwrap();
    for (per_op, lock) in [(false, true), (true, false), (true, true)] {
        let host = f
            .alloc_host(
                pages * page,
                HostOpts {
                    lock,
                    ..HostOpts::default()
                },
            )
            .unwrap();
        let written = dev.event(false).unwrap();
        dev.launch_spin(engine.handle(), SPIN_CYCLES).unwrap();
        unsafe {
            dev.launch_scatter(
                engine.handle(),
                &plan,
                kc::DeviceDesc { ptr: desc.ptr() },
                0..pages * page,
                staged.ptr(),
                16,
            )
        }
        .unwrap();
        written.record(engine.handle()).unwrap();
        ev.record(engine.handle()).unwrap();
        let read = Transfer::new(
            Loc::pages(&g.region, 0, page, page, ids.clone()),
            Loc::span(&host, 0, pages * page),
        );
        let wait = GpuWait::Event(ev.handle());
        let t = if per_op {
            f.submit(
                Batch::new(vec![Op::moves(vec![read]).gpu_after(wait)]),
                SubmitOpts::default(),
            )
        } else {
            f.submit(
                moves(vec![read], 0),
                SubmitOpts {
                    gpu_after: Some(wait),
                    ..SubmitOpts::default()
                },
            )
        };
        // A later record must not move the position the batch waits for.
        ev.record(idle.handle()).unwrap();
        assert!(
            !written.query().unwrap(),
            "the engine finished before the batch was submitted; the test proves nothing"
        );
        assert_ok(&t.wait());
        assert!(
            bytes(&host) == fresh.as_slice(),
            "read after the engine's writes (per op {per_op}, lock {lock})"
        );
        fresh.reverse();
        staged.write(0, &fresh).unwrap();
    }
    // Host-only work of a batch with an event position runs at once.
    let host = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let spun = dev.event(false).unwrap();
    dev.launch_spin(engine.handle(), SPIN_CYCLES).unwrap();
    spun.record(engine.handle()).unwrap();
    ev.record(engine.handle()).unwrap();
    let opts = SubmitOpts {
        gpu_after: Some(GpuWait::Event(ev.handle())),
        ..SubmitOpts::default()
    };
    assert_ok(
        &f.submit(
            single(Loc::span(&host, 0, 4096), Loc::span(&host, 8192, 4096)),
            opts,
        )
        .wait(),
    );
    assert!(!spun.query().unwrap(), "host-only work waited for the GPU");
    // An event never recorded is a position already reached.
    let never = dev.event(false).unwrap();
    let opts = SubmitOpts {
        gpu_after: Some(GpuWait::Event(never.handle())),
        ..SubmitOpts::default()
    };
    assert_ok(
        &f.submit(
            single(Loc::span(&host, 0, 4096), Loc::span(&g.region, 0, 4096)),
            opts,
        )
        .wait(),
    );
    engine.synchronize().unwrap();
}

/// `gpu_state` and `try_enqueue_wait` per operation: of two operations of a
/// batch, the first (held back on the GPU behind a busy stream) is released
/// to an engine stream while the second, which depends on it, is not yet
/// enqueued; the engine kernel sees the first operation's data.
#[test]
fn operations_are_released_one_by_one() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric_with("scope", CudaConfig::default(), 1 << 20);
    let mut rng = Rng::new(52);
    let (pages, page) = (300u64, 4096u64);
    let g = Gpu::new(&f, &dev, pages * 4 * page, &mut rng);
    let mut all: Vec<u32> = (0..4 * pages as u32).collect();
    rng.shuffle(&mut all);
    let (ids0, ids1) = (
        all[..pages as usize].to_vec(),
        all[pages as usize..2 * pages as usize].to_vec(),
    );
    let plan = kc::PagedPlan::new(
        &[kc::Paged {
            base: g.buf.ptr(),
            stride: page,
            page_len: page,
            pages: &ids0,
        }],
        16 << 10,
    )
    .unwrap();
    let desc = upload(&dev, &plan);
    let out = dev.alloc(pages * page).unwrap();
    let host = f.alloc_host(2 * pages * page, HostOpts::default()).unwrap();
    let (engine, blocker) = (
        dev.stream(kc::StreamPriority::Normal).unwrap(),
        dev.stream(kc::StreamPriority::Normal).unwrap(),
    );
    // Build the pipelines before the blocker runs (allocations may wait).
    f.warm_gpu(0).unwrap();
    rng.fill(bytes(&host));
    let len = pages * page;
    dev.launch_spin(blocker.handle(), SPIN_CYCLES).unwrap();
    let mut b = Batch::default();
    let first = b.push(
        Op::moves(vec![Transfer::new(
            Loc::span(&host, 0, len),
            Loc::pages(&g.region, 0, page, page, ids0.clone()),
        )])
        .gpu_after(GpuWait::Stream(blocker.handle())),
    );
    let second = b.push(
        Op::moves(vec![Transfer::new(
            Loc::span(&host, len, len),
            Loc::pages(&g.region, 0, page, page, ids1.clone()),
        )])
        .after(&[first]),
    );
    let t = f.submit(b, SubmitOpts::default());
    let until = Instant::now() + Duration::from_secs(10);
    while !t.try_enqueue_wait(engine.handle(), Some(&[first])).unwrap() {
        // The first operation may enqueue between two lock acquisitions.
        // Its dependent must remain pending until the blocker completes.
        assert_eq!(t.gpu_state(Some(&[second])), GpuState::Pending);
        assert!(
            Instant::now() < until,
            "the first operation was never enqueued"
        );
        std::thread::yield_now();
    }
    assert_eq!(t.gpu_state(Some(&[first])), GpuState::Enqueued);
    assert_eq!(t.gpu_state(Some(&[second])), GpuState::Pending);
    assert_eq!(t.gpu_state(Some(&[first, second])), GpuState::Pending);
    assert_eq!(t.gpu_state(None), GpuState::Pending);
    assert!(
        !t.try_enqueue_wait(engine.handle(), Some(&[second]))
            .unwrap()
    );
    assert!(matches!(
        t.try_enqueue_wait(engine.handle(), Some(&[first, 7])),
        Err(Error::Invalid(_))
    ));
    unsafe {
        dev.launch_gather(
            engine.handle(),
            &plan,
            kc::DeviceDesc { ptr: desc.ptr() },
            0..len,
            out.ptr(),
            16,
        )
    }
    .unwrap();
    assert!(
        t.op_done(first).is_none(),
        "the first operation finished before the blocker; the test proves nothing"
    );
    engine.synchronize().unwrap();
    let mut got = vec![0u8; len as usize];
    out.read(0, &mut got).unwrap();
    assert!(
        got == bytes(&host)[..len as usize],
        "engine gather after the first operation's release"
    );
    t.enqueue_wait(engine.handle(), Some(&[second])).unwrap();
    assert_ok(&t.wait());
    assert_eq!(t.gpu_state(Some(&[second])), GpuState::Done);
    let mut model = g.model.clone();
    for (k, &p) in ids0.iter().chain(&ids1).enumerate() {
        let (d, s) = (p as usize * page as usize, k * page as usize);
        model[d..d + page as usize].copy_from_slice(&bytes(&host)[s..s + page as usize]);
    }
    let mut dev_bytes = vec![0u8; model.len()];
    g.buf.read(0, &mut dev_bytes).unwrap();
    assert!(dev_bytes == model);
}

/// Fan-out of host memory to several GPUs with each policy, from locked
/// memory (direct) and from plain memory (staged): every destination gets
/// the bytes. `Relay` copies the source to one GPU and forwards it over
/// peer access; `Parallel` copies it to every GPU.
#[test]
fn fan_out_to_gpus_relays_or_reads_in_parallel() {
    let Some(drv) = gpus(2) else { return };
    let n = drv.device_count().unwrap().min(4);
    let devs: Vec<kc::Device> = (0..n).map(|i| kc::Device::open(&drv, i).unwrap()).collect();
    let len: u64 = 6 << 20;
    for policy in [
        FanoutPolicy::Relay,
        FanoutPolicy::Parallel,
        FanoutPolicy::Auto,
    ] {
        for lock in [true, false] {
            let f = gpu_fabric_with(
                "fo",
                CudaConfig {
                    fanout: policy,
                    ..CudaConfig::default()
                },
                1 << 20,
            );
            let p2p = f.capabilities().cuda.unwrap().p2p;
            let all_pairs = (0..n as usize).all(|a| (0..n as usize).all(|b| a == b || p2p[a][b]));
            let mut rng = Rng::new(53);
            let mut gs: Vec<Gpu> = devs
                .iter()
                .map(|d| Gpu::new(&f, d, len + (1 << 20), &mut rng))
                .collect();
            let src = f
                .alloc_host(
                    len,
                    HostOpts {
                        lock,
                        ..HostOpts::default()
                    },
                )
                .unwrap();
            rng.fill(bytes(&src));
            let pages16: Arc<[u32]> = (0..(len / 16384) as u32).rev().collect::<Vec<_>>().into();
            let mut odd: Vec<u32> = (0..(len / 4032) as u32 + 1).collect();
            rng.shuffle(&mut odd);
            let odd = &odd[..(len / 4032) as usize];
            let mut dsts = Vec::new();
            for (i, g) in gs.iter().enumerate() {
                dsts.push(match i % 3 {
                    0 => Loc::span(&g.region, 12345, len),
                    1 => Loc::pages(&g.region, 4096, 16384, 16384, pages16.clone()),
                    _ => Loc::new(
                        &g.region,
                        vec![
                            Piece::Pages {
                                base: 0,
                                stride: 4096,
                                len: 4032,
                                ids: Ids::List(odd.to_vec().into()),
                            },
                            Piece::Span {
                                offset: (len / 4032 + 2) * 4096,
                                len: len % 4032,
                            },
                        ],
                    ),
                });
            }
            let t = Transfer::fanout(Loc::span(&src, 0, len), dsts);
            let (h2d0, d2d0) = (metric(&f, "cuda.h2d.bytes"), metric(&f, "cuda.d2d.bytes"));
            assert_ok(&run(&f, moves(vec![t.clone()], 0)));
            for (i, (g, d)) in gs.iter_mut().zip(&t.dsts).enumerate() {
                scatter(&mut g.model, d, bytes(&src));
                g.check(&format!("{policy:?}, lock {lock}, GPU {i}"));
            }
            let (h2d, d2d) = (
                metric(&f, "cuda.h2d.bytes") - h2d0,
                metric(&f, "cuda.d2d.bytes") - d2d0,
            );
            let relayed =
                policy == FanoutPolicy::Relay || (policy == FanoutPolicy::Auto && all_pairs);
            if relayed && all_pairs {
                assert_eq!(
                    (h2d, d2d),
                    (len as f64, ((n - 1) as u64 * len) as f64),
                    "{policy:?}, lock {lock}"
                );
            } else if !relayed {
                assert_eq!(
                    (h2d, d2d),
                    ((n as u64 * len) as f64, 0.0),
                    "{policy:?}, lock {lock}"
                );
            }
        }
    }
}

/// Fills of GPU memory are memsets on the GPU (a memset of GPU staging
/// scattered by a kernel, for many pages): byte-exact, and nothing goes
/// through host memory.
#[test]
fn fills_of_gpu_memory_stay_on_the_gpu() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric("fill", CudaConfig::default());
    let mut rng = Rng::new(54);
    let mut g = Gpu::new(&f, &dev, 4 << 20, &mut rng);
    let mut many: Vec<u32> = (0..256).collect();
    rng.shuffle(&mut many);
    let transfers = vec![
        Transfer::fill(0xA5, Loc::span(&g.region, 100, 300_000)),
        Transfer::fill(
            0x3C,
            Loc::pages(&g.region, 1 << 20, 4096, 1000, vec![5, 0, 9]),
        ),
        Transfer::fill(
            0x7E,
            Loc::pages(&g.region, 2 << 20, 4096, 4000, many[..200].to_vec()),
        ),
        Transfer::fill(
            0x11,
            Loc::new(
                &g.region,
                vec![
                    Piece::Span {
                        offset: 3 << 20,
                        len: 77,
                    },
                    Piece::Extents(vec![(3_500_000, 5000), (3_400_000, 3)].into()),
                ],
            ),
        ),
    ];
    let staged0 = (metric(&f, "copy.bytes"), metric(&f, "cuda.h2d.bytes"));
    for prio in [Priority::Normal, Priority::Expedited] {
        assert_ok(
            &f.submit(
                moves(transfers.clone(), 0),
                SubmitOpts {
                    priority: prio,
                    ..SubmitOpts::default()
                },
            )
            .wait(),
        );
    }
    for t in &transfers {
        let Source::Fill { byte, len } = t.src else {
            unreachable!()
        };
        scatter(&mut g.model, &t.dsts[0], &vec![byte; len as usize]);
    }
    g.check("fills");
    assert_eq!(
        (metric(&f, "copy.bytes"), metric(&f, "cuda.h2d.bytes")),
        staged0,
        "a fill went through host memory"
    );
}

/// Long ranges (large pages, spans) move through the copy engines: host ↔
/// GPU from locked memory, and GPU ↔ GPU on one device and across two,
/// byte-exact against models, mixed in batches with finely paged transfers
/// that the kernels move.
#[test]
fn long_ranges_move_byte_exact() {
    let Some(drv) = gpus(1) else { return };
    let n = drv.device_count().unwrap().min(2);
    let devs: Vec<kc::Device> = (0..n).map(|i| kc::Device::open(&drv, i).unwrap()).collect();
    let f = gpu_fabric_with("engine", CudaConfig::default(), 4 << 20);
    let mut rng = Rng::new(55);
    let big = 256u64 << 10;
    let size = 64 * big;
    let mut gs: Vec<Gpu> = (0..3)
        .map(|i| Gpu::new(&f, &devs[i % n as usize], size, &mut rng))
        .collect();
    let host = f.alloc_host(size, HostOpts::default()).unwrap();
    rng.fill(bytes(&host));
    let mut hmodel = bytes(&host).to_vec();
    let ids = |rng: &mut Rng, k: usize| -> Vec<u32> {
        let mut v: Vec<u32> = (0..64).collect();
        rng.shuffle(&mut v);
        v.truncate(k);
        v
    };
    for round in 0..12u64 {
        let (a, b) = (rng.range(0, 2) as usize, rng.range(0, 2) as usize);
        let b = if a == b { (b + 1) % 3 } else { b };
        let (pa, pb, ph) = (ids(&mut rng, 20), ids(&mut rng, 20), ids(&mut rng, 20));
        let small: Vec<u32> = (0..64).map(|i| i * 4).collect();
        let ts = vec![
            // host span → large pages
            Transfer::new(
                Loc::span(&host, 0, 20 * big),
                Loc::pages(&gs[a].region, 0, big, big, pa.clone()),
            ),
            // large pages → large pages on another region (and maybe GPU)
            Transfer::new(
                Loc::pages(&gs[a].region, 0, big, big, pb.clone()),
                Loc::pages(&gs[b].region, 0, big, big, ph.clone()),
            ),
            // large pages → host pages
            Transfer::new(
                Loc::pages(&gs[b].region, 0, big, big, pa.clone()),
                Loc::pages(
                    &host,
                    0,
                    big,
                    big,
                    ph.iter().map(|&p| (p + 20) % 64).collect::<Vec<_>>(),
                ),
            ),
            // small pages (kernels) in the same batch
            Transfer::new(
                Loc::span(&host, 40 * big, 64 * 4096),
                Loc::pages(&gs[3 - a - b].region, 0, 4096, 4096, small),
            ),
        ];
        // Sequential: each transfer's sources must not be written by another of the batch.
        for t in &ts {
            assert_ok(&run(&f, moves(vec![t.clone()], round)));
            let (src_model, dst_id) = (t.src.loc().unwrap(), region_id(&t.dsts[0]));
            let data = match gs.iter().find(|g| g.region.id() == region_id(src_model)) {
                Some(g) => gather(&g.model, &t.src),
                None => gather(&hmodel, &t.src),
            };
            match gs.iter_mut().find(|g| g.region.id() == dst_id) {
                Some(g) => scatter(&mut g.model, &t.dsts[0], &data),
                None => scatter(&mut hmodel, &t.dsts[0], &data),
            }
        }
        for (i, g) in gs.iter().enumerate() {
            g.check(&format!("round {round}, GPU region {i}"));
        }
        assert!(bytes(&host) == hmodel.as_slice(), "round {round}: host");
    }
}

/// `CudaConfig::max_ctas` caps the kernels' grids: a finely paged copy
/// within a GPU is several times slower with one block per kernel.
#[test]
fn max_ctas_caps_the_kernels() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let (page, pages) = (4096u64, 65536u64);
    let mut times = Vec::new();
    for max_ctas in [1, 0] {
        let f = gpu_fabric_with(
            "ctas",
            CudaConfig {
                max_ctas,
                ..CudaConfig::default()
            },
            8 << 20,
        );
        let src = dev.alloc(2 * pages * page).unwrap();
        let dst = dev.alloc(pages * page).unwrap();
        let (rs, rd) = unsafe {
            (
                f.register_device(0, src.ptr(), 2 * pages * page, None)
                    .unwrap(),
                f.register_device(0, dst.ptr(), pages * page, None).unwrap(),
            )
        };
        let ids: Vec<u32> = (0..pages as u32).map(|i| i * 2 + 1).collect();
        let t = || {
            single(
                Loc::pages(&rs, 0, page, page, ids.clone()),
                Loc::span(&rd, 0, pages * page),
            )
        };
        assert_ok(&run(&f, t()));
        let best = (0..3)
            .map(|_| {
                let t0 = Instant::now();
                assert_ok(&run(&f, t()));
                t0.elapsed()
            })
            .min()
            .unwrap();
        eprintln!(
            "max_ctas {max_ctas}: {best:?} for {} MiB",
            (pages * page) >> 20
        );
        times.push(best);
    }
    assert!(
        times[0] > times[1] * 3,
        "max_ctas 1 took {:?}, 0 took {:?}",
        times[0],
        times[1]
    );
}

const SHARE_ENV: &str = "KEEL_SHARE_CHILD";
const SHARE_ALLOC: u64 = 4 << 20;
const SHARE_OFF: u64 = (1 << 20) + 4096;
const SHARE_LEN: u64 = 1 << 20;

/// `share_device` / `import_device` across processes, for `cuMemAlloc`
/// memory (CUDA IPC handle) and for a virtual memory management allocation
/// (file descriptor passed over a Unix socket): the importer reads what the
/// exporter wrote and writes back into the shared slice only, through
/// ordinary transfers.
#[test]
fn device_memory_is_shared_with_another_process() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    for vmm in [false, true] {
        let f = gpu_fabric("share", CudaConfig::default());
        let buf = if vmm {
            dev.alloc_shareable(SHARE_ALLOC).unwrap()
        } else {
            dev.alloc(SHARE_ALLOC).unwrap()
        };
        let mut before = vec![0u8; SHARE_ALLOC as usize];
        Rng::new(60).fill(&mut before);
        buf.write(0, &before).unwrap();
        let region = unsafe { f.register_device(0, buf.ptr(), SHARE_ALLOC, None) }.unwrap();
        let part = region.slice(SHARE_OFF, SHARE_LEN).unwrap();
        let share = f.share_device(&part).unwrap();
        assert_eq!(share.fd.is_some(), vmm);
        let path =
            std::env::temp_dir().join(format!("keel-share-{}-{vmm}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "share_child",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(SHARE_ENV, &path)
            .spawn()
            .unwrap();
        let (mut sock, _) = listener.accept().unwrap();
        let fds: Vec<i32> = share
            .fd
            .iter()
            .map(std::os::fd::AsRawFd::as_raw_fd)
            .collect();
        fdpass::send_fds(&sock, &share.desc, &fds).unwrap();
        drop(share);
        let mut ack = [0u8; 1];
        std::io::Read::read_exact(&mut sock, &mut ack).unwrap();
        assert!(
            child.wait().unwrap().success(),
            "the importing process failed (vmm {vmm})"
        );
        let _ = std::fs::remove_file(&path);
        assert_eq!(ack[0], 1);
        let mut got = vec![0u8; SHARE_ALLOC as usize];
        buf.read(0, &mut got).unwrap();
        let mut want = before;
        Rng::new(61).fill(&mut want[SHARE_OFF as usize..(SHARE_OFF + SHARE_LEN) as usize]);
        if let Some(i) = got.iter().zip(&want).position(|(a, b)| a != b) {
            panic!(
                "vmm {vmm}: byte {i} is {:#x}, expected {:#x}",
                got[i], want[i]
            );
        }
        drop((part, region));
    }
}

#[test]
#[ignore = "run by device_memory_is_shared_with_another_process in a child process"]
fn share_child() {
    let Some(path) = std::env::var_os(SHARE_ENV) else {
        return;
    };
    let f = gpu_fabric("import", CudaConfig::default());
    let sock = std::os::unix::net::UnixStream::connect(path).unwrap();
    let mut buf = vec![0u8; 4096];
    let (n, mut fds) = fdpass::recv_fds(&sock, &mut buf).unwrap();
    let share = DeviceShare {
        desc: buf[..n].to_vec(),
        fd: fds.pop(),
    };
    let a = f.import_device(&share).unwrap();
    let b = f.import_device(&share).unwrap();
    drop(share);
    assert_eq!(a.len(), SHARE_LEN);
    assert_eq!(a.info(), b.info(), "one mapping per allocation");
    let host = f.alloc_host(SHARE_LEN, HostOpts::default()).unwrap();
    assert_ok(&run(
        &f,
        single(Loc::span(&a, 0, SHARE_LEN), Loc::span(&host, 0, SHARE_LEN)),
    ));
    let mut before = vec![0u8; SHARE_ALLOC as usize];
    Rng::new(60).fill(&mut before);
    assert!(
        bytes(&host) == &before[SHARE_OFF as usize..(SHARE_OFF + SHARE_LEN) as usize],
        "read by the importer"
    );
    // The shared range bounds the imported region.
    let c = run(
        &f,
        single(Loc::span(&b, SHARE_LEN - 10, 20), Loc::span(&host, 0, 20)),
    );
    assert!(matches!(c.failed[0].error, Error::Invalid(_)), "{c:?}");
    Rng::new(61).fill(bytes(&host));
    let half = SHARE_LEN / 2;
    assert_ok(&run(
        &f,
        moves(
            vec![
                Transfer::new(Loc::span(&host, 0, half), Loc::span(&a, 0, half)),
                Transfer::new(Loc::span(&host, half, half), Loc::span(&b, half, half)),
            ],
            0,
        ),
    ));
    drop((a, b));
    drop(f);
    std::io::Write::write_all(&mut &sock, &[1]).unwrap();
}

/// After `warm_gpu`, the first batches of every kind on that GPU complete
/// while a long kernel of the caller still runs: nothing they do waits for
/// the device to go idle.
#[test]
fn warmed_gpu_serves_first_batches_beside_running_kernels() {
    let Some(drv) = gpus(1) else { return };
    let dev = kc::Device::open(&drv, 0).unwrap();
    let busy = dev.stream(kc::StreamPriority::Normal).unwrap();
    for warm in [true, false] {
        let f = gpu_fabric_with("warm", CudaConfig::default(), 1 << 20);
        let mut rng = Rng::new(56);
        let g = Gpu::new(&f, &dev, 32 << 20, &mut rng);
        let host = f.alloc_host(8 << 20, HostOpts::default()).unwrap();
        if warm {
            f.warm_gpu(0).unwrap();
            assert!(matches!(f.warm_gpu(1 << 20), Err(Error::Invalid(_))));
        }
        let spun = dev.event(false).unwrap();
        dev.launch_spin(busy.handle(), 10 * SPIN_CYCLES).unwrap();
        spun.record(busy.handle()).unwrap();
        let ids: Vec<u32> = (0..256).map(|i| i * 3).collect();
        let back: Vec<u32> = ids.iter().rev().copied().collect();
        let ops = vec![
            // Kernels: host → pages, pages → host, pages → pages (GPU staging).
            Op::moves(vec![Transfer::new(
                Loc::span(&host, 0, 1 << 20),
                Loc::pages(&g.region, 0, 4096, 4096, ids.clone()),
            )]),
            Op::moves(vec![Transfer::new(
                Loc::pages(&g.region, 4 << 20, 4096, 4096, ids.clone()),
                Loc::span(&host, 1 << 20, 1 << 20),
            )]),
            Op::moves(vec![Transfer::new(
                Loc::pages(&g.region, 8 << 20, 4096, 4096, ids.clone()),
                Loc::pages(&g.region, 12 << 20, 4096, 4096, back),
            )]),
            // Copy engines and memsets.
            Op::moves(vec![Transfer::new(
                Loc::span(&host, 4 << 20, 2 << 20),
                Loc::span(&g.region, 16 << 20, 2 << 20),
            )]),
            Op::moves(vec![
                Transfer::fill(0, Loc::pages(&g.region, 20 << 20, 8192, 512, ids.clone())),
                Transfer::fill(1, Loc::span(&g.region, 28 << 20, 4096)),
            ]),
        ];
        let mut first = true;
        for priority in [Priority::Normal, Priority::Expedited] {
            let c = f
                .submit(
                    Batch::new(ops.clone()),
                    SubmitOpts {
                        priority,
                        ..SubmitOpts::default()
                    },
                )
                .wait();
            assert_ok(&c);
            let beside = !spun.query().unwrap();
            if warm {
                assert!(
                    beside,
                    "a first {priority:?} batch on a warmed GPU waited for the running kernel"
                );
            } else if first {
                eprintln!(
                    "without warm_gpu, the first batch completed beside the running kernel: {beside}"
                );
            }
            first = false;
        }
        spun.synchronize().unwrap();
    }
}

/// A stream of a GPU the fabric has no regions on cannot order its batches.
#[test]
fn streams_of_unregistered_gpus_are_refused() {
    let Some(drv) = gpus(2) else { return };
    let (d0, d1) = (
        kc::Device::open(&drv, 0).unwrap(),
        kc::Device::open(&drv, 1).unwrap(),
    );
    let f = gpu_fabric("strm", CudaConfig::default());
    let mut rng = Rng::new(48);
    let g = Gpu::new(&f, &d0, 1 << 20, &mut rng);
    let host = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let other = d1.stream(kc::StreamPriority::Normal).unwrap();
    let opts = SubmitOpts {
        gpu_after: Some(GpuWait::Stream(other.handle())),
        ..SubmitOpts::default()
    };
    let c = f
        .submit(
            single(Loc::span(&g.region, 0, 4096), Loc::span(&host, 0, 4096)),
            opts,
        )
        .wait();
    assert!(matches!(c.failed[0].error, Error::Invalid(_)), "{c:?}");
    let t = f.submit(
        single(Loc::span(&host, 0, 4096), Loc::span(&g.region, 0, 4096)),
        SubmitOpts::default(),
    );
    t.wait();
    t.enqueue_wait(other.handle(), None).unwrap();
}

const FAULT_ENV: &str = "KEEL_GPU_FAULT_CHILD";

/// A device fault (a region whose memory was freed under it) fails the
/// batches on that GPU with an I/O error instead of hanging, and the fabric
/// still shuts down. Runs in a child process: the fault poisons the CUDA
/// context of the whole process.
#[test]
fn device_faults_fail_batches_without_hanging() {
    if gpus(1).is_none() {
        return;
    }
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "fault_child",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FAULT_ENV, "1")
        .output()
        .unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "child failed:\n{text}");
    assert!(text.contains("fault-child-done"), "{text}");
}

#[test]
#[ignore = "run by device_faults_fail_batches_without_hanging in a child process"]
fn fault_child() {
    if std::env::var_os(FAULT_ENV).is_none() {
        return;
    }
    let drv = gpus(1).unwrap();
    let dev = kc::Device::open(&drv, 0).unwrap();
    let f = gpu_fabric("fault", CudaConfig::default());
    let host = f.alloc_host(8 << 20, HostOpts::default()).unwrap();
    let buf = dev.alloc(64 << 20).unwrap();
    let region = unsafe { f.register_device(0, buf.ptr(), 64 << 20, None) }.unwrap();
    assert_ok(&run(
        &f,
        single(Loc::span(&host, 0, 4096), Loc::span(&region, 0, 4096)),
    ));
    // Freed memory: the scatter kernel faults.
    drop(buf);
    let pages: Vec<u32> = (0..2048).map(|i| i * 7 % 16384).collect();
    let c = run(
        &f,
        single(
            Loc::span(&host, 0, 2048 * 4096),
            Loc::pages(&region, 0, 4096, 4096, pages),
        ),
    );
    assert_ne!(c.status, Status::Ok, "{c:?}");
    assert!(
        c.failed.iter().all(|f| matches!(f.error, Error::Io(_))),
        "{c:?}"
    );
    // The context is gone; later batches fail too, promptly.
    let c = f
        .submit(
            single(Loc::span(&region, 0, 4096), Loc::span(&host, 0, 4096)),
            SubmitOpts::default(),
        )
        .wait_timeout(Duration::from_secs(30));
    assert!(matches!(c, Some(c) if c.status != Status::Ok));
    drop(region);
    drop(f);
    println!("fault-child-done");
}
