//! End-to-end bandwidth of the fabric's GPU paths, in a paged layout (29
//! tensors, 4032-byte pages, GPU blocks `0..n`, one transfer per tensor) so
//! the numbers compare with keel-cuda-bench (which starts from pinned
//! contiguous memory).
//!
//! Host layouts:
//! - `pool`: slot-major (slot = all tensors' pages of a block, random slots),
//!   so the host side is 4032-byte pieces and goes through host staging (CPU
//!   gather/scatter, then one copy per chunk).
//! - `layer`: tensor-major, each tensor's blocks contiguous; registered
//!   memory (`pinned`) goes directly between host and GPU, plain memory
//!   through staging.
//!
//! Sections (comma-separated):
//! - `sweep`: the layouts above, file ↔ GPU with `--dir`, GPU pages → GPU
//!   pages (on `--device`, and to `--peer`).
//! - `fanout`: one pinned host span to 2..N GPUs (`--fanout 2,4`, GPUs
//!   `0..N`), 64 MiB and 1 GiB, with the `Relay` and `Parallel` policies.
//! - `engine`: large pages (256 KiB, 512 KiB; more than 8 per 8 MiB chunk,
//!   so the length rule decides) through the copy engines
//!   (`direct_min_extent` 128 KiB) against the kernels (64 MiB), alone and
//!   beside a memory-bound gather kernel of the caller on all SMs; with
//!   `--peer`, also to another GPU. Copies within one GPU use the kernels
//!   either way.
//! - `small`: fixed cost of small batches (one 4 KiB page; 29 tensors of
//!   one or a few 4032-byte blocks).
//!
//! cargo bench -p keel-transport --bench gpu_transfer -- sweep --device 0 --samples 20

use std::sync::Arc;
use std::time::Instant;

use keel_cuda as kc;
use keel_transport::*;

/// Compare staged, pinned and device-to-device transfers.
#[derive(clap::Parser)]
struct Args {
    #[arg(value_enum, value_delimiter = ',', required = true)]
    cases: Vec<Case>,
    #[arg(long, default_value_t = 0)]
    device: u32,
    #[arg(long)]
    peer: Option<u32>,
    #[arg(long, value_delimiter=',', default_value="16,128,512,1563", value_parser=clap::value_parser!(u64).range(1..))]
    blocks: Vec<u64>,
    #[arg(long, alias="iters", default_value_t=20, value_parser=keel_bench::count)]
    samples: usize,
    #[arg(long, default_value_t=29, value_parser=clap::value_parser!(u64).range(1..))]
    tensors: u64,
    #[arg(long, default_value_t=4032, value_parser=clap::value_parser!(u64).range(1..))]
    page: u64,
    #[arg(long, default_value_t=20_000, value_parser=clap::value_parser!(u64).range(1..=u32::MAX as u64))]
    pool_slots: u64,
    /// Include file-to-GPU traffic in this O_DIRECT directory.
    #[arg(long)]
    dir: Option<std::path::PathBuf>,
    #[arg(long, value_delimiter=',', default_value="2,4", value_parser=clap::value_parser!(u32).range(2..))]
    fanout: Vec<u32>,
    /// Override direct_min_extent for small batches.
    #[arg(long)]
    min_extent: Option<u64>,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Case {
    Sweep,
    Fanout,
    Engine,
    Small,
}

/// p50 of GB/s and of milliseconds over `iters` timed runs after a warmup.
fn measure(iters: usize, bytes: u64, mut run: impl FnMut(usize)) -> (f64, f64) {
    run(usize::MAX);
    let mut ms: Vec<f64> = (0..iters)
        .map(|i| {
            let t0 = Instant::now();
            run(i);
            t0.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    let p50 = keel_bench::quantile(&ms, 500);
    (bytes as f64 / p50 / 1e6, p50)
}

fn wait_ok(f: &Fabric, ops: Vec<Op>) {
    let c = f.submit(Batch::new(ops), SubmitOpts::default()).wait();
    assert!(c.is_ok(), "{c:?}");
}

/// `n` distinct pseudo-random slots below `cap`, varying with `seed`.
fn slots(n: u64, cap: u64, seed: u64) -> Arc<[u32]> {
    let mut all: Vec<u32> = (0..cap as u32).collect();
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for i in 0..n as usize {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let j = i + (x % (cap - i as u64)) as usize;
        all.swap(i, j);
    }
    all[..n as usize].to_vec().into()
}

fn fill(r: &Region) {
    // SAFETY: no batch runs on the region meanwhile.
    let s = unsafe { std::slice::from_raw_parts_mut(r.host_ptr().unwrap(), r.len() as usize) };
    for (i, b) in s.iter_mut().enumerate() {
        *b = (i * 131 % 251) as u8;
    }
}

fn main() -> Result<(), &'static str> {
    let a: Args = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    if a.blocks.iter().any(|&n| n > a.pool_slots) {
        return Err("--blocks cannot exceed --pool-slots");
    }
    for case in &a.cases {
        match case {
            Case::Sweep => sweep(&a),
            Case::Fanout => fanout(&a),
            Case::Engine => engine(&a),
            Case::Small => small(&a),
        }
    }
    Ok(())
}

fn fabric(cuda: CudaConfig) -> Arc<Fabric> {
    Fabric::new(FabricConfig {
        cuda: Some(cuda),
        ..FabricConfig::default()
    })
    .unwrap()
}

/// Device memory of `len` bytes on `gpu`, registered.
fn device_region(f: &Fabric, drv: &Arc<kc::Driver>, gpu: u32, len: u64) -> Region {
    let dev = kc::Device::open(drv, gpu).unwrap();
    let buf = Arc::new(dev.alloc(len).unwrap());
    // SAFETY: each registration retains the allocation until deregistered.
    unsafe { f.register_device(gpu, buf.ptr(), len, Some(buf)) }.unwrap()
}

/// Host → several GPUs, relayed and in parallel.
fn fanout(a: &Args) {
    let drv = kc::Driver::load(None).unwrap();
    let max = *a.fanout.iter().max().unwrap();
    assert!(
        drv.device_count().unwrap() >= max,
        "--fanout needs {max} visible GPUs"
    );
    let sizes: [u64; 2] = [64 << 20, 1 << 30];
    for policy in [
        FanoutPolicy::Relay,
        FanoutPolicy::Parallel,
        FanoutPolicy::Auto,
    ] {
        let f = fabric(CudaConfig {
            fanout: policy,
            ..CudaConfig::default()
        });
        let numa = f.capabilities().cuda.unwrap().gpus[0].numa;
        let src = f
            .alloc_host(
                sizes[1],
                HostOpts {
                    numa,
                    ..HostOpts::default()
                },
            )
            .unwrap();
        fill(&src);
        let gpus: Vec<Region> = (0..max)
            .map(|g| device_region(&f, &drv, g, sizes[1]))
            .collect();
        for &n in &a.fanout {
            for &size in &sizes {
                let op = || {
                    let dsts = gpus[..n as usize]
                        .iter()
                        .map(|r| Loc::span(r, 0, size))
                        .collect();
                    vec![Op::moves(vec![Transfer::fanout(
                        Loc::span(&src, 0, size),
                        dsts,
                    )])]
                };
                let iters = if size >= 1 << 30 {
                    a.samples.min(5)
                } else {
                    a.samples
                };
                let (gbs, ms) = measure(iters, size, |_| wait_ok(&f, op()));
                println!(
                    "fanout policy={policy:?} gpus={n} mib={} p50_ms={ms:.2} source_gb_per_s={gbs:.1} delivered_gb_per_s={:.1}",
                    size >> 20,
                    gbs * n as f64
                );
            }
        }
    }
}

/// Large pages through the copy engines against the kernels, alone and
/// beside a caller kernel.
fn engine(a: &Args) {
    let drv = kc::Driver::load(None).unwrap();
    let dev = kc::Device::open(&drv, a.device).unwrap();
    let total: u64 = 256 << 20;
    // The caller's kernel: a gather of 4 KiB pages over 1 GiB on all SMs.
    let (wpage, wpages) = (4096u64, 65536u64);
    let wsrc = dev.alloc(4 * wpages * wpage).unwrap();
    let wdst = dev.alloc(wpages * wpage).unwrap();
    let wids: Vec<u32> = (0..wpages as u32)
        .map(|i| i.wrapping_mul(2_654_435_761) % (4 * wpages as u32))
        .collect();
    let wplan = kc::PagedPlan::new(
        &[kc::Paged {
            base: wsrc.ptr(),
            stride: wpage,
            page_len: wpage,
            pages: &wids,
        }],
        16 << 10,
    )
    .unwrap();
    let mut d = vec![0u8; wplan.desc_len()];
    wplan.write_desc(&mut d);
    let wdesc = dev.alloc(d.len() as u64).unwrap();
    wdesc.write(0, &d).unwrap();
    let wstream = dev.stream(kc::StreamPriority::Normal).unwrap();
    let (e0, e1) = (dev.event(true).unwrap(), dev.event(true).unwrap());
    // Milliseconds per caller kernel, over `k` back-to-back launches.
    let workload = |k: usize| -> f64 {
        e0.record(wstream.handle()).unwrap();
        for _ in 0..k {
            unsafe {
                dev.launch_gather(
                    wstream.handle(),
                    &wplan,
                    kc::DeviceDesc { ptr: wdesc.ptr() },
                    0..wpages * wpage,
                    wdst.ptr(),
                    0,
                )
            }
            .unwrap();
        }
        e1.record(wstream.handle()).unwrap();
        e1.synchronize().unwrap();
        e1.elapsed_ms(&e0).unwrap() as f64 / k as f64
    };
    workload(5);
    let alone = workload(50);
    println!("\ncaller kernel (gather of 256 MiB in 4 KiB pages, all SMs) alone: {alone:.3} ms");
    for page in [256u64 << 10, 512 << 10] {
        for (path, min) in [("engine", 128u64 << 10), ("kernel", 64 << 20)] {
            let f = fabric(CudaConfig {
                direct_min_extent: min,
                ..CudaConfig::default()
            });
            let numa = f.capabilities().cuda.unwrap().gpus[a.device as usize].numa;
            let host = f
                .alloc_host(
                    total,
                    HostOpts {
                        numa,
                        ..HostOpts::default()
                    },
                )
                .unwrap();
            fill(&host);
            let ga = device_region(&f, &drv, a.device, 2 * total);
            let gb = device_region(&f, &drv, a.device, 2 * total);
            let peer = a.peer.map(|p| device_region(&f, &drv, p, 2 * total));
            let n = (total / page) as u32;
            let ids: Arc<[u32]> = (0..n)
                .map(|i| (i * 7919) % (2 * n))
                .collect::<Vec<_>>()
                .into();
            let ids2: Arc<[u32]> = (0..n)
                .map(|i| (i * 104_729 + 3) % (2 * n))
                .collect::<Vec<_>>()
                .into();
            let dirs: &[&str] = if peer.is_some() {
                &[
                    "host -> GPU",
                    "GPU -> host",
                    "GPU -> GPU",
                    "GPU -> peer GPU",
                ]
            } else {
                &["host -> GPU", "GPU -> host", "GPU -> GPU"]
            };
            for &dir in dirs {
                let op = || -> Vec<Op> {
                    let t = match dir {
                        "host -> GPU" => Transfer::new(
                            Loc::span(&host, 0, total),
                            Loc::pages(&ga, 0, page, page, ids.clone()),
                        ),
                        "GPU -> host" => Transfer::new(
                            Loc::pages(&ga, 0, page, page, ids.clone()),
                            Loc::span(&host, 0, total),
                        ),
                        "GPU -> GPU" => Transfer::new(
                            Loc::pages(&ga, 0, page, page, ids.clone()),
                            Loc::pages(&gb, 0, page, page, ids2.clone()),
                        ),
                        _ => {
                            let pr = peer.as_ref().unwrap();
                            Transfer::new(
                                Loc::pages(&ga, 0, page, page, ids.clone()),
                                Loc::pages(pr, 0, page, page, ids2.clone()),
                            )
                        }
                    };
                    vec![Op::moves(vec![t])]
                };
                let (gbs, _) = measure(a.samples, total, |_| wait_ok(&f, op()));
                // Beside the caller's kernel: transfers back to back on
                // another thread while the kernel runs.
                let stop = std::sync::atomic::AtomicBool::new(false);
                let (busy_ms, beside) = std::thread::scope(|s| {
                    let mover = s.spawn(|| {
                        let t0 = Instant::now();
                        let mut moved = 0u64;
                        while !stop.load(std::sync::atomic::Ordering::Acquire) {
                            wait_ok(&f, op());
                            moved += total;
                        }
                        moved as f64 / t0.elapsed().as_secs_f64() / 1e9
                    });
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    let ms = workload(100);
                    stop.store(true, std::sync::atomic::Ordering::Release);
                    (ms, mover.join().unwrap())
                });
                println!(
                    "engine path={path:?} page_kib={} direction={dir:?} alone_gb_per_s={gbs:.1} concurrent_gb_per_s={beside:.1} kernel_ms={busy_ms:.3} slowdown={:.2}",
                    page >> 10,
                    busy_ms / alone
                );
            }
        }
    }
}

/// Fixed cost of small batches.
fn small(a: &Args) {
    let drv = kc::Driver::load(None).unwrap();
    let mut cuda = CudaConfig::default();
    if let Some(m) = a.min_extent {
        cuda.direct_min_extent = m;
    }
    println!(
        "\n# small batches, direct_min_extent {}",
        cuda.direct_min_extent
    );
    let f = fabric(cuda);
    let (tensors, page) = (a.tensors, a.page);
    let kv: Vec<Region> = (0..tensors)
        .map(|_| device_region(&f, &drv, a.device, 64 * page))
        .collect();
    f.warm_gpu(a.device).unwrap();
    let numa = f.capabilities().cuda.unwrap().gpus[a.device as usize].numa;
    let host = f
        .alloc_host(
            tensors * 64 * page,
            HostOpts {
                numa,
                ..HostOpts::default()
            },
        )
        .unwrap();
    let iters = a.samples.max(1000);
    for load in [true, false] {
        let dir = if load { "host -> GPU" } else { "GPU -> host" };
        let one = || {
            let (h, g) = (
                Loc::span(&host, 0, 4096),
                Loc::pages(&kv[0], 0, 4096, 4096, vec![5u32]),
            );
            vec![Op::moves(vec![if load {
                Transfer::new(h, g)
            } else {
                Transfer::new(g, h)
            }])]
        };
        let (_, ms) = measure(iters, 4096, |_| wait_ok(&f, one()));
        println!(
            "small page_bytes=4096 blocks=1 direction={dir:?} p50_us={:.1}",
            ms * 1e3
        );
        for blocks in [1u64, 4] {
            let ids: Arc<[u32]> = (0..blocks as u32)
                .map(|b| b * 3 + 1)
                .collect::<Vec<_>>()
                .into();
            let ops = || {
                let ts = (0..tensors)
                    .map(|t| {
                        let h = Loc::span(&host, t * 64 * page, blocks * page);
                        let g = Loc::pages(&kv[t as usize], 0, page, page, ids.clone());
                        if load {
                            Transfer::new(h, g)
                        } else {
                            Transfer::new(g, h)
                        }
                    })
                    .collect();
                vec![Op::moves(ts)]
            };
            let (_, ms) = measure(iters, tensors * blocks * page, |_| wait_ok(&f, ops()));
            println!(
                "small tensors={tensors} blocks={blocks} page_bytes={page} direction={dir:?} p50_us={:.1}",
                ms * 1e3
            );
        }
    }
}

/// The paged layouts, files, GPU pages ↔ GPU pages.
fn sweep(a: &Args) {
    let f = Fabric::new(FabricConfig::default()).unwrap();
    let caps = f.capabilities().cuda.expect("CUDA is not available");
    let drv = kc::Driver::load(None).unwrap();
    let dev = kc::Device::open(&drv, a.device).unwrap();
    let maxb = *a.blocks.iter().max().unwrap();
    let (tensors, page) = (a.tensors, a.page);
    let slot_bytes = tensors * page;
    // Device KV: one allocation per tensor, block b at b * page.
    let kv_bufs: Vec<kc::DeviceBuffer> = (0..tensors)
        .map(|_| dev.alloc(maxb * page).unwrap())
        .collect();
    let kv: Vec<Region> = kv_bufs
        .iter()
        .map(|b| unsafe { f.register_device(a.device, b.ptr(), maxb * page, None) }.unwrap())
        .collect();
    let gpu_numa = caps.gpus[a.device as usize].numa;
    println!(
        "# GPU {} ({}, NUMA {:?}); {tensors} tensors x {page} B pages; p50 of {} runs",
        a.device, caps.gpus[a.device as usize].name, gpu_numa, a.samples
    );
    let host_opts = |lock: bool| HostOpts {
        numa: gpu_numa,
        lock,
        ..HostOpts::default()
    };
    let pool_pinned = f
        .alloc_host(a.pool_slots * slot_bytes, host_opts(true))
        .unwrap();
    let pool_plain = f
        .alloc_host(a.pool_slots * slot_bytes, host_opts(false))
        .unwrap();
    let layer_pinned = f
        .alloc_host(tensors * maxb * page, host_opts(true))
        .unwrap();
    let layer_plain = f
        .alloc_host(tensors * maxb * page, host_opts(false))
        .unwrap();
    for r in [&pool_pinned, &pool_plain, &layer_pinned, &layer_plain] {
        fill(r);
    }
    let blocks_of = |n: u64| -> Arc<[u32]> { (0..n as u32).collect::<Vec<_>>().into() };
    let pool_ops = |pool: &Region, n: u64, seed: u64, load: bool| -> Vec<Op> {
        let (s, b) = (slots(n, a.pool_slots, seed), blocks_of(n));
        let ts = (0..tensors)
            .map(|t| {
                let host = Loc::pages(pool, t * page, slot_bytes, page, s.clone());
                let gpu = Loc::pages(&kv[t as usize], 0, page, page, b.clone());
                if load {
                    Transfer::new(host, gpu)
                } else {
                    Transfer::new(gpu, host)
                }
            })
            .collect();
        vec![Op::moves(ts)]
    };
    let layer_ops = |host: &Region, n: u64, load: bool| -> Vec<Op> {
        let b = blocks_of(n);
        let ts = (0..tensors)
            .map(|t| {
                let h = Loc::span(host, t * maxb * page, n * page);
                let gpu = Loc::pages(&kv[t as usize], 0, page, page, b.clone());
                if load {
                    Transfer::new(h, gpu)
                } else {
                    Transfer::new(gpu, h)
                }
            })
            .collect();
        vec![Op::moves(ts)]
    };

    for load in [true, false] {
        let dir = if load { "host -> GPU" } else { "GPU -> host" };
        for &n in &a.blocks {
            let bytes = n * slot_bytes;
            let mb = bytes as f64 / 1e6;
            for (name, pool) in [("pool, plain", &pool_plain), ("pool, pinned", &pool_pinned)] {
                let (gbs, ms) = measure(a.samples, bytes, |i| {
                    wait_ok(&f, pool_ops(pool, n, i as u64, load))
                });
                println!(
                    "transfer direction={dir:?} host={name:?} blocks={n} mb={mb:.1} gb_per_s={gbs:.1} p50_ms={ms:.2}"
                );
            }
            for (name, host) in [
                ("layer, plain", &layer_plain),
                ("layer, pinned", &layer_pinned),
            ] {
                let (gbs, ms) =
                    measure(a.samples, bytes, |_| wait_ok(&f, layer_ops(host, n, load)));
                println!(
                    "transfer direction={dir:?} host={name:?} blocks={n} mb={mb:.1} gb_per_s={gbs:.1} p50_ms={ms:.2}"
                );
            }
        }
    }

    // Round trip through the pool, checked once at the largest size.
    {
        let n = maxb;
        wait_ok(&f, pool_ops(&pool_plain, n, 7, true));
        let back = f
            .alloc_host(a.pool_slots * slot_bytes, host_opts(false))
            .unwrap();
        wait_ok(&f, pool_ops(&back, n, 7, false));
        let s = slots(n, a.pool_slots, 7);
        let (src, dst) = unsafe {
            (
                std::slice::from_raw_parts(
                    pool_plain.host_ptr().unwrap(),
                    pool_plain.len() as usize,
                ),
                std::slice::from_raw_parts(back.host_ptr().unwrap(), back.len() as usize),
            )
        };
        for &slot in s.iter() {
            let r = slot as usize * slot_bytes as usize..(slot as usize + 1) * slot_bytes as usize;
            assert!(src[r.clone()] == dst[r], "verify: slot {slot} differs");
        }
        println!("\nverified: pool -> GPU -> pool round trip of {n} blocks");
    }

    if let Some(dir) = &a.dir {
        // Tensor-major file; each tensor's run is 4 KiB aligned, so block
        // counts must make whole 4 KiB multiples (n * page % 4096 == 0).
        let stride = (maxb * page).next_multiple_of(4096);
        let path = dir.join(format!("gpu-bench-{}.bin", std::process::id()));
        let file = f
            .open_file(&path, tensors * stride, FileOpts::default())
            .unwrap();
        let staging = f.alloc_host(tensors * stride, host_opts(true)).unwrap();
        fill(&staging);
        wait_ok(
            &f,
            vec![Op::moves(vec![Transfer::new(
                Loc::span(&staging, 0, tensors * stride),
                Loc::span(&file, 0, tensors * stride),
            )])],
        );
        for &n in a
            .blocks
            .iter()
            .filter(|&&n| (n * page).is_multiple_of(4096))
        {
            let bytes = n * slot_bytes;
            for load in [true, false] {
                let ops = || -> Vec<Op> {
                    let b = blocks_of(n);
                    let ts = (0..tensors)
                        .map(|t| {
                            let fl = Loc::span(&file, t * stride, n * page);
                            let gpu = Loc::pages(&kv[t as usize], 0, page, page, b.clone());
                            if load {
                                Transfer::new(fl, gpu)
                            } else {
                                Transfer::new(gpu, fl)
                            }
                        })
                        .collect();
                    vec![Op::moves(ts)]
                };
                let (gbs, ms) = measure(a.samples.min(10), bytes, |_| wait_ok(&f, ops()));
                let d = if load { "file -> GPU" } else { "GPU -> file" };
                println!(
                    "file direction={d:?} blocks={n} mb={:.1} gb_per_s={gbs:.2} p50_ms={ms:.2}",
                    bytes as f64 / 1e6
                );
            }
        }
        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    // GPU pages -> GPU pages: same GPU, and to a peer GPU.
    let mut targets = vec![(a.device, kv.clone())];
    let mut peer_bufs = Vec::new();
    if let Some(p) = a.peer {
        let pd = kc::Device::open(&drv, p).unwrap();
        peer_bufs = (0..tensors)
            .map(|_| pd.alloc(maxb * page).unwrap())
            .collect::<Vec<_>>();
        let regions = peer_bufs
            .iter()
            .map(|b| unsafe { f.register_device(p, b.ptr(), maxb * page, None) }.unwrap())
            .collect();
        targets.push((p, regions));
    }
    let local_bufs: Vec<kc::DeviceBuffer> = (0..tensors)
        .map(|_| dev.alloc(maxb * page).unwrap())
        .collect();
    targets[0].1 = local_bufs
        .iter()
        .map(|b| unsafe { f.register_device(a.device, b.ptr(), maxb * page, None) }.unwrap())
        .collect();
    for (g, dst) in &targets {
        for &n in &a.blocks {
            let bytes = n * slot_bytes;
            let src_blocks = slots(n, maxb, 3);
            let ops = || -> Vec<Op> {
                let b = blocks_of(n);
                let ts = (0..tensors)
                    .map(|t| {
                        Transfer::new(
                            Loc::pages(&kv[t as usize], 0, page, page, src_blocks.clone()),
                            Loc::pages(&dst[t as usize], 0, page, page, b.clone()),
                        )
                    })
                    .collect();
                vec![Op::moves(ts)]
            };
            let (gbs, ms) = measure(a.samples, bytes, |_| wait_ok(&f, ops()));
            println!(
                "device src_gpu={} dst_gpu={g} blocks={n} mb={:.1} gb_per_s={gbs:.1} p50_ms={ms:.2}",
                a.device,
                bytes as f64 / 1e6
            );
        }
    }
    drop(targets);
    drop(peer_bufs);
    let m: Vec<String> = f
        .metrics()
        .into_iter()
        .filter(|(k, _)| k.starts_with("cuda."))
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    println!("\nmetrics: {}", m.join(" "));
}
