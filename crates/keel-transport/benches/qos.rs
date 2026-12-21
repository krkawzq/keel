//! Scheduling under load: latency of small `Expedited` transfers beside
//! background traffic (unlimited and limited by `QosConfig`), and the cost
//! and benefit of `ThreadConfig::spin`.
//!
//! cargo bench -p keel-transport --bench qos -- --samples 2000

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use keel_transport::*;

/// Expedited latency under background traffic and the CPU cost of spinning.
#[derive(clap::Parser)]
struct Args {
    /// Include file I/O in this O_DIRECT directory.
    #[arg(long)]
    dir: Option<PathBuf>,
    /// Include host-to-device traffic on this GPU.
    #[cfg_attr(feature = "cuda", arg(long))]
    #[cfg_attr(not(feature = "cuda"), arg(skip))]
    gpu: Option<u32>,
    #[arg(long, alias="reps", default_value_t=2000, value_parser=keel_bench::count)]
    samples: usize,
}

fn fabric(threads: ThreadConfig, qos: QosConfig, gpu: bool) -> Arc<Fabric> {
    static N: AtomicU64 = AtomicU64::new(0);
    Fabric::new(FabricConfig {
        name: format!(
            "qos-bench-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ),
        threads,
        qos,
        cuda: gpu.then(CudaConfig::default),
        ..FabricConfig::default()
    })
    .unwrap()
}

fn one(src: Loc, dst: Loc) -> Batch {
    Batch::new(vec![Op::moves(vec![Transfer::new(src, dst)])])
}

/// CPU time used so far by the fabric's threads (`keel-*`).
fn fabric_cpu() -> Duration {
    let mut total = Duration::ZERO;
    for e in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
        let p = e.path();
        if !std::fs::read_to_string(p.join("comm"))
            .unwrap_or_default()
            .starts_with("keel-")
        {
            continue;
        }
        if let Some(ns) = std::fs::read_to_string(p.join("schedstat"))
            .ok()
            .and_then(|s| s.split_whitespace().next()?.parse::<u64>().ok())
        {
            total += Duration::from_nanos(ns);
        }
    }
    total
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

/// Waits `gap` the way a caller between requests would: busy below 200 µs,
/// asleep above.
fn pause(gap: Duration) {
    if gap.is_zero() {
        return;
    }
    if gap < Duration::from_micros(200) {
        let until = Instant::now() + gap;
        while Instant::now() < until {
            std::hint::spin_loop();
        }
    } else {
        std::thread::sleep(gap);
    }
}

/// Round trips of `reps` sequential expedited batches.
fn latency(
    f: &Fabric,
    reps: usize,
    gap: Duration,
    batch: impl Fn(usize) -> Batch,
) -> keel_bench::Latency {
    let mut t: Vec<Duration> = Vec::with_capacity(reps);
    for i in 0..reps {
        pause(gap);
        let t0 = Instant::now();
        let c = f
            .submit(
                batch(i),
                SubmitOpts {
                    priority: Priority::Expedited,
                    ..SubmitOpts::default()
                },
            )
            .wait();
        t.push(t0.elapsed());
        assert!(c.is_ok(), "{c:?}");
    }
    t.sort_unstable();
    keel_bench::Latency::from_sorted("us", &t, us)
}

/// Keeps `depth` background batches in flight until dropped; reports the
/// bytes per second they moved.
struct Load {
    stop: Arc<AtomicBool>,
    bytes: Arc<AtomicU64>,
    settled: u64,
    t0: Instant,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Load {
    fn start(
        f: &Arc<Fabric>,
        depth: usize,
        len: u64,
        batch: impl Fn() -> Batch + Send + Sync + 'static,
    ) -> Load {
        let (stop, bytes) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU64::new(0)),
        );
        let batch = Arc::new(batch);
        let threads = (0..depth)
            .map(|_| {
                let (f, stop, bytes, batch) =
                    (f.clone(), stop.clone(), bytes.clone(), batch.clone());
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        let c = f
                            .submit(
                                batch(),
                                SubmitOpts {
                                    priority: Priority::Background,
                                    ..SubmitOpts::default()
                                },
                            )
                            .wait();
                        assert!(c.is_ok(), "{c:?}");
                        bytes.fetch_add(len, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(200));
        let settled = bytes.load(Ordering::Relaxed);
        Load {
            stop,
            bytes,
            settled,
            t0: Instant::now(),
            threads,
        }
    }

    /// Stops the load; GB/s it moved since it settled.
    fn stop(self) -> f64 {
        let moved = self.bytes.load(Ordering::Relaxed) - self.settled;
        let rate = moved as f64 / self.t0.elapsed().as_secs_f64() / 1e9;
        self.stop.store(true, Ordering::Relaxed);
        for t in self.threads {
            t.join().unwrap();
        }
        rate
    }
}

/// One scenario: expedited round trips with no load, unlimited background
/// load, and background load limited to `limit`.
fn under_load(
    title: &str,
    per: &str,
    reps: usize,
    limit: u64,
    qos: impl Fn(u64) -> QosConfig,
    gpu: bool,
    setup: impl Fn(
        &Arc<Fabric>,
    ) -> (
        Box<dyn Fn(usize) -> Batch>,
        u64,
        Box<dyn Fn() -> Batch + Send + Sync>,
    ),
) {
    for (label, q) in [
        ("none", None),
        ("unlimited", Some(QosConfig::default())),
        ("limited", Some(qos(limit))),
    ] {
        let f = fabric(ThreadConfig::default(), q.clone().unwrap_or_default(), gpu);
        let (probe, len, load) = setup(&f);
        let _ = latency(&f, (reps / 10).max(1), Duration::ZERO, &probe);
        let bg = q.map(|_| Load::start(&f, 4, len, load));
        let s = latency(&f, reps, Duration::from_micros(100), &probe);
        let rate = bg.map_or(0.0, Load::stop);
        let label = if label == "limited" {
            format!("limited to {:.1} GB/s {per}", limit as f64 / 1e9)
        } else {
            label.to_string()
        };
        println!(
            "expedited scenario={title:?} background={label:?} background_gb_per_s={rate:.2} {s}"
        );
    }
    println!();
}

fn main() {
    let a: Args = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    let reps = a.samples;
    let big: u64 = 256 << 20;

    under_load(
        "Expedited 4 KiB host copy beside background host copies (4 × 256 MiB in flight)",
        "per NUMA lane",
        reps,
        4 << 30,
        |l| QosConfig {
            copy: Some(l),
            ..QosConfig::default()
        },
        false,
        |f| {
            let small = f.alloc_host(8 << 20, HostOpts::default()).unwrap();
            let (src, dst) = (
                f.alloc_host(big, HostOpts::default()).unwrap(),
                f.alloc_host(big, HostOpts::default()).unwrap(),
            );
            let probe = Box::new(move |i: usize| {
                let o = (i as u64 % 512) * 4096;
                one(
                    Loc::span(&small, o, 4096),
                    Loc::span(&small, (4 << 20) + o, 4096),
                )
            });
            (
                probe,
                big,
                Box::new(move || one(Loc::span(&src, 0, big), Loc::span(&dst, 0, big))),
            )
        },
    );

    if let Some(dir) = &a.dir {
        let dir = dir.clone();
        under_load(
            "Expedited 4 KiB file read beside background file writes (4 × 256 MiB in flight)",
            "per device",
            reps,
            1 << 30,
            |l| QosConfig {
                file: Some(l),
                ..QosConfig::default()
            },
            false,
            move |f| {
                let path = dir.join(format!("qos-bench-{}.bin", std::process::id()));
                let file = f.open_file(&path, 2 * big, FileOpts::default()).unwrap();
                let _ = std::fs::remove_file(&path);
                let small = f.alloc_host(8 << 20, HostOpts::default()).unwrap();
                let src = f.alloc_host(big, HostOpts::default()).unwrap();
                let fc = file.clone();
                let probe = Box::new(move |i: usize| {
                    let o = (i as u64 % 512) * 4096;
                    one(Loc::span(&fc, big + o, 4096), Loc::span(&small, o, 4096))
                });
                (
                    probe,
                    big,
                    Box::new(move || one(Loc::span(&src, 0, big), Loc::span(&file, 0, big))),
                )
            },
        );
    }

    #[cfg(feature = "cuda")]
    if let Some(g) = a.gpu {
        under_load(
            "Expedited 4 KiB H2D beside background H2D (4 × 256 MiB in flight)",
            "per direction",
            reps,
            8 << 30,
            |l| QosConfig {
                gpu: Some(l),
                ..QosConfig::default()
            },
            true,
            move |f| {
                let d = keel_cuda::Driver::load(None).unwrap();
                let dev = keel_cuda::Device::open(&d, g).unwrap();
                let buf = Arc::new(dev.alloc(2 * big).unwrap());
                // SAFETY: `buf` is kept alive by the closures below, which the
                // fabric's batches outlive only while they run.
                let region =
                    unsafe { f.register_device(g, buf.ptr(), 2 * big, Some(buf.clone())) }.unwrap();
                let small = f.alloc_host(8 << 20, HostOpts::default()).unwrap();
                let src = f.alloc_host(big, HostOpts::default()).unwrap();
                let r = region.clone();
                let probe = Box::new(move |i: usize| {
                    let o = (i as u64 % 512) * 4096;
                    one(Loc::span(&small, o, 4096), Loc::span(&r, big + o, 4096))
                });
                (
                    probe,
                    big,
                    Box::new(move || one(Loc::span(&src, 0, big), Loc::span(&region, 0, big))),
                )
            },
        );
    }

    let spins = [0u64, 10, 50, 200];
    let gaps = [
        Duration::ZERO,
        Duration::from_micros(30),
        Duration::from_micros(150),
        Duration::from_millis(2),
    ];
    for spin in spins {
        let f = fabric(
            ThreadConfig {
                spin: Duration::from_micros(spin),
                ..ThreadConfig::default()
            },
            QosConfig::default(),
            a.gpu.is_some(),
        );
        let small = f.alloc_host(8 << 20, HostOpts::default()).unwrap();
        let host = |i: usize| {
            let o = (i as u64 % 512) * 4096;
            one(
                Loc::span(&small, o, 4096),
                Loc::span(&small, (4 << 20) + o, 4096),
            )
        };
        let measure_gaps = |path: &str, batch: &dyn Fn(usize) -> Batch| {
            for gap in gaps {
                let n = if gap >= Duration::from_millis(1) {
                    (reps / 4).max(1)
                } else {
                    reps
                };
                let _ = latency(&f, 50, gap, batch);
                let c0 = fabric_cpu();
                let stats = latency(&f, n, gap, batch);
                let cpu = fabric_cpu().saturating_sub(c0);
                println!(
                    "spin path={path} spin_us={spin} gap_us={} {stats} cpu_us_per_request={:.1}",
                    gap.as_micros(),
                    us(cpu) / n as f64
                );
            }
        };
        measure_gaps("host", &host);
        #[cfg(feature = "cuda")]
        if let Some(g) = a.gpu {
            let d = keel_cuda::Driver::load(None).unwrap();
            let dev = keel_cuda::Device::open(&d, g).unwrap();
            let buf = Arc::new(dev.alloc(4 << 20).unwrap());
            // SAFETY: the region holds `buf`.
            let region =
                unsafe { f.register_device(g, buf.ptr(), 4 << 20, Some(buf.clone())) }.unwrap();
            let h2d = |i: usize| {
                let o = (i as u64 % 512) * 4096;
                one(Loc::span(&small, o, 4096), Loc::span(&region, o, 4096))
            };
            measure_gaps("h2d", &h2d);
        }
    }
}
