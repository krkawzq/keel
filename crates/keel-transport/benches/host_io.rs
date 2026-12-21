//! Bandwidth and latency of host copies and O_DIRECT file I/O.
//!
//! cargo bench -p keel-transport --bench host_io -- --dir <O_DIRECT dir> --gib 4 --samples 3

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_transport::*;

/// Host copy bandwidth and latency, optionally including direct file I/O.
#[derive(clap::Parser)]
struct Args {
    /// Directory on a filesystem supporting O_DIRECT.
    #[arg(long)]
    dir: Option<PathBuf>,
    /// File size in GiB.
    #[arg(long, default_value_t=4, value_parser=clap::value_parser!(u64).range(1..=(u64::MAX >> 30)))]
    gib: u64,
    /// Report the best bandwidth among these trials.
    #[arg(long, alias="reps", default_value_t=3, value_parser=keel_bench::count)]
    samples: usize,
}

fn fabric(threads: usize) -> Arc<Fabric> {
    Fabric::new(FabricConfig {
        cuda: None,
        threads: ThreadConfig {
            copy_threads_per_numa: threads,
            ..ThreadConfig::default()
        },
        ..FabricConfig::default()
    })
    .unwrap()
}

/// Best of `reps` runs of one batch: (GB/s, seconds).
fn measure(f: &Fabric, reps: usize, bytes: u64, batch: impl Fn() -> Batch) -> (f64, f64) {
    let mut best = Duration::MAX;
    for _ in 0..reps {
        let t0 = Instant::now();
        let c = f.submit(batch(), SubmitOpts::default()).wait();
        let dt = t0.elapsed();
        assert!(c.is_ok(), "{c:?}");
        best = best.min(dt);
    }
    (bytes as f64 / best.as_secs_f64() / 1e9, best.as_secs_f64())
}

fn one(src: Loc, dst: Loc) -> Batch {
    Batch::new(vec![Op::moves(vec![Transfer::new(src, dst)])])
}

fn fill(r: &Region) {
    // SAFETY: no batch is running on the region.
    let s = unsafe { std::slice::from_raw_parts_mut(r.host_ptr().unwrap(), r.len() as usize) };
    for (i, b) in s.iter_mut().enumerate() {
        *b = (i * 31 % 251) as u8;
    }
}

fn host_copies(a: &Args) {
    let len: u64 = 1 << 30;
    let probe = fabric(0);
    let nodes: Vec<Option<u16>> = match probe.capabilities().numa.as_slice() {
        [] => vec![None],
        n => n.iter().map(|n| Some(n.node)).collect(),
    };
    drop(probe);
    println!("host_config bytes={len} trials={}", a.samples);
    for threads in [1, 2, 4, 8, 16] {
        let f = fabric(threads);
        let regions: Vec<Region> = nodes
            .iter()
            .map(|&numa| {
                f.alloc_host(
                    2 * len,
                    HostOpts {
                        numa,
                        ..HostOpts::default()
                    },
                )
                .unwrap()
            })
            .collect();
        for (i, src) in regions.iter().enumerate() {
            fill(src);
            for (j, dst) in regions.iter().enumerate() {
                let dst_offset = if i == j { len } else { 0 };
                let (gbs, _) = measure(&f, a.samples, len, || {
                    one(Loc::span(src, 0, len), Loc::span(dst, dst_offset, len))
                });
                println!(
                    "host threads_per_numa={threads} src_numa={:?} dst_numa={:?} best_gb_per_s={gbs:.1}",
                    nodes[i], nodes[j]
                );
            }
        }
    }

    let f = fabric(0);
    let page: u64 = 16 << 10;
    let pages = (len / page) as u32;
    let src = f.alloc_host(len, HostOpts::default()).unwrap();
    let dst = f.alloc_host(len, HostOpts::default()).unwrap();
    fill(&src);
    // A fixed pseudo-random permutation of the pages.
    let perm: Arc<[u32]> = (0..pages)
        .map(|i| ((i as u64 * 2_654_435_761) % pages as u64) as u32)
        .collect::<Vec<_>>()
        .into();
    let (gbs, _) = measure(&f, a.samples, len, || {
        one(
            Loc::pages(&src, 0, page, page, perm.clone()),
            Loc::pages(&dst, 0, page, page, perm.clone()),
        )
    });
    println!("host_shuffled bytes={len} page_bytes={page} best_gb_per_s={gbs:.1}");

    // Many small transfers in one batch, and single small batches.
    let n = 4096u64;
    let small = 64 << 10;
    let (gbs, secs) = measure(&f, a.samples, n * small, || {
        Batch::new(vec![Op::moves(
            (0..n)
                .map(|i| {
                    Transfer::new(
                        Loc::span(&src, i * small, small),
                        Loc::span(&dst, i * small, small),
                    )
                })
                .collect(),
        )])
    });
    println!(
        "host_batch transfers={n} transfer_bytes={small} best_gb_per_s={gbs:.1} transfers_per_s={:.0}",
        n as f64 / secs
    );
    let mut lat: Vec<f64> = (0..2000)
        .map(|i| {
            let t0 = Instant::now();
            let c = f
                .submit(
                    one(
                        Loc::span(&src, i * 4096, 4096),
                        Loc::span(&dst, i * 4096, 4096),
                    ),
                    SubmitOpts::default(),
                )
                .wait();
            assert!(c.is_ok());
            t0.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    println!(
        "submit_wait bytes=4096 {}",
        keel_bench::Latency::measure("us", &mut lat)
    );
}

fn file_io(a: &Args, dir: &std::path::Path) {
    let len = a.gib << 30;
    println!(
        "file_config dir={:?} gib={} trials={}",
        dir.display(),
        a.gib,
        a.samples
    );
    for (rings, max_io) in [(1, 1 << 20), (4, 1 << 20), (4, 4 << 20), (8, 1 << 20)] {
        let f = Fabric::new(FabricConfig {
            cuda: None,
            io: Some(IoConfig {
                rings_per_device: rings,
                queue_depth: 64,
                max_io_bytes: max_io,
            }),
            ..FabricConfig::default()
        })
        .unwrap();
        let host = f.alloc_host(len + 4096, HostOpts::default()).unwrap();
        fill(&host);
        let path = dir.join(format!("bench-{}.bin", std::process::id()));
        let file = f.open_file(&path, len, FileOpts::default()).unwrap();
        let mib = max_io >> 20;
        for (direction, offset) in [("write", 0), ("read", 0), ("read", 1), ("write", 1)] {
            let (rate, _) = measure(&f, a.samples, len, || {
                let memory = Loc::span(&host, offset, len);
                let storage = Loc::span(&file, 0, len);
                if direction == "write" {
                    one(memory, storage)
                } else {
                    one(storage, memory)
                }
            });
            let path = if offset == 0 { "direct" } else { "staged" };
            println!(
                "file rings={rings} max_io_mib={mib} direction={direction} path={path} best_gb_per_s={rate:.2}"
            );
        }
        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}

fn main() {
    let a: Args = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    host_copies(&a);
    if let Some(dir) = &a.dir {
        file_io(&a, dir);
    }
}
