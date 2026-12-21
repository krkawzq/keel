//! Background limits and path estimates of the GPU pipelines: H2D and D2H
//! on the first visible GPU, P2P with a second.
//!
//! Skipped without a driver, a GPU or the kernels, unless
//! `KEEL_CUDA_REQUIRE_GPU` is set. Timed: run with `--test-threads=1`.
#![cfg(feature = "cuda")]

mod common;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::*;
use keel_cuda as kc;
use keel_transport::*;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn driver(n: u32) -> Option<Arc<kc::Driver>> {
    let d = match kc::Driver::load(None) {
        Ok(d) if d.device_count().unwrap_or(0) >= n && kc::kernel_build().available() => d,
        _ if std::env::var_os("KEEL_CUDA_REQUIRE_GPU").is_some() && n == 1 => {
            panic!("GPU required")
        }
        _ => {
            eprintln!("skipping: fewer than {n} usable GPUs");
            return None;
        }
    };
    Some(d)
}

fn fabric_with(prefix: &str, qos: QosConfig) -> Arc<Fabric> {
    let mut cfg = config(&format!("{prefix}-{}", std::process::id()));
    cfg.threads = ThreadConfig::default();
    cfg.staging = StagingConfig {
        host_bytes_per_numa: 64 << 20,
        device_bytes_per_gpu: 64 << 20,
        chunk_bytes: 8 << 20,
    };
    cfg.qos = qos;
    let f = Fabric::new(cfg).unwrap();
    assert!(f.capabilities().cuda.is_some());
    f
}

/// `len` bytes of GPU `ordinal` as a region holding its memory.
fn device(f: &Fabric, d: &Arc<kc::Driver>, ordinal: u32, len: u64) -> Region {
    let dev = kc::Device::open(d, ordinal).unwrap();
    let buf = Arc::new(dev.alloc(len).unwrap());
    // SAFETY: the region holds `buf`.
    unsafe { f.register_device(ordinal, buf.ptr(), len, Some(buf.clone())) }.unwrap()
}

fn timed(f: &Fabric, batch: Batch, priority: Priority) -> Duration {
    let t0 = Instant::now();
    let c = f
        .submit(
            batch,
            SubmitOpts {
                priority,
                ..SubmitOpts::default()
            },
        )
        .wait();
    assert_ok(&c);
    t0.elapsed()
}

fn within(what: &str, got: f64, want: f64, lo: f64, hi: f64) {
    eprintln!("{what}: {:.2} GB/s (expected {:.2})", got / 1e9, want / 1e9);
    assert!(
        got >= want * lo && got <= want * hi,
        "{what}: {:.2} GB/s, expected {:.2}",
        got / 1e9,
        want / 1e9
    );
}

fn estimate(f: &Fabric, path: PathKind, resource: &str) -> PathEstimate {
    let all = f.path_estimates();
    all.iter()
        .find(|e| e.path == path && e.resource == resource)
        .cloned()
        .unwrap_or_else(|| panic!("no {path:?} {resource} in {all:?}"))
}

#[test]
fn background_gpu_copies_keep_to_their_limit() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(d) = driver(1) else { return };
    let rate = 2e9;
    let f = fabric_with(
        "qg-lim",
        QosConfig {
            gpu: Some(rate as u64),
            ..QosConfig::default()
        },
    );
    let len: u64 = 1 << 30;
    let gpu = device(&f, &d, 0, len);
    let host = f.alloc_host(len, HostOpts::default()).unwrap();
    Rng::new(7).fill(bytes(&host));
    let back = f.alloc_host(len, HostOpts::default()).unwrap();
    let h2d = || single(Loc::span(&host, 0, len), Loc::span(&gpu, 0, len));
    let d2h = || single(Loc::span(&gpu, 0, len), Loc::span(&back, 0, len));
    // Warm the pipelines.
    timed(&f, h2d(), Priority::Normal);
    let t = timed(&f, h2d(), Priority::Background);
    within(
        "background H2D",
        len as f64 / t.as_secs_f64(),
        rate,
        0.85,
        1.08,
    );
    let t = timed(&f, d2h(), Priority::Background);
    within(
        "background D2H",
        len as f64 / t.as_secs_f64(),
        rate,
        0.85,
        1.08,
    );
    assert!(bytes(&back) == bytes(&host));
    let n = timed(&f, h2d(), Priority::Normal);
    eprintln!("normal H2D: {:.2} GB/s", len as f64 / n.as_secs_f64() / 1e9);
    assert!(n * 2 < t, "normal work was limited");
    let m: std::collections::HashMap<String, f64> = f.metrics().into_iter().collect();
    assert!(
        m["qos.gpu.gpu0.in.throttled_bytes"] > 0.0 && m["qos.gpu.gpu0.out.throttled_bytes"] > 0.0,
        "{m:?}"
    );
    assert_eq!(m["path.h2d.background.bytes"], len as f64);
    assert_eq!(m["path.d2h.background.bytes"], len as f64);
}

#[test]
fn gpu_estimates_follow_measured_transfers() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(d) = driver(1) else { return };
    let f = fabric_with("qg-est", QosConfig::default());
    let len: u64 = 1 << 30;
    let gpu = device(&f, &d, 0, len);
    let host = f.alloc_host(len, HostOpts::default()).unwrap();
    let mean = |v: &[f64]| v[1..].iter().sum::<f64>() / (v.len() - 1) as f64;
    let (mut h2d, mut d2h) = (Vec::new(), Vec::new());
    for _ in 0..4 {
        h2d.push(
            len as f64
                / timed(
                    &f,
                    single(Loc::span(&host, 0, len), Loc::span(&gpu, 0, len)),
                    Priority::Normal,
                )
                .as_secs_f64(),
        );
        d2h.push(
            len as f64
                / timed(
                    &f,
                    single(Loc::span(&gpu, 0, len), Loc::span(&host, 0, len)),
                    Priority::Normal,
                )
                .as_secs_f64(),
        );
    }
    within(
        "H2D estimate",
        estimate(&f, PathKind::H2D, "gpu0").bandwidth.unwrap(),
        mean(&h2d),
        0.8,
        1.25,
    );
    within(
        "D2H estimate",
        estimate(&f, PathKind::D2H, "gpu0").bandwidth.unwrap(),
        mean(&d2h),
        0.8,
        1.25,
    );
    let mut rtt = Duration::ZERO;
    for i in 0..200 {
        rtt += timed(
            &f,
            single(
                Loc::span(&host, i * 4096, 4096),
                Loc::span(&gpu, i * 4096, 4096),
            ),
            Priority::Expedited,
        );
    }
    let e = estimate(&f, PathKind::H2D, "gpu0");
    eprintln!(
        "4 KiB H2D: latency estimate {:?}, round trip {:?}",
        e.latency,
        rtt / 200
    );
    assert!(e.latency.unwrap() < rtt / 200);
    if driver(2).is_none() {
        return;
    }
    let other = device(&f, &d, 1, len);
    let mut p2p = Vec::new();
    // Each 1 GiB copy takes a few milliseconds over NVLink: take more.
    for _ in 0..12 {
        p2p.push(
            len as f64
                / timed(
                    &f,
                    single(Loc::span(&gpu, 0, len), Loc::span(&other, 0, len)),
                    Priority::Normal,
                )
                .as_secs_f64(),
        );
    }
    let e = f
        .path_estimates()
        .into_iter()
        .find(|e| e.path == PathKind::P2P)
        .expect("a P2P estimate");
    eprintln!("P2P resource {}", e.resource);
    within("P2P estimate", e.bandwidth.unwrap(), mean(&p2p), 0.8, 1.25);
}
