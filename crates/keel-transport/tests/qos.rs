//! Background bandwidth limits (`QosConfig`), path estimates and the
//! per-path metrics, on host copies and O_DIRECT files.
//!
//! The rates are measured with wall clocks, so the tests run one at a time
//! and allow for a loaded machine: limits are well below what the machine
//! sustains, and estimates are compared with the test's own measurement of
//! the same transfers.

mod common;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::*;
use keel_transport::*;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

const MB: f64 = 1e6;

fn fabric_with(prefix: &str, qos: QosConfig) -> Arc<Fabric> {
    let mut cfg = config(&format!("{prefix}-{}", std::process::id()));
    cfg.threads = ThreadConfig::default();
    cfg.staging = StagingConfig {
        host_bytes_per_numa: 64 << 20,
        device_bytes_per_gpu: 0,
        chunk_bytes: 8 << 20,
    };
    cfg.io = Some(IoConfig::default());
    cfg.qos = qos;
    Fabric::new(cfg).unwrap()
}

fn metrics(f: &Fabric) -> HashMap<String, f64> {
    f.metrics().into_iter().collect()
}

/// The first NUMA node, to keep a transfer's copies on one lane.
fn node(f: &Fabric) -> (Option<u16>, String) {
    let n = f.capabilities().numa.first().map(|n| n.node);
    (n, format!("numa{}", n.unwrap_or(0)))
}

fn host(f: &Fabric, len: u64, numa: Option<u16>) -> Region {
    let r = f
        .alloc_host(
            len,
            HostOpts {
                numa,
                ..HostOpts::default()
            },
        )
        .unwrap();
    Rng::new(len).fill(bytes(&r));
    r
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
    eprintln!("{what}: {:.1} MB/s (expected {:.1})", got / MB, want / MB);
    assert!(
        got >= want * lo && got <= want * hi,
        "{what}: {:.1} MB/s, expected {:.1} MB/s",
        got / MB,
        want / MB
    );
}

/// A rate limiter constrains throughput but does not guarantee its resource's capacity.
fn within_limit(what: &str, got: f64, limit: f64, burst_margin: f64) {
    eprintln!("{what}: {:.1} MB/s (limit {:.1})", got / MB, limit / MB);
    assert!(
        got <= limit * burst_margin,
        "{what}: {:.1} MB/s exceeded the {:.1} MB/s limit",
        got / MB,
        limit / MB
    );
}

#[test]
fn background_copies_keep_to_their_limit() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let rate = 1e9;
    let f = fabric_with(
        "qos-copy",
        QosConfig {
            copy: Some(rate as u64),
            ..QosConfig::default()
        },
    );
    let (numa, lane) = node(&f);
    let len: u64 = 512 << 20;
    let (a, b) = (host(&f, len, numa), host(&f, len, numa));
    let batch = || single(Loc::span(&a, 0, len), Loc::span(&b, 0, len));
    let bg = timed(&f, batch(), Priority::Background);
    within(
        "background copy",
        len as f64 / bg.as_secs_f64(),
        rate,
        0.85,
        1.08,
    );
    assert!(bytes(&b) == bytes(&a));
    let normal = timed(&f, batch(), Priority::Normal);
    eprintln!(
        "normal copy: {:.1} MB/s",
        len as f64 / normal.as_secs_f64() / MB
    );
    assert!(
        normal * 2 < bg,
        "normal work was limited: {normal:?} against {bg:?}"
    );
    let m = metrics(&f);
    assert_eq!(m["path.host_copy.background.bytes"], len as f64);
    assert_eq!(m["path.host_copy.normal.bytes"], len as f64);
    assert_eq!(m["path.host_copy.background.failed"], 0.0);
    assert!(m["path.host_copy.background.steps"] > 1.0);
    assert!(m[&format!("qos.copy.{lane}.throttled_bytes")] > 0.0);
    assert!(
        m[&format!("qos.copy.{lane}.wait_seconds")] > bg.as_secs_f64() / 2.0,
        "{m:?}"
    );
    assert!(m[&format!("resource.host_copy.{lane}.busy_seconds")] > 0.0);
}

#[test]
fn background_file_io_keeps_to_its_limit() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let rate = 400e6;
    let f = fabric_with(
        "qos-file",
        QosConfig {
            file: Some(rate as u64),
            ..QosConfig::default()
        },
    );
    let dir = TempDir::new();
    let len: u64 = 256 << 20;
    let file = open_file(&f, &dir.file("q.bin"), len);
    let a = host(&f, len, None);
    let b = f.alloc_host(len, HostOpts::default()).unwrap();
    let w = timed(
        &f,
        single(Loc::span(&a, 0, len), Loc::span(&file, 0, len)),
        Priority::Background,
    );
    within_limit(
        "background file write",
        len as f64 / w.as_secs_f64(),
        rate,
        1.08,
    );
    let r = timed(
        &f,
        single(Loc::span(&file, 0, len), Loc::span(&b, 0, len)),
        Priority::Background,
    );
    within_limit(
        "background file read",
        len as f64 / r.as_secs_f64(),
        rate,
        1.08,
    );
    assert!(bytes(&b) == bytes(&a));
    let normal = timed(
        &f,
        single(Loc::span(&file, 0, len), Loc::span(&b, 0, len)),
        Priority::Normal,
    );
    eprintln!(
        "normal file read: {:.1} MB/s",
        len as f64 / normal.as_secs_f64() / MB
    );
    let m = metrics(&f);
    let throttled: f64 = m
        .iter()
        .filter(|(k, _)| k.starts_with("qos.file.") && k.ends_with(".throttled_bytes"))
        .map(|(_, v)| v)
        .sum();
    assert!(throttled > 0.0, "{m:?}");
    assert_eq!(m["path.file_write.background.bytes"], len as f64);
    assert_eq!(m["path.file_read.background.bytes"], len as f64);
    assert_eq!(m["path.file_read.normal.bytes"], len as f64);
}

/// A limited resource serves urgent work while its background work waits
/// for allowance.
#[test]
fn urgent_work_passes_held_background_work() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let f = fabric_with(
        "qos-pass",
        QosConfig {
            copy: Some(100_000_000),
            file: Some(100_000_000),
            ..QosConfig::default()
        },
    );
    let (numa, _) = node(&f);
    let dir = TempDir::new();
    let len: u64 = 64 << 20;
    let (a, b) = (host(&f, len, numa), host(&f, len, numa));
    let file = open_file(&f, &dir.file("p.bin"), len + (1 << 20));
    let small = host(&f, 1 << 20, numa);
    for (bg_dst, small_src, small_dst) in [
        (
            Loc::span(&b, 0, len),
            Loc::span(&small, 0, 4096),
            Loc::span(&small, 8192, 4096),
        ),
        (
            Loc::span(&file, 0, len),
            Loc::span(&small, 0, 4096),
            Loc::span(&file, len, 4096),
        ),
    ] {
        let bg = f.submit(
            single(Loc::span(&a, 0, len), bg_dst),
            SubmitOpts {
                priority: Priority::Background,
                ..SubmitOpts::default()
            },
        );
        std::thread::sleep(Duration::from_millis(50));
        for priority in [Priority::Expedited, Priority::Normal] {
            let t = timed(&f, single(small_src.clone(), small_dst.clone()), priority);
            eprintln!("{priority:?} 4 KiB beside held background work: {t:?}");
            assert!(t < Duration::from_millis(100), "{priority:?} waited {t:?}");
        }
        assert!(
            bg.try_get().is_none(),
            "the background transfer should still be held back"
        );
        assert_ok(&bg.wait());
    }
}

fn estimate(f: &Fabric, path: PathKind, resource: Option<&str>) -> PathEstimate {
    let all = f.path_estimates();
    all.iter()
        .find(|e| e.path == path && resource.is_none_or(|r| e.resource == r))
        .cloned()
        .unwrap_or_else(|| panic!("no estimate for {path:?} {resource:?} in {all:?}"))
}

#[test]
fn estimates_follow_measured_transfers() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let f = fabric_with("qos-est", QosConfig::default());
    assert!(f.path_estimates().is_empty());
    let (numa, lane) = node(&f);
    let len: u64 = 512 << 20;
    let (a, b) = (host(&f, len, numa), host(&f, len, numa));
    let mut rates = Vec::new();
    for _ in 0..4 {
        let t = timed(
            &f,
            single(Loc::span(&a, 0, len), Loc::span(&b, 0, len)),
            Priority::Normal,
        );
        rates.push(len as f64 / t.as_secs_f64());
    }
    // The estimator observes every transfer, so compare it with the full sample series.
    let measured = rates.iter().sum::<f64>() / rates.len() as f64;
    let e = estimate(&f, PathKind::HostCopy, Some(&lane));
    within(
        "host copy estimate",
        e.bandwidth.unwrap(),
        measured,
        0.75,
        1.35,
    );
    assert!(e.bandwidth_samples >= 4);

    // Small copies: the estimated latency is the running time of one, below
    // the round trip a caller sees.
    let mut rtt = Duration::ZERO;
    for i in 0..200 {
        rtt += timed(
            &f,
            single(Loc::span(&a, i * 4096, 4096), Loc::span(&b, i * 4096, 4096)),
            Priority::Expedited,
        );
    }
    let rtt = rtt / 200;
    let e = estimate(&f, PathKind::HostCopy, Some(&lane));
    let lat = e.latency.unwrap();
    eprintln!("host copy latency estimate {lat:?}, round trip {rtt:?}");
    assert!(
        e.latency_samples >= 200 && lat > Duration::ZERO && lat < rtt,
        "{e:?}"
    );

    let dir = TempDir::new();
    let flen: u64 = 256 << 20;
    let file = open_file(&f, &dir.file("e.bin"), flen);
    // One 8 MiB chunk per sample gives an independently observable busy
    // interval. Compare the EMA with those intervals, including stalls.
    for (path, src, dst) in [
        (PathKind::FileWrite, &a, &file),
        (PathKind::FileRead, &file, &b),
    ] {
        let batch = |n| single(Loc::span(src, 0, n), Loc::span(dst, 0, n));
        let busy = |e: &PathEstimate| {
            metrics(&f)[&format!("resource.{}.{}.busy_seconds", path.name(), e.resource)]
        };
        let chunk = 8 << 20;
        let (mut previous, mut expected) = (0.0, 0.0);
        for i in 1..=8 {
            let elapsed = timed(&f, batch(chunk), Priority::Normal).as_secs_f64();
            let e = estimate(&f, path, None);
            let total = busy(&e);
            let dt = total - previous;
            assert!(dt > 0.0 && dt <= elapsed + 1e-9);
            assert_eq!(e.bandwidth_samples, i);
            let weight = (dt / 0.040).clamp(0.1, 0.5).max(1.0 / i as f64);
            expected += weight * (chunk as f64 / dt - expected);
            within(path.name(), e.bandwidth.unwrap(), expected, 0.999, 1.001);
            previous = total;
        }

        // Parallel rings on a shared filesystem can change speed within a
        // transfer. Compare aggregate rates over exactly the same three runs.
        let mut elapsed = 0.0;
        for _ in 0..3 {
            elapsed += timed(&f, batch(flen), Priority::Normal).as_secs_f64();
        }
        let e = estimate(&f, path, None);
        assert!(e.bandwidth_samples > 8 && e.bandwidth.is_some_and(|v| v.is_finite() && v > 0.0));
        let total = (3 * flen) as f64;
        let transferred =
            metrics(&f)[&format!("path.{}.normal.bytes", path.name())] - (8 * chunk) as f64;
        assert_eq!(transferred, total);
        within(
            path.name(),
            transferred / (busy(&e) - previous),
            total / elapsed,
            0.75,
            1.35,
        );
    }
    assert_eq!(&bytes(&a)[..flen as usize], &bytes(&b)[..flen as usize]);
    let m = metrics(&f);
    assert!(m["path.host_copy.expedited.queue_seconds"] > 0.0);
    assert_eq!(m["path.host_copy.expedited.steps"], 200.0);
    assert!(m[&format!("resource.host_copy.{lane}.utilization")] > 0.0);
}

#[test]
fn cancelled_and_expired_transfers_leave_a_throttled_queue() {
    let mut cfg = config("qos-expire");
    cfg.qos.copy = Some(CHUNK / 3);
    let f = Fabric::new(cfg).unwrap();
    let (numa, _) = node(&f);
    let a = host(&f, CHUNK, numa);
    let b = host(&f, 4 * CHUNK, numa);
    let submit = |i, deadline| {
        let batch = single(Loc::span(&a, 0, CHUNK), Loc::span(&b, i * CHUNK, CHUNK));
        f.submit(
            batch,
            SubmitOpts {
                priority: Priority::Background,
                deadline,
                ..Default::default()
            },
        )
    };
    assert_ok(&submit(0, None).wait());
    let held = submit(1, None);
    let cancelled = submit(2, None);
    let expired = submit(3, Some(Instant::now() + Duration::from_millis(50)));
    cancelled.cancel();
    let a = cancelled.wait_timeout(Duration::from_secs(1));
    let b = expired.wait_timeout(Duration::from_secs(1));
    assert!(held.try_get().is_none());
    held.cancel();
    assert_eq!(held.wait().status, Status::Cancelled);
    assert_eq!(a.unwrap().status, Status::Cancelled);
    assert_eq!(b.unwrap().status, Status::TimedOut);
}
