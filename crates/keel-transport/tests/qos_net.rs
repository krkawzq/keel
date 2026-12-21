//! Background limits and estimates of network rails, between two processes.
//!
//! Set KEEL_TEST_NICS to the physical ports and KEEL_REQUIRE_RDMA=1 to require them.

mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use keel_transport::*;

const CHILD_ENV: &str = "KEEL_QOS_NET_CHILD";
const LEN: u64 = 1 << 30;

fn net_fabric(prefix: &str, qos: QosConfig) -> Option<Arc<Fabric>> {
    let nics = std::env::var("KEEL_TEST_NICS")
        .unwrap_or_else(|_| "auto".into())
        .split(',')
        .map(String::from)
        .collect();
    let mut cfg = config(&format!("{prefix}-{}", std::process::id()));
    cfg.threads = ThreadConfig::default();
    cfg.staging = StagingConfig {
        host_bytes_per_numa: 64 << 20,
        device_bytes_per_gpu: 0,
        chunk_bytes: 8 << 20,
    };
    cfg.rdma = Some(RdmaConfig {
        nics,
        gpudirect: false,
        ..RdmaConfig::default()
    });
    cfg.control = Some(ControlConfig {
        listen: Some("127.0.0.1:0".parse().unwrap()),
        ..ControlConfig::default()
    });
    cfg.qos = qos;
    let f = Fabric::new(cfg).unwrap();
    if f.capabilities().rdma.is_none() {
        let why = f.capabilities().unavailable.join("; ");
        assert!(
            std::env::var_os("KEEL_REQUIRE_RDMA").is_none(),
            "RDMA is required: {why}"
        );
        eprintln!("skipped: {why}");
        return None;
    }
    Some(f)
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

#[test]
fn rails_limit_background_traffic_and_estimate_it() {
    if std::env::var_os("KEEL_TEST_NICS").is_none() {
        eprintln!("skipped: set KEEL_TEST_NICS to RDMA NICs");
        return;
    }
    // Low enough that each rail's initial allowance (10 ms at the limit) is
    // a small part of the transfer.
    let rate = 2e9;
    let Some(d) = net_fabric(
        "qn-parent",
        QosConfig {
            rail: Some(rate as u64),
            ..QosConfig::default()
        },
    ) else {
        return;
    };
    let rails = d.capabilities().rdma.unwrap().nics.len();
    let dir = TempDir::new();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "qos_net_child",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, &dir.0)
        .spawn()
        .unwrap();
    let ready = dir.0.join("ready");
    let until = Instant::now() + Duration::from_secs(60);
    while !ready.exists() {
        assert!(Instant::now() < until, "child did not start");
        assert!(child.try_wait().unwrap().is_none(), "child exited early");
        std::thread::sleep(Duration::from_millis(20));
    }
    let info = std::fs::read(&ready).unwrap();
    let (addr, desc) = info.split_at(info.iter().position(|&b| b == b'\n').unwrap());
    let peer = d
        .connect(&std::str::from_utf8(addr).unwrap().parse().unwrap())
        .unwrap();
    let remote = d
        .import(&peer, &RegionDesc::from_bytes(&desc[1..]).unwrap())
        .unwrap();
    let local = d.alloc_host(LEN, HostOpts::default()).unwrap();
    let read = || single(Loc::span(&remote, 0, LEN), Loc::span(&local, 0, LEN));
    let write = || single(Loc::span(&local, 0, LEN), Loc::span(&remote, 0, LEN));
    timed(&d, read(), Priority::Normal);

    let want = rate * rails as f64;
    let t = timed(&d, read(), Priority::Background);
    within(
        "background read",
        LEN as f64 / t.as_secs_f64(),
        want,
        0.85,
        1.08,
    );
    let t = timed(&d, write(), Priority::Background);
    within(
        "background write",
        LEN as f64 / t.as_secs_f64(),
        want,
        0.85,
        1.08,
    );
    let m: std::collections::HashMap<String, f64> = d.metrics().into_iter().collect();
    let throttled: f64 = m
        .iter()
        .filter(|(k, _)| k.starts_with("qos.rail.") && k.ends_with(".throttled_bytes"))
        .map(|(_, v)| v)
        .sum();
    assert!(throttled > 0.0, "{m:?}");

    let (mut rd, mut wr) = (Vec::new(), Vec::new());
    for _ in 0..4 {
        rd.push(LEN as f64 / timed(&d, read(), Priority::Normal).as_secs_f64());
        wr.push(LEN as f64 / timed(&d, write(), Priority::Normal).as_secs_f64());
    }
    let mean = |v: &[f64]| v[1..].iter().sum::<f64>() / (v.len() - 1) as f64;
    eprintln!(
        "normal read {:.2} GB/s, write {:.2} GB/s",
        mean(&rd) / 1e9,
        mean(&wr) / 1e9
    );
    assert!(
        mean(&rd) > 2.0 * want && mean(&wr) > 2.0 * want,
        "normal traffic was limited"
    );
    // Per rail estimates add up to the transfer's rate.
    let est: Vec<PathEstimate> = d.path_estimates();
    let sum = |p: PathKind| {
        est.iter()
            .filter(|e| e.path == p)
            .filter_map(|e| e.bandwidth)
            .sum::<f64>()
    };
    for e in &est {
        eprintln!(
            "{:?} {}: {:?} GB/s, latency {:?}",
            e.path,
            e.resource,
            e.bandwidth.map(|b| b / 1e9),
            e.latency
        );
    }
    within(
        "network read estimate",
        sum(PathKind::NetRead),
        mean(&rd),
        0.75,
        1.35,
    );
    within(
        "network write estimate",
        sum(PathKind::NetWrite),
        mean(&wr),
        0.75,
        1.35,
    );

    let mut batch = Batch::default();
    batch.push(Op::notify(peer, b"quit".to_vec()));
    assert_ok(&d.submit(batch, SubmitOpts::default()).wait());
    assert!(child.wait().unwrap().success());
}

#[test]
#[ignore = "run by rails_limit_background_traffic_and_estimate_it in a child process"]
fn qos_net_child() {
    let Some(dir) = std::env::var_os(CHILD_ENV).map(PathBuf::from) else {
        return;
    };
    let f = net_fabric("qn-child", QosConfig::default()).expect("RDMA");
    let r = f.alloc_host(LEN, HostOpts::default()).unwrap();
    let mut info = f.capabilities().control.unwrap().to_string().into_bytes();
    info.push(b'\n');
    info.extend(f.export(&r).unwrap().to_bytes());
    let tmp = dir.join("ready.tmp");
    std::fs::write(&tmp, info).unwrap();
    std::fs::rename(&tmp, dir.join("ready")).unwrap();
    let n = f
        .wait_notification(Some(Duration::from_secs(120)))
        .expect("parent notification");
    assert_eq!(n.payload, b"quit");
}
