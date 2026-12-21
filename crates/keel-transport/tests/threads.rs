//! Where the fabric's threads run (`ThreadConfig::cpus`) and what idle ones
//! cost (`ThreadConfig::spin`), read from `/proc/self/task`.
//!
//! The tests count the process's threads, so they run one at a time. With
//! `$KEEL_TEST_NICS` the affinity test also starts RDMA rails
//! whose progress threads must keep to the configured CPUs
//! to the NIC's NUMA node when it has one.

mod common;

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::*;
use keel_transport::*;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn tids() -> HashSet<u32> {
    std::fs::read_dir("/proc/self/task")
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .collect()
}

fn task(tid: u32, file: &str) -> Option<String> {
    std::fs::read_to_string(format!("/proc/self/task/{tid}/{file}")).ok()
}

fn cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => out.extend(a.parse::<usize>().unwrap()..=b.parse::<usize>().unwrap()),
            None => out.push(part.parse().unwrap()),
        }
    }
    out
}

/// CPUs a thread may run on, `None` once it has exited.
fn allowed(tid: u32) -> Option<Vec<usize>> {
    let status = task(tid, "status")?;
    let line = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
    Some(cpu_list(line))
}

fn name(tid: u32) -> String {
    task(tid, "comm").unwrap_or_default().trim().to_string()
}

/// CPU time a thread has used.
fn cpu_time(tid: u32) -> Duration {
    // schedstat: nanoseconds on the CPU first.
    if let Some(ns) =
        task(tid, "schedstat").and_then(|s| s.split_whitespace().next()?.parse::<u64>().ok())
    {
        return Duration::from_nanos(ns);
    }
    let stat = task(tid, "stat").unwrap_or_default();
    let fields: Vec<&str> = stat
        .rsplit_once(')')
        .map_or("", |r| r.1)
        .split_whitespace()
        .collect();
    let ticks: u64 = fields.get(11).and_then(|v| v.parse().ok()).unwrap_or(0)
        + fields.get(12).and_then(|v| v.parse().ok()).unwrap_or(0);
    Duration::from_millis(ticks * 10)
}

fn my_cpus() -> Vec<usize> {
    let me = std::fs::read_to_string("/proc/thread-self/status").unwrap();
    cpu_list(
        me.lines()
            .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
            .unwrap(),
    )
}

/// Copies, file I/O, a control connection (with its timer) and, with
/// RDMA, a rail on both sides.
fn exercise(a: &Fabric, b: &Fabric, dir: &TempDir) {
    let len = 8 << 20;
    let host = a.alloc_host(len, HostOpts::default()).unwrap();
    let other = a.alloc_host(len, HostOpts::default()).unwrap();
    let file = open_file(a, &dir.file("t.bin"), len);
    for (s, d) in [
        (Loc::span(&host, 0, len), Loc::span(&other, 0, len)),
        (Loc::span(&host, 0, len), Loc::span(&file, 0, len)),
    ] {
        assert_ok(&run(a, single(s, d)));
    }
    let peer = b
        .connect(&PeerAddr::Tcp(a.capabilities().control.unwrap()))
        .unwrap();
    if b.capabilities().rdma.is_some() {
        let desc = RegionDesc::from_bytes(&a.export(&host).unwrap().to_bytes()).unwrap();
        let remote = b.import(&peer, &desc).unwrap();
        let mine = b.alloc_host(len, HostOpts::default()).unwrap();
        assert_ok(&run(
            b,
            single(Loc::span(&remote, 0, len), Loc::span(&mine, 0, len)),
        ));
    }
    let mut batch = Batch::default();
    batch.push(Op::notify(peer, b"hi".to_vec()));
    let c = b
        .submit(
            batch,
            SubmitOpts {
                deadline: Some(std::time::Instant::now() + Duration::from_secs(10)),
                ..SubmitOpts::default()
            },
        )
        .wait();
    assert_ok(&c);
    assert!(a.wait_notification(Some(Duration::from_secs(10))).is_some());
}

fn fabric_on(prefix: &str, threads: ThreadConfig, rdma: bool) -> Arc<Fabric> {
    let mut cfg = config(&format!("{prefix}-{}", std::process::id()));
    cfg.threads = threads;
    cfg.control = Some(ControlConfig {
        listen: Some("127.0.0.1:0".parse().unwrap()),
        ..ControlConfig::default()
    });
    if rdma && std::env::var_os("KEEL_TEST_NICS").is_some() {
        let nics = std::env::var("KEEL_TEST_NICS")
            .unwrap_or_else(|_| "auto".into())
            .split(',')
            .map(String::from)
            .collect();
        cfg.rdma = Some(RdmaConfig {
            nics,
            ..RdmaConfig::default()
        });
    }
    Fabric::new(cfg).unwrap()
}

#[test]
fn every_thread_runs_on_the_configured_cpus() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mine = my_cpus();
    if mine.len() < 2 {
        eprintln!("skipped: needs two CPUs");
        return;
    }
    // Every other CPU: both NUMA nodes keep some.
    let cpus: Vec<usize> = mine.iter().copied().step_by(2).collect();
    let before = tids();
    let threads = ThreadConfig {
        cpus: Some(cpus.clone()),
        ..ThreadConfig::default()
    };
    let a = fabric_on("thr-a", threads.clone(), true);
    let b = fabric_on("thr-b", threads, true);
    assert_eq!(
        my_cpus(),
        mine,
        "creating a fabric changed the caller's CPUs"
    );
    let rdma = b.capabilities().rdma.is_some();
    let dir = TempDir::new();
    exercise(&a, &b, &dir);
    let caps = a.capabilities();
    let node_cpus = |node: u16| -> Option<Vec<usize>> {
        let nc = caps.numa.iter().find(|x| x.node == node)?;
        let mine: Vec<usize> = nc
            .cpus
            .iter()
            .copied()
            .filter(|c| cpus.contains(c))
            .collect();
        (!mine.is_empty()).then_some(mine)
    };
    // Where each rail's threads run.
    let rail_cpus: Vec<Vec<usize>> = caps
        .rdma
        .iter()
        .flat_map(|n| &n.nics)
        .map(|nic| nic.numa.and_then(node_cpus).unwrap_or_else(|| cpus.clone()))
        .collect();
    for (nic, on) in caps.rdma.iter().flat_map(|n| &n.nics).zip(&rail_cpus) {
        eprintln!("rail {} numa {:?}: CPUs {on:?}", nic.name, nic.numa);
        if on == &cpus && !caps.numa.is_empty() {
            assert!(
                caps.unavailable
                    .iter()
                    .any(|u| u.contains(&format!("rail {}", nic.name))),
                "{:?}",
                caps.unavailable
            );
        }
    }
    let mut seen = HashSet::new();
    for tid in tids().difference(&before) {
        let (Some(on), n) = (allowed(*tid), name(*tid)) else {
            continue;
        };
        assert!(
            on.iter().all(|c| cpus.contains(c)),
            "thread {tid} ({n}) may run on {on:?}, outside {cpus:?}"
        );
        // Copy threads: one NUMA node's CPUs of the set.
        if let Some(node) = n
            .strip_prefix("keel-copy-n")
            .and_then(|r| r.split('-').next())
            .and_then(|id| id.parse::<u16>().ok())
            && let Some(expect) = node_cpus(node)
        {
            assert_eq!(on, expect, "copy thread {n}");
        }
        if let Some(i) = n
            .strip_prefix("keel-rail-")
            .and_then(|i| i.parse::<usize>().ok())
        {
            assert_eq!(on, rail_cpus[i], "rail thread {n}");
        }
        // The CUDA driver's helpers start with the fabric (cuInit) and only
        // keep to the set.
        let ours = [
            "keel-copy",
            "keel-io",
            "iou-wrk",
            "keel-gpu",
            "keel-control",
            "keel-conn",
            "keel-timer",
            "cuda",
        ]
        .iter()
        .any(|k| n.starts_with(k));
        if !ours && !rail_cpus.is_empty() {
            // Provider helper threads inherit the creator's affinity.
            assert!(
                rail_cpus.iter().any(|r| r == &on),
                "RDMA thread {tid} ({n}) runs on {on:?}, not a rail's CPUs {rail_cpus:?}"
            );
            eprintln!("RDMA thread {n}: {on:?}");
        }
        seen.insert(n.split('-').take(2).collect::<Vec<_>>().join("-"));
    }
    for kind in [
        "keel-copy",
        "keel-io",
        "keel-control",
        "keel-conn",
        "keel-timer",
    ] {
        assert!(seen.contains(kind), "no {kind} thread among {seen:?}");
    }
    if rdma {
        assert!(seen.contains("keel-rail"), "no rail thread among {seen:?}");
    }
    eprintln!("threads checked: {seen:?}");
    drop((a, b));

    // Unbound: copy threads take every CPU of the set.
    let before = tids();
    let f = fabric_on(
        "thr-u",
        ThreadConfig {
            cpus: Some(cpus.clone()),
            bind_numa: false,
            ..ThreadConfig::default()
        },
        false,
    );
    for tid in tids().difference(&before) {
        if name(*tid).starts_with("keel-copy") {
            assert_eq!(allowed(*tid), Some(cpus.clone()));
        }
    }
    assert!(
        !f.capabilities()
            .unavailable
            .iter()
            .any(|u| u.contains("not bound"))
    );
}

/// With `spin` zero, an idle fabric's threads use no CPU; with a spin, an
/// idle period costs each polling thread about the spin.
#[test]
fn idle_threads_sleep() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for spin in [Duration::ZERO, Duration::from_millis(20)] {
        let before = tids();
        let a = fabric_on(
            "idle-a",
            ThreadConfig {
                spin,
                ..ThreadConfig::default()
            },
            false,
        );
        let b = fabric_on(
            "idle-b",
            ThreadConfig {
                spin,
                ..ThreadConfig::default()
            },
            false,
        );
        let dir = TempDir::new();
        exercise(&a, &b, &dir);
        std::thread::sleep(Duration::from_millis(100));
        let mine: Vec<u32> = tids()
            .difference(&before)
            .copied()
            .filter(|t| name(*t).starts_with("keel-"))
            .collect();
        let used = || mine.iter().map(|&t| cpu_time(t)).sum::<Duration>();
        let t0 = used();
        std::thread::sleep(Duration::from_secs(1));
        let idle = used() - t0;
        eprintln!(
            "spin {spin:?}: {} threads used {idle:?} in 1 s idle",
            mine.len()
        );
        assert!(
            idle < Duration::from_millis(5),
            "idle threads used {idle:?}"
        );
        if spin.is_zero() {
            continue;
        }
        // One small copy wakes copy threads, which then spin out their window.
        let host = a.alloc_host(4096, HostOpts::default()).unwrap();
        let other = a.alloc_host(4096, HostOpts::default()).unwrap();
        let t0 = used();
        assert_ok(&run(
            &a,
            single(Loc::span(&host, 0, 4096), Loc::span(&other, 0, 4096)),
        ));
        std::thread::sleep(Duration::from_millis(200));
        let woke = used() - t0;
        eprintln!("spin {spin:?}: one copy then idle used {woke:?}");
        assert!(
            woke >= spin / 2,
            "threads did not spin after work: {woke:?}"
        );
    }
}
