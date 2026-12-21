//! Network peers: the control channel (TCP and Unix sockets) and the RDMA
//! rails, between fabrics of one process, between two processes, and to and
//! from GPU memory.
//!
//! Select native ports with KEEL_TEST_NICS or explicitly enable rdma-mock for CPU runs. GPU tests run
//! with `KEEL_TEST_GPU=1` on two visible GPUs.

mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use common::*;
use keel_transport::*;

static N: AtomicU64 = AtomicU64::new(0);

fn nics() -> Vec<String> {
    std::env::var("KEEL_TEST_NICS")
        .unwrap_or_else(|_| {
            if cfg!(feature = "rdma-mock") {
                "mock".into()
            } else {
                "auto".into()
            }
        })
        .split(',')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

fn net_config(prefix: &str, nics: Vec<String>, gpudirect: bool) -> FabricConfig {
    let name = format!(
        "{prefix}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    );
    FabricConfig {
        rdma: Some(RdmaConfig {
            nics,
            gpudirect,
            ..RdmaConfig::default()
        }),
        control: Some(ControlConfig {
            listen: Some("127.0.0.1:0".parse().unwrap()),
            ..ControlConfig::default()
        }),
        ..config(&name)
    }
}

/// A fabric with RDMA rails, or `None` (test skipped) when RDMA is missing.
fn net_fabric_with(cfg: FabricConfig) -> Option<Arc<Fabric>> {
    let f = Fabric::new(cfg).unwrap();
    if f.capabilities().rdma.is_none() {
        let why = f.capabilities().unavailable.join("; ");
        if std::env::var_os("KEEL_REQUIRE_RDMA").is_some() {
            panic!("RDMA is required: {why}");
        }
        eprintln!("skipped: {why}");
        return None;
    }
    Some(f)
}

fn net_fabric(prefix: &str) -> Option<Arc<Fabric>> {
    net_fabric_with(net_config(prefix, nics(), true))
}

/// Prefill-side fabric `p`, decode-side `d` connected to it over TCP.
fn pair() -> Option<(Arc<Fabric>, Arc<Fabric>, Peer)> {
    let p = net_fabric("np")?;
    let d = net_fabric("nd")?;
    let addr = PeerAddr::Tcp(p.capabilities().control.unwrap());
    let peer = d.connect(&addr).unwrap();
    assert_eq!(peer.name(), p.name());
    Some((p, d, peer))
}

fn imported(p: &Fabric, d: &Fabric, peer: &Peer, r: &Region) -> RemoteRegion {
    let desc = RegionDesc::from_bytes(&p.export(r).unwrap().to_bytes()).unwrap();
    d.import(peer, &desc).unwrap()
}

/// Random reads and writes between `local` and `remote` (whose memory is
/// `remote_mem`), checked against byte models of both.
fn random_rounds(
    d: &Fabric,
    local: &Region,
    remote_mem: &Region,
    remote: &RemoteRegion,
    rounds: u64,
    seed: u64,
) {
    let size = local.len().min(remote.len());
    let mut rng = Rng::new(seed);
    rng.fill(bytes(remote_mem));
    rng.fill(bytes(local));
    let mut models = [bytes(local).to_vec(), bytes(remote_mem).to_vec()];
    let refs = [RegionRef::from(local), RegionRef::from(remote)];
    for round in 0..rounds {
        let (s, t) = if round % 2 == 0 { (1, 0) } else { (0, 1) };
        let k = rng.range(1, 4);
        let window = size / k;
        let transfers: Vec<Transfer> = (0..k)
            .map(|i| {
                let len = rng.range(0, 700 << 10).min(window);
                Transfer::new(
                    random_src(&mut rng, &refs[s], size, len, 1),
                    random_dst(&mut rng, &refs[t], i * window, (i + 1) * window, len, 1),
                )
            })
            .collect();
        assert_ok(&run(d, moves(transfers.clone(), round)));
        for tr in &transfers {
            let data = gather(&models[s], &tr.src);
            scatter(&mut models[t], &tr.dsts[0], &data);
        }
        assert!(
            bytes(local) == models[0].as_slice(),
            "round {round}: local differs"
        );
        assert!(
            bytes(remote_mem) == models[1].as_slice(),
            "round {round}: remote differs"
        );
    }
}

#[test]
fn one_sided_reads_and_writes_over_the_network() {
    let Some((p, d, peer)) = pair() else { return };
    let size: u64 = 4 << 20;
    let remote_mem = p.alloc_host(size, HostOpts::default()).unwrap();
    let local = d.alloc_host(size, HostOpts::default()).unwrap();
    let remote = imported(&p, &d, &peer, &remote_mem);
    random_rounds(&d, &local, &remote_mem, &remote, 30, 40);
    let m: std::collections::HashMap<String, f64> = d.metrics().into_iter().collect();
    assert!(
        m["net.read.bytes"] > 0.0 && m["net.write.bytes"] > 0.0,
        "{m:?}"
    );
    // The same peer through a Unix socket, and a second connect reuses the
    // connection.
    let again = d
        .connect(&PeerAddr::Tcp(p.capabilities().control.unwrap()))
        .unwrap();
    assert_eq!(again.name(), peer.name());
}

#[test]
fn unix_socket_peers() {
    let dir = std::env::temp_dir().join(format!(
        "keel-net-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("p.sock");
    let mut cfg = net_config("up", nics(), true);
    cfg.control = Some(ControlConfig {
        unix: Some(sock.clone()),
        ..ControlConfig::default()
    });
    let Some(p) = net_fabric_with(cfg) else {
        return;
    };
    let Some(d) = net_fabric("ud") else { return };
    assert_eq!(p.control_path(), Some(sock.as_path()));
    let peer = d
        .connect(&format!("unix:{}", sock.display()).parse().unwrap())
        .unwrap();
    let remote_mem = p.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let local = d.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let remote = imported(&p, &d, &peer, &remote_mem);
    random_rounds(&d, &local, &remote_mem, &remote, 6, 41);
    drop(p);
    assert!(!sock.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn notify_and_remote_copy_over_the_network() {
    let Some((p, d, peer)) = pair() else { return };
    let target = p.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let remote = imported(&p, &d, &peer, &target);
    let src = d.alloc_host(1 << 20, HostOpts::default()).unwrap();
    Rng::new(42).fill(bytes(&src));
    let expect = bytes(&src).to_vec();
    let waiter = {
        let p = p.clone();
        let target = target.clone();
        std::thread::spawn(move || {
            let n = p
                .wait_notification(Some(Duration::from_secs(20)))
                .expect("notification");
            (n, bytes(&target).to_vec())
        })
    };
    let mut batch = Batch::new(vec![Op::moves(vec![Transfer::new(
        Loc::span(&src, 0, 1 << 20),
        Loc::span(&remote, 0, 1 << 20),
    )])]);
    batch.notify_after_all(peer.clone(), b"layer 0".to_vec());
    assert_ok(&run(&d, batch));
    let (n, seen) = waiter.join().unwrap();
    assert_eq!(
        n,
        Notification {
            from: d.name().to_string(),
            payload: b"layer 0".to_vec()
        }
    );
    assert!(
        seen == expect,
        "the write is complete when the notification arrives"
    );

    // A failed write skips the notification after it; the rest arrive in order.
    let mut batch = Batch::new(vec![Op::moves(vec![Transfer::new(
        Loc::span(&src, 0, 16),
        Loc::span(&remote, (1 << 20) - 8, 16),
    )])]);
    batch.notify_after_all(peer.clone(), b"never".to_vec());
    let c = run(&d, batch);
    assert_eq!(
        kinds(&c),
        vec![(0, 0, None, "invalid"), (1, 0, None, "skipped")]
    );
    assert_ok(&run(
        &d,
        Batch::new(
            (0..5u8)
                .map(|i| Op::notify(peer.clone(), vec![i]))
                .collect(),
        ),
    ));
    let got: Vec<Vec<u8>> = (0..5)
        .map(|_| {
            p.wait_notification(Some(Duration::from_secs(10)))
                .unwrap()
                .payload
        })
        .collect();
    assert_eq!(got, (0..5u8).map(|i| vec![i]).collect::<Vec<_>>());

    // RemoteCopy: the peer reads its file into our pages, and writes ours
    // and its own memory into the file.
    let dir = TempDir::new();
    let size: u64 = 1 << 20;
    let file = open_file(&p, &dir.file("peer.bin"), size);
    let peer_host = p.alloc_host(size, HostOpts::default()).unwrap();
    Rng::new(43).fill(bytes(&peer_host));
    assert_ok(&run(
        &p,
        single(Loc::span(&peer_host, 0, size), Loc::span(&file, 0, size)),
    ));
    let remote_file = imported(&p, &d, &peer, &file);
    let remote_host = imported(&p, &d, &peer, &peer_host);
    let local = d.alloc_host(size, HostOpts::default()).unwrap();
    let c = run(
        &d,
        single(Loc::span(&remote_file, 0, 4096), Loc::span(&local, 0, 4096)),
    );
    assert!(matches!(c.failed[0].error, Error::Invalid(_)));
    let pages: Vec<u32> = (0..64).rev().collect();
    let t = Transfer::new(
        Loc::span(&remote_file, 0, 64 * 4096),
        Loc::pages(&local, 1, 4096, 4096, pages.clone()),
    );
    assert_ok(&run(
        &d,
        Batch::new(vec![Op::remote_copy(peer.clone(), vec![t])]),
    ));
    for (i, &pg) in pages.iter().enumerate() {
        let at = 1 + pg as usize * 4096;
        assert!(bytes(&local)[at..at + 4096] == bytes(&peer_host)[i * 4096..(i + 1) * 4096]);
    }
    // Ours into the file, the peer's memory fanned out to the file and to
    // us, inline and fill sources, and bad transfers.
    Rng::new(44).fill(bytes(&local));
    let out = d.alloc_host(size, HostOpts::default()).unwrap();
    let half = size / 2;
    let transfers = vec![
        Transfer::new(
            Loc::span(&local, 0, half - 8192),
            Loc::span(&remote_file, 0, half - 8192),
        ),
        Transfer::fanout(
            Loc::span(&remote_host, half, half),
            vec![
                Loc::span(&remote_file, half, half),
                Loc::span(&out, 3, half),
            ],
        ),
        Transfer::new(
            Loc::span(&local, 0, 4096),
            Loc::span(&remote_file, 100, 4096),
        ),
        Transfer::new(Loc::span(&local, 0, 4096), Loc::span(&local, 4096, 4096)),
        Transfer::inline(vec![7u8; 4096], Loc::span(&remote_file, half - 8192, 4096)),
        Transfer::fill(9, Loc::span(&remote_file, half - 4096, 4096)),
    ];
    let c = run(
        &d,
        Batch::new(vec![Op::remote_copy(peer.clone(), transfers)]),
    );
    assert_eq!(
        (c.status, kinds(&c)),
        (
            Status::Partial,
            vec![(0, 2, None, "invalid"), (0, 3, None, "invalid")]
        )
    );
    let check = p.alloc_host(size, HostOpts::default()).unwrap();
    assert_ok(&run(
        &p,
        single(Loc::span(&file, 0, size), Loc::span(&check, 0, size)),
    ));
    let (h, k) = (half as usize, 8192usize);
    assert!(bytes(&check)[..h - k] == bytes(&local)[..h - k]);
    assert!(bytes(&check)[h - k..h - 4096].iter().all(|&b| b == 7));
    assert!(bytes(&check)[h - 4096..h].iter().all(|&b| b == 9));
    assert!(bytes(&check)[h..] == bytes(&peer_host)[h..]);
    assert!(bytes(&out)[3..3 + h] == bytes(&peer_host)[h..]);
}

/// Fan-out with a local and a remote destination, and inline and fill
/// sources written one-sided over the rails.
#[test]
fn fan_out_and_plain_sources_over_the_network() {
    let Some((p, d, peer)) = pair() else { return };
    let size: u64 = 4 << 20;
    let target = p.alloc_host(size, HostOpts::default()).unwrap();
    let remote = imported(&p, &d, &peer, &target);
    let (src, local) = (
        d.alloc_host(size, HostOpts::default()).unwrap(),
        d.alloc_host(size, HostOpts::default()).unwrap(),
    );
    Rng::new(47).fill(bytes(&src));
    let pages: Vec<u32> = (0..256).rev().collect();
    let t = Transfer::fanout(
        Loc::span(&src, 0, size / 4),
        vec![
            Loc::pages(&remote, 0, 4096, 4096, pages.clone()),
            Loc::span(&local, 7, size / 4),
        ],
    );
    let batch = moves(
        vec![
            t,
            Transfer::inline(b"metadata".to_vec(), Loc::span(&remote, size - 8, 8)),
            Transfer::fill(0x5A, Loc::span(&remote, size / 2, 100_000)),
        ],
        0,
    );
    assert_ok(&run(&d, batch));
    for (i, &pg) in pages.iter().enumerate() {
        let at = pg as usize * 4096;
        assert!(bytes(&target)[at..at + 4096] == bytes(&src)[i * 4096..(i + 1) * 4096]);
    }
    assert!(bytes(&local)[7..7 + (size / 4) as usize] == bytes(&src)[..(size / 4) as usize]);
    assert_eq!(&bytes(&target)[(size - 8) as usize..], b"metadata");
    assert!(
        bytes(&target)[(size / 2) as usize..(size / 2 + 100_000) as usize]
            .iter()
            .all(|&b| b == 0x5A)
    );
}

#[test]
fn deadlines_fail_queued_parts_at_the_deadline() {
    let mut cfg = net_config("dp", nics(), true);
    cfg.rdma.as_mut().unwrap().inflight_per_rail = 1;
    let Some(p) = net_fabric_with(cfg.clone()) else {
        return;
    };
    cfg.name = format!("{}-d", cfg.name);
    let Some(d) = net_fabric_with(cfg) else {
        return;
    };
    let peer = d
        .connect(&PeerAddr::Tcp(p.capabilities().control.unwrap()))
        .unwrap();
    let size: u64 = 64 << 20;
    let remote_mem = p.alloc_host(size, HostOpts::default()).unwrap();
    let remote = imported(&p, &d, &peer, &remote_mem);
    let local = d.alloc_host(size, HostOpts::default()).unwrap();
    // 1024 chunks through one posted request at a time cannot finish in 2 ms.
    let deadline = Instant::now() + Duration::from_millis(2);
    let opts = SubmitOpts {
        deadline: Some(deadline),
        ..SubmitOpts::default()
    };
    let t = d.submit(
        single(Loc::span(&remote, 0, size), Loc::span(&local, 0, size)),
        opts,
    );
    let c = t
        .wait_timeout(Duration::from_secs(10))
        .expect("expired parts fail without waiting for the rest");
    assert_eq!(c.status, Status::TimedOut, "{c:?}");
    assert!(Instant::now() < deadline + Duration::from_secs(2));
    // A notification whose deadline has passed is not sent.
    let opts = SubmitOpts {
        deadline: Some(Instant::now()),
        ..SubmitOpts::default()
    };
    let c = d
        .submit(Batch::new(vec![Op::notify(peer.clone(), vec![1])]), opts)
        .wait();
    assert_eq!(c.status, Status::TimedOut);
    assert!(
        p.wait_notification(Some(Duration::from_millis(50)))
            .is_none()
    );
    // Cancelling a RemoteCopy reaches the peer; the batch still completes.
    let dir = TempDir::new();
    let file = open_file(&p, &dir.file("slow.bin"), size);
    let remote_file = imported(&p, &d, &peer, &file);
    let t = d.submit(
        Batch::new(vec![Op::remote_copy(
            peer.clone(),
            vec![Transfer::new(
                Loc::span(&remote_file, 0, size),
                Loc::span(&local, 0, size),
            )],
        )]),
        SubmitOpts::default(),
    );
    t.cancel();
    let c = t
        .wait_timeout(Duration::from_secs(30))
        .expect("cancelled RemoteCopy completes");
    assert!(matches!(c.status, Status::Ok | Status::Cancelled), "{c:?}");
}

#[test]
fn peer_failures_are_reported_and_isolated() {
    let Some((p, d, peer)) = pair() else { return };
    let r = p.alloc_host(1 << 16, HostOpts::default()).unwrap();
    let desc = p.export(&r).unwrap();
    let remote = d.import(&peer, &desc).unwrap();
    let local = d.alloc_host(1 << 16, HostOpts::default()).unwrap();
    assert_ok(&run(
        &d,
        single(Loc::span(&remote, 0, 100), Loc::span(&local, 0, 100)),
    ));
    // Import checks that the peer exports the region.
    let unexported = p.alloc_host(4096, HostOpts::default()).unwrap();
    let mut guess = desc.clone();
    guess.id = unexported.id();
    assert!(matches!(
        d.import(&peer, &guess),
        Err(Error::RegistrationInvalid(_))
    ));
    let mut wrong = desc.clone();
    wrong.owner = "someone-else".into();
    assert!(matches!(d.import(&peer, &wrong), Err(Error::Invalid(_))));
    // A dropped region is revoked; once the revocation arrived (the import
    // answer comes after it on the same connection), using the region fails
    // before reaching the NIC.
    drop(r);
    assert!(matches!(
        d.import(&peer, &desc),
        Err(Error::RegistrationInvalid(_))
    ));
    let c = run(
        &d,
        single(Loc::span(&remote, 0, 100), Loc::span(&local, 0, 100)),
    );
    assert!(
        matches!(c.failed[0].error, Error::RegistrationInvalid(_)),
        "{c:?}"
    );
    // The connection still works for other regions.
    let r2 = p.alloc_host(1 << 16, HostOpts::default()).unwrap();
    let remote2 = imported(&p, &d, &peer, &r2);
    assert_ok(&run(
        &d,
        single(Loc::span(&local, 0, 100), Loc::span(&remote2, 0, 100)),
    ));
    // The peer goes away.
    let addr = p.capabilities().control.unwrap();
    drop(p);
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        let c = run(
            &d,
            single(Loc::span(&local, 0, 100), Loc::span(&remote2, 0, 100)),
        );
        if c.failed
            .first()
            .is_some_and(|f| matches!(f.error, Error::PeerUnreachable(_)))
        {
            break;
        }
        assert!(Instant::now() < until, "peer loss not noticed: {c:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
    let c = run(&d, Batch::new(vec![Op::notify(peer.clone(), vec![1])]));
    assert!(
        matches!(c.failed[0].error, Error::PeerUnreachable(_)),
        "{c:?}"
    );
    let c = run(
        &d,
        Batch::new(vec![Op::remote_copy(
            peer.clone(),
            vec![Transfer::new(
                Loc::span(&local, 0, 1),
                Loc::span(&remote2, 0, 1),
            )],
        )]),
    );
    assert!(
        matches!(c.failed[0].error, Error::PeerUnreachable(_)),
        "{c:?}"
    );
    assert!(matches!(
        d.connect(&PeerAddr::Tcp(addr)),
        Err(Error::PeerUnreachable(_))
    ));
}

#[test]
#[cfg(feature = "rdma-mock")]
fn a_failing_or_disabled_rail_only_stops_itself() {
    let rails = vec!["mock:a".to_string(), "mock:b".to_string()];
    let Some(p) = net_fabric_with(net_config("rp", rails.clone(), true)) else {
        return;
    };
    let Some(d) = net_fabric_with(net_config("rd", rails, true)) else {
        return;
    };
    assert_eq!(d.capabilities().rdma.unwrap().nics.len(), 2);
    let peer = d
        .connect(&PeerAddr::Tcp(p.capabilities().control.unwrap()))
        .unwrap();
    let size: u64 = 8 << 20;
    let remote_mem = p.alloc_host(size, HostOpts::default()).unwrap();
    let remote = imported(&p, &d, &peer, &remote_mem);
    let local = d.alloc_host(size, HostOpts::default()).unwrap();
    let whole = || single(Loc::span(&remote, 0, size), Loc::span(&local, 0, size));
    assert_ok(&run(&d, whole()));

    d.set_nic_enabled("mock:a", false).unwrap();
    assert_eq!(d.capabilities().rdma.unwrap().enabled, vec![false, true]);
    Rng::new(45).fill(bytes(&remote_mem));
    assert_ok(&run(&d, whole()));
    assert!(bytes(&local) == bytes(&remote_mem));
    d.set_nic_enabled("mock:b", false).unwrap();
    let c = run(&d, whole());
    assert!(
        matches!(c.failed[0].error, Error::PeerUnreachable(_)),
        "{c:?}"
    );
    d.set_nic_enabled("mock:a", true).unwrap();
    d.set_nic_enabled("mock:b", true).unwrap();
    assert!(d.set_nic_enabled("mlx5_99", true).is_err());

    // Rail a breaks: transfers that hit it fail, then it is avoided.
    d.break_nic("mock:a");
    let mut ok_after_failure = false;
    let mut failed = false;
    for round in 0..20 {
        Rng::new(46 + round).fill(bytes(&remote_mem));
        let c = run(&d, whole());
        if c.is_ok() {
            assert!(bytes(&local) == bytes(&remote_mem));
            ok_after_failure |= failed;
        } else {
            assert!(
                c.failed.iter().all(|f| matches!(f.error, Error::Io(_))),
                "{c:?}"
            );
            failed = true;
        }
        if ok_after_failure {
            break;
        }
    }
    assert!(failed && ok_after_failure);

    // With rail b off, rail a comes back once it is due for repair.
    d.set_nic_enabled("mock:b", false).unwrap();
    std::thread::sleep(keel_transport::RDMA_REPAIR_AFTER);
    Rng::new(70).fill(bytes(&remote_mem));
    assert_ok(&run(&d, whole()));
    assert!(bytes(&local) == bytes(&remote_mem));
}

const CHILD_ENV: &str = "KEEL_NET_CHILD_DIR";

/// The pattern the child process fills its region with.
fn child_pattern(len: u64) -> Vec<u8> {
    let mut v = vec![0u8; len as usize];
    Rng::new(50).fill(&mut v);
    v
}

#[test]
fn two_processes_over_the_network() {
    let Some(d) = net_fabric("parent") else {
        return;
    };
    let dir = TempDir::new();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "net_child",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, &dir.0)
        .spawn()
        .unwrap();
    let ready = dir.0.join("ready");
    let until = Instant::now() + Duration::from_secs(30);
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
    let len = remote.len();
    let local = d.alloc_host(len, HostOpts::default()).unwrap();
    // Read the child's memory with scattered pages, then write it back
    // reversed in 1 MiB pieces and tell the child to check.
    let pages: Vec<u32> = (0..(len / 4096) as u32).rev().collect();
    assert_ok(&run(
        &d,
        single(
            Loc::span(&remote, 0, len),
            Loc::pages(&local, 0, 4096, 4096, pages.clone()),
        ),
    ));
    let expect = child_pattern(len);
    for (i, &pg) in pages.iter().enumerate() {
        let at = pg as usize * 4096;
        assert!(
            bytes(&local)[at..at + 4096] == expect[i * 4096..(i + 1) * 4096],
            "page {i}"
        );
    }
    let mib = 1 << 20;
    let transfers = (0..len / mib)
        .map(|i| {
            Transfer::new(
                Loc::span(&local, i * mib, mib),
                Loc::span(&remote, len - (i + 1) * mib, mib),
            )
        })
        .collect();
    let mut batch = Batch::new(vec![Op::moves(transfers)]);
    batch.notify_after_all(peer.clone(), b"check".to_vec());
    assert_ok(&run(&d, batch));
    assert!(child.wait().unwrap().success(), "the child saw wrong bytes");
}

#[test]
#[ignore = "run by two_processes_over_the_network in a child process"]
fn net_child() {
    let Some(dir) = std::env::var_os(CHILD_ENV).map(PathBuf::from) else {
        return;
    };
    let f = net_fabric("child").expect("RDMA");
    let len: u64 = 32 << 20;
    let r = f.alloc_host(len, HostOpts::default()).unwrap();
    bytes(&r).copy_from_slice(&child_pattern(len));
    let mut info = f.capabilities().control.unwrap().to_string().into_bytes();
    info.push(b'\n');
    info.extend(f.export(&r).unwrap().to_bytes());
    let tmp = dir.join("ready.tmp");
    std::fs::write(&tmp, info).unwrap();
    std::fs::rename(&tmp, dir.join("ready")).unwrap();
    let n = f
        .wait_notification(Some(Duration::from_secs(60)))
        .expect("parent notification");
    assert_eq!(n.payload, b"check");
    let (mib, pattern) = ((1 << 20) as usize, child_pattern(len));
    let pages = len as usize / 4096;
    let mut expect = vec![0u8; len as usize];
    for i in 0..len as usize / mib {
        // Local MiB `i` of the parent went to our MiB from the end; its
        // page `p` holds our page `pages - 1 - p`.
        let at = len as usize - (i + 1) * mib;
        for k in 0..256 {
            let src = pages - 1 - (i * 256 + k);
            expect[at + k * 4096..at + (k + 1) * 4096]
                .copy_from_slice(&pattern[src * 4096..(src + 1) * 4096]);
        }
    }
    assert!(bytes(&r) == expect.as_slice());
}

/// GPU memory over the network, with and without GPUDirect RDMA. Needs two
/// GPUs (ordinals 0 and 1).
#[cfg(feature = "cuda")]
#[test]
fn gpu_memory_over_the_network() {
    if std::env::var_os("KEEL_TEST_GPU").is_none() {
        return;
    }
    let Some(p) = net_fabric("gp") else { return };
    let Some(d) = net_fabric("gd") else { return };
    let caps = d.capabilities().rdma.unwrap();
    eprintln!(
        "gpudirect: {:?} (enabled {})",
        caps.gpudirect, caps.gpudirect_rdma
    );
    let drv = keel_cuda::Driver::load(None).unwrap();
    let (g0, g1) = (
        keel_cuda::Device::open(&drv, 0).unwrap(),
        keel_cuda::Device::open(&drv, 1).unwrap(),
    );
    let len: u64 = 16 << 20;
    let (pbuf, dbuf) = (g0.alloc(len).unwrap(), g1.alloc(len).unwrap());
    let mut rng = Rng::new(60);
    let mut pat = vec![0u8; len as usize];
    rng.fill(&mut pat);
    pbuf.write(0, &pat).unwrap();
    dbuf.write(0, &vec![0u8; len as usize]).unwrap();
    let preg = unsafe { p.register_device(0, pbuf.ptr(), len, None) }.unwrap();
    let dreg = unsafe { d.register_device(1, dbuf.ptr(), len, None) }.unwrap();
    let peer = d
        .connect(&PeerAddr::Tcp(p.capabilities().control.unwrap()))
        .unwrap();
    let remote = imported(&p, &d, &peer, &preg);
    let host = d.alloc_host(len, HostOpts::default()).unwrap();
    let read_back = |b: &keel_cuda::DeviceBuffer| {
        let mut v = vec![0u8; len as usize];
        b.read(0, &mut v).unwrap();
        v
    };
    // Bytes the GPU threads copied between host staging and GPU memory.
    let hop = |f: &Fabric| {
        f.metrics()
            .into_iter()
            .filter(|(k, _)| k == "cuda.h2d.bytes" || k == "cuda.d2h.bytes")
            .map(|(_, v)| v)
            .sum::<f64>()
    };

    // Peer GPU → local GPU, scattered pages, directly.
    let pages: Vec<u32> = (0..(len / 65536) as u32).rev().collect();
    assert_ok(&run(
        &d,
        single(
            Loc::span(&remote, 0, len),
            Loc::pages(&dreg, 0, 65536, 65536, pages.clone()),
        ),
    ));
    let got = read_back(&dbuf);
    for (i, &pg) in pages.iter().enumerate() {
        let at = pg as usize * 65536;
        assert!(
            got[at..at + 65536] == pat[i * 65536..(i + 1) * 65536],
            "page {i}"
        );
    }
    // Peer GPU → local host, and local host → peer GPU.
    assert_ok(&run(
        &d,
        single(Loc::span(&remote, 0, len), Loc::span(&host, 0, len)),
    ));
    assert!(bytes(&host) == pat.as_slice());
    rng.fill(bytes(&host));
    assert_ok(&run(
        &d,
        single(Loc::span(&host, 0, len), Loc::span(&remote, 0, len)),
    ));
    assert!(read_back(&pbuf) == bytes(&host).to_vec());
    let direct = caps.gpudirect_rdma;
    if direct {
        assert_eq!(hop(&d), 0.0, "GPUDirect paths do not stage");
        // Engine stream ordering on direct paths: the NIC reads GPU memory
        // only after the work of `SubmitOpts::gpu_after`, and `enqueue_wait`
        // covers GPU memory the NIC wrote.
        let engine = g1.stream(keel_cuda::StreamPriority::Normal).unwrap();
        let staged = g1.alloc(len).unwrap();
        let mut fresh = vec![0u8; len as usize];
        rng.fill(&mut fresh);
        staged.write(0, &fresh).unwrap();
        let written = g1.event(false).unwrap();
        g1.launch_spin(engine.handle(), 200_000_000).unwrap();
        unsafe { g1.d2d_async(dbuf.ptr(), staged.ptr(), len, engine.handle()) }.unwrap();
        written.record(engine.handle()).unwrap();
        let after = SubmitOpts {
            gpu_after: Some(GpuWait::Stream(engine.handle())),
            ..SubmitOpts::default()
        };
        let t = d.submit(
            single(Loc::span(&dreg, 0, len), Loc::span(&remote, 0, len)),
            after,
        );
        assert!(
            !written.query().unwrap(),
            "the engine finished before the batch was submitted; the test proves nothing"
        );
        assert_ok(&t.wait());
        assert!(
            read_back(&pbuf) == fresh,
            "GPUDirect read after the engine's writes"
        );
        // The same with the position as an operation's event, which the
        // caller records again (on an idle stream) right after submitting.
        let idle = g1.stream(keel_cuda::StreamPriority::Normal).unwrap();
        let ev = g1.event(false).unwrap();
        fresh.reverse();
        staged.write(0, &fresh).unwrap();
        g1.launch_spin(engine.handle(), 200_000_000).unwrap();
        unsafe { g1.d2d_async(dbuf.ptr(), staged.ptr(), len, engine.handle()) }.unwrap();
        written.record(engine.handle()).unwrap();
        ev.record(engine.handle()).unwrap();
        let read = Op::moves(vec![Transfer::new(
            Loc::span(&dreg, 0, len),
            Loc::span(&remote, 0, len),
        )])
        .gpu_after(GpuWait::Event(ev.handle()));
        let t = d.submit(Batch::new(vec![read]), SubmitOpts::default());
        ev.record(idle.handle()).unwrap();
        assert!(
            !written.query().unwrap(),
            "the engine finished before the batch was submitted; the test proves nothing"
        );
        assert_ok(&t.wait());
        assert!(
            read_back(&pbuf) == fresh,
            "GPUDirect read after the engine's writes (event)"
        );
        dbuf.write(0, &vec![0u8; len as usize]).unwrap();
        pbuf.write(0, &pat).unwrap();
        let t = d.submit(
            single(Loc::span(&remote, 0, len), Loc::span(&dreg, 0, len)),
            SubmitOpts::default(),
        );
        t.enqueue_wait(engine.handle(), Some(&[0])).unwrap();
        unsafe { g1.d2d_async(staged.ptr(), dbuf.ptr(), len, engine.handle()) }.unwrap();
        engine.synchronize().unwrap();
        assert_ok(&t.wait());
        assert!(
            read_back(&staged) == pat,
            "engine copy after enqueue_wait on a GPUDirect write"
        );
        // A RemoteCopy whose peer writes this process's GPU memory waits for
        // the position too: the engine's read of the old bytes comes first.
        let mut newer = vec![0u8; len as usize];
        rng.fill(&mut newer);
        pbuf.write(0, &newer).unwrap();
        let copy = g1.alloc(len).unwrap();
        let copied = g1.event(false).unwrap();
        g1.launch_spin(engine.handle(), 200_000_000).unwrap();
        unsafe { g1.d2d_async(copy.ptr(), dbuf.ptr(), len, engine.handle()) }.unwrap();
        copied.record(engine.handle()).unwrap();
        let rc = Op::remote_copy(
            peer.clone(),
            vec![Transfer::new(
                Loc::span(&remote, 0, len),
                Loc::span(&dreg, 0, len),
            )],
        );
        let t = d.submit(
            Batch::new(vec![rc]),
            SubmitOpts {
                gpu_after: Some(GpuWait::Stream(engine.handle())),
                ..SubmitOpts::default()
            },
        );
        assert!(
            !copied.query().unwrap(),
            "the engine finished before the batch was submitted; the test proves nothing"
        );
        assert_eq!(
            t.gpu_state(None),
            GpuState::Pending,
            "a RemoteCopy into GPU memory is enqueued once done"
        );
        assert_ok(&t.wait());
        assert!(
            read_back(&copy) == pat,
            "the engine read the bytes from before the RemoteCopy"
        );
        assert!(read_back(&dbuf) == newer, "RemoteCopy into GPU memory");
    }

    if direct {
        // The same registration is direct as both initiator and remote target.
        let cfg = net_config("direct-export", nics(), true);
        let s = net_fabric_with(cfg).unwrap();
        let buf = g1.alloc(len).unwrap();
        let region = unsafe { s.register_device(1, buf.ptr(), len, None) }.unwrap();
        let desc = s.export(&region).unwrap();
        assert_ne!(desc.addr, 0);
        let from_p = p
            .connect(&PeerAddr::Tcp(s.capabilities().control.unwrap()))
            .unwrap();
        let exported = p.import(&from_p, &desc).unwrap();
        let to_p = s
            .connect(&PeerAddr::Tcp(p.capabilities().control.unwrap()))
            .unwrap();
        let target = imported(&p, &s, &to_p, &preg);
        assert_ok(&run(
            &s,
            single(Loc::span(&target, 0, len), Loc::span(&region, 0, len)),
        ));
        assert!(read_back(&buf) == read_back(&pbuf));
        // Alternate the contents so stale transfers cannot pass by coincidence.
        for round in 0..16 {
            if round > 0 {
                rng.fill(&mut pat);
            }
            buf.write(0, &pat).unwrap();
            assert_ok(&run(
                &s,
                single(Loc::span(&region, 0, len), Loc::span(&target, 0, len)),
            ));
            let actual = read_back(&pbuf);
            if let Some(i) = actual.iter().zip(&pat).position(|(a, b)| a != b) {
                panic!("round {round} GPU-to-NIC mismatch at byte {i}");
            }
        }
        assert_eq!(hop(&s), 0.0);
        buf.write(0, &vec![0; len as usize]).unwrap();
        assert_ok(&run(
            &p,
            single(Loc::span(&preg, 0, len), Loc::span(&exported, 0, len)),
        ));
        assert!(read_back(&buf) == pat);
        assert_eq!(hop(&s), 0.0);
    }

    // GPUDirect off: the same moves go through host staging.
    let Some(s) = net_fabric_with(net_config("gs", nics(), false)) else {
        return;
    };
    assert!(!s.capabilities().rdma.unwrap().gpudirect_rdma);
    let sbuf = g1.alloc(len).unwrap();
    sbuf.write(0, &vec![0u8; len as usize]).unwrap();
    let sreg = unsafe { s.register_device(1, sbuf.ptr(), len, None) }.unwrap();
    let sdesc = s.export(&sreg).unwrap();
    assert_eq!(
        sdesc.addr, 0,
        "non-RDMA device export keeps device address private"
    );
    let p_to_s = p
        .connect(&PeerAddr::Tcp(s.capabilities().control.unwrap()))
        .unwrap();
    assert!(matches!(
        p.import(&p_to_s, &sdesc),
        Err(Error::Unsupported(_))
    ));
    let speer = s
        .connect(&PeerAddr::Tcp(p.capabilities().control.unwrap()))
        .unwrap();
    let sremote = imported(&p, &s, &speer, &preg);
    let expect = read_back(&pbuf);
    assert_ok(&run(
        &s,
        single(
            Loc::span(&sremote, 0, len),
            Loc::pages(&sreg, 0, 65536, 65536, pages.clone()),
        ),
    ));
    let got = read_back(&sbuf);
    for (i, &pg) in pages.iter().enumerate() {
        let at = pg as usize * 65536;
        assert!(
            got[at..at + 65536] == expect[i * 65536..(i + 1) * 65536],
            "staged page {i}"
        );
    }
    let mut pat2 = vec![0u8; len as usize];
    rng.fill(&mut pat2);
    sbuf.write(0, &pat2).unwrap();
    assert_ok(&run(
        &s,
        single(Loc::span(&sreg, 0, len), Loc::span(&sremote, 0, len)),
    ));
    assert!(read_back(&pbuf) == pat2);
    assert_eq!(
        hop(&s),
        2.0 * len as f64,
        "both directions staged through host memory"
    );
}

#[cfg(all(feature = "cuda", feature = "rdma"))]
const IPC_RDMA_LEN: u64 = 2 << 20;

#[cfg(all(feature = "cuda", feature = "rdma"))]
#[test]
fn network_connects_after_importing_device_memory() {
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::process::{Command, Stdio};

    if std::env::var_os("KEEL_TEST_GPU").is_none() {
        return;
    }
    let Some(d) = net_fabric("ipc-import") else {
        return;
    };
    if !d.capabilities().rdma.unwrap().gpudirect_rdma {
        eprintln!("skipped: GPUDirect RDMA is unavailable");
        return;
    }
    let p = net_fabric("ipc-peer").unwrap();
    let drv = keel_cuda::Driver::load(None).unwrap();
    let dev = keel_cuda::Device::open(&drv, 0).unwrap();
    let (sock, child_sock) = UnixStream::pair().unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(20)))
        .unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "export_vmm_for_network_test",
            "--ignored",
            "--nocapture",
        ])
        .env("KEEL_NET_VMM_CHILD", "1")
        .stdin(Stdio::from(OwnedFd::from(child_sock)))
        .spawn()
        .unwrap();
    let mut desc = [0; 256];
    let (n, mut fds) = fdpass::recv_fds(&sock, &mut desc).unwrap();
    assert_eq!(fds.len(), 1);
    let share = DeviceShare {
        desc: desc[..n].to_vec(),
        fd: fds.pop(),
    };
    let metric = |name: &str| {
        d.metrics()
            .into_iter()
            .find(|(key, _)| key == name)
            .unwrap()
            .1
    };

    assert_eq!(
        d.capabilities().rdma.unwrap().imported_vram[0],
        ImportedVramRegistration::Untested
    );
    let shared = d.import_device(&share).unwrap();
    let caps = d.capabilities().rdma.unwrap();
    let cross_process = caps.imported_vram[0];
    assert_ne!(cross_process, ImportedVramRegistration::Untested);
    if cross_process == ImportedVramRegistration::Unsupported {
        assert_eq!(metric("net.register_failed"), 1.0);
        let failure = &caps.registration_failures[0];
        assert_eq!((failure.gpu, failure.imported), (0, true));
        assert!(failure.reason.contains("register memory"));
        eprintln!("cross-process registration failed: {}", failure.reason);
    } else {
        assert_eq!(metric("net.register_failed"), 0.0);
        assert!(caps.registration_failures.is_empty());
    }
    let addr = PeerAddr::Tcp(p.capabilities().control.unwrap());
    let peer = d.connect(&addr).unwrap();

    let len = IPC_RDMA_LEN;
    let remote_host = p.alloc_host(len, HostOpts::default()).unwrap();
    Rng::new(71).fill(bytes(&remote_host));
    let remote = imported(&p, &d, &peer, &remote_host);
    let local = d.alloc_host(len, HostOpts::default()).unwrap();
    assert_ok(&run(
        &d,
        single(Loc::span(&remote, 0, len), Loc::span(&local, 0, len)),
    ));
    assert!(bytes(&local) == bytes(&remote_host));

    let own = Arc::new(dev.alloc_shareable_with(len, true).unwrap());
    // SAFETY: the region retains the VMM allocation for its entire lifetime.
    let region = unsafe { d.register_device_rdma(0, own.ptr(), len, Some(own.clone())) }.unwrap();
    assert_ok(&run(
        &d,
        single(Loc::span(&remote, 0, len), Loc::span(&region, 0, len)),
    ));
    let mut got = vec![0; len as usize];
    own.read(0, &mut got).unwrap();
    assert!(got == bytes(&remote_host));
    assert_eq!(
        metric("cuda.h2d.bytes"),
        0.0,
        "net read into owned VRAM is direct"
    );

    assert_ok(&run(
        &d,
        single(Loc::span(&remote, 0, len), Loc::span(&shared, 0, len)),
    ));
    let staged = if cross_process == ImportedVramRegistration::Unsupported {
        len
    } else {
        0
    };
    assert_eq!(metric("cuda.h2d.bytes"), staged as f64);
    bytes(&remote_host).fill(0);
    assert_ok(&run(
        &d,
        single(Loc::span(&shared, 0, len), Loc::span(&remote, 0, len)),
    ));
    assert!(got == bytes(&remote_host));
    assert_eq!(metric("cuda.d2h.bytes"), staged as f64);
    drop(shared);
    drop(sock);
    assert!(child.wait().unwrap().success());

    let before = metric("net.register_failed");
    let probe = d.probe_imported_vram(0).unwrap();
    assert_eq!(probe, d.capabilities().rdma.unwrap().imported_vram[0]);
    assert_eq!(
        metric("net.register_failed") - before,
        if probe == ImportedVramRegistration::Unsupported {
            1.0
        } else {
            0.0
        }
    );
    eprintln!("imported VRAM registration: cross-process {cross_process:?}, self-import {probe:?}");
}

#[cfg(all(feature = "cuda", feature = "rdma"))]
#[test]
#[ignore = "run by network_connects_after_importing_device_memory in a child process"]
fn export_vmm_for_network_test() {
    use std::io::Read;
    use std::os::fd::{AsFd, AsRawFd};
    use std::os::unix::net::UnixStream;

    if std::env::var_os("KEEL_NET_VMM_CHILD").is_none() {
        return;
    }
    let sock = UnixStream::from(std::io::stdin().as_fd().try_clone_to_owned().unwrap());
    sock.set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let drv = keel_cuda::Driver::load(None).unwrap();
    let dev = keel_cuda::Device::open(&drv, 0).unwrap();
    let buf = dev.alloc_shareable_with(IPC_RDMA_LEN, true).unwrap();
    let share = dev.ipc_export(buf.ptr(), IPC_RDMA_LEN).unwrap();
    fdpass::send_fds(
        &sock,
        &share.desc.to_bytes(),
        &[share.fd.unwrap().as_raw_fd()],
    )
    .unwrap();
    assert_eq!(
        (&sock).read(&mut [0]).unwrap(),
        0,
        "wait for the import to be released"
    );
}

#[test]
fn versioned_remote_copy_returns_host_bytes_over_rdma() {
    const ENV: &str = "KEEL_GUARDED_CHILD";
    let len = 1 << 20;
    if let Some(dir) = std::env::var_os(ENV) {
        let dir = PathBuf::from(dir);
        let owner = net_fabric_with(net_config("guard-server", nics(), false)).unwrap();
        let arena = owner.alloc_host(len, HostOpts::default()).unwrap();
        bytes(&arena).copy_from_slice(&child_pattern(len));
        let desc = owner
            .export_guarded(&arena, move |offset, n, epoch, generation| {
                // Model an owner disappearing with a read accepted but no reply.
                if generation == 10 {
                    std::process::exit(42);
                }
                if (offset, n, epoch, generation) == (0, len, 3, 9) {
                    Some(Arc::new(()))
                } else {
                    None
                }
            })
            .unwrap();
        let info = (owner.capabilities().control.unwrap().to_string(), desc);
        std::fs::write(dir.join("info"), rmp_serde::to_vec(&info).unwrap()).unwrap();
        std::fs::rename(dir.join("info"), dir.join("ready")).unwrap();
        std::thread::sleep(Duration::from_secs(30));
        panic!("reader did not finish");
    }

    let Some(client) = net_fabric_with(net_config("guard-client", nics(), false)) else {
        return;
    };
    let dir = TempDir::new();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "versioned_remote_copy_returns_host_bytes_over_rdma",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(ENV, &dir.0)
        .spawn()
        .unwrap();
    let ready = dir.0.join("ready");
    let until = Instant::now() + Duration::from_secs(30);
    while !ready.exists() {
        assert!(
            Instant::now() < until && child.try_wait().unwrap().is_none(),
            "owner did not start"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    let (addr, desc): (String, RegionDesc) =
        rmp_serde::from_slice(&std::fs::read(ready).unwrap()).unwrap();
    let peer = client.connect(&addr.parse().unwrap()).unwrap();
    let remote = client.import(&peer, &desc).unwrap();
    let stage = client.alloc_host(len, HostOpts::default()).unwrap();
    let dst = Loc::span(&stage, 0, len);
    let raw = Transfer::new(Loc::span(&remote, 0, len), dst.clone());
    assert!(matches!(
        run(&client, moves(vec![raw], 0)).failed[0].error,
        Error::RegistrationInvalid(_)
    ));
    let read = |generation| {
        let transfer = Transfer::new(
            Loc::guarded_span(&remote, 0, len, 3, generation),
            dst.clone(),
        );
        let ticket = client.submit(
            Batch::new(vec![Op::remote_copy(peer.clone(), vec![transfer])]),
            SubmitOpts::default(),
        );
        ticket
            .wait_timeout(Duration::from_secs(10))
            .expect("unresolved guarded read")
    };
    assert_eq!(read(8).failed[0].error, Error::StaleRead);
    assert_ok(&read(9));
    assert!(bytes(&stage) == child_pattern(len));
    assert!(matches!(
        read(10).failed[0].error,
        Error::PeerUnreachable(_)
    ));
    assert_eq!(child.wait().unwrap().code(), Some(42));
}

#[test]
fn workload_change_reimports_same_address_with_new_registration() {
    let Some((p, d, mut peer)) = pair() else {
        return;
    };
    let addr = PeerAddr::Tcp(p.capabilities().control.unwrap());
    let reverse = PeerAddr::Tcp(d.capabilities().control.unwrap());
    let size = 1 << 16;
    let mut allocation = vec![0u8; size];
    let ptr = allocation.as_mut_ptr();
    let owner = Arc::new(allocation);
    let local = d.alloc_host(size as u64, HostOpts::default()).unwrap();
    for generation in 0..3 {
        let back = p.connect(&reverse).unwrap();
        // SAFETY: the owner retains a fixed allocation for all generations.
        // No Rust reader aliases the bytes while the registration is used.
        let r =
            unsafe { p.register_host(ptr, size as u64, HostOpts::default(), Some(owner.clone())) }
                .unwrap();
        let remote = imported(&p, &d, &peer, &r);
        let reverse_remote = imported(&d, &p, &back, &local);
        bytes(&r).fill(11 + generation);
        assert_ok(&run(
            &d,
            single(
                Loc::span(&remote, 0, size as u64),
                Loc::span(&local, 0, size as u64),
            ),
        ));
        assert_eq!(bytes(&local), bytes(&r));
        drop(reverse_remote);
        drop(r);
        p.disconnect_peers();
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            let probe = run(&d, Batch::new(vec![Op::notify(peer.clone(), vec![1])]));
            if !probe.failed.is_empty() {
                break;
            }
            assert!(
                Instant::now() < until,
                "stale connection still accepting work"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !run(
                &d,
                single(Loc::span(&remote, 0, 16), Loc::span(&local, 0, 16))
            )
            .failed
            .is_empty()
        );
        peer = d.connect(&addr).unwrap();
    }
}

#[test]
fn registration_replacement_preserves_other_live_keys_without_disconnect() {
    let Some((p, d, peer)) = pair() else { return };
    let mut allocation = vec![0u8; 1 << 18];
    let ptr = allocation.as_mut_ptr();
    let owner = Arc::new(allocation);
    let permanent = p.alloc_host(4096, HostOpts::default()).unwrap();
    bytes(&permanent).fill(51);
    let other = imported(&p, &d, &peer, &permanent);
    let local = d.alloc_host(4096, HostOpts::default()).unwrap();
    for generation in 0..4 {
        // SAFETY: the owner keeps the buffer mapped and no alias accesses it
        // until the transfer completes and the previous registration retires.
        let r = unsafe {
            p.register_host(
                ptr,
                65536 << (generation % 2),
                HostOpts::default(),
                Some(owner.clone()),
            )
        }
        .unwrap();
        bytes(&r).fill(11 + generation);
        let desc = p.export(&r).unwrap();
        let remote = d.import(&peer, &desc).unwrap();
        assert_ok(&run(
            &d,
            single(Loc::span(&remote, 0, 4096), Loc::span(&local, 0, 4096)),
        ));
        assert_eq!(bytes(&local), &bytes(&r)[..4096]);
        drop(r);
        assert!(matches!(
            d.import(&peer, &desc),
            Err(Error::RegistrationInvalid(_))
        ));
        assert_ok(&run(
            &d,
            single(Loc::span(&other, 0, 4096), Loc::span(&local, 0, 4096)),
        ));
        assert_eq!(bytes(&local), bytes(&permanent));
    }
}

#[test]
#[cfg(feature = "rdma-mock")]
fn rail_repair_preserves_imports_from_another_connection() {
    let socket = std::env::temp_dir().join(format!("keel-repair-{}.sock", std::process::id()));
    let mut config = net_config("two", vec!["mock".to_string()], false);
    config.control.as_mut().unwrap().unix = Some(socket.clone());
    let Some(p) = net_fabric_with(config) else {
        return;
    };
    let Some(d) = net_fabric_with(net_config("use-two", vec!["mock".to_string()], false)) else {
        return;
    };
    let tcp = d
        .connect(&PeerAddr::Tcp(p.capabilities().control.unwrap()))
        .unwrap();
    let unix = d.connect(&PeerAddr::Unix(socket)).unwrap();
    let a = p.alloc_host(4096, HostOpts::default()).unwrap();
    let b = p.alloc_host(4096, HostOpts::default()).unwrap();
    bytes(&a).fill(31);
    bytes(&b).fill(32);
    let first = imported(&p, &d, &tcp, &a);
    let second = imported(&p, &d, &unix, &b);
    let local = d.alloc_host(4096, HostOpts::default()).unwrap();
    let read = |remote: &RemoteRegion| {
        run(
            &d,
            single(Loc::span(remote, 0, 4096), Loc::span(&local, 0, 4096)),
        )
    };
    assert_ok(&read(&second));
    d.break_nic("mock");
    assert!(!read(&first).is_ok());
    std::thread::sleep(keel_transport::RDMA_REPAIR_AFTER);
    assert_ok(&read(&first));
    assert_eq!(bytes(&local), bytes(&a));
    assert_ok(&read(&second));
    assert_eq!(bytes(&local), bytes(&b));
}

/// Match the managed allocation direction: RDMA touches the owner's VA and
/// the engine sees the same physical allocation through imported CUDA handles.
#[cfg(all(feature = "cuda", feature = "rdma"))]
#[test]
fn segmented_owner_republishes_only_live_vmm_keys() {
    if std::env::var_os("KEEL_TEST_GPU").is_none() {
        return;
    }
    let Some((owner, client, peer)) = pair() else {
        return;
    };
    let driver = keel_cuda::Driver::load(None).unwrap();
    let dev = keel_cuda::Device::open(&driver, 0).unwrap();
    let g = dev.shareable_granularity(true).unwrap();
    let len = 4 * g;
    let planes = [0, 2 * g].map(|va_offset| keel_cuda::PlaneSpan {
        va_offset,
        base_len: g,
        ext_len: g,
    });
    let host = client.alloc_host(len, HostOpts::default()).unwrap();
    let check = dev.alloc(g).unwrap();
    for isolate_base in [false, true] {
        let va = Arc::new(dev.alloc_segmented_vmm(len, &planes, false, true).unwrap());
        // SAFETY: va owns exactly these mappings. Each extension stays mapped
        // through the last DMA, engine import and registration release receipt.
        let register = |base: Option<&Region>| unsafe {
            owner.register_device_segmented(
                0,
                va.ptr(),
                len,
                &va.active_segments(),
                va.clone(),
                true,
                base,
            )
        };
        let base = register(None).unwrap();
        let old = imported(&owner, &client, &peer, &base);
        let hole = single(Loc::span(&old, g, g), Loc::span(&host, 0, g));
        assert!(!run(&client, hole).is_ok());
        let mut previous: Option<RemoteRegion> = None;
        for cycle in 0..3 {
            let exports = va.map_extension_planes().unwrap();
            let alias = dev.ipc_import(&exports[0]).unwrap();
            let view = register(Some(&base)).unwrap();
            let target = imported(&owner, &client, &peer, &view);
            if let Some(stale) = previous.take() {
                assert!(!stale.is_live());
                assert!(
                    !run(
                        &client,
                        single(Loc::span(&stale, g, g), Loc::span(&host, 0, g))
                    )
                    .is_ok()
                );
            }
            let value = 17 + cycle;
            bytes(&host).fill(value);
            assert_ok(&run(
                &client,
                single(Loc::span(&host, 0, len), Loc::span(&target, 0, len)),
            ));
            // SAFETY: the completed write covers this plane, both allocations
            // are live and the synchronous read follows stream completion.
            unsafe {
                dev.d2d_async(check.ptr(), alias.ptr(), g, 0).unwrap();
            }
            dev.synchronize().unwrap();
            let mut got = vec![0; g as usize];
            check.read(0, &mut got).unwrap();
            assert!(got.iter().all(|&v| v == value));
            bytes(&host).fill(0);
            assert_ok(&run(
                &client,
                single(Loc::span(&old, 2 * g, g), Loc::span(&host, 0, g)),
            ));
            assert!(bytes(&host)[..g as usize].iter().all(|&v| v == value));
            if cycle == 2 {
                if isolate_base {
                    base.mark_quarantined();
                } else {
                    view.mark_quarantined();
                }
                assert!(view.is_quarantined() && base.is_quarantined());
                assert!(register(Some(&base)).is_err());
                assert!(owner.export(&view).is_err());
            }
            drop(alias);
            drop(exports);
            let released = view.released_probe();
            drop(view);
            assert!(released());
            va.unmap_extension().unwrap();
            previous = Some(target);
        }
    }
}

/// Withhold one peer's replies behind a TCP proxy. The origin must still
/// service another peer on the same NIC before releasing the blocked peer.
#[cfg(feature = "rdma-mock")]
#[test]
fn delayed_peer_does_not_starve_another_peer_on_the_same_rail() {
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    let make = |name| {
        let mut cfg = net_config(name, vec!["mock".into()], false);
        cfg.rdma.as_mut().unwrap().inflight_per_rail = 4;
        net_fabric_with(cfg).unwrap()
    };
    let client = make("sender");
    let slow = make("slow");
    let fast = make("fast");
    let proxy = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = proxy.local_addr().unwrap();
    let target = slow.capabilities().control.unwrap();
    let pause = Arc::new(AtomicBool::new(false));
    let flag = pause.clone();
    let (tx, blocked) = mpsc::channel();
    let (resume, rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let (mut a, _) = proxy.accept().unwrap();
        let mut b = TcpStream::connect(target).unwrap();
        let mut reader = a.try_clone().unwrap();
        let mut writer = b.try_clone().unwrap();
        let relay = std::thread::spawn(move || {
            let _ = std::io::copy(&mut reader, &mut writer);
            let _ = writer.shutdown(Shutdown::Both);
        });
        let mut buf = [0; 8192];
        while let Ok(n) = b.read(&mut buf) {
            if n == 0 {
                break;
            }
            if flag.swap(false, Ordering::AcqRel) {
                tx.send(()).unwrap();
                rx.recv_timeout(Duration::from_secs(6)).unwrap();
            }
            if a.write_all(&buf[..n]).is_err() {
                break;
            }
        }
        let _ = a.shutdown(Shutdown::Both);
        relay.join().unwrap();
    });
    let tcp = client.connect(&PeerAddr::Tcp(addr)).unwrap();
    let peer = client
        .connect(&PeerAddr::Tcp(fast.capabilities().control.unwrap()))
        .unwrap();
    let size = 2 << 20;
    let source = slow.alloc_host(size, Default::default()).unwrap();
    let alternate = fast.alloc_host(4096, Default::default()).unwrap();
    let first = imported(&slow, &client, &tcp, &source);
    let second = imported(&fast, &client, &peer, &alternate);
    let dst = client.alloc_host(size, Default::default()).unwrap();
    let other = client.alloc_host(4096, Default::default()).unwrap();
    bytes(&source).fill(19);
    bytes(&alternate).fill(91);
    for _ in 0..2 {
        pause.store(true, Ordering::Release);
        let pending = client.submit(
            single(Loc::span(&first, 0, size), Loc::span(&dst, 0, size)),
            SubmitOpts::default(),
        );
        blocked.recv_timeout(Duration::from_secs(3)).unwrap();
        let urgent = client.submit(
            single(Loc::span(&second, 0, 4096), Loc::span(&other, 0, 4096)),
            SubmitOpts {
                priority: Priority::Expedited,
                ..Default::default()
            },
        );
        let completed = urgent.wait_timeout(Duration::from_secs(2));
        assert!(pending.try_get().is_none());
        resume.send(()).unwrap();
        assert_ok(&pending.wait());
        assert_ok(&completed.expect("healthy peer was blocked by a stalled connection"));
        assert_eq!(bytes(&other), bytes(&alternate));
        assert_eq!(bytes(&dst), bytes(&source));
        bytes(&dst).fill(0);
        bytes(&other).fill(0);
    }
    client.disconnect_peers();
    worker.join().unwrap();
}
