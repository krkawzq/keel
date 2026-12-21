//! Remote semantics over loopback peers: export and import, one-sided read
//! and write, fan-out with remote destinations, inline and fill sources,
//! RemoteCopy, Notify, slice exports, and the failures a peer can cause.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::*;
use keel_transport::*;

fn pair() -> (Arc<Fabric>, Arc<Fabric>, Peer) {
    let (p, d) = (fabric("prefill"), fabric("decode"));
    let peer = d
        .connect(&format!("loopback:{}", p.name()).parse().unwrap())
        .unwrap();
    (p, d, peer)
}

/// The decode side imports a host region of the prefill side.
fn imported(p: &Fabric, d: &Fabric, peer: &Peer, r: &Region) -> RemoteRegion {
    let desc = RegionDesc::from_bytes(&p.export(r).unwrap().to_bytes()).unwrap();
    d.import(peer, &desc).unwrap()
}

#[test]
fn one_sided_reads_and_writes_match_a_model() {
    let (p, d, peer) = pair();
    let size: u64 = 2 << 20;
    let remote_mem = p.alloc_host(size, HostOpts::default()).unwrap();
    let local = d.alloc_host(size, HostOpts::default()).unwrap();
    let remote = imported(&p, &d, &peer, &remote_mem);
    assert_eq!(remote.len(), size);
    let mut rng = Rng::new(20);
    rng.fill(bytes(&remote_mem));
    rng.fill(bytes(&local));
    let mut models = [bytes(&local).to_vec(), bytes(&remote_mem).to_vec()];
    let refs = [RegionRef::from(&local), RegionRef::from(&remote)];
    for round in 0..40u64 {
        // Even rounds read (remote → local), odd rounds write.
        let (s, t) = if round % 2 == 0 { (1, 0) } else { (0, 1) };
        let k = rng.range(1, 4);
        let window = size / k;
        let transfers: Vec<Transfer> = (0..k)
            .map(|i| {
                let len = rng.range(0, 300 << 10).min(window);
                Transfer::new(
                    random_src(&mut rng, &refs[s], size, len, 1),
                    random_dst(&mut rng, &refs[t], i * window, (i + 1) * window, len, 1),
                )
            })
            .collect();
        assert_ok(&run(&d, moves(transfers.clone(), round)));
        for tr in &transfers {
            let data = gather(&models[s], &tr.src);
            scatter(&mut models[t], &tr.dsts[0], &data);
        }
        assert!(
            bytes(&local) == models[0].as_slice() && bytes(&remote_mem) == models[1].as_slice(),
            "round {round}"
        );
    }
}

/// Fan-out mixing local and remote destinations, and inline and fill
/// sources written one-sided.
#[test]
fn fan_out_and_plain_sources_reach_the_peer() {
    let (p, d, peer) = pair();
    let size: u64 = 1 << 20;
    let target = p.alloc_host(size, HostOpts::default()).unwrap();
    let remote = imported(&p, &d, &peer, &target);
    let (src, local) = (
        d.alloc_host(size, HostOpts::default()).unwrap(),
        d.alloc_host(size, HostOpts::default()).unwrap(),
    );
    Rng::new(21).fill(bytes(&src));
    let pages: Vec<u32> = (0..64).rev().collect();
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
            Transfer::fill(0x5A, Loc::span(&remote, size / 2, 1000)),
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
        bytes(&target)[(size / 2) as usize..(size / 2 + 1000) as usize]
            .iter()
            .all(|&b| b == 0x5A)
    );

    // A destination that fails alone (the peer dropped the region, which a
    // loopback peer notices when the copy runs) is reported alone.
    let t = Transfer::fanout(
        Loc::span(&src, 0, 4096),
        vec![Loc::span(&local, 8192, 4096), Loc::span(&remote, 0, 4096)],
    );
    drop(target);
    let c = run(&d, moves(vec![t], 1));
    assert_eq!(c.status, Status::Partial, "{c:?}");
    assert_eq!(kinds(&c), vec![(0, 0, Some(1), "registration_invalid")]);
    assert!(bytes(&local)[8192..12288] == bytes(&src)[..4096]);
}

#[test]
fn notify_follows_the_writes_it_depends_on() {
    let (p, d, peer) = pair();
    let target = p.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let remote = imported(&p, &d, &peer, &target);
    let src = d.alloc_host(1 << 20, HostOpts::default()).unwrap();
    Rng::new(22).fill(bytes(&src));
    let expect = bytes(&src).to_vec();
    let waiter = {
        let p = p.clone();
        std::thread::spawn(move || {
            let n = p
                .wait_notification(Some(Duration::from_secs(10)))
                .expect("notification");
            // The write is complete when the notification arrives.
            (n, bytes(&target).to_vec())
        })
    };
    let mut batch = Batch::default();
    batch.push(Op::moves(vec![Transfer::new(
        Loc::span(&src, 0, 1 << 20),
        Loc::span(&remote, 0, 1 << 20),
    )]));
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
    assert!(seen == expect);
    assert!(p.drain_notifications().is_empty());
    assert!(
        p.wait_notification(Some(Duration::from_millis(1)))
            .is_none()
    );

    // A failed write skips the notifications that depend on it; one that
    // does not depend on it is delivered.
    let mut batch = Batch::default();
    let w = batch.push(Op::moves(vec![Transfer::new(
        Loc::span(&src, 0, 16),
        Loc::span(&remote, (1 << 20) - 8, 16),
    )]));
    batch.push(Op::notify(peer.clone(), b"never".to_vec()).after(&[w]));
    batch.notify_after_all(peer.clone(), b"neither".to_vec());
    batch.push(Op::notify(peer.clone(), b"free".to_vec()));
    let c = run(&d, batch);
    assert_eq!(c.status, Status::Partial);
    assert_eq!(
        kinds(&c),
        vec![
            (0, 0, None, "invalid"),
            (1, 0, None, "skipped"),
            (2, 0, None, "skipped")
        ]
    );
    let got: Vec<Vec<u8>> = p
        .drain_notifications()
        .into_iter()
        .map(|n| n.payload)
        .collect();
    assert_eq!(got, vec![b"free".to_vec()]);

    // Notifications alone reach the peer in batch order.
    let c = run(
        &d,
        Batch::new(
            (0..20u8)
                .map(|i| Op::notify(peer.clone(), vec![i]))
                .collect(),
        ),
    );
    assert_ok(&c);
    let mut pfd = libc::pollfd {
        fd: p.notification_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    assert_eq!(unsafe { libc::poll(&mut pfd, 1, 1000) }, 1);
    let got: Vec<Vec<u8>> = p
        .drain_notifications()
        .into_iter()
        .map(|n| n.payload)
        .collect();
    assert_eq!(got, (0..20u8).map(|i| vec![i]).collect::<Vec<_>>());
}

/// An exported slice gives the peer its range only.
#[test]
fn exported_slices_bound_the_peer() {
    let (p, d, peer) = pair();
    let whole = p.alloc_host(1 << 20, HostOpts::default()).unwrap();
    Rng::new(23).fill(bytes(&whole));
    let s = whole.slice(64 << 10, 64 << 10).unwrap();
    let remote = imported(&p, &d, &peer, &s);
    assert_eq!(remote.len(), 64 << 10);
    let local = d.alloc_host(1 << 20, HostOpts::default()).unwrap();
    assert_ok(&run(
        &d,
        single(
            Loc::span(&remote, 0, 64 << 10),
            Loc::span(&local, 0, 64 << 10),
        ),
    ));
    assert!(bytes(&local)[..64 << 10] == bytes(&whole)[64 << 10..128 << 10]);
    let c = run(
        &d,
        single(
            Loc::span(&remote, 1, 64 << 10),
            Loc::span(&local, 0, 64 << 10),
        ),
    );
    assert!(matches!(c.failed[0].error, Error::Invalid(_)), "{c:?}");
    let c = run(
        &d,
        single(
            Loc::span(&local, 0, 4096),
            Loc::span(&remote, (64 << 10) - 4095, 4096),
        ),
    );
    assert!(matches!(c.failed[0].error, Error::Invalid(_)), "{c:?}");
    let parent = imported(&p, &d, &peer, &whole);
    let t = Transfer::fanout(
        Loc::span(&local, 0, 4096),
        vec![
            Loc::span(&parent, 64 << 10, 4096),
            Loc::span(&remote, 512, 4096),
        ],
    );
    assert_eq!(
        kinds(&run(&d, moves(vec![t], 0))),
        vec![(0, 0, None, "invalid")]
    );
    // Dropping the slice ends the export though the region lives on.
    drop(s);
    let c = run(
        &d,
        single(Loc::span(&remote, 0, 16), Loc::span(&local, 0, 16)),
    );
    assert!(
        matches!(c.failed[0].error, Error::RegistrationInvalid(_)),
        "{c:?}"
    );
}

#[test]
fn remote_copy_reaches_peer_files() {
    let dir = TempDir::new();
    let (p, d, peer) = pair();
    let size: u64 = 1 << 20;
    let file = open_file(&p, &dir.file("peer.bin"), size);
    let peer_host = p.alloc_host(size, HostOpts::default()).unwrap();
    Rng::new(22).fill(bytes(&peer_host));
    assert_ok(&run(
        &p,
        single(Loc::span(&peer_host, 0, size), Loc::span(&file, 0, size)),
    ));
    let remote_file = imported(&p, &d, &peer, &file);
    let remote_host = imported(&p, &d, &peer, &peer_host);
    let local = d.alloc_host(size, HostOpts::default()).unwrap();

    // A remote file is not one-sided.
    let c = run(
        &d,
        single(Loc::span(&remote_file, 0, 4096), Loc::span(&local, 0, 4096)),
    );
    assert!(matches!(c.failed[0].error, Error::Invalid(_)));

    // Peer file → local pages (the peer stages and writes into us).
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

    // Local → peer file, peer host → peer file, a fan-out to the peer file
    // and a local region, inline and fill sources, and bad transfers.
    Rng::new(24).fill(bytes(&local));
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
    assert_eq!(c.status, Status::Partial);
    assert_eq!(
        kinds(&c),
        vec![(0, 2, None, "invalid"), (0, 3, None, "invalid")]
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

#[test]
fn dropped_regions_and_peers_fail_cleanly() {
    let (p, d, peer) = pair();
    let r = p.alloc_host(1 << 16, HostOpts::default()).unwrap();
    let desc = p.export(&r).unwrap();
    let remote = d.import(&peer, &desc).unwrap();
    let local = d.alloc_host(1 << 16, HostOpts::default()).unwrap();
    assert_ok(&run(
        &d,
        single(Loc::span(&remote, 0, 100), Loc::span(&local, 0, 100)),
    ));

    // Import checks the owner and that the region is exported.
    let mut wrong = desc.clone();
    wrong.owner = "someone-else".into();
    assert!(matches!(d.import(&peer, &wrong), Err(Error::Invalid(_))));
    let unexported = p.alloc_host(4096, HostOpts::default()).unwrap();
    let mut guess = desc.clone();
    guess.id = unexported.id();
    guess.len = 4096;
    assert!(matches!(
        d.import(&peer, &guess),
        Err(Error::RegistrationInvalid(_))
    ));
    // Regions of another fabric cannot be exported.
    assert!(matches!(p.export(&local), Err(Error::Invalid(_))));
    // Relay uses a staging slot and still checks every pair for aliasing.
    bytes(&r)[..10].fill(77);
    assert_ok(&run(
        &d,
        single(Loc::span(&remote, 0, 10), Loc::span(&remote, 100, 10)),
    ));
    assert_eq!(&bytes(&r)[100..110], &[77; 10]);
    bytes(&r)[..10].fill(88);
    let t = Transfer::fanout(
        Loc::span(&remote, 0, 10),
        vec![Loc::span(&local, 0, 10), Loc::span(&remote, 100, 10)],
    );
    assert_ok(&run(&d, moves(vec![t], 0)));
    assert_eq!(&bytes(&r)[100..110], &[88; 10]);
    assert_eq!(&bytes(&local)[..10], &[88; 10]);
    let c = run(
        &d,
        single(Loc::span(&remote, 0, 10), Loc::span(&remote, 9, 10)),
    );
    assert!(matches!(c.failed[0].error, Error::Invalid(_)));
    // A RemoteCopy needs an end on the peer.
    let t = Transfer::new(Loc::span(&local, 0, 10), Loc::span(&local, 100, 10));
    let c = run(
        &d,
        Batch::new(vec![Op::remote_copy(
            peer.clone(),
            vec![t, Transfer::fill(1, Loc::span(&local, 200, 10))],
        )]),
    );
    assert_eq!(
        kinds(&c),
        vec![(0, 0, None, "invalid"), (0, 1, None, "invalid")]
    );

    drop(r);
    let c = run(
        &d,
        single(Loc::span(&remote, 0, 100), Loc::span(&local, 0, 100)),
    );
    assert!(
        matches!(c.failed[0].error, Error::RegistrationInvalid(_)),
        "{c:?}"
    );
    assert!(matches!(
        d.import(&peer, &desc),
        Err(Error::RegistrationInvalid(_))
    ));

    let r2 = p.alloc_host(1 << 16, HostOpts::default()).unwrap();
    let remote2 = imported(&p, &d, &peer, &r2);
    let name = p.name().to_string();
    drop(p);
    let c = run(
        &d,
        single(Loc::span(&local, 0, 100), Loc::span(&remote2, 0, 100)),
    );
    assert!(
        matches!(c.failed[0].error, Error::PeerUnreachable(_)),
        "{c:?}"
    );
    let c = run(&d, Batch::new(vec![Op::notify(peer.clone(), vec![1])]));
    assert!(matches!(c.failed[0].error, Error::PeerUnreachable(_)));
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
    assert!(matches!(c.failed[0].error, Error::PeerUnreachable(_)));
    assert!(matches!(
        d.connect(&PeerAddr::Loopback(name)),
        Err(Error::PeerUnreachable(_))
    ));
    assert!(matches!(
        d.connect(&"127.0.0.1:9".parse().unwrap()),
        Err(Error::PeerUnreachable(_))
    ));
}

#[test]
fn fabric_names_are_unique() {
    let a = fabric("unique");
    let again = Fabric::new(config(a.name()));
    assert!(matches!(again, Err(Error::Invalid(_))));
    let name = a.name().to_string();
    drop(a);
    Fabric::new(config(&name)).unwrap();
}

#[test]
fn imports_and_operations_are_scoped_to_the_connecting_fabric() {
    let (p, d, peer) = pair();
    let other = fabric("other");
    let mem = p.alloc_host(4096, HostOpts::default()).unwrap();
    let desc = p.export(&mem).unwrap();
    let remote = d.import(&peer, &desc).unwrap();
    let changed = RegionDesc {
        addr: desc.addr + 1,
        ..desc.clone()
    };
    assert!(matches!(
        d.import(&peer, &changed),
        Err(Error::RegistrationInvalid(_))
    ));
    let overflow = RegionDesc {
        addr: u64::MAX,
        ..desc.clone()
    };
    assert!(matches!(d.import(&peer, &overflow), Err(Error::Invalid(_))));
    assert!(matches!(other.import(&peer, &desc), Err(Error::Invalid(_))));
    let fill = Transfer::fill(1, Loc::span(&remote, 0, 64));
    let batch = Batch::new(vec![
        Op::moves(vec![fill.clone()]),
        Op::remote_copy(peer.clone(), vec![fill]),
        Op::notify(peer, vec![42]),
    ]);
    let c = run(&other, batch);
    assert_eq!(c.status, Status::Failed);
    assert!(
        c.failed
            .iter()
            .all(|f| matches!(f.error, Error::Invalid(_)))
    );
    assert!(p.drain_notifications().is_empty());
    assert!(bytes(&mem).iter().all(|&b| b == 0));
}

#[test]
fn remote_copy_keeps_the_only_destination_handle_through_staging() {
    let (p, d, peer) = pair();
    let dir = TempDir::new();
    let size = 64 * CHUNK;
    let file = open_file(&p, &dir.file("staged.bin"), size);
    assert_ok(&run(
        &p,
        moves(vec![Transfer::fill(33, Loc::span(&file, 0, size))], 0),
    ));
    let remote = imported(&p, &d, &peer, &file);
    let dst = d
        .alloc_host(
            size,
            HostOpts {
                shareable: true,
                ..HostOpts::default()
            },
        )
        .unwrap();
    let check = d
        .import_host(d.share_host(&dst).unwrap(), size, HostOpts::default())
        .unwrap();
    let t = Transfer::new(Loc::span(remote, 0, size), Loc::span(dst, 0, size));
    assert_ok(&run(&d, Batch::new(vec![Op::remote_copy(peer, vec![t])])));
    assert!(bytes(&check).iter().all(|&b| b == 33));
}
