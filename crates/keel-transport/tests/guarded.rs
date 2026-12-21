//! Exercise guarded peer reads through the actual loopback and socket executors.
mod common;

use common::{assert_ok, bytes, config, fabric, run};
use keel_transport::*;
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const EPOCH: u64 = 20;
const OFFSET: u64 = 48;
const SIZE: u64 = 64;
const WAIT: Duration = Duration::from_secs(5);

fn copy(peer: &Peer, transfers: Vec<Transfer>) -> Batch {
    Batch::new(vec![Op::remote_copy(peer.clone(), transfers)])
}

fn guarded(region: &RemoteRegion, generation: u64) -> Loc {
    Loc::guarded_span(region, OFFSET, SIZE, EPOCH, generation)
}

fn tcp_pair(name: &str) -> (Arc<Fabric>, Arc<Fabric>, Peer) {
    let owner = Fabric::new(FabricConfig {
        control: Some(ControlConfig {
            listen: Some("127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        }),
        ..config(name)
    })
    .unwrap();
    let client = fabric("guard-reader");
    let peer = client
        .connect(&PeerAddr::Tcp(owner.capabilities().control.unwrap()))
        .unwrap();
    (owner, client, peer)
}

#[test]
fn guarded_span_rejects_stale_and_unversioned_access_per_transfer() {
    let server = fabric("loopback-owner");
    let client = fabric("loopback-client");
    let peer = client
        .connect(&PeerAddr::Loopback(server.name().into()))
        .unwrap();
    for (server, client, peer) in [(server, client, peer), tcp_pair("tcp-guard-owner")] {
        let arena = server
            .alloc_host(
                4096,
                HostOpts {
                    shareable: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let alias = arena.slice(OFFSET, SIZE).unwrap();
        let version = Arc::new(Mutex::new(9));
        let current = version.clone();
        let desc = server
            .export_guarded(&arena, move |offset, len, epoch, generation| {
                if (offset, len, epoch, generation)
                    == (OFFSET, SIZE, EPOCH, *current.lock().unwrap())
                {
                    Some(Arc::new(()))
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(desc.addr, 0);
        assert!(server.export(&arena).is_err());
        assert!(server.export_local(&alias).is_err());
        assert!(server.share_host(&arena).is_err());
        assert!(server.export_guarded(&arena, |_, _, _, _| None).is_err());
        let remote = client.import(&peer, &desc).unwrap();

        // Construct a delayed request before the slot is recycled.
        let stale = guarded(&remote, 9);
        *version.lock().unwrap() = 10;
        bytes(&arena).fill(0x42);
        // Both ends on the TCP server, so no RDMA rail is required.
        let dst = server.alloc_host(4096, HostOpts::default()).unwrap();
        let public = server.export(&dst).unwrap();
        assert!(server.export_guarded(&dst, |_, _, _, _| None).is_err());
        let out = client.import(&peer, &public).unwrap();
        let dest = |i| Loc::span(&out, i * SIZE, SIZE);
        let transfers = vec![
            Transfer::new(stale, dest(0)),
            Transfer::new(Loc::span(&remote, OFFSET, SIZE), dest(1)),
            Transfer::new(guarded(&remote, 10), dest(2)),
            Transfer::new(
                Loc::guarded_span(&remote, OFFSET, SIZE, EPOCH - 1, 10),
                dest(3),
            ),
            Transfer::new(
                Loc::guarded_span(&remote, OFFSET + 1, SIZE, EPOCH, 10),
                dest(4),
            ),
            Transfer::fill(0, Loc::span(&remote, OFFSET, SIZE)),
            Transfer::fill(0, guarded(&remote, 10)),
            Transfer::new(guarded(&remote, 10).slice(1, SIZE), dest(5)),
            Transfer::new(guarded(&out, 10), dest(6)),
        ];
        let c = run(&client, copy(&peer, transfers));
        assert_eq!(c.status, Status::Partial, "{c:?}");
        assert_eq!(
            c.failed.iter().map(|f| f.transfer).collect::<Vec<_>>(),
            [0, 1, 3, 4, 5, 6, 7, 8]
        );
        assert_eq!(c.failed[0].error, Error::StaleRead);
        assert!(matches!(c.failed[1].error, Error::RegistrationInvalid(_)));
        assert_eq!(c.failed[2].error, Error::StaleRead);
        let mut expected = vec![0; 4096];
        expected[128..192].fill(0x42);
        // This test also inspects the server's local allocation. Synchronize
        // with its workers directly before accessing their raw destination.
        assert!(server.wait_idle(WAIT));
        assert_eq!(bytes(&dst), expected);
        assert!(bytes(&arena).iter().all(|b| *b == 0x42));

        let local = client.alloc_host(SIZE, HostOpts::default()).unwrap();
        let raw = Loc::span(&remote, OFFSET, SIZE);
        for source in [raw.clone(), guarded(&remote, 10)] {
            let op = Op::moves(vec![
                Transfer::new(source, Loc::span(&local, 0, SIZE)),
                Transfer::fill(0, raw.clone()),
            ]);
            assert_eq!(run(&client, Batch::new(vec![op])).failed.len(), 2);
        }
    }
}

#[test]
fn source_is_pinned_until_completion_including_validation_failure() {
    let owner = fabric("guard-pins");
    let client = fabric("guard-reader");
    let peer = client
        .connect(&PeerAddr::Loopback(owner.name().into()))
        .unwrap();
    let arena = owner.alloc_host(4096, Default::default()).unwrap();
    let pin = Arc::new(());
    let marker = pin.clone();
    let desc = owner
        .export_guarded(&arena, move |_, _, _, generation| {
            if generation == 2 {
                // The first source must remain pinned even while other spans in
                // the batch are being decoded, before any data movement begins.
                assert_eq!(Arc::strong_count(&marker), 3);
            }
            Some(marker.clone())
        })
        .unwrap();
    let src = client.import(&peer, &desc).unwrap();
    let dst = client.alloc_host(4096, Default::default()).unwrap();
    for len in [SIZE, SIZE - 1] {
        let c = run(
            &client,
            copy(
                &peer,
                vec![
                    Transfer::new(guarded(&src, 1), Loc::span(&dst, 0, len)),
                    Transfer::new(guarded(&src, 2), Loc::span(&dst, SIZE, len)),
                ],
            ),
        );
        assert_eq!(c.is_ok(), len == SIZE, "{c:?}");
        if len != SIZE {
            assert!(
                c.failed
                    .iter()
                    .all(|e| matches!(e.error, Error::Invalid(_))),
                "{c:?}"
            );
        }
        let until = Instant::now() + WAIT;
        while Arc::strong_count(&pin) != 2 {
            assert!(Instant::now() < until, "pin leaked");
            std::thread::yield_now();
        }
    }
}

#[test]
fn guarded_timeout_waits_for_peer_before_completion() {
    let (owner, client, peer) = tcp_pair("guard-held");
    let arena = owner.alloc_host(4096, Default::default()).unwrap();
    let (entered, started) = mpsc::channel();
    let (resume, wait) = mpsc::channel();
    let wait = Mutex::new(wait);
    let desc = owner
        .export_guarded(&arena, move |_, _, _, _| {
            entered.send(()).unwrap();
            wait.lock().unwrap().recv_timeout(WAIT).unwrap();
            Some(Arc::new(()))
        })
        .unwrap();
    let src = client.import(&peer, &desc).unwrap();
    let dst = owner.alloc_host(SIZE, Default::default()).unwrap();
    let out = client.import(&peer, &owner.export(&dst).unwrap()).unwrap();
    let deadline = Instant::now() + Duration::from_millis(250);
    let ticket = client.submit(
        copy(
            &peer,
            vec![Transfer::new(guarded(&src, 1), Loc::span(&out, 0, SIZE))],
        ),
        SubmitOpts {
            deadline: Some(deadline),
            ..Default::default()
        },
    );
    started.recv_timeout(WAIT).unwrap();
    let waiting = deadline.saturating_duration_since(Instant::now()) + Duration::from_millis(50);
    assert!(ticket.wait_timeout(waiting).is_none());
    resume.send(()).unwrap();
    assert_eq!(ticket.wait_timeout(WAIT).unwrap().status, Status::TimedOut);
}

#[test]
fn unix_reader_uses_shareable_staging_across_processes() {
    const SOCKET: &str = "KEEL_GUARD_TEST_SOCKET";
    if let Some(path) = std::env::var_os(SOCKET) {
        let client = fabric("guard-unix-client");
        let mut buf = vec![];
        std::io::stdin().read_to_end(&mut buf).unwrap();
        let peer = client.connect(&PeerAddr::Unix(path.into())).unwrap();
        let remote = client
            .import(&peer, &RegionDesc::from_bytes(&buf).unwrap())
            .unwrap();
        let stage = client
            .alloc_host(
                4096,
                HostOpts {
                    shareable: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let read = |generation| {
            run(
                &client,
                copy(
                    &peer,
                    vec![Transfer::new(
                        guarded(&remote, generation),
                        Loc::span(&stage, 16, SIZE),
                    )],
                ),
            )
        };
        assert_eq!(read(5).failed[0].error, Error::StaleRead);
        assert!(bytes(&stage).iter().all(|b| *b == 0));
        assert_ok(&read(6));
        assert_eq!(&bytes(&stage)[16..80], &[0xa9; 64]);
        return;
    }

    let path = std::env::temp_dir().join(format!("keel-guard-{}.sock", std::process::id()));
    let owner = Fabric::new(FabricConfig {
        control: Some(ControlConfig {
            unix: Some(path.clone()),
            ..Default::default()
        }),
        ..config("guard-unix-server")
    })
    .unwrap();
    let arena = owner.alloc_host(4096, Default::default()).unwrap();
    bytes(&arena)[48..112].fill(0xa9);
    let desc = owner
        .export_guarded(&arena, |offset, len, epoch, generation| {
            if (offset, len, epoch, generation) == (OFFSET, SIZE, EPOCH, 6) {
                Some(Arc::new(()))
            } else {
                None
            }
        })
        .unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "unix_reader_uses_shareable_staging_across_processes",
            "--nocapture",
        ])
        .env(SOCKET, path)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&desc.to_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success());
}
