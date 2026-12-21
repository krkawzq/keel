//! Resource bounds, completion and reclamation under backpressure.

mod common;

use common::*;
use keel_transport::*;
use std::time::Duration;

fn metric(f: &Fabric, name: &str) -> u64 {
    f.metrics().into_iter().find(|(k, _)| k == name).unwrap().1 as u64
}

#[test]
fn admission_is_atomic_and_capacity_is_returned_on_cancellation() {
    let mut cfg = config("admission");
    cfg.qos.copy = Some(1);
    let limits = FabricLimits {
        batches: 1,
        destinations: 2,
        bytes: 4 * CHUNK,
        chunks_per_transfer: 1,
        ..Default::default()
    };
    let f = Fabric::with_limits(cfg, limits).unwrap();
    let numa = f.capabilities().numa.first().map(|n| n.node);
    let opts = HostOpts {
        numa,
        ..Default::default()
    };
    let a = f.alloc_host(4 * CHUNK, opts).unwrap();
    let b = f.alloc_host(4 * CHUNK, opts).unwrap();
    let copy = |n| single(Loc::span(&a, 0, n), Loc::span(&b, 0, n));
    let bg = SubmitOpts {
        priority: Priority::Background,
        ..Default::default()
    };
    assert_ok(&f.submit(copy(CHUNK), bg.clone()).wait());
    let pending = f.try_submit(copy(4 * CHUNK), bg).unwrap();
    assert!(!f.wait_idle(Duration::ZERO));
    assert_eq!(metric(&f, "inflight.bytes"), 4 * CHUNK);
    let notify = Notifier::new().unwrap();
    let options = SubmitOpts {
        notify: Some(notify.clone()),
        ..Default::default()
    };
    assert!(matches!(
        f.try_submit(copy(8), options.clone()),
        Err(Error::NoSpace(_))
    ));
    assert_eq!(notify.clear(), 0);
    assert!(f.drain_completions().is_empty());
    let denied = f.submit(copy(8), options);
    assert_eq!(denied.op_done(0), Some(false));
    assert_eq!(kinds(&denied.wait()), [(0, 0, None, "no_space")]);
    assert_eq!(notify.clear(), 1);
    assert_eq!(metric(&f, "admission.rejected"), 2);
    pending.cancel();
    assert_eq!(
        pending.wait_timeout(Duration::from_secs(2)).unwrap().status,
        Status::Cancelled
    );
    assert!(f.wait_idle(Duration::from_secs(1)));
    assert_eq!(metric(&f, "inflight.bytes"), 0);
    assert_ok(
        &f.try_submit(copy(4 * CHUNK), Default::default())
            .unwrap()
            .wait(),
    );
}

#[test]
fn background_share_keeps_room_for_demand_batches() {
    for (batches, destinations, bytes) in [
        (4, 16, 16 * CHUNK),
        (16, 4, 16 * CHUNK),
        (16, 16, 4 * CHUNK),
    ] {
        let mut cfg = config("background-share");
        cfg.qos.copy = Some(1);
        let limits = FabricLimits {
            batches,
            destinations,
            bytes,
            background_percent: 50,
            ..Default::default()
        };
        let f = Fabric::with_limits(cfg, limits).unwrap();
        let opts = HostOpts {
            numa: f.capabilities().numa.first().map(|n| n.node),
            ..Default::default()
        };
        let a = f.alloc_host(3 * CHUNK, opts).unwrap();
        let b = f.alloc_host(3 * CHUNK, opts).unwrap();
        let copy = |offset| single(Loc::span(&a, offset, CHUNK), Loc::span(&b, offset, CHUNK));
        let bg = SubmitOpts {
            priority: Priority::Background,
            ..Default::default()
        };
        let timeout = Duration::from_secs(2);
        // Charge the background bucket once. Normal copies can run while it refills.
        assert_ok(&f.submit(copy(0), bg.clone()).wait_timeout(timeout).unwrap());
        let first = f.try_submit(copy(0), bg.clone()).unwrap();
        let second = f.try_submit(copy(CHUNK), bg.clone()).unwrap();
        assert!(matches!(
            f.try_submit(copy(2 * CHUNK), bg.clone()),
            Err(Error::NoSpace(_))
        ));
        let demand = f.try_submit(copy(2 * CHUNK), Default::default()).unwrap();
        assert_ok(&demand.wait_timeout(timeout).unwrap());
        assert_eq!(metric(&f, "inflight.batches"), 2);
        first.cancel();
        assert_eq!(
            first.wait_timeout(timeout).unwrap().status,
            Status::Cancelled
        );
        // Reuse the released reservation without waiting for bandwidth credits.
        let replacement = f.try_submit(copy(0), bg).unwrap();
        for t in [&second, &replacement] {
            t.cancel();
            assert_eq!(t.wait_timeout(timeout).unwrap().status, Status::Cancelled);
        }
        assert!(f.wait_idle(timeout));
        assert_eq!(metric(&f, "inflight.bytes"), 0);
    }
}

#[test]
fn remote_write_back_respects_the_receivers_background_limit() {
    let mut cfg = config("write-back-destination");
    cfg.control = Some(ControlConfig {
        listen: Some("127.0.0.1:0".parse().unwrap()),
        ..Default::default()
    });
    let receiver = Fabric::with_limits(
        cfg,
        FabricLimits {
            bytes: 16,
            background_percent: 75,
            ..Default::default()
        },
    )
    .unwrap();
    let sender = fabric("write-back-source");
    let dst = receiver.alloc_host(16, HostOpts::default()).unwrap();
    let desc = receiver.export(&dst).unwrap();
    for addr in [
        PeerAddr::Loopback(receiver.name().into()),
        PeerAddr::Tcp(receiver.capabilities().control.unwrap()),
    ] {
        let peer = sender.connect(&addr).unwrap();
        let remote = sender.import(&peer, &desc).unwrap();
        let send = |priority, len| {
            let t = Transfer::fill(1, Loc::span(&remote, 0, len));
            let batch = Batch::new(vec![Op::remote_copy(peer.clone(), vec![t])]);
            sender
                .submit(
                    batch,
                    SubmitOpts {
                        priority,
                        ..Default::default()
                    },
                )
                .wait_timeout(Duration::from_secs(2))
                .unwrap()
        };
        assert_ok(&send(Priority::Background, 12));
        assert!(matches!(
            send(Priority::Background, 13).failed[0].error,
            Error::NoSpace(_)
        ));
        assert_ok(&send(Priority::Expedited, 16));
    }
    assert_eq!(metric(&receiver, "admission.background_rejected"), 2);
    assert_eq!(metric(&sender, "admission.rejected"), 0);
}

#[test]
fn background_share_is_validated() {
    let limits = FabricLimits {
        background_percent: 0,
        ..Default::default()
    };
    assert!(Fabric::with_limits(config("background-zero"), limits).is_err());
}

#[test]
fn fanout_reserves_each_destination_and_window_refills_across_staging() {
    let n = CHUNK * 17;
    let limits = FabricLimits {
        bytes: 2 * n,
        destinations: 2,
        chunks_per_transfer: 2,
        ..Default::default()
    };
    let f = Fabric::with_limits(config("window"), limits).unwrap();
    let src = f.alloc_host(n + 1, Default::default()).unwrap();
    let dst = f.alloc_host(n + 1, Default::default()).unwrap();
    let dir = TempDir::new();
    let file = open_file(&f, &dir.file("window.bin"), n);
    Rng::new(47).fill(bytes(&src));
    let from = Loc::span(&src, 1, n);
    let to = Loc::span(&dst, 1, n);
    let disk = Loc::span(&file, 0, n);
    let fanout = Transfer::fanout(from.clone(), vec![to.clone(), disk.clone()]);
    let denied = moves(
        vec![fanout.clone(), Transfer::fill(1, Loc::span(&dst, 0, 1))],
        0,
    );
    assert!(matches!(
        f.try_submit(denied, Default::default()),
        Err(Error::NoSpace(_))
    ));
    assert!(bytes(&dst).iter().all(|&b| b == 0));
    assert_ok(&run(&f, moves(vec![fanout], 1)));
    assert_eq!(&bytes(&src)[1..], &bytes(&dst)[1..]);
    bytes(&dst).fill(0);
    assert_ok(&run(&f, single(disk, to)));
    assert_eq!(&bytes(&src)[1..], &bytes(&dst)[1..]);
}

#[test]
fn notification_pressure_is_visible_to_both_kinds_of_peer() {
    let mut cfg = config("notes-limited");
    cfg.control = Some(ControlConfig {
        listen: Some("127.0.0.1:0".parse().unwrap()),
        ..Default::default()
    });
    let limits = FabricLimits {
        notifications: 1,
        notification_bytes: 64,
        ..Default::default()
    };
    let server = Fabric::with_limits(cfg, limits).unwrap();
    let client = fabric("notes-client");
    for addr in [
        PeerAddr::Loopback(server.name().into()),
        PeerAddr::Tcp(server.capabilities().control.unwrap()),
    ] {
        let peer = client.connect(&addr).unwrap();
        let send = |n| {
            run(
                &client,
                Batch::new(vec![Op::notify(peer.clone(), vec![7; n])]),
            )
        };
        assert_eq!(kinds(&send(65)), [(0, 0, None, "no_space")]);
        assert_ok(&send(3));
        assert_eq!(kinds(&send(2)), [(0, 0, None, "no_space")]);
        assert_eq!(
            server
                .wait_notification(Some(Duration::ZERO))
                .unwrap()
                .payload,
            [7; 3]
        );
        assert!(!readable(server.notification_fd(), 0));
        assert_ok(&send(4));
        assert_eq!(server.drain_notifications().len(), 1);
    }
    assert_eq!(metric(&server, "notifications.rejected"), 4);
}

#[test]
fn shutdown_cancels_work_sleeping_on_long_bandwidth_debt() {
    let mut cfg = config("close-limited");
    cfg.qos.copy = Some(1);
    let limits = FabricLimits {
        shutdown_grace: Duration::from_millis(10),
        ..Default::default()
    };
    let f = Fabric::with_limits(cfg, limits).unwrap();
    let mem = f.alloc_host(8 * CHUNK, Default::default()).unwrap();
    let t = f.submit(
        moves(vec![Transfer::fill(0x88, Loc::span(mem, 0, 8 * CHUNK))], 0),
        SubmitOpts {
            priority: Priority::Background,
            ..Default::default()
        },
    );
    let close = std::thread::spawn(move || drop(f));
    assert_eq!(
        t.wait_timeout(Duration::from_secs(2)).unwrap().status,
        Status::Cancelled
    );
    close.join().unwrap();
}

#[test]
fn oversized_send_fails_without_losing_the_connection() {
    let mut cfg = config("send-limit-server");
    cfg.control = Some(ControlConfig {
        listen: Some("127.0.0.1:0".parse().unwrap()),
        ..Default::default()
    });
    let server = Fabric::new(cfg).unwrap();
    let limits = FabricLimits {
        send_bytes_per_peer: 1024,
        ..Default::default()
    };
    let client = Fabric::with_limits(config("send-limited"), limits).unwrap();
    let peer = client
        .connect(&PeerAddr::Tcp(server.capabilities().control.unwrap()))
        .unwrap();
    let send = |n| {
        run(
            &client,
            Batch::new(vec![Op::notify(peer.clone(), vec![7; n])]),
        )
    };
    assert_eq!(kinds(&send(4096)), [(0, 0, None, "no_space")]);
    assert_ok(&send(8));
    assert_eq!(metric(&client, "control.rejected"), 1);
    assert_eq!(server.drain_notifications().len(), 1);
}

#[test]
fn failed_dependency_chain_drains_without_recursive_callbacks() {
    let mut cfg = config("dependency-chain");
    cfg.qos.copy = Some(1);
    let f = Fabric::new(cfg).unwrap();
    let numa = f.capabilities().numa.first().map(|n| n.node);
    let mem = f
        .alloc_host(
            CHUNK,
            HostOpts {
                numa,
                ..Default::default()
            },
        )
        .unwrap();
    let fill = || moves(vec![Transfer::fill(9, Loc::span(&mem, 0, CHUNK))], 0);
    let bg = SubmitOpts {
        priority: Priority::Background,
        ..Default::default()
    };
    assert_ok(&f.submit(fill(), bg.clone()).wait());
    let first = f.submit(fill(), bg);
    let mut last = first.clone();
    for _ in 0..2048 {
        last = f
            .try_submit(
                Batch::new(vec![Op::moves(Vec::new())]),
                SubmitOpts {
                    after: vec![last],
                    ..Default::default()
                },
            )
            .unwrap();
    }
    first.cancel();
    assert_eq!(
        kinds(&last.wait_timeout(Duration::from_secs(2)).unwrap()),
        [(0, 0, None, "skipped")]
    );
    assert!(f.wait_idle(Duration::from_secs(1)));
    assert_eq!(metric(&f, "inflight.destinations"), 0);
}

#[test]
fn ticket_wake_can_retire_the_fabric() {
    use std::sync::{Arc, mpsc};
    use std::task::{Context, Wake, Waker};

    struct Retire(Arc<Fabric>, mpsc::Sender<bool>);
    impl Wake for Retire {
        fn wake(self: Arc<Self>) {
            let idle = self.0.wait_idle(Duration::ZERO);
            self.1.send(idle).unwrap();
        }
    }

    let mut cfg = config("retire-on-wake");
    cfg.qos.copy = Some(1);
    let f = Fabric::new(cfg).unwrap();
    let mem = f.alloc_host(8 * CHUNK, Default::default()).unwrap();
    let ticket = f.submit(
        moves(vec![Transfer::fill(1, Loc::span(mem, 0, 8 * CHUNK))], 0),
        SubmitOpts {
            priority: Priority::Background,
            ..Default::default()
        },
    );
    let (tx, rx) = mpsc::channel();
    let waker = Waker::from(Arc::new(Retire(f, tx)));
    let mut ready = Box::pin(ticket.ready());
    assert!(
        ready
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending()
    );
    drop(waker);
    let ticket = ticket.clone();
    let (done, join) = mpsc::channel();
    std::thread::spawn(move || {
        ticket.cancel();
        done.send(()).unwrap();
    });
    assert!(rx.recv_timeout(Duration::from_secs(3)).unwrap());
    join.recv_timeout(Duration::from_secs(3)).unwrap();
}
