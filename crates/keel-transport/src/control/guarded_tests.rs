//! Inject a stalled socket writer without relying on TCP buffer sizes.
use super::*;
use crate::{Fabric, FabricConfig, HostOpts, SubmitOpts};
use std::sync::mpsc;

const WAIT: Duration = Duration::from_secs(3);

#[test]
fn cancelled_copy_withdraws_before_a_stalled_writer_exposes_it() {
    let owner = Fabric::new(FabricConfig {
        control: Some(ControlConfig {
            listen: Some("127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    let arena = owner.alloc_host(1024, HostOpts::default()).unwrap();
    let plain = owner.alloc_host(1024, HostOpts::default()).unwrap();
    let client = Fabric::new(FabricConfig::default()).unwrap();
    let peer = client
        .connect(&PeerAddr::Tcp(owner.capabilities().control.unwrap()))
        .unwrap();
    let Link::Net(conn) = &peer.0.link else {
        unreachable!()
    };
    let target = client
        .import(&peer, &owner.export(&plain).unwrap())
        .unwrap();
    let desc = owner
        .export_guarded(&arena, |_, _, _, _| Some(Arc::new(())))
        .unwrap();
    let remote = client.import(&peer, &desc).unwrap();

    let source = Loc::guarded_span(&remote, 0, 1024, 1, 1);
    let stage = client.alloc_host(1024, Default::default()).unwrap();
    let weak_stage = Arc::downgrade(&stage.0);
    let batch = Batch::new(vec![Op::remote_copy(
        peer.clone(),
        vec![Transfer::new(source, Loc::span(stage, 0, 1024))],
    )]);
    let socket = conn.writer_gate.lock();
    let (tx, rx) = mpsc::channel();
    let reader = client.clone();
    let worker = std::thread::spawn(move || {
        let ticket = reader.submit(batch, SubmitOpts::default());
        ticket.cancel();
        tx.send(ticket).unwrap();
    });
    let ticket = rx
        .recv_timeout(WAIT)
        .expect("submit or cancel blocked on a socket write");
    worker.join().unwrap();
    let done = ticket.wait_timeout(WAIT).unwrap();
    assert_eq!(done.failed[0].error, Error::Cancelled);
    assert!(!ticket.dma_unconfirmed());
    assert!(weak_stage.upgrade().is_none());
    assert!(conn.budget.used.load(Ordering::Relaxed) > 0);
    assert!(conn.pending.lock().is_empty());
    drop(socket);
    let reused = client.import(&peer, target.desc()).unwrap();
    assert!(reused.is_live());
    drop(target);
}

#[test]
fn guarded_queue_is_bounded_and_fifo() {
    let owner = Fabric::new(FabricConfig {
        control: Some(ControlConfig {
            listen: Some("127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    let client = Fabric::new(FabricConfig::default()).unwrap();
    let peer = client
        .connect(&PeerAddr::Tcp(owner.capabilities().control.unwrap()))
        .unwrap();
    let Link::Net(conn) = &peer.0.link else {
        unreachable!()
    };
    let arena = owner.alloc_host(1024, Default::default()).unwrap();
    let desc = owner
        .export_guarded(&arena, |_, _, _, _| Some(Arc::new(())))
        .unwrap();
    client.import(&peer, &desc).unwrap();
    let socket = conn.writer_gate.lock();
    let count = conn.max_requests;
    let (tx, rx) = mpsc::channel();
    for i in 0..=count {
        let sender = tx.clone();
        conn.request(
            &Msg::Notify {
                payload: i.to_le_bytes().to_vec(),
            },
            Box::new(move |result| sender.send((i, result)).unwrap()),
        );
    }
    let (rejected, reason) = rx.recv_timeout(WAIT).unwrap();
    assert_eq!(rejected, count);
    assert!(matches!(reason, Err(Error::NoSpace(_))));
    drop(socket);
    for expected in 0..count {
        let (i, r) = rx.recv_timeout(WAIT).unwrap();
        assert_eq!(i, expected);
        assert!(matches!(r, Ok(Reply::Ack)));
    }
    assert_eq!(conn.budget.used.load(Ordering::Relaxed), 0);
}

#[test]
fn queued_native_tasks_settle_while_provider_is_blocked() {
    let owner = Fabric::new(FabricConfig {
        cuda: None,
        control: Some(ControlConfig {
            listen: Some("127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    let client = Fabric::new(FabricConfig {
        cuda: None,
        ..Default::default()
    })
    .unwrap();
    let peer = client
        .connect(&PeerAddr::Tcp(owner.capabilities().control.unwrap()))
        .unwrap();
    let Link::Net(conn) = &peer.0.link else {
        unreachable!()
    };
    let core = conn.core.upgrade().unwrap();
    let (entered, started) = mpsc::channel();
    let (resume, hold) = mpsc::channel();
    conn.defer_native(
        None,
        Box::new(move |r| {
            r.unwrap();
            entered.send(()).unwrap();
            let _ = hold.recv_timeout(WAIT * 3);
        }),
    );
    started.recv_timeout(WAIT).unwrap();
    let enqueue = |deadline| {
        let ctl = Ctl::new(deadline, crate::Priority::Normal, core.cuda.batch());
        let (tx, rx) = mpsc::channel();
        conn.defer_native(Some(&ctl), Box::new(move |r| tx.send(r).unwrap()));
        (ctl, rx)
    };
    let (cancel, rx) = enqueue(None);
    cancel.cancel();
    assert_eq!(rx.recv_timeout(WAIT).unwrap(), Err(Error::Cancelled));
    let (_expired, rx) = enqueue(Some(Instant::now() + Duration::from_millis(20)));
    assert_eq!(rx.recv_timeout(WAIT).unwrap(), Err(Error::TimedOut));
    let (_disconnect, rx) = enqueue(None);
    conn.close();
    assert!(matches!(
        rx.recv_timeout(WAIT).unwrap(),
        Err(Error::PeerUnreachable(_))
    ));
    assert!(conn.native.lock().waiting.is_empty());
    resume.send(()).unwrap();
}

#[test]
fn closing_connection_invalidates_a_reply_in_dispatch() {
    let owner = Fabric::new(FabricConfig {
        cuda: None,
        control: Some(ControlConfig {
            listen: Some("127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    let client = Fabric::new(FabricConfig {
        cuda: None,
        ..Default::default()
    })
    .unwrap();
    let peer = client
        .connect(&PeerAddr::Tcp(owner.capabilities().control.unwrap()))
        .unwrap();
    let Link::Net(conn) = &peer.0.link else {
        unreachable!()
    };
    let region = owner.alloc_host(4096, Default::default()).unwrap();
    let desc = owner.export(&region).unwrap();
    // The reader removes the waiter before publishing a resolved region ID.
    let gate = conn.imports.lock();
    let (tx, rx) = mpsc::channel();
    let id = conn.request(
        &Msg::Resolve { id: desc.id },
        Box::new(move |r| tx.send(r).unwrap()),
    );
    let until = Instant::now() + WAIT;
    while conn.pending.lock().contains_key(&id) {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    conn.close();
    drop(gate);
    assert!(matches!(
        rx.recv_timeout(WAIT).unwrap(),
        Err(Error::PeerUnreachable(_))
    ));
    let replacement = client
        .connect(&PeerAddr::Tcp(owner.capabilities().control.unwrap()))
        .unwrap();
    let remote = client.import(&replacement, &desc).unwrap();
    assert_eq!(remote.len(), region.len());
    assert!(!replacement.same(&peer));
}

#[test]
fn malformed_copy_completion_cannot_release_exposed_memory() {
    let path =
        std::env::temp_dir().join(format!("keel-malformed-copy-{}.sock", std::process::id()));
    let (listener, _bound) = BoundPath::bind(path.clone()).unwrap();
    let server = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        sock.set_read_timeout(Some(WAIT)).unwrap();
        let hello = frame::read(&mut sock).unwrap().unwrap();
        let response = Reply::Hello(Hello {
            name: "owner".into(),
            proto: PROTO,
            net: None,
        });
        frame::write(&mut sock, frame::REPLY, hello.id, &wire::encode(&response)).unwrap();
        let copy = frame::read(&mut sock).unwrap().unwrap();
        let (_, fds) = fdpass::recv_fds(&sock, &mut [0]).unwrap();
        assert_eq!(fds.len(), 1);
        let bad = Reply::Copied {
            failures: vec![(9, None, WireError::from(&Error::TimedOut))],
        };
        frame::write(&mut sock, frame::REPLY, copy.id, &wire::encode(&bad)).unwrap();
    });
    let client = Fabric::new(FabricConfig {
        cuda: None,
        ..Default::default()
    })
    .unwrap();
    let peer = client.connect(&PeerAddr::Unix(path)).unwrap();
    let owner = client
        .alloc_host(
            4096,
            HostOpts {
                shareable: true,
                ..Default::default()
            },
        )
        .unwrap();
    let remote = RemoteRegion {
        peer: peer.clone(),
        desc: RegionDesc {
            segment_breaks: vec![],
            owner: "owner".into(),
            id: 1,
            kind: RegionKind::Host,
            len: 4096,
            addr: 4096,
            gpu: None,
            align: 1,
        },
    };
    let copy = Transfer::new(Loc::span(remote, 0, 4096), Loc::span(&owner, 0, 4096));
    let ticket = client.submit(
        Batch::new(vec![Op::remote_copy(peer, vec![copy])]),
        SubmitOpts::default(),
    );
    let done = ticket.wait_timeout(WAIT).unwrap();
    assert!(matches!(done.failed[0].error, Error::Io(_)));
    assert!(owner.is_quarantined());
    server.join().unwrap();
}

fn tcp_pair(timeout: Duration) -> (Arc<Fabric>, Peer, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = PeerAddr::Tcp(listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        sock.set_read_timeout(Some(WAIT)).unwrap();
        let hello = frame::read(&mut sock).unwrap().unwrap();
        let reply = Reply::Hello(Hello {
            name: "owner".into(),
            proto: PROTO,
            net: None,
        });
        frame::write(&mut sock, frame::REPLY, hello.id, &wire::encode(&reply)).unwrap();
        sock
    });
    let client = Fabric::new(FabricConfig {
        cuda: None,
        control: Some(ControlConfig {
            timeout,
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    let peer = client.connect(&addr).unwrap();
    (client, peer, server.join().unwrap())
}

fn peer_region(peer: &Peer) -> RemoteRegion {
    RemoteRegion {
        peer: peer.clone(),
        desc: RegionDesc {
            segment_breaks: vec![],
            owner: "owner".into(),
            id: 9,
            kind: RegionKind::Host,
            len: 4096,
            addr: 4096,
            gpu: None,
            align: 1,
        },
    }
}

fn peer_fill(peer: &Peer) -> Batch {
    Batch::new(vec![Op::remote_copy(
        peer.clone(),
        vec![Transfer::fill(1, Loc::span(peer_region(peer), 0, 4096))],
    )])
}

#[test]
fn queued_deadline_skips_copy_and_cancel_on_the_wire() {
    let (client, peer, mut socket) = tcp_pair(WAIT);
    let Link::Net(conn) = &peer.0.link else {
        unreachable!()
    };
    let gate = conn.writer_gate.lock();
    let ticket = client.submit(
        peer_fill(&peer),
        SubmitOpts {
            deadline: Some(Instant::now() + Duration::from_millis(100)),
            ..Default::default()
        },
    );
    assert_eq!(
        ticket.wait_timeout(WAIT).unwrap().status,
        crate::Status::TimedOut
    );
    assert!(!ticket.dma_unconfirmed());
    assert!(conn.pending.lock().is_empty());
    assert!(conn.alive());
    drop(gate);
    let next = client.submit(
        Batch::new(vec![Op::notify(peer.clone(), vec![1])]),
        Default::default(),
    );
    let f = frame::read(&mut socket).unwrap().unwrap();
    assert!(matches!(
        wire::decode::<Msg>(&f.body),
        Ok(Msg::Notify { .. })
    ));
    frame::write(&mut socket, frame::REPLY, f.id, &wire::encode(&Reply::Ack)).unwrap();
    assert!(next.wait_timeout(WAIT).unwrap().is_ok());
}

#[test]
fn peer_local_copy_requires_retirement_after_cancel_and_deadline() {
    let (client, peer, mut socket) = tcp_pair(Duration::from_secs(1));
    let deadline = Instant::now() + Duration::from_millis(200);
    let ticket = client.submit(
        peer_fill(&peer),
        SubmitOpts {
            deadline: Some(deadline),
            ..Default::default()
        },
    );
    let req = frame::read(&mut socket).unwrap().unwrap();
    assert!(matches!(wire::decode(&req.body), Ok(Msg::Copy(_))));
    ticket.cancel();
    let cancel = frame::read(&mut socket).unwrap().unwrap();
    assert!(matches!(wire::decode(&cancel.body),Ok(Msg::Cancel{req:r}) if r==req.id));
    assert!(
        ticket
            .wait_timeout(
                deadline.saturating_duration_since(Instant::now()) + Duration::from_millis(25)
            )
            .is_none()
    );
    let ack = Reply::Copied { failures: vec![] };
    frame::write(&mut socket, frame::REPLY, req.id, &wire::encode(&ack)).unwrap();
    assert_eq!(
        ticket.wait_timeout(WAIT).unwrap().status,
        crate::Status::TimedOut
    );
    assert!(!ticket.dma_unconfirmed());
    let next = client.submit(
        Batch::new(vec![Op::notify(peer, vec![2])]),
        Default::default(),
    );
    let f = frame::read(&mut socket).unwrap().unwrap();
    assert!(matches!(
        wire::decode::<Msg>(&f.body),
        Ok(Msg::Notify { .. })
    ));
    frame::write(&mut socket, frame::REPLY, f.id, &wire::encode(&Reply::Ack)).unwrap();
    assert!(next.wait_timeout(WAIT).unwrap().is_ok());
}

#[test]
fn lost_peer_local_copy_reply_cannot_certify_an_unmodified_destination() {
    let (client, peer, mut socket) = tcp_pair(WAIT);
    let ticket = client.submit(peer_fill(&peer), Default::default());
    let req = frame::read(&mut socket).unwrap().unwrap();
    assert!(matches!(wire::decode(&req.body), Ok(Msg::Copy(_))));
    socket.shutdown(Shutdown::Both).unwrap();
    assert!(!ticket.wait_timeout(WAIT).unwrap().is_ok());
    assert!(ticket.dma_unconfirmed());
}

#[test]
fn late_resolve_proves_progress_without_reviving_the_import() {
    let (client, peer, mut socket) = tcp_pair(WAIT);
    let Link::Net(conn) = &peer.0.link else {
        unreachable!()
    };
    let desc = peer_region(&peer).desc;
    let miss = client.import_timeout(&peer, &desc, Duration::from_millis(100));
    assert!(matches!(miss, Err(Error::PeerUnreachable(_))));
    let req = frame::read(&mut socket).unwrap().unwrap();
    assert_eq!(conn.resolves.lock().suspect.unwrap().0, req.id);
    let ok = Reply::Resolved(Resolved {
        desc: desc.clone(),
        md: vec![],
    });
    frame::write(&mut socket, frame::REPLY, req.id, &wire::encode(&ok)).unwrap();
    let until = Instant::now() + WAIT;
    while conn.resolves.lock().suspect.is_some() {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    assert!(conn.alive());
    assert!(!conn.imports.lock().contains(&desc.id));
}

#[test]
fn blackholed_resolves_retire_the_connection_without_extending_grace() {
    let (client, peer, mut socket) = tcp_pair(Duration::from_millis(550));
    let Link::Net(conn) = &peer.0.link else {
        unreachable!()
    };
    let desc = peer_region(&peer).desc;
    let miss = || client.import_timeout(&peer, &desc, Duration::from_millis(100));
    assert!(miss().is_err());
    let req = frame::read(&mut socket).unwrap().unwrap();
    let suspect = conn.resolves.lock().suspect.unwrap();
    assert_eq!(suspect.0, req.id);
    let mut other = desc.clone();
    other.id += 1;
    let forged = Reply::Resolved(Resolved {
        desc: other,
        md: vec![],
    });
    frame::write(&mut socket, frame::REPLY, req.id, &wire::encode(&forged)).unwrap();
    assert!(miss().is_err());
    let _ = frame::read(&mut socket).unwrap().unwrap();
    assert_eq!(conn.resolves.lock().suspect, Some(suspect));
    assert!(frame::read(&mut socket).unwrap().is_none());
    assert!(!peer.is_connected());
}
